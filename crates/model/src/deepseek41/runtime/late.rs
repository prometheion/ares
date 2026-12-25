//! Which layers of a long prompt's late, shared-`K`/`V` stack must run.
//!
//! Layers from the first compression-ratio-1 source layer on (`20` in
//! DeepSeek-V4.1-Flash) read earlier tokens only through that layer's
//! compressed `K`/`V` and indexer keys plus each layer's own
//! `sliding_window`-token window. A row at distance `d` from the next position
//! whose state must be exact (a prompt-cache checkpoint or the prompt's end)
//! therefore needs full work at layer `L >= yoco` only while
//!
//! ```text
//! d + (L - yoco) * (window - 1) < keep
//! keep = (n_layer - yoco) * (window - 1) + window
//! ```
//!
//! with the first `window - 1` rows of each layer's cut relying on a cold
//! window (their outputs are not exact; their raw `K`/`V` is computed from
//! exact previous-layer residuals and feeds the exact rows after them).
//! Rows before the cut of the `yoco` layer still run its compressor and write
//! its compressed cell and indexer key (`source_only`): every later row reads
//! those cells through the indexer. Rows from the first ratio-1 source layer
//! on that are not sources of their own must all share that source; otherwise
//! the plan is disabled and every layer runs on every row.
//!
//! The arithmetic is the same cone as Project Maya's `yoco` skip
//! (`src/ds4/ds4_model.cu`, `yoco_keep`/`plan_chunks`, commit
//! `58ad9406b09306780e809c23f8ec70463f398b73`, MIT); here it is a pure host
//! decision per row and layer so the runtime can test it without a device.

use crate::deepseek41::config::Config;

/// What one row does at one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerWork {
    /// Full attention, mixture and residual update.
    Full,
    /// At the first ratio-1 source layer before its cut: only the attention
    /// input, the compressor and its compressed cell and indexer key.
    SourceOnly,
    /// A replay row before the first ratio-1 source layer's cut, whose cells
    /// are already in the cached pages (or a row past the cut of a later
    /// layer): nothing at this layer.
    Skip,
}

/// The late-layer cut of a model whose layers after `yoco` share its
/// compressed state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LateSkip {
    yoco: usize,
    keep: u64,
    window: u64,
}

impl LateSkip {
    /// Plans the skip for `config`, or `None` when the model's metadata does
    /// not have the shared late stack the cone relies on.
    pub(crate) fn for_config(config: &Config) -> Option<Self> {
        let a = &config.attention;
        let yoco = a.compress_ratios.iter().position(|&ratio| ratio == 1)?;
        if yoco == 0 || !a.is_kv_source(yoco) || a.compress_ratios[yoco] != 1 {
            return None;
        }
        for layer in yoco + 1..config.n_layer {
            if a.compress_ratios[layer] != 1
                || a.is_kv_source(layer)
                || a.kv_source_of.get(layer).copied().flatten() != Some(yoco)
            {
                return None;
            }
        }
        let window = u64::try_from(a.sliding_window).ok().filter(|&w| w > 0)?;
        let layers = u64::try_from(config.n_layer - yoco).ok()?;
        let keep = layers.checked_mul(window - 1)?.checked_add(window)?;
        Some(Self { yoco, keep, window })
    }

    /// Whether the raw window of every layer is exact when a segment ends
    /// `rows_to_anchor` rows before its next exact-state anchor. The last
    /// layer's cone covers the oldest of the window's `window` rows while
    /// `rows_to_anchor + window - 1 + (layers - 1) * (window - 1) < keep`,
    /// which reduces to `rows_to_anchor < window`.
    pub(crate) fn state_exact_at_end(&self, rows_to_anchor: u32) -> bool {
        u64::from(rows_to_anchor) < self.window
    }

    /// What a row does at `layer`. `distance` is the number of rows after it
    /// up to and including the last row before the next exact-state anchor
    /// (`0` for the anchor's last row or for a row whose logits are wanted).
    pub(crate) fn work(&self, layer: usize, distance: u32, replay: bool) -> LayerWork {
        if layer < self.yoco {
            return LayerWork::Full;
        }
        let offset = (layer - self.yoco) as u64 * (self.window - 1);
        if u64::from(distance) + offset < self.keep {
            LayerWork::Full
        } else if layer == self.yoco {
            if replay { LayerWork::Skip } else { LayerWork::SourceOnly }
        } else {
            LayerWork::Skip
        }
    }
}

/// The number of rows after row `row` of a segment (`rows` rows, `after` rows
/// between the segment's end and the next exact-state anchor).
pub(crate) fn distance_to_anchor(after: u32, rows: u32, row: u32) -> u32 {
    after.saturating_add(rows.saturating_sub(1).saturating_sub(row))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::small_config;

    /// A synthetic configuration with the real layout of shared late layers:
    /// lengths `[0, 2, 2]` then a ratio-1 source and `late_more` ratio-1
    /// readers, window 8.
    fn shared_config(late_more: usize) -> Config {
        let n_layer = 3 + 1 + late_more;
        let mut c = small_config(4, false);
        c.n_layer = n_layer;
        c.attention.sliding_window = 8;
        let mut ratios = vec![0, 2, 2, 1];
        ratios.extend(std::iter::repeat_n(1, late_more));
        c.attention.compress_ratios = ratios;
        c.attention.kv_source_layers = vec![1, 3];
        c.attention.kv_source_of = (0..n_layer)
            .map(|l| match l {
                0 => None,
                1..=2 => Some(1),
                _ => Some(3),
            })
            .collect();
        c.attention.indexer.source_layers = vec![1, 3];
        c.attention.indexer.candidate_source_layer = 3;
        c
    }

    #[test]
    fn the_skip_is_planned_only_for_a_shared_ratio_one_stack() {
        let c = shared_config(2);
        let late = LateSkip::for_config(&c).expect("shared ratio-1 stack");
        assert_eq!(late.yoco, 3);
        assert_eq!(late.window, 8);
        assert_eq!(late.keep, 3 * 7 + 8);

        // A layer after yoco that owns compressed state breaks the sharing.
        let mut owned = c.clone();
        owned.attention.kv_source_layers.push(5);
        assert_eq!(LateSkip::for_config(&owned), None);

        // A ratio other than 1 after yoco breaks the cut.
        let mut mixed = c.clone();
        mixed.attention.compress_ratios[5] = 2;
        assert_eq!(LateSkip::for_config(&mixed), None);

        // A first ratio-1 layer that is not a source is not a cut.
        let mut not_source = c.clone();
        not_source.attention.kv_source_layers = vec![1];
        not_source.attention.kv_source_of[3..].fill(Some(1));
        assert_eq!(LateSkip::for_config(&not_source), None);
    }

    #[test]
    fn the_cut_is_a_cone_over_the_late_layers() {
        let late = LateSkip::for_config(&shared_config(2)).unwrap();
        assert_eq!((late.keep, late.window), (29, 8));
        /* keep = 3 * 7 + 8 = 29; yoco = 3:
         *   layer 3 full while d + 0 * 7 < 29  -> d <= 28 (29 rows)
         *   layer 4 full while d + 1 * 7 < 29  -> d <= 21 (22 rows)
         *   layer 5 full while d + 2 * 7 < 29  -> d <= 14 (15 rows)
         */
        for d in 0..29 {
            assert_eq!(late.work(2, d, false), LayerWork::Full, "early layer d={d}");
            assert_eq!(late.work(3, d, false), LayerWork::Full, "yoco full d={d}");
        }
        assert_eq!(late.work(3, 28, false), LayerWork::Full);
        assert_eq!(late.work(3, 29, false), LayerWork::SourceOnly);
        assert_eq!(late.work(3, 29, true), LayerWork::Skip);
        assert_eq!(late.work(4, 21, false), LayerWork::Full);
        assert_eq!(late.work(4, 22, false), LayerWork::Skip);
        assert_eq!(late.work(5, 14, false), LayerWork::Full);
        assert_eq!(late.work(5, 15, false), LayerWork::Skip);
        // A row whose logits are wanted uses distance 0, so every layer runs.
        for layer in 0..6 {
            assert_eq!(late.work(layer, 0, false), LayerWork::Full);
        }
    }

    #[test]
    fn a_state_is_exact_while_the_whole_last_window_runs_every_layer() {
        let late = LateSkip::for_config(&shared_config(2)).unwrap();
        for after in 0..late.window as u32 {
            assert!(late.state_exact_at_end(after), "after={after}");
        }
        assert!(!late.state_exact_at_end(late.window as u32));
        // The oldest row of the last window at the highest layer is full
        // exactly when the condition holds.
        let last = 5usize;
        for after in 0..late.window as u32 {
            let distance = distance_to_anchor(after, late.window as u32, 0);
            assert_eq!(late.work(last, distance, false), LayerWork::Full);
        }
        let distance = distance_to_anchor(late.window as u32, late.window as u32, 0);
        assert_eq!(late.work(last, distance, false), LayerWork::Skip);
    }

    #[test]
    fn distances_count_the_rows_after_a_segment_to_its_anchor() {
        // A segment of 4 rows with 10 rows after it to the anchor: its rows
        // have distances 13, 12, 11 and 10.
        let only = (0..4).map(|row| distance_to_anchor(10, 4, row)).collect::<Vec<_>>();
        assert_eq!(only, vec![13, 12, 11, 10]);
        // A segment that ends at the anchor (or a single-row window row).
        assert_eq!(distance_to_anchor(0, 4, 0), 3);
        assert_eq!(distance_to_anchor(0, 4, 3), 0);
        assert_eq!(distance_to_anchor(0, 1, 0), 0);
    }

    /// The backward dependency closure of a prompt's exact state at `anchor`
    /// from a valid checkpoint state at `start`: every required output row
    /// must run `Full` and every required raw `K`/`V` row at layer `>= yoco`
    /// must be produced by a `Full` row.
    #[allow(clippy::needless_range_loop)]
    fn check_closure(c: &Config, start: usize, anchor: usize) {
        let late = LateSkip::for_config(c).expect("shared config");
        let n = c.n_layer;
        let win = c.attention.sliding_window;
        let yoco = late.yoco;
        let mut need_out = vec![vec![false; anchor]; n];
        let mut need_kv = vec![vec![false; anchor]; n];
        let mut stack = Vec::new();
        // The state at the anchor keeps the raw window of every layer and the
        // logits of its last row (the prompt's last row or generation's first).
        for layer in 0..n {
            for q in anchor.saturating_sub(win)..anchor {
                if !need_kv[layer][q] {
                    need_kv[layer][q] = true;
                    stack.push((true, layer, q));
                }
            }
        }
        if !need_out[n - 1][anchor - 1] {
            need_out[n - 1][anchor - 1] = true;
            stack.push((false, n - 1, anchor - 1));
        }
        while let Some((is_kv, layer, p)) = stack.pop() {
            let distance = (anchor - 1 - p) as u32;
            if is_kv {
                if p < start {
                    // The valid checkpoint state supplies the last window
                    // before `start`; nothing earlier is in a later window.
                    assert!(
                        p + win >= start,
                        "needed K/V {layer}:{p} before the window from {start}"
                    );
                    continue;
                }
                if layer >= yoco {
                    assert_eq!(
                        late.work(layer, distance, false),
                        LayerWork::Full,
                        "K/V layer {layer} row {p} (start {start}, anchor {anchor})"
                    );
                }
                if layer > 0 && !need_out[layer - 1][p] {
                    need_out[layer - 1][p] = true;
                    stack.push((false, layer - 1, p));
                }
                continue;
            }
            assert_eq!(
                late.work(layer, distance, false),
                LayerWork::Full,
                "output layer {layer} row {p} (start {start}, anchor {anchor})"
            );
            if layer >= yoco {
                // A layer's first `win - 1` Full rows read a cold window:
                // their outputs are not exact, so no required output may be
                // among them (checked on the distance from the anchor).
                let exact_span = late.keep - 1 - ((layer - yoco + 1) as u64) * (late.window - 1);
                assert!(
                    u64::from(distance) <= exact_span,
                    "required output layer {layer} row {p} is inside the cold window \
                     (start {start}, anchor {anchor})"
                );
            }
            if layer > 0 && !need_out[layer - 1][p] {
                need_out[layer - 1][p] = true;
                stack.push((false, layer - 1, p));
            }
            // A full row reads the raw window of its layer (including itself).
            let first = p.saturating_sub(win - 1);
            for q in first..=p {
                if !need_kv[layer][q] {
                    need_kv[layer][q] = true;
                    stack.push((true, layer, q));
                }
            }
            if layer >= yoco {
                // Every row that is not replay writes its yoco cell.
                for q in 0..=p {
                    let d = (anchor - 1 - q) as u32;
                    assert_ne!(
                        late.work(yoco, d, false),
                        LayerWork::Skip,
                        "yoco row {q} lost its cell (start {start}, anchor {anchor})"
                    );
                }
            }
        }
        // Raw K/V rows at or after start and at yoco or later must come from
        // a Full row; a row only computes raw K/V in Full.
        for layer in yoco..n {
            for q in start..anchor {
                if need_kv[layer][q] {
                    let d = (anchor - 1 - q) as u32;
                    assert_eq!(
                        late.work(layer, d, false),
                        LayerWork::Full,
                        "K/V layer {layer} row {q} (start {start}, anchor {anchor})"
                    );
                }
            }
        }
    }

    #[test]
    fn the_cone_covers_the_dependency_closure_of_an_exact_anchor() {
        for late_more in 1usize..=4 {
            let c = shared_config(late_more);
            let late = LateSkip::for_config(&c).unwrap();
            let keep = late.keep as usize;
            let win = c.attention.sliding_window;
            let lens = [keep / 2, keep.saturating_sub(1), keep, keep + 1, keep + win, keep * 2 + 3];
            for &n in &lens {
                for &start in &[0usize, 1, win / 2, win, keep / 3, keep] {
                    let anchor = start + n;
                    check_closure(&c, start, anchor);
                }
            }
        }
    }
}
