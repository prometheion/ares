//! The attention block of the `deepseek41` reference: low-rank queries, one
//! latent K and V, the sliding window, the compressed cache shared between
//! layers, and the grouped low-rank output (`docs/dev/studies/deepseek-v41-flash.md`,
//! sections 3.2 and 3.3).

use crate::deepseek41::config::Config;
use crate::deepseek41::reference::blocks::{EngramToken, norm};
use crate::deepseek41::reference::ops::{
    Rounding, rope_apply, rope_frequencies, round4, round4p, round8,
};
use crate::deepseek41::weights::Weights;
use crate::reference::{dot, matmul, widen};

/// One layer's rolling state (section 3.7 of the study).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerState {
    /// The last `sliding_window` window latents, oldest first, `rows * head_dim`.
    pub(crate) window: Vec<f32>,
    /// The attention inputs of an incomplete compressor group, `rows * n_embd`.
    pub(crate) pending: Vec<f32>,
    /// The compressed latents of a K/V source layer, `cells * head_dim`.
    pub(crate) compressed: Vec<f32>,
    /// The indexer keys of a K/V source layer, `cells * index_key_dim`.
    pub(crate) index_keys: Vec<f32>,
}

impl LayerState {
    fn new() -> Self {
        Self {
            window: Vec::new(),
            pending: Vec::new(),
            compressed: Vec::new(),
            index_keys: Vec::new(),
        }
    }
}

/// What a sequence carries from token to token.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    pub(crate) position: usize,
    pub(crate) layers: Vec<LayerState>,
    /// The newest tokens for the Engram hash, oldest first.
    pub(crate) history: Vec<EngramToken>,
}

impl SequenceState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        Self {
            position: 0,
            layers: (0..config.n_layer).map(|_| LayerState::new()).collect(),
            history: Vec::new(),
        }
    }

    /// The cell of the next token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The sliding-window latents of a layer, oldest first.
    pub fn window(&self, layer: usize) -> &[f32] {
        &self.layers[layer].window
    }

    /// The compressed latents of a K/V source layer.
    pub fn compressed(&self, layer: usize) -> &[f32] {
        &self.layers[layer].compressed
    }

    /// The indexer keys of a K/V source layer.
    pub fn index_keys(&self, layer: usize) -> &[f32] {
        &self.layers[layer].index_keys
    }

    /// The attention inputs of an open compressor group of a source layer.
    pub fn pending_inputs(&self, layer: usize) -> &[f32] {
        &self.layers[layer].pending
    }
}

/// The selections shared within one row between attention layers: the picked
/// compressed cells of each indexer source layer and the candidate-block mask
/// of the candidate source layer.
#[derive(Clone, Debug, Default)]
pub struct RowSelections {
    pub(crate) top_k: Vec<Option<Vec<usize>>>,
    pub(crate) candidate: Option<Vec<bool>>,
    pub(crate) rounding: Rounding,
    pub(crate) source_complete: bool,
}

impl RowSelections {
    /// Empty selections for one row, with no rounding.
    pub fn new(config: &Config) -> Self {
        Self {
            top_k: vec![None; config.n_layer],
            candidate: None,
            rounding: Rounding::Plain,
            source_complete: false,
        }
    }

    /// The roundings of the attention block.
    pub fn rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }
}

/// The values of one attention block after each stage.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionStages {
    /// The normed low-rank query, `q_lora_rank` values.
    pub qr: Vec<f32>,
    /// The queries before RoPE, `n_head * head_dim`.
    pub q: Vec<f32>,
    /// This layer's window latent, after RoPE, `head_dim` values.
    pub kv: Vec<f32>,
    /// The unrotated compressed latent of a K/V source layer, when its group
    /// completed.
    pub latent: Option<Vec<f32>>,
    /// The rotated compressed latent written to the cache.
    pub cell: Option<Vec<f32>>,
    /// The indexer key written with the cell.
    pub index_key: Option<Vec<f32>>,
    /// The compressed cells the row read, ascending.
    pub selected: Vec<usize>,
    /// Whether the indexer's cell choice had a tie at its border.
    pub indexer_tie: bool,
    /// Whether the candidate-block choice had a tie at its border.
    pub candidate_tie: bool,
    /// The indexer queries before packing, `n_head * key_dim`, when the
    /// indexer ran.
    pub index_query: Option<Vec<f32>>,
    /// The indexer's per-head weight, scaled by `1 / sqrt(key_dim * n_head)`.
    pub index_weights: Option<Vec<f32>>,
    /// The candidate-block mask of the candidate source layer over the visible
    /// cells, when it picked blocks.
    pub candidate_mask: Option<Vec<bool>>,
    /// The attention output per head before the grouped projection, after the
    /// inverse rotation.
    pub heads: Vec<f32>,
    /// The attention block's output, `n_embd` values.
    pub output: Vec<f32>,
}

/// The `top_k` cells of the largest score, largest first and equal scores by
/// lower index, returned in ascending cell order. Fewer cells than `top_k`
/// returns all of them. The flag says whether the choice had a tie at its
/// border: an unchosen cell has the score of the last chosen one.
pub fn pick_cells(scores: &[f64], top_k: usize) -> (Vec<usize>, bool) {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let take = top_k.min(scores.len());
    let tie = if take == 0 || take == scores.len() {
        false
    } else {
        let border = scores[order[take - 1]];
        order[take..].iter().any(|&i| scores[i] == border)
    };
    let mut chosen = order[..take].to_vec();
    chosen.sort_unstable();
    (chosen, tie)
}

/// The candidate-block mask of one row over its visible cells: blocks of
/// `block_size` cells scored by their best cell, the block with the newest
/// visible cell pinned in, and the `topk_blocks` best blocks kept. Equal block
/// scores keep the lower block. The flag says whether the choice had a tie at
/// its border between reachable blocks.
pub fn candidate_blocks(
    scores: &[f64],
    topk_blocks: usize,
    block_size: usize,
) -> (Vec<bool>, bool) {
    let width = scores.len();
    if width == 0 {
        return (Vec::new(), false);
    }
    let blocks = width.div_ceil(block_size);
    let mut best = vec![f64::NEG_INFINITY; blocks];
    for (b, slot) in best.iter_mut().enumerate() {
        let end = ((b + 1) * block_size).min(width);
        for &v in &scores[b * block_size..end] {
            *slot = slot.max(v);
        }
    }
    let last = (width - 1) / block_size;
    best[last] = f64::INFINITY;
    let mut order: Vec<usize> = (0..blocks).collect();
    order.sort_by(|&a, &b| best[b].total_cmp(&best[a]).then(a.cmp(&b)));
    let take = topk_blocks.min(blocks);
    let tie = if take == 0 || take == blocks {
        false
    } else {
        let border = best[order[take - 1]];
        border > f64::NEG_INFINITY && order[take..].iter().any(|&b| best[b] == border)
    };
    let mut keep = vec![false; width];
    for b in order.into_iter().take(take) {
        if best[b] > f64::NEG_INFINITY {
            let end = ((b + 1) * block_size).min(width);
            for v in &mut keep[b * block_size..end] {
                *v = true;
            }
        }
    }
    (keep, tie)
}

pub(crate) fn layer_freqs(config: &Config, ratio: usize) -> Vec<f32> {
    let a = &config.attention;
    let s = &a.rope_scaling;
    if ratio > 0 {
        rope_frequencies(
            a.rope_dim,
            s.original_context,
            f64::from(a.compressed_rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        )
    } else {
        rope_frequencies(
            a.rope_dim,
            0,
            f64::from(a.rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        )
    }
}

/// Runs the attention block of `layer` on the normed input `m` at position
/// `pos`, advancing the layer's caches in `state` and returning the values
/// after each stage. Texts with no more visible compressed cells than the
/// indexer's `top_k` read every visible cell; longer ones need the indexer.
/// With `RowSelections::rounding` set, the stored cache values are rounded as
/// the trained formats of the study: window latents with `round8`, compressed
/// cells with `round4`, index keys with `round4p`. `Rounding::AsTrained` adds
/// the roundings on the way: `round8` of the attention's output and of the
/// matrix inputs, and `round4p` of the indexer's queries.
pub fn attention_block(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    state: &mut SequenceState,
    pos: usize,
    m: &[f32],
    selections: &mut RowSelections,
) -> AttentionStages {
    let rounding = selections.rounding;
    let packed = rounding != Rounding::Plain;
    let trained = rounding == Rounding::AsTrained;
    let a = &config.attention;
    let lw = &weights.layers[layer];
    let kind = &config.layers[layer];
    let n = config.n_embd;
    let hd = a.head_dim;
    let rd = a.rope_dim;
    let ratio = kind.compression;
    assert_eq!(m.len(), n, "the attention input is one row of n_embd values");
    let freqs = layer_freqs(config, ratio);

    let mut m_in = m.to_vec();
    if trained {
        round8(&mut m_in);
    }
    let qr = norm(config, &matmul(1, &lw.q_a, &m_in, 1), &lw.q_a_norm);
    let mut qr_in = qr.clone();
    if trained {
        round8(&mut qr_in);
    }
    let mut q = matmul(1, &lw.q_b, &qr_in, 1);
    for h in 0..a.n_head {
        rope_apply(&mut q[h * hd + hd - rd..(h + 1) * hd], &freqs, pos, false);
    }

    let kv_raw = norm(config, &matmul(1, &lw.kv, &m_in, 1), &lw.kv_a_norm);
    let mut kv = kv_raw;
    rope_apply(&mut kv[hd - rd..], &freqs, pos, false);
    if packed {
        round8(&mut kv);
    }

    let window = &mut state.layers[layer].window;
    window.extend_from_slice(&kv);
    let rows = window.len() / hd;
    if rows > a.sliding_window {
        window.drain(0..(rows - a.sliding_window) * hd);
    }

    let mut latent = None;
    let mut cell_stage = None;
    let mut index_stage = None;
    if ratio > 0 && config.is_kv_source(layer) {
        let comp = lw.compressor.as_ref().expect("a K/V source layer has a compressor");
        let latent_now = if ratio == 1 {
            let projected = matmul(1, &comp.kv, m, 1);
            Some(norm(config, &projected, &comp.norm))
        } else {
            let pending = &mut state.layers[layer].pending;
            pending.extend_from_slice(m);
            if pending.len() == ratio * n {
                let inputs = std::mem::take(pending);
                let mut vs = Vec::with_capacity(ratio);
                let mut gs = Vec::with_capacity(ratio);
                let gate_w = comp.gate.as_ref().expect("a ratio above 1 has a block gate");
                for t in 0..ratio {
                    let row = &inputs[t * n..(t + 1) * n];
                    vs.push(matmul(1, &comp.kv, row, 1));
                    gs.push(matmul(1, gate_w, row, 1));
                }
                let mut pooled = vec![0.0f32; hd];
                for (d, out) in pooled.iter_mut().enumerate() {
                    let max = gs.iter().map(|g| f64::from(g[d])).fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = gs.iter().map(|g| (f64::from(g[d]) - max).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    let acc: f64 = vs.iter().zip(&exps).map(|(v, &e)| e * f64::from(v[d])).sum();
                    *out = (acc / sum) as f32;
                }
                Some(norm(config, &pooled, &comp.norm))
            } else {
                None
            }
        };
        if let Some(unrotated) = latent_now {
            let rot_pos = (pos / ratio) * ratio;
            let ix = lw.indexer.as_ref().expect("a K/V source layer is an indexer source");
            let k_w = ix.k.as_ref().expect("a K/V source layer owns the index keys");
            let k_norm = ix.k_norm.as_ref().expect("a K/V source layer owns the index keys");
            let kd = a.indexer.key_dim;
            let k_raw = matmul(1, k_w, &unrotated, 1);
            let mut index_key = norm(config, &k_raw, k_norm);
            rope_apply(&mut index_key[kd - rd..], &freqs, rot_pos, false);
            if packed {
                round4p(&mut index_key);
            }

            let mut cell = unrotated.clone();
            rope_apply(&mut cell[hd - rd..], &freqs, rot_pos, false);
            if packed {
                round4(&mut cell);
            }
            state.layers[layer].index_keys.extend_from_slice(&index_key);
            state.layers[layer].compressed.extend_from_slice(&cell);
            latent = Some(unrotated);
            cell_stage = Some(cell);
            index_stage = Some(index_key);
        }
    }

    let src = kind.kv_source.filter(|_| ratio > 0);
    let mut index_query = None;
    let mut index_weights = None;
    let mut candidate_mask = None;
    let mut indexer_tie = false;
    let mut candidate_tie = false;
    let selected: Vec<usize> = match src {
        Some(source) => {
            let visible = (pos + 1) / ratio;
            let cells = state.layers[source].compressed.len() / hd;
            if selections.source_complete {
                assert!(
                    cells >= visible,
                    "the source layer has {cells} cells, fewer than the {visible} visible at {pos}"
                );
            } else {
                assert_eq!(
                    cells, visible,
                    "the source layer has one cell per visible group at {pos}"
                );
            }
            if config.is_indexer_source(layer) {
                let picked = if visible <= a.indexer.top_k {
                    (0..visible).collect::<Vec<_>>()
                } else {
                    let ix = lw.indexer.as_ref().expect("an indexer source has weights");
                    let nh = a.indexer.n_head;
                    let kd = a.indexer.key_dim;
                    let mut qi = matmul(1, &ix.q_b, &qr_in, 1);
                    for e in 0..nh {
                        rope_apply(&mut qi[e * kd + kd - rd..(e + 1) * kd], &freqs, pos, false);
                        if trained {
                            round4p(&mut qi[e * kd..(e + 1) * kd]);
                        }
                    }
                    let proj = matmul(1, &ix.proj, m, 1);
                    let wscale = 1.0 / ((kd * nh) as f64).sqrt();
                    let weights: Vec<f64> = proj.iter().map(|&v| f64::from(v) * wscale).collect();
                    let qw: Vec<Vec<f64>> =
                        (0..nh).map(|e| widen(&qi[e * kd..(e + 1) * kd])).collect();
                    let keys = &state.layers[source].index_keys;
                    let mut scores = vec![0.0f64; visible];
                    for (j, score) in scores.iter_mut().enumerate() {
                        let ik = &keys[j * kd..(j + 1) * kd];
                        for e in 0..nh {
                            let d = dot(&qw[e], ik);
                            if d > 0.0 {
                                *score += d * weights[e];
                            }
                        }
                    }
                    if layer == a.indexer.candidate_source_layer {
                        let (mask, tie) = candidate_blocks(
                            &scores,
                            a.indexer.candidate_top_k_blocks,
                            a.indexer.candidate_block_size,
                        );
                        candidate_tie = tie;
                        candidate_mask = Some(mask.clone());
                        selections.candidate = Some(mask);
                    } else if a.indexer.candidate_source_layer < layer {
                        let mask =
                            selections.candidate.as_ref().expect("the candidate source ran first");
                        assert_eq!(mask.len(), scores.len());
                        for (score, &keep) in scores.iter_mut().zip(mask) {
                            if !keep {
                                *score = f64::NEG_INFINITY;
                            }
                        }
                    }
                    index_query = Some(qi);
                    index_weights = Some(weights.iter().map(|&v| v as f32).collect());
                    let (chosen, tie) = pick_cells(&scores, a.indexer.top_k);
                    indexer_tie = tie;
                    chosen
                };
                selections.top_k[layer] = Some(picked.clone());
                picked
            } else {
                let picker = kind.indexer_source.expect("a compressed layer has an indexer source");
                selections.top_k[picker].clone().unwrap_or_else(|| {
                    panic!("the indexer source layer {picker} has not run before layer {layer}")
                })
            }
        }
        None => Vec::new(),
    };

    let window = &state.layers[layer].window;
    let window_rows = window.len() / hd;
    let cells = src.map_or(&[][..], |source| state.layers[source].compressed.as_slice());
    let scale = 1.0 / (hd as f64).sqrt();
    let mut heads = vec![0.0f32; a.q_dim()];
    for h in 0..a.n_head {
        let qh = &q[h * hd..(h + 1) * hd];
        let qw = widen(qh);
        let sink = f64::from(lw.attn_sinks[h]);
        let mut logits = Vec::with_capacity(window_rows + selected.len());
        let mut max = sink;
        for r in 0..window_rows {
            let key = &window[r * hd..(r + 1) * hd];
            let score = dot(&qw, key) * scale;
            logits.push(score);
            max = max.max(score);
        }
        for &index in &selected {
            let key = &cells[index * hd..(index + 1) * hd];
            let score = dot(&qw, key) * scale;
            logits.push(score);
            max = max.max(score);
        }
        let mut den = (sink - max).exp();
        let mut acc = vec![0.0f64; hd];
        for (i, &score) in logits.iter().enumerate() {
            let weight = (score - max).exp();
            den += weight;
            let key = if i < window_rows {
                &window[i * hd..(i + 1) * hd]
            } else {
                let index = selected[i - window_rows];
                &cells[index * hd..(index + 1) * hd]
            };
            for (acc, &v) in acc.iter_mut().zip(key) {
                *acc += weight * f64::from(v);
            }
        }
        let head = &mut heads[h * hd..(h + 1) * hd];
        for (out, &v) in head.iter_mut().zip(&acc) {
            *out = (v / den) as f32;
        }
        rope_apply(&mut head[hd - rd..], &freqs, pos, true);
    }
    if trained {
        round8(&mut heads);
    }

    let group_cols = a.group_cols();
    let mut joined = Vec::with_capacity(a.output_groups * a.output_lora_rank);
    for g in 0..a.output_groups {
        let w = lw.output_a.slice(g * a.output_lora_rank..(g + 1) * a.output_lora_rank);
        let part = matmul(1, &w, &heads[g * group_cols..(g + 1) * group_cols], 1);
        joined.extend_from_slice(&part);
    }
    if trained {
        round8(&mut joined);
    }
    let output = matmul(1, &lw.output_b, &joined, 1);

    AttentionStages {
        qr,
        q,
        kv,
        latent,
        cell: cell_stage,
        index_key: index_stage,
        selected,
        indexer_tie,
        candidate_tie,
        index_query,
        index_weights,
        candidate_mask,
        heads,
        output,
    }
}
