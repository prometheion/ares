//! `qwen4exp_run --divergence DIR`: what the format of the indexer's pooled keys changes at
//! depth (#333), and how many runs of blocks an exact pre-pass of the block scores would have to
//! score (the coarse index of #333).
//!
//! Each `--text-file` is a text of its own, read from cell 0 to each `--decode-at` depth in
//! turn. At each depth `--div-steps` steps of `--div-rows` rows read the text on (the rows are
//! the text's next tokens, so two runs see the same inputs whatever they pick), every row's
//! logits written to `DIR/NAME-DEPTH.logits` (f32, `n_vocab` a row), which `--compare A,B`
//! compares between two runs ([`compare`]). The steps are probed: in every attention layer, `--div-picks` of
//! their rows score their blocks on the host from the queries and pooled keys the probe shows,
//! once with the keys as shown and once with them rounded to f16, and select by the session's
//! rule; a line per layer and row goes to `DIR/NAME-DEPTH.picks`. After the last depth
//! `--generate` tokens are picked greedily into `DIR/NAME.greedy`.
//!
//! What a line of `.picks` holds, tab-separated: the layer, the row's cell, the blocks it sees,
//! the blocks selected (with f32 keys), how many of them the f16 keys do not select, the f32
//! ranks of the blocks they drop and of those they take instead (`-` for none), the largest
//! relative gap between the scores of a dropped and a taken block, and the coarse index's
//! counts: the runs of [`RUN`] blocks, those whose bound reaches T (the score of the last block
//! selected), and those whose bound reaches T' (the same score among the blocks of the
//! [`FIRST_RUNS`] runs of the highest bounds: what an exact pre-pass knows before it scans).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use ares_cuda::{IndexerShape, KeyFormat, SelectionRule};
use ares_model::qwen4exp::device::{IndexerOut, LayerOut, Probe};
use ares_quant::{f16_to_f32, f32_to_f16};

/// Blocks per run of the coarse index: a run keeps the per-value minimum and maximum of its
/// blocks' keys, 1/8 of their bytes.
pub const RUN: usize = 16;

/// The runs an exact pre-pass scores first, those of the highest bounds, to learn a threshold
/// (twice the runs a selection of 512 blocks needs).
pub const FIRST_RUNS: usize = 64;

/// What one row of one layer showed.
#[derive(Clone, Debug, PartialEq)]
pub struct RowPicks {
    pub blocks: usize,
    pub selected: usize,
    /// The blocks the f16 keys drop, and those they take instead, by their f32 rank (0 the
    /// best).
    pub dropped: Vec<usize>,
    pub taken: Vec<usize>,
    /// The largest relative gap of the f32 scores of a dropped and a taken block.
    pub gap: f64,
    /// Whether the selected cells differ at all (the last block taken may give only its first
    /// cells: two equal sets of blocks can differ in which one that is).
    pub changed: bool,
    pub runs: usize,
    pub reach: usize,
    pub reach_first: usize,
}

/// The score of a block for a row's queries (`heads` heads of `key.len()` values one after the
/// other): `sum_h max(0, q_h . key)`, each dot product summed in f64 as the reference's
/// `block_score` does.
pub fn score(queries: &[f32], key: &[f32]) -> f64 {
    queries
        .chunks_exact(key.len())
        .map(|q| q.iter().zip(key).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>())
        .map(|d| d.max(0.0))
        .sum()
}

/// The blocks a row selects from `scores` (higher first, the lower index first among equals)
/// and how many cells the last of them gives: [`SelectionRule::CellBudget`] takes blocks until
/// `budget` cells, [`SelectionRule::WholeBlocks`] `top_k / block` whole blocks.
pub fn select(
    scores: &[f64],
    rule: SelectionRule,
    shape: &IndexerShape,
    tail: usize,
) -> (Vec<u32>, usize) {
    let block = shape.block as usize;
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    let budget = match rule {
        SelectionRule::CellBudget => shape.dense_limit() as usize - tail,
        SelectionRule::WholeBlocks => shape.top_k as usize,
    };
    let count = budget.div_ceil(block).min(order.len());
    let last = if count * block > budget { budget - (count - 1) * block } else { block };
    order.truncate(count);
    (order, last)
}

/// The coarse index's bound of a run of keys for a row's queries: `sum_h max(0, sum_d max(q_d
/// min_d, q_d max_d))`, no smaller than the score of any key of the run.
pub fn run_bound(queries: &[f32], low: &[f32], high: &[f32]) -> f64 {
    queries
        .chunks_exact(low.len())
        .map(|q| {
            q.iter()
                .zip(low.iter().zip(high))
                .map(|(q, (l, h))| {
                    let q = f64::from(*q);
                    (q * f64::from(*l)).max(q * f64::from(*h))
                })
                .sum::<f64>()
        })
        .map(|d| d.max(0.0))
        .sum()
}

/// The per-value minimum and maximum of the keys of every run of [`RUN`] blocks (`dim` values
/// a key): the coarse index of a layer.
pub fn runs_of(keys: &[f32], dim: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    keys.chunks(RUN * dim)
        .map(|run| {
            let (mut low, mut high) = (vec![f32::INFINITY; dim], vec![f32::NEG_INFINITY; dim]);
            for key in run.chunks_exact(dim) {
                for d in 0..dim {
                    low[d] = low[d].min(key[d]);
                    high[d] = high[d].max(key[d]);
                }
            }
            (low, high)
        })
        .collect()
}

/// One row of one layer: its blocks scored with `keys` (`blocks` of them, as the pool keeps
/// them) and with `half` (the same rounded to f16), both selected, and the coarse index's
/// counts from `runs` ([`runs_of`] over `keys`).
#[allow(clippy::too_many_arguments)]
pub fn row_picks(
    queries: &[f32],
    keys: &[f32],
    half: &[f32],
    runs: &[(Vec<f32>, Vec<f32>)],
    blocks: usize,
    tail: usize,
    rule: SelectionRule,
    shape: &IndexerShape,
) -> RowPicks {
    let dim = shape.key_dim as usize;
    let full: Vec<f64> =
        keys[..blocks * dim].chunks_exact(dim).map(|k| score(queries, k)).collect();
    let rounded: Vec<f64> =
        half[..blocks * dim].chunks_exact(dim).map(|k| score(queries, k)).collect();
    let (ours, last) = select(&full, rule, shape, tail);
    let (theirs, their_last) = select(&rounded, rule, shape, tail);
    let mut rank = vec![0usize; blocks];
    {
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_by(|&a, &b| full[b].total_cmp(&full[a]));
        for (r, j) in order.into_iter().enumerate() {
            rank[j] = r;
        }
    }
    let mut a: Vec<u32> = ours.clone();
    let mut b: Vec<u32> = theirs.clone();
    a.sort_unstable();
    b.sort_unstable();
    let dropped: Vec<u32> = a.iter().copied().filter(|j| b.binary_search(j).is_err()).collect();
    let taken: Vec<u32> = b.iter().copied().filter(|j| a.binary_search(j).is_err()).collect();
    let gap = dropped
        .iter()
        .flat_map(|&d| taken.iter().map(move |&t| (d, t)))
        .map(|(d, t)| {
            let (x, y) = (full[d as usize], full[t as usize]);
            (x - y).abs() / x.abs().max(y.abs()).max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max);
    let partial_moved = last < shape.block as usize && ours.last() != theirs.last();
    let changed = !dropped.is_empty() || partial_moved || last != their_last;
    // The coarse index: T is the score of the last block selected.
    let threshold = ours.last().map_or(f64::INFINITY, |&j| full[j as usize]);
    let bounds: Vec<f64> = runs.iter().map(|(low, high)| run_bound(queries, low, high)).collect();
    let reach = bounds.iter().filter(|b| **b >= threshold).count();
    let mut by_bound: Vec<usize> = (0..runs.len()).collect();
    by_bound.sort_by(|&x, &y| bounds[y].total_cmp(&bounds[x]));
    let mut first: Vec<f64> = by_bound
        .iter()
        .take(FIRST_RUNS)
        .flat_map(|&r| (r * RUN..((r + 1) * RUN).min(blocks)).map(|j| full[j]))
        .collect();
    first.sort_by(|x, y| y.total_cmp(x));
    let first_threshold = first.get(ours.len().saturating_sub(1)).copied().unwrap_or(f64::MIN);
    let reach_first = bounds.iter().filter(|b| **b >= first_threshold).count();
    RowPicks {
        blocks,
        selected: ours.len(),
        dropped: dropped.iter().map(|&j| rank[j as usize]).collect(),
        taken: taken.iter().map(|&j| rank[j as usize]).collect(),
        gap,
        changed,
        runs: runs.len(),
        reach,
        reach_first,
    }
}

/// The probe of a step of `--divergence`: per attention layer, the picks of every `stride`-th
/// row of the step (rows at cells `pos0 ..`) into `out`.
pub struct Picks<'a> {
    pub pos0: usize,
    pub stride: usize,
    pub rule: SelectionRule,
    pub out: &'a mut BufWriter<File>,
    /// Over the step: rows, rows whose cells changed, and the sums of the coarse counts.
    pub rows: usize,
    pub changed: usize,
    pub runs: usize,
    pub reach: usize,
    pub reach_first: usize,
    pub error: Option<std::io::Error>,
}

impl Picks<'_> {
    fn layer(&mut self, layer: usize, shown: &IndexerOut) -> std::io::Result<()> {
        if shown.format != KeyFormat::F32 {
            // Rounding f16 keys to f16 changes nothing: only a run with f32 keys compares.
            return Ok(());
        }
        let shape = shown.shape;
        let (heads, dim, block) =
            (shape.n_head as usize, shape.key_dim as usize, shape.block as usize);
        let half: Vec<f32> = shown.keys.iter().map(|v| f16_to_f32(f32_to_f16(*v))).collect();
        let runs = runs_of(&shown.keys, dim);
        let n_rows = shown.queries.len() / (heads * dim);
        let rows: Vec<usize> = (0..n_rows)
            .step_by(self.stride.max(1))
            .filter(|row| self.pos0 + row + 1 > shape.dense_limit() as usize)
            .collect();
        let rule = self.rule;
        let results: Vec<(usize, RowPicks)> = std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .iter()
                .map(|&row| {
                    let (half, runs) = (&half, &runs);
                    let queries = &shown.queries[row * heads * dim..][..heads * dim];
                    let n = self.pos0 + row + 1;
                    scope.spawn(move || {
                        let (blocks, tail) = (n / block, n % block);
                        // A run's bound covers only the blocks the row sees.
                        let seen = &runs[..blocks.div_ceil(RUN)];
                        let picks =
                            row_picks(queries, &shown.keys, half, seen, blocks, tail, rule, &shape);
                        (n - 1, picks)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("a row's analysis")).collect()
        });
        let list = |v: &[usize]| match v {
            [] => "-".to_owned(),
            v => v.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
        };
        for (cell, p) in results {
            writeln!(
                self.out,
                "{layer}\t{cell}\t{}\t{}\t{}\t{}\t{}\t{:.3e}\t{}\t{}\t{}",
                p.blocks,
                p.selected,
                p.dropped.len(),
                list(&p.dropped),
                list(&p.taken),
                p.gap,
                p.runs,
                p.reach,
                p.reach_first,
            )?;
            self.rows += 1;
            self.changed += usize::from(p.changed);
            self.runs += p.runs;
            self.reach += p.reach;
            self.reach_first += p.reach_first;
        }
        Ok(())
    }
}

impl Probe for Picks<'_> {
    fn before(&mut self, _layer: usize) -> Option<Vec<f32>> {
        None
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        if let Some(shown) = &out.indexer
            && let Err(e) = self.layer(layer, shown)
        {
            self.error.get_or_insert(e);
        }
    }

    fn indexer_slot(&self) -> Option<u32> {
        Some(0)
    }
}

/// The file of `DIR/NAME-DEPTH.EXT`, `NAME` the text file's stem.
pub fn out_path(dir: &str, text: &str, depth: Option<usize>, ext: &str) -> PathBuf {
    let stem = Path::new(text).file_stem().map_or("text".into(), |s| s.to_string_lossy());
    match depth {
        Some(d) => Path::new(dir).join(format!("{stem}-{d}.{ext}")),
        None => Path::new(dir).join(format!("{stem}.{ext}")),
    }
}

/// How the logits of one run's rows differ from another's, row by row.
#[derive(Clone, Debug, Default)]
pub struct LogitStats {
    pub rows: usize,
    /// KL(p || q) of every row, p the first run's next-token distribution.
    pub kl: Vec<f64>,
    /// Rows whose most likely token is the same, and the first that differs.
    pub same_top: usize,
    pub first_other_top: Option<usize>,
    /// The negative log-likelihood of each row's next token of the text, in either run (empty
    /// without the text).
    pub nll: Vec<(f64, f64)>,
}

/// The softmax of `logits` in f64, as logarithms.
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (f64::from(l) - max).exp()).sum();
    let log_sum = sum.ln() + max;
    logits.iter().map(|&l| f64::from(l) - log_sum).collect()
}

/// KL(p || q) of the distributions whose logarithms are `p` and `q`.
pub fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| a.exp() * (a - b)).sum::<f64>().max(0.0)
}

/// The first index of the largest value (the pick).
pub fn top(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best
}

/// Compares two files of logits of `n_vocab` f32 a row, row by row; `targets`, where given,
/// are the text's next tokens of the rows.
pub fn compare_logits(
    a: &Path,
    b: &Path,
    n_vocab: usize,
    targets: Option<&[u32]>,
) -> std::io::Result<LogitStats> {
    let read = |p: &Path| -> std::io::Result<Vec<f32>> {
        let bytes = std::fs::read(p)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    };
    let (x, y) = (read(a)?, read(b)?);
    let mut stats = LogitStats::default();
    for (i, (p, q)) in x.chunks_exact(n_vocab).zip(y.chunks_exact(n_vocab)).enumerate() {
        stats.rows += 1;
        let (lp, lq) = (log_softmax(p), log_softmax(q));
        stats.kl.push(kl(&lp, &lq));
        if let Some(&t) = targets.and_then(|t| t.get(i)) {
            stats.nll.push((-lp[t as usize], -lq[t as usize]));
        }
        if top(p) == top(q) {
            stats.same_top += 1;
        } else {
            stats.first_other_top.get_or_insert(i);
        }
    }
    Ok(stats)
}

/// The lines of a `.picks` file, summed: rows, rows with a block swapped, swapped blocks, the
/// farthest a swapped block's f32 rank lies from the edge of the selection, the largest
/// relative gap of a swap, and the coarse index's shares of runs per row.
#[derive(Clone, Debug, Default)]
pub struct PickStats {
    pub rows: usize,
    /// Rows with a whole block swapped (a line does not say which rows only had the cells of
    /// the last, partly taken block change: the run's log counts those too).
    pub swapped_rows: usize,
    pub swapped: usize,
    pub farthest: usize,
    pub gap: f64,
    pub reach: Vec<f64>,
    pub reach_first: Vec<f64>,
}

/// Reads a `.picks` file (see the module's documentation).
pub fn summarize_picks(path: &Path) -> std::io::Result<PickStats> {
    let text = std::fs::read_to_string(path)?;
    let mut s = PickStats::default();
    let bad = |line: &str| std::io::Error::other(format!("{}: {line:?}", path.display()));
    for line in text.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 11 {
            return Err(bad(line));
        }
        let num = |i: usize| f[i].parse::<f64>().map_err(|_| bad(line));
        let ranks =
            |i: usize| -> Vec<usize> { f[i].split(',').filter_map(|r| r.parse().ok()).collect() };
        let selected = num(3)? as usize;
        let (dropped, taken) = (ranks(5), ranks(6));
        s.rows += 1;
        s.swapped_rows += usize::from(!dropped.is_empty());
        s.swapped += dropped.len();
        for r in dropped.iter().chain(&taken) {
            // The edge lies between ranks selected - 1 (the last taken) and selected.
            let distance = if *r < selected { selected - 1 - r } else { r - selected };
            s.farthest = s.farthest.max(distance);
        }
        s.gap = s.gap.max(num(7)?);
        let runs = num(8)?.max(1.0);
        s.reach.push(num(9)? / runs);
        s.reach_first.push(num(10)? / runs);
    }
    Ok(s)
}

/// The value below which a share `p` of `values` lies.
pub fn quantile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// The text's next tokens of a file's rows: `(stem, depth, rows)` to the tokens, where the text
/// is known.
pub type Targets<'a> = dyn Fn(&str, usize, usize) -> Option<Vec<u32>> + 'a;

/// `--compare A,B`: the logits and greedy tokens of two `--divergence` directories against
/// each other, and the picks and coarse counts of each, as lines of text. `targets(stem, depth,
/// rows)` gives the text's next tokens of a file's rows, where the text is known: the
/// negative log-likelihood of each run is added.
pub fn compare(a: &str, b: &str, n_vocab: usize, targets: &Targets<'_>) -> std::io::Result<String> {
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(a)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "logits" || x == "greedy"))
        .collect();
    names.sort();
    for path in names {
        let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let other = Path::new(b).join(&name);
        if !other.exists() {
            continue;
        }
        if path.extension().is_some_and(|x| x == "greedy") {
            let ids = |p: &Path| -> std::io::Result<Vec<String>> {
                Ok(std::fs::read_to_string(p)?.lines().map(str::to_owned).collect())
            };
            let (x, y) = (ids(&path)?, ids(&other)?);
            let first = x.iter().zip(&y).position(|(p, q)| p != q);
            let _ = writeln!(
                out,
                "{name}: {} and {} tokens, {}",
                x.len(),
                y.len(),
                first.map_or("the same".to_owned(), |i| format!("first different at {i}"))
            );
            continue;
        }
        let rows = std::fs::metadata(&path)?.len() as usize / (4 * n_vocab);
        let wanted = name
            .strip_suffix(".logits")
            .and_then(|n| n.rsplit_once('-'))
            .and_then(|(stem, depth)| Some((stem, depth.parse::<usize>().ok()?)))
            .and_then(|(stem, depth)| targets(stem, depth, rows));
        let st = compare_logits(&path, &other, n_vocab, wanted.as_deref())?;
        let mean = st.kl.iter().sum::<f64>() / st.rows.max(1) as f64;
        let _ = writeln!(
            out,
            "{name}: {} rows, KL mean {mean:.3e} median {:.3e} p90 {:.3e} max {:.3e}; top-1 the \
             same in {} ({:.2} %), first other at row {}",
            st.rows,
            quantile(&st.kl, 0.5),
            quantile(&st.kl, 0.9),
            quantile(&st.kl, 1.0),
            st.same_top,
            100.0 * st.same_top as f64 / st.rows.max(1) as f64,
            st.first_other_top.map_or("-".to_owned(), |r| r.to_string()),
        );
        if !st.nll.is_empty() {
            let n = st.nll.len() as f64;
            let (na, nb) = st.nll.iter().fold((0.0, 0.0), |(x, y), (p, q)| (x + p, y + q));
            let diffs: Vec<f64> = st.nll.iter().map(|(p, q)| q - p).collect();
            let mean_diff = diffs.iter().sum::<f64>() / n;
            let var =
                diffs.iter().map(|d| (d - mean_diff).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
            let _ = writeln!(
                out,
                "  the text's next tokens: NLL {:.4} and {:.4} nats a token, the second less the \
                 first {mean_diff:+.4} +- {:.4} (standard error, {} rows)",
                na / n,
                nb / n,
                (var / n).sqrt(),
                st.nll.len(),
            );
        }
    }
    for dir in [a, b] {
        let mut picks: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "picks"))
            .collect();
        picks.sort();
        for path in picks {
            let s = summarize_picks(&path)?;
            if s.rows == 0 {
                continue;
            }
            let _ = writeln!(
                out,
                "{}: {} rows of layers, a whole block swapped in {} ({:.2} %), {} blocks swapped, the \
                 farthest {} ranks from the edge, the largest gap {:.2e}; runs reaching T median \
                 {:.2} % p90 {:.2} % max {:.2} %, reaching T' median {:.2} % p90 {:.2} % max \
                 {:.2} %",
                path.display(),
                s.rows,
                s.swapped_rows,
                100.0 * s.swapped_rows as f64 / s.rows as f64,
                s.swapped,
                s.farthest,
                s.gap,
                100.0 * quantile(&s.reach, 0.5),
                100.0 * quantile(&s.reach, 0.9),
                100.0 * quantile(&s.reach, 1.0),
                100.0 * quantile(&s.reach_first, 0.5),
                100.0 * quantile(&s.reach_first, 0.9),
                100.0 * quantile(&s.reach_first, 1.0),
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> IndexerShape {
        IndexerShape { n_head: 2, key_dim: 4, block: 4, top_k: 8, rope_dim: 4 }
    }

    /// A xorshift: the same seed, the same values in [-1, 1).
    fn values(n: usize, mut seed: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn kl_is_zero_for_equal_rows_and_grows_with_the_difference() {
        let p = log_softmax(&[1.0, 2.0, 3.0]);
        assert!(kl(&p, &p).abs() < 1e-15);
        // Equal logits up to a constant are the same distribution.
        assert!(kl(&p, &log_softmax(&[11.0, 12.0, 13.0])) < 1e-12);
        let near = kl(&p, &log_softmax(&[1.0, 2.0, 3.01]));
        let far = kl(&p, &log_softmax(&[1.0, 2.0, 3.5]));
        assert!(near > 0.0 && far > 10.0 * near, "{near} {far}");
        assert_eq!(top(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn a_picks_line_is_read_back() {
        let dir = std::env::temp_dir().join(format!("keys-picks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t-100.picks");
        std::fs::write(
            &path,
            "3\t99\t24\t3\t0\t-\t-\t0.000e0\t2\t1\t2\n\
             3\t100\t25\t3\t1\t2\t3\t1.0e-6\t2\t2\t2\n",
        )
        .unwrap();
        let s = summarize_picks(&path).unwrap();
        assert_eq!((s.rows, s.swapped_rows, s.swapped, s.farthest), (2, 1, 1, 0));
        assert_eq!(s.reach, vec![0.5, 1.0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_runs_bound_is_no_smaller_than_any_score_of_its_blocks() {
        let dim = 4;
        let keys = values(40 * dim, 3);
        let runs = runs_of(&keys, dim);
        assert_eq!(runs.len(), 3, "40 blocks in runs of 16");
        for seed in 1..50 {
            let q = values(2 * dim, seed);
            for (r, (low, high)) in runs.iter().enumerate() {
                let bound = run_bound(&q, low, high);
                for key in keys.chunks_exact(dim).skip(r * RUN).take(RUN) {
                    assert!(score(&q, key) <= bound + 1e-12);
                }
            }
        }
    }

    #[test]
    fn the_cell_budget_takes_blocks_until_its_cells_and_the_last_may_give_part() {
        let s = shape();
        // dense limit 11: with a tail of 1 cell, 10 cells = two blocks and half a block.
        let scores = [0.5, 3.0, 1.0, 3.0, 2.0];
        let (blocks, last) = select(&scores, SelectionRule::CellBudget, &s, 1);
        assert_eq!(blocks, vec![1, 3, 4], "equal scores by the lower index first");
        assert_eq!(last, 2);
        let (blocks, last) = select(&scores, SelectionRule::WholeBlocks, &s, 1);
        assert_eq!((blocks, last), (vec![1, 3], 4));
    }

    #[test]
    fn keys_that_round_alike_change_nothing_and_a_near_tie_flips_at_the_edge() {
        let s = shape();
        let dim = 4;
        let q = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // Block scores 5, 4, 3, 3 + 1e-6, 1: the third and fourth are a near tie that f16
        // rounding of the fourth's key makes a tie, which the lower index wins. With a tail of
        // 3 cells the budget is 8 cells, two blocks (dense limit 11): no edge there. With no
        // tail, 11 cells: a third block gives three cells, and which of the two it is changes
        // (the fourth, rank 2 with f32 keys, gives way to the third, rank 3).
        let mut keys = Vec::new();
        for v in [5.0f32, 4.0, 3.0, 3.0 + 1e-6, 1.0] {
            keys.extend([v, 0.0, 0.0, 0.0]);
        }
        let half: Vec<f32> = keys.iter().map(|v| f16_to_f32(f32_to_f16(*v))).collect();
        let runs = runs_of(&keys, dim);
        let p = row_picks(&q, &keys, &half, &runs, 5, 3, SelectionRule::CellBudget, &s);
        assert!(!p.changed && p.dropped.is_empty(), "{p:?}");
        let p = row_picks(&q, &keys, &half, &runs, 5, 0, SelectionRule::CellBudget, &s);
        assert!(p.changed, "{p:?}");
        assert_eq!((p.dropped.clone(), p.taken.clone()), (vec![2], vec![3]));
        assert!(p.gap < 1e-6, "{p:?}");
        // One run of five blocks, its bound the best block's: it reaches every threshold.
        assert_eq!((p.runs, p.reach, p.reach_first), (1, 1, 1));
    }
}
