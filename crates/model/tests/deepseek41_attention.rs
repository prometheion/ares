//! The attention block of the `deepseek41` CPU reference on the made-up
//! model: queries, the one latent K/V, the sliding window, the compressed
//! cache and its shared source layers, and the grouped output, against a
//! plainly written calculation.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::pieces::{round4, round4p, round8};
use ares_model::deepseek41::reference::{
    Rounding, RowSelections, SequenceState, attention_block, candidate_blocks, pick_cells,
};
use ares_model::deepseek41::synthetic::Synthetic;
use ares_model::deepseek41::weights::Matrix;
use ares_model::deepseek41::{Config, Weights};

fn open(name: &str, seed: u64) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("deepseek41-attention-{name}.gguf"));
    std::fs::write(&path, Synthetic::tiny(seed).bytes()).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn load(gguf: &Gguf) -> (Config, Weights<'_>) {
    let config = Config::from_gguf(gguf).expect("config");
    let weights = Weights::load(gguf, &config).expect("weights");
    (config, weights)
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = f64::from(g - w).abs();
        let limit = 2e-4 * f64::from(w.abs()).max(1.0);
        assert!(diff <= limit, "{what}[{i}]: {g} against {w}");
    }
}

fn plain_matvec(w: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.cols(), x.len());
    let data = w.decode();
    let mut out = vec![0.0f32; w.rows()];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (i, &x) in x.iter().enumerate() {
            sum += f64::from(data[r * w.cols() + i]) * f64::from(x);
        }
        *o = sum as f32;
    }
    out
}

fn plain_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| (f64::from(v) * scale * f64::from(w)) as f32).collect()
}

fn plain_frequencies(
    dim: usize,
    original_context: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    let base32 = base as f32;
    let dim32 = dim as f32;
    let mut freqs: Vec<f32> =
        (0..dim / 2).map(|i| 1.0f32 / base32.powf((2 * i) as f32 / dim32)).collect();
    if original_context > 0 {
        let corrected = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected(beta_fast).floor().max(0.0) as f32;
        let high = corrected(beta_slow).ceil().min((dim - 1) as f64) as f32;
        let den = (high - low).max(1e-3);
        let factor32 = factor as f32;
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0f32 - ramp;
            *f = *f / factor32 * (1.0f32 - smooth) + *f * smooth;
        }
    }
    freqs
}

fn plain_rope(x: &mut [f32], freqs: &[f32], pos: usize, inverse: bool) {
    assert_eq!(x.len(), 2 * freqs.len());
    let pos = pos as f32;
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos * freq;
        let (sin, cos) = angle.sin_cos();
        let sin = if inverse { -sin } else { sin };
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * cos - x1 * sin;
        x[2 * i + 1] = x0 * sin + x1 * cos;
    }
}

#[derive(Clone, Default)]
struct PlainLayer {
    window: Vec<Vec<f32>>,
    pending: Vec<Vec<f32>>,
    cells: Vec<Vec<f32>>,
    index_keys: Vec<Vec<f32>>,
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn plain_pick(scores: &[f64], top_k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut chosen = order[..top_k.min(scores.len())].to_vec();
    chosen.sort_unstable();
    chosen
}

fn plain_blocks(scores: &[f64], topk_blocks: usize, block_size: usize) -> Vec<bool> {
    let width = scores.len();
    if width == 0 {
        return Vec::new();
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
    let mut keep = vec![false; width];
    for b in order.into_iter().take(topk_blocks.min(blocks)) {
        if best[b] > f64::NEG_INFINITY {
            let end = ((b + 1) * block_size).min(width);
            for v in &mut keep[b * block_size..end] {
                *v = true;
            }
        }
    }
    keep
}

type PlainRows = Vec<Vec<Vec<f32>>>;
type PlainPicks = Vec<Vec<Vec<usize>>>;

/// The attention block of every layer over `positions` tokens, written
/// plainly with decoded matrices, sequential `f64` sums and its own indexer
/// selection. `inputs[pos][layer]` is the attention's normed input. Returns
/// the outputs and the selected compressed cells of every row and layer.
fn plain_attention(
    config: &Config,
    weights: &Weights<'_>,
    inputs: &[Vec<Vec<f32>>],
    rounding: Rounding,
) -> (PlainRows, PlainPicks) {
    let trained = rounding == Rounding::AsTrained;
    let packed = rounding != Rounding::Plain;
    let a = &config.attention;
    let eps = config.rms_eps;
    let hd = a.head_dim;
    let rd = a.rope_dim;
    let q_dim = a.q_dim();
    let scale = 1.0 / (hd as f64).sqrt();
    let freqs_window = plain_frequencies(
        rd,
        0,
        f64::from(a.rope_freq_base),
        f64::from(a.rope_scaling.factor),
        f64::from(a.rope_scaling.beta_fast),
        f64::from(a.rope_scaling.beta_slow),
    );
    let freqs_comp = plain_frequencies(
        rd,
        a.rope_scaling.original_context,
        f64::from(a.compressed_rope_freq_base),
        f64::from(a.rope_scaling.factor),
        f64::from(a.rope_scaling.beta_fast),
        f64::from(a.rope_scaling.beta_slow),
    );
    let mut states = vec![PlainLayer::default(); config.n_layer];
    let mut out = vec![vec![Vec::new(); config.n_layer]; inputs.len()];
    let mut selected_out = vec![vec![Vec::new(); config.n_layer]; inputs.len()];
    for (pos, row_inputs) in inputs.iter().enumerate() {
        let mut row_topk: Vec<Option<Vec<usize>>> = vec![None; config.n_layer];
        let mut row_candidate: Option<Vec<bool>> = None;
        for layer in 0..config.n_layer {
            let lw = &weights.layers[layer];
            let kind = &config.layers[layer];
            let ratio = kind.compression;
            let freqs = if ratio > 0 { &freqs_comp } else { &freqs_window };
            let m = &row_inputs[layer];
            let mut m_in = m.clone();
            if trained {
                round8(&mut m_in);
            }

            let qr = plain_norm(&plain_matvec(&lw.q_a, &m_in), &lw.q_a_norm, eps);
            let mut qr_in = qr.clone();
            if trained {
                round8(&mut qr_in);
            }
            let mut q = plain_matvec(&lw.q_b, &qr_in);
            for h in 0..a.n_head {
                plain_rope(&mut q[h * hd + hd - rd..(h + 1) * hd], freqs, pos, false);
            }
            let mut kv = plain_norm(&plain_matvec(&lw.kv, &m_in), &lw.kv_a_norm, eps);
            plain_rope(&mut kv[hd - rd..], freqs, pos, false);
            if packed {
                round8(&mut kv);
            }
            states[layer].window.push(kv);

            if ratio > 0 && kind.kv_source == Some(layer) {
                let comp = lw.compressor.as_ref().expect("a source has a compressor");
                let latent = if ratio == 1 {
                    Some(plain_norm(&plain_matvec(&comp.kv, m), &comp.norm, eps))
                } else {
                    states[layer].pending.push(m.clone());
                    if states[layer].pending.len() == ratio {
                        let pending = std::mem::take(&mut states[layer].pending);
                        let vs: Vec<Vec<f32>> =
                            pending.iter().map(|x| plain_matvec(&comp.kv, x)).collect();
                        let gate_w = comp.gate.as_ref().expect("ratio above 1 has a gate");
                        let gs: Vec<Vec<f32>> =
                            pending.iter().map(|x| plain_matvec(gate_w, x)).collect();
                        let mut pooled = vec![0.0f32; hd];
                        for (d, o) in pooled.iter_mut().enumerate() {
                            let max = gs
                                .iter()
                                .map(|g| f64::from(g[d]))
                                .fold(f64::NEG_INFINITY, f64::max);
                            let exps: Vec<f64> =
                                gs.iter().map(|g| (f64::from(g[d]) - max).exp()).collect();
                            let sum: f64 = exps.iter().sum();
                            let acc: f64 =
                                vs.iter().zip(&exps).map(|(v, &e)| e * f64::from(v[d])).sum();
                            *o = (acc / sum) as f32;
                        }
                        Some(plain_norm(&pooled, &comp.norm, eps))
                    } else {
                        None
                    }
                };
                if let Some(latent) = latent {
                    let rot_pos = (pos / ratio) * ratio;
                    let ix = lw.indexer.as_ref().expect("a K/V source is an indexer source");
                    let k_w = ix.k.as_ref().expect("a K/V source owns the index keys");
                    let k_norm = ix.k_norm.as_ref().expect("a K/V source owns the index keys");
                    let kd = a.indexer.key_dim;
                    let mut k = plain_norm(&plain_matvec(k_w, &latent), k_norm, eps);
                    plain_rope(&mut k[kd - rd..], &freqs_comp, rot_pos, false);
                    if packed {
                        round4p(&mut k);
                    }
                    states[layer].index_keys.push(k);
                    let mut cell = latent;
                    plain_rope(&mut cell[hd - rd..], &freqs_comp, rot_pos, false);
                    if packed {
                        round4(&mut cell);
                    }
                    states[layer].cells.push(cell);
                }
            }

            let selected: Vec<Vec<f32>> = if let Some(src) = kind.kv_source.filter(|_| ratio > 0) {
                let visible = (pos + 1).checked_div(ratio).unwrap_or(0);
                assert_eq!(states[src].cells.len(), visible);
                let indices = if config.is_indexer_source(layer) {
                    if visible <= a.indexer.top_k {
                        (0..visible).collect::<Vec<_>>()
                    } else {
                        let ix = lw.indexer.as_ref().expect("an indexer source has weights");
                        let nh = a.indexer.n_head;
                        let kd = a.indexer.key_dim;
                        let mut qi = plain_matvec(&ix.q_b, &qr_in);
                        for e in 0..nh {
                            plain_rope(
                                &mut qi[e * kd + kd - rd..(e + 1) * kd],
                                &freqs_comp,
                                pos,
                                false,
                            );
                            if trained {
                                round4p(&mut qi[e * kd..(e + 1) * kd]);
                            }
                        }
                        let w_raw = plain_matvec(&ix.proj, m);
                        let wscale = 1.0 / ((kd * nh) as f64).sqrt();
                        let weights: Vec<f64> =
                            w_raw.iter().map(|&v| f64::from(v) * wscale).collect();
                        let keys = &states[src].index_keys;
                        let mut scores = vec![0.0f64; visible];
                        for (j, score) in scores.iter_mut().enumerate() {
                            let ik = &keys[j];
                            for e in 0..nh {
                                let d = dot_f64(&qi[e * kd..(e + 1) * kd], ik);
                                if d > 0.0 {
                                    *score += d * weights[e];
                                }
                            }
                        }
                        if layer == a.indexer.candidate_source_layer {
                            let mask = plain_blocks(
                                &scores,
                                a.indexer.candidate_top_k_blocks,
                                a.indexer.candidate_block_size,
                            );
                            row_candidate = Some(mask);
                        } else if a.indexer.candidate_source_layer < layer {
                            let mask = row_candidate.as_ref().expect("the candidate source ran");
                            assert_eq!(mask.len(), scores.len());
                            for (score, &keep) in scores.iter_mut().zip(mask) {
                                if !keep {
                                    *score = f64::NEG_INFINITY;
                                }
                            }
                        }
                        plain_pick(&scores, a.indexer.top_k)
                    }
                } else {
                    let picker =
                        kind.indexer_source.expect("a compressed layer has an indexer source");
                    row_topk[picker].clone().expect("the indexer source ran in this row")
                };
                if config.is_indexer_source(layer) {
                    row_topk[layer] = Some(indices.clone());
                }
                selected_out[pos][layer] = indices.clone();
                indices.iter().map(|&j| states[src].cells[j].clone()).collect()
            } else {
                Vec::new()
            };
            let window = &states[layer].window;
            let window_rows = window.len().min(a.sliding_window);
            let window = &window[window.len() - window_rows..];

            let mut o = vec![0.0f32; q_dim];
            for h in 0..a.n_head {
                let qh = &q[h * hd..(h + 1) * hd];
                let sink = f64::from(lw.attn_sinks[h]);
                let mut max = sink;
                for key in window.iter().chain(selected.iter()) {
                    max = max.max(dot_f64(qh, key) * scale);
                }
                let mut den = (sink - max).exp();
                let mut acc = vec![0.0f64; hd];
                for key in window.iter().chain(selected.iter()) {
                    let score = dot_f64(qh, key) * scale;
                    let weight = (score - max).exp();
                    den += weight;
                    for (d, &v) in key.iter().enumerate() {
                        acc[d] += weight * f64::from(v);
                    }
                }
                for (d, &v) in acc.iter().enumerate() {
                    o[h * hd + d] = (v / den) as f32;
                }
                plain_rope(&mut o[h * hd + hd - rd..(h + 1) * hd], freqs, pos, true);
            }
            if trained {
                round8(&mut o);
            }
            let group_cols = a.group_cols();
            let oa = lw.output_a.decode();
            let mut joined = Vec::with_capacity(a.output_groups * a.output_lora_rank);
            for g in 0..a.output_groups {
                let input = &o[g * group_cols..(g + 1) * group_cols];
                for r in 0..a.output_lora_rank {
                    let row = g * a.output_lora_rank + r;
                    let mut sum = 0.0f64;
                    for (i, &x) in input.iter().enumerate() {
                        sum += f64::from(oa[row * group_cols + i]) * f64::from(x);
                    }
                    joined.push(sum as f32);
                }
            }
            if trained {
                round8(&mut joined);
            }
            out[pos][layer] = plain_matvec(&lw.output_b, &joined);
        }
        for state in &mut states {
            if state.window.len() > a.sliding_window {
                let drop = state.window.len() - a.sliding_window;
                state.window.drain(0..drop);
            }
        }
    }
    (out, selected_out)
}

fn inputs(config: &Config, tokens: usize) -> Vec<Vec<Vec<f32>>> {
    (0..tokens)
        .map(|pos| {
            (0..config.n_layer)
                .map(|layer| {
                    (0..config.n_embd)
                        .map(|i| (((pos * 13 + layer * 7 + i * 3) % 29) as f32 - 14.0) * 0.03)
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_attention_below_the_indexer_limit_matches_a_plain_calculation() {
    let gguf = open("below", 1);
    let (config, weights) = load(&gguf);
    let n_tokens = 16;
    let inputs = inputs(&config, n_tokens);
    let (want, want_selected) = plain_attention(&config, &weights, &inputs, Rounding::Plain);
    let mut state = SequenceState::new(&config);
    for (pos, row_inputs) in inputs.iter().enumerate() {
        let mut selections = RowSelections::new(&config);
        for layer in 0..config.n_layer {
            let stages = attention_block(
                &config,
                &weights,
                layer,
                &mut state,
                pos,
                &row_inputs[layer],
                &mut selections,
            );
            close(&stages.output, &want[pos][layer], &format!("pos {pos} layer {layer}"));
            assert_eq!(stages.selected, want_selected[pos][layer], "pos {pos} layer {layer}");
        }
    }
}

#[test]
fn the_two_choices_break_ties_by_the_lower_index_and_say_when_they_did() {
    let scores = [1.0, 5.0, 5.0, 2.0, -3.0];
    assert_eq!(pick_cells(&scores, 3), (vec![1, 2, 3], false));
    assert_eq!(pick_cells(&scores, 2), (vec![1, 2], false));
    assert_eq!(pick_cells(&scores, 1), (vec![1], true));
    assert_eq!(pick_cells(&scores, 9), (vec![0, 1, 2, 3, 4], false));
    assert_eq!(pick_cells(&[2.0; 4], 2), (vec![0, 1], true));
    assert_eq!(pick_cells(&[3.0, 2.0, 1.0], 1), (vec![0], false));

    let blocks = [5.0, 0.0, 5.0, 0.0, 1.0, 1.0];
    assert_eq!(candidate_blocks(&blocks, 2, 2), (vec![true, true, false, false, true, true], true));
    assert_eq!(candidate_blocks(&blocks, 5, 2), (vec![true; 6], false));
    assert_eq!(
        candidate_blocks(&[10.0, 0.0, 9.0, 0.0, 1.0, 0.0], 1, 2),
        (vec![false, false, false, false, true, true], false)
    );
    // Two blocks tie at the border for the second pick: lower block wins and
    // the choice says so.
    let tied_blocks = [5.0, 0.0, 5.0, 0.0, 9.0, 0.0];
    assert_eq!(
        candidate_blocks(&tied_blocks, 2, 2),
        (vec![true, true, false, false, true, true], true)
    );
}

#[test]
fn the_attention_with_the_indexer_and_candidates_matches_a_plain_calculation() {
    let gguf = open("above", 2);
    let (config, weights) = load(&gguf);
    let n_tokens = 104;
    let inputs = inputs(&config, n_tokens);
    let (want, want_selected) = plain_attention(&config, &weights, &inputs, Rounding::Plain);
    let mut state = SequenceState::new(&config);
    let mut candidate_seen = false;
    for (pos, row_inputs) in inputs.iter().enumerate() {
        let mut selections = RowSelections::new(&config);
        for layer in 0..config.n_layer {
            let stages = attention_block(
                &config,
                &weights,
                layer,
                &mut state,
                pos,
                &row_inputs[layer],
                &mut selections,
            );
            close(&stages.output, &want[pos][layer], &format!("pos {pos} layer {layer}"));
            assert_eq!(stages.selected, want_selected[pos][layer], "pos {pos} layer {layer}");
            if pos + 1 == n_tokens && layer == config.attention.indexer.candidate_source_layer {
                let mask =
                    stages.candidate_mask.as_ref().expect("the candidate source picked blocks");
                assert_eq!(mask.len(), n_tokens);
                assert!(mask.iter().any(|&b| !b), "the candidate mask cut nothing");
                assert!(mask.iter().any(|&b| b));
                candidate_seen = true;
            }
        }
    }
    assert!(candidate_seen);
}

#[test]
fn the_attention_as_trained_matches_a_plain_calculation() {
    let gguf = open("as-trained", 2);
    let (config, weights) = load(&gguf);
    for n_tokens in [16usize, 104] {
        let inputs = inputs(&config, n_tokens);
        let (want, want_selected) =
            plain_attention(&config, &weights, &inputs, Rounding::AsTrained);
        let (plain, _) = plain_attention(&config, &weights, &inputs, Rounding::Plain);
        let mut state = SequenceState::new(&config);
        let mut different = false;
        for (pos, row_inputs) in inputs.iter().enumerate() {
            let mut selections = RowSelections::new(&config).rounding(Rounding::AsTrained);
            for layer in 0..config.n_layer {
                let stages = attention_block(
                    &config,
                    &weights,
                    layer,
                    &mut state,
                    pos,
                    &row_inputs[layer],
                    &mut selections,
                );
                close(
                    &stages.output,
                    &want[pos][layer],
                    &format!("as trained pos {pos} layer {layer}"),
                );
                assert_eq!(
                    stages.selected, want_selected[pos][layer],
                    "as trained pos {pos} layer {layer}"
                );
                different |= stages.output != plain[pos][layer];
            }
        }
        assert!(different, "as-trained rounds something ({n_tokens} tokens)");
    }
}
