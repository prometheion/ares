//! The attention block of the `deepseek41` CPU reference on the made-up
//! model: queries, the one latent K/V, the sliding window, the compressed
//! cache and its shared source layers, and the grouped output, against a
//! plainly written calculation.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::{RowSelections, SequenceState, attention_block};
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
) -> Vec<f64> {
    let mut freqs: Vec<f64> =
        (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_context > 0 {
        let corrected = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected(beta_fast).floor().max(0.0);
        let high = corrected(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f * factor.recip() * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

fn plain_rope(x: &mut [f32], freqs: &[f64], pos: usize, inverse: bool) {
    assert_eq!(x.len(), 2 * freqs.len());
    let sign = if inverse { -1.0 } else { 1.0 };
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos as f64 * freq * sign;
        let (sin, cos) = angle.sin_cos();
        let (x0, x1) = (f64::from(x[2 * i]), f64::from(x[2 * i + 1]));
        x[2 * i] = (x0 * cos - x1 * sin) as f32;
        x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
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

/// The attention block of every layer over `positions` tokens, written
/// plainly with decoded matrices, sequential `f64` sums and no indexer
/// selection (the texts stay below its limit). `inputs[pos][layer]` is the
/// attention's normed input.
fn plain_attention(
    config: &Config,
    weights: &Weights<'_>,
    inputs: &[Vec<Vec<f32>>],
) -> Vec<Vec<Vec<f32>>> {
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
    for (pos, row_inputs) in inputs.iter().enumerate() {
        for layer in 0..config.n_layer {
            let lw = &weights.layers[layer];
            let kind = &config.layers[layer];
            let ratio = kind.compression;
            let freqs = if ratio > 0 { &freqs_comp } else { &freqs_window };
            let m = &row_inputs[layer];

            let qr = plain_norm(&plain_matvec(&lw.q_a, m), &lw.q_a_norm, eps);
            let mut q = plain_matvec(&lw.q_b, &qr);
            for h in 0..a.n_head {
                plain_rope(&mut q[h * hd + hd - rd..(h + 1) * hd], freqs, pos, false);
            }
            let mut kv = plain_norm(&plain_matvec(&lw.kv, m), &lw.kv_a_norm, eps);
            plain_rope(&mut kv[hd - rd..], freqs, pos, false);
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
                    states[layer].index_keys.push(k);
                    let mut cell = latent;
                    plain_rope(&mut cell[hd - rd..], &freqs_comp, rot_pos, false);
                    states[layer].cells.push(cell);
                }
            }

            let selected: Vec<Vec<f32>> = if ratio > 0 {
                let src = kind.kv_source.expect("a compressed layer has a source");
                let visible = (pos + 1).checked_div(ratio).unwrap_or(0);
                assert!(visible <= a.indexer.top_k, "below the indexer limit");
                assert_eq!(states[src].cells.len(), visible);
                states[src].cells[..visible].to_vec()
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
            out[pos][layer] = plain_matvec(&lw.output_b, &joined);
        }
        for state in &mut states {
            if state.window.len() > a.sliding_window {
                let drop = state.window.len() - a.sliding_window;
                state.window.drain(0..drop);
            }
        }
    }
    out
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
    let want = plain_attention(&config, &weights, &inputs);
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
            let ratio = config.layers[layer].compression;
            if ratio > 0 {
                let visible = (pos + 1).checked_div(ratio).unwrap_or(0);
                assert_eq!(
                    stages.selected,
                    (0..visible).collect::<Vec<_>>(),
                    "pos {pos} layer {layer}"
                );
            } else {
                assert!(stages.selected.is_empty());
            }
        }
    }
}
