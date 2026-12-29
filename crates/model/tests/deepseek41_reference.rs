//! The CPU reference of `deepseek41` on the made-up model: every part against
//! a second, plainly written calculation, and the Engram hash against vectors
//! made with llama.cpp's own code (`tests/golden/deepseek41-engram.txt`).

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::reference::pieces::round8;
use ares_model::deepseek41::reference::{
    EngramToken, Rounding, engram_hash, engram_layer, engram_token, feed_forward_half, final_mix,
    hc_mix, hc_read, hc_write, moe, norm, output_head, routed_experts, router, router_pick,
    router_scores, shared_expert, swiglu_clamped,
};
use ares_model::deepseek41::synthetic::Synthetic;
use ares_model::deepseek41::weights::EngramWeights;
use ares_model::deepseek41::{Config, Engram, Weights};

/// Opens the made-up model with `seed` and returns the file.
fn open(name: &str, seed: u64) -> Gguf {
    let path =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-ref-{name}.gguf"));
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
        let diff = (g - w).abs();
        let limit = 1e-4 * w.abs().max(1.0);
        assert!(diff <= limit, "{what}[{i}]: {g} against {w}");
    }
}

/// Parses a golden file of the Engram hash.
fn golden_cases(text: &str) -> Vec<(usize, usize, Vec<EngramToken>, Vec<u64>)> {
    let lines: Vec<&str> =
        text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).collect();
    let mut cases = Vec::new();
    for chunk in lines.as_chunks::<3>().0 {
        let case: Vec<&str> = chunk[0].split_whitespace().collect();
        assert_eq!(case[0], "case");
        let layer: usize = case[1].parse().unwrap();
        let pos: usize = case[2].parse().unwrap();
        let tokens: Vec<&str> = chunk[1].split_whitespace().collect();
        assert_eq!(tokens[0], "tokens");
        let mut window = Vec::new();
        for pair in tokens[1..].as_chunks::<2>().0 {
            window.push(EngramToken { id: pair[0].parse().unwrap(), image: pair[1] != "0" });
        }
        let rows: Vec<&str> = chunk[2].split_whitespace().collect();
        assert_eq!(rows[0], "rows");
        let rows: Vec<u64> = rows[1..].iter().map(|w| w.parse().unwrap()).collect();
        cases.push((layer, pos, window, rows));
    }
    assert_eq!(lines.len(), cases.len() * 3, "the golden file has three lines a case");
    cases
}

#[test]
fn the_engram_hash_matches_llama_cpp_golden() {
    let gguf = open("hash-golden", 1);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("the Engram description");
    let cases = golden_cases(include_str!("golden/deepseek41-engram.txt"));
    assert!(cases.len() >= 10, "the golden file has the cases of the brief");
    for (i, (layer, pos, tokens, want)) in cases.iter().enumerate() {
        let got = engram_hash(e, *layer, *pos, tokens);
        assert_eq!(got.len(), e.cols(), "case {i}");
        assert_eq!(&got, want, "case {i}, layer {layer}, position {pos}");
    }
}

#[test]
fn the_hash_maps_tokens_treats_bad_ids_as_cuts_and_can_overflow() {
    let gguf = open("hash-cuts", 1);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("the Engram description");
    let tok = |id, image| EngramToken { id, image };

    assert_eq!(engram_token(e, 11, false), Some(e.token_map[11]));
    assert_eq!(engram_token(e, 97, false), None, "an id beyond the map cuts");
    assert_eq!(engram_token(e, 11, true), None, "an image token cuts");

    // An image token and a token beyond the map cut the same way: themselves and all older.
    let image = engram_hash(e, 1, 2, &[tok(11, false), tok(33, true), tok(44, false)]);
    let beyond = engram_hash(e, 1, 2, &[tok(11, false), tok(97, false), tok(44, false)]);
    assert_eq!(image, beyond);
    let plain = engram_hash(e, 1, 2, &[tok(11, false), tok(22, false), tok(44, false)]);
    assert_ne!(image, plain);

    // The image current token is the pad token and every older token is pad too.
    let image_now = engram_hash(e, 1, 5, &[tok(11, false), tok(22, false), tok(33, true)]);
    let pad_now = engram_hash(e, 1, 0, &[tok(e.pad_token_id as u32, false)]);
    assert_eq!(image_now, pad_now);

    // Repeated tokens hash alike from the same compressed ids.
    assert_eq!(
        engram_hash(e, 1, 4, &[tok(0, false), tok(50, false), tok(0, false), tok(50, false)]),
        engram_hash(e, 1, 4, &[tok(0, false), tok(0, false), tok(0, false), tok(0, false)])
    );

    // The arithmetic is 64-bit wrapping: a multiplier near the top wraps exactly.
    let mut big: Engram = e.clone();
    big.multipliers[0] = u64::MAX / 3;
    let rows = engram_hash(&big, 1, 0, &[tok(11, false)]);
    let t = e.token_map[11] as u64;
    let pad = e.pad_token as u64;
    let rolling = t.wrapping_mul(big.multipliers[0]) ^ pad.wrapping_mul(big.multipliers[1]);
    for h in 0..e.heads_per_ngram {
        let col = h;
        let want = e.head_offsets[col] + rolling % e.head_vocab_sizes[col];
        assert_eq!(rows[col], want);
    }
}

/// The stages of one plainly written Engram layer.
struct PlainEngram {
    rows: Vec<u64>,
    gathered: Vec<f32>,
    projection: Vec<f32>,
    gates: Vec<f32>,
    output: Vec<f32>,
}

/// The gathered rows, projection, gate and update of one Engram layer, written
/// plainly with plain loops over decoded data.
fn plain_engram(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    pos: usize,
    tokens: &[EngramToken],
    h: &[f32],
    rounding: Rounding,
) -> PlainEngram {
    let e = config.engram.as_ref().unwrap();
    let w: &EngramWeights<'_> = weights.layers[layer].engram.as_ref().unwrap();
    let table = weights.engram_table.as_ref().unwrap();
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let rows = engram_hash(e, layer, pos, tokens);

    // Gathered rows.
    let cols = e.cols();
    let mut gathered = vec![0.0f32; cols * e.row_dim];
    let mut one = vec![0.0f32; e.row_dim];
    for (j, &row) in rows.iter().enumerate() {
        table.decode_row(row as usize, &mut one);
        gathered[j * e.row_dim..(j + 1) * e.row_dim].copy_from_slice(&one);
    }

    // Projection through the decoded matrix.
    let mut gathered_in = gathered.clone();
    if rounding == Rounding::AsTrained {
        round8(&mut gathered_in);
    }
    let kv_matrix = w.kv.decode();
    let kv_rows = w.kv.rows();
    let kv_cols = w.kv.cols();
    let mut projection = vec![0.0f32; kv_rows];
    for j in 0..kv_rows {
        let mut sum = 0.0f64;
        for i in 0..kv_cols {
            sum += f64::from(kv_matrix[j * kv_cols + i]) * f64::from(gathered_in[i]);
        }
        projection[j] = sum as f32;
    }

    // Gates and update.
    let mut gates = vec![0.0f32; hc];
    let mut output = h.to_vec();
    let value = &projection[hc * n..(hc + 1) * n];
    let image = tokens.last().is_some_and(|t| t.image);
    for s in 0..hc {
        if image {
            gates[s] = 0.0;
            continue;
        }
        let hh = &h[s * n..(s + 1) * n];
        let kk = &projection[s * n..(s + 1) * n];
        let ww = &w.gate[s * n..(s + 1) * n];
        let mut dot = 0.0f64;
        for d in 0..n {
            dot += f64::from(hh[d]) * f64::from(ww[d]) * f64::from(kk[d]);
        }
        let mean_h: f64 = hh.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
        let mean_k: f64 = kk.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
        dot *= 1.0 / (mean_h + f64::from(config.rms_eps)).sqrt();
        dot *= 1.0 / (mean_k + f64::from(config.rms_eps)).sqrt();
        dot /= (n as f64).sqrt();
        let mag = dot.abs().max(1e-6).sqrt();
        let signed = if dot == 0.0 { mag } else { mag.copysign(dot) };
        let gate = 1.0 / (1.0 + (-signed).exp());
        gates[s] = gate as f32;
        for (o, (&x, &v)) in output[s * n..(s + 1) * n].iter_mut().zip(hh.iter().zip(value)) {
            *o = (f64::from(x) + gate * f64::from(v)) as f32;
        }
    }
    PlainEngram { rows, gathered, projection, gates, output }
}

#[test]
fn the_engram_layer_matches_a_plain_calculation() {
    let gguf = open("engram-layer", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.037) - 1.3).collect();
    for (layer, pos, tokens) in [
        (
            1usize,
            3usize,
            vec![
                EngramToken { id: 11, image: false },
                EngramToken { id: 22, image: false },
                EngramToken { id: 33, image: false },
                EngramToken { id: 44, image: false },
            ],
        ),
        (
            4usize,
            8usize,
            vec![
                EngramToken { id: 1, image: false },
                EngramToken { id: 2, image: false },
                EngramToken { id: 3, image: false },
                EngramToken { id: 4, image: false },
                EngramToken { id: 5, image: false },
                EngramToken { id: 6, image: false },
                EngramToken { id: 7, image: false },
                EngramToken { id: 8, image: false },
                EngramToken { id: 9, image: false },
            ],
        ),
    ] {
        let stages = engram_layer(&config, &weights, layer, pos, &tokens, &h, Rounding::Plain);
        let plain = plain_engram(&config, &weights, layer, pos, &tokens, &h, Rounding::Plain);
        assert_eq!(stages.rows, plain.rows);
        close(&stages.gathered, &plain.gathered, "gathered");
        close(&stages.projection, &plain.projection, "projection");
        close(&stages.gates, &plain.gates, "gates");
        close(&stages.output, &plain.output, "output");
        assert_eq!(stages.output.len(), h.len());
    }
}

#[test]
fn the_engram_layer_as_trained_rounds_the_gathered_rows() {
    let gguf = open("engram-trained", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.037) - 1.3).collect();
    let tokens = vec![
        EngramToken { id: 11, image: false },
        EngramToken { id: 22, image: false },
        EngramToken { id: 33, image: false },
    ];
    let stages = engram_layer(&config, &weights, 1, 2, &tokens, &h, Rounding::AsTrained);
    let plain = plain_engram(&config, &weights, 1, 2, &tokens, &h, Rounding::AsTrained);
    close(&stages.gathered, &plain.gathered, "gathered");
    close(&stages.projection, &plain.projection, "projection");
    close(&stages.gates, &plain.gates, "gates");
    close(&stages.output, &plain.output, "output");
    let unrounded = engram_layer(&config, &weights, 1, 2, &tokens, &h, Rounding::Plain);
    assert_ne!(stages.projection, unrounded.projection, "the gathered rows round with round8");
}

/// The hyper-connection mixes of `mixer` on `h`, written plainly, with
/// `iterations` Sinkhorn rounds.
fn plain_hc_mix(
    config: &Config,
    mixer: &ares_model::deepseek41::weights::StreamMixer<'_>,
    h: &[f32],
    iterations: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let wide = hc * n;
    let n_mix = hc * (2 + hc);
    let eps = f64::from(config.hyper_connection.epsilon);
    let matrix = mixer.function.decode();
    let mean_square = h.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / wide as f64;
    let rsqrt = 1.0 / (mean_square + f64::from(config.rms_eps)).sqrt();
    let mut z = vec![0.0f64; n_mix];
    for r in 0..n_mix {
        let mut sum = 0.0f64;
        for (i, &x) in h.iter().enumerate() {
            sum += f64::from(matrix[r * wide + i]) * f64::from(x);
        }
        z[r] = sum * rsqrt;
    }
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    for i in 0..hc {
        let raw = z[i] * f64::from(mixer.scale[0]) + f64::from(mixer.base[i]);
        pre[i] = (1.0 / (1.0 + (-raw).exp()) + eps) as f32;
        let raw = z[hc + i] * f64::from(mixer.scale[1]) + f64::from(mixer.base[hc + i]);
        post[i] = (2.0 / (1.0 + (-raw).exp())) as f32;
    }
    let mut comb = vec![0.0f64; hc * hc];
    for j in 0..hc {
        let mut row = Vec::with_capacity(hc);
        for k in 0..hc {
            let at = 2 * hc + j * hc + k;
            let raw = z[at] * f64::from(mixer.scale[2]) + f64::from(mixer.base[at]);
            row.push(raw);
        }
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for k in 0..hc {
            comb[j * hc + k] = exps[k] / sum + eps;
        }
    }
    let norm_cols = |c: &mut [f64]| {
        for k in 0..hc {
            let sum: f64 = (0..hc).map(|j| c[j * hc + k]).sum::<f64>() + eps;
            for j in 0..hc {
                c[j * hc + k] /= sum;
            }
        }
    };
    let norm_rows = |c: &mut [f64]| {
        for j in 0..hc {
            let sum: f64 = (0..hc).map(|k| c[j * hc + k]).sum::<f64>() + eps;
            for k in 0..hc {
                c[j * hc + k] /= sum;
            }
        }
    };
    norm_cols(&mut comb);
    for _ in 1..iterations {
        norm_rows(&mut comb);
        norm_cols(&mut comb);
    }
    (pre, post, comb.into_iter().map(|v| v as f32).collect())
}

#[test]
fn the_hyper_connections_match_a_plain_calculation() {
    let gguf = open("hc", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| ((i * 17 % 53) as f32 - 26.0) * 0.07).collect();
    for layer in [0usize, 1, 4] {
        for mixer in [&weights.layers[layer].hc_attn, &weights.layers[layer].hc_ffn] {
            let mixes = hc_mix(&config, mixer, &h);
            let (pre, post, comb) =
                plain_hc_mix(&config, mixer, &h, config.hyper_connection.sinkhorn_iterations);
            close(&mixes.pre, &pre, "pre");
            close(&mixes.post, &post, "post");
            close(&mixes.comb, &comb, "comb");
            assert!(mixes.pre.iter().all(|&p| p >= config.hyper_connection.epsilon));

            let read = hc_read(&config, &h, &mixes.pre);
            let plain_read: Vec<f32> = (0..n)
                .map(|d| {
                    let mut sum = 0.0f64;
                    for s in 0..hc {
                        sum += f64::from(mixes.pre[s]) * f64::from(h[s * n + d]);
                    }
                    sum as f32
                })
                .collect();
            close(&read, &plain_read, "read");

            let y: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 - 0.9).collect();
            let out = hc_write(&config, &h, &y, &mixes.post, &mixes.comb);
            let plain_write: Vec<f32> = (0..hc * n)
                .map(|at| {
                    let (t, d) = (at / n, at % n);
                    let mut sum = f64::from(mixes.post[t]) * f64::from(y[d]);
                    for s in 0..hc {
                        sum += f64::from(mixes.comb[s * hc + t]) * f64::from(h[s * n + d]);
                    }
                    sum as f32
                })
                .collect();
            close(&out, &plain_write, "write");
        }
    }

    // The write reads the matrix by columns: its transpose gives other streams.
    let comb: Vec<f32> = (0..hc * hc).map(|v| (v + 1) as f32 / (hc * hc + 1) as f32).collect();
    let post: Vec<f32> = (0..hc).map(|i| 0.2 + i as f32 * 0.07).collect();
    let y: Vec<f32> = (0..n).map(|i| (i as f32) * 0.3 - 2.0).collect();
    let h_small: Vec<f32> = (0..hc * n).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let out = hc_write(&config, &h_small, &y, &post, &comb);
    let transposed: Vec<f32> = (0..hc * hc).map(|r| comb[(r % hc) * hc + r / hc]).collect();
    let other = hc_write(&config, &h_small, &y, &post, &transposed);
    assert_ne!(out, other);
    for t in 0..hc {
        for d in 0..n {
            let mut want = f64::from(post[t]) * f64::from(y[d]);
            for s in 0..hc {
                want += f64::from(comb[s * hc + t]) * f64::from(h_small[s * n + d]);
            }
            assert_eq!(out[t * n + d], want as f32);
        }
    }
}

#[test]
fn one_sinkhorn_round_is_not_twenty() {
    let gguf = open("hc-rounds", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| ((i * 13 % 41) as f32 - 20.0) * 0.05).collect();
    let mixer = &weights.layers[2].hc_ffn;
    let one = {
        let mut c = config.clone();
        c.hyper_connection.sinkhorn_iterations = 1;
        hc_mix(&c, mixer, &h)
    };
    let twenty = {
        let mut c = config.clone();
        c.hyper_connection.sinkhorn_iterations = 20;
        hc_mix(&c, mixer, &h)
    };
    let (pre, post, comb) = plain_hc_mix(&config, mixer, &h, 1);
    close(&one.pre, &pre, "one pre");
    close(&one.post, &post, "one post");
    close(&one.comb, &comb, "one comb");
    let (_, _, comb20) = plain_hc_mix(&config, mixer, &h, 20);
    close(&twenty.comb, &comb20, "twenty comb");
    let apart: f32 =
        one.comb.iter().zip(&twenty.comb).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(apart > 1e-4, "one Sinkhorn round gave the same matrix as twenty: {apart}");
}

/// A matrix times a vector with plain sequential `f64` sums over decoded
/// rows.
fn plain_matvec(w: &ares_model::deepseek41::weights::Matrix<'_>, x: &[f32]) -> Vec<f32> {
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

fn plain_scores(logits: &[f32]) -> Vec<f32> {
    logits
        .iter()
        .map(|&l| {
            let l = f64::from(l);
            let softplus = if l > 34.0 { l } else { l.exp().ln_1p() };
            softplus.sqrt() as f32
        })
        .collect()
}

fn plain_swiglu(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = if g > limit { limit } else { g };
            let u = u.clamp(-limit, limit);
            let silu = f64::from(g) / (1.0 + (-f64::from(g)).exp());
            (silu * f64::from(u)) as f32
        })
        .collect()
}

fn plain_ffn(
    gate: &ares_model::deepseek41::weights::Matrix<'_>,
    up: &ares_model::deepseek41::weights::Matrix<'_>,
    down: &ares_model::deepseek41::weights::Matrix<'_>,
    x: &[f32],
    limit: f32,
    weight: f32,
    rounding: Rounding,
) -> Vec<f32> {
    let mut input = x.to_vec();
    if rounding == Rounding::AsTrained {
        round8(&mut input);
    }
    let g = plain_matvec(gate, &input);
    let u = plain_matvec(up, &input);
    let mut act = plain_swiglu(&g, &u, limit);
    for v in &mut act {
        *v *= weight;
    }
    if rounding == Rounding::AsTrained {
        round8(&mut act);
    }
    plain_matvec(down, &act)
}

#[test]
fn the_router_chooses_by_biased_score_and_weighs_by_score() {
    let gguf = open("router", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let x: Vec<f32> = (0..n).map(|i| ((i * 19 % 37) as f32 - 18.0) * 0.04).collect();
    let layer = 1;
    let moe_w = &weights.layers[layer].moe;
    let routed = router(&config, moe_w, &x, false);
    let logits = plain_matvec(&moe_w.router, &x);
    let scores = plain_scores(&logits);
    close(&routed.scores, &scores, "scores");
    close(&router_scores(moe_w, &x), &scores, "router_scores");

    // The bias picks, the score weighs; the biased score sums in f32.
    let mut biased: Vec<(usize, f32)> =
        scores.iter().enumerate().map(|(i, &s)| (i, s + moe_w.router_bias[i])).collect();
    biased.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let want_ids: Vec<u32> = biased.iter().take(config.experts.used).map(|p| p.0 as u32).collect();
    assert_eq!(routed.ids, want_ids);
    let sum: f64 = want_ids.iter().map(|&id| f64::from(scores[id as usize])).sum();
    for (&id, &w) in routed.ids.iter().zip(&routed.weights) {
        let want = f64::from(config.experts.weights_scale) * f64::from(scores[id as usize])
            / (sum + 1e-20);
        assert!((f64::from(w) - want).abs() < 2e-5, "{w} against {want}");
    }

    // An image token uses the vision bias.
    let image = router(&config, moe_w, &x, true);
    let mut vision: Vec<(usize, f32)> =
        scores.iter().enumerate().map(|(i, &s)| (i, s + moe_w.router_bias_vl[i])).collect();
    vision.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let want_vl: Vec<u32> = vision.iter().take(config.experts.used).map(|p| p.0 as u32).collect();
    assert_eq!(image.ids, want_vl);
}

#[test]
fn equal_scores_pick_the_lower_ids_and_the_bias_does_not_weigh() {
    let gguf = open("router-ties", 1);
    let (config, _) = load(&gguf);
    let count = config.experts.count;
    let used = config.experts.used;
    let scores = vec![0.75f32; count];
    let bias = vec![0.0f32; count];
    let (ids, weights, tie) = router_pick(&config, &scores, &bias);
    assert_eq!(ids, (0..used as u32).collect::<Vec<_>>());
    assert!(tie, "all equal has a tie at the border");
    let want = f64::from(config.experts.weights_scale) * 0.75 / (0.75 * used as f64 + 1e-20);
    for w in weights {
        assert!((f64::from(w) - want).abs() < 1e-6, "{w} against {want}");
    }

    // A bias that ties the top two keeps the lower id first; the weight is unchanged.
    let mut tie_bias = vec![0.0f32; count];
    tie_bias[7] = 1.0;
    tie_bias[3] = 1.0;
    let (ids, weights, tie) = router_pick(&config, &scores, &tie_bias);
    assert_eq!((ids[0], ids[1]), (3, 7));
    assert!(tie);
    for w in weights {
        assert!((f64::from(w) - want).abs() < 1e-6, "bias changed the weight: {w}");
    }
}

#[test]
fn the_router_order_sums_the_bias_in_f32() {
    let gguf = open("router-f32-order", 1);
    let (config, _) = load(&gguf);
    let count = config.experts.count;
    let mut scores = vec![0.0f32; count];
    let mut bias = vec![0.0f32; count];
    scores[0] = 1.0;
    scores[1] = 1.0;
    // In f64 expert 1 is larger (1.0 + 1e-8); in f32 both sums are 1.0, so
    // the lower id 0 wins and the border is a tie.
    bias[1] = 1e-8;
    let (ids, _, tie) = router_pick(&config, &scores, &bias);
    assert_eq!(&ids[..2], &[0, 1]);
    assert!(tie);
}

#[test]
fn the_experts_and_shared_expert_clamp_apart_and_match_a_plain_calculation() {
    let gguf = open("experts", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let x: Vec<f32> = (0..n).map(|i| ((i * 23 % 43) as f32 - 21.0) * 0.03).collect();
    let layer = 1;
    let moe_w = &weights.layers[layer].moe;
    let clamped = {
        let mut c = config.clone();
        c.layers[layer].clamp_exp = 0.02;
        c.layers[layer].clamp_shexp = 0.05;
        c
    };

    // Clamps that hit: small limits cut values far past them.
    let gate = [20.0f32, -20.0, 5.0];
    let up = [-20.0f32, 20.0, 5.0];
    let limit = 10.0f32;
    let bent = swiglu_clamped(&gate, &up, limit);
    assert_eq!(bent, plain_swiglu(&gate, &up, limit));
    let silu10 = 10.0 / (1.0 + (-10.0f64).exp());
    let silu_neg20 = -20.0 / (1.0 + 20.0f64.exp());
    let want = [-silu10 * 10.0, silu_neg20 * 10.0, 5.0 / (1.0 + (-5.0f64).exp()) * 5.0];
    for (b, w) in bent.iter().zip(want) {
        assert!((f64::from(*b) - w).abs() < 1e-5, "{b} against {w}");
    }

    for expert in [0usize, 5, config.experts.count - 1] {
        let got = ares_model::deepseek41::reference::expert_ffn(&clamped, layer, moe_w, expert, &x);
        let want = plain_ffn(
            &moe_w.gate_exps.expert(expert),
            &moe_w.up_exps.expert(expert),
            &moe_w.down_exps.expert(expert),
            &x,
            clamped.layers[layer].clamp_exp,
            1.0,
            Rounding::Plain,
        );
        close(&got, &want, "expert");
        let unclamped = {
            let mut c = clamped.clone();
            c.layers[layer].clamp_exp = 1e9;
            ares_model::deepseek41::reference::expert_ffn(&c, layer, moe_w, expert, &x)
        };
        assert_ne!(got, unclamped, "the expert clamp did not hit");
    }

    let shared = shared_expert(&clamped, layer, moe_w, &x);
    let want_shared = plain_ffn(
        &moe_w.shared_gate,
        &moe_w.shared_up,
        &moe_w.shared_down,
        &x,
        clamped.layers[layer].clamp_shexp,
        1.0,
        Rounding::Plain,
    );
    close(&shared, &want_shared, "shared");
    let unclamped_shared = {
        let mut c = clamped.clone();
        c.layers[layer].clamp_shexp = 1e9;
        shared_expert(&c, layer, moe_w, &x)
    };
    assert_ne!(shared, unclamped_shared, "the shared clamp did not hit");
}

#[test]
fn the_mixture_matches_a_plain_calculation() {
    let gguf = open("moe", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let x: Vec<f32> = (0..n).map(|i| ((i * 29 % 47) as f32 - 23.0) * 0.02).collect();
    let layer = 1;
    let moe_w = &weights.layers[layer].moe;
    let stages = moe(&config, layer, moe_w, &x, false);
    let scores = plain_scores(&plain_matvec(&moe_w.router, &x));
    let mut biased: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, f64::from(s) + f64::from(moe_w.router_bias[i])))
        .collect();
    biased.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let ids: Vec<u32> = biased.iter().take(config.experts.used).map(|p| p.0 as u32).collect();
    assert_eq!(stages.routing.ids, ids);
    let sum: f64 = ids.iter().map(|&id| f64::from(scores[id as usize])).sum();
    let weights: Vec<f32> = ids
        .iter()
        .map(|&id| {
            (f64::from(config.experts.weights_scale) * f64::from(scores[id as usize])
                / (sum + 1e-20)) as f32
        })
        .collect();
    let plain_routed = routed_experts(&config, layer, moe_w, &x, &ids, &weights);
    close(&stages.routed, &plain_routed, "routed");
    let plain_shared = plain_ffn(
        &moe_w.shared_gate,
        &moe_w.shared_up,
        &moe_w.shared_down,
        &x,
        config.layers[layer].clamp_shexp,
        1.0,
        Rounding::Plain,
    );
    close(&stages.shared, &plain_shared, "shared");
    let plain_out: Vec<f32> = plain_routed
        .iter()
        .zip(&plain_shared)
        .map(|(&r, &s)| (f64::from(r) + f64::from(s)) as f32)
        .collect();
    close(&stages.output, &plain_out, "moe output");
}

fn plain_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| (f64::from(v) * scale * f64::from(w)) as f32).collect()
}

#[test]
fn the_norms_final_mix_and_output_head_match_a_plain_calculation() {
    let gguf = open("head", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| ((i * 31 % 59) as f32 - 29.0) * 0.02).collect();
    let pre: Vec<f32> = (0..hc).map(|s| 1.0 / (s as f32 + 2.0)).collect();

    let mixed = final_mix(&config, &h, &pre);
    let plain_mixed: Vec<f32> = (0..n)
        .map(|d| {
            let mut sum = 0.0f64;
            for s in 0..hc {
                sum += f64::from(pre[s]) * f64::from(h[s * n + d]);
            }
            sum as f32
        })
        .collect();
    close(&mixed, &plain_mixed, "final mix");

    let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 11) as f32 - 5.0) * 1e-3).collect();
    let weight = &weights.layers[1].ffn_norm;
    let got_norm = norm(&config, &x, weight);
    close(&got_norm, &plain_norm(&x, weight, config.rms_eps), "norm");
    let wrong_eps = plain_norm(&x, weight, 1e-20);
    assert_ne!(got_norm, wrong_eps, "the norm must use the description's epsilon");

    let logits = output_head(&config, &weights.output, &weights.output_norm, &h, &pre);
    assert_eq!(logits.len(), config.n_vocab);
    let normed = plain_norm(&mixed, &weights.output_norm, config.rms_eps);
    let plain_logits = plain_matvec(&weights.output, &normed);
    close(&logits, &plain_logits, "output head");
}

/// A plainly written mixture of experts for the feed-forward half.
fn plain_moe(
    config: &Config,
    layer: usize,
    moe_w: &ares_model::deepseek41::weights::MoeWeights<'_>,
    x: &[f32],
    rounding: Rounding,
) -> Vec<f32> {
    let scores = plain_scores(&plain_matvec(&moe_w.router, x));
    let mut biased: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, f64::from(s) + f64::from(moe_w.router_bias[i])))
        .collect();
    biased.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let ids: Vec<usize> = biased.iter().take(config.experts.used).map(|p| p.0).collect();
    let sum: f64 = ids.iter().map(|&id| f64::from(scores[id])).sum();
    let weights: Vec<f32> = ids
        .iter()
        .map(|&id| {
            (f64::from(config.experts.weights_scale) * f64::from(scores[id]) / (sum + 1e-20)) as f32
        })
        .collect();
    let mut routed = vec![0.0f64; config.n_embd];
    for (&id, &w) in ids.iter().zip(&weights) {
        let out = plain_ffn(
            &moe_w.gate_exps.expert(id),
            &moe_w.up_exps.expert(id),
            &moe_w.down_exps.expert(id),
            x,
            config.layers[layer].clamp_exp,
            w,
            rounding,
        );
        for (r, &v) in routed.iter_mut().zip(&out) {
            *r += f64::from(v);
        }
    }
    let shared = plain_ffn(
        &moe_w.shared_gate,
        &moe_w.shared_up,
        &moe_w.shared_down,
        x,
        config.layers[layer].clamp_shexp,
        1.0,
        rounding,
    );
    routed.into_iter().zip(&shared).map(|(r, &s)| (r + f64::from(s)) as f32).collect()
}

#[test]
fn the_feed_forward_half_matches_a_plain_calculation() {
    let gguf = open("ffn-half", 2);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| ((i * 37 % 61) as f32 - 30.0) * 0.025).collect();
    let pre: Vec<f32> = (0..hc).map(|s| 1.0 / (s as f32 + 1.5)).collect();
    for layer in [0usize, 1, 5] {
        let lw = &weights.layers[layer];
        let stages = feed_forward_half(&config, &weights, layer, &h, &pre, false, Rounding::Plain);
        let (pre_out, post, comb) =
            plain_hc_mix(&config, &lw.hc_ffn, &h, config.hyper_connection.sinkhorn_iterations);
        close(&stages.mixes.pre, &pre_out, "mix pre");
        close(&stages.mixes.post, &post, "mix post");
        close(&stages.mixes.comb, &comb, "mix comb");
        let collapsed: Vec<f32> = (0..n)
            .map(|d| {
                let mut sum = 0.0f64;
                for s in 0..hc {
                    sum += f64::from(pre[s]) * f64::from(h[s * n + d]);
                }
                sum as f32
            })
            .collect();
        close(&stages.collapsed, &collapsed, "collapsed");
        let normed = plain_norm(&collapsed, &lw.ffn_norm, config.rms_eps);
        close(&stages.input, &normed, "ffn input");
        let plain_out = plain_moe(&config, layer, &lw.moe, &normed, Rounding::Plain);
        close(&stages.moe.output, &plain_out, "moe output");
        let want: Vec<f32> = (0..hc * n)
            .map(|at| {
                let (t, d) = (at / n, at % n);
                let mut sum = f64::from(post[t]) * f64::from(plain_out[d]);
                for s in 0..hc {
                    sum += f64::from(comb[s * hc + t]) * f64::from(h[s * n + d]);
                }
                sum as f32
            })
            .collect();
        close(&stages.output, &want, "ffn output");
        assert_eq!(stages.moe.output.len(), n);

        // The collapse is the argument from the attention half, not this half's pre.
        let mut other = pre.clone();
        other.rotate_left(1);
        let changed =
            feed_forward_half(&config, &weights, layer, &h, &other, false, Rounding::Plain);
        assert_ne!(stages.output, changed.output, "layer {layer}");
        assert_ne!(stages.mixes.pre, pre, "the layer has its own next pre");
    }
}

#[test]
fn the_feed_forward_half_as_trained_rounds_the_matrix_inputs() {
    let gguf = open("ffn-trained", 2);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| ((i * 37 % 61) as f32 - 30.0) * 0.025).collect();
    let pre: Vec<f32> = (0..hc).map(|s| 1.0 / (s as f32 + 1.5)).collect();
    let layer = 1;
    let lw = &weights.layers[layer];
    let stages = feed_forward_half(&config, &weights, layer, &h, &pre, false, Rounding::AsTrained);
    let (pre_out, post, comb) =
        plain_hc_mix(&config, &lw.hc_ffn, &h, config.hyper_connection.sinkhorn_iterations);
    close(&stages.mixes.pre, &pre_out, "mix pre");
    close(&stages.mixes.post, &post, "mix post");
    close(&stages.mixes.comb, &comb, "mix comb");
    let collapsed: Vec<f32> = (0..n)
        .map(|d| {
            let mut sum = 0.0f64;
            for s in 0..hc {
                sum += f64::from(pre[s]) * f64::from(h[s * n + d]);
            }
            sum as f32
        })
        .collect();
    close(&stages.collapsed, &collapsed, "collapsed");
    let normed = plain_norm(&collapsed, &lw.ffn_norm, config.rms_eps);
    close(&stages.input, &normed, "ffn input");
    let plain_out = plain_moe(&config, layer, &lw.moe, &normed, Rounding::AsTrained);
    close(&stages.moe.output, &plain_out, "as trained moe output");
    let want: Vec<f32> = (0..hc * n)
        .map(|at| {
            let (t, d) = (at / n, at % n);
            let mut sum = f64::from(post[t]) * f64::from(plain_out[d]);
            for s in 0..hc {
                sum += f64::from(comb[s * hc + t]) * f64::from(h[s * n + d]);
            }
            sum as f32
        })
        .collect();
    close(&stages.output, &want, "as trained ffn output");
    let unrounded = feed_forward_half(&config, &weights, layer, &h, &pre, false, Rounding::Plain);
    assert_ne!(stages.moe.output, unrounded.moe.output, "the matrix inputs round with round8");
    assert_ne!(stages.moe.routed, unrounded.moe.routed, "the routed experts round their inputs");
}

#[test]
fn an_image_token_gets_a_zero_gate_and_no_contribution() {
    let gguf = open("engram-image", 1);
    let (config, weights) = load(&gguf);
    let n = config.n_embd;
    let hc = config.hyper_connection.count;
    let h: Vec<f32> = (0..hc * n).map(|i| (i as f32 * 0.011) - 0.7).collect();
    let tokens = vec![
        EngramToken { id: 11, image: false },
        EngramToken { id: 22, image: false },
        EngramToken { id: 33, image: true },
    ];
    let stages = engram_layer(&config, &weights, 1, 2, &tokens, &h, Rounding::Plain);
    assert!(stages.gates.iter().all(|&g| g == 0.0), "{:?}", stages.gates);
    assert_eq!(stages.output, h);
    let e = config.engram.as_ref().unwrap();
    let pad = engram_hash(e, 1, 0, &[EngramToken { id: e.pad_token_id as u32, image: false }]);
    assert_eq!(stages.rows, pad);
}
