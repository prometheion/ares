//! DeepSeek-V4.1-Flash's DSpark drafter: its description, tensors by role and
//! made-up file.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::Config as MainConfig;
use ares_model::deepseek41::Error;
use ares_model::deepseek41::dspark::{Config, Reference, State, Synthetic, Weights};
use ares_model::deepseek41::reference::pieces::round8;
use ares_model::deepseek41::synthetic::{Shape as MainShape, Synthetic as MainSynthetic};
use ares_model::deepseek41::weights::{Matrix, MoeWeights, StreamMixer, Weights as MainWeights};
use ares_model::files::FileError;

fn open(name: &str, bytes: Vec<u8>) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dspark-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

#[test]
fn the_description_reads_its_own_file_and_the_main_file() {
    let main_gguf = open("main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main model's description");
    let drafter = Synthetic::tiny(1);
    let gguf = open("drafter", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the drafter's description");
    assert_eq!(c.n_layer, 3);
    assert_eq!((c.n_embd, c.n_ff, c.n_vocab), (64, 18, 97));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.rope_dim), (12, 1, 40, 16));
    assert_eq!((c.rope_base, c.eps), (10_000.0, 1e-5));
    assert_eq!((c.q_lora_rank, c.output_groups, c.output_lora_rank), (20, 4, 14));
    assert_eq!((c.window, c.block), (11, 15));
    assert_eq!(c.target_layers, vec![6, 7]);
    assert_eq!((c.noise_token, c.markov_rank), (71, 30));
    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (25, 19, 18));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm && c.experts.gating_func == 4);
    assert_eq!((c.hc.count, c.hc.sinkhorn_iterations), (9, 21));
    assert_eq!(c.hc.epsilon, 1e-6);
    assert!(c.hc.single_pass && c.sample_from_anchor && c.has_confidence_head);
    assert_eq!(c.clamp_exp.len(), 3);
    assert_eq!(c.clamp_shexp.len(), 3);
    c.check_main(&main).expect("the made-up drafter matches the made-up main model");

    // The main file's own DSpark description is checked.
    let mut bad_shape = MainShape::tiny();
    bad_shape.dspark.as_mut().expect("dspark").markov_rank = 31;
    let bad_gguf = open("main-markov", MainSynthetic { shape: bad_shape, seed: 1 }.bytes());
    let bad = MainConfig::from_gguf(&bad_gguf).expect("the changed main description");
    let err = c.check_main(&bad).expect_err("the Markov ranks differ");
    assert!(err.to_string().contains("Markov rank"), "{err}");

    let mut none_shape = MainShape::tiny();
    none_shape.dspark = None;
    let none_gguf = open("main-none", MainSynthetic { shape: none_shape, seed: 1 }.bytes());
    let none = MainConfig::from_gguf(&none_gguf).expect("a main model without DSpark");
    let err = c.check_main(&none).expect_err("the main model says nothing of DSpark");
    assert!(err.to_string().contains("no deepseek41.dspark"), "{err}");
}

#[test]
fn the_tensors_load_by_role_and_a_wrong_shape_is_refused_by_name() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("weights", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the description");
    let w = Weights::load(&gguf, &c).expect("every tensor loads by its role");
    assert_eq!((w.fc.cols(), w.fc.rows()), (c.target_layers.len() * c.n_embd, c.n_embd));
    assert_eq!(w.enc_output_norm.len(), c.n_embd);
    assert_eq!(w.output_norm.len(), c.n_embd);
    assert_eq!((w.markov_w1.cols(), w.markov_w1.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!((w.markov_w2.cols(), w.markov_w2.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!(w.conf_proj.len(), c.n_embd + c.markov_rank);
    assert_eq!(w.layers.len(), c.n_layer);
    let q_dim = c.n_head * c.head_dim;
    let group_cols = q_dim / c.output_groups;
    let o_lora = c.output_groups * c.output_lora_rank;
    for layer in &w.layers {
        assert_eq!((layer.q_a.cols(), layer.q_a.rows()), (c.n_embd, c.q_lora_rank));
        assert_eq!((layer.q_b.cols(), layer.q_b.rows()), (c.q_lora_rank, q_dim));
        assert_eq!((layer.kv.cols(), layer.kv.rows()), (c.n_embd, c.head_dim));
        assert_eq!((layer.output_a.cols(), layer.output_a.rows()), (group_cols, o_lora));
        assert_eq!((layer.output_b.cols(), layer.output_b.rows()), (o_lora, c.n_embd));
        assert_eq!(layer.attn_sinks.len(), c.n_head);
        assert_eq!(layer.q_a_norm.len(), c.q_lora_rank);
        assert_eq!(layer.kv_a_norm.len(), c.head_dim);
        assert_eq!(layer.moe.router_bias.len(), c.experts.count);
        assert_eq!(layer.moe.gate_exps.n_expert(), c.experts.count);
        let expert = layer.moe.gate_exps.expert(0);
        assert_eq!((expert.cols(), expert.rows()), (c.n_embd, c.experts.ff));
    }

    // A file with fewer layers lacks the tensor the description names.
    let mut two = drafter.config.clone();
    two.n_layer = 2;
    two.clamp_exp.truncate(2);
    two.clamp_shexp.truncate(2);
    let two_gguf = open("two-layers", Synthetic { config: two, seed: 1 }.bytes());
    let err = Weights::load(&two_gguf, &c).expect_err("layer 2 is missing");
    assert!(
        matches!(&err, Error::File(FileError::MissingTensor { name })
            if name.starts_with("blk.2.")),
        "{err}"
    );

    // A description with another Markov rank refuses the tensors by shape.
    let mut wrong = c.clone();
    wrong.markov_rank += 1;
    let err = Weights::load(&gguf, &wrong).expect_err("the rank is wrong");
    assert!(
        matches!(&err, Error::File(FileError::TensorShape { name, .. })
            if name == "markov_w1.weight"),
        "{err}"
    );
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = f64::from(g - w).abs();
        let limit = 3e-4 * f64::from(w.abs()).max(1.0);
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

fn plain_frequencies(dim: usize, base: f32) -> Vec<f32> {
    (0..dim / 2).map(|i| 1.0f32 / base.powf((2 * i) as f32 / dim as f32)).collect()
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

fn plain_hc_mix(
    n: usize,
    hc: usize,
    rms_eps: f32,
    epsilon: f32,
    iterations: usize,
    mixer: &StreamMixer<'_>,
    h: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let wide = hc * n;
    let n_mix = hc * (2 + hc);
    let eps = f64::from(epsilon);
    let matrix = mixer.function.decode();
    let mean = h.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / wide as f64;
    let rsqrt = 1.0 / (mean + f64::from(rms_eps)).sqrt();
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
            row.push(z[at] * f64::from(mixer.scale[2]) + f64::from(mixer.base[at]));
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

fn plain_hc_read(n: usize, hc: usize, h: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for (d, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for s in 0..hc {
            sum += f64::from(weight[s]) * f64::from(h[s * n + d]);
        }
        *o = sum as f32;
    }
    out
}

fn plain_hc_write(
    n: usize,
    hc: usize,
    h: &[f32],
    y: &[f32],
    post: &[f32],
    comb: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * n];
    for t in 0..hc {
        for d in 0..n {
            let mut sum = f64::from(post[t]) * f64::from(y[d]);
            for s in 0..hc {
                sum += f64::from(comb[s * hc + t]) * f64::from(h[s * n + d]);
            }
            out[t * n + d] = sum as f32;
        }
    }
    out
}

fn plain_ffn(
    gate: &Matrix<'_>,
    up: &Matrix<'_>,
    down: &Matrix<'_>,
    x: &[f32],
    limit: f32,
) -> Vec<f32> {
    let g = plain_matvec(gate, x);
    let u = plain_matvec(up, x);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&g, &u)| {
            let g = if g > limit { limit } else { g };
            let u = u.clamp(-limit, limit);
            let silu = f64::from(g) / (1.0 + (-f64::from(g)).exp());
            (silu * f64::from(u)) as f32
        })
        .collect();
    plain_matvec(down, &act)
}

fn plain_moe(
    config: &Config,
    layer: usize,
    moe: &MoeWeights<'_>,
    x: &[f32],
) -> (Vec<f32>, Vec<u32>) {
    let e = &config.experts;
    let logits = plain_matvec(&moe.router, x);
    let scores: Vec<f32> = logits
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            (if x > 34.0 { x } else { x.exp().ln_1p() }).sqrt() as f32
        })
        .collect();
    let biased = |id: usize| scores[id] + moe.router_bias[id];
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| biased(b).total_cmp(&biased(a)).then(a.cmp(&b)));
    let picked: Vec<usize> = order.into_iter().take(e.used).collect();
    let ids: Vec<u32> = picked.iter().map(|&id| id as u32).collect();
    let sum: f64 = picked.iter().map(|&id| f64::from(scores[id])).sum();
    let scale = f64::from(e.weights_scale);
    let weights: Vec<f32> = if e.used > 1 {
        picked.iter().map(|&id| (scale * f64::from(scores[id]) / (sum + 1e-20)) as f32).collect()
    } else {
        picked.iter().map(|&id| (scale * f64::from(scores[id])) as f32).collect()
    };
    let n = config.n_embd;
    let mut routed = vec![0.0f64; n];
    for (&id, &weight) in ids.iter().zip(&weights) {
        let ex = id as usize;
        let out = plain_ffn(
            &moe.gate_exps.expert(ex),
            &moe.up_exps.expert(ex),
            &moe.down_exps.expert(ex),
            x,
            config.clamp_exp[layer],
        );
        for (sum, &v) in routed.iter_mut().zip(&out) {
            *sum += f64::from(weight) * f64::from(v);
        }
    }
    let shared =
        plain_ffn(&moe.shared_gate, &moe.shared_up, &moe.shared_down, x, config.clamp_shexp[layer]);
    let output = routed.into_iter().zip(&shared).map(|(r, &s)| (r + f64::from(s)) as f32).collect();
    (output, ids)
}

fn plain_attention(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    layer: usize,
    inputs: &[Vec<f32>],
    positions: &[u32],
) -> Vec<Vec<f32>> {
    let lw = &weights.layers[layer];
    let hd = config.head_dim;
    let rd = config.rope_dim;
    let q_dim = config.n_head * hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let freqs = plain_frequencies(rd, config.rope_base);
    let mut queries = Vec::new();
    let mut block_kv = Vec::new();
    for (r, input) in inputs.iter().enumerate() {
        let qr = plain_norm(&plain_matvec(&lw.q_a, input), &lw.q_a_norm, config.eps);
        let mut q = plain_matvec(&lw.q_b, &qr);
        for h in 0..config.n_head {
            plain_rope(
                &mut q[h * hd + hd - rd..(h + 1) * hd],
                &freqs,
                positions[r] as usize,
                false,
            );
        }
        queries.push(q);
        let mut kv = plain_norm(&plain_matvec(&lw.kv, input), &lw.kv_a_norm, config.eps);
        plain_rope(&mut kv[hd - rd..], &freqs, positions[r] as usize, false);
        round8(&mut kv);
        block_kv.push(kv);
    }
    let p0 = positions[0];
    let ring_positions: Vec<u32> = state
        .ring_positions(layer)
        .into_iter()
        .filter(|&pos| pos < p0 && u64::from(pos) + config.window as u64 >= u64::from(p0))
        .collect();
    let mut keys: Vec<Vec<f32>> = ring_positions
        .iter()
        .map(|&pos| state.ring(layer, pos).expect("the position is in the ring").to_vec())
        .collect();
    keys.extend(block_kv.iter().cloned());
    let mut outputs = Vec::new();
    for r in 0..inputs.len() {
        let mut heads = vec![0.0f32; q_dim];
        for h in 0..config.n_head {
            let qh = &queries[r][h * hd..(h + 1) * hd];
            let sink = f64::from(lw.attn_sinks[h]);
            let mut max = sink;
            let mut scores = Vec::with_capacity(keys.len());
            for key in &keys {
                let dot: f64 = qh.iter().zip(key).map(|(&q, &k)| f64::from(q) * f64::from(k)).sum();
                let score = dot * scale;
                scores.push(score);
                max = max.max(score);
            }
            let mut den = (sink - max).exp();
            let mut acc = vec![0.0f64; hd];
            for (key, &score) in keys.iter().zip(&scores) {
                let w = (score - max).exp();
                den += w;
                for (a, &k) in acc.iter_mut().zip(key) {
                    *a += w * f64::from(k);
                }
            }
            for d in 0..hd {
                heads[h * hd + d] = (acc[d] / den) as f32;
            }
            plain_rope(
                &mut heads[h * hd + hd - rd..(h + 1) * hd],
                &freqs,
                positions[r] as usize,
                true,
            );
        }
        round8(&mut heads);
        let group_cols = q_dim / config.output_groups;
        let oa = lw.output_a.decode();
        let mut joined = Vec::new();
        for g in 0..config.output_groups {
            let input = &heads[g * group_cols..(g + 1) * group_cols];
            for r in 0..config.output_lora_rank {
                let row = g * config.output_lora_rank + r;
                let mut sum = 0.0f64;
                for (i, &x) in input.iter().enumerate() {
                    sum += f64::from(oa[row * group_cols + i]) * f64::from(x);
                }
                joined.push(sum as f32);
            }
        }
        outputs.push(plain_matvec(&lw.output_b, &joined));
    }
    outputs
}

fn plain_block(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    ids: &[u32],
    p0: u32,
    embed: impl Fn(u32) -> Vec<f32>,
) -> (Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>) {
    let n = config.n_embd;
    let hc = config.hc.count;
    let rows = ids.len();
    let mut h: Vec<Vec<f32>> = ids
        .iter()
        .map(|&id| {
            let row = embed(id);
            let mut streams = vec![0.0f32; hc * n];
            for s in 0..hc {
                streams[s * n..(s + 1) * n].copy_from_slice(&row);
            }
            streams
        })
        .collect();
    let mut pre: Vec<Vec<f32>> = (0..rows)
        .map(|_| {
            let mut p = vec![0.0f32; hc];
            p[0] = 1.0;
            p
        })
        .collect();
    let positions: Vec<u32> = (0..rows).map(|r| p0 + r as u32).collect();
    let mut routes = Vec::with_capacity(config.n_layer);
    for (layer, lw) in weights.layers.iter().enumerate() {
        let mut attn_pre = Vec::new();
        let mut attn_in = Vec::new();
        for r in 0..rows {
            let (pre_m, post_m, comb_m) = plain_hc_mix(
                n,
                hc,
                config.eps,
                config.hc.epsilon,
                config.hc.sinkhorn_iterations,
                &lw.hc_attn,
                &h[r],
            );
            let collapsed = plain_hc_read(n, hc, &h[r], &pre[r]);
            attn_in.push(plain_norm(&collapsed, &lw.attn_norm, config.eps));
            attn_pre.push((pre_m, post_m, comb_m));
        }
        let attn_out = plain_attention(config, weights, state, layer, &attn_in, &positions);
        let mut after_attn = Vec::new();
        for r in 0..rows {
            after_attn.push(plain_hc_write(
                n,
                hc,
                &h[r],
                &attn_out[r],
                &attn_pre[r].1,
                &attn_pre[r].2,
            ));
        }
        let mut ffn_pre = Vec::new();
        let mut ffn_in = Vec::new();
        for r in 0..rows {
            let (pre_m, post_m, comb_m) = plain_hc_mix(
                n,
                hc,
                config.eps,
                config.hc.epsilon,
                config.hc.sinkhorn_iterations,
                &lw.hc_ffn,
                &after_attn[r],
            );
            let collapsed = plain_hc_read(n, hc, &after_attn[r], &attn_pre[r].0);
            ffn_in.push(plain_norm(&collapsed, &lw.ffn_norm, config.eps));
            ffn_pre.push((pre_m, post_m, comb_m));
        }
        let mut layer_routes = Vec::new();
        let mut next_h = Vec::new();
        for r in 0..rows {
            let (moe_out, picked) = plain_moe(config, layer, &lw.moe, &ffn_in[r]);
            layer_routes.push(picked);
            next_h.push(plain_hc_write(
                n,
                hc,
                &after_attn[r],
                &moe_out,
                &ffn_pre[r].1,
                &ffn_pre[r].2,
            ));
        }
        routes.push(layer_routes);
        h = next_h;
        pre = ffn_pre.iter().map(|(pre_m, _, _)| pre_m.clone()).collect();
    }
    let hidden = (0..rows).map(|r| plain_hc_read(n, hc, &h[r], &pre[r])).collect();
    (hidden, routes)
}

#[test]
fn the_seed_rounds_the_ring_of_its_taps() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("seed-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let reference = Reference::new(&config, &weights);
    let mut state = State::new(&config);
    let width = config.target_layers.len() * config.n_embd;
    let tap: Vec<f32> = (0..width).map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.03).collect();
    let pos = 5u32;
    reference.seed(&mut state, pos, std::slice::from_ref(&tap));
    assert_eq!(state.ring_positions(0), vec![pos]);
    let freqs = plain_frequencies(config.rope_dim, config.rope_base);
    let c = plain_norm(&plain_matvec(&weights.fc, &tap), &weights.enc_output_norm, config.eps);
    for (layer, lw) in weights.layers.iter().enumerate() {
        let mut want = plain_norm(&plain_matvec(&lw.kv, &c), &lw.kv_a_norm, config.eps);
        plain_rope(&mut want[config.head_dim - config.rope_dim..], &freqs, pos as usize, false);
        round8(&mut want);
        let got = state.ring(layer, pos).expect("the seeded ring cell");
        close(got, &want, &format!("ring layer {layer}"));
    }
}

type PlainDraft = (Vec<u32>, Vec<Vec<f32>>, Vec<f32>, Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>);

fn plain_draft(
    config: &Config,
    weights: &Weights<'_>,
    state: &State,
    main_weights: &MainWeights<'_>,
    anchor: u32,
    p0: u32,
) -> PlainDraft {
    let embed = |id: u32| {
        let mut row = vec![0.0f32; config.n_embd];
        main_weights.token_embd.decode_row(id as usize, &mut row);
        row
    };
    let mut ids = vec![anchor];
    ids.extend(std::iter::repeat_n(config.noise_token, config.block - 1));
    let (hidden, routes) = plain_block(config, weights, state, &ids, p0, embed);
    let mut tokens = Vec::new();
    let mut logits = Vec::new();
    let mut confidence = Vec::new();
    let mut prev = anchor;
    for row_hidden in &hidden {
        let normed = plain_norm(row_hidden, &weights.output_norm, config.eps);
        let mut row = plain_matvec(&main_weights.output, &normed);
        let mut e = vec![0.0f32; config.markov_rank];
        weights.markov_w1.decode_row(prev as usize, &mut e);
        let bias = plain_matvec(&weights.markov_w2, &e);
        for (out, &b) in row.iter_mut().zip(&bias) {
            *out += b;
        }
        let mut best = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (id, &v) in row.iter().enumerate() {
            if v > best_value {
                best_value = v;
                best = id;
            }
        }
        tokens.push(best as u32);
        logits.push(row);
        let mut logit = 0.0f64;
        for (d, &v) in row_hidden.iter().enumerate() {
            logit += f64::from(v) * f64::from(weights.conf_proj[d]);
        }
        for (d, &v) in e.iter().enumerate() {
            logit += f64::from(v) * f64::from(weights.conf_proj[config.n_embd + d]);
        }
        confidence.push((1.0 / (1.0 + (-logit).exp())) as f32);
        prev = best as u32;
    }
    (tokens, logits, confidence, hidden, routes)
}

#[test]
fn the_heads_match_a_plain_calculation() {
    let main_gguf = open("heads-main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
    let main_weights = MainWeights::load(&main_gguf, &main).expect("the main weights");
    let drafter = Synthetic::tiny(1);
    let gguf = open("heads-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let reference = Reference::new(&config, &weights);
    let mut state = State::new(&config);
    let width = config.target_layers.len() * config.n_embd;
    let taps: Vec<Vec<f32>> = (0..15)
        .map(|p| (0..width).map(|i| (((p * 7 + i * 11) % 41) as f32 - 20.0) * 0.02).collect())
        .collect();
    reference.seed(&mut state, 0, &taps);
    let anchor = 5u32;
    let p0 = 15u32;
    let embed = |id: u32| {
        let mut row = vec![0.0f32; config.n_embd];
        main_weights.token_embd.decode_row(id as usize, &mut row);
        row
    };
    let head = |x: &[f32]| plain_matvec(&main_weights.output, x);
    let got = reference.draft(&state, anchor, p0, embed, head);
    let (want_tokens, want_logits, want_confidence, want_hidden, want_routes) =
        plain_draft(&config, &weights, &state, &main_weights, anchor, p0);
    assert_eq!(got.tokens, want_tokens);
    assert_eq!(got.routes, want_routes);
    assert_eq!(got.logits.len(), config.block);
    assert_eq!(got.confidence.len(), config.block);
    for r in 0..config.block {
        close(&got.hidden[r], &want_hidden[r], &format!("hidden {r}"));
        close(&got.logits[r], &want_logits[r], &format!("logits {r}"));
        assert!((got.confidence[r] - want_confidence[r]).abs() < 1e-5, "confidence {r}");
        assert!(got.confidence[r] > 0.0 && got.confidence[r] < 1.0, "confidence {r}");
        assert!((got.tokens[r] as usize) < config.n_vocab);
    }
}

#[test]
fn the_block_matches_a_plain_calculation() {
    let main_gguf = open("block-main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main description");
    let main_weights = MainWeights::load(&main_gguf, &main).expect("the main weights");
    let drafter = Synthetic::tiny(1);
    let gguf = open("block-drafter", drafter.bytes());
    let config = Config::from_gguf(&gguf).expect("the description");
    let weights = Weights::load(&gguf, &config).expect("the tensors");
    let reference = Reference::new(&config, &weights);
    let mut state = State::new(&config);
    let width = config.target_layers.len() * config.n_embd;
    let taps: Vec<Vec<f32>> = (0..15)
        .map(|p| (0..width).map(|i| (((p * 7 + i * 11) % 41) as f32 - 20.0) * 0.02).collect())
        .collect();
    reference.seed(&mut state, 0, &taps);
    let mut ids = vec![config.noise_token; config.block];
    ids[0] = 5;
    let p0 = 15u32;
    let embed = |id: u32| {
        let mut row = vec![0.0f32; config.n_embd];
        main_weights.token_embd.decode_row(id as usize, &mut row);
        row
    };
    let got = reference.block(&state, &ids, p0, embed);
    let (want_hidden, want_routes) = plain_block(&config, &weights, &state, &ids, p0, embed);
    assert_eq!(got.routes, want_routes);
    assert_eq!(got.hidden.len(), config.block);
    for (r, (g, w)) in got.hidden.iter().zip(&want_hidden).enumerate() {
        close(g, w, &format!("block hidden row {r}"));
    }
}
