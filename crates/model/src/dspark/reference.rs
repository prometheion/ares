//! The CPU reference of a DSpark draft pass. Ported from Project Maya's
//! `tools/ds4/dspark_ref.py` (commit `58ad9406b09306780e809c23f8ec70463f398b73`, MIT).

use crate::deepseek41::reference::ops::{
    bf16_round, dot_f64, fp8_round, rms_row, rope, rope_frequencies, silu_f32,
};
use crate::dspark::config::Config;
use crate::dspark::weights::Weights;
use crate::reference::{matmul, sigmoid};

/// The fixed ring state of the drafter, one sliding window per block.
#[derive(Clone, Debug)]
pub struct State {
    rings: Vec<Vec<Option<Vec<f32>>>>,
    positions: Vec<Vec<u64>>,
    window: usize,
}

impl State {
    pub fn new(c: &Config) -> Self {
        Self {
            rings: vec![vec![None; c.window]; c.n_layer],
            positions: vec![vec![u64::MAX; c.window]; c.n_layer],
            window: c.window,
        }
    }

    fn row(&self, block: usize, position: u32) -> Option<&[f32]> {
        let slot = position as usize % self.window;
        (self.positions[block][slot] == u64::from(position))
            .then(|| self.rings[block][slot].as_deref())
            .flatten()
    }

    fn seed_one(&mut self, block: usize, position: u32, row: Vec<f32>) {
        let slot = position as usize % self.window;
        self.rings[block][slot] = Some(row);
        self.positions[block][slot] = u64::from(position);
    }
}

/// A draft block's result: the drafted tokens, their confidences, the
/// collapsed hidden rows before the final norm and the routed experts.
#[derive(Clone, Debug)]
pub struct Draft {
    pub tokens: Vec<u32>,
    pub confidence: Vec<f32>,
    pub hidden: Vec<Vec<f32>>,
    pub routes: Vec<Vec<Vec<u32>>>,
}

/// The CPU DSpark drafter over one mapped drafter file.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    c: &'a Config,
    w: &'a Weights<'g>,
    threads: usize,
    freqs: Vec<f64>,
}

impl<'a, 'g> Reference<'a, 'g> {
    pub fn new(c: &'a Config, w: &'a Weights<'g>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let freqs = rope_frequencies(c.rope_dim, 0, f64::from(c.rope_base), 1.0, 0.0, 0.0);
        Self { c, w, threads, freqs }
    }

    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Feeds the taps of `taps` (each `target_layers.len() * n_embd` values,
    /// the mean of the target hyper-connection streams), for consecutive
    /// positions `start..start+taps.len()`, into the block rings.
    pub fn seed(&self, state: &mut State, start: u32, taps: &[Vec<f32>]) {
        let c = self.c;
        let n = c.n_embd;
        let hd = c.head_dim;
        let rd = c.rope_dim;
        let width = c.target_layers.len() * n;
        for (i, tap) in taps.iter().enumerate() {
            assert_eq!(tap.len(), width, "a tap row has {width} values");
            let z = matmul(self.threads, &self.w.fc, tap, 1);
            let main_x = rms_row(&z, &self.w.fc_out_norm, c.eps);
            let pos = start.wrapping_add(i as u32);
            for (b, layer) in self.w.layers.iter().enumerate() {
                let mut kv = matmul(self.threads, &layer.kv, &main_x, 1);
                kv = rms_row(&kv, &layer.kv_a_norm, c.eps);
                rope(&mut kv[hd - rd..], &self.freqs, pos as usize, false);
                fp8_round(&mut kv, 32);
                state.seed_one(b, pos, kv);
            }
        }
    }

    /// Runs one `block`-row pass `[anchor, noise, ...]` at positions
    /// `p0..p0+block` without modifying `state`. `embed` returns the target
    /// model's embedding row for a token; `head` maps a normalized hidden row
    /// to the target vocabulary's logits.
    pub fn draft(
        &self,
        state: &State,
        anchor: u32,
        p0: u32,
        embed: impl Fn(u32) -> Vec<f32>,
        head: impl Fn(&[f32]) -> Vec<f32>,
    ) -> Draft {
        let c = self.c;
        let n = c.n_embd;
        let hc = c.hc.count;
        let t = c.block;
        let positions: Vec<u32> = (0..t as u32).map(|i| p0 + i).collect();
        let ids: Vec<u32> =
            std::iter::once(anchor).chain(std::iter::repeat_n(c.noise_token, t - 1)).collect();
        let mut h: Vec<Vec<f32>> = ids
            .iter()
            .map(|&id| {
                let row: Vec<f32> = embed(id).into_iter().map(bf16_round).collect();
                assert_eq!(row.len(), n, "an embedding has {n} values");
                row.repeat(hc)
            })
            .collect();
        let mut pre: Vec<Vec<f32>> = (0..t)
            .map(|_| {
                let mut v = vec![0.0f32; hc];
                v[0] = 1.0;
                v
            })
            .collect();
        let mut routes = Vec::with_capacity(t);
        for (b, lw) in self.w.layers.iter().enumerate() {
            let mut a_pre = Vec::with_capacity(t);
            let mut a_post = Vec::with_capacity(t);
            let mut a_comb = Vec::with_capacity(t);
            let mut x_attn = Vec::with_capacity(t);
            for r in 0..t {
                let (pr, po, co) =
                    self.hc_mixes(&h[r], &lw.hc_attn_fn, &lw.hc_attn_base, &lw.hc_attn_scale);
                let mut x = vec![0.0f32; n];
                for s in 0..hc {
                    for d in 0..n {
                        x[d] += pre[r][s] * h[r][s * n + d];
                    }
                }
                x_attn.push(rms_row(&x, &lw.attn_norm, c.eps));
                a_pre.push(pr);
                a_post.push(po);
                a_comb.push(co);
            }
            // Attention, all rows of the block see the ring and the whole block.
            let mut q = Vec::with_capacity(t);
            let mut block_kv = Vec::with_capacity(t);
            for r in 0..t {
                let qr =
                    rms_row(&matmul(self.threads, &lw.q_a, &x_attn[r], 1), &lw.q_a_norm, c.eps);
                let mut qr_head = matmul(self.threads, &lw.q_b, &qr, 1);
                for hh in 0..c.n_head {
                    let part = &mut qr_head[hh * c.head_dim..(hh + 1) * c.head_dim];
                    rope(
                        &mut part[c.head_dim - c.rope_dim..],
                        &self.freqs,
                        positions[r] as usize,
                        false,
                    );
                }
                q.push(qr_head);
                let mut kv = matmul(self.threads, &lw.kv, &x_attn[r], 1);
                kv = rms_row(&kv, &lw.kv_a_norm, c.eps);
                rope(&mut kv[c.head_dim - c.rope_dim..], &self.freqs, positions[r] as usize, false);
                fp8_round(&mut kv, 32);
                block_kv.push(kv);
            }
            let ring_start = p0.saturating_sub(c.window as u32);
            let ring: Vec<&[f32]> = (ring_start..p0).filter_map(|p| state.row(b, p)).collect();
            let scale = (c.head_dim as f64).powf(-0.5);
            let mut o = Vec::with_capacity(t);
            for r in 0..t {
                let mut out = vec![0.0f32; c.n_head * c.head_dim];
                for hh in 0..c.n_head {
                    let qh = &q[r][hh * c.head_dim..(hh + 1) * c.head_dim];
                    let sink = f64::from(lw.attn_sinks[hh]);
                    let mut logits = Vec::with_capacity(ring.len() + t);
                    let mut m = sink;
                    for key in ring.iter().copied().chain(block_kv.iter().map(Vec::as_slice)) {
                        let s = dot_f64(qh, key) * scale;
                        logits.push(s);
                        if s > m {
                            m = s;
                        }
                    }
                    let mut den = (sink - m).exp();
                    let mut acc = vec![0.0f64; c.head_dim];
                    for (i, &s) in logits.iter().enumerate() {
                        let p = (s - m).exp();
                        den += p;
                        let key = if i < ring.len() {
                            ring[i]
                        } else {
                            block_kv[i - ring.len()].as_slice()
                        };
                        for d in 0..c.head_dim {
                            acc[d] += p * f64::from(key[d]);
                        }
                    }
                    for d in 0..c.head_dim {
                        out[hh * c.head_dim + d] = (acc[d] / den) as f32;
                    }
                    let part = &mut out[hh * c.head_dim..(hh + 1) * c.head_dim];
                    rope(
                        &mut part[c.head_dim - c.rope_dim..],
                        &self.freqs,
                        positions[r] as usize,
                        true,
                    );
                    fp8_round(part, 32);
                }
                let group_cols = c.n_head * c.head_dim / c.output_groups;
                let mut joined = Vec::with_capacity(c.output_groups * c.output_lora_rank);
                for g in 0..c.output_groups {
                    let w = lw.output_a.slice(g * c.output_lora_rank..(g + 1) * c.output_lora_rank);
                    let part =
                        matmul(self.threads, &w, &out[g * group_cols..(g + 1) * group_cols], 1);
                    joined.extend_from_slice(&part);
                }
                o.push(matmul(self.threads, &lw.output_b, &joined, 1));
            }
            // HC post after attention.
            h = (0..t)
                .map(|r| {
                    let mut new = vec![0.0f32; hc * n];
                    for k in 0..hc {
                        for d in 0..n {
                            let mut v = a_post[r][k] * o[r][d];
                            for j in 0..hc {
                                v += a_comb[r][j * hc + k] * h[r][j * n + d];
                            }
                            new[k * n + d] = v;
                        }
                    }
                    new
                })
                .collect();
            // FFN mix and MoE; the FFN input uses the attention pre (a_pre),
            // as in the single-pass graph.
            let mut f_pre = Vec::with_capacity(t);
            let mut f_post = Vec::with_capacity(t);
            let mut f_comb = Vec::with_capacity(t);
            let mut x_ffn = Vec::with_capacity(t);
            for r in 0..t {
                let (pr, po, co) =
                    self.hc_mixes(&h[r], &lw.hc_ffn_fn, &lw.hc_ffn_base, &lw.hc_ffn_scale);
                let mut x = vec![0.0f32; n];
                for s in 0..hc {
                    for d in 0..n {
                        x[d] += a_pre[r][s] * h[r][s * n + d];
                    }
                }
                x_ffn.push(rms_row(&x, &lw.ffn_norm, c.eps));
                f_pre.push(pr);
                f_post.push(po);
                f_comb.push(co);
            }
            let mut moe_out = Vec::with_capacity(t);
            let mut block_routes = Vec::with_capacity(t);
            for x_r in &x_ffn {
                let (y, ids) = self.moe(b, lw, x_r);
                block_routes.push(ids);
                moe_out.push(y);
            }
            routes.push(block_routes);
            h = (0..t)
                .map(|r| {
                    let mut new = vec![0.0f32; hc * n];
                    for k in 0..hc {
                        for d in 0..n {
                            let mut v = f_post[r][k] * moe_out[r][d];
                            for j in 0..hc {
                                v += f_comb[r][j * hc + k] * h[r][j * n + d];
                            }
                            new[k * n + d] = v;
                        }
                    }
                    new
                })
                .collect();
            pre = f_pre;
        }
        // Final collapse with the last FFN pre, without norm: the confidence
        // input. Logits use a normalized copy.
        let mut hidden = Vec::with_capacity(t);
        for r in 0..t {
            let mut xh = vec![0.0f32; n];
            for s in 0..hc {
                for d in 0..n {
                    xh[d] += pre[r][s] * h[r][s * n + d];
                }
            }
            hidden.push(xh);
        }
        let mut tokens = Vec::with_capacity(t);
        let mut confidence = Vec::with_capacity(t);
        let mut prev = anchor;
        for hidden_r in &hidden {
            let normed = rms_row(hidden_r, &self.w.output_norm, c.eps);
            let base = head(&normed);
            assert_eq!(base.len(), c.n_vocab, "the target head has {} values", c.n_vocab);
            let mut e = vec![0.0f32; c.markov_rank];
            self.w.markov_w1.decode_row(prev as usize, &mut e);
            let bias = matmul(self.threads, &self.w.markov_w2, &e, 1);
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, (&b, &c)) in base.iter().zip(&bias).enumerate() {
                let v = b + c;
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            let token = best as u32;
            tokens.push(token);
            let mut conf = 0.0f64;
            for d in 0..n {
                conf += f64::from(hidden_r[d]) * f64::from(self.w.conf_proj[d]);
            }
            for d in 0..c.markov_rank {
                conf += f64::from(e[d]) * f64::from(self.w.conf_proj[n + d]);
            }
            confidence.push(sigmoid(conf) as f32);
            prev = token;
        }
        Draft { tokens, confidence, hidden, routes }
    }

    fn hc_mixes(
        &self,
        h: &[f32],
        fn_w: &crate::files::Matrix<'_>,
        base: &[f32],
        scale: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = self.c;
        let hc = c.hc.count;
        let eps = c.hc.epsilon;
        let sum_sq: f64 = h.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let r = 1.0 / (sum_sq / h.len() as f64 + f64::from(c.eps)).sqrt();
        let raw = matmul(self.threads, fn_w, h, 1);
        let m: Vec<f32> = raw.iter().map(|&v| (f64::from(v) * r) as f32).collect();
        let mut pre = vec![0.0f32; hc];
        let mut post = vec![0.0f32; hc];
        for s in 0..hc {
            pre[s] = (sigmoid(f64::from(m[s] * scale[0] + base[s])) as f32) + eps;
            post[s] = (2.0 * sigmoid(f64::from(m[hc + s] * scale[1] + base[hc + s]))) as f32;
        }
        let mut comb = vec![0.0f64; hc * hc];
        for j in 0..hc {
            let mut row = vec![0.0f64; hc];
            let mut max = f64::NEG_INFINITY;
            for k in 0..hc {
                let v = f64::from(m[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k]);
                row[k] = v;
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f64;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            for k in 0..hc {
                comb[j * hc + k] = row[k] / sum + f64::from(eps);
            }
        }
        for k in 0..hc {
            let col: f64 = (0..hc).map(|j| comb[j * hc + k]).sum();
            let den = col + f64::from(eps);
            for j in 0..hc {
                comb[j * hc + k] /= den;
            }
        }
        for _ in 1..c.hc.sinkhorn_iterations {
            for j in 0..hc {
                let row: f64 = (0..hc).map(|k| comb[j * hc + k]).sum();
                let den = row + f64::from(eps);
                for k in 0..hc {
                    comb[j * hc + k] /= den;
                }
            }
            for k in 0..hc {
                let col: f64 = (0..hc).map(|j| comb[j * hc + k]).sum();
                let den = col + f64::from(eps);
                for j in 0..hc {
                    comb[j * hc + k] /= den;
                }
            }
        }
        (pre, post, comb.iter().map(|&v| v as f32).collect())
    }

    fn moe(
        &self,
        layer: usize,
        lw: &crate::dspark::weights::LayerWeights<'_>,
        x: &[f32],
    ) -> (Vec<f32>, Vec<u32>) {
        let c = self.c;
        let e = &c.experts;
        let n = c.n_embd;
        let logits = matmul(self.threads, &lw.router, x, 1);
        let scores: Vec<f32> = logits
            .iter()
            .map(|&v| {
                let x = f64::from(v);
                let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                sp.sqrt() as f32
            })
            .collect();
        let biased: Vec<f32> = scores.iter().zip(&lw.router_bias).map(|(&s, &b)| s + b).collect();
        let mut order: Vec<usize> = (0..e.count).collect();
        order.sort_by(|&i, &j| biased[j].total_cmp(&biased[i]).then(i.cmp(&j)));
        let picked = &order[..e.used];
        let sum: f64 = picked.iter().map(|&i| f64::from(scores[i])).sum();
        let weights: Vec<f32> = picked
            .iter()
            .map(|&i| (f64::from(scores[i]) / (sum + 1e-20) * f64::from(e.weights_scale)) as f32)
            .collect();
        let mut y = vec![0.0f32; n];
        let limit = c.clamp_exp[layer];
        for (&expert, &weight) in picked.iter().zip(&weights) {
            let gate_m = lw.gate_exps.expert(expert);
            let up_m = lw.up_exps.expert(expert);
            let down_m = lw.down_exps.expert(expert);
            let mut g = matmul(self.threads, &gate_m, x, 1);
            let mut u = matmul(self.threads, &up_m, x, 1);
            for v in g.iter_mut() {
                *v = v.min(limit);
            }
            for v in u.iter_mut() {
                *v = v.clamp(-limit, limit);
            }
            let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu_f32(g) * u).collect();
            let down = matmul(self.threads, &down_m, &h, 1);
            for i in 0..n {
                y[i] += weight * down[i];
            }
        }
        let mut g = matmul(self.threads, &lw.shared_gate, x, 1);
        let mut u = matmul(self.threads, &lw.shared_up, x, 1);
        let lim = c.clamp_shexp[layer];
        for v in g.iter_mut() {
            *v = v.min(lim);
        }
        for v in u.iter_mut() {
            *v = v.clamp(-lim, lim);
        }
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu_f32(g) * u).collect();
        let d = matmul(self.threads, &lw.shared_down, &h, 1);
        for i in 0..n {
            y[i] += d[i];
        }
        (y, picked.iter().map(|&i| i as u32).collect())
    }
}
