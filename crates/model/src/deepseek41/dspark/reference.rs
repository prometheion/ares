//! The CPU reference of a DSpark drafter: its main-KV rings, its block pass and
//! the hidden rows its heads read.

use crate::deepseek41::dspark::config::Config;
use crate::deepseek41::dspark::weights::{Layer, Weights};
use crate::deepseek41::reference::pieces::{rope_apply, rope_frequencies, round8};
use crate::deepseek41::reference::{
    hc_mix_values, hc_read_values, hc_write_values, swiglu_clamped,
};
use crate::deepseek41::weights::MoeWeights;
use crate::reference::{dot, matmul, rms_norm, softplus, widen};

type RingSlot = Option<(u32, Vec<f32>)>;
type Ring = Vec<RingSlot>;

/// The main-KV rings of the drafter, one ring of `window` positions per block.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    window: usize,
    rings: Vec<Ring>,
}

impl State {
    /// Empty rings for `config`.
    pub fn new(config: &Config) -> Self {
        Self {
            window: config.window,
            rings: (0..config.n_layer).map(|_| vec![None; config.window]).collect(),
        }
    }

    /// The ring width in positions.
    pub fn window(&self) -> usize {
        self.window
    }

    /// The positions held in `layer`'s ring, oldest first.
    pub fn ring_positions(&self, layer: usize) -> Vec<u32> {
        let mut positions: Vec<u32> = self.rings[layer]
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(pos, _)| *pos))
            .collect();
        positions.sort_unstable();
        positions
    }

    /// The ring latent of `layer` at `position`, when the slot holds it.
    pub fn ring(&self, layer: usize, position: u32) -> Option<&[f32]> {
        let (pos, values) = self.rings[layer][position as usize % self.window].as_ref()?;
        (*pos == position).then_some(values.as_slice())
    }

    fn set(&mut self, layer: usize, position: u32, values: Vec<f32>) {
        self.rings[layer][position as usize % self.window] = Some((position, values));
    }

    /// The ring cells of `layer` that a row at `p0` reads: the newest
    /// `window` main positions before `p0`, oldest first.
    fn ring_rows(&self, layer: usize, p0: u32) -> Vec<(u32, &[f32])> {
        let mut rows: Vec<(u32, &[f32])> = self.rings[layer]
            .iter()
            .filter_map(|slot| slot.as_ref())
            .filter(|(pos, _)| *pos < p0 && u64::from(*pos) + self.window as u64 >= u64::from(p0))
            .map(|(pos, values)| (*pos, values.as_slice()))
            .collect();
        rows.sort_unstable_by_key(|(pos, _)| *pos);
        rows
    }
}

/// What one block pass produces before the heads: the collapsed hidden row of
/// every draft and the experts each layer picked.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockOut {
    /// The collapsed streams before `output_norm`, one `n_embd` row per draft.
    pub hidden: Vec<Vec<f32>>,
    /// The picked experts of every layer and draft row.
    pub routes: Vec<Vec<Vec<u32>>>,
}

/// The CPU DSpark drafter over one mapped drafter file.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    freqs: Vec<f32>,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, loaded for `config`.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        let freqs =
            rope_frequencies(config.rope_dim, 0, f64::from(config.rope_base), 1.0, 0.0, 0.0);
        Self { config, weights, freqs }
    }

    /// Feeds the target model's taps into every layer's ring. `taps[j]` is
    /// the concatenated mean streams of the target layers for the main token
    /// at position `start_pos + j`, and each tap has `targets * n_embd`
    /// values.
    pub fn seed(&self, state: &mut State, start_pos: u32, taps: &[Vec<f32>]) {
        let c = self.config;
        assert_eq!(state.window, c.window, "the state belongs to another drafter");
        assert_eq!(state.rings.len(), c.n_layer, "the state has another block count");
        let width = c.target_layers.len() * c.n_embd;
        for (i, tap) in taps.iter().enumerate() {
            assert_eq!(tap.len(), width, "a tap row has {width} values");
            let pos = start_pos
                .checked_add(i as u32)
                .expect("a ring position fits in a 32-bit token position");
            let z = matmul(1, &self.weights.fc, tap, 1);
            let main_x = self.rms(&z, &self.weights.enc_output_norm);
            for (layer, lw) in self.weights.layers.iter().enumerate() {
                let mut kv = self.rms(&matmul(1, &lw.kv, &main_x, 1), &lw.kv_a_norm);
                rope_apply(&mut kv[c.head_dim - c.rope_dim..], &self.freqs, pos as usize, false);
                round8(&mut kv);
                state.set(layer, pos, kv);
            }
        }
    }

    /// Runs one block pass of `config.block` rows over `ids` at positions
    /// `p0..p0 + rows` and returns the hidden rows and routes. `embed` gives
    /// the target model's embedding row for a token.
    pub fn block(
        &self,
        state: &State,
        ids: &[u32],
        p0: u32,
        embed: impl Fn(u32) -> Vec<f32>,
    ) -> BlockOut {
        let c = self.config;
        let n = c.n_embd;
        let hc = c.hc.count;
        let rows = ids.len();
        assert_eq!(rows, c.block, "a draft block has {} rows", c.block);
        assert_eq!(state.rings.len(), c.n_layer, "the state has another block count");
        let mut h: Vec<Vec<f32>> = Vec::with_capacity(rows);
        for &id in ids {
            let row = embed(id);
            assert_eq!(row.len(), n, "an embedding row has {n} values");
            let mut streams = vec![0.0f32; hc * n];
            for s in 0..hc {
                streams[s * n..(s + 1) * n].copy_from_slice(&row);
            }
            h.push(streams);
        }
        let mut pre: Vec<Vec<f32>> = (0..rows)
            .map(|_| {
                let mut p = vec![0.0f32; hc];
                p[0] = 1.0;
                p
            })
            .collect();
        let positions: Vec<u32> = (0..rows)
            .map(|r| p0.checked_add(r as u32).expect("a draft position fits in 32 bits"))
            .collect();
        let mut routes = Vec::with_capacity(c.n_layer);
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            let mut attn_mix = Vec::with_capacity(rows);
            let mut attn_in = Vec::with_capacity(rows);
            for r in 0..rows {
                let mixes = hc_mix_values(
                    n,
                    hc,
                    c.eps,
                    c.hc.epsilon,
                    c.hc.sinkhorn_iterations,
                    &lw.hc_attn,
                    &h[r],
                );
                let collapsed = hc_read_values(n, hc, &h[r], &pre[r]);
                attn_in.push(self.rms(&collapsed, &lw.attn_norm));
                attn_mix.push(mixes);
            }
            let attn_out = self.attention(layer, lw, state, &attn_in, &positions);
            let mut after_attn = Vec::with_capacity(rows);
            for r in 0..rows {
                after_attn.push(hc_write_values(
                    n,
                    hc,
                    &h[r],
                    &attn_out[r],
                    &attn_mix[r].post,
                    &attn_mix[r].comb,
                ));
            }
            let mut ffn_mix = Vec::with_capacity(rows);
            let mut ffn_in = Vec::with_capacity(rows);
            for r in 0..rows {
                let mixes = hc_mix_values(
                    n,
                    hc,
                    c.eps,
                    c.hc.epsilon,
                    c.hc.sinkhorn_iterations,
                    &lw.hc_ffn,
                    &after_attn[r],
                );
                let collapsed = hc_read_values(n, hc, &after_attn[r], &attn_mix[r].pre);
                ffn_in.push(self.rms(&collapsed, &lw.ffn_norm));
                ffn_mix.push(mixes);
            }
            let mut layer_routes = Vec::with_capacity(rows);
            let mut next_h = Vec::with_capacity(rows);
            for r in 0..rows {
                let (moe_out, picked) = self.moe(layer, &lw.moe, &ffn_in[r]);
                layer_routes.push(picked);
                next_h.push(hc_write_values(
                    n,
                    hc,
                    &after_attn[r],
                    &moe_out,
                    &ffn_mix[r].post,
                    &ffn_mix[r].comb,
                ));
            }
            routes.push(layer_routes);
            h = next_h;
            pre = ffn_mix.iter().map(|mixes| mixes.pre.clone()).collect();
        }
        let hidden = (0..rows).map(|r| hc_read_values(n, hc, &h[r], &pre[r])).collect();
        BlockOut { hidden, routes }
    }

    fn rms(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        rms_norm(x, weight, self.config.eps, &mut out);
        out
    }

    fn attention(
        &self,
        layer: usize,
        lw: &Layer<'_>,
        state: &State,
        inputs: &[Vec<f32>],
        positions: &[u32],
    ) -> Vec<Vec<f32>> {
        let c = self.config;
        let hd = c.head_dim;
        let rd = c.rope_dim;
        let q_dim = c.n_head * hd;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut queries = Vec::with_capacity(inputs.len());
        let mut block_kv = Vec::with_capacity(inputs.len());
        for (r, input) in inputs.iter().enumerate() {
            let qr = self.rms(&matmul(1, &lw.q_a, input, 1), &lw.q_a_norm);
            let mut q = matmul(1, &lw.q_b, &qr, 1);
            for h in 0..c.n_head {
                rope_apply(
                    &mut q[h * hd + hd - rd..(h + 1) * hd],
                    &self.freqs,
                    positions[r] as usize,
                    false,
                );
            }
            queries.push(q);
            let mut kv = self.rms(&matmul(1, &lw.kv, input, 1), &lw.kv_a_norm);
            rope_apply(&mut kv[hd - rd..], &self.freqs, positions[r] as usize, false);
            round8(&mut kv);
            block_kv.push(kv);
        }
        let ring = state.ring_rows(layer, positions[0]);
        let keys: Vec<&[f32]> = ring
            .iter()
            .map(|(_, values)| *values)
            .chain(block_kv.iter().map(Vec::as_slice))
            .collect();
        let mut outputs = Vec::with_capacity(inputs.len());
        for r in 0..inputs.len() {
            let mut heads = vec![0.0f32; q_dim];
            for h in 0..c.n_head {
                let qh = &queries[r][h * hd..(h + 1) * hd];
                let qw = widen(qh);
                let sink = f64::from(lw.attn_sinks[h]);
                let mut max = sink;
                let mut scores = Vec::with_capacity(keys.len());
                for key in &keys {
                    let score = dot(&qw, key) * scale;
                    scores.push(score);
                    max = max.max(score);
                }
                let mut den = (sink - max).exp();
                let mut acc = vec![0.0f64; hd];
                for (key, &score) in keys.iter().zip(&scores) {
                    let weight = (score - max).exp();
                    den += weight;
                    for (acc, &v) in acc.iter_mut().zip(*key) {
                        *acc += weight * f64::from(v);
                    }
                }
                let head = &mut heads[h * hd..(h + 1) * hd];
                for (out, &v) in head.iter_mut().zip(&acc) {
                    *out = (v / den) as f32;
                }
                rope_apply(&mut head[hd - rd..], &self.freqs, positions[r] as usize, true);
            }
            round8(&mut heads);
            let group_cols = q_dim / c.output_groups;
            let mut joined = Vec::with_capacity(c.output_groups * c.output_lora_rank);
            for g in 0..c.output_groups {
                let w = lw.output_a.slice(g * c.output_lora_rank..(g + 1) * c.output_lora_rank);
                let part = matmul(1, &w, &heads[g * group_cols..(g + 1) * group_cols], 1);
                joined.extend_from_slice(&part);
            }
            outputs.push(matmul(1, &lw.output_b, &joined, 1));
        }
        outputs
    }

    fn moe(&self, layer: usize, moe: &MoeWeights<'_>, x: &[f32]) -> (Vec<f32>, Vec<u32>) {
        let c = self.config;
        let e = &c.experts;
        let logits = matmul(1, &moe.router, x, 1);
        let scores: Vec<f32> =
            logits.iter().map(|&v| softplus(f64::from(v)).sqrt() as f32).collect();
        let biased = |id: usize| scores[id] + moe.router_bias[id];
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| biased(b).total_cmp(&biased(a)).then(a.cmp(&b)));
        let picked = &order[..e.used];
        let ids: Vec<u32> = picked.iter().map(|&id| id as u32).collect();
        let sum: f64 = picked.iter().map(|&id| f64::from(scores[id])).sum();
        let scale = f64::from(e.weights_scale);
        let weights: Vec<f32> = if e.used > 1 {
            picked
                .iter()
                .map(|&id| (scale * f64::from(scores[id]) / (sum + 1e-20)) as f32)
                .collect()
        } else {
            picked.iter().map(|&id| (scale * f64::from(scores[id])) as f32).collect()
        };
        let n = c.n_embd;
        let mut routed = vec![0.0f64; n];
        for (&expert, &weight) in ids.iter().zip(&weights) {
            let out = self.expert_ffn(layer, moe, expert as usize, x);
            for (sum, &v) in routed.iter_mut().zip(&out) {
                *sum += f64::from(weight) * f64::from(v);
            }
        }
        let shared =
            self.ffn(&moe.shared_gate, &moe.shared_up, &moe.shared_down, x, c.clamp_shexp[layer]);
        let output =
            routed.into_iter().zip(&shared).map(|(r, &s)| (r + f64::from(s)) as f32).collect();
        (output, ids)
    }

    fn expert_ffn(&self, layer: usize, moe: &MoeWeights<'_>, expert: usize, x: &[f32]) -> Vec<f32> {
        self.ffn(
            &moe.gate_exps.expert(expert),
            &moe.up_exps.expert(expert),
            &moe.down_exps.expert(expert),
            x,
            self.config.clamp_exp[layer],
        )
    }

    fn ffn(
        &self,
        gate: &crate::files::Matrix<'_>,
        up: &crate::files::Matrix<'_>,
        down: &crate::files::Matrix<'_>,
        x: &[f32],
        limit: f32,
    ) -> Vec<f32> {
        let g = matmul(1, gate, x, 1);
        let u = matmul(1, up, x, 1);
        let act = swiglu_clamped(&g, &u, limit);
        matmul(1, down, &act, 1)
    }
}
