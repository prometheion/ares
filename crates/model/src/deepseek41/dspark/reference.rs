//! The CPU reference of a DSpark drafter: its main-KV rings, its block pass and
//! the hidden rows its heads read.

use crate::deepseek41::dspark::config::Config;
use crate::deepseek41::dspark::weights::{Layer, Weights};
use crate::deepseek41::reference::pieces::{rope_apply, rope_frequencies, round8};
use crate::deepseek41::reference::{
    Rounding, hc_mix_values, hc_read_values, hc_write_values, swiglu_clamped,
};
use crate::deepseek41::weights::MoeWeights;
use crate::reference::{dot, matmul, rms_norm, sigmoid, softplus, widen};

type RingSlot = Option<(u32, Vec<f32>)>;
type Ring = Vec<RingSlot>;

/// The main-KV rings of the drafter, one ring of `window` positions per block.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    window: usize,
    rings: Vec<Ring>,
    last: Option<u32>,
}

impl State {
    /// Empty rings for `config`.
    pub fn new(config: &Config) -> Self {
        Self {
            window: config.window,
            rings: (0..config.n_layer).map(|_| vec![None; config.window]).collect(),
            last: None,
        }
    }

    /// The ring width in positions.
    pub fn window(&self) -> usize {
        self.window
    }

    /// The position of the last accepted row written to the rings.
    pub fn last_position(&self) -> Option<u32> {
        self.last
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

/// The choices of a draft window that had a tie at their border.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftTies {
    /// Expert pick borders that tied, as `(row, layer)`.
    pub picks: Vec<(usize, usize)>,
    /// Draft token argmaxes that tied another token, by row.
    pub tokens: Vec<usize>,
}

/// What one block pass produces before the heads: the collapsed hidden row of
/// every draft and the experts each layer picked.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockOut {
    /// The collapsed streams before `output_norm`, one `n_embd` row per draft.
    pub hidden: Vec<Vec<f32>>,
    /// The picked experts of every layer and draft row.
    pub routes: Vec<Vec<Vec<u32>>>,
    /// Expert pick borders that tied, as `(row, layer)`.
    pub pick_ties: Vec<(usize, usize)>,
}

/// One draft block: the drafted tokens, their logits, confidences and hidden
/// rows, and the experts each layer picked.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    /// The drafted tokens, one per block row, chosen greedily (lower id on a
    /// tie). The anchor precedes them and is the Markov chain's first input.
    pub tokens: Vec<u32>,
    /// The base plus Markov logits of every draft row, `n_vocab` values each.
    pub logits: Vec<Vec<f32>>,
    /// The confidence head's chance for every draft row.
    pub confidence: Vec<f32>,
    /// The collapsed hidden rows before `output_norm`.
    pub hidden: Vec<Vec<f32>>,
    /// The picked experts of every layer and draft row.
    pub routes: Vec<Vec<Vec<u32>>>,
    /// The expert-pick and token borders that tied.
    pub ties: DraftTies,
}

/// Picks the `config.experts.used` experts with the largest `score + bias`,
/// largest first and equal ones by lower id first, and weighs them with
/// `scale * score / (sum of picked scores + 1e-20)` (the division is left out
/// for a single pick, as in the model's `Gate.forward` and the main
/// reference). The last flag says whether the choice had a tie at its border.
pub fn pick_experts(config: &Config, scores: &[f32], bias: &[f32]) -> (Vec<u32>, Vec<f32>, bool) {
    let e = &config.experts;
    assert_eq!(scores.len(), e.count, "one score per expert");
    assert_eq!(bias.len(), e.count, "one bias per expert");
    assert!(e.used > 0 && e.used <= e.count, "the number of picks must fit the experts");
    let biased = |id: usize| scores[id] + bias[id];
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| biased(b).total_cmp(&biased(a)).then(a.cmp(&b)));
    let picked = &order[..e.used];
    let ids: Vec<u32> = picked.iter().map(|&id| id as u32).collect();
    let tie = if e.used == e.count {
        false
    } else {
        let border = biased(picked[e.used - 1]);
        order[e.used..].iter().any(|&id| biased(id) == border)
    };
    let sum: f64 = picked.iter().map(|&id| f64::from(scores[id])).sum();
    let scale = f64::from(e.weights_scale);
    let weights: Vec<f32> = if e.used > 1 {
        picked.iter().map(|&id| (scale * f64::from(scores[id]) / (sum + 1e-20)) as f32).collect()
    } else {
        picked.iter().map(|&id| (scale * f64::from(scores[id])) as f32).collect()
    };
    (ids, weights, tie)
}

/// The draft token: the largest logit, lower id first on a tie. The flag says
/// whether another token had the same largest logit.
pub fn pick_token(logits: &[f32]) -> (u32, bool) {
    assert!(!logits.is_empty(), "a vocabulary has at least one logit");
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (id, out) in logits.iter().enumerate() {
        if *out > best_value {
            best_value = *out;
            best = id;
        }
    }
    let tie = logits.iter().enumerate().any(|(id, &v)| id != best && v == best_value);
    (best as u32, tie)
}

/// The CPU DSpark drafter over one mapped drafter file.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    freqs: Vec<f32>,
    rounding: Rounding,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, loaded for `config`, with no rounding.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        let freqs =
            rope_frequencies(config.rope_dim, 0, f64::from(config.rope_base), 1.0, 0.0, 0.0);
        Self { config, weights, freqs, rounding: Rounding::Plain }
    }

    /// The maker's roundings the reference applies. `Packed` rounds the
    /// stored ring latents with `round8`; `AsTrained` also rounds the block
    /// latents and attention output and the inputs of the quantized matrices
    /// (`fc`, `wq_a`, `wq_b`, `wkv`, `wo_b`, and the routed and shared
    /// experts), as the maker's forward does; `fc` only counts among them if
    /// the maker keeps its weight in FP8. The maker's bf16 casts are not
    /// modelled, and this option was never compared with the maker's code
    /// running.
    pub fn rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }

    /// Feeds the target model's taps into every layer's ring. `taps[j]` is
    /// the concatenated mean streams of the target layers for the main token
    /// at position `start_pos + j`, and each tap has `targets * n_embd`
    /// values.
    pub fn seed(&self, state: &mut State, start_pos: u32, taps: &[Vec<f32>]) {
        let c = self.config;
        assert_eq!(state.window, c.window, "the state belongs to another drafter");
        assert_eq!(state.rings.len(), c.n_layer, "the state has another block count");
        if let Some(last) = state.last {
            let next = last.checked_add(1).expect("a ring position fits in 32 bits");
            assert_eq!(
                start_pos, next,
                "seed starts at {start_pos}, which does not follow the ring's last accepted cell {last}"
            );
        }
        if taps.is_empty() {
            return;
        }
        let width = c.target_layers.len() * c.n_embd;
        let trained = self.rounding == Rounding::AsTrained;
        for (i, tap) in taps.iter().enumerate() {
            assert_eq!(tap.len(), width, "a tap row has {width} values");
            let pos = start_pos
                .checked_add(i as u32)
                .expect("a ring position fits in a 32-bit token position");
            let mut tap_in = tap.clone();
            if trained {
                round8(&mut tap_in);
            }
            let z = matmul(1, &self.weights.fc, &tap_in, 1);
            let main_x = self.rms(&z, &self.weights.enc_output_norm);
            let mut main_in = main_x.clone();
            if trained {
                round8(&mut main_in);
            }
            for (layer, lw) in self.weights.layers.iter().enumerate() {
                let mut kv = self.rms(&matmul(1, &lw.kv, &main_in, 1), &lw.kv_a_norm);
                rope_apply(&mut kv[c.head_dim - c.rope_dim..], &self.freqs, pos as usize, false);
                if self.rounding != Rounding::Plain {
                    round8(&mut kv);
                }
                state.set(layer, pos, kv);
            }
        }
        let last = start_pos + (taps.len() - 1) as u32;
        state.last = Some(last);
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
        let mut pick_ties = Vec::new();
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
                let (moe_out, picked, tie) = self.moe(layer, &lw.moe, &ffn_in[r]);
                if tie {
                    pick_ties.push((r, layer));
                }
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
        BlockOut { hidden, routes, pick_ties }
    }

    /// Runs one draft block of the newest token `anchor` and `block - 1`
    /// noise tokens at positions `p0..p0 + block`, then the Markov and
    /// confidence heads. `embed` and `head` give the target model's token
    /// embedding and vocabulary logits. The heads follow llama.cpp's
    /// `build_dspark_markov_head` (`src/models/dspark.cpp`): the Markov
    /// embedding of the previous token biases the base logits, the token is
    /// picked greedily, and the confidence is the sigmoid of `conf_proj` over
    /// the un-normalised hidden row and the Markov embedding.
    pub fn draft(
        &self,
        state: &State,
        anchor: u32,
        p0: u32,
        embed: impl Fn(u32) -> Vec<f32>,
        head: impl Fn(&[f32]) -> Vec<f32>,
    ) -> Draft {
        let c = self.config;
        let n = c.n_embd;
        let mut ids = Vec::with_capacity(c.block);
        ids.push(anchor);
        ids.extend(std::iter::repeat_n(c.noise_token, c.block - 1));
        let block = self.block(state, &ids, p0, embed);
        let mut tokens = Vec::with_capacity(c.block);
        let mut logits = Vec::with_capacity(c.block);
        let mut confidence = Vec::with_capacity(c.block);
        let mut token_ties = Vec::new();
        let mut prev = anchor;
        for (r, hidden) in block.hidden.iter().enumerate() {
            let normed = self.rms(hidden, &self.weights.output_norm);
            let base = head(&normed);
            assert_eq!(base.len(), c.n_vocab, "the target head has {} logits", c.n_vocab);
            let mut e = vec![0.0f32; c.markov_rank];
            assert!((prev as usize) < c.n_vocab, "token {prev} is outside the vocabulary");
            self.weights.markov_w1.decode_row(prev as usize, &mut e);
            let bias = matmul(1, &self.weights.markov_w2, &e, 1);
            assert_eq!(bias.len(), c.n_vocab, "the Markov head has {} logits", c.n_vocab);
            let mut row = vec![0.0f32; c.n_vocab];
            for (out, (&base, &bias)) in row.iter_mut().zip(base.iter().zip(&bias)) {
                *out = base + bias;
            }
            let (best, tied) = pick_token(&row);
            if tied {
                token_ties.push(r);
            }
            let mut logit = 0.0f64;
            for (d, &v) in hidden.iter().enumerate() {
                logit += f64::from(v) * f64::from(self.weights.conf_proj[d]);
            }
            for (d, &v) in e.iter().enumerate() {
                logit += f64::from(v) * f64::from(self.weights.conf_proj[n + d]);
            }
            tokens.push(best);
            logits.push(row);
            confidence.push(sigmoid(logit) as f32);
            prev = best;
        }
        Draft {
            tokens,
            logits,
            confidence,
            hidden: block.hidden,
            routes: block.routes,
            ties: DraftTies { picks: block.pick_ties, tokens: token_ties },
        }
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
        let trained = self.rounding == Rounding::AsTrained;
        let mut queries = Vec::with_capacity(inputs.len());
        let mut block_kv = Vec::with_capacity(inputs.len());
        for (r, input) in inputs.iter().enumerate() {
            let mut input_in = input.clone();
            if trained {
                round8(&mut input_in);
            }
            let qr = self.rms(&matmul(1, &lw.q_a, &input_in, 1), &lw.q_a_norm);
            let mut qr_in = qr.clone();
            if trained {
                round8(&mut qr_in);
            }
            let mut q = matmul(1, &lw.q_b, &qr_in, 1);
            for h in 0..c.n_head {
                rope_apply(
                    &mut q[h * hd + hd - rd..(h + 1) * hd],
                    &self.freqs,
                    positions[r] as usize,
                    false,
                );
            }
            queries.push(q);
            let mut kv = self.rms(&matmul(1, &lw.kv, &input_in, 1), &lw.kv_a_norm);
            rope_apply(&mut kv[hd - rd..], &self.freqs, positions[r] as usize, false);
            if trained {
                round8(&mut kv);
            }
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
            if trained {
                round8(&mut heads);
            }
            let group_cols = q_dim / c.output_groups;
            let mut joined = Vec::with_capacity(c.output_groups * c.output_lora_rank);
            for g in 0..c.output_groups {
                let w = lw.output_a.slice(g * c.output_lora_rank..(g + 1) * c.output_lora_rank);
                let part = matmul(1, &w, &heads[g * group_cols..(g + 1) * group_cols], 1);
                joined.extend_from_slice(&part);
            }
            if trained {
                round8(&mut joined);
            }
            outputs.push(matmul(1, &lw.output_b, &joined, 1));
        }
        outputs
    }

    fn moe(&self, layer: usize, moe: &MoeWeights<'_>, x: &[f32]) -> (Vec<f32>, Vec<u32>, bool) {
        let c = self.config;
        let logits = matmul(1, &moe.router, x, 1);
        let scores: Vec<f32> =
            logits.iter().map(|&v| softplus(f64::from(v)).sqrt() as f32).collect();
        let (ids, weights, tie) = pick_experts(c, &scores, &moe.router_bias);
        let n = c.n_embd;
        let mut routed = vec![0.0f64; n];
        for (&expert, &weight) in ids.iter().zip(&weights) {
            // The maker weighs the hidden values, in front of their rounding. Without roundings
            // the weight stays on the output, where llama.cpp has it.
            let trained = self.rounding == Rounding::AsTrained;
            let (inside, outside) = if trained { (weight, 1.0) } else { (1.0, weight) };
            let out = self.expert_ffn(layer, moe, expert as usize, x, inside);
            for (sum, &v) in routed.iter_mut().zip(&out) {
                *sum += f64::from(outside) * f64::from(v);
            }
        }
        let shared = self.ffn(
            &moe.shared_gate,
            &moe.shared_up,
            &moe.shared_down,
            x,
            c.clamp_shexp[layer],
            1.0,
        );
        let output =
            routed.into_iter().zip(&shared).map(|(r, &s)| (r + f64::from(s)) as f32).collect();
        (output, ids, tie)
    }

    fn expert_ffn(
        &self,
        layer: usize,
        moe: &MoeWeights<'_>,
        expert: usize,
        x: &[f32],
        weight: f32,
    ) -> Vec<f32> {
        self.ffn(
            &moe.gate_exps.expert(expert),
            &moe.up_exps.expert(expert),
            &moe.down_exps.expert(expert),
            x,
            self.config.clamp_exp[layer],
            weight,
        )
    }

    /// `weight` scales the hidden values, in front of their rounding, as the maker's `Expert` does.
    fn ffn(
        &self,
        gate: &crate::files::Matrix<'_>,
        up: &crate::files::Matrix<'_>,
        down: &crate::files::Matrix<'_>,
        x: &[f32],
        limit: f32,
        weight: f32,
    ) -> Vec<f32> {
        let trained = self.rounding == Rounding::AsTrained;
        let mut input = x.to_vec();
        if trained {
            round8(&mut input);
        }
        let g = matmul(1, gate, &input, 1);
        let u = matmul(1, up, &input, 1);
        let mut act = swiglu_clamped(&g, &u, limit);
        act.iter_mut().for_each(|v| *v *= weight);
        if trained {
            round8(&mut act);
        }
        matmul(1, down, &act, 1)
    }
}
