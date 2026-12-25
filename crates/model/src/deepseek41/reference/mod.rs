//! A CPU implementation of the forward pass of `deepseek41`, written to be
//! read next to Project Maya's `tools/ds4/ref.py` and `ref_gguf.py` and to be
//! right. Ported from Project Maya (<https://github.com/mw00/project-maya>,
//! tools/ds4/ref.py and tools/ds4/ref_gguf.py at commit
//! 58ad9406b09306780e809c23f8ec70463f398b73, MIT); see THIRD-PARTY-NOTICES.
//!
//! It is an oracle, not an engine. The arithmetic follows the model's own
//! reference: activations in `f32` with `f64` sums and transcendental
//! functions, the embeddings and Engram rows rounded to `bfloat16`, and the
//! activation roundings of the reference kernels (`fp8_round`, `fp4_round`).
//! Weight matrices are decoded row by row from the mapped file when they are
//! multiplied; the routed experts and the Engram table are views.
//!
//! The state of a sequence is explicit ([`SequenceState`]): per layer the
//! last sliding-window keys, the incomplete compressor block of a source
//! layer, its compressed K/V cells and its indexer keys. [`Reference`] runs
//! tokens one after another, which is how the model is causal and how a long
//! generation avoids recomputing the prefix.

pub(crate) mod ops;

use std::sync::Mutex;

use crate::deepseek41::config::{Config, Engram};
use crate::deepseek41::error::{Error, Result};
use crate::deepseek41::weights::{Matrix, Weights};
use ops::{
    bf16_round, dot_f64, fp4_round, fp8_round, matmul, rms_row, rms_scale, rope, rope_frequencies,
    silu_f32, softplus,
};

/// Which rows of a window get logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitRows {
    /// None: only the residual and logits-free work is wanted.
    None,
    /// The last row only.
    Last,
    /// Every row.
    All,
}

/// One layer's rolling state.
#[derive(Clone, Debug, Default)]
struct LayerState {
    /// The last sliding-window K/V rows, oldest first, `rows * head_dim`.
    window: Vec<f32>,
    /// The attention inputs of an incomplete compressor block, rows of
    /// `n_embd` values.
    pending_x: Vec<f32>,
    /// Compressed K/V cells, after RoPE and the E2M1 rounding, `rows * head_dim`.
    compressed: Vec<f32>,
    /// Indexer keys of the compressed cells, after RoPE and the E2M1
    /// rounding, `rows * index_key_dim`.
    index_keys: Vec<f32>,
}

/// What a sequence carries from token to token.
#[derive(Clone, Debug)]
pub struct SequenceState {
    position: usize,
    /// The compressed token ids of the newest positions, oldest first
    /// (at most `ngram_size - 1`).
    recent: Vec<u32>,
    layers: Vec<LayerState>,
}

impl SequenceState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        Self {
            position: 0,
            recent: Vec::new(),
            layers: (0..config.n_layer).map(|_| LayerState::default()).collect(),
        }
    }

    /// The cell of the next token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The compressed token ids of the newest positions, oldest first.
    pub fn recent_tokens(&self) -> &[u32] {
        &self.recent
    }

    /// The compressed K/V cells of a source layer, `rows * head_dim`.
    pub fn compressed(&self, layer: usize) -> Option<&[f32]> {
        self.layers.get(layer).map(|l| l.compressed.as_slice())
    }

    /// The sliding-window K/V rows of a layer, oldest first.
    pub fn window(&self, layer: usize) -> Option<&[f32]> {
        self.layers.get(layer).map(|l| l.window.as_slice())
    }
}

/// The result of running rows from a committed state.
#[derive(Clone, Debug)]
pub struct Window {
    /// The tokens of the rows.
    pub tokens: Vec<u32>,
    /// The cell of row 0.
    pub start: usize,
    /// The residual streams after every layer, when kept: `residual[layer]`
    /// has `rows * wide` values, stream-major, one row after another.
    pub residuals: Vec<Vec<f32>>,
    /// The output of the final RMS norm in front of the head, `rows * n_embd`.
    pub final_norm: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `n_vocab` values each.
    pub logits: Vec<f32>,
    wide: usize,
    n_embd: usize,
    n_vocab: usize,
}

impl Window {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The residual of `row` after `layer` (`wide` values), when it was kept.
    pub fn residual_row(&self, layer: usize, row: usize) -> Option<&[f32]> {
        let r = self.residuals.get(layer)?;
        Some(&r[row * self.wide..(row + 1) * self.wide])
    }

    /// The final normed hidden state of `row` (`n_embd` values).
    pub fn final_norm_row(&self, row: usize) -> &[f32] {
        &self.final_norm[row * self.n_embd..(row + 1) * self.n_embd]
    }

    /// The logits of `row`, when it has some.
    pub fn logits_of(&self, row: usize) -> Option<&[f32]> {
        let i = self.logit_rows.iter().position(|&r| r == row)?;
        Some(&self.logits[i * self.n_vocab..(i + 1) * self.n_vocab])
    }
}

/// One token's input to a layer's routed experts and the router's picks
/// there, as the reference ran them: what the `ds4_prune` example calibrates.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerCapture {
    /// The layer.
    pub layer: usize,
    /// The layer's feed-forward input, `n_embd` values.
    pub input: Vec<f32>,
    /// The router's picked experts, strongest first.
    pub ids: Vec<u32>,
    /// Their weights, scaled by `expert_weights_scale`.
    pub weights: Vec<f32>,
}

/// The router's selection of one layer for one row.
struct Routed {
    ids: Vec<u32>,
    weights: Vec<f32>,
}

/// The forward pass of a model.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    threads: usize,
    keep_residual: bool,
    freqs_window: Vec<f64>,
    freqs_comp: Vec<f64>,
    routes: Option<Mutex<Vec<Vec<u64>>>>,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, which were loaded for `config`.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let a = &config.attention;
        let s = &a.rope_scaling;
        let freqs_window = rope_frequencies(
            a.rope_dim,
            0,
            f64::from(a.rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        );
        let freqs_comp = rope_frequencies(
            a.rope_dim,
            s.original_context,
            f64::from(a.compress_rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        );
        Self {
            config,
            weights,
            threads,
            keep_residual: true,
            freqs_window,
            freqs_comp,
            routes: None,
        }
    }

    /// Uses `threads` threads for the large multiplications and the heads.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Whether windows keep the residual after every layer.
    pub fn keep_residual(mut self, keep: bool) -> Self {
        self.keep_residual = keep;
        self
    }

    /// Counts the routed experts picked in every layer, starting from zero;
    /// the counts are taken and reset by [`Reference::take_route_counts`].
    pub fn record_routes(mut self, on: bool) -> Self {
        self.routes = on
            .then(|| Mutex::new(vec![vec![0u64; self.config.experts.count]; self.config.n_layer]));
        self
    }

    /// The routed expert counts since the last call, one row per layer and
    /// expert, and resets them; `None` when routing is not recorded.
    pub fn take_route_counts(&self) -> Option<Vec<Vec<u64>>> {
        let routes = self.routes.as_ref()?;
        let mut counts = routes.lock().unwrap_or_else(|error| error.into_inner());
        let out = counts.clone();
        for row in counts.iter_mut() {
            row.fill(0);
        }
        Some(out)
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        self.config
    }

    /// Runs `tokens` as consecutive rows from `state` and leaves `state`
    /// changed by all of them. This is the path for generation and prefill.
    pub fn forward(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<Window> {
        let c = self.config;
        if tokens.is_empty() {
            return Err(Error::NoTokens);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= c.n_vocab) {
            return Err(Error::Token { token, n_vocab: c.n_vocab });
        }
        let end = state.position + tokens.len();
        if end > c.n_ctx {
            return Err(Error::Context { end, limit: c.n_ctx });
        }

        let start = state.position;
        let mut residuals =
            if self.keep_residual { vec![Vec::new(); c.n_layer] } else { Vec::new() };
        let mut final_norm = Vec::with_capacity(tokens.len() * c.n_embd);
        let mut logit_rows = Vec::new();
        let mut logits_out = Vec::new();
        for (row, &token) in tokens.iter().enumerate() {
            let x = self.step_token(state, token, &mut residuals)?;
            final_norm.extend_from_slice(&x);
            let want = match logits {
                LogitRows::None => false,
                LogitRows::Last => row + 1 == tokens.len(),
                LogitRows::All => true,
            };
            if want {
                let len = logits_out.len();
                logits_out.extend(matmul(self.threads, &self.weights.output, &x, 1));
                logit_rows.push(row);
                debug_assert_eq!(logits_out.len() - len, c.n_vocab);
            }
        }
        Ok(Window {
            tokens: tokens.to_vec(),
            start,
            residuals,
            final_norm,
            logit_rows,
            logits: logits_out,
            wide: c.wide(),
            n_embd: c.n_embd,
            n_vocab: c.n_vocab,
        })
    }

    /// Runs `tokens` from `state` without changing it.
    pub fn window(
        &self,
        state: &SequenceState,
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<Window> {
        let mut copy = state.clone();
        self.forward(&mut copy, tokens, logits)
    }

    /// Runs `tokens` from `state` as [`Reference::forward`] does, updating the
    /// state, and returns for every token the input and routing of every
    /// layer's routed experts. The output tokens are part of the state's
    /// progression; only the captures are returned.
    pub fn capture(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
    ) -> Result<Vec<Vec<LayerCapture>>> {
        let c = self.config;
        if tokens.is_empty() {
            return Err(Error::NoTokens);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= c.n_vocab) {
            return Err(Error::Token { token, n_vocab: c.n_vocab });
        }
        let end = state.position + tokens.len();
        if end > c.n_ctx {
            return Err(Error::Context { end, limit: c.n_ctx });
        }
        let mut out = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let mut layers = Vec::with_capacity(c.n_layer);
            self.step_token_with(state, token, &mut [], Some(&mut layers))?;
            out.push(layers);
        }
        Ok(out)
    }

    /// Runs one layer on rows of the residual streams `residual` (`T * wide`
    /// values, stream-major) with the incoming lagged mixer gates `pre`
    /// (`T * hc` values, stream-major). Returns the outgoing residual and the
    /// layer's `f_pre` gates. The state is not changed.
    ///
    /// This is the unit a device implementation is compared with layer by
    /// layer. A layer that reads compressed cells of an earlier source layer
    /// needs that source in `state`; a source layer, a plain layer and an
    /// Engram layer can run from an empty state.
    pub fn block(
        &self,
        layer: usize,
        state: &SequenceState,
        tokens: &[u32],
        residual: &[f32],
        pre: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = self.config;
        let hc = c.hyper_connection.count;
        let n = c.n_embd;
        let wide = c.wide();
        assert!(layer < c.n_layer, "the model has {} layers", c.n_layer);
        assert_eq!(residual.len(), tokens.len() * wide, "residual must be one row per token");
        assert_eq!(pre.len(), tokens.len() * hc, "pre must be one row per token");
        let a = &c.attention;
        if a.compress_ratios[layer] > 0
            && (!a.is_kv_source(layer) || a.indexer.candidate_source_layer < layer)
        {
            return Err(Error::Inconsistent {
                what: format!(
                    "layer {layer} reads the compressed cells, selection or candidate mask of an \
                     earlier layer and cannot run alone"
                ),
            });
        }
        let mut caches = state.clone();
        let mut recent = state.recent.clone();
        let mut out = Vec::with_capacity(residual.len());
        let mut pre_out = Vec::with_capacity(pre.len());
        for (row, &token) in tokens.iter().enumerate() {
            if token as usize >= c.n_vocab {
                return Err(Error::Token { token, n_vocab: c.n_vocab });
            }
            let pos = state.position + row;
            let mut h = residual[row * wide..(row + 1) * wide].to_vec();
            if let Some(e) = &c.engram
                && let Some(idx) = e.layer_index(layer)
            {
                let w = self.weights.layers[layer]
                    .engram
                    .as_ref()
                    .expect("an Engram layer has weights");
                let cur = e.token_map[token as usize];
                let rows = engram_hash_rows(e, idx, pos, cur, &recent);
                self.apply_engram(&mut h, w, &self.weights.engram_tables[idx], e, &rows);
            }
            let lw = &self.weights.layers[layer];
            let res = h.clone();
            let (a_pre, a_post, a_comb) = self.hc_mixes(
                &h,
                &lw.hc_attn_fn,
                &lw.hc_attn_scale,
                &lw.hc_attn_base,
                &c.hyper_connection,
            );
            let row_pre = pre[row * hc..(row + 1) * hc].to_vec();
            let x_attn = rms_row(&hc_pre(&h, &row_pre, n, hc), &lw.attn_norm, c.rms_eps);
            let mut topk = Vec::new();
            let mut cand = None;
            let attn_out =
                self.attention(layer, &mut caches, &x_attn, pos, &mut topk, &mut cand)?;
            h = hc_post(&attn_out, &res, &a_post, &a_comb, n, hc);

            let res = h.clone();
            let (f_pre, f_post, f_comb) = self.hc_mixes(
                &h,
                &lw.hc_ffn_fn,
                &lw.hc_ffn_scale,
                &lw.hc_ffn_base,
                &c.hyper_connection,
            );
            let x_ffn = rms_row(&hc_pre(&h, &a_pre, n, hc), &lw.ffn_norm, c.rms_eps);
            let moe_out = self.moe(layer, &x_ffn);
            h = hc_post(&moe_out, &res, &f_post, &f_comb, n, hc);
            out.extend_from_slice(&h);
            pre_out.extend_from_slice(&f_pre);

            if let Some(e) = &c.engram {
                let cur = e.token_map[token as usize];
                recent.push(cur);
                let keep = e.ngram_size - 1;
                if recent.len() > keep {
                    let drop = recent.len() - keep;
                    recent.drain(0..drop);
                }
            }
        }
        Ok((out, pre_out))
    }

    /// Runs one token through every layer, updating the state, and returns
    /// the final normed hidden state (`n_embd` values) in front of the head.
    fn step_token(
        &self,
        state: &mut SequenceState,
        token: u32,
        residuals: &mut [Vec<f32>],
    ) -> Result<Vec<f32>> {
        self.step_token_with(state, token, residuals, None)
    }

    fn step_token_with(
        &self,
        state: &mut SequenceState,
        token: u32,
        residuals: &mut [Vec<f32>],
        mut capture: Option<&mut Vec<LayerCapture>>,
    ) -> Result<Vec<f32>> {
        let c = self.config;
        let hc = c.hyper_connection.count;
        let n = c.n_embd;
        let pos = state.position;

        let mut emb_row = vec![0.0f32; n];
        self.weights.token_embd.decode_row(token as usize, &mut emb_row);
        for v in &mut emb_row {
            *v = bf16_round(*v);
        }
        let mut h = vec![0.0f32; hc * n];
        for stream in 0..hc {
            h[stream * n..(stream + 1) * n].copy_from_slice(&emb_row);
        }

        let engram_hashes = c.engram.as_ref().map(|e| {
            let cur = e.token_map[token as usize];
            e.layers
                .iter()
                .enumerate()
                .map(|(i, _)| engram_hash_rows(e, i, pos, cur, &state.recent))
                .collect::<Vec<_>>()
        });

        let mut pre = vec![0.0f32; hc];
        pre[0] = 1.0;
        let mut topk: Vec<usize> = Vec::new();
        let mut cand: Option<Vec<bool>> = None;

        for layer in 0..c.n_layer {
            if let (Some(e), Some(hashes)) = (&c.engram, &engram_hashes)
                && let Some(idx) = e.layer_index(layer)
            {
                let w = self.weights.layers[layer]
                    .engram
                    .as_ref()
                    .expect("an Engram layer has weights");
                self.apply_engram(&mut h, w, &self.weights.engram_tables[idx], e, &hashes[idx]);
            }

            let lw = &self.weights.layers[layer];
            let res = h.clone();
            let (a_pre, a_post, a_comb) = self.hc_mixes(
                &h,
                &lw.hc_attn_fn,
                &lw.hc_attn_scale,
                &lw.hc_attn_base,
                &c.hyper_connection,
            );
            let x_attn = rms_row(&hc_pre(&h, &pre, n, hc), &lw.attn_norm, c.rms_eps);
            let attn_out = self.attention(layer, state, &x_attn, pos, &mut topk, &mut cand)?;
            h = hc_post(&attn_out, &res, &a_post, &a_comb, n, hc);

            let res = h.clone();
            let (f_pre, f_post, f_comb) = self.hc_mixes(
                &h,
                &lw.hc_ffn_fn,
                &lw.hc_ffn_scale,
                &lw.hc_ffn_base,
                &c.hyper_connection,
            );
            let x_ffn = rms_row(&hc_pre(&h, &a_pre, n, hc), &lw.ffn_norm, c.rms_eps);
            let routed = self.route(layer, &x_ffn);
            if let Some(cap) = capture.as_deref_mut() {
                cap.push(LayerCapture {
                    layer,
                    input: x_ffn.clone(),
                    ids: routed.ids.clone(),
                    weights: routed.weights.clone(),
                });
            }
            let moe_out = self.moe_routed(layer, &x_ffn, &routed);
            h = hc_post(&moe_out, &res, &f_post, &f_comb, n, hc);
            pre = f_pre;

            if layer < residuals.len() {
                residuals[layer].extend_from_slice(&h);
            }
        }

        let final_mix = hc_pre(&h, &pre, n, hc);
        let final_norm = rms_row(&final_mix, &self.weights.output_norm, c.rms_eps);

        state.position += 1;
        if let Some(e) = &c.engram {
            let cur = e.token_map[token as usize];
            state.recent.push(cur);
            let keep = e.ngram_size - 1;
            if state.recent.len() > keep {
                let drop = state.recent.len() - keep;
                state.recent.drain(0..drop);
            }
        }
        Ok(final_norm)
    }

    fn apply_engram(
        &self,
        h: &mut [f32],
        w: &crate::deepseek41::weights::EngramWeights<'_>,
        table: &Matrix<'_>,
        e: &Engram,
        rows: &[u64],
    ) {
        let c = self.config;
        let n = c.n_embd;
        let hc = c.hyper_connection.count;
        let row_dim = e.row_dim;
        let cols = e.cols();
        let mut gathered = vec![0.0f32; cols * row_dim];
        let mut scratch = vec![0.0f32; row_dim];
        for (j, &row) in rows.iter().enumerate() {
            table.decode_row(row as usize, &mut scratch);
            for (dst, &v) in gathered[j * row_dim..(j + 1) * row_dim].iter_mut().zip(&scratch) {
                *dst = bf16_round(v);
            }
        }
        let kv = matmul(self.threads, &w.kv, &gathered, 1);
        let mut gate = vec![0.0f32; hc];
        for stream in 0..hc {
            let hh = &h[stream * n..(stream + 1) * n];
            let kk = &kv[stream * n..(stream + 1) * n];
            let ww = &w.gate[stream * n..(stream + 1) * n];
            let mut dot = 0.0f64;
            for d in 0..n {
                dot += f64::from(hh[d]) * f64::from(ww[d]) * f64::from(kk[d]);
            }
            dot *= rms_scale(hh, c.rms_eps) * rms_scale(kk, c.rms_eps);
            dot *= (n as f64).powf(-0.5);
            let signed = dot.abs().max(1e-6).sqrt().copysign(dot);
            gate[stream] = ods_sigmoid(signed) as f32;
        }
        let value = &kv[hc * n..(hc + 1) * n];
        for (stream, &gate_value) in gate.iter().enumerate() {
            let g = f64::from(gate_value);
            for (d, &value_value) in value.iter().enumerate() {
                let at = stream * n + d;
                h[at] = (f64::from(h[at]) + g * f64::from(value_value)) as f32;
            }
        }
    }

    fn hc_mixes(
        &self,
        x: &[f32],
        fn_w: &Matrix<'_>,
        scale: &[f32],
        base: &[f32],
        hc: &crate::deepseek41::config::HyperConnection,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = hc.count;
        let mut mixes = matmul(self.threads, fn_w, x, 1);
        let r = rms_scale(x, self.config.rms_eps);
        for v in &mut mixes {
            *v = (f64::from(*v) * r) as f32;
        }
        let mut pre = vec![0.0f32; h];
        let mut post = vec![0.0f32; h];
        let eps = f64::from(hc.epsilon);
        for i in 0..h {
            let raw = f64::from(mixes[i]) * f64::from(scale[0]) + f64::from(base[i]);
            pre[i] = (ods_sigmoid(raw) + eps) as f32;
            let raw = f64::from(mixes[h + i]) * f64::from(scale[1]) + f64::from(base[h + i]);
            post[i] = (2.0 * ods_sigmoid(raw)) as f32;
        }
        let mut comb = vec![0.0f64; h * h];
        for j in 0..h {
            let mut m = f64::NEG_INFINITY;
            for k in 0..h {
                let at = 2 * h + j * h + k;
                let raw = f64::from(mixes[at]) * f64::from(scale[2]) + f64::from(base[at]);
                comb[j * h + k] = raw;
                if raw > m {
                    m = raw;
                }
            }
            let mut sum = 0.0;
            for k in 0..h {
                let e = (comb[j * h + k] - m).exp();
                comb[j * h + k] = e;
                sum += e;
            }
            for k in 0..h {
                comb[j * h + k] = comb[j * h + k] / sum + eps;
            }
        }
        for k in 0..h {
            let mut col = 0.0;
            for j in 0..h {
                col += comb[j * h + k];
            }
            let den = col + eps;
            for j in 0..h {
                comb[j * h + k] /= den;
            }
        }
        for _ in 1..hc.sinkhorn_iterations {
            for j in 0..h {
                let mut row = 0.0;
                for k in 0..h {
                    row += comb[j * h + k];
                }
                let den = row + eps;
                for k in 0..h {
                    comb[j * h + k] /= den;
                }
            }
            for k in 0..h {
                let mut col = 0.0;
                for j in 0..h {
                    col += comb[j * h + k];
                }
                let den = col + eps;
                for j in 0..h {
                    comb[j * h + k] /= den;
                }
            }
        }
        (pre, post, comb.iter().map(|&v| v as f32).collect())
    }

    fn attention(
        &self,
        layer: usize,
        state: &mut SequenceState,
        x: &[f32],
        pos: usize,
        topk: &mut Vec<usize>,
        cand: &mut Option<Vec<bool>>,
    ) -> Result<Vec<f32>> {
        let c = self.config;
        let a = &c.attention;
        let lw = &self.weights.layers[layer];
        let n = c.n_embd;
        let hd = a.head_dim;
        let rd = a.rope_dim;
        let ratio = a.compress_ratios[layer];
        let freqs = if ratio > 0 { &self.freqs_comp } else { &self.freqs_window };

        let qr = rms_row(&matmul(self.threads, &lw.q_a, x, 1), &lw.q_a_norm, c.rms_eps);
        let mut q = matmul(self.threads, &lw.q_b, &qr, 1);
        let q_dim = a.n_head * hd;
        debug_assert_eq!(q.len(), q_dim);
        for h in 0..a.n_head {
            let start = h * hd + (hd - rd);
            rope(&mut q[start..(h + 1) * hd], freqs, pos, false);
        }

        let mut kv = matmul(self.threads, &lw.kv, x, 1);
        kv = rms_row(&kv, &lw.kv_a_norm, c.rms_eps);
        rope(&mut kv[hd - rd..], freqs, pos, false);
        fp8_round(&mut kv, 32);
        {
            let ls = &mut state.layers[layer];
            ls.window.extend_from_slice(&kv);
            let rows = ls.window.len() / hd;
            if rows > a.sliding_window {
                let drop = (rows - a.sliding_window) * hd;
                ls.window.drain(0..drop);
            }
        }

        if ratio > 0 && a.is_kv_source(layer) {
            let comp = lw.compressor.as_ref().expect("a source layer has a compressor");
            let latent = if ratio == 1 {
                let l = matmul(self.threads, &comp.kv, x, 1);
                Some(rms_row(&l, &comp.norm, c.rms_eps))
            } else {
                let complete = {
                    let ls = &mut state.layers[layer];
                    ls.pending_x.extend_from_slice(x);
                    if ls.pending_x.len() == ratio * n {
                        Some(std::mem::take(&mut ls.pending_x))
                    } else {
                        None
                    }
                };
                match complete {
                    Some(pending) => {
                        let gate_w = comp.gate.as_ref().expect("a ratio above 1 has a block gate");
                        let mut kvc = Vec::with_capacity(ratio);
                        let mut sc = Vec::with_capacity(ratio);
                        for r in 0..ratio {
                            let row = &pending[r * n..(r + 1) * n];
                            kvc.push(matmul(self.threads, &comp.kv, row, 1));
                            sc.push(matmul(self.threads, gate_w, row, 1));
                        }
                        let mut l = vec![0.0f32; hd];
                        for (d, out) in l.iter_mut().enumerate() {
                            let mut m = f64::NEG_INFINITY;
                            for row in &sc {
                                let v = f64::from(row[d]);
                                if v > m {
                                    m = v;
                                }
                            }
                            let mut sum = 0.0;
                            let mut weights = vec![0.0; ratio];
                            for (r, row) in sc.iter().enumerate() {
                                let e = (f64::from(row[d]) - m).exp();
                                weights[r] = e;
                                sum += e;
                            }
                            let mut acc = 0.0;
                            for (r, row) in kvc.iter().enumerate() {
                                acc += weights[r] / sum * f64::from(row[d]);
                            }
                            *out = acc as f32;
                        }
                        Some(rms_row(&l, &comp.norm, c.rms_eps))
                    }
                    None => None,
                }
            };
            if let Some(latent) = latent {
                let rot_pos = if ratio == 1 { pos } else { (pos / ratio) * ratio };
                if let Some(ix) = &lw.indexer
                    && let (Some(k_w), Some(k_norm)) = (&ix.k, &ix.k_norm)
                {
                    let k = matmul(self.threads, k_w, &latent, 1);
                    let mut k = rms_row(&k, k_norm, c.rms_eps);
                    let kd = a.indexer.key_dim;
                    rope(&mut k[kd - rd..], &self.freqs_comp, rot_pos, false);
                    fp4_round(&mut k, 32, false);
                    state.layers[layer].index_keys.extend_from_slice(&k);
                }
                let mut cell = latent;
                rope(&mut cell[hd - rd..], &self.freqs_comp, rot_pos, false);
                fp4_round(&mut cell, 16, true);
                state.layers[layer].compressed.extend_from_slice(&cell);
            }
        }

        if ratio > 0 && a.is_indexer_source(layer) {
            let src = a.kv_source_of[layer].expect("a compressed layer has a source");
            let ix = lw.indexer.as_ref().expect("an indexer source has indexer weights");
            let nh = a.indexer.n_head;
            let kd = a.indexer.key_dim;
            let mut qi = matmul(self.threads, &ix.q_b, &qr, 1);
            for h in 0..nh {
                let head = &mut qi[h * kd..(h + 1) * kd];
                rope(&mut head[kd - rd..], &self.freqs_comp, pos, false);
                fp4_round(head, 32, false);
            }
            let proj = matmul(self.threads, &ix.proj, x, 1);
            let wscale = (kd as f64).powf(-0.5) * (nh as f64).powf(-0.5);
            let w: Vec<f64> = proj.iter().map(|&v| f64::from(v) * wscale).collect();
            let cells = state.layers[src].compressed.len() / hd;
            let mut scores = vec![f64::NEG_INFINITY; cells];
            for (j, score) in scores.iter_mut().enumerate() {
                let ik = &state.layers[src].index_keys[j * kd..(j + 1) * kd];
                let mut sum = 0.0;
                for h in 0..nh {
                    let qh = &qi[h * kd..(h + 1) * kd];
                    let dot = dot_f64(qh, ik);
                    if dot > 0.0 {
                        sum += dot * w[h];
                    }
                }
                *score = sum;
            }
            if layer == a.indexer.candidate_source_layer {
                *cand = Some(candidate_blocks(
                    &scores,
                    cells,
                    a.indexer.candidate_top_k_blocks,
                    a.indexer.candidate_block_size,
                ));
            } else if a.indexer.candidate_source_layer < layer
                && let Some(mask) = cand.as_ref()
            {
                for (score, &keep) in scores.iter_mut().zip(mask) {
                    if !keep {
                        *score = f64::NEG_INFINITY;
                    }
                }
            }
            let take = a.indexer.top_k.min(cells);
            let mut order: Vec<usize> = (0..cells).collect();
            order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
            let mut selected: Vec<usize> = order.into_iter().take(take).collect();
            selected.sort_unstable();
            *topk = selected;
        }

        let src_opt = a.kv_source_of[layer];
        let (window, compressed) = match src_opt {
            Some(src) if src != layer => {
                (&state.layers[layer].window[..], &state.layers[src].compressed[..])
            }
            _ => (&state.layers[layer].window[..], &state.layers[layer].compressed[..]),
        };
        let window_rows = window.len() / hd;
        let selected_count = if ratio > 0 { topk.len() } else { 0 };
        let scale = (hd as f64).powf(-0.5);
        let mut o = vec![0.0f32; q_dim];
        for h in 0..a.n_head {
            let qh = &q[h * hd..(h + 1) * hd];
            let sink = f64::from(lw.attn_sinks[h]);
            let mut m = sink.max(-1e30);
            let mut logits = Vec::with_capacity(window_rows + selected_count);
            for r in 0..window_rows {
                let v = &window[r * hd..(r + 1) * hd];
                let s = dot_f64(qh, v) * scale;
                logits.push(s);
                if s > m {
                    m = s;
                }
            }
            for &idx in &topk[..selected_count] {
                let v = &compressed[idx * hd..(idx + 1) * hd];
                let s = dot_f64(qh, v) * scale;
                logits.push(s);
                if s > m {
                    m = s;
                }
            }
            let mut den = (sink - m).exp();
            let mut acc = vec![0.0f64; hd];
            for (i, &s) in logits.iter().enumerate() {
                let p = (s - m).exp();
                den += p;
                let v = if i < window_rows {
                    &window[i * hd..(i + 1) * hd]
                } else {
                    let idx = topk[i - window_rows];
                    &compressed[idx * hd..(idx + 1) * hd]
                };
                for d in 0..hd {
                    acc[d] += p * f64::from(v[d]);
                }
            }
            for d in 0..hd {
                o[h * hd + d] = (acc[d] / den) as f32;
            }
        }
        for h in 0..a.n_head {
            let start = h * hd + (hd - rd);
            rope(&mut o[start..(h + 1) * hd], freqs, pos, true);
        }
        fp8_round(&mut o, 32);
        let group_flat = q_dim / a.output_groups;
        let mut joined = Vec::with_capacity(a.output_groups * a.output_lora_rank);
        for g in 0..a.output_groups {
            let w = lw.output_a.slice(g * a.output_lora_rank..(g + 1) * a.output_lora_rank);
            let part = matmul(self.threads, &w, &o[g * group_flat..(g + 1) * group_flat], 1);
            joined.extend_from_slice(&part);
        }
        Ok(matmul(self.threads, &lw.output_b, &joined, 1))
    }

    fn route(&self, layer: usize, x: &[f32]) -> Routed {
        let c = self.config;
        let e = &c.experts;
        let lw = &self.weights.layers[layer];
        let logits = matmul(self.threads, &lw.router, x, 1);
        let mut scores = vec![0.0f32; e.count];
        for (i, &logit) in logits.iter().enumerate() {
            scores[i] = softplus(f64::from(logit)).sqrt() as f32;
        }
        let biased: Vec<f32> = scores.iter().zip(&lw.router_bias).map(|(&s, &b)| s + b).collect();
        let mut order: Vec<usize> = (0..e.count).collect();
        order.sort_by(|&i, &j| biased[j].total_cmp(&biased[i]).then(i.cmp(&j)));
        let picked = &order[..e.used];
        if let Some(routes) = &self.routes {
            let mut counts = routes.lock().unwrap_or_else(|error| error.into_inner());
            for &expert in picked {
                counts[layer][expert] += 1;
            }
        }
        let sum: f64 = picked.iter().map(|&i| f64::from(scores[i])).sum();
        let ids: Vec<u32> = picked.iter().map(|&i| i as u32).collect();
        let weights: Vec<f32> = picked
            .iter()
            .map(|&i| (f64::from(scores[i]) / (sum + 1e-20) * f64::from(e.weights_scale)) as f32)
            .collect();
        Routed { ids, weights }
    }

    fn moe(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        let routed = self.route(layer, x);
        self.moe_routed(layer, x, &routed)
    }

    fn moe_routed(&self, layer: usize, x: &[f32], routed: &Routed) -> Vec<f32> {
        let c = self.config;
        let lw = &self.weights.layers[layer];
        let mut y = self.routed_experts(layer, x, routed);

        let lim_shared = c.swiglu_clamp_shexp[layer];
        let mut g = matmul(self.threads, &lw.shared_gate, x, 1);
        for v in &mut g {
            if *v > lim_shared {
                *v = lim_shared;
            }
        }
        let mut u = matmul(self.threads, &lw.shared_up, x, 1);
        for v in &mut u {
            if *v > lim_shared {
                *v = lim_shared;
            } else if *v < -lim_shared {
                *v = -lim_shared;
            }
        }
        let h: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
        let d = matmul(self.threads, &lw.shared_down, &h, 1);
        for (out, &v) in y.iter_mut().zip(&d) {
            *out = (f64::from(*out) + f64::from(v)) as f32;
        }
        y
    }

    /// The routed experts alone of `layer` for the input `x` and the picks
    /// `routed`, without the shared expert.
    fn routed_experts(&self, layer: usize, x: &[f32], routed: &Routed) -> Vec<f32> {
        let c = self.config;
        let n = c.n_embd;
        let lw = &self.weights.layers[layer];
        let lim_routed = c.swiglu_clamp_exp[layer];
        let mut y = vec![0.0f32; n];
        for (&id, &weight) in routed.ids.iter().zip(&routed.weights) {
            let id = id as usize;
            let gate_w = lw.gate_exps.expert(id);
            let up_w = lw.up_exps.expert(id);
            let down_w = lw.down_exps.expert(id);
            let mut g = matmul(self.threads, &gate_w, x, 1);
            for v in &mut g {
                if *v > lim_routed {
                    *v = lim_routed;
                }
            }
            let mut u = matmul(self.threads, &up_w, x, 1);
            for v in &mut u {
                if *v > lim_routed {
                    *v = lim_routed;
                } else if *v < -lim_routed {
                    *v = -lim_routed;
                }
            }
            let h: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu_f32(gv) * uv).collect();
            let d = matmul(self.threads, &down_w, &h, 1);
            for (out, &v) in y.iter_mut().zip(&d) {
                *out = (f64::from(*out) + f64::from(weight) * f64::from(v)) as f32;
            }
        }
        y
    }
}

fn ods_sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn hc_pre(x: &[f32], mix: &[f32], n_embd: usize, hc: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_embd];
    for (d, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for c in 0..hc {
            sum += f64::from(mix[c]) * f64::from(x[c * n_embd + d]);
        }
        *o = sum as f32;
    }
    out
}

fn hc_post(
    y: &[f32],
    res: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
    hc: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * n_embd];
    for k in 0..hc {
        for d in 0..n_embd {
            let mut sum = f64::from(post[k]) * f64::from(y[d]);
            for j in 0..hc {
                sum += f64::from(comb[j * hc + k]) * f64::from(res[j * n_embd + d]);
            }
            out[k * n_embd + d] = sum as f32;
        }
    }
    out
}

/// The Engram table rows of one position for one Engram layer:
/// `(ngram_size - 1) * heads_per_ngram` absolute rows inside that layer's
/// table.
pub fn engram_hash_rows(
    e: &Engram,
    layer_index: usize,
    pos: usize,
    current: u32,
    recent: &[u32],
) -> Vec<u64> {
    let ngram = e.ngram_size;
    let heads = e.heads_per_ngram;
    let cols = e.cols();
    let mult = &e.multipliers[layer_index * ngram..(layer_index + 1) * ngram];
    let mut toks = vec![0u64; ngram];
    for (s, tok) in toks.iter_mut().enumerate() {
        *tok = if s == 0 {
            u64::from(current)
        } else if pos < s {
            u64::from(e.pad_token)
        } else {
            let at = recent.len() - s;
            u64::from(recent[at])
        };
    }
    let mut out = Vec::with_capacity(cols);
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    for order in 1..ngram {
        rolling ^= toks[order].wrapping_mul(mult[order]);
        let base = layer_index * cols + (order - 1) * heads;
        for h in 0..heads {
            out.push(e.offsets[base + h] + rolling % e.primes[base + h]);
        }
    }
    out
}

/// The candidate-block mask of the candidate source layer: blocks of
/// `block` cells whose largest score is among the `topk_blocks` best, with
/// the last (possibly incomplete) block always kept.
fn candidate_blocks(
    scores: &[f64],
    compress_lens: usize,
    topk_blocks: usize,
    block: usize,
) -> Vec<bool> {
    let width = scores.len();
    if width == 0 {
        return Vec::new();
    }
    let nb = width.div_ceil(block);
    let mut block_scores = vec![f64::NEG_INFINITY; nb];
    for (b, score) in block_scores.iter_mut().enumerate() {
        let start = b * block;
        let end = (start + block).min(width);
        for &v in &scores[start..end] {
            if v > *score {
                *score = v;
            }
        }
    }
    let last = compress_lens.saturating_sub(1) / block;
    if last < nb {
        block_scores[last] = f64::INFINITY;
    }
    let k = topk_blocks.min(nb);
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by(|&i, &j| block_scores[j].total_cmp(&block_scores[i]).then(i.cmp(&j)));
    let mut keep = vec![false; width];
    for b in order.into_iter().take(k) {
        if block_scores[b] > f64::NEG_INFINITY {
            let start = b * block;
            let end = (start + block).min(width);
            for v in &mut keep[start..end] {
                *v = true;
            }
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_cuda::ExpertShape;
    use ares_runtime::expert_store::cpu::{
        CpuExpert, Features, LayerJob, MAX_ROWS, quantize_activations,
    };

    use crate::deepseek41::config::Config;
    use crate::deepseek41::runtime::test_support::{small_gguf_ff, small_gguf_quant};
    use crate::deepseek41::weights::Weights;
    use ares_core::GgmlType;

    fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
        let (mut err, mut norm) = (0.0f64, 0.0f64);
        for (got, want) in got.iter().zip(want) {
            let d = f64::from(*got) - f64::from(*want);
            err += d * d;
            norm += f64::from(*want).powi(2);
        }
        (err / norm.max(1e-30)).sqrt()
    }

    /// The CPU expert kernels apply the layer's SwiGLU clamp, and their
    /// q8 arithmetic stays close to the reference without it.
    #[test]
    fn cpu_expert_matches_the_reference_with_the_swiglu_clamp() {
        let gguf = small_gguf_ff(4, false, 32);
        let mut config = Config::from_gguf(&gguf).unwrap();
        config.swiglu_clamp_exp = vec![0.004; config.n_layer];
        config.swiglu_clamp_shexp = vec![0.004; config.n_layer];
        let weights = Weights::load(&gguf, &config).unwrap();
        let reference = Reference::new(&config, &weights).threads(1);
        let capture = {
            let mut state = SequenceState::new(&config);
            reference.capture(&mut state, &[1]).unwrap().remove(0)[0].clone()
        };
        let routed =
            |ids: &[u32], weights: &[f32]| Routed { ids: ids.to_vec(), weights: weights.to_vec() };
        let clamped =
            reference.routed_experts(0, &capture.input, &routed(&capture.ids, &capture.weights));
        let unclamped = {
            let mut wide = config.clone();
            wide.swiglu_clamp_exp = vec![10.0; wide.n_layer];
            wide.swiglu_clamp_shexp = vec![10.0; wide.n_layer];
            Reference::new(&wide, &weights).threads(1).routed_experts(
                0,
                &capture.input,
                &routed(&capture.ids, &capture.weights),
            )
        };
        assert!(
            relative_rms(&clamped, &unclamped) > 1e-4,
            "the clamp did not change the reference output"
        );
        let layer = &weights.layers[0];
        let shape = ExpertShape {
            n_embd: config.n_embd as u32,
            n_ff: config.experts.ff as u32,
            n_experts: config.experts.count as u32,
            top_k: config.experts.used as u32,
            gate_ty: layer.gate_exps.ty(),
            down_ty: layer.down_exps.ty(),
        };
        shape.check().unwrap();
        let features = Features::detect();
        let act = quantize_activations(&capture.input, config.n_embd);
        let clamp = config.swiglu_clamp_exp[0];
        for &id in &capture.ids {
            let gate = layer.gate_exps.expert(id as usize);
            let up = layer.up_exps.expert(id as usize);
            let down = layer.down_exps.expert(id as usize);
            let expert = CpuExpert {
                gate: gate.bytes().as_ptr(),
                up: up.bytes().as_ptr(),
                down: down.bytes().as_ptr(),
                rows: 1,
                weight: [1.0; MAX_ROWS],
            };
            // SAFETY: the matrices are whole experts of the layer and outlive the job.
            let job = unsafe { LayerJob::new_clamped(features, &shape, 1, &act, &[expert], clamp) }
                .expect("a job");
            job.work();
            let got = job.sums().expect("the job has run");
            let want = reference.routed_experts(0, &capture.input, &routed(&[id], &[1.0]));
            let error = relative_rms(got, &want);
            assert!(error.is_finite() && error < 0.1, "expert {id}: {error:e}");
        }
    }

    /// The DeepSeek-V4.1 layouts of IQ1_S and IQ2_XXS experts, with the layer's
    /// SwiGLU clamp, match the reference through the CPU kernels.
    #[test]
    fn cpu_iq1_s_experts_match_the_reference_with_the_swiglu_clamp() {
        for (gate_ty, down_ty) in [
            (GgmlType::IQ1_S, GgmlType::IQ1_S),
            (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
            (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        ] {
            let gguf = small_gguf_quant(4, 256, gate_ty, down_ty);
            let mut config = Config::from_gguf(&gguf).unwrap();
            config.swiglu_clamp_exp = vec![0.004; config.n_layer];
            config.swiglu_clamp_shexp = vec![0.004; config.n_layer];
            let weights = Weights::load(&gguf, &config).unwrap();
            let reference = Reference::new(&config, &weights).threads(1);
            let capture = {
                let mut state = SequenceState::new(&config);
                reference.capture(&mut state, &[1]).unwrap().remove(0)[0].clone()
            };
            let layer = &weights.layers[0];
            let shape = ExpertShape {
                n_embd: config.n_embd as u32,
                n_ff: config.experts.ff as u32,
                n_experts: config.experts.count as u32,
                top_k: config.experts.used as u32,
                gate_ty: layer.gate_exps.ty(),
                down_ty: layer.down_exps.ty(),
            };
            shape.check().unwrap();
            let features = Features::detect();
            let act = quantize_activations(&capture.input, config.n_embd);
            let clamp = config.swiglu_clamp_exp[0];
            let reference_expert = |id: u32| {
                let routed = Routed { ids: vec![id], weights: vec![1.0] };
                reference.routed_experts(0, &capture.input, &routed)
            };
            for &id in &capture.ids {
                let gate = layer.gate_exps.expert(id as usize);
                let up = layer.up_exps.expert(id as usize);
                let down = layer.down_exps.expert(id as usize);
                let expert = CpuExpert {
                    gate: gate.bytes().as_ptr(),
                    up: up.bytes().as_ptr(),
                    down: down.bytes().as_ptr(),
                    rows: 1,
                    weight: [1.0; MAX_ROWS],
                };
                // SAFETY: the matrices are whole experts of the layer and outlive the job.
                let job =
                    unsafe { LayerJob::new_clamped(features, &shape, 1, &act, &[expert], clamp) }
                        .expect("a job");
                job.work();
                let got = job.sums().expect("the job has run");
                let want = reference_expert(id);
                let error = relative_rms(got, &want);
                assert!(
                    error.is_finite() && error < 0.1,
                    "{gate_ty}/{down_ty} expert {id}: {error:e}"
                );
            }
        }
    }
}
