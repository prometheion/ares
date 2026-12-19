//! A CPU implementation of the forward pass of `muse-glimmer`, written to be read next to
//! the model and to be right. It is the oracle the device parts are held to.

use crate::muse_glimmer::config::Config;
use crate::muse_glimmer::error::{Error, Result};
use crate::muse_glimmer::weights::Weights;
use crate::reference::{dot, matmul, rms_scale, sigmoid, silu, widen};

/// What a sequence carries from token to token: the keys and values of every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    position: usize,
    layers: Vec<LayerState>,
}

#[derive(Clone, Debug, PartialEq)]
struct LayerState {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl SequenceState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        Self {
            position: 0,
            layers: (0..config.n_layer)
                .map(|_| LayerState { k: Vec::new(), v: Vec::new() })
                .collect(),
        }
    }

    /// The number of tokens the state has seen.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The keys and the values of an attention layer, `[position][kv head][dim]`.
    pub fn kv(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        let l = self.layers.get(layer)?;
        Some((&l.k, &l.v))
    }
}

/// Which rows of a window get logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitRows {
    /// None: only the hidden states are wanted.
    None,
    /// The last row only.
    Last,
    /// Every row.
    All,
}

/// What a window keeps of a layer so that its accepted prefix can be committed.
#[derive(Clone, Debug)]
struct LayerRows {
    /// Per row: the keys as they enter the cache (`n_head_kv * head_dim` values).
    k: Vec<f32>,
    /// Per row: the values as they enter the cache.
    v: Vec<f32>,
}

/// The result of running rows from a committed state.
#[derive(Clone, Debug)]
pub struct Window {
    /// The tokens of the rows.
    pub tokens: Vec<u32>,
    /// The position of row 0.
    pub start: usize,
    /// The hidden state after every block: `hidden[block]` has `rows * n_embd` values.
    pub hidden: Vec<Vec<f32>>,
    /// The output of the final norm, `rows * n_embd` values.
    pub final_norm: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `n_vocab` values each.
    pub logits: Vec<f32>,
    layers: Vec<LayerRows>,
    n_embd: usize,
    n_vocab: usize,
}

impl Window {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The hidden state of `row` after block `block`.
    pub fn hidden_row(&self, block: usize, row: usize) -> &[f32] {
        &self.hidden[block][row * self.n_embd..(row + 1) * self.n_embd]
    }

    /// The logits of `row`, when it has some.
    pub fn logits_of(&self, row: usize) -> Option<&[f32]> {
        let i = self.logit_rows.iter().position(|&r| r == row)?;
        Some(&self.logits[i * self.n_vocab..(i + 1) * self.n_vocab])
    }
}

/// The forward pass of a model.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    threads: usize,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, which were loaded for `config`.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self { config, weights, threads }
    }

    /// Uses `threads` threads for the large multiplications and the heads.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        self.config
    }

    fn rms_rows(&self, x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
        let d = self.config.n_embd;
        let rows = x.len() / d;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let scale = rms_scale(row, eps);
            for i in 0..d {
                let w = weight.map_or(1.0, |w| f64::from(w[i]));
                out[r * d + i] = (f64::from(row[i]) * scale * w) as f32;
            }
        }
        out
    }

    /// Runs `tokens` as consecutive rows from the committed `state` and returns what they
    /// compute. The state is not changed.
    pub fn window(
        &self,
        state: &SequenceState,
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<Window> {
        let c = self.config;
        let n = tokens.len();
        if n == 0 {
            return Err(Error::NoTokens);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= c.n_vocab) {
            return Err(Error::Token { token, n_vocab: c.n_vocab });
        }
        let end = state.position + n;
        if end > c.n_ctx {
            return Err(Error::Context { end, limit: c.n_ctx });
        }

        let mut x = vec![0.0f32; n * c.n_embd];
        for (row, &token) in tokens.iter().enumerate() {
            self.weights
                .token_embd
                .decode_row(token as usize, &mut x[row * c.n_embd..(row + 1) * c.n_embd]);
        }
        let x = self.rms_rows(&x, None, c.rms_eps);

        let mut hidden = Vec::with_capacity(c.n_layer);
        let mut rows = Vec::with_capacity(c.n_layer);
        let mut cur = x;
        for layer in 0..c.n_layer {
            let (out, kept) = self.run_layer(layer, state, &cur, n);
            cur = out;
            hidden.push(cur.clone());
            rows.push(kept);
        }

        let final_norm = self.rms_rows(&cur, Some(&self.weights.output_norm), c.rms_eps);
        let logit_rows: Vec<usize> = match logits {
            LogitRows::None => Vec::new(),
            LogitRows::Last => vec![n - 1],
            LogitRows::All => (0..n).collect(),
        };
        let mut head_in = Vec::with_capacity(logit_rows.len() * c.n_embd);
        for &row in &logit_rows {
            head_in.extend_from_slice(&final_norm[row * c.n_embd..(row + 1) * c.n_embd]);
        }
        let mut logits = if logit_rows.is_empty() {
            Vec::new()
        } else {
            matmul(self.threads, self.weights.head(), &head_in, logit_rows.len())
        };
        for v in &mut logits {
            let scaled = f64::from(*v) * f64::from(c.logit_scale);
            let capped = f64::from(c.logit_softcap) * (scaled / f64::from(c.logit_softcap)).tanh();
            *v = capped as f32;
        }

        Ok(Window {
            tokens: tokens.to_vec(),
            start: state.position,
            hidden,
            final_norm,
            logit_rows,
            logits,
            layers: rows,
            n_embd: c.n_embd,
            n_vocab: c.n_vocab,
        })
    }

    /// Runs block `layer` alone on `x` (`rows * n_embd` values) as rows that follow `state`.
    pub fn block(&self, layer: usize, state: &SequenceState, x: &[f32]) -> Vec<f32> {
        let d = self.config.n_embd;
        assert!(layer < self.config.n_layer, "the model has {} blocks", self.config.n_layer);
        assert!(x.len().is_multiple_of(d), "x must be whole rows of {d} values");
        self.run_layer(layer, state, x, x.len() / d).0
    }

    fn run_layer(
        &self,
        layer: usize,
        state: &SequenceState,
        x: &[f32],
        n: usize,
    ) -> (Vec<f32>, LayerRows) {
        let c = self.config;
        let l = &self.weights.layers[layer];
        let w = &l.attention;
        let a = &c.attention;
        let hd = a.head_dim;
        let (q_dim, kv_dim) = c.attention_dims();
        let d = c.n_embd;

        let normed = self.rms_rows(x, Some(&l.attn_norm), c.rms_eps);
        let q_raw = matmul(self.threads, &w.q, &normed, n);
        let gate_in = matmul(self.threads, &w.gate, &normed, n);
        let k_raw = matmul(self.threads, &w.k, &normed, n);
        let v = matmul(self.threads, &w.v, &normed, n);

        let mut q = vec![0.0f32; n * q_dim];
        let mut k = vec![0.0f32; n * kv_dim];
        for t in 0..n {
            for h in 0..a.n_head {
                let src = &q_raw[t * q_dim + h * hd..][..hd];
                let dst = &mut q[t * q_dim + h * hd..][..hd];
                let scale = rms_scale(src, c.rms_eps);
                for i in 0..hd {
                    dst[i] = (f64::from(src[i]) * scale * f64::from(w.q_norm[i])) as f32;
                }
                if c.rotates(layer) {
                    rope(&mut q[t * q_dim + h * hd..][..hd], state.position + t, a.rope.freq_base);
                }
            }
            for h in 0..a.n_head_kv {
                let src = &k_raw[t * kv_dim + h * hd..][..hd];
                let dst = &mut k[t * kv_dim + h * hd..][..hd];
                let scale = rms_scale(src, c.rms_eps);
                for i in 0..hd {
                    dst[i] = (f64::from(src[i]) * scale * f64::from(w.k_norm[i])) as f32;
                }
                if c.rotates(layer) {
                    rope(&mut k[t * kv_dim + h * hd..][..hd], state.position + t, a.rope.freq_base);
                }
            }
        }

        let (k_cache, v_cache) = state.kv(layer).unwrap_or((&[], &[]));
        let start = state.position;
        let group = a.n_head / a.n_head_kv;
        let attn_scale = 1.0 / (hd as f64).sqrt();
        let window = c.sliding[layer].then_some(c.sliding_window);
        let mut mixed = vec![0.0f32; n * q_dim];
        for t in 0..n {
            let pos = start + t;
            let lo = match window {
                Some(win) => (pos + 1).saturating_sub(win),
                None => 0,
            };
            for h in 0..a.n_head {
                let kv_head = h / group;
                let qh = widen(&q[t * q_dim + h * hd..][..hd]);
                let key = |j: usize| -> &[f32] {
                    if j < start {
                        &k_cache[j * kv_dim + kv_head * hd..][..hd]
                    } else {
                        &k[(j - start) * kv_dim + kv_head * hd..][..hd]
                    }
                };
                let value = |j: usize| -> &[f32] {
                    if j < start {
                        &v_cache[j * kv_dim + kv_head * hd..][..hd]
                    } else {
                        &v[(j - start) * kv_dim + kv_head * hd..][..hd]
                    }
                };
                let scores: Vec<f64> = (lo..=pos).map(|j| dot(&qh, key(j)) * attn_scale).collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut acc = vec![0.0f64; hd];
                for (i, &wj) in weights.iter().enumerate() {
                    for (a, &vv) in acc.iter_mut().zip(value(lo + i)) {
                        *a += wj * f64::from(vv);
                    }
                }
                for i in 0..hd {
                    let gate = sigmoid(f64::from(gate_in[t * q_dim + h * hd + i]));
                    mixed[t * q_dim + h * hd + i] = (acc[i] / total * gate) as f32;
                }
            }
        }
        let out = matmul(self.threads, &w.out, &mixed, n);
        let post = self.rms_rows(&out, Some(&l.post_attention_norm), c.post_norm_eps);
        let mut residual = vec![0.0f32; n * d];
        for i in 0..n * d {
            residual[i] = (f64::from(x[i]) + f64::from(post[i])) as f32;
        }

        let normed = self.rms_rows(&residual, Some(&l.ffn_norm), c.rms_eps);
        let gate = matmul(self.threads, &l.ffn_gate, &normed, n);
        let up = matmul(self.threads, &l.ffn_up, &normed, n);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (silu(f64::from(g)) * f64::from(u)) as f32)
            .collect();
        let down = matmul(self.threads, &l.ffn_down, &act, n);
        let post = self.rms_rows(&down, Some(&l.post_ffw_norm), c.post_norm_eps);
        let mut out = vec![0.0f32; n * d];
        for i in 0..n * d {
            out[i] = (f64::from(residual[i]) + f64::from(post[i])) as f32;
        }
        (out, LayerRows { k, v })
    }

    /// Applies the first `accepted` rows of `window` to `state`.
    pub fn commit(
        &self,
        state: &mut SequenceState,
        window: &Window,
        accepted: usize,
    ) -> Result<()> {
        if accepted > window.rows() {
            return Err(Error::Accepted { accepted, rows: window.rows() });
        }
        if window.start != state.position {
            return Err(Error::WindowPosition { window: window.start, state: state.position });
        }
        let kv_dim = self.config.attention_dims().1;
        for (layer_state, rows) in state.layers.iter_mut().zip(&window.layers) {
            layer_state.k.extend_from_slice(&rows.k[..accepted * kv_dim]);
            layer_state.v.extend_from_slice(&rows.v[..accepted * kv_dim]);
        }
        state.position += accepted;
        Ok(())
    }

    /// Runs `tokens` from `state` and commits all of them.
    pub fn forward(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<Window> {
        let window = self.window(state, tokens, logits)?;
        self.commit(state, &window, window.rows())?;
        Ok(window)
    }

    /// The weights, for tests that read them directly.
    pub fn weights(&self) -> &'a Weights<'g> {
        self.weights
    }
}

/// Turns a head by `position`, in llama.cpp's normal layout: the adjacent pairs
/// `(2p, 2p + 1)` (the GGUF stores Q and K un-permuted for this layout).
fn rope(head: &mut [f32], position: usize, freq_base: f32) {
    let dim = head.len();
    for p in 0..dim / 2 {
        let freq = f64::from(freq_base).powf(-2.0 * p as f64 / dim as f64);
        let angle = position as f64 * freq;
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (f64::from(head[2 * p]), f64::from(head[2 * p + 1]));
        head[2 * p] = (a * cos - b * sin) as f32;
        head[2 * p + 1] = (a * sin + b * cos) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::rope;

    #[test]
    fn rope_turns_adjacent_pairs() {
        // All frequencies are one with base 1, so at position 1 every pair turns by 1 radian.
        let mut head = [1.0f32, 0.0, 0.0, 1.0];
        rope(&mut head, 1, 1.0);
        let (sin, cos) = 1.0f64.sin_cos();
        let want = [cos as f32, sin as f32, -sin as f32, cos as f32];
        for (got, want) in head.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{head:?} != {want:?}");
        }
        // The NeoX pairing would keep the first and third values paired and differ.
        assert!((head[0] - cos as f32).abs() < 1e-6);
    }
}
