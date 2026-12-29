//! The whole `deepseek41` reference over the sequence state: windows of rows
//! that leave the state unchanged, a commit of a prefix of a window, and the
//! logits of the rows.

use crate::deepseek41::config::Config;
use crate::deepseek41::reference::attention::{RowSelections, SequenceState, attention_block};
use crate::deepseek41::reference::blocks::{EngramToken, norm};
use crate::deepseek41::reference::{engram_layer, feed_forward_half, final_mix, hc_mix, hc_write};
use crate::deepseek41::weights::Weights;
use crate::qwen4exp::reference::LogitRows;
use crate::reference::matmul;

/// The result of a sequence's rows from a committed state.
#[derive(Clone, Debug)]
pub struct Window {
    /// The tokens of the rows.
    pub tokens: Vec<u32>,
    /// The cell of row 0.
    pub start: usize,
    /// The residual streams after every layer, when kept: `residual[layer]`
    /// holds `rows * wide` values, one row after another.
    pub residual: Vec<Vec<f32>>,
    /// The output of the final RMS norm in front of the head, `rows * n_embd`.
    pub final_norm: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `n_vocab` values each.
    pub logits: Vec<f32>,
    states: Vec<SequenceState>,
    wide: usize,
    n_embd: usize,
    n_vocab: usize,
}

impl Window {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The residual of `row` after layer `layer` (`wide` values), when kept.
    pub fn residual_row(&self, layer: usize, row: usize) -> Option<&[f32]> {
        let r = self.residual.get(layer)?;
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

/// The forward pass of the whole model.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    keep_residual: bool,
    packed: bool,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, loaded for `config`.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        Self { config, weights, keep_residual: true, packed: false }
    }

    /// Whether windows keep the residual after every layer.
    pub fn keep_residual(mut self, keep: bool) -> Self {
        self.keep_residual = keep;
        self
    }

    /// Whether the caches store the packed trained formats (section 3.2 and
    /// 3.3): the window latent with `round8`, the compressed latent with
    /// `round4`, the index key with `round4p`. Off by default, the plain
    /// `f32` cache.
    pub fn packed(mut self, packed: bool) -> Self {
        self.packed = packed;
        self
    }

    /// Runs `tokens` from `state` without changing it, returning the window.
    pub fn window(&self, state: &SequenceState, tokens: &[u32], logits: LogitRows) -> Window {
        assert!(!tokens.is_empty(), "a window needs at least one row");
        let c = self.config;
        let start = state.position;
        assert!(
            tokens.iter().all(|&t| (t as usize) < c.n_vocab),
            "a token is outside the vocabulary of {}",
            c.n_vocab
        );
        assert!(start + tokens.len() <= c.n_ctx, "the rows pass the context of {} tokens", c.n_ctx);
        let mut run = state.clone();
        let mut residual =
            if self.keep_residual { vec![Vec::new(); c.n_layer] } else { Vec::new() };
        let mut final_norm = Vec::with_capacity(tokens.len() * c.n_embd);
        let mut logit_rows = Vec::new();
        let mut logits_out = Vec::new();
        let mut states = Vec::with_capacity(tokens.len());
        for (row, &token) in tokens.iter().enumerate() {
            let pos = run.position;
            let mut window = run.history.clone();
            window.push(EngramToken { id: token, image: false });
            let normed = self.step_token(&mut run, token, pos, &window, &mut residual);
            final_norm.extend_from_slice(&normed);
            let want = match logits {
                LogitRows::None => false,
                LogitRows::Last => row + 1 == tokens.len(),
                LogitRows::All => true,
            };
            if want {
                logits_out.extend(matmul(1, &self.weights.output, &normed, 1));
                logit_rows.push(row);
            }
            states.push(run.clone());
        }
        Window {
            tokens: tokens.to_vec(),
            start,
            residual,
            final_norm,
            logit_rows,
            logits: logits_out,
            states,
            wide: c.wide(),
            n_embd: c.n_embd,
            n_vocab: c.n_vocab,
        }
    }

    /// Commits the first `accepted` rows of `window` to `state`; the rows
    /// behind leave no trace.
    pub fn commit(&self, state: &mut SequenceState, window: &Window, accepted: usize) {
        assert_eq!(window.start, state.position, "the window was run from another cell");
        assert!(accepted <= window.rows(), "only {} rows of the window exist", window.rows());
        if accepted > 0 {
            *state = window.states[accepted - 1].clone();
        }
    }

    /// Runs `tokens` from `state` and commits all of them.
    pub fn forward(&self, state: &mut SequenceState, tokens: &[u32], logits: LogitRows) -> Window {
        let window = self.window(state, tokens, logits);
        self.commit(state, &window, window.rows());
        window
    }

    fn step_token(
        &self,
        state: &mut SequenceState,
        token: u32,
        pos: usize,
        engram_window: &[EngramToken],
        residuals: &mut [Vec<f32>],
    ) -> Vec<f32> {
        let c = self.config;
        let n = c.n_embd;
        let hc = c.hyper_connection.count;
        let mut row = vec![0.0f32; n];
        self.weights.token_embd.decode_row(token as usize, &mut row);
        let mut h = vec![0.0f32; hc * n];
        for stream in 0..hc {
            h[stream * n..(stream + 1) * n].copy_from_slice(&row);
        }
        let mut pre = vec![0.0f32; hc];
        pre[0] = 1.0;
        let mut selections = RowSelections::new(c).packed(self.packed);

        for layer in 0..c.n_layer {
            let lw = &self.weights.layers[layer];
            if c.layers[layer].engram {
                let stages = engram_layer(c, self.weights, layer, pos, engram_window, &h);
                h = stages.output;
            }
            let residual = h.clone();
            let attn_mix = hc_mix(c, &lw.hc_attn, &h);
            let collapsed = final_mix(c, &h, &pre);
            let attn_in = norm(c, &collapsed, &lw.attn_norm);
            let attn =
                attention_block(c, self.weights, layer, state, pos, &attn_in, &mut selections);
            h = hc_write(c, &residual, &attn.output, &attn_mix.post, &attn_mix.comb);

            let ffn = feed_forward_half(c, self.weights, layer, &h, &attn_mix.pre, false);
            h = ffn.output;
            pre = ffn.mixes.pre;
            if layer < residuals.len() {
                residuals[layer].extend_from_slice(&h);
            }
        }

        let mixed = final_mix(c, &h, &pre);
        let normed = norm(c, &mixed, &self.weights.output_norm);
        state.position += 1;
        if let Some(e) = &c.engram {
            if let Some(current) = engram_window.last() {
                state.history.push(*current);
            }
            let keep = e.ngram_size - 1;
            if state.history.len() > keep {
                let drop = state.history.len() - keep;
                state.history.drain(0..drop);
            }
        }
        normed
    }
}
