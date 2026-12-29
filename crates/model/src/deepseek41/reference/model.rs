//! The whole `deepseek41` reference over the sequence state: windows of rows
//! that leave the state unchanged, a commit of a prefix of a window, and the
//! logits of the rows.

use crate::deepseek41::config::Config;
use crate::deepseek41::reference::attention::{
    RowSelections, SequenceState, attention_block, layer_freqs,
};
use crate::deepseek41::reference::blocks::{EngramToken, norm};
use crate::deepseek41::reference::ops::{Rounding, rope_apply, round8};
use crate::deepseek41::reference::{engram_layer, feed_forward_half, final_mix, hc_mix, hc_write};
use crate::deepseek41::weights::Weights;
use crate::qwen4exp::reference::LogitRows;
use crate::reference::matmul;

/// The choices of a window that had a tie at their border, by `(row, layer)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChoiceTies {
    /// The indexer's cell choice.
    pub indexer: Vec<(usize, usize)>,
    /// The candidate-block choice.
    pub candidate: Vec<(usize, usize)>,
    /// The router's expert choice.
    pub router: Vec<(usize, usize)>,
}

/// The choices of one layer that had a tie at their border.
struct LayerTies {
    indexer: bool,
    candidate: bool,
    router: bool,
}

/// The row's tie log and kept rows while one token runs through the layers.
struct RowTies<'a> {
    row: usize,
    ties: &'a mut ChoiceTies,
    residuals: &'a mut [Vec<f32>],
    layer_inputs: &'a mut [Vec<f32>],
}

/// Where a row sits and whether it is an image row.
#[derive(Clone, Copy)]
struct RowContext {
    position: usize,
    image: bool,
}

/// The result of a sequence's rows from a committed state.
#[derive(Clone, Debug)]
pub struct Window {
    /// The tokens of the rows.
    pub tokens: Vec<u32>,
    /// Whether each row is an image row.
    pub image_rows: Vec<bool>,
    /// The cell of row 0.
    pub start: usize,
    /// The residual streams after every layer, when kept: `residual[layer]`
    /// holds `rows * wide` values, one row after another.
    pub residual: Vec<Vec<f32>>,
    /// The residual streams entering every layer, after the layer's Engram
    /// block and before its attention, when kept: `layer_inputs[layer]` holds
    /// `rows * wide` values, one row after another.
    pub layer_inputs: Vec<Vec<f32>>,
    /// The output of the final RMS norm in front of the head, `rows * n_embd`.
    pub final_norm: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `n_vocab` values each.
    pub logits: Vec<f32>,
    /// The choices whose border was a tie.
    pub ties: ChoiceTies,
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

    /// The streams of `row` entering layer `layer`, after its Engram block
    /// (`wide` values), when kept.
    pub fn layer_input_row(&self, layer: usize, row: usize) -> Option<&[f32]> {
        let r = self.layer_inputs.get(layer)?;
        Some(&r[row * self.wide..(row + 1) * self.wide])
    }

    /// The drafter's taps of `layers` over this window: one row per window
    /// row of `layers.len() * n_embd` values, the mean of the residual
    /// streams entering each layer after that layer's Engram block.
    pub fn taps(&self, layers: &[usize]) -> Vec<Vec<f32>> {
        assert!(self.n_embd > 0, "a window has a positive width");
        let hc = self.wide / self.n_embd;
        assert!(hc > 0, "a window has at least one stream");
        let rows = self.rows();
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut tap = Vec::with_capacity(layers.len() * self.n_embd);
            for &layer in layers {
                let input =
                    self.layer_input_row(layer, row).expect("the window keeps layer inputs");
                for d in 0..self.n_embd {
                    let mut sum = 0.0f64;
                    for stream in 0..hc {
                        sum += f64::from(input[stream * self.n_embd + d]);
                    }
                    tap.push((sum / hc as f64) as f32);
                }
            }
            out.push(tap);
        }
        out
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
    rounding: Rounding,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, loaded for `config`, with no rounding.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        Self { config, weights, keep_residual: true, rounding: Rounding::Plain }
    }

    /// Whether windows keep the residual after every layer.
    pub fn keep_residual(mut self, keep: bool) -> Self {
        self.keep_residual = keep;
        self
    }

    /// The maker's roundings the reference applies (sections 3.2 to 3.4):
    /// plain by default, the packed trained cache formats, or the maker's
    /// full forward as trained.
    pub fn rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }

    /// Runs `tokens` from `state` without changing it, returning the window.
    pub fn window(&self, state: &SequenceState, tokens: &[u32], logits: LogitRows) -> Window {
        self.window_rows(state, &text_rows(tokens), logits)
    }

    /// Runs `rows` from `state` without changing it, returning the window. A
    /// row with `image` set is an image row: the Engram n-gram cuts there,
    /// its Engram gate is zero and the router uses the vision bias.
    pub fn window_rows(
        &self,
        state: &SequenceState,
        rows: &[EngramToken],
        logits: LogitRows,
    ) -> Window {
        let mut run = state.clone();
        self.run_in_place(&mut run, rows, logits, state.position)
    }

    /// Commits the first `accepted` rows of `window` to `state`; the rows
    /// behind leave no trace.
    pub fn commit(&self, state: &mut SequenceState, window: &Window, accepted: usize) {
        assert_eq!(window.start, state.position, "the window was run from another cell");
        assert!(accepted <= window.rows(), "only {} rows of the window exist", window.rows());
        assert_eq!(
            window.image_rows.len(),
            window.tokens.len(),
            "one image flag per row of the window"
        );
        if accepted > 0 {
            let rows: Vec<EngramToken> = window.tokens[..accepted]
                .iter()
                .zip(&window.image_rows[..accepted])
                .map(|(&id, &image)| EngramToken { id, image })
                .collect();
            let _ = self.run_in_place(state, &rows, LogitRows::None, window.start);
        }
    }

    /// Runs `tokens` from `state` and commits all of them.
    pub fn forward(&self, state: &mut SequenceState, tokens: &[u32], logits: LogitRows) -> Window {
        self.forward_rows(state, &text_rows(tokens), logits)
    }

    /// Runs `rows` from `state` and commits all of them. A row with `image`
    /// set is an image row, as in [`Reference::window_rows`].
    pub fn forward_rows(
        &self,
        state: &mut SequenceState,
        rows: &[EngramToken],
        logits: LogitRows,
    ) -> Window {
        let start = state.position;
        self.run_in_place(state, rows, logits, start)
    }

    fn run_in_place(
        &self,
        state: &mut SequenceState,
        rows: &[EngramToken],
        logits: LogitRows,
        start: usize,
    ) -> Window {
        assert!(!rows.is_empty(), "a window needs at least one row");
        let c = self.config;
        assert!(
            rows.iter().all(|row| (row.id as usize) < c.n_vocab),
            "a token is outside the vocabulary of {}",
            c.n_vocab
        );
        assert!(start + rows.len() <= c.n_ctx, "the rows pass the context of {} tokens", c.n_ctx);
        assert_eq!(state.position, start, "the state is not at the window's cell");
        let mut residual =
            if self.keep_residual { vec![Vec::new(); c.n_layer] } else { Vec::new() };
        let mut layer_inputs =
            if self.keep_residual { vec![Vec::new(); c.n_layer] } else { Vec::new() };
        let mut final_norm = Vec::with_capacity(rows.len() * c.n_embd);
        let mut logit_rows = Vec::new();
        let mut logits_out = Vec::new();
        let mut ties = ChoiceTies::default();
        for (row, &token) in rows.iter().enumerate() {
            let pos = state.position;
            let mut window = state.history.clone();
            window.push(token);
            let normed = self.step_token(
                state,
                token,
                pos,
                &window,
                RowTies {
                    row,
                    ties: &mut ties,
                    residuals: &mut residual,
                    layer_inputs: &mut layer_inputs,
                },
            );
            final_norm.extend_from_slice(&normed);
            let want = match logits {
                LogitRows::None => false,
                LogitRows::Last => row + 1 == rows.len(),
                LogitRows::All => true,
            };
            if want {
                logits_out.extend(matmul(1, &self.weights.output, &normed, 1));
                logit_rows.push(row);
            }
        }
        Window {
            tokens: rows.iter().map(|row| row.id).collect(),
            image_rows: rows.iter().map(|row| row.image).collect(),
            start,
            residual,
            layer_inputs,
            final_norm,
            logit_rows,
            logits: logits_out,
            ties,
            wide: c.wide(),
            n_embd: c.n_embd,
            n_vocab: c.n_vocab,
        }
    }

    fn step_token(
        &self,
        state: &mut SequenceState,
        row: EngramToken,
        pos: usize,
        engram_window: &[EngramToken],
        row_ties: RowTies<'_>,
    ) -> Vec<f32> {
        let c = self.config;
        let n = c.n_embd;
        let hc = c.hyper_connection.count;
        let mut emb = vec![0.0f32; n];
        self.weights.token_embd.decode_row(row.id as usize, &mut emb);
        let mut h = vec![0.0f32; hc * n];
        for stream in 0..hc {
            h[stream * n..(stream + 1) * n].copy_from_slice(&emb);
        }
        let mut pre = vec![0.0f32; hc];
        pre[0] = 1.0;
        let mut selections = RowSelections::new(c).rounding(self.rounding);

        for layer in 0..c.n_layer {
            if c.layers[layer].engram {
                h = engram_layer(c, self.weights, layer, pos, engram_window, &h, self.rounding)
                    .output;
            }
            if layer < row_ties.layer_inputs.len() {
                row_ties.layer_inputs[layer].extend_from_slice(&h);
            }
            let (out, next_pre, layer_ties) = self.run_layer(
                layer,
                state,
                h,
                pre,
                &mut selections,
                RowContext { position: pos, image: row.image },
            );
            h = out;
            pre = next_pre;
            if layer_ties.indexer {
                row_ties.ties.indexer.push((row_ties.row, layer));
            }
            if layer_ties.candidate {
                row_ties.ties.candidate.push((row_ties.row, layer));
            }
            if layer_ties.router {
                row_ties.ties.router.push((row_ties.row, layer));
            }
            if layer < row_ties.residuals.len() {
                row_ties.residuals[layer].extend_from_slice(&h);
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

    fn run_layer(
        &self,
        layer: usize,
        state: &mut SequenceState,
        h: Vec<f32>,
        pre: Vec<f32>,
        selections: &mut RowSelections,
        row: RowContext,
    ) -> (Vec<f32>, Vec<f32>, LayerTies) {
        let c = self.config;
        let lw = &self.weights.layers[layer];
        let residual = h.clone();
        let attn_mix = hc_mix(c, &lw.hc_attn, &h);
        let collapsed = final_mix(c, &h, &pre);
        let attn_in = norm(c, &collapsed, &lw.attn_norm);
        let attn =
            attention_block(c, self.weights, layer, state, row.position, &attn_in, selections);
        let h = hc_write(c, &residual, &attn.output, &attn_mix.post, &attn_mix.comb);
        let ffn =
            feed_forward_half(c, self.weights, layer, &h, &attn_mix.pre, row.image, self.rounding);
        let ties = LayerTies {
            indexer: attn.indexer_tie,
            candidate: attn.candidate_tie,
            router: ffn.moe.routing.tie,
        };
        (ffn.output, ffn.mixes.pre, ties)
    }

    fn attention_input(&self, layer: usize, h: &[f32], pre: &[f32]) -> Vec<f32> {
        let c = self.config;
        let collapsed = final_mix(c, h, pre);
        norm(c, &collapsed, &self.weights.layers[layer].attn_norm)
    }

    fn window_latent(&self, layer: usize, m: &[f32], pos: usize) -> Vec<f32> {
        let c = self.config;
        let a = &c.attention;
        let hd = a.head_dim;
        let lw = &self.weights.layers[layer];
        let mut m_in = m.to_vec();
        if self.rounding == Rounding::AsTrained {
            round8(&mut m_in);
        }
        let mut kv = norm(c, &matmul(1, &lw.kv, &m_in, 1), &lw.kv_a_norm);
        rope_apply(
            &mut kv[hd - a.rope_dim..],
            &layer_freqs(c, c.layers[layer].compression),
            pos,
            false,
        );
        if self.rounding != Rounding::Plain {
            round8(&mut kv);
        }
        kv
    }

    /// Runs `tokens` and returns the logits of the last row, computing a layer
    /// behind the last K/V source only on the last rows it needs.
    ///
    /// A layer behind the last source reads older tokens only through the
    /// source's shared compressed cache (already made for every row by the
    /// source layer) and its own sliding window. So the last row of the final
    /// layer needs the last row of the layer before it at the window's width,
    /// that layer the window before it, and so on: `1 + (n_layer - 1 - l) *
    /// (window - 1)` rows of each layer after the source. The window rings of
    /// those layers are filled for their newest `window` rows, so the state
    /// then equals a full run's state.
    pub fn forward_shortcut(&self, state: &mut SequenceState, tokens: &[u32]) -> Vec<f32> {
        let c = self.config;
        let rows = tokens.len();
        assert!(rows > 0, "a window needs at least one row");
        assert!(
            tokens.iter().all(|&t| (t as usize) < c.n_vocab),
            "a token is outside the vocabulary of {}",
            c.n_vocab
        );
        let start_pos = state.position;
        assert!(start_pos + rows <= c.n_ctx, "the rows pass the context of {} tokens", c.n_ctx);
        let Some(last_source) = (0..c.n_layer).filter(|&l| c.is_kv_source(l)).max() else {
            let window = self.forward(state, tokens, LogitRows::Last);
            return window.logits_of(rows - 1).expect("last row has logits").to_vec();
        };
        let late_engram = ((last_source + 1)..c.n_layer).any(|l| c.layers[l].engram);
        if last_source + 1 == c.n_layer || late_engram {
            let window = self.forward(state, tokens, LogitRows::Last);
            return window.logits_of(rows - 1).expect("last row has logits").to_vec();
        }

        let n = c.n_embd;
        let hc = c.hyper_connection.count;
        let wide = c.wide();
        let window = c.attention.sliding_window;
        let hd = c.attention.head_dim;

        let mut outputs: Vec<Vec<f32>> = Vec::with_capacity(rows);
        let mut pres: Vec<Vec<f32>> = Vec::with_capacity(rows);
        let mut row_selections: Vec<RowSelections> = Vec::with_capacity(rows);
        for (row_index, &token) in tokens.iter().enumerate() {
            let pos = start_pos + row_index;
            let mut engram_window = state.history.clone();
            engram_window.push(EngramToken { id: token, image: false });
            let mut row = vec![0.0f32; n];
            self.weights.token_embd.decode_row(token as usize, &mut row);
            let mut h = vec![0.0f32; wide];
            for stream in 0..hc {
                h[stream * n..(stream + 1) * n].copy_from_slice(&row);
            }
            let mut pre = vec![0.0f32; hc];
            pre[0] = 1.0;
            let mut selections = RowSelections::new(c).rounding(self.rounding);
            for layer in 0..=last_source {
                if c.layers[layer].engram {
                    h = engram_layer(
                        c,
                        self.weights,
                        layer,
                        pos,
                        &engram_window,
                        &h,
                        self.rounding,
                    )
                    .output;
                }
                let (out, next_pre, _) = self.run_layer(
                    layer,
                    state,
                    h,
                    pre,
                    &mut selections,
                    RowContext { position: pos, image: false },
                );
                h = out;
                pre = next_pre;
            }
            outputs.push(h);
            pres.push(pre);
            row_selections.push(selections);
            if let Some(e) = &c.engram {
                state.history.push(EngramToken { id: token, image: false });
                let keep = e.ngram_size - 1;
                if state.history.len() > keep {
                    let drop = state.history.len() - keep;
                    state.history.drain(0..drop);
                }
            }
        }

        let mut prev_outputs = outputs;
        let mut prev_pres = pres;
        for layer in (last_source + 1)..c.n_layer {
            let len = rows.min(1 + (c.n_layer - 1 - layer) * (window - 1));
            let start_row = rows - len;
            let look_start = start_row.saturating_sub(window - 1);
            for q in look_start..start_row {
                let m = self.attention_input(layer, &prev_outputs[q], &prev_pres[q]);
                let kv = self.window_latent(layer, &m, start_pos + q);
                let w = &mut state.layers[layer].window;
                w.extend_from_slice(&kv);
                let wrows = w.len() / hd;
                if wrows > window {
                    w.drain(0..(wrows - window) * hd);
                }
            }
            let mut new_outputs = vec![Vec::new(); rows];
            let mut new_pres = vec![Vec::new(); rows];
            for q in start_row..rows {
                row_selections[q].source_complete = true;
                let (out, next_pre, _) = self.run_layer(
                    layer,
                    state,
                    prev_outputs[q].clone(),
                    prev_pres[q].clone(),
                    &mut row_selections[q],
                    RowContext { position: start_pos + q, image: false },
                );
                new_outputs[q] = out;
                new_pres[q] = next_pre;
            }
            prev_outputs = new_outputs;
            prev_pres = new_pres;
        }

        let last = rows - 1;
        let mixed = final_mix(c, &prev_outputs[last], &prev_pres[last]);
        let normed = norm(c, &mixed, &self.weights.output_norm);
        let logits = matmul(1, &self.weights.output, &normed, 1);
        state.position = start_pos + rows;
        logits
    }
}

fn text_rows(tokens: &[u32]) -> Vec<EngramToken> {
    tokens.iter().map(|&id| EngramToken { id, image: false }).collect()
}
