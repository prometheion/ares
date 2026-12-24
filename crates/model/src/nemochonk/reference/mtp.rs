//! The MTP block of the model (section 4 of the study): one attention layer
//! with experts of its own that guesses one token further than the trunk.
//!
//! Cell `i` of the block pairs the trunk's state at cell `i`, as its output head
//! reads it ([`Window::final_mix`](super::Window::final_mix), behind
//! `output_norm`), with the token at cell `i + 1`; the largest logit of its row
//! is a guess for the token at cell `i + 2`. A chain goes on at cell `i + 1`
//! from the block's own state of cell `i` ([`MtpWindow::state`]) and the token
//! it guessed.
//!
//! The block has one plain residual and no streams:
//!
//! ```text
//! x  = input @ (rms(e) * embedding_norm, rms(y) * state_norm)
//! r  = x + attention(rms(x) * norm)
//! x' = r + shared(rms(r) * ffn_norm) + routed(rms(x) * moe.norm)
//! y' = rms(x') * output_norm
//! ```
//!
//! It keeps cells of its own ([`MtpState`]). Rows are run as a [`MtpWindow`],
//! which does not change the state, and a prefix of them is committed with
//! [`Reference::mtp_commit`].

use crate::nemochonk::error::Result;
use crate::nemochonk::weights::MtpWeights;

use super::{Cells, LogitRows, Observer, Reference, Routing, check_commit, pieces};

/// The cells of the MTP block of one sequence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MtpState {
    position: usize,
    cells: Cells,
}

impl MtpState {
    /// The state of a block that has seen no cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of cells the block holds: the cell of its next row.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The keys, the values and the index keys of the block's cells.
    pub fn cells(&self) -> [&[f32]; 3] {
        [&self.cells.k, &self.cells.v, &self.cells.index]
    }
}

/// What rows of the MTP block compute from a committed state.
#[derive(Clone, Debug)]
pub struct MtpWindow {
    /// The paired tokens of the rows.
    pub tokens: Vec<u32>,
    /// The cell of row 0.
    pub start: usize,
    /// The block's state behind its output norm, `rows * N` values: what the
    /// model's head reads and what the next link of a chain starts from.
    pub state: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `V` values each, from the model's head.
    pub logits: Vec<f32>,
    /// The picks of the block's router.
    pub routing: Routing,
    cells: Cells,
    n_vocab: usize,
}

impl MtpWindow {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The logits of `row`, when it has some.
    pub fn logits_of(&self, row: usize) -> Option<&[f32]> {
        let i = self.logit_rows.iter().position(|&r| r == row)?;
        Some(&self.logits[i * self.n_vocab..(i + 1) * self.n_vocab])
    }

    /// The token a row drafts: the largest of its logits, the lowest token of
    /// equal ones. `None` for a row without logits.
    pub fn draft(&self, row: usize) -> Option<u32> {
        let logits = self.logits_of(row)?;
        let mut best = 0;
        for (token, &logit) in logits.iter().enumerate() {
            if logit > logits[best] {
                best = token;
            }
        }
        Some(best as u32)
    }
}

impl Reference<'_, '_> {
    /// Runs rows of the MTP block from its committed `state`: row `t` is cell
    /// `state.position() + t`, starts from `y[t]` (`N` values: the trunk's
    /// state, or the block's own of the link before) and is paired with
    /// `tokens[t]`. Rows of one call see the cells of the rows before them, as
    /// the rows of a trunk window do. The state is not changed.
    ///
    /// # Panics
    ///
    /// Panics when `y` is not one row per token.
    pub fn draft_window(
        &self,
        head: &MtpWeights<'_>,
        state: &MtpState,
        y: &[f32],
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<MtpWindow> {
        self.draft_window_observed(head, state, y, tokens, logits, &mut ())
    }

    /// [`Reference::draft_window`] with a hook; the block reports as the layer
    /// behind the model's, with `mtp_in` as the name of its input.
    ///
    /// # Panics
    ///
    /// Panics when `y` is not one row per token.
    pub fn draft_window_observed(
        &self,
        head: &MtpWeights<'_>,
        state: &MtpState,
        y: &[f32],
        tokens: &[u32],
        logits: LogitRows,
        observer: &mut dyn Observer,
    ) -> Result<MtpWindow> {
        let c = self.config;
        let (n, n_embd, layer) = (tokens.len(), c.n_embd, c.n_layer());
        self.check_rows(state.position, tokens)?;
        assert_eq!(y.len(), n * n_embd, "y must be one row of the state per token");

        let norm = |x: &[f32], weight: &[f32]| {
            let mut out = vec![0.0f32; x.len()];
            for (x, out) in x.chunks_exact(n_embd).zip(out.chunks_exact_mut(n_embd)) {
                pieces::rms_norm(x, weight, c.rms_eps, out);
            }
            out
        };
        let add = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x + y).collect::<Vec<_>>();

        let (e, h) = (norm(&self.embed(tokens), &head.embedding_norm), norm(y, &head.state_norm));
        let joined: Vec<f32> = e
            .chunks_exact(n_embd)
            .zip(h.chunks_exact(n_embd))
            .flat_map(|(e, h)| e.iter().chain(h).copied())
            .collect();
        let x = self.product(&head.input, &joined, n);
        observer.tensor(Some(layer), "mtp_in", n, &x);

        let a = norm(&x, &head.norm);
        observer.tensor(Some(layer), "attn_in", n, &a);
        let (out, cells) = self.attention(
            &head.attention,
            &head.attention_shape,
            &state.cells,
            &a,
            n,
            layer,
            observer,
        );
        observer.tensor(Some(layer), "attn_out", n, &out);
        let r = add(&x, &out);

        // Router and experts read the block's input, in front of the attention.
        let early = norm(&x, &head.moe.norm);
        observer.tensor(Some(layer), "moe_in", n, &early);
        let f = norm(&r, &head.ffn_norm);
        observer.tensor(Some(layer), "ffn_in", n, &f);
        let (out, routing) =
            self.moe(&head.moe, &head.experts_shape, &early, &f, n, layer, observer);
        observer.tensor(Some(layer), "ffn_out", n, &out);

        let state_out = norm(&add(&r, &out), &head.output_norm);
        observer.tensor(Some(layer), "final_mix", n, &state_out);
        let (logit_rows, logits) = self.head(&state_out, n, logits);
        Ok(MtpWindow {
            tokens: tokens.to_vec(),
            start: state.position,
            state: state_out,
            logit_rows,
            logits,
            routing,
            cells,
            n_vocab: c.n_vocab,
        })
    }

    /// Applies the first `accepted` rows of `window` to `state`, which must be
    /// where the window started.
    pub fn mtp_commit(
        &self,
        state: &mut MtpState,
        window: &MtpWindow,
        accepted: usize,
    ) -> Result<()> {
        check_commit(state.position, window.start, window.rows(), accepted)?;
        state.cells.extend(&window.cells, accepted, window.rows());
        state.position += accepted;
        Ok(())
    }

    /// A chain of `links` drafts from the committed `state`: link 0 is the
    /// cell `state.position()`, starts from `y` (`N` values) and is paired with
    /// `token`; every other link starts from the block's state of the link
    /// before and is paired with its draft. Returns the drafts. The state is not
    /// changed: the cells of a chain are provisional.
    pub fn draft_chain(
        &self,
        head: &MtpWeights<'_>,
        state: &MtpState,
        y: &[f32],
        token: u32,
        links: usize,
    ) -> Result<Vec<u32>> {
        let mut state = state.clone();
        let (mut y, mut token) = (y.to_vec(), token);
        let mut drafts = Vec::with_capacity(links);
        for _ in 0..links {
            let window = self.draft_window(head, &state, &y, &[token], LogitRows::All)?;
            self.mtp_commit(&mut state, &window, 1)?;
            token = window.draft(0).expect("the row has logits");
            drafts.push(token);
            y = window.state;
        }
        Ok(drafts)
    }
}
