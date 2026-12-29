//! A CPU implementation of the forward pass of `nemochonk`, written to be read
//! next to `docs/dev/studies/mistral-5-nano.md` (sections 2 and 3) and to be
//! right.
//!
//! It is an oracle, not an engine: clarity and exactness come before speed.
//! The arithmetic is the architecture's own, in `f32` storage with `f64` sums
//! and transcendental functions (`crate::reference`), as in the references of
//! the other architectures; it does not imitate the rounding of any other
//! implementation. In particular Mistral's own code keeps activations in BF16
//! and K, V and index keys in FP8, and llama.cpp rounds the input of every
//! quantized matrix; none of that is done here.
//!
//! # Windows and state
//!
//! The state of a sequence is explicit ([`SequenceState`]): per recurrent layer
//! the last inputs of the convolution and the matrices of the delta product;
//! per attention layer the key, the value and the index key of every cell.
//! Rows are run as a [`Window`] with [`Reference::window`], which starts from
//! the committed state and does not change it. [`Reference::commit`] then
//! applies the first `accepted` rows of a window to the state, which is what
//! the engine does after verifying a draft. Rejected rows leave no trace.
//! [`Reference::forward`] is a window that is committed whole.
//!
//! A row gives the same bits whether it is run alone, in a window with others,
//! or after a commit of the rows before it, because every sum has one fixed
//! order. The order of the cells comes from the recurrent layers and from what
//! a row sees: there is no rotary position.
//!
//! The MTP block (section 4) is in `mtp.rs`: the attention and expert functions
//! of this module with the block's own weights, on what [`Window::final_mix`]
//! holds.

mod blocks;
mod mtp;

pub use mtp::{MtpState, MtpWindow};

// What a window is asked for and what a hook sees are the same for every
// mixture.
pub use crate::qwen4exp::reference::{LogitRows, Observer, Recorder, Routing};

/// The operations of the reference that GPU kernels are held to one by one.
/// Each is a pure function over slices with one documented order of summation.
pub mod pieces {
    pub use super::blocks::{
        cell_score, clamped_relu2, delta_product, experts_sum, gated_head_norm, layer_norm, route,
        select_cells, stream_read, stream_write,
    };
    pub use crate::qwen4exp::reference::pieces::decay;
    pub use crate::reference::{
        attend, conv_silu, l2_norm, matmul, rms_norm, sigmoid, silu, softplus,
    };
}

use std::collections::BTreeMap;

use crate::nemochonk::config::{Attention, Config, Delta, Experts, FeedForward, Mixer as Kind};
use crate::nemochonk::error::{Error, Result};
use crate::nemochonk::weights::{
    AttentionWeights, DeltaWeights, DenseFfn, FeedForwardWeights, Matrix, Mixer, Moe, Streams,
    Weights,
};
use crate::reference::{conv_advance, logits_of, matmul, par_ranges};

/// The epsilon in the norm of queries and keys of the delta product. The
/// architecture fixes it; it is not the RMS norms'.
pub const L2_EPS: f32 = 1e-6;

/// What a sequence carries from token to token (section 3.5 of the study).
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    position: usize,
    layers: Vec<LayerState>,
}

#[derive(Clone, Debug, PartialEq)]
enum LayerState {
    /// `conv`: per channel the last `conv_kernel - 1` inputs, oldest first.
    /// `delta`: per head a matrix `[value index][key index]`.
    Delta {
        conv: Vec<f32>,
        delta: Vec<f32>,
    },
    Attention(Cells),
}

/// The cells of an attention layer: per cell the key and the value
/// (`head_dim` each) and the index key (`indexer.key_dim`).
#[derive(Clone, Debug, Default, PartialEq)]
struct Cells {
    k: Vec<f32>,
    v: Vec<f32>,
    index: Vec<f32>,
}

impl Cells {
    /// Appends the first `accepted` of the `rows` cells of `new`.
    fn extend(&mut self, new: &Cells, accepted: usize, rows: usize) {
        for (own, new) in
            [(&mut self.k, &new.k), (&mut self.v, &new.v), (&mut self.index, &new.index)]
        {
            own.extend_from_slice(&new[..new.len() / rows * accepted]);
        }
    }
}

impl SequenceState {
    /// The state of a sequence that has not seen a token.
    pub fn new(config: &Config) -> Self {
        let layers = config
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Kind::Delta(d) => LayerState::Delta {
                    conv: vec![0.0; d.conv_dim() * (d.conv_kernel - 1)],
                    delta: vec![0.0; d.state_len()],
                },
                Kind::Attention(_) => LayerState::Attention(Cells::default()),
            })
            .collect();
        Self { position: 0, layers }
    }

    /// The number of cells the state holds: the cell of the next token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The last inputs of a recurrent layer's convolution: per channel
    /// `conv_kernel - 1` values, oldest first. `None` for an attention layer.
    pub fn conv(&self, layer: usize) -> Option<&[f32]> {
        match &self.layers[layer] {
            LayerState::Delta { conv, .. } => Some(conv),
            LayerState::Attention(_) => None,
        }
    }

    /// The matrices of a recurrent layer, `[head][value index][key index]`.
    /// `None` for an attention layer.
    pub fn delta(&self, layer: usize) -> Option<&[f32]> {
        match &self.layers[layer] {
            LayerState::Delta { delta, .. } => Some(delta),
            LayerState::Attention(_) => None,
        }
    }

    /// The keys, the values and the index keys of an attention layer's cells.
    /// `None` for a recurrent layer.
    pub fn cells(&self, layer: usize) -> Option<[&[f32]; 3]> {
        match &self.layers[layer] {
            LayerState::Attention(cells) => Some([&cells.k, &cells.v, &cells.index]),
            LayerState::Delta { .. } => None,
        }
    }
}

/// What a window keeps of a layer so that a prefix of its rows can be committed
/// without running the matrices again.
#[derive(Clone, Debug)]
enum LayerRows {
    Delta(DeltaRows),
    /// The cells of the rows.
    Attention(Cells),
}

/// Per row of a recurrent layer: the projections in front of the convolution
/// (`conv_dim`), the normed query and keys, the values, the decay exponent of
/// each head and the write strengths.
#[derive(Clone, Debug)]
struct DeltaRows {
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
}

impl DeltaRows {
    /// Row `t` for head `head` on the head's matrix `s`.
    fn step(&self, d: &Delta, t: usize, head: usize, s: &mut [f32], out: Option<&mut [f32]>) {
        let (dk, dv, heads) = (d.key_dim, d.value_dim, d.n_head);
        // Update by update, the heads inside.
        let updates: Vec<(&[f32], &[f32], f32)> = (0..d.updates)
            .map(|i| {
                let at = i * heads + head;
                (
                    &self.k[t * d.k_dim() + at * dk..][..dk],
                    &self.v[t * d.v_dim() + at * dv..][..dv],
                    self.beta[t * d.updates * heads + at],
                )
            })
            .collect();
        let q = &self.q[t * d.q_dim() + head * dk..][..dk];
        pieces::delta_product(s, q, &updates, self.g[t * heads + head], out);
    }
}

/// The result of running rows from a committed state.
#[derive(Clone, Debug)]
pub struct Window {
    /// The tokens of the rows.
    pub tokens: Vec<u32>,
    /// The cell of row 0.
    pub start: usize,
    /// The residual after every layer, when the reference keeps it
    /// ([`Reference::keep_residual`]): `residual[layer]` has `rows * D`
    /// values, stream `s` of a row at `[s * N, (s + 1) * N)`.
    pub residual: Vec<Vec<f32>>,
    /// What the head reads, behind `output_norm`: `rows * N` values. The MTP
    /// block starts from it.
    pub final_mix: Vec<f32>,
    /// The rows that have logits, in order.
    pub logit_rows: Vec<usize>,
    /// The logits of those rows, `V` values each.
    pub logits: Vec<f32>,
    /// The router's picks, per layer; empty for a layer without experts.
    pub routing: Vec<Routing>,
    layers: Vec<LayerRows>,
    wide: usize,
    n_vocab: usize,
}

impl Window {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The residual of `row` after layer `layer` (`D` values), when it was
    /// kept.
    pub fn residual_row(&self, layer: usize, row: usize) -> Option<&[f32]> {
        self.residual.get(layer).map(|r| &r[row * self.wide..(row + 1) * self.wide])
    }

    /// The logits of `row`, when it has some.
    pub fn logits_of(&self, row: usize) -> Option<&[f32]> {
        logits_of(&self.logit_rows, &self.logits, self.n_vocab, row)
    }
}

/// The forward pass of a model.
#[derive(Debug)]
pub struct Reference<'a, 'g> {
    config: &'a Config,
    weights: &'a Weights<'g>,
    threads: usize,
    keep_residual: bool,
    rounded: bool,
    /// The cells the links of the MTP block read ([`Reference::block_window`]).
    window: Option<usize>,
}

impl<'a, 'g> Reference<'a, 'g> {
    /// A reference for `weights`, which were loaded for `config`. It uses as
    /// many threads as the machine has and keeps the residual after every
    /// layer.
    pub fn new(config: &'a Config, weights: &'a Weights<'g>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self { config, weights, threads, keep_residual: true, rounded: false, window: None }
    }

    /// The rows of the MTP block read the newest `cells` cells they see, or all of them while they
    /// see no more, without the indexer's selection: its links over a window of the newest cells
    /// (#327).
    pub fn block_window(mut self, cells: usize) -> Self {
        self.window = Some(cells);
        self
    }

    /// Uses `threads` threads for the large multiplications, the heads and the
    /// experts. The result does not depend on the number.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Whether windows keep the residual after every layer
    /// ([`Window::residual`]).
    pub fn keep_residual(mut self, keep: bool) -> Self {
        self.keep_residual = keep;
        self
    }

    /// Every product with a matrix in a quantized type multiplies its input
    /// rounded as llama.cpp's CPU backend rounds it (`llama_cpp_rounding`).
    /// Not the model's arithmetic: it tells the effect of that rounding from a
    /// difference that matters when the reference is compared with llama.cpp on
    /// a quantized file. (The devices' kernels round a little differently,
    /// [`ares_quant::act`].) Off by default.
    pub fn round_as_llama_cpp(mut self, round: bool) -> Self {
        self.rounded = round;
        self
    }

    /// `w` times the `n` rows `x`, with the input rounded where
    /// [`Reference::round_as_llama_cpp`] says so.
    fn product(&self, w: &Matrix<'_>, x: &[f32], n: usize) -> Vec<f32> {
        self.product_on(self.threads, w, x, n)
    }

    /// [`Reference::product`] on `threads` threads.
    fn product_on(&self, threads: usize, w: &Matrix<'_>, x: &[f32], n: usize) -> Vec<f32> {
        if self.rounded && w.ty().is_quantized() {
            matmul(threads, w, &llama_cpp_rounding(x), n)
        } else {
            matmul(threads, w, x, n)
        }
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        self.config
    }

    /// Runs `tokens` as consecutive rows from the committed `state` and
    /// returns what they compute. The state is not changed.
    pub fn window(
        &self,
        state: &SequenceState,
        tokens: &[u32],
        logits: LogitRows,
    ) -> Result<Window> {
        self.window_observed(state, tokens, logits, &mut ())
    }

    /// [`Reference::window`] with a hook that is shown the intermediate
    /// results, the routing and the selected cells. The names of the results:
    ///
    /// | Name | Width | What |
    /// | --- | --- | --- |
    /// | `embedding` | `N` | the token's row of `token_embd` |
    /// | `attn_in` | `N` | the read in front of the recurrent or attention part |
    /// | `moe_in` | `N` | the read of router and experts, in front of the mixer too |
    /// | `attn_out` | `N` | the output of the recurrent or attention part |
    /// | `ffn_in` | `N` | the read in front of the second half |
    /// | `ffn_out` | `N` | the output of the second half |
    /// | `layer_out` | `D` | the residual after the layer |
    /// | `final_mix` | `N` | the read in front of the output head |
    ///
    /// A layer that is a mixer alone has no `ffn_*`, one without experts no
    /// `moe_in`.
    pub fn window_observed(
        &self,
        state: &SequenceState,
        tokens: &[u32],
        logits: LogitRows,
        observer: &mut dyn Observer,
    ) -> Result<Window> {
        let c = self.config;
        let n = tokens.len();
        self.check_rows(state.position, tokens)?;

        // The embedding, copied to every stream.
        let x = self.embed(tokens);
        observer.tensor(None, "embedding", n, &x);
        let mut h = Vec::with_capacity(n * c.wide());
        for row in x.chunks_exact(c.n_embd) {
            for _ in 0..c.n_stream {
                h.extend_from_slice(row);
            }
        }

        let mut residual = Vec::new();
        let mut layers = Vec::with_capacity(c.n_layer());
        let mut routing = Vec::with_capacity(c.n_layer());
        for layer in 0..c.n_layer() {
            let (rows, picks) = self.run_layer(layer, state, &mut h, n, observer);
            if self.keep_residual {
                residual.push(h.clone());
            }
            layers.push(rows);
            routing.push(picks);
        }

        let w = self.weights;
        let final_mix = self.read(&h, &w.head_read, &w.output_norm);
        observer.tensor(None, "final_mix", n, &final_mix);
        let (logit_rows, logits) = self.head(&final_mix, n, logits);
        Ok(Window {
            tokens: tokens.to_vec(),
            start: state.position,
            residual,
            final_mix,
            logit_rows,
            logits,
            routing,
            layers,
            wide: c.wide(),
            n_vocab: c.n_vocab,
        })
    }

    /// Runs layer `layer` alone on `h`, the residual of consecutive rows that
    /// enters it (rows of `D` values), as rows that follow the committed
    /// `state`, and returns the residual that leaves it. This is the unit a GPU
    /// implementation is compared with layer by layer: give both the same input
    /// and compare the outputs. The state is not changed.
    ///
    /// # Panics
    ///
    /// Panics when `layer` is out of range or `h` is not whole rows.
    pub fn block(
        &self,
        layer: usize,
        state: &SequenceState,
        h: &[f32],
        observer: &mut dyn Observer,
    ) -> Vec<f32> {
        let wide = self.config.wide();
        assert!(h.len().is_multiple_of(wide), "h must be rows of {wide} values");
        let mut out = h.to_vec();
        self.run_layer(layer, state, &mut out, h.len() / wide, observer);
        out
    }

    /// Applies the first `accepted` rows of `window` to `state`, which must be
    /// where the window started. Rows past `accepted` are dropped.
    pub fn commit(
        &self,
        state: &mut SequenceState,
        window: &Window,
        accepted: usize,
    ) -> Result<()> {
        check_commit(state.position, window.start, window.rows(), accepted)?;
        for (layer, (own, rows)) in state.layers.iter_mut().zip(&window.layers).enumerate() {
            match (own, rows, &self.config.layers[layer].mixer) {
                (LayerState::Attention(own), LayerRows::Attention(new), _) => {
                    own.extend(new, accepted, window.rows());
                }
                (LayerState::Delta { conv, delta }, LayerRows::Delta(rows), Kind::Delta(d)) => {
                    commit_delta(d, conv, delta, rows, accepted);
                }
                _ => unreachable!("the window was run on a state of this configuration"),
            }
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

    /// Refuses rows that cannot follow cell `position`.
    fn check_rows(&self, position: usize, tokens: &[u32]) -> Result<()> {
        let c = self.config;
        if tokens.is_empty() {
            return Err(Error::NoTokens);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= c.n_vocab) {
            return Err(Error::Token { token, n_vocab: c.n_vocab });
        }
        let end = position + tokens.len();
        if end > c.n_ctx {
            return Err(Error::Context { end, limit: c.n_ctx });
        }
        Ok(())
    }

    /// The rows of `token_embd` for `tokens`.
    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let mut x = vec![0.0f32; tokens.len() * n_embd];
        for (&token, row) in tokens.iter().zip(x.chunks_exact_mut(n_embd)) {
            self.weights.token_embd.decode_row(token as usize, row);
        }
        x
    }

    /// The rows `which` of `mix` (`n` rows of `N` values) and their logits.
    fn head(&self, mix: &[f32], n: usize, which: LogitRows) -> (Vec<usize>, Vec<f32>) {
        let rows = match which {
            LogitRows::None => return (Vec::new(), Vec::new()),
            LogitRows::Last => n - 1..n,
            LogitRows::All => 0..n,
        };
        let n_embd = self.config.n_embd;
        let mix = &mix[rows.start * n_embd..rows.end * n_embd];
        (rows.clone().collect(), self.product(&self.weights.output, mix, rows.len()))
    }

    /// The input of a half: `rms(sum_s read[s] * h[s]) * norm` for every row of
    /// the residual `h`.
    fn read(&self, h: &[f32], read: &[f32], norm: &[f32]) -> Vec<f32> {
        let c = self.config;
        let mut sum = vec![0.0f32; c.n_embd];
        let mut out = vec![0.0f32; h.len() / c.n_stream];
        for (row, out) in h.chunks_exact(c.wide()).zip(out.chunks_exact_mut(c.n_embd)) {
            pieces::stream_read(row, read, &mut sum);
            pieces::rms_norm(&sum, norm, c.rms_eps, out);
        }
        out
    }

    /// One layer over the `n` rows of `h`, in place (section 2 of the study).
    fn run_layer(
        &self,
        layer: usize,
        state: &SequenceState,
        h: &mut [f32],
        n: usize,
        observer: &mut dyn Observer,
    ) -> (LayerRows, Routing) {
        let c = self.config;
        let w = &self.weights.layers[layer];
        let write = |h: &mut [f32], streams: &Streams, out: &[f32]| {
            for (h, out) in h.chunks_exact_mut(c.wide()).zip(out.chunks_exact(c.n_embd)) {
                pieces::stream_write(h, &streams.keep, &streams.write, out);
            }
        };

        let a = self.read(h, &w.streams.read, &w.norm);
        observer.tensor(Some(layer), "attn_in", n, &a);
        // Router and experts read the streams as they are in front of the mixer.
        let early = match &w.second {
            Some(second) => match &second.ffn {
                FeedForwardWeights::Experts { read, moe } => Some(self.read(h, read, &moe.norm)),
                FeedForwardWeights::Dense(_) => None,
            },
            None => None,
        };
        if let Some(early) = &early {
            observer.tensor(Some(layer), "moe_in", n, early);
        }

        let (out, rows) = match (&w.mixer, &c.layers[layer].mixer, &state.layers[layer]) {
            (Mixer::Delta(w), Kind::Delta(d), LayerState::Delta { conv, delta }) => {
                let (out, rows) = self.delta(w, d, conv, delta, &a, n);
                (out, LayerRows::Delta(rows))
            }
            (Mixer::Attention(w), Kind::Attention(shape), LayerState::Attention(cells)) => {
                let (out, rows) = self.attention(w, shape, cells, &a, n, layer, observer);
                (out, LayerRows::Attention(rows))
            }
            _ => unreachable!("weights and state were built for this configuration"),
        };
        observer.tensor(Some(layer), "attn_out", n, &out);
        write(h, &w.streams, &out);

        let mut routing = Routing::default();
        if let Some(second) = &w.second {
            let f = self.read(h, &second.streams.read, &second.norm);
            observer.tensor(Some(layer), "ffn_in", n, &f);
            let out = match (&second.ffn, &c.layers[layer].ffn, &early) {
                (FeedForwardWeights::Dense(w), _, _) => self.dense_ffn(w, &f, n),
                (
                    FeedForwardWeights::Experts { moe, .. },
                    FeedForward::Experts(shape),
                    Some(early),
                ) => {
                    let (out, picks) = self.moe(moe, shape, early, &f, n, layer, observer);
                    routing = picks;
                    out
                }
                _ => unreachable!("the weights were built for this configuration"),
            };
            observer.tensor(Some(layer), "ffn_out", n, &out);
            write(h, &second.streams, &out);
        }
        observer.tensor(Some(layer), "layer_out", n, h);
        (rows, routing)
    }

    /// 3.2, a recurrent mixer over `n` rows `x` (`[n, N]`), from the committed
    /// inputs `conv` and matrices `state`. Returns the output (`[n, N]`) and
    /// what a commit needs.
    fn delta(
        &self,
        w: &DeltaWeights<'_>,
        d: &Delta,
        conv: &[f32],
        state: &[f32],
        x: &[f32],
        n: usize,
    ) -> (Vec<f32>, DeltaRows) {
        let (dk, dv, cd) = (d.key_dim, d.value_dim, d.conv_dim());
        let (qd, kd, vd, od) = (d.q_dim(), d.k_dim(), d.v_dim(), d.out_dim());

        // Query, keys and values side by side go through one convolution, then silu.
        let parts = [&w.q, &w.k, &w.v].map(|part| self.product(part, x, n));
        let mut qkv = Vec::with_capacity(n * cd);
        for t in 0..n {
            for (part, dim) in parts.iter().zip([qd, kd, vd]) {
                qkv.extend_from_slice(&part[t * dim..(t + 1) * dim]);
            }
        }
        let mixed = pieces::conv_silu(&w.conv, d.conv_kernel - 1, conv, &qkv, cd, n);
        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * kd];
        let mut v = vec![0.0f32; n * vd];
        for (t, row) in mixed.chunks_exact(cd).enumerate() {
            let heads = |from: &[f32], to: &mut [f32]| {
                for (from, to) in from.chunks_exact(dk).zip(to.chunks_exact_mut(dk)) {
                    pieces::l2_norm(from, L2_EPS, to);
                }
            };
            heads(&row[..qd], &mut q[t * qd..(t + 1) * qd]);
            heads(&row[qd..qd + kd], &mut k[t * kd..(t + 1) * kd]);
            v[t * vd..(t + 1) * vd].copy_from_slice(&row[qd + kd..]);
        }
        let g = self
            .product(&w.alpha, x, n)
            .iter()
            .enumerate()
            .map(|(i, &x)| pieces::decay(x, w.dt_bias[i % d.n_head], w.a[i % d.n_head]))
            .collect();
        let beta = self
            .product(&w.beta, x, n)
            .iter()
            .map(|&x| pieces::sigmoid(f64::from(x)) as f32)
            .collect();
        let rows = DeltaRows { qkv, q, k, v, g, beta };

        // One head per work item, from the committed matrices.
        let per_head = par_ranges(self.threads, d.n_head, n * dk * dv * 3 * d.updates, |heads| {
            let mut out = vec![0.0f32; heads.len() * n * dv];
            for (head, out) in heads.zip(out.chunks_exact_mut(n * dv)) {
                let mut s = state[head * dk * dv..(head + 1) * dk * dv].to_vec();
                for (t, out) in out.chunks_exact_mut(dv).enumerate() {
                    rows.step(d, t, head, &mut s, Some(out));
                }
            }
            out
        });

        let z = self.product(&w.gate, x, n);
        let mut gated = vec![0.0f32; n * od];
        for t in 0..n {
            for head in 0..d.n_head {
                let at = t * od + head * dv;
                pieces::gated_head_norm(
                    &per_head[(head * n + t) * dv..][..dv],
                    &z[at..at + dv],
                    &w.norm[head * dv..(head + 1) * dv],
                    self.config.rms_eps,
                    &mut gated[at..at + dv],
                );
            }
        }
        (self.product(&w.out, &gated, n), rows)
    }

    /// 3.3, an attention mixer over `n` rows `x` (`[n, N]`) behind the
    /// committed `cells`. Returns the output (`[n, N]`) and the rows' cells.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        w: &AttentionWeights<'_>,
        a: &Attention,
        cells: &Cells,
        x: &[f32],
        n: usize,
        layer: usize,
        observer: &mut dyn Observer,
    ) -> (Vec<f32>, Cells) {
        let ix = &a.indexer;
        let (hd, id, n_embd) = (a.head_dim, ix.key_dim, self.config.n_embd);
        let start = cells.k.len() / hd;

        let q = self.product(&w.q, x, n);
        // The key is normed behind its product.
        let mut index = vec![0.0f32; n * id];
        let raw = self.product(&w.indexer_k, x, n);
        for (raw, key) in raw.chunks_exact(id).zip(index.chunks_exact_mut(id)) {
            pieces::layer_norm(raw, w.indexer_k_norm.each_ref().map(Vec::as_slice), ix.eps, key);
        }
        let own = Cells { k: self.product(&w.k, x, n), v: self.product(&w.v, x, n), index };
        // Value `cell` of the committed ones or of the rows'.
        fn cell<'s>(before: &'s [f32], own: &'s [f32], dim: usize, cell: usize) -> &'s [f32] {
            let start = before.len() / dim;
            match cell.checked_sub(start) {
                None => &before[cell * dim..(cell + 1) * dim],
                Some(row) => &own[row * dim..(row + 1) * dim],
            }
        }

        // What a row past the budget scores its cells with: the queries, normed in
        // front of their product, and a weight for each, of the input as it is.
        let scoring = (start + n > ix.top_k).then(|| {
            let mut normed = vec![0.0f32; n * n_embd];
            for (x, normed) in x.chunks_exact(n_embd).zip(normed.chunks_exact_mut(n_embd)) {
                let norm = w.indexer_q_norm.each_ref().map(Vec::as_slice);
                pieces::layer_norm(x, norm, ix.eps, normed);
            }
            let scale = 1.0 / ((ix.n_head * id) as f64).sqrt();
            let weights: Vec<f32> = self
                .product(&w.indexer_proj, x, n)
                .iter()
                .map(|&w| (f64::from(w) * scale) as f32)
                .collect();
            (self.product(&w.indexer_q, &normed, n), weights)
        });

        // Which cells each row reads: all it sees up to the budget, the best of
        // them past it.
        let mut picked: Vec<Vec<u32>> = Vec::with_capacity(n);
        for t in 0..n {
            let visible = start + t + 1;
            let window = self.window.filter(|_| layer == self.config.n_layer());
            let (cells, scores) = match &scoring {
                _ if window.is_some() => {
                    let first = visible.saturating_sub(window.unwrap_or(visible));
                    ((first as u32..visible as u32).collect(), Vec::new())
                }
                Some((u, weights)) if visible > ix.top_k => {
                    let u = &u[t * ix.n_head * id..(t + 1) * ix.n_head * id];
                    let weights = &weights[t * ix.n_head..(t + 1) * ix.n_head];
                    let key = |at| cell(&cells.index, &own.index, id, at);
                    let scores: Vec<f32> =
                        (0..visible).map(|at| pieces::cell_score(u, weights, key(at))).collect();
                    (pieces::select_cells(ix.top_k, &scores), scores)
                }
                _ => ((0..visible as u32).collect(), Vec::new()),
            };
            observer.selection(layer, t, &cells, &scores);
            picked.push(cells);
        }

        // Every query head reads the one head of keys and values.
        let longest = picked.iter().map(Vec::len).max().unwrap_or(0);
        let heads = par_ranges(self.threads, n * a.n_head, longest * hd * 2, |items| {
            let mut out = vec![0.0f32; items.len() * hd];
            for (item, out) in items.zip(out.chunks_exact_mut(hd)) {
                let read = picked[item / a.n_head].iter().map(|&at| {
                    let at = at as usize;
                    (cell(&cells.k, &own.k, hd, at), cell(&cells.v, &own.v, hd, at))
                });
                let sum = pieces::attend(&q[item * hd..(item + 1) * hd], read);
                for (out, sum) in out.iter_mut().zip(sum) {
                    *out = sum as f32;
                }
            }
            out
        });
        (self.product(&w.out, &heads, n), own)
    }

    /// A feed-forward part of two matrices over `n` rows `x`:
    /// `down act(up x)`.
    fn dense_ffn(&self, w: &DenseFfn<'_>, x: &[f32], n: usize) -> Vec<f32> {
        let mut act = self.product(&w.up, x, n);
        pieces::clamped_relu2(&mut act, self.config.clamp);
        self.product(&w.down, &act, n)
    }

    /// 3.4, the mixture of experts over `n` rows: router and experts read `c`,
    /// the shared expert `f` (`[n, N]` each). An expert's matrices are fetched
    /// from the file for the rows that picked it.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        w: &Moe<'_>,
        e: &Experts,
        c: &[f32],
        f: &[f32],
        n: usize,
        layer: usize,
        observer: &mut dyn Observer,
    ) -> (Vec<f32>, Routing) {
        let k = e.used;
        let logits = self.product(&w.router, c, n);
        let mut routing = Routing { ids: vec![0; n * k], weights: vec![0.0; n * k] };
        // Expert to the (row, rank) pairs that picked it.
        let mut users: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
        for (t, logits) in logits.chunks_exact(e.count).enumerate() {
            let ids = &mut routing.ids[t * k..(t + 1) * k];
            let weights = &mut routing.weights[t * k..(t + 1) * k];
            pieces::route(logits, &w.bias, e.scale, ids, weights);
            observer.routing(layer, t, ids, weights);
            for (rank, &id) in ids.iter().enumerate() {
                users.entry(id).or_default().push((t, rank));
            }
        }

        // Every (row, expert) pair on the latent input, one expert at a time.
        let z = self.product(&w.latent_down, c, n);
        let users: Vec<(u32, Vec<(usize, usize)>)> = users.into_iter().collect();
        let outputs = par_ranges(self.threads, users.len(), 2 * e.latent * e.ff, |range| {
            let mut out = Vec::new();
            for (id, pairs) in &users[range] {
                let x: Vec<f32> = pairs
                    .iter()
                    .flat_map(|&(t, _)| &z[t * e.latent..(t + 1) * e.latent])
                    .copied()
                    .collect();
                let mut act = self.product_on(1, &w.up.expert(*id as usize), &x, pairs.len());
                pieces::clamped_relu2(&mut act, self.config.clamp);
                out.extend(self.product_on(1, &w.down.expert(*id as usize), &act, pairs.len()));
            }
            out
        });
        let mut routed = vec![0.0f32; n * k * e.latent];
        let pairs = users.iter().flat_map(|(_, pairs)| pairs);
        for (&(t, rank), output) in pairs.zip(outputs.chunks_exact(e.latent)) {
            routed[(t * k + rank) * e.latent..][..e.latent].copy_from_slice(output);
        }

        // The norm acts on the sum of all picks.
        let mut sum = vec![0.0f32; e.latent];
        let mut normed = vec![0.0f32; n * e.latent];
        for (t, normed) in normed.chunks_exact_mut(e.latent).enumerate() {
            let routed = &routed[t * k * e.latent..(t + 1) * k * e.latent];
            pieces::experts_sum(routed, &routing.weights[t * k..(t + 1) * k], &mut sum);
            pieces::rms_norm(&sum, &w.routed_norm, self.config.rms_eps, normed);
        }
        let mut out = self.product(&w.latent_up, &normed, n);
        for (out, shared) in out.iter_mut().zip(self.dense_ffn(&w.shared, f, n)) {
            *out += shared;
        }
        (out, routing)
    }
}

/// `x` as llama.cpp's CPU backend multiplies it with a quantized matrix on a
/// processor with AVX2: int8 codes with an `f16` scale per 32 values. The codes
/// are `x * (127 / amax)`, ties to even. Its portable encoder, which
/// [`ares_quant::quantize`] repeats, divides by the scale and rounds halves away
/// from zero. The inputs of the first layer of a quantized file are scaled Q8_0
/// embeddings and hold many exact ties, so the two differ there.
fn llama_cpp_rounding(x: &[f32]) -> Vec<f32> {
    let mut rounded = Vec::with_capacity(x.len());
    for group in x.chunks(32) {
        let amax = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = ares_quant::f16_to_f32(ares_quant::f32_to_f16(amax / 127.0));
        // A group too small for an `f16` scale is 0 there, whatever its codes are.
        let codes = if scale > 0.0 { 127.0 / amax } else { 0.0 };
        rounded.extend(group.iter().map(|v| (v * codes).round_ties_even() * scale));
    }
    rounded
}

/// Refuses a commit that does not fit a state at `position`.
fn check_commit(position: usize, start: usize, rows: usize, accepted: usize) -> Result<()> {
    if accepted > rows {
        return Err(Error::Accepted { accepted, rows });
    }
    if start != position {
        return Err(Error::WindowPosition { window: start, state: position });
    }
    Ok(())
}

/// Applies the first `accepted` rows of a recurrent layer's window to its state.
fn commit_delta(d: &Delta, conv: &mut [f32], delta: &mut [f32], rows: &DeltaRows, accepted: usize) {
    conv_advance(conv, d.conv_kernel - 1, &rows.qkv, d.conv_dim(), accepted);
    for (head, s) in delta.chunks_exact_mut(d.key_dim * d.value_dim).enumerate() {
        for t in 0..accepted {
            rows.step(d, t, head, s, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::llama_cpp_rounding;

    #[test]
    fn a_tie_goes_to_the_even_code_and_a_tiny_group_to_zero() {
        let mut x = [0.0f32; 64];
        (x[0], x[1], x[2]) = (127.0, 2.5, -3.5);
        // Squares of small values can be so small that 127 over the largest is infinite.
        (x[32], x[33]) = (1e-38, 1e-39);
        let rounded = llama_cpp_rounding(&x);
        assert_eq!(rounded[..4], [127.0, 2.0, -4.0, 0.0]);
        assert_eq!(rounded[32..], [0.0; 32]);
    }
}
