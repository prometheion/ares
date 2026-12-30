//! The tensors of a model by role, the other half of its description beside
//! [`Shape`]. A role a model may lack is an `Option`: there is no second flag that
//! could disagree. An architecture fills the table from its file (`qwen35::Weights` and
//! `qwen4exp::Weights` turn into it); the names in the file and the checks of their shapes are the
//! architecture's. How a role is laid out on a device and cut under a split (rows by heads,
//! columns, whole) is the pipeline's, from the role's kind (`load.rs`, `placement.rs`).
//!
//! Matrices stay as the stored blocks, borrowed from the file; the small vectors (norms, the
//! convolution, the decay's parameters) are `f32`.

use std::ops::Range;

use ares_core::Activation;
use ares_gpu::IndexNorm;
use ares_runtime::expert_store::cpu::ExpertFactors;

use super::shape::{
    CellScore, Experts, FeedForward, Indexer, LayerKind, QueryNorm, Shape, StreamMix,
};
use crate::files::{ExpertPlace, ExpertStack, Matrix};

/// Every tensor of a model that its pipeline reads. The rows of an n-gram table are none of them
/// ([`super::shape::Lookup::TABLE`]).
#[derive(Clone, Debug)]
pub struct Tensors<'g> {
    /// The token embedding table, `n_vocab` rows of `n_embd`.
    pub embedding: Matrix<'g>,
    /// The weight of the norm in front of the head.
    pub output_norm: Vec<f32>,
    /// The output head, `n_embd` to `n_vocab`, when the model has one of its own; `None` when
    /// it reads the embedding table (a tied head).
    pub output: Option<Matrix<'g>>,
    /// The layers, [`super::Shape::n_layer`] of them.
    pub layers: Vec<LayerTensors<'g>>,
    /// The MTP layer (the model's next-token-prediction block), when a dense model has one. The
    /// block of a mixture is read when it is to draft
    /// ([`Architecture::block_of`](crate::architectures::Architecture::block_of)).
    pub mtp: Option<DraftBlock<'g>>,
    /// The stream mixer in front of the head, for a residual of several streams
    /// ([`super::Shape::n_stream`]); its read norms the streams, and `output_norm` is empty.
    pub head_mixer: Option<StreamMixerTensors<'g>>,
    /// What the rows start from in place of the embedding, for a part of one layer that is a
    /// draft block of the model's own kind (`part/block.rs`); `None` for a model.
    pub inbound: Option<InboundTensors<'g>>,
}

impl<'g> Tensors<'g> {
    /// The matrix that turns the final hidden state into logits.
    pub fn head(&self) -> &Matrix<'g> {
        self.output.as_ref().unwrap_or(&self.embedding)
    }

    /// Refuses recurrent blocks and stream mixers that are not those `shape` describes, as
    /// [`Tensors::check_feed_forward`] does the feed-forward parts.
    pub fn check_mixers(&self, shape: &Shape) -> Result<(), String> {
        if self.layers.len() != shape.n_layer() {
            return Err(format!(
                "{} layers of tensors for {} layers of the shape",
                self.layers.len(),
                shape.n_layer()
            ));
        }
        let (n_stream, n_embd) = (shape.n_stream, shape.n_embd);
        let mixer_kind = |m: &StreamMixerTensors<'_>, writes: bool| {
            m.is(shape.stream_mix, n_stream, n_embd, writes)
        };
        for (i, (layer, layer_kind)) in self.layers.iter().zip(&shape.layers).enumerate() {
            match (&layer.mixer, layer_kind) {
                (MixerTensors::Recurrent(r), LayerKind::Recurrent) => {
                    r.check(shape).map_err(|what| format!("layer {i}, recurrent block: {what}"))?;
                }
                (MixerTensors::Attention(_), LayerKind::Attention { .. }) => {}
                (MixerTensors::Recurrent(_), _) => {
                    return Err(format!(
                        "layer {i}: a recurrent block for a layer of another kind"
                    ));
                }
                (MixerTensors::Attention(_), _) => {
                    return Err(format!("layer {i}: attention for a layer of another kind"));
                }
            }
            let Some(streams) = &layer.streams else {
                if n_stream > 1 {
                    return Err(format!("layer {i}: the streams are missing"));
                }
                continue;
            };
            let halves = [Some(&streams.mixer), streams.ffn.as_ref()];
            if !halves.into_iter().flatten().all(|m| mixer_kind(m, true))
                || streams.routed.as_ref().is_some_and(|read| !read.is(n_stream, n_embd))
            {
                return Err(format!("layer {i}: its stream mixers are not {:?}", shape.stream_mix));
            }
        }
        match &self.head_mixer {
            Some(mixer) if !mixer_kind(mixer, false) => {
                Err(format!("the head's stream mixer is not {:?}", shape.stream_mix))
            }
            None if n_stream > 1 => Err("the head's stream mixer is missing".into()),
            _ => Ok(()),
        }
    }

    /// Refuses feed-forward parts that are not those `shape` describes: the two halves of a
    /// description come from one file, and what both of them say has to agree.
    pub fn check_feed_forward(&self, shape: &Shape) -> Result<(), String> {
        let layers = self.layers.iter().zip(&shape.ff).enumerate();
        for (i, (layer, ff)) in layers {
            let checked = match (&layer.ffn, ff) {
                (FeedForwardTensors::None, FeedForward::None) => Ok(()),
                (FeedForwardTensors::Dense(ffn), FeedForward::Dense { ff, activation }) => {
                    ffn.check(*activation, shape.n_embd, *ff, "the dense part")
                }
                (FeedForwardTensors::Experts(moe), FeedForward::Experts(e)) => {
                    moe.check(e, shape.n_embd)
                }
                _ => Err("the tensors are of another kind than the description's".into()),
            };
            let streams = layer.streams.as_ref();
            let read = streams.is_none_or(|s| s.ffn.is_some() != (*ff == FeedForward::None));
            let early = streams.and_then(|s| s.routed.as_ref());
            let checked = match checked {
                Err(what) => Err(what),
                Ok(()) if !read => {
                    Err("a stream mixer in front of nothing, or none in front of it".into())
                }
                Ok(()) if ff.experts().is_some_and(|e| e.early) != early.is_some() => {
                    Err("a read in front of the layer's mixer for no experts, or none".into())
                }
                Ok(()) => Ok(()),
            };
            checked.map_err(|what| format!("layer {i}, feed-forward part: {what}"))?;
        }
        Ok(())
    }
}

/// The tensors of one layer: a mixer and a feed-forward part, each behind a norm of the
/// residual stream, or behind a stream mixer of a residual of several streams.
#[derive(Clone, Debug)]
pub struct LayerTensors<'g> {
    /// The weight of the norm in front of the mixer; empty behind a stream mixer.
    pub mixer_norm: Vec<f32>,
    /// The weight of the norm in front of the feed-forward part; empty behind a stream mixer.
    pub ffn_norm: Vec<f32>,
    /// The weight of the norm after the mixer (`None`: none).
    pub post_mixer_norm: Option<Vec<f32>>,
    /// The weight of the norm after the feed-forward part (`None`: none).
    pub post_ffn_norm: Option<Vec<f32>>,
    /// The mixer: a recurrent block or attention.
    pub mixer: MixerTensors<'g>,
    /// The feed-forward part: a dense one or a mixture of experts.
    pub ffn: FeedForwardTensors<'g>,
    /// The stream mixers in front of the two halves, for a residual of several streams.
    pub streams: Option<LayerStreams<'g>>,
    /// The n-gram block, on the layer that has it ([`super::shape::Lookup::layer`]).
    pub lookup: Option<LookupTensors<'g>>,
}

/// The stream mixers of a layer of a residual of several streams: what reads each half's
/// input from the streams and takes its output back into them (`blocks/mixer.rs`).
#[derive(Clone, Debug)]
pub struct LayerStreams<'g> {
    /// In front of the mixer.
    pub mixer: StreamMixerTensors<'g>,
    /// In front of the feed-forward part; `None` for a layer without one.
    pub ffn: Option<StreamMixerTensors<'g>>,
    /// What the router and the routed experts read in front of the layer's mixer, where they do
    /// ([`Experts::early`](super::shape::Experts::early)).
    pub routed: Option<FixedRead>,
}

/// What reads the input of a half, or of the head, from a residual of several streams
/// ([`StreamMix`]).
#[derive(Clone, Debug)]
pub enum StreamMixerTensors<'g> {
    LowRank(LowRankMixer<'g>),
    Fixed(FixedMixer),
}

impl<'g> StreamMixerTensors<'g> {
    /// The mixer of low rank, where it is one.
    pub fn low_rank(&self) -> Option<&LowRankMixer<'g>> {
        match self {
            Self::LowRank(mixer) => Some(mixer),
            Self::Fixed(_) => None,
        }
    }

    /// Whether it is of the kind `mix`, for `n_stream` streams of `n_embd` values; with `writes`
    /// it takes the output of a half back into them.
    fn is(&self, mix: StreamMix, n_stream: usize, n_embd: usize, writes: bool) -> bool {
        match (self, mix) {
            (Self::LowRank(m), StreamMix::LowRank { rank }) => {
                m.down.rows() == rank && m.inject.is_some() == writes
            }
            (Self::Fixed(m), StreamMix::Fixed) => {
                let weights = [&m.keep, &m.write].map(|w| w.len());
                m.read.is(n_stream, n_embd)
                    && weights == if writes { [n_stream; 2] } else { [0; 2] }
            }
            _ => false,
        }
    }
}

/// A read of the streams by constants: `rms(sum_s read[s] * h[s]) * norm`.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedRead {
    /// What the sum takes of each stream.
    pub read: Vec<f32>,
    /// The weight of the norm of the sum, `n_embd` values.
    pub norm: Vec<f32>,
}

impl FixedRead {
    /// The read of a plain residual, `rms(h) * norm`.
    pub fn plain(norm: Vec<f32>) -> Self {
        Self { read: vec![1.0], norm }
    }

    fn is(&self, n_stream: usize, n_embd: usize) -> bool {
        self.read.len() == n_stream && self.norm.len() == n_embd
    }
}

/// A half's read and write of the streams by constants of the layer: the write of its output `u`
/// is `h[s] = keep[s] * h[s] + write[s] * u`.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedMixer {
    pub read: FixedRead,
    /// What each stream keeps of itself, and what it takes of the output; both empty in front of
    /// the head, which writes nothing back.
    pub keep: Vec<f32>,
    pub write: Vec<f32>,
}

impl FixedMixer {
    /// A half on a plain residual, which adds its output to what it read: `h = h + u`, exactly, by
    /// constants of 1.
    pub fn plain(norm: Vec<f32>) -> Self {
        Self { read: FixedRead::plain(norm), keep: vec![1.0], write: vec![1.0] }
    }
}

/// A stream mixer of `n_stream` streams of `n_embd` values and a rank ([`StreamMix::LowRank`]).
#[derive(Clone, Debug)]
pub struct LowRankMixer<'g> {
    /// The weight of the streams' norm, a value per value and stream.
    pub norm: Vec<f32>,
    /// The streams' normed values to the low rank, per stream.
    pub down: Matrix<'g>,
    /// The low rank to the mixer's gate.
    pub up: Matrix<'g>,
    /// The normed streams to what the half's write adds back to every stream; `None` in front
    /// of the head.
    pub inject: Option<Matrix<'g>>,
}

/// The mixer of a layer, by its kind ([`super::LayerKind`]).
#[derive(Clone, Debug)]
pub enum MixerTensors<'g> {
    /// A recurrent block (the gated delta rule).
    Recurrent(RecurrentTensors<'g>),
    /// Attention.
    Attention(AttentionTensors<'g>),
}

/// The projection of a recurrent block's input to its channels: the queries of every key head, the
/// keys of every update, the values of every update
/// ([`Recurrent::conv_dim`](super::shape::Recurrent::conv_dim)).
#[derive(Clone, Debug)]
pub enum Projection<'g> {
    /// One matrix, `n_embd` to the channels.
    One(Matrix<'g>),
    /// A matrix for the queries, for the keys and for the values, each of a type of its own.
    Apart([Matrix<'g>; 3]),
}

impl<'g> Projection<'g> {
    /// Its matrices.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix<'g>> {
        match self {
            Self::One(m) => std::slice::from_ref(m),
            Self::Apart(parts) => parts.as_slice(),
        }
        .iter()
    }

    /// The one matrix.
    ///
    /// # Panics
    ///
    /// Panics for three: the dense pipeline, which asks, opens no model with them (they come with
    /// the delta product, [`super::Shape::check_dense`]).
    pub fn one(&self) -> &Matrix<'g> {
        match self {
            Self::One(m) => m,
            Self::Apart(_) => panic!("queries, keys and values are three matrices"),
        }
    }
}

/// The tensors of a recurrent block.
#[derive(Clone, Debug)]
pub struct RecurrentTensors<'g> {
    /// The queries, keys and values.
    pub qkv: Projection<'g>,
    /// The gate of the output norm, `n_embd` to the values.
    pub gate: Matrix<'g>,
    /// The convolution: its taps for each channel, channel by channel; the last tap multiplies
    /// the newest input.
    pub conv: Vec<f32>,
    /// The bias added to the decay's input, per value head.
    pub dt_bias: Vec<f32>,
    /// The decay's rate per value head, a negative number.
    pub a: Vec<f32>,
    /// The input of beta, `n_embd` to the value heads, update by update.
    pub beta: Matrix<'g>,
    /// The input of the decay, `n_embd` to the value heads.
    pub alpha: Matrix<'g>,
    /// The weight of the gated norm: over a value head, the same for all, or over each of them.
    pub norm: Vec<f32>,
    /// The output projection, the values to `n_embd`.
    pub out: Matrix<'g>,
}

impl RecurrentTensors<'_> {
    /// The value heads the norm has weights for: 1, or all of a model of shape `c`.
    pub(crate) fn norm_heads(&self, c: &Shape) -> usize {
        self.norm.len() / c.recurrent.head_v_dim.max(1)
    }

    /// Refuses tensors that are not those of the recurrent layers of `c`.
    fn check(&self, c: &Shape) -> Result<(), String> {
        let r = &c.recurrent;
        let (keys, values) = (r.updates * r.key_dim(), r.updates * r.value_dim());
        let rows: Vec<usize> = self.qkv.matrices().map(Matrix::rows).collect();
        let projected = match &self.qkv {
            Projection::One(_) => rows == [r.conv_dim()],
            Projection::Apart(_) => rows == [r.key_dim(), keys, values],
        };
        if !projected {
            return Err(format!("{rows:?} rows of queries, keys and values"));
        }
        let of = |m: &Matrix<'_>, rows: usize| m.rows() == rows && m.cols() == c.n_embd;
        let input = [(&self.gate, r.value_dim()), (&self.beta, r.beta_dim())];
        if !input.into_iter().chain([(&self.alpha, r.n_v_heads)]).all(|(m, rows)| of(m, rows)) {
            return Err("the gate, the betas or the decay's input are of other heads".into());
        }
        if (self.out.cols(), self.out.rows()) != (r.value_dim(), c.n_embd) {
            return Err("the output projection does not read the values".into());
        }
        let floats = [self.conv.len(), self.dt_bias.len(), self.a.len()];
        if floats != [r.conv_dim() * r.conv_kernel, r.n_v_heads, r.n_v_heads] {
            return Err("the taps or the decay's parameters are of other heads".into());
        }
        if ![r.head_v_dim, r.value_dim()].contains(&self.norm.len()) {
            return Err(format!("a norm of {} values", self.norm.len()));
        }
        Ok(())
    }
}

/// Where the output gate of an attention block is.
#[derive(Clone, Debug)]
pub enum GateTensors<'g> {
    /// In the queries' matrix, `n_embd` to `n_head * head_dim * 2`: per head its query, then its
    /// gate.
    InQuery,
    /// In a matrix of its own, `n_embd` to `n_head * head_dim`, which reads the same normed input.
    Own(Matrix<'g>),
    /// Nowhere: the output is not gated.
    None,
}

impl<'g> GateTensors<'g> {
    /// The matrix of its own, where it has one.
    pub fn own(&self) -> Option<&Matrix<'g>> {
        match self {
            Self::Own(gate) => Some(gate),
            Self::InQuery | Self::None => None,
        }
    }
}

/// The tensors of an attention block.
#[derive(Clone, Debug)]
pub struct AttentionTensors<'g> {
    /// The queries, `n_embd` to `n_head * head_dim`, or twice as much with the gate in them.
    pub q: Matrix<'g>,
    /// The output gate.
    pub gate: GateTensors<'g>,
    /// The keys, `n_embd` to `n_head_kv * head_dim`.
    pub k: Matrix<'g>,
    /// The values, `n_embd` to `n_head_kv * head_dim`.
    pub v: Matrix<'g>,
    /// The output projection, `n_head * head_dim` to `n_embd`.
    pub out: Matrix<'g>,
    /// The weight of the norm over each query head (`None`: the queries are not normed).
    pub q_norm: Option<Vec<f32>>,
    /// The weight of the norm over each key head (`None`: the keys are not normed).
    pub k_norm: Option<Vec<f32>>,
    /// The indexer whose selection a row past its dense limit reads, where the attention has
    /// one ([`super::shape::Indexer`]; boxed: most attention has none).
    pub indexer: Option<Box<IndexerTensors<'g>>>,
}

/// The tensors of the indexer of a sparse attention layer (`blocks/indexer.rs`).
#[derive(Clone, Debug)]
pub struct IndexerTensors<'g> {
    /// The indexer's queries, `n_embd` to `n_head * key_dim`.
    pub q: Matrix<'g>,
    /// The raw key of a cell, `n_embd` to `key_dim`.
    pub k: Matrix<'g>,
    /// The norm of its queries: over each query head, or over the `n_embd` values their product
    /// reads ([`super::shape::QueryNorm`]).
    pub q_norm: NormTensors,
    /// The norm over a pooled key.
    pub k_norm: NormTensors,
    /// What makes the weight of each query head's score, `n_embd` to `n_head`
    /// ([`super::shape::CellScore::Weighted`]).
    pub weights: Option<Matrix<'g>>,
}

impl IndexerTensors<'_> {
    /// The indexer `c` describes in layer `layer`, whose tensors these are: refused, by what
    /// differs, where they are another's.
    pub(crate) fn checked(&self, c: &Shape, layer: usize) -> Result<Indexer, String> {
        let bad = |what: &str| Err(format!("layer {layer}: the indexer's {what}"));
        let Some(indexer) = c.indexer(layer) else {
            return bad("tensors are there, and the layer is described without one");
        };
        let of = |m: &Matrix<'_>, rows: usize| m.rows() == rows && m.cols() == c.n_embd;
        if !of(&self.q, indexer.n_head * indexer.key_dim) || !of(&self.k, indexer.key_dim) {
            return bad("queries or keys are not of its heads and their width");
        }
        let weights = match (indexer.score, &self.weights) {
            (CellScore::Sum, None) => true,
            (CellScore::Weighted, Some(weights)) => of(weights, indexer.n_head),
            _ => false,
        };
        if !weights {
            return bad("weights of the heads are not what its score takes");
        }
        let queries = match indexer.query_norm {
            QueryNorm::Heads => indexer.key_dim,
            QueryNorm::Input => c.n_embd,
            QueryNorm::None => 0,
        };
        for (what, norm, n) in
            [("queries", &self.q_norm, queries), ("keys", &self.k_norm, indexer.key_dim)]
        {
            let layer_norm = matches!(indexer.norm, IndexNorm::Layer(_));
            let bias = norm.bias.as_ref().map(Vec::len);
            if norm.weight.len() != n || bias != layer_norm.then_some(n) {
                return bad(&format!("norm of the {what} is of another kind or width"));
            }
        }
        Ok(indexer)
    }
}

/// The tensors of a norm: a weight for every value, and a bias where the norm has one.
#[derive(Clone, Debug, PartialEq)]
pub struct NormTensors {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl NormTensors {
    /// An RMS norm's, a weight alone.
    pub fn rms(weight: Vec<f32>) -> Self {
        Self { weight, bias: None }
    }

    /// As the kernels read them: the weights, and the biases directly behind them.
    pub(crate) fn values(&self) -> Vec<f32> {
        self.weight.iter().chain(self.bias.iter().flatten()).copied().collect()
    }
}

/// The feed-forward part of a layer, by its kind ([`super::shape::FeedForward`]).
#[derive(Clone, Debug)]
pub enum FeedForwardTensors<'g> {
    /// None: the layer is its mixer alone.
    None,
    /// A dense one.
    Dense(FfnTensors<'g>),
    /// A mixture of experts (boxed: it is much larger than a dense part).
    Experts(Box<ExpertTensors<'g>>),
}

impl<'g> FeedForwardTensors<'g> {
    /// The dense part.
    ///
    /// # Panics
    ///
    /// Panics for a layer of experts: the dense pipeline, which asks, opens no model with one
    /// ([`super::Shape::check_dense`]).
    pub fn dense(&self) -> &FfnTensors<'g> {
        match self {
            Self::Dense(dense) => dense,
            Self::Experts(_) => panic!("a layer of experts has no dense feed-forward part"),
            Self::None => panic!("the layer has no feed-forward part"),
        }
    }

    /// The mixture of experts.
    ///
    /// # Panics
    ///
    /// Panics for a layer without experts.
    pub fn experts(&self) -> &ExpertTensors<'g> {
        self.routed().expect("the layer has no experts")
    }

    /// The mixture of experts, where the layer has one.
    pub fn routed(&self) -> Option<&ExpertTensors<'g>> {
        match self {
            Self::Experts(experts) => Some(experts),
            Self::None | Self::Dense(_) => None,
        }
    }
}

/// The tensors of a mixture of experts: the router, the routed experts and the shared expert
/// beside them.
#[derive(Clone, Debug)]
pub struct ExpertTensors<'g> {
    /// The router, `n_embd` to the experts.
    pub router: Matrix<'g>,
    /// What the choice of each expert has added ([`ares_core::BiasOn`] says to what), where the
    /// router has a bias. It moves the picks and never their weights.
    pub router_bias: Option<Vec<f32>>,
    /// The gates of the routed experts, each their width to `ff`; `None` for experts of two
    /// matrices ([`Experts::activation`]).
    pub gate: Option<ExpertStack<'g>>,
    /// Their up projections, each their width to `ff`.
    pub up: ExpertStack<'g>,
    /// Their down projections, each `ff` to their width.
    pub down: ExpertStack<'g>,
    /// The projections around experts of a width of their own; `None` where they read the
    /// model's ([`Experts::width`]).
    pub latent: Option<LatentTensors<'g>>,
    /// The shared expert.
    pub shared: SharedTensors<'g>,
}

/// The way of a row into routed experts that are narrower than the model, and back:
/// `up (rms(sum over the picks) * norm)`, where the picks read `down x`.
#[derive(Clone, Debug)]
pub struct LatentTensors<'g> {
    /// The experts' input, `n_embd` to their width.
    pub down: Matrix<'g>,
    /// The weight of the norm of the experts' weighted sum.
    pub norm: Vec<f32>,
    /// The normed sum, the experts' width to `n_embd`.
    pub up: Matrix<'g>,
}

impl<'g> ExpertTensors<'g> {
    /// Routed experts of the layer.
    pub fn n_expert(&self) -> usize {
        self.up.n_expert()
    }

    /// The factors of the routed experts' matrices as the kernels read them
    /// ([`ExpertFactors`]), in the places of [`ExpertTensors::places`]: both halves of an up
    /// matrix have its factor. `None` where the file has none.
    pub fn factors(&self) -> ExpertFactors {
        let first = self.gate.as_ref().unwrap_or(&self.up);
        let stacks = [first, &self.up, &self.down];
        stacks.iter().any(|s| s.has_factors()).then(|| {
            let of = |e: usize| [first.factor(e), self.up.factor(e), self.down.factor(e), 1.0];
            (0..self.n_expert()).map(of).collect()
        })
    }

    /// The stored bytes of one routed expert.
    pub fn expert_bytes(&self) -> u64 {
        self.places().iter().map(|place| place.len as u64).sum()
    }

    /// Where the three matrices of a routed expert lie in the file, as the store keeps them and
    /// the kernels read them: the pair and down. The pair is gate and up, or without a gate the
    /// two halves of up's rows ([`ares_gpu::ExpertShape::pair_rows`]).
    pub fn places(&self) -> [ExpertPlace; 3] {
        let up = self.up.place();
        let [first, second] = match &self.gate {
            Some(gate) => [gate.place(), up],
            None => {
                let len = up.len / 2;
                [ExpertPlace { len, ..up }, ExpertPlace { base: up.base + len as u64, len, ..up }]
            }
        };
        [first, second, self.down.place()]
    }

    /// The bytes of the three matrices of routed expert `expert` ([`ExpertTensors::places`]).
    pub fn matrices(&self, expert: usize) -> [&'g [u8]; 3] {
        let up = self.up.expert(expert).bytes();
        let (first, second) = match &self.gate {
            Some(gate) => (gate.expert(expert).bytes(), up),
            None => up.split_at(up.len() / 2),
        };
        [first, second, self.down.expert(expert).bytes()]
    }

    /// The numbers of these experts, whose forms are those of the model's experts `model`: a
    /// draft block's own, which no key of the model's file has to say.
    pub fn numbers(&self, model: &Experts) -> Experts {
        Experts {
            count: self.n_expert(),
            width: self.up.expert(0).cols(),
            ff: self.up.expert(0).rows(),
            shared_ff: self.shared.ffn.up.rows(),
            ..*model
        }
    }

    /// Refuses tensors that are not those of `experts` in a model of `n_embd` values: a matrix
    /// that its activation does not name or misses, the number of all stacks and the router's
    /// sides, the shared expert's matrices and activation, and projections around experts of the
    /// model's own width, or none around narrower ones.
    fn check(&self, experts: &Experts, n_embd: usize) -> Result<(), String> {
        let gate = |what: &str, activation: Activation, has: bool| match activation.has_gate() {
            wants if wants == has => Ok(()),
            true => Err(format!("{what} has no gate matrix for {activation:?}")),
            false => Err(format!("{what} has a gate matrix, which {activation:?} does not read")),
        };
        gate("a routed expert", experts.activation, self.gate.is_some())?;
        let count = experts.count;
        if self.gate.as_ref().is_some_and(|gate| gate.n_expert() != count)
            || self.up.n_expert() != count
            || self.down.n_expert() != count
        {
            return Err(format!("the routed experts are not {count} in number"));
        }
        if self.router.cols() != n_embd || self.router.rows() != count {
            return Err(format!("the router is not {count} values of {n_embd}"));
        }
        let (up, down) = (self.up.expert(0), self.down.expert(0));
        let sizes = |m: &Matrix<'_>| (m.cols(), m.rows());
        let (width, ff) = (experts.width, experts.ff);
        let pair = self.gate.as_ref().map_or(sizes(&up), |gate| sizes(&gate.expert(0)));
        if sizes(&up) != (width, ff) || pair != (width, ff) || sizes(&down) != (ff, width) {
            return Err(format!("the routed experts are not {ff} values of {width}"));
        }
        if self.router_bias.as_ref().is_some_and(|bias| bias.len() != count) {
            return Err(format!("the router's bias has not {count} values"));
        }
        self.shared.ffn.check(
            experts.shared_activation,
            n_embd,
            experts.shared_ff,
            "the shared expert",
        )?;
        match &self.latent {
            None if width != n_embd => {
                Err(format!("experts of {width} values in a model of {n_embd} lack projections"))
            }
            Some(_) if width == n_embd => Err("projections around experts of any width".into()),
            Some(latent)
                if sizes(&latent.down) != (n_embd, width)
                    || sizes(&latent.up) != (width, n_embd)
                    || latent.norm.len() != width =>
            {
                Err(format!("the experts' projections are not between {n_embd} and {width}"))
            }
            _ => Ok(()),
        }
    }
}

/// The tensors of the shared expert, which every token takes.
#[derive(Clone, Debug)]
pub struct SharedTensors<'g> {
    /// The weights of its scalar gate, `n_embd` values; `None` for one that is added as it is.
    pub scale: Option<Vec<f32>>,
    /// The expert, of the inner width `shared_ff`.
    pub ffn: FfnTensors<'g>,
}

/// The tensors of the n-gram block of its layer: the gathered rows of the table to a gated value
/// that goes into every stream, through a convolution over the cells.
#[derive(Clone, Debug)]
pub struct LookupTensors<'g> {
    /// The gathered rows to a key per stream, `n_embd` to the streams.
    pub key: Matrix<'g>,
    /// The gathered rows to a value, `n_embd` to `n_embd`.
    pub value: Matrix<'g>,
    /// The weights of the key's norm, per stream.
    pub norm_key: Vec<f32>,
    /// The weights of the norm of the residual as the query, per stream.
    pub norm_query: Vec<f32>,
    /// The weights of the norm in front of the convolution, per stream.
    pub norm_conv: Vec<f32>,
    /// The convolution: its taps for each channel of the streams, channel by channel; the last
    /// tap multiplies the newest input.
    pub conv: Vec<f32>,
}

/// The tensors of a feed-forward part: a SwiGLU's, or those of a part without a gate.
#[derive(Clone, Debug)]
pub struct FfnTensors<'g> {
    /// The gate, `n_embd` to `n_ff`; `None` for an activation that reads none
    /// ([`Activation::has_gate`]).
    pub gate: Option<Matrix<'g>>,
    /// The up projection, `n_embd` to `n_ff`.
    pub up: Matrix<'g>,
    /// The down projection, `n_ff` to `n_embd`.
    pub down: Matrix<'g>,
}

impl<'g> FfnTensors<'g> {
    /// Refuses matrices that are not those of `activation` over `ff` values of `n_embd`: the
    /// gate where the activation reads one, up, and down, and an activation whose numbers are
    /// not valid.
    fn check(
        &self,
        activation: Activation,
        n_embd: usize,
        ff: usize,
        what: &str,
    ) -> Result<(), String> {
        if let Some(problem) = activation.problem() {
            return Err(format!("{what}: {problem}"));
        }
        let wants_gate = activation.has_gate();
        if wants_gate != self.gate.is_some() {
            return Err(if wants_gate {
                format!("{what} has no gate matrix for {activation:?}")
            } else {
                format!("{what} has a gate matrix, which {activation:?} does not read")
            });
        }
        let sizes = |m: &Matrix<'_>| (m.cols(), m.rows());
        if self.gate.as_ref().is_some_and(|gate| sizes(gate) != (n_embd, ff))
            || sizes(&self.up) != (n_embd, ff)
            || sizes(&self.down) != (ff, n_embd)
        {
            return Err(format!(
                "{what}: the matrices are not those of {activation:?} over {ff} values of \
                 {n_embd}"
            ));
        }
        Ok(())
    }

    /// The gate of a SwiGLU.
    ///
    /// # Panics
    ///
    /// Panics for a part without one: the dense pipeline, which asks, opens no model with one
    /// ([`super::Shape::check_dense`]).
    pub fn swiglu_gate(&self) -> &Matrix<'g> {
        self.gate.as_ref().expect("a SwiGLU has a gate")
    }

    /// Its matrices: the gate where it has one, up and down.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix<'g>> {
        self.gate.iter().chain([&self.up, &self.down])
    }
}

/// The MTP layer: an attention layer that reads the normed embedding of the next token and
/// the normed hidden state together, and predicts the token after next.
#[derive(Clone, Debug)]
pub struct MtpTensors<'g> {
    /// The weight of the norm in front of its attention.
    pub mixer_norm: Vec<f32>,
    /// The weight of the norm in front of its feed-forward part.
    pub ffn_norm: Vec<f32>,
    /// Its attention, with all heads.
    pub attention: AttentionTensors<'g>,
    /// Its feed-forward part.
    pub ffn: FfnTensors<'g>,
    /// The projection of the normed embedding and the normed hidden state together,
    /// `2 * n_embd` to `n_embd`: the embedding's columns first.
    pub projection: Matrix<'g>,
    /// The weight of the embedding's norm.
    pub embedding_norm: Vec<f32>,
    /// The weight of the hidden state's norm.
    pub hidden_norm: Vec<f32>,
    /// The weight of its final norm, when it has its own; the model's `output_norm` otherwise.
    pub head_norm: Option<Vec<f32>>,
    /// An embedding table of its own, when it has one; the model's otherwise.
    pub embedding: Option<Matrix<'g>>,
    /// An output head of its own, when it has one; the model's otherwise.
    pub head: Option<Matrix<'g>>,
}

/// The MTP block of a model in one of two forms.
#[derive(Clone, Debug)]
pub enum DraftBlock<'g> {
    /// A layer of its own kind, which the dense part's MTP layer computes (`part/mtp.rs`):
    /// the 27B's.
    Layer(Box<MtpTensors<'g>>),
    /// A layer of the model's own kind behind an input of its own, which the part opens as a part
    /// of one layer (`part/block.rs`): Qwen4's, of a residual of several streams, and Mistral 5
    /// Nano's, on a plain one ([`BlockResidual`]).
    Streams(Box<StreamsBlockTensors<'g>>),
}

impl<'g> DraftBlock<'g> {
    /// The block as a layer of its own kind, `None` for a block of the model's kind.
    pub fn layer(&self) -> Option<&MtpTensors<'g>> {
        match self {
            Self::Layer(m) => Some(m),
            Self::Streams(_) => None,
        }
    }
}

/// The residual of an MTP block ([`StreamsBlockTensors`]), which says what of the model its rows
/// start from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockResidual {
    /// The streams of the model (Qwen4's). A row starts from the model's residual behind its last
    /// layer, and a link from the block's own of the link before.
    Streams,
    /// One row of the model's width that every half reads whole and adds its output to (Mistral 5
    /// Nano's). A row starts from what the model's head reads, the last state behind the norm in
    /// front of it, and a link from the same of the block.
    Plain,
}

/// The MTP block of a model whose layers mix several streams: its input, one attention
/// layer of the model's kind with its stream mixers, and its own mixer in front of the model's
/// output head. A row starts from what [`BlockResidual`] says, of the model or of the block's link
/// before, and the embedding of the token it is paired with; `c` counts the streams of the block's
/// residual, of which a plain one has one:
///
/// ```text
/// e     = fc_embedding (rms(embedding) * norm_embedding)
/// hn[c] = rms(residual[c]) * norm_hidden[c]
/// R[c]  = fc_hidden hn[c] + e
/// ```
#[derive(Clone, Debug)]
pub struct StreamsBlockTensors<'g> {
    /// The residual of its rows.
    pub residual: BlockResidual,
    /// What the layer's rows start from.
    pub inbound: InboundTensors<'g>,
    /// The layer: attention with its indexer and a feed-forward part of the model's kind.
    pub layer: LayerTensors<'g>,
    /// The block's mixer in front of the model's head, without inject.
    pub output_mixer: StreamMixerTensors<'g>,
}

/// What a part of one layer reads its rows from in place of the embedding: the projected
/// streams of a residual and the projected embedding of a token
/// ([`StreamsBlockTensors`]).
#[derive(Clone, Debug)]
pub struct InboundTensors<'g> {
    /// The weight of the embedding's norm, `n_embd` values.
    pub norm_embedding: Vec<f32>,
    /// The weights of the norms of the residual's streams, stream `c` at
    /// `[c * n_embd, (c + 1) * n_embd)`.
    pub norm_hidden: Vec<f32>,
    /// The projection of the normed embedding, `n_embd` to `n_embd`.
    pub fc_embedding: Columns<'g>,
    /// The projection of each normed stream, `n_embd` to `n_embd`.
    pub fc_hidden: Columns<'g>,
}

/// Columns of every row of a stored matrix: a matrix of its own, or one of the two that a file
/// stores side by side as one.
#[derive(Clone, Debug)]
pub struct Columns<'g> {
    pub matrix: Matrix<'g>,
    pub columns: Range<usize>,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ares_core::GgmlType;
    use ares_gguf::Gguf;

    use super::*;
    use crate::qwen4exp::synthetic::Synthetic;
    use crate::synthetic::made_up;

    /// The made-up model whose name contains `name`, with `n_expert` experts where given.
    fn fixture(name: &str, n_expert: Option<usize>) -> (Shape, Tensors<'static>) {
        let mut case = made_up("qwen4exp")
            .into_iter()
            .find(|case| case.name.contains(name))
            .expect("a made-up qwen4exp model of that name");
        if let Some(n_expert) = n_expert {
            let mut synthetic = Synthetic::small_kernels(5);
            synthetic.shape.n_expert = n_expert;
            case.file = if name.contains("narrow") {
                (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (128, 128);
                synthetic.bytes_with_experts(GgmlType::Q8_0, GgmlType::Q8_0)
            } else if name.contains("root of softplus") {
                synthetic.bytes_with_experts(GgmlType::BF16, GgmlType::Q4_0)
            } else {
                synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0)
            };
        }
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ares-tensors-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::write(&path, &case.file).unwrap();
        let gguf: &'static Gguf = Box::leak(Box::new(Gguf::open(&path).unwrap()));
        let _ = std::fs::remove_file(&path);
        case.describe(gguf)
    }

    /// A dense part's width, up and down matrices and activation are refused by name where they
    /// disagree with its description.
    #[test]
    fn a_dense_part_is_checked_with_its_width_matrices_and_activation() {
        let (shape, tensors) = fixture("narrow", None);
        let layer = 0;
        let mut bad = shape.clone();
        if let FeedForward::Dense { ff, .. } = &mut bad.ff[layer] {
            *ff = 64;
        }
        let err = tensors.check_feed_forward(&bad).unwrap_err();
        assert!(err.contains("dense part"), "{err}");

        let mut bad_tensors = tensors.clone();
        if let FeedForwardTensors::Dense(ffn) = &mut bad_tensors.layers[layer].ffn {
            ffn.down = Matrix::new(GgmlType::F32, 128, 128, &[]);
        }
        let err = bad_tensors.check_feed_forward(&shape).unwrap_err();
        assert!(err.contains("dense part"), "{err}");

        let mut bad_tensors = tensors.clone();
        if let FeedForwardTensors::Dense(ffn) = &mut bad_tensors.layers[layer].ffn {
            ffn.up = Matrix::new(GgmlType::F32, 128, 128, &[]);
        }
        let err = bad_tensors.check_feed_forward(&shape).unwrap_err();
        assert!(err.contains("dense part"), "{err}");

        let mut bad = shape.clone();
        if let FeedForward::Dense { activation, .. } = &mut bad.ff[layer] {
            *activation = Activation::SquaredRelu { bound: 0.0 };
        }
        let err = tensors.check_feed_forward(&bad).unwrap_err();
        assert!(err.contains("dense part") && err.contains("bound of 0"), "{err}");
    }

    /// The shared expert's width, matrices and activation are refused by name where they
    /// disagree with the description.
    #[test]
    fn the_shared_expert_is_checked_with_its_width_matrices_and_activation() {
        let (shape, tensors) = fixture("root of softplus", None);
        let layer = 0;
        let mut bad = shape.clone();
        if let FeedForward::Experts(e) = &mut bad.ff[layer] {
            e.shared_ff = 32;
        }
        let err = tensors.check_feed_forward(&bad).unwrap_err();
        assert!(err.contains("shared expert"), "{err}");

        for matrix in 0..3 {
            let mut bad_tensors = tensors.clone();
            if let FeedForwardTensors::Experts(moe) = &mut bad_tensors.layers[layer].ffn {
                match matrix {
                    0 => moe.shared.ffn.gate = Some(Matrix::new(GgmlType::F32, 32, 256, &[])),
                    1 => moe.shared.ffn.up = Matrix::new(GgmlType::F32, 64, 128, &[]),
                    _ => moe.shared.ffn.down = Matrix::new(GgmlType::F32, 128, 64, &[]),
                }
            }
            let err = bad_tensors.check_feed_forward(&shape).unwrap_err();
            assert!(err.contains("shared expert"), "{matrix}: {err}");
        }

        let mut bad = shape.clone();
        if let FeedForward::Experts(e) = &mut bad.ff[layer] {
            e.shared_activation = Activation::SwiGlu { clamp: Some(0.0) };
        }
        let err = tensors.check_feed_forward(&bad).unwrap_err();
        assert!(err.contains("shared expert") && err.contains("clamp of 0"), "{err}");
    }

    /// The number of experts is compared with every routed stack and the router's sides, and the
    /// router's sides with the count and the model's width.
    #[test]
    fn the_routed_experts_and_router_are_checked_with_the_count() {
        let (shape, tensors) = fixture("streams, experts", None);
        let (_, wrong) = fixture("streams, experts", Some(95));
        let layer = 0;
        let wrong_moe = wrong.layers[layer].ffn.experts();
        let (wrong_gate, wrong_up, wrong_down) =
            (wrong_moe.gate.expect("gate"), wrong_moe.up, wrong_moe.down);

        let mut bad = shape.clone();
        if let FeedForward::Experts(e) = &mut bad.ff[layer] {
            e.count = 48;
        }
        let err = tensors.check_feed_forward(&bad).unwrap_err();
        assert!(err.contains("routed experts") && err.contains("48"), "{err}");

        for stack in 0..3 {
            let mut bad_tensors = tensors.clone();
            if let FeedForwardTensors::Experts(moe) = &mut bad_tensors.layers[layer].ffn {
                match stack {
                    0 => moe.gate = Some(wrong_gate),
                    1 => moe.up = wrong_up,
                    _ => moe.down = wrong_down,
                }
            }
            let err = bad_tensors.check_feed_forward(&shape).unwrap_err();
            assert!(err.contains("routed experts") && err.contains("96"), "{stack}: {err}");
        }

        for router in 0..2 {
            let mut bad_tensors = tensors.clone();
            if let FeedForwardTensors::Experts(moe) = &mut bad_tensors.layers[layer].ffn {
                moe.router = match router {
                    0 => Matrix::new(GgmlType::F32, 96, 255, &[]),
                    _ => Matrix::new(GgmlType::F32, 95, 256, &[]),
                };
            }
            let err = bad_tensors.check_feed_forward(&shape).unwrap_err();
            assert!(err.contains("router"), "{router}: {err}");
        }
    }
}
