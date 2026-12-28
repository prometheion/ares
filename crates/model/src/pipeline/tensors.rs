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

use ares_gpu::IndexNorm;
use ares_runtime::expert_store::cpu::ExpertFactors;

use super::shape::{CellScore, Experts, Indexer, QueryNorm, Shape};
use crate::files::{ExpertStack, Matrix};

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
    /// In front of the feed-forward part.
    pub ffn: StreamMixerTensors<'g>,
}

/// A stream mixer of `n_stream` streams of `n_embd` values and rank `mixer_rank`
/// ([`super::Shape`]).
#[derive(Clone, Debug)]
pub struct StreamMixerTensors<'g> {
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

/// The tensors of a recurrent block. Its channels are the queries and the keys of every key
/// head, then the values of every value head, in that order.
#[derive(Clone, Debug)]
pub struct RecurrentTensors<'g> {
    /// The queries, keys and values in one projection, `n_embd` to the channels.
    pub qkv: Matrix<'g>,
    /// The gate of the output norm, `n_embd` to the values.
    pub gate: Matrix<'g>,
    /// The convolution: its taps for each channel, channel by channel; the last tap multiplies
    /// the newest input.
    pub conv: Vec<f32>,
    /// The bias added to the decay's input, per value head.
    pub dt_bias: Vec<f32>,
    /// The decay's rate per value head, a negative number.
    pub a: Vec<f32>,
    /// The input of beta, `n_embd` to the value heads.
    pub beta: Matrix<'g>,
    /// The input of the decay, `n_embd` to the value heads.
    pub alpha: Matrix<'g>,
    /// The weight of the gated norm over a value head.
    pub norm: Vec<f32>,
    /// The output projection, the values to `n_embd`.
    pub out: Matrix<'g>,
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
        }
    }

    /// The mixture of experts.
    ///
    /// # Panics
    ///
    /// Panics for a dense layer: the mixture pipeline, which asks, opens no model with one
    /// ([`super::Shape::check_mixture`]).
    pub fn experts(&self) -> &ExpertTensors<'g> {
        match self {
            Self::Experts(experts) => experts,
            Self::Dense(_) => panic!("a dense layer has no experts"),
        }
    }
}

/// The tensors of a mixture of experts: the router, the routed experts, of which every one is a
/// SwiGLU, and the shared expert beside them.
#[derive(Clone, Debug)]
pub struct ExpertTensors<'g> {
    /// The router, `n_embd` to the experts.
    pub router: Matrix<'g>,
    /// The gates of the routed experts, each `n_embd` to `ff`.
    pub gate: ExpertStack<'g>,
    /// Their up projections, each `n_embd` to `ff`.
    pub up: ExpertStack<'g>,
    /// Their down projections, each `ff` to `n_embd`.
    pub down: ExpertStack<'g>,
    /// The shared expert.
    pub shared: SharedTensors<'g>,
}

impl ExpertTensors<'_> {
    /// The stored bytes of one routed expert.
    pub fn expert_bytes(&self) -> u64 {
        [&self.gate, &self.up, &self.down].iter().map(|stack| stack.expert_bytes() as u64).sum()
    }

    /// The factors of the routed experts' matrices as the kernels read them
    /// ([`ExpertFactors`]): `None` where the file has none.
    pub fn factors(&self) -> ExpertFactors {
        let stacks = [&self.gate, &self.up, &self.down];
        stacks.iter().any(|s| s.has_factors()).then(|| {
            let of = |e: usize| [self.gate.factor(e), self.up.factor(e), self.down.factor(e), 1.0];
            (0..self.gate.n_expert()).map(of).collect()
        })
    }

    /// The numbers of these experts, of which a token uses `used`: a draft block's own, which no
    /// key of the model's file has to say.
    pub fn numbers(&self, used: usize) -> Experts {
        Experts {
            count: self.gate.n_expert(),
            used,
            ff: self.gate.expert(0).rows(),
            shared_ff: self.shared.ffn.gate.rows(),
        }
    }
}

/// The tensors of the shared expert, which every token takes.
#[derive(Clone, Debug)]
pub struct SharedTensors<'g> {
    /// The weights of its scalar gate, `n_embd` values.
    pub scale: Vec<f32>,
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

/// The tensors of a feed-forward part (SwiGLU).
#[derive(Clone, Debug)]
pub struct FfnTensors<'g> {
    /// The gate, `n_embd` to `n_ff`.
    pub gate: Matrix<'g>,
    /// The up projection, `n_embd` to `n_ff`.
    pub up: Matrix<'g>,
    /// The down projection, `n_ff` to `n_embd`.
    pub down: Matrix<'g>,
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
    /// A layer of the model's own kind behind an input of its own, which the part opens as a
    /// part of one layer (`part/block.rs`): Qwen4's, of a residual of several streams.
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

/// The MTP block of a residual of several streams (Qwen4's): its input, one attention
/// layer of the model's kind with its stream mixers, and its own mixer in front of the model's
/// output head. A row starts from the trunk's residual after its last layer, or the block's own
/// of the link before, and the embedding of the token it is paired with:
///
/// ```text
/// e     = fc_embedding (rms(embedding) * norm_embedding)
/// hn[c] = rms(residual[c]) * norm_hidden[c]
/// R[c]  = fc_hidden hn[c] + e
/// ```
#[derive(Clone, Debug)]
pub struct StreamsBlockTensors<'g> {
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
