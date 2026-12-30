//! The shape of a model: the half of its description that is no tensor
//! ([`Tensors`](super::Tensors) is the other). An architecture fills it from its file's
//! metadata ([`crate::architectures`]), and a pipeline reads nothing else to place the model,
//! estimate its memory, size its pages, checkpoints and scratch, and build its parts. It says what
//! a tensor cannot say: sizes, the kind of every layer, constants. What follows from it is asked
//! of it ([`Shape::has_experts`], [`Shape::draft_trees`], [`Shape::splits_by_tensor`]) and not
//! declared beside it.

use std::ops::Range;
use std::sync::Arc;

use ares_core::{Activation, GgmlType, RouterForm};
use ares_gpu::{
    CacheFormat, ENTRY_CELLS, ExpertForm, ExpertShape, GatedNorm, IndexNorm, IndexerShape,
    RecurrentShape,
};

use crate::blocks::arena::value_ranges;
use crate::blocks::rings::{self, RingShape};
use crate::pipeline::tensors::BlockResidual;

/// Rotary position embedding of the attention layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    /// The number of leading values of a head that are rotated (qwen35:
    /// `rope.dimension_count`). The rest of the head is not touched.
    pub dim: usize,
    /// Whether the rotated pairs are adjacent (`(2p, 2p + 1)`, llama.cpp's normal
    /// RoPE) rather than `(p, p + dim / 2)` (the NeoX layout of Qwen).
    pub normal: bool,
    /// How many of the `dim / 2` rotated pairs belong to each kind of position
    /// (qwen35: `rope.dimension_sections`: time, height, width, extra). Text
    /// uses the token position for the first three kinds and zero for the
    /// extra one. Ignored when `normal` is set.
    pub sections: [usize; 4],
    /// The base of the geometric series of rotation frequencies (qwen35:
    /// `rope.freq_base`).
    pub freq_base: f32,
    /// How the angles are scaled past the trained context, `None` for not at
    /// all (`rope.scaling.*`, [`crate::yarn`]).
    pub yarn: Option<crate::yarn::Yarn>,
}

/// The attention layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    /// Query heads (qwen35: `attention.head_count`).
    pub n_head: usize,
    /// Key and value heads (qwen35: `attention.head_count_kv`); each serves
    /// `n_head / n_head_kv` consecutive query heads.
    pub n_head_kv: usize,
    /// The width of a query, key and value head (qwen35:
    /// `attention.key_length`, which must equal `attention.value_length`).
    pub head_dim: usize,
    /// Rotary embedding.
    pub rope: Rope,
}

/// The recurrent layers: a gated delta rule with a short convolution in front.
#[derive(Clone, Debug, PartialEq)]
pub struct Recurrent {
    /// The width of the convolution window (qwen35: `ssm.conv_kernel`).
    pub conv_kernel: usize,
    /// The number of query and key heads (qwen35: `ssm.group_count`).
    pub n_k_heads: usize,
    /// The number of value heads, which is also the number of state matrices
    /// (qwen35: `ssm.time_step_rank`). A multiple of `n_k_heads`.
    pub n_v_heads: usize,
    /// The width of a query and key head (qwen35: `ssm.state_size`).
    pub head_k_dim: usize,
    /// The width of a value head (qwen35: `ssm.inner_size /
    /// ssm.time_step_rank`, which must equal `ssm.state_size`).
    pub head_v_dim: usize,
    /// How often a row updates the matrices, each time with keys, values and betas of its own: 1
    /// for the gated delta rule, 3 for the delta product of Mistral 5 Nano.
    pub updates: usize,
    /// The epsilon in the norm of queries and keys (qwen35: the RMS norms').
    pub key_eps: f32,
    /// How the output is normed and gated with `z`: behind the norm by SiLU (qwen35), or by the
    /// sigmoid (qwen4exp, as llama.cpp computes it; its GGUF has no key for it), or by SiLU in
    /// front of the norm (Mistral 5 Nano).
    pub norm: GatedNorm,
}

impl Recurrent {
    /// The width of the query part of the projection, and of the keys of one update:
    /// `n_k_heads * head_k_dim`.
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }

    /// The width of the values of one update, and of the output (qwen35: `ssm.inner_size`):
    /// `n_v_heads * head_v_dim`.
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }

    /// The channels of the convolution: the queries, then the keys of every update, then the
    /// values of every update.
    pub fn conv_dim(&self) -> usize {
        self.key_dim() + self.kv_dim()
    }

    /// The keys and values of a row, of all its updates.
    pub fn kv_dim(&self) -> usize {
        self.updates * (self.key_dim() + self.value_dim())
    }

    /// The betas of a row: one an update and value head.
    pub fn beta_dim(&self) -> usize {
        self.updates * self.n_v_heads
    }

    /// The rows of the queries', of the keys' and of the values' projection that the key heads
    /// `heads` and their value heads need, each from the first row of its own part on, in the order
    /// of a narrower block of the same kind.
    pub fn projected(&self, heads: &Range<usize>) -> [Vec<Range<usize>>; 3] {
        let queries = heads.start * self.head_k_dim..heads.end * self.head_k_dim;
        let each = |part: &[Range<usize>], width: usize| -> Vec<Range<usize>> {
            let of = |u: usize| part.iter().map(move |r| u * width + r.start..u * width + r.end);
            (0..self.updates).flat_map(of).collect()
        };
        let values = value_ranges(self.n_k_heads, self.n_v_heads, heads, self.head_v_dim);
        let keys = each(std::slice::from_ref(&queries), self.key_dim());
        [vec![queries], keys, each(&values, self.value_dim())]
    }

    /// The channels of the convolution that those heads need ([`Recurrent::projected`]).
    pub fn channels(&self, heads: &Range<usize>) -> Vec<Range<usize>> {
        let (keys, values) = (self.key_dim(), (1 + self.updates) * self.key_dim());
        let parts = self.projected(heads).into_iter().zip([0, keys, values]);
        parts
            .flat_map(|(part, at)| part.into_iter().map(move |r| at + r.start..at + r.end))
            .collect()
    }

    /// The betas of the value heads of those heads.
    pub fn betas(&self, heads: &Range<usize>) -> Vec<Range<usize>> {
        let each = value_ranges(self.n_k_heads, self.n_v_heads, heads, 1);
        (0..self.updates * each.len())
            .map(|i| (i / each.len() * self.n_v_heads, &each[i % each.len()]))
            .map(|(at, r)| at + r.start..at + r.end)
            .collect()
    }

    /// The block as the kernels take it, with `n_k_heads` of its key heads and their value heads:
    /// a narrower one of the same kind.
    pub fn kernel_shape(&self, n_k_heads: usize) -> RecurrentShape {
        RecurrentShape {
            n_k_heads: n_k_heads as u32,
            n_v_heads: (n_k_heads * (self.n_v_heads / self.n_k_heads)) as u32,
            head_dim: self.head_k_dim as u32,
            head_v_dim: self.head_v_dim as u32,
            updates: self.updates as u32,
            conv_kernel: self.conv_kernel as u32,
        }
    }

    /// Whether the kernels of both kinds take these shapes: the gated delta rule has one update
    /// with keys and values of one width, and the delta product three updates with 128-wide keys
    /// and 64-wide values.
    fn kernels_take(&self) -> bool {
        match (self.updates, self.head_k_dim, self.head_v_dim) {
            (1, keys, values) => keys == values,
            (3, 128, 64) => true,
            _ => false,
        }
    }
}

/// How an indexer's query heads score a block, each with the product `u . key` cut to 0 where it
/// is negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellScore {
    /// Their sum (qwen4exp).
    Sum,
    /// Their sum, each head's with a weight that a matrix makes of the half's input and that may
    /// be negative (Mistral 5 Nano, `indexer.proj`). The model divides a row's scores by one
    /// number, which changes no order and is left out.
    Weighted,
}

/// What an indexer norms of its queries ([`Indexer::norm`] says how).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryNorm {
    /// Every query head behind the product that makes it (qwen4exp).
    Heads,
    /// The half's input, in front of that product; the heads are what it gives (Mistral 5 Nano).
    Input,
    /// Nothing (DeepSeek-V4.1).
    None,
}

/// How the halves of a layer and the head read the streams of the residual, and how a half's
/// output goes back into them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMix {
    /// By weights that the text makes, through a product of low rank (qwen4exp).
    LowRank {
        /// The rank of the read (qwen4exp: `hyper_connection.low_rank`); 0 with one stream.
        rank: usize,
    },
    /// By constants of each half, a number a stream (Mistral 5 Nano): a read is a weighted sum
    /// behind one norm, a write scales every stream and adds to it.
    Fixed,
}

impl StreamMix {
    /// One stream: nothing is mixed.
    pub const NONE: Self = Self::LowRank { rank: 0 };

    /// The rank of the low-rank read; 0 without one.
    pub fn rank(&self) -> usize {
        match self {
            Self::LowRank { rank } => *rank,
            Self::Fixed => 0,
        }
    }
}

/// The indexer of a sparse attention layer: it keeps a key for every block of `block` cells, the
/// mean of the cells' own keys, and a row past [`Indexer::dense_limit`] cells reads only the
/// cells its block scores pick. Qwen Sparse Attention, as `qwen4exp` has it, scores blocks of
/// four cells; an indexer with blocks of one scores every cell alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexer {
    /// Indexer query heads (qwen4exp: `attention.indexer.head_count`); the key has one head.
    pub n_head: usize,
    /// The width of an indexer query head and of a key (qwen4exp:
    /// `attention.indexer.key_length`).
    pub key_dim: usize,
    /// Cells per block (qwen4exp: `attention.compress_ratios`).
    pub block: usize,
    /// The selection budget in cells (qwen4exp: `attention.indexer.top_k`), a multiple of
    /// `block`.
    pub top_k: usize,
    /// How the heads score a block.
    pub score: CellScore,
    /// The norm of its keys and of its queries.
    pub norm: IndexNorm,
    /// What of its queries is normed.
    pub query_norm: QueryNorm,
}

impl Indexer {
    /// Its sizes as the kernels take them, with the first `rope_dim` values of a head rotated
    /// ([`Shape::indexer_rope`]).
    pub fn kernel_shape(&self, rope_dim: usize) -> IndexerShape {
        IndexerShape {
            n_head: self.n_head as u32,
            key_dim: self.key_dim as u32,
            block: self.block as u32,
            top_k: self.top_k as u32,
            rope_dim: rope_dim as u32,
        }
    }

    /// The most cells a row reads without selection: `top_k + block - 1`.
    pub fn dense_limit(&self) -> usize {
        self.top_k + self.block - 1
    }

    /// The bytes of the pooled keys of one page of [`ares_cuda::ENTRY_CELLS`] cells, which
    /// lie in VRAM for every page of a sequence: a key of `key_dim` f32 per block.
    pub fn page_bytes(&self) -> u64 {
        u64::from(ares_cuda::ENTRY_CELLS) / self.block as u64 * self.key_dim as u64 * 4
    }

    /// The bytes a sequence carries in its slot for one layer: the raw keys of the cells of
    /// its unfinished block (`block - 1` at most) and the rotation of the block's first cell
    /// (`rope_dim` values), f32. Nothing with blocks of one cell, which are never unfinished.
    pub fn carry_bytes(&self, rope_dim: usize) -> u64 {
        if self.block == 1 {
            return 0;
        }
        ((self.block as u64 - 1) * self.key_dim as u64 + rope_dim as u64) * 4
    }

    /// The bytes a row of a step takes for the indexer of one layer: its queries, its raw key
    /// and its normed and rotated queries (f32), the weights of its heads where they have some,
    /// and the counts of its selection.
    pub fn row_bytes(&self) -> u64 {
        let weights = if self.score == CellScore::Weighted { self.n_head } else { 0 };
        (2 * self.n_head * self.key_dim + self.key_dim + weights) as u64 * 4 + 16
    }
}

/// What a layer of a model mixes its tokens with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerKind {
    /// Attention over the K/V group ([`Shape::attention`]); with an `indexer`, a row past its
    /// dense limit reads only the cells the indexer picks.
    Attention {
        /// The indexer of sparse attention, where the layer has one.
        indexer: Option<Indexer>,
    },
    /// The recurrent block ([`Shape::recurrent`]).
    Recurrent,
}

/// The routed experts of a layer, and the shared expert beside them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts of the layer (qwen4exp: `expert_count`).
    pub count: usize,
    /// Experts a token uses (qwen4exp: `expert_used_count`).
    pub used: usize,
    /// Whether the router and the routed experts read the streams of the residual as they are in
    /// front of the layer's mixer, by a read of their own
    /// ([`LayerStreams::routed`](super::LayerStreams)); otherwise the input of the half.
    pub early: bool,
    /// What a routed expert reads and writes: the model's width, or a narrower one between two
    /// projections ([`LatentTensors`](super::LatentTensors)).
    pub width: usize,
    /// The inner width of a routed expert (qwen4exp: `expert_feed_forward_length`).
    pub ff: usize,
    /// The inner width of the shared expert (qwen4exp: `expert_shared_feed_forward_length`).
    pub shared_ff: usize,
    /// How a row picks its experts and what it weighs them with.
    pub router: RouterForm,
    /// What a routed expert makes of its products; [`Activation::has_gate`] says whether it has a
    /// gate matrix.
    pub activation: Activation,
    /// The same of the shared expert.
    pub shared_activation: Activation,
}

impl Experts {
    /// The shape of the routed experts as the kernels and the store take it, in the types `pair`
    /// and `down` of its matrices ([`ExpertShape::pair_rows`]), behind a router that reads
    /// `n_embd` values.
    pub fn shape(&self, n_embd: usize, pair: GgmlType, down: GgmlType) -> ExpertShape {
        ExpertShape {
            n_embd: self.width as u32,
            n_ff: self.ff as u32,
            n_experts: self.count as u32,
            top_k: self.used as u32,
            gate_ty: pair,
            down_ty: down,
            form: ExpertForm {
                router: self.router,
                activation: self.activation,
                router_width: (n_embd != self.width).then_some(n_embd as u32),
            },
        }
    }
}

/// The feed-forward part of a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeedForward {
    /// None: the layer is its mixer alone.
    None,
    /// A mixture of experts.
    Experts(Experts),
    /// A dense part, `down act(gate x, up x)`.
    Dense {
        /// The inner width.
        ff: usize,
        /// What it makes of its products.
        activation: Activation,
    },
}

impl FeedForward {
    /// A dense SwiGLU of the inner width `ff`, `down (silu(gate x) * (up x))`.
    pub fn swiglu(ff: usize) -> Self {
        Self::Dense { ff, activation: Activation::PLAIN }
    }

    /// The mixture of experts, where it is one.
    pub fn experts(&self) -> Option<&Experts> {
        match self {
            Self::Experts(experts) => Some(experts),
            Self::None | Self::Dense { .. } => None,
        }
    }
}

/// One layer that applies the table, and its hash.
#[derive(Clone, Debug, PartialEq)]
pub struct LookupLayer {
    /// The model layer that applies the table.
    pub layer: usize,
    /// The hash multiplier of each window slot, slot 0 being the token itself:
    /// `ngram_size` values.
    pub multipliers: Vec<u64>,
    /// The number of rows each head addresses: `n_heads` values.
    pub head_vocab: Vec<u64>,
    /// The first table row of each head: `n_heads` values.
    pub head_offset: Vec<u64>,
}

/// What the hash reads of a token.
#[derive(Clone, Debug, PartialEq)]
pub enum HashedTokens {
    /// The token's own id. A token before the cell that is missing or is `cut` stands, with all
    /// older ones, for `cut`; the cell's own token never cuts (Qwen4).
    Plain { cut: u32 },
    /// The compressed id of the map. A token that is missing or outside the map stands, with all
    /// older ones, for `pad`; the cell's own token cuts too (DeepSeek-V4.1). The caller passes
    /// [`Lookup::NO_TOKEN`] for an image cell, which no map holds and so cuts the same way.
    Mapped { map: Arc<[u32]>, pad: u32 },
}

/// The hashed n-gram table of a model and the blocks of the layers that read it: a token's rows
/// are looked up by the hash of the token and those before it (qwen4exp: `ple.*`).
#[derive(Clone, Debug, PartialEq)]
pub struct Lookup {
    /// Tokens hashed together at most (`ple.ngram_size`), which is also the
    /// dilation of the convolution.
    pub ngram_size: usize,
    /// Table rows per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Taps of the convolution (`ple.conv_kernel`); 1 means no convolution and no history.
    pub conv_kernel: usize,
    /// The token an image cell hashes as (`ple.image_token_id`; the cut token
    /// when the file has no such key; [`Lookup::NO_TOKEN`] for a mapped table).
    pub image_token: u32,
    /// Values per table row (`embedding_length_per_layer_input`).
    pub row_dim: usize,
    /// The layers that apply the table, in strictly increasing model-layer order.
    pub layers: Vec<LookupLayer>,
    /// What the hash reads of a token.
    pub tokens: HashedTokens,
    /// The rows of the table ([`Lookup::TABLE`]).
    pub table_rows: u64,
    /// The type the file stores the table's rows in.
    pub table_type: GgmlType,
    /// What the decoded values of the table are multiplied by ([`Lookup::SCALE`]).
    pub table_factor: f32,
}

impl Lookup {
    /// The tensor of the table: the one tensor a table file of its own may carry
    /// (`--ngram-table`). It is read by rows while the model runs, and is none of the
    /// [`Tensors`](super::Tensors).
    pub const TABLE: &str = "per_layer_token_embd.weight";

    /// What the rows of the table are multiplied by, where a file has it (FP8 tables of llama.cpp's
    /// converter), and so what a file of the table alone may hold beside it.
    pub const SCALE: &str = "per_layer_token_embd.scale";

    /// The token id no map holds, for a mapped table's image cells: an image cell hashes as this
    /// and cuts its hash window through the ordinary path.
    pub const NO_TOKEN: u32 = u32::MAX;

    /// Table rows gathered per token for one layer: `(ngram_size - 1) * heads_per_ngram`,
    /// or `None` when that count overflows.
    pub fn checked_n_heads(&self) -> Option<usize> {
        self.ngram_size.checked_sub(1)?.checked_mul(self.heads_per_ngram)
    }

    /// Table rows gathered per token for one layer: `(ngram_size - 1) * heads_per_ngram`.
    ///
    /// # Panics
    ///
    /// Panics when the head count overflows; an architecture checks what it reads from a file.
    pub fn n_heads(&self) -> usize {
        self.checked_n_heads().expect("n-gram head count fits")
    }

    /// Table rows gathered per token over all layers: `layers.len() * n_heads()`.
    pub fn rows_per_token(&self) -> usize {
        self.layers.len() * self.n_heads()
    }

    /// The cells of history the convolution reads besides the cell itself:
    /// `(conv_kernel - 1) * ngram_size`; 0 with no convolution.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }

    /// The table rows of the token at a cell for the layer at `at` of [`Lookup::layers`]: `token`
    /// is the cell's own token and `before` the tokens of the cells before it in the sequence,
    /// oldest first (only the last `ngram_size - 1` are read; fewer means the sequence starts
    /// there). Head `h` of n-gram order `o` (`o = 2 ..= ngram_size`) is at index
    /// `(o - 2) * heads_per_ngram + h`.
    ///
    /// With [`HashedTokens::Plain`] the window slot of the token itself never cuts; a
    /// predecessor that is missing or is the cut token replaces itself and everything older by
    /// the cut token. With [`HashedTokens::Mapped`] every token is the map's compressed id; a
    /// token that is missing or outside the map replaces itself and everything older by `pad`,
    /// and the cell's own token cuts too. An image cell is passed as [`Lookup::NO_TOKEN`], which
    /// is outside every map. Products and the exclusive or are unsigned 64-bit, wrapping.
    pub fn rows_of(&self, at: usize, token: u32, before: &[u32]) -> Vec<u64> {
        let heads = self
            .n_heads()
            .min(self.layers[at].head_vocab.len())
            .min(self.layers[at].head_offset.len());
        let mut rows = Vec::with_capacity(heads);
        self.rows_of_into(at, token, before, &mut rows);
        rows
    }

    /// Appends [`Lookup::rows_of`] of the layer at `at` to `out`.
    pub(crate) fn rows_of_into(&self, at: usize, token: u32, before: &[u32], out: &mut Vec<u64>) {
        let layer = &self.layers[at];
        let heads = self.n_heads().min(layer.head_vocab.len()).min(layer.head_offset.len());
        self.hash_into(layer, heads, token, before, out);
    }

    /// Appends the rows of `layer` for `token` and `before` to `rows`.
    fn hash_into(
        &self,
        layer: &LookupLayer,
        heads: usize,
        token: u32,
        before: &[u32],
        rows: &mut Vec<u64>,
    ) {
        let mut mixed;
        let mut cut_seen;
        match &self.tokens {
            HashedTokens::Plain { cut } => {
                mixed = u64::from(token).wrapping_mul(layer.multipliers[0]);
                cut_seen = false;
                for slot in 1..self.ngram_size {
                    let found = before.len().checked_sub(slot).map(|i| before[i]);
                    cut_seen = cut_seen || found.is_none_or(|t| t == *cut);
                    let ctx = if cut_seen { *cut } else { found.unwrap_or(*cut) };
                    mixed ^= u64::from(ctx).wrapping_mul(layer.multipliers[slot]);
                    self.push_slot(layer, heads, slot, mixed, rows);
                }
            }
            HashedTokens::Mapped { map, pad } => {
                let current = map.get(token as usize).copied();
                mixed = u64::from(current.unwrap_or(*pad)).wrapping_mul(layer.multipliers[0]);
                cut_seen = current.is_none();
                for slot in 1..self.ngram_size {
                    let found = (!cut_seen)
                        .then(|| before.len().checked_sub(slot).map(|i| before[i]))
                        .flatten()
                        .and_then(|t| map.get(t as usize).copied());
                    let ctx = match found {
                        Some(id) => u64::from(id),
                        None => {
                            cut_seen = true;
                            u64::from(*pad)
                        }
                    };
                    mixed ^= ctx.wrapping_mul(layer.multipliers[slot]);
                    self.push_slot(layer, heads, slot, mixed, rows);
                }
            }
        }
    }

    /// Pushes the rows of one n-gram order slot of `layer`.
    fn push_slot(
        &self,
        layer: &LookupLayer,
        heads: usize,
        slot: usize,
        mixed: u64,
        rows: &mut Vec<u64>,
    ) {
        let first = (slot - 1) * self.heads_per_ngram;
        let past = (slot * self.heads_per_ngram).min(heads);
        for h in first.min(past)..past {
            rows.push(mixed % layer.head_vocab[h] + layer.head_offset[h]);
        }
    }
}

/// What the dense pipeline does not run of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the dense pipeline runs models without {what}")]
pub struct NotDense {
    pub what: &'static str,
}

/// What the mixture pipeline does not run of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the mixture pipeline does not run {what}")]
pub struct NotMixture {
    pub what: &'static str,
}

/// Everything of a model its pipeline needs that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// The kind of every layer of the model, in order, without the
    /// next-token-prediction layers.
    pub layers: Vec<LayerKind>,
    /// The width of the hidden state: of one stream of the residual.
    pub n_embd: usize,
    /// The streams of the residual: 1 for a model with one residual (qwen35); several for a
    /// model whose architecture mixes them in front of each half of a layer and of the head
    /// (qwen4exp: `hyper_connection.count`).
    pub n_stream: usize,
    /// How they are read and written ([`StreamMix::NONE`] with one).
    pub stream_mix: StreamMix,
    /// The feed-forward part of each layer, in order (one entry per layer of
    /// [`Shape::layers`]).
    pub ff: Vec<FeedForward>,
    /// The hashed n-gram table and its block, where the model has one.
    pub lookup: Option<Lookup>,
    /// The number of tokens: the rows of the embedding table.
    pub n_vocab: usize,
    /// The longest context the model was trained for.
    pub n_ctx: usize,
    /// The context a load wishes for when `--context` names none: the load
    /// takes the smaller of it, the model's own context and what memory holds.
    /// `None`: the model's own context (today's behaviour).
    pub default_context: Option<u32>,
    /// The epsilon of every RMS norm and of the normalisation of queries and
    /// keys in the recurrent layers.
    pub rms_eps: f32,
    /// The number of next-token-prediction layers stored after the model's
    /// layers (0 or 1); each is an attention layer.
    pub n_nextn: usize,
    /// The attention layers.
    pub attention: Attention,
    /// The recurrent layers.
    pub recurrent: Recurrent,
    /// Per layer: the width of its sliding window in cells, where it attends only
    /// to the newest `window` cells up to its own position (`None`: every cell).
    /// Empty for a model whose layers all attend to every cell.
    pub windows: Vec<Option<usize>>,
    /// Per layer: whether its attention rotates queries and keys (`true` for every
    /// layer while the list is empty).
    pub rotary: Vec<bool>,
    /// The epsilon of the post-attention and post-FFN RMS norms of a layer that
    /// applies one before adding its half to the residual; 0 when a model has none.
    pub post_norm_eps: f32,
    /// Whether the embeddings pass through a weightless RMS norm before the first layer.
    pub embedding_norm: bool,
    /// The scale applied to every logit after the head, where the model has one.
    pub logit_scale: Option<f32>,
    /// The tanh soft cap of the logits after the scale, where the model has one.
    pub logit_softcap: Option<f32>,
}

impl Shape {
    /// Whether a layer has experts: the model is the mixture pipeline's then, and the dense
    /// pipeline's otherwise.
    pub fn has_experts(&self) -> bool {
        self.ff.iter().any(|ff| matches!(ff, FeedForward::Experts(_)))
    }

    /// The experts of the model's layers, which are the same in all of them
    /// ([`Shape::check_mixture`]).
    ///
    /// # Panics
    ///
    /// Panics for a dense model: the mixture pipeline, which asks, opens none.
    pub fn experts(&self) -> Experts {
        *self.ff.iter().find_map(FeedForward::experts).expect("a dense model has no experts")
    }

    /// The layers with experts among `layers`, in the order of the model. What is kept per layer
    /// of the expert store (its tiers, route records, usage profiles) is numbered by these.
    pub fn moe_layers(&self, layers: Range<usize>) -> impl Iterator<Item = usize> + '_ {
        layers.filter(|layer| self.ff[*layer].experts().is_some())
    }

    /// The numbers the layers with experts among `layers` have among all of them.
    pub fn moe_range(&self, layers: Range<usize>) -> Range<usize> {
        let first = self.moe_layers(0..layers.start).count();
        first..first + self.moe_layers(layers).count()
    }

    /// The number of layers with experts.
    pub fn n_moe(&self) -> usize {
        self.moe_layers(0..self.n_layer()).count()
    }

    /// Refuses, by its name, what the dense pipeline does not run.
    pub fn check_dense(&self) -> Result<(), NotDense> {
        let swiglu = |ff: &FeedForward| {
            matches!(ff, FeedForward::Dense { activation: Activation::PLAIN, .. })
        };
        let what = if self.has_experts() {
            "experts"
        } else if self.lookup.is_some() {
            "the n-gram block (ple.*)"
        } else if self.stream_mix == StreamMix::Fixed {
            "streams mixed by constants"
        } else if self.n_attention_layers() < self.n_layer() && self.recurrent.updates != 1 {
            "a delta product, whose rows update the state more than once"
        } else if !self.ff.iter().all(swiglu) {
            "a layer without a feed-forward part, or with one that is no plain SwiGLU"
        } else if let Some(what) = self.refused_indexer() {
            what
        } else {
            return Ok(());
        };
        Err(NotDense { what })
    }

    /// Refuses, by its name, what the mixture pipeline does not run: the list of what it still
    /// takes for granted. A line goes with the step that builds its part.
    pub fn check_mixture(&self) -> Result<(), NotMixture> {
        let attention = || (0..self.n_layer()).filter(|&layer| self.is_attention(layer));
        let indexer = self.attention_indexer();
        let what = if !self.has_experts() {
            "a model without experts"
        } else if self.ff.iter().filter_map(FeedForward::experts).any(|e| *e != self.experts()) {
            "a layer with other experts than the layers before"
        } else if self.n_stream < 2 {
            "a residual of one stream"
        } else if self.experts().early
            && (self.stream_mix != StreamMix::Fixed || self.experts().width == self.n_embd)
        {
            "a router in front of the layer's mixer but beside narrow experts and streams mixed by \
             constants"
        } else if attention().next().is_none() {
            "a model without attention layers"
        } else if indexer.is_none() || attention().any(|layer| self.indexer(layer) != indexer) {
            "an attention layer without an indexer, or with another than the layers before"
        } else if let Some(what) = self.refused_indexer() {
            what
        } else if attention().any(|layer| self.window(layer).is_some()) {
            "a sliding window"
        } else if self.n_attention_layers() < self.n_layer() && !self.recurrent.kernels_take() {
            "a recurrent block whose keys, values and updates no kernel has"
        } else if self.post_norm_eps != 0.0 {
            "a norm behind the halves of a layer"
        } else if self.embedding_norm {
            "a norm of the embeddings"
        } else if self.logit_scale.is_some() || self.logit_softcap.is_some() {
            "a scale or a cap of the logits"
        } else if let Some(lookup) = &self.lookup
            && lookup.layers.len() > 1
        {
            "more than one n-gram layer"
        } else if let Some(lookup) = &self.lookup
            && matches!(lookup.tokens, HashedTokens::Mapped { .. })
        {
            "a token map in the n-gram hash"
        } else if let Some(lookup) = &self.lookup
            && lookup.conv_kernel < 2
        {
            "a table without a convolution"
        } else {
            return Ok(());
        };
        Err(NotMixture { what })
    }

    /// The MTP block of a model of several streams ([`DraftBlock::Streams`](super::DraftBlock))
    /// as a model of one layer, whose feed-forward part is `ff`: what a part that runs the block
    /// alone is built from. A plain `residual` is one stream that constants mix
    /// ([`FixedMixer::plain`](super::FixedMixer::plain)).
    pub fn draft_block(&self, ff: FeedForward, residual: BlockResidual) -> Shape {
        let (n_stream, stream_mix) = match residual {
            BlockResidual::Streams => (self.n_stream, self.stream_mix),
            BlockResidual::Plain => (1, StreamMix::Fixed),
        };
        // It rotates its queries and keys where the attention layers do.
        let rotates = (0..self.n_layer()).all(|l| !self.is_attention(l) || self.rotates(l));
        Shape {
            layers: vec![LayerKind::Attention { indexer: self.attention_indexer() }],
            ff: vec![ff],
            n_stream,
            stream_mix,
            lookup: None,
            n_nextn: 0,
            windows: Vec::new(),
            rotary: if rotates { Vec::new() } else { vec![false] },
            ..self.clone()
        }
    }

    /// The number of layers of the model, without the next-token-prediction
    /// layers.
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Whether layer `layer` is an attention layer (otherwise it is recurrent).
    pub fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers[layer], LayerKind::Attention { .. })
    }

    /// The number of attention layers of the model.
    pub fn n_attention_layers(&self) -> usize {
        (0..self.n_layer()).filter(|&layer| self.is_attention(layer)).count()
    }

    /// The indexer of layer `layer`, when it is an attention layer that has one.
    pub fn indexer(&self, layer: usize) -> Option<Indexer> {
        match self.layers[layer] {
            LayerKind::Attention { indexer } => indexer,
            LayerKind::Recurrent => None,
        }
    }

    /// The indexer of the model's attention layers, which the MTP layer (an attention layer of
    /// their kind) has too; `None` when they have none.
    pub fn attention_indexer(&self) -> Option<Indexer> {
        (0..self.n_layer()).find_map(|layer| self.indexer(layer))
    }

    /// The rotated values of an indexer's keys, and of its queries where their heads are normed:
    /// those of the attention's own heads, and none where the attention rotates nothing.
    pub fn indexer_rope(&self) -> usize {
        let rotates = (0..self.n_layer()).any(|l| self.indexer(l).is_some() && self.rotates(l));
        if rotates { self.attention.rope.dim } else { 0 }
    }

    /// The width of what an indexer's queries are made of where that is normed in front of their
    /// product ([`QueryNorm::Input`]); 0 where it is not.
    pub fn indexer_input(&self) -> usize {
        match self.attention_indexer() {
            Some(Indexer { query_norm: QueryNorm::Input, .. }) => self.n_embd,
            _ => 0,
        }
    }

    /// The name of a form of the indexer that neither pipeline runs, if the model has one.
    fn refused_indexer(&self) -> Option<&'static str> {
        let indexer = self.attention_indexer()?;
        match indexer.query_norm {
            QueryNorm::Heads => None,
            QueryNorm::None => Some("an indexer whose queries have no norm"),
            // The window rotates the queries it norms; these are finished before it.
            QueryNorm::Input if self.indexer_rope() != 0 => {
                Some("an indexer that rotates queries normed in front of their product")
            }
            QueryNorm::Input => None,
        }
    }

    /// Whether draft trees are verified in the shared blocks, or chains alone. With a sliding
    /// window chains alone: the rows of a tree read their window over the cells of other rows,
    /// and a ring of a sliding layer has no commit for the cells of an accepted path.
    pub fn draft_trees(&self) -> bool {
        (0..self.n_layer()).all(|layer| self.window(layer).is_none())
    }

    /// Whether a load that has to split the model and is not told how takes a tensor split
    /// (otherwise a split by layers). A residual of one stream does. With several, whose stream
    /// mixers and indexers every device computes whole, the tensor split decodes 18 % faster than
    /// the split by layers and reads prompts 1.4 to 1.5 times slower (measured on T3 on an RTX
    /// 4070 with an RTX 3060, docs/dev/experiments/pipelines.md, 2026-12-16): only when asked.
    pub fn splits_by_tensor(&self) -> bool {
        self.n_stream == 1
    }

    /// The longest sequence (in cells) in which a draft tree is verified: past the dense limit of
    /// an indexer a row reads the cells it selects, and there chains are verified, not trees.
    /// `None`: a tree can be verified anywhere.
    pub fn attention_tree_rows(&self) -> Option<u32> {
        self.attention_indexer().map(|indexer| indexer.dense_limit() as u32)
    }

    /// The width of the dense feed-forward part of layer `layer`; 0 for a layer without one.
    pub fn n_ff(&self, layer: usize) -> usize {
        match self.ff[layer] {
            FeedForward::Dense { ff, .. } => ff,
            FeedForward::Experts(_) | FeedForward::None => 0,
        }
    }

    /// The widest dense feed-forward part of the layers.
    pub fn widest_ff(&self) -> usize {
        (0..self.ff.len()).map(|layer| self.n_ff(layer)).max().unwrap_or(0)
    }

    /// The width of the residual: all streams together, `n_stream * n_embd`.
    pub fn wide(&self) -> usize {
        self.n_stream * self.n_embd
    }

    /// The bytes a row of a step takes beyond a residual of one stream: the residual's other
    /// streams, and the stream mixer's read in front of a half where it is of low rank (the normed
    /// streams, the projection down to the rank, the gate from the projection up, the weights of
    /// the write). Nothing with one stream.
    pub fn streams_row_bytes(&self) -> u64 {
        if self.n_stream <= 1 {
            return 0;
        }
        let (d, wide) = (self.n_embd as u64, self.wide() as u64);
        let mixer = match self.stream_mix {
            StreamMix::LowRank { rank } => 2 * wide + rank as u64 + self.n_stream as u64,
            StreamMix::Fixed => 0,
        };
        4 * ((wide - d) + mixer)
    }

    /// The sliding window of layer `layer` in cells, or `None` when it attends to
    /// every cell up to its own position.
    pub fn window(&self, layer: usize) -> Option<usize> {
        self.windows.get(layer).copied().flatten()
    }

    /// Whether layer `layer` rotates its queries and keys.
    pub fn rotates(&self, layer: usize) -> bool {
        self.rotary.get(layer).copied().unwrap_or(true)
    }

    /// Whether some attention layer rotates its positions without a window, so
    /// that positions past the trained context reach the rotation and a load may
    /// scale them (YaRN, `crate::yarn`). A model whose rotated layers are all
    /// windowed never sees a distance past its window.
    pub fn rotates_whole_context(&self) -> bool {
        (0..self.n_layer())
            .any(|l| self.is_attention(l) && self.rotates(l) && self.window(l).is_none())
    }

    /// Whether layer `layer` can keep its K and V in a per-sequence ring rather than in the
    /// full-context pages: a sliding layer whose attention has no indexer.
    fn ring_layer(&self, layer: usize) -> bool {
        self.window(layer).is_some() && self.indexer(layer).is_none()
    }

    /// The widest window of the layers that keep a ring with steps of up to `max_rows` rows.
    /// `None` when the model has no such layer, or when the context has no more tiles than the
    /// window and a step.
    fn ring_window(&self, max_rows: u32) -> Option<u32> {
        let layers = (0..self.n_layer()).filter(|&layer| self.ring_layer(layer));
        let window = layers.filter_map(|layer| self.window(layer)).max()? as u32;
        let context = (self.n_ctx as u64).div_ceil(u64::from(ENTRY_CELLS));
        (u64::from(rings::span_tiles(window, max_rows)) < context).then_some(window)
    }

    /// The rings of the sliding layers with steps of up to `max_rows` rows, where they have
    /// some. The `formats` of K and V decide the entries of a ring, not whether there is one.
    pub(crate) fn rings(
        &self,
        formats: (CacheFormat, CacheFormat),
        max_rows: u32,
    ) -> Option<RingShape> {
        Some(RingShape::new(self.ring_window(max_rows)?, formats, max_rows))
    }

    /// Whether layer `layer` keeps its K and V in a per-sequence ring with steps of up to
    /// `max_rows` rows.
    pub(crate) fn ringed(&self, layer: usize, max_rows: u32) -> bool {
        self.ring_layer(layer) && self.ring_window(max_rows).is_some()
    }

    /// The width of the query, key and value rows of an attention layer:
    /// `(n_head * head_dim, n_head_kv * head_dim)`.
    pub fn attention_dims(&self) -> (usize, usize) {
        let a = &self.attention;
        (a.n_head * a.head_dim, a.n_head_kv * a.head_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::shape::{Attention, LayerKind, Recurrent, Rope};

    fn sliding_shape(n_ctx: usize) -> Shape {
        Shape {
            layers: vec![LayerKind::Attention { indexer: None }; 4],
            n_embd: 128,
            n_stream: 1,
            stream_mix: StreamMix::NONE,
            ff: vec![FeedForward::swiglu(128); 4],
            lookup: None,
            n_vocab: 32,
            n_ctx,
            default_context: None,
            rms_eps: 1e-5,
            n_nextn: 0,
            attention: Attention {
                n_head: 2,
                n_head_kv: 1,
                head_dim: 128,
                rope: Rope {
                    dim: 128,
                    normal: true,
                    sections: [22, 21, 21, 0],
                    freq_base: 500000.0,
                    yarn: None,
                },
            },
            recurrent: Recurrent {
                conv_kernel: 0,
                n_k_heads: 0,
                n_v_heads: 0,
                head_k_dim: 0,
                head_v_dim: 0,
                updates: 1,
                key_eps: 1e-5,
                norm: GatedNorm::behind(ares_gpu::OutputGate::Silu),
            },
            windows: vec![Some(2048), Some(2048), Some(2048), None],
            rotary: vec![true, true, true, false],
            post_norm_eps: 1e-8,
            embedding_norm: true,
            logit_scale: Some(0.196),
            logit_softcap: Some(20.0),
        }
    }

    const EXPERTS: Experts = Experts {
        count: 64,
        used: 8,
        early: false,
        width: 128,
        ff: 128,
        shared_ff: 128,
        router: RouterForm::PLAIN,
        activation: Activation::PLAIN,
        shared_activation: Activation::PLAIN,
    };

    fn lookup() -> Lookup {
        Lookup {
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            image_token: 9,
            row_dim: 32,
            layers: vec![LookupLayer {
                layer: 1,
                multipliers: vec![3, 5, 7],
                head_vocab: vec![16; 4],
                head_offset: vec![0, 16, 32, 48],
            }],
            tokens: HashedTokens::Plain { cut: 7 },
            table_rows: 64,
            table_type: GgmlType::F32,
            table_factor: 1.0,
        }
    }

    /// The mixture pipeline refuses, by its name, each thing of a shape it takes for granted, and
    /// takes the shape that has none of them. The block of such a model is a model of one layer.
    #[test]
    fn the_mixture_refuses_by_name_what_it_takes_for_granted() {
        let indexer = Indexer {
            n_head: 3,
            key_dim: 128,
            block: 4,
            top_k: 8,
            score: CellScore::Sum,
            norm: IndexNorm::Rms(1e-6),
            query_norm: QueryNorm::Heads,
        };
        let mut taken = sliding_shape(1 << 20);
        taken.recurrent = Recurrent {
            conv_kernel: 4,
            n_k_heads: 2,
            n_v_heads: 2,
            head_k_dim: 128,
            head_v_dim: 128,
            updates: 1,
            key_eps: 1e-6,
            norm: GatedNorm::behind(ares_gpu::OutputGate::Silu),
        };
        taken.layers = vec![LayerKind::Attention { indexer: Some(indexer) }; 4];
        taken.layers[0] = LayerKind::Recurrent;
        taken.ff = vec![FeedForward::Experts(EXPERTS); 4];
        (taken.n_stream, taken.stream_mix) = (3, StreamMix::LowRank { rank: 32 });
        (taken.windows, taken.rotary) = (Vec::new(), Vec::new());
        (taken.post_norm_eps, taken.embedding_norm) = (0.0, false);
        (taken.logit_scale, taken.logit_softcap) = (None, None);
        taken.lookup = Some(lookup());
        assert_eq!(taken.check_mixture(), Ok(()));
        assert_eq!(taken.experts(), EXPERTS);
        // Layers with a dense part or none are not among those the expert store counts.
        let mut mixed = taken.clone();
        (mixed.ff[0], mixed.ff[2]) = (FeedForward::swiglu(64), FeedForward::None);
        assert_eq!(mixed.check_mixture(), Ok(()));
        assert_eq!((mixed.moe_layers(0..4).collect::<Vec<_>>(), mixed.n_moe()), (vec![1, 3], 2));
        assert_eq!((mixed.moe_range(0..1), mixed.moe_range(2..4)), (0..0, 1..2));
        assert_eq!(taken.moe_range(1..3), 1..3);
        let refused = |change: fn(&mut Shape), named: &str| {
            let mut shape = taken.clone();
            change(&mut shape);
            let error = shape.check_mixture().expect_err(named).to_string();
            assert!(error.contains(named), "{error} does not name {named}");
        };
        refused(|s| s.ff = vec![FeedForward::swiglu(128); 4], "without experts");
        refused(
            |s| s.ff[2] = FeedForward::Experts(Experts { count: 32, ..EXPERTS }),
            "other experts than the layers before",
        );
        refused(|s| s.n_stream = 1, "one stream");
        // A router in front of the mixer needs streams it can read there, and experts whose rows are
        // not those of the half.
        let early = |s: &mut Shape, width| {
            s.ff = vec![FeedForward::Experts(Experts { early: true, width, ..EXPERTS }); 4];
        };
        refused(
            |s| s.ff = vec![FeedForward::Experts(Experts { early: true, ..EXPERTS }); 4],
            "router",
        );
        let mut fixed = taken.clone();
        early(&mut fixed, 64);
        assert!(fixed.check_mixture().is_err(), "streams mixed by weights");
        fixed.stream_mix = StreamMix::Fixed;
        assert_eq!(fixed.check_mixture(), Ok(()));
        early(&mut fixed, 128);
        assert!(fixed.check_mixture().is_err(), "experts as wide as the model");
        // Layers that do not rotate, and a delta product, are the mixture's too.
        let mut others = taken.clone();
        others.rotary = vec![true, true, true, false];
        (others.recurrent.head_v_dim, others.recurrent.updates) = (64, 3);
        assert_eq!(others.check_mixture(), Ok(()));
        // Sizes of a recurrent layer that no kernel takes are refused at the load.
        for (head_k_dim, head_v_dim, updates) in
            [(64usize, 64usize, 3usize), (128, 32, 3), (128, 64, 2), (128, 128, 3)]
        {
            let mut shape = taken.clone();
            (shape.recurrent.head_k_dim, shape.recurrent.head_v_dim, shape.recurrent.updates) =
                (head_k_dim, head_v_dim, updates);
            let error =
                shape.check_mixture().expect_err("a recurrent block no kernel takes").to_string();
            assert!(
                error.contains("recurrent block"),
                "{head_k_dim}/{head_v_dim}/{updates}: {error}"
            );
        }
        refused(|s| s.layers = vec![LayerKind::Recurrent; 4], "without attention layers");
        refused(|s| s.layers[2] = LayerKind::Attention { indexer: None }, "without an indexer");
        let with = |s: &mut Shape, query_norm| {
            for kind in &mut s.layers {
                if let LayerKind::Attention { indexer: Some(indexer) } = kind {
                    indexer.query_norm = query_norm;
                }
            }
        };
        let (mut bare, mut input) = (taken.clone(), taken.clone());
        with(&mut bare, QueryNorm::None);
        with(&mut input, QueryNorm::Input);
        assert!(bare.check_mixture().unwrap_err().to_string().contains("queries have no norm"));
        assert!(input.check_mixture().unwrap_err().to_string().contains("rotates queries"));
        assert_eq!((taken.indexer_input(), input.indexer_input()), (0, 128));
        refused(|s| s.windows = vec![None, None, None, Some(128)], "a sliding window");
        refused(|s| s.post_norm_eps = 1e-5, "behind the halves");
        refused(|s| s.embedding_norm = true, "norm of the embeddings");
        refused(|s| s.logit_scale = Some(0.5), "the logits");
        refused(
            |s| {
                let lookup = s.lookup.as_mut().expect("the lookup");
                lookup.layers.push(LookupLayer { layer: 2, ..lookup.layers[0].clone() });
            },
            "more than one n-gram layer",
        );
        refused(
            |s| {
                s.lookup.as_mut().expect("the lookup").tokens =
                    HashedTokens::Mapped { map: Arc::from([0u32]), pad: 0 };
            },
            "a token map",
        );
        refused(
            |s| s.lookup.as_mut().expect("the lookup").conv_kernel = 1,
            "without a convolution",
        );

        let block = taken.draft_block(taken.ff[0], BlockResidual::Streams);
        assert_eq!((block.n_layer(), block.check_mixture()), (1, Ok(())));
        assert_eq!((block.indexer(0), block.lookup.is_none()), (Some(indexer), true));
        let plain = taken.draft_block(taken.ff[0], BlockResidual::Plain);
        assert_eq!((plain.wide(), plain.stream_mix), (plain.n_embd, StreamMix::Fixed));
        assert_eq!(plain.layers, block.layers);
    }

    /// A plain table gives the rows it gave before the layers and the token modes came.
    #[test]
    fn the_plain_hash_gives_the_rows_it_did_before() {
        let ngram = lookup();
        assert_eq!(ngram.rows_of(0, 11, &[]), [2, 18, 35, 51]);
        assert_eq!(ngram.rows_of(0, 11, &[3, 5]), [8, 24, 45, 61]);
        assert_eq!(ngram.rows_of(0, 44, &[33, 22]), [10, 26, 45, 61]);
        assert_eq!(ngram.rows_of(0, 5, &[7, 4]), [11, 27, 42, 58]);
        assert_eq!(ngram.rows_per_token(), ngram.n_heads());
    }

    /// A mapped table hashes compressed ids, cuts at a missing or outside token including the
    /// cell's own, cuts only what is older when a token two places back is outside, and wraps.
    #[test]
    fn the_mapped_hash_cuts_missing_outside_and_older_tokens() {
        let make = |multipliers: [u64; 3]| Lookup {
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 1,
            image_token: Lookup::NO_TOKEN,
            row_dim: 8,
            layers: vec![LookupLayer {
                layer: 1,
                multipliers: multipliers.to_vec(),
                head_vocab: vec![17, 19, 23, 29],
                head_offset: vec![0, 17, 36, 59],
            }],
            tokens: HashedTokens::Mapped {
                map: Arc::from([10u32, 20, 99, 40, 50, 60, 70, 80]),
                pad: 99,
            },
            table_rows: 64,
            table_type: GgmlType::F32,
            table_factor: 1.0,
        };
        let m = [0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB];
        let ngram = make(m);
        // Products are computed in u128 and cut to 64 bits.
        let mul64 = |a: u64, b: u64| -> u64 {
            ((u128::from(a) * u128::from(b)) & u128::from(u64::MAX)) as u64
        };
        let rows_for = |b: u64, c: u64| vec![b % 17, b % 19 + 17, c % 23 + 36, c % 29 + 59];
        // Missing predecessors are the pad token and cut all older ones.
        let a = mul64(10, m[0]);
        let pad1 = mul64(99, m[1]);
        let pad2 = mul64(99, m[2]);
        let b = a ^ pad1;
        let c = b ^ pad2;
        assert_eq!(ngram.rows_of(0, 0, &[]), rows_for(b, c));
        assert_eq!(ngram.rows_of(0, 0, &[]), ngram.rows_of(0, 0, &[100]));
        // A token that maps to the pad value is valid and does not cut what is older.
        let b_valid_pad = a ^ mul64(99, m[1]);
        let c_older = b_valid_pad ^ mul64(20, m[2]);
        assert_eq!(ngram.rows_of(0, 0, &[1, 2]), rows_for(b_valid_pad, c_older));
        assert_ne!(ngram.rows_of(0, 0, &[1, 2]), rows_for(b_valid_pad, b_valid_pad ^ pad2));
        // An id outside the map as the cell's own token cuts too, all older with it.
        let a_pad = mul64(99, m[0]);
        let b_pad = a_pad ^ pad1;
        let c_pad = b_pad ^ pad2;
        assert_eq!(ngram.rows_of(0, 100, &[1, 2]), rows_for(b_pad, c_pad));
        assert_eq!(ngram.rows_of(0, 100, &[1, 2]), ngram.rows_of(0, 2, &[]));
        assert_ne!(ngram.rows_of(0, 100, &[1]), ngram.rows_of(0, 2, &[1]));
        // A token two places back outside the map cuts itself and what is older, not the one back.
        let b_one = a ^ mul64(20, m[1]);
        let c_cut = b_one ^ pad2;
        assert_eq!(ngram.rows_of(0, 0, &[100, 1]), rows_for(b_one, c_cut));
        assert_ne!(ngram.rows_of(0, 0, &[100, 1]), rows_for(b_one, b_one ^ mul64(40, m[2])));
    }

    /// What a slice of the key heads takes of a recurrent block: of every update its keys and the
    /// values and betas of its value heads, in the order of a narrower block of the same kind.
    #[test]
    fn a_slice_of_the_heads_is_a_narrower_block() {
        let recurrent = |updates, n_v_heads, head_v_dim| Recurrent {
            conv_kernel: 4,
            n_k_heads: 4,
            n_v_heads,
            head_k_dim: 128,
            head_v_dim,
            updates,
            key_eps: 1e-6,
            norm: GatedNorm::behind(ares_gpu::OutputGate::Silu),
        };
        let rule = recurrent(1, 8, 128);
        assert_eq!(rule.channels(&(1..3)), [128..384, 640..896, 1152..1408, 1664..1920]);
        assert_eq!(rule.betas(&(1..3)), [1..3, 5..7]);
        let product = recurrent(3, 4, 64);
        let [q, k, v] = product.projected(&(1..3));
        assert_eq!(q, vec![128..384]);
        assert_eq!(k, [128..384, 640..896, 1152..1408]);
        assert_eq!(v, [64..192, 320..448, 576..704]);
        assert_eq!(product.betas(&(1..3)), [1..3, 5..7, 9..11]);
        for r in [&rule, &product] {
            // All heads are the whole block, and a slice has the channels its shape says.
            let len = |ranges: Vec<Range<usize>>| ranges.iter().map(Range::len).sum::<usize>();
            assert_eq!(len(r.channels(&(0..4))), r.conv_dim());
            let slice = r.kernel_shape(2);
            assert_eq!(len(r.channels(&(1..3))), slice.conv_dim() as usize);
            assert_eq!(len(r.betas(&(1..3))), slice.beta_dim() as usize);
            assert_eq!(r.kernel_shape(4).conv_dim() as usize, r.conv_dim());
        }
    }

    /// The sliding layers have a ring with every format of K and V, and none in a context no
    /// larger than the window and a step.
    #[test]
    fn the_sliding_layers_have_a_ring_with_every_format() {
        use CacheFormat::{F16, Q4, Q5, Q6, Q7, Q8};
        let (shape, small) = (sliding_shape(1 << 20), sliding_shape(20 * 128));
        for format in [F16, Q8, Q7, Q6, Q5, Q4] {
            assert!(shape.rings((format, format), 512).is_some(), "{format:?}");
            // 16 window tiles and 4 step tiles.
            assert!(small.rings((format, format), 512).is_none());
            assert!(small.rings((format, format), 384).is_some());
        }
        assert!(shape.ringed(0, 512) && shape.ringed(2, 512));
        assert!(!shape.ringed(3, 512), "a global layer stays in the pages");
        assert!(!small.ringed(0, 512));
    }

    /// What follows from the shape is asked of it: a window anywhere verifies chains and no
    /// trees, several streams split by layers unless asked, and experts or an n-gram table are
    /// refused by their names.
    #[test]
    fn the_shape_answers_what_follows_from_it() {
        let mut shape = sliding_shape(1 << 20);
        assert!(!shape.draft_trees() && shape.splits_by_tensor());
        shape.windows = Vec::new();
        shape.n_stream = 3;
        assert!(shape.draft_trees() && !shape.splits_by_tensor());
        assert_eq!(shape.check_dense(), Ok(()));
        let refused = |shape: &Shape| shape.check_dense().unwrap_err().to_string();
        let mut other = shape.clone();
        other.stream_mix = StreamMix::Fixed;
        assert!(refused(&other).contains("mixed by constants"));
        other = shape.clone();
        other.recurrent.updates = 3;
        assert_eq!(other.check_dense(), Ok(()), "a model without recurrent layers");
        other.layers[1] = LayerKind::Recurrent;
        assert!(refused(&other).contains("a delta product"));
        shape.lookup = Some(lookup());
        assert!(refused(&shape).contains("the n-gram block (ple.*)"));
        shape.ff[2] = FeedForward::Experts(EXPERTS);
        assert!(shape.has_experts() && refused(&shape).ends_with("without experts"));
    }

    /// A model whose rotated layers are all windowed (Muse Glimmer's layout: the global
    /// layer has no rotation) never sees a rotated distance past its window, so a load does
    /// not scale its positions; one global layer that rotates is enough to need it (#344).
    #[test]
    fn positions_reach_the_rotation_only_through_a_layer_without_a_window() {
        let mut shape = sliding_shape(1 << 20);
        assert!(!shape.rotates_whole_context());
        shape.rotary = vec![true; 4];
        assert!(shape.rotates_whole_context());
        shape.windows = vec![Some(2048); 4];
        assert!(!shape.rotates_whole_context());
    }

    /// The ring holds the live span of a full step in cells, whatever the window and the step:
    /// a step that starts one cell past a tile boundary and ends on the next one needs the most
    /// tiles, and its first and last tiles share a page without sharing a cell.
    #[test]
    fn a_ring_holds_the_cells_a_step_reads_and_writes() {
        let q8 = (CacheFormat::Q8, CacheFormat::Q8);
        for window in [1usize, 127, 128, 129, 255, 256, 512, 2047, 2048, 4096] {
            for max_rows in [1u32, 16, 127, 128, 129, 512, 1024] {
                let mut shape = sliding_shape(1 << 20);
                shape.windows = vec![Some(window); 4];
                let pages = u64::from(shape.rings(q8, max_rows).unwrap().converted());
                let span = window as u64 + u64::from(max_rows) - 1;
                assert!(128 * pages >= span, "window {window}, {max_rows} rows: {pages} pages");
                assert_eq!(
                    pages,
                    (window as u64).div_ceil(128) + u64::from(max_rows).div_ceil(128),
                    "window {window}, {max_rows} rows"
                );
            }
        }
    }
}
