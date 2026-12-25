//! The shape of a model: the half of its description that is no tensor
//! ([`Tensors`](super::Tensors) is the other). An architecture fills it from its file's
//! metadata ([`crate::architectures`]), and the dense pipeline reads nothing else to place the
//! model, estimate its memory, size its pages, checkpoints and scratch, and build its parts. It
//! says what a tensor cannot say: sizes, the kind of every layer, constants. What follows from it
//! is asked of it ([`Shape::has_experts`], [`Shape::draft_trees`], [`Shape::splits_by_tensor`])
//! and not declared beside it.

use ares_core::GgmlType;
use ares_gpu::{CacheFormat, ENTRY_CELLS, OutputGate};

use crate::blocks::rings::{self, RingShape};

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
    /// How the gated norm gates the delta rule's output with `z`: SiLU (qwen35), or the
    /// sigmoid (qwen4exp, as llama.cpp computes it; its GGUF has no key for it).
    pub gate: OutputGate,
}

impl Recurrent {
    /// The width of the query part, and of the key part, of the projection:
    /// `n_k_heads * head_k_dim`.
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }

    /// The width of the value part (qwen35: `ssm.inner_size`):
    /// `n_v_heads * head_v_dim`.
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }

    /// The channels of the convolution, query, key and value together.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The indexer of a sparse attention layer (Qwen Sparse Attention, as `qwen4exp` has it): it
/// pools the keys of blocks of `block` cells, and a row past [`Indexer::dense_limit`] cells
/// reads only the cells its block scores pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}

impl Indexer {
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
    /// (`rope_dim` values), f32.
    pub fn carry_bytes(&self, rope_dim: usize) -> u64 {
        ((self.block as u64 - 1) * self.key_dim as u64 + rope_dim as u64) * 4
    }

    /// The bytes a row of a step takes for the indexer of one layer: its queries, its raw key
    /// and its normed and rotated queries (f32), and the counts of its selection.
    pub fn row_bytes(&self) -> u64 {
        (2 * self.n_head * self.key_dim + self.key_dim) as u64 * 4 + 16
    }
}

/// What a layer of a dense model mixes its tokens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// What the dense pipeline does not run of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the dense pipeline runs models without {what}")]
pub struct NotDense {
    pub what: &'static str,
}

/// Everything of a dense model the pipeline needs that is not a weight.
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
    /// The rank of the stream mixer's read (qwen4exp: `hyper_connection.low_rank`); 0 with one
    /// stream.
    pub mixer_rank: usize,
    /// The width of the feed-forward part of each layer, in order (one entry per layer of
    /// [`Shape::layers`]); 0 for a layer of experts.
    pub ff: Vec<usize>,
    /// The table a token's row is looked up in by the hash of the tokens before it (the n-gram
    /// block of qwen4exp), where the model has one.
    pub lookup: Option<Lookup>,
    /// The number of tokens: the rows of the embedding table.
    pub n_vocab: usize,
    /// The longest context the model was trained for.
    pub n_ctx: usize,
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

/// The hashed n-gram table of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lookup {
    pub rows: u64,
    /// The values of a row.
    pub row_dim: usize,
    /// The type the file stores the rows in.
    pub ty: GgmlType,
}

impl Shape {
    /// Whether a layer has experts: the model is the mixture pipeline's then, and the dense
    /// pipeline's otherwise.
    pub fn has_experts(&self) -> bool {
        self.ff.contains(&0)
    }

    /// Refuses, by its name, what the dense pipeline does not run.
    pub fn check_dense(&self) -> Result<(), NotDense> {
        let what = match (self.has_experts(), &self.lookup) {
            (true, _) => "experts",
            (_, Some(_)) => "the n-gram block (ple.*)",
            _ => return Ok(()),
        };
        Err(NotDense { what })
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

    /// The width of the feed-forward part of layer `layer`.
    pub fn n_ff(&self, layer: usize) -> usize {
        self.ff[layer]
    }

    /// The widest feed-forward part of the layers.
    pub fn widest_ff(&self) -> usize {
        self.ff.iter().copied().max().unwrap_or(0)
    }

    /// The width of the residual: all streams together, `n_stream * n_embd`.
    pub fn wide(&self) -> usize {
        self.n_stream * self.n_embd
    }

    /// The bytes a row of a step takes beyond a residual of one stream: the residual's other
    /// streams, and the stream mixer's read in front of a half (the normed streams, the
    /// projection down to the rank, the gate from the projection up, the weights of the
    /// write). Nothing with one stream.
    pub fn streams_row_bytes(&self) -> u64 {
        if self.n_stream <= 1 {
            return 0;
        }
        let (d, wide) = (self.n_embd as u64, self.wide() as u64);
        4 * ((wide - d) + 2 * wide + self.mixer_rank as u64 + self.n_stream as u64)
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
    use crate::dense::shape::{Attention, LayerKind, Recurrent, Rope};

    fn sliding_shape(n_ctx: usize) -> Shape {
        Shape {
            layers: vec![LayerKind::Attention { indexer: None }; 4],
            n_embd: 128,
            n_stream: 1,
            mixer_rank: 0,
            ff: vec![128; 4],
            lookup: None,
            n_vocab: 32,
            n_ctx,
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
                gate: OutputGate::Silu,
            },
            windows: vec![Some(2048), Some(2048), Some(2048), None],
            rotary: vec![true, true, true, false],
            post_norm_eps: 1e-8,
            embedding_norm: true,
            logit_scale: Some(0.196),
            logit_softcap: Some(20.0),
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
        shape.lookup = Some(Lookup { rows: 64, row_dim: 32, ty: GgmlType::F32 });
        let refused = |shape: &Shape| shape.check_dense().unwrap_err().to_string();
        assert!(refused(&shape).contains("the n-gram block (ple.*)"));
        shape.ff[2] = 0;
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
