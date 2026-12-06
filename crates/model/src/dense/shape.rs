//! The shape of a dense model: the table an architecture fills from its file's
//! configuration and that the dense pipeline reads to place the model, estimate
//! its memory, size its pages, checkpoints and scratch, and build its parts.
//! The pipeline's sizes and placements read only this (step 4 of
//! `docs/dev/architecture/pipelines.md`); an architecture's configuration is
//! kept only to call the architecture's own code (its tensors, until step 5)
//! and for the server. `qwen35::Config::shape` fills this one for Qwen3.5 and
//! Qwen3.8 dense.

/// Rotary position embedding of the attention layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    /// The number of leading values of a head that are rotated, in pairs
    /// `(i, i + dim / 2)` (qwen35: `rope.dimension_count`). The rest of the
    /// head is not touched.
    pub dim: usize,
    /// How many of the `dim / 2` rotated pairs belong to each kind of position
    /// (qwen35: `rope.dimension_sections`: time, height, width, extra). Text
    /// uses the token position for the first three kinds and zero for the
    /// extra one.
    pub sections: [usize; 4],
    /// The base of the geometric series of rotation frequencies (qwen35:
    /// `rope.freq_base`).
    pub freq_base: f32,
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

/// What a layer of a dense model mixes its tokens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Attention over the K/V group ([`Shape::attention`]).
    Attention,
    /// The recurrent block ([`Shape::recurrent`]).
    Recurrent,
}

/// Everything of a dense model the pipeline needs that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// The kind of every layer of the model, in order, without the
    /// next-token-prediction layers.
    pub layers: Vec<LayerKind>,
    /// The width of the hidden state.
    pub n_embd: usize,
    /// The width of the feed-forward part of every layer.
    pub n_ff: usize,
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
}

impl Shape {
    /// The number of layers of the model, without the next-token-prediction
    /// layers.
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Whether layer `layer` is an attention layer (otherwise it is recurrent).
    pub fn is_attention(&self, layer: usize) -> bool {
        self.layers[layer] == LayerKind::Attention
    }

    /// The number of attention layers of the model.
    pub fn n_attention_layers(&self) -> usize {
        self.layers.iter().filter(|k| **k == LayerKind::Attention).count()
    }

    /// The width of the query, key and value rows of an attention layer:
    /// `(n_head * head_dim, n_head_kv * head_dim)`.
    pub fn attention_dims(&self) -> (usize, usize) {
        let a = &self.attention;
        (a.n_head * a.head_dim, a.n_head_kv * a.head_dim)
    }
}
