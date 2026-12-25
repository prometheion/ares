//! The configuration of a `qwen4exp` model, read from the metadata of its GGUF
//! file (`docs/dev/studies/qwen4exp-architecture.md`, section 2.2).
//!
//! Parsing is strict. Every key the architecture needs must be present, a key
//! under `qwen4exp.` that this implementation does not know is an error (it
//! could change the computation and would be ignored silently otherwise), and
//! the values must describe a model that the reference can run.

use ares_core::GgmlType;
use ares_gguf::{Gguf, TensorInfo};

use crate::files::{FileError, Keys, MAX_BLOCKS, vocabulary};
use crate::qwen4exp::error::{Error, Result};

/// The tensor of the n-gram table: what a table file of its own carries (`--ngram-table`).
pub const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// What the rows of the n-gram table are multiplied by, where a file has it (FP8 tables of
/// llama.cpp's converter), and so what a file of the table alone may hold beside it.
pub const NGRAM_TABLE_SCALE: &str = "per_layer_token_embd.scale";

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "qwen4exp";

/// The factor of the n-gram table's rows: 1 where the file has none.
fn ngram_table_factor(gguf: &Gguf, table: &TensorInfo) -> Result<f32> {
    let Some(info) = gguf.tensor(NGRAM_TABLE_SCALE) else { return Ok(1.0) };
    let factor = match gguf.data(info).as_chunks::<4>().0 {
        [one] if info.ty == GgmlType::F32 => f32::from_le_bytes(*one),
        _ => f32::NAN,
    };
    if !factor.is_finite() {
        return Err(FileError::MatrixScale {
            name: info.name.clone(),
            weight: table.name.clone(),
            ty: table.ty,
            dims: info.dims.as_slice().to_vec(),
        }
        .into());
    }
    Ok(factor)
}

/// Every key under `qwen4exp.` that the implementation knows.
const KNOWN_KEYS: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.recurrent_layers",
    "attention.compress_ratios",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "full_attention_interval",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "hyper_connection.count",
    "hyper_connection.low_rank",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "feed_forward_length",
    "ple.layers",
    "ple.ngram_size",
    "ple.heads_per_ngram",
    "ple.conv_kernel",
    "ple.eos_token_id",
    "ple.image_token_id",
    "ple.layer_multipliers",
    "ple.head_vocab_sizes",
    "ple.head_offsets",
    "embedding_length_per_layer_input",
    "nextn_predict_layers",
];

/// Rotary position embedding of the attention layers and of the indexer.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    /// The number of leading values of a head that are rotated, in pairs
    /// `(i, i + dim / 2)` (`rope.dimension_count`). The rest is not touched.
    pub dim: usize,
    /// How many of the `dim / 2` rotated pairs read each position stream
    /// (`rope.dimension_sections`: time, height, width, extra), interleaved
    /// as `t, h, w, t, h, w, ...`. Text has `t = h = w =` the cell index and
    /// zero for the extra kind.
    pub sections: [usize; 4],
    /// The base of the geometric series of rotation frequencies
    /// (`rope.freq_base`).
    pub freq_base: f32,
    /// How the angles are scaled past the trained context, `None` for not at
    /// all (`rope.scaling.*`, [`crate::yarn`]).
    pub yarn: Option<crate::yarn::Yarn>,
}

/// The attention layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    /// Query heads, `H` (`attention.head_count`).
    pub n_head: usize,
    /// Key and value heads, `HKV` (`attention.head_count_kv`); each serves
    /// `n_head / n_head_kv` consecutive query heads.
    pub n_head_kv: usize,
    /// The width of a query, key and value head, `HD` (`attention.key_length`,
    /// which must equal `attention.value_length`).
    pub head_dim: usize,
    /// Rotary embedding.
    pub rope: Rope,
}

/// The indexer that picks the cells an attention layer reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Indexer {
    /// Indexer query heads, `IH` (`attention.indexer.head_count`). The key has
    /// one head.
    pub n_head: usize,
    /// The width of an indexer query head and of the key, `ID`
    /// (`attention.indexer.key_length`).
    pub key_dim: usize,
    /// Cells per block, `B`: the one non-zero value of
    /// `attention.compress_ratios`.
    pub block: usize,
    /// The selection budget in cells, `TOPK` (`attention.indexer.top_k`), a
    /// multiple of `block`.
    pub top_k: usize,
}

impl Indexer {
    /// The largest number of cells a row attends to without selection, and the
    /// cell budget of [`SelectionRule::CellBudget`]: `top_k + block - 1`.
    pub fn dense_limit(&self) -> usize {
        self.top_k + self.block - 1
    }
}

/// How an attention row past [`Indexer::dense_limit`] cells picks what it
/// reads (difference 1 of the specification).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectionRule {
    /// Strata's main engine, the rule of the specification: the tail, then
    /// cells of the best blocks until `top_k + block - 1` cells are selected;
    /// the last block taken may give only its first cells.
    #[default]
    CellBudget,
    /// The fork and Strata's split engine: the best `top_k / block` whole
    /// blocks and the tail, `top_k + n % block` cells.
    WholeBlocks,
}

/// The recurrent layers: a gated delta rule with a short convolution in front.
#[derive(Clone, Debug, PartialEq)]
pub struct Recurrent {
    /// Taps of the convolution (`ssm.conv_kernel`).
    pub conv_kernel: usize,
    /// Query and key heads, `GK` (`ssm.group_count`).
    pub n_k_heads: usize,
    /// Value heads, `GV`, which is also the number of state matrices
    /// (`ssm.time_step_rank`). A multiple of `n_k_heads`; value head `n` uses
    /// key head `n % n_k_heads`.
    pub n_v_heads: usize,
    /// The width of a query, key and value head, `S` (`ssm.state_size`).
    pub head_dim: usize,
}

impl Recurrent {
    /// The width of the query part, and of the key part, of the projection.
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_dim
    }

    /// The width of the value part, `ssm.inner_size`.
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_dim
    }

    /// The channels of the convolution, `CG`: query, key and value together.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The mixture of experts every layer has.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts per layer, `E` (`expert_count`).
    pub count: usize,
    /// Experts a token uses, `K` (`expert_used_count`).
    pub used: usize,
    /// The inner width of a routed expert, `FF` (`expert_feed_forward_length`).
    pub ff: usize,
    /// The inner width of the shared expert
    /// (`expert_shared_feed_forward_length`).
    pub shared_ff: usize,
}

/// The feed-forward part of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedForward {
    /// The mixture of experts ([`Config::experts`]).
    Experts,
    /// A dense SwiGLU, `down (silu(gate x) * (up x))`, of inner width `ff`
    /// (`feed_forward_length`): the dense Qwen4 (Qwen4-27B,
    /// `docs/dev/studies/qwen4-dense.md`).
    Dense {
        /// The inner width.
        ff: usize,
    },
}

/// The hashed n-gram embedding ("PLE") of one layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Ngram {
    /// The layer that applies it, 0-based (`ple.layers`, exactly one).
    pub layer: usize,
    /// Tokens hashed together at most (`ple.ngram_size`), which is also the
    /// dilation of the convolution.
    pub ngram_size: usize,
    /// Table rows per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Taps of the convolution (`ple.conv_kernel`).
    pub conv_kernel: usize,
    /// The token that cuts the hash window (`ple.eos_token_id`).
    pub eos_token: u32,
    /// The token an image cell hashes as (`ple.image_token_id`; the cut token
    /// when the file has no such key).
    pub image_token: u32,
    /// Values per table row (`embedding_length_per_layer_input`).
    pub row_dim: usize,
    /// The hash multiplier of each window slot (`ple.layer_multipliers`), slot
    /// 0 being the token itself; `ngram_size` values.
    pub multipliers: Vec<u64>,
    /// The number of rows each head addresses (`ple.head_vocab_sizes`).
    pub head_vocab: Vec<u64>,
    /// The first table row of each head (`ple.head_offsets`).
    pub head_offset: Vec<u64>,
    /// The rows of `per_layer_token_embd.weight`.
    pub table_rows: u64,
    /// The type the file stores the table's rows in (IQ4_NL in the real file).
    pub table_type: GgmlType,
    /// What the decoded values of the table are multiplied by ([`NGRAM_TABLE_SCALE`]).
    pub table_factor: f32,
}

impl Ngram {
    /// Table rows gathered per token: `(ngram_size - 1) * heads_per_ngram`,
    /// or `None` when that count overflows.
    pub fn checked_n_heads(&self) -> Option<usize> {
        self.ngram_size.checked_sub(1)?.checked_mul(self.heads_per_ngram)
    }

    /// Table rows gathered per token: `(ngram_size - 1) * heads_per_ngram`.
    ///
    /// # Panics
    ///
    /// Panics when the head count overflows; configurations read from a file
    /// are checked in [`Config::from_gguf`].
    pub fn n_heads(&self) -> usize {
        self.checked_n_heads().expect("n-gram head count fits")
    }

    /// The cells of history the convolution reads besides the cell itself:
    /// `(conv_kernel - 1) * ngram_size`.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// Everything a `qwen4exp` model is made of that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Layers, `L`: `block_count` less the MTP block a file carries after
    /// them (`nextn_predict_layers`).
    pub n_layer: usize,
    /// The MTP blocks the file stores after the model's layers, as layer
    /// `n_layer` (`nextn_predict_layers`; 0 or 1): Unsloth's files of
    /// Qwen4-35B-A3B carry their block, those of Qwen3.8-Flash-Next none. The
    /// per-layer arrays of the metadata cover the block too; only the model's
    /// layers are kept here.
    pub n_nextn: usize,
    /// The width of one residual stream, `N` (`embedding_length`).
    pub n_embd: usize,
    /// Residual streams, `hc` (`hyper_connection.count`).
    pub n_stream: usize,
    /// The rank of the stream mixer, `LR` (`hyper_connection.low_rank`).
    pub mixer_rank: usize,
    /// The number of tokens: the rows of `token_embd.weight`.
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The epsilon of every RMS norm and of the normalisation of queries and
    /// keys in the recurrent layers (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// Per layer, whether it is an attention layer (otherwise recurrent):
    /// from `attention.recurrent_layers`, or from `full_attention_interval`
    /// when that array is absent.
    pub attention_layers: Vec<bool>,
    /// The attention layers.
    pub attention: Attention,
    /// The indexer of the attention layers.
    pub indexer: Indexer,
    /// The recurrent layers.
    pub recurrent: Recurrent,
    /// The mixture of experts of a model whose layers have experts; `None` for a dense model.
    /// [`Config::experts`] reads it where only a mixture can be.
    pub mixture: Option<Experts>,
    /// The feed-forward part of every layer, `n_layer` entries: the experts in every layer of
    /// a mixture (the file has `expert_count`), a dense part of the width
    /// `feed_forward_length` gives in every layer of a dense model (the file has that key,
    /// one value for every block or one per block, and no expert key).
    pub feed_forward: Vec<FeedForward>,
    /// The MTP block's feed-forward part as the metadata gives it: the experts of a mixture,
    /// the dense width of `feed_forward_length` when it is one value for every block or an
    /// array that covers the block. `None` for a dense model whose widths are per block in a
    /// file without its block: the block's own tensors give the width then.
    pub block_feed_forward: Option<FeedForward>,
    /// The hashed n-gram embedding, when the model has one.
    pub ngram: Option<Ngram>,
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(&[KNOWN_KEYS, crate::yarn::KEYS].concat(), "the qwen4exp architecture")?;
        let inconsistent = |what: String| Err(Error::Inconsistent { what });

        let block_count = keys.uint("block_count")?;
        if block_count > MAX_BLOCKS {
            return Err(keys
                .bad("block_count", format!("is {block_count}, more than {MAX_BLOCKS}"))
                .into());
        }
        let n_ctx = keys.uint("context_length")?;
        if n_ctx > u32::MAX as usize {
            return Err(keys
                .bad("context_length", format!("is {n_ctx}, more than a 32-bit context"))
                .into());
        }
        let n_nextn = match keys.get("nextn_predict_layers") {
            None => 0,
            Some(value) => match value.as_u64() {
                Some(n @ 0..=1) => n as usize,
                _ => {
                    return Err(keys
                        .bad(
                            "nextn_predict_layers",
                            format!("is {value}, the implementation knows 0 or 1"),
                        )
                        .into());
                }
            },
        };
        // The arrays of the metadata have an entry for every block, the MTP
        // block's last.
        let n_layer = block_count.checked_sub(n_nextn).filter(|&n| n > 0).ok_or_else(|| {
            Error::Inconsistent {
                what: format!(
                    "{block_count} blocks cannot hold {n_nextn} MTP block(s) and a model"
                ),
            }
        })?;
        let n_embd = keys.uint("embedding_length")?;
        let n_stream = keys.uint("hyper_connection.count")?;
        if n_stream < 2 {
            return Err(keys
                .bad(
                    "hyper_connection.count",
                    format!("is {n_stream}, the architecture needs at least 2 streams"),
                )
                .into());
        }

        // Which layers are attention layers.
        let from_array = keys.bools("attention.recurrent_layers")?;
        let interval = match keys.get("full_attention_interval") {
            Some(_) => Some(keys.uint("full_attention_interval")?),
            None => None,
        };
        let from_interval =
            interval.map(|i| (0..n_layer).map(|l| (l + 1).is_multiple_of(i)).collect::<Vec<_>>());
        let attention_layers: Vec<bool> = match (from_array, from_interval) {
            (Some(recurrent), other) => {
                if recurrent.len() != block_count {
                    return Err(keys
                        .bad(
                            "attention.recurrent_layers",
                            format!("has {} entries for {block_count} blocks", recurrent.len()),
                        )
                        .into());
                }
                if recurrent[n_layer..].iter().any(|&r| r) {
                    return inconsistent(
                        "attention.recurrent_layers makes the MTP block a recurrent layer".into(),
                    );
                }
                let attention: Vec<bool> = recurrent[..n_layer].iter().map(|r| !r).collect();
                if let Some(other) = other
                    && other != attention
                {
                    return inconsistent(
                        "attention.recurrent_layers and full_attention_interval name different \
                         attention layers"
                            .into(),
                    );
                }
                attention
            }
            (None, Some(attention)) => attention,
            (None, None) => {
                let key = keys.name("attention.recurrent_layers");
                return Err(FileError::MissingKey { key }.into());
            }
        };

        // The block size of the indexer: one ratio, on exactly the attention layers.
        let ratios = keys.required_uints("attention.compress_ratios")?;
        if ratios.len() != block_count {
            return Err(keys
                .bad(
                    "attention.compress_ratios",
                    format!("has {} entries for {block_count} blocks", ratios.len()),
                )
                .into());
        }
        // The MTP block is an attention layer of the model's ratio.
        let (ratios, block_ratios) = ratios.split_at(n_layer);
        let mut block = 0usize;
        for (layer, (&ratio, &attention)) in ratios.iter().zip(&attention_layers).enumerate() {
            if (ratio != 0) != attention {
                return inconsistent(format!(
                    "layer {layer} has compress ratio {ratio} but is {} attention layer",
                    if attention { "an" } else { "not an" }
                ));
            }
            if ratio != 0 {
                if block != 0 && block as u64 != ratio {
                    return inconsistent(format!(
                        "the attention layers must share one compress ratio, found {block} and \
                         {ratio}"
                    ));
                }
                block = ratio as usize;
            }
        }
        if block_ratios.iter().any(|&ratio| ratio as usize != block) {
            return inconsistent(format!(
                "the MTP block's compress ratio {block_ratios:?} is not the attention layers' \
                 {block}"
            ));
        }
        let top_k = keys.uint("attention.indexer.top_k")?;
        if block == 1 || (block > 0 && !top_k.is_multiple_of(block)) {
            return inconsistent(format!(
                "the compress ratio must be above 1 and divide attention.indexer.top_k, found \
                 {block} and {top_k}"
            ));
        }

        let sections = keys
            .required_uints("rope.dimension_sections")?
            .iter()
            .map(|&n| n as usize)
            .collect::<Vec<_>>();
        let sections = <[usize; 4]>::try_from(sections)
            .map_err(|_| keys.bad("rope.dimension_sections", "is not an array of 4 counts"))?;

        let head_dim = keys.uint("attention.key_length")?;
        let value_length = keys.uint("attention.value_length")?;
        let rope_dim = keys.uint("rope.dimension_count")?;
        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        let state_size = keys.uint("ssm.state_size")?;
        let inner_size = keys.uint("ssm.inner_size")?;
        let n_k_heads = keys.uint("ssm.group_count")?;
        let n_v_heads = keys.uint("ssm.time_step_rank")?;

        let mut config = Config {
            n_layer,
            n_nextn,
            n_embd,
            n_stream,
            mixer_rank: keys.uint("hyper_connection.low_rank")?,
            n_vocab: 0,
            n_ctx,
            rms_eps: keys.float("attention.layer_norm_rms_epsilon")?,
            attention_layers,
            attention: Attention {
                n_head,
                n_head_kv,
                head_dim,
                rope: Rope {
                    dim: rope_dim,
                    sections,
                    freq_base: keys.float("rope.freq_base")?,
                    yarn: crate::yarn::Yarn::from_keys(&keys, n_ctx)?,
                },
            },
            indexer: Indexer {
                n_head: keys.uint("attention.indexer.head_count")?,
                key_dim: keys.uint("attention.indexer.key_length")?,
                block,
                top_k,
            },
            recurrent: Recurrent {
                conv_kernel: keys.uint("ssm.conv_kernel")?,
                n_k_heads,
                n_v_heads,
                head_dim: state_size,
            },
            mixture: None,
            feed_forward: Vec::new(),
            block_feed_forward: None,
            ngram: None,
        };
        Self::feed_forward(&keys, &mut config, block_count)?;

        if value_length != head_dim {
            return inconsistent(format!(
                "attention.key_length is {head_dim} but value_length is {value_length}"
            ));
        }
        if !n_head.is_multiple_of(n_head_kv) {
            return inconsistent(format!(
                "{n_head} query heads cannot be grouped over {n_head_kv} key/value heads"
            ));
        }
        if !rope_dim.is_multiple_of(2) || rope_dim > head_dim || rope_dim > config.indexer.key_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} must be even and at most the head width \
                 {head_dim} and the indexer key width {}",
                config.indexer.key_dim
            ));
        }
        if sections.iter().sum::<usize>() != rope_dim / 2 {
            return inconsistent(format!(
                "rope.dimension_sections {sections:?} must add up to half of \
                 rope.dimension_count ({})",
                rope_dim / 2
            ));
        }
        if inner_size != state_size * n_v_heads {
            return inconsistent(format!(
                "ssm.inner_size {inner_size} is not ssm.state_size {state_size} times \
                 ssm.time_step_rank {n_v_heads}"
            ));
        }
        if !n_v_heads.is_multiple_of(n_k_heads) {
            return inconsistent(format!(
                "ssm.time_step_rank {n_v_heads} is not a multiple of ssm.group_count {n_k_heads}"
            ));
        }
        if let Some(experts) = &config.mixture
            && experts.used > experts.count
        {
            return inconsistent(format!(
                "expert_used_count {} is more than expert_count {}",
                experts.used, experts.count
            ));
        }
        if config.attention_layers.iter().any(|&a| a) && block == 0 {
            return inconsistent("attention layers without a compress ratio".into());
        }

        config.n_vocab = vocabulary(gguf, n_embd)?;
        config.ngram = Self::ngram(gguf, &keys, &config)?;
        Ok(config)
    }

    /// The feed-forward part of the layers and of the MTP block: the experts when the file
    /// has `expert_count`, a dense part when it has `feed_forward_length` instead (one value
    /// for every block, or one per block of `block_count`), as llama.cpp's converter writes
    /// the dense Qwen4.
    fn feed_forward(keys: &Keys<'_>, config: &mut Config, block_count: usize) -> Result<()> {
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        const EXPERT_KEYS: [&str; 4] = [
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "expert_shared_feed_forward_length",
        ];
        let n_layer = config.n_layer;
        let Some(widths) = keys.get("feed_forward_length") else {
            if keys.get("expert_count").is_none() {
                return inconsistent(format!(
                    "the file has neither {} nor {}: its layers have no feed-forward part",
                    keys.name("expert_count"),
                    keys.name("feed_forward_length")
                ));
            }
            config.mixture = Some(Experts {
                count: keys.uint("expert_count")?,
                used: keys.uint("expert_used_count")?,
                ff: keys.uint("expert_feed_forward_length")?,
                shared_ff: keys.uint("expert_shared_feed_forward_length")?,
            });
            config.feed_forward = vec![FeedForward::Experts; n_layer];
            config.block_feed_forward = Some(FeedForward::Experts);
            return Ok(());
        };
        if let Some(key) = EXPERT_KEYS.iter().find(|key| keys.get(key).is_some()) {
            return inconsistent(format!(
                "{} and {}: a layer has experts or a dense feed-forward part",
                keys.name(key),
                keys.name("feed_forward_length")
            ));
        }
        let (widths, one) = match widths.as_u64() {
            Some(ff) => (vec![ff; block_count], true),
            None => {
                let widths = keys.required_uints("feed_forward_length")?;
                if widths.len() != block_count {
                    let problem = format!("has {} entries for {block_count} blocks", widths.len());
                    return Err(keys.bad("feed_forward_length", problem).into());
                }
                (widths, false)
            }
        };
        if let Some(at) = widths.iter().position(|&ff| ff == 0) {
            let problem = format!("gives block {at} no width");
            return Err(keys.bad("feed_forward_length", problem).into());
        }
        let dense = |ff: u64| FeedForward::Dense { ff: ff as usize };
        config.feed_forward = widths[..n_layer].iter().map(|&ff| dense(ff)).collect();
        // The block's entry of the array, or the one value of all blocks.
        config.block_feed_forward = match (config.n_nextn, one) {
            (1, _) => Some(dense(widths[n_layer])),
            (_, true) => Some(dense(widths[0])),
            _ => None,
        };
        Ok(())
    }

    fn ngram(gguf: &Gguf, keys: &Keys<'_>, config: &Config) -> Result<Option<Ngram>> {
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        let layers = keys.uints("ple.layers")?.unwrap_or_default();
        let layer = match layers.as_slice() {
            [] => return Ok(None),
            [layer] => *layer as usize,
            more => {
                return Err(keys
                    .bad(
                        "ple.layers",
                        format!("lists {} layers, the architecture has one such layer", more.len()),
                    )
                    .into());
            }
        };
        if layer >= config.n_layer {
            return Err(keys
                .bad("ple.layers", format!("names layer {layer}, past the last"))
                .into());
        }
        let ngram_size = keys.uint("ple.ngram_size")?;
        if ngram_size < 2 {
            return Err(keys
                .bad("ple.ngram_size", format!("is {ngram_size}, at least 2 needed"))
                .into());
        }
        let token = |suffix: &str| -> Result<u32> {
            let id = keys.uint0(suffix)?;
            if id >= config.n_vocab {
                return Err(keys
                    .bad(suffix, format!("is {id}, outside the vocabulary of {}", config.n_vocab))
                    .into());
            }
            Ok(id as u32)
        };
        let eos_token = token("ple.eos_token_id")?;
        let image_token = match keys.get("ple.image_token_id") {
            Some(_) => token("ple.image_token_id")?,
            None => eos_token,
        };
        let heads_per_ngram = keys.uint("ple.heads_per_ngram")?;
        let heads =
            (ngram_size - 1).checked_mul(heads_per_ngram).ok_or_else(|| Error::Inconsistent {
                what: format!(
                    "ple.ngram_size {ngram_size} and ple.heads_per_ngram {heads_per_ngram} \
                     overflow the head count"
                ),
            })?;
        let name = NGRAM_TABLE;
        let table =
            gguf.tensor(name).ok_or_else(|| FileError::MissingTensor { name: name.into() })?;
        let dims = ares_gguf::trimmed_dims_keeping(table.dims.as_slice(), 2);
        // Where the table lies, for the messages: it may be a file of its own (`--ngram-table`).
        let file = gguf.path(table.part).display();
        let mut ngram = Ngram {
            layer,
            ngram_size,
            heads_per_ngram,
            conv_kernel: keys.uint("ple.conv_kernel")?,
            eos_token,
            image_token,
            row_dim: keys.uint("embedding_length_per_layer_input")?,
            multipliers: keys.required_uints("ple.layer_multipliers")?,
            head_vocab: keys.required_uints("ple.head_vocab_sizes")?,
            head_offset: keys.required_uints("ple.head_offsets")?,
            table_rows: dims.get(1).copied().unwrap_or(1),
            table_type: table.ty,
            table_factor: ngram_table_factor(gguf, table)?,
        };
        if dims.len() != 2 || dims[0] != ngram.row_dim as u64 {
            return inconsistent(format!(
                "the n-gram table {name} in {file} is {:?}, the model's rows are {} values wide \
                 (a table of the model's own vocabulary is [{}, rows])",
                table.dims, ngram.row_dim, ngram.row_dim
            ));
        }
        if heads.checked_mul(ngram.row_dim) != Some(config.n_embd) {
            return inconsistent(format!(
                "{heads} n-gram heads of {} values do not make one stream of {}",
                ngram.row_dim, config.n_embd
            ));
        }
        if ngram.multipliers.len() < ngram_size {
            return Err(keys
                .bad(
                    "ple.layer_multipliers",
                    format!("has {} values for a window of {ngram_size}", ngram.multipliers.len()),
                )
                .into());
        }
        ngram.multipliers.truncate(ngram_size);
        for (suffix, array) in
            [("ple.head_vocab_sizes", &ngram.head_vocab), ("ple.head_offsets", &ngram.head_offset)]
        {
            if array.len() != heads {
                let problem = format!("has {} values for {heads} heads", array.len());
                return Err(keys.bad(suffix, problem).into());
            }
        }
        for head in 0..heads {
            let (size, offset) = (ngram.head_vocab[head], ngram.head_offset[head]);
            let fits = size > 0 && offset.checked_add(size).is_some_and(|e| e <= ngram.table_rows);
            if !fits {
                return inconsistent(format!(
                    "n-gram head {head} addresses rows {offset} + {size}, the table {name} in \
                     {file} has {}: it is not the table of this model's vocabulary",
                    ngram.table_rows
                ));
            }
        }
        Ok(Some(ngram))
    }

    /// The mixture of experts.
    ///
    /// # Panics
    ///
    /// Panics for a dense model. The mixture pipeline, which reads this, opens only models
    /// with experts ([`Config::mixture_only`]).
    pub fn experts(&self) -> &Experts {
        self.mixture.as_ref().expect("a dense qwen4exp model has no experts")
    }

    /// Whether the layers have a dense feed-forward part in place of experts.
    pub fn is_dense(&self) -> bool {
        self.mixture.is_none()
    }

    /// This configuration, when its layers have experts: what the mixture pipeline opens. A
    /// dense model is refused by name ([`Error::Dense`]).
    pub fn mixture_only(self) -> Result<Self> {
        match self.mixture {
            Some(_) => Ok(self),
            None => Err(Error::Dense),
        }
    }

    /// Whether layer `layer` is an attention layer (otherwise it is recurrent).
    pub fn is_attention(&self, layer: usize) -> bool {
        self.attention_layers[layer]
    }

    /// The number of attention layers of the model.
    pub fn n_attention_layers(&self) -> usize {
        self.attention_layers.iter().filter(|&&a| a).count()
    }

    /// The width of all residual streams together, `D = hc * N`.
    pub fn wide(&self) -> usize {
        self.n_stream * self.n_embd
    }

    /// The width of the query rows and of the key (or value) rows of an
    /// attention layer: `(n_head * head_dim, n_head_kv * head_dim)`.
    pub fn attention_dims(&self) -> (usize, usize) {
        let a = &self.attention;
        (a.n_head * a.head_dim, a.n_head_kv * a.head_dim)
    }

    /// The shape of the model ([`crate::architectures`]), all of which the dense pipeline reads
    /// of a dense one (Q7 of `docs/dev/architecture/pipelines.md`): its streams and their mixer's rank, an indexer
    /// on every attention layer, the recurrent output gated by the sigmoid (llama.cpp's, which
    /// the reference takes; the GGUF has no key for it), and each layer's dense width, 0 for a
    /// layer of experts.
    pub fn shape(&self) -> crate::dense::Shape {
        use crate::dense::shape::{self, LayerKind};
        let ix = &self.indexer;
        let indexer = shape::Indexer {
            n_head: ix.n_head,
            key_dim: ix.key_dim,
            block: ix.block,
            top_k: ix.top_k,
        };
        let (a, r) = (&self.attention, &self.recurrent);
        crate::dense::Shape {
            layers: self
                .attention_layers
                .iter()
                .map(|&attention| match attention {
                    true => LayerKind::Attention { indexer: Some(indexer) },
                    false => LayerKind::Recurrent,
                })
                .collect(),
            n_embd: self.n_embd,
            n_stream: self.n_stream,
            mixer_rank: self.mixer_rank,
            ff: self
                .feed_forward
                .iter()
                .map(|f| match f {
                    FeedForward::Dense { ff } => *ff,
                    FeedForward::Experts => 0,
                })
                .collect(),
            lookup: self.ngram.as_ref().map(|ngram| shape::Lookup {
                rows: ngram.table_rows,
                row_dim: ngram.row_dim,
                ty: ngram.table_type,
            }),
            n_vocab: self.n_vocab,
            n_ctx: self.n_ctx,
            rms_eps: self.rms_eps,
            n_nextn: self.n_nextn,
            attention: shape::Attention {
                n_head: a.n_head,
                n_head_kv: a.n_head_kv,
                head_dim: a.head_dim,
                rope: shape::Rope {
                    dim: a.rope.dim,
                    normal: false,
                    sections: a.rope.sections,
                    freq_base: a.rope.freq_base,
                    yarn: a.rope.yarn,
                },
            },
            recurrent: shape::Recurrent {
                conv_kernel: r.conv_kernel,
                n_k_heads: r.n_k_heads,
                n_v_heads: r.n_v_heads,
                head_k_dim: r.head_dim,
                head_v_dim: r.head_dim,
                gate: ares_gpu::OutputGate::Sigmoid,
            },
            windows: Vec::new(),
            rotary: Vec::new(),
            post_norm_eps: 0.0,
            embedding_norm: false,
            logit_scale: None,
            logit_softcap: None,
        }
    }
}
