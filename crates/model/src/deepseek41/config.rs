//! The configuration of a `deepseek41` model, read from the metadata of its
//! GGUF file (`docs/dev/studies/deepseek-v41-flash.md`, sections 2 and 3).
//!
//! From the contributor's `crates/model/src/deepseek41/config.rs` (ghasty3,
//! #555, commit b0ad555b), fitted to Ares's description: every layer carries its compression,
//! its source layers and whether it applies Engram; the clamps, the Engram
//! table and the DSpark block are described as the file gives them.

use std::sync::Arc;

use ares_core::GgmlType;
use ares_gguf::Gguf;

use crate::deepseek41::error::{Error, Result};
use crate::files::{FileError, Keys, MAX_BLOCKS};
use crate::pipeline::shape::{HashedTokens, Lookup, LookupLayer};

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "deepseek41";

/// The most a width or a count of the metadata may be, leaving room for a
/// product of two of them.
const MAX_SIZE: usize = 1 << 20;

/// Every key under `deepseek41.` that the implementation knows.
const KNOWN_KEYS: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "embedding_length_out",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scaling.original_context_length",
    "rope.scaling.yarn_beta_fast",
    "rope.scaling.yarn_beta_slow",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.q_lora_rank",
    "attention.output_group_count",
    "attention.output_lora_rank",
    "attention.compress_ratios",
    "attention.compress_rope_freq_base",
    "attention.kv_source_layers",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "attention.indexer.source_layers",
    "attention.indexer.candidate_source_layer",
    "attention.indexer.candidate_top_k_blocks",
    "attention.indexer.candidate_block_size",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_weights_scale",
    "expert_weights_norm",
    "expert_gating_func",
    "swiglu_clamp_exp",
    "swiglu_clamp_shexp",
    "hyper_connection.count",
    "hyper_connection.sinkhorn_iterations",
    "hyper_connection.epsilon",
    "hash_layer_count",
    "ple.layers",
    "ple.ngram_size",
    "ple.heads_per_ngram",
    "embedding_length_per_layer_input",
    "ple.layer_multipliers",
    "ple.head_offsets",
    "ple.head_vocab_sizes",
    "engram.vocab_size",
    "engram.pad_token_id",
    "engram.compressed_vocab_size",
    "engram.token_map",
    "dspark.block_size",
    "dspark.noise_token_id",
    "dspark.target_layers",
    "dspark.markov_rank",
    "dspark.expert_count",
    "dspark.expert_used_count",
];

/// The rotary scaling of the model's positional encodings.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeScaling {
    /// The factor of the YaRN scaling (`rope.scaling.factor`).
    pub factor: f32,
    /// The context the model was trained on before scaling
    /// (`rope.scaling.original_context_length`).
    pub original_context: usize,
    /// The fast correction boundary (`rope.scaling.yarn_beta_fast`).
    pub beta_fast: f32,
    /// The slow correction boundary (`rope.scaling.yarn_beta_slow`).
    pub beta_slow: f32,
}

/// The two-level indexer that picks the compressed cells an attention row
/// reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Indexer {
    /// Indexer query heads (`attention.indexer.head_count`).
    pub n_head: usize,
    /// Width of an indexer query and key (`attention.indexer.key_length`).
    pub key_dim: usize,
    /// Compressed cells selected per row (`attention.indexer.top_k`).
    pub top_k: usize,
    /// The layer whose candidate blocks the later indexers reuse
    /// (`attention.indexer.candidate_source_layer`).
    pub candidate_source_layer: usize,
    /// Blocks the candidate source keeps (`attention.indexer.candidate_top_k_blocks`).
    pub candidate_top_k_blocks: usize,
    /// Compressed cells per candidate block
    /// (`attention.indexer.candidate_block_size`).
    pub candidate_block_size: usize,
}

/// The attention geometry shared by every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    /// Query heads (`attention.head_count`).
    pub n_head: usize,
    /// Key and value heads (`attention.head_count_kv`); this model has one
    /// shared row used as both key and value.
    pub n_head_kv: usize,
    /// The width of a query, key and value head (`attention.key_length`,
    /// which must equal `attention.value_length`).
    pub head_dim: usize,
    /// The rotated values of a head, the last ones (`rope.dimension_count`).
    pub rope_dim: usize,
    /// The rank of the query projection (`attention.q_lora_rank`).
    pub q_lora_rank: usize,
    /// The number of output groups (`attention.output_group_count`).
    pub output_groups: usize,
    /// The rank of each output group (`attention.output_lora_rank`).
    pub output_lora_rank: usize,
    /// The sliding window in cells (`attention.sliding_window`).
    pub sliding_window: usize,
    /// The rotary base of the window-only layers (`rope.freq_base`).
    pub rope_freq_base: f32,
    /// The rotary base of the compressed layers (`attention.compress_rope_freq_base`).
    pub compressed_rope_freq_base: f32,
    /// The YaRN scaling of the compressed layers' positions.
    pub rope_scaling: RopeScaling,
    /// The indexer.
    pub indexer: Indexer,
}

impl Attention {
    /// The width of all query heads.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// The width of one output group's values.
    pub fn group_cols(&self) -> usize {
        self.q_dim() / self.output_groups
    }
}

/// The hyper-connections of the residual streams.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperConnection {
    /// Residual streams per layer (`hyper_connection.count`).
    pub count: usize,
    /// Sinkhorn iterations (`hyper_connection.sinkhorn_iterations`).
    pub sinkhorn_iterations: usize,
    /// The epsilon added in the Sinkhorn normalisation
    /// (`hyper_connection.epsilon`).
    pub epsilon: f32,
}

/// How the router scores an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    /// `sqrt(softplus(logit))` (`expert_gating_func` is 4).
    SqrtSoftplus,
}

/// The mixture of experts of every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts per layer (`expert_count`).
    pub count: usize,
    /// Routed experts a token uses (`expert_used_count`).
    pub used: usize,
    /// Inner width of a routed and of a shared expert
    /// (`expert_feed_forward_length`).
    pub ff: usize,
    /// Shared experts per layer (`expert_shared_count`; this implementation
    /// knows the one shared expert of the model).
    pub shared: usize,
    /// Scale of the routed expert weights (`expert_weights_scale`).
    pub weights_scale: f32,
    /// Whether the routed expert weights are normalised (`expert_weights_norm`).
    pub weights_norm: bool,
    /// The router's scoring (`expert_gating_func`).
    pub gating: Gating,
}

/// One model layer: what it is and what it clamps.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// Compressed latents per `ratio` tokens (`attention.compress_ratios`);
    /// 0 for a window-only layer, 1 or 2 for one with a compressed cache.
    pub compression: usize,
    /// The layer whose compressed K and V this layer reads
    /// (`attention.kv_source_layers`): itself when it owns them, an earlier
    /// layer when it reads theirs; `None` for a window-only layer.
    pub kv_source: Option<usize>,
    /// The layer whose indexer selection this layer reuses
    /// (`attention.indexer.source_layers`): itself when it computes its own
    /// queries, an earlier layer when it reuses its picks; `None` for a
    /// window-only layer.
    pub indexer_source: Option<usize>,
    /// Whether the layer applies the Engram block (`ple.layers`).
    pub engram: bool,
    /// Clamp of the routed experts' SwiGLU: the gate from above and `up` on
    /// both sides (`swiglu_clamp_exp`).
    pub clamp_exp: f32,
    /// Clamp of the shared expert's SwiGLU, its gate from above and `up` on
    /// both sides (`swiglu_clamp_shexp`).
    pub clamp_shexp: f32,
}

/// The hashed n-gram embedding ("Engram") of the metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Engram {
    /// The layers that apply the Engram block (`ple.layers`).
    pub layers: Vec<usize>,
    /// Tokens hashed together at most (`ple.ngram_size`).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Values per table row (`embedding_length_per_layer_input`).
    pub row_dim: usize,
    /// The hash multiplier of each window slot of each layer
    /// (`ple.layer_multipliers`), `layers.len() * ngram_size` values.
    pub multipliers: Vec<u64>,
    /// The prime bucket count of every hash column of every layer
    /// (`ple.head_vocab_sizes`), `layers.len() * cols` values.
    pub head_vocab_sizes: Vec<u64>,
    /// The first table row of every hash column (`ple.head_offsets`), the
    /// running sums of the vocabularies before it.
    pub head_offsets: Vec<u64>,
    /// The compressed token id of every vocabulary token (`engram.token_map`).
    pub token_map: Vec<u32>,
    /// The size of the hash vocabulary (`engram.vocab_size`).
    pub vocab_size: usize,
    /// The number of compressed token ids (`engram.compressed_vocab_size`).
    pub compressed_vocab_size: u32,
    /// The vocabulary token whose compressed id pads a cut window
    /// (`engram.pad_token_id`, not the tokenizer's padding id).
    pub pad_token_id: usize,
    /// `token_map[pad_token_id]`.
    pub pad_token: u32,
    /// The rows of the single Engram table (`per_layer_token_embd.weight`).
    pub table_rows: u64,
}

impl Engram {
    /// Hash columns gathered per token: `(ngram_size - 1) * heads_per_ngram`.
    pub fn cols(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// The position of `layer` in [`Engram::layers`].
    pub fn layer_index(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }
}

/// The DSpark drafter's geometry recorded in the model's metadata. The
/// drafter's own file describes it beside the model; this is what the model
/// file records of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Dspark {
    /// Drafts in a block (`dspark.block_size`).
    pub block_size: usize,
    /// The noise token (`dspark.noise_token_id`).
    pub noise_token_id: u32,
    /// The trunk layers whose outputs the drafter reads (`dspark.target_layers`).
    pub target_layers: Vec<usize>,
    /// The Markov head rank (`dspark.markov_rank`).
    pub markov_rank: usize,
    /// The drafter's routed experts (`dspark.expert_count`).
    pub expert_count: usize,
    /// The experts a draft position uses (`dspark.expert_used_count`).
    pub expert_used_count: usize,
}

/// Everything a `deepseek41` model is made of that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The number of layers (`block_count`).
    pub n_layer: usize,
    /// The width of one residual stream (`embedding_length`).
    pub n_embd: usize,
    /// The number of tokens: the rows of `token_embd.weight`.
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The epsilon of the RMS norms (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// The attention geometry.
    pub attention: Attention,
    /// The hyper-connections.
    pub hyper_connection: HyperConnection,
    /// The mixture of experts.
    pub experts: Experts,
    /// The model's layers.
    pub layers: Vec<Layer>,
    /// The hashed n-gram embedding, when the file describes one.
    pub engram: Option<Engram>,
    /// The DSpark geometry, when the file describes one.
    pub dspark: Option<Dspark>,
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(KNOWN_KEYS, "the deepseek41 architecture")?;
        let inconsistent = |what: String| Err(Error::Inconsistent { what });

        let n_layer = keys.uint("block_count")?;
        if n_layer > MAX_BLOCKS {
            let problem = format!("is {n_layer}, more than {MAX_BLOCKS}");
            return Err(keys.bad("block_count", problem).into());
        }
        let n_ctx = keys.uint("context_length")?;
        if n_ctx > u32::MAX as usize {
            let problem = format!("is {n_ctx}, more than a 32-bit context");
            return Err(keys.bad("context_length", problem).into());
        }
        let n_embd = size(&keys, "embedding_length")?;
        let n_vocab = vocabulary(gguf, n_embd)?;
        let n_stream = size(&keys, "hyper_connection.count")?;
        if n_stream < 2 {
            let problem = format!("is {n_stream}, the architecture needs at least 2 streams");
            return Err(keys.bad("hyper_connection.count", problem).into());
        }
        let embedding_out = keys.uint("embedding_length_out")?;
        if embedding_out != n_stream * n_embd {
            return inconsistent(format!(
                "embedding_length_out is {embedding_out}, expected hyper_connection.count \
                 ({n_stream}) times embedding_length ({n_embd})"
            ));
        }
        let sinkhorn_iterations = size(&keys, "hyper_connection.sinkhorn_iterations")?;
        let hc_epsilon = keys.float("hyper_connection.epsilon")?;
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")?;
        let sliding_window = size(&keys, "attention.sliding_window")?;

        let n_head = size(&keys, "attention.head_count")?;
        let n_head_kv = size(&keys, "attention.head_count_kv")?;
        if n_head_kv != 1 {
            return inconsistent(format!(
                "attention.head_count_kv is {n_head_kv}; the model has one shared key/value row"
            ));
        }
        let head_dim = size(&keys, "attention.key_length")?;
        let value_length = size(&keys, "attention.value_length")?;
        if value_length != head_dim {
            return inconsistent(format!(
                "attention.key_length is {head_dim} but attention.value_length is {value_length}"
            ));
        }
        let rope_dim = size(&keys, "rope.dimension_count")?;
        if !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} must be even and at most the head width {head_dim}"
            ));
        }
        let q_lora_rank = size(&keys, "attention.q_lora_rank")?;
        let output_groups = size(&keys, "attention.output_group_count")?;
        let output_lora_rank = size(&keys, "attention.output_lora_rank")?;
        let q_dim = n_head * head_dim;
        if !q_dim.is_multiple_of(output_groups) {
            return inconsistent(format!(
                "{n_head} heads of {head_dim} values cannot be split into {output_groups} equal \
                 output groups"
            ));
        }
        if !n_head.is_multiple_of(output_groups) {
            return inconsistent(format!(
                "{n_head} query heads cannot be grouped over {output_groups} output groups"
            ));
        }

        let scaling_type = keys
            .value("rope.scaling.type")?
            .as_str()
            .ok_or_else(|| keys.bad("rope.scaling.type", "is not a string"))?
            .to_owned();
        if scaling_type != "yarn" {
            let problem = format!("is {scaling_type:?}, expected \"yarn\"");
            return Err(keys.bad("rope.scaling.type", problem).into());
        }
        let rope_scaling = RopeScaling {
            factor: keys.float("rope.scaling.factor")?,
            original_context: size(&keys, "rope.scaling.original_context_length")?,
            beta_fast: keys.float("rope.scaling.yarn_beta_fast")?,
            beta_slow: keys.float("rope.scaling.yarn_beta_slow")?,
        };
        if rope_scaling.beta_fast < rope_scaling.beta_slow {
            return inconsistent(format!(
                "rope.scaling.yarn_beta_fast {} is below rope.scaling.yarn_beta_slow {}",
                rope_scaling.beta_fast, rope_scaling.beta_slow
            ));
        }
        // The context is not compared with factor times original_context.
        let rope_freq_base = keys.float("rope.freq_base")?;
        let compressed_rope_freq_base = keys.float("attention.compress_rope_freq_base")?;

        let indexer_key_dim = size(&keys, "attention.indexer.key_length")?;
        if rope_dim > indexer_key_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} is more than the indexer key width \
                 {indexer_key_dim}"
            ));
        }
        let indexer = Indexer {
            n_head: size(&keys, "attention.indexer.head_count")?,
            key_dim: indexer_key_dim,
            top_k: size(&keys, "attention.indexer.top_k")?,
            candidate_source_layer: keys.uint0("attention.indexer.candidate_source_layer")?,
            candidate_top_k_blocks: size(&keys, "attention.indexer.candidate_top_k_blocks")?,
            candidate_block_size: size(&keys, "attention.indexer.candidate_block_size")?,
        };
        let candidate_cells =
            indexer.candidate_top_k_blocks.checked_mul(indexer.candidate_block_size).ok_or_else(
                || Error::Inconsistent { what: "the candidate block cell count overflows".into() },
            )?;
        if indexer.top_k > candidate_cells {
            return inconsistent(format!(
                "attention.indexer.top_k is {}, more than the {candidate_cells} cells its \
                 candidate blocks hold",
                indexer.top_k
            ));
        }

        let raw_ratios = keys.required_uints("attention.compress_ratios")?;
        if raw_ratios.len() < n_layer {
            let problem = format!("has {} entries for {n_layer} blocks", raw_ratios.len());
            return Err(keys.bad("attention.compress_ratios", problem).into());
        }
        let ratio_key = keys.name("attention.compress_ratios");
        for (i, &ratio) in raw_ratios.iter().enumerate() {
            if ratio > 2 {
                return inconsistent(format!(
                    "{ratio_key}[{i}] is {ratio}; this implementation knows 0, 1 and 2"
                ));
            }
            if i >= n_layer && ratio != 0 {
                return inconsistent(format!(
                    "{ratio_key}[{i}] is {ratio} beyond block_count {n_layer}; the DSpark blocks \
                     have no compressed attention"
                ));
            }
        }
        let ratios: Vec<usize> = raw_ratios[..n_layer].iter().map(|&r| r as usize).collect();

        let kv_source_layers =
            source_layers(&keys, "attention.kv_source_layers", n_layer, &ratios)?;
        let indexer_source_layers =
            source_layers(&keys, "attention.indexer.source_layers", n_layer, &ratios)?;
        for &source in &kv_source_layers {
            if !indexer_source_layers.contains(&source) {
                return inconsistent(format!(
                    "attention.kv_source_layers names layer {source}, which is not an indexer \
                     source layer"
                ));
            }
        }

        let mut kv_sources = vec![None; n_layer];
        let mut indexer_sources = vec![None; n_layer];
        let mut latest_kv: Option<usize> = None;
        let mut latest_indexer: Option<usize> = None;
        for layer in 0..n_layer {
            if kv_source_layers.contains(&layer) {
                latest_kv = Some(layer);
            }
            if indexer_source_layers.contains(&layer) {
                latest_indexer = Some(layer);
            }
            let ratio = ratios[layer];
            if ratio == 0 {
                continue;
            }
            let (Some(kv), Some(indexer_source)) = (latest_kv, latest_indexer) else {
                return inconsistent(format!(
                    "layer {layer} has compression ratio {ratio} before any source layer"
                ));
            };
            if ratios[kv] != ratio || ratios[indexer_source] != ratio {
                return inconsistent(format!(
                    "layer {layer} has compression ratio {ratio}, but its K and V source layer \
                     {kv} has {} and its indexer source layer {indexer_source} has {}",
                    ratios[kv], ratios[indexer_source]
                ));
            }
            kv_sources[layer] = Some(kv);
            indexer_sources[layer] = Some(indexer_source);
        }

        let cand = indexer.candidate_source_layer;
        if cand >= n_layer {
            return inconsistent(format!(
                "attention.indexer.candidate_source_layer is {cand}, beyond {n_layer}"
            ));
        }
        if !indexer_source_layers.contains(&cand) {
            return inconsistent(format!(
                "attention.indexer.candidate_source_layer is {cand}, which is not an indexer \
                 source layer"
            ));
        }
        let cand_ratio = ratios[cand];
        for (layer, &ratio) in ratios.iter().enumerate().skip(cand + 1) {
            if ratio != 0 && ratio != cand_ratio {
                return inconsistent(format!(
                    "layer {layer} has compression ratio {ratio}, but the candidate source layer \
                     {cand} has {cand_ratio}; the candidate mask is shared across one ratio"
                ));
            }
        }

        let expert_count = size(&keys, "expert_count")?;
        let expert_used = size(&keys, "expert_used_count")?;
        if expert_used > expert_count {
            return inconsistent(format!(
                "expert_used_count {expert_used} is more than expert_count {expert_count}"
            ));
        }
        let expert_ff = size(&keys, "expert_feed_forward_length")?;
        let shared = size(&keys, "expert_shared_count")?;
        if shared != 1 {
            let problem = format!("is {shared}, this implementation runs one shared expert");
            return Err(keys.bad("expert_shared_count", problem).into());
        }
        let weights_scale = keys.float("expert_weights_scale")?;
        let weights_norm = keys
            .value("expert_weights_norm")?
            .as_bool()
            .ok_or_else(|| keys.bad("expert_weights_norm", "is not a boolean"))?;
        if !weights_norm {
            let problem = "is false, this implementation normalises the router weights".to_string();
            return Err(keys.bad("expert_weights_norm", problem).into());
        }
        let gating_func = keys
            .value("expert_gating_func")?
            .as_u64()
            .ok_or_else(|| keys.bad("expert_gating_func", "is not an integer"))?;
        if gating_func != 4 {
            let problem = format!("is {gating_func}; this implementation runs sqrt(softplus) (4)");
            return Err(keys.bad("expert_gating_func", problem).into());
        }
        let experts = Experts {
            count: expert_count,
            used: expert_used,
            ff: expert_ff,
            shared,
            weights_scale,
            weights_norm,
            gating: Gating::SqrtSoftplus,
        };

        let clamp_exp = clamps(&keys, "swiglu_clamp_exp", n_layer)?;
        let clamp_shexp = clamps(&keys, "swiglu_clamp_shexp", n_layer)?;

        let hash_layer_count = keys.uint0("hash_layer_count")?;
        if hash_layer_count != 0 {
            let problem =
                format!("is {hash_layer_count}; this implementation runs only the routed mixture");
            return Err(keys.bad("hash_layer_count", problem).into());
        }

        let engram = has_engram_keys(&keys)
            .then(|| engram_from_keys(&keys, n_layer, n_vocab))
            .transpose()?;
        let dspark = has_dspark_keys(&keys).then(|| dspark(&keys, n_layer, n_vocab)).transpose()?;

        let layers = (0..n_layer)
            .map(|layer| Layer {
                compression: ratios[layer],
                kv_source: kv_sources[layer],
                indexer_source: indexer_sources[layer],
                engram: engram.as_ref().is_some_and(|e| e.layer_index(layer).is_some()),
                clamp_exp: clamp_exp[layer],
                clamp_shexp: clamp_shexp[layer],
            })
            .collect();

        Ok(Self {
            n_layer,
            n_embd,
            n_vocab,
            n_ctx,
            rms_eps,
            attention: Attention {
                n_head,
                n_head_kv,
                head_dim,
                rope_dim,
                q_lora_rank,
                output_groups,
                output_lora_rank,
                sliding_window,
                rope_freq_base,
                compressed_rope_freq_base,
                rope_scaling,
                indexer,
            },
            hyper_connection: HyperConnection {
                count: n_stream,
                sinkhorn_iterations,
                epsilon: hc_epsilon,
            },
            experts,
            layers,
            engram,
            dspark,
        })
    }

    /// The n-gram table hash of the model as the mixture pipeline describes it, with the
    /// table's stored type `ty`: one mapped layer per Engram layer and no convolution. `None`
    /// when the file describes no Engram. The configuration's checks already hold.
    pub fn lookup(&self, ty: GgmlType) -> Option<Lookup> {
        let e = self.engram.as_ref()?;
        let cols = e.cols();
        let layers = e
            .layers
            .iter()
            .enumerate()
            .map(|(at, &layer)| LookupLayer {
                layer,
                multipliers: e.multipliers[at * e.ngram_size..(at + 1) * e.ngram_size].to_vec(),
                head_vocab: e.head_vocab_sizes[at * cols..(at + 1) * cols].to_vec(),
                head_offset: e.head_offsets[at * cols..(at + 1) * cols].to_vec(),
            })
            .collect();
        Some(Lookup {
            ngram_size: e.ngram_size,
            heads_per_ngram: e.heads_per_ngram,
            conv_kernel: 1,
            image_token: Lookup::NO_TOKEN,
            row_dim: e.row_dim,
            layers,
            tokens: HashedTokens::Mapped {
                map: Arc::from(e.token_map.as_slice()),
                pad: e.pad_token,
            },
            table_rows: e.table_rows,
            table_type: ty,
            table_factor: 1.0,
        })
    }

    /// The width of all residual streams together.
    pub fn wide(&self) -> usize {
        self.hyper_connection.count * self.n_embd
    }

    /// Whether `layer` owns the compressed K and V its readers use.
    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.layers[layer].kv_source == Some(layer)
    }

    /// Whether `layer` computes indexer queries of its own.
    pub fn is_indexer_source(&self, layer: usize) -> bool {
        self.layers[layer].indexer_source == Some(layer)
    }
}

/// Reads the vocabulary size from the embedding table when the file has one,
/// and otherwise from the tokenizer's token list, so that a header file
/// without tensors describes its model too.
fn vocabulary(gguf: &Gguf, n_embd: usize) -> Result<usize> {
    if gguf.tensor("token_embd.weight").is_some() {
        return Ok(crate::files::vocabulary(gguf, n_embd)?);
    }
    let tokens = gguf.array("tokenizer.ggml.tokens").ok_or_else(|| {
        Error::File(FileError::MissingKey { key: "tokenizer.ggml.tokens".into() })
    })?;
    usize::try_from(tokens.len()).map_err(|_| Error::Inconsistent {
        what: format!("the vocabulary has {} tokens, too many for this machine", tokens.len()),
    })
}

/// A size from the metadata, small enough that a product of two sizes cannot
/// overflow.
fn size(keys: &Keys<'_>, suffix: &str) -> Result<usize> {
    let n = keys.uint(suffix)?;
    if n > MAX_SIZE {
        let problem = format!("is {n}, more than {MAX_SIZE}");
        return Err(keys.bad(suffix, problem).into());
    }
    Ok(n)
}

/// A list of source layers: strictly increasing, inside the model, and each
/// naming a layer with a compression ratio.
fn source_layers(
    keys: &Keys<'_>,
    suffix: &str,
    n_layer: usize,
    ratios: &[usize],
) -> Result<Vec<usize>> {
    let raw = keys.required_uints(suffix)?;
    for &value in &raw {
        if value >= n_layer as u64 {
            return Err(Error::Inconsistent {
                what: format!("{} names layer {value}, beyond {n_layer}", keys.name(suffix)),
            });
        }
    }
    let layers: Vec<usize> = raw.iter().map(|&v| v as usize).collect();
    if layers.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Inconsistent {
            what: format!("{} must be strictly increasing", keys.name(suffix)),
        });
    }
    for &layer in &layers {
        if ratios[layer] == 0 {
            return Err(Error::Inconsistent {
                what: format!(
                    "{} names layer {layer}, which has compression ratio 0",
                    keys.name(suffix)
                ),
            });
        }
    }
    Ok(layers)
}

/// A per-layer clamp list: one positive finite value a layer.
fn clamps(keys: &Keys<'_>, suffix: &str, n_layer: usize) -> Result<Vec<f32>> {
    let values = keys.required_floats(suffix)?;
    if values.len() != n_layer {
        let problem = format!("has {} entries for {n_layer} blocks", values.len());
        return Err(keys.bad(suffix, problem).into());
    }
    for (layer, &value) in values.iter().enumerate() {
        if !value.is_finite() || value <= 0.0 {
            let problem = format!("[{layer}] is {value}, it must be positive and finite");
            return Err(keys.bad(suffix, problem).into());
        }
    }
    Ok(values)
}

/// Whether the file has any key of the Engram description.
fn has_engram_keys(keys: &Keys<'_>) -> bool {
    keys.suffixes().any(|(_, rest)| {
        rest.starts_with("ple.")
            || rest.starts_with("engram.")
            || rest == "embedding_length_per_layer_input"
    })
}

/// Whether the file has any key of the DSpark description.
fn has_dspark_keys(keys: &Keys<'_>) -> bool {
    keys.suffixes().any(|(_, rest)| rest.starts_with("dspark."))
}

/// Reads the Engram description from the model's metadata.
fn engram_from_keys(keys: &Keys<'_>, n_layer: usize, n_vocab: usize) -> Result<Engram> {
    let raw_layers = keys.required_uints("ple.layers")?;
    if raw_layers.is_empty() {
        return Err(keys.bad("ple.layers", "has no entries").into());
    }
    for &value in &raw_layers {
        if value >= n_layer as u64 {
            return Err(Error::Inconsistent {
                what: format!("{} names layer {value}, beyond {n_layer}", keys.name("ple.layers")),
            });
        }
    }
    let layers: Vec<usize> = raw_layers.iter().map(|&v| v as usize).collect();
    if layers.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Inconsistent {
            what: format!("{} must be strictly increasing", keys.name("ple.layers")),
        });
    }
    let ngram_size = size(keys, "ple.ngram_size")?;
    if ngram_size < 2 {
        let problem = format!("is {ngram_size}, it must be at least 2");
        return Err(keys.bad("ple.ngram_size", problem).into());
    }
    let heads_per_ngram = size(keys, "ple.heads_per_ngram")?;
    let row_dim = size(keys, "embedding_length_per_layer_input")?;
    let cols = (ngram_size - 1) * heads_per_ngram;

    let multipliers = keys.required_uints("ple.layer_multipliers")?;
    let wanted_multipliers = layers.len().checked_mul(ngram_size).ok_or_else(|| {
        Error::Inconsistent { what: "the Engram multiplier count overflows".into() }
    })?;
    if multipliers.len() != wanted_multipliers {
        return Err(Error::Inconsistent {
            what: format!(
                "{} has {} entries for {} layers of {ngram_size}-grams",
                keys.name("ple.layer_multipliers"),
                multipliers.len(),
                layers.len()
            ),
        });
    }
    let head_vocab_sizes = keys.required_uints("ple.head_vocab_sizes")?;
    let head_offsets = keys.required_uints("ple.head_offsets")?;
    let wanted_columns = layers
        .len()
        .checked_mul(cols)
        .ok_or_else(|| Error::Inconsistent { what: "the Engram column count overflows".into() })?;
    if head_vocab_sizes.len() != wanted_columns || head_offsets.len() != wanted_columns {
        return Err(Error::Inconsistent {
            what: format!(
                "{} has {} and {} has {} entries for {} layers x {cols} columns",
                keys.name("ple.head_vocab_sizes"),
                head_vocab_sizes.len(),
                keys.name("ple.head_offsets"),
                head_offsets.len(),
                layers.len()
            ),
        });
    }
    let mut total_rows = 0u64;
    for (i, (&offset, &vocab)) in head_offsets.iter().zip(&head_vocab_sizes).enumerate() {
        if vocab < 2 {
            return Err(Error::Inconsistent {
                what: format!(
                    "{}[{i}] is {vocab}, it must be at least 2",
                    keys.name("ple.head_vocab_sizes")
                ),
            });
        }
        if offset != total_rows {
            return Err(Error::Inconsistent {
                what: format!(
                    "{}[{i}] is {offset}, but the sum of the vocabularies before it is {total_rows}",
                    keys.name("ple.head_offsets")
                ),
            });
        }
        let end = offset.checked_add(vocab).ok_or_else(|| Error::Inconsistent {
            what: format!("the Engram table row count overflows at head {i}"),
        })?;
        if end > i32::MAX as u64 {
            return Err(Error::Inconsistent {
                what: format!(
                    "the Engram table's head {i} ends at row {end}, beyond the 32-bit row count {}",
                    i32::MAX
                ),
            });
        }
        total_rows = end;
    }

    let vocab_size = keys.uint("engram.vocab_size")?;
    let compressed_vocab_size = keys.uint("engram.compressed_vocab_size")?;
    if compressed_vocab_size > u32::MAX as usize {
        let problem = format!("is {compressed_vocab_size}, more than a 32-bit token id");
        return Err(keys.bad("engram.compressed_vocab_size", problem).into());
    }
    let pad_token_id = keys.uint0("engram.pad_token_id")?;
    if pad_token_id >= n_vocab {
        return Err(Error::Inconsistent {
            what: format!(
                "engram.pad_token_id {pad_token_id} is outside the vocabulary of {n_vocab}"
            ),
        });
    }
    let raw_map = keys.required_uints("engram.token_map")?;
    if raw_map.len() != n_vocab {
        return Err(Error::Inconsistent {
            what: format!(
                "engram.token_map has {} entries for a vocabulary of {n_vocab}",
                raw_map.len()
            ),
        });
    }
    let mut token_map = Vec::with_capacity(n_vocab);
    for (i, &value) in raw_map.iter().enumerate() {
        let id = u32::try_from(value).map_err(|_| Error::Inconsistent {
            what: format!("engram.token_map holds {value}, which is not a compressed token id"),
        })?;
        if id as usize >= compressed_vocab_size {
            return Err(Error::Inconsistent {
                what: format!(
                    "engram.token_map[{i}] is {id}, beyond engram.compressed_vocab_size \
                     {compressed_vocab_size}"
                ),
            });
        }
        token_map.push(id);
    }
    let pad_token = token_map[pad_token_id];
    Ok(Engram {
        layers,
        ngram_size,
        heads_per_ngram,
        row_dim,
        multipliers,
        head_vocab_sizes,
        head_offsets,
        token_map,
        vocab_size,
        compressed_vocab_size: compressed_vocab_size as u32,
        pad_token_id,
        pad_token,
        table_rows: total_rows,
    })
}

/// Reads the DSpark description from the model's metadata.
fn dspark(keys: &Keys<'_>, n_layer: usize, n_vocab: usize) -> Result<Dspark> {
    let block_size = size(keys, "dspark.block_size")?;
    let noise_token = keys.uint0("dspark.noise_token_id")?;
    if noise_token >= n_vocab {
        return Err(Error::Inconsistent {
            what: format!(
                "dspark.noise_token_id {noise_token} is outside the vocabulary of {n_vocab}"
            ),
        });
    }
    let noise_token_id = u32::try_from(noise_token).map_err(|_| {
        Error::File(keys.bad("dspark.noise_token_id", format!("is {noise_token}, not a token id")))
    })?;
    let raw_targets = keys.required_uints("dspark.target_layers")?;
    if raw_targets.is_empty() {
        return Err(Error::Inconsistent { what: "dspark.target_layers has no entries".into() });
    }
    for &value in &raw_targets {
        if value >= n_layer as u64 {
            return Err(Error::Inconsistent {
                what: format!(
                    "{} names layer {value}, beyond {n_layer}",
                    keys.name("dspark.target_layers")
                ),
            });
        }
    }
    let target_layers: Vec<usize> = raw_targets.iter().map(|&v| v as usize).collect();
    if target_layers.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Inconsistent {
            what: format!("{} must be strictly increasing", keys.name("dspark.target_layers")),
        });
    }
    let markov_rank = size(keys, "dspark.markov_rank")?;
    let expert_count = size(keys, "dspark.expert_count")?;
    let expert_used_count = size(keys, "dspark.expert_used_count")?;
    if expert_used_count > expert_count {
        return Err(Error::Inconsistent {
            what: format!(
                "dspark.expert_used_count {expert_used_count} is more than dspark.expert_count \
                 {expert_count}"
            ),
        });
    }
    Ok(Dspark {
        block_size,
        noise_token_id,
        target_layers,
        markov_rank,
        expert_count,
        expert_used_count,
    })
}
