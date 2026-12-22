//! The configuration of a `deepseek41` model, read from the metadata of its
//! GGUF file.
//!
//! Parsing is strict: every key the architecture needs is present, a key under
//! `deepseek41.` that the implementation does not know is an error, and the
//! values must describe a model that the reference can run.

use ares_gguf::Gguf;

use crate::deepseek41::error::{Error, Result};
use crate::files::{Keys, MAX_BLOCKS, vocabulary};

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "deepseek41";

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
    /// The factor of the yarn scaling (`rope.scaling.factor`).
    pub factor: f32,
    /// The context the model was trained on before scaling
    /// (`rope.scaling.original_context_length`).
    pub original_context: usize,
    /// The fast and slow correction boundaries (`rope.scaling.yarn_beta_fast`,
    /// `rope.scaling.yarn_beta_slow`).
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// The indexer that picks the compressed cells an attention row reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Indexer {
    /// Indexer query heads (`attention.indexer.head_count`).
    pub n_head: usize,
    /// Width of an indexer query and key (`attention.indexer.key_length`).
    pub key_dim: usize,
    /// Compressed cells selected per row (`attention.indexer.top_k`).
    pub top_k: usize,
    /// The layer that draws the candidate blocks used by later indexers
    /// (`attention.indexer.candidate_source_layer`).
    pub candidate_source_layer: usize,
    /// Blocks kept by that layer (`attention.indexer.candidate_top_k_blocks`).
    pub candidate_top_k_blocks: usize,
    /// Compressed cells per candidate block
    /// (`attention.indexer.candidate_block_size`).
    pub candidate_block_size: usize,
    /// Every layer whose indexer queries are computed
    /// (`attention.indexer.source_layers`).
    pub source_layers: Vec<usize>,
}

/// The attention part of a layer.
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
    /// The number of leading values of a head rotated by RoPE
    /// (`rope.dimension_count`).
    pub rope_dim: usize,
    /// The rank of the query projection (`attention.q_lora_rank`).
    pub q_lora_rank: usize,
    /// The number of output groups (`attention.output_group_count`).
    pub output_groups: usize,
    /// The rank of each output group (`attention.output_lora_rank`).
    pub output_lora_rank: usize,
    /// The sliding window in cells (`attention.sliding_window`).
    pub sliding_window: usize,
    /// The Rotary base of the uncompressed layers (`rope.freq_base`).
    pub rope_freq_base: f32,
    /// The Rotary base of the compressed layers
    /// (`attention.compress_rope_freq_base`).
    pub compress_rope_freq_base: f32,
    /// The yarn scaling shared by both kinds of layer.
    pub rope_scaling: RopeScaling,
    /// Per layer its compression ratio (`attention.compress_ratios`): 0 for a
    /// sliding-window-only layer, 1 or 2 for a layer with compressed K/V.
    pub compress_ratios: Vec<usize>,
    /// The source layers that own compressed K/V
    /// (`attention.kv_source_layers`).
    pub kv_source_layers: Vec<usize>,
    /// Per layer the latest source layer at or before it with the same
    /// compression ratio, `None` for a layer without compressed attention.
    pub kv_source_of: Vec<Option<usize>>,
    /// The indexer.
    pub indexer: Indexer,
}

impl Attention {
    /// Whether `layer` is a layer that owns its compressed K/V and indexer
    /// keys.
    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.kv_source_layers.contains(&layer)
    }

    /// Whether `layer` computes indexer queries of its own.
    pub fn is_indexer_source(&self, layer: usize) -> bool {
        self.indexer.source_layers.contains(&layer)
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

/// The mixture of experts of every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts per layer (`expert_count`).
    pub count: usize,
    /// Routed experts a token uses (`expert_used_count`).
    pub used: usize,
    /// Inner width of a routed expert (`expert_feed_forward_length`).
    pub ff: usize,
    /// Shared experts per layer (`expert_shared_count`; this implementation
    /// runs the one shared expert of the model).
    pub shared: usize,
    /// Scale of the routed expert weights (`expert_weights_scale`).
    pub weights_scale: f32,
    /// Whether the routed expert weights are normalised
    /// (`expert_weights_norm`).
    pub weights_norm: bool,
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
    pub primes: Vec<u64>,
    /// The first row of every hash column inside its layer's table
    /// (`ple.head_offsets`, rebased per layer), `layers.len() * cols` values.
    pub offsets: Vec<u64>,
    /// The rows of each layer's table, in `layers` order.
    pub rows_per_layer: Vec<u64>,
    /// The compressed token id of every vocabulary token
    /// (`engram.token_map`), `n_vocab` values.
    pub token_map: Vec<u32>,
    /// The compressed token id used when the window starts before a token
    /// (`engram.pad_token_id`, mapped through `token_map`).
    pub pad_token: u32,
    /// The number of compressed token ids (`engram.compressed_vocab_size`).
    pub compressed_vocab: u32,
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

    /// The total number of rows in the single Engram table.
    pub fn total_rows(&self) -> Option<u64> {
        self.rows_per_layer.iter().try_fold(0u64, |sum, &r| sum.checked_add(r))
    }
}

/// The DSpark drafter's geometry recorded in the model's metadata. The
/// drafter itself is out of scope here; the keys are read so a file that has
/// them is not refused as unknown.
#[derive(Clone, Debug, PartialEq)]
pub struct Dspark {
    /// Tokens in a draft block (`dspark.block_size`).
    pub block_size: usize,
    /// The noise token (`dspark.noise_token_id`).
    pub noise_token: u32,
    /// The trunk layers whose outputs the drafter reads
    /// (`dspark.target_layers`).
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
    /// The number of tokens (`token_embd.weight` rows).
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The epsilon of the RMS norms
    /// (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// The attention geometry.
    pub attention: Attention,
    /// The hyper-connections.
    pub hyper_connection: HyperConnection,
    /// The mixture of experts.
    pub experts: Experts,
    /// Per-layer clamp of the routed experts' gate (`swiglu_clamp_exp`).
    pub swiglu_clamp_exp: Vec<f32>,
    /// Per-layer clamp of the shared expert's gate (`swiglu_clamp_shexp`).
    pub swiglu_clamp_shexp: Vec<f32>,
    /// The hashed n-gram embedding, when the file has one.
    pub engram: Option<Engram>,
    /// The DSpark geometry, when the file records it.
    pub dspark: Option<Dspark>,
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(KNOWN_KEYS, "the deepseek41 architecture")?;
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        let bad = |suffix: &str, problem: String| Error::File(keys.bad(suffix, problem));

        let n_layer = keys.uint("block_count")?;
        if n_layer > MAX_BLOCKS {
            return Err(bad("block_count", format!("is {n_layer}, more than {MAX_BLOCKS}")));
        }
        let n_ctx = keys.uint("context_length")?;
        if n_ctx > u32::MAX as usize {
            return Err(bad("context_length", format!("is {n_ctx}, more than a 32-bit context")));
        }
        let n_embd = keys.uint("embedding_length")?;
        let n_stream = keys.uint("hyper_connection.count")?;
        if n_stream < 2 {
            return Err(bad(
                "hyper_connection.count",
                format!("is {n_stream}, the architecture needs at least 2 streams"),
            ));
        }
        let embedding_out = keys.uint("embedding_length_out")?;
        if embedding_out != n_stream * n_embd {
            return inconsistent(format!(
                "embedding_length_out is {embedding_out}, expected hyper_connection.count ({n_stream}) \
                 times embedding_length ({n_embd})"
            ));
        }
        let sinkhorn_iterations = keys.uint("hyper_connection.sinkhorn_iterations")?;
        let hc_eps = keys.float("hyper_connection.epsilon")?;
        if !hc_eps.is_finite() || hc_eps <= 0.0 {
            return Err(bad(
                "hyper_connection.epsilon",
                format!("is {hc_eps}, it must be positive"),
            ));
        }
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")?;
        let sliding_window = keys.uint("attention.sliding_window")?;

        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        if n_head_kv != 1 {
            return inconsistent(format!(
                "attention.head_count_kv is {n_head_kv}; the model has one shared key/value row"
            ));
        }
        let head_dim = keys.uint("attention.key_length")?;
        let value_length = keys.uint("attention.value_length")?;
        if value_length != head_dim {
            return inconsistent(format!(
                "attention.key_length is {head_dim} but attention.value_length is {value_length}"
            ));
        }
        let rope_dim = keys.uint("rope.dimension_count")?;
        if !rope_dim.is_multiple_of(2) || rope_dim == 0 || rope_dim > head_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} must be even and at most the head width {head_dim}"
            ));
        }
        let q_lora_rank = keys.uint("attention.q_lora_rank")?;
        let output_groups = keys.uint("attention.output_group_count")?;
        let output_lora_rank = keys.uint("attention.output_lora_rank")?;
        if !(n_head * head_dim).is_multiple_of(output_groups) {
            return inconsistent(format!(
                "{n_head} heads of {head_dim} values cannot be split into {output_groups} equal output groups"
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
            .ok_or_else(|| bad("rope.scaling.type", "is not a string".into()))?;
        if scaling_type != "yarn" {
            return inconsistent(format!(
                "rope.scaling.type is {scaling_type:?}, expected \"yarn\""
            ));
        }
        let rope_scaling = RopeScaling {
            factor: keys.float("rope.scaling.factor")?,
            original_context: keys.uint("rope.scaling.original_context_length")?,
            beta_fast: keys.float("rope.scaling.yarn_beta_fast")?,
            beta_slow: keys.float("rope.scaling.yarn_beta_slow")?,
        };
        let rope_freq_base = keys.float("rope.freq_base")?;
        let compress_rope_freq_base = keys.float("attention.compress_rope_freq_base")?;

        let indexer_key_dim = keys.uint("attention.indexer.key_length")?;
        if rope_dim > indexer_key_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} is more than the indexer key width {indexer_key_dim}"
            ));
        }
        let indexer = Indexer {
            n_head: keys.uint("attention.indexer.head_count")?,
            key_dim: indexer_key_dim,
            top_k: keys.uint("attention.indexer.top_k")?,
            candidate_source_layer: keys.uint0("attention.indexer.candidate_source_layer")?,
            candidate_top_k_blocks: keys.uint("attention.indexer.candidate_top_k_blocks")?,
            candidate_block_size: keys.uint("attention.indexer.candidate_block_size")?,
            source_layers: keys
                .required_uints("attention.indexer.source_layers")?
                .into_iter()
                .map(|n| n as usize)
                .collect(),
        };

        let raw_ratios = keys.required_uints("attention.compress_ratios")?;
        if raw_ratios.len() < n_layer {
            return Err(bad(
                "attention.compress_ratios",
                format!("has {} entries for {n_layer} blocks", raw_ratios.len()),
            ));
        }
        for (i, &ratio) in raw_ratios.iter().enumerate() {
            if ratio > 2 {
                return inconsistent(format!(
                    "attention.compress_ratios[{i}] is {ratio}; this implementation knows 0, 1 and 2"
                ));
            }
            if i >= n_layer && ratio != 0 {
                return inconsistent(format!(
                    "attention.compress_ratios[{i}] is {ratio} beyond block_count {n_layer}; the DSpark \
                     blocks have no compressed attention"
                ));
            }
        }
        let compress_ratios: Vec<usize> =
            raw_ratios[..n_layer].iter().map(|&r| r as usize).collect();

        let kv_source_layers: Vec<usize> = keys
            .required_uints("attention.kv_source_layers")?
            .into_iter()
            .map(|n| n as usize)
            .collect();
        if kv_source_layers.windows(2).any(|w| w[0] >= w[1]) {
            return inconsistent("attention.kv_source_layers must be strictly increasing".into());
        }
        if let Some(&src) = kv_source_layers.iter().find(|&&l| l >= n_layer) {
            return inconsistent(format!(
                "attention.kv_source_layers names layer {src}, beyond {n_layer}"
            ));
        }
        for &src in &kv_source_layers {
            if compress_ratios[src] == 0 {
                return inconsistent(format!(
                    "attention.kv_source_layers names layer {src}, which has compression ratio 0"
                ));
            }
        }
        let any_compressed = compress_ratios.iter().any(|&r| r > 0);
        if any_compressed && kv_source_layers.is_empty() {
            return inconsistent(
                "the model has compressed layers but attention.kv_source_layers is empty".into(),
            );
        }
        let mut kv_source_of = vec![None; n_layer];
        let mut latest: Option<usize> = None;
        for layer in 0..n_layer {
            if kv_source_layers.contains(&layer) {
                latest = Some(layer);
            }
            if compress_ratios[layer] > 0 {
                let Some(src) = latest else {
                    return inconsistent(format!(
                        "layer {layer} has compression ratio {} before any source layer",
                        compress_ratios[layer]
                    ));
                };
                if compress_ratios[src] != compress_ratios[layer] {
                    return inconsistent(format!(
                        "layer {layer} has compression ratio {}, but its source layer {src} has {}",
                        compress_ratios[layer], compress_ratios[src]
                    ));
                }
                kv_source_of[layer] = Some(src);
            }
        }

        if indexer.source_layers.windows(2).any(|w| w[0] >= w[1]) {
            return inconsistent(
                "attention.indexer.source_layers must be strictly increasing".into(),
            );
        }
        for &layer in &indexer.source_layers {
            if layer >= n_layer {
                return inconsistent(format!(
                    "attention.indexer.source_layers names layer {layer}, beyond {n_layer}"
                ));
            }
            if compress_ratios[layer] == 0 {
                return inconsistent(format!(
                    "attention.indexer.source_layers names layer {layer}, which has compression ratio 0"
                ));
            }
        }
        for &src in &kv_source_layers {
            if !indexer.source_layers.contains(&src) {
                return inconsistent(format!(
                    "attention.kv_source_layers names layer {src}, which is not an indexer source layer"
                ));
            }
        }
        let cand = indexer.candidate_source_layer;
        if cand >= n_layer {
            return inconsistent(format!(
                "attention.indexer.candidate_source_layer is {cand}, beyond {n_layer}"
            ));
        }
        if !indexer.source_layers.contains(&cand) {
            return inconsistent(format!(
                "attention.indexer.candidate_source_layer is {cand}, which is not an indexer source layer"
            ));
        }
        let cand_ratio = compress_ratios[cand];
        if cand_ratio == 0 {
            return inconsistent(format!(
                "attention.indexer.candidate_source_layer is {cand}, which has compression ratio 0"
            ));
        }
        for (layer, &ratio) in compress_ratios.iter().enumerate().skip(cand) {
            if ratio != cand_ratio {
                return inconsistent(format!(
                    "layer {layer} has compression ratio {ratio}, but the candidate source layer {cand} has \
                     {cand_ratio}; the candidate mask is shared across one ratio"
                ));
            }
        }
        if let Some(&layer) = indexer.source_layers.iter().find(|&&l| l > cand)
            && compress_ratios[layer] != cand_ratio
        {
            return inconsistent(format!(
                "indexer source layer {layer} has compression ratio {}, while the candidate source layer \
                 {cand} has {cand_ratio}",
                compress_ratios[layer]
            ));
        }

        let experts = Experts {
            count: keys.uint("expert_count")?,
            used: keys.uint("expert_used_count")?,
            ff: keys.uint("expert_feed_forward_length")?,
            shared: keys.uint("expert_shared_count")?,
            weights_scale: keys.float("expert_weights_scale")?,
            weights_norm: keys
                .value("expert_weights_norm")?
                .as_bool()
                .ok_or_else(|| bad("expert_weights_norm", "is not a boolean".into()))?,
        };
        if experts.shared != 1 {
            return inconsistent(format!(
                "expert_shared_count is {}; this implementation runs one shared expert",
                experts.shared
            ));
        }
        if experts.used > experts.count {
            return inconsistent(format!(
                "expert_used_count {} is more than expert_count {}",
                experts.used, experts.count
            ));
        }
        if !experts.weights_norm {
            return inconsistent(
                "expert_weights_norm is false; this implementation normalises the router weights"
                    .into(),
            );
        }
        let gating_func = keys
            .value("expert_gating_func")?
            .as_u64()
            .ok_or_else(|| bad("expert_gating_func", "is not an integer".into()))?;
        if gating_func != 4 {
            return inconsistent(format!(
                "expert_gating_func is {gating_func}; this implementation runs sqrt(softplus) (4)"
            ));
        }
        let swiglu_clamp_exp = keys.required_floats("swiglu_clamp_exp")?;
        let swiglu_clamp_shexp = keys.required_floats("swiglu_clamp_shexp")?;
        if swiglu_clamp_exp.len() != n_layer || swiglu_clamp_shexp.len() != n_layer {
            return inconsistent(format!(
                "swiglu_clamp_exp has {} and swiglu_clamp_shexp has {} entries for {n_layer} blocks",
                swiglu_clamp_exp.len(),
                swiglu_clamp_shexp.len()
            ));
        }
        for (which, values) in
            [("swiglu_clamp_exp", &swiglu_clamp_exp), ("swiglu_clamp_shexp", &swiglu_clamp_shexp)]
        {
            for (layer, &v) in values.iter().enumerate() {
                if !v.is_finite() || v <= 0.0 {
                    return inconsistent(format!(
                        "{which}[{layer}] is {v}, it must be positive and finite"
                    ));
                }
            }
        }
        if let Some(layer) =
            (0..n_layer).find(|&l| (swiglu_clamp_shexp[l] - swiglu_clamp_exp[l]).abs() > 1e-6)
        {
            return inconsistent(format!(
                "swiglu_clamp_shexp[{layer}] is {} but swiglu_clamp_exp[{layer}] is {}; this \
                 implementation runs one SwiGLU clamp per layer",
                swiglu_clamp_shexp[layer], swiglu_clamp_exp[layer]
            ));
        }
        let group_cols = (n_head * head_dim) / output_groups;
        if !group_cols.is_multiple_of(32)
            || !indexer_key_dim.is_multiple_of(32)
            || !head_dim.is_multiple_of(32)
        {
            return inconsistent(format!(
                "the attention geometry (head_dim {head_dim}, output group width {group_cols}, indexer key \
                 width {indexer_key_dim}) must be multiples of the 32-value activation block"
            ));
        }
        let hash_layer_count = keys.uint0("hash_layer_count")?;
        if hash_layer_count != 0 {
            return inconsistent(format!(
                "hash_layer_count is {hash_layer_count}; this implementation runs only the routed mixture"
            ));
        }

        let n_vocab = vocabulary(gguf, n_embd)?;
        let engram = Self::engram(&keys, n_layer, n_vocab)?;
        let dspark = Self::dspark(&keys, n_layer, n_vocab)?;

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
                compress_rope_freq_base,
                rope_scaling,
                compress_ratios,
                kv_source_layers,
                kv_source_of,
                indexer,
            },
            hyper_connection: HyperConnection {
                count: n_stream,
                sinkhorn_iterations,
                epsilon: hc_eps,
            },
            experts,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            engram,
            dspark,
        })
    }

    fn engram(keys: &Keys<'_>, n_layer: usize, n_vocab: usize) -> Result<Option<Engram>> {
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        if keys.get("ple.layers").is_none() && keys.get("engram.token_map").is_none() {
            return Ok(None);
        }
        let layers: Vec<usize> =
            keys.required_uints("ple.layers")?.into_iter().map(|n| n as usize).collect();
        if layers.is_empty() {
            return Err(Error::File(keys.bad("ple.layers", "has no entries")));
        }
        if layers.windows(2).any(|w| w[0] >= w[1]) {
            return inconsistent("ple.layers must be strictly increasing".into());
        }
        if let Some(&layer) = layers.iter().find(|&&l| l >= n_layer) {
            return inconsistent(format!("ple.layers names layer {layer}, beyond {n_layer}"));
        }
        let ngram_size = keys.uint("ple.ngram_size")?;
        if ngram_size < 2 {
            return inconsistent(format!("ple.ngram_size is {ngram_size}, it must be at least 2"));
        }
        let heads_per_ngram = keys.uint("ple.heads_per_ngram")?;
        let row_dim = keys.uint("embedding_length_per_layer_input")?;
        let cols = (ngram_size - 1) * heads_per_ngram;
        let multipliers: Vec<u64> = keys.required_uints("ple.layer_multipliers")?;
        if multipliers.len() != layers.len() * ngram_size {
            return inconsistent(format!(
                "ple.layer_multipliers has {} entries for {} layers of {ngram_size}-grams",
                multipliers.len(),
                layers.len()
            ));
        }
        let head_offsets = keys.required_uints("ple.head_offsets")?;
        let head_vocab_sizes = keys.required_uints("ple.head_vocab_sizes")?;
        if head_offsets.len() != layers.len() * cols
            || head_vocab_sizes.len() != layers.len() * cols
        {
            return inconsistent(format!(
                "ple.head_offsets has {} and ple.head_vocab_sizes has {} entries for {} layers x {cols} columns",
                head_offsets.len(),
                head_vocab_sizes.len(),
                layers.len()
            ));
        }
        let mut offsets = Vec::with_capacity(layers.len() * cols);
        let mut primes = Vec::with_capacity(layers.len() * cols);
        let mut rows_per_layer = Vec::with_capacity(layers.len());
        for l in 0..layers.len() {
            let o = &head_offsets[l * cols..(l + 1) * cols];
            let s = &head_vocab_sizes[l * cols..(l + 1) * cols];
            if o.windows(2).any(|w| w[0] > w[1]) {
                return inconsistent(format!(
                    "ple.head_offsets is not increasing within the table of layer {}",
                    layers[l]
                ));
            }
            let base = o[0];
            let row_count = o[cols - 1]
                .checked_sub(base)
                .and_then(|v| v.checked_add(s[cols - 1]))
                .ok_or_else(|| Error::Inconsistent {
                    what: format!(
                        "the row count of the Engram table of layer {} overflows",
                        layers[l]
                    ),
                })?;
            if row_count == 0 {
                return inconsistent(format!(
                    "the Engram table of layer {} has no rows",
                    layers[l]
                ));
            }
            for j in 0..cols {
                if s[j] == 0 {
                    return inconsistent(format!("ple.head_vocab_sizes[{},{j}] is 0", layers[l]));
                }
                let rel = o[j] - base;
                if rel.checked_add(s[j]).is_none_or(|end| end > row_count) {
                    return inconsistent(format!(
                        "the hash column ({},{j}) reaches row {} beyond the table's {row_count} rows",
                        layers[l],
                        rel.saturating_add(s[j])
                    ));
                }
                offsets.push(rel);
                primes.push(s[j]);
            }
            rows_per_layer.push(row_count);
        }
        let vocab_size = keys.uint("engram.vocab_size")?;
        if vocab_size == 0 {
            return inconsistent("engram.vocab_size is 0".into());
        }
        let compressed_vocab = keys.uint("engram.compressed_vocab_size")?;
        if compressed_vocab == 0 || compressed_vocab > u32::MAX as usize {
            return inconsistent(format!(
                "engram.compressed_vocab_size is {compressed_vocab}, outside 1..={}",
                u32::MAX
            ));
        }
        let pad_token_id = keys.uint0("engram.pad_token_id")?;
        let token_map: Vec<u32> = keys
            .required_uints("engram.token_map")?
            .into_iter()
            .map(|n| {
                u32::try_from(n).map_err(|_| Error::Inconsistent {
                    what: format!("engram.token_map holds {n}, which is not a compressed token id"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if token_map.len() != n_vocab {
            return inconsistent(format!(
                "engram.token_map has {} entries for a vocabulary of {n_vocab}",
                token_map.len()
            ));
        }
        if let Some((i, v)) =
            token_map.iter().copied().enumerate().find(|&(_, v)| v as usize >= compressed_vocab)
        {
            return inconsistent(format!(
                "engram.token_map[{i}] is {v}, beyond engram.compressed_vocab_size {compressed_vocab}"
            ));
        }
        let pad_token = *token_map.get(pad_token_id).ok_or_else(|| Error::Inconsistent {
            what: format!(
                "engram.pad_token_id {pad_token_id} is outside the vocabulary of {n_vocab}"
            ),
        })?;
        Ok(Some(Engram {
            layers,
            ngram_size,
            heads_per_ngram,
            row_dim,
            multipliers,
            primes,
            offsets,
            rows_per_layer,
            token_map,
            pad_token,
            compressed_vocab: compressed_vocab as u32,
        }))
    }

    fn dspark(keys: &Keys<'_>, n_layer: usize, n_vocab: usize) -> Result<Option<Dspark>> {
        let suffix = "dspark.block_size";
        if keys.get(suffix).is_none() {
            return Ok(None);
        }
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        let d = Dspark {
            block_size: keys.uint("dspark.block_size")?,
            noise_token: keys.uint("dspark.noise_token_id")? as u32,
            target_layers: keys
                .required_uints("dspark.target_layers")?
                .into_iter()
                .map(|n| n as usize)
                .collect(),
            markov_rank: keys.uint("dspark.markov_rank")?,
            expert_count: keys.uint("dspark.expert_count")?,
            expert_used_count: keys.uint("dspark.expert_used_count")?,
        };
        if d.noise_token as usize >= n_vocab {
            return inconsistent(format!(
                "dspark.noise_token_id {} is outside the vocabulary of {n_vocab}",
                d.noise_token
            ));
        }
        if d.target_layers.is_empty() || d.target_layers.iter().any(|&l| l >= n_layer) {
            return inconsistent(format!(
                "dspark.target_layers {list:?} must name layers below {n_layer}",
                list = d.target_layers
            ));
        }
        if d.expert_used_count > d.expert_count {
            return inconsistent(format!(
                "dspark.expert_used_count {} is more than dspark.expert_count {}",
                d.expert_used_count, d.expert_count
            ));
        }
        Ok(Some(d))
    }

    /// The width of all residual streams together.
    pub fn wide(&self) -> usize {
        self.hyper_connection.count * self.n_embd
    }
}
