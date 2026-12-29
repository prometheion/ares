//! The description of a DeepSeek-V4.1-Flash DSpark drafter: its own `dflash`
//! file and the checks against the main `deepseek41` model's description.

use ares_gguf::Gguf;

use crate::deepseek41::config::Config as MainConfig;
use crate::deepseek41::error::{Error, Result};
use crate::files::{FileError, Keys, MAX_BLOCKS};

/// The architecture name in `general.architecture` of a drafter file.
pub const ARCHITECTURE: &str = crate::dflash::ARCHITECTURE;

/// Every `dflash.*` metadata key that a DSpark drafter file may hold.
const KNOWN_KEYS: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "rope.dimension_count",
    "rope.freq_base",
    "attention.layer_norm_rms_epsilon",
    "attention.q_lora_rank",
    "attention.sliding_window",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_weights_scale",
    "expert_weights_norm",
    "expert_gating_func",
    "swiglu_clamp_exp",
    "swiglu_clamp_shexp",
    "attention.output_group_count",
    "attention.output_lora_rank",
    "attention.compress_ratios",
    "hyper_connection.count",
    "hyper_connection.sinkhorn_iterations",
    "hyper_connection.epsilon",
    "hyper_connection.single_pass",
    "block_size",
    "target_layers",
    "sample_from_anchor",
    "has_confidence_head",
];

/// The hyper-connection geometry of a DSpark block.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperConnection {
    /// Residual streams (`hyper_connection.count`).
    pub count: usize,
    /// Sinkhorn iterations (`hyper_connection.sinkhorn_iterations`).
    pub sinkhorn_iterations: usize,
    /// Epsilon of the Sinkhorn and RMS norms (`hyper_connection.epsilon`).
    pub epsilon: f32,
    /// Whether the last FFN pre-mix collapses the streams, with no learned
    /// head (`hyper_connection.single_pass`).
    pub single_pass: bool,
}

/// The mixture of experts of every DSpark block.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts per block (`expert_count`).
    pub count: usize,
    /// Routed experts a draft row uses (`expert_used_count`).
    pub used: usize,
    /// Inner width of an expert (`expert_feed_forward_length`).
    pub ff: usize,
    /// Shared experts per block (`expert_shared_count`).
    pub shared: usize,
    /// Scale of the routed weights (`expert_weights_scale`).
    pub weights_scale: f32,
    /// Whether the routed weights are normalised (`expert_weights_norm`).
    pub weights_norm: bool,
    /// The router's scoring (`expert_gating_func`; 4 is sqrtsoftplus).
    pub gating_func: u64,
}

/// The DSpark drafter's geometry, read from its own file.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Drafting layers (`dflash.block_count`).
    pub n_layer: usize,
    /// Width of the target model and of the drafter (`dflash.embedding_length`).
    pub n_embd: usize,
    /// Expert inner width (`dflash.feed_forward_length`).
    pub n_ff: usize,
    /// Query heads (`dflash.attention.head_count`).
    pub n_head: usize,
    /// Shared key/value heads (`dflash.attention.head_count_kv`); always one.
    pub n_head_kv: usize,
    /// Width of a head (`dflash.attention.key_length`).
    pub head_dim: usize,
    /// Rotated values of a head (`dflash.rope.dimension_count`).
    pub rope_dim: usize,
    /// Base of the rotary embedding (`dflash.rope.freq_base`).
    pub rope_base: f32,
    /// Epsilon of the RMS norms (`dflash.attention.layer_norm_rms_epsilon`).
    pub eps: f32,
    /// Rank of the query projection (`dflash.attention.q_lora_rank`).
    pub q_lora_rank: usize,
    /// Output groups (`dflash.attention.output_group_count`).
    pub output_groups: usize,
    /// Rank of each output group (`dflash.attention.output_lora_rank`).
    pub output_lora_rank: usize,
    /// Sliding-window cells of the main-KV ring (`dflash.attention.sliding_window`).
    pub window: usize,
    /// Rows of one draft block (`dflash.block_size`).
    pub block: usize,
    /// Main-model layers whose taps the drafter reads (`dflash.target_layers`).
    pub target_layers: Vec<u32>,
    /// The noise token that fills the rows after the newest one
    /// (`tokenizer.ggml.mask_token_id`).
    pub noise_token: u32,
    /// Tokens of the model's vocabulary (`tokenizer.ggml.tokens`).
    pub n_vocab: usize,
    /// The mixture of experts.
    pub experts: Experts,
    /// The hyper-connections.
    pub hc: HyperConnection,
    /// SwiGLU clamp of the routed experts per block (`swiglu_clamp_exp`).
    pub clamp_exp: Vec<f32>,
    /// SwiGLU clamp of the shared expert per block (`swiglu_clamp_shexp`).
    pub clamp_shexp: Vec<f32>,
    /// Whether the block starts from the anchor token (`sample_from_anchor`).
    pub sample_from_anchor: bool,
    /// Whether the confidence head is present (`has_confidence_head`).
    pub has_confidence_head: bool,
    /// Rank of the Markov head, from `markov_w1.weight`.
    pub markov_rank: usize,
}

impl Config {
    /// Reads the description from the drafter's own `dflash` file.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(KNOWN_KEYS, "the DSpark drafter")?;

        let n_layer = keys.uint("block_count")?;
        if n_layer > MAX_BLOCKS {
            return Err(keys
                .bad("block_count", format!("is {n_layer}, more than {MAX_BLOCKS}"))
                .into());
        }
        let n_embd = keys.uint("embedding_length")?;
        let n_ff = keys.uint("feed_forward_length")?;
        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        if n_head_kv != 1 {
            return Err(inconsistent(format!(
                "{} is {n_head_kv}; a DSpark drafter shares one key/value head",
                keys.name("attention.head_count_kv")
            )));
        }
        let head_dim = keys.uint("attention.key_length")?;
        let value_dim = keys.uint("attention.value_length")?;
        if value_dim != head_dim {
            return Err(inconsistent(format!(
                "{} is {value_dim}, different from key length {head_dim}",
                keys.name("attention.value_length")
            )));
        }
        let rope_dim = keys.uint("rope.dimension_count")?;
        if rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(inconsistent(format!(
                "{} is {rope_dim} of a {head_dim}-value head",
                keys.name("rope.dimension_count")
            )));
        }
        let rope_base = keys.float("rope.freq_base")?;
        let eps = keys.float("attention.layer_norm_rms_epsilon")?;
        let q_lora_rank = keys.uint("attention.q_lora_rank")?;
        let output_groups = keys.uint("attention.output_group_count")?;
        let output_lora_rank = keys.uint("attention.output_lora_rank")?;
        if !n_head.is_multiple_of(output_groups) {
            return Err(inconsistent(format!(
                "{} is {n_head}, not a multiple of output groups {output_groups}",
                keys.name("attention.head_count")
            )));
        }
        let window = keys.uint("attention.sliding_window")?;
        let block = keys.uint("block_size")?;
        if block > crate::dflash::config::MAX_BLOCK {
            return Err(keys
                .bad(
                    "block_size",
                    format!("is {block}, more than {}", crate::dflash::config::MAX_BLOCK),
                )
                .into());
        }

        let expert_count = keys.uint("expert_count")?;
        let expert_used = keys.uint("expert_used_count")?;
        if expert_used > expert_count {
            return Err(inconsistent(format!(
                "{} is {expert_used}, more than {} {expert_count}",
                keys.name("expert_used_count"),
                keys.name("expert_count")
            )));
        }
        let expert_ff = keys.uint("expert_feed_forward_length")?;
        let expert_shared = keys.uint("expert_shared_count")?;
        if expert_shared != 1 {
            return Err(inconsistent(format!(
                "{} is {expert_shared}; this reference runs one shared expert",
                keys.name("expert_shared_count")
            )));
        }
        let weights_scale = keys.float("expert_weights_scale")?;
        let weights_norm = keys
            .value("expert_weights_norm")?
            .as_bool()
            .ok_or_else(|| keys.bad("expert_weights_norm", "is not a boolean"))?;
        if !weights_norm {
            return Err(inconsistent(format!(
                "{} is false; this reference normalises expert weights",
                keys.name("expert_weights_norm")
            )));
        }
        let gating_func = keys
            .value("expert_gating_func")?
            .as_u64()
            .ok_or_else(|| keys.bad("expert_gating_func", "is not a count"))?;
        if gating_func != 4 {
            return Err(inconsistent(format!(
                "{} is {gating_func}; a DSpark drafter uses sqrtsoftplus (4)",
                keys.name("expert_gating_func")
            )));
        }
        let clamp_exp = keys.required_floats("swiglu_clamp_exp")?;
        let clamp_shexp = keys.required_floats("swiglu_clamp_shexp")?;
        if clamp_exp.len() != n_layer || clamp_shexp.len() != n_layer {
            return Err(inconsistent(format!(
                "{} and {} need one value per block ({n_layer})",
                keys.name("swiglu_clamp_exp"),
                keys.name("swiglu_clamp_shexp")
            )));
        }
        if clamp_exp.iter().chain(&clamp_shexp).any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(inconsistent(format!(
                "{} and {} must be positive and finite",
                keys.name("swiglu_clamp_exp"),
                keys.name("swiglu_clamp_shexp")
            )));
        }

        let ratios = keys.required_uints("attention.compress_ratios")?;
        if ratios.len() < n_layer || ratios[..n_layer].iter().any(|&r| r != 0) {
            return Err(inconsistent(format!(
                "{} has compressed attention beyond the window, which a DSpark block does not",
                keys.name("attention.compress_ratios")
            )));
        }

        let hc_count = keys.uint("hyper_connection.count")?;
        let sinkhorn_iterations = keys.uint("hyper_connection.sinkhorn_iterations")?;
        let hc_epsilon = keys.float("hyper_connection.epsilon")?;
        let single_pass = keys
            .value("hyper_connection.single_pass")?
            .as_bool()
            .ok_or_else(|| keys.bad("hyper_connection.single_pass", "is not a boolean"))?;
        if !single_pass {
            return Err(inconsistent(format!(
                "{} is false; DSpark blocks use the single-pass collapse",
                keys.name("hyper_connection.single_pass")
            )));
        }
        let sample_from_anchor = keys
            .value("sample_from_anchor")?
            .as_bool()
            .ok_or_else(|| keys.bad("sample_from_anchor", "is not a boolean"))?;
        if !sample_from_anchor {
            return Err(inconsistent(format!(
                "{} is false; a DSpark drafter samples from the anchor",
                keys.name("sample_from_anchor")
            )));
        }
        let has_confidence_head = keys
            .value("has_confidence_head")?
            .as_bool()
            .ok_or_else(|| keys.bad("has_confidence_head", "is not a boolean"))?;
        if !has_confidence_head {
            return Err(inconsistent(format!(
                "{} is false; a DSpark drafter has its confidence head",
                keys.name("has_confidence_head")
            )));
        }

        let raw_targets = keys.required_uints("target_layers")?;
        if raw_targets.is_empty() {
            return Err(inconsistent(format!("{} has no entries", keys.name("target_layers"))));
        }
        let target_layers: Vec<u32> = raw_targets
            .iter()
            .map(|&v| {
                u32::try_from(v)
                    .map_err(|_| Error::File(keys.bad("target_layers", format!("holds {v}"))))
            })
            .collect::<Result<_>>()?;
        if target_layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err(inconsistent(format!(
                "{} must be strictly increasing",
                keys.name("target_layers")
            )));
        }

        let tokenizer = Keys::under(gguf, "tokenizer.ggml");
        let noise_token = tokenizer.uint0("mask_token_id")?;
        let n_vocab = tokenizer
            .value("tokens")?
            .as_array()
            .map(|a| a.len() as usize)
            .ok_or_else(|| tokenizer.bad("tokens", "is not a list of tokens"))?;
        if noise_token >= n_vocab {
            return Err(inconsistent(format!(
                "{} {noise_token} is outside the vocabulary of {n_vocab}",
                tokenizer.name("mask_token_id")
            )));
        }
        let noise_token = u32::try_from(noise_token).map_err(|_| {
            Error::File(tokenizer.bad("mask_token_id", format!("is {noise_token}, not a token id")))
        })?;

        let markov = gguf.tensor("markov_w1.weight").ok_or_else(|| {
            Error::File(FileError::MissingTensor { name: "markov_w1.weight".into() })
        })?;
        let markov_rank = markov
            .dims
            .as_slice()
            .first()
            .and_then(|&d| usize::try_from(d).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| Error::Inconsistent {
                what: "markov_w1.weight has no positive row width".into(),
            })?;

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_base,
            eps,
            q_lora_rank,
            output_groups,
            output_lora_rank,
            window,
            block,
            target_layers,
            noise_token,
            n_vocab,
            experts: Experts {
                count: expert_count,
                used: expert_used,
                ff: expert_ff,
                shared: expert_shared,
                weights_scale,
                weights_norm,
                gating_func,
            },
            hc: HyperConnection {
                count: hc_count,
                sinkhorn_iterations,
                epsilon: hc_epsilon,
                single_pass,
            },
            clamp_exp,
            clamp_shexp,
            sample_from_anchor,
            has_confidence_head,
            markov_rank,
        })
    }

    /// Checks that this drafter matches the main model's description and the
    /// DSpark geometry the main file records in `deepseek41.dspark.*`.
    pub fn check_main(&self, main: &MainConfig) -> Result<()> {
        let Some(d) = &main.dspark else {
            return Err(inconsistent(
                "the main model has no deepseek41.dspark description for this drafter".into(),
            ));
        };
        let same = |what: &str, drafter: String, model: String| -> Result<()> {
            if drafter == model {
                Ok(())
            } else {
                Err(inconsistent(format!(
                    "{what} is {drafter} in the drafter, {model} in the main model"
                )))
            }
        };
        same("width", self.n_embd.to_string(), main.n_embd.to_string())?;
        same("vocabulary", self.n_vocab.to_string(), main.n_vocab.to_string())?;
        same("query heads", self.n_head.to_string(), main.attention.n_head.to_string())?;
        same("key/value heads", self.n_head_kv.to_string(), main.attention.n_head_kv.to_string())?;
        same("head width", self.head_dim.to_string(), main.attention.head_dim.to_string())?;
        same("rotary width", self.rope_dim.to_string(), main.attention.rope_dim.to_string())?;
        same(
            "rotary base",
            format!("{:?}", self.rope_base),
            format!("{:?}", main.attention.rope_freq_base),
        )?;
        same("rms epsilon", format!("{:?}", self.eps), format!("{:?}", main.rms_eps))?;
        same("query rank", self.q_lora_rank.to_string(), main.attention.q_lora_rank.to_string())?;
        same(
            "output groups",
            self.output_groups.to_string(),
            main.attention.output_groups.to_string(),
        )?;
        same(
            "output rank",
            self.output_lora_rank.to_string(),
            main.attention.output_lora_rank.to_string(),
        )?;
        same("sliding window", self.window.to_string(), main.attention.sliding_window.to_string())?;
        same("expert width", self.n_ff.to_string(), main.experts.ff.to_string())?;
        same(
            "expert weight scale",
            format!("{:?}", self.experts.weights_scale),
            format!("{:?}", main.experts.weights_scale),
        )?;
        same("shared experts", self.experts.shared.to_string(), main.experts.shared.to_string())?;
        same(
            "hyper-connection count",
            self.hc.count.to_string(),
            main.hyper_connection.count.to_string(),
        )?;
        same(
            "sinkhorn iterations",
            self.hc.sinkhorn_iterations.to_string(),
            main.hyper_connection.sinkhorn_iterations.to_string(),
        )?;
        same(
            "hyper-connection epsilon",
            format!("{:?}", self.hc.epsilon),
            format!("{:?}", main.hyper_connection.epsilon),
        )?;
        same("block size", self.block.to_string(), d.block_size.to_string())?;
        same("noise token", self.noise_token.to_string(), d.noise_token_id.to_string())?;
        same(
            "target layers",
            format!("{:?}", self.target_layers),
            format!("{:?}", d.target_layers.iter().map(|&l| l as u32).collect::<Vec<_>>()),
        )?;
        same("Markov rank", self.markov_rank.to_string(), d.markov_rank.to_string())?;
        same("expert count", self.experts.count.to_string(), d.expert_count.to_string())?;
        same("expert used", self.experts.used.to_string(), d.expert_used_count.to_string())?;
        if let Some(&layer) = self.target_layers.iter().find(|&&l| l as usize >= main.n_layer) {
            return Err(inconsistent(format!(
                "the drafter reads layer {layer} of a main model with {} layers",
                main.n_layer
            )));
        }
        Ok(())
    }
}

fn inconsistent(what: String) -> Error {
    Error::Inconsistent { what }
}
