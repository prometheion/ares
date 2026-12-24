//! The shape of a DSpark drafter, read strictly from its `dflash` GGUF file.

use ares_gguf::Gguf;

pub use crate::dflash::ARCHITECTURE;
use crate::dflash::Error;
use crate::dflash::config::{MAX_BLOCK, Result};
use crate::files::{Keys, MAX_BLOCKS};

/// Every `dflash.*` metadata key this DSpark implementation reads. Any other
/// key could change the computation and is refused by name.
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
    pub count: usize,
    pub sinkhorn_iterations: usize,
    pub epsilon: f32,
    pub single_pass: bool,
}

/// The mixture of experts of every DSpark block.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    pub count: usize,
    pub used: usize,
    pub ff: usize,
    pub shared: usize,
    pub weights_scale: f32,
    pub weights_norm: bool,
    pub gating_func: u64,
}

/// The DSpark drafter's geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub q_lora_rank: usize,
    pub output_groups: usize,
    pub output_lora_rank: usize,
    pub window: usize,
    pub block: usize,
    pub target_layers: Vec<u32>,
    pub noise_token: u32,
    pub n_vocab: usize,
    pub experts: Experts,
    pub hc: HyperConnection,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub markov_rank: usize,
}

impl Config {
    /// Reads the drafter's geometry, refusing any key, flag or shape this
    /// DSpark path does not run by name.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        for (key, rest) in keys.suffixes() {
            if !KNOWN_KEYS.contains(&rest) {
                return Err(Error::Variant {
                    what: format!("a DSpark key this implementation does not know ({key})"),
                });
            }
        }
        let n_layer = keys.uint("block_count")?;
        if n_layer == 0 || n_layer > MAX_BLOCKS {
            return Err(keys.bad("block_count", format!("is {n_layer}")).into());
        }
        let n_embd = keys.uint("embedding_length")?;
        let n_ff = keys.uint("feed_forward_length")?;
        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        let head_dim = keys.uint("attention.key_length")?;
        if keys.uint("attention.value_length")? != head_dim {
            return Err(Error::Variant { what: "keys and values of different lengths".into() });
        }
        let rope_dim = keys.uint("rope.dimension_count")?;
        let rope_base = keys.float("rope.freq_base")?;
        let eps = keys.float("attention.layer_norm_rms_epsilon")?;
        let q_lora_rank = keys.uint("attention.q_lora_rank")?;
        let output_groups = keys.uint("attention.output_group_count")?;
        let output_lora_rank = keys.uint("attention.output_lora_rank")?;
        let window = keys.uint("attention.sliding_window")?;
        let block = keys.uint("block_size")?;

        let expert_count = keys.uint("expert_count")?;
        let expert_used = keys.uint("expert_used_count")?;
        let expert_ff = keys.uint("expert_feed_forward_length")?;
        let expert_shared = keys.uint("expert_shared_count")?;
        let weights_scale_key = keys.value("expert_weights_scale")?;
        let weights_scale = weights_scale_key
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| keys.bad("expert_weights_scale", "is not a positive float"))?
            as f32;
        let weights_norm = keys
            .value("expert_weights_norm")?
            .as_bool()
            .ok_or_else(|| keys.bad("expert_weights_norm", "is not a boolean"))?;
        let gating_func = keys
            .value("expert_gating_func")?
            .as_u64()
            .ok_or_else(|| keys.bad("expert_gating_func", "is not a count"))?;
        if gating_func != 4 {
            return Err(Error::Variant {
                what: format!("expert gating function {gating_func}, DSpark runs sqrtsoftplus (4)"),
            });
        }
        let clamp_exp = keys.required_floats("swiglu_clamp_exp")?;
        let clamp_shexp = keys.required_floats("swiglu_clamp_shexp")?;
        if clamp_exp.len() != n_layer || clamp_shexp.len() != n_layer {
            return Err(Error::Variant {
                what: "SwiGLU clamps must have one value per block".into(),
            });
        }

        let ratios = keys.required_uints("attention.compress_ratios")?;
        if ratios.len() < n_layer || ratios[..n_layer].iter().any(|&r| r != 0) {
            return Err(Error::Variant { what: "compressed attention in a DSpark block".into() });
        }

        let hc_count = keys.uint("hyper_connection.count")?;
        let sinkhorn = keys.uint("hyper_connection.sinkhorn_iterations")?;
        let hc_eps = keys.float("hyper_connection.epsilon")?;
        let single_pass = keys
            .value("hyper_connection.single_pass")?
            .as_bool()
            .ok_or_else(|| keys.bad("hyper_connection.single_pass", "is not a boolean"))?;
        if !single_pass {
            return Err(Error::Variant {
                what: "DSpark blocks without single-pass hyper-connections".into(),
            });
        }

        let sample_from_anchor = keys
            .value("sample_from_anchor")?
            .as_bool()
            .ok_or_else(|| keys.bad("sample_from_anchor", "is not a boolean"))?;
        if !sample_from_anchor {
            return Err(Error::Variant {
                what: "a DSpark drafter with a bonus anchor slot (sample_from_anchor=false)".into(),
            });
        }
        let has_confidence_head = keys
            .value("has_confidence_head")?
            .as_bool()
            .ok_or_else(|| keys.bad("has_confidence_head", "is not a boolean"))?;
        if !has_confidence_head {
            return Err(Error::Variant {
                what: "a DSpark drafter without its confidence head".into(),
            });
        }

        let target_layers = keys
            .value("target_layers")?
            .as_array()
            .and_then(|a| a.to_u32_vec())
            .filter(|layers| !layers.is_empty())
            .ok_or_else(|| keys.bad("target_layers", "is not a list of layers"))?;
        if target_layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err(keys.bad("target_layers", "is not ascending").into());
        }
        if target_layers.len() != 3 {
            return Err(Error::Variant {
                what: format!("{} target layers, DSpark has three taps", target_layers.len()),
            });
        }

        let tokenizer = Keys::under(gguf, "tokenizer.ggml");
        let noise_token = u32::try_from(tokenizer.uint0("mask_token_id")?)
            .map_err(|_| tokenizer.bad("mask_token_id", "is not a token"))?;
        let n_vocab = tokenizer
            .value("tokens")?
            .as_array()
            .map(|a| a.len() as usize)
            .ok_or_else(|| tokenizer.bad("tokens", "is not a list of tokens"))?;
        if noise_token as usize >= n_vocab {
            return Err(tokenizer.bad("mask_token_id", "is outside the vocabulary").into());
        }

        let markov_rank = 256usize;
        let c = Config {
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
                sinkhorn_iterations: sinkhorn,
                epsilon: hc_eps,
                single_pass,
            },
            clamp_exp,
            clamp_shexp,
            sample_from_anchor,
            has_confidence_head,
            markov_rank,
        };
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<()> {
        let fail = |what: String| Err(Error::Variant { what });
        if self.n_layer != 3 {
            return fail(format!("{} DSpark blocks, this implementation runs 3", self.n_layer));
        }
        if self.block == 0 || self.block > MAX_BLOCK {
            return fail(format!("a block of {} rows", self.block));
        }
        if self.n_head_kv != 1 {
            return fail(format!("{} K/V heads, DSpark shares one", self.n_head_kv));
        }
        if self.n_head == 0
            || !self.n_head.is_multiple_of(self.output_groups)
            || self.output_groups == 0
        {
            return fail(format!("{} heads in {} output groups", self.n_head, self.output_groups));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(32) {
            return fail(format!("heads of {} values", self.head_dim));
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return fail(format!("a rotary width of {} of {}", self.rope_dim, self.head_dim));
        }
        if self.n_embd == 0 || !self.n_embd.is_multiple_of(32) || self.hc.count == 0 {
            return fail(format!(
                "a width of {} and {} hyper-connection streams",
                self.n_embd, self.hc.count
            ));
        }
        if self.q_lora_rank == 0 || self.output_lora_rank == 0 {
            return fail("a zero query or output LoRA rank".into());
        }
        if self.experts.count == 0
            || self.experts.used == 0
            || self.experts.used > self.experts.count
            || self.experts.shared != 1
            || self.experts.ff == 0
        {
            return fail(format!(
                "{} experts of {} with {} picks and {} shared",
                self.experts.count, self.experts.ff, self.experts.used, self.experts.shared
            ));
        }
        if !self.experts.weights_norm {
            return fail("DSpark without normalized expert weights".into());
        }
        if self.experts.used != 3 {
            return fail(format!("{} expert picks per row, DSpark uses 3", self.experts.used));
        }
        if self.experts.count != 128 {
            return fail(format!(
                "{} experts per block, this DSpark file has 128",
                self.experts.count
            ));
        }
        if self.eps <= 0.0 || self.hc.epsilon <= 0.0 || self.hc.sinkhorn_iterations == 0 {
            return fail("non-positive RMS or hyper-connection epsilon".into());
        }
        if self.window == 0 || self.window > 4096 {
            return fail(format!("a sliding window of {} cells", self.window));
        }
        if self.target_layers.len() != 3 {
            return fail("DSpark must read three target layers".into());
        }
        Ok(())
    }

    /// The number of draft tokens one block pass produces
    /// (`sample_from_anchor=true`: one per block row).
    pub fn drafts(&self) -> u32 {
        self.block as u32
    }

    /// Page-locked staging bytes the DSpark device part allocates for a pass
    /// of `max_rows` rows.
    pub fn pinned_staging_bytes(&self, max_rows: u32) -> u64 {
        let block = self.block as u64;
        let n = self.n_embd as u64;
        let hc = self.hc.count as u64;
        let experts = self.experts.count as u64;
        let vocab = self.n_vocab as u64;
        block * n * 4
            + block * n * 4
            + block * hc * n * 4
            + block * 8 * 4
            + block * experts * 4
            + block * vocab * 4
            + vocab * 4
            + max_rows.max(1) as u64 * 4
    }

    /// Checks that this drafter fits a target model of `n_embd` values, `n_layer`
    /// layers and `n_vocab` tokens.
    pub fn fits(&self, n_embd: usize, n_layer: usize, n_vocab: usize) -> Result<()> {
        let fail = |what: String| Err(Error::Target { what });
        if self.n_embd != n_embd {
            return fail(format!("it is {} values wide, the model {n_embd}", self.n_embd));
        }
        if let Some(&layer) = self.target_layers.iter().find(|&&l| l as usize >= n_layer) {
            return fail(format!("it reads layer {layer} of a model of {n_layer} layers"));
        }
        if self.n_vocab != n_vocab {
            return fail(format!("it has {} tokens, the model {n_vocab}", self.n_vocab));
        }
        Ok(())
    }
}
