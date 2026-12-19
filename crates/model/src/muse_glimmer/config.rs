//! The configuration of a `muse-glimmer` model, read from the metadata of its GGUF file.
//!
//! Parsing is strict: every key the architecture needs is present and a key under
//! `muse-glimmer.` that the implementation does not know is an error.

use ares_gguf::Gguf;

use crate::dense::shape::{Attention, LayerKind, Rope, Shape};
use crate::files::{FileError, Keys, MAX_BLOCKS, vocabulary};
use crate::muse_glimmer::error::{Error, Result};

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "muse-glimmer";

/// Every key under `muse-glimmer.` that the implementation knows.
const KNOWN_KEYS: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "final_logit_softcapping",
    "logit_scale",
];

/// The epsilon of the norms after attention and after the feed-forward part.
///
/// The GGUF has one epsilon key for the pre-norms; the model's two post-norms use this one.
pub const POST_NORM_EPS: f32 = 1e-8;

/// Everything a `muse-glimmer` model is made of that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The number of blocks (`block_count`).
    pub n_layer: usize,
    /// The width of the hidden state (`embedding_length`).
    pub n_embd: usize,
    /// The width of the feed-forward part (`feed_forward_length`).
    pub n_ff: usize,
    /// The number of tokens: the rows of `token_embd.weight`.
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The epsilon of the pre-attention, pre-FFN, final, and Q/K RMS norms
    /// (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// The epsilon of the post-attention and post-FFN norms.
    pub post_norm_eps: f32,
    /// The attention geometry and rotary embedding of the sliding-window layers.
    pub attention: Attention,
    /// The width of the sliding window in cells (`attention.sliding_window`).
    pub sliding_window: usize,
    /// Per block: whether it is a sliding-window layer
    /// (`attention.sliding_window_pattern`). A layer that is not has global attention and no
    /// RoPE.
    pub sliding: Vec<bool>,
    /// The scale of the logits after the head (`logit_scale`).
    pub logit_scale: f32,
    /// The tanh soft cap of the logits after the scale (`final_logit_softcapping`).
    pub logit_softcap: f32,
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(KNOWN_KEYS, "the muse-glimmer architecture")?;

        let block_count = keys.uint("block_count")?;
        if block_count == 0 || block_count > MAX_BLOCKS {
            return Err(keys
                .bad("block_count", format!("is {block_count}, outside 1..={MAX_BLOCKS}"))
                .into());
        }
        let n_ctx = keys.uint("context_length")?;
        if n_ctx > u32::MAX as usize {
            return Err(keys
                .bad("context_length", format!("is {n_ctx}, more than a 32-bit context"))
                .into());
        }
        let n_embd = keys.uint("embedding_length")?;
        let n_ff = keys.uint("feed_forward_length")?;
        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        let head_dim = keys.uint("attention.key_length")?;
        let value_length = keys.uint("attention.value_length")?;
        let rms_eps = keys.float("attention.layer_norm_rms_epsilon")?;
        let freq_base = keys.float("rope.freq_base")?;
        let logit_scale = keys.float("logit_scale")?;
        let logit_softcap = keys.float("final_logit_softcapping")?;
        let sliding_window = keys.uint("attention.sliding_window")?;
        let sliding = keys.bools("attention.sliding_window_pattern")?.ok_or_else(|| {
            FileError::MissingKey { key: keys.name("attention.sliding_window_pattern") }
        })?;

        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        if n_embd == 0 || n_ff == 0 || n_head == 0 || n_head_kv == 0 {
            return inconsistent("a width or head count is zero".into());
        }
        if value_length != head_dim {
            return inconsistent(format!(
                "{} is {head_dim} but value_length is {value_length}",
                keys.name("attention.key_length")
            ));
        }
        if head_dim != 128 {
            return inconsistent(format!("head length {head_dim} (the implementation runs 128)"));
        }
        if n_head % n_head_kv != 0 {
            return inconsistent(format!(
                "{n_head} query heads cannot be grouped over {n_head_kv} key/value heads"
            ));
        }
        if sliding_window == 0 {
            return inconsistent(format!("{} is 0", keys.name("attention.sliding_window")));
        }
        if sliding.len() != block_count {
            return inconsistent(format!(
                "{} has {} entries for {block_count} blocks",
                keys.name("attention.sliding_window_pattern"),
                sliding.len()
            ));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return inconsistent(format!("the RMS epsilon {rms_eps} is not positive"));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return inconsistent(format!("the RoPE base {freq_base} is not positive"));
        }
        if !logit_scale.is_finite() || logit_scale == 0.0 {
            return inconsistent(format!("the logit scale {logit_scale} is not usable"));
        }
        if !logit_softcap.is_finite() || logit_softcap <= 0.0 {
            return inconsistent(format!("the logit soft cap {logit_softcap} is not positive"));
        }
        // Every pair rotates with the token position. The GGUF stores Q and K in
        // llama.cpp's normal (adjacent pairs) layout, and the sections are those of
        // `Shape`'s interleaved layout: this choice gives every pair one of the three
        // position kinds and all three carry the token position for text.
        let rope_dim = head_dim;
        let pairs = rope_dim / 2;
        let sections = [pairs.div_ceil(3), (pairs + 1) / 3, pairs / 3, 0];
        let n_vocab = vocabulary(gguf, n_embd)?;
        Ok(Self {
            n_layer: block_count,
            n_embd,
            n_ff,
            n_vocab,
            n_ctx,
            rms_eps,
            post_norm_eps: POST_NORM_EPS,
            attention: Attention {
                n_head,
                n_head_kv,
                head_dim,
                rope: Rope { dim: rope_dim, normal: true, sections, freq_base },
            },
            sliding_window,
            sliding,
            logit_scale,
            logit_softcap,
        })
    }

    /// The dense pipeline's table of this model.
    pub fn shape(&self) -> Shape {
        let layers = (0..self.n_layer).map(|_| LayerKind::Attention { indexer: None }).collect();
        let windows = (0..self.n_layer)
            .map(|layer| self.sliding[layer].then_some(self.sliding_window))
            .collect();
        let rotary = (0..self.n_layer).map(|layer| self.sliding[layer]).collect();
        Shape {
            layers,
            n_embd: self.n_embd,
            n_stream: 1,
            mixer_rank: 0,
            ff: vec![self.n_ff; self.n_layer],
            n_vocab: self.n_vocab,
            n_ctx: self.n_ctx,
            rms_eps: self.rms_eps,
            n_nextn: 0,
            attention: self.attention.clone(),
            recurrent: crate::dense::shape::Recurrent {
                conv_kernel: 0,
                n_k_heads: 0,
                n_v_heads: 0,
                head_k_dim: 0,
                head_v_dim: 0,
                gate: ares_gpu::OutputGate::Silu,
            },
            windows,
            rotary,
            post_norm_eps: self.post_norm_eps,
            embedding_norm: true,
            logit_scale: Some(self.logit_scale),
            logit_softcap: Some(self.logit_softcap),
        }
    }

    /// The width of the query, key and value rows of an attention layer.
    pub fn attention_dims(&self) -> (usize, usize) {
        let a = &self.attention;
        (a.n_head * a.head_dim, a.n_head_kv * a.head_dim)
    }

    /// Whether block `layer` is a sliding-window layer.
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.sliding[layer]
    }

    /// Whether block `layer` rotates its queries and keys: the sliding-window layers do.
    pub fn rotates(&self, layer: usize) -> bool {
        self.sliding[layer]
    }
}
