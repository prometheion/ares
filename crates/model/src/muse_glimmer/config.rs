//! The configuration of a `muse-glimmer` model, read from the metadata of its GGUF file.
//!
//! Parsing is strict: every key the architecture needs is present and a key under
//! `muse-glimmer.` that the implementation does not know is an error.

use ares_gguf::Gguf;

use crate::files::{FileError, Keys, MAX_BLOCKS, vocabulary};
use crate::muse_glimmer::error::{Error, Result};
use crate::pipeline::shape::{Attention, FeedForward, LayerKind, Rope, Shape, StreamMix};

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
    /// The context a load wishes for when `--context` names none: 262144
    /// tokens, the owner's choice between depth and VRAM (its global layers
    /// take 7072 bytes a token in q8). The choice of a quant keeps its first
    /// rung at 131072.
    pub default_context: Option<u32>,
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
        if !logit_scale.is_finite() || logit_scale <= 0.0 {
            return inconsistent(format!("the logit scale {logit_scale} is not positive"));
        }
        if !logit_softcap.is_finite() || logit_softcap <= 0.0 {
            return inconsistent(format!("the logit soft cap {logit_softcap} is not positive"));
        }
        // Every pair rotates with the token position. The GGUF stores Q and K in
        // llama.cpp's normal (adjacent pairs) layout, which takes no sections.
        let rope_dim = head_dim;
        let sections = [0; 4];
        let n_vocab = vocabulary(gguf, n_embd)?;
        Ok(Self {
            n_layer: block_count,
            n_embd,
            n_ff,
            n_vocab,
            n_ctx,
            default_context: Some(262_144),
            rms_eps,
            post_norm_eps: POST_NORM_EPS,
            attention: Attention {
                n_head,
                n_head_kv,
                head_dim,
                // Only the sliding-window layers rotate, and none of them sees a
                // distance past its window: positions past the trained context need
                // no scaling, and the file's keys of one are refused.
                rope: Rope { dim: rope_dim, normal: true, sections, freq_base, yarn: None },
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
            stream_mix: StreamMix::NONE,
            ff: vec![FeedForward::swiglu(self.n_ff); self.n_layer],
            lookup: None,
            n_vocab: self.n_vocab,
            n_ctx: self.n_ctx,
            default_context: self.default_context,
            rms_eps: self.rms_eps,
            n_nextn: 0,
            attention: self.attention.clone(),
            recurrent: crate::pipeline::shape::Recurrent {
                conv_kernel: 0,
                n_k_heads: 0,
                n_v_heads: 0,
                head_k_dim: 0,
                head_v_dim: 0,
                updates: 1,
                key_eps: self.rms_eps,
                norm: ares_gpu::GatedNorm::behind(ares_gpu::OutputGate::Silu),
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

#[cfg(test)]
mod tests {
    use super::*;
    use ares_gguf::GgufBuilder;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn model_file(
        pattern: Option<&[bool]>,
        key_length: u32,
        value_length: u32,
        softcap: f32,
        scale: f32,
        extra: Option<&str>,
    ) -> std::path::PathBuf {
        let mut b = GgufBuilder::new()
            .str("general.architecture", ARCHITECTURE)
            .u32("muse-glimmer.block_count", 1)
            .u32("muse-glimmer.context_length", 64)
            .u32("muse-glimmer.embedding_length", 8)
            .u32("muse-glimmer.feed_forward_length", 8)
            .u32("muse-glimmer.attention.head_count", 1)
            .u32("muse-glimmer.attention.head_count_kv", 1)
            .u32("muse-glimmer.attention.key_length", key_length)
            .u32("muse-glimmer.attention.value_length", value_length)
            .f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
            .u32("muse-glimmer.attention.sliding_window", 4)
            .f32("muse-glimmer.rope.freq_base", 10_000.0)
            .f32("muse-glimmer.final_logit_softcapping", softcap)
            .f32("muse-glimmer.logit_scale", scale);
        if let Some(pattern) = pattern {
            b = b.bool_array("muse-glimmer.attention.sliding_window_pattern", pattern);
        }
        if let Some(key) = extra {
            b = b.f32(key, 1.0);
        }
        b = b.tensor_f32("token_embd.weight", &[8, 4], &[0.0; 32]);
        let path = std::env::temp_dir().join(format!(
            "ares-muse-config-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, b.build()).unwrap();
        path
    }

    fn refused(path: &std::path::Path) -> String {
        let gguf = Gguf::open(path).unwrap();
        let message = Config::from_gguf(&gguf).unwrap_err().to_string();
        let _ = std::fs::remove_file(path);
        message
    }

    #[test]
    fn the_default_context_is_262144_from_a_synthetic_file() {
        let bytes = crate::muse_glimmer::synthetic::Shape::small(&[true, false], 4).bytes();
        let dir = ares_testing::temp::TempDir::new("muse-default-context");
        let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        assert_eq!(
            (config.default_context, config.shape().default_context),
            (Some(262_144), Some(262_144))
        );
    }

    #[test]
    fn the_configuration_refuses_the_cases_the_file_does_not_define() {
        let cases: [(&str, std::path::PathBuf, &str); 7] = [
            (
                "unknown key",
                model_file(
                    Some(&[true]),
                    128,
                    128,
                    20.0,
                    0.196,
                    Some("muse-glimmer.rope.freq_base_swa"),
                ),
                "rope.freq_base_swa",
            ),
            (
                "missing pattern",
                model_file(None, 128, 128, 20.0, 0.196, None),
                "sliding_window_pattern",
            ),
            (
                "pattern length",
                model_file(Some(&[true, false]), 128, 128, 20.0, 0.196, None),
                "entries for 1 blocks",
            ),
            (
                "value length",
                model_file(Some(&[true]), 128, 64, 20.0, 0.196, None),
                "value_length is 64",
            ),
            ("head length", model_file(Some(&[true]), 64, 64, 20.0, 0.196, None), "head length 64"),
            (
                "soft cap",
                model_file(Some(&[true]), 128, 128, 0.0, 0.196, None),
                "final_logit_softcapping",
            ),
            ("logit scale", model_file(Some(&[true]), 128, 128, 20.0, -0.196, None), "logit_scale"),
        ];
        for (name, path, want) in cases {
            let message = refused(&path);
            assert!(message.contains(want), "{name}: {message}");
        }
    }
}
