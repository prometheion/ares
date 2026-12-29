//! The configuration of a `qwen35` model, read from the metadata of its GGUF
//! file.
//!
//! Parsing is strict. Every key the architecture needs must be present, a key
//! under `qwen35.` that this implementation does not know is an error (it could
//! change the computation and would be ignored silently otherwise), and the
//! values must describe a model that the reference can run. Nothing has a
//! default except the number of next-token-prediction blocks, which is zero when
//! the key is absent.

use ares_gguf::Gguf;

use crate::files::{FileError, Keys, MAX_BLOCKS, vocabulary};
use crate::pipeline::shape::{FeedForward, LayerKind, Shape, StreamMix};
use crate::qwen35::error::{Error, Result};

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "qwen35";

/// Every key under `qwen35.` that the implementation knows.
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
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "full_attention_interval",
    "attention.recurrent_layers",
    "nextn_predict_layers",
];

/// The parts of the shape a `qwen35` model shares with every other: the
/// description's (`crate::pipeline::shape`), which [`Config::shape`] fills.
pub use crate::pipeline::shape::{Attention, Recurrent, Rope};

/// Everything a `qwen35` model is made of that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The number of blocks that make the model: `block_count` without the
    /// next-token-prediction block.
    pub n_layer: usize,
    /// The width of the hidden state (`embedding_length`).
    pub n_embd: usize,
    /// The width of the feed-forward part (`feed_forward_length`).
    pub n_ff: usize,
    /// The number of tokens: the rows of `token_embd.weight`.
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The context a load wishes for when `--context` names none; `None`:
    /// the model's own context.
    pub default_context: Option<u32>,
    /// The epsilon of every RMS norm and of the normalisation of queries and
    /// keys in the recurrent blocks (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// Per block, whether it is an attention block (otherwise recurrent): from
    /// `attention.recurrent_layers` when the file has it, else block `i` is one when
    /// `(i + 1) % full_attention_interval == 0`. The file's two keys agree when it has both.
    pub attention_layers: Vec<bool>,
    /// The number of next-token-prediction blocks stored after the model's
    /// blocks (`nextn_predict_layers`; 0 or 1).
    pub n_nextn: usize,
    /// The attention blocks.
    pub attention: Attention,
    /// The recurrent blocks.
    pub recurrent: Recurrent,
}

/// Which blocks are attention blocks: the array `attention.recurrent_layers` (one entry per
/// block, true for a recurrent one) is the layout when the file has it, and
/// `full_attention_interval` gives it otherwise. A file with both must have them agree: it is
/// refused, naming both, where they differ. The next-token block, if any, is an attention
/// block.
fn attention_layers(keys: &Keys<'_>, block_count: usize, n_layer: usize) -> Result<Vec<bool>> {
    let from_array = keys.bools("attention.recurrent_layers")?;
    let from_interval = match keys.get("full_attention_interval") {
        Some(_) => {
            let interval = keys.uint("full_attention_interval")?;
            if interval == 0 {
                return Err(keys.bad("full_attention_interval", "is 0").into());
            }
            Some((0..n_layer).map(|l| (l + 1).is_multiple_of(interval)).collect::<Vec<_>>())
        }
        None => None,
    };
    match (from_array, from_interval) {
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
                return Err(Error::Inconsistent {
                    what: "attention.recurrent_layers makes the next-token block a recurrent \
                           block"
                        .into(),
                });
            }
            let attention: Vec<bool> = recurrent[..n_layer].iter().map(|r| !r).collect();
            if let Some(other) = other
                && other != attention
            {
                return Err(Error::Inconsistent {
                    what: format!(
                        "{} and {} name different attention blocks",
                        keys.name("attention.recurrent_layers"),
                        keys.name("full_attention_interval")
                    ),
                });
            }
            Ok(attention)
        }
        (None, Some(attention)) => Ok(attention),
        (None, None) => {
            Err(FileError::MissingKey { key: keys.name("full_attention_interval") }.into())
        }
    }
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(&[KNOWN_KEYS, crate::yarn::KEYS].concat(), "the qwen35 architecture")?;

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
        let n_embd = keys.uint("embedding_length")?;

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
        let state_size = keys.uint("ssm.state_size")?;
        let inner_size = keys.uint("ssm.inner_size")?;
        let n_k_heads = keys.uint("ssm.group_count")?;
        let n_v_heads = keys.uint("ssm.time_step_rank")?;
        let n_head = keys.uint("attention.head_count")?;
        let n_head_kv = keys.uint("attention.head_count_kv")?;
        let n_layer = block_count.checked_sub(n_nextn).filter(|&n| n > 0).ok_or_else(|| {
            Error::Inconsistent {
                what: format!(
                    "{block_count} blocks cannot hold {n_nextn} next-token block(s) and a model"
                ),
            }
        })?;
        let attention_layers = attention_layers(&keys, block_count, n_layer)?;
        let conv_kernel = keys.uint("ssm.conv_kernel")?;

        let mut config = Config {
            n_layer,
            n_embd,
            n_ff: keys.uint("feed_forward_length")?,
            n_vocab: 0,
            n_ctx,
            default_context: None,
            rms_eps: keys.float("attention.layer_norm_rms_epsilon")?,
            attention_layers,
            n_nextn,
            attention: Attention {
                n_head,
                n_head_kv,
                head_dim,
                rope: Rope {
                    dim: rope_dim,
                    normal: false,
                    sections,
                    freq_base: keys.float("rope.freq_base")?,
                    yarn: crate::yarn::Yarn::from_keys(&keys, n_ctx)?,
                },
            },
            recurrent: Recurrent {
                conv_kernel,
                n_k_heads,
                n_v_heads,
                head_k_dim: state_size,
                head_v_dim: inner_size / n_v_heads,
                updates: 1,
                key_eps: keys.float("attention.layer_norm_rms_epsilon")?,
                norm: ares_gpu::GatedNorm::behind(ares_gpu::OutputGate::Silu),
            },
        };

        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        if value_length != head_dim {
            return inconsistent(format!(
                "{} is {head_dim} but value_length is {value_length}",
                keys.name("attention.key_length")
            ));
        }
        if n_head % n_head_kv != 0 {
            return inconsistent(format!(
                "{n_head} query heads cannot be grouped over {n_head_kv} key/value heads"
            ));
        }
        if rope_dim % 2 != 0 || rope_dim > head_dim {
            return inconsistent(format!(
                "rope.dimension_count {rope_dim} must be even and at most the head width {head_dim}"
            ));
        }
        if sections.iter().sum::<usize>() != rope_dim / 2 {
            return inconsistent(format!(
                "rope.dimension_sections {sections:?} must add up to half of rope.dimension_count \
                 ({})",
                rope_dim / 2
            ));
        }
        if inner_size != state_size * n_v_heads {
            return inconsistent(format!(
                "ssm.inner_size {inner_size} is not ssm.state_size {state_size} times \
                 ssm.time_step_rank {n_v_heads}"
            ));
        }
        if n_v_heads % n_k_heads != 0 {
            return inconsistent(format!(
                "ssm.time_step_rank {n_v_heads} is not a multiple of ssm.group_count {n_k_heads}"
            ));
        }

        config.n_vocab = vocabulary(gguf, n_embd)?;
        Ok(config)
    }

    /// The dense pipeline's table of this model: its layers' kinds and widths.
    pub fn shape(&self) -> Shape {
        let kind = |layer| match self.is_attention(layer) {
            true => LayerKind::Attention { indexer: None },
            false => LayerKind::Recurrent,
        };
        Shape {
            layers: (0..self.n_layer).map(kind).collect(),
            n_embd: self.n_embd,
            n_stream: 1,
            stream_mix: StreamMix::NONE,
            ff: vec![FeedForward::swiglu(self.n_ff); self.n_layer],
            lookup: None,
            n_vocab: self.n_vocab,
            n_ctx: self.n_ctx,
            default_context: self.default_context,
            rms_eps: self.rms_eps,
            n_nextn: self.n_nextn,
            attention: self.attention.clone(),
            recurrent: self.recurrent.clone(),
            windows: Vec::new(),
            rotary: Vec::new(),
            post_norm_eps: 0.0,
            embedding_norm: false,
            logit_scale: None,
            logit_softcap: None,
        }
    }

    /// Whether block `layer` is an attention block (otherwise it is recurrent).
    pub fn is_attention(&self, layer: usize) -> bool {
        self.attention_layers[layer]
    }

    /// The number of attention blocks of the model.
    pub fn n_attention_layers(&self) -> usize {
        (0..self.n_layer).filter(|&l| self.is_attention(l)).count()
    }

    /// The width of the query, key and value rows of an attention block:
    /// `(n_head * head_dim, n_head_kv * head_dim)`.
    pub fn attention_dims(&self) -> (usize, usize) {
        let a = &self.attention;
        (a.n_head * a.head_dim, a.n_head_kv * a.head_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::shape::LayerKind;

    /// Qwen3.8-27B's configuration: 64 blocks, every fourth with attention.
    fn config_27b() -> Config {
        Config {
            n_layer: 64,
            n_embd: 5120,
            n_ff: 17408,
            n_vocab: 248_320,
            n_ctx: 262_144,
            default_context: None,
            rms_eps: 1e-6,
            attention_layers: (0..64).map(|l| (l + 1) % 4 == 0).collect(),
            n_nextn: 1,
            attention: Attention {
                n_head: 24,
                n_head_kv: 4,
                head_dim: 256,
                rope: Rope {
                    dim: 64,
                    normal: false,
                    sections: [11, 11, 10, 0],
                    freq_base: 1e7,
                    yarn: None,
                },
            },
            recurrent: Recurrent {
                conv_kernel: 4,
                n_k_heads: 16,
                n_v_heads: 48,
                head_k_dim: 128,
                head_v_dim: 128,
                updates: 1,
                key_eps: 1e-6,
                norm: ares_gpu::GatedNorm::behind(ares_gpu::OutputGate::Silu),
            },
        }
    }

    #[test]
    fn the_default_context_is_none_for_a_qwen35_file() {
        use crate::qwen35::synthetic::{Shape as Made, Synthetic};
        let bytes = Synthetic::new(Made::default()).bytes();
        let dir = ares_testing::temp::TempDir::new("qwen35-default-context");
        let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        assert_eq!((config.default_context, config.shape().default_context), (None, None));
    }

    /// The dense pipeline reads the shape where it read the configuration:
    /// every value it read must be the same.
    #[test]
    fn the_shape_says_what_the_configuration_says() {
        let c = config_27b();
        let s = c.shape();
        assert_eq!(s.n_layer(), c.n_layer);
        assert_eq!(
            (s.n_embd, s.n_vocab, s.n_ctx, s.rms_eps, s.n_nextn),
            (c.n_embd, c.n_vocab, c.n_ctx, c.rms_eps, c.n_nextn)
        );
        assert!((0..c.n_layer).all(|layer| s.n_ff(layer) == c.n_ff));
        assert_eq!((s.n_stream, s.stream_mix, s.wide()), (1, StreamMix::NONE, c.n_embd));
        assert_eq!((&s.attention, &s.recurrent), (&c.attention, &c.recurrent));
        for layer in 0..c.n_layer {
            assert_eq!(s.is_attention(layer), c.is_attention(layer), "layer {layer}");
        }
        assert_eq!(s.layers[3], LayerKind::Attention { indexer: None });
        assert_eq!(s.attention_indexer(), None);
        assert_eq!(s.n_attention_layers(), c.n_attention_layers());
        assert_eq!(s.attention_dims(), c.attention_dims());
    }
}
