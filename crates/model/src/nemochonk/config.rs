//! The configuration of a `nemochonk` model, read from the metadata of its GGUF
//! file (`docs/dev/studies/mistral-5-nano.md`, section 2).
//!
//! Parsing is strict. Every key the architecture needs must be present, a key
//! under `nemochonk.` that this implementation does not know is an error (it
//! could change the computation and would be ignored silently otherwise), and a
//! value of the architecture that only a sister of the model uses (the bias of
//! the router on the logits, a softmax as its score) is refused by its key.
//!
//! The model is described layer by layer, each with its own sizes, in the
//! terms of `docs/dev/studies/general-pipelines.md`, "The description": what no
//! key says and the converter takes for granted ([`UPDATES`], [`CLAMP`]) is a
//! field here too, so that nothing behind the configuration knows the
//! architecture's name.

use ares_core::{Activation, BiasOn, RouterForm, Score};
use ares_gguf::Gguf;

use crate::files::{Keys, MAX_BLOCKS, vocabulary};
use crate::nemochonk::error::{Error, Result};
use crate::pipeline::shape as pipeline;

/// The architecture name in `general.architecture` and the prefix of its keys.
pub const ARCHITECTURE: &str = "nemochonk";

/// Updates of a recurrent layer's state for each token. No key says it; the
/// shapes of `attn_k`, `attn_v` and `ssm_beta` are checked against it.
pub const UPDATES: usize = 3;

/// The bound of the activation, `max(0, c tanh(x / c))^2`. No key says it, and
/// no tensor: llama.cpp sets it for the architecture as well.
pub const CLAMP: f32 = 16.0;

/// The most a width or a count of the metadata may be. The published models are
/// far below it.
const MAX_SIZE: usize = 1 << 20;

/// The value of `expert_gating_func` that means a sigmoid.
const SIGMOID: u64 = 2;

/// Every key under `nemochonk.` that the implementation knows.
const KNOWN_KEYS: &[&str] = &[
    "block_count",
    "nextn_predict_layers",
    "context_length",
    "embedding_length",
    "vocab_size",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.layer_norm_epsilon",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    // The converter writes it for every model. Nothing is rotated here.
    "rope.freq_base",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "hyper_connection.count",
    "expert_count",
    "expert_used_count",
    "expert_shared_count",
    "expert_feed_forward_length",
    "expert_weights_scale",
    "expert_weights_norm",
    "expert_gating_func",
    "moe_latent_size",
    "router_bias_space",
];

/// A recurrent mixer: a delta rule with several updates a token and a short
/// convolution in front.
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    /// Heads of query, key and value, which is also the number of state
    /// matrices (`ssm.group_count`, and `ssm.time_step_rank` for the values).
    pub n_head: usize,
    /// The width of a query and key head (`ssm.state_size`).
    pub key_dim: usize,
    /// The width of a value head (`ssm.inner_size` over the heads).
    pub value_dim: usize,
    /// Updates of the state for each token ([`UPDATES`]).
    pub updates: usize,
    /// Taps of the convolution (`ssm.conv_kernel`).
    pub conv_kernel: usize,
}

impl Delta {
    /// The width of the query part of the projection.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.key_dim
    }

    /// The width of the key part, all updates.
    pub fn k_dim(&self) -> usize {
        self.updates * self.q_dim()
    }

    /// The width of the value part, all updates.
    pub fn v_dim(&self) -> usize {
        self.updates * self.out_dim()
    }

    /// The width of what the heads read from the state.
    pub fn out_dim(&self) -> usize {
        self.n_head * self.value_dim
    }

    /// The channels of the convolution: query, keys and values together.
    pub fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }

    /// The values of the state's matrices, `[head][value][key]`.
    pub fn state_len(&self) -> usize {
        self.n_head * self.value_dim * self.key_dim
    }
}

/// The indexer that picks the cells an attention layer reads. It scores every
/// cell alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Indexer {
    /// Query heads (`attention.indexer.head_count`). The key has one head.
    pub n_head: usize,
    /// The width of a query head and of the key
    /// (`attention.indexer.key_length`).
    pub key_dim: usize,
    /// The cells a row reads at most (`attention.indexer.top_k`).
    pub top_k: usize,
    /// The epsilon of its two layer norms (`attention.layer_norm_epsilon`).
    pub eps: f32,
}

/// An attention mixer: several query heads over one head of keys and values,
/// without a rotation, a gate or norms.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    /// Query heads (`attention.head_count`).
    pub n_head: usize,
    /// The width of a query, key and value head (`attention.key_length`, which
    /// must equal `attention.value_length`).
    pub head_dim: usize,
    /// The indexer.
    pub indexer: Indexer,
}

impl Attention {
    /// The width of all query heads.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
}

/// What a layer has in its first half.
#[derive(Clone, Debug, PartialEq)]
pub enum Mixer {
    /// A recurrent layer.
    Delta(Delta),
    /// An attention layer.
    Attention(Attention),
}

/// A mixture of experts with a latent input and a shared expert.
#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    /// Routed experts (`expert_count`).
    pub count: usize,
    /// Experts a token uses (`expert_used_count`).
    pub used: usize,
    /// The width the routed experts read and write (`moe_latent_size`).
    pub latent: usize,
    /// The inner width of a routed expert and of the shared one
    /// (`expert_feed_forward_length`, one value a block).
    pub ff: usize,
    /// The sum of the picked experts' weights (`expert_weights_scale`).
    pub scale: f32,
}

/// What a layer has in its second half.
#[derive(Clone, Debug, PartialEq)]
pub enum FeedForward {
    /// Nothing: the layer is a mixer alone.
    None,
    /// A dense part of the inner width `ff` (`feed_forward_length`).
    Dense {
        /// The inner width.
        ff: usize,
    },
    /// The mixture of experts.
    Experts(Experts),
}

/// One layer of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// The first half.
    pub mixer: Mixer,
    /// The second half.
    pub ffn: FeedForward,
}

/// Everything a `nemochonk` model is made of that is not a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The width of one residual stream, `N` (`embedding_length`).
    pub n_embd: usize,
    /// Residual streams, `hc` (`hyper_connection.count`).
    pub n_stream: usize,
    /// The number of tokens: the rows of `token_embd.weight`.
    pub n_vocab: usize,
    /// The longest context the model was trained for (`context_length`).
    pub n_ctx: usize,
    /// The context a load wishes for when `--context` names none: the model's
    /// own, at most 1048576 tokens, where K and V cost next to nothing.
    pub default_context: Option<u32>,
    /// The epsilon of every RMS norm (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// The bound of the activation of every feed-forward part ([`CLAMP`]).
    pub clamp: f32,
    /// The model's layers.
    pub layers: Vec<Layer>,
    /// The MTP block, as the file describes it behind the model's layers
    /// (`nextn_predict_layers`): an attention layer with experts on one plain
    /// residual. `None` for a file that does not hold it.
    pub block: Option<Layer>,
}

impl Config {
    /// Reads and checks the configuration of the model in `gguf`.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let keys = Keys::of(gguf, ARCHITECTURE)?;
        keys.only_known(KNOWN_KEYS, "the nemochonk architecture")?;
        supported_values(&keys)?;

        let block_count = keys.uint("block_count")?;
        if block_count > MAX_BLOCKS {
            let problem = format!("is {block_count}, more than {MAX_BLOCKS}");
            return Err(keys.bad("block_count", problem).into());
        }
        let n_ctx = keys.uint("context_length")?;
        if n_ctx > u32::MAX as usize {
            let problem = format!("is {n_ctx}, more than a 32-bit context");
            return Err(keys.bad("context_length", problem).into());
        }
        let n_nextn = match keys.get("nextn_predict_layers") {
            None => 0,
            Some(_) => keys.uint0("nextn_predict_layers")?,
        };
        if n_nextn > 1 {
            let problem = format!("is {n_nextn}, the implementation knows 0 or 1");
            return Err(keys.bad("nextn_predict_layers", problem).into());
        }
        if block_count == n_nextn {
            let what = "one block cannot hold the MTP block and a model".into();
            return Err(Error::Inconsistent { what });
        }

        let mut layers = layers(&keys, block_count)?;
        let block = if n_nextn == 1 { layers.pop() } else { None };
        if let Some(block) = &block
            && !matches!(block, Layer { mixer: Mixer::Attention(_), ffn: FeedForward::Experts(_) })
        {
            let what = "the MTP block must be an attention layer with experts".into();
            return Err(Error::Inconsistent { what });
        }

        let n_embd = size(&keys, "embedding_length")?;
        // A file of the MTP block alone need not have the model's embedding a second time: one that
        // Ares wrote smaller (`crate::drafters`) has not.
        let alone = n_nextn == 1 && gguf.tensor("token_embd.weight").is_none();
        let n_vocab = match alone && keys.get("vocab_size").is_some() {
            true => size(&keys, "vocab_size")?,
            false => vocabulary(gguf, n_embd)?,
        };
        if keys.get("vocab_size").is_some() {
            let named = keys.uint("vocab_size")?;
            if named != n_vocab {
                let problem = format!("is {named} but token_embd.weight has {n_vocab} rows");
                return Err(keys.bad("vocab_size", problem).into());
            }
        }
        Ok(Self {
            n_embd,
            n_stream: size(&keys, "hyper_connection.count")?,
            n_vocab,
            n_ctx,
            default_context: Some(1_048_576),
            rms_eps: keys.float("attention.layer_norm_rms_epsilon")?,
            clamp: CLAMP,
            layers,
            block,
        })
    }

    /// The shape of the model, the half of its description that is no tensor ([`crate::pipeline`]):
    /// delta products and sparse attention without a rotation, streams that constants mix, and the
    /// feed-forward parts of [`Config::feed_forward`]. The MTP block is not in it: it has the sizes
    /// of the model's attention layers and experts, on a plain residual
    /// ([`Shape::draft_block`](crate::pipeline::Shape::draft_block)). All layers of a kind have the
    /// same sizes, which the file has one key for each.
    pub fn shape(&self) -> crate::pipeline::Shape {
        use pipeline::{CellScore, LayerKind, QueryNorm, StreamMix};
        let mut delta = Delta { n_head: 0, key_dim: 0, value_dim: 0, updates: 1, conv_kernel: 0 };
        let mut heads = (0, 0);
        let mut layers = Vec::with_capacity(self.n_layer());
        for layer in &self.layers {
            layers.push(match &layer.mixer {
                Mixer::Delta(d) => {
                    delta = d.clone();
                    LayerKind::Recurrent
                }
                Mixer::Attention(Attention { n_head, head_dim, indexer: ix }) => {
                    heads = (*n_head, *head_dim);
                    LayerKind::Attention {
                        indexer: Some(pipeline::Indexer {
                            n_head: ix.n_head,
                            key_dim: ix.key_dim,
                            block: 1,
                            top_k: ix.top_k,
                            score: CellScore::Weighted,
                            norm: ares_gpu::IndexNorm::Layer(ix.eps),
                            query_norm: QueryNorm::Input,
                        }),
                    }
                }
            });
        }
        crate::pipeline::Shape {
            layers,
            n_embd: self.n_embd,
            n_stream: self.n_stream,
            stream_mix: StreamMix::Fixed,
            ff: (0..self.n_layer()).map(|layer| self.feed_forward(layer)).collect(),
            lookup: None,
            n_vocab: self.n_vocab,
            n_ctx: self.n_ctx,
            default_context: self.default_context,
            rms_eps: self.rms_eps,
            n_nextn: usize::from(self.block.is_some()),
            attention: pipeline::Attention {
                n_head: heads.0,
                n_head_kv: 1,
                head_dim: heads.1,
                // Nothing is rotated.
                rope: pipeline::Rope {
                    dim: 0,
                    normal: false,
                    sections: [0; 4],
                    freq_base: 1.0,
                    yarn: None,
                },
            },
            recurrent: pipeline::Recurrent {
                conv_kernel: delta.conv_kernel,
                n_k_heads: delta.n_head,
                n_v_heads: delta.n_head,
                head_k_dim: delta.key_dim,
                head_v_dim: delta.value_dim,
                updates: delta.updates,
                key_eps: super::reference::L2_EPS,
                norm: ares_gpu::GatedNorm { gate: ares_gpu::OutputGate::Silu, in_front: true },
            },
            windows: Vec::new(),
            rotary: vec![false; self.n_layer()],
            post_norm_eps: 0.0,
            embedding_norm: false,
            logit_scale: None,
            logit_softcap: None,
        }
    }

    /// The model's layers, `L`.
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// The width of a row of the residual: all streams, `D`.
    pub fn wide(&self) -> usize {
        self.n_stream * self.n_embd
    }

    /// The second half of `layer` in the terms the pipelines read
    /// ([`Layer::feed_forward`](crate::nemochonk::weights::Layer::feed_forward) gives its tensors).
    pub fn feed_forward(&self, layer: usize) -> pipeline::FeedForward {
        let activation = Activation::SquaredRelu { bound: self.clamp };
        match &self.layers[layer].ffn {
            FeedForward::None => pipeline::FeedForward::None,
            FeedForward::Dense { ff } => pipeline::FeedForward::Dense { ff: *ff, activation },
            FeedForward::Experts(e) => pipeline::FeedForward::Experts(pipeline::Experts {
                early: true,
                count: e.count,
                used: e.used,
                width: e.latent,
                ff: e.ff,
                shared_ff: e.ff,
                router: RouterForm {
                    score: Score::Sigmoid,
                    bias_on: BiasOn::Score,
                    scale: e.scale,
                    // The weights are shares of the picks' scores whatever these add up to. A
                    // sigmoid falls below this number for logits under about -46, below the
                    // measured range of -16 to 7.7.
                    floor: 1e-20,
                },
                activation,
                shared_activation: activation,
            }),
        }
    }

    /// Whether `layer` is an attention layer (otherwise recurrent).
    pub fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers[layer].mixer, Mixer::Attention(_))
    }
}

/// Refuses the values of the architecture's keys that this implementation does
/// not compute, by the key.
fn supported_values(keys: &Keys<'_>) -> Result<()> {
    let score = keys.value("expert_gating_func")?;
    if score.as_u64() != Some(SIGMOID) {
        let problem = format!("is {score}, the implementation knows {SIGMOID} (a sigmoid)");
        return Err(keys.bad("expert_gating_func", problem).into());
    }
    let normed = keys.value("expert_weights_norm")?;
    if normed.as_bool() != Some(true) {
        let problem = format!("is {normed}, the implementation knows normalized weights only");
        return Err(keys.bad("expert_weights_norm", problem).into());
    }
    let space = keys.value("router_bias_space")?;
    if space.as_str() != Some("score") {
        let problem = format!("is {space}, the implementation adds the bias to the score only");
        return Err(keys.bad("router_bias_space", problem).into());
    }
    let shared = keys.uint0("expert_shared_count")?;
    if shared != 1 {
        let problem = format!("is {shared}, the implementation knows one shared expert");
        return Err(keys.bad("expert_shared_count", problem).into());
    }
    Ok(())
}

/// The size `suffix`, small enough that a product of the sizes of a tensor
/// cannot overflow.
fn size(keys: &Keys<'_>, suffix: &str) -> Result<usize> {
    let n = keys.uint(suffix)?;
    if n > MAX_SIZE {
        return Err(keys.bad(suffix, format!("is {n}, more than {MAX_SIZE}")).into());
    }
    Ok(n)
}

/// The recurrent mixer every recurrent layer has.
fn delta(keys: &Keys<'_>) -> Result<Delta> {
    let n_head = size(keys, "ssm.group_count")?;
    let value_heads = size(keys, "ssm.time_step_rank")?;
    if value_heads != n_head {
        let what = format!(
            "ssm.time_step_rank {value_heads} is not ssm.group_count {n_head}: every value head \
             has a key head of its own"
        );
        return Err(Error::Inconsistent { what });
    }
    let inner = size(keys, "ssm.inner_size")?;
    if !inner.is_multiple_of(n_head) {
        let what = format!("ssm.inner_size {inner} is not a multiple of {n_head} heads");
        return Err(Error::Inconsistent { what });
    }
    Ok(Delta {
        n_head,
        key_dim: size(keys, "ssm.state_size")?,
        value_dim: inner / n_head,
        updates: UPDATES,
        conv_kernel: size(keys, "ssm.conv_kernel")?,
    })
}

/// The attention mixer every attention layer has.
fn attention(keys: &Keys<'_>) -> Result<Attention> {
    let head_dim = size(keys, "attention.key_length")?;
    let value_length = size(keys, "attention.value_length")?;
    if value_length != head_dim {
        let what = format!("attention.key_length is {head_dim} but value_length is {value_length}");
        return Err(Error::Inconsistent { what });
    }
    Ok(Attention {
        n_head: size(keys, "attention.head_count")?,
        head_dim,
        indexer: Indexer {
            n_head: size(keys, "attention.indexer.head_count")?,
            key_dim: size(keys, "attention.indexer.key_length")?,
            top_k: keys.uint("attention.indexer.top_k")?,
            eps: keys.float("attention.layer_norm_epsilon")?,
        },
    })
}

/// The layers of all blocks of the file, the MTP block's last.
fn layers(keys: &Keys<'_>, block_count: usize) -> Result<Vec<Layer>> {
    // One value for each block.
    let per_block = |suffix: &str| -> Result<Vec<usize>> {
        let values = keys.required_uints(suffix)?;
        if values.len() != block_count {
            let problem = format!("has {} entries for {block_count} blocks", values.len());
            return Err(keys.bad(suffix, problem).into());
        }
        if let Some(large) = values.iter().find(|&&v| v > MAX_SIZE as u64) {
            return Err(keys.bad(suffix, format!("holds {large}, more than {MAX_SIZE}")).into());
        }
        Ok(values.iter().map(|&v| v as usize).collect())
    };
    let kv_heads = per_block("attention.head_count_kv")?;
    let dense = per_block("feed_forward_length")?;
    let experts = per_block("expert_feed_forward_length")?;

    let (delta, attention) = (delta(keys)?, attention(keys)?);
    let (count, used) = (size(keys, "expert_count")?, size(keys, "expert_used_count")?);
    if used > count {
        let what = format!("expert_used_count {used} is more than expert_count {count}");
        return Err(Error::Inconsistent { what });
    }
    let (latent, scale) = (size(keys, "moe_latent_size")?, keys.float("expert_weights_scale")?);

    (0..block_count)
        .map(|block| {
            // A block without heads of keys and values is a recurrent one.
            let mixer = match kv_heads[block] {
                0 => Mixer::Delta(delta.clone()),
                1 => Mixer::Attention(attention.clone()),
                n => {
                    let problem =
                        format!("is {n} in block {block}, the implementation knows 0 or 1");
                    return Err(keys.bad("attention.head_count_kv", problem).into());
                }
            };
            let ffn = match (dense[block], experts[block]) {
                (0, 0) => FeedForward::None,
                (ff, 0) => FeedForward::Dense { ff },
                (0, ff) => FeedForward::Experts(Experts { count, used, latent, ff, scale }),
                _ => {
                    let what = format!("block {block} has a dense part and experts");
                    return Err(Error::Inconsistent { what });
                }
            };
            Ok(Layer { mixer, ffn })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::synthetic::{Holds, Synthetic};

    #[test]
    fn the_default_context_is_1048576_from_a_synthetic_file() {
        let bytes = Synthetic::tiny(1).bytes(Holds::ModelAndBlock);
        let dir = ares_testing::temp::TempDir::new("nemochonk-default-context");
        let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        assert_eq!(config.default_context, Some(1_048_576));
        assert_eq!(config.shape().default_context, config.default_context);
    }
}
