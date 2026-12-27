//! The weights of a `muse-glimmer` model: which tensors there are, of which shape, and
//! where their bytes are.

use ares_gguf::Gguf;

pub use crate::files::Matrix;
use crate::files::Table;
use crate::muse_glimmer::config::Config;
use crate::muse_glimmer::error::Result;
use crate::pipeline::tensors::{
    AttentionTensors, FeedForwardTensors, FfnTensors, GateTensors, LayerTensors, MixerTensors,
    Tensors,
};

const OF: &str = "the muse-glimmer architecture";

/// The weights of an attention block.
#[derive(Clone, Debug)]
pub struct AttentionWeights<'g> {
    /// The query, `n_embd` to `n_head * head_dim` (`attn_q.weight`).
    pub q: Matrix<'g>,
    /// The output gate, `n_embd` to `n_head * head_dim` (`attn_gate.weight`).
    pub gate: Matrix<'g>,
    /// The keys, `n_embd` to `n_head_kv * head_dim` (`attn_k.weight`).
    pub k: Matrix<'g>,
    /// The values, `n_embd` to `n_head_kv * head_dim` (`attn_v.weight`).
    pub v: Matrix<'g>,
    /// The output projection, `n_head * head_dim` to `n_embd` (`attn_output.weight`).
    pub out: Matrix<'g>,
    /// The weight of the norm over each query head (`attn_q_norm.weight`).
    pub q_norm: Vec<f32>,
    /// The weight of the norm over each key head (`attn_k_norm.weight`).
    pub k_norm: Vec<f32>,
}

/// One block of the model.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// RMS norm in front of attention (`attn_norm.weight`).
    pub attn_norm: Vec<f32>,
    /// RMS norm after attention, before the residual add (`post_attention_norm.weight`).
    pub post_attention_norm: Vec<f32>,
    /// RMS norm in front of the feed-forward part (`ffn_norm.weight`).
    pub ffn_norm: Vec<f32>,
    /// RMS norm after the feed-forward part, before the residual add (`post_ffw_norm.weight`).
    pub post_ffw_norm: Vec<f32>,
    /// The attention part.
    pub attention: AttentionWeights<'g>,
    /// The feed-forward gate, `n_embd` to `n_ff` (`ffn_gate.weight`).
    pub ffn_gate: Matrix<'g>,
    /// The feed-forward up projection, `n_embd` to `n_ff` (`ffn_up.weight`).
    pub ffn_up: Matrix<'g>,
    /// The feed-forward down projection, `n_ff` to `n_embd` (`ffn_down.weight`).
    pub ffn_down: Matrix<'g>,
}

/// Every weight of a `muse-glimmer` model.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Token embeddings, `n_vocab` rows of `n_embd` (`token_embd.weight`).
    pub token_embd: Matrix<'g>,
    /// The final RMS norm (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// The output head, `n_embd` to `n_vocab` (`output.weight`).
    pub output: Matrix<'g>,
    /// The blocks.
    pub layers: Vec<Layer<'g>>,
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the tensors of `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let c = config;
        let token_embd = table.matrix("token_embd.weight", c.n_embd, c.n_vocab)?;
        let output_norm = table.vector("output_norm.weight", c.n_embd)?;
        let output = table.matrix("output.weight", c.n_embd, c.n_vocab)?;
        let (q_dim, kv_dim) = c.attention_dims();
        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in 0..c.n_layer {
            let name = |what: &str| format!("blk.{layer}.{what}");
            layers.push(Layer {
                attn_norm: table.vector(&name("attn_norm.weight"), c.n_embd)?,
                post_attention_norm: table.vector(&name("post_attention_norm.weight"), c.n_embd)?,
                ffn_norm: table.vector(&name("ffn_norm.weight"), c.n_embd)?,
                post_ffw_norm: table.vector(&name("post_ffw_norm.weight"), c.n_embd)?,
                attention: AttentionWeights {
                    q: table.matrix(&name("attn_q.weight"), c.n_embd, q_dim)?,
                    gate: table.matrix(&name("attn_gate.weight"), c.n_embd, q_dim)?,
                    k: table.matrix(&name("attn_k.weight"), c.n_embd, kv_dim)?,
                    v: table.matrix(&name("attn_v.weight"), c.n_embd, kv_dim)?,
                    out: table.matrix(&name("attn_output.weight"), q_dim, c.n_embd)?,
                    q_norm: table.vector(&name("attn_q_norm.weight"), c.attention.head_dim)?,
                    k_norm: table.vector(&name("attn_k_norm.weight"), c.attention.head_dim)?,
                },
                ffn_gate: table.matrix(&name("ffn_gate.weight"), c.n_embd, c.n_ff)?,
                ffn_up: table.matrix(&name("ffn_up.weight"), c.n_embd, c.n_ff)?,
                ffn_down: table.matrix(&name("ffn_down.weight"), c.n_ff, c.n_embd)?,
            });
        }
        table.finish(OF, |_| true)?;
        Ok(Self { token_embd, output_norm, output, layers })
    }

    /// The matrix that turns the final hidden state into logits.
    pub fn head(&self) -> &Matrix<'g> {
        &self.output
    }

    /// The tensors by role, as the dense pipeline reads them.
    pub fn tensors(&self) -> Tensors<'g> {
        self.clone().into()
    }
}

impl<'g> From<Weights<'g>> for Tensors<'g> {
    fn from(w: Weights<'g>) -> Self {
        Tensors {
            embedding: w.token_embd,
            output_norm: w.output_norm,
            output: Some(w.output),
            layers: w.layers.into_iter().map(LayerTensors::from).collect(),
            mtp: None,
            head_mixer: None,
            inbound: None,
        }
    }
}

impl<'g> From<Layer<'g>> for LayerTensors<'g> {
    fn from(l: Layer<'g>) -> Self {
        let a = l.attention;
        LayerTensors {
            mixer_norm: l.attn_norm,
            ffn_norm: l.ffn_norm,
            post_mixer_norm: Some(l.post_attention_norm),
            post_ffn_norm: Some(l.post_ffw_norm),
            mixer: MixerTensors::Attention(AttentionTensors {
                q: a.q,
                gate: GateTensors::Own(a.gate),
                k: a.k,
                v: a.v,
                out: a.out,
                q_norm: Some(a.q_norm),
                k_norm: Some(a.k_norm),
                indexer: None,
            }),
            ffn: FeedForwardTensors::Dense(FfnTensors {
                gate: Some(l.ffn_gate),
                up: l.ffn_up,
                down: l.ffn_down,
            }),
            streams: None,
            lookup: None,
        }
    }
}
