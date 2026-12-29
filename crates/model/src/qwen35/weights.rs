//! The weights of a `qwen35` model: which tensors there are, of which shape,
//! and where their bytes are.
//!
//! The table is built against a [`Config`] and is exact: a tensor that is
//! missing, has other dimensions than the configuration gives it, cannot be
//! decoded, or is in the file without being part of the architecture is an
//! error that names it. Matrices stay as the stored blocks (borrowed from the
//! file) and are decoded row by row when they are used; the small vectors
//! (norms, time-step parameters, the convolution) are decoded to `f32` once.

use ares_gguf::{Gguf, GgufBuilder};

use crate::architectures::BlockForm;
pub use crate::files::Matrix;
use crate::files::Table;
use crate::pipeline::tensors::{
    AttentionTensors, DraftBlock, FeedForwardTensors, FfnTensors, GateTensors, LayerTensors,
    MixerTensors, MtpTensors, RecurrentTensors, Tensors,
};
use crate::qwen35::config::Config;
use crate::qwen35::error::{Error, Result};

/// What a tensor of the file that the table does not take is not part of.
const OF: &str = "the qwen35 architecture";

/// The weights shared by every block: the two norms and the feed-forward part.
#[derive(Clone, Debug)]
pub struct Block<'g> {
    /// RMS norm weight in front of the recurrent or attention part
    /// (`attn_norm.weight`).
    pub attn_norm: Vec<f32>,
    /// RMS norm weight in front of the feed-forward part
    /// (`post_attention_norm.weight`).
    pub post_attention_norm: Vec<f32>,
    /// Gate of the feed-forward part, `n_embd` to `n_ff`.
    pub ffn_gate: Matrix<'g>,
    /// Up projection of the feed-forward part, `n_embd` to `n_ff`.
    pub ffn_up: Matrix<'g>,
    /// Down projection of the feed-forward part, `n_ff` to `n_embd`.
    pub ffn_down: Matrix<'g>,
}

/// The weights of a recurrent block.
#[derive(Clone, Debug)]
pub struct RecurrentWeights<'g> {
    /// Query, key and value in one projection, `n_embd` to `conv_dim`
    /// (`attn_qkv.weight`).
    pub qkv: Matrix<'g>,
    /// The gate `z` of the output norm, `n_embd` to `value_dim`
    /// (`attn_gate.weight`).
    pub gate: Matrix<'g>,
    /// The convolution, `conv_kernel` taps for each of `conv_dim` channels,
    /// channel-major (`ssm_conv1d.weight`); tap `conv_kernel - 1` multiplies
    /// the newest input.
    pub conv: Vec<f32>,
    /// Bias added to the decay input of each value head (`ssm_dt.bias`).
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` of each value head, a negative number (`ssm_a`).
    pub a: Vec<f32>,
    /// Beta input, `n_embd` to `n_v_heads` (`ssm_beta.weight`).
    pub beta: Matrix<'g>,
    /// Decay input, `n_embd` to `n_v_heads` (`ssm_alpha.weight`).
    pub alpha: Matrix<'g>,
    /// Weight of the gated RMS norm over a value head, `head_v_dim` values
    /// (`ssm_norm.weight`).
    pub norm: Vec<f32>,
    /// Output projection, `value_dim` to `n_embd` (`ssm_out.weight`).
    pub out: Matrix<'g>,
}

/// The weights of an attention block.
#[derive(Clone, Debug)]
pub struct AttentionWeights<'g> {
    /// Query and output gate, `n_embd` to `n_head * head_dim * 2`: per head the
    /// query, then the gate (`attn_q.weight`).
    pub q: Matrix<'g>,
    /// Key, `n_embd` to `n_head_kv * head_dim` (`attn_k.weight`).
    pub k: Matrix<'g>,
    /// Value, `n_embd` to `n_head_kv * head_dim` (`attn_v.weight`).
    pub v: Matrix<'g>,
    /// Output projection, `n_head * head_dim` to `n_embd`
    /// (`attn_output.weight`).
    pub out: Matrix<'g>,
    /// RMS norm weight over each query head (`attn_q_norm.weight`).
    pub q_norm: Vec<f32>,
    /// RMS norm weight over each key head (`attn_k_norm.weight`).
    pub k_norm: Vec<f32>,
}

/// What differs between the two kinds of block.
#[derive(Clone, Debug)]
pub enum Mixer<'g> {
    /// A recurrent block.
    Recurrent(RecurrentWeights<'g>),
    /// An attention block.
    Attention(AttentionWeights<'g>),
}

/// One block of the model.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// Norms and feed-forward part.
    pub block: Block<'g>,
    /// The recurrent or attention part.
    pub mixer: Mixer<'g>,
}

/// The block that predicts the token after next (multi-token prediction), the
/// last block of a file whose `nextn_predict_layers` is 1. The reference runs
/// it in `reference/mtp.rs`.
#[derive(Clone, Debug)]
pub struct NextnWeights<'g> {
    /// An attention block with its norms and feed-forward part.
    pub block: Block<'g>,
    /// Its attention weights.
    pub attention: AttentionWeights<'g>,
    /// Projection of the normalised embedding of the next token and the
    /// normalised hidden state together, `2 * n_embd` to `n_embd`
    /// (`nextn.eh_proj.weight`).
    pub eh_proj: Matrix<'g>,
    /// RMS norm weight of the embedding (`nextn.enorm.weight`).
    pub enorm: Vec<f32>,
    /// RMS norm weight of the hidden state (`nextn.hnorm.weight`).
    pub hnorm: Vec<f32>,
    /// Final norm of the block, when it has its own
    /// (`nextn.shared_head_norm.weight`); the model's `output_norm` otherwise.
    pub shared_head_norm: Option<Vec<f32>>,
    /// Embeddings of its own, when it has them (`nextn.embed_tokens.weight`);
    /// the model's `token_embd` otherwise.
    pub embed_tokens: Option<Matrix<'g>>,
    /// Output head of its own, when it has one (`nextn.shared_head_head.weight`);
    /// the model's head otherwise.
    pub shared_head_head: Option<Matrix<'g>>,
}

/// The architecture of a file that holds a `qwen35` model's MTP block alone.
pub const MTP_ARCHITECTURE: &str = "qwen35-mtp";

/// The layer of the MTP block that `gguf` holds, a model file or a file of the block alone, and its
/// width; `None` when it holds none.
fn mtp_layer(gguf: &Gguf) -> Option<(u32, u32)> {
    let arch = gguf.architecture()?;
    let key = |what: &str| gguf.u64(&format!("{arch}.{what}"));
    let says = match arch {
        MTP_ARCHITECTURE => true,
        super::config::ARCHITECTURE => key("nextn_predict_layers") == Some(1),
        _ => false,
    };
    let layer = u32::try_from(key("block_count")?.checked_sub(1)?).ok()?;
    let width = u32::try_from(key("embedding_length")?).ok()?;
    let there = gguf.tensor(&format!("blk.{layer}.nextn.eh_proj.weight")).is_some();
    (says && there).then_some((layer, width))
}

/// The MTP block that `gguf` holds, a model file or a file of the block alone.
pub(crate) fn block_form(gguf: &Gguf) -> Option<BlockForm> {
    let (layer, width) = mtp_layer(gguf)?;
    let arch = MTP_ARCHITECTURE;
    let meta = GgufBuilder::new()
        .str("general.architecture", arch)
        .u32(&format!("{arch}.block_count"), layer + 1)
        .u32(&format!("{arch}.embedding_length"), width);
    let prefix = format!("blk.{layer}.");
    let holds = Box::new(move |name: &str| name.starts_with(&prefix));
    Some(BlockForm { meta, experts: false, holds })
}

/// Whether `gguf` is a file of an MTP block alone: one of [`MTP_ARCHITECTURE`], or one of the model's
/// architecture that holds the block as the layer after the model's and none of the model's (the
/// model's own MTP files on Hugging Face, which carry a copy of the embedding and the head).
pub fn is_mtp_file(gguf: &Gguf) -> bool {
    match gguf.architecture() {
        Some(MTP_ARCHITECTURE) => true,
        Some(super::config::ARCHITECTURE) => {
            mtp_layer(gguf).is_some() && gguf.tensor("blk.0.attn_norm.weight").is_none()
        }
        _ => false,
    }
}

/// Every weight of a `qwen35` model.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Token embeddings, `n_vocab` rows of `n_embd` (`token_embd.weight`).
    pub token_embd: Matrix<'g>,
    /// The final RMS norm (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// The output head, `n_embd` to `n_vocab`; `None` when the model has none
    /// of its own and uses `token_embd` (`output.weight`).
    pub output: Option<Matrix<'g>>,
    /// The blocks, `config.n_layer` of them.
    pub layers: Vec<Layer<'g>>,
    /// The next-token-prediction block, when the configuration has one.
    pub nextn: Option<NextnWeights<'g>>,
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the tensors of `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let t = &mut table;
        let c = config;
        let (n_embd, n_vocab) = (c.n_embd, c.n_vocab);

        let token_embd = t.matrix("token_embd.weight", n_embd, n_vocab)?;
        let output_norm = t.vector("output_norm.weight", n_embd)?;
        let output = t.optional_matrix("output.weight", n_embd, n_vocab)?;

        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in 0..c.n_layer {
            let block = block(t, c, layer)?;
            let mixer = if c.is_attention(layer) {
                Mixer::Attention(attention(t, c, layer)?)
            } else {
                Mixer::Recurrent(recurrent(t, c, layer)?)
            };
            layers.push(Layer { block, mixer });
        }

        let nextn = if c.n_nextn == 1 { Some(nextn(t, c, c.n_layer)?) } else { None };

        table.finish(OF, |_| true)?;
        Ok(Self { token_embd, output_norm, output, layers, nextn })
    }

    /// The same weights with the MTP block of `file`, a file of its own
    /// ([`is_mtp_file`]: the block's tensors under the names the model file
    /// gives them, `blk.<n_layer>.*`), in place of the model file's own block
    /// if it has one. A copy of the model's embedding, head and last norm in
    /// the file is left: the block uses the model's.
    pub fn with_mtp_file(mut self, file: &'g Gguf, c: &Config) -> Result<Self> {
        self.nextn = Some(mtp_of_file(file, c)?);
        Ok(self)
    }

    /// The matrix that turns the final hidden state into logits.
    pub fn head(&self) -> &Matrix<'g> {
        self.output.as_ref().unwrap_or(&self.token_embd)
    }

    /// The tensors by role, as the dense pipeline reads them: a copy of the small vectors,
    /// the matrices still borrowed from the file. [`Tensors::from`] takes them without a copy.
    pub fn tensors(&self) -> Tensors<'g> {
        self.clone().into()
    }
}

/// The MTP block of `file`, a file of its own ([`is_mtp_file`]), for a model of configuration
/// `c`; refused by what it is when it is no such file or its shape is not the model's.
pub(crate) fn mtp_of_file<'g>(file: &'g Gguf, c: &Config) -> Result<NextnWeights<'g>> {
    let arch = file.architecture().unwrap_or("none");
    if !is_mtp_file(file) {
        return Err(Error::NotAnMtpFile { found: arch.to_owned() });
    }
    let key = |what: &str| file.u64(&format!("{arch}.{what}"));
    let (blocks, width) = (key("block_count"), key("embedding_length"));
    if blocks != Some(c.n_layer as u64 + 1) || width != Some(c.n_embd as u64) {
        return Err(Error::MtpFileShape {
            blocks: blocks.unwrap_or(0),
            width: width.unwrap_or(0),
            n_layer: c.n_layer,
            n_embd: c.n_embd,
        });
    }
    let mut table = Table::new(file);
    let block = nextn(&mut table, c, c.n_layer)?;
    for copy in ["token_embd.weight", "output.weight"] {
        table.find(copy, &[c.n_embd as u64, c.n_vocab as u64])?;
    }
    table.find("output_norm.weight", &[c.n_embd as u64])?;
    table.finish(OF, |_| true)?;
    Ok(block)
}

// What the dense pipeline reads of a `qwen35` model is its tensors by role
// (`crate::pipeline::tensors`): the names of the file stay here.

impl<'g> From<Weights<'g>> for Tensors<'g> {
    fn from(w: Weights<'g>) -> Self {
        Tensors {
            embedding: w.token_embd,
            output_norm: w.output_norm,
            output: w.output,
            layers: w.layers.into_iter().map(LayerTensors::from).collect(),
            mtp: w.nextn.map(|n| DraftBlock::Layer(Box::new(n.into()))),
            head_mixer: None,
            inbound: None,
        }
    }
}

impl<'g> From<Layer<'g>> for LayerTensors<'g> {
    fn from(l: Layer<'g>) -> Self {
        let mixer = match l.mixer {
            Mixer::Recurrent(r) => MixerTensors::Recurrent(r.into()),
            Mixer::Attention(a) => MixerTensors::Attention(a.into()),
        };
        let (mixer_norm, ffn_norm, ffn) = block_roles(l.block);
        LayerTensors {
            mixer_norm,
            ffn_norm,
            post_mixer_norm: None,
            post_ffn_norm: None,
            mixer,
            ffn: FeedForwardTensors::Dense(ffn),
            streams: None,
            lookup: None,
        }
    }
}

/// The norms in front of the two halves of a block, and its feed-forward part.
fn block_roles(b: Block<'_>) -> (Vec<f32>, Vec<f32>, FfnTensors<'_>) {
    let ffn = FfnTensors { gate: Some(b.ffn_gate), up: b.ffn_up, down: b.ffn_down };
    (b.attn_norm, b.post_attention_norm, ffn)
}

impl<'g> From<RecurrentWeights<'g>> for RecurrentTensors<'g> {
    fn from(r: RecurrentWeights<'g>) -> Self {
        let RecurrentWeights { qkv, gate, conv, dt_bias, a, beta, alpha, norm, out } = r;
        let qkv = crate::pipeline::Projection::One(qkv);
        RecurrentTensors { qkv, gate, conv, dt_bias, a, beta, alpha, norm, out }
    }
}

impl<'g> From<AttentionWeights<'g>> for AttentionTensors<'g> {
    fn from(a: AttentionWeights<'g>) -> Self {
        let AttentionWeights { q, k, v, out, q_norm, k_norm } = a;
        AttentionTensors {
            q,
            gate: GateTensors::InQuery,
            k,
            v,
            out,
            q_norm: Some(q_norm),
            k_norm: Some(k_norm),
            indexer: None,
        }
    }
}

impl<'g> From<NextnWeights<'g>> for MtpTensors<'g> {
    fn from(n: NextnWeights<'g>) -> Self {
        let (mixer_norm, ffn_norm, ffn) = block_roles(n.block);
        MtpTensors {
            mixer_norm,
            ffn_norm,
            attention: n.attention.into(),
            ffn,
            projection: n.eh_proj,
            embedding_norm: n.enorm,
            hidden_norm: n.hnorm,
            head_norm: n.shared_head_norm,
            embedding: n.embed_tokens,
            head: n.shared_head_head,
        }
    }
}

fn block<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<Block<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    Ok(Block {
        attn_norm: t.vector(&name("attn_norm.weight"), c.n_embd)?,
        post_attention_norm: t.vector(&name("post_attention_norm.weight"), c.n_embd)?,
        ffn_gate: t.matrix(&name("ffn_gate.weight"), c.n_embd, c.n_ff)?,
        ffn_up: t.matrix(&name("ffn_up.weight"), c.n_embd, c.n_ff)?,
        ffn_down: t.matrix(&name("ffn_down.weight"), c.n_ff, c.n_embd)?,
    })
}

fn attention<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<AttentionWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let (q_dim, kv_dim) = c.attention_dims();
    Ok(AttentionWeights {
        q: t.matrix(&name("attn_q.weight"), c.n_embd, q_dim * 2)?,
        k: t.matrix(&name("attn_k.weight"), c.n_embd, kv_dim)?,
        v: t.matrix(&name("attn_v.weight"), c.n_embd, kv_dim)?,
        out: t.matrix(&name("attn_output.weight"), q_dim, c.n_embd)?,
        q_norm: t.vector(&name("attn_q_norm.weight"), c.attention.head_dim)?,
        k_norm: t.vector(&name("attn_k_norm.weight"), c.attention.head_dim)?,
    })
}

fn recurrent<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<RecurrentWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let r = &c.recurrent;
    let n_v = r.n_v_heads;
    Ok(RecurrentWeights {
        qkv: t.matrix(&name("attn_qkv.weight"), c.n_embd, r.conv_dim())?,
        gate: t.matrix(&name("attn_gate.weight"), c.n_embd, r.value_dim())?,
        conv: t.floats(&name("ssm_conv1d.weight"), &[r.conv_kernel as u64, r.conv_dim() as u64])?,
        dt_bias: t.vector(&name("ssm_dt.bias"), n_v)?,
        a: t.vector(&name("ssm_a"), n_v)?,
        beta: t.matrix(&name("ssm_beta.weight"), c.n_embd, n_v)?,
        alpha: t.matrix(&name("ssm_alpha.weight"), c.n_embd, n_v)?,
        norm: t.vector(&name("ssm_norm.weight"), r.head_v_dim)?,
        out: t.matrix(&name("ssm_out.weight"), r.value_dim(), c.n_embd)?,
    })
}

fn nextn<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<NextnWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let n_embd = c.n_embd;
    Ok(NextnWeights {
        block: block(t, c, layer)?,
        attention: attention(t, c, layer)?,
        eh_proj: t.matrix(&name("nextn.eh_proj.weight"), 2 * n_embd, n_embd)?,
        enorm: t.vector(&name("nextn.enorm.weight"), n_embd)?,
        hnorm: t.vector(&name("nextn.hnorm.weight"), n_embd)?,
        shared_head_norm: t
            .optional_floats(&name("nextn.shared_head_norm.weight"), &[n_embd as u64])?,
        embed_tokens: t.optional_matrix(&name("nextn.embed_tokens.weight"), n_embd, c.n_vocab)?,
        shared_head_head: t.optional_matrix(
            &name("nextn.shared_head_head.weight"),
            n_embd,
            c.n_vocab,
        )?,
    })
}
