//! The weights of a `nemochonk` model: which tensors there are, of which shape,
//! and where their bytes are (`docs/dev/studies/mistral-5-nano.md`, the tables
//! of sections 3 and 4).
//!
//! The table is built against a [`Config`] and is exact: a tensor that is
//! missing, has other dimensions than the configuration gives it, cannot be
//! decoded, or is in the file without being part of the architecture is an
//! error that names it.
//!
//! Nothing large is read when the table is built. Matrices stay as the stored
//! blocks, borrowed from the mapped file, and are decoded row by row when they
//! are used; an expert's when a token asks for it. Only the small vectors are
//! decoded to `f32` once.

use ares_gguf::{Gguf, GgufBuilder};

use crate::architectures::BlockForm;
use crate::files::Table;
pub use crate::files::{ExpertStack, Matrix};
use crate::nemochonk::config::{
    ARCHITECTURE, Attention, Config, Delta, Experts, FeedForward, Layer as LayerConfig,
    Mixer as MixerConfig,
};
use crate::nemochonk::error::{Error, Result};
use crate::pipeline::{
    AttentionTensors, BlockResidual, Columns, ExpertTensors, FeedForwardTensors, FfnTensors,
    FixedMixer, FixedRead, GateTensors, InboundTensors, IndexerTensors, LatentTensors,
    LayerStreams, LayerTensors, MixerTensors, NormTensors, Projection, RecurrentTensors,
    SharedTensors, StreamMixerTensors, StreamsBlockTensors, Tensors,
};

/// What a tensor of the file that the table does not take is not part of.
const OF: &str = "the nemochonk architecture";

/// How one half of a layer reads the residual streams and writes back to them.
/// The weights are constants of the layer.
#[derive(Clone, Debug)]
pub struct Streams {
    /// What the half's input takes of each stream (`hc_*_read.weight`).
    pub read: Vec<f32>,
    /// What each stream takes of the half's output (`hc_*_write.weight`).
    pub write: Vec<f32>,
    /// What each stream keeps of itself: the diagonal of `hc_*_mix.weight`.
    pub keep: Vec<f32>,
}

/// The weights of a recurrent mixer. Keys, values, `beta` and the taps hold the
/// first update of all heads, then the second, then the third.
#[derive(Clone, Debug)]
pub struct DeltaWeights<'g> {
    /// Queries, `N` to `heads * key` (`attn_q.weight`).
    pub q: Matrix<'g>,
    /// Keys, `N` to `updates * heads * key` (`attn_k.weight`).
    pub k: Matrix<'g>,
    /// Values, `N` to `updates * heads * value` (`attn_v.weight`).
    pub v: Matrix<'g>,
    /// The output gate, `N` to `heads * value` (`attn_gate.weight`).
    pub gate: Matrix<'g>,
    /// The output projection, `heads * value` to `N` (`attn_output.weight`).
    pub out: Matrix<'g>,
    /// Decay input, `N` to `heads` (`ssm_alpha.weight`).
    pub alpha: Matrix<'g>,
    /// Write strength input, `N` to `updates * heads` (`ssm_beta.weight`).
    pub beta: Matrix<'g>,
    /// The convolution, `conv_kernel` taps for each channel of queries, keys
    /// and values, channel-major (`ssm_conv1d.weight`); the last tap multiplies
    /// the newest input.
    pub conv: Vec<f32>,
    /// The factor of each head's decay exponent, a negative number
    /// (`ssm_a.weight`).
    pub a: Vec<f32>,
    /// Bias added to the decay input of each head (`ssm_dt.bias`).
    pub dt_bias: Vec<f32>,
    /// Weight of the output norm, a value for each output of each head
    /// (`ssm_norm.weight`).
    pub norm: Vec<f32>,
}

/// The weights of an attention mixer with its indexer.
#[derive(Clone, Debug)]
pub struct AttentionWeights<'g> {
    /// Queries, `N` to `heads * head_dim` (`attn_q.weight`).
    pub q: Matrix<'g>,
    /// The key, `N` to `head_dim` (`attn_k.weight`).
    pub k: Matrix<'g>,
    /// The value, `N` to `head_dim` (`attn_v.weight`).
    pub v: Matrix<'g>,
    /// The output projection, `heads * head_dim` to `N`
    /// (`attn_output.weight`).
    pub out: Matrix<'g>,
    /// The indexer's queries, `N` to `heads * key`, of the normed input
    /// (`indexer.attn_q_b.weight`).
    pub indexer_q: Matrix<'g>,
    /// The indexer's key, `N` to `key` (`indexer.attn_k.weight`).
    pub indexer_k: Matrix<'g>,
    /// The weight of each query head's score, `N` to `heads`
    /// (`indexer.proj.weight`).
    pub indexer_proj: Matrix<'g>,
    /// The layer norm in front of the queries' product, weight and bias of `N`
    /// values (`indexer.q_norm`).
    pub indexer_q_norm: [Vec<f32>; 2],
    /// The layer norm behind the key's product, weight and bias of `key` values
    /// (`indexer.k_norm`).
    pub indexer_k_norm: [Vec<f32>; 2],
}

/// What differs between the two kinds of layer.
#[derive(Clone, Debug)]
pub enum Mixer<'g> {
    /// A recurrent layer.
    Delta(DeltaWeights<'g>),
    /// An attention layer.
    Attention(AttentionWeights<'g>),
}

/// A feed-forward part of two matrices, `down act(up x)`: a dense layer's and
/// the shared expert.
#[derive(Clone, Debug)]
pub struct DenseFfn<'g> {
    /// Up projection, `N` to the inner width.
    pub up: Matrix<'g>,
    /// Down projection, the inner width to `N`.
    pub down: Matrix<'g>,
}

/// The mixture of experts of one layer.
#[derive(Clone, Debug)]
pub struct Moe<'g> {
    /// Weight of the norm of what router and experts read
    /// (`ffn_pre_exp_norm.weight`).
    pub norm: Vec<f32>,
    /// The router, `N` to the experts (`ffn_gate_inp.weight`).
    pub router: Matrix<'g>,
    /// Added to each expert's score for the choice alone (`exp_probs_b.bias`).
    pub bias: Vec<f32>,
    /// The experts' input, `N` to the latent width (`ffn_latent_down.weight`).
    pub latent_down: Matrix<'g>,
    /// Up projection of the routed experts, each latent to inner width
    /// (`ffn_up_exps.weight`).
    pub up: ExpertStack<'g>,
    /// Down projection of the routed experts, each inner to latent width
    /// (`ffn_down_exps.weight`).
    pub down: ExpertStack<'g>,
    /// Weight of the norm of the experts' sum (`ffn_routed_norm.weight`).
    pub routed_norm: Vec<f32>,
    /// The experts' output, the latent width to `N` (`ffn_latent_up.weight`).
    pub latent_up: Matrix<'g>,
    /// The shared expert (`ffn_up_shexp.weight`, `ffn_down_shexp.weight`).
    pub shared: DenseFfn<'g>,
}

/// The second half of a layer.
#[derive(Clone, Debug)]
pub enum FeedForwardWeights<'g> {
    /// A dense part (`ffn_up.weight`, `ffn_down.weight`).
    Dense(DenseFfn<'g>),
    /// The mixture of experts.
    Experts {
        /// What router and experts take of each stream as it is in front of the
        /// layer's mixer (`hc_moe_read.weight`).
        read: Vec<f32>,
        /// Its weights (boxed: they are much larger than a dense part's).
        moe: Box<Moe<'g>>,
    },
}

/// The second half of a layer with its streams and its norm.
#[derive(Clone, Debug)]
pub struct Second<'g> {
    /// How the half reads and writes the streams (`hc_ffn_*`).
    pub streams: Streams,
    /// Weight of the norm of its input (`ffn_norm.weight`); of a mixture the
    /// shared expert's.
    pub norm: Vec<f32>,
    /// What it computes.
    pub ffn: FeedForwardWeights<'g>,
}

/// One layer of the model.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// How the mixer reads and writes the streams (`hc_attn_*`).
    pub streams: Streams,
    /// Weight of the norm of the mixer's input (`attn_norm.weight`).
    pub norm: Vec<f32>,
    /// The recurrent or attention part.
    pub mixer: Mixer<'g>,
    /// The second half, `None` for a layer that is a mixer alone.
    pub second: Option<Second<'g>>,
}

/// Every weight of a `nemochonk` model.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Token embeddings, `V` rows of `N` (`token_embd.weight`).
    pub token_embd: Matrix<'g>,
    /// The output head, `N` to `V` (`output.weight`).
    pub output: Matrix<'g>,
    /// What the head's input takes of each stream (`hc_head_read.weight`).
    pub head_read: Vec<f32>,
    /// Weight of the norm in front of the head (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// The layers.
    pub layers: Vec<Layer<'g>>,
}

impl<'g> Layer<'g> {
    /// The layer's feed-forward part by role, as the pipelines read it
    /// ([`Config::feed_forward`] is its other half): without the norms and the read of the streams
    /// in front of it, which make its inputs.
    pub fn feed_forward(&self) -> FeedForwardTensors<'g> {
        match self.second.as_ref().map(|second| &second.ffn) {
            None => FeedForwardTensors::None,
            Some(FeedForwardWeights::Dense(ffn)) => FeedForwardTensors::Dense(ffn.tensors()),
            Some(FeedForwardWeights::Experts { moe, .. }) => moe.tensors(),
        }
    }
}

impl<'g> DenseFfn<'g> {
    /// By role.
    fn tensors(&self) -> FfnTensors<'g> {
        FfnTensors { gate: None, up: self.up, down: self.down }
    }
}

impl<'g> Moe<'g> {
    /// By role, without the norm of what router and experts read.
    fn tensors(&self) -> FeedForwardTensors<'g> {
        FeedForwardTensors::Experts(Box::new(ExpertTensors {
            router: self.router,
            router_bias: Some(self.bias.clone()),
            gate: None,
            up: self.up,
            down: self.down,
            latent: Some(LatentTensors {
                down: self.latent_down,
                norm: self.routed_norm.clone(),
                up: self.latent_up,
            }),
            shared: SharedTensors { scale: None, ffn: self.shared.tensors() },
        }))
    }
}

impl<'g> AttentionWeights<'g> {
    /// By role.
    fn tensors(self) -> MixerTensors<'g> {
        let norm = |[weight, bias]: [Vec<f32>; 2]| NormTensors { weight, bias: Some(bias) };
        MixerTensors::Attention(AttentionTensors {
            q: self.q,
            gate: GateTensors::None,
            k: self.k,
            v: self.v,
            out: self.out,
            q_norm: None,
            k_norm: None,
            indexer: Some(Box::new(IndexerTensors {
                q: self.indexer_q,
                k: self.indexer_k,
                q_norm: norm(self.indexer_q_norm),
                k_norm: norm(self.indexer_k_norm),
                weights: Some(self.indexer_proj),
            })),
        })
    }
}

/// The tensors of the model by role, the other half of its description
/// ([`Config::shape`](super::Config::shape)).
impl<'g> From<Weights<'g>> for Tensors<'g> {
    fn from(w: Weights<'g>) -> Self {
        let read = FixedRead { read: w.head_read, norm: w.output_norm };
        let head = FixedMixer { read, keep: Vec::new(), write: Vec::new() };
        Self {
            embedding: w.token_embd,
            output_norm: Vec::new(),
            output: Some(w.output),
            layers: w.layers.into_iter().map(LayerTensors::from).collect(),
            mtp: None,
            head_mixer: Some(StreamMixerTensors::Fixed(head)),
            inbound: None,
        }
    }
}

impl<'g> From<Layer<'g>> for LayerTensors<'g> {
    fn from(l: Layer<'g>) -> Self {
        let ffn = l.feed_forward();
        let mixed = |s: Streams, norm: Vec<f32>| {
            let read = FixedRead { read: s.read, norm };
            StreamMixerTensors::Fixed(FixedMixer { read, keep: s.keep, write: s.write })
        };
        let routed = match l.second.as_ref().map(|second| &second.ffn) {
            Some(FeedForwardWeights::Experts { read, moe }) => {
                Some(FixedRead { read: read.clone(), norm: moe.norm.clone() })
            }
            Some(FeedForwardWeights::Dense(_)) | None => None,
        };
        Self {
            mixer_norm: Vec::new(),
            ffn_norm: Vec::new(),
            post_mixer_norm: None,
            post_ffn_norm: None,
            mixer: match l.mixer {
                Mixer::Delta(d) => MixerTensors::Recurrent(RecurrentTensors {
                    qkv: Projection::Apart([d.q, d.k, d.v]),
                    gate: d.gate,
                    conv: d.conv,
                    dt_bias: d.dt_bias,
                    a: d.a,
                    beta: d.beta,
                    alpha: d.alpha,
                    norm: d.norm,
                    out: d.out,
                }),
                Mixer::Attention(a) => a.tensors(),
            },
            ffn,
            streams: Some(LayerStreams {
                mixer: mixed(l.streams, l.norm),
                ffn: l.second.map(|second| mixed(second.streams, second.norm)),
                routed,
            }),
            lookup: None,
        }
    }
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the tensors of `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let c = config;
        if c.block.is_some() && !holds_model(gguf) {
            return Err(Error::BlockAlone { layer: c.n_layer() });
        }
        let mut table = Table::new(gguf);
        let t = &mut table;
        let token_embd = t.matrix("token_embd.weight", c.n_embd, c.n_vocab)?;
        let output = t.matrix("output.weight", c.n_embd, c.n_vocab)?;
        let head_read = t.vector("hc_head_read.weight", c.n_stream)?;
        let output_norm = t.vector("output_norm.weight", c.n_embd)?;
        let layers = c
            .layers
            .iter()
            .enumerate()
            .map(|(at, layer)| load_layer(t, c, at, layer))
            .collect::<Result<Vec<_>>>()?;
        // The tensors of the MTP block behind the layers are the block's
        // ([`MtpWeights`]).
        let block = c.block.as_ref().map(|_| block_prefix(c.n_layer()));
        table.finish(OF, |name| block.as_ref().is_none_or(|block| !name.starts_with(block)))?;
        Ok(Self { token_embd, output, head_read, output_norm, layers })
    }
}

/// The weights of the model's MTP block (section 4 of the study): an attention
/// layer with experts of its own on one plain residual, and what makes its
/// input. Embedding and head are the model's.
#[derive(Clone, Debug)]
pub struct MtpWeights<'g> {
    /// The sizes of its attention.
    pub attention_shape: Attention,
    /// The sizes of its experts.
    pub experts_shape: Experts,
    /// The normed embedding of the paired token and the normed state side by
    /// side, `2 N` to `N` (`nextn.eh_proj.weight`).
    pub input: Matrix<'g>,
    /// Norm weight over the embedding (`nextn.enorm.weight`).
    pub embedding_norm: Vec<f32>,
    /// Norm weight over the state (`nextn.hnorm.weight`).
    pub state_norm: Vec<f32>,
    /// Weight of the norm of the attention's input (`attn_norm.weight`).
    pub norm: Vec<f32>,
    /// The attention.
    pub attention: AttentionWeights<'g>,
    /// Weight of the norm of the shared expert's input (`ffn_norm.weight`).
    pub ffn_norm: Vec<f32>,
    /// The experts.
    pub moe: Moe<'g>,
    /// Weight of the norm of the block's state
    /// (`nextn.shared_head_norm.weight`).
    pub output_norm: Vec<f32>,
}

impl<'g> MtpWeights<'g> {
    /// Builds the table from `gguf`, a file of the block alone or a model file
    /// that holds it behind the model's layers, for the model `config`
    /// describes. The file's own description of model and block must be that
    /// model's.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let own = Config::from_gguf(gguf)?;
        let differs = [
            (own.n_layer() != config.n_layer(), "the number of layers"),
            (own.layers != config.layers, "the layers"),
            (own.n_embd != config.n_embd, "the width"),
            (own.n_vocab != config.n_vocab, "the vocabulary"),
            (own.rms_eps != config.rms_eps, "the epsilon of the norms"),
        ];
        if let Some((_, what)) = differs.into_iter().find(|(differs, _)| *differs) {
            return Err(Error::OtherModel { what });
        }
        let Some(LayerConfig {
            mixer: MixerConfig::Attention(attention),
            ffn: FeedForward::Experts(experts),
        }) = &own.block
        else {
            return Err(Error::NoBlock);
        };
        let n = own.n_embd;
        let at = own.n_layer();
        let mut table = Table::new(gguf);
        let t = &mut table;
        let name = |what: &str| format!("{}{what}", block_prefix(at));
        let weights = Self {
            attention_shape: attention.clone(),
            experts_shape: experts.clone(),
            input: t.matrix(&name("nextn.eh_proj.weight"), 2 * n, n)?,
            embedding_norm: t.vector(&name("nextn.enorm.weight"), n)?,
            state_norm: t.vector(&name("nextn.hnorm.weight"), n)?,
            norm: t.vector(&name("attn_norm.weight"), n)?,
            attention: load_attention(t, n, at, attention)?,
            ffn_norm: t.vector(&name("ffn_norm.weight"), n)?,
            moe: load_moe(t, n, at, experts)?,
            output_norm: t.vector(&name("nextn.shared_head_norm.weight"), n)?,
        };
        if !n.is_multiple_of(weights.input.ty().block_values() as usize) {
            let what = format!(
                "{} in {} cannot be cut into the halves of its two inputs, {n} columns each",
                name("nextn.eh_proj.weight"),
                weights.input.ty()
            );
            return Err(Error::Inconsistent { what });
        }
        // A file of the block alone has the model's embedding and head a second
        // time. The block uses the model's, whose types are the model file's:
        // of the published quants one alone has the block's file's. Copies of
        // another shape are of another model.
        let in_model = holds_model(gguf);
        if !in_model {
            for copy in ["token_embd.weight", "output.weight"] {
                t.find(copy, &[n as u64, own.n_vocab as u64])?;
            }
        }
        table.finish(OF, |name| !in_model || name.starts_with(&block_prefix(at)))?;
        Ok(weights)
    }

    /// Whether `gguf` is a file of this architecture that holds the MTP block
    /// and no model.
    pub fn is_block_file(gguf: &Gguf) -> bool {
        gguf.architecture() == Some(ARCHITECTURE)
            && gguf.u64(&format!("{ARCHITECTURE}.nextn_predict_layers")) == Some(1)
            && !holds_model(gguf)
    }
}

/// The MTP block by role: a layer of the model's kind on a plain residual, whose first input is
/// the state the model's head reads.
impl<'g> From<MtpWeights<'g>> for StreamsBlockTensors<'g> {
    fn from(w: MtpWeights<'g>) -> Self {
        let n = w.input.rows();
        let half = |columns| Columns { matrix: w.input, columns };
        let ffn = w.moe.tensors();
        Self {
            residual: BlockResidual::Plain,
            inbound: InboundTensors {
                norm_embedding: w.embedding_norm,
                norm_hidden: w.state_norm,
                fc_embedding: half(0..n),
                fc_hidden: half(n..2 * n),
            },
            layer: LayerTensors {
                mixer_norm: Vec::new(),
                ffn_norm: Vec::new(),
                post_mixer_norm: None,
                post_ffn_norm: None,
                mixer: w.attention.tensors(),
                ffn,
                streams: Some(LayerStreams {
                    mixer: StreamMixerTensors::Fixed(FixedMixer::plain(w.norm)),
                    ffn: Some(StreamMixerTensors::Fixed(FixedMixer::plain(w.ffn_norm))),
                    routed: Some(FixedRead::plain(w.moe.norm)),
                }),
                lookup: None,
            },
            output_mixer: StreamMixerTensors::Fixed(FixedMixer {
                read: FixedRead::plain(w.output_norm),
                keep: Vec::new(),
                write: Vec::new(),
            }),
        }
    }
}

/// The MTP block that `gguf` holds, a model file or a file of the block alone. Every key of the
/// architecture goes with it: they describe the model the block is for.
pub(crate) fn block_form(gguf: &Gguf) -> Option<BlockForm> {
    if gguf.architecture() != Some(ARCHITECTURE) {
        return None;
    }
    let key = |what: &str| format!("{ARCHITECTURE}.{what}");
    if gguf.u64(&key("nextn_predict_layers")) != Some(1) {
        return None;
    }
    let layer = gguf.u64(&key("block_count"))?.checked_sub(1)?;
    let mut meta = gguf
        .raw_metadata()
        .filter(|(name, ..)| *name == "general.architecture" || name.starts_with(&key("")))
        .fold(GgufBuilder::new(), |meta, (name, ty, bytes)| meta.raw(name, ty, bytes));
    // Without the embedding a file says so how many tokens the model has.
    if gguf.get(&key("vocab_size")).is_none() {
        let rows = gguf.tensor("token_embd.weight")?.dims.get(1);
        meta = meta.u32(&key("vocab_size"), u32::try_from(rows).ok()?);
    }
    let prefix = block_prefix(usize::try_from(layer).ok()?);
    Some(BlockForm { meta, experts: true, holds: Box::new(move |name| name.starts_with(&prefix)) })
}

/// Whether the file has the layers of a model: every one has its mixer's norm.
fn holds_model(gguf: &Gguf) -> bool {
    gguf.tensor("blk.0.attn_norm.weight").is_some()
}

/// What the names of the tensors of layer `layer` begin with.
fn block_prefix(layer: usize) -> String {
    format!("blk.{layer}.")
}

fn load_layer<'g>(
    t: &mut Table<'g>,
    c: &Config,
    layer: usize,
    config: &LayerConfig,
) -> Result<Layer<'g>> {
    let n = c.n_embd;
    let name = |what: &str| format!("{}{what}", block_prefix(layer));
    let streams = load_streams(t, c, layer, "attn")?;
    let norm = t.vector(&name("attn_norm.weight"), n)?;
    let mixer = match &config.mixer {
        MixerConfig::Delta(delta) => Mixer::Delta(load_delta(t, n, layer, delta)?),
        MixerConfig::Attention(a) => Mixer::Attention(load_attention(t, n, layer, a)?),
    };
    let ffn = match &config.ffn {
        FeedForward::None => return Ok(Layer { streams, norm, mixer, second: None }),
        FeedForward::Dense { ff } => FeedForwardWeights::Dense(load_dense(
            t,
            [&name("ffn_up.weight"), &name("ffn_down.weight")],
            n,
            *ff,
        )?),
        FeedForward::Experts(experts) => FeedForwardWeights::Experts {
            read: t.vector(&name("hc_moe_read.weight"), c.n_stream)?,
            moe: Box::new(load_moe(t, n, layer, experts)?),
        },
    };
    let second = Second {
        streams: load_streams(t, c, layer, "ffn")?,
        norm: t.vector(&name("ffn_norm.weight"), n)?,
        ffn,
    };
    Ok(Layer { streams, norm, mixer, second: Some(second) })
}

/// The stream weights of the half `which` of a layer. The converter stores
/// what the streams keep as a matrix; one that mixes them is refused.
fn load_streams(t: &mut Table<'_>, c: &Config, layer: usize, which: &str) -> Result<Streams> {
    let hc = c.n_stream;
    let name = |what: &str| format!("{}hc_{which}_{what}.weight", block_prefix(layer));
    let mix = t.floats(&name("mix"), &[hc as u64, hc as u64])?;
    if let Some((_, &value)) =
        mix.iter().enumerate().find(|&(i, &value)| i / hc != i % hc && value != 0.0)
    {
        return Err(Error::MixedStreams { name: name("mix"), value });
    }
    Ok(Streams {
        read: t.vector(&name("read"), hc)?,
        write: t.vector(&name("write"), hc)?,
        keep: (0..hc).map(|stream| mix[stream * hc + stream]).collect(),
    })
}

fn load_delta<'g>(
    t: &mut Table<'g>,
    n: usize,
    layer: usize,
    d: &Delta,
) -> Result<DeltaWeights<'g>> {
    let name = |what: &str| format!("{}{what}", block_prefix(layer));
    Ok(DeltaWeights {
        q: t.matrix(&name("attn_q.weight"), n, d.q_dim())?,
        k: t.matrix(&name("attn_k.weight"), n, d.k_dim())?,
        v: t.matrix(&name("attn_v.weight"), n, d.v_dim())?,
        gate: t.matrix(&name("attn_gate.weight"), n, d.out_dim())?,
        out: t.matrix(&name("attn_output.weight"), d.out_dim(), n)?,
        alpha: t.matrix(&name("ssm_alpha.weight"), n, d.n_head)?,
        beta: t.matrix(&name("ssm_beta.weight"), n, d.updates * d.n_head)?,
        conv: t.floats(&name("ssm_conv1d.weight"), &[d.conv_kernel as u64, d.conv_dim() as u64])?,
        a: t.vector(&name("ssm_a.weight"), d.n_head)?,
        dt_bias: t.vector(&name("ssm_dt.bias"), d.n_head)?,
        norm: t.vector(&name("ssm_norm.weight"), d.out_dim())?,
    })
}

fn load_attention<'g>(
    t: &mut Table<'g>,
    n: usize,
    layer: usize,
    a: &Attention,
) -> Result<AttentionWeights<'g>> {
    let name = |what: &str| format!("{}{what}", block_prefix(layer));
    let ix = &a.indexer;
    let norm = |t: &mut Table<'g>, which: &str, len: usize| -> Result<[Vec<f32>; 2]> {
        Ok([
            t.vector(&name(&format!("indexer.{which}.weight")), len)?,
            t.vector(&name(&format!("indexer.{which}.bias")), len)?,
        ])
    };
    Ok(AttentionWeights {
        q: t.matrix(&name("attn_q.weight"), n, a.q_dim())?,
        k: t.matrix(&name("attn_k.weight"), n, a.head_dim)?,
        v: t.matrix(&name("attn_v.weight"), n, a.head_dim)?,
        out: t.matrix(&name("attn_output.weight"), a.q_dim(), n)?,
        indexer_q: t.matrix(&name("indexer.attn_q_b.weight"), n, ix.n_head * ix.key_dim)?,
        indexer_k: t.matrix(&name("indexer.attn_k.weight"), n, ix.key_dim)?,
        indexer_proj: t.matrix(&name("indexer.proj.weight"), n, ix.n_head)?,
        indexer_q_norm: norm(t, "q_norm", n)?,
        indexer_k_norm: norm(t, "k_norm", ix.key_dim)?,
    })
}

fn load_dense<'g>(
    t: &mut Table<'g>,
    [up, down]: [&str; 2],
    n: usize,
    ff: usize,
) -> Result<DenseFfn<'g>> {
    Ok(DenseFfn { up: t.matrix(up, n, ff)?, down: t.matrix(down, ff, n)? })
}

/// The experts of a layer, without what they take of the streams.
fn load_moe<'g>(t: &mut Table<'g>, n: usize, layer: usize, e: &Experts) -> Result<Moe<'g>> {
    let name = |what: &str| format!("{}{what}", block_prefix(layer));
    Ok(Moe {
        norm: t.vector(&name("ffn_pre_exp_norm.weight"), n)?,
        router: t.matrix(&name("ffn_gate_inp.weight"), n, e.count)?,
        bias: t.vector(&name("exp_probs_b.bias"), e.count)?,
        latent_down: t.matrix(&name("ffn_latent_down.weight"), n, e.latent)?,
        up: t.experts(&name("ffn_up_exps.weight"), e.latent, e.ff, e.count)?,
        down: t.experts(&name("ffn_down_exps.weight"), e.ff, e.latent, e.count)?,
        routed_norm: t.vector(&name("ffn_routed_norm.weight"), e.latent)?,
        latent_up: t.matrix(&name("ffn_latent_up.weight"), e.latent, n)?,
        shared: load_dense(
            t,
            [&name("ffn_up_shexp.weight"), &name("ffn_down_shexp.weight")],
            n,
            e.ff,
        )?,
    })
}
