//! The weights of a `qwen4exp` model: which tensors there are, of which shape,
//! and where their bytes are (`docs/dev/studies/qwen4exp-architecture.md`,
//! section 2.3).
//!
//! The table is built against a [`Config`] and is exact: a tensor that is
//! missing, has other dimensions than the configuration gives it, cannot be
//! decoded, or is in the file without being part of the architecture is an
//! error that names it.
//!
//! Nothing large is read when the table is built. Matrices stay as the stored
//! blocks, borrowed from the mapped file, and are decoded row by row when they
//! are used. The routed experts ([`ExpertStack`]) and the n-gram table
//! ([`NgramTable`]) are views too: an expert's rows and a table row are
//! fetched from the mapping when a token asks for them, so a file several
//! times the size of the machine's memory can be run. Only the small vectors
//! (norm weights, time-step parameters, the convolutions) are decoded to `f32`
//! once.

use std::ops::Range;

use ares_core::GgmlType;
use ares_gguf::Gguf;

pub use crate::files::Matrix;
use crate::files::{FileError, Table};
use crate::qwen4exp::config::{Config, FeedForward, NGRAM_TABLE};
use crate::qwen4exp::error::{Error, Result};

/// What a tensor of the file that the table does not take is not part of.
const OF: &str = "the qwen4exp architecture";

/// The matrices of all routed experts of one kind in a layer, as stored:
/// expert `e` is the `e`-th contiguous slab of `rows` rows. Nothing is read
/// until an expert is asked for.
///
/// A file that stores two kinds in one tensor (the MTP block's gate and up)
/// gives two stacks over the same bytes: the slabs of a stack are then `stride`
/// bytes apart and start `skip` bytes into the tensor.
#[derive(Clone, Copy, Debug)]
pub struct ExpertStack<'g> {
    ty: GgmlType,
    n_expert: usize,
    rows: usize,
    cols: usize,
    data: &'g [u8],
    /// Bytes from one expert's slab to the next, and where the first starts.
    stride: usize,
    skip: usize,
    /// Bytes of one expert's matrix.
    size: usize,
}

impl<'g> ExpertStack<'g> {
    /// The element type the experts are stored in.
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The number of experts.
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// The stored bytes of one expert's matrix.
    pub fn expert_bytes(&self) -> usize {
        self.size
    }

    /// Where the matrix of expert 0 starts in the tensor that holds the stack,
    /// and the bytes from one expert's matrix to the next: what a reader of the
    /// file needs to fetch one expert.
    pub fn span(&self) -> (usize, usize) {
        (self.skip, self.stride)
    }

    /// The matrix of expert `expert`: a view of its bytes in the mapped file.
    ///
    /// # Panics
    ///
    /// Panics when `expert` is out of range.
    pub fn expert(&self, expert: usize) -> Matrix<'g> {
        assert!(expert < self.n_expert, "the layer has {} experts", self.n_expert);
        let at = self.skip + expert * self.stride;
        Matrix::new(self.ty, self.rows, self.cols, &self.data[at..at + self.size])
    }
}

/// The n-gram table (`per_layer_token_embd.weight`), as stored. A row is
/// fetched from the mapped file when a token hashes to it.
#[derive(Clone, Copy, Debug)]
pub struct NgramTable<'g> {
    ty: GgmlType,
    rows: u64,
    row_dim: usize,
    row_bytes: usize,
    data: &'g [u8],
}

impl<'g> NgramTable<'g> {
    /// The element type the rows are stored in.
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The number of rows.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The values of one row.
    pub fn row_dim(&self) -> usize {
        self.row_dim
    }

    /// The stored bytes of row `row`.
    ///
    /// # Panics
    ///
    /// Panics when `row` is out of range.
    pub fn row_bytes(&self, row: u64) -> &'g [u8] {
        assert!(row < self.rows, "the table has {} rows", self.rows);
        let at = row as usize * self.row_bytes;
        &self.data[at..at + self.row_bytes]
    }

    /// Decodes row `row` into `out` (`row_dim` values).
    ///
    /// # Panics
    ///
    /// Panics when `row` or the length of `out` is out of range.
    pub fn decode_row(&self, row: u64, out: &mut [f32]) {
        assert_eq!(out.len(), self.row_dim, "a row has {} values", self.row_dim);
        ares_quant::dequantize(self.ty, self.row_bytes(row), out)
            .expect("the type and length of the rows were checked when the table was built");
    }
}

/// One stream mixer ("hyper-connection"): the read in front of a block and
/// the write-back weights behind it.
#[derive(Clone, Debug)]
pub struct StreamMixer<'g> {
    /// Norm weights, stream `c` at `[c * N, (c + 1) * N)` (`hc_*_norm.weight`).
    pub norm: Vec<f32>,
    /// Down projection, `D` to `LR` (`hc_*_down.weight`).
    pub down: Matrix<'g>,
    /// Up projection, `LR` to `D` (`hc_*_up.weight`).
    pub up: Matrix<'g>,
    /// Write-back weights, `D` to `hc` (`hc_*_inject.weight`); `None` for the
    /// final mixer in front of the output head.
    pub inject: Option<Matrix<'g>>,
}

/// The mixture of experts of one layer.
#[derive(Clone, Debug)]
pub struct Moe<'g> {
    /// The router, `N` to `E` (`ffn_gate_inp.weight`).
    pub router: Matrix<'g>,
    /// Gate of the routed experts, each `N` to `FF` (`ffn_gate_exps.weight`).
    pub gate: ExpertStack<'g>,
    /// Up projection of the routed experts, each `N` to `FF`
    /// (`ffn_up_exps.weight`).
    pub up: ExpertStack<'g>,
    /// Down projection of the routed experts, each `FF` to `N`
    /// (`ffn_down_exps.weight`).
    pub down: ExpertStack<'g>,
    /// The scalar gate of the shared expert, `N` values
    /// (`ffn_gate_inp_shexp.weight`).
    pub shared_gate_inp: Vec<f32>,
    /// Gate of the shared expert (`ffn_gate_shexp.weight`).
    pub shared_gate: Matrix<'g>,
    /// Up projection of the shared expert (`ffn_up_shexp.weight`).
    pub shared_up: Matrix<'g>,
    /// Down projection of the shared expert (`ffn_down_shexp.weight`).
    pub shared_down: Matrix<'g>,
}

/// A dense feed-forward part, `down (silu(gate x) * (up x))`: the dense Qwen4's in place of
/// the experts.
#[derive(Clone, Debug)]
pub struct DenseFfn<'g> {
    /// Gate, `N` to `FF` (`ffn_gate.weight`).
    pub gate: Matrix<'g>,
    /// Up projection, `N` to `FF` (`ffn_up.weight`).
    pub up: Matrix<'g>,
    /// Down projection, `FF` to `N` (`ffn_down.weight`).
    pub down: Matrix<'g>,
}

/// The feed-forward part of a layer ([`FeedForward`]).
#[derive(Clone, Debug)]
pub enum FeedForwardWeights<'g> {
    /// The mixture of experts (boxed: it is much larger than a dense part).
    Experts(Box<Moe<'g>>),
    /// A dense one.
    Dense(DenseFfn<'g>),
}

/// The weights of a recurrent layer.
#[derive(Clone, Debug)]
pub struct RecurrentWeights<'g> {
    /// Query, key and value in one projection, `N` to `CG`
    /// (`attn_qkv.weight`).
    pub qkv: Matrix<'g>,
    /// The output gate `z`, `N` to `GV * S` (`attn_gate.weight`).
    pub gate: Matrix<'g>,
    /// The convolution, `conv_kernel` taps for each of `CG` channels,
    /// channel-major (`ssm_conv1d.weight`); the last tap multiplies the newest
    /// input.
    pub conv: Vec<f32>,
    /// Bias added to the decay input of each value head (`ssm_dt.bias`).
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` of each value head, a negative number (`ssm_a`).
    pub a: Vec<f32>,
    /// Write strength input, `N` to `GV` (`ssm_beta.weight`).
    pub beta: Matrix<'g>,
    /// Decay input, `N` to `GV` (`ssm_alpha.weight`).
    pub alpha: Matrix<'g>,
    /// Weight of the output norm over a value head, `S` values, shared by all
    /// heads (`ssm_norm.weight`).
    pub norm: Vec<f32>,
    /// Output projection, `GV * S` to `N` (`ssm_out.weight`).
    pub out: Matrix<'g>,
}

/// The weights of an attention layer with its indexer.
#[derive(Clone, Debug)]
pub struct AttentionWeights<'g> {
    /// Query and output gate, `N` to `H * HD * 2`: per head the query, then
    /// the gate (`attn_q.weight`).
    pub q: Matrix<'g>,
    /// Key, `N` to `HKV * HD` (`attn_k.weight`).
    pub k: Matrix<'g>,
    /// Value, `N` to `HKV * HD` (`attn_v.weight`).
    pub v: Matrix<'g>,
    /// Output projection, `H * HD` to `N` (`attn_output.weight`).
    pub out: Matrix<'g>,
    /// Norm weight over each query head (`attn_q_norm.weight`).
    pub q_norm: Vec<f32>,
    /// Norm weight over each key head (`attn_k_norm.weight`).
    pub k_norm: Vec<f32>,
    /// Indexer queries, `N` to `IH * ID` (`indexer.q_proj.weight`).
    pub indexer_q: Matrix<'g>,
    /// The raw indexer key, `N` to `ID` (`indexer.k_proj.weight`).
    pub indexer_k: Matrix<'g>,
    /// Norm weight over each indexer query head (`indexer.q_norm.weight`).
    pub indexer_q_norm: Vec<f32>,
    /// Norm weight over a pooled key (`indexer.k_norm.weight`).
    pub indexer_k_norm: Vec<f32>,
}

/// The weights of the hashed n-gram embedding of its layer.
#[derive(Clone, Debug)]
pub struct NgramWeights<'g> {
    /// Gathered rows to a key per stream, `N` to `D` (`ple_key.weight`).
    pub key: Matrix<'g>,
    /// Gathered rows to a value, `N` to `N` (`ple_value.weight`).
    pub value: Matrix<'g>,
    /// Norm weights of the key, per stream (`ple_norm_key.weight`).
    pub norm_key: Vec<f32>,
    /// Norm weights of the residual as the query (`ple_norm_query.weight`).
    pub norm_query: Vec<f32>,
    /// Norm weights in front of the convolution (`ple_norm_conv.weight`).
    pub norm_conv: Vec<f32>,
    /// The convolution, `conv_kernel` taps for each of `D` channels,
    /// channel-major (`ple_conv1d.weight`); the last tap multiplies the
    /// newest input.
    pub conv: Vec<f32>,
}

/// What differs between the two kinds of layer.
#[derive(Clone, Debug)]
pub enum Mixer<'g> {
    /// A recurrent layer.
    Recurrent(RecurrentWeights<'g>),
    /// An attention layer.
    Attention(AttentionWeights<'g>),
}

/// One layer of the model.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// The stream mixer around the recurrent or attention part (`hc_attn_*`).
    pub attn_mixer: StreamMixer<'g>,
    /// The stream mixer around the mixture of experts (`hc_ffn_*`).
    pub ffn_mixer: StreamMixer<'g>,
    /// The recurrent or attention part.
    pub mixer: Mixer<'g>,
    /// The feed-forward part: the mixture of experts, or a dense one.
    pub ffn: FeedForwardWeights<'g>,
    /// The n-gram embedding, on the layer that has it.
    pub ngram: Option<NgramWeights<'g>>,
}

impl<'g> Layer<'g> {
    /// The mixture of experts.
    ///
    /// # Panics
    ///
    /// Panics for a layer with a dense feed-forward part. The mixture pipeline, which reads
    /// this, opens only models with experts ([`Config::mixture_only`]).
    pub fn moe(&self) -> &Moe<'g> {
        match &self.ffn {
            FeedForwardWeights::Experts(moe) => moe,
            FeedForwardWeights::Dense(_) => panic!("a dense qwen4exp layer has no experts"),
        }
    }
}

/// Every weight of a `qwen4exp` model.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Token embeddings, `V` rows of `N` (`token_embd.weight`).
    pub token_embd: Matrix<'g>,
    /// The output head, `N` to `V` (`output.weight`).
    pub output: Matrix<'g>,
    /// The final mixer in front of the head (`output_hc_*`), without inject.
    pub output_mixer: StreamMixer<'g>,
    /// The n-gram table, when the model has the n-gram embedding.
    pub ngram_table: Option<NgramTable<'g>>,
    /// The layers, `config.n_layer` of them.
    pub layers: Vec<Layer<'g>>,
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the tensors of `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let t = &mut table;
        let c = config;
        let (n, wide) = (c.n_embd, c.wide());

        let token_embd = t.matrix("token_embd.weight", n, c.n_vocab)?;
        let output = t.matrix("output.weight", n, c.n_vocab)?;
        let output_mixer = StreamMixer {
            norm: t.vector("output_hc_norm.weight", wide)?,
            down: t.matrix("output_hc_down.weight", wide, c.mixer_rank)?,
            up: t.matrix("output_hc_up.weight", c.mixer_rank, wide)?,
            inject: None,
        };
        let ngram_table = match &c.ngram {
            Some(ngram) => Some(ngram_table(t, ngram.row_dim, ngram.table_rows)?),
            None => None,
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in 0..c.n_layer {
            let mixer = if c.is_attention(layer) {
                Mixer::Attention(attention(t, c, layer)?)
            } else {
                Mixer::Recurrent(recurrent(t, c, layer)?)
            };
            let ngram = match &c.ngram {
                Some(ngram) if ngram.layer == layer => Some(ngram_weights(t, c, layer)?),
                _ => None,
            };
            layers.push(Layer {
                attn_mixer: stream_mixer(t, c, layer, "attn")?,
                ffn_mixer: stream_mixer(t, c, layer, "ffn")?,
                mixer,
                ffn: feed_forward(t, c, layer, c.feed_forward[layer])?,
                ngram,
            });
        }

        // A file that carries the MTP block has its tensors besides the
        // model's ([`MtpWeights`]): under `mtp.` as Strata packs it, or as the
        // layer after the model's (`nextn_predict_layers`).
        let block = MtpForm::Named { layer: c.n_layer, in_model: true };
        table.finish(OF, |name| {
            !name.starts_with(MTP_PREFIX) && !(c.n_nextn == 1 && block.holds(name))
        })?;
        Ok(Self { token_embd, output, output_mixer, ngram_table, layers })
    }
}

/// The weights of the model's MTP block (section 4 of the specification):
/// one layer of the attention kind with its own mixture of experts (a dense
/// feed-forward part in a dense model's block), the two projections that make
/// its input, and its own final mixer. Its output head is the model's.
#[derive(Clone, Debug)]
pub struct MtpWeights<'g> {
    /// Norm weight over the embedding of the paired token, `N` values
    /// (`pre_fc_norm_embedding`).
    pub norm_embedding: Vec<f32>,
    /// Norm weights over the trunk's residual, stream `c` at
    /// `[c * N, (c + 1) * N)` (`pre_fc_norm_hidden`).
    pub norm_hidden: Vec<f32>,
    /// The projection of the normed embedding, `N` to `N` (`fc_embedding`).
    pub fc_embedding: Projection<'g>,
    /// The projection of each normed stream, `N` to `N` (`fc_hidden`).
    pub fc_hidden: Projection<'g>,
    /// The block: an attention layer without the n-gram embedding.
    pub layer: Layer<'g>,
    /// The block's own final mixer in front of the model's head, without
    /// inject (`hyper_connection_mixer`).
    pub output_mixer: StreamMixer<'g>,
    /// The tensors that hold gate, up and down of the routed experts (gate and
    /// up are one tensor in a file of Strata's packing); `None` in a dense
    /// model's block.
    expert_tensors: Option<[String; 3]>,
}

/// One of the MTP block's two input projections, `N` to `N`: columns of every
/// row of a stored matrix. A file of Strata's packing stores each as a matrix
/// of its own (`fc_embedding`, `fc_hidden`, all its columns); a file of the
/// fork's names stores the two side by side as one (`nextn.eh_proj`, `N` rows
/// of `2N` values, the embedding's columns first).
#[derive(Clone, Debug)]
pub struct Projection<'g> {
    /// The stored matrix.
    pub matrix: Matrix<'g>,
    /// The columns of every row of it that are this projection's.
    pub columns: Range<usize>,
}

impl Projection<'_> {
    /// The number of outputs.
    pub fn rows(&self) -> usize {
        self.matrix.rows()
    }

    /// The number of inputs.
    pub fn cols(&self) -> usize {
        self.columns.len()
    }

    /// Decodes the projection's values of row `row` into `out` (`cols`
    /// values).
    ///
    /// # Panics
    ///
    /// Panics when `row` or the length of `out` is out of range.
    pub fn decode_row(&self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols(), "a row has {} values", self.cols());
        if self.columns.len() == self.matrix.cols() {
            return self.matrix.decode_row(row, out);
        }
        let mut whole = vec![0.0; self.matrix.cols()];
        self.matrix.decode_row(row, &mut whole);
        out.copy_from_slice(&whole[self.columns.clone()]);
    }
}

/// The value of `general.architecture` in a file that holds an MTP block as
/// Strata packs it: the checkpoint's tensor names under `mtp.`, norm weights
/// as the checkpoint has them, gate and up of the routed experts in one tensor
/// and the indexer's two projections in one.
pub const MTP_ARCHITECTURE: &str = "qwen4exp-mtp";

/// The names of the MTP block's tensors begin with this, in its own file and
/// in a model file that carries it.
const MTP_PREFIX: &str = "mtp.";

/// How a file holds the MTP block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MtpForm {
    /// As Strata packs it: a file of the architecture [`MTP_ARCHITECTURE`],
    /// or (`in_model`) a model file with the same tensors among the model's.
    Packed { in_model: bool },
    /// Under the fork's names, the block as layer `layer` of a file of the
    /// model's architecture (`nextn_predict_layers` 1, `block_count` the
    /// model's layers and one): alone (the model's own MTP files on Hugging
    /// Face, `mtp-<model>-*.gguf`, made by llama.cpp's converter), or
    /// (`in_model`) after the model's layers in a model file (Unsloth's files
    /// of Qwen4-35B-A3B). Its norm weights hold `1 + w`, as the model's do.
    Named { layer: usize, in_model: bool },
}

impl MtpForm {
    /// How `gguf` holds the block; `None` when it is no file of a block or of
    /// the model.
    pub(crate) fn of(gguf: &Gguf) -> Option<Self> {
        let model = super::config::ARCHITECTURE;
        match gguf.architecture()? {
            MTP_ARCHITECTURE => Some(Self::Packed { in_model: false }),
            found if found != model => None,
            _ => {
                let key = |what: &str| gguf.u64(&format!("{model}.{what}"));
                let layer = match (key("nextn_predict_layers"), key("block_count")) {
                    (Some(1), Some(blocks)) if blocks > 0 => Some(blocks as usize - 1),
                    _ => None,
                };
                let named = layer.filter(|layer| {
                    gguf.tensor(&format!("blk.{layer}.nextn.eh_proj.weight")).is_some()
                });
                // Every layer of the model has its mixers' norms; a file of the block alone
                // has the block's layer only.
                let in_model = gguf.tensor("blk.0.hc_attn_norm.weight").is_some();
                Some(match named {
                    Some(layer) => Self::Named { layer, in_model },
                    None => Self::Packed { in_model: true },
                })
            }
        }
    }

    /// Whether a tensor of the file is one of the block's.
    pub(crate) fn holds(self, name: &str) -> bool {
        match self {
            Self::Packed { in_model } => !in_model || name.starts_with(MTP_PREFIX),
            Self::Named { layer, .. } => {
                name.strip_prefix("blk.").and_then(|rest| rest.split_once('.')).map(|(at, _)| at)
                    == Some(&*layer.to_string())
            }
        }
    }
}

impl MtpWeights<'_> {
    /// Whether the model file `gguf` carries the MTP block among its tensors:
    /// under `mtp.` as Strata packs it, or as the layer after the model's.
    pub fn in_model_file(gguf: &Gguf) -> bool {
        gguf.tensor("mtp.fc_embedding.weight").is_some()
            || matches!(MtpForm::of(gguf), Some(MtpForm::Named { in_model: true, .. }))
    }

    /// Whether `gguf` is a file of an MTP block of this architecture alone:
    /// one of [`MTP_ARCHITECTURE`], or one of the model's architecture that
    /// holds the block under the fork's names (`blk.<n>.nextn.*`, as the
    /// model's own MTP files are made).
    pub fn is_block_file(gguf: &Gguf) -> bool {
        matches!(
            MtpForm::of(gguf),
            Some(MtpForm::Packed { in_model: false } | MtpForm::Named { in_model: false, .. })
        )
    }

    /// The bytes of the block's tensors in `gguf`: a file of the block, or a
    /// model file that carries it. The copies of the model's embedding and
    /// head that a file of the block alone may carry are not the block's.
    pub fn file_bytes(gguf: &Gguf) -> u64 {
        let form = MtpForm::of(gguf).unwrap_or(MtpForm::Packed { in_model: false });
        gguf.tensors().iter().filter(|t| form.holds(&t.name)).map(|t| t.size).sum()
    }

    /// The bytes of the block's tensors in `gguf` but its experts': what lies on the device
    /// for good, while the experts are in the tiers of the expert store.
    pub fn dense_file_bytes(gguf: &Gguf) -> u64 {
        let form = MtpForm::of(gguf).unwrap_or(MtpForm::Packed { in_model: false });
        let tensors = gguf.tensors().iter().filter(|t| form.holds(&t.name));
        tensors.filter(|t| !t.name.contains("_exps")).map(|t| t.size).sum()
    }
}

impl<'g> MtpWeights<'g> {
    /// Builds the table from the tensors of `gguf`, a file of the block (of
    /// the architecture [`MTP_ARCHITECTURE`], or of the model's under the
    /// fork's names) or a model file that carries its block as Strata packs
    /// it, for the model `config` describes: every shape must be that of the
    /// model's own attention layers.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let found = gguf.architecture().unwrap_or_default();
        let in_model = match MtpForm::of(gguf) {
            Some(MtpForm::Packed { in_model }) => in_model,
            Some(MtpForm::Named { layer, in_model }) => {
                return Self::load_named(gguf, config, layer, in_model);
            }
            None => {
                return Err(Error::NotAnMtpBlock {
                    found: found.to_owned(),
                    expected: MTP_ARCHITECTURE,
                });
            }
        };
        let mut table = Table::new(gguf);
        let t = &mut table;
        let c = config;
        let (n, wide, ix) = (c.n_embd, c.wide(), &c.indexer);
        let (q_dim, kv_dim) = c.attention_dims();
        let layer = |what: &str| format!("mtp.layers.0.{what}");
        let mixer = |t: &mut Table<'g>, prefix: &str, inject: bool| {
            let name = |what: &str| format!("{prefix}.{what}");
            Ok::<_, Error>(StreamMixer {
                norm: norm_plus_one(t, &name("hc_norm.weight"), wide)?,
                down: t.matrix(&name("input_mix_weight_down.weight"), wide, c.mixer_rank)?,
                up: t.matrix(&name("input_mix_weight_up.weight"), c.mixer_rank, wide)?,
                inject: if inject {
                    Some(t.matrix(&name("block_inject_weight.weight"), wide, c.n_stream)?)
                } else {
                    None
                },
            })
        };
        let attn_mixer = mixer(t, &layer("attn_hyper_connection"), true)?;
        let ffn_mixer = mixer(t, &layer("mlp_hyper_connection"), true)?;
        let output_mixer = mixer(t, "mtp.hyper_connection_mixer", false)?;
        // Query rows first, then the rows of the raw key.
        let (iq, ik) = (ix.n_head * ix.key_dim, ix.key_dim);
        let indexer = t.matrix(&layer("self_attn.indexer.index_qk_proj.weight"), n, iq + ik)?;
        let attention = AttentionWeights {
            q: t.matrix(&layer("self_attn.q_proj.weight"), n, q_dim * 2)?,
            k: t.matrix(&layer("self_attn.k_proj.weight"), n, kv_dim)?,
            v: t.matrix(&layer("self_attn.v_proj.weight"), n, kv_dim)?,
            out: t.matrix(&layer("self_attn.o_proj.weight"), q_dim, n)?,
            q_norm: norm_plus_one(t, &layer("self_attn.q_norm.weight"), c.attention.head_dim)?,
            k_norm: norm_plus_one(t, &layer("self_attn.k_norm.weight"), c.attention.head_dim)?,
            indexer_q: indexer.slice(0..iq),
            indexer_k: indexer.slice(iq..iq + ik),
            indexer_q_norm: norm_plus_one(
                t,
                &layer("self_attn.indexer.q_layernorm.weight"),
                ix.key_dim,
            )?,
            indexer_k_norm: norm_plus_one(
                t,
                &layer("self_attn.indexer.k_layernorm.weight"),
                ix.key_dim,
            )?,
        };
        // A dense model's block has transformers' names of the dense Qwen4's feed-forward part.
        let names =
            ["gate_proj", "up_proj", "down_proj"].map(|m| layer(&format!("mlp.{m}.weight")));
        let (ffn, expert_tensors) = match block_feed_forward(gguf, c, &names[0])? {
            FeedForward::Dense { ff } => {
                (FeedForwardWeights::Dense(dense_ffn(t, &names, n, ff)?), None)
            }
            FeedForward::Experts => {
                let e = c.experts();
                let fused = layer("mlp.experts.gate_up_proj");
                let [gate, up] = fused_experts(t, &fused, n, e.ff, e.count)?;
                let moe = Moe {
                    router: t.matrix(&layer("mlp.gate.weight"), n, e.count)?,
                    gate,
                    up,
                    down: experts(t, &layer("mlp.experts.down_proj"), e.ff, n, e.count)?,
                    shared_gate_inp: t
                        .floats(&layer("mlp.shared_expert_gate.weight"), &[n as u64, 1])?,
                    shared_gate: t.matrix(
                        &layer("mlp.shared_expert.gate_proj.weight"),
                        n,
                        e.shared_ff,
                    )?,
                    shared_up: t.matrix(
                        &layer("mlp.shared_expert.up_proj.weight"),
                        n,
                        e.shared_ff,
                    )?,
                    shared_down: t.matrix(
                        &layer("mlp.shared_expert.down_proj.weight"),
                        e.shared_ff,
                        n,
                    )?,
                };
                let tensors = [fused.clone(), fused, layer("mlp.experts.down_proj")];
                (FeedForwardWeights::Experts(Box::new(moe)), Some(tensors))
            }
        };
        let whole = |matrix: Matrix<'g>| Projection { columns: 0..matrix.cols(), matrix };
        let weights = Self {
            norm_embedding: norm_plus_one(t, "mtp.pre_fc_norm_embedding.weight", n)?,
            norm_hidden: norm_plus_one(t, "mtp.pre_fc_norm_hidden.weight", wide)?,
            fc_embedding: whole(t.matrix("mtp.fc_embedding.weight", n, n)?),
            fc_hidden: whole(t.matrix("mtp.fc_hidden.weight", n, n)?),
            layer: Layer {
                attn_mixer,
                ffn_mixer,
                mixer: Mixer::Attention(attention),
                ffn,
                ngram: None,
            },
            output_mixer,
            expert_tensors,
        };
        table.finish(OF, |name| !in_model || name.starts_with(MTP_PREFIX))?;
        Ok(weights)
    }

    /// The block of a file under the fork's names ([`MtpForm::Named`]): an
    /// attention layer `layer` of the model's own names with the extra tensors
    /// `nextn.*`. Its input projections are the two halves of the columns of
    /// `nextn.eh_proj` (the embedding's first), its own final mixer is
    /// `nextn.hc_head_*`, and every norm weight holds `1 + w` already. A
    /// copy of the model's embedding and head in the file (the
    /// self-contained variants) is left: the block uses the model's. In a
    /// model file (`in_model`) only the block's layer is the block's.
    fn load_named(gguf: &'g Gguf, config: &Config, layer: usize, in_model: bool) -> Result<Self> {
        let c = config;
        if layer != c.n_layer {
            return Err(Error::Inconsistent {
                what: format!(
                    "the MTP block's file holds it as layer {layer}; the model has {} layers, so \
                     its block is layer {}",
                    c.n_layer, c.n_layer
                ),
            });
        }
        let mut table = Table::new(gguf);
        let t = &mut table;
        let (n, wide) = (c.n_embd, c.wide());
        let name = |what: &str| format!("blk.{layer}.{what}");
        let eh = t.matrix(&name("nextn.eh_proj.weight"), 2 * n, n)?;
        if !n.is_multiple_of(eh.ty().block_values() as usize) {
            return Err(Error::Inconsistent {
                what: format!(
                    "{} in {} cannot be cut into its two projections of {n} columns",
                    name("nextn.eh_proj.weight"),
                    eh.ty()
                ),
            });
        }
        let kind = block_feed_forward(gguf, c, &name("ffn_gate.weight"))?;
        let weights = Self {
            norm_embedding: t.vector(&name("nextn.enorm.weight"), n)?,
            norm_hidden: t.vector(&name("nextn.hnorm.weight"), wide)?,
            fc_embedding: Projection { matrix: eh, columns: 0..n },
            fc_hidden: Projection { matrix: eh, columns: n..2 * n },
            layer: Layer {
                attn_mixer: stream_mixer(t, c, layer, "attn")?,
                ffn_mixer: stream_mixer(t, c, layer, "ffn")?,
                mixer: Mixer::Attention(attention(t, c, layer)?),
                ffn: feed_forward(t, c, layer, kind)?,
                ngram: None,
            },
            output_mixer: StreamMixer {
                norm: t.vector(&name("nextn.hc_head_norm.weight"), wide)?,
                down: t.matrix(&name("nextn.hc_head_down.weight"), wide, c.mixer_rank)?,
                up: t.matrix(&name("nextn.hc_head_up.weight"), c.mixer_rank, wide)?,
                inject: None,
            },
            expert_tensors: (kind == FeedForward::Experts)
                .then(|| ["gate", "up", "down"].map(|m| name(&format!("ffn_{m}_exps.weight")))),
        };
        if in_model {
            let block = MtpForm::Named { layer, in_model };
            table.finish(OF, |name| block.holds(name))?;
            return Ok(weights);
        }
        for copy in ["token_embd.weight", "output.weight"] {
            t.find(copy, &[n as u64, c.n_vocab as u64])?;
        }
        table.finish(OF, |_| true)?;
        Ok(weights)
    }
}

/// Where one matrix of every routed expert of an MTP block is in the block's
/// file: the part of the file, the offset of expert 0's matrix, the bytes
/// from one expert's matrix to the next, and the bytes of a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPlace {
    /// The part of the file the tensor is in.
    pub part: u16,
    /// The file offset of the matrix of expert 0.
    pub base: u64,
    /// Bytes from one expert's matrix to the next.
    pub stride: usize,
    /// Bytes of one matrix.
    pub len: usize,
}

impl MtpWeights<'_> {
    /// Where gate, up and down of the routed experts are in `gguf`, the file
    /// the table was built from: what a reader of the file needs to fetch an
    /// expert. `None` when `gguf` is another file, or the block is a dense
    /// model's.
    pub fn expert_places(&self, gguf: &Gguf) -> Option<[ExpertPlace; 3]> {
        let place = |name: &str, stack: &ExpertStack<'_>| {
            let info = gguf.tensor(name)?;
            let (skip, stride) = stack.span();
            (stack.data.len() as u64 == info.size).then_some(ExpertPlace {
                part: info.part,
                base: info.offset + skip as u64,
                stride,
                len: stack.expert_bytes(),
            })
        };
        let ([gate, up, down], FeedForwardWeights::Experts(moe)) =
            (self.expert_tensors.as_ref()?, &self.layer.ffn)
        else {
            return None;
        };
        Some([place(gate, &moe.gate)?, place(up, &moe.up)?, place(down, &moe.down)?])
    }
}

fn experts<'g>(
    t: &mut Table<'g>,
    name: &str,
    cols: usize,
    rows: usize,
    n_expert: usize,
) -> Result<ExpertStack<'g>> {
    let info = t.info(name, &[cols as u64, rows as u64, n_expert as u64])?;
    let data = t.rows(info, cols, (rows * n_expert) as u64)?;
    let size = data.len() / n_expert;
    Ok(ExpertStack { ty: info.ty, n_expert, rows, cols, data, stride: size, skip: 0, size })
}

/// Two stacks stored as one tensor, each expert's `rows` rows of the first
/// followed by its `rows` rows of the second.
fn fused_experts<'g>(
    t: &mut Table<'g>,
    name: &str,
    cols: usize,
    rows: usize,
    n_expert: usize,
) -> Result<[ExpertStack<'g>; 2]> {
    let info = t.info(name, &[cols as u64, 2 * rows as u64, n_expert as u64])?;
    let data = t.rows(info, cols, (2 * rows * n_expert) as u64)?;
    let stride = data.len() / n_expert;
    let size = stride / 2;
    Ok([0, size].map(|skip| ExpertStack {
        ty: info.ty,
        n_expert,
        rows,
        cols,
        data,
        stride,
        skip,
        size,
    }))
}

/// A vector whose stored values are `w` of a norm that multiplies by `1 + w`
/// (the MTP block's file keeps the checkpoint's values).
fn norm_plus_one(t: &mut Table<'_>, name: &str, len: usize) -> Result<Vec<f32>> {
    let mut w = t.vector(name, len)?;
    for v in &mut w {
        *v += 1.0;
    }
    Ok(w)
}

fn ngram_table<'g>(t: &mut Table<'g>, row_dim: usize, rows: u64) -> Result<NgramTable<'g>> {
    let info = t.info(NGRAM_TABLE, &[row_dim as u64, rows])?;
    let data = t.rows(info, row_dim, rows)?;
    let row_bytes = data.len() / rows as usize;
    Ok(NgramTable { ty: info.ty, rows, row_dim, row_bytes, data })
}

fn stream_mixer<'g>(
    t: &mut Table<'g>,
    c: &Config,
    layer: usize,
    which: &str,
) -> Result<StreamMixer<'g>> {
    let name = |what: &str| format!("blk.{layer}.hc_{which}_{what}.weight");
    let wide = c.wide();
    // Down and inject read the same normed streams: one tensor in newer files.
    let (down, inject) = t.matrix_pair(
        &name("down_inject"),
        [&name("down"), &name("inject")],
        wide,
        [c.mixer_rank, c.n_stream],
    )?;
    Ok(StreamMixer {
        norm: t.vector(&name("norm"), wide)?,
        down,
        up: t.matrix(&name("up"), c.mixer_rank, wide)?,
        inject: Some(inject),
    })
}

/// The feed-forward part of `layer` (the MTP block's too) of the kind `kind`.
fn feed_forward<'g>(
    t: &mut Table<'g>,
    c: &Config,
    layer: usize,
    kind: FeedForward,
) -> Result<FeedForwardWeights<'g>> {
    Ok(match kind {
        FeedForward::Experts => FeedForwardWeights::Experts(Box::new(moe(t, c, layer)?)),
        FeedForward::Dense { ff } => {
            let names = ["gate", "up", "down"].map(|m| format!("blk.{layer}.ffn_{m}.weight"));
            FeedForwardWeights::Dense(dense_ffn(t, &names, c.n_embd, ff)?)
        }
    })
}

/// A dense feed-forward part of width `ff` over `n` values from its gate, up and down
/// tensors.
fn dense_ffn<'g>(
    t: &mut Table<'g>,
    names: &[String; 3],
    n: usize,
    ff: usize,
) -> Result<DenseFfn<'g>> {
    Ok(DenseFfn {
        gate: t.matrix(&names[0], n, ff)?,
        up: t.matrix(&names[1], n, ff)?,
        down: t.matrix(&names[2], ff, n)?,
    })
}

/// The MTP block's feed-forward part: what the configuration says, or for a dense model
/// whose widths the file gives per block without the block's, the width of the block's gate
/// `gate` (`[N, FF]`).
fn block_feed_forward(gguf: &Gguf, c: &Config, gate: &str) -> Result<FeedForward> {
    if let Some(kind) = c.block_feed_forward {
        return Ok(kind);
    }
    let info = gguf.tensor(gate).ok_or_else(|| FileError::MissingTensor { name: gate.into() })?;
    Ok(FeedForward::Dense { ff: info.dims.get(1) as usize })
}

fn moe<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<Moe<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let (n, e) = (c.n_embd, c.experts());
    Ok(Moe {
        router: t.matrix(&name("ffn_gate_inp.weight"), n, e.count)?,
        gate: experts(t, &name("ffn_gate_exps.weight"), n, e.ff, e.count)?,
        up: experts(t, &name("ffn_up_exps.weight"), n, e.ff, e.count)?,
        down: experts(t, &name("ffn_down_exps.weight"), e.ff, n, e.count)?,
        shared_gate_inp: t.vector_or_column(&name("ffn_gate_inp_shexp.weight"), n)?,
        shared_gate: t.matrix(&name("ffn_gate_shexp.weight"), n, e.shared_ff)?,
        shared_up: t.matrix(&name("ffn_up_shexp.weight"), n, e.shared_ff)?,
        shared_down: t.matrix(&name("ffn_down_shexp.weight"), e.shared_ff, n)?,
    })
}

fn attention<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<AttentionWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let (q_dim, kv_dim) = c.attention_dims();
    let (n, ix) = (c.n_embd, &c.indexer);
    Ok(AttentionWeights {
        q: t.matrix(&name("attn_q.weight"), n, q_dim * 2)?,
        k: t.matrix(&name("attn_k.weight"), n, kv_dim)?,
        v: t.matrix(&name("attn_v.weight"), n, kv_dim)?,
        out: t.matrix(&name("attn_output.weight"), q_dim, n)?,
        q_norm: t.vector(&name("attn_q_norm.weight"), c.attention.head_dim)?,
        k_norm: t.vector(&name("attn_k_norm.weight"), c.attention.head_dim)?,
        indexer_q: t.matrix(&name("indexer.q_proj.weight"), n, ix.n_head * ix.key_dim)?,
        indexer_k: t.matrix(&name("indexer.k_proj.weight"), n, ix.key_dim)?,
        indexer_q_norm: t.vector(&name("indexer.q_norm.weight"), ix.key_dim)?,
        indexer_k_norm: t.vector(&name("indexer.k_norm.weight"), ix.key_dim)?,
    })
}

fn recurrent<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<RecurrentWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let r = &c.recurrent;
    let (n, n_v) = (c.n_embd, r.n_v_heads);
    // Pairs that read the same input are one tensor in newer files: query,
    // key and value with the output gate, the write strength with the decay.
    let (qkv, gate) = t.matrix_pair(
        &name("attn_qkv_gate.weight"),
        [&name("attn_qkv.weight"), &name("attn_gate.weight")],
        n,
        [r.conv_dim(), r.value_dim()],
    )?;
    let (beta, alpha) = t.matrix_pair(
        &name("ssm_beta_alpha.weight"),
        [&name("ssm_beta.weight"), &name("ssm_alpha.weight")],
        n,
        [n_v, n_v],
    )?;
    Ok(RecurrentWeights {
        qkv,
        gate,
        conv: t.floats(&name("ssm_conv1d.weight"), &[r.conv_kernel as u64, r.conv_dim() as u64])?,
        dt_bias: t.vector(&name("ssm_dt.bias"), n_v)?,
        a: t.vector(&name("ssm_a"), n_v)?,
        beta,
        alpha,
        norm: t.vector(&name("ssm_norm.weight"), r.head_dim)?,
        out: t.matrix(&name("ssm_out.weight"), r.value_dim(), n)?,
    })
}

fn ngram_weights<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<NgramWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let (n, wide) = (c.n_embd, c.wide());
    let kernel = c.ngram.as_ref().map_or(0, |g| g.conv_kernel);
    Ok(NgramWeights {
        key: t.matrix(&name("ple_key.weight"), n, wide)?,
        value: t.matrix(&name("ple_value.weight"), n, n)?,
        norm_key: t.vector(&name("ple_norm_key.weight"), wide)?,
        norm_query: t.vector(&name("ple_norm_query.weight"), wide)?,
        norm_conv: t.vector(&name("ple_norm_conv.weight"), wide)?,
        conv: t.floats(&name("ple_conv1d.weight"), &[kernel as u64, wide as u64])?,
    })
}

// What the dense pipeline reads of a dense `qwen4exp` model is its tensors by role
// (`crate::dense::tensors`, Q7 of `docs/dev/architecture/pipelines.md`): the names of the file
// stay here.

impl<'g> Weights<'g> {
    /// The tensors by role of a dense model, which the dense pipeline reads: every layer's
    /// stream mixers, its recurrent or attention part with the indexer, and its dense
    /// feed-forward part, and the mixer in front of the head. A layer with experts, or the
    /// n-gram block, is refused by name ([`Error::NotDense`]). The MTP block is not among them:
    /// `Architecture::tensors` adds it (`DraftBlock::Streams`), and the dense pipeline runs it as
    /// a part of one layer of the model's kind (`dense/part/block.rs`, pipelines.md, Q7).
    pub fn dense_tensors(self) -> Result<crate::dense::Tensors<'g>> {
        use crate::dense::Tensors;
        if self.ngram_table.is_some() || self.layers.iter().any(|l| l.ngram.is_some()) {
            return Err(Error::NotDense { what: "the n-gram block (ple.*)" });
        }
        let layers = self.layers.into_iter().map(dense_layer).collect::<Result<Vec<_>>>()?;
        Ok(Tensors {
            embedding: self.token_embd,
            output_norm: Vec::new(),
            output: Some(self.output),
            layers,
            mtp: None,
            head_mixer: Some(self.output_mixer.into()),
            inbound: None,
        })
    }
}

/// A layer of a dense model as the dense pipeline reads it: its feed-forward part dense, its
/// attention with its indexer, both halves behind their stream mixers.
fn dense_layer(l: Layer<'_>) -> Result<crate::dense::LayerTensors<'_>> {
    use crate::dense::{
        AttentionTensors, FfnTensors, IndexerTensors, LayerStreams, LayerTensors, MixerTensors,
        RecurrentTensors,
    };
    let ffn = match l.ffn {
        FeedForwardWeights::Dense(d) => FfnTensors { gate: d.gate, up: d.up, down: d.down },
        FeedForwardWeights::Experts(_) => {
            return Err(Error::NotDense { what: "experts" });
        }
    };
    let mixer = match l.mixer {
        Mixer::Recurrent(r) => {
            let RecurrentWeights { qkv, gate, conv, dt_bias, a, beta, alpha, norm, out } = r;
            MixerTensors::Recurrent(RecurrentTensors {
                qkv,
                gate,
                conv,
                dt_bias,
                a,
                beta,
                alpha,
                norm,
                out,
            })
        }
        Mixer::Attention(a) => MixerTensors::Attention(AttentionTensors {
            q: a.q,
            gate: None,
            k: a.k,
            v: a.v,
            out: a.out,
            q_norm: a.q_norm,
            k_norm: a.k_norm,
            indexer: Some(IndexerTensors {
                q: a.indexer_q,
                k: a.indexer_k,
                q_norm: a.indexer_q_norm,
                k_norm: a.indexer_k_norm,
            }),
        }),
    };
    Ok(LayerTensors {
        mixer_norm: Vec::new(),
        ffn_norm: Vec::new(),
        post_mixer_norm: None,
        post_ffn_norm: None,
        mixer,
        ffn,
        streams: Some(LayerStreams { mixer: l.attn_mixer.into(), ffn: l.ffn_mixer.into() }),
    })
}

impl<'g> MtpWeights<'g> {
    /// The block of a dense model as the dense pipeline opens it: a part of one layer of the
    /// model's kind behind its input (`dense/part/block.rs`). A block with experts is the
    /// mixture pipeline's.
    pub fn dense_block(self) -> Result<crate::dense::StreamsBlockTensors<'g>> {
        use crate::dense::{Columns, InboundTensors, StreamsBlockTensors};
        if self.expert_tensors.is_some() {
            return Err(Error::NotDense { what: "experts in its MTP block" });
        }
        let columns = |p: Projection<'g>| Columns { matrix: p.matrix, columns: p.columns };
        Ok(StreamsBlockTensors {
            inbound: InboundTensors {
                norm_embedding: self.norm_embedding,
                norm_hidden: self.norm_hidden,
                fc_embedding: columns(self.fc_embedding),
                fc_hidden: columns(self.fc_hidden),
            },
            layer: dense_layer(self.layer)?,
            output_mixer: self.output_mixer.into(),
        })
    }
}

impl<'g> From<StreamMixer<'g>> for crate::dense::StreamMixerTensors<'g> {
    fn from(m: StreamMixer<'g>) -> Self {
        Self { norm: m.norm, down: m.down, up: m.up, inject: m.inject }
    }
}
