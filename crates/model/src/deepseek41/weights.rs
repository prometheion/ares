//! The weights of a `deepseek41` model: which tensors there are, of which shape,
//! and where their bytes are (`docs/dev/studies/deepseek-v41-flash.md`, section 3).
//!
//! From the contributor's `crates/model/src/deepseek41/weights.rs` (ghasty3,
//! #555, commit b0ad555b), fitted to Ares's weight table: borrowed matrices and experts, every
//! tensor checked by name and shape, and a tensor nobody reads refused.
//!
//! Nothing large is read when the table is built. Matrices stay as the stored
//! blocks, borrowed from the mapped file, and the experts and the Engram table
//! are views too. Only the small vectors are decoded to `f32` once.

use ares_core::GgmlType;
use ares_gguf::Gguf;

use crate::deepseek41::config::Config;
use crate::deepseek41::error::{Error, Result};
use crate::files::Table;
pub use crate::files::{ExpertStack, Matrix};

/// What a tensor of the file that the table does not take is not part of.
const OF: &str = "the deepseek41 architecture";

/// One hyper-connection mixer: the function, base and three scales of a half
/// of a layer (`hc_attn_*` or `hc_ffn_*`).
#[derive(Clone, Debug)]
pub struct StreamMixer<'g> {
    /// The function from the wide residual to the mix parameters
    /// (`hc_*_fn.weight`), `wide` to `n_stream * (2 + n_stream)`.
    pub function: Matrix<'g>,
    /// The base of the parameters (`hc_*_base.weight`).
    pub base: Vec<f32>,
    /// The scale of the pre, post and matrix parameters (`hc_*_scale.weight`).
    pub scale: Vec<f32>,
}

/// The compressor that turns a block of `ratio` attention inputs into one
/// compressed latent.
#[derive(Clone, Debug)]
pub struct CompressorWeights<'g> {
    /// The projection of the inputs to the latent (`attn_compressor_kv.weight`).
    pub kv: Matrix<'g>,
    /// The block gate (`attn_compressor_gate.weight`); absent for a ratio of 1.
    pub gate: Option<Matrix<'g>>,
    /// The norm over the latent (`attn_compressor_norm.weight`).
    pub norm: Vec<f32>,
}

/// The indexer of an attention layer.
#[derive(Clone, Debug)]
pub struct IndexerWeights<'g> {
    /// Indexer queries, `q_lora_rank` to `n_head * key_dim`
    /// (`indexer.attn_q_b.weight`).
    pub q_b: Matrix<'g>,
    /// Per-head score weights, `n_embd` to `n_head` (`indexer.proj.weight`).
    pub proj: Matrix<'g>,
    /// The indexer key projection, `head_dim` to `key_dim`
    /// (`indexer.attn_k.weight`), on a layer that owns the index keys.
    pub k: Option<Matrix<'g>>,
    /// Norm over an indexer key (`indexer.k_norm.weight`), on a layer that
    /// owns the index keys.
    pub k_norm: Option<Vec<f32>>,
}

/// The Engram projections of one layer.
#[derive(Clone, Debug)]
pub struct EngramWeights<'g> {
    /// The gathered rows to key and value, `cols * row_dim` to
    /// `(n_stream + 1) * n_embd` (`engram_kv.weight`).
    pub kv: Matrix<'g>,
    /// The gate over the streams, `n_embd` by `n_stream`
    /// (`engram_gate.weight`).
    pub gate: Vec<f32>,
}

/// The mixture of experts of one layer.
#[derive(Clone, Debug)]
pub struct MoeWeights<'g> {
    /// Router, `n_embd` to `expert_count` (`ffn_gate_inp.weight`).
    pub router: Matrix<'g>,
    /// Router bias (`exp_probs_b.bias`).
    pub router_bias: Vec<f32>,
    /// Router bias for vision tokens (`exp_probs_b_vl.bias`).
    pub router_bias_vl: Vec<f32>,
    /// Gate of the shared expert (`ffn_gate_shexp.weight`).
    pub shared_gate: Matrix<'g>,
    /// Up projection of the shared expert (`ffn_up_shexp.weight`).
    pub shared_up: Matrix<'g>,
    /// Down projection of the shared expert (`ffn_down_shexp.weight`).
    pub shared_down: Matrix<'g>,
    /// Gate of the routed experts (`ffn_gate_exps.weight`).
    pub gate_exps: ExpertStack<'g>,
    /// Up projection of the routed experts (`ffn_up_exps.weight`).
    pub up_exps: ExpertStack<'g>,
    /// Down projection of the routed experts (`ffn_down_exps.weight`).
    pub down_exps: ExpertStack<'g>,
}

/// One layer of the model.
#[derive(Clone, Debug)]
pub struct Layer<'g> {
    /// RMS norm in front of attention (`attn_norm.weight`).
    pub attn_norm: Vec<f32>,
    /// The learned attention sink per query head (`attn_sinks.weight`).
    pub attn_sinks: Vec<f32>,
    /// Query low-rank projection (`attn_q_a.weight`).
    pub q_a: Matrix<'g>,
    /// Norm after the query low-rank projection (`attn_q_a_norm.weight`).
    pub q_a_norm: Vec<f32>,
    /// Query high-rank projection (`attn_q_b.weight`).
    pub q_b: Matrix<'g>,
    /// Shared key/value projection (`attn_kv.weight`).
    pub kv: Matrix<'g>,
    /// Norm over the shared key/value row (`attn_kv_a_norm.weight`).
    pub kv_a_norm: Vec<f32>,
    /// Grouped output projection (`attn_output_a.weight`).
    pub output_a: Matrix<'g>,
    /// Output mixing projection (`attn_output_b.weight`).
    pub output_b: Matrix<'g>,
    /// The compressed K/V compressor, on a K/V source layer.
    pub compressor: Option<CompressorWeights<'g>>,
    /// The indexer, on an indexer source layer.
    pub indexer: Option<IndexerWeights<'g>>,
    /// First hyper-connection mixer (`hc_attn_*`).
    pub hc_attn: StreamMixer<'g>,
    /// Second hyper-connection mixer (`hc_ffn_*`).
    pub hc_ffn: StreamMixer<'g>,
    /// RMS norm in front of the feed-forward part (`ffn_norm.weight`).
    pub ffn_norm: Vec<f32>,
    /// The mixture of experts.
    pub moe: MoeWeights<'g>,
    /// The Engram projections, on a layer that applies the Engram block.
    pub engram: Option<EngramWeights<'g>>,
}

/// Every weight of a `deepseek41` model.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Token embeddings, `n_vocab` rows of `n_embd` (`token_embd.weight`).
    pub token_embd: Matrix<'g>,
    /// The final RMS norm (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// The output head, `n_embd` to `n_vocab` (`output.weight`).
    pub output: Matrix<'g>,
    /// The Engram table (`per_layer_token_embd.weight`), when the model file
    /// holds it beside the layers.
    pub engram_table: Option<Matrix<'g>>,
    /// The layers.
    pub layers: Vec<Layer<'g>>,
}

impl<'g> Weights<'g> {
    /// Builds the table for `config` from the tensors of `gguf`.
    pub fn load(gguf: &'g Gguf, config: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let c = config;
        let n = c.n_embd;
        let token_embd = table.matrix("token_embd.weight", n, c.n_vocab)?;
        let output_norm = table.vector("output_norm.weight", n)?;
        let output = table.matrix("output.weight", n, c.n_vocab)?;

        let engram_table = match &c.engram {
            Some(e) => {
                let rows = usize::try_from(e.table_rows).map_err(|_| Error::Inconsistent {
                    what: format!(
                        "the Engram table has {} rows, too many for this machine",
                        e.table_rows
                    ),
                })?;
                let name = "per_layer_token_embd.weight";
                if let Some(info) = table.find(name, &[e.row_dim as u64, rows as u64])?
                    && info.ty == GgmlType::F8_E4M3
                {
                    return Err(Error::Inconsistent {
                        what: format!(
                            "{name} has type 43 (F8_E4M3): the model's MXFP8 table stores block \
                             scales beside the codes, which this reader does not take"
                        ),
                    });
                }
                table.optional_matrix(name, e.row_dim, rows)?
            }
            None => None,
        };

        let layers = (0..c.n_layer)
            .map(|layer| load_layer(&mut table, c, layer))
            .collect::<Result<Vec<_>>>()?;
        table.finish(OF, |_| true)?;
        Ok(Self { token_embd, output_norm, output, engram_table, layers })
    }
}

fn load_layer<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<Layer<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let a = &c.attention;
    let n = c.n_embd;
    let layer_config = &c.layers[layer];
    let q_dim = a.q_dim();

    let compressor = if c.is_kv_source(layer) {
        let ratio = layer_config.compression;
        Some(CompressorWeights {
            kv: t.matrix(&name("attn_compressor_kv.weight"), n, a.head_dim)?,
            gate: if ratio > 1 {
                Some(t.matrix(&name("attn_compressor_gate.weight"), n, a.head_dim)?)
            } else {
                None
            },
            norm: t.vector(&name("attn_compressor_norm.weight"), a.head_dim)?,
        })
    } else {
        None
    };

    let indexer = if c.is_indexer_source(layer) {
        let owns_keys = c.is_kv_source(layer);
        let (k, k_norm) = if owns_keys {
            (
                Some(t.matrix(&name("indexer.attn_k.weight"), a.head_dim, a.indexer.key_dim)?),
                Some(t.vector(&name("indexer.k_norm.weight"), a.indexer.key_dim)?),
            )
        } else {
            (None, None)
        };
        Some(IndexerWeights {
            q_b: t.matrix(
                &name("indexer.attn_q_b.weight"),
                a.q_lora_rank,
                a.indexer.n_head * a.indexer.key_dim,
            )?,
            proj: t.matrix(&name("indexer.proj.weight"), n, a.indexer.n_head)?,
            k,
            k_norm,
        })
    } else {
        None
    };

    let engram = if layer_config.engram {
        let e = c.engram.as_ref().expect("a layer applies Engram only when it is described");
        Some(EngramWeights {
            kv: t.matrix(
                &name("engram_kv.weight"),
                e.cols() * e.row_dim,
                (c.hyper_connection.count + 1) * n,
            )?,
            gate: t.floats(
                &name("engram_gate.weight"),
                &[n as u64, c.hyper_connection.count as u64],
            )?,
        })
    } else {
        None
    };

    Ok(Layer {
        attn_norm: t.vector(&name("attn_norm.weight"), n)?,
        attn_sinks: t.vector(&name("attn_sinks.weight"), a.n_head)?,
        q_a: t.matrix(&name("attn_q_a.weight"), n, a.q_lora_rank)?,
        q_a_norm: t.vector(&name("attn_q_a_norm.weight"), a.q_lora_rank)?,
        q_b: t.matrix(&name("attn_q_b.weight"), a.q_lora_rank, q_dim)?,
        kv: t.matrix(&name("attn_kv.weight"), n, a.head_dim)?,
        kv_a_norm: t.vector(&name("attn_kv_a_norm.weight"), a.head_dim)?,
        output_a: t.matrix(
            &name("attn_output_a.weight"),
            a.group_cols(),
            a.output_groups * a.output_lora_rank,
        )?,
        output_b: t.matrix(
            &name("attn_output_b.weight"),
            a.output_groups * a.output_lora_rank,
            n,
        )?,
        compressor,
        indexer,
        hc_attn: stream_mixer(t, c, layer, "attn")?,
        hc_ffn: stream_mixer(t, c, layer, "ffn")?,
        ffn_norm: t.vector(&name("ffn_norm.weight"), n)?,
        moe: load_moe(t, c, layer)?,
        engram,
    })
}

/// The hyper-connection mixer of the half `which` of a layer.
fn stream_mixer<'g>(
    t: &mut Table<'g>,
    c: &Config,
    layer: usize,
    which: &str,
) -> Result<StreamMixer<'g>> {
    let hc = c.hyper_connection.count;
    let n_mix = hc * (2 + hc);
    let name = |what: &str| format!("blk.{layer}.hc_{which}_{what}.weight");
    Ok(StreamMixer {
        function: t.matrix(&name("fn"), c.wide(), n_mix)?,
        base: t.vector(&name("base"), n_mix)?,
        scale: t.vector(&name("scale"), 3)?,
    })
}

/// The mixture of experts of a layer.
fn load_moe<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<MoeWeights<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let e = &c.experts;
    let n = c.n_embd;
    let ff = e.ff;
    Ok(MoeWeights {
        router: t.matrix(&name("ffn_gate_inp.weight"), n, e.count)?,
        router_bias: t.vector(&name("exp_probs_b.bias"), e.count)?,
        router_bias_vl: t.vector(&name("exp_probs_b_vl.bias"), e.count)?,
        shared_gate: t.matrix(&name("ffn_gate_shexp.weight"), n, ff)?,
        shared_up: t.matrix(&name("ffn_up_shexp.weight"), n, ff)?,
        shared_down: t.matrix(&name("ffn_down_shexp.weight"), ff, n)?,
        gate_exps: t.experts(&name("ffn_gate_exps.weight"), n, ff, e.count)?,
        up_exps: t.experts(&name("ffn_up_exps.weight"), n, ff, e.count)?,
        down_exps: t.experts(&name("ffn_down_exps.weight"), ff, n, e.count)?,
    })
}
