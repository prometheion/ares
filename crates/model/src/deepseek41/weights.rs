//! The weights of a `deepseek41` model: which tensors there are, of which
//! shape, and where their bytes are.
//!
//! The table is built against a [`Config`] and is exact: a tensor that is
//! missing, has other dimensions than the configuration gives it, cannot be
//! decoded, or is in the file without being part of the architecture is an
//! error that names it.
//!
//! Nothing large is read when the table is built. Matrices stay as the stored
//! blocks, borrowed from the mapped file, and are decoded row by row when they
//! are used. The routed experts and the Engram table are views too.

use ares_core::GgmlType;
use ares_gguf::Gguf;

use crate::deepseek41::config::Config;
use crate::deepseek41::error::{Error, Result};
pub use crate::files::Matrix;
use crate::files::{FileError, Table};

/// What a tensor of the file that the table does not take is not part of.
const OF: &str = "the deepseek41 architecture";

/// The routed experts of one kind in a layer, stored as one tensor with the
/// expert index outermost. Expert `e` is the `e`-th contiguous slab of `rows`
/// rows. Nothing is read until an expert is asked for.
#[derive(Clone, Copy, Debug)]
pub struct ExpertStack<'g> {
    ty: GgmlType,
    n_expert: usize,
    rows: usize,
    cols: usize,
    data: &'g [u8],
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
    /// and the bytes from one expert's matrix to the next.
    pub fn span(&self) -> (usize, usize) {
        (0, self.size)
    }

    /// The matrix of expert `expert`: a view of its bytes in the mapped file.
    ///
    /// # Panics
    ///
    /// Panics when `expert` is out of range.
    pub fn expert(&self, expert: usize) -> Matrix<'g> {
        assert!(expert < self.n_expert, "the layer has {} experts", self.n_expert);
        let at = expert * self.size;
        Matrix::new(self.ty, self.rows, self.cols, &self.data[at..at + self.size])
    }
}

/// The compressor that turns a block of `ratio` attention inputs into one
/// compressed K/V latent.
#[derive(Clone, Debug)]
pub struct CompressorWeights<'g> {
    /// The projection of the inputs to the latent, `n_embd` to `head_dim`
    /// (`attn_compressor_kv.weight`).
    pub kv: Matrix<'g>,
    /// The block gate, `n_embd` to `head_dim` (`attn_compressor_gate.weight`);
    /// absent for a ratio of 1.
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
    /// The indexer key projection, `head_dim` to `key_dim`
    /// (`indexer.attn_k.weight`), on a layer that owns the index keys.
    pub k: Option<Matrix<'g>>,
    /// Norm over an indexer key (`indexer.k_norm.weight`), on a layer that
    /// owns the index keys.
    pub k_norm: Option<Vec<f32>>,
    /// Per-head score weights, `n_embd` to `n_head` (`indexer.proj.weight`).
    pub proj: Matrix<'g>,
}

/// The Engram projections of one layer.
#[derive(Clone, Debug)]
pub struct EngramWeights<'g> {
    /// The gathered rows to key and value, `cols * row_dim` to
    /// `(hc + 1) * n_embd` (`engram_kv.weight`).
    pub kv: Matrix<'g>,
    /// The folded gate weights, `n_embd` to `hc` (`engram_gate.weight`).
    pub gate: Vec<f32>,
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
    /// Grouped output projection, `o_groups * o_lora` rows of
    /// `n_head * head_dim / o_groups` values each (`attn_output_a.weight`).
    pub output_a: Matrix<'g>,
    /// Output mixing projection (`attn_output_b.weight`).
    pub output_b: Matrix<'g>,
    /// The compressed K/V compressor, on a source layer.
    pub compressor: Option<CompressorWeights<'g>>,
    /// The indexer, on an indexer source layer.
    pub indexer: Option<IndexerWeights<'g>>,
    /// First hyper-connection mixer (`hc_attn_fn/base/scale`).
    pub hc_attn_fn: Matrix<'g>,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    /// Second hyper-connection mixer (`hc_ffn_fn/base/scale`).
    pub hc_ffn_fn: Matrix<'g>,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    /// RMS norm in front of the feed-forward part (`ffn_norm.weight`).
    pub ffn_norm: Vec<f32>,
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
    /// The output head, `n_vocab` rows of `n_embd` (`output.weight`).
    pub output: Matrix<'g>,
    /// The Engram tables, one view per layer in `config.engram.layers` order,
    /// sliced from `per_layer_token_embd.weight`.
    pub engram_tables: Vec<Matrix<'g>>,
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

        let engram_tables = match &c.engram {
            Some(e) => engram_tables(&mut table, e)?,
            None => Vec::new(),
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in 0..c.n_layer {
            layers.push(load_layer(&mut table, c, layer)?);
        }
        table.finish(OF, |_| true)?;
        Ok(Self { token_embd, output_norm, output, engram_tables, layers })
    }

    /// The matrix that turns the final hidden state into logits.
    pub fn head(&self) -> &Matrix<'g> {
        &self.output
    }
}

fn load_layer<'g>(t: &mut Table<'g>, c: &Config, layer: usize) -> Result<Layer<'g>> {
    let name = |what: &str| format!("blk.{layer}.{what}");
    let a = &c.attention;
    let q_dim = a.n_head * a.head_dim;
    let group_cols = q_dim / a.output_groups;
    let e = &c.experts;
    let wide = c.wide();

    let compressor = if a.is_kv_source(layer) {
        let ratio = a.compress_ratios[layer];
        Some(CompressorWeights {
            kv: t.matrix(&name("attn_compressor_kv.weight"), c.n_embd, a.head_dim)?,
            gate: if ratio > 1 {
                Some(t.matrix(&name("attn_compressor_gate.weight"), c.n_embd, a.head_dim)?)
            } else {
                None
            },
            norm: t.vector(&name("attn_compressor_norm.weight"), a.head_dim)?,
        })
    } else {
        None
    };

    let indexer = if a.is_indexer_source(layer) {
        let owns_keys = a.is_kv_source(layer);
        let k = if owns_keys {
            Some(t.matrix(&name("indexer.attn_k.weight"), a.head_dim, a.indexer.key_dim)?)
        } else {
            None
        };
        let k_norm = if owns_keys {
            Some(t.vector(&name("indexer.k_norm.weight"), a.indexer.key_dim)?)
        } else {
            None
        };
        Some(IndexerWeights {
            q_b: t.matrix(
                &name("indexer.attn_q_b.weight"),
                a.q_lora_rank,
                a.indexer.n_head * a.indexer.key_dim,
            )?,
            k,
            k_norm,
            proj: t.matrix(&name("indexer.proj.weight"), c.n_embd, a.indexer.n_head)?,
        })
    } else {
        None
    };

    let engram = if let Some(e) = c.engram.as_ref().filter(|e| e.layer_index(layer).is_some()) {
        let cols = e.cols() * e.row_dim;
        Some(EngramWeights {
            kv: t.matrix(
                &name("engram_kv.weight"),
                cols,
                (c.hyper_connection.count + 1) * c.n_embd,
            )?,
            gate: t.floats(
                &name("engram_gate.weight"),
                &[c.n_embd as u64, c.hyper_connection.count as u64],
            )?,
        })
    } else {
        None
    };

    let n_mix = c.hyper_connection.count * (2 + c.hyper_connection.count);
    Ok(Layer {
        attn_norm: t.vector(&name("attn_norm.weight"), c.n_embd)?,
        attn_sinks: t.vector(&name("attn_sinks.weight"), a.n_head)?,
        q_a: t.matrix(&name("attn_q_a.weight"), c.n_embd, a.q_lora_rank)?,
        q_a_norm: t.vector(&name("attn_q_a_norm.weight"), a.q_lora_rank)?,
        q_b: t.matrix(&name("attn_q_b.weight"), a.q_lora_rank, q_dim)?,
        kv: t.matrix(&name("attn_kv.weight"), c.n_embd, a.head_dim)?,
        kv_a_norm: t.vector(&name("attn_kv_a_norm.weight"), a.head_dim)?,
        output_a: t.matrix(
            &name("attn_output_a.weight"),
            group_cols,
            a.output_groups * a.output_lora_rank,
        )?,
        output_b: t.matrix(
            &name("attn_output_b.weight"),
            a.output_groups * a.output_lora_rank,
            c.n_embd,
        )?,
        compressor,
        indexer,
        hc_attn_fn: t.matrix(&name("hc_attn_fn.weight"), wide, n_mix)?,
        hc_attn_base: t.vector(&name("hc_attn_base.weight"), n_mix)?,
        hc_attn_scale: t.vector(&name("hc_attn_scale.weight"), 3)?,
        hc_ffn_fn: t.matrix(&name("hc_ffn_fn.weight"), wide, n_mix)?,
        hc_ffn_base: t.vector(&name("hc_ffn_base.weight"), n_mix)?,
        hc_ffn_scale: t.vector(&name("hc_ffn_scale.weight"), 3)?,
        ffn_norm: t.vector(&name("ffn_norm.weight"), c.n_embd)?,
        router: t.matrix(&name("ffn_gate_inp.weight"), c.n_embd, e.count)?,
        router_bias: t.vector(&name("exp_probs_b.bias"), e.count)?,
        router_bias_vl: t.vector(&name("exp_probs_b_vl.bias"), e.count)?,
        shared_gate: t.matrix(&name("ffn_gate_shexp.weight"), c.n_embd, e.ff)?,
        shared_up: t.matrix(&name("ffn_up_shexp.weight"), c.n_embd, e.ff)?,
        shared_down: t.matrix(&name("ffn_down_shexp.weight"), e.ff, c.n_embd)?,
        gate_exps: experts(t, &name("ffn_gate_exps.weight"), c.n_embd, e.ff, e.count)?,
        up_exps: experts(t, &name("ffn_up_exps.weight"), c.n_embd, e.ff, e.count)?,
        down_exps: experts(t, &name("ffn_down_exps.weight"), e.ff, c.n_embd, e.count)?,
        engram,
    })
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
    if size * n_expert != data.len() {
        return Err(Error::File(FileError::TensorRows {
            name: name.to_owned(),
            ty: info.ty,
            cols,
        }));
    }
    Ok(ExpertStack { ty: info.ty, n_expert, rows, cols, data, size })
}

fn engram_tables<'g>(
    t: &mut Table<'g>,
    e: &crate::deepseek41::config::Engram,
) -> Result<Vec<Matrix<'g>>> {
    let total_rows = e.total_rows().ok_or_else(|| Error::Inconsistent {
        what: "the Engram table row counts overflow".into(),
    })?;
    let total = usize::try_from(total_rows).map_err(|_| Error::Inconsistent {
        what: format!("the Engram table has {total_rows} rows, too many for this machine"),
    })?;
    let table = t.matrix("per_layer_token_embd.weight", e.row_dim, total)?;
    let mut out = Vec::with_capacity(e.layers.len());
    let mut start = 0usize;
    for &rows in &e.rows_per_layer {
        let rows = usize::try_from(rows).map_err(|_| Error::Inconsistent {
            what: format!("an Engram table layer has {rows} rows, too many for this machine"),
        })?;
        out.push(table.slice(start..start + rows));
        start += rows;
    }
    Ok(out)
}
