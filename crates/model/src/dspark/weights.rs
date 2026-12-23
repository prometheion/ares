//! The exact tensor table of a DSpark drafter and its host-side views.

use ares_core::GgmlType;
use ares_gguf::Gguf;

use crate::dflash::Error;
use crate::dflash::config::Result;
use crate::dspark::config::Config;
use crate::files::{FileError, Matrix, Table};

const OF: &str = "the DSpark drafter";

/// The routed experts of one block, stored as one tensor with the expert
/// index outermost; expert `e` is the `e`-th contiguous slab of `rows` rows.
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
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    pub fn expert_bytes(&self) -> usize {
        self.size
    }

    pub fn span(&self) -> (usize, usize) {
        (0, self.size)
    }

    pub fn expert(&self, expert: usize) -> Matrix<'g> {
        assert!(expert < self.n_expert, "the block has {} experts", self.n_expert);
        let at = expert * self.size;
        Matrix::new(self.ty, self.rows, self.cols, &self.data[at..at + self.size])
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// One DSpark block.
#[derive(Clone, Debug)]
pub struct LayerWeights<'g> {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub q_a: Matrix<'g>,
    pub q_a_norm: Vec<f32>,
    pub q_b: Matrix<'g>,
    pub kv: Matrix<'g>,
    pub kv_a_norm: Vec<f32>,
    pub output_a: Matrix<'g>,
    pub output_b: Matrix<'g>,
    pub hc_attn_fn: Matrix<'g>,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    pub hc_ffn_fn: Matrix<'g>,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub router: Matrix<'g>,
    pub router_bias: Vec<f32>,
    pub shared_gate: Matrix<'g>,
    pub shared_up: Matrix<'g>,
    pub shared_down: Matrix<'g>,
    pub gate_exps: ExpertStack<'g>,
    pub up_exps: ExpertStack<'g>,
    pub down_exps: ExpertStack<'g>,
}

/// Every tensor of a DSpark drafter, borrowed from its mapped file.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// Fusion of the three target-layer taps (`fc.weight`), `3*n_embd -> n_embd`.
    pub fc: Matrix<'g>,
    /// Norm after the tap fusion (`enc.output_norm.weight`).
    pub fc_out_norm: Vec<f32>,
    /// Final norm before the target output head (`output_norm.weight`).
    pub output_norm: Vec<f32>,
    /// Markov embedding table, rank values per target token (`markov_w1.weight`).
    pub markov_w1: Matrix<'g>,
    /// Markov head, rank values to the target vocabulary (`markov_w2.weight`).
    pub markov_w2: Matrix<'g>,
    /// Confidence head over `[hidden; markov_embedding]` (`conf_proj.weight`).
    pub conf_proj: Vec<f32>,
    pub layers: Vec<LayerWeights<'g>>,
}

fn require_ty(matrix: &Matrix<'_>, ty: GgmlType, name: &str) -> Result<()> {
    if matrix.ty() != ty {
        return Err(Error::Variant {
            what: format!("{name} is {}, DSpark expects {ty}", matrix.ty()),
        });
    }
    Ok(())
}

fn require_vec_ty(gguf: &Gguf, name: &str, ty: GgmlType) -> Result<()> {
    let info = gguf.tensor(name).ok_or_else(|| FileError::MissingTensor { name: name.into() })?;
    if info.ty != ty {
        return Err(Error::Variant { what: format!("{name} is {}, DSpark expects {ty}", info.ty) });
    }
    Ok(())
}

impl<'g> Weights<'g> {
    /// Builds the exact table for `c` from `gguf`, checking every shape and
    /// weight type; a missing, extra or wrongly shaped tensor is refused.
    pub fn load(gguf: &'g Gguf, c: &Config) -> Result<Self> {
        let mut table = Table::new(gguf);
        let t = &mut table;
        let n = c.n_embd;
        let hd = c.head_dim;
        let q_dim = c.n_head * hd;
        let group_cols = q_dim / c.output_groups;
        let o_lora = c.output_groups * c.output_lora_rank;
        let n_mix = c.hc.count * (2 + c.hc.count);
        let wide = c.hc.count * n;

        let fc = t.matrix("fc.weight", c.target_layers.len() * n, n)?;
        require_ty(&fc, GgmlType::Q6_K, "fc.weight")?;
        let fc_out_norm = t.vector("enc.output_norm.weight", n)?;
        require_vec_ty(gguf, "enc.output_norm.weight", GgmlType::F32)?;
        let output_norm = t.vector("output_norm.weight", n)?;
        require_vec_ty(gguf, "output_norm.weight", GgmlType::F32)?;
        let markov_w1 = t.matrix("markov_w1.weight", c.markov_rank, c.n_vocab)?;
        require_ty(&markov_w1, GgmlType::BF16, "markov_w1.weight")?;
        let markov_w2 = t.matrix("markov_w2.weight", c.markov_rank, c.n_vocab)?;
        require_ty(&markov_w2, GgmlType::BF16, "markov_w2.weight")?;
        let conf_proj = t.vector("conf_proj.weight", n + c.markov_rank)?;
        require_vec_ty(gguf, "conf_proj.weight", GgmlType::F32)?;

        let mut layers = Vec::with_capacity(c.n_layer);
        for l in 0..c.n_layer {
            let name = |s: &str| format!("blk.{l}.{s}");
            let q_a = t.matrix(&name("attn_q_a.weight"), n, c.q_lora_rank)?;
            require_ty(&q_a, GgmlType::Q8_0, &name("attn_q_a.weight"))?;
            let q_b = t.matrix(&name("attn_q_b.weight"), c.q_lora_rank, q_dim)?;
            require_ty(&q_b, GgmlType::Q6_K, &name("attn_q_b.weight"))?;
            let kv = t.matrix(&name("attn_kv.weight"), n, hd)?;
            require_ty(&kv, GgmlType::Q8_0, &name("attn_kv.weight"))?;
            let output_a = t.matrix(&name("attn_output_a.weight"), group_cols, o_lora)?;
            require_ty(&output_a, GgmlType::Q6_K, &name("attn_output_a.weight"))?;
            let output_b = t.matrix(&name("attn_output_b.weight"), o_lora, n)?;
            require_ty(&output_b, GgmlType::Q6_K, &name("attn_output_b.weight"))?;
            let shared_gate = t.matrix(&name("ffn_gate_shexp.weight"), n, c.experts.ff)?;
            require_ty(&shared_gate, GgmlType::Q6_K, &name("ffn_gate_shexp.weight"))?;
            let shared_up = t.matrix(&name("ffn_up_shexp.weight"), n, c.experts.ff)?;
            require_ty(&shared_up, GgmlType::Q6_K, &name("ffn_up_shexp.weight"))?;
            let shared_down = t.matrix(&name("ffn_down_shexp.weight"), c.experts.ff, n)?;
            require_ty(&shared_down, GgmlType::Q8_0, &name("ffn_down_shexp.weight"))?;
            let gate_exps =
                experts(t, &name("ffn_gate_exps.weight"), n, c.experts.ff, c.experts.count)?;
            let up_exps =
                experts(t, &name("ffn_up_exps.weight"), n, c.experts.ff, c.experts.count)?;
            let down_exps =
                experts(t, &name("ffn_down_exps.weight"), c.experts.ff, n, c.experts.count)?;
            for (stack, label) in [
                (&gate_exps, "ffn_gate_exps.weight"),
                (&up_exps, "ffn_up_exps.weight"),
                (&down_exps, "ffn_down_exps.weight"),
            ] {
                if stack.ty() != GgmlType::IQ2_XXS {
                    return Err(Error::Variant {
                        what: format!("{label} is {}, DSpark expects IQ2_XXS", stack.ty()),
                    });
                }
            }
            let attn_norm = t.vector(&name("attn_norm.weight"), n)?;
            require_vec_ty(gguf, &name("attn_norm.weight"), GgmlType::F32)?;
            let attn_sinks = t.vector(&name("attn_sinks.weight"), c.n_head)?;
            require_vec_ty(gguf, &name("attn_sinks.weight"), GgmlType::F32)?;
            let q_a_norm = t.vector(&name("attn_q_a_norm.weight"), c.q_lora_rank)?;
            require_vec_ty(gguf, &name("attn_q_a_norm.weight"), GgmlType::F32)?;
            let kv_a_norm = t.vector(&name("attn_kv_a_norm.weight"), hd)?;
            require_vec_ty(gguf, &name("attn_kv_a_norm.weight"), GgmlType::F32)?;
            let hc_attn_fn = t.matrix(&name("hc_attn_fn.weight"), wide, n_mix)?;
            let hc_ffn_fn = t.matrix(&name("hc_ffn_fn.weight"), wide, n_mix)?;
            let hc_attn_base = t.vector(&name("hc_attn_base.weight"), n_mix)?;
            let hc_attn_scale = t.vector(&name("hc_attn_scale.weight"), 3)?;
            let hc_ffn_base = t.vector(&name("hc_ffn_base.weight"), n_mix)?;
            let hc_ffn_scale = t.vector(&name("hc_ffn_scale.weight"), 3)?;
            for f in [
                "hc_attn_fn.weight",
                "hc_ffn_fn.weight",
                "hc_attn_base.weight",
                "hc_attn_scale.weight",
                "hc_ffn_base.weight",
                "hc_ffn_scale.weight",
            ] {
                require_vec_ty(gguf, &name(f), GgmlType::F32)?;
            }
            let ffn_norm = t.vector(&name("ffn_norm.weight"), n)?;
            require_vec_ty(gguf, &name("ffn_norm.weight"), GgmlType::F32)?;
            let router = t.matrix(&name("ffn_gate_inp.weight"), n, c.experts.count)?;
            require_ty(&router, GgmlType::F32, &name("ffn_gate_inp.weight"))?;
            let router_bias = t.vector(&name("exp_probs_b.bias"), c.experts.count)?;
            require_vec_ty(gguf, &name("exp_probs_b.bias"), GgmlType::F32)?;
            layers.push(LayerWeights {
                attn_norm,
                attn_sinks,
                q_a,
                q_a_norm,
                q_b,
                kv,
                kv_a_norm,
                output_a,
                output_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                router,
                router_bias,
                shared_gate,
                shared_up,
                shared_down,
                gate_exps,
                up_exps,
                down_exps,
            });
        }
        t.finish(OF, |_| true)?;
        Ok(Self { fc, fc_out_norm, output_norm, markov_w1, markov_w2, conf_proj, layers })
    }

    /// The raw bytes of `markov_w1.weight` (BF16 rows of `markov_rank` values).
    pub fn markov_w1_raw(&self) -> &'g [u8] {
        self.markov_w1.bytes()
    }

    /// The raw bytes of `markov_w2.weight` (BF16 rows of `markov_rank` values).
    pub fn markov_w2_raw(&self) -> &'g [u8] {
        self.markov_w2.bytes()
    }

    /// The bytes every tensor takes in a device arena whose tensors begin on
    /// multiples of `align`.
    pub fn bytes_aligned(&self, align: u64) -> u64 {
        let mut cursor = 0u64;
        let mut take = |bytes: u64| {
            let at = cursor.next_multiple_of(align.max(1));
            cursor = at + bytes.max(1);
        };
        take(self.fc.bytes().len() as u64);
        take((self.fc_out_norm.len() * 4) as u64);
        take((self.output_norm.len() * 4) as u64);
        take(self.markov_w1.bytes().len() as u64);
        take(self.markov_w2.bytes().len() as u64);
        take((self.conf_proj.len() * 4) as u64);
        for l in &self.layers {
            for m in [
                &l.q_a,
                &l.q_b,
                &l.kv,
                &l.output_a,
                &l.output_b,
                &l.hc_attn_fn,
                &l.hc_ffn_fn,
                &l.router,
                &l.shared_gate,
                &l.shared_up,
                &l.shared_down,
            ] {
                take(m.bytes().len() as u64);
            }
            for v in [
                &l.attn_norm,
                &l.attn_sinks,
                &l.q_a_norm,
                &l.kv_a_norm,
                &l.hc_attn_base,
                &l.hc_attn_scale,
                &l.hc_ffn_base,
                &l.hc_ffn_scale,
                &l.ffn_norm,
                &l.router_bias,
            ] {
                take((v.len() * 4) as u64);
            }
            for stack in [&l.gate_exps, &l.up_exps, &l.down_exps] {
                take(stack.expert_bytes() as u64 * stack.n_expert() as u64);
            }
        }
        cursor
    }

    /// Total stored bytes of every tensor.
    pub fn bytes(&self) -> u64 {
        let vectors: u64 = self
            .layers
            .iter()
            .map(|l| {
                (l.attn_norm.len()
                    + l.attn_sinks.len()
                    + l.q_a_norm.len()
                    + l.kv_a_norm.len()
                    + l.hc_attn_base.len()
                    + l.hc_attn_scale.len()
                    + l.hc_ffn_base.len()
                    + l.hc_ffn_scale.len()
                    + l.ffn_norm.len()
                    + l.router_bias.len()) as u64
                    * 4
            })
            .sum::<u64>()
            + (self.fc_out_norm.len() + self.output_norm.len() + self.conf_proj.len()) as u64 * 4;
        let matrices: u64 = self
            .layers
            .iter()
            .map(|l| {
                [
                    l.q_a.bytes().len(),
                    l.q_b.bytes().len(),
                    l.kv.bytes().len(),
                    l.output_a.bytes().len(),
                    l.output_b.bytes().len(),
                    l.hc_attn_fn.bytes().len(),
                    l.hc_ffn_fn.bytes().len(),
                    l.router.bytes().len(),
                    l.shared_gate.bytes().len(),
                    l.shared_up.bytes().len(),
                    l.shared_down.bytes().len(),
                ]
                .into_iter()
                .map(|b| b as u64)
                .sum::<u64>()
                    + l.gate_exps.expert_bytes() as u64 * l.gate_exps.n_expert() as u64
                    + l.up_exps.expert_bytes() as u64 * l.up_exps.n_expert() as u64
                    + l.down_exps.expert_bytes() as u64 * l.down_exps.n_expert() as u64
            })
            .sum::<u64>();
        matrices
            + self.fc.bytes().len() as u64
            + self.markov_w1.bytes().len() as u64
            + self.markov_w2.bytes().len() as u64
            + vectors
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
    if size * n_expert != data.len() {
        return Err(Error::File(FileError::TensorRows {
            name: name.to_owned(),
            ty: info.ty,
            cols,
        }));
    }
    Ok(ExpertStack { ty: info.ty, n_expert, rows, cols, data, size })
}
