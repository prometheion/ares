//! The weights of a `pixtral` projector: which tensors there are, of which
//! shape, and where their bytes are.
//!
//! The names and shapes are llama.cpp's (`tools/mtmd/mtmd-model.cpp:1734-1818`
//! and `:2593-2604`, `tools/mtmd/mtmd-impl.h:132-182`, at 50283ac). The table is
//! exact against the [`Config`], as Qwen's and Muse Glimmer's: a tensor that is
//! missing, has other dimensions than the configuration gives it, cannot be
//! decoded, or is in the file without being part of the projector is an error
//! that names it. The matrices of the blocks, the patch merger and the adapter
//! stay as stored (borrowed from the file); the patch kernel, the `[IMG_BREAK]`
//! embedding and the norm weights are decoded to `f32` once.

use ares_gguf::Gguf;

pub use crate::files::Matrix;
use crate::files::Table;
use crate::nemochonk::vision::config::Config;
use crate::qwen3vl::error::Result;

/// One block of the tower: RMS norms with a weight only, and separate query,
/// key and value matrices, all without biases.
#[derive(Clone, Debug)]
pub struct Block<'g> {
    /// The weight of the norm in front of the attention (`ln1`).
    pub ln1: Vec<f32>,
    /// Query, key and value, `n_embd` to `n_embd` each.
    pub q: Matrix<'g>,
    pub k: Matrix<'g>,
    pub v: Matrix<'g>,
    /// The attention's output matrix (`attn_out`).
    pub out: Matrix<'g>,
    /// The weight of the norm in front of the MLP (`ln2`).
    pub ln2: Vec<f32>,
    /// The SiLU gate (`ffn_gate`), the up matrix it multiplies (`ffn_up`), and
    /// `ffn_down`.
    pub gate: Matrix<'g>,
    pub up: Matrix<'g>,
    pub down: Matrix<'g>,
}

/// Every tensor of a projector.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// The patch kernel (`v.patch_embd.weight`): `n_embd` rows of
    /// `3 * patch * patch` values in the order channel, row, column. There is
    /// one kernel and no patch bias.
    pub patch: Vec<f32>,
    /// The `[IMG_BREAK]` row appended after each output line but the last
    /// (`v.token_embd.img_break`, `tools/mtmd/models/pixtral.cpp:66-84`).
    pub img_break: Vec<f32>,
    /// The RMS norm before the first block (`v.pre_ln.weight`), when present.
    pub pre_ln: Option<Vec<f32>>,
    /// The RMS norm after the last block (`v.post_ln.weight`), when present.
    pub post_ln: Option<Vec<f32>>,
    /// The blocks, first to last.
    pub blocks: Vec<Block<'g>>,
    /// The RMS norm before the 2 x 2 merge (`mm.input_norm.weight`), required
    /// as llama.cpp always applies it (`tools/mtmd/models/pixtral.cpp:38`).
    pub input_norm: Vec<f32>,
    /// The 2 x 2 merge: `4 * n_embd` to `n_embd` (`mm.patch_merger.weight`).
    pub patch_merger: Matrix<'g>,
    /// The adapter: `n_embd` to `n_adapter` then `n_adapter` to `n_out`
    /// (`mm.1`, `mm.2`), no biases.
    pub mm: [Matrix<'g>; 2],
}

impl<'g> Weights<'g> {
    /// Builds the table of a file against its configuration.
    pub fn load(gguf: &'g Gguf, c: &Config) -> Result<Self> {
        let mut table = Table::without_factors(gguf);
        let t = &mut table;
        let e = c.n_embd;
        let kernel = [c.patch as u64, c.patch as u64, 3, e as u64];
        let weights = Self {
            patch: t.floats("v.patch_embd.weight", &kernel)?,
            img_break: t.vector("v.token_embd.img_break", c.n_out)?,
            pre_ln: t.optional_floats("v.pre_ln.weight", &[e as u64])?,
            post_ln: t.optional_floats("v.post_ln.weight", &[e as u64])?,
            blocks: (0..c.n_layer)
                .map(|i| {
                    let name = |part: &str| format!("v.blk.{i}.{part}");
                    Ok(Block {
                        ln1: t.vector(&name("ln1.weight"), e)?,
                        q: t.matrix(&name("attn_q.weight"), e, e)?,
                        k: t.matrix(&name("attn_k.weight"), e, e)?,
                        v: t.matrix(&name("attn_v.weight"), e, e)?,
                        out: t.matrix(&name("attn_out.weight"), e, e)?,
                        ln2: t.vector(&name("ln2.weight"), e)?,
                        gate: t.matrix(&name("ffn_gate.weight"), e, c.n_ff)?,
                        up: t.matrix(&name("ffn_up.weight"), e, c.n_ff)?,
                        down: t.matrix(&name("ffn_down.weight"), c.n_ff, e)?,
                    })
                })
                .collect::<Result<_>>()?,
            input_norm: t.vector("mm.input_norm.weight", e)?,
            patch_merger: t.matrix("mm.patch_merger.weight", c.merged_width(), e)?,
            mm: [
                t.matrix("mm.1.weight", e, c.n_adapter)?,
                t.matrix("mm.2.weight", c.n_adapter, c.n_out)?,
            ],
        };
        table.finish("the projector", |_| true)?;
        Ok(weights)
    }
}
