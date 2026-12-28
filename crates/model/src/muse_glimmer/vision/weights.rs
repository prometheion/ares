//! The weights of a `muse-glimmer-1.5` projector: which tensors there are, of which shape, and
//! where their bytes are.
//!
//! The table is exact against the [`Config`], as Qwen's (`crate::qwen3vl::weights`): a tensor
//! that is missing, has other dimensions than the configuration gives it, cannot be decoded,
//! or is in the file without being part of the projector is an error that names it. The
//! matrices of the blocks and the adapter stay as stored (borrowed from the file); the patch
//! kernels, the position table and the vectors are decoded to `f32` once.

use ares_gguf::Gguf;

pub use crate::files::Matrix;
use crate::files::Table;
use crate::muse_glimmer::vision::config::Config;
use crate::qwen3vl::error::Result;
pub use crate::qwen3vl::weights::{Linear, Norm};

/// One block of the tower. Query, key and value are three matrices (the file's `attn_q`,
/// `attn_k`, `attn_v`), which may be of different types.
#[derive(Clone, Debug)]
pub struct Block<'g> {
    /// The norm in front of the attention (`ln1`).
    pub ln1: Norm,
    /// Query, key and value, `n_embd` to `n_embd` each.
    pub q: Linear<'g>,
    pub k: Linear<'g>,
    pub v: Linear<'g>,
    /// The attention's output matrix (`attn_out`).
    pub out: Linear<'g>,
    /// The norm in front of the MLP (`ln2`).
    pub ln2: Norm,
    /// `n_embd` to `n_ff` (`ffn_up`).
    pub up: Linear<'g>,
    /// `n_ff` to `n_embd` (`ffn_down`).
    pub down: Linear<'g>,
}

/// Every tensor of a projector.
#[derive(Clone, Debug)]
pub struct Weights<'g> {
    /// The two patch kernels (`v.patch_embd.weight`, `.weight.1`), each `n_embd` rows of
    /// `3 * patch * patch` values in the order channel, row, column. A still image goes
    /// through both and the results are added. There is no patch bias.
    pub patch: [Vec<f32>; 2],
    /// The learned positions: `table_side * table_side` rows of `n_embd`, row `y * side + x`
    /// (`v.position_embd.weight`).
    pub position: Vec<f32>,
    /// The norm before the first block, whose output is the residual (`v.pre_ln`).
    pub pre_ln: Norm,
    /// The blocks, first to last.
    pub blocks: Vec<Block<'g>>,
    /// The norm after the last block (`v.post_ln`).
    pub post_ln: Norm,
    /// The adapter: `4 * n_embd` to `n_adapter`, `n_adapter` to `n_adapter`, `n_adapter` to
    /// `n_out` (`mm.0`, `mm.1`, `mm.2`), no biases.
    pub mm: [Matrix<'g>; 3],
}

impl<'g> Weights<'g> {
    /// Builds the table of a file against its configuration.
    pub fn load(gguf: &'g Gguf, c: &Config) -> Result<Self> {
        let mut table = Table::without_factors(gguf);
        let t = &mut table;
        let e = c.n_embd;
        let kernel = [c.patch as u64, c.patch as u64, 3, e as u64];
        let linear = |t: &mut Table<'g>, name: &str, cols: usize, rows: usize| -> Result<_> {
            Ok(Linear {
                weight: t.matrix(&format!("{name}.weight"), cols, rows)?,
                bias: t.vector(&format!("{name}.bias"), rows)?,
            })
        };
        let weights = Self {
            patch: [
                t.floats("v.patch_embd.weight", &kernel)?,
                t.floats("v.patch_embd.weight.1", &kernel)?,
            ],
            position: t.floats("v.position_embd.weight", &[e as u64, c.table_rows() as u64])?,
            pre_ln: norm(t, "v.pre_ln", e)?,
            blocks: (0..c.n_layer)
                .map(|i| {
                    let name = |part: &str| format!("v.blk.{i}.{part}");
                    Ok(Block {
                        ln1: norm(t, &name("ln1"), e)?,
                        q: linear(t, &name("attn_q"), e, e)?,
                        k: linear(t, &name("attn_k"), e, e)?,
                        v: linear(t, &name("attn_v"), e, e)?,
                        out: linear(t, &name("attn_out"), e, e)?,
                        ln2: norm(t, &name("ln2"), e)?,
                        up: linear(t, &name("ffn_up"), e, c.n_ff)?,
                        down: linear(t, &name("ffn_down"), c.n_ff, e)?,
                    })
                })
                .collect::<Result<_>>()?,
            post_ln: norm(t, "v.post_ln", e)?,
            mm: [
                t.matrix("mm.0.weight", c.merged_width(), c.n_adapter)?,
                t.matrix("mm.1.weight", c.n_adapter, c.n_adapter)?,
                t.matrix("mm.2.weight", c.n_adapter, c.n_out)?,
            ],
        };
        table.finish("the projector", |_| true)?;
        Ok(weights)
    }
}

fn norm(t: &mut Table<'_>, name: &str, len: usize) -> Result<Norm> {
    Ok(Norm {
        weight: t.vector(&format!("{name}.weight"), len)?,
        bias: t.vector(&format!("{name}.bias"), len)?,
    })
}
