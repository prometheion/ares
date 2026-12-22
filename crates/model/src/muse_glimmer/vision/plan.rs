//! Where Muse Glimmer's tower's weights and activations lie, worked out from the configuration
//! and the types of the matrices alone, without a device: the counterpart of
//! `crate::qwen3vl::device::plan`, whose pieces it uses (the alignments, the [`Layout`] of a
//! backend, the cutting of a large matrix into parts that fit a slot).
//!
//! **The units** are the stem (the patch matrix, the position table and `v.pre_ln`), each
//! block, and the adapter's three matrices in parts of whole output rows, the first part of
//! `mm.0` with `v.post_ln`. A matrix is stored as the file stores it, with two exceptions:
//!
//! - the patch matrix (the sum of the two kernels, `f32`) has `3 * 14 * 14 = 588` inputs,
//!   which get zero columns up to the backend's step (608 on CUDA, 640 on Vulkan); the patch
//!   rows of an image are padded the same way;
//! - `mm.0` reads the four patches of a merged cell interleaved channel by channel (column
//!   `c * 4 + s`, llama.cpp's `ggml_permute` after the pixel-shuffle gather). The device's
//!   merged rows are the four patch rows side by side (column `s * n_embd + c`, what a gather
//!   of rows gives), so the columns of `mm.0` are put in that order when it is written: a float
//!   matrix in its own type, a quantized one (whose blocks cannot be reordered) decoded and
//!   stored as F16.
//!
//! **The scratch** holds, besides the regions of Qwen's (the residual, the heads, the
//! attention's output, a group's products), the place of every patch in the image (two `u32`)
//! and the gather from the tower's order into the merged rows (one `u32` a patch), which the
//! host writes with the patch rows ([`crate::muse_glimmer::vision::image::Order`]).

use std::ops::Range;

use ares_core::GgmlType;
use ares_gpu::HeadShape;

use crate::muse_glimmer::vision::config::Config;
use crate::muse_glimmer::vision::weights::{Matrix, Weights};
use crate::qwen3vl::device::plan::{
    Cursor, GROUP_PATCHES, Layout, MatrixAt, NormAt, SCRATCH_ALIGN, UNIT_ALIGN, device_inputs,
    parts,
};
use crate::qwen3vl::error::{Error, Result};

/// The stem's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemAt {
    /// The sum of the two patch kernels, `f32`, its inputs padded.
    pub patch: MatrixAt,
    /// The learned position table, `f32` rows of the tower's width.
    pub table: u64,
    /// `v.pre_ln`.
    pub pre_ln: NormAt,
}

/// A block's tensors. The biases of query, key and value lie one after the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAt {
    pub ln1: NormAt,
    pub q: MatrixAt,
    pub k: MatrixAt,
    pub v: MatrixAt,
    pub qkv_bias: u64,
    pub out: MatrixAt,
    pub out_bias: u64,
    pub ln2: NormAt,
    pub up: MatrixAt,
    pub up_bias: u64,
    pub down: MatrixAt,
    pub down_bias: u64,
}

/// A part of one of the adapter's matrices: its output rows `rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartAt {
    /// Which matrix: 0, 1 or 2 (`mm.0`, `mm.1`, `mm.2`).
    pub stage: usize,
    pub rows: Range<u32>,
    pub matrix: MatrixAt,
    /// In the first part of `mm.0`: `v.post_ln`, which runs before it.
    pub post_ln: Option<NormAt>,
    /// Whether it is the last part of its matrix, after which the GELU runs (`mm.0`, `mm.1`).
    pub last: bool,
}

/// What a unit holds and therefore what its work is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnitKind {
    Stem(StemAt),
    Block(usize, BlockAt),
    Adapter(PartAt),
}

/// A unit: its tensors and its bytes at `at` of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub kind: UnitKind,
    pub at: u64,
    pub bytes: u64,
}

/// The type of every matrix of a projector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixTypes {
    /// Per block: q, k, v, out, up, down.
    pub blocks: Vec<[GgmlType; 6]>,
    /// The adapter's three matrices.
    pub mm: [GgmlType; 3],
}

impl MatrixTypes {
    /// The types of a file's matrices.
    pub fn of(weights: &Weights<'_>) -> Self {
        Self {
            blocks: weights
                .blocks
                .iter()
                .map(|b| [&b.q, &b.k, &b.v, &b.out, &b.up, &b.down].map(|l| l.weight.ty()))
                .collect(),
            mm: weights.mm.each_ref().map(|m| m.ty()),
        }
    }

    /// Every matrix of the same type.
    pub fn all(config: &Config, ty: GgmlType) -> Self {
        Self { blocks: vec![[ty; 6]; config.n_layer], mm: [ty; 3] }
    }
}

/// Whether `ty` is a float type, whose values can be stored in another order one by one.
fn is_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// The type `mm.0` has on the device: its own when it is a float type, else F16.
pub fn mm0_device_type(ty: GgmlType) -> GgmlType {
    if is_float(ty) { ty } else { GgmlType::F16 }
}

/// The weights' layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    units: Vec<Unit>,
    image: u64,
    slot: u64,
    /// The inputs of the patch matrix on the device.
    patch_in: u32,
}

impl Plan {
    /// The layout of a projector of `config` whose matrices have `types`, for the backend of
    /// `layout`.
    pub fn new(config: &Config, types: &MatrixTypes, layout: &Layout) -> Result<Self> {
        let (e, ff, merged) = (config.n_embd, config.n_ff, config.merged_width());
        if types.blocks.len() != config.n_layer {
            return Err(Error::Inconsistent {
                what: format!(
                    "{} blocks of types for {} blocks",
                    types.blocks.len(),
                    config.n_layer
                ),
            });
        }
        let dim = |n: usize, what: &str| {
            u32::try_from(n)
                .map_err(|_| Error::Device { what: what.to_owned(), problem: format!("{n} rows") })
        };
        let mut units = Vec::new();

        let mut c = Cursor(0);
        let patch_in =
            device_inputs(layout, "the patch matrix", GgmlType::F32, config.patch_len())?;
        let table = (config.table_rows() as u64).checked_mul(e as u64 * 4).ok_or_else(|| {
            Error::Device {
                what: "the position table".to_owned(),
                problem: format!("{} rows of {e} values overflow", config.table_rows()),
            }
        })?;
        let stem = StemAt {
            patch: c.matrix(GgmlType::F32, patch_in, dim(e, "the patch matrix")?),
            table: c.take(table),
            pre_ln: c.norm(e),
        };
        units.push((UnitKind::Stem(stem), c.end()));

        for (l, [q, k, v, out, up, down]) in types.blocks.iter().copied().enumerate() {
            let name = |part: &str| format!("v.blk.{l}.{part}");
            let mut c = Cursor(0);
            let ln1 = c.norm(e);
            let square = |c: &mut Cursor, ty: GgmlType, part: &str| -> Result<MatrixAt> {
                Ok(c.matrix(ty, device_inputs(layout, &name(part), ty, e)?, dim(e, part)?))
            };
            let q = square(&mut c, q, "attn_q")?;
            let k = square(&mut c, k, "attn_k")?;
            let v = square(&mut c, v, "attn_v")?;
            let qkv_bias = c.vector(3 * e);
            let out = square(&mut c, out, "attn_out")?;
            let out_bias = c.vector(e);
            let ln2 = c.norm(e);
            let up = c.matrix(up, device_inputs(layout, &name("ffn_up"), up, e)?, dim(ff, "up")?);
            let up_bias = c.vector(ff);
            let down = c.matrix(
                down,
                device_inputs(layout, &name("ffn_down"), down, ff)?,
                dim(e, "down")?,
            );
            let down_bias = c.vector(e);
            let block = BlockAt {
                ln1,
                q,
                k,
                v,
                qkv_bias,
                out,
                out_bias,
                ln2,
                up,
                up_bias,
                down,
                down_bias,
            };
            units.push((UnitKind::Block(l, block), c.end()));
        }

        // The slot holds the largest of the stem and the blocks; the adapter's matrices are
        // cut into as few parts of whole tiles as fit it.
        let slot = units.iter().map(|(_, bytes)| *bytes).max().unwrap_or(0);
        let shapes = [
            ("mm.0", mm0_device_type(types.mm[0]), merged, config.n_adapter),
            ("mm.1", types.mm[1], config.n_adapter, config.n_adapter),
            ("mm.2", types.mm[2], config.n_adapter, config.n_out),
        ];
        for (stage, (name, ty, n_in, n_out)) in shapes.into_iter().enumerate() {
            let n_in = device_inputs(layout, name, ty, n_in)?;
            let n_out = dim(n_out, name)?;
            let norm = if stage == 0 { 8 * e as u64 } else { 0 };
            let cut = parts(ty, n_in, n_out, norm, slot, "the adapter")?;
            let count = cut.len();
            for (i, rows) in cut.into_iter().enumerate() {
                let mut c = Cursor(0);
                let post_ln = (stage == 0 && i == 0).then(|| c.norm(e));
                let matrix = c.matrix(ty, n_in, rows.end - rows.start);
                let part = PartAt { stage, rows, matrix, post_ln, last: i + 1 == count };
                units.push((UnitKind::Adapter(part), c.end()));
            }
        }

        let mut image = 0;
        let units: Vec<Unit> = units
            .into_iter()
            .map(|(kind, bytes)| {
                let at = image;
                image = (at + bytes).next_multiple_of(UNIT_ALIGN);
                Unit { kind, at, bytes }
            })
            .collect();
        let slot = units.iter().map(|u| u.bytes).max().unwrap_or(0);
        Ok(Self { units, image, slot, patch_in })
    }

    /// The units in the order the pass uses them.
    pub fn units(&self) -> &[Unit] {
        &self.units
    }

    /// The inputs of the patch matrix, and of a patch row, on the device.
    pub fn patch_inputs(&self) -> u32 {
        self.patch_in
    }

    /// The inputs of the widest `ffn_down` of the blocks, as the device has them.
    pub fn down_inputs(&self) -> u32 {
        self.units
            .iter()
            .filter_map(|u| match &u.kind {
                UnitKind::Block(_, b) => Some(b.down.n_in),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// The inputs of `mm.1` and `mm.2` on the device: the width the GELUs between the adapter's
    /// matrices write their activations in.
    pub fn adapter_inputs(&self) -> u32 {
        self.units
            .iter()
            .filter_map(|u| match &u.kind {
                UnitKind::Adapter(p) if p.stage > 0 => Some(p.matrix.n_in),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// The bytes of the whole image: what VRAM holds in the VRAM home, and page-locked RAM in
    /// the RAM home.
    pub fn image_bytes(&self) -> u64 {
        self.image
    }

    /// The bytes of one slot of the RAM home: the largest unit.
    pub fn slot_bytes(&self) -> u64 {
        self.slot
    }

    /// Writes the bytes of `unit` of `weights` into `out` (`unit.bytes` long); what lies
    /// between the tensors is zero.
    pub fn write_unit(&self, config: &Config, weights: &Weights<'_>, unit: &Unit, out: &mut [u8]) {
        assert_eq!(out.len() as u64, unit.bytes, "a buffer of the unit's size");
        out.fill(0);
        let vector = |out: &mut [u8], at: u64, values: &[f32]| {
            let at = at as usize;
            for (dst, v) in
                out[at..at + 4 * values.len()].as_chunks_mut::<4>().0.iter_mut().zip(values)
            {
                *dst = v.to_le_bytes();
            }
        };
        let norm = |out: &mut [u8], at: NormAt, norm: &crate::qwen3vl::weights::Norm| {
            vector(out, at.weight, &norm.weight);
            vector(out, at.bias, &norm.bias);
        };
        match &unit.kind {
            UnitKind::Stem(s) => {
                let n = config.patch_len();
                let row = s.patch.n_in as usize;
                let sum = weights.patch[0].iter().zip(&weights.patch[1]).map(|(a, b)| a + b);
                let sum: Vec<f32> = sum.collect();
                for (r, values) in sum.chunks_exact(n).enumerate() {
                    vector(out, s.patch.at + (r * row * 4) as u64, values);
                }
                vector(out, s.table, &weights.position);
                norm(out, s.pre_ln, &weights.pre_ln);
            }
            UnitKind::Block(l, b) => {
                let w = &weights.blocks[*l];
                norm(out, b.ln1, &w.ln1);
                for (at, layer) in [(&b.q, &w.q), (&b.k, &w.k), (&b.v, &w.v)] {
                    matrix(out, at, &layer.weight, 0..at.n_out);
                }
                let e = config.n_embd as u64 * 4;
                vector(out, b.qkv_bias, &w.q.bias);
                vector(out, b.qkv_bias + e, &w.k.bias);
                vector(out, b.qkv_bias + 2 * e, &w.v.bias);
                matrix(out, &b.out, &w.out.weight, 0..b.out.n_out);
                vector(out, b.out_bias, &w.out.bias);
                norm(out, b.ln2, &w.ln2);
                matrix(out, &b.up, &w.up.weight, 0..b.up.n_out);
                vector(out, b.up_bias, &w.up.bias);
                matrix(out, &b.down, &w.down.weight, 0..b.down.n_out);
                vector(out, b.down_bias, &w.down.bias);
            }
            UnitKind::Adapter(p) => {
                if let Some(at) = p.post_ln {
                    norm(out, at, &weights.post_ln);
                }
                let source = &weights.mm[p.stage];
                if p.stage == 0 {
                    interleaved(out, &p.matrix, source, p.rows.clone(), config.n_embd);
                } else {
                    matrix(out, &p.matrix, source, p.rows.clone());
                }
            }
        }
    }
}

/// Rows `rows` of `source` into the matrix at `m` as they are stored, each padded with zero
/// columns to `m.n_in`.
fn matrix(out: &mut [u8], m: &MatrixAt, source: &Matrix<'_>, rows: Range<u32>) {
    let file_row = source.bytes().len() / source.rows();
    let row = m.row_bytes() as usize;
    let bytes = &source.bytes()[rows.start as usize * file_row..rows.end as usize * file_row];
    let dst = &mut out[m.at as usize..(m.at + m.bytes()) as usize];
    for (dst, src) in dst.chunks_exact_mut(row).zip(bytes.chunks_exact(file_row)) {
        dst[..file_row].copy_from_slice(src);
    }
}

/// Rows `rows` of `mm.0` into the matrix at `m` with the columns of the device's merged rows:
/// column `s * n + c` of a row is the file's column `c * 4 + s`. A float matrix keeps its
/// type; any other is decoded and stored as F16 ([`mm0_device_type`]).
fn interleaved(out: &mut [u8], m: &MatrixAt, source: &Matrix<'_>, rows: Range<u32>, n: usize) {
    let cols = source.cols();
    let file_row = source.bytes().len() / source.rows();
    let row = m.row_bytes() as usize;
    let dst = &mut out[m.at as usize..(m.at + m.bytes()) as usize];
    let place = |j: usize| (j % 4) * n + j / 4;
    let mut decoded = vec![0.0f32; cols];
    for (r, dst) in (rows.start as usize..rows.end as usize).zip(dst.chunks_exact_mut(row)) {
        let src = &source.bytes()[r * file_row..(r + 1) * file_row];
        match source.ty() {
            GgmlType::F32 => {
                for (j, value) in src.as_chunks::<4>().0.iter().enumerate() {
                    dst[4 * place(j)..4 * place(j) + 4].copy_from_slice(value);
                }
            }
            GgmlType::F16 | GgmlType::BF16 => {
                for (j, value) in src.as_chunks::<2>().0.iter().enumerate() {
                    dst[2 * place(j)..2 * place(j) + 2].copy_from_slice(value);
                }
            }
            ty => {
                ares_quant::dequantize(ty, src, &mut decoded).expect("checked when loaded");
                for (j, value) in decoded.iter().enumerate() {
                    let half = ares_quant::f32_to_f16(*value).to_le_bytes();
                    dst[2 * place(j)..2 * place(j) + 2].copy_from_slice(&half);
                }
            }
        }
    }
}

/// Where the activations of one image lie in a scratch for images of up to `max_rows` rows
/// (`4 * max_rows` patches), as byte ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub max_rows: u32,
    /// The residual, `f32` rows of the tower's width. In the adapter the f16 input of `mm.1`
    /// and of `mm.2`.
    pub x: Range<u64>,
    /// Query, key and value of every patch in the attention's form. Before the first block the
    /// patch rows prepared for the patch matrix; in the adapter the prepared merged rows and
    /// the output of a part ([`ScratchPlan::part_out`] on).
    pub heads: Range<u64>,
    /// The attention's output, `f32` rows of the tower's width. Before the first block the
    /// image's patch rows (the input of a pass); in the adapter the merged rows, then the
    /// outputs of `mm.0` and `mm.1`, and at last the rows of a pass that writes into the
    /// scratch.
    pub attended: Range<u64>,
    /// A group's input of a product of the tower's width, prepared.
    pub act: Range<u64>,
    /// A group's output of query, key and value (three planes) or of up, `f32`.
    pub wide: Range<u64>,
    /// A group's input of down, prepared.
    pub act_ff: Range<u64>,
    /// A group's output of a product of the tower's width, `f32`.
    pub y: Range<u64>,
    /// The place of every patch: (column, row), `u32`.
    pub places: Range<u64>,
    /// The tower's row of every patch of the merged rows, `u32`.
    pub gather: Range<u64>,
    /// Where the output of an adapter part starts in `heads`, from its start.
    pub part_out: u64,
    pub bytes: u64,
}

impl ScratchPlan {
    /// The scratch of a projector of `config` with `plan`'s weights for images of up to
    /// `max_rows` rows, for the backend of `layout`.
    pub fn new(config: &Config, plan: &Plan, layout: &Layout, max_rows: u32) -> Self {
        let f16 = |n_in: usize, rows: u64| {
            layout.activation_bytes(n_in as u32, rows as u32).next_multiple_of(SCRATCH_ALIGN)
        };
        let (e, merged) = (config.n_embd as u64, config.merged_width());
        let rows = u64::from(max_rows);
        let patches = 4 * rows;
        let g = patches.min(u64::from(GROUP_PATCHES));
        let patch_in = plan.patch_inputs() as usize;
        let adapter_in = plan.adapter_inputs() as usize;
        let shape = HeadShape {
            n_head: config.n_head as u32,
            head_dim: config.head_dim() as u32,
            n_patches: patches as u32,
        };
        let widest_part = plan
            .units()
            .iter()
            .filter_map(|u| match &u.kind {
                UnitKind::Adapter(p) => Some(u64::from(p.matrix.n_out)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let part_out = f16(merged, rows);
        let widest_row = (config.n_adapter.max(config.n_out) as u64).max(merged as u64);
        let sizes = [
            (patches * e * 4).max(f16(adapter_in, rows)),
            shape.bytes().max(f16(patch_in, patches)).max(part_out + rows * widest_part * 4),
            (patches * e * 4).max(patches * patch_in as u64 * 4).max(rows * widest_row * 4),
            f16(config.n_embd, g),
            g * (3 * e).max(config.n_ff as u64) * 4,
            f16(plan.down_inputs() as usize, g),
            g * e * 4,
            patches * 8,
            patches * 4,
        ];
        let mut at = 0;
        let ranges: Vec<Range<u64>> = sizes
            .iter()
            .map(|bytes| {
                let start = at;
                at = (at + bytes).next_multiple_of(SCRATCH_ALIGN);
                start..start + bytes
            })
            .collect();
        Self {
            max_rows,
            x: ranges[0].clone(),
            heads: ranges[1].clone(),
            attended: ranges[2].clone(),
            act: ranges[3].clone(),
            wide: ranges[4].clone(),
            act_ff: ranges[5].clone(),
            y: ranges[6].clone(),
            places: ranges[7].clone(),
            gather: ranges[8].clone(),
            part_out,
            bytes: at,
        }
    }
}
