//! Where Mistral 5 Nano's projector weights and activations lie, worked out from the
//! configuration and the types of the matrices alone, without a device: the counterpart of
//! `crate::muse_glimmer::vision::plan`, whose pieces it uses (the alignments, the [`Layout`] of a
//! backend, the cutting of a large matrix into parts that fit a slot).
//!
//! **The units** are the stem (the patch matrix and the optional `v.pre_ln`), each block, and
//! the merger and adapter's three matrices in parts of whole output rows: `mm.patch_merger` with
//! `v.post_ln` and `mm.input_norm` in its first part, `mm.1` with a zero bias vector for the
//! tanh GELU in its last part, `mm.2` with `v.token_embd.img_break` in its last part. A matrix
//! is stored as the file stores it, with two exceptions:
//!
//! - the patch matrix (`f32`, `3 * 14 * 14 = 588` inputs) and every float matrix whose inputs
//!   are not a multiple of the backend's step get zero columns up to the step (32 on CUDA, 64
//!   on Vulkan); the patch rows are padded the same way;
//! - `mm.patch_merger` reads the four patches of a merged cell interleaved channel by channel
//!   (column `c * 4 + s`, as the reference's `merge` gives them). The device's merged rows are
//!   the four patch rows side by side (column `s * n_embd + c`, what `gather` gives), so the
//!   columns of `mm.patch_merger` are put in that order when it is written: a float matrix in
//!   its own type, a quantized one (whose blocks cannot be reordered) decoded and stored as F16.
//!
//! **The scratch** holds the residual of the patches, the f16 query, key and value of the
//! attention, its output, the merged rows, the group's products and prepared activations, the
//! places of the patches, the gather from the tower's order into the merged rows and the output
//! row map (cell or break row). The rows of a block's products are done a group of
//! [`GROUP_PATCHES`] patches at a time, like Muse Glimmer's.

use std::ops::Range;

use ares_core::GgmlType;
use ares_gpu::HeadShape;

use crate::nemochonk::vision::config::Config;
use crate::nemochonk::vision::weights::{Matrix, Weights};
use crate::qwen3vl::device::plan::{
    Cursor, GROUP_PATCHES, Layout, MatrixAt, SCRATCH_ALIGN, TENSOR_ALIGN, UNIT_ALIGN,
    device_inputs, parts,
};
use crate::qwen3vl::error::{Error, Result};

/// The stem's tensors: the patch matrix (`f32`, its inputs padded) and `v.pre_ln` when present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemAt {
    pub patch: MatrixAt,
    /// `v.pre_ln` weight (`n_embd` f32 values), when the file holds it.
    pub pre_ln: Option<u64>,
}

/// A block's tensors: RMS norm weights (no biases) and the seven matrices, no biases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAt {
    /// `v.blk.l.ln1.weight`.
    pub ln1: u64,
    pub q: MatrixAt,
    pub k: MatrixAt,
    pub v: MatrixAt,
    pub out: MatrixAt,
    /// `v.blk.l.ln2.weight`.
    pub ln2: u64,
    pub gate: MatrixAt,
    pub up: MatrixAt,
    pub down: MatrixAt,
}

/// A part of one of the merger and adapter's matrices: its output rows `rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartAt {
    /// Which matrix: 0 (`mm.patch_merger`), 1 (`mm.1`) or 2 (`mm.2`).
    pub stage: usize,
    pub rows: Range<u32>,
    pub matrix: MatrixAt,
    /// In the first part of the merger: `v.post_ln`, when the file holds it.
    pub post_ln: Option<u64>,
    /// In the first part of the merger: `mm.input_norm`, required.
    pub input_norm: Option<u64>,
    /// In the last part of `mm.1`: a vector of `n_adapter` zeros, the bias the tanh GELU
    /// reads (the projector has no biases).
    pub zero_bias: Option<u64>,
    /// In the last part of `mm.2`: `v.token_embd.img_break`, `n_out` f32 values.
    pub img_break: Option<u64>,
    /// Whether it is the last part of its matrix (after which the GELU, or the output rows,
    /// run).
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
    /// Per block: q, k, v, out, gate, up, down.
    pub blocks: Vec<[GgmlType; 7]>,
    /// The patch merger.
    pub merger: GgmlType,
    /// `mm.1` and `mm.2`.
    pub mm: [GgmlType; 2],
}

impl MatrixTypes {
    /// The types of a file's matrices.
    pub fn of(weights: &Weights<'_>) -> Self {
        Self {
            blocks: weights
                .blocks
                .iter()
                .map(|b| [&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down].map(|m| m.ty()))
                .collect(),
            merger: weights.patch_merger.ty(),
            mm: weights.mm.each_ref().map(|m| m.ty()),
        }
    }

    /// Every matrix of the same type.
    pub fn all(config: &Config, ty: GgmlType) -> Self {
        Self { blocks: vec![[ty; 7]; config.n_layer], merger: ty, mm: [ty; 2] }
    }
}

/// Whether `ty` is a float type, whose values can be stored in another order one by one.
fn is_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// The type `mm.patch_merger` has on the device: its own when it is a float type, else F16.
pub fn merger_device_type(ty: GgmlType) -> GgmlType {
    if is_float(ty) { ty } else { GgmlType::F16 }
}

/// The weights' layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    units: Vec<Unit>,
    image: u64,
    slot: u64,
    patch_in: u32,
    block_in: u32,
    down_in: u32,
    merger_in: u32,
    merger_out_in: u32,
    gelu_in: u32,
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
        let stem = StemAt {
            patch: c.matrix(GgmlType::F32, patch_in, dim(e, "the patch matrix")?),
            pre_ln: config.pre_ln.then(|| c.vector(e)),
        };
        units.push((UnitKind::Stem(stem), c.end()));

        let mut block_in = 0u32;
        let mut down_in = 0u32;
        for (l, [q, k, v, out, gate, up, down]) in types.blocks.iter().copied().enumerate() {
            let name = |part: &str| format!("v.blk.{l}.{part}");
            let mut c = Cursor(0);
            let ln1 = c.vector(e);
            let matrix = |c: &mut Cursor,
                          ty: GgmlType,
                          part: &str,
                          n_in: usize,
                          n_out: usize|
             -> Result<MatrixAt> {
                let n_in = device_inputs(layout, &name(part), ty, n_in)?;
                Ok(c.matrix(ty, n_in, dim(n_out, part)?))
            };
            let q = matrix(&mut c, q, "attn_q", e, e)?;
            let k = matrix(&mut c, k, "attn_k", e, e)?;
            let v = matrix(&mut c, v, "attn_v", e, e)?;
            let out = matrix(&mut c, out, "attn_out", e, e)?;
            let ln2 = c.vector(e);
            let gate = matrix(&mut c, gate, "ffn_gate", e, ff)?;
            let up = matrix(&mut c, up, "ffn_up", e, ff)?;
            let down = matrix(&mut c, down, "ffn_down", ff, e)?;
            for (what, n_in) in [
                ("q, k and v", [q.n_in, k.n_in, v.n_in]),
                ("gate and up", [gate.n_in, up.n_in, up.n_in]),
            ] {
                if n_in[0] != n_in[1] || n_in[0] != n_in[2] {
                    return Err(Error::Device {
                        what: format!("v.blk.{l}.{what}"),
                        problem: format!(
                            "their inputs have different padded widths {n_in:?}, and one norm \
                             writes them"
                        ),
                    });
                }
            }
            if out.n_in != q.n_in {
                return Err(Error::Device {
                    what: format!("v.blk.{l}.attn_out"),
                    problem: format!(
                        "its input width {} differs from the block's {} values; the attended \
                         rows are not padded",
                        out.n_in, e
                    ),
                });
            }
            block_in = block_in.max(q.n_in).max(gate.n_in).max(out.n_in);
            down_in = down_in.max(down.n_in);
            let block = BlockAt { ln1, q, k, v, out, ln2, gate, up, down };
            units.push((UnitKind::Block(l, block), c.end()));
        }

        // The slot holds the largest of the stem and the blocks; the merger and adapter's
        // matrices are cut into as few parts of whole tiles as fit it.
        let slot = units.iter().map(|(_, bytes)| *bytes).max().unwrap_or(0);

        let shapes = [
            ("mm.patch_merger", merger_device_type(types.merger), merged, e),
            ("mm.1", types.mm[0], e, config.n_adapter),
            ("mm.2", types.mm[1], config.n_adapter, config.n_out),
        ];
        let mut merger_in = 0u32;
        let mut merger_out_in = 0u32;
        let mut gelu_in = 0u32;
        for (stage, (name, ty, n_in, n_out)) in shapes.into_iter().enumerate() {
            let n_in = device_inputs(layout, name, ty, n_in)?;
            let n_out = dim(n_out, name)?;
            let extra = match stage {
                0 => {
                    let norms = if config.post_ln { 2 } else { 1 } * e as u64 * 4;
                    norms + 4 * TENSOR_ALIGN
                }
                1 => config.n_adapter as u64 * 4 + 4 * TENSOR_ALIGN,
                _ => n_out as u64 * 4 + 4 * TENSOR_ALIGN,
            };
            let cut = parts(ty, n_in, n_out, extra, slot, "the adapter")?;
            let count = cut.len();
            for (i, rows) in cut.into_iter().enumerate() {
                let mut c = Cursor(0);
                let post_ln = (stage == 0 && i == 0 && config.post_ln).then(|| c.vector(e));
                let input_norm = (stage == 0 && i == 0).then(|| c.vector(e));
                let matrix = c.matrix(ty, n_in, rows.end - rows.start);
                let last = i + 1 == count;
                let zero_bias = (stage == 1 && last).then(|| c.vector(config.n_adapter));
                let img_break = (stage == 2 && last).then(|| c.vector(config.n_out));
                let part =
                    PartAt { stage, rows, matrix, post_ln, input_norm, zero_bias, img_break, last };
                units.push((UnitKind::Adapter(part), c.end()));
            }
            match stage {
                0 => merger_in = n_in,
                1 => merger_out_in = n_in,
                _ => gelu_in = n_in,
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
        Ok(Self {
            units,
            image,
            slot,
            patch_in,
            block_in,
            down_in,
            merger_in,
            merger_out_in,
            gelu_in,
        })
    }

    /// The units in the order the pass uses them.
    pub fn units(&self) -> &[Unit] {
        &self.units
    }

    /// The inputs of the patch matrix, and of a patch row, on the device.
    pub fn patch_inputs(&self) -> u32 {
        self.patch_in
    }

    /// The inputs of the block's norms and products of the tower's width, as the device has
    /// them (the padded `n_embd`).
    pub fn block_inputs(&self) -> u32 {
        self.block_in
    }

    /// The inputs of the widest `ffn_down` of the blocks, as the device has them.
    pub fn down_inputs(&self) -> u32 {
        self.down_in
    }

    /// The inputs of `mm.patch_merger` on the device.
    pub fn merger_inputs(&self) -> u32 {
        self.merger_in
    }

    /// The inputs of `mm.1`, which the prepared merger output has: the padded `n_embd`.
    pub fn merger_out_inputs(&self) -> u32 {
        self.merger_out_in
    }

    /// The inputs of `mm.2`, which the tanh GELU of `mm.1` writes: the padded `n_adapter`.
    pub fn gelu_inputs(&self) -> u32 {
        self.gelu_in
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
        match &unit.kind {
            UnitKind::Stem(s) => {
                let n = config.patch_len();
                let row = s.patch.n_in as usize;
                for (r, values) in weights.patch.chunks_exact(n).enumerate() {
                    vector(out, s.patch.at + (r * row * 4) as u64, values);
                }
                if let Some(at) = s.pre_ln {
                    vector(out, at, weights.pre_ln.as_deref().expect("planned from pre_ln"));
                }
            }
            UnitKind::Block(l, b) => {
                let w = &weights.blocks[*l];
                vector(out, b.ln1, &w.ln1);
                for (at, layer) in [(&b.q, &w.q), (&b.k, &w.k), (&b.v, &w.v), (&b.out, &w.out)] {
                    matrix(out, at, layer, 0..at.n_out);
                }
                vector(out, b.ln2, &w.ln2);
                for (at, layer) in [(&b.gate, &w.gate), (&b.up, &w.up), (&b.down, &w.down)] {
                    matrix(out, at, layer, 0..at.n_out);
                }
            }
            UnitKind::Adapter(p) => {
                if let Some(at) = p.post_ln {
                    vector(out, at, weights.post_ln.as_deref().expect("planned from post_ln"));
                }
                if let Some(at) = p.input_norm {
                    vector(out, at, &weights.input_norm);
                }
                let source =
                    if p.stage == 0 { &weights.patch_merger } else { &weights.mm[p.stage - 1] };
                if p.stage == 0 {
                    interleaved(out, &p.matrix, source, p.rows.clone(), config.n_embd);
                } else {
                    matrix(out, &p.matrix, source, p.rows.clone());
                }
                let _ = p.zero_bias;
                if let Some(at) = p.img_break {
                    vector(out, at, &weights.img_break);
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

/// Rows `rows` of `mm.patch_merger` into the matrix at `m` with the columns of the device's
/// merged rows: column `s * n + c` of a row is the file's column `c * 4 + s`. A float matrix
/// keeps its type; any other is decoded and stored as F16 ([`merger_device_type`]).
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

/// Where the activations of one image lie in a scratch for images of up to `max_cells` merged
/// cells (and at most `max_prompt_rows` output rows with their breaks), as byte ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    /// The most merged cells of an image (the patches are four times this).
    pub max_cells: u32,
    /// The most rows of a pass's output, breaks included.
    pub max_prompt_rows: u32,
    /// The residual, `f32` rows of the tower's width. After the merger it holds the merger
    /// and adapter outputs in `x` (stage 0's and stage 2's cells and part output).
    pub x: Range<u64>,
    /// Query, key and value of every patch in the attention's form. Before the first block the
    /// prepared patch rows; in the merger and adapter the prepared f16 input of the next
    /// matrix.
    pub heads: Range<u64>,
    /// The attention's output, `f32` rows of the tower's width. Before the first block the
    /// image's patch rows; in the merger the merged rows (`4 * n_embd` values each, as four
    /// patch rows side by side), then `mm.1`'s cells, then the output rows.
    pub attended: Range<u64>,
    /// A group's input of a product of the tower's width, prepared.
    pub act: Range<u64>,
    /// A group's output of query, key and value (three planes), of gate and up (two planes),
    /// f32.
    pub wide: Range<u64>,
    /// A group's input of down, prepared.
    pub act_ff: Range<u64>,
    /// A group's output of a product of the tower's width, `f32`.
    pub y: Range<u64>,
    /// The place of every patch: (column, row), `u32`.
    pub places: Range<u64>,
    /// The tower's row of every patch of the merged rows, `u32`.
    pub gather: Range<u64>,
    /// For every output row, the row of the cell rows buffer it reads (a cell, or the break
    /// row at `cells`), `u32`.
    pub row_index: Range<u64>,
    /// Where the part output of `mm.patch_merger` starts in `x` (from its start).
    pub stage0_part: u64,
    /// Where the part output of `mm.1` starts in `attended` (from its start).
    pub stage1_part: u64,
    /// Where the part output of `mm.2` starts in `x` (from its start).
    pub stage2_part: u64,
    pub bytes: u64,
}

impl ScratchPlan {
    /// The scratch of a projector of `config` with `plan`'s weights for images of up to
    /// `max_cells` merged cells and `max_prompt_rows` output rows, for the backend of `layout`.
    pub fn new(
        config: &Config,
        plan: &Plan,
        layout: &Layout,
        max_cells: u32,
        max_prompt_rows: u32,
    ) -> Self {
        let f16 = |n_in: usize, rows: u64| {
            layout.activation_bytes(n_in as u32, rows as u32).next_multiple_of(SCRATCH_ALIGN)
        };
        let e = config.n_embd as u64;
        let ff = config.n_ff as u64;
        let cells = u64::from(max_cells);
        let prompt_rows = u64::from(max_prompt_rows);
        let patches = 4 * cells;
        let g = patches.min(u64::from(GROUP_PATCHES));
        let patch_in = plan.patch_inputs() as usize;
        let block_in = plan.block_inputs() as usize;
        let down_in = plan.down_inputs() as usize;
        let merger_in = plan.merger_inputs() as usize;
        let merger_out_in = plan.merger_out_inputs() as usize;
        let gelu_in = plan.gelu_inputs() as usize;
        let shape = HeadShape {
            n_head: config.n_head as u32,
            head_dim: config.head_dim() as u32,
            n_patches: patches as u32,
        };
        let adapter = config.n_adapter as u64;
        let out = config.n_out as u64;
        let cells_e = (cells * e * 4).next_multiple_of(TENSOR_ALIGN);
        let cells_adapter = (cells * adapter * 4).next_multiple_of(TENSOR_ALIGN);
        let cells_out = (cells * out * 4).next_multiple_of(TENSOR_ALIGN);
        let stage0_part = cells_e;
        let stage1_part = cells_adapter;
        let stage2_part = cells_out;
        let sizes = [
            // x: the residual of the patches; the merger's cells and part output; mm.2's.
            (patches * e * 4).max(2 * cells_e).max(2 * cells_out),
            // heads: the attention's f16 rows; prepared patch rows, merged rows, merger
            // output, GELU output.
            shape
                .bytes()
                .max(f16(patch_in, patches))
                .max(f16(merger_in, cells))
                .max(f16(merger_out_in, cells))
                .max(f16(gelu_in, cells)),
            // attended: the attention's output; the input patch rows; the merged rows (four
            // patch rows side by side); mm.1's cells; the output rows (scratch output).
            (patches * e * 4)
                .max(patches * patch_in as u64 * 4)
                .max(2 * cells_adapter)
                .max(prompt_rows * out * 4),
            // act: a group's prepared activation of the block's width.
            f16(block_in, g),
            // wide: q, k, v (3 * e) or gate and up (2 * ff).
            g * (3 * e).max(2 * ff) * 4,
            f16(down_in, g),
            g * e * 4,
            patches * 8,
            patches * 4,
            prompt_rows * 4,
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
            max_cells,
            max_prompt_rows,
            x: ranges[0].clone(),
            heads: ranges[1].clone(),
            attended: ranges[2].clone(),
            act: ranges[3].clone(),
            wide: ranges[4].clone(),
            act_ff: ranges[5].clone(),
            y: ranges[6].clone(),
            places: ranges[7].clone(),
            gather: ranges[8].clone(),
            row_index: ranges[9].clone(),
            stage0_part,
            stage1_part,
            stage2_part,
            bytes: at,
        }
    }
}
