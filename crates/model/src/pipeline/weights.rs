//! The arena of a device's weights, for both pipelines: every dense weight of a device in one
//! allocation (the driver rounds every allocation up, and a model has hundreds of tensors), each
//! tensor at a multiple of [`ALIGN`] bytes ([`Arena`]), and a matrix there as the kernels read it
//! ([`Mat`]). What a pipeline puts where (which rows of which tensor a device of a split holds,
//! and in which layout) is its own (`dense/load.rs`, `mixture/load.rs`); where the bytes
//! come from and how they are uploaded is `blocks/arena.rs`.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use crate::blocks::arena::{ALIGN, Ranges, Source, row_bytes};
use crate::files::Matrix;
use crate::lora::{LoraSet, PairKind};
use ares_core::GgmlType;
use ares_cuda::{Kernels, WeightRange};
use ares_gpu::{RecurrentShape, WeightLayout};

/// A matrix on a device: `n_out` rows of `n_in` values of type `ty`, at offset `at` of the
/// arena, in `layout`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat {
    pub ty: GgmlType,
    pub n_in: u32,
    pub n_out: u32,
    pub at: u64,
    /// As the file stores it, or rearranged for the tensor cores (the dense pipeline's choice;
    /// the mixture keeps the file's).
    pub layout: WeightLayout,
    /// What the size of a float matrix's weights leaves of the tile kernels, which hold them as
    /// f16; [`WeightRange::Any`] for every other type, and for every matrix of an arena that
    /// only measures sizes.
    pub range: WeightRange,
    /// The group of LoRA entries targeting this matrix, or [`NO_LORA`].
    pub lora: u32,
}

/// No LoRA group targets a matrix.
pub(crate) const NO_LORA: u32 = u32::MAX;

/// One adapter's low-rank pair on a device, for a matrix (or a slice of one) of `n_out` rows
/// and `n_in` columns: `a` at `a` (of `rank` rows of `n_in` values) and `b` at `b` (of `rank`
/// rows of `n_out` values, transposed for coalesced reads along the output).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoraEntry {
    pub adapter: u32,
    pub a: u64,
    pub b: u64,
    pub n_in: u32,
    pub n_out: u32,
    pub rank: u32,
}

/// The LoRA entries of one matrix, one for each adapter that targets it.
#[derive(Clone, Debug, Default)]
pub(crate) struct LoraGroup {
    pub entries: Vec<LoraEntry>,
}

/// The embedding table's LoRA pair: `a` has one row of `rank` values per token, `b` has
/// `n_embd` rows of `rank` values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoraEmbed {
    pub adapter: u32,
    pub a: u64,
    pub b: u64,
    pub rank: u32,
}

impl Mat {
    /// The bytes of the matrix in the arena.
    pub fn bytes(&self) -> u64 {
        // The bytes of a layout are the same on every backend (`ares_quant::layout`).
        Kernels::layout_bytes(self.ty, self.layout, self.n_out, self.n_in).unwrap_or(0)
    }
}

// The weights of a layer's halves by role, one table for both pipelines (each fills them with
// its own cut of the tensors: a device's slice under a split, the whole layer otherwise).

/// A device's slice of a recurrent block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecurrentW {
    /// The geometry of the slice: its key heads and their value heads.
    pub shape: RecurrentShape,
    pub qkv: Mat,
    pub z: Mat,
    pub beta: Mat,
    pub alpha: Mat,
    pub out: Mat,
    /// Offsets of f32 vectors: the taps of the convolution, the decay bias and
    /// factor per value head, the weight of the gated norm.
    pub taps: u64,
    pub dt_bias: u64,
    pub ssm_a: u64,
    pub ssm_norm: u64,
}

/// A device's slice of an attention block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionW {
    /// Query heads and KV heads of the slice.
    pub n_head: u32,
    pub n_kv: u32,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub out: Mat,
    pub q_norm: u64,
    pub k_norm: u64,
    /// The indexer of sparse attention, where the layer has one and the device reads it.
    pub indexer: Option<IndexerW>,
}

/// The indexer of a layer of sparse attention (`blocks/indexer.rs`): the products of its
/// queries and keys and the offsets of their norms' `f32` weights.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexerW {
    pub q: Mat,
    pub k: Mat,
    pub q_norm: u64,
    pub k_norm: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MixerW {
    Recurrent(RecurrentW),
    Attention(AttentionW),
    /// The device holds no head of this block: its partial result is zero.
    Empty,
}

/// A stream mixer on a device (`blocks/mixer.rs`): the offset of its norm's weights (a value
/// per value and stream) and its matrices in the file's layout, which the fused read reads as
/// they are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamMixerW {
    pub norm: u64,
    pub down: Mat,
    pub up: Mat,
    pub inject: Option<Mat>,
}

/// One tensor of an arena.
pub(crate) struct Item<'g> {
    pub at: u64,
    pub source: Source<'g>,
    /// For a matrix in its device layout: its type, rows and columns. The source is the matrix
    /// in the file's layout.
    pub rearrange: Option<(GgmlType, u32, u32)>,
}

/// An arena being laid out: what goes where.
#[derive(Default)]
pub(crate) struct Arena<'g> {
    pub items: Vec<Item<'g>>,
    /// The end of the last tensor.
    pub len: u64,
    /// The range of the weights of every float matrix, read for the arena that is uploaded, not
    /// for one that only measures sizes (a pass over the bytes of every float matrix).
    pub ranges: Option<Ranges>,
    /// The adapters whose tensors the arena places beside the model's weights.
    pub(crate) lora: Option<Arc<LoraSet>>,
    /// Each matrix's LoRA entries, indexed by [`Mat::lora`].
    pub lora_groups: Vec<LoraGroup>,
    /// Which `(adapter, base tensor)` pairs this arena bound.
    pub lora_bound: HashSet<(usize, String)>,
}

impl<'g> Arena<'g> {
    /// An arena that reads the range of every float matrix's weights, with `lora` adapters'
    /// low-rank matrices placed in it beside the model's.
    pub fn with_ranges(ranges: Ranges, lora: Option<Arc<LoraSet>>) -> Self {
        Self { ranges: Some(ranges), lora, ..Self::default() }
    }

    /// The bytes the arena's allocation takes.
    pub fn bytes(&self) -> u64 {
        self.len.next_multiple_of(ALIGN).max(ALIGN)
    }

    /// Places `source` at the next multiple of [`ALIGN`]; returns its offset.
    pub fn push(&mut self, source: Source<'g>) -> u64 {
        let at = self.len.next_multiple_of(ALIGN);
        self.len = at + source.len();
        self.items.push(Item { at, source, rearrange: None });
        at
    }

    /// `values` as `f32`.
    pub fn floats(&mut self, values: &[f32]) -> u64 {
        self.push(Source::Floats(values.to_vec()))
    }

    /// The range of the weights of `m`: of the whole matrix, also where a device holds some of
    /// its rows or columns (no part of it is larger than the whole).
    pub fn range(&mut self, m: &Matrix<'_>) -> WeightRange {
        self.ranges.as_mut().map_or(WeightRange::Any, |ranges| ranges.of(m))
    }

    /// A matrix of `n_out` rows of `n_in` values of `ty` whose bytes in the file's layout are
    /// `source`, placed in `layout`.
    pub fn matrix(
        &mut self,
        ty: GgmlType,
        n_out: u32,
        n_in: u32,
        source: Source<'g>,
        layout: WeightLayout,
        range: WeightRange,
    ) -> Mat {
        let at = self.len.next_multiple_of(ALIGN);
        let mat = Mat { ty, n_in, n_out, at, layout, range, lora: NO_LORA };
        let rearrange = (layout == WeightLayout::Device).then_some((ty, n_out, n_in));
        self.len = at + mat.bytes().max(source.len());
        self.items.push(Item { at, source, rearrange });
        mat
    }

    /// `m` whole, in the file's layout.
    pub fn whole(&mut self, m: &Matrix<'g>) -> Mat {
        let range = self.range(m);
        let (n_out, n_in) = (m.rows() as u32, m.cols() as u32);
        let mut mat =
            self.matrix(m.ty(), n_out, n_in, Source::Bytes(m.bytes()), WeightLayout::File, range);
        mat.lora = self.lora_group(m, None, None);
        mat
    }

    /// Rows `rows` of `m` (range after range) as a matrix of its own, in `layout`.
    pub fn rows(&mut self, m: &Matrix<'g>, rows: Vec<Range<usize>>, layout: WeightLayout) -> Mat {
        let (ty, n_out, n_in) = rows_shape(m, &rows);
        let source = match rows.as_slice() {
            [one] => {
                let size = row_bytes(m);
                Source::Bytes(&m.bytes()[one.start * size..one.end * size])
            }
            _ => Source::Rows(*m, rows.clone()),
        };
        let range = self.range(m);
        let mut mat = self.matrix(ty, n_out, n_in, source, layout, range);
        mat.lora = self.lora_group(m, Some(&rows), None);
        mat
    }

    /// Columns `columns` of every row of `m` (range after range; whole blocks of the matrix's
    /// type, which `blocks::arena::columns_in` checks) as a matrix of its own, in `layout`.
    pub fn columns(
        &mut self,
        m: &Matrix<'g>,
        columns: Vec<Range<usize>>,
        layout: WeightLayout,
    ) -> Mat {
        let n_in = columns.iter().map(|r| r.len()).sum::<usize>() as u32;
        let source = match columns.as_slice() {
            [one] if one.start == 0 && one.end == m.cols() => Source::Bytes(m.bytes()),
            _ => Source::Columns(*m, columns.clone()),
        };
        let range = self.range(m);
        let mut mat = self.matrix(m.ty(), m.rows() as u32, n_in, source, layout, range);
        mat.lora = self.lora_group(m, None, Some(&columns));
        mat
    }

    /// Binds the LoRA pairs of `m` (sliced by `rows` and `columns` where the matrix is) into
    /// the arena, returning the group index or [`NO_LORA`].
    fn lora_group(
        &mut self,
        m: &Matrix<'g>,
        rows: Option<&[Range<usize>]>,
        columns: Option<&[Range<usize>]>,
    ) -> u32 {
        let Some(name) = m.name() else { return NO_LORA };
        let Some(set) = self.lora.clone() else { return NO_LORA };
        let mut entries = Vec::new();
        for (adapter, a_def) in set.adapters.iter().enumerate() {
            let Some(pair) = a_def.pairs.get(name) else { continue };
            let rank = pair.rank as usize;
            let (a_slice, b_slice, n_in, n_out) = match pair.kind {
                PairKind::Matrix => {
                    let a = slice_lora_columns(&pair.a, rank, pair.n_in as usize, columns);
                    let rows_b = slice_lora_rows(&pair.b, rank, rows);
                    let n_in = columns
                        .map_or(pair.n_in, |c| c.iter().map(|r| r.len() as u32).sum::<u32>());
                    let n_out =
                        rows.map_or(pair.n_out, |r| r.iter().map(Range::len).sum::<usize>() as u32);
                    let b = transpose_lora_b(&rows_b, n_out as usize, rank);
                    (a, b, n_in, n_out)
                }
                // A tied output head uses the embedding table's flipped pair: its stored `a`
                // (one row of rank values per token) is the output side, and its stored `b`
                // (one row of rank values per embedding value) is transposed to read the hidden
                // row.
                PairKind::Embedding => {
                    let n_embd = pair.n_in as usize;
                    let a = match columns {
                        None => {
                            let mut a = vec![0.0f32; rank * n_embd];
                            for j in 0..n_embd {
                                for r in 0..rank {
                                    a[r * n_embd + j] = pair.b[j * rank + r];
                                }
                            }
                            a
                        }
                        Some(ranges) => {
                            let n = ranges.iter().map(Range::len).sum::<usize>();
                            let mut a = vec![0.0f32; rank * n];
                            for r in 0..rank {
                                let mut off = 0;
                                for range in ranges {
                                    for j in range.clone() {
                                        a[r * n + off] = pair.b[j * rank + r];
                                        off += 1;
                                    }
                                }
                            }
                            a
                        }
                    };
                    let n_in = columns
                        .map_or(pair.n_in, |c| c.iter().map(|r| r.len() as u32).sum::<u32>());
                    let n_out =
                        rows.map_or(pair.n_out, |r| r.iter().map(Range::len).sum::<usize>() as u32);
                    let rows_b = slice_lora_rows(&pair.a, rank, rows);
                    let b = transpose_lora_b(&rows_b, n_out as usize, rank);
                    (a, b, n_in, n_out)
                }
            };
            self.lora_bound.insert((adapter, name.to_owned()));
            let (a, b) = (self.floats(&a_slice), self.floats(&b_slice));
            entries.push(LoraEntry { adapter: adapter as u32, a, b, n_in, n_out, rank: pair.rank });
        }
        if entries.is_empty() {
            return NO_LORA;
        }
        let id = self.lora_groups.len() as u32;
        self.lora_groups.push(LoraGroup { entries });
        id
    }

    /// Places the embedding table's LoRA pairs into the arena.
    pub fn lora_embedding(&mut self) -> Vec<LoraEmbed> {
        let Some(set) = self.lora.clone() else { return Vec::new() };
        let mut out = Vec::new();
        for (adapter, a_def) in set.adapters.iter().enumerate() {
            let Some(pair) = a_def.pairs.get("token_embd.weight") else { continue };
            if pair.kind != PairKind::Embedding {
                continue;
            }
            let b = transpose_lora_b(&pair.b, pair.n_in as usize, pair.rank as usize);
            self.lora_bound.insert((adapter, "token_embd.weight".to_owned()));
            let (a, b) = (self.floats(&pair.a), self.floats(&b));
            out.push(LoraEmbed { adapter: adapter as u32, a, b, rank: pair.rank });
        }
        out
    }
}

/// The output side `B` stored transposed: `n_out` rows of `rank` values become `rank` rows of
/// `n_out` values.
fn transpose_lora_b(values: &[f32], n_out: usize, rank: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rank * n_out];
    for o in 0..n_out {
        for r in 0..rank {
            out[r * n_out + o] = values[o * rank + r];
        }
    }
    out
}

/// Rows `rows` of the `rows * row_len` f32 values `values`, range after range.
fn slice_lora_rows(values: &[f32], row_len: usize, rows: Option<&[Range<usize>]>) -> Vec<f32> {
    match rows {
        None => values.to_vec(),
        Some(ranges) => {
            let mut out = Vec::new();
            for r in ranges {
                out.extend_from_slice(&values[r.start * row_len..r.end * row_len]);
            }
            out
        }
    }
}

/// Columns `columns` of every one of the `rows` rows of `cols` values `values`.
fn slice_lora_columns(
    values: &[f32],
    rows: usize,
    cols: usize,
    columns: Option<&[Range<usize>]>,
) -> Vec<f32> {
    match columns {
        None => values.to_vec(),
        Some(ranges) => {
            let mut out = Vec::with_capacity(rows * ranges.iter().map(Range::len).sum::<usize>());
            for r in 0..rows {
                let row = &values[r * cols..(r + 1) * cols];
                for range in ranges {
                    out.extend_from_slice(&row[range.clone()]);
                }
            }
            out
        }
    }
}

/// The type, rows and columns of rows `rows` of `m` as a matrix of their own.
pub(crate) fn rows_shape(m: &Matrix<'_>, rows: &[Range<usize>]) -> (GgmlType, u32, u32) {
    (m.ty(), rows.iter().map(|r| r.len()).sum::<usize>() as u32, m.cols() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_rows_and_columns_are_sliced_in_order_range_after_range() {
        // Two rows of rank 2: B for a matrix of two output rows.
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(slice_lora_rows(&values, 2, None), values);
        assert_eq!(
            slice_lora_rows(&values, 2, Some(&[1..2, 0..2])),
            vec![3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        );

        // One rank row of 4 input values, sliced by columns.
        let row = [10.0, 11.0, 12.0, 13.0];
        assert_eq!(slice_lora_columns(&row, 1, 4, None), row);
        assert_eq!(slice_lora_columns(&row, 1, 4, Some(&[2..4, 0..1])), vec![12.0, 13.0, 10.0]);
        // Two rank rows, each sliced the same way.
        let two = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0];
        assert_eq!(
            slice_lora_columns(&two, 2, 4, Some(&[1..3, 2..3])),
            vec![11.0, 12.0, 12.0, 21.0, 22.0, 22.0]
        );
        // B is stored transposed: two output rows of rank 3 become three rows of two.
        let b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(transpose_lora_b(&b, 2, 3), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
