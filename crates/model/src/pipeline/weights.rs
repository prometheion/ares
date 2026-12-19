//! The arena of a device's weights, for both pipelines: every dense weight of a device in one
//! allocation (the driver rounds every allocation up, and a model has hundreds of tensors), each
//! tensor at a multiple of [`ALIGN`] bytes ([`Arena`]), and a matrix there as the kernels read it
//! ([`Mat`]). What a pipeline puts where (which rows of which tensor a device of a split holds,
//! and in which layout) is its own (`dense/load.rs`, `mixture/load.rs`); where the bytes
//! come from and how they are uploaded is `blocks/arena.rs`.

use std::ops::Range;

use crate::blocks::arena::{ALIGN, Ranges, Source, row_bytes};
use crate::files::Matrix;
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
    /// The queries: per head the query then the gate, or the query alone where `gate` is
    /// some.
    pub q: Mat,
    /// A separate output-gate projection (`muse-glimmer`), `n_head * head_dim` rows.
    pub gate: Option<Mat>,
    pub k: Mat,
    pub v: Mat,
    pub out: Mat,
    pub q_norm: u64,
    pub k_norm: u64,
    /// Whether the layer rotates its queries and keys (some layers of `muse-glimmer` do
    /// not).
    pub rope: bool,
    /// Whether the rotation pairs adjacent values (`(2p, 2p + 1)`) instead of
    /// `(p, p + dim / 2)`.
    pub normal_rope: bool,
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
}

impl<'g> Arena<'g> {
    /// An arena that reads the range of every float matrix's weights.
    pub fn with_ranges(ranges: Ranges) -> Self {
        Self { ranges: Some(ranges), ..Self::default() }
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
        let mat = Mat { ty, n_in, n_out, at, layout, range };
        let rearrange = (layout == WeightLayout::Device).then_some((ty, n_out, n_in));
        self.len = at + mat.bytes().max(source.len());
        self.items.push(Item { at, source, rearrange });
        mat
    }

    /// `m` whole, in the file's layout.
    pub fn whole(&mut self, m: &Matrix<'g>) -> Mat {
        let range = self.range(m);
        let (n_out, n_in) = (m.rows() as u32, m.cols() as u32);
        self.matrix(m.ty(), n_out, n_in, Source::Bytes(m.bytes()), WeightLayout::File, range)
    }

    /// Rows `rows` of `m` (range after range) as a matrix of its own, in `layout`.
    pub fn rows(&mut self, m: &Matrix<'g>, rows: Vec<Range<usize>>, layout: WeightLayout) -> Mat {
        let (ty, n_out, n_in) = rows_shape(m, &rows);
        let source = match rows.as_slice() {
            [one] => {
                let size = row_bytes(m);
                Source::Bytes(&m.bytes()[one.start * size..one.end * size])
            }
            _ => Source::Rows(*m, rows),
        };
        let range = self.range(m);
        self.matrix(ty, n_out, n_in, source, layout, range)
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
            _ => Source::Columns(*m, columns),
        };
        let range = self.range(m);
        self.matrix(m.ty(), m.rows() as u32, n_in, source, layout, range)
    }
}

/// The type, rows and columns of rows `rows` of `m` as a matrix of their own.
pub(crate) fn rows_shape(m: &Matrix<'_>, rows: &[Range<usize>]) -> (GgmlType, u32, u32) {
    (m.ty(), rows.iter().map(|r| r.len()).sum::<usize>() as u32, m.cols() as u32)
}
