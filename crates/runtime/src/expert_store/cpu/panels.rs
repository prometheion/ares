//! The products of a weight matrix with many rows of activations at once.
//!
//! The kernels of a decode step (`kernels.rs`) decode a row of the matrix for each product, which
//! is right for one row of activations and wasteful for a hundred. Here 64 rows of the matrix are
//! decoded once into a [`Panel`], whose bytes lie in the order the products read them, and
//! multiplied with every row of activations that wants them:
//!
//! - values are taken 32 at a time, a block (every type here has one scale for 32 values, or a
//!   scale and a minimum, as the activations do), and of a block 4 at a time, a group. For a
//!   group the 64 rows' codes lie side by side, 4 bytes a row, so one broadcast of 4 activation
//!   codes meets eight registers of weights, and the sums of eight rows of the matrix fill a
//!   register without a horizontal add;
//! - the integer sum of a block is exact; it becomes a float once a block, times both scales;
//! - the instruction multiplies unsigned bytes with signed ones. The activations are the unsigned
//!   side: their codes plus 128, and 128 times the sum of a block's weights is taken off again.
//!   Hidden values of a squared ReLU are never negative and most of them are zero (nine of ten in
//!   Mistral 5 Nano): they go in as they are, and a group of four zeros is passed over
//!   ([`Codes::Sparse`]).
//!
//! The sums are those of the decode kernels but for the order in which the blocks' floats add up.

use std::arch::x86_64::*;

use ares_core::GgmlType;

use super::kernels::{Block32, block32_minimum, decode_block32};
use super::tables::Tables;

/// Rows of the matrix in a panel.
pub(super) const PANEL_ROWS: usize = 64;
/// Values in a block, and bytes of a block of a panel.
const BLOCK: usize = 32;
const BLOCK_BYTES: usize = PANEL_ROWS * BLOCK;

/// Memory on a 64-byte boundary that a thread keeps between tasks.
#[derive(Debug, Default)]
pub(super) struct Aligned<T: Copy + Default> {
    lines: Vec<Line>,
    _of: std::marker::PhantomData<T>,
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct Line([u8; 64]);

impl<T: Copy + Default> Aligned<T> {
    /// Room for `len` values, whose content is whatever it was; the address stays while `len`
    /// does not grow beyond what was asked before.
    pub(super) fn room(&mut self, len: usize) -> *mut T {
        const { assert!(align_of::<T>() <= 64) };
        let lines = (len * size_of::<T>()).div_ceil(64);
        if self.lines.len() < lines {
            self.lines.resize(lines, Line([0; 64]));
        }
        self.lines.as_mut_ptr().cast()
    }
}

/// The types a [`Panel`] is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PanelKind(Block32);

impl PanelKind {
    /// The kind of a matrix of `ty`, where a panel can hold it and this CPU multiplies it: without
    /// AVX-VNNI pairs of products are summed in 16 bits, which holds codes of up to 64.
    pub(super) fn of(ty: GgmlType, vnni: bool) -> Option<Self> {
        let kind = Block32::of(ty)?;
        let wide = matches!(kind, Block32::Q8_0 | Block32::Iq4Nl);
        (vnni || !wide).then_some(Self(kind))
    }

    /// Bytes of `values` values of a row.
    pub(super) fn row_bytes(self, values: usize) -> usize {
        values / BLOCK * self.0.ty().block_bytes() as usize
    }

    /// Whether a block has a minimum: the products need the sums of the activations' codes.
    fn minimum(self) -> bool {
        block32_minimum(self.0)
    }
}

/// The codes of a row of activations.
#[derive(Clone, Copy, Debug)]
pub(super) enum Codes {
    /// Codes of any sign plus 128.
    Offset,
    /// Codes that are not negative, most of them zero.
    Sparse,
}

/// Rows of activations for a panel: `codes` a byte a value, `scales` a scale and `sums` the sum of
/// the codes (without an offset) for every 32, each `stride` values a row (`stride / 32`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    pub(super) codes: *const u8,
    pub(super) scales: *const f32,
    pub(super) sums: *const i32,
    pub(super) stride: usize,
    pub(super) n: usize,
}

/// Up to [`PANEL_ROWS`] rows of a matrix over a range of its columns, decoded.
#[derive(Debug, Default)]
pub(super) struct Panel {
    codes: Aligned<u8>,
    /// Per block, a value for each row: the scale, the minimum, and 128 times the sum of the
    /// codes, negated.
    scales: Aligned<f32>,
    minimums: Aligned<f32>,
    offsets: Aligned<i32>,
    /// Eight rows of the matrix, decoded and not in order yet.
    rows: Aligned<u8>,
    blocks: usize,
    minimum: bool,
}

/// Turns eight registers of eight words round: word `j` of register `i` goes to word `i` of
/// register `j`.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
    let t = [
        _mm256_unpacklo_epi32(r[0], r[1]),
        _mm256_unpackhi_epi32(r[0], r[1]),
        _mm256_unpacklo_epi32(r[2], r[3]),
        _mm256_unpackhi_epi32(r[2], r[3]),
        _mm256_unpacklo_epi32(r[4], r[5]),
        _mm256_unpackhi_epi32(r[4], r[5]),
        _mm256_unpacklo_epi32(r[6], r[7]),
        _mm256_unpackhi_epi32(r[6], r[7]),
    ];
    let u = [
        _mm256_unpacklo_epi64(t[0], t[2]),
        _mm256_unpackhi_epi64(t[0], t[2]),
        _mm256_unpacklo_epi64(t[1], t[3]),
        _mm256_unpackhi_epi64(t[1], t[3]),
        _mm256_unpacklo_epi64(t[4], t[6]),
        _mm256_unpackhi_epi64(t[4], t[6]),
        _mm256_unpacklo_epi64(t[5], t[7]),
        _mm256_unpackhi_epi64(t[5], t[7]),
    ];
    [
        _mm256_permute2x128_si256::<0x20>(u[0], u[4]),
        _mm256_permute2x128_si256::<0x20>(u[1], u[5]),
        _mm256_permute2x128_si256::<0x20>(u[2], u[6]),
        _mm256_permute2x128_si256::<0x20>(u[3], u[7]),
        _mm256_permute2x128_si256::<0x31>(u[0], u[4]),
        _mm256_permute2x128_si256::<0x31>(u[1], u[5]),
        _mm256_permute2x128_si256::<0x31>(u[2], u[6]),
        _mm256_permute2x128_si256::<0x31>(u[3], u[7]),
    ]
}

impl Panel {
    /// Decodes `rows` rows (at most [`PANEL_ROWS`]; the others are zero) of `values` values of
    /// `kind` into the panel: row `j` starts at `row(j)`.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2, FMA and F16C, and every `row(j)` address `values` values, whole
    /// blocks of the kind.
    pub(super) unsafe fn decode(
        &mut self,
        t: &Tables,
        kind: PanelKind,
        rows: usize,
        values: usize,
        row: impl Fn(usize) -> *const u8,
    ) {
        macro_rules! kinds {
            ($($kind:path),*) => {
                match kind.0 {
                    // SAFETY: the caller's guarantees.
                    $($kind => unsafe { self.fill::<{ $kind.number() }>(t, rows, values, row) },)*
                }
            };
        }
        kinds!(
            Block32::Q4_0,
            Block32::Q4_1,
            Block32::Q5_0,
            Block32::Q5_1,
            Block32::Q8_0,
            Block32::Iq4Nl,
            Block32::Mxfp4
        );
        self.minimum = kind.minimum();
    }

    /// [`Panel::decode`] for the kind of number `K`.
    ///
    /// # Safety
    ///
    /// As [`Panel::decode`].
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn fill<const K: u8>(
        &mut self,
        t: &Tables,
        n_rows: usize,
        values: usize,
        row: impl Fn(usize) -> *const u8,
    ) {
        let blocks = values / BLOCK;
        let block_bytes = Block32::ALL[usize::from(K)].ty().block_bytes() as usize;
        self.blocks = blocks;
        let codes = self.codes.room(blocks * BLOCK_BYTES);
        let scales = self.scales.room(blocks * PANEL_ROWS);
        let minimums = self.minimums.room(blocks * PANEL_ROWS);
        let offsets = self.offsets.room(blocks * PANEL_ROWS);
        let decoded = self.rows.room(8 * blocks * BLOCK);
        let (ones, wide) = (_mm256_set1_epi8(1), _mm256_set1_epi16(1));
        for part in 0..PANEL_ROWS / 8 {
            // SAFETY: rows and blocks inside what the caller vouches for, and inside the panel's
            // own arrays as they were sized above.
            unsafe {
                for j in 0..8 {
                    let (at, to) = (8 * part + j, decoded.add(j * blocks * BLOCK));
                    if at >= n_rows {
                        std::ptr::write_bytes(to, 0, blocks * BLOCK);
                        for b in 0..blocks {
                            *scales.add(b * PANEL_ROWS + at) = 0.0;
                            *minimums.add(b * PANEL_ROWS + at) = 0.0;
                            *offsets.add(b * PANEL_ROWS + at) = 0;
                        }
                        continue;
                    }
                    let from = row(at);
                    for b in 0..blocks {
                        let (block, d, m) = decode_block32::<K>(t, from.add(b * block_bytes));
                        _mm256_store_si256(to.add(b * BLOCK).cast(), block);
                        *scales.add(b * PANEL_ROWS + at) = d;
                        *minimums.add(b * PANEL_ROWS + at) = m;
                        // The sum of the codes: ones times signed bytes, in pairs, in fours.
                        let sum = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, block), wide);
                        let sum = _mm_add_epi32(
                            _mm256_castsi256_si128(sum),
                            _mm256_extracti128_si256::<1>(sum),
                        );
                        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
                        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum));
                        *offsets.add(b * PANEL_ROWS + at) = -128 * _mm_cvtsi128_si32(sum);
                    }
                }
                for b in 0..blocks {
                    let block: [__m256i; 8] = std::array::from_fn(|j| {
                        _mm256_load_si256(decoded.add((j * blocks + b) * BLOCK).cast())
                    });
                    for (group, codes_of) in transpose(block).into_iter().enumerate() {
                        let to = codes.add(b * BLOCK_BYTES + group * 256 + part * 32);
                        _mm256_store_si256(to.cast(), codes_of);
                    }
                }
            }
        }
    }

    /// Adds the products of the panel with `rows` to `sums`, [`PANEL_ROWS`] values for each.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2, FMA and F16C, and AVX-VNNI where `vnni`. The rows must have as many
    /// values as the panel has columns, `sums` address [`PANEL_ROWS`] values for each on a 32-byte
    /// boundary, and codes said to be [`Codes::Sparse`] must not be negative.
    pub(super) unsafe fn multiply(&self, vnni: bool, codes: Codes, rows: Rows, sums: *mut f32) {
        // SAFETY: the caller's guarantees.
        unsafe {
            match (vnni, codes, self.minimum) {
                (true, Codes::Offset, false) => multiply_vnni::<false, false>(self, rows, sums),
                (true, Codes::Offset, true) => multiply_vnni::<false, true>(self, rows, sums),
                (true, Codes::Sparse, false) => multiply_vnni::<true, false>(self, rows, sums),
                (true, Codes::Sparse, true) => multiply_vnni::<true, true>(self, rows, sums),
                (false, Codes::Offset, false) => multiply_avx2::<false, false>(self, rows, sums),
                (false, Codes::Offset, true) => multiply_avx2::<false, true>(self, rows, sums),
                (false, Codes::Sparse, false) => multiply_avx2::<true, false>(self, rows, sums),
                (false, Codes::Sparse, true) => multiply_avx2::<true, true>(self, rows, sums),
            }
        }
    }
}

/// `sum` and the sums of four products each of the unsigned bytes `q` and the signed ones `w`, with
/// AVX2: pairs in 16 bits, which hold 255 times 64 twice ([`PanelKind::of`]).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn add_products_avx2(sum: __m256i, q: __m256i, w: __m256i) -> __m256i {
    let pairs = _mm256_maddubs_epi16(q, w);
    _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
}

/// The same with AVX-VNNI.
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni")]
fn add_products_vnni(sum: __m256i, q: __m256i, w: __m256i) -> __m256i {
    _mm256_dpbusd_avx_epi32(sum, q, w)
}

/// Defines [`Panel::multiply`] in one form of the CPU.
macro_rules! multiply {
    ($name:ident, $features:literal, $add_products:ident) => {
        /// # Safety
        ///
        /// As [`Panel::multiply`].
        #[target_feature(enable = $features)]
        unsafe fn $name<const SPARSE: bool, const MINIMUM: bool>(
            panel: &Panel,
            rows: Rows,
            sums: *mut f32,
        ) {
            let codes: *const u8 = panel.codes.lines.as_ptr().cast();
            let scales: *const f32 = panel.scales.lines.as_ptr().cast();
            let minimums: *const f32 = panel.minimums.lines.as_ptr().cast();
            let offsets: *const i32 = panel.offsets.lines.as_ptr().cast();
            for b in 0..panel.blocks {
                // SAFETY: block b of the panel, and of every row what the caller vouches for.
                unsafe {
                    let (w, at) = (codes.add(b * BLOCK_BYTES), b * PANEL_ROWS);
                    for r in 0..rows.n {
                        let d = *rows.scales.add(r * (rows.stride / BLOCK) + b);
                        if SPARSE && d == 0.0 {
                            continue;
                        }
                        let q = rows.codes.add(r * rows.stride + b * BLOCK);
                        let mut acc: [__m256i; 8] = if SPARSE {
                            [_mm256_setzero_si256(); 8]
                        } else {
                            std::array::from_fn(|p| {
                                _mm256_load_si256(offsets.add(at + 8 * p).cast())
                            })
                        };
                        macro_rules! group {
                            ($g:expr) => {{
                                let g = $g;
                                let q4 =
                                    _mm256_set1_epi32(q.add(4 * g).cast::<i32>().read_unaligned());
                                let w = w.add(256 * g);
                                for (p, acc) in acc.iter_mut().enumerate() {
                                    let w8 = _mm256_load_si256(w.add(32 * p).cast());
                                    *acc = $add_products(*acc, q4, w8);
                                }
                            }};
                        }
                        if SPARSE {
                            let all = _mm256_loadu_si256(q.cast());
                            let zero = _mm256_cmpeq_epi32(all, _mm256_setzero_si256());
                            let mut left =
                                !(_mm256_movemask_ps(_mm256_castsi256_ps(zero)) as u32) & 0xff;
                            while left != 0 {
                                group!(left.trailing_zeros() as usize);
                                left &= left - 1;
                            }
                        } else {
                            for g in 0..8 {
                                group!(g);
                            }
                        }
                        let d = _mm256_set1_ps(d);
                        let sums = sums.add(r * PANEL_ROWS);
                        let low = if MINIMUM {
                            let sum = *rows.sums.add(r * (rows.stride / BLOCK) + b);
                            _mm256_mul_ps(d, _mm256_set1_ps(sum as f32))
                        } else {
                            _mm256_setzero_ps()
                        };
                        for (p, acc) in acc.into_iter().enumerate() {
                            let scale = _mm256_mul_ps(d, _mm256_load_ps(scales.add(at + 8 * p)));
                            let sums = sums.add(8 * p);
                            let mut sum = _mm256_load_ps(sums);
                            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), scale, sum);
                            if MINIMUM {
                                let least = _mm256_load_ps(minimums.add(at + 8 * p));
                                sum = _mm256_fmadd_ps(least, low, sum);
                            }
                            _mm256_store_ps(sums, sum);
                        }
                    }
                }
            }
        }
    };
}

multiply!(multiply_avx2, "avx2,fma,f16c", add_products_avx2);
multiply!(multiply_vnni, "avx2,fma,f16c,avxvnni", add_products_vnni);
