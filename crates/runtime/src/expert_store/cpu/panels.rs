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

use super::kernels::{Block32, block32_minimum, decode_block32, f16_at, scale_min_k4};
use super::tables::Tables;

/// Rows of the matrix in a panel.
pub(super) const PANEL_ROWS: usize = 64;
/// Values in a block, and bytes of a block of a panel.
const BLOCK: usize = 32;
const BLOCK_BYTES: usize = PANEL_ROWS * BLOCK;
/// Rows of activations a panel is multiplied with at a time: their sums take 8 KiB.
const ROWS_AT_ONCE: usize = 32;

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
pub(super) enum PanelKind {
    Block32(Block32),
    /// The K-quants of 256 values a block with a scale and a minimum for every 32.
    Q4K,
    Q5K,
}

impl PanelKind {
    /// The kind of a matrix of `ty`, where a panel can hold it and this CPU multiplies it: without
    /// AVX-VNNI pairs of products are summed in 16 bits, which holds codes of up to 64.
    pub(super) fn of(ty: GgmlType, vnni: bool) -> Option<Self> {
        let kind = match ty {
            GgmlType::Q4_K => Self::Q4K,
            GgmlType::Q5_K => Self::Q5K,
            ty => Self::Block32(Block32::of(ty)?),
        };
        let wide = matches!(kind, Self::Block32(Block32::Q8_0 | Block32::Iq4Nl));
        (vnni || !wide).then_some(kind)
    }

    /// Bytes of `values` values of a row, whole blocks.
    pub(super) fn row_bytes(self, values: usize) -> usize {
        match self {
            Self::Block32(kind) => values / BLOCK * kind.ty().block_bytes() as usize,
            Self::Q4K => values / 256 * Q4K::BYTES,
            Self::Q5K => values / 256 * Q5K::BYTES,
        }
    }
}

/// How the blocks of 32 values of a row of the matrix are read.
trait Weights {
    /// Whether a block has a minimum: the products need the sums of the activations' codes.
    const MINIMUM: bool;

    /// Block `b` of the row at `row`: its codes in the order of the values, the scale and the
    /// minimum.
    ///
    /// # Safety
    ///
    /// The row must have the block, and the CPU AVX2, FMA and F16C.
    unsafe fn block(t: &Tables, row: *const u8, b: usize) -> (__m256i, f32, f32);

    /// The byte of a row where the bytes of block `b` begin, about: what a prefetch asks for.
    fn at(b: usize) -> usize;
}

/// The kind of [`Block32`] of number `K`.
struct Of<const K: u8>;

impl<const K: u8> Of<K> {
    #[inline(always)]
    fn bytes() -> usize {
        Block32::ALL[usize::from(K)].ty().block_bytes() as usize
    }
}

impl<const K: u8> Weights for Of<K> {
    const MINIMUM: bool = block32_minimum(Block32::ALL[K as usize]);

    #[inline(always)]
    unsafe fn block(t: &Tables, row: *const u8, b: usize) -> (__m256i, f32, f32) {
        // SAFETY: the caller's guarantees.
        unsafe { decode_block32::<K>(t, row.add(b * Self::bytes())) }
    }

    #[inline(always)]
    fn at(b: usize) -> usize {
        b * Self::bytes()
    }
}

/// `{ f16 d; f16 dmin; u8 scales[12]; (Q5_K: u8 qh[32];) u8 qs[128] }`: eight blocks of 32 codes, block
/// `2 k` in the low nibbles of bytes `32 k ..` and `2 k + 1` in the high ones (Q5_K: plus 16 where
/// the block's bit of `qh` is set). A weight is `d s q - dmin m`.
///
/// # Safety
///
/// As [`Weights::block`]; `HIGH` says Q5_K, `bytes` the bytes of a block of 256.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_block<const HIGH: bool>(row: *const u8, b: usize, bytes: usize) -> (__m256i, f32, f32) {
    let k = b % 8;
    let low = _mm256_set1_epi8(0x0f);
    // SAFETY: the bytes of the block of 256 that holds block `b`.
    unsafe {
        let from = row.add(b / 8 * bytes);
        let (d, least) = (f16_at(from), f16_at(from.add(2)));
        let packed = from.add(4).cast::<[u8; 12]>().read_unaligned();
        let (scale, minimum) = scale_min_k4(k, &packed);
        let qs = from.add(if HIGH { 48 } else { 16 } + 32 * (k / 2));
        let pairs = _mm256_loadu_si256(qs.cast());
        let shifted = if k % 2 == 1 { _mm256_srli_epi16::<4>(pairs) } else { pairs };
        let mut codes = _mm256_and_si256(shifted, low);
        if HIGH {
            let high = _mm256_loadu_si256(from.add(16).cast());
            let bit = _mm256_srl_epi16(high, _mm_cvtsi32_si128(k as i32));
            let bit = _mm256_and_si256(bit, _mm256_set1_epi8(1));
            codes = _mm256_or_si256(codes, _mm256_slli_epi16::<4>(bit));
        }
        (codes, d * f32::from(scale), -least * f32::from(minimum))
    }
}

struct Q4K;
struct Q5K;

impl Q4K {
    const BYTES: usize = 144;
}

impl Q5K {
    const BYTES: usize = 176;
}

impl Weights for Q4K {
    const MINIMUM: bool = true;

    #[inline(always)]
    unsafe fn block(_: &Tables, row: *const u8, b: usize) -> (__m256i, f32, f32) {
        // SAFETY: the caller's guarantees.
        unsafe { k_block::<false>(row, b, Self::BYTES) }
    }

    #[inline(always)]
    fn at(b: usize) -> usize {
        b * Self::BYTES / 8
    }
}

impl Weights for Q5K {
    const MINIMUM: bool = true;

    #[inline(always)]
    unsafe fn block(_: &Tables, row: *const u8, b: usize) -> (__m256i, f32, f32) {
        // SAFETY: the caller's guarantees.
        unsafe { k_block::<true>(row, b, Self::BYTES) }
    }

    #[inline(always)]
    fn at(b: usize) -> usize {
        b * Self::BYTES / 8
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
    /// Per block, a value for each row: the scale, the minimum where the kind has one, and 128
    /// times the sum of the codes, negated, where the panel was decoded with offsets.
    scales: Aligned<f32>,
    minimums: Aligned<f32>,
    offsets: Aligned<i32>,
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
    /// `kind` into the panel: row `j` starts at `row(j)`, which is asked for rows a little past the
    /// last one too, whose bytes are fetched for the next panel and not read. Without `offsets`
    /// the panel is for [`Codes::Sparse`] alone.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2, FMA and F16C, and every `row(j)` below `rows` address `values`
    /// values, whole blocks of the kind.
    pub(super) unsafe fn decode(
        &mut self,
        t: &Tables,
        kind: PanelKind,
        rows: usize,
        values: usize,
        offsets: bool,
        row: impl Fn(usize) -> *const u8,
    ) {
        macro_rules! fill {
            ($weights:ty) => {
                // SAFETY: the caller's guarantees.
                unsafe {
                    if offsets {
                        self.fill::<$weights, true>(t, rows, values, row);
                    } else {
                        self.fill::<$weights, false>(t, rows, values, row);
                    }
                }
            };
        }
        match kind {
            PanelKind::Block32(Block32::Q4_0) => fill!(Of<{ Block32::Q4_0.number() }>),
            PanelKind::Block32(Block32::Q4_1) => fill!(Of<{ Block32::Q4_1.number() }>),
            PanelKind::Block32(Block32::Q5_0) => fill!(Of<{ Block32::Q5_0.number() }>),
            PanelKind::Block32(Block32::Q5_1) => fill!(Of<{ Block32::Q5_1.number() }>),
            PanelKind::Block32(Block32::Q8_0) => fill!(Of<{ Block32::Q8_0.number() }>),
            PanelKind::Block32(Block32::Iq4Nl) => fill!(Of<{ Block32::Iq4Nl.number() }>),
            PanelKind::Block32(Block32::Mxfp4) => fill!(Of<{ Block32::Mxfp4.number() }>),
            PanelKind::Q4K => fill!(Q4K),
            PanelKind::Q5K => fill!(Q5K),
        }
    }

    /// [`Panel::decode`] for weights read as `W` says.
    ///
    /// # Safety
    ///
    /// As [`Panel::decode`].
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn fill<W: Weights, const OFFSETS: bool>(
        &mut self,
        t: &Tables,
        n_rows: usize,
        values: usize,
        row: impl Fn(usize) -> *const u8,
    ) {
        let blocks = values / BLOCK;
        self.blocks = blocks;
        self.minimum = W::MINIMUM;
        let codes = self.codes.room(blocks * BLOCK_BYTES);
        let scales = self.scales.room(blocks * PANEL_ROWS);
        let minimums = self.minimums.room(blocks * PANEL_ROWS);
        let offsets = self.offsets.room(blocks * PANEL_ROWS);
        let (ones, wide) = (_mm256_set1_epi8(1), _mm256_set1_epi16(1));
        for part in 0..PANEL_ROWS / 8 {
            let from: [*const u8; 8] = std::array::from_fn(|j| row(8 * part + j));
            // Eight rows are read side by side, which the CPU does not foresee: those of the next part
            // are asked for while these are decoded.
            let next: [*const u8; 8] = std::array::from_fn(|j| row(8 * part + 8 + j));
            for b in 0..blocks {
                let mut block = [_mm256_setzero_si256(); 8];
                // SAFETY: rows and blocks inside what the caller vouches for, and inside the panel's
                // own arrays as they were sized above; a prefetch may have any address.
                unsafe {
                    // A line of 64 bytes once.
                    let ahead = b == 0 || W::at(b) / 64 != W::at(b - 1) / 64;
                    for j in 0..8 {
                        let (at, mut d, mut m) = (8 * part + j, 0.0, 0.0);
                        if ahead {
                            _mm_prefetch::<_MM_HINT_T0>(next[j].wrapping_add(W::at(b)).cast());
                        }
                        if at < n_rows {
                            (block[j], d, m) = W::block(t, from[j], b);
                        }
                        *scales.add(b * PANEL_ROWS + at) = d;
                        if W::MINIMUM {
                            *minimums.add(b * PANEL_ROWS + at) = m;
                        }
                    }
                    let mut sums = _mm256_setzero_si256();
                    for (group, codes_of) in transpose(block).into_iter().enumerate() {
                        let to = codes.add(b * BLOCK_BYTES + group * 256 + part * 32);
                        _mm256_store_si256(to.cast(), codes_of);
                        if OFFSETS {
                            // Ones times signed bytes, in pairs, in fours: a sum for each row.
                            let pairs = _mm256_maddubs_epi16(ones, codes_of);
                            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, wide));
                        }
                    }
                    if OFFSETS {
                        // 128 times each, negated.
                        let less =
                            _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32::<7>(sums));
                        _mm256_store_si256(offsets.add(b * PANEL_ROWS + 8 * part).cast(), less);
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
        // A block of the panel meets every row before the next block does: as many rows at a time as
        // leave their sums in the first cache.
        for first in (0..rows.n).step_by(ROWS_AT_ONCE) {
            // SAFETY: a part of the caller's rows and of their sums.
            unsafe {
                let rows = Rows {
                    codes: rows.codes.add(first * rows.stride),
                    scales: rows.scales.add(first * (rows.stride / BLOCK)),
                    sums: rows.sums.add(first * (rows.stride / BLOCK)),
                    n: ROWS_AT_ONCE.min(rows.n - first),
                    ..rows
                };
                self.multiply_some(vnni, codes, rows, sums.add(first * PANEL_ROWS));
            }
        }
    }

    /// [`Panel::multiply`] for some of the rows.
    ///
    /// # Safety
    ///
    /// As [`Panel::multiply`].
    unsafe fn multiply_some(&self, vnni: bool, codes: Codes, rows: Rows, sums: *mut f32) {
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
