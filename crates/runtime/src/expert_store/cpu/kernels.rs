//! The products of an expert on the CPU, on the file's quantized bytes.
//!
//! The arithmetic is that of the device kernels (`kernels/expert_ffn.cuh`):
//! the activations are the int8 codes with a scale per 32 values that
//! `ares_quantize_act` made, a product is an exact integer sum per 32 values
//! times the two scales, and the hidden values `silu(gate) * up` are
//! quantized the same way before the down product. What differs is the order
//! of the float additions, so the results agree to rounding, not to the bit.
//!
//! The written kernels need AVX2, FMA, F16C and BMI2 (x86-64-v3, which
//! [`super::Features::detect`] asks for before a job may use them); the
//! down products have a second form for AVX-VNNI. The decoded path is
//! portable and uses AVX2 for its sums only where the caller says the CPU
//! has it.
//!
//! - **Gate and up** (IQ2_S, IQ2_XXS, IQ1_M, IQ1_S, IQ3_XXS, IQ4_XS, Q4_K, Q5_K): row `j` of
//!   both matrices is multiplied with the same activations in one pass. For
//!   every 32 values the weights are decoded once (codebook magnitudes by a
//!   gather or by loads, or IQ4_XS's levels by a shuffle; signs; the integer
//!   scales of the groups), and each row of the step that uses the expert
//!   then costs five instructions per matrix: the signs go onto the
//!   activation codes, `maddubs` with the magnitudes, `madd` with the scales,
//!   and the sum joins a float accumulator times the activation's scale.
//!   Q4_K and Q5_K (`k_gate_up_row!`) have codes of 4 and 5 bits with a scale
//!   and a minimum per 32 values: the codes go into `maddubs` as they are,
//!   and the minimum takes the sum of the activations, which they carry.
//! - **Down** (Q2_0): a block is 64 two-bit codes in 16 bytes, value `i` in
//!   bits `2 (i % 4)` of byte `i / 4`. Plane `k` (the bits `2 k` of every
//!   byte) holds the values `4 i + k`, so the hidden codes are stored in that
//!   order once ([`store_hidden`]) and a plane multiplies them without the
//!   codes being unpacked. The code means `c - 1`; the `-1` is the sum of the
//!   hidden codes, taken off in integers.
//! - **Down in blocks of 32** (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL,
//!   [`Block32`]): a block decodes to 32 bytes in the order of its values
//!   (nibbles, a fifth bit from `qh`, IQ4_NL's levels by a shuffle), which
//!   multiply the hidden codes stored in that order with `maddubs` (or
//!   AVX-VNNI's `dpbusd`) into an exact integer sum per block; a minimum is
//!   added times the hidden codes' sum.
//! - **Down in blocks of 256** (IQ1_S, IQ2_XXS): each 32-value sub-block is
//!   decoded as in the gate and up kernels and multiplied with the hidden
//!   codes in value order, with the same exact integer sums per 32 values.
//! - **Every other weight type**, for gate and up and for down, and every type
//!   on a CPU without x86-64-v3 ([`GateKind::Other`], [`DownKind::Other`]):
//!   a row of the matrix is decoded
//!   to `f32` by the engine's reference decoder (`ares_quant`, which is ggml's
//!   bit for bit) and multiplied with the same rounded activations (code times
//!   scale) in `f32`. That is the product the device kernels of the type
//!   compute, `W x^`, summed in another order and without their exact integer
//!   sums per 32 values, so the two agree to `f32` rounding as the written
//!   kernels do. A row is decoded once for all the rows of the step that use
//!   the expert; the decoding is what such an expert costs (the types with
//!   kernels above are those of the Flash-Next files a miss was measured on).

use std::arch::x86_64::*;

use ares_core::GgmlType;

use super::tables::{Lanes16, Tables};

/// One row of a step as the gate and up kernels read it.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowIn {
    /// The row's `n_in` activation codes.
    pub q: *const i8,
    /// Its `(d, s)` pairs, two `f32` per 32 values, at any alignment.
    pub ds: *const u8,
    /// For IQ1_M: per 32 values, the sums of the four groups of 8 codes in
    /// lanes 0, 4, 8 and 12 ([`sum_groups`]).
    pub sum8: *const Lanes16,
    /// For Q2_0: the codes in the order of Q2_0's bit planes with their
    /// sums and scales per 16 values ([`Planes`]), which the kernel of Q2_0
    /// multiplies as it does hidden values.
    pub planes: Hidden,
}

/// The activation codes of the rows of a step in the form the Q2_0 kernel
/// multiplies ([`Order::Planes`], as hidden values are stored for a down
/// matrix of Q2_0): a row's codes in plane order, the sum of every 16 codes
/// and the scale of every 16 (that of their 32). A row takes `n_in` rounded
/// up to 128 values; the rest is zero.
#[derive(Debug, Default)]
pub(super) struct Planes {
    q: Vec<i8>,
    sum: Vec<i32>,
    scale: Vec<f32>,
    stride: usize,
}

impl Planes {
    /// The planes of `q`, rows of `n_in` codes with their `(d, s)` pairs per
    /// 32 values in `ds` (as a job holds them).
    pub(super) fn new(q: &[i8], ds: &[u8], n_in: usize) -> Self {
        let stride = n_in.next_multiple_of(128);
        let n_rows = q.len() / n_in;
        let mut planes = Self {
            q: vec![0; n_rows * stride],
            sum: vec![0; n_rows * stride / 16],
            scale: vec![0.0; n_rows * stride / 16],
            stride,
        };
        for b in 0..n_rows {
            for n in 0..n_in {
                let (pair, rest) = (n / 128, n % 128);
                let (half, i, k) = (rest / 64, rest % 64 / 4, rest % 4);
                let code = q[b * n_in + n];
                planes.q[b * stride + 128 * pair + 32 * k + 16 * half + i] = code;
                planes.sum[(b * stride + n) / 16] += i32::from(code);
            }
            for group in 0..n_in / 32 {
                let at = 8 * (b * n_in / 32 + group);
                let d = f32::from_le_bytes([ds[at], ds[at + 1], ds[at + 2], ds[at + 3]]);
                let first = (b * stride + 32 * group) / 16;
                planes.scale[first..first + 2].fill(d);
            }
        }
        planes
    }

    /// Row `b`'s planes as the kernel reads them; null pointers where there
    /// are none (a job of another kind).
    pub(super) fn row(&self, b: usize) -> Hidden {
        if self.q.is_empty() {
            let null = std::ptr::null_mut();
            return Hidden { q: null, sum: null.cast(), scale: null.cast() };
        }
        let at = b * self.stride;
        // The arrays are only read through these pointers.
        Hidden {
            q: self.q[at..].as_ptr().cast_mut(),
            sum: self.sum[at / 16..].as_ptr().cast_mut(),
            scale: self.scale[at / 16..].as_ptr().cast_mut(),
        }
    }
}

/// The quantized hidden values of one (expert, row) pair as the down kernel
/// reads them and [`store_hidden`] writes them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hidden {
    /// The codes, in the [`Order`] the kind of down reads them in.
    pub q: *mut i8,
    /// The sum of the codes of every 16 values.
    pub sum: *mut i32,
    /// The scale of the codes of every 16 values (that of their 32).
    pub scale: *mut f32,
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// What 32 weights decode to: magnitudes as unsigned bytes, a byte per value
/// that is negative where the weight is (and never zero), and the integer
/// scale of every pair of values as `i16`.
type Decoded = (__m256i, __m256i, __m256i);

/// One row's part of 32 values: `acc + da * sum(scale * magnitude * sign * q)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot32(w: Decoded, q: __m256i, da: __m256, acc: __m256) -> __m256 {
    let pairs = _mm256_maddubs_epi16(w.0, _mm256_sign_epi8(q, w.1));
    let sums = _mm256_madd_epi16(pairs, w.2);
    _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), da, acc)
}

/// IQ2_S, values `32 ib ..` of the block at `blk`:
/// `{ f16 d; u8 index[32]; u8 signs[32]; u8 high[8]; u8 scales[8] }`.
///
/// # Safety
///
/// `blk` must address a whole block (82 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq2_s(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: every read is inside the block the caller vouches for, and a
    // 10-bit index is inside the table of 1024 entries.
    unsafe {
        let low = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
            blk.add(2 + 4 * ib).cast::<i32>().read_unaligned(),
        ));
        let high = _mm_sllv_epi32(
            _mm_set1_epi32(i32::from(*blk.add(66 + ib))),
            _mm_setr_epi32(8, 6, 4, 2),
        );
        let index = _mm_or_si128(low, _mm_and_si128(high, _mm_set1_epi32(0x300)));
        let grid = _mm256_i32gather_epi64::<8>(t.iq2s_grid.as_ptr().cast(), index);
        // Sign byte l covers values 8 l ..: spread each to 8 bytes and test
        // one bit in each.
        let signs = _mm256_set1_epi32(blk.add(34 + 4 * ib).cast::<i32>().read_unaligned());
        let spread = _mm256_shuffle_epi8(
            signs,
            _mm256_setr_epi64x(
                0,
                0x0101_0101_0101_0101,
                0x0202_0202_0202_0202,
                0x0303_0303_0303_0303,
            ),
        );
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let negative = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
        let scales =
            _mm256_load_si256(t.iq2s_scales.as_ptr().add(usize::from(*blk.add(74 + ib))).cast());
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// IQ2_XXS, values `32 ib ..` of the block at `blk`:
/// `{ f16 d; 8 x { u8 index[4]; u32: four 7-bit sign indices, 4-bit scale } }`.
///
/// # Safety
///
/// `blk` must address a whole block (66 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq2_xxs(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: the reads are inside the block; an 8-bit index is inside the
    // grid of 256 entries and a 7-bit one inside the 128 sign entries.
    unsafe {
        let index = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
            blk.add(2 + 8 * ib).cast::<i32>().read_unaligned(),
        ));
        let grid = _mm256_i32gather_epi64::<8>(t.iq2xxs_grid.as_ptr().cast(), index);
        let aux = blk.add(6 + 8 * ib).cast::<u32>().read_unaligned();
        let sign_index = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(aux as i32), _mm_setr_epi32(0, 7, 14, 21)),
            _mm_set1_epi32(127),
        );
        let negative = _mm256_i32gather_epi64::<8>(t.iq2xxs_signs.as_ptr().cast(), sign_index);
        let scales = _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16);
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// Four codebook entries by four loads, where a gather is slow (the
/// efficiency cores): entry `l` goes to values `8 l ..`.
///
/// # Safety
///
/// Every 16-bit field of `index` must be inside the table at `table`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load4(table: *const u64, index: u64) -> __m256i {
    // SAFETY: the caller's guarantee for the four entries.
    unsafe {
        let low = _mm_unpacklo_epi64(
            _mm_loadl_epi64(table.add((index & 0xffff) as usize).cast()),
            _mm_loadl_epi64(table.add((index >> 16 & 0xffff) as usize).cast()),
        );
        let high = _mm_unpacklo_epi64(
            _mm_loadl_epi64(table.add((index >> 32 & 0xffff) as usize).cast()),
            _mm_loadl_epi64(table.add((index >> 48) as usize).cast()),
        );
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
    }
}

/// [`decode_iq2_s`] with loads instead of a gather.
///
/// # Safety
///
/// As [`decode_iq2_s`].
#[inline]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn decode_iq2_s_loads(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: as in the gather form; the four indices have 10 bits each.
    unsafe {
        let low = u64::from(blk.add(2 + 4 * ib).cast::<u32>().read_unaligned());
        let high = u64::from(*blk.add(66 + ib));
        let index = _pdep_u64(low, 0x00ff_00ff_00ff_00ff) | _pdep_u64(high, 0x0300_0300_0300_0300);
        let grid = load4(t.iq2s_grid.as_ptr(), index);
        let signs = _mm256_set1_epi32(blk.add(34 + 4 * ib).cast::<i32>().read_unaligned());
        let spread = _mm256_shuffle_epi8(
            signs,
            _mm256_setr_epi64x(
                0,
                0x0101_0101_0101_0101,
                0x0202_0202_0202_0202,
                0x0303_0303_0303_0303,
            ),
        );
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let negative = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
        let scales =
            _mm256_load_si256(t.iq2s_scales.as_ptr().add(usize::from(*blk.add(74 + ib))).cast());
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// [`decode_iq2_xxs`] with loads instead of gathers.
///
/// # Safety
///
/// As [`decode_iq2_xxs`].
#[inline]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn decode_iq2_xxs_loads(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: as in the gather form; indices of 8 and of 7 bits.
    unsafe {
        let index = blk.add(2 + 8 * ib).cast::<u32>().read_unaligned();
        let grid_index =
            _mm_cvtsi128_si64(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(index as i32))) as u64;
        let grid = load4(t.iq2xxs_grid.as_ptr(), grid_index);
        let aux = blk.add(6 + 8 * ib).cast::<u32>().read_unaligned();
        let signs = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(aux as i32), _mm_setr_epi32(0, 7, 14, 21)),
            _mm_set1_epi32(0x7f),
        );
        let sign_index = _mm_cvtsi128_si64(_mm_packus_epi32(signs, _mm_setzero_si128())) as u64;
        let negative = load4(t.iq2xxs_signs.as_ptr(), sign_index);
        let scales = _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16);
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// [`decode_iq1_m`] with loads instead of a gather.
///
/// # Safety
///
/// As [`decode_iq1_m`].
#[inline]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn decode_iq1_m_loads(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: as in the gather form; the four indices have 11 bits each.
    unsafe {
        let low = u64::from(blk.add(4 * ib).cast::<u32>().read_unaligned());
        let qh = u32::from(blk.add(32 + 2 * ib).cast::<u16>().read_unaligned());
        let high = _pext_u64(u64::from(qh), 0x7777);
        let index = _pdep_u64(low, 0x00ff_00ff_00ff_00ff) | _pdep_u64(high, 0x0700_0700_0700_0700);
        let grid = load4(t.iq1_grid.as_ptr(), index);
        let word = u32::from(blk.add(48 + 2 * (ib / 2)).cast::<u16>().read_unaligned());
        let scale_bits = (word >> (6 * (ib % 2))) & 63;
        let scales = _mm256_load_si256(t.iq1_scales.as_ptr().add(scale_bits as usize).cast());
        let delta_bits = (qh >> 3 & 1) | (qh >> 6 & 2) | (qh >> 9 & 4) | (qh >> 12 & 8);
        let deltas = _mm256_load_si256(t.iq1_deltas.as_ptr().add(delta_bits as usize).cast());
        let delta_scales = _mm256_sign_epi16(_mm256_srai_epi16::<3>(scales), deltas);
        (grid, scales, delta_scales)
    }
}

/// [`decode_iq1_s`] with loads instead of a gather.
///
/// # Safety
///
/// As [`decode_iq1_s`].
#[inline]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn decode_iq1_s_loads(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: as in the gather form; the four indices have 11 bits each.
    unsafe {
        let low = blk.add(2 + 4 * ib).cast::<u32>().read_unaligned();
        let qh = u32::from(blk.add(34 + 2 * ib).cast::<u16>().read_unaligned());
        let low16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(low as i32));
        let high = _mm_slli_epi32::<8>(_mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(qh as i32), _mm_setr_epi32(0, 3, 6, 9)),
            _mm_set1_epi32(7),
        ));
        let high16 = _mm_packus_epi32(high, _mm_setzero_si128());
        let index = _mm_cvtsi128_si64(_mm_or_si128(low16, high16)) as u64;
        let grid = load4(t.iq1_grid_plus1.as_ptr(), index);
        let scale = (qh >> 12) & 7;
        let scales =
            _mm256_load_si256(t.iq1_scales.as_ptr().add((scale | (scale << 3)) as usize).cast());
        let delta_bits = (scale | if qh & 0x8000 != 0 { 8 } else { 0 }) as usize;
        let delta_scales = _mm256_load_si256(t.iq1_s_delta_scales.as_ptr().add(delta_bits).cast());
        (grid, scales, delta_scales)
    }
}

/// The f16 at `at` as `f32`.
///
/// # Safety
///
/// `at` must address two readable bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_at(at: *const u8) -> f32 {
    // SAFETY: the caller's guarantee.
    let bits = unsafe { at.cast::<u16>().read_unaligned() };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

/// The scale of an IQ2 block times the eighth that the integer scales
/// `2 s + 1` leave out (`d * (0.5 + s) * 0.25`).
///
/// # Safety
///
/// `blk` must address a block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_block_scale(blk: *const u8) -> f32 {
    // SAFETY: the block starts with its f16 scale.
    unsafe { f16_at(blk) * 0.125 }
}

/// The scale of an IQ1_M block, an f16 spread over the top nibbles of its
/// four scale words, times the 1/8 by which the kernel's integers are
/// larger (it computes `8 g + delta sign` for `g + delta / 8`).
///
/// # Safety
///
/// `blk` must address a whole block (56 bytes).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_block_scale(blk: *const u8) -> f32 {
    // SAFETY: the scale words are bytes 48..56 of the block.
    let sc: [u16; 4] = unsafe { blk.add(48).cast::<[u16; 4]>().read_unaligned() };
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)))) * 0.125
}

/// The scale of an IQ1_S block, its f16 times the 1/8 by which the kernel's
/// integers are larger (it computes `8 g + delta sign` for `g + delta / 8`).
///
/// # Safety
///
/// `blk` must address a whole block (50 bytes).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_s_block_scale(blk: *const u8) -> f32 {
    // SAFETY: the block starts with its f16 scale.
    unsafe { f16_at(blk) * 0.125 }
}

/// IQ3_XXS, values `32 ib ..` of the block at `blk`:
/// `{ f16 d; u8 index[64]; 8 x u32: four 7-bit sign indices, 4-bit scale }`.
/// An index stands for 4 magnitudes; the signs are those of IQ2_XXS.
///
/// # Safety
///
/// `blk` must address a whole block (98 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq3_xxs(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: the reads are inside the block; an 8-bit index is inside the
    // grid of 256 entries and a 7-bit one inside the 128 sign entries.
    unsafe {
        let index = _mm256_cvtepu8_epi32(_mm_loadl_epi64(blk.add(2 + 8 * ib).cast()));
        let grid = _mm256_i32gather_epi32::<4>(t.iq3xxs_grid.as_ptr().cast(), index);
        let aux = blk.add(66 + 4 * ib).cast::<u32>().read_unaligned();
        let sign_index = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(aux as i32), _mm_setr_epi32(0, 7, 14, 21)),
            _mm_set1_epi32(127),
        );
        let negative = _mm256_i32gather_epi64::<8>(t.iq2xxs_signs.as_ptr().cast(), sign_index);
        let scales = _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16);
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// [`decode_iq3_xxs`] with loads instead of gathers.
///
/// # Safety
///
/// As [`decode_iq3_xxs`].
#[inline]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn decode_iq3_xxs_loads(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: as in the gather form; a byte indexes the 256 entries.
    unsafe {
        let index = blk.add(2 + 8 * ib).cast::<u64>().read_unaligned();
        let grid = t.iq3xxs_grid.as_ptr();
        let entry = |k: u32| *grid.add((index >> (8 * k) & 0xff) as usize) as i32;
        let grid = _mm256_setr_epi32(
            entry(0),
            entry(1),
            entry(2),
            entry(3),
            entry(4),
            entry(5),
            entry(6),
            entry(7),
        );
        let aux = blk.add(66 + 4 * ib).cast::<u32>().read_unaligned();
        let negative =
            load4(t.iq2xxs_signs.as_ptr(), _pdep_u64(u64::from(aux), 0x007f_007f_007f_007f));
        let scales = _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16);
        (grid, _mm256_or_si256(negative, _mm256_set1_epi8(1)), scales)
    }
}

/// The 32 nibbles of 16 bytes in the order of the values of a block of
/// IQ4_NL, Q4_0 or Q5_0: the low nibbles are values 0..16, the high ones
/// values 16..32.
///
/// # Safety
///
/// `qs` must address 16 readable bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn nibbles(qs: *const u8) -> __m256i {
    // SAFETY: the caller's guarantee.
    let q = unsafe { _mm_loadu_si128(qs.cast()) };
    let both = _mm256_set_m128i(_mm_srli_epi16::<4>(q), q);
    _mm256_and_si256(both, _mm256_set1_epi8(0x0f))
}

/// IQ4_XS, values `32 ib ..` of the block at `blk`:
/// `{ f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }`. The values are the
/// levels of IQ4_NL as `i8`, which give their own signs (no level is zero),
/// and the scale `s - 32` of the 6 bits of the group.
///
/// # Safety
///
/// `blk` must address a whole block (136 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq4_xs(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: the reads are inside the block; a nibble indexes the 16 levels.
    unsafe {
        let levels = _mm256_load_si256(t.iq4nl_levels.0.as_ptr().cast());
        let values = _mm256_shuffle_epi8(levels, nibbles(blk.add(8 + 16 * ib)));
        let low = (*blk.add(4 + ib / 2) >> (4 * (ib % 2))) & 0xf;
        let high = (blk.add(2).cast::<u16>().read_unaligned() >> (2 * ib)) & 3;
        let scale = i16::from(low) | (high as i16) << 4;
        (_mm256_abs_epi8(values), values, _mm256_set1_epi16(scale - 32))
    }
}

/// The scale of an IQ3_XXS block times the quarter that the integer scales
/// `2 s + 1` leave out (`d * (0.5 + s) * 0.5`).
///
/// # Safety
///
/// `blk` must address a block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq3_block_scale(blk: *const u8) -> f32 {
    // SAFETY: the block starts with its f16 scale.
    unsafe { f16_at(blk) * 0.25 }
}

/// The scale of an IQ4_XS block: its f16, whole.
///
/// # Safety
///
/// `blk` must address a block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq4_block_scale(blk: *const u8) -> f32 {
    // SAFETY: the block starts with its f16 scale.
    unsafe { f16_at(blk) }
}

/// Defines the gate and up product of one hidden row for a type whose 32
/// values decode to magnitudes, signs and integer scales ([`Decoded`]):
/// `out[r] = [gate_row . x_r, up_row . x_r]` for `R` rows of the step.
/// `$scale` is the float scale of a block, by which the integer sums of its
/// groups are multiplied.
macro_rules! grid_gate_up_row {
    ($name:ident, $block_bytes:expr, $decode:ident, $scale:ident) => {
        /// # Safety
        ///
        /// `gate` and `up` must address `blocks` whole blocks of the type,
        /// and every row `256 * blocks` codes and `8 * blocks` scale pairs.
        #[target_feature(enable = "avx2,fma,f16c,bmi2")]
        unsafe fn $name<const R: usize>(
            t: &Tables,
            gate: *const u8,
            up: *const u8,
            blocks: usize,
            rows: &[RowIn; R],
            out: &mut [[f32; 2]; R],
        ) {
            let mut acc_g = [_mm256_setzero_ps(); R];
            let mut acc_u = [_mm256_setzero_ps(); R];
            for b in 0..blocks {
                // SAFETY: block b of both rows, and the 256 codes and 8
                // scales of every activation row that belong to it, are
                // inside what the caller vouches for.
                unsafe {
                    let (gb, ub) = (gate.add($block_bytes * b), up.add($block_bytes * b));
                    let mut blk_g = [_mm256_setzero_ps(); R];
                    let mut blk_u = [_mm256_setzero_ps(); R];
                    for ib in 0..8 {
                        let wg = $decode(t, gb, ib);
                        let wu = $decode(t, ub, ib);
                        let chunk = 8 * b + ib;
                        for r in 0..R {
                            let q = _mm256_loadu_si256(rows[r].q.add(32 * chunk).cast());
                            let da = _mm256_set1_ps(
                                rows[r].ds.add(8 * chunk).cast::<f32>().read_unaligned(),
                            );
                            blk_g[r] = dot32(wg, q, da, blk_g[r]);
                            blk_u[r] = dot32(wu, q, da, blk_u[r]);
                        }
                    }
                    let dg = _mm256_set1_ps($scale(gb));
                    let du = _mm256_set1_ps($scale(ub));
                    for r in 0..R {
                        acc_g[r] = _mm256_fmadd_ps(blk_g[r], dg, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(blk_u[r], du, acc_u[r]);
                    }
                }
            }
            for r in 0..R {
                out[r] = [hsum(acc_g[r]), hsum(acc_u[r])];
            }
        }
    };
}

grid_gate_up_row!(gate_up_row_iq2_s, 82, decode_iq2_s, iq2_block_scale);
grid_gate_up_row!(gate_up_row_iq2_s_loads, 82, decode_iq2_s_loads, iq2_block_scale);
grid_gate_up_row!(gate_up_row_iq2_xxs, 66, decode_iq2_xxs, iq2_block_scale);
grid_gate_up_row!(gate_up_row_iq2_xxs_loads, 66, decode_iq2_xxs_loads, iq2_block_scale);
grid_gate_up_row!(gate_up_row_iq3_xxs, 98, decode_iq3_xxs, iq3_block_scale);
grid_gate_up_row!(gate_up_row_iq3_xxs_loads, 98, decode_iq3_xxs_loads, iq3_block_scale);
grid_gate_up_row!(gate_up_row_iq4_xs, 136, decode_iq4_xs, iq4_block_scale);

/// IQ1_M, values `32 ib ..` of the block at `blk`
/// (`{ u8 index[32]; u8 high[16]; u16 scales[4] }`): the grid values (-1, 0,
/// 1 as bytes), the scales `8 (2 s + 1)` of the two halves, and the same
/// scales with the delta's sign in lanes 0, 4, 8 and 12, zero elsewhere.
///
/// # Safety
///
/// `blk` must address a whole block (56 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq1_m(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: the reads are inside the block; an 11-bit index is inside the
    // grid of 2048 entries, 6 scale bits and 4 sign bits inside their tables.
    unsafe {
        let low =
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(blk.add(4 * ib).cast::<i32>().read_unaligned()));
        let qh = u32::from(blk.add(32 + 2 * ib).cast::<u16>().read_unaligned());
        // Three high bits per group, at bits 0, 4, 8 and 12.
        let high = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(qh as i32), _mm_setr_epi32(0, 4, 8, 12)),
            _mm_set1_epi32(7),
        );
        let index = _mm_or_si128(low, _mm_slli_epi32::<8>(high));
        let grid = _mm256_i32gather_epi64::<8>(t.iq1_grid.as_ptr().cast(), index);
        let word = u32::from(blk.add(48 + 2 * (ib / 2)).cast::<u16>().read_unaligned());
        let scale_bits = (word >> (6 * (ib % 2))) & 63;
        let scales = _mm256_load_si256(t.iq1_scales.as_ptr().add(scale_bits as usize).cast());
        // The delta's sign of each group: bits 3, 7, 11 and 15.
        let delta_bits = (qh >> 3 & 1) | (qh >> 6 & 2) | (qh >> 9 & 4) | (qh >> 12 & 8);
        let deltas = _mm256_load_si256(t.iq1_deltas.as_ptr().add(delta_bits as usize).cast());
        // 8 (2 s + 1) / 8 with the sign: the delta is an eighth.
        let delta_scales = _mm256_sign_epi16(_mm256_srai_epi16::<3>(scales), deltas);
        (grid, scales, delta_scales)
    }
}

/// IQ1_S, values `32 ib ..` of the block at `blk`
/// (`{ f16 d; u8 qs[32]; u16 qh[8] }`): the grid values raised by one (0, 1,
/// 2 as unsigned bytes), the scales `8 (2 s + 1)` of the whole sub-block, and
/// `(delta - 8) (2 s + 1)` in every lane: the delta of +-1/8 and the bias the
/// raised grid adds. A weight is `d (2 s + 1) (g + delta / 8)`, so for
/// activation codes `q` the integer product is
/// `8 (2 s + 1) sum(g' q) + (delta sign - 8) (2 s + 1) sum(q)`.
///
/// # Safety
///
/// `blk` must address a whole block (50 bytes) and `ib` be below 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_iq1_s(t: &Tables, blk: *const u8, ib: usize) -> Decoded {
    // SAFETY: the reads are inside the block; an 11-bit index is inside the
    // grid of 2048 entries, 3 scale bits and one sign bit inside their tables.
    unsafe {
        let low = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
            blk.add(2 + 4 * ib).cast::<i32>().read_unaligned(),
        ));
        let qh = u32::from(blk.add(34 + 2 * ib).cast::<u16>().read_unaligned());
        // Three high bits per group, at bits 0, 3, 6 and 9.
        let high = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(qh as i32), _mm_setr_epi32(0, 3, 6, 9)),
            _mm_set1_epi32(7),
        );
        let index = _mm_or_si128(low, _mm_slli_epi32::<8>(high));
        let grid = _mm256_i32gather_epi64::<8>(t.iq1_grid_plus1.as_ptr().cast(), index);
        let scale = (qh >> 12) & 7;
        let scales =
            _mm256_load_si256(t.iq1_scales.as_ptr().add((scale | (scale << 3)) as usize).cast());
        let delta_bits = (scale | if qh & 0x8000 != 0 { 8 } else { 0 }) as usize;
        let delta_scales = _mm256_load_si256(t.iq1_s_delta_scales.as_ptr().add(delta_bits).cast());
        (grid, scales, delta_scales)
    }
}

/// Defines the gate and up product of one hidden row for IQ1_M and IQ1_S. A
/// weight is `scale * (g + delta / 8)` with `g` in -1, 0, 1, so a group of 8
/// gives `scale * (8 sum(g q) + delta sign * sum(q))` eighths: the second term
/// comes from the sums of the codes that the caller prepared.
macro_rules! iq1_gate_up_row {
    ($name:ident, $decode:ident, $block_bytes:expr, $scale:ident, $biased:literal) => {
        /// # Safety
        ///
        /// `gate` and `up` must address `blocks` whole blocks, and every row
        /// `256 * blocks` codes, `8 * blocks` scale pairs and `8 * blocks` group sums.
        #[target_feature(enable = "avx2,fma,f16c,bmi2")]
        unsafe fn $name<const R: usize>(
            t: &Tables,
            gate: *const u8,
            up: *const u8,
            blocks: usize,
            rows: &[RowIn; R],
            out: &mut [[f32; 2]; R],
        ) {
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            fn dot(w: Decoded, q: __m256i, sum8: __m256i, da: __m256, acc: __m256) -> __m256 {
                let pairs = if $biased {
                    _mm256_maddubs_epi16(w.0, q)
                } else {
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w.0), _mm256_sign_epi8(q, w.0))
                };
                let sums =
                    _mm256_add_epi32(_mm256_madd_epi16(pairs, w.1), _mm256_madd_epi16(sum8, w.2));
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), da, acc)
            }
            let mut acc_g = [_mm256_setzero_ps(); R];
            let mut acc_u = [_mm256_setzero_ps(); R];
            for b in 0..blocks {
                // SAFETY: as in the IQ2 kernel, with the group sums of the chunk.
                unsafe {
                    let (gb, ub) = (gate.add($block_bytes * b), up.add($block_bytes * b));
                    let mut blk_g = [_mm256_setzero_ps(); R];
                    let mut blk_u = [_mm256_setzero_ps(); R];
                    for ib in 0..8 {
                        let wg = $decode(t, gb, ib);
                        let wu = $decode(t, ub, ib);
                        let chunk = 8 * b + ib;
                        for r in 0..R {
                            let q = _mm256_loadu_si256(rows[r].q.add(32 * chunk).cast());
                            let sum8 = _mm256_load_si256(rows[r].sum8.add(chunk).cast());
                            let da = _mm256_set1_ps(
                                rows[r].ds.add(8 * chunk).cast::<f32>().read_unaligned(),
                            );
                            blk_g[r] = dot(wg, q, sum8, da, blk_g[r]);
                            blk_u[r] = dot(wu, q, sum8, da, blk_u[r]);
                        }
                    }
                    let dg = _mm256_set1_ps($scale(gb));
                    let du = _mm256_set1_ps($scale(ub));
                    for r in 0..R {
                        acc_g[r] = _mm256_fmadd_ps(blk_g[r], dg, acc_g[r]);
                        acc_u[r] = _mm256_fmadd_ps(blk_u[r], du, acc_u[r]);
                    }
                }
            }
            for r in 0..R {
                out[r] = [hsum(acc_g[r]), hsum(acc_u[r])];
            }
        }
    };
}

iq1_gate_up_row!(gate_up_row_iq1_m, decode_iq1_m, 56, iq1_block_scale, false);
iq1_gate_up_row!(gate_up_row_iq1_m_loads, decode_iq1_m_loads, 56, iq1_block_scale, false);
iq1_gate_up_row!(gate_up_row_iq1_s, decode_iq1_s, 50, iq1_s_block_scale, true);
iq1_gate_up_row!(gate_up_row_iq1_s_loads, decode_iq1_s_loads, 50, iq1_s_block_scale, true);

/// The 6-bit scale and minimum of group `j` (0..8) of a Q4_K or Q5_K block
/// from its 12 packed bytes (ggml's `get_scale_min_k4`).
#[inline]
fn scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Defines the gate and up product of one hidden row for Q4_K or Q5_K
/// (`$high` says whether the codes have the fifth bit of Q5_K):
/// `out[r] = [gate_row . x_r, up_row . x_r]` for `R` rows of the step.
///
/// A block is `{ f16 d; f16 dmin; u8 scales[12]; (Q5_K: u8 qh[32];) u8
/// qs[128] }`: eight groups of 32 codes, group `2 k` in the low nibbles of
/// bytes `32 k ..` and group `2 k + 1` in their high nibbles (Q5_K: plus 16
/// where bit `2 k` or `2 k + 1` of `qh` is set), each with a 6-bit scale `s`
/// and minimum `m`: a weight is `d s q - dmin m`. Per group of a row the
/// codes times the activation codes are an exact integer sum, times `s`;
/// the minimum takes `dmin m` times the sum of the activations, which the
/// activations carry for every 32 values (their `s = d sum(q)`).
macro_rules! k_gate_up_row {
    ($name:ident, $block_bytes:expr, $high:expr) => {
        /// # Safety
        ///
        /// `gate` and `up` must address `blocks` whole blocks of the type,
        /// and every row `256 * blocks` codes and `8 * blocks` scale pairs.
        #[target_feature(enable = "avx2,fma,f16c,bmi2")]
        unsafe fn $name<const R: usize>(
            gate: *const u8,
            up: *const u8,
            blocks: usize,
            rows: &[RowIn; R],
            out: &mut [[f32; 2]; R],
        ) {
            let qs_at = if $high { 48 } else { 16 };
            let low = _mm256_set1_epi8(0x0f);
            let one = _mm256_set1_epi8(1);
            for (m, matrix) in [gate, up].into_iter().enumerate() {
                let mut acc = [_mm256_setzero_ps(); R];
                let mut minimum = [0.0f32; R];
                for b in 0..blocks {
                    // SAFETY: block b of the matrix, and the 256 codes and 8
                    // scale pairs of every activation row that belong to it,
                    // are inside what the caller vouches for.
                    unsafe {
                        let blk = matrix.add($block_bytes * b);
                        let d = f16_at(blk);
                        let dmin = f16_at(blk.add(2));
                        let packed = blk.add(4).cast::<[u8; 12]>().read_unaligned();
                        let high = if $high {
                            _mm256_loadu_si256(blk.add(16).cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                        let mut blk_acc = [_mm256_setzero_ps(); R];
                        let mut blk_min = [0.0f32; R];
                        for k in 0..4 {
                            let bytes = _mm256_loadu_si256(blk.add(qs_at + 32 * k).cast());
                            let mut codes = [
                                _mm256_and_si256(bytes, low),
                                _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), low),
                            ];
                            if $high {
                                for (h, codes) in codes.iter_mut().enumerate() {
                                    let shift = _mm_cvtsi32_si128((2 * k + h) as i32);
                                    let bit = _mm256_and_si256(_mm256_srl_epi16(high, shift), one);
                                    *codes = _mm256_or_si256(*codes, _mm256_slli_epi16::<4>(bit));
                                }
                            }
                            for (h, codes) in codes.into_iter().enumerate() {
                                let (sc, mn) = scale_min_k4(2 * k + h, &packed);
                                let scale = _mm256_set1_epi16(i16::from(sc));
                                let chunk = 8 * b + 2 * k + h;
                                for r in 0..R {
                                    let q = _mm256_loadu_si256(rows[r].q.add(32 * chunk).cast());
                                    let ds = rows[r].ds.add(8 * chunk).cast::<[f32; 2]>();
                                    let [da, sa] = ds.read_unaligned();
                                    let sums =
                                        _mm256_madd_epi16(_mm256_maddubs_epi16(codes, q), scale);
                                    blk_acc[r] = _mm256_fmadd_ps(
                                        _mm256_cvtepi32_ps(sums),
                                        _mm256_set1_ps(da),
                                        blk_acc[r],
                                    );
                                    blk_min[r] = f32::from(mn).mul_add(sa, blk_min[r]);
                                }
                            }
                        }
                        let dv = _mm256_set1_ps(d);
                        for r in 0..R {
                            acc[r] = _mm256_fmadd_ps(blk_acc[r], dv, acc[r]);
                            minimum[r] = dmin.mul_add(blk_min[r], minimum[r]);
                        }
                    }
                }
                for r in 0..R {
                    out[r][m] = hsum(acc[r]) - minimum[r];
                }
            }
        }
    };
}

k_gate_up_row!(gate_up_row_q4_k, 144, false);
k_gate_up_row!(gate_up_row_q5_k, 176, true);

/// The sums of every 8 activation codes of a row in the layout the IQ1_M
/// kernel multiplies: per 32 codes one vector with the four sums in lanes 0,
/// 4, 8 and 12.
pub(super) fn sum_groups(q: &[i8], out: &mut [Lanes16]) {
    for (chunk, lanes) in q.as_chunks::<32>().0.iter().zip(out) {
        lanes.0 = [0; 16];
        for (group, codes) in chunk.as_chunks::<8>().0.iter().enumerate() {
            lanes.0[4 * group] = codes.iter().map(|c| i16::from(*c)).sum();
        }
    }
}

/// Whether an expert's matrix can be stored in `ty`: the 28 types a model file
/// holds weights in, which are the ones the device kernels compute.
fn holds_weights(ty: GgmlType) -> bool {
    ares_cuda::ExpertShape::types().any(|t| t == ty)
}

/// The type of gate and up: one of those with a kernel written for it, or
/// any other weight type, decoded row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GateKind {
    Iq2S,
    Iq2Xxs,
    Iq1M,
    Iq1S,
    Iq3Xxs,
    Iq4Xs,
    Q4K,
    Q5K,
    /// Q2_0, the type of the MTP block's experts: the down kernel of Q2_0
    /// on the activations in plane order ([`Planes`]).
    Q2_0,
    Other(GgmlType),
}

impl GateKind {
    /// The kinds with a kernel of their own, in the order of [`GateKind::index`].
    pub(super) const WRITTEN: [GateKind; 9] = [
        Self::Iq2S,
        Self::Iq2Xxs,
        Self::Iq1M,
        Self::Iq3Xxs,
        Self::Iq4Xs,
        Self::Q4K,
        Self::Q5K,
        Self::Q2_0,
        Self::Iq1S,
    ];

    /// The kind of gate and up matrices of `ty`; `None` for a type that holds
    /// no weights.
    pub(super) fn of(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::IQ2_S => Some(Self::Iq2S),
            GgmlType::IQ2_XXS => Some(Self::Iq2Xxs),
            GgmlType::IQ1_M => Some(Self::Iq1M),
            GgmlType::IQ1_S => Some(Self::Iq1S),
            GgmlType::IQ3_XXS => Some(Self::Iq3Xxs),
            GgmlType::IQ4_XS => Some(Self::Iq4Xs),
            GgmlType::Q4_K => Some(Self::Q4K),
            GgmlType::Q5_K => Some(Self::Q5K),
            GgmlType::Q2_0 => Some(Self::Q2_0),
            ty => holds_weights(ty).then_some(Self::Other(ty)),
        }
    }

    /// The class of the kind among those a thread measures itself in
    /// (`ThreadSpeed`): its place in [`GateKind::WRITTEN`]. The decoded path
    /// has none of its own and takes the first: what a team compares is how
    /// its threads differ, which are their cores and not the type.
    pub(super) fn index(self) -> usize {
        match self {
            Self::Iq2S | Self::Other(_) => 0,
            Self::Iq2Xxs => 1,
            Self::Iq1M => 2,
            Self::Iq3Xxs => 3,
            Self::Iq4Xs => 4,
            Self::Q4K => 5,
            Self::Q5K => 6,
            Self::Q2_0 => 7,
            Self::Iq1S => 8,
        }
    }

    /// Whether the kernel fetches codebook entries, by a gather or by loads.
    pub(super) fn has_codebook(self) -> bool {
        matches!(self, Self::Iq2S | Self::Iq2Xxs | Self::Iq1M | Self::Iq1S | Self::Iq3Xxs)
    }

    pub(super) fn ty(self) -> GgmlType {
        match self {
            Self::Iq2S => GgmlType::IQ2_S,
            Self::Iq2Xxs => GgmlType::IQ2_XXS,
            Self::Iq1M => GgmlType::IQ1_M,
            Self::Iq1S => GgmlType::IQ1_S,
            Self::Iq3Xxs => GgmlType::IQ3_XXS,
            Self::Iq4Xs => GgmlType::IQ4_XS,
            Self::Q4K => GgmlType::Q4_K,
            Self::Q5K => GgmlType::Q5_K,
            Self::Q2_0 => GgmlType::Q2_0,
            Self::Other(ty) => ty,
        }
    }

    /// Bytes of a block of the type.
    pub(super) fn block_bytes(self) -> usize {
        self.ty().block_bytes() as usize
    }
}

/// The type of down: Q2_0, whose kernel multiplies the hidden values in the
/// order of its bit planes; one of the types of 32 values a block with a
/// kernel written for it ([`Block32`]); or any other weight type, decoded
/// row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DownKind {
    Q2_0,
    Block32(Block32),
    /// IQ1_S blocks of 256 values (50 bytes).
    Iq1S,
    /// IQ2_XXS blocks of 256 values (66 bytes).
    Iq2Xxs,
    Other(GgmlType),
}

/// The types of 32 values a block that the down kernel of
/// [`down_row_block32`] multiplies: each block decodes to 32 bytes in the
/// order of its values, unsigned codes with an offset or a minimum, or
/// signed levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Block32 {
    /// `{ f16 d; u8 qs[16] }`: `d * (q - 8)`.
    Q4_0,
    /// `{ f16 d; f16 m; u8 qs[16] }`: `d * q + m`.
    Q4_1,
    /// `{ f16 d; u32 qh; u8 qs[16] }`: `d * (q - 16)`, five bits.
    Q5_0,
    /// `{ f16 d; f16 m; u32 qh; u8 qs[16] }`: `d * q + m`, five bits.
    Q5_1,
    /// `{ f16 d; i8 qs[32] }`: `d * q`.
    Q8_0,
    /// `{ f16 d; u8 qs[16] }`: `d * level[q]`.
    Iq4Nl,
}

impl Block32 {
    /// The kinds, by a number that a kernel can take as a constant.
    const ALL: [Block32; 6] =
        [Self::Q4_0, Self::Q4_1, Self::Q5_0, Self::Q5_1, Self::Q8_0, Self::Iq4Nl];

    fn of(ty: GgmlType) -> Option<Self> {
        Some(match ty {
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q4_1 => Self::Q4_1,
            GgmlType::Q5_0 => Self::Q5_0,
            GgmlType::Q5_1 => Self::Q5_1,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::IQ4_NL => Self::Iq4Nl,
            _ => return None,
        })
    }

    pub(super) fn ty(self) -> GgmlType {
        match self {
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q4_1 => GgmlType::Q4_1,
            Self::Q5_0 => GgmlType::Q5_0,
            Self::Q5_1 => GgmlType::Q5_1,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Iq4Nl => GgmlType::IQ4_NL,
        }
    }

    /// The number of the kind: its place in [`Block32::ALL`].
    const fn number(self) -> u8 {
        self as u8
    }
}

impl DownKind {
    /// The kind of a down matrix of `ty`; `None` for a type that holds no
    /// weights.
    pub(super) fn of(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::Q2_0 => Some(Self::Q2_0),
            GgmlType::IQ1_S => Some(Self::Iq1S),
            GgmlType::IQ2_XXS => Some(Self::Iq2Xxs),
            ty => match Block32::of(ty) {
                Some(kind) => Some(Self::Block32(kind)),
                None => holds_weights(ty).then_some(Self::Other(ty)),
            },
        }
    }

    /// The gate type whose per-core gather/loads choice this down kind uses;
    /// `None` where the down kernel fetches no codebook.
    pub(super) fn codebook_index(self) -> Option<usize> {
        match self {
            Self::Iq1S => Some(GateKind::Iq1S.index()),
            Self::Iq2Xxs => Some(GateKind::Iq2Xxs.index()),
            _ => None,
        }
    }

    /// The type of the matrix, for the tests that decode it with the
    /// reference.
    #[cfg(test)]
    pub(super) fn ty(self) -> GgmlType {
        match self {
            Self::Q2_0 => GgmlType::Q2_0,
            Self::Block32(kind) => kind.ty(),
            Self::Iq1S => GgmlType::IQ1_S,
            Self::Iq2Xxs => GgmlType::IQ2_XXS,
            Self::Other(ty) => ty,
        }
    }

    /// The order in which the gate and up kernels store the hidden values
    /// for this kind of down.
    pub(super) fn order(self) -> Order {
        match self {
            Self::Q2_0 => Order::Planes,
            Self::Block32(_) | Self::Iq1S | Self::Iq2Xxs | Self::Other(_) => Order::Values,
        }
    }
}

/// Where the code of hidden value `n` of a pair is stored ([`Hidden::q`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    /// In the order of Q2_0's bit planes: value `128 p + 64 h + 4 i + k` at
    /// `128 p + 32 k + 16 h + i`.
    Planes,
    /// At `n`.
    Values,
}

/// `sum(a[i] * b[i])` over `n` values in `f32`, eight lanes of four sums.
///
/// # Safety
///
/// `a` and `b` must address `n` values each.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: values `i + 8 k ..` of both are below `n`.
            *acc = unsafe {
                _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.add(i + 8 * k)),
                    _mm256_loadu_ps(b.add(i + 8 * k)),
                    *acc,
                )
            };
        }
        i += 32;
    }
    let mut sum = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
    while i < n {
        // SAFETY: `i` is below `n`.
        sum = unsafe { (*a.add(i)).mul_add(*b.add(i), sum) };
        i += 1;
    }
    sum
}

/// `sum(a[i] * b[i])` in `f32` with AVX2 where `vector` says the CPU has it,
/// and in portable code (eight running sums) where it does not.
///
/// # Safety
///
/// `a` and `b` must address `n` values each, and the CPU must have AVX2 and
/// FMA if `vector`.
#[inline]
unsafe fn dot(vector: bool, a: *const f32, b: *const f32, n: usize) -> f32 {
    if vector {
        // SAFETY: the caller's guarantees.
        return unsafe { dot_f32(a, b, n) };
    }
    // SAFETY: the caller's guarantee for the lengths.
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, n), std::slice::from_raw_parts(b, n)) };
    let mut sums = [0.0f32; 8];
    let (whole, rest) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in whole.0.iter().zip(rest.0) {
        for k in 0..8 {
            sums[k] = a[k].mul_add(b[k], sums[k]);
        }
    }
    let mut sum: f32 = sums.iter().sum();
    for (a, b) in whole.1.iter().zip(rest.1) {
        sum = a.mul_add(*b, sum);
    }
    sum
}

/// Row `row` of a matrix of `ty` with rows of `out.len()` values, decoded.
///
/// # Safety
///
/// `matrix` must address at least `row + 1` rows of whole blocks of `ty`.
unsafe fn decode_row(ty: GgmlType, matrix: *const u8, row: usize, out: &mut [f32]) {
    let bytes = out.len() / ty.block_values() as usize * ty.block_bytes() as usize;
    // SAFETY: the row's bytes are inside the matrix the caller vouches for.
    let stored = unsafe { std::slice::from_raw_parts(matrix.add(row * bytes), bytes) };
    // The job was made for a weight type and rows of whole blocks, which is
    // all the decoder can refuse.
    ares_quant::dequantize(ty, stored, out).expect("a row of whole blocks of a weight type");
}

/// [`gate_up_tile`] for a type without a kernel of its own, or on a CPU
/// without x86-64-v3: the rows of gate and up decoded, times the rounded
/// activations.
///
/// # Safety
///
/// As [`gate_up_tile`], but the CPU needs AVX2 and FMA only if `vector`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gate_up_tile_decoded(
    vector: bool,
    ty: GgmlType,
    gate: *const u8,
    up: *const u8,
    n_in: usize,
    tile: usize,
    rows: &[RowIn],
    hidden: &[Hidden],
    order: Order,
    clamp: f32,
) {
    // The activations the device kernels multiply: code times the scale of its 32.
    let mut x = vec![0.0f32; rows.len() * n_in];
    for (row, x) in rows.iter().zip(x.chunks_exact_mut(n_in)) {
        for (i, x) in x.iter_mut().enumerate() {
            // SAFETY: code `i` and the scale pair of its group are the row's
            // (the caller's guarantee).
            *x = unsafe {
                f32::from(*row.q.add(i)) * row.ds.add(8 * (i / 32)).cast::<f32>().read_unaligned()
            };
        }
    }
    let mut weights = vec![0.0f32; 2 * n_in];
    let (wg, wu) = weights.split_at_mut(n_in);
    let mut h = [[0.0f32; 32]; 8];
    for (v, j) in (32 * tile..32 * tile + 32).enumerate() {
        // SAFETY: row j of both matrices is inside them; the vectors are
        // `n_in` values long.
        unsafe {
            decode_row(ty, gate, j, wg);
            decode_row(ty, up, j, wu);
            for (r, x) in x.chunks_exact(n_in).enumerate() {
                let g = dot(vector, wg.as_ptr(), x.as_ptr(), n_in);
                let u = dot(vector, wu.as_ptr(), x.as_ptr(), n_in);
                h[r][v] = swiglu(g, u, clamp);
            }
        }
    }
    for (values, hidden) in h.iter().zip(hidden) {
        // SAFETY: the caller's guarantee for `hidden`.
        unsafe { store_hidden(values, tile, hidden, order) };
    }
}

/// The hidden values of a pair in the order of the matrix, as the down
/// kernels of the device multiply them: code times the scale of its 32.
///
/// # Safety
///
/// `hidden` must be complete for `out.len()` values, stored in the order
/// [`Order::Values`] ([`store_hidden`]).
unsafe fn hidden_values(hidden: &Hidden, out: &mut [f32]) {
    for (n, out) in out.iter_mut().enumerate() {
        // SAFETY: the place `store_hidden` put value `n` and its scale.
        *out = unsafe { f32::from(*hidden.q.add(n)) * *hidden.scale.add(n / 16) };
    }
}

/// [`down_rows`] for a type without a kernel of its own, or on a CPU
/// without x86-64-v3: each row of down decoded once for the pairs of its
/// expert.
///
/// # Safety
///
/// As [`down_rows`], with matrices of `ty`, but the CPU needs AVX2 and FMA
/// only if `vector`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn down_rows_decoded(
    vector: bool,
    ty: GgmlType,
    experts: &[DownExpert<'_>],
    n_ff: usize,
    n_rows: usize,
    first: usize,
    count: usize,
    out: *mut f32,
    stride: usize,
) {
    let pairs: usize = experts.iter().map(|e| e.hidden.len()).sum();
    let mut h = vec![0.0f32; pairs * n_ff];
    for (hidden, h) in experts.iter().flat_map(|e| e.hidden).zip(h.chunks_exact_mut(n_ff)) {
        // SAFETY: the hiddens are complete for `n_ff` values.
        unsafe { hidden_values(hidden, h) };
    }
    let mut w = vec![0.0f32; n_ff];
    for j in first..first + count {
        let mut total = [0.0f32; 8];
        debug_assert!(n_rows <= total.len());
        let mut pair = 0;
        for expert in experts {
            // SAFETY: row j of the expert's matrix is inside it.
            unsafe { decode_row(ty, expert.down, j, &mut w) };
            for (b, weight) in expert.row.iter().zip(expert.weight) {
                // SAFETY: both vectors are `n_ff` values long.
                let dot = unsafe { dot(vector, w.as_ptr(), h[pair * n_ff..].as_ptr(), n_ff) };
                total[usize::from(*b)] = weight.mul_add(dot, total[usize::from(*b)]);
                pair += 1;
            }
        }
        for (b, total) in total.iter().enumerate().take(n_rows) {
            // SAFETY: value j of row b is inside `out`, and this range of j
            // is this call's alone.
            unsafe { *out.add(b * stride + j - first) = *total };
        }
    }
}

/// `x / (1 + e^-x)` in `f64`, cast to `f32`, as the device's
/// `ares_ds4_swiglu_exact` and the model reference compute it.
#[inline]
fn silu(x: f32) -> f32 {
    let x = f64::from(x);
    (x / (1.0 + (-x).exp())) as f32
}

/// `silu(gate) * up` with the DeepSeek-V4.1 SwiGLU clamp: when `clamp > 0`
/// the gate is capped above and the up value is clamped to both sides.
#[inline]
fn swiglu(g: f32, u: f32, clamp: f32) -> f32 {
    let (mut gate, mut up) = (g, u);
    if clamp > 0.0 {
        if gate > clamp {
            gate = clamp;
        }
        if up > clamp {
            up = clamp;
        } else if up < -clamp {
            up = -clamp;
        }
    }
    silu(gate) * up
}

/// Hidden values `32 tile ..` of one expert for the rows that use it:
/// `silu(gate x) * (up x)`, quantized per row to int8 with one scale and
/// stored for the down product ([`store_hidden`]).
///
/// # Safety
///
/// The CPU must have AVX2, FMA, F16C and BMI2. `gate` and `up` must address
/// matrices of `n_ff` rows of `n_in` values of `kind` with `32 tile + 32 <=
/// n_ff`; `rows` (1 to 8) and `hidden` are as long as each other, each row as
/// [`RowIn`] says for `n_in` values, each hidden as [`Hidden`] says for
/// `n_ff` values and written by nobody else in this tile's range. The codes
/// are stored in `order`.
// `v` is a column of every row's buffer, not an index into one slice.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
pub(super) unsafe fn gate_up_tile(
    t: &Tables,
    kind: GateKind,
    gather: bool,
    vnni: bool,
    gate: *const u8,
    up: *const u8,
    n_in: usize,
    tile: usize,
    rows: &[RowIn],
    hidden: &[Hidden],
    order: Order,
    clamp: f32,
) {
    if let GateKind::Other(ty) = kind {
        // SAFETY: the caller's guarantees are the function's.
        return unsafe {
            gate_up_tile_decoded(true, ty, gate, up, n_in, tile, rows, hidden, order, clamp)
        };
    }
    if kind == GateKind::Q2_0 {
        // SAFETY: the caller's guarantees are the function's.
        return unsafe {
            gate_up_tile_q2_0(vnni, gate, up, n_in, tile, rows, hidden, order, clamp)
        };
    }
    let blocks = n_in / 256;
    let row_bytes = blocks * kind.block_bytes();
    let mut h = [[0.0f32; 32]; 8];
    for (v, j) in (32 * tile..32 * tile + 32).enumerate() {
        // SAFETY: row j of both matrices is inside them (the caller's
        // guarantee), as are the rows' activations.
        let (g, u) = unsafe { (gate.add(j * row_bytes), up.add(j * row_bytes)) };
        let mut at = 0;
        while at < rows.len() {
            let n = (rows.len() - at).min(4);
            // Runs the kernel of `kind` for `N` rows starting at `at`.
            macro_rules! batch {
                ($n:literal) => {{
                    let mut batch = [rows[at]; $n];
                    batch.copy_from_slice(&rows[at..at + $n]);
                    let mut out = [[0.0f32; 2]; $n];
                    // SAFETY: the caller's guarantees are the kernels'.
                    unsafe {
                        match (kind, gather) {
                            (GateKind::Iq2S, true) => {
                                gate_up_row_iq2_s::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq2S, false) => {
                                gate_up_row_iq2_s_loads::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq2Xxs, true) => {
                                gate_up_row_iq2_xxs::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq2Xxs, false) => {
                                gate_up_row_iq2_xxs_loads::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq1M, true) => {
                                gate_up_row_iq1_m::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq1M, false) => {
                                gate_up_row_iq1_m_loads::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq1S, true) => {
                                gate_up_row_iq1_s::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq1S, false) => {
                                gate_up_row_iq1_s_loads::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq3Xxs, true) => {
                                gate_up_row_iq3_xxs::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq3Xxs, false) => {
                                gate_up_row_iq3_xxs_loads::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Iq4Xs, _) => {
                                gate_up_row_iq4_xs::<$n>(t, g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Q4K, _) => {
                                gate_up_row_q4_k::<$n>(g, u, blocks, &batch, &mut out)
                            }
                            (GateKind::Q5K, _) => {
                                gate_up_row_q5_k::<$n>(g, u, blocks, &batch, &mut out)
                            }
                            // Taken above.
                            (GateKind::Q2_0, _) => {}
                            // Taken above.
                            (GateKind::Other(_), _) => {}
                        }
                    }
                    for (r, [gate, up]) in out.into_iter().enumerate() {
                        h[at + r][v] = swiglu(gate, up, clamp);
                    }
                }};
            }
            match n {
                1 => batch!(1),
                2 => batch!(2),
                3 => batch!(3),
                _ => batch!(4),
            }
            at += n;
        }
    }
    for (values, hidden) in h.iter().zip(hidden) {
        // SAFETY: the caller's guarantee for `hidden`.
        unsafe { store_hidden(values, tile, hidden, order) };
    }
}

/// [`gate_up_tile`] for Q2_0: each row of gate and up through the down
/// kernel of Q2_0, with the rows' activations in plane order as its hidden
/// values ([`RowIn::planes`]).
///
/// # Safety
///
/// As [`gate_up_tile`], with every row's planes complete for `n_in` values.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gate_up_tile_q2_0(
    vnni: bool,
    gate: *const u8,
    up: *const u8,
    n_in: usize,
    tile: usize,
    rows: &[RowIn],
    hidden: &[Hidden],
    order: Order,
    clamp: f32,
) {
    let blocks = n_in / 64;
    let row_bytes = blocks * 18;
    let mut h = [[0.0f32; 32]; 8];
    for (v, j) in (32 * tile..32 * tile + 32).enumerate() {
        // SAFETY: row j of both matrices is inside them.
        let (g, u) = unsafe { (gate.add(j * row_bytes), up.add(j * row_bytes)) };
        let mut at = 0;
        while at < rows.len() {
            let n = (rows.len() - at).min(4);
            // Runs the kernel for `N` rows starting at `at`.
            macro_rules! batch {
                ($n:literal) => {{
                    let batch: [Hidden; $n] = std::array::from_fn(|r| rows[at + r].planes);
                    let (mut dg, mut du) = ([0.0f32; $n], [0.0f32; $n]);
                    // SAFETY: the rows of the matrices and the planes are the
                    // caller's guarantee; the VNNI form runs only where the
                    // caller says the CPU has it.
                    unsafe {
                        if vnni {
                            down_row_q2_0_vnni::<$n>(g, blocks, &batch, &mut dg);
                            down_row_q2_0_vnni::<$n>(u, blocks, &batch, &mut du);
                        } else {
                            down_row_q2_0_avx2::<$n>(g, blocks, &batch, &mut dg);
                            down_row_q2_0_avx2::<$n>(u, blocks, &batch, &mut du);
                        }
                    }
                    for r in 0..$n {
                        h[at + r][v] = swiglu(dg[r], du[r], clamp);
                    }
                }};
            }
            match n {
                1 => batch!(1),
                2 => batch!(2),
                3 => batch!(3),
                _ => batch!(4),
            }
            at += n;
        }
    }
    for (values, hidden) in h.iter().zip(hidden) {
        // SAFETY: the caller's guarantee for `hidden`.
        unsafe { store_hidden(values, tile, hidden, order) };
    }
}

/// Quantizes 32 hidden values as `ares_expert_gate_up` does (int8 codes
/// `round(v / d)` with `d = max |v| / 127`) and stores them where the down
/// kernel reads them, in `order`.
///
/// # Safety
///
/// `hidden` must address the arrays of a pair with at least `32 tile + 32`
/// values, and nobody else may write this tile's part of them.
pub(super) unsafe fn store_hidden(values: &[f32; 32], tile: usize, hidden: &Hidden, order: Order) {
    let amax = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let mut codes = [0i8; 32];
    if amax > 0.0 {
        for (code, v) in codes.iter_mut().zip(values) {
            *code = (v / d).round() as i8;
        }
    }
    let first = 32 * tile;
    let (pair, half) = (first / 128, first % 128 / 64);
    // The tile is values `first % 64 ..` of its block of 64: `i` runs over
    // 8 of the block's 16 bytes.
    let i0 = first % 64 / 4;
    // SAFETY: the positions of this tile's 32 values in `order`, and its two
    // entries of the sums and scales, are inside the pair's arrays.
    unsafe {
        match order {
            Order::Planes => {
                for (n, code) in codes.iter().enumerate() {
                    let (i, k) = (i0 + n / 4, n % 4);
                    *hidden.q.add(128 * pair + 32 * k + 16 * half + i) = *code;
                }
            }
            Order::Values => {
                std::ptr::copy_nonoverlapping(codes.as_ptr(), hidden.q.add(first), 32);
            }
        }
        for piece in 0..2 {
            let sum: i32 = codes[16 * piece..16 * piece + 16].iter().map(|c| i32::from(*c)).sum();
            *hidden.sum.add(first / 16 + piece) = sum;
            *hidden.scale.add(first / 16 + piece) = d;
        }
    }
}

/// Defines the down product of one output row for `R` (expert, row) pairs
/// that share the expert: `out[r] = down_row . hidden_r`. `$dot` multiplies
/// the four planes of two blocks with a pair's codes and returns the eight
/// sums of 16 values each as `i32`.
macro_rules! q2_down_row {
    ($name:ident, $features:literal, $dot:ident) => {
        /// # Safety
        ///
        /// `row` must address `blocks` whole Q2_0 blocks (18 bytes each),
        /// and every hidden the arrays of `64 * blocks` values rounded up to
        /// 128, as [`store_hidden`] filled them.
        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn $name<const R: usize>(
            row: *const u8,
            blocks: usize,
            hidden: &[Hidden; R],
            out: &mut [f32; R],
        ) {
            let three = _mm256_set1_epi8(3);
            let mut acc = [_mm256_setzero_ps(); R];
            for p in 0..blocks.div_ceil(2) {
                // SAFETY: blocks 2 p and, if the row has it, 2 p + 1, and
                // pair p of the hidden arrays, are inside what the caller
                // vouches for.
                unsafe {
                    let b0 = row.add(36 * p);
                    let low = _mm_loadu_si128(b0.add(2).cast());
                    let d0 = u32::from(b0.cast::<u16>().read_unaligned());
                    // An odd count of blocks: the last pair's second half
                    // is nothing times nothing.
                    let (high, d1) = if 2 * p + 1 < blocks {
                        (
                            _mm_loadu_si128(b0.add(20).cast()),
                            u32::from(b0.add(18).cast::<u16>().read_unaligned()),
                        )
                    } else {
                        (_mm_setzero_si128(), 0)
                    };
                    let codes = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
                    let planes = [
                        _mm256_and_si256(codes, three),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(codes), three),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(codes), three),
                        _mm256_and_si256(_mm256_srli_epi16::<6>(codes), three),
                    ];
                    // The scales of the two blocks, each over its four sums.
                    let d = _mm_cvtph_ps(_mm_cvtsi32_si128((d0 | d1 << 16) as i32));
                    let d = _mm256_permutevar8x32_ps(
                        _mm256_castps128_ps256(d),
                        _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
                    );
                    for r in 0..R {
                        let h = &hidden[r];
                        let sums = $dot(&planes, h.q.add(128 * p).cast_const());
                        let sums =
                            _mm256_sub_epi32(sums, _mm256_loadu_si256(h.sum.add(8 * p).cast()));
                        let scaled = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(sums),
                            _mm256_loadu_ps(h.scale.add(8 * p)),
                        );
                        acc[r] = _mm256_fmadd_ps(scaled, d, acc[r]);
                    }
                }
            }
            for r in 0..R {
                out[r] = hsum(acc[r]);
            }
        }
    };
}

/// The planes times the codes with AVX2: sums of pairs as `i16` (at most
/// `2 * 3 * 127` each, four of them added), then of four values.
///
/// # Safety
///
/// `q` must address 128 codes.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn planes_dot_avx2(planes: &[__m256i; 4], q: *const i8) -> __m256i {
    // SAFETY: four loads of 32 codes inside the 128.
    unsafe {
        let s01 = _mm256_add_epi16(
            _mm256_maddubs_epi16(planes[0], _mm256_loadu_si256(q.cast())),
            _mm256_maddubs_epi16(planes[1], _mm256_loadu_si256(q.add(32).cast())),
        );
        let s23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(planes[2], _mm256_loadu_si256(q.add(64).cast())),
            _mm256_maddubs_epi16(planes[3], _mm256_loadu_si256(q.add(96).cast())),
        );
        _mm256_madd_epi16(_mm256_add_epi16(s01, s23), _mm256_set1_epi16(1))
    }
}

/// The same with AVX-VNNI: each plane's products are summed in fours
/// straight into `i32`.
///
/// # Safety
///
/// `q` must address 128 codes.
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn planes_dot_vnni(planes: &[__m256i; 4], q: *const i8) -> __m256i {
    // SAFETY: four loads of 32 codes inside the 128.
    unsafe {
        let s = _mm256_dpbusd_avx_epi32(
            _mm256_setzero_si256(),
            planes[0],
            _mm256_loadu_si256(q.cast()),
        );
        let s = _mm256_dpbusd_avx_epi32(s, planes[1], _mm256_loadu_si256(q.add(32).cast()));
        let s = _mm256_dpbusd_avx_epi32(s, planes[2], _mm256_loadu_si256(q.add(64).cast()));
        _mm256_dpbusd_avx_epi32(s, planes[3], _mm256_loadu_si256(q.add(96).cast()))
    }
}

q2_down_row!(down_row_q2_0_avx2, "avx2,fma,f16c", planes_dot_avx2);
q2_down_row!(down_row_q2_0_vnni, "avx2,fma,f16c,avxvnni", planes_dot_vnni);

/// The bits of a `u32` as bytes: byte `i` is 0xFF where bit `i` is set.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn bytes_of_bits(bits: u32) -> __m256i {
    let spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(bits as i32),
        _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303),
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit)
}

/// What a block of [`Block32`] decodes to, in the order of its values: the
/// 32 codes (unsigned for the kinds with a minimum, signed for the others:
/// Q4_0's and Q5_0's codes less their offset of 8 and 16, Q8_0's bytes,
/// IQ4_NL's levels), the scale `d`, and the minimum `m` (0 where the kind
/// has none). A weight is `d * code + m`.
///
/// # Safety
///
/// `blk` must address a whole block of `K`'s kind.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_block32<const K: u8>(t: &Tables, blk: *const u8) -> (__m256i, f32, f32) {
    let kind = Block32::ALL[usize::from(K)];
    // SAFETY: the reads are inside the block of the kind; a nibble indexes
    // the 16 levels.
    unsafe {
        let d = f16_at(blk);
        match kind {
            Block32::Q4_0 => (_mm256_sub_epi8(nibbles(blk.add(2)), _mm256_set1_epi8(8)), d, 0.0),
            Block32::Q4_1 => (nibbles(blk.add(4)), d, f16_at(blk.add(2))),
            Block32::Q5_0 => {
                let high = bytes_of_bits(blk.add(2).cast::<u32>().read_unaligned());
                let codes = _mm256_or_si256(
                    nibbles(blk.add(6)),
                    _mm256_and_si256(high, _mm256_set1_epi8(0x10)),
                );
                (_mm256_sub_epi8(codes, _mm256_set1_epi8(16)), d, 0.0)
            }
            Block32::Q5_1 => {
                let high = bytes_of_bits(blk.add(4).cast::<u32>().read_unaligned());
                let codes = _mm256_or_si256(
                    nibbles(blk.add(8)),
                    _mm256_and_si256(high, _mm256_set1_epi8(0x10)),
                );
                (codes, d, f16_at(blk.add(2)))
            }
            Block32::Q8_0 => (_mm256_loadu_si256(blk.add(2).cast()), d, 0.0),
            Block32::Iq4Nl => {
                let levels = _mm256_load_si256(t.iq4nl_levels.0.as_ptr().cast());
                (_mm256_shuffle_epi8(levels, nibbles(blk.add(2))), d, 0.0)
            }
        }
    }
}

/// Whether the codes of a kind of [`Block32`] are signed: their magnitudes
/// are multiplied with the hidden codes, which take their signs (a code of 0
/// gives 0 either way).
const fn block32_signed(kind: Block32) -> bool {
    !block32_minimum(kind)
}

/// Whether a kind of [`Block32`] has a minimum per block.
const fn block32_minimum(kind: Block32) -> bool {
    matches!(kind, Block32::Q4_1 | Block32::Q5_1)
}

/// Defines the down product of one output row for `R` (expert, row) pairs
/// that share the expert, for a kind of [`Block32`] (`K` its number) and
/// hidden values in the order [`Order::Values`]: `out[r] = down_row .
/// hidden_r`. Per block of 32 the integer sum of the codes times the hidden
/// codes is exact; a minimum is added as `m` times the hidden values' sum.
/// `$dot` multiplies 32 unsigned bytes with 32 signed ones and returns eight
/// sums of four.
macro_rules! block32_down_row {
    ($name:ident, $features:literal, $dot:ident) => {
        /// The products of `J` rows of the matrix, side by side: their chains
        /// of sums are independent, which a single row's are not.
        ///
        /// # Safety
        ///
        /// Every row must address `blocks` whole blocks of `K`'s kind, and
        /// every hidden the arrays of `32 * blocks` values as [`store_hidden`]
        /// filled them in the order [`Order::Values`].
        #[inline]
        #[target_feature(enable = $features)]
        unsafe fn $name<const K: u8, const R: usize, const J: usize>(
            t: &Tables,
            rows: [*const u8; J],
            blocks: usize,
            hidden: &[Hidden; R],
            out: &mut [[f32; R]; J],
        ) {
            let kind = Block32::ALL[usize::from(K)];
            let bytes = kind.ty().block_bytes() as usize;
            let mut acc = [[_mm256_setzero_ps(); R]; J];
            let mut minimum = [[0.0f32; R]; J];
            for b in 0..blocks {
                // SAFETY: block b of the rows, and values `32 b ..` of every
                // hidden with their two sums and scales, are inside what the
                // caller vouches for.
                unsafe {
                    for j in 0..J {
                        let (codes, d, m) = decode_block32::<K>(t, rows[j].add(bytes * b));
                        let magnitudes =
                            if block32_signed(kind) { _mm256_abs_epi8(codes) } else { codes };
                        for r in 0..R {
                            let h = &hidden[r];
                            let mut q = _mm256_loadu_si256(h.q.add(32 * b).cast());
                            if block32_signed(kind) {
                                q = _mm256_sign_epi8(q, codes);
                            }
                            let sums = $dot(magnitudes, q);
                            let dh = *h.scale.add(2 * b);
                            if block32_minimum(kind) {
                                let hsum = *h.sum.add(2 * b) + *h.sum.add(2 * b + 1);
                                minimum[j][r] = (m * dh).mul_add(hsum as f32, minimum[j][r]);
                            }
                            acc[j][r] = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(sums),
                                _mm256_set1_ps(d * dh),
                                acc[j][r],
                            );
                        }
                    }
                }
            }
            for j in 0..J {
                for r in 0..R {
                    out[j][r] = hsum(acc[j][r]) + minimum[j][r];
                }
            }
        }
    };
}

/// 32 unsigned bytes times 32 signed ones with AVX2: sums of pairs as `i16`,
/// then of four. A pair stays below `i16::MAX`: the unsigned bytes are at
/// most 128 (a magnitude of Q8_0) and the signed ones at most 127 in size.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn bytes_dot_avx2(magnitudes: __m256i, q: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(magnitudes, q), _mm256_set1_epi16(1))
}

/// The same with AVX-VNNI: four products summed straight into `i32`.
#[inline]
#[target_feature(enable = "avx2,fma,avxvnni")]
fn bytes_dot_vnni(magnitudes: __m256i, q: __m256i) -> __m256i {
    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitudes, q)
}

block32_down_row!(down_row_block32_avx2, "avx2,fma,f16c", bytes_dot_avx2);
block32_down_row!(down_row_block32_vnni, "avx2,fma,f16c,avxvnni", bytes_dot_vnni);

/// Defines the down product of `J` rows of a matrix of IQ1_S or IQ2_XXS
/// blocks (256 values) for `R` (expert, row) pairs that share the expert, with
/// hidden values in the order [`Order::Values`]. The hidden codes and their
/// scales are loaded once a 32-value sub-block for all `J` rows. `$body`
/// accumulates that sub-block into `blk[j][r]` and is given
/// `(blk, w, q, da, sum, j, r)`.
macro_rules! grid_down_row {
    ($name:ident, $decode:ident, $block_bytes:expr, $scale:ident, |$blk:ident, $w:ident, $q:ident, $da:ident, $sum:ident, $j:ident, $r:ident| $body:block) => {
        /// The products of `J` rows of the matrix, side by side.
        ///
        /// # Safety
        ///
        /// Every row must address `blocks` whole blocks, and every hidden the
        /// arrays of `256 * blocks` values as [`store_hidden`] filled them in
        /// the order [`Order::Values`].
        #[inline]
        #[target_feature(enable = "avx2,fma,f16c,bmi2")]
        unsafe fn $name<const R: usize, const J: usize>(
            t: &Tables,
            rows: [*const u8; J],
            blocks: usize,
            hidden: &[Hidden; R],
            out: &mut [[f32; R]; J],
        ) {
            let mut acc = [[_mm256_setzero_ps(); R]; J];
            for b in 0..blocks {
                // SAFETY: block b of the rows, and the hidden arrays of its
                // chunks with their sums and scales, are inside what the
                // caller vouches for.
                unsafe {
                    let mut $blk = [[_mm256_setzero_ps(); R]; J];
                    for ib in 0..8 {
                        let chunk = 8 * b + ib;
                        let mut $q = [_mm256_setzero_si256(); R];
                        let mut $da = [_mm256_setzero_ps(); R];
                        let mut $sum = [0i32; R];
                        for r in 0..R {
                            let h = &hidden[r];
                            $q[r] = _mm256_loadu_si256(h.q.add(32 * chunk).cast());
                            $da[r] = _mm256_set1_ps(*h.scale.add(2 * chunk));
                            $sum[r] = *h.sum.add(2 * chunk) + *h.sum.add(2 * chunk + 1);
                        }
                        for $j in 0..J {
                            let row = rows[$j].add($block_bytes * b);
                            let $w = $decode(t, row, ib);
                            for $r in 0..R {
                                $body
                            }
                        }
                    }
                    for j in 0..J {
                        let dw = _mm256_set1_ps($scale(rows[j].add($block_bytes * b)));
                        for r in 0..R {
                            acc[j][r] = _mm256_fmadd_ps($blk[j][r], dw, acc[j][r]);
                        }
                    }
                }
            }
            for j in 0..J {
                for r in 0..R {
                    out[j][r] = hsum(acc[j][r]);
                }
            }
        }
    };
}

grid_down_row!(
    down_row_iq2_xxs,
    decode_iq2_xxs,
    66,
    iq2_block_scale,
    |blk, w, q, da, sum, j, r| {
        blk[j][r] = dot32(w, q[r], da[r], blk[j][r]);
    }
);
grid_down_row!(
    down_row_iq2_xxs_loads,
    decode_iq2_xxs_loads,
    66,
    iq2_block_scale,
    |blk, w, q, da, sum, j, r| {
        blk[j][r] = dot32(w, q[r], da[r], blk[j][r]);
    }
);
grid_down_row!(down_row_iq1_s, decode_iq1_s, 50, iq1_s_block_scale, |blk, w, q, da, sum, j, r| {
    let pairs = _mm256_maddubs_epi16(w.0, q[r]);
    let sums = _mm256_madd_epi16(pairs, w.1);
    let delta_scale = i32::from(_mm_cvtsi128_si32(_mm256_castsi256_si128(w.2)) as i16);
    let delta = _mm256_setr_epi32(delta_scale * sum[r], 0, 0, 0, 0, 0, 0, 0);
    let sums = _mm256_add_epi32(sums, delta);
    blk[j][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), da[r], blk[j][r]);
});
grid_down_row!(
    down_row_iq1_s_loads,
    decode_iq1_s_loads,
    50,
    iq1_s_block_scale,
    |blk, w, q, da, sum, j, r| {
        let pairs = _mm256_maddubs_epi16(w.0, q[r]);
        let sums = _mm256_madd_epi16(pairs, w.1);
        let delta_scale = i32::from(_mm_cvtsi128_si32(_mm256_castsi256_si128(w.2)) as i16);
        let delta = _mm256_setr_epi32(delta_scale * sum[r], 0, 0, 0, 0, 0, 0, 0);
        let sums = _mm256_add_epi32(sums, delta);
        blk[j][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), da[r], blk[j][r]);
    }
);

/// One expert of a down task: its matrix and the pairs of the rows that use
/// it, with each row's index in the step and its weight for the expert.
#[derive(Clone, Copy, Debug)]
pub(super) struct DownExpert<'a> {
    pub down: *const u8,
    pub hidden: &'a [Hidden],
    pub row: &'a [u8],
    pub weight: &'a [f32],
}

/// Output values `first .. first + count` of every row of the step: the sum
/// over `experts`, in their order, of `weight * (down_row . hidden)`, written
/// to `out[row * stride + j - first]`.
///
/// # Safety
///
/// The CPU must have AVX2, FMA, F16C and BMI2, and AVX-VNNI if `vnni`.
/// Every `down` must address `n_out` rows of `n_ff` values of `kind`'s type
/// with `first + count <= n_out`; an expert's `hidden`, `row` and `weight` are
/// as long as each other (1 to 8), the hiddens complete for `n_ff` values;
/// `out` must address `(n_rows - 1) * stride + count` values (`stride >=
/// count`) of which nobody else writes these, and every `row` be below
/// `n_rows`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn down_rows(
    t: &Tables,
    vnni: bool,
    gather: bool,
    kind: DownKind,
    experts: &[DownExpert<'_>],
    n_ff: usize,
    n_rows: usize,
    first: usize,
    count: usize,
    out: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller's guarantees are the functions'; the VNNI form runs
    // only where the caller says the CPU has it.
    unsafe {
        match kind {
            DownKind::Other(ty) => {
                down_rows_decoded(true, ty, experts, n_ff, n_rows, first, count, out, stride)
            }
            _ if vnni => {
                down_rows_vnni(t, gather, kind, experts, n_ff, n_rows, first, count, out, stride)
            }
            _ => down_rows_avx2(t, gather, kind, experts, n_ff, n_rows, first, count, out, stride),
        }
    }
}

/// Defines [`down_rows`] for the written kinds in one form of the CPU, so
/// that the kernel of a row is inlined into the loop over the rows: `$q2`
/// and `$block32` are the row kernels of Q2_0 and of [`Block32`] in that
/// form.
macro_rules! down_rows_in {
    ($name:ident, $features:literal, $q2:ident, $block32:ident) => {
        /// [`down_rows`] for a written kind in one form of the CPU.
        ///
        /// # Safety
        ///
        /// As [`down_rows`], and the CPU must have the features of the form.
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = $features)]
        unsafe fn $name(
            t: &Tables,
            gather: bool,
            kind: DownKind,
            experts: &[DownExpert<'_>],
            n_ff: usize,
            n_rows: usize,
            first: usize,
            count: usize,
            out: *mut f32,
            stride: usize,
        ) {
            let (blocks, row_bytes) = match kind {
                DownKind::Q2_0 => (n_ff / 64, n_ff / 64 * 18),
                DownKind::Block32(kind) => {
                    (n_ff / 32, n_ff / 32 * kind.ty().block_bytes() as usize)
                }
                DownKind::Iq1S => (n_ff / 256, n_ff / 256 * 50),
                DownKind::Iq2Xxs => (n_ff / 256, n_ff / 256 * 66),
                // The decoded path is the caller's.
                DownKind::Other(_) => return,
            };
            // Rows of the matrix are taken `J` at a time where the pairs are
            // few: 4 for one pair, 2 for two, 1 from three on.
            let mut j = first;
            while j < first + count {
                let left = first + count - j;
                let mut total = [[0.0f32; 8]; 4];
                debug_assert!(n_rows <= 8);
                let mut step = 1;
                for expert in experts {
                    let pairs = expert.hidden.len();
                    let rows_at = |j: usize| {
                        // SAFETY: row j of the expert's matrix is inside it.
                        unsafe { expert.down.add(j * row_bytes) }
                    };
                    let mut at = 0;
                    while at < pairs {
                        let n = (pairs - at).min(4);
                        // Runs the kernel for `$n` pairs starting at `at` and `$j`
                        // rows starting at `j`.
                        macro_rules! batch {
                            ($n:literal, $j:literal) => {{
                                let mut batch = [expert.hidden[at]; $n];
                                batch.copy_from_slice(&expert.hidden[at..at + $n]);
                                let rows: [*const u8; $j] = std::array::from_fn(|i| rows_at(j + i));
                                let mut dots = [[0.0f32; $n]; $j];
                                macro_rules! block32 {
                                    ($k:expr) => {
                                        $block32::<{ $k.number() }, $n, $j>(
                                            t, rows, blocks, &batch, &mut dots,
                                        )
                                    };
                                }
                                // SAFETY: the caller's guarantees are the kernels'.
                                unsafe {
                                    match kind {
                                        DownKind::Q2_0 => {
                                            for (i, dots) in dots.iter_mut().enumerate() {
                                                $q2::<$n>(rows[i], blocks, &batch, dots);
                                            }
                                        }
                                        DownKind::Block32(Block32::Q4_0) => block32!(Block32::Q4_0),
                                        DownKind::Block32(Block32::Q4_1) => block32!(Block32::Q4_1),
                                        DownKind::Block32(Block32::Q5_0) => block32!(Block32::Q5_0),
                                        DownKind::Block32(Block32::Q5_1) => block32!(Block32::Q5_1),
                                        DownKind::Block32(Block32::Q8_0) => block32!(Block32::Q8_0),
                                        DownKind::Block32(Block32::Iq4Nl) => {
                                            block32!(Block32::Iq4Nl)
                                        }
                                        DownKind::Iq1S => {
                                            if gather {
                                                down_row_iq1_s::<$n, $j>(
                                                    t, rows, blocks, &batch, &mut dots,
                                                );
                                            } else {
                                                down_row_iq1_s_loads::<$n, $j>(
                                                    t, rows, blocks, &batch, &mut dots,
                                                );
                                            }
                                        }
                                        DownKind::Iq2Xxs => {
                                            if gather {
                                                down_row_iq2_xxs::<$n, $j>(
                                                    t, rows, blocks, &batch, &mut dots,
                                                );
                                            } else {
                                                down_row_iq2_xxs_loads::<$n, $j>(
                                                    t, rows, blocks, &batch, &mut dots,
                                                );
                                            }
                                        }
                                        DownKind::Other(_) => {}
                                    }
                                }
                                for (i, dots) in dots.iter().enumerate() {
                                    for (r, dot) in dots.iter().enumerate() {
                                        let b = usize::from(expert.row[at + r]);
                                        total[i][b] =
                                            expert.weight[at + r].mul_add(*dot, total[i][b]);
                                    }
                                }
                                step = $j;
                            }};
                        }
                        // The rows of a call are the same for every expert and
                        // pair of it, so a call takes several rows only where it
                        // is the only call for them.
                        let alone = experts.len() == 1 && n == pairs;
                        match (n, alone && left >= 4, alone && left >= 2) {
                            (1, true, _) => batch!(1, 4),
                            (1, _, true) => batch!(1, 2),
                            (1, ..) => batch!(1, 1),
                            (2, _, true) => batch!(2, 2),
                            (2, ..) => batch!(2, 1),
                            (3, ..) => batch!(3, 1),
                            _ => batch!(4, 1),
                        }
                        at += n;
                    }
                }
                for (i, total) in total.iter().enumerate().take(step) {
                    for (b, total) in total.iter().enumerate().take(n_rows) {
                        // SAFETY: value j + i of row b is inside `out`, and this
                        // range of values is this call's alone.
                        unsafe { *out.add(b * stride + j + i - first) = *total };
                    }
                }
                j += step;
            }
        }
    };
}

down_rows_in!(down_rows_avx2, "avx2,fma,f16c,bmi2", down_row_q2_0_avx2, down_row_block32_avx2);
down_rows_in!(
    down_rows_vnni,
    "avx2,fma,f16c,bmi2,avxvnni",
    down_row_q2_0_vnni,
    down_row_block32_vnni
);

#[cfg(test)]
mod tests {
    //! Every weight type through a job on the CPU, against exact arithmetic on the
    //! decoded weights: the decoded path for gate and up and for down, next to the
    //! written kernels (whose own tests are in the parent module).

    use ares_core::GgmlType;
    use ares_cuda::ExpertShape;

    use super::super::tables::Lanes16;
    use super::super::{CpuExpert, Features, LayerJob, MAX_ROWS, quantize_activations};
    use super::{Hidden, Order, RowIn};

    use super::super::test_rig::*;

    /// A layer of three experts of the two types and `n_rows` rows: the job's sums against
    /// the reference, as a relative rms.
    fn check(gate_ty: GgmlType, down_ty: GgmlType, n_rows: usize) -> f64 {
        let n_ff = down_ty.block_values().max(64) as usize;
        let features = Features::detect();
        check_at(gate_ty, down_ty, 256, n_ff, n_rows, features)
    }

    /// [`check`] at widths of `n_in` and `n_ff` and with `features`.
    fn check_at(
        gate_ty: GgmlType,
        down_ty: GgmlType,
        n_in: usize,
        n_ff: usize,
        n_rows: usize,
        features: Features,
    ) -> f64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (gate_ty as u64) << 8 ^ down_ty as u64);
        let shape = ExpertShape {
            n_embd: n_in as u32,
            n_ff: n_ff as u32,
            n_experts: 16,
            top_k: 2,
            gate_ty,
            down_ty,
        };
        let matrices: Vec<[Vec<u8>; 3]> = (0..3)
            .map(|_| {
                [
                    random_matrix(&mut rng, gate_ty, n_ff * n_in),
                    random_matrix(&mut rng, gate_ty, n_ff * n_in),
                    random_matrix(&mut rng, down_ty, n_in * n_ff),
                ]
            })
            .collect();
        let x: Vec<f32> = (0..n_rows * n_in).map(|_| 4.0 * (rng.unit() - 0.5)).collect();
        let act = quantize_activations(&x, n_in);
        let rounded = dequantized_act(&act, n_in, n_rows);
        let mut experts = Vec::new();
        for (e, m) in matrices.iter().enumerate() {
            let mut rows = 0u32;
            let mut weight = [0.0f32; MAX_ROWS];
            for (b, weight) in weight.iter_mut().enumerate().take(n_rows) {
                if !(b + e).is_multiple_of(3) || n_rows == 1 {
                    rows |= 1 << b;
                    *weight = 0.2 + rng.unit();
                }
            }
            experts.push(CpuExpert {
                gate: m[0].as_ptr(),
                up: m[1].as_ptr(),
                down: m[2].as_ptr(),
                rows,
                weight,
            });
        }
        // SAFETY: the matrices are whole and outlive the job.
        let job =
            unsafe { LayerJob::new(features, &shape, n_rows, &act, &experts) }.expect("a job");
        job.work();
        let sums = job.sums().expect("the job has run");
        assert!(sums.iter().all(|v| v.is_finite()), "{gate_ty} and {down_ty}: not a number");

        let (mut err, mut norm) = (0.0f64, 0.0f64);
        for b in 0..n_rows {
            let mut want = vec![0.0f64; n_in];
            for (expert, m) in experts.iter().zip(&matrices) {
                if expert.rows >> b & 1 == 0 {
                    continue;
                }
                let part = reference(
                    &decoded(gate_ty, &m[0]),
                    &decoded(gate_ty, &m[1]),
                    &decoded(down_ty, &m[2]),
                    &rounded[b * n_in..(b + 1) * n_in],
                    n_ff,
                    true,
                );
                let w = f64::from(expert.weight[b]);
                want.iter_mut().zip(&part).for_each(|(s, p)| *s += w * p);
            }
            for (got, want) in sums[b * n_in..(b + 1) * n_in].iter().zip(&want) {
                err += (f64::from(*got) - want).powi(2);
                norm += want * want;
            }
        }
        (err / norm).sqrt()
    }

    #[test]
    fn experts_of_every_weight_type_agree_with_the_reference() {
        let types: Vec<GgmlType> = ExpertShape::types().collect();
        assert_eq!(types.len(), 28);
        let mut pairs: Vec<(GgmlType, GgmlType)> = Vec::new();
        for ty in &types {
            pairs.push((*ty, GgmlType::Q2_0));
            pairs.push((GgmlType::IQ2_S, *ty));
        }
        pairs.extend([(GgmlType::Q4_K, GgmlType::Q4_K), (GgmlType::BF16, GgmlType::F16)]);
        for (gate_ty, down_ty) in pairs {
            for n_rows in [1, 5, 8] {
                let error = check(gate_ty, down_ty, n_rows);
                // Against the same rounding of activations and hidden values only the
                // order of the float additions differs (and, rarely, a hidden code that sat
                // on a rounding boundary): the bound of the written kernels.
                assert!(
                    error.is_finite() && error < 2e-3,
                    "{gate_ty} and {down_ty}, {n_rows} rows: {error:e} against the same rounding"
                );
            }
        }
    }

    /// The kernels written for the types of the Flash-Next files, every pair of a gate type
    /// and a down type among them, in every form the CPU has (a gather or loads for the
    /// codebooks, with and without AVX-VNNI), at widths of several blocks and at the real
    /// widths of Flash-Next.
    #[test]
    fn written_kernels_agree_with_the_reference() {
        use super::super::Decode;
        let detected = Features::detect();
        let mut forms = vec![
            detected.with_decode(Decode::Gather),
            detected.without_vnni().with_decode(Decode::Loads),
        ];
        if detected.vnni {
            forms.push(detected.with_decode(Decode::Loads));
        }
        let gates = [
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q2_0,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_S,
        ];
        let downs = [
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2_0,
        ];
        for features in forms {
            for gate_ty in gates {
                for down_ty in downs {
                    for n_rows in [1, 3, 8] {
                        let error = check_at(gate_ty, down_ty, 512, 320, n_rows, features);
                        assert!(
                            error.is_finite() && error < 2e-3,
                            "{gate_ty} and {down_ty}, {n_rows} rows, {features:?}: {error:e}"
                        );
                    }
                }
            }
        }
        for (gate_ty, down_ty) in [
            (GgmlType::IQ3_XXS, GgmlType::Q5_0),
            (GgmlType::IQ3_XXS, GgmlType::IQ4_NL),
            (GgmlType::IQ4_XS, GgmlType::IQ4_NL),
            (GgmlType::Q4_K, GgmlType::Q5_1),
            (GgmlType::Q5_K, GgmlType::Q8_0),
            (GgmlType::Q2_0, GgmlType::Q2_0),
        ] {
            for n_rows in [1, 4] {
                let error = check_at(gate_ty, down_ty, 2560, 640, n_rows, detected);
                assert!(
                    error.is_finite() && error < 2e-3,
                    "{gate_ty} and {down_ty} at 2560 x 640, {n_rows} rows: {error:e}"
                );
            }
        }
        // The pairs of Qwen4-35B-A3B's files at its widths, whose inner width of 512 lets its
        // downs be K-quants.
        for (gate_ty, down_ty) in [
            (GgmlType::Q4_K, GgmlType::Q5_K),
            (GgmlType::Q4_K, GgmlType::Q6_K),
            (GgmlType::Q5_K, GgmlType::Q6_K),
            (GgmlType::IQ2_XXS, GgmlType::Q4_K),
            (GgmlType::Q6_K, GgmlType::Q8_0),
        ] {
            for n_rows in [1, 4, 8] {
                let error = check_at(gate_ty, down_ty, 2048, 512, n_rows, detected);
                assert!(
                    error.is_finite() && error < 2e-3,
                    "{gate_ty} and {down_ty} at 2048 x 512, {n_rows} rows: {error:e}"
                );
            }
        }
    }

    /// IQ1_S and IQ2_XXS as gate and up and as down, in both the gather
    /// and the loads forms and with and without AVX-VNNI, agree with the
    /// reference.
    #[test]
    fn iq1_s_and_iq2_xxs_blocks_agree_with_the_reference() {
        use super::super::Decode;
        let detected = Features::detect();
        let mut forms = vec![
            detected.without_vnni().with_decode(Decode::Gather),
            detected.without_vnni().with_decode(Decode::Loads),
        ];
        if detected.vnni {
            forms.push(detected.with_decode(Decode::Gather));
            forms.push(detected.with_decode(Decode::Loads));
        }
        for features in forms {
            for (gate_ty, down_ty) in [
                (GgmlType::IQ1_S, GgmlType::IQ1_S),
                (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
                (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
                (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
            ] {
                for n_rows in [1, 3, 8] {
                    let error = check_at(gate_ty, down_ty, 512, 512, n_rows, features);
                    assert!(
                        error.is_finite() && error < 2e-3,
                        "{gate_ty} and {down_ty}, {n_rows} rows, {features:?}: {error:e}"
                    );
                }
            }
        }
    }

    /// A written kernel and the decoded path compute the same products: an expert of each
    /// pair of types the written kernels take, through both, agrees to rounding.
    #[test]
    fn written_kernels_agree_with_the_decoded_path() {
        let features = Features::detect();
        for (gate_ty, down_ty) in [
            (GgmlType::IQ3_XXS, GgmlType::Q5_0),
            (GgmlType::IQ4_XS, GgmlType::IQ4_NL),
            (GgmlType::Q4_K, GgmlType::Q5_1),
            (GgmlType::Q5_K, GgmlType::Q4_0),
            (GgmlType::Q2_0, GgmlType::Q2_0),
            (GgmlType::IQ2_S, GgmlType::Q8_0),
            (GgmlType::IQ1_S, GgmlType::IQ1_S),
            (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
            (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
            (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        ] {
            let written = sums_of(gate_ty, down_ty, features, false);
            let decoded = sums_of(gate_ty, down_ty, features, true);
            let (mut err, mut norm) = (0.0f64, 0.0f64);
            for (a, b) in written.iter().zip(&decoded) {
                err += f64::from(a - b).powi(2);
                norm += f64::from(*b).powi(2);
            }
            let error = (err / norm).sqrt();
            assert!(error < 1e-3, "{gate_ty} and {down_ty}: {error:e} between the two paths");
        }
    }

    /// The portable path (what a CPU without x86-64-v3 runs) computes what the vector
    /// kernels do, for written types and decoded ones.
    #[test]
    fn the_portable_path_agrees_with_the_vector_kernels() {
        let features = Features::detect();
        if !features.vector {
            return;
        }
        for (gate_ty, down_ty) in [
            (GgmlType::IQ3_XXS, GgmlType::Q5_0),
            (GgmlType::IQ2_S, GgmlType::Q2_0),
            (GgmlType::IQ1_M, GgmlType::IQ4_NL),
            (GgmlType::IQ1_S, GgmlType::IQ1_S),
            (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
            (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
            (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
            (GgmlType::Q4_K, GgmlType::Q8_0),
            (GgmlType::Q6_K, GgmlType::Q5_1),
        ] {
            let vector = sums_of(gate_ty, down_ty, features, false);
            let portable = sums_of(gate_ty, down_ty, features.portable(), false);
            let (mut err, mut norm) = (0.0f64, 0.0f64);
            for (a, b) in portable.iter().zip(&vector) {
                err += f64::from(a - b).powi(2);
                norm += f64::from(*b).powi(2);
            }
            let error = (err / norm).sqrt();
            assert!(error < 1e-3, "{gate_ty} and {down_ty}: {error:e} between the two paths");
        }
    }

    /// The sums of a job of two experts of the types over five rows, through the written
    /// kernels or, with `decoded`, through the reference decoder for both matrices.
    fn sums_of(
        gate_ty: GgmlType,
        down_ty: GgmlType,
        features: Features,
        decoded: bool,
    ) -> Vec<f32> {
        let (n_in, n_ff, n_rows) = (512, 256, 5);
        let mut rng = Rng(41);
        let matrices: Vec<[Vec<u8>; 3]> = (0..2)
            .map(|_| {
                [
                    random_matrix(&mut rng, gate_ty, n_ff * n_in),
                    random_matrix(&mut rng, gate_ty, n_ff * n_in),
                    random_matrix(&mut rng, down_ty, n_in * n_ff),
                ]
            })
            .collect();
        let x: Vec<f32> = (0..n_rows * n_in).map(|_| 4.0 * (rng.unit() - 0.5)).collect();
        let act = quantize_activations(&x, n_in);
        let experts: Vec<CpuExpert> = matrices
            .iter()
            .enumerate()
            .map(|(e, m)| CpuExpert {
                gate: m[0].as_ptr(),
                up: m[1].as_ptr(),
                down: m[2].as_ptr(),
                rows: if e == 0 { 0b11111 } else { 0b10110 },
                weight: [0.7; MAX_ROWS],
            })
            .collect();
        let shape = ExpertShape {
            n_embd: n_in as u32,
            n_ff: n_ff as u32,
            n_experts: 16,
            top_k: 2,
            gate_ty,
            down_ty,
        };
        // SAFETY: the matrices are whole and outlive the job.
        let mut job =
            unsafe { LayerJob::new(features, &shape, n_rows, &act, &experts) }.expect("a job");
        if decoded {
            job.decode_everything();
        }
        job.work();
        job.sums().expect("the job has run").to_vec()
    }

    /// `silu` in `f64` cast to `f32`, as `ares_ds4_swiglu_exact` and the
    /// model reference compute it. A plain `f32` `exp` differs by one unit in
    /// the last place at `gate = 2` and `gate = 3`.
    #[test]
    fn cpu_audit_swiglu_uses_the_exact_silu_of_the_device_and_reference() {
        let exact = |g: f32, u: f32, clamp: f32| {
            let (mut g, mut u) = (g, u);
            if clamp > 0.0 {
                if g > clamp {
                    g = clamp;
                }
                if u > clamp {
                    u = clamp;
                } else if u < -clamp {
                    u = -clamp;
                }
            }
            let x = f64::from(g);
            ((x / (1.0 + (-x).exp())) as f32) * u
        };
        for &(g, u, clamp) in &[
            (0.0f32, 1.0f32, f32::INFINITY),
            (1.0, -2.0, 0.0),
            (2.0, 1.0, f32::INFINITY),
            (3.0, -1.5, f32::INFINITY),
            (-5.0, 2.0, f32::INFINITY),
            (12.0, 3.0, 10.0),
            (2.0, 12.0, 10.0),
            (2.0, -12.0, 10.0),
            (-12.0, -12.0, 10.0),
        ] {
            assert_eq!(
                super::swiglu(g, u, clamp).to_bits(),
                exact(g, u, clamp).to_bits(),
                "g {g}, u {u}, clamp {clamp}"
            );
        }
        let old = 2.0f32 / (1.0 + (-2.0f32).exp());
        let exact_two = (2.0f64 / (1.0 + (-2.0f64).exp())) as f32;
        assert_ne!(old.to_bits(), exact_two.to_bits(), "the test must see the f32 silu gap");
    }

    fn f16_bytes(bits: u16) -> [u8; 2] {
        bits.to_le_bytes()
    }

    fn iq1_s_row(blocks: usize, reverse: bool) -> Vec<u8> {
        let mut row = vec![0u8; blocks * 50];
        let scales = [0x0000u16, 0x0001, 0x0400, 0x3C00, 0x7BFF, 0xBC00, 0xFBFF, 0x3C01];
        for (b, block) in row.as_chunks_mut::<50>().0.iter_mut().enumerate() {
            let shift = if reverse { 3 } else { 0 };
            block[..2].copy_from_slice(&f16_bytes(scales[(b + shift) % scales.len()]));
            let mut qh = [0u16; 8];
            for group in 0..32usize {
                let direct = b * 32 + group;
                let entry = if reverse { 2047 - direct } else { direct };
                let (ib, l) = (group / 4, group % 4);
                block[2 + 4 * ib + l] = (entry & 0xff) as u8;
                qh[ib] |= (((entry >> 8) as u16) & 7) << (3 * l);
            }
            for ib in 0..8usize {
                let sub = b * 8 + ib;
                let scale = (sub % 8) as u16;
                let negative = (sub / 8) % 2 == 1;
                let sign = if reverse { !negative } else { negative };
                let bits = qh[ib] | (scale << 12) | (if sign { 1 << 15 } else { 0 });
                block[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&bits.to_le_bytes());
            }
        }
        row
    }

    fn iq2_xxs_row(blocks: usize, reverse: bool) -> Vec<u8> {
        let mut row = vec![0u8; blocks * 66];
        let scales = [
            0x0000u16, 0x0001, 0x0400, 0x3C00, 0x7BFF, 0xBC00, 0xFBFF, 0x3C01, 0x8001, 0x0401,
            0x7B00, 0xC000,
        ];
        for (b, block) in row.as_chunks_mut::<66>().0.iter_mut().enumerate() {
            let shift = if reverse { 5 } else { 0 };
            block[..2].copy_from_slice(&f16_bytes(scales[(b + shift) % scales.len()]));
            for ib in 0..8usize {
                let scale = ((b * 8 + ib + if reverse { 3 } else { 0 }) % 16) as u32;
                let mut aux = scale << 28;
                for l in 0..4usize {
                    let direct = b * 32 + ib * 4 + l;
                    let grid = if reverse { 255 - direct } else { direct };
                    block[2 + 8 * ib + l] = grid as u8;
                    let sign = ((direct * 7 + l * 29 + if reverse { 13 } else { 0 }) % 128) as u32;
                    aux |= sign << (7 * l);
                }
                block[6 + 8 * ib..10 + 8 * ib].copy_from_slice(&aux.to_le_bytes());
            }
        }
        row
    }

    fn activation_row(n_in: usize) -> (Vec<i8>, Vec<u8>, Vec<Lanes16>) {
        let q: Vec<i8> = (0..n_in)
            .map(|i| {
                let value = match (i / 32) % 5 {
                    0 => {
                        if i % 2 == 0 {
                            127
                        } else {
                            -127
                        }
                    }
                    1 => 127,
                    2 => -127,
                    3 => ((i * 37 + 11) % 255) as i32 - 127,
                    _ => match i % 4 {
                        0 => 64,
                        1 => -64,
                        2 => 1,
                        _ => -1,
                    },
                };
                value as i8
            })
            .collect();
        let groups = n_in / 32;
        let mut ds = vec![0u8; groups * 8];
        for (g, codes) in q.as_chunks::<32>().0.iter().enumerate() {
            let d = [0.001f32, 0.01, 0.1, 1.0][g % 4];
            let sum: i32 = codes.iter().map(|c| i32::from(*c)).sum();
            ds[8 * g..8 * g + 4].copy_from_slice(&d.to_le_bytes());
            ds[8 * g + 4..8 * g + 8].copy_from_slice(&(d * sum as f32).to_le_bytes());
        }
        let mut sum8 = vec![Lanes16([0; 16]); groups];
        super::sum_groups(&q, &mut sum8);
        (q, ds, sum8)
    }

    fn scalar_dot(ty: GgmlType, row: &[u8], q: &[i8], ds: &[u8], n: usize) -> (f64, f64) {
        let mut w = vec![0.0f32; n];
        ares_quant::dequantize(ty, row, &mut w).expect("whole blocks");
        let mut dot = 0.0f64;
        let mut norm = 0.0f64;
        for i in 0..n {
            let at = 8 * (i / 32);
            let d = f32::from_le_bytes(ds[at..at + 4].try_into().unwrap());
            let t = f64::from(w[i]) * f64::from(q[i]) * f64::from(d);
            dot += t;
            norm += t.abs();
        }
        (dot, norm)
    }

    fn hidden_bank(n: usize, hidden: Hidden) {
        let mut rng = Rng(0x51A7_1234);
        let values: Vec<f32> = (0..n)
            .map(|i| {
                let tile = i / 32;
                if tile % 17 == 0 && i % 32 != 0 {
                    0.0
                } else if i % 32 == 0 {
                    if tile % 2 == 0 { 100.0 } else { -100.0 }
                } else {
                    4.0 * (rng.unit() - 0.5)
                }
            })
            .collect();
        for tile in 0..n / 32 {
            let chunk: [f32; 32] = std::array::from_fn(|j| values[32 * tile + j]);
            // SAFETY: the hidden arrays have room for `n` values and belong to
            // this test.
            unsafe { super::store_hidden(&chunk, tile, &hidden, Order::Values) };
        }
    }

    fn scalar_down(ty: GgmlType, row: &[u8], n: usize, hq: &[i8], hscale: &[f32]) -> (f64, f64) {
        let mut w = vec![0.0f32; n];
        ares_quant::dequantize(ty, row, &mut w).expect("whole blocks");
        let mut dot = 0.0f64;
        let mut norm = 0.0f64;
        for i in 0..n {
            let h = f64::from(hq[i]) * f64::from(hscale[i / 16]);
            let t = f64::from(w[i]) * h;
            dot += t;
            norm += t.abs();
        }
        (dot, norm)
    }

    #[test]
    fn cpu_audit_iq1_s_written_kernels_cover_codebook_entries_and_extreme_scales() {
        if !Features::detect().vector {
            return;
        }
        let tables = super::super::tables::tables();
        let blocks = 64usize;
        let n = blocks * 256;
        let gate = iq1_s_row(blocks, false);
        let up = iq1_s_row(blocks, true);
        let (q, ds, sum8) = activation_row(n);
        let row = RowIn {
            q: q.as_ptr(),
            ds: ds.as_ptr(),
            sum8: sum8.as_ptr(),
            planes: Hidden {
                q: std::ptr::null_mut(),
                sum: std::ptr::null_mut(),
                scale: std::ptr::null_mut(),
            },
        };
        let (mut out, mut out_loads) = ([[0.0f32; 2]; 1], [[0.0f32; 2]; 1]);
        // SAFETY: both rows are whole blocks of IQ1_S and the activation row is
        // whole groups of 32 values with its sums of 8.
        unsafe {
            super::gate_up_row_iq1_s::<1>(
                tables,
                gate.as_ptr(),
                up.as_ptr(),
                blocks,
                &[row],
                &mut out,
            );
            super::gate_up_row_iq1_s_loads::<1>(
                tables,
                gate.as_ptr(),
                up.as_ptr(),
                blocks,
                &[row],
                &mut out_loads,
            );
        }
        assert_eq!(out, out_loads, "IQ1_S gather and loads disagree");
        for (matrix, label, got) in [(&gate, "gate", out[0][0]), (&up, "up", out[0][1])] {
            let (want, norm) = scalar_dot(GgmlType::IQ1_S, matrix, &q, &ds, n);
            let error = (f64::from(got) - want).abs();
            assert!(
                error <= 2e-5 * norm.max(1e-30) + 1e-8,
                "IQ1_S {label}: got {got}, want {want}, norm {norm}, error {error:e}"
            );
        }

        let mut hq = vec![0i8; n];
        let mut hsum = vec![0i32; n / 16];
        let mut hscale = vec![0.0f32; n / 16];
        let hidden =
            Hidden { q: hq.as_mut_ptr(), sum: hsum.as_mut_ptr(), scale: hscale.as_mut_ptr() };
        hidden_bank(n, hidden);
        let (want, norm) = scalar_down(GgmlType::IQ1_S, &gate, n, &hq, &hscale);
        let (mut down, mut down_loads) = ([[0.0f32; 1]; 1], [[0.0f32; 1]; 1]);
        // SAFETY: the row is whole IQ1_S blocks and the hidden arrays hold `n`
        // values in value order.
        unsafe {
            super::down_row_iq1_s::<1, 1>(tables, [gate.as_ptr()], blocks, &[hidden], &mut down);
            super::down_row_iq1_s_loads::<1, 1>(
                tables,
                [gate.as_ptr()],
                blocks,
                &[hidden],
                &mut down_loads,
            );
        }
        assert_eq!(down, down_loads, "IQ1_S down gather and loads disagree");
        let error = (f64::from(down[0][0]) - want).abs();
        assert!(
            error <= 2e-5 * norm.max(1e-30) + 1e-8,
            "IQ1_S down: got {}, want {want}, norm {norm}, error {error:e}",
            down[0][0]
        );
    }

    #[test]
    fn cpu_audit_iq2_xxs_written_kernels_cover_codebook_entries_and_extreme_scales() {
        if !Features::detect().vector {
            return;
        }
        let tables = super::super::tables::tables();
        let blocks = 8usize;
        let n = blocks * 256;
        let gate = iq2_xxs_row(blocks, false);
        let up = iq2_xxs_row(blocks, true);
        let (q, ds, sum8) = activation_row(n);
        let row = RowIn {
            q: q.as_ptr(),
            ds: ds.as_ptr(),
            sum8: sum8.as_ptr(),
            planes: Hidden {
                q: std::ptr::null_mut(),
                sum: std::ptr::null_mut(),
                scale: std::ptr::null_mut(),
            },
        };
        let (mut out, mut out_loads) = ([[0.0f32; 2]; 1], [[0.0f32; 2]; 1]);
        // SAFETY: both rows are whole blocks of IQ2_XXS and the activation row
        // is whole groups of 32 values.
        unsafe {
            super::gate_up_row_iq2_xxs::<1>(
                tables,
                gate.as_ptr(),
                up.as_ptr(),
                blocks,
                &[row],
                &mut out,
            );
            super::gate_up_row_iq2_xxs_loads::<1>(
                tables,
                gate.as_ptr(),
                up.as_ptr(),
                blocks,
                &[row],
                &mut out_loads,
            );
        }
        assert_eq!(out, out_loads, "IQ2_XXS gather and loads disagree");
        for (matrix, label, got) in [(&gate, "gate", out[0][0]), (&up, "up", out[0][1])] {
            let (want, norm) = scalar_dot(GgmlType::IQ2_XXS, matrix, &q, &ds, n);
            let error = (f64::from(got) - want).abs();
            assert!(
                error <= 2e-5 * norm.max(1e-30) + 1e-8,
                "IQ2_XXS {label}: got {got}, want {want}, norm {norm}, error {error:e}"
            );
        }

        let mut hq = vec![0i8; n];
        let mut hsum = vec![0i32; n / 16];
        let mut hscale = vec![0.0f32; n / 16];
        let hidden =
            Hidden { q: hq.as_mut_ptr(), sum: hsum.as_mut_ptr(), scale: hscale.as_mut_ptr() };
        hidden_bank(n, hidden);
        let (want, norm) = scalar_down(GgmlType::IQ2_XXS, &gate, n, &hq, &hscale);
        let (mut down, mut down_loads) = ([[0.0f32; 1]; 1], [[0.0f32; 1]; 1]);
        // SAFETY: the row is whole IQ2_XXS blocks and the hidden arrays hold
        // `n` values in value order.
        unsafe {
            super::down_row_iq2_xxs::<1, 1>(tables, [gate.as_ptr()], blocks, &[hidden], &mut down);
            super::down_row_iq2_xxs_loads::<1, 1>(
                tables,
                [gate.as_ptr()],
                blocks,
                &[hidden],
                &mut down_loads,
            );
        }
        assert_eq!(down, down_loads, "IQ2_XXS down gather and loads disagree");
        let error = (f64::from(down[0][0]) - want).abs();
        assert!(
            error <= 2e-5 * norm.max(1e-30) + 1e-8,
            "IQ2_XXS down: got {}, want {want}, norm {norm}, error {error:e}",
            down[0][0]
        );
    }

    #[test]
    fn cpu_audit_iq1_s_and_iq2_xxs_error_statistics() {
        let features = Features::detect();
        let (n_in, n_ff) = (512usize, 256usize);
        for (gate_ty, down_ty) in [
            (GgmlType::IQ1_S, GgmlType::IQ1_S),
            (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
            (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        ] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (gate_ty as u64) << 8 ^ down_ty as u64);
            let gate = random_matrix(&mut rng, gate_ty, n_ff * n_in);
            let up = random_matrix(&mut rng, gate_ty, n_ff * n_in);
            let down = random_matrix(&mut rng, down_ty, n_in * n_ff);
            let x: Vec<f32> = (0..n_in).map(|_| rng.activation()).collect();
            let act = quantize_activations(&x, n_in);
            let rounded = dequantized_act(&act, n_in, 1);
            let shape = ExpertShape {
                n_embd: n_in as u32,
                n_ff: n_ff as u32,
                n_experts: 16,
                top_k: 2,
                gate_ty,
                down_ty,
            };
            let expert = CpuExpert {
                gate: gate.as_ptr(),
                up: up.as_ptr(),
                down: down.as_ptr(),
                rows: 1,
                weight: [1.0; MAX_ROWS],
            };
            let clamp = 10.0f32;
            // SAFETY: the matrices are whole and outlive the job.
            let job = unsafe { LayerJob::new_clamped(features, &shape, 1, &act, &[expert], clamp) }
                .expect("a job");
            job.work();
            let got = job.sums().expect("the job has run");
            let want = reference_clamped(
                &decoded(gate_ty, &gate),
                &decoded(gate_ty, &up),
                &decoded(down_ty, &down),
                &rounded,
                n_ff,
                true,
                clamp,
            );
            let mut max_abs = 0.0f64;
            let mut sum_abs = 0.0f64;
            let mut max_rel = 0.0f64;
            let mut sum_rel = 0.0f64;
            let (mut err2, mut norm2) = (0.0f64, 0.0f64);
            let peak = want.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-30);
            for (&g, &w) in got.iter().zip(&want) {
                let g = f64::from(g);
                let error = (g - w).abs();
                max_abs = max_abs.max(error);
                sum_abs += error;
                let rel = error / w.abs().max(1e-3 * peak);
                max_rel = max_rel.max(rel);
                sum_rel += rel;
                err2 += (g - w) * (g - w);
                norm2 += w * w;
            }
            let n = got.len() as f64;
            println!(
                "{gate_ty}/{down_ty}: max_abs={max_abs:.3e} mean_abs={:.3e} \
                 max_rel={max_rel:.3e} mean_rel={:.3e} rel_rms={:.3e}",
                sum_abs / n,
                sum_rel / n,
                (err2 / norm2.max(1e-30)).sqrt()
            );
            assert!(max_abs.is_finite() && (err2 / norm2.max(1e-30)).sqrt() < 2e-3);
        }
    }

    #[test]
    fn types_that_hold_no_weights_are_refused() {
        for ty in [GgmlType::I8, GgmlType::I32, GgmlType::F64, GgmlType::Q8_K] {
            assert!(super::GateKind::of(ty).is_none() && super::DownKind::of(ty).is_none());
        }
    }
}
