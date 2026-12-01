//! The encoders: of the types the KV cache uses, and of those a drafter is
//! quantized to (Q4_K, Q2_K and Q2_0).
//!
//! Each function mirrors the `quantize_row_*_ref` of the same name in ggml's
//! `ggml-quants.c` operation by operation, because the goal is the same bytes,
//! not merely a good approximation: the comparison and the float-to-integer
//! conversions below look odd on purpose. The K-quants are the ones of
//! llama.cpp at d92ea9bb126ab957849dd0c0f1f881a64de7dc86. Q2_0 alone is not
//! ggml's but Strata's ([`q2_0`]): ggml's takes the largest magnitude of a
//! block as its scale, with which the level +2 is never used.
//!
//! Inputs must be finite. ggml converts floats to small integers with C casts,
//! which are undefined for NaN and out-of-range values, so a NaN or infinite
//! input has no reference result to match (a block's scale then becomes NaN or
//! infinity and every value derived from it is meaningless anyway).

use ares_core::GgmlType::{Q2_0, Q2_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q8_0};

use crate::blocks::{block_bytes, block_values, encode_blocks};
use crate::half::{f16_to_f32, f32_to_f16};

/// The value of `x` with the largest magnitude, sign included. The first of
/// equal magnitudes wins, which decides the sign of the scale.
fn signed_abs_max(x: &[f32]) -> f32 {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    max
}

/// The smallest and largest value of `x`.
fn min_max(x: &[f32]) -> (f32, f32) {
    let mut min = f32::MAX;
    let mut max = -f32::MAX;
    for &v in x {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    (min, max)
}

/// `1/d`, or 0 for a zero scale (so an all-zero block quantizes to the zero
/// code instead of NaN).
fn reciprocal(d: f32) -> f32 {
    if d != 0.0 { 1.0 / d } else { 0.0 }
}

/// ggml's `MIN(limit, (int8_t)(v))` stored in a `uint8_t`: truncates towards
/// zero, caps at `limit` and keeps the low 8 bits.
fn capped(v: f32, limit: i8) -> u8 {
    (v as i8).min(limit) as u8
}

/// Q4_0: scale `d = max / -8` where `max` is the signed value of largest
/// magnitude, so that value maps exactly to code 0 (the lowest level, -8).
pub(crate) fn q4_0(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q4_0) }, { block_values(Q4_0) }>(src, dst, |x, y| {
        let max = signed_abs_max(x);
        let d = max / -8.0;
        let id = reciprocal(d);
        y[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let xi0 = capped(x[j] * id + 8.5, 15);
            let xi1 = capped(x[16 + j] * id + 8.5, 15);
            y[2 + j] = xi0 | (xi1 << 4);
        }
    });
}

/// Q4_1: scale `d = (max - min) / 15`, offset `min`; codes are `(x - min) / d`
/// rounded to nearest. The offset is stored as f16 but the *unrounded* `min` is
/// what the codes are computed against.
pub(crate) fn q4_1(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q4_1) }, { block_values(Q4_1) }>(src, dst, |x, y| {
        let (min, max) = min_max(x);
        let d = (max - min) / 15.0;
        let id = reciprocal(d);
        y[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        y[2..4].copy_from_slice(&f32_to_f16(min).to_le_bytes());
        for j in 0..16 {
            let xi0 = capped((x[j] - min) * id + 0.5, 15);
            let xi1 = capped((x[16 + j] - min) * id + 0.5, 15);
            y[4 + j] = xi0 | (xi1 << 4);
        }
    });
}

/// Q5_0: like Q4_0 with `d = max / -16` and a fifth code bit per value
/// collected into `qh`.
pub(crate) fn q5_0(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q5_0) }, { block_values(Q5_0) }>(src, dst, |x, y| {
        let max = signed_abs_max(x);
        let d = max / -16.0;
        let id = reciprocal(d);
        y[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            let xi0 = capped(x[j] * id + 16.5, 31);
            let xi1 = capped(x[16 + j] * id + 16.5, 31);
            y[6 + j] = (xi0 & 0x0f) | ((xi1 & 0x0f) << 4);
            qh |= u32::from((xi0 & 0x10) >> 4) << j;
            qh |= u32::from((xi1 & 0x10) >> 4) << (j + 16);
        }
        y[2..6].copy_from_slice(&qh.to_le_bytes());
    });
}

/// Q5_1: like Q4_1 with `d = (max - min) / 31` and a fifth code bit per value.
/// Unlike Q4_0, Q4_1 and Q5_0, ggml converts straight to `u8` without capping
/// the code (it cannot reach 32 for finite input anyway).
pub(crate) fn q5_1(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q5_1) }, { block_values(Q5_1) }>(src, dst, |x, y| {
        let (min, max) = min_max(x);
        let d = (max - min) / 31.0;
        let id = reciprocal(d);
        y[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        y[2..4].copy_from_slice(&f32_to_f16(min).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            let xi0 = ((x[j] - min) * id + 0.5) as u8;
            let xi1 = ((x[16 + j] - min) * id + 0.5) as u8;
            y[8 + j] = (xi0 & 0x0f) | ((xi1 & 0x0f) << 4);
            qh |= u32::from((xi0 & 0x10) >> 4) << j;
            qh |= u32::from((xi1 & 0x10) >> 4) << (j + 16);
        }
        y[4..8].copy_from_slice(&qh.to_le_bytes());
    });
}

/// Q8_0: scale `d = amax / 127`; codes are `x / d` rounded half away from zero.
pub(crate) fn q8_0(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q8_0) }, { block_values(Q8_0) }>(src, dst, |x, y| {
        let mut amax = 0.0f32;
        for &v in x.iter() {
            // ggml's MAX(a, b), which differs from `f32::max` only for NaN.
            let a = v.abs();
            amax = if amax > a { amax } else { a };
        }
        let d = amax / 127.0;
        let id = reciprocal(d);
        y[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (code, &v) in y[2..].iter_mut().zip(x.iter()) {
            *code = (v * id).round() as i8 as u8;
        }
    });
}

/// What a float is added to and taken from for its integer nearest to it, ties
/// to even, while its magnitude is below 2^22: 3 * 2^22, at which a float has
/// no bits behind the point.
const ROUNDER: f32 = 12_582_912.0;

/// ggml's `nearest_int`.
fn nearest_int(v: f32) -> i32 {
    ((v + ROUNDER).to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// ggml's `make_qkx2_quants`: the scale and the offset (returned as minus the
/// minimum, which is never positive) with which the codes 0 to `nmax` come
/// closest to `x`, the error of each value weighted by `weights`. It starts
/// from the range of the values and then tries `nstep + 1` scales around it,
/// each with the least-squares scale and offset for the codes it gives.
#[allow(clippy::too_many_arguments)]
fn make_qkx2<const N: usize>(
    nmax: i32,
    x: &[f32],
    weights: &[f32; N],
    codes: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    absolute: bool,
) -> (f32, f32) {
    let off = |diff: f32| if absolute { diff.abs() } else { diff * diff };
    let code = |iscale: f32, v: f32, min: f32| nearest_int(iscale * (v - min)).min(nmax).max(0);
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..N {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        codes.fill(0);
        return (0.0, -min);
    }
    let iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..N {
        let l = code(iscale, x[i], min);
        codes[i] = l as u8;
        let diff = scale * l as f32 + min - x[i];
        best_error += weights[i] * off(diff);
    }
    // ggml's loop reads the minimum it has found so far, and not the values'.
    for step in 0..=nstep {
        let iscale = (rmin + rdelta * step as f32 + nmax as f32) / (max - min);
        let mut tried = [0u8; N];
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..N {
            let l = code(iscale, x[i], min);
            tried[i] = l as u8;
            let (w, l) = (weights[i], l as f32);
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut error = 0.0f32;
            for i in 0..N {
                let diff = this_scale * f32::from(tried[i]) + this_min - x[i];
                error += weights[i] * off(diff);
            }
            if error < best_error {
                codes.copy_from_slice(&tried);
                best_error = error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// The largest of `values`, at least 0.
fn largest(values: &[f32]) -> f32 {
    let mut max = 0.0;
    for &v in values {
        if v > max {
            max = v;
        }
    }
    max
}

/// Q4_K: eight sub-blocks of 32 values, each with the scale and the offset of
/// [`make_qkx2`], the scales and offsets themselves in 6 bits; the codes are
/// taken anew against the scales as stored.
pub(crate) fn q4_k(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q4_K) }, { block_values(Q4_K) }>(src, dst, |x, y| {
        let mut codes = [0u8; 256];
        let (mut scales, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
        for j in 0..8 {
            let x = &x[32 * j..32 * j + 32];
            let mut sum_x2 = 0.0f32;
            for v in x {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 32.0).sqrt();
            let mut weights = [0.0f32; 32];
            for (w, v) in weights.iter_mut().zip(x) {
                *w = av_x + v.abs();
            }
            let codes = &mut codes[32 * j..32 * j + 32];
            (scales[j], mins[j]) = make_qkx2(15, x, &weights, codes, -1.0, 0.1, 20, false);
        }
        let (max_scale, max_min) = (largest(&scales), largest(&mins));
        let inverse = |max: f32| if max > 0.0 { 63.0 / max } else { 0.0 };
        let (inv_scale, inv_min) = (inverse(max_scale), inverse(max_min));
        let d = f32_to_f16(max_scale / 63.0);
        let dmin = f32_to_f16(max_min / 63.0);
        y[..2].copy_from_slice(&d.to_le_bytes());
        y[2..4].copy_from_slice(&dmin.to_le_bytes());
        let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
        for j in 0..8 {
            ls[j] = (nearest_int(inv_scale * scales[j]) as u8).min(63);
            lm[j] = (nearest_int(inv_min * mins[j]) as u8).min(63);
        }
        let packed = &mut y[4..16];
        for j in 0..4 {
            packed[j] = ls[j] | ((ls[j + 4] >> 4) << 6);
            packed[j + 4] = lm[j] | ((lm[j + 4] >> 4) << 6);
            packed[j + 8] = (ls[j + 4] & 0x0f) | ((lm[j + 4] & 0x0f) << 4);
        }
        for j in 0..8 {
            let d = f16_to_f32(d) * f32::from(ls[j]);
            if d == 0.0 {
                continue;
            }
            let dm = f16_to_f32(dmin) * f32::from(lm[j]);
            for i in 32 * j..32 * j + 32 {
                codes[i] = nearest_int((x[i] + dm) / d).min(15).max(0) as u8;
            }
        }
        for pair in 0..4 {
            for l in 0..32 {
                y[16 + 32 * pair + l] = codes[64 * pair + l] | (codes[64 * pair + 32 + l] << 4);
            }
        }
    });
}

/// Q2_K: sixteen sub-blocks of 16 values, each with the scale and the offset
/// of [`make_qkx2`], the scales and offsets themselves in 4 bits; the codes are
/// taken anew against the scales as stored.
pub(crate) fn q2_k(src: &[f32], dst: &mut [u8]) {
    encode_blocks::<{ block_bytes(Q2_K) }, { block_values(Q2_K) }>(src, dst, |x, y| {
        let mut codes = [0u8; 256];
        let (mut scales, mut mins) = ([0.0f32; 16], [0.0f32; 16]);
        for j in 0..16 {
            let x = &x[16 * j..16 * j + 16];
            let mut weights = [0.0f32; 16];
            for (w, v) in weights.iter_mut().zip(x) {
                *w = v.abs();
            }
            let codes = &mut codes[16 * j..16 * j + 16];
            (scales[j], mins[j]) = make_qkx2(3, x, &weights, codes, -0.5, 0.1, 15, true);
        }
        let (max_scale, max_min) = (largest(&scales), largest(&mins));
        let code = |values: &[f32; 16], max: f32, j: usize| {
            if max > 0.0 { nearest_int(15.0 / max * values[j]) as u8 } else { 0 }
        };
        for (j, packed) in y[..16].iter_mut().enumerate() {
            *packed = code(&scales, max_scale, j) | (code(&mins, max_min, j) << 4);
        }
        let of = |max: f32| f32_to_f16(if max > 0.0 { max / 15.0 } else { 0.0 });
        let (d, dmin) = (of(max_scale), of(max_min));
        y[80..82].copy_from_slice(&d.to_le_bytes());
        y[82..84].copy_from_slice(&dmin.to_le_bytes());
        for j in 0..16 {
            let d = f16_to_f32(d) * f32::from(y[j] & 0x0f);
            if d == 0.0 {
                continue;
            }
            let dm = f16_to_f32(dmin) * f32::from(y[j] >> 4);
            for i in 16 * j..16 * j + 16 {
                codes[i] = nearest_int((x[i] + dm) / d).min(3).max(0) as u8;
            }
        }
        for half in 0..2 {
            let codes = &codes[128 * half..128 * half + 128];
            for l in 0..32 {
                y[16 + 32 * half + l] = codes[l]
                    | (codes[l + 32] << 2)
                    | (codes[l + 64] << 4)
                    | (codes[l + 96] << 6);
            }
        }
    });
}

/// Q2_0 as Strata writes it (`q2_0` of `tools/mtp_pack.py`,
/// <https://github.com/Niko1221/Strata> at
/// 504b143342a9fe1aa8320a7b31e11f5c0ac265c3, MIT): of 17 scales from half the
/// largest magnitude, where the level +2 reaches it, to all of it the one with
/// the least squared error over the levels -1, 0, +1 and +2; the codes are then
/// taken against that scale as it is stored.
///
/// The sums are numpy's: eight at once, added up in pairs. An error that is
/// the same but for the order of its sum would choose another scale at a tie.
pub(crate) fn q2_0(src: &[f32], dst: &mut [u8]) {
    const N: usize = block_values(Q2_0);
    // The nearest integer, ties to even, and the level it is.
    let level = |v: f32| ((v + ROUNDER) - ROUNDER).clamp(-1.0, 2.0);
    encode_blocks::<{ block_bytes(Q2_0) }, N>(src, dst, |x, y| {
        let mut amax = 0.0f32;
        for v in x {
            amax = amax.max(v.abs());
        }
        let (mut best_error, mut best) = (f32::INFINITY, 0.0f32);
        for step in 0..17 {
            let d = amax * (0.5 + step as f32 / 32.0);
            let inv = reciprocal(d);
            let mut sums = [0.0f32; 8];
            for x in x.as_chunks::<8>().0 {
                for (sum, v) in sums.iter_mut().zip(x) {
                    let off = level(v * inv) * d - v;
                    *sum += off * off;
                }
            }
            let pair = |i: usize| sums[i] + sums[i + 1];
            let error = (pair(0) + pair(2)) + (pair(4) + pair(6));
            if error < best_error {
                (best_error, best) = (error, d);
            }
        }
        let stored = f32_to_f16(best);
        y[..2].copy_from_slice(&stored.to_le_bytes());
        let inv = reciprocal(f16_to_f32(stored));
        for (codes, x) in y[2..].iter_mut().zip(x.as_chunks::<4>().0) {
            let code = |i: usize| (level(x[i] * inv) + 1.0) as u8;
            *codes = code(0) | (code(1) << 2) | (code(2) << 4) | (code(3) << 6);
        }
    });
}
