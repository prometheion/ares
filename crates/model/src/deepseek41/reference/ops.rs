//! The operations of the `deepseek41` forward pass that are particular to it:
//! the activation roundings the model's reference simulates, the yarn rotary
//! frequencies and the hyper-connection helpers.

pub use crate::reference::{matmul, rms_norm, rms_scale, silu, softplus};

/// Rounds an `f32` to the nearest `bfloat16` value, ties to even.
pub fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    f32::from_bits(rounded & 0xffff_0000)
}

/// Rounds a value to the finite grid of `float8_e4m3fn` (no infinities,
/// saturating at 448), ties to even.
pub fn e4m3_round(x: f32) -> f32 {
    let x = f64::from(x).clamp(-448.0, 448.0);
    if x == 0.0 {
        return x as f32;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    // Smallest normal is 2^-6; subnormals have a step of 2^-9.
    if a < 2f64.powi(-6) {
        let q = (a * 512.0).round_ties_even().clamp(0.0, 8.0);
        return (sign * q * 2f64.powi(-9)) as f32;
    }
    let mut exp = a.log2().floor() as i32;
    let scaled = a * 2f64.powi(3 - exp);
    let mut m = scaled.round_ties_even() as i32;
    if m == 16 {
        exp += 1;
        m = 8;
    }
    if exp > 8 {
        return (sign * 448.0) as f32;
    }
    if exp == 8 && m > 14 {
        m = 14;
    }
    let value = f64::from(m) / 8.0 * 2f64.powi(exp);
    (sign * value) as f32
}

/// `fp8_round(..., block)` of the reference: every group of `block` values
/// gets a power-of-two scale and E4M3 values.
pub fn fp8_round(values: &mut [f32], block: usize) {
    assert!(block > 0 && values.len().is_multiple_of(block), "values must be whole blocks");
    for group in values.chunks_exact_mut(block) {
        let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-4);
        let scale = 2f64.powf((amax / 448.0).log2().ceil());
        for v in group {
            let scaled = (f64::from(*v) / scale).clamp(-448.0, 448.0) as f32;
            *v = (f64::from(e4m3_round(scaled)) * scale) as f32;
        }
    }
}

/// Rounds a value to the E2M1 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with the
/// sign of `x`, ties to the even mantissa.
pub fn e2m1_round(x: f64) -> f64 {
    const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a >= 6.0 {
        return sign * 6.0;
    }
    // The interval [GRID[lo], GRID[lo + 1]] that holds a.
    let mut lo = 0usize;
    while lo + 1 < GRID.len() - 1 && GRID[lo + 1] <= a {
        lo += 1;
    }
    let dlo = a - GRID[lo];
    let dhi = GRID[lo + 1] - a;
    let take_hi = if dhi < dlo {
        true
    } else if dhi > dlo {
        false
    } else {
        // Ties go to the even mantissa: the lower index at even `lo`.
        lo & 1 == 1
    };
    sign * if take_hi { GRID[lo + 1] } else { GRID[lo] }
}

/// `fp4_round(..., block, e4m3_scale)` of the reference: every group of
/// `block` values gets a scale (power-of-two for E8M0 or an E4M3 value) and
/// E2M1 values.
pub fn fp4_round(values: &mut [f32], block: usize, e4m3_scale: bool) {
    assert!(block > 0 && values.len().is_multiple_of(block), "values must be whole blocks");
    for group in values.chunks_exact_mut(block) {
        let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        let scale = if e4m3_scale {
            let amax = amax.max(6.0 * 2f64.powi(-9));
            f64::from(e4m3_round((amax / 6.0) as f32))
        } else {
            let amax = amax.max(6.0 * 2f64.powi(-126));
            2f64.powf((amax / 6.0).log2().ceil())
        };
        for v in group {
            let q = (f64::from(*v) / scale).clamp(-6.0, 6.0);
            *v = (e2m1_round(q) * scale) as f32;
        }
    }
}

/// The frequencies `1 / base^(2 i / dim)` of the rotary embedding, with the
/// yarn correction when `original_context` is non-zero. `dim / 2` values.
pub fn rope_frequencies(
    dim: usize,
    original_context: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let mut freqs: Vec<f64> =
        (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_context > 0 {
        let corr = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

/// Rotates `x` (the last `2 * freqs.len()` values of a head) by the adjacent
/// pairs at position `pos`. `inverse` conjugates the rotation.
pub fn rope(x: &mut [f32], freqs: &[f64], pos: usize, inverse: bool) {
    assert_eq!(x.len(), 2 * freqs.len(), "x must be one head's rotated pairs");
    let sign = if inverse { -1.0 } else { 1.0 };
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos as f64 * freq * sign;
        let (sin, cos) = angle.sin_cos();
        let x0 = f64::from(x[2 * i]);
        let x1 = f64::from(x[2 * i + 1]);
        x[2 * i] = (x0 * cos - x1 * sin) as f32;
        x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
    }
}

/// A row through its RMS norm with a weight: `x * rms_scale(x) * w`.
pub fn rms_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    rms_norm(x, weight, eps, &mut out);
    out
}

/// `sum_i a[i] * b[i]` in `f64`.
pub fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        sum += f64::from(x) * f64::from(y);
    }
    sum
}

pub fn silu_f32(x: f32) -> f32 {
    silu(f64::from(x)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_ties_to_even() {
        let one = 1.0f32.to_bits();
        assert_eq!(bf16_round(1.0).to_bits(), one);
        let next = f32::from_bits(0x3f80_8000); // halfway between 1 and the next bf16
        assert_eq!(bf16_round(next), 1.0);
        let odd = f32::from_bits(0x3f81_8000);
        assert_eq!(bf16_round(odd).to_bits(), 0x3f82_0000);
    }

    #[test]
    fn e4m3_covers_the_grid_and_saturates() {
        assert_eq!(e4m3_round(1.0), 1.0);
        assert_eq!(e4m3_round(1.125), 1.125);
        assert_eq!(e4m3_round(0.001953125 / 2.0), 0.0);
        assert_eq!(e4m3_round(1000.0), 448.0);
        assert_eq!(e4m3_round(-448.0), -448.0);
    }

    #[test]
    fn fp4_ties_go_to_the_even_mantissa() {
        assert_eq!(e2m1_round(0.25), 0.0);
        assert_eq!(e2m1_round(0.75), 1.0);
        assert_eq!(e2m1_round(1.25), 1.0);
        assert_eq!(e2m1_round(1.75), 2.0);
        assert_eq!(e2m1_round(-1.75), -2.0);
    }

    #[test]
    fn rope_rotates_adjacent_pairs() {
        let freqs = rope_frequencies(4, 0, 10000.0, 1.0, 32.0, 1.0);
        let mut x = [1.0f32, 0.0, 0.0, 1.0];
        rope(&mut x, &freqs, 1, false);
        assert!((x[0] - freqs[0].cos() as f32).abs() < 1e-6);
        assert!((x[1] - freqs[0].sin() as f32).abs() < 1e-6);
        assert!((x[2] + freqs[1].sin() as f32).abs() < 1e-6);
    }
}
