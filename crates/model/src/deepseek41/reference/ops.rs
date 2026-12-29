//! The rotary positioning and the activation rounding of the `deepseek41`
//! reference.

/// The frequencies `1 / base^(2 i / dim)` of the rotary embedding, with the
/// YaRN correction when `original_context` is non-zero. `dim / 2` values.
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
        let corrected = |rotations: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected(beta_fast).floor().max(0.0);
        let high = corrected(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

/// Rotates `x`, the last `2 * freqs.len()` values of a head, by the adjacent
/// pairs at position `pos`. `inverse` conjugates the rotation.
pub fn rope_apply(x: &mut [f32], freqs: &[f64], pos: usize, inverse: bool) {
    assert_eq!(x.len(), 2 * freqs.len(), "x must be one head's rotated pairs");
    let sign = if inverse { -1.0 } else { 1.0 };
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos as f64 * freq * sign;
        let (sin, cos) = angle.sin_cos();
        let (x0, x1) = (f64::from(x[2 * i]), f64::from(x[2 * i + 1]));
        x[2 * i] = (x0 * cos - x1 * sin) as f32;
        x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
    }
}

/// Rounds to the finite E4M3 grid (saturating at 448), ties to even.
fn e4m3_round(x: f64) -> f64 {
    let x = x.clamp(-448.0, 448.0);
    if x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a < 2f64.powi(-6) {
        let q = (a * 512.0).round_ties_even().clamp(0.0, 8.0);
        return sign * q * 2f64.powi(-9);
    }
    let mut exp = a.log2().floor() as i32;
    let mut m = (a * 2f64.powi(3 - exp)).round_ties_even() as i32;
    if m == 16 {
        exp += 1;
        m = 8;
    }
    if exp > 8 {
        return sign * 448.0;
    }
    if exp == 8 && m > 14 {
        m = 14;
    }
    sign * (f64::from(m) / 8.0) * 2f64.powi(exp)
}

/// Rounds to the E2M1 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, ties to the even code.
fn e2m1_round(x: f64) -> f64 {
    const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a >= 6.0 {
        return sign * 6.0;
    }
    let mut lo = 0usize;
    while lo + 2 < GRID.len() && GRID[lo + 1] <= a {
        lo += 1;
    }
    let (d_lo, d_hi) = (a - GRID[lo], GRID[lo + 1] - a);
    let take_hi = if d_hi < d_lo {
        true
    } else if d_hi > d_lo {
        false
    } else {
        lo % 2 == 1
    };
    sign * if take_hi { GRID[lo + 1] } else { GRID[lo] }
}

/// `2^ceil(log2(amax / max))` as an `f32` value, computed from the bits of
/// the `f32` quotient.
fn power_of_two_ceil(amax: f32, max: f32) -> f64 {
    let ratio = amax / max;
    assert!(ratio > 0.0 && ratio.is_finite(), "amax {amax} must be positive and finite");
    let bits = ratio.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    let e = exp - 127 + i32::from(mant != 0);
    let out = ((e + 127).clamp(1, 254) as u32) << 23;
    f64::from(f32::from_bits(out))
}

/// `round8` of section 3.2: every group of 32 values gets one power-of-two
/// scale, `2^ceil(log2(max|x| / 448))` with `max|x|` at least `1e-4`, and
/// E4M3 values. A trailing group shorter than 32 values is rounded as one
/// group of its own. The stored values are the dequantized `f32` values.
pub fn round8(values: &mut [f32]) {
    for group in values.chunks_mut(32) {
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let scale = power_of_two_ceil(amax, 448.0);
        for v in group {
            let q = (f64::from(*v) / scale).clamp(-448.0, 448.0);
            *v = (e4m3_round(q) * scale) as f32;
        }
    }
}

/// `round4` of section 3.3: every group of 16 values gets an E4M3 scale
/// `max(max|x|, 6 * 2^-9) / 6` and E2M1 values. A trailing group shorter
/// than 16 values is rounded as one group of its own.
pub fn round4(values: &mut [f32]) {
    for group in values.chunks_mut(16) {
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(6.0 * 2f32.powi(-9));
        let scale = e4m3_round(f64::from(amax / 6.0));
        for v in group {
            let q = e2m1_round((f64::from(*v) / scale).clamp(-6.0, 6.0));
            *v = (q * scale) as f32;
        }
    }
}

/// `round4p` of section 3.3 and 3.4: every group of 32 values gets a
/// power-of-two scale `2^ceil(log2(max(max|x|, 6 * 2^-126) / 6))` and E2M1
/// values. A trailing group shorter than 32 values is rounded as one group of
/// its own.
pub fn round4p(values: &mut [f32]) {
    for group in values.chunks_mut(32) {
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(6.0 * 2f32.powi(-126));
        let scale = power_of_two_ceil(amax, 6.0);
        for v in group {
            let q = e2m1_round((f64::from(*v) / scale).clamp(-6.0, 6.0));
            *v = (q * scale) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e4m3_value(bits: u16) -> Option<f64> {
        let sign = if bits >> 7 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 3) & 0xF) as i32;
        let mant = (bits & 0x7) as f64;
        if exp == 15 && mant == 7.0 {
            return None;
        }
        Some(if exp == 0 {
            sign * mant * 2f64.powi(-9)
        } else {
            sign * (1.0 + mant / 8.0) * 2f64.powi(exp - 7)
        })
    }

    #[test]
    fn every_finite_e4m3_code_survives_round8() {
        let mut count = 0;
        for bits in 0..256u16 {
            let Some(value) = e4m3_value(bits) else { continue };
            count += 1;
            let mut block = [0.0f32; 32];
            block[0] = 448.0;
            block[1] = value as f32;
            round8(&mut block);
            assert_eq!(block[1].to_bits(), (value as f32).to_bits(), "bits {bits:#x}");
        }
        assert_eq!(count, 254);
        // Ties go to the even mantissa and large values saturate.
        let mut ties = [0.0f32; 32];
        ties[0] = 448.0;
        ties[1] = 1.0625; // 1.0 (even mantissa 0)
        ties[2] = 1.1875; // 1.25 (even mantissa 2)
        ties[3] = -1.0625;
        round8(&mut ties);
        assert_eq!(ties[1], 1.0);
        assert_eq!(ties[2], 1.25);
        assert_eq!(ties[3], -1.0);
    }

    #[test]
    fn every_e2m1_code_survives_round4_and_round4p() {
        let grid = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for sign in [1.0f32, -1.0] {
            for &mag in &grid {
                let value = sign * mag;
                let mut block = [0.0f32; 16];
                block[0] = 6.0;
                block[1] = value;
                round4(&mut block);
                assert_eq!(block[1], value, "round4 value {value}");

                let mut block = [0.0f32; 32];
                block[0] = 6.0;
                block[1] = value;
                round4p(&mut block);
                assert_eq!(block[1], value, "round4p value {value}");
            }
        }
        // Every E4M3 scale code of round4 is kept.
        for bits in 0..256u16 {
            let Some(scale) = e4m3_value(bits) else { continue };
            if scale <= 0.0 {
                continue;
            }
            let mut block = [0.0f32; 16];
            block[0] = (6.0 * scale) as f32;
            round4(&mut block);
            let want = (6.0 * scale) as f32;
            assert!((block[0] - want).abs() <= want.abs() * 1e-6, "{scale}: {}", block[0]);
        }
        // Ties go to the even code.
        let mut ties = [0.0f32; 16];
        ties[..8].copy_from_slice(&[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]);
        round4(&mut ties);
        assert_eq!(&ties[..8], &[6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]);
    }
}
