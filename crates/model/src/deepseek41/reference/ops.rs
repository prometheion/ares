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
