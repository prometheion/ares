//! The CPU emulation of a weight product with quantized activations, and how far a kernel's
//! result is from it and from the exact product.
//!
//! The decode kernels multiply a quantized weight matrix with activations quantized to int8
//! (`ares_quant::act`), so a result is held to two references:
//!
//! - *the kernel computes what it says* (tight): the exact weights (`ares_quant::dequantize`)
//!   times the dequantized activations, the same arithmetic as the quantizing kernel, up to
//!   the f32 rounding of the sums;
//! - *quantizing the activations costs little* (loose): the exact weights times the
//!   activations as they are.

use ares_core::GgmlType;
use ares_quant::act;

use crate::blocks::is_float;

/// How far a kernel's result is from the two references.
#[derive(Clone, Debug)]
pub struct Deviation {
    /// Largest `|have - emulation| / sum of |w x^|` over the outputs: rounding of the f32
    /// sums only. Infinite where an output is not a number (one the kernel left unwritten).
    pub tight: f64,
    /// `rms(have - exact) / rms(exact)` and `max|have - exact| / max|exact|`, with `exact` the
    /// product of the weights with the unquantized activations: the cost of quantizing the
    /// activations.
    pub loose_rms: f64,
    pub loose_max: f64,
    /// `rms(have - exact)` over the typical size of a sum of this kind, `sqrt(sum of (w x)^2)`
    /// per output. The two above are relative to the outputs, which for a handful of random
    /// sums can be small by chance; this one is stable and is what the tests assert on.
    pub loose_scaled: f64,
}

impl Deviation {
    /// The numbers in one line, for the log of a run.
    pub fn describe(&self) -> String {
        format!(
            "vs the emulation {:.1e} of the magnitude; vs the f32 product: rms {:.3}%, max {:.3}%, {:.3}% of a sum's size",
            self.tight,
            self.loose_rms * 100.0,
            self.loose_max * 100.0,
            self.loose_scaled * 100.0
        )
    }
}

/// How far `have` (`n_batch` rows of `n_out` outputs) is from the two references for the
/// weights `w` (`n_out` rows of `n_in` values of `ty`) and the activations `x` (`n_batch`
/// rows). The float types take any row length; their activations are not quantized.
pub fn deviation(
    ty: GgmlType,
    w: &[u8],
    x: &[f32],
    n_in: usize,
    n_out: usize,
    n_batch: usize,
    have: &[f32],
) -> Deviation {
    assert_eq!(x.len(), n_in * n_batch);
    assert_eq!(have.len(), n_out * n_batch);
    let mut weights = vec![0f32; n_in * n_out];
    ares_quant::dequantize(ty, w, &mut weights).unwrap();
    let mut worst_tight = 0f64;
    let (mut err2, mut ref2, mut err_max, mut ref_max, mut scale2) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for b in 0..n_batch {
        let xb = &x[b * n_in..][..n_in];
        let groups: Vec<act::Group> =
            if is_float(ty) { Vec::new() } else { act::groups(xb).collect() };
        for r in 0..n_out {
            let row = &weights[r * n_in..][..n_in];
            let (mut emulated, mut magnitude, mut exact, mut squares) = (0f64, 0f64, 0f64, 0f64);
            for (k, weight) in row.iter().enumerate() {
                let w = f64::from(*weight);
                // The float types multiply the activations as they are.
                let xq = if is_float(ty) {
                    f64::from(xb[k])
                } else {
                    let group = &groups[k / act::GROUP];
                    f64::from(group.d) * f64::from(group.codes[k % act::GROUP])
                };
                emulated += w * xq;
                magnitude += (w * xq).abs();
                exact += w * f64::from(xb[k]);
                squares += (w * f64::from(xb[k])).powi(2);
            }
            let h = f64::from(have[b * n_out + r]);
            let off = (h - emulated).abs() / magnitude.max(1e-30);
            worst_tight = worst_tight.max(if off.is_nan() { f64::INFINITY } else { off });
            err2 += (h - exact).powi(2);
            ref2 += exact.powi(2);
            scale2 += squares;
            err_max = err_max.max((h - exact).abs());
            ref_max = ref_max.max(exact.abs());
        }
    }
    let n = (n_batch * n_out) as f64;
    Deviation {
        tight: worst_tight,
        loose_rms: (err2 / n).sqrt() / (ref2 / n).sqrt().max(1e-30),
        loose_max: err_max / ref_max.max(1e-30),
        loose_scaled: (err2 / n).sqrt() / (scale2 / n).sqrt().max(1e-30),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use crate::blocks::random_blocks;

    /// The emulation of every product computed on the CPU in f32 is tight, and an output that
    /// is not a number fails it.
    #[test]
    fn the_emulation_itself_is_tight_and_an_unwritten_output_fails_it() {
        let mut rng = Rng(0x00c0_ffee);
        let (ty, n_in, n_out, n_batch) = (GgmlType::Q8_0, 64, 3, 2);
        let w = random_blocks(&mut rng, ty, n_in / 32 * n_out);
        let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
        let mut weights = vec![0f32; n_in * n_out];
        ares_quant::dequantize(ty, &w, &mut weights).unwrap();
        let mut have = Vec::new();
        for xb in x.chunks(n_in) {
            let groups: Vec<act::Group> = act::groups(xb).collect();
            for row in weights.chunks(n_in) {
                let sum: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(k, w)| {
                        let g = &groups[k / act::GROUP];
                        f64::from(*w) * f64::from(g.d) * f64::from(g.codes[k % act::GROUP])
                    })
                    .sum();
                have.push(sum as f32);
            }
        }
        let dev = deviation(ty, &w, &x, n_in, n_out, n_batch, &have);
        assert!(dev.tight < 1e-6, "{}", dev.describe());
        have[4] = f32::NAN;
        assert!(deviation(ty, &w, &x, n_in, n_out, n_batch, &have).tight.is_infinite());
    }
}
