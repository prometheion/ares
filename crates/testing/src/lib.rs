//! What the tests of the crates share, so that the CUDA and the Vulkan kernels
//! are held to one standard and the synthetic model files need no higher
//! crate: a generator with a fixed sequence ([`Rng`]), weight blocks of every
//! type ([`blocks`]), the CPU emulation of a weight product against which a
//! kernel's result is measured ([`matvec`]), the scores and picks of an indexer
//! ([`indexer`]), the comparison of two runs of a
//! request by their picks ([`picks`]), the synthetic `qwen35` file
//! ([`synthetic`]), temporary directories ([`temp`]), the exact GELU the
//! towers' references and kernel tests share ([`gelu_erf`]) and the host's twins of the
//! pixtral tower's row kernels ([`tower`]). Nothing here opens
//! a device; the tests' own `common` modules open their backend's and copy
//! values to and from it.

pub mod blocks;
pub mod indexer;
pub mod matvec;
pub mod picks;
pub mod synthetic;
pub mod temp;
pub mod tower;

/// The error function in `f64`, within a few units of the last place: the series
/// `erf(x) = 2 / sqrt(pi) e^(-x^2) sum_n 2^n x^(2n+1) / (1 3 5 ... (2n+1))`, whose terms are
/// all of one sign (no cancellation), to where they no longer count; beyond 6, where erf is 1
/// to the precision of `f64`, the sign of `x`. (Rust's `f64::erf` is not stable.)
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    if a >= 6.0 {
        return x.signum();
    }
    let (mut term, mut sum, mut n) = (a, a, 0u32);
    loop {
        term *= 2.0 * a * a / f64::from(2 * n + 3);
        sum += term;
        n += 1;
        if term <= sum * 1e-17 {
            break;
        }
    }
    let value = 2.0 / std::f64::consts::PI.sqrt() * (-a * a).exp() * sum;
    value.min(1.0).copysign(x)
}

/// The exact GELU, `0.5 x (1 + erf(x / sqrt 2))`, in `f64` (llama.cpp's `gelu_erf`).
pub fn gelu_erf(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))
}

/// A small generator with a fixed sequence (xorshift), so that failures reproduce.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    /// The next number of the sequence. A generator here is not an iterator: the tests draw
    /// from it in many forms.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// A value of a normal distribution (Box-Muller), occasionally an outlier: real
    /// activations have a few much larger values per row.
    pub fn activation(&mut self) -> f32 {
        let u1 = (self.unit() + 1.0) * 0.5 + 1e-7;
        let u2 = self.unit();
        let normal = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::PI * u2).cos();
        if self.next().is_multiple_of(400) { normal * 30.0 } else { normal }
    }

    /// A value of a normal distribution (Box-Muller), without outliers: the data of the
    /// benches.
    pub fn normal(&mut self) -> f32 {
        let unit = |r: &mut Self| (r.next() >> 40) as f32 / (1u64 << 24) as f32;
        let (u1, u2) = (unit(self) + 1e-7, unit(self));
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// A number below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// `n` values in [-scale, scale).
    pub fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

#[cfg(test)]
mod tests {
    /// The error function at values of C's `erf` (Python's `math.erf`, correctly rounded at
    /// these): odd, 0 at 0, near 1 at 6.
    #[test]
    fn erf_is_the_error_function() {
        for (x, expect) in [
            (0.0, 0.0),
            (0.1, 0.1124629160182849),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (5.0, 0.9999999999984626),
        ] {
            let got = super::erf(x);
            assert!((got - expect).abs() <= 4.0 * f64::EPSILON * expect.max(1e-300), "{x}: {got}");
            assert_eq!(super::erf(-x), -got);
        }
        assert_eq!(super::erf(7.0), 1.0);
        // On the negative side `1 + erf` cancels: a few units of erf's last place become a
        // relative 4e-14 at -3, which the `f32` a reference rounds it to does not see.
        for (x, expect) in [(1.0, 0.8413447460685429), (-3.0, -0.004049694094890284)] {
            let got = super::gelu_erf(x);
            assert!((got - expect).abs() <= 1e-13 * f64::abs(expect), "{x}: {got}");
        }
    }

    use super::*;

    #[test]
    fn the_sequence_is_fixed_and_the_units_stay_in_range() {
        let (mut a, mut b) = (Rng(7), Rng(7));
        let first: Vec<u64> = (0..4).map(|_| a.next()).collect();
        assert_eq!(first, (0..4).map(|_| b.next()).collect::<Vec<_>>());
        assert!((0..10_000).map(|_| a.unit()).all(|v| (-1.0..1.0).contains(&v)));
        assert!((0..10_000).all(|_| a.below(13) < 13));
    }
}
