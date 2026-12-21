//! What the tests of the crates share, so that the CUDA and the Vulkan kernels
//! are held to one standard and the synthetic model files need no higher
//! crate: a generator with a fixed sequence ([`Rng`]), weight blocks of every
//! type ([`blocks`]), the CPU emulation of a weight product against which a
//! kernel's result is measured ([`matvec`]), the comparison of two runs of a
//! request by their picks ([`picks`]), the synthetic `qwen35` file
//! ([`synthetic`]) and temporary directories ([`temp`]). Nothing here opens a
//! device; the tests' own `common` modules open their backend's and copy values
//! to and from it.

pub mod blocks;
pub mod matvec;
pub mod picks;
pub mod synthetic;
pub mod temp;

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
