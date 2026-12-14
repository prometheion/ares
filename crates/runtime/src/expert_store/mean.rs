//! The running means of the expert store: one rule for every time and count it follows.
//!
//! The store follows what it measures as it runs: the time of a CPU job by its size and
//! types and of an upload (`hybrid.rs`), the time of a step and the uploads it waited for
//! (`hybrid.rs`), the time of a step and the bytes of its demand reads, which size the
//! reads ahead of the routers (`ahead.rs`), and the time a demand read takes (`mod.rs`), which
//! prices a wait for the drive. Until 2026-12-14 these were three means of different
//! weights: one that counted its first samples fully and later ones a tenth, one that took its
//! first sample whole and every later one a tenth, and one that started from a guess of 3 ms
//! and moved a tenth towards each sample, so that its first ten demand reads were priced
//! mostly by the guess. Now all of them are a [`Mean`]: the first samples count fully (the
//! n-th weighs 1/n, a plain average), and from the tenth on each counts a tenth, so the mean
//! follows a change within some ten samples. A guess stands only until the first sample.

/// A running mean that follows what it measures: a plain average of its first ten samples,
/// then each sample weighs a tenth.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mean {
    value: f64,
    samples: u32,
}

impl Mean {
    /// From the tenth sample on, each weighs this much.
    const LATER: f64 = 0.1;

    /// Adds a sample: the n-th weighs 1/n, at least [`Mean::LATER`].
    pub(super) fn add(&mut self, sample: f64) {
        self.samples = self.samples.saturating_add(1);
        let weight = (1.0 / f64::from(self.samples)).max(Self::LATER);
        self.value += weight * (sample - self.value);
    }

    /// The mean, once there is a sample.
    pub(super) fn get(&self) -> Option<f64> {
        (self.samples > 0).then_some(self.value)
    }

    /// The mean, or `guess` before the first sample.
    pub(super) fn or(&self, guess: f64) -> f64 {
        self.get().unwrap_or(guess)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_samples_are_averaged_and_later_ones_weigh_a_tenth() {
        let mut mean = Mean::default();
        assert_eq!(mean.get(), None);
        assert_eq!(mean.or(3.0), 3.0);
        // A guess stands only until the first sample, which counts fully.
        mean.add(10.0);
        assert_eq!(mean.or(3.0), 10.0);
        for sample in [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0] {
            mean.add(sample);
        }
        // The plain average of the first ten.
        assert!((mean.get().unwrap() - 55.0).abs() < 1e-9);
        // The eleventh weighs a tenth.
        mean.add(155.0);
        assert!((mean.get().unwrap() - 65.0).abs() < 1e-9);
    }
}
