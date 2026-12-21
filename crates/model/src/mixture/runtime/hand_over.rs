//! What a pass read layer by layer takes on each part (`pass.rs` runs the pass), as the host
//! measures it: the stage times that the choice of the hand-over from one device to the next
//! rests on.

use std::time::Duration;

/// The weight of what was measured before, kept for each new measurement of a layer: a part's
/// mean follows about the last 30 layers it ran.
const DECAY: f64 = 0.97;

/// A mean that forgets what was measured long ago.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Mean {
    sum: f64,
    weight: f64,
}

impl Mean {
    fn add(&mut self, value: f64) {
        self.sum = self.sum * DECAY + value;
        self.weight = self.weight * DECAY + 1.0;
    }

    fn get(&self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }
}

/// What a part's layers took in the passes read so far, per row of a layer, in nanoseconds
/// ([`Flow::observe_stage`](super::super::flow::Flow::observe_stage)).
#[derive(Clone, Copy, Debug, Default)]
pub(in super::super) struct StageCost {
    /// The time a layer took from its first micro-batch to the end of its last round, less
    /// what it waited for experts to arrive: the part's own compute.
    own: Mean,
    /// The time from the arrival of a layer's route record to the end of its rounds on the
    /// device, in layers that missed experts: what the bring of the layer's experts can hide
    /// behind.
    rounds: Mean,
}

impl StageCost {
    /// A layer of a group of `rows` rows took `layer`, of which the part waited `bring` for
    /// experts to arrive; `rounds` is the time of its rounds after the record, when it missed
    /// experts.
    pub(in super::super) fn observe(
        &mut self,
        rows: u32,
        layer: Duration,
        bring: Duration,
        rounds: Option<Duration>,
    ) {
        if rows == 0 {
            return;
        }
        let per_row = |time: Duration| time.as_secs_f64() * 1e9 / f64::from(rows);
        self.own.add(per_row(layer.saturating_sub(bring)));
        if let Some(rounds) = rounds {
            self.rounds.add(per_row(rounds));
        }
    }

    /// Nanoseconds a layer takes per row, once one was measured.
    pub(in super::super) fn own_per_row(&self) -> Option<f64> {
        self.own.get()
    }

    /// Nanoseconds a layer's rounds take per row, once a layer that missed experts was
    /// measured.
    pub(in super::super) fn rounds_per_row(&self) -> Option<f64> {
        self.rounds.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    /// A layer's own time is what it took less its wait for experts, per row; the rounds count
    /// only for layers that missed experts.
    #[test]
    fn a_stage_counts_a_layer_without_its_wait_for_experts() {
        let mut cost = StageCost::default();
        assert_eq!((cost.own_per_row(), cost.rounds_per_row()), (None, None));
        // 100 ms of which 20 waited for experts, over 8000 rows: 10 us a row.
        cost.observe(8000, 100 * MS, 20 * MS, Some(30 * MS));
        assert_eq!(cost.own_per_row().map(|n| n.round()), Some(10_000.0));
        assert_eq!(cost.rounds_per_row().map(|n| n.round()), Some(3750.0));
        // A layer that missed nothing leaves the rounds alone.
        cost.observe(8000, 100 * MS, Duration::ZERO, None);
        assert_eq!(cost.rounds_per_row().map(|n| n.round()), Some(3750.0));
        assert!(cost.own_per_row().is_some_and(|n| n > 10_000.0));
        // No rows measure nothing.
        let before = cost.own_per_row();
        cost.observe(0, 100 * MS, Duration::ZERO, None);
        assert_eq!(cost.own_per_row(), before);
    }

    /// The mean follows the machine: after many layers at another speed it is that speed.
    #[test]
    fn a_stage_follows_the_layers_it_ran_last() {
        let mut cost = StageCost::default();
        for _ in 0..50 {
            cost.observe(1000, 10 * MS, Duration::ZERO, None);
        }
        for _ in 0..400 {
            cost.observe(1000, 20 * MS, Duration::ZERO, None);
        }
        let own = cost.own_per_row().expect("measured");
        assert!((own - 20_000.0).abs() < 100.0, "the mean is {own}");
    }
}
