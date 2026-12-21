//! How a prompt read layer by layer on a split by layers goes from one device to the next
//! (`pass.rs` runs the pass).
//!
//! The pass's chunks can be handed over *group by group*: a device runs its layers for a
//! group (one chunk), hands the group's rows to the next device and goes on with the next
//! group, while the next device computes the group before. Or the pass is read *whole*: each
//! device runs every layer for all the pass's rows, and only then does the next. Groups hide
//! the next device's stage behind this one's, but every group brings the layer's experts
//! again. With the experts in VRAM and in RAM the extra brings are uploads that the layer's
//! own compute hides; with experts beyond RAM they are reads from the drive, which it does not
//! hide, and the pass was slower than read whole (measured 2026-12-21, `two-cards.md`).
//!
//! So the choice is made for each pass from what this machine measured, never from a
//! constant:
//!
//! - What each part's layers take ([`StageCost`], measured in every pass): the time of a layer
//!   per row, without what it waited for experts to arrive.
//! - What each layer waited for experts, with nothing else to run, in the last pass that was
//!   read whole ([`StageCost::wait`]): the cost of bringing the layer's experts as the tiers
//!   and the drive deliver them now, whatever they are (uploads from RAM, reads from the
//!   file). Each group of a pass in groups brings them again and waits as long: groups pay
//!   that wait once each, the whole pass once. A pass in groups measures nothing of it, so it
//!   stays the mark of the last pass read whole (a pass of one group, or one that was not
//!   handed over).
//!
//! A part's stage of a group is its layers' compute plus those waits. The pass is timed both
//! ways: whole, each part's stage for all the rows one after the other, and in groups, the
//! parts' stages of the groups as a pipeline ([`choose`]). It is handed over in groups only
//! when that is shorter. What is not measured yet is not guessed: the pass is read whole, as
//! without the hand-over. The first pass after a load is read whole for that reason, and it
//! is the coldest (the tiers are filling), so the choice that rests on it is the careful one.

use std::time::Duration;

use crate::mixture::misses::WideStats;

/// The weight of what was measured before, kept for each new measurement of a layer: a part's
/// mean follows about the last 30 layers it ran.
const DECAY: f64 = 0.97;

/// Whether the layers of a group of `rows` rows are measured, given the rows of a full chunk
/// (`chunk`): a group of a quarter of a chunk or more, the least the hand-over forms (a smaller
/// last chunk is merged into the one before). The layers of a few rows (a short prompt, or a
/// price measured at load) cost more a row, and tell nothing of a chunk's.
pub(in super::super) fn counts_for(rows: u32, chunk: u32) -> bool {
    u64::from(rows) * 4 >= u64::from(chunk)
}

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

/// What a part's layers took in the passes read so far, in nanoseconds
/// ([`Flow::observe_stage`](super::super::flow::Flow::observe_stage)).
#[derive(Clone, Debug, Default)]
pub(in super::super) struct StageCost {
    /// The time a layer took from its first micro-batch to the end of its last round, less
    /// what it waited for experts to arrive, per row: the part's own compute.
    own: Mean,
    /// Per layer of the part (counted from its first): the time it waited for experts to
    /// arrive with nothing else to run, in the passes read whole.
    waits: Vec<Mean>,
}

impl StageCost {
    /// Layer `at` of the part (counted from its first) took `layer` for a group of `rows`
    /// rows, and waited for what `stats` says: the part's own time is the layer's less its
    /// wait for experts to arrive. The wait counts where the group is the whole pass (`whole`):
    /// the groups of a pass handed over wait for what each of them brings again.
    pub(in super::super) fn observe(
        &mut self,
        at: usize,
        rows: u32,
        layer: Duration,
        stats: &WideStats,
        whole: bool,
    ) {
        if rows == 0 {
            return;
        }
        let per_row = |time: Duration| time.as_secs_f64() * 1e9 / f64::from(rows);
        self.own.add(per_row(layer.saturating_sub(stats.bring_wait)));
        if whole {
            if self.waits.len() <= at {
                self.waits.resize(at + 1, Mean::default());
            }
            self.waits[at].add(stats.bring_wait.as_secs_f64() * 1e9);
        }
    }

    /// Nanoseconds a layer takes per row, once one was measured.
    pub(in super::super) fn own_per_row(&self) -> Option<f64> {
        self.own.get()
    }

    /// Nanoseconds layer `at` of the part waited for its experts in a pass read whole, once
    /// one ran.
    pub(in super::super) fn wait(&self, at: usize) -> Option<f64> {
        self.waits.get(at)?.get()
    }
}

/// What the choice needs of one part: what its layers take, and what they wait for.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct PartLoad {
    /// Nanoseconds a layer takes per row of a group without waiting for experts, once measured.
    pub own: Option<f64>,
    /// For each layer of the part, the nanoseconds it waited for experts in the last pass read
    /// whole.
    pub waits: Vec<f64>,
}

impl PartLoad {
    /// The nanoseconds all the layers of the part wait for their experts in one stage.
    fn waited(&self) -> f64 {
        self.waits.iter().sum()
    }

    /// The nanoseconds of the part's stage of a group of `rows` rows: its layers' compute and
    /// their wait for experts; `None` before the layers were measured.
    fn stage(&self, rows: u32) -> Option<f64> {
        let own = self.own?;
        Some(own * f64::from(rows) * self.waits.len() as f64 + self.waited())
    }
}

/// How a pass is handed from part to part, and what that rests on.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct Choice {
    /// Group by group (else whole).
    pub groups: bool,
    /// The nanoseconds of the pass read whole and in groups, when they were timed.
    pub whole_ns: Option<f64>,
    pub groups_ns: Option<f64>,
    /// What decided: each part's stage of the first group and what its layers wait in it, in
    /// nanoseconds, or why nothing was timed.
    pub why: String,
}

impl Choice {
    /// Read whole, for want of what the choice needs.
    pub(in super::super) fn whole(why: impl Into<String>) -> Self {
        Self { groups: false, whole_ns: None, groups_ns: None, why: why.into() }
    }

    /// The way the options say, whatever the pass costs (for tests and measurements).
    pub(in super::super) fn forced(groups: bool) -> Self {
        Self { groups, whole_ns: None, groups_ns: None, why: "set by the options".into() }
    }

    /// The line the log says of the choice for a pass of `rows` rows in `n` groups.
    pub(in super::super) fn line(&self, rows: u32, n: usize) -> String {
        let how = if self.groups {
            "handed from device to device in groups"
        } else {
            "read whole by each device in turn"
        };
        let times = match (self.whole_ns, self.groups_ns) {
            (Some(whole), Some(groups)) => {
                format!(": {:.2} s in groups against {:.2} s whole", groups / 1e9, whole / 1e9)
            }
            _ => String::new(),
        };
        format!("a pass of {rows} rows ({n} groups) is {how}{times}; {}", self.why)
    }
}

/// How the pass of `groups` groups (their rows) is handed over, from what the `parts`, in the
/// order of the layers, take and wait: in groups, when the parts' stages of the groups as a
/// pipeline end sooner than each part running all the rows in turn.
pub(in super::super) fn choose(parts: &[PartLoad], groups: &[u32]) -> Choice {
    let rows: u32 = groups.iter().sum();
    let Some(first) = groups.iter().copied().max() else {
        return Choice::whole("the pass has no group");
    };
    let mut whole = 0.0;
    let mut notes = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let Some(stage) = part.stage(first) else {
            return Choice::whole(format!(
                "what the layers of device {index} take is not measured"
            ));
        };
        notes.push(format!(
            "device {index}: {:.0} ms a group of {first} rows ({:.1} us a row and layer), of \
             which its layers wait {:.0} ms for experts",
            stage / 1e6,
            part.own.unwrap_or(0.0) / 1e3,
            part.waited() / 1e6,
        ));
        whole += part.stage(rows).unwrap_or(stage);
    }
    // The pipeline: a part starts a group when it has finished the group before and the part
    // before has finished this group.
    let mut done = vec![0.0f64; parts.len()];
    for &group in groups {
        let mut ready = 0.0f64;
        for (index, part) in parts.iter().enumerate() {
            done[index] = done[index].max(ready) + part.stage(group).unwrap_or(0.0);
            ready = done[index];
        }
    }
    let by_groups = done.last().copied().unwrap_or(0.0);
    Choice {
        groups: by_groups < whole,
        whole_ns: Some(whole),
        groups_ns: Some(by_groups),
        why: notes.join("; "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    /// A layer's own time is what it took less its wait for experts, per row; its wait counts
    /// in a pass read whole.
    #[test]
    fn a_stage_counts_a_layer_without_its_wait_for_experts() {
        let mut cost = StageCost::default();
        assert_eq!((cost.own_per_row(), cost.wait(0)), (None, None));
        // 100 ms of which 20 waited for experts, over 8000 rows: 10 us a row.
        let waited = WideStats { bring_wait: 20 * MS, ..WideStats::default() };
        cost.observe(0, 8000, 100 * MS, &waited, true);
        assert_eq!(cost.own_per_row().map(|n| n.round()), Some(10_000.0));
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(20_000_000.0));
        assert_eq!(cost.wait(1), None);
        // No rows measure nothing.
        let before = cost.own_per_row();
        cost.observe(0, 0, 100 * MS, &WideStats::default(), true);
        assert_eq!(cost.own_per_row(), before);
    }

    /// What a layer waits for is the mean of the layer's own passes, not of the part's others;
    /// the groups of a pass handed over leave it alone but for the compute.
    #[test]
    fn a_stage_counts_what_each_layer_waited_in_the_passes_read_whole() {
        let mut cost = StageCost::default();
        for _ in 0..3 {
            for (at, wait) in [(0, 40), (1, 4)] {
                let waited = WideStats { bring_wait: wait * MS, ..WideStats::default() };
                cost.observe(at, 1000, 100 * MS, &waited, true);
            }
        }
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(40_000_000.0));
        assert_eq!(cost.wait(1).map(|n| n.round()), Some(4_000_000.0));
        // A group of a pass in groups waits for what it brings again: not what a whole pass
        // would wait.
        let again = WideStats { bring_wait: 90 * MS, ..WideStats::default() };
        cost.observe(0, 1000, 100 * MS, &again, false);
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(40_000_000.0));
        assert!(cost.own_per_row().is_some_and(|n| n < 100_000.0));
    }

    /// Only the layers of groups of a quarter of a chunk or more are measured.
    #[test]
    fn the_layers_of_a_few_rows_are_not_measured() {
        assert!(counts_for(8192, 8192) && counts_for(2048, 8192));
        assert!(!counts_for(2047, 8192) && !counts_for(564, 8192) && !counts_for(0, 8192));
    }

    /// The mean follows the machine: after many layers at another speed it is that speed.
    #[test]
    fn a_stage_follows_the_layers_it_ran_last() {
        let mut cost = StageCost::default();
        for _ in 0..50 {
            cost.observe(0, 1000, 10 * MS, &WideStats::default(), true);
        }
        for _ in 0..400 {
            cost.observe(0, 1000, 20 * MS, &WideStats::default(), true);
        }
        let own = cost.own_per_row().expect("measured");
        assert!((own - 20_000.0).abs() < 100.0, "the mean is {own}");
    }

    const MILLI: f64 = 1e6;

    /// The 35B on an RTX 4070 (36 layers, 8.9 us a row and layer) and an RTX 3060 (4 layers,
    /// 21 us), as measured on 2026-12-21; `wait` is what each of the first card's layers
    /// waited for its experts in a pass read whole.
    fn two_cards(wait: f64) -> [PartLoad; 2] {
        [
            PartLoad { own: Some(8900.0), waits: vec![wait; 36] },
            PartLoad { own: Some(21000.0), waits: vec![0.0; 4] },
        ]
    }

    /// Where the experts that the first card lacks come from RAM and its layers wait little
    /// (as with `--ram 26G`: 14.6 ms a layer), each group pays that again, and the overlap of
    /// the second card's stage still gains: 6.99 against 7.15 s for 16K rows, and more for
    /// more groups.
    #[test]
    fn groups_pay_where_the_layers_wait_little_for_their_experts() {
        let choice = choose(&two_cards(14.6 * MILLI), &[8192, 8192]);
        assert!(choice.groups, "{choice:?}");
        let (whole, groups) = (choice.whole_ns.unwrap() / 1e9, choice.groups_ns.unwrap() / 1e9);
        assert!((7.1..7.2).contains(&whole), "{whole}");
        assert!((6.9..7.0).contains(&groups), "{groups}");
        let choice = choose(&two_cards(14.6 * MILLI), &[8192; 4]);
        assert!(choice.groups && choice.groups_ns < choice.whole_ns, "{choice:?}");
    }

    /// Where the drive brings experts (as with `--ram 12G`: 46.8 ms a layer), each group
    /// waits that long again and the overlap does not pay for it: read whole, at any size.
    #[test]
    fn groups_lose_where_the_layers_wait_long_for_their_experts() {
        for groups in [vec![8192, 8192], vec![8192; 4], vec![8192, 8492]] {
            let choice = choose(&two_cards(46.8 * MILLI), &groups);
            assert!(!choice.groups, "{groups:?}: {choice:?}");
            assert!(choice.groups_ns > choice.whole_ns, "{groups:?}: {choice:?}");
        }
    }

    /// With nothing waited for a group costs nothing but the compute it overlaps: in groups.
    #[test]
    fn a_pass_with_no_wait_is_handed_over_in_groups() {
        let choice = choose(&two_cards(0.0), &[8192, 8192]);
        assert!(choice.groups && choice.groups_ns < choice.whole_ns, "{choice:?}");
    }

    /// Where what the layers take is not measured, the pass is read whole.
    #[test]
    fn what_is_not_measured_is_not_guessed() {
        let mut parts = two_cards(14.6 * MILLI);
        parts[1].own = None;
        let choice = choose(&parts, &[8192, 8192]);
        assert!(!choice.groups && choice.whole_ns.is_none(), "{choice:?}");
        assert!(choice.why.contains("device 1"), "{}", choice.why);
        assert!(!choose(&two_cards(0.0), &[]).groups);
    }

    /// Without waits the pipeline of equal groups takes the sum of the stages of the first
    /// group and one more of the longest stage for each group after it.
    #[test]
    fn the_pipeline_of_groups_takes_the_longest_stage_for_each_group_after_the_first() {
        let parts = [
            PartLoad { own: Some(1000.0), waits: vec![0.0; 10] },
            PartLoad { own: Some(3000.0), waits: vec![0.0; 5] },
            PartLoad { own: Some(1000.0), waits: vec![0.0; 10] },
        ];
        let choice = choose(&parts, &[100; 5]);
        // Stages of a group: 1.0 ms, 1.5 ms and 1.0 ms.
        let stage = |p: &PartLoad| p.stage(100).unwrap();
        let longest = parts.iter().map(stage).fold(0.0, f64::max);
        let expected = parts.iter().map(stage).sum::<f64>() + 4.0 * longest;
        assert!((choice.groups_ns.unwrap() - expected).abs() < 1.0, "{choice:?} {expected}");
        assert!(choice.groups, "{choice:?}");
    }

    /// The log line says how the pass is read and what decided it.
    #[test]
    fn the_line_says_what_the_choice_rests_on() {
        let line = choose(&two_cards(46.8 * MILLI), &[8192, 8192]).line(16384, 2);
        assert!(line.contains("a pass of 16384 rows (2 groups) is read whole"), "{line}");
        assert!(line.contains("in groups against") && line.contains("device 0"), "{line}");
        let line = choose(&two_cards(14.6 * MILLI), &[8192, 8192]).line(16384, 2);
        assert!(line.contains("handed from device to device in groups"), "{line}");
        let line = Choice::whole("layer 3 has not run a pass read whole yet").line(100, 2);
        assert!(line.contains("is read whole") && line.contains("layer 3 has not run"), "{line}");
    }
}
