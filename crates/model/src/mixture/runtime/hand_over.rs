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
//!   read whole ([`StageCost`]): the cost of bringing the layer's experts as the tiers and the
//!   drive deliver them now, whatever they are (uploads from RAM, reads from the file). It is
//!   the last pass's own value, not a mean: the tiers change from one pass to the next (the
//!   first pass after a load is the coldest, and the RAM tier is elastic), and a mean over many
//!   passes would hold on to what they were.
//! - What each group of a pass handed over waited, in the last such pass: each group brings
//!   the layer's experts again and measures what that costs (the groups of the pass before
//!   say it). A pass in groups keeps the choice honest this way: when the tiers shrink, the
//!   groups wait longer and the next pass is read whole. Where the last pass was read whole,
//!   a group is taken to wait as long as the whole pass did.
//!
//! A part's stage of a group is its layers' compute plus those waits. The pass is timed both
//! ways: whole, each part's stage for all the rows one after the other, and in groups, the
//! parts' stages of the groups as a pipeline ([`choose`]). It is handed over in groups only
//! when that is shorter. What is not measured yet is not guessed: the pass is read whole, as
//! without the hand-over. The first pass after a load is read whole for that reason, and it is
//! the coldest (the tiers are filling), so the pass after it is decided on a careful number.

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

/// What one layer waited for its experts, with nothing else to run, in nanoseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct LayerWait {
    /// In the last pass read whole.
    whole: Option<f64>,
    /// For a group of the last pass handed over in groups.
    group: Option<f64>,
    /// The last measure is a group's.
    latest_is_group: bool,
}

/// What a part's layers took in the passes read so far, in nanoseconds
/// ([`Flow::observe_stage`](super::super::flow::Flow::observe_stage)).
#[derive(Clone, Debug, Default)]
pub(in super::super) struct StageCost {
    /// The time a layer took from its first micro-batch to the end of its last round, less
    /// what it waited for experts to arrive, per row: the part's own compute (a mean).
    own: Mean,
    /// Per layer of the part (counted from its first): the wait for experts to arrive, as the
    /// last pass read whole and the last pass in groups measured it (the last value, not a
    /// mean: the tiers change from pass to pass).
    waits: Vec<LayerWait>,
}

impl StageCost {
    /// Layer `at` of the part (counted from its first) took `layer` for a group of `rows`
    /// rows, and waited for what `stats` says: the part's own time is the layer's less its
    /// wait for experts to arrive. The wait is kept as the whole pass's where the group is the
    /// whole pass (`whole`), else as a group's.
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
        if self.waits.len() <= at {
            self.waits.resize(at + 1, LayerWait::default());
        }
        let wait = stats.bring_wait.as_secs_f64() * 1e9;
        let layer = &mut self.waits[at];
        if whole {
            layer.whole = Some(wait);
            layer.latest_is_group = false;
        } else {
            layer.group = Some(wait);
            layer.latest_is_group = true;
        }
    }

    /// Nanoseconds a layer takes per row, once one was measured.
    pub(in super::super) fn own_per_row(&self) -> Option<f64> {
        self.own.get()
    }

    /// Nanoseconds layer `at` of the part waited for its experts in the last pass read whole,
    /// once one ran.
    pub(in super::super) fn wait(&self, at: usize) -> Option<f64> {
        self.waits.get(at)?.whole
    }

    /// Nanoseconds layer `at` of the part waited for its experts in a group of the last pass
    /// handed over in groups, once one ran.
    pub(in super::super) fn group_wait(&self, at: usize) -> Option<f64> {
        self.waits.get(at)?.group
    }

    /// What the choice needs of the part's `layers` layers, or the first layer that has not run
    /// a pass read whole.
    pub(in super::super) fn load(&self, layers: usize) -> Result<PartLoad, usize> {
        let mut whole = Vec::with_capacity(layers);
        let mut groups = Vec::with_capacity(layers);
        for at in 0..layers {
            let wait = self.wait(at).ok_or(at)?;
            whole.push(wait);
            // A group waits as the last pass in groups measured it, unless a pass read whole
            // came after: then as long as that whole pass, for it brings the experts again.
            groups.push(match self.waits[at] {
                LayerWait { group: Some(group), latest_is_group: true, .. } => group,
                _ => wait,
            });
        }
        Ok(PartLoad { own: self.own_per_row(), whole, groups })
    }
}

/// What the choice needs of one part: what its layers take, and what they wait for.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct PartLoad {
    /// Nanoseconds a layer takes per row of a group without waiting for experts, once measured.
    pub own: Option<f64>,
    /// For each layer of the part, the nanoseconds it waits for experts when the pass is read
    /// whole.
    pub whole: Vec<f64>,
    /// For each layer of the part, the nanoseconds it waits for experts in each group of a
    /// pass handed over in groups.
    pub groups: Vec<f64>,
}

impl PartLoad {
    /// The nanoseconds all the layers of the part wait for their experts when the pass is read
    /// whole.
    fn waited_whole(&self) -> f64 {
        self.whole.iter().sum()
    }

    /// The same in each group of a pass handed over in groups.
    fn waited_group(&self) -> f64 {
        self.groups.iter().sum()
    }

    /// The nanoseconds of the part's stage of `rows` rows: its layers' compute and `wait`, what
    /// they wait for experts; `None` before the layers were measured.
    fn stage(&self, rows: u32, wait: f64) -> Option<f64> {
        let own = self.own?;
        Some(own * f64::from(rows) * self.whole.len() as f64 + wait)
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
        let Some(stage) = part.stage(first, part.waited_group()) else {
            return Choice::whole(format!(
                "what the layers of device {index} take is not measured"
            ));
        };
        notes.push(format!(
            "device {index}: {:.0} ms a group of {first} rows ({:.1} us a row and layer), of \
             which its layers wait {:.0} ms for experts (all the rows read whole: {:.0} ms)",
            stage / 1e6,
            part.own.unwrap_or(0.0) / 1e3,
            part.waited_group() / 1e6,
            part.waited_whole() / 1e6,
        ));
        whole += part.stage(rows, part.waited_whole()).unwrap_or(stage);
    }
    // The pipeline: a part starts a group when it has finished the group before and the part
    // before has finished this group.
    let mut done = vec![0.0f64; parts.len()];
    for &group in groups {
        let mut ready = 0.0f64;
        for (index, part) in parts.iter().enumerate() {
            done[index] =
                done[index].max(ready) + part.stage(group, part.waited_group()).unwrap_or(0.0);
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
    const MILLI: f64 = 1e6;

    fn waited(ms: u64) -> WideStats {
        WideStats { bring_wait: MS * u32::try_from(ms).expect("small"), ..WideStats::default() }
    }

    /// A layer's own time is what it took less its wait for experts, per row; its wait counts
    /// in a pass read whole.
    #[test]
    fn a_stage_counts_a_layer_without_its_wait_for_experts() {
        let mut cost = StageCost::default();
        assert_eq!((cost.own_per_row(), cost.wait(0), cost.group_wait(0)), (None, None, None));
        // 100 ms of which 20 waited for experts, over 8000 rows: 10 us a row.
        cost.observe(0, 8000, 100 * MS, &waited(20), true);
        assert_eq!(cost.own_per_row().map(|n| n.round()), Some(10_000.0));
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(20_000_000.0));
        assert_eq!((cost.wait(1), cost.group_wait(0)), (None, None));
        // No rows measure nothing.
        let before = cost.own_per_row();
        cost.observe(0, 0, 100 * MS, &WideStats::default(), true);
        assert_eq!(cost.own_per_row(), before);
    }

    /// What a layer waited is the last pass's own value, not a mean over many passes: the tiers
    /// change from one pass to the next, and the first pass after a load is the coldest.
    #[test]
    fn a_wait_is_the_last_one_measured_not_a_mean() {
        let mut cost = StageCost::default();
        for _ in 0..60 {
            cost.observe(0, 1000, 100 * MS, &waited(10), true);
        }
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(10_000_000.0));
        cost.observe(0, 1000, 100 * MS, &waited(90), true);
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(90_000_000.0));
        cost.observe(0, 1000, 100 * MS, &waited(5), true);
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(5_000_000.0));
    }

    /// The waits are kept for each layer apart, and a group's apart from the whole pass's.
    #[test]
    fn a_stage_keeps_the_waits_of_each_layer_and_of_groups_apart() {
        let mut cost = StageCost::default();
        cost.observe(0, 1000, 100 * MS, &waited(40), true);
        cost.observe(1, 1000, 100 * MS, &waited(4), true);
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(40_000_000.0));
        assert_eq!(cost.wait(1).map(|n| n.round()), Some(4_000_000.0));
        cost.observe(0, 1000, 100 * MS, &waited(90), false);
        assert_eq!(cost.wait(0).map(|n| n.round()), Some(40_000_000.0), "a group is no whole pass");
        assert_eq!(cost.group_wait(0).map(|n| n.round()), Some(90_000_000.0));
        assert_eq!(cost.group_wait(1), None);
        assert!(cost.own_per_row().is_some_and(|n| n < 100_000.0));
    }

    /// Only the layers of groups of a quarter of a chunk or more are measured.
    #[test]
    fn the_layers_of_a_few_rows_are_not_measured() {
        assert!(counts_for(8192, 8192) && counts_for(2048, 8192));
        assert!(!counts_for(2047, 8192) && !counts_for(564, 8192) && !counts_for(0, 8192));
    }

    /// The mean of the compute follows the machine: after many layers at another speed it is
    /// that speed.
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

    /// The 35B on an RTX 4070 (36 layers, 8.9 us a row and layer) and an RTX 3060 (4 layers,
    /// 21 us), as measured on 2026-12-21: what each pass read whole made the first card's
    /// layers wait (`whole`, `groups`, in ms a layer), as `StageCost` holds them.
    fn two_cards(whole: f64, groups: f64) -> [PartLoad; 2] {
        [
            PartLoad { own: Some(8900.0), whole: vec![whole; 36], groups: vec![groups; 36] },
            PartLoad { own: Some(21000.0), whole: vec![0.0; 4], groups: vec![0.0; 4] },
        ]
    }

    /// What `choose` is given for the first card after the passes whose layers waited `waits`
    /// (ms a layer, one value for each pass, `true`: read whole, `false`: in groups), and
    /// the second card, whose experts are all in VRAM.
    fn cards_after(waits: &[(f64, bool)]) -> [PartLoad; 2] {
        let mut first = StageCost::default();
        let mut second = StageCost::default();
        for &(ms, whole) in waits {
            for at in 0..36 {
                let stats = WideStats {
                    bring_wait: Duration::from_secs_f64(ms / 1e3),
                    ..WideStats::default()
                };
                first.observe(at, 8192, Duration::from_secs_f64(0.073 + ms / 1e3), &stats, whole);
            }
            for at in 0..4 {
                second.observe(
                    at,
                    8192,
                    Duration::from_secs_f64(0.172),
                    &WideStats::default(),
                    whole,
                );
            }
        }
        [first.load(36).expect("measured"), second.load(4).expect("measured")]
    }

    /// Where the experts that the first card lacks come from RAM and its layers wait little
    /// (as with `--ram 26G`: 14.6 ms a layer), each group pays that again, and the overlap of
    /// the second card's stage still gains: 6.99 against 7.15 s for 16K rows, and more for
    /// more groups.
    #[test]
    fn groups_pay_where_the_layers_wait_little_for_their_experts() {
        let choice = choose(&two_cards(14.6 * MILLI, 14.6 * MILLI), &[8192, 8192]);
        assert!(choice.groups, "{choice:?}");
        let (whole, groups) = (choice.whole_ns.unwrap() / 1e9, choice.groups_ns.unwrap() / 1e9);
        assert!((7.1..7.2).contains(&whole), "{whole}");
        assert!((6.9..7.0).contains(&groups), "{groups}");
        let choice = choose(&two_cards(14.6 * MILLI, 14.6 * MILLI), &[8192; 4]);
        assert!(choice.groups && choice.groups_ns < choice.whole_ns, "{choice:?}");
    }

    /// Where the drive brings experts (as with `--ram 12G`: 46.8 ms a layer), each group
    /// waits that long again and the overlap does not pay for it: read whole, at any size.
    #[test]
    fn groups_lose_where_the_layers_wait_long_for_their_experts() {
        for groups in [vec![8192, 8192], vec![8192; 4], vec![8192, 8492]] {
            let choice = choose(&two_cards(46.8 * MILLI, 46.8 * MILLI), &groups);
            assert!(!choice.groups, "{groups:?}: {choice:?}");
            assert!(choice.groups_ns > choice.whole_ns, "{groups:?}: {choice:?}");
        }
    }

    /// With nothing waited for a group costs nothing but the compute it overlaps: in groups.
    #[test]
    fn a_pass_with_no_wait_is_handed_over_in_groups() {
        let choice = choose(&two_cards(0.0, 0.0), &[8192, 8192]);
        assert!(choice.groups && choice.groups_ns < choice.whole_ns, "{choice:?}");
    }

    /// A wait that rises after many low ones turns the next pass to whole: the choice follows
    /// the last pass read whole, not the mean of the passes before it (a RAM tier that shrinks).
    #[test]
    fn a_high_wait_after_many_low_ones_flips_the_choice_to_whole() {
        let pass = [8192, 8192, 8192, 8192];
        let low = vec![(5.0, true); 40];
        assert!(choose(&cards_after(&low), &pass).groups, "a pass that waited little");
        let mut then = low.clone();
        then.push((46.8, true));
        let choice = choose(&cards_after(&then), &pass);
        assert!(!choice.groups, "the last pass waited long: {choice:?}");
        // And back: the next pass waits little again.
        then.push((5.0, true));
        assert!(choose(&cards_after(&then), &pass).groups);
    }

    /// A pass in groups keeps the choice honest: the waits its groups measure are what the next
    /// pass is timed with, so a RAM tier that shrinks while every pass is in groups turns the
    /// next pass to whole, and one that grows keeps it in groups.
    #[test]
    fn the_waits_of_a_pass_in_groups_turn_the_next_pass_to_whole() {
        let pass = [8192, 8192, 8192, 8192];
        // A pass read whole that waited 14.6 ms a layer, then passes in groups whose groups
        // waited as little.
        let mut seen = vec![(14.6, true)];
        seen.extend([(10.0, false); 5]);
        assert!(choose(&cards_after(&seen), &pass).groups);
        // The tier shrinks: the groups of the last pass wait 60 ms a layer.
        seen.push((60.0, false));
        let choice = choose(&cards_after(&seen), &pass);
        assert!(!choice.groups, "{choice:?}");
        // A pass read whole after it sets the groups' wait to the whole pass's own.
        seen.push((14.6, true));
        assert!(choose(&cards_after(&seen), &pass).groups);
    }

    /// A part's stages are numbered by its layers with experts: with model layers without
    /// experts before or between them, the observations at those numbers fill the waits that
    /// `load` asks for, and the model's layer numbers would leave a gap.
    #[test]
    fn a_stage_is_numbered_by_the_layers_with_experts_across_a_gap() {
        let mut cost = StageCost::default();
        // Model layers 0 (no experts), 1 (experts), 2 (no experts), 3 (experts): the numbers
        // among the layers with experts are 0 and 1.
        let model_layers = [1usize, 3];
        for (at, &layer) in model_layers.iter().enumerate() {
            cost.observe(at, 100, 10 * MS, &waited(layer as u64), true);
        }
        let load = cost.load(model_layers.len()).expect("every layer with experts ran");
        assert_eq!(load.whole, vec![1_000_000.0, 3_000_000.0]);
        assert_eq!(load.groups, load.whole);
        let mut by_model = StageCost::default();
        for &layer in &model_layers {
            by_model.observe(layer, 100, 10 * MS, &waited(layer as u64), true);
        }
        assert_eq!(by_model.load(model_layers.len()).unwrap_err(), 0);
    }

    /// A part has no load until every layer has run a pass read whole; the first that has not
    /// is named.
    #[test]
    fn a_part_has_no_load_before_every_layer_ran_a_pass_read_whole() {
        let mut cost = StageCost::default();
        assert_eq!(cost.load(2).unwrap_err(), 0);
        cost.observe(0, 1000, 10 * MS, &waited(1), true);
        assert_eq!(cost.load(2).unwrap_err(), 1);
        cost.observe(1, 1000, 10 * MS, &waited(2), false);
        assert_eq!(cost.load(2).unwrap_err(), 1, "a group's wait is no whole pass's");
        cost.observe(1, 1000, 10 * MS, &waited(2), true);
        let load = cost.load(2).unwrap();
        assert_eq!((load.whole.len(), load.groups.len()), (2, 2));
    }

    /// Where what the layers take is not measured, the pass is read whole.
    #[test]
    fn what_is_not_measured_is_not_guessed() {
        let mut parts = two_cards(14.6 * MILLI, 14.6 * MILLI);
        parts[1].own = None;
        let choice = choose(&parts, &[8192, 8192]);
        assert!(!choice.groups && choice.whole_ns.is_none(), "{choice:?}");
        assert!(choice.why.contains("device 1"), "{}", choice.why);
        assert!(!choose(&two_cards(0.0, 0.0), &[]).groups);
    }

    /// Without waits the pipeline of equal groups takes the sum of the stages of the first
    /// group and one more of the longest stage for each group after it.
    #[test]
    fn the_pipeline_of_groups_takes_the_longest_stage_for_each_group_after_the_first() {
        let part = |own: f64, layers: usize| PartLoad {
            own: Some(own),
            whole: vec![0.0; layers],
            groups: vec![0.0; layers],
        };
        let parts = [part(1000.0, 10), part(3000.0, 5), part(1000.0, 10)];
        let choice = choose(&parts, &[100; 5]);
        // Stages of a group: 1.0 ms, 1.5 ms and 1.0 ms.
        let stage = |p: &PartLoad| p.stage(100, 0.0).unwrap();
        let longest = parts.iter().map(stage).fold(0.0, f64::max);
        let expected = parts.iter().map(stage).sum::<f64>() + 4.0 * longest;
        assert!((choice.groups_ns.unwrap() - expected).abs() < 1.0, "{choice:?} {expected}");
        assert!(choice.groups, "{choice:?}");
    }

    /// The log line says how the pass is read and what decided it.
    #[test]
    fn the_line_says_what_the_choice_rests_on() {
        let line = choose(&two_cards(46.8 * MILLI, 46.8 * MILLI), &[8192, 8192]).line(16384, 2);
        assert!(line.contains("a pass of 16384 rows (2 groups) is read whole"), "{line}");
        assert!(line.contains("in groups against") && line.contains("device 0"), "{line}");
        let line = choose(&two_cards(14.6 * MILLI, 14.6 * MILLI), &[8192, 8192]).line(16384, 2);
        assert!(line.contains("handed from device to device in groups"), "{line}");
        let line = Choice::whole("layer 3 has not run a pass read whole yet").line(100, 2);
        assert!(line.contains("is read whole") && line.contains("layer 3 has not run"), "{line}");
    }
}
