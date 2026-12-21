//! A profile of a stream's work: what the device spent from one barrier to the next, how long it
//! sat between batches, and what the host did to feed it (#134).
//!
//! A device whose streams are profiled ([`Device::profile_streams`](crate::Device::profile_streams))
//! writes one timestamp at the top of the pipe after each barrier a stream records, and one at
//! the bottom of the pipe when a batch has finished. A barrier waits for the commands before it,
//! so the time from one stamp to the next is a command, the barrier after it and the next launch,
//! together with any command that ran beside it without a barrier of its own
//! ([`Stream::next_independent`](crate::Stream::next_independent)); the time from the last stamp
//! of a batch to the first of the next is where the device waited for the host to submit more.
//! The barrier's own cost is not split from the command's: the shortest kind of command (a norm,
//! an add) bounds it from above. [`Stream::take_profile`](crate::Stream::take_profile) hands over
//! what the batches that have finished since the last call measured; a caller that takes it once
//! a step, after the step's wait, gets the step's commands and the device's idle time before the
//! step.
//!
//! Only the batch's last timestamp is written at the bottom of the pipe, because a bottom
//! timestamp changes the barriers after it on RADV: the driver writes it through an end-of-pipe
//! event, and the next barrier then waits for that event instead of for the compute work
//! (Mesa, `radv_CmdWriteTimestamp2` sets `pending_timestamp_flush_bits`). A top timestamp RADV
//! writes from the command processor after it has flushed what the barrier asked for, so the
//! profiled barriers are the barriers of an unprofiled step. A driver may write a top
//! timestamp before the barrier has waited (Vulkan orders it only after the earlier commands'
//! top of the pipe): RADV and NVIDIA's do not, and on such a driver the commands would add up to
//! far less than the step.
//!
//! The timestamps cost the device the writes of the stamps and the host the reading of the
//! queries, so the profile is off unless asked for.
//!
//! The device's counts of submissions and host waits are kept whether or not its streams are
//! profiled: they cost an atomic addition each.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

/// What one command of a profiled batch was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Label {
    /// A dispatch of the kernel of this entry point.
    Kernel(Arc<str>),
    /// A copy between buffers.
    Copy,
    /// A fill of a buffer.
    Fill,
    /// The timestamp of a timed event, or a command that was refused while it was recorded.
    Mark,
}

/// One timestamp of a profiled batch, written after a barrier: the command after it, and the
/// commands it covers until the next barrier (itself and those that ran beside it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    /// The command right after the barrier.
    pub label: Label,
    /// The kernels and the copies and fills up to the next stamp.
    pub kernels: u32,
    pub transfers: u32,
}

impl Stamp {
    pub(crate) fn new(label: Label) -> Self {
        Self { label, kernels: 0, transfers: 0 }
    }
}

/// The device's time in one kind of command.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KernelTime {
    /// Times a command of this kind followed a barrier.
    pub count: u64,
    /// The time from those barriers to the next ones.
    pub ns: f64,
}

/// What a stream's finished batches measured ([`crate::Stream::take_profile`]). Times are of
/// the device, in nanoseconds, from timestamps; the counts of submissions and waits are the
/// host's, for the whole device.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkProfile {
    /// Batches whose timestamps were read.
    pub batches: u64,
    /// Kernels dispatched, and copies and fills, in those batches.
    pub dispatches: u64,
    pub transfers: u64,
    /// The barriers whose time was measured (one per command, but none for a command that runs
    /// beside the one before it).
    pub barriers: u64,
    /// The device's time in commands: from the timestamp after each barrier to the next one, or
    /// to the end of the batch. Each command's time holds the barrier after it and its launch.
    pub busy_ns: f64,
    /// The device's time between the end of a batch and the first command of the next, for
    /// batches of one take: where the device waited for the host to submit more.
    pub between_batches_ns: f64,
    /// From the end of the previous take's last batch to the first command of this one, where
    /// the stream had a previous take: on a stream taken once a step, the device's time between
    /// steps.
    pub before_ns: Option<f64>,
    /// Submissions to the device's queue and host waits for it, with the host's time in each,
    /// since the stream's last take (device-wide: every stream of the device counts).
    pub submits: u64,
    pub submit_ns: u64,
    /// Of those, the submissions to the copy queue (#439) and the host's time in them.
    pub copy_submits: u64,
    pub copy_submit_ns: u64,
    pub host_waits: u64,
    pub host_wait_ns: u64,
    /// Batches submitted whose timestamps could not be read (the driver said they were not
    /// ready although the batch had finished); their commands are not in the numbers.
    pub unread: u64,
    /// The device's time per kernel entry point (copies as `copy`, fills as `fill`, the stamps
    /// of timed events as `mark`), by the command after each barrier.
    pub kernels: HashMap<Arc<str>, KernelTime>,
}

impl WorkProfile {
    /// Adds the numbers of `other` (a later take) to these.
    pub fn add(&mut self, other: &WorkProfile) {
        self.batches += other.batches;
        self.dispatches += other.dispatches;
        self.transfers += other.transfers;
        self.barriers += other.barriers;
        self.busy_ns += other.busy_ns;
        self.between_batches_ns += other.between_batches_ns;
        if let Some(before) = other.before_ns {
            *self.before_ns.get_or_insert(0.0) += before;
        }
        self.submits += other.submits;
        self.submit_ns += other.submit_ns;
        self.copy_submits += other.copy_submits;
        self.copy_submit_ns += other.copy_submit_ns;
        self.host_waits += other.host_waits;
        self.host_wait_ns += other.host_wait_ns;
        self.unread += other.unread;
        for (name, time) in &other.kernels {
            let mine = self.kernels.entry(name.clone()).or_default();
            mine.count += time.count;
            mine.ns += time.ns;
        }
    }

    /// The device's time from the first command to the end of the last batch, of the batches
    /// taken: the commands with their barriers, and the time between the batches.
    pub fn span_ns(&self) -> f64 {
        self.busy_ns + self.between_batches_ns
    }

    /// The kind of command with the shortest time from its barrier to the next, other than the
    /// stamps of timed events: an upper bound on what a barrier and a launch cost.
    pub fn shortest(&self) -> Option<(&Arc<str>, f64)> {
        self.kernels
            .iter()
            .filter(|(name, time)| &***name != "mark" && time.count > 0)
            .map(|(name, time)| (name, time.ns / time.count as f64))
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(b.0)))
    }

    /// One line for the log, per step over `steps` steps: the device's time in commands and
    /// between batches, the host's submissions and waits, the shortest kind of command and the
    /// `top` kernels by time.
    pub fn summary(&self, steps: u64, top: usize) -> String {
        let per = |ns: f64| ns / steps.max(1) as f64 / 1e6;
        let per_step = |n: u64| n as f64 / steps.max(1) as f64;
        let mut line = format!(
            "device {:.2} ms a step: commands {:.2} ms ({:.1} a step after {:.1} barriers, \
             {:.1} us from one barrier to the next), between batches {:.2} ms",
            per(self.span_ns()),
            per(self.busy_ns),
            per_step(self.dispatches + self.transfers),
            per_step(self.barriers),
            self.busy_ns / self.barriers.max(1) as f64 / 1e3,
            per(self.between_batches_ns),
        );
        if let Some(before) = self.before_ns {
            let _ = write!(line, ", before the step {:.2} ms", per(before));
        }
        let _ = write!(
            line,
            "; host: {:.1} submits a step ({:.2} ms submitting",
            per_step(self.submits),
            self.submit_ns as f64 / steps.max(1) as f64 / 1e6,
        );
        if self.copy_submits > 0 {
            let _ = write!(
                line,
                "; {:.1} of them to the copy queue, {:.2} ms",
                per_step(self.copy_submits),
                self.copy_submit_ns as f64 / steps.max(1) as f64 / 1e6,
            );
        }
        let _ = write!(
            line,
            ") and {:.1} waits ({:.2} ms waiting)",
            per_step(self.host_waits),
            self.host_wait_ns as f64 / steps.max(1) as f64 / 1e6,
        );
        if let Some((name, ns)) = self.shortest() {
            let _ = write!(line, "; shortest {name} {:.1} us", ns / 1e3);
        }
        if self.unread > 0 {
            let _ = write!(line, "; {} batches unread", self.unread);
        }
        let mut kernels: Vec<(&Arc<str>, &KernelTime)> = self.kernels.iter().collect();
        kernels.sort_by(|a, b| b.1.ns.total_cmp(&a.1.ns).then_with(|| a.0.cmp(b.0)));
        if !kernels.is_empty() && top > 0 {
            line.push_str("; top:");
            for (name, time) in kernels.into_iter().take(top) {
                let _ = write!(
                    line,
                    " {name} {:.2} ms ({:.1}x, {:.1} us)",
                    per(time.ns),
                    time.count as f64 / steps.max(1) as f64,
                    time.ns / time.count.max(1) as f64 / 1e3,
                );
            }
        }
        line
    }
}

/// The timestamps of one finished batch, turned into a profile. `ticks` holds one timestamp
/// per stamp in `stamps` (after its barrier) and one more for the end of the batch,
/// `period_ns` the nanoseconds of a tick and `mask` the bits that count. `previous_end` is the
/// tick at which the stream's last measured batch ended, if there was one in this stream; it is
/// replaced by this batch's end. `first_of_take` says the gap before this batch is the time
/// before the step, not between two batches of it.
pub(crate) fn add_batch(
    profile: &mut WorkProfile,
    stamps: &[Stamp],
    ticks: &[u64],
    period_ns: f64,
    mask: u64,
    previous_end: &mut Option<u64>,
    first_of_take: bool,
) {
    debug_assert_eq!(ticks.len(), stamps.len() + 1);
    if stamps.is_empty() || ticks.len() != stamps.len() + 1 {
        return;
    }
    let span = |from: u64, to: u64| (to.wrapping_sub(from) & mask) as f64 * period_ns;
    // A difference whose end lies before its start wraps to a huge number: a timestamp the
    // driver wrote out of order. Such a pair counts as none.
    let plausible = |from: u64, to: u64| (to.wrapping_sub(from) & mask) < mask / 2;
    profile.batches += 1;
    if let Some(previous) = *previous_end
        && plausible(previous, ticks[0])
    {
        let gap = span(previous, ticks[0]);
        if first_of_take {
            *profile.before_ns.get_or_insert(0.0) += gap;
        } else {
            profile.between_batches_ns += gap;
        }
    }
    for (stamp, pair) in stamps.iter().zip(ticks.windows(2)) {
        let [start, stop] = [pair[0], pair[1]];
        if plausible(start, stop) {
            let own = span(start, stop);
            profile.busy_ns += own;
            let time = profile.kernels.entry(label_name(&stamp.label)).or_default();
            time.count += 1;
            time.ns += own;
        }
        profile.barriers += 1;
        profile.dispatches += u64::from(stamp.kernels);
        profile.transfers += u64::from(stamp.transfers);
    }
    *previous_end = ticks.last().copied();
}

fn label_name(label: &Label) -> Arc<str> {
    match label {
        Label::Kernel(name) => name.clone(),
        Label::Copy => Arc::from("copy"),
        Label::Fill => Arc::from("fill"),
        Label::Mark => Arc::from("mark"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(name: &str, kernels: u32) -> Stamp {
        Stamp { label: Label::Kernel(Arc::from(name)), kernels, transfers: 0 }
    }

    #[test]
    fn a_batch_splits_into_the_time_from_each_barrier_to_the_next() {
        let mut profile = WorkProfile::default();
        let mut end = None;
        // Three stamps at 1 ns a tick: 10..25, 25..45, 45..50 (the end of the batch). The
        // first covers two kernels, one of which ran beside it without a barrier.
        let copy = Stamp { label: Label::Copy, kernels: 0, transfers: 1 };
        let stamps = [kernel("a", 2), copy, kernel("a", 1)];
        let ticks = [10, 25, 45, 50];
        add_batch(&mut profile, &stamps, &ticks, 1.0, u64::MAX, &mut end, true);
        assert_eq!(profile.busy_ns, 40.0);
        assert_eq!(profile.between_batches_ns, 0.0);
        assert_eq!(profile.before_ns, None);
        assert_eq!((profile.dispatches, profile.transfers, profile.batches), (3, 1, 1));
        assert_eq!(profile.barriers, 3);
        assert_eq!(profile.kernels[&Arc::from("a")], KernelTime { count: 2, ns: 20.0 });
        assert_eq!(profile.shortest(), Some((&Arc::from("a"), 10.0)));
        assert_eq!(end, Some(50));
        // The next batch of the same take: its first command started 30 ticks after the end.
        add_batch(&mut profile, &[kernel("b", 1)], &[80, 90], 1.0, u64::MAX, &mut end, false);
        assert_eq!(profile.between_batches_ns, 30.0);
        assert_eq!(profile.span_ns(), 40.0 + 10.0 + 30.0);
        // The first batch of the next take: the gap is the time before the step.
        let mut next = WorkProfile::default();
        add_batch(&mut next, &[kernel("b", 1)], &[100, 104], 2.0, u64::MAX, &mut end, true);
        assert_eq!(next.before_ns, Some(20.0));
        assert_eq!(next.busy_ns, 8.0);
        profile.add(&next);
        assert_eq!(profile.before_ns, Some(20.0));
        assert_eq!(profile.kernels[&Arc::from("b")], KernelTime { count: 2, ns: 18.0 });
    }

    #[test]
    fn timestamps_wrap_within_their_valid_bits_and_reversed_ones_count_as_none() {
        let mut profile = WorkProfile::default();
        let mut end = None;
        let mask = (1u64 << 36) - 1;
        // The counter wraps between the first two stamps; the last lies before the second.
        let ticks = [mask - 4, 5, 3];
        add_batch(
            &mut profile,
            &[kernel("a", 1), kernel("a", 1)],
            &ticks,
            1.0,
            mask,
            &mut end,
            true,
        );
        assert_eq!(profile.busy_ns, 10.0);
        assert_eq!(profile.kernels[&Arc::from("a")].count, 1);
        assert_eq!((profile.barriers, profile.dispatches), (2, 2));
    }

    #[test]
    fn the_summary_names_the_numbers_per_step_and_the_shortest_and_top_kernels() {
        let mut profile = WorkProfile {
            dispatches: 6,
            barriers: 4,
            busy_ns: 4e6,
            between_batches_ns: 2e6,
            submits: 6,
            submit_ns: 500_000,
            host_waits: 2,
            host_wait_ns: 3_000_000,
            ..WorkProfile::default()
        };
        profile.kernels.insert(Arc::from("slow"), KernelTime { count: 2, ns: 3e6 });
        profile.kernels.insert(Arc::from("fast"), KernelTime { count: 2, ns: 1e6 });
        profile.kernels.insert(Arc::from("mark"), KernelTime { count: 2, ns: 10.0 });
        let line = profile.summary(2, 1);
        assert!(
            line.starts_with(
                "device 3.00 ms a step: commands 2.00 ms (3.0 a step after 2.0 barriers, 1000.0 \
                 us from one barrier to the next), between batches 1.00 ms"
            ),
            "{line}"
        );
        assert!(
            line.contains(
                "3.0 submits a step (0.25 ms submitting) and 1.0 waits (1.50 ms waiting)"
            ),
            "{line}"
        );
        // The timed events' stamps are no command: the shortest is the fast kernel.
        assert!(line.contains("; shortest fast 500.0 us;"), "{line}");
        // The submissions to the copy queue are named when there are any.
        profile.copy_submits = 4;
        profile.copy_submit_ns = 100_000;
        let line = profile.summary(2, 1);
        assert!(
            line.contains(
                "3.0 submits a step (0.25 ms submitting; 2.0 of them to the copy queue, 0.05 ms) \
                 and 1.0 waits (1.50 ms waiting)"
            ),
            "{line}"
        );
        assert!(line.contains("top: slow 1.50 ms (1.0x, 1500.0 us)"), "{line}");
    }
}
