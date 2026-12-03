//! A profile of a stream's work: what each command took on the device, how long the device
//! sat between commands, and what the host did to feed it (#134).
//!
//! A device whose streams are profiled ([`Device::profile_streams`](crate::Device::profile_streams))
//! has every command its streams record framed by two timestamps: one at the top of the pipe,
//! written after the barrier that orders the command behind the ones before it, and one at the
//! bottom, written when the command has finished. So a command's own time runs from the first
//! to the second, and the time from the second of one command to the first of the next is the
//! device's time between them: the barrier (on RADV a flush of the caches), the launch, and in
//! the gap between two batches whatever kept the host from submitting the next one sooner.
//! [`Stream::take_profile`](crate::Stream::take_profile) hands over what the batches that have
//! finished since the last call measured; a caller that takes it once a step, after the step's
//! wait, gets the step's commands and the device's idle time before the step.
//!
//! The timestamps cost the device a little (a timestamp at the bottom of the pipe waits for
//! the command, which the barrier before the next one does anyway) and the host the reading of
//! the queries, so the profile is off unless asked for.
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

/// The device's time in one kind of command.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KernelTime {
    pub count: u64,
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
    /// The commands' own time: from the timestamp before each to the one after it.
    pub busy_ns: f64,
    /// The device's time between two commands of one batch: the barrier and the launch.
    pub between_commands_ns: f64,
    /// The device's time between the last command of a batch and the first of the next batch,
    /// for batches of one take: where the device waited for the host to submit more.
    pub between_batches_ns: f64,
    /// From the last command of the previous take to the first of this one, where the stream
    /// had a previous take: on a stream taken once a step, the device's time between steps.
    pub before_ns: Option<f64>,
    /// The longest time between two commands of one batch, and the kernel that waited for it.
    pub longest_wait_ns: f64,
    pub longest_wait_before: Option<Arc<str>>,
    /// Submissions to the device's queue and host waits for it, with their time, since the
    /// stream's last take (device-wide: every stream of the device counts).
    pub submits: u64,
    pub host_waits: u64,
    pub host_wait_ns: u64,
    /// Batches submitted whose timestamps could not be read (the driver said they were not
    /// ready although the batch had finished); their commands are not in the numbers.
    pub unread: u64,
    /// The device's time per kernel entry point (copies as `copy`, fills as `fill`).
    pub kernels: HashMap<Arc<str>, KernelTime>,
}

impl WorkProfile {
    /// Adds the numbers of `other` (a later take) to these.
    pub fn add(&mut self, other: &WorkProfile) {
        self.batches += other.batches;
        self.dispatches += other.dispatches;
        self.transfers += other.transfers;
        self.busy_ns += other.busy_ns;
        self.between_commands_ns += other.between_commands_ns;
        self.between_batches_ns += other.between_batches_ns;
        if let Some(before) = other.before_ns {
            *self.before_ns.get_or_insert(0.0) += before;
        }
        if other.longest_wait_ns > self.longest_wait_ns {
            self.longest_wait_ns = other.longest_wait_ns;
            self.longest_wait_before = other.longest_wait_before.clone();
        }
        self.submits += other.submits;
        self.host_waits += other.host_waits;
        self.host_wait_ns += other.host_wait_ns;
        self.unread += other.unread;
        for (name, time) in &other.kernels {
            let mine = self.kernels.entry(name.clone()).or_default();
            mine.count += time.count;
            mine.ns += time.ns;
        }
    }

    /// The device's time from the first command to the end of the last, of the batches taken:
    /// the commands, the time between them and between the batches.
    pub fn span_ns(&self) -> f64 {
        self.busy_ns + self.between_commands_ns + self.between_batches_ns
    }

    /// One line for the log, per step over `steps` steps: the device's time in commands and
    /// between them, the host's submissions and waits, and the `top` kernels by time.
    pub fn summary(&self, steps: u64, top: usize) -> String {
        let per = |ns: f64| ns / steps.max(1) as f64 / 1e6;
        let commands = self.dispatches + self.transfers;
        let mut line = format!(
            "device {:.2} ms a step: commands {:.2} ms ({:.1} a step, {:.1} us each), between \
             commands {:.2} ms ({:.1} us each), between batches {:.2} ms",
            per(self.span_ns()),
            per(self.busy_ns),
            commands as f64 / steps.max(1) as f64,
            self.busy_ns / commands.max(1) as f64 / 1e3,
            per(self.between_commands_ns),
            self.between_commands_ns / commands.max(1) as f64 / 1e3,
            per(self.between_batches_ns),
        );
        if let Some(before) = self.before_ns {
            let _ = write!(line, ", before the step {:.2} ms", per(before));
        }
        let _ = write!(
            line,
            "; host: {:.1} submits and {:.1} waits a step ({:.2} ms waiting)",
            self.submits as f64 / steps.max(1) as f64,
            self.host_waits as f64 / steps.max(1) as f64,
            self.host_wait_ns as f64 / steps.max(1) as f64 / 1e6,
        );
        if let Some(name) = &self.longest_wait_before {
            let _ =
                write!(line, "; longest wait {:.1} us before {name}", self.longest_wait_ns / 1e3);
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

/// The timestamps of one finished batch, turned into a profile. `ticks` holds two timestamps
/// per command in `labels` (before, after), `period_ns` the nanoseconds of a tick and `mask`
/// the bits that count. `previous_end` is the tick at which the stream's last measured command
/// ended, if the batch before this one was measured in the same take; it is replaced by this
/// batch's last.
pub(crate) fn add_batch(
    profile: &mut WorkProfile,
    labels: &[Label],
    ticks: &[u64],
    period_ns: f64,
    mask: u64,
    previous_end: &mut Option<u64>,
    first_of_take: bool,
) {
    debug_assert_eq!(ticks.len(), labels.len() * 2);
    let span = |from: u64, to: u64| (to.wrapping_sub(from) & mask) as f64 * period_ns;
    // A difference whose end lies before its start wraps to a huge number: a timestamp the
    // driver wrote out of order. Such a pair counts as none.
    let plausible = |from: u64, to: u64| (to.wrapping_sub(from) & mask) < mask / 2;
    profile.batches += 1;
    let mut end: Option<u64> = None;
    for (label, &[start, stop]) in labels.iter().zip(ticks.as_chunks::<2>().0) {
        match end {
            Some(previous) if plausible(previous, start) => {
                let gap = span(previous, start);
                profile.between_commands_ns += gap;
                if gap > profile.longest_wait_ns {
                    profile.longest_wait_ns = gap;
                    profile.longest_wait_before = Some(label_name(label));
                }
            }
            Some(_) => {}
            None => {
                if let Some(previous) = *previous_end
                    && plausible(previous, start)
                {
                    let gap = span(previous, start);
                    if first_of_take {
                        *profile.before_ns.get_or_insert(0.0) += gap;
                    } else {
                        profile.between_batches_ns += gap;
                    }
                }
            }
        }
        if plausible(start, stop) {
            let own = span(start, stop);
            profile.busy_ns += own;
            let time = profile.kernels.entry(label_name(label)).or_default();
            time.count += 1;
            time.ns += own;
        }
        match label {
            Label::Kernel(_) => profile.dispatches += 1,
            Label::Copy | Label::Fill => profile.transfers += 1,
            Label::Mark => {}
        }
        end = Some(stop);
    }
    if end.is_some() {
        *previous_end = end;
    }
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

    fn kernel(name: &str) -> Label {
        Label::Kernel(Arc::from(name))
    }

    #[test]
    fn a_batch_splits_into_commands_and_the_time_between_them() {
        let mut profile = WorkProfile::default();
        let mut end = None;
        // Three commands at 1 ns a tick: 10..20, 25..45, 45..50.
        let labels = [kernel("a"), Label::Copy, kernel("a")];
        let ticks = [10, 20, 25, 45, 45, 50];
        add_batch(&mut profile, &labels, &ticks, 1.0, u64::MAX, &mut end, true);
        assert_eq!(profile.busy_ns, 35.0);
        assert_eq!(profile.between_commands_ns, 5.0);
        assert_eq!(profile.between_batches_ns, 0.0);
        assert_eq!(profile.before_ns, None);
        assert_eq!((profile.dispatches, profile.transfers, profile.batches), (2, 1, 1));
        assert_eq!(profile.kernels[&Arc::from("a")], KernelTime { count: 2, ns: 15.0 });
        assert_eq!(profile.longest_wait_before.as_deref(), Some("copy"));
        assert_eq!(end, Some(50));
        // The next batch of the same take: its first command started 30 ticks after the end.
        add_batch(&mut profile, &[kernel("b")], &[80, 90], 1.0, u64::MAX, &mut end, false);
        assert_eq!(profile.between_batches_ns, 30.0);
        assert_eq!(profile.span_ns(), 35.0 + 10.0 + 5.0 + 30.0);
        // The first batch of the next take: the gap is the time before the step.
        let mut next = WorkProfile::default();
        add_batch(&mut next, &[kernel("b")], &[100, 104], 2.0, u64::MAX, &mut end, true);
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
        // The counter wraps between the two timestamps of the first command.
        let ticks = [mask - 4, 5, 3, 9];
        add_batch(&mut profile, &[kernel("a"), kernel("a")], &ticks, 1.0, mask, &mut end, true);
        assert_eq!(profile.busy_ns, 10.0 + 6.0);
        // The second command's start lies before the first's end: no gap is counted.
        assert_eq!(profile.between_commands_ns, 0.0);
    }

    #[test]
    fn the_summary_names_the_numbers_per_step_and_the_top_kernels() {
        let mut profile = WorkProfile {
            dispatches: 4,
            busy_ns: 4e6,
            between_commands_ns: 2e6,
            submits: 6,
            host_waits: 2,
            host_wait_ns: 3_000_000,
            ..WorkProfile::default()
        };
        profile.kernels.insert(Arc::from("slow"), KernelTime { count: 2, ns: 3e6 });
        profile.kernels.insert(Arc::from("fast"), KernelTime { count: 2, ns: 1e6 });
        let line = profile.summary(2, 1);
        assert!(line.starts_with("device 3.00 ms a step: commands 2.00 ms (2.0 a step"), "{line}");
        assert!(line.contains("3.0 submits and 1.0 waits a step (1.50 ms waiting)"), "{line}");
        assert!(line.contains("top: slow 1.50 ms (1.0x, 1500.0 us)"), "{line}");
        assert!(!line.contains("fast"), "{line}");
    }
}
