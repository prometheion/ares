//! What the process asks of HIP, counted for the step profile on AMD's cards
//! (`docs/dev/architecture/hip.md`, "What a call puts into the card's queue"): an event, a wait
//! for another stream's and a question to a stream put packets into a queue that no trace of
//! kernels shows. Nothing is counted on NVIDIA's cards, nor before [`count_hip_calls`].

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The most bytes HIP copies with a kernel (`GPU_FORCE_BLIT_COPY_SIZE`); more go through the
/// copy engine.
const COPIED_BY_A_KERNEL: usize = 16 << 10;

/// The calls that are told apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Launch,
    /// A copy of up to [`COPIED_BY_A_KERNEL`], and a longer one.
    SmallCopy,
    LongCopy,
    Record,
    /// A wait for an event of another stream that has happened, which HIP drops, and for one
    /// that has not, for which it puts a barrier into the waiting stream's queue.
    WaitPast,
    WaitOpen,
    EventQuery,
    StreamQuery,
}

const CALLS: usize = 8;

static COUNTING: AtomicBool = AtomicBool::new(false);
static COUNTS: [AtomicU64; CALLS] = [const { AtomicU64::new(0) }; CALLS];

/// Counts the process's calls to HIP from now on, for [`take_hip_calls`].
pub fn count_hip_calls() {
    COUNTING.store(true, Ordering::Relaxed);
}

pub(crate) fn counting() -> bool {
    COUNTING.load(Ordering::Relaxed)
}

pub(crate) fn add(call: Call) {
    COUNTS[call as usize].fetch_add(1, Ordering::Relaxed);
}

/// How a copy of `len` bytes between the host and the device is counted.
pub(crate) fn copy_of(len: usize) -> Call {
    if len <= COPIED_BY_A_KERNEL { Call::SmallCopy } else { Call::LongCopy }
}

/// The calls to HIP since the last time they were taken ([`take_hip_calls`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipCalls([u64; CALLS]);

/// What was counted since the last call, or `None` where nothing was: on NVIDIA's cards, or
/// without [`count_hip_calls`].
pub fn take_hip_calls() -> Option<HipCalls> {
    let taken = HipCalls(std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed)));
    (taken != HipCalls::default()).then_some(taken)
}

impl HipCalls {
    /// The waits for another stream's event, whether it had happened or not.
    pub fn waits(&self) -> u64 {
        self.0[Call::WaitOpen as usize] + self.0[Call::WaitPast as usize]
    }

    /// The events recorded.
    pub fn events(&self) -> u64 {
        self.0[Call::Record as usize]
    }

    /// The part of a line of the step profile over `steps` steps.
    pub fn line(&self, steps: u32) -> String {
        let per = |call: Call| self.0[call as usize] as f64 / f64::from(steps.max(1));
        format!(
            "HIP was asked for {:.1} launches a step, {:.1} copies by a kernel and {:.1} by the \
             copy engine, {:.1} events, {:.1} waits for an event still to come and {:.1} for one \
             that had; {:.1} questions to events, {:.1} to streams",
            per(Call::Launch),
            per(Call::SmallCopy),
            per(Call::LongCopy),
            per(Call::Record),
            per(Call::WaitOpen),
            per(Call::WaitPast),
            per(Call::EventQuery),
            per(Call::StreamQuery),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_of_a_line_are_counted_once_and_told_by_the_step() {
        assert_eq!(take_hip_calls(), None);
        for _ in 0..6 {
            add(Call::Launch);
        }
        add(copy_of(COPIED_BY_A_KERNEL));
        add(copy_of(COPIED_BY_A_KERNEL + 1));
        for call in [Call::Record, Call::Record, Call::WaitOpen, Call::WaitPast, Call::EventQuery] {
            add(call);
        }
        let calls = take_hip_calls().unwrap();
        assert_eq!((calls.waits(), calls.events()), (2, 2));
        let line = calls.line(2);
        assert_eq!(
            line,
            "HIP was asked for 3.0 launches a step, 0.5 copies by a kernel and 0.5 by the copy \
             engine, 1.0 events, 0.5 waits for an event still to come and 0.5 for one that had; \
             0.5 questions to events, 0.0 to streams"
        );
        assert_eq!(take_hip_calls(), None);
    }
}
