//! How far a long step of the dense part has got (#86): a prompt step reports its progress
//! while the host waits for it, as the mixture's pass does (`ares_runtime::StepContext::share`,
//! which the conductor reads about once a second, `conductor/progress.rs`).
//!
//! The part that holds the output head records an event behind each block of a step of a
//! prompt (launched block by block: a step of few rows runs as recorded graphs and is short),
//! and its wait goes through them in order, raising the share of the step done as each passes.
//! Under a layer split that part is the last, whose blocks follow the others'; under a tensor
//! split every part holds a part of the head, and the share is the most any of them says.

use std::sync::atomic::{AtomicU32, Ordering};

use ares_gpu::{Event as _, Gpu};
use ares_runtime::ModelError;

/// The marks of a step: an event behind each block the part enqueues.
#[derive(Debug)]
pub(super) struct Progress<B: Gpu> {
    events: Vec<B::Event>,
    /// Marks the step being enqueued records, and how many it has recorded.
    armed: bool,
    used: usize,
}

impl<B: Gpu> Progress<B> {
    /// Room for `marks` marks a step (the part's blocks times the groups a step is cut into).
    pub(super) fn new(device: &B::Device, marks: usize) -> Result<Self, ModelError> {
        let events = (0..marks).map(|_| B::Event::new(device)).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { events, armed: false, used: 0 })
    }

    /// A step begins: it records marks when `on`.
    pub(super) fn arm(&mut self, on: bool) {
        (self.armed, self.used) = (on && !self.events.is_empty(), 0);
    }

    /// Records a mark behind what `stream` holds, when the step records marks and has room.
    pub(super) fn mark(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        if self.armed && self.used < self.events.len() {
            self.events[self.used].record(stream)?;
            self.used += 1;
        }
        Ok(())
    }

    /// The marks of the step, as many as it recorded.
    pub(super) fn used(&self) -> usize {
        self.used
    }

    /// Waits for `end`, the event behind everything of the step, going through the step's
    /// marks first: as each passes, `share` is raised to the share of the marks passed
    /// (`ares_runtime::share_of`).
    pub(super) fn wait(&self, end: &B::Event, share: &AtomicU32) -> Result<(), ModelError> {
        let total = self.used as u64;
        for (passed, event) in self.events[..self.used].iter().enumerate() {
            event.synchronize()?;
            share.fetch_max(ares_runtime::share_of(passed as u64 + 1, total), Ordering::Relaxed);
        }
        Ok(end.synchronize()?)
    }
}
