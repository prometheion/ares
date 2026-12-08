//! The profile of a step's kernels: device time by kind of work, added up over steps per device
//! ([`Profile`]), from events a part records between its kernels when its options ask for a
//! profile ([`Marks`]). The kinds of work are a pipeline's table of `N` phases: the dense
//! pipeline's (`dense::Phase`) and the mixture's (`qwen4exp::device::Phase`) name what their
//! parts enqueue; the marks, the sums, the merges of a tensor split and the copies of the prefix
//! cache are the same code for both.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ares_gpu::{Event as _, Gpu};
use ares_runtime::ModelError;

use crate::blocks::slots::{CopyCounts, CopyTimes};

/// Device time per phase and device, added up over steps; `N` is the number of the pipeline's
/// phases.
#[derive(Debug)]
pub struct Profile<const N: usize> {
    inner: Mutex<Data<N>>,
    /// Steps are not timed while this is set: the timed events cost a part of a step themselves.
    paused: AtomicBool,
}

#[derive(Clone, Debug)]
struct Data<const N: usize> {
    /// `[device][phase]` milliseconds.
    ms: Vec<[f64; N]>,
    steps: Vec<u64>,
    /// `[device][merge of the step]`: the milliseconds of the device's own work in front of the
    /// merge, and of the merge with its waiting.
    merges: Vec<Vec<[f64; 2]>>,
    /// `[device]` what the copies of the prefix cache took.
    copies: Vec<CopyTimes>,
}

impl<const N: usize> Default for Data<N> {
    fn default() -> Self {
        Self { ms: Vec::new(), steps: Vec::new(), merges: Vec::new(), copies: Vec::new() }
    }
}

impl<const N: usize> Default for Profile<N> {
    fn default() -> Self {
        Self { inner: Mutex::new(Data::default()), paused: AtomicBool::new(false) }
    }
}

impl<const N: usize> Profile<N> {
    /// An empty profile.
    pub fn new() -> Self {
        Self::default()
    }

    fn data(&self) -> std::sync::MutexGuard<'_, Data<N>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn add(&self, device: usize, ms: &[f64; N], merges: &[[f64; 2]]) {
        let mut data = self.data();
        if data.ms.len() <= device {
            data.ms.resize(device + 1, [0.0; N]);
            data.steps.resize(device + 1, 0);
            data.merges.resize(device + 1, Vec::new());
        }
        for (sum, v) in data.ms[device].iter_mut().zip(ms) {
            *sum += v;
        }
        data.steps[device] += 1;
        let sums = &mut data.merges[device];
        if sums.len() < merges.len() {
            sums.resize(merges.len(), [0.0; 2]);
        }
        for (sum, v) in sums.iter_mut().zip(merges) {
            sum[0] += v[0];
            sum[1] += v[1];
        }
    }

    /// Adds what the copies of the prefix cache of a step took on `device`.
    pub(crate) fn add_copies(&self, device: usize, counts: CopyCounts, ms: [f64; 3]) {
        let mut data = self.data();
        if data.copies.len() <= device {
            data.copies.resize(device + 1, CopyTimes::default());
        }
        data.copies[device].add(counts, ms);
    }

    /// Per device: the steps counted and the milliseconds per phase (indexed by the phase's
    /// number), summed over those steps.
    pub fn totals(&self) -> Vec<(u64, [f64; N])> {
        let data = self.data();
        data.steps.iter().copied().zip(data.ms.iter().copied()).collect()
    }

    /// Per device and merge of a step under a tensor split, summed over the steps counted: the
    /// milliseconds of the device's own work between the merge before and this one, and of this
    /// merge with its waiting for the other devices. Merge `j` of a step that is not cut into
    /// groups follows half block `j - 1` (the mixer of block 0 is half 0); merge 0 follows the
    /// embedding.
    pub fn merges(&self) -> Vec<Vec<[f64; 2]>> {
        self.data().merges.clone()
    }

    /// Per device, what the copies of the prefix cache took, over the steps since the profile
    /// was made or reset. A step's copies are counted when the next step's are enqueued.
    pub fn copies(&self) -> Vec<CopyTimes> {
        self.data().copies.clone()
    }

    /// Forgets everything counted so far.
    pub fn reset(&self) {
        *self.data() = Data::default();
    }

    /// Stops (`true`) or resumes the timing of steps, from the next step on.
    pub fn pause(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }
}

/// The marks of one step on a part's stream: an event between stretches of the step's kernels,
/// each with the phase that ends at it, and which of them end a merge of a tensor split.
#[derive(Debug)]
pub(crate) struct Marks<B: Gpu, const N: usize> {
    profile: Arc<Profile<N>>,
    /// Whether the step being enqueued is timed ([`Profile::pause`]).
    on: bool,
    events: Vec<B::Event>,
    /// The phase (by its number) that ends at each event recorded in this step; the first event
    /// starts the step.
    phases: Vec<usize>,
    /// The marks that end a merge of a tensor split.
    merges: Vec<usize>,
    /// The phases that are the exchange between devices or the wait for it: a merge's share,
    /// against the device's own work in front of it.
    between: [bool; N],
}

impl<B: Gpu, const N: usize> Marks<B, N> {
    /// The marks of a part that adds its steps to `profile`; `between` says which phases are the
    /// exchange between devices or the wait for it.
    pub(crate) fn new(profile: Arc<Profile<N>>, between: [bool; N]) -> Self {
        Self {
            profile,
            on: true,
            events: Vec::new(),
            phases: Vec::new(),
            merges: Vec::new(),
            between,
        }
    }

    /// Starts the marks of a step: what an unflushed step marked is dropped, and the step is
    /// timed unless the profile is paused.
    pub(crate) fn begin(&mut self) {
        self.phases.clear();
        self.merges.clear();
        self.on = !self.profile.paused.load(Ordering::Relaxed);
    }

    /// Records the end of a stretch of the step of `phase` (its number) on `stream`.
    pub(crate) fn mark(
        &mut self,
        device: &B::Device,
        stream: &B::Stream,
        phase: usize,
    ) -> Result<(), ModelError> {
        if !self.on {
            return Ok(());
        }
        let i = self.phases.len();
        if self.events.len() <= i {
            self.events.push(B::Event::timed(device)?);
        }
        self.events[i].record(stream)?;
        self.phases.push(phase);
        Ok(())
    }

    /// Notes that the last mark ended a merge of a tensor split.
    pub(crate) fn mark_merge(&mut self) {
        if self.on {
            self.merges.push(self.phases.len().saturating_sub(1));
        }
    }

    /// Adds the marks of the step that ran last to the profile as `device`'s. Waits for the
    /// device; call it when the step has ended.
    pub(crate) fn flush(&mut self, device: usize) -> Result<(), ModelError> {
        if self.phases.len() > 1 {
            let mut ms = [0.0f64; N];
            let mut merges = Vec::with_capacity(self.merges.len());
            let (mut own, mut exchange, mut next) = (0.0f64, 0.0f64, 0);
            for i in 1..self.phases.len() {
                let elapsed = f64::from(self.events[i].elapsed_ms_since(&self.events[i - 1])?);
                ms[self.phases[i]] += elapsed;
                match self.between[self.phases[i]] {
                    true => exchange += elapsed,
                    false => own += elapsed,
                }
                if self.merges.get(next) == Some(&i) {
                    merges.push([own, exchange]);
                    (own, exchange, next) = (0.0, 0.0, next + 1);
                }
            }
            self.profile.add(device, &ms, &merges);
        }
        self.phases.clear();
        self.merges.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_adds_steps_per_device_and_forgets_on_reset() {
        let profile = Profile::<3>::new();
        profile.add(1, &[1.0, 2.0, 3.0], &[[0.5, 0.25]]);
        profile.add(1, &[1.0, 0.0, 1.0], &[[0.5, 0.25], [1.0, 1.0]]);
        assert_eq!(profile.totals(), vec![(0, [0.0; 3]), (2, [2.0, 2.0, 4.0])]);
        assert_eq!(profile.merges(), vec![vec![], vec![[1.0, 0.5], [1.0, 1.0]]]);
        profile.reset();
        assert!(profile.totals().is_empty());
        assert!(profile.merges().is_empty());
    }
}
