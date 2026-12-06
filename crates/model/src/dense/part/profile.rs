//! The profile of a step's kernels: device time by kind of work ([`Phase`]),
//! added up over steps ([`Profile`]) from events a part records between its
//! kernels when the options ask for a profile (`Options::profile`). The
//! mixture's part keeps a profile of the same kind (`qwen4exp/device/part.rs`);
//! the two become one (issue #50).

use std::sync::{Arc, Mutex};

use ares_gpu::Event as _;
use ares_gpu::Gpu;
use ares_runtime::ModelError;

use super::{CopyTimes, Part};
use crate::dense::DenseArchitecture;

/// What a stretch of a step's kernels is, for [`Profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Matrix products and the preparation of their activations.
    Weights = 0,
    /// Norms, convolution, delta rule, fused activations, gathers, adds.
    Layers = 1,
    /// Attention: preparing q and k, writing K and V, the attention itself.
    Attention = 2,
    /// Sums across devices and hand-overs. For the sums and hand-overs that
    /// make the stream wait inside one call (the push of a few rows, a
    /// hand-over), including the wait for the other device.
    Exchange = 3,
    /// Everything else between the start of a step and its end.
    Other = 4,
    /// The stream idle in front of a merge of a tensor split: the other
    /// devices' partial results are not there yet.
    Wait = 5,
}

/// The phases, in the order of their numbers.
pub const PHASES: [Phase; 6] =
    [Phase::Weights, Phase::Layers, Phase::Attention, Phase::Exchange, Phase::Other, Phase::Wait];

/// Device time per phase and device, added up over steps.
#[derive(Debug, Default)]
pub struct Profile {
    pub(super) inner: Mutex<ProfileData>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ProfileData {
    /// `[device][phase]` milliseconds.
    pub(super) ms: Vec<[f64; 6]>,
    pub(super) steps: Vec<u64>,
    /// `[device][merge of the step]`: the milliseconds of the device's own
    /// work in front of the merge, and of the merge with its waiting.
    pub(super) merges: Vec<Vec<[f64; 2]>>,
    /// `[device]` what the copies of the prefix cache took.
    pub(super) copies: Vec<CopyTimes>,
}

impl Profile {
    /// An empty profile.
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn add(&self, device: usize, ms: &[f64; 6], merges: &[[f64; 2]]) {
        let mut data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if data.ms.len() <= device {
            data.ms.resize(device + 1, [0.0; 6]);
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

    /// Per device and merge of a step under a tensor split, summed over the
    /// steps counted: the milliseconds of the device's own work between the
    /// merge before and this one, and of this merge with its waiting for the
    /// other devices. Merge `j` of a step that is not cut into groups follows
    /// half block `j - 1` (the mixer of block 0 is half 0); merge 0 follows
    /// the embedding.
    pub fn merges(&self) -> Vec<Vec<[f64; 2]>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).merges.clone()
    }

    /// Per device: the steps counted and the milliseconds per phase (indexed
    /// by the phase's number), summed over those steps.
    pub fn totals(&self) -> Vec<(u64, [f64; 6])> {
        let data = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        data.steps.iter().copied().zip(data.ms.iter().copied()).collect()
    }

    /// Forgets everything counted so far.
    pub fn reset(&self) {
        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) = ProfileData::default();
    }
}

/// The marks of one step on a part's stream.
#[derive(Debug)]
pub(super) struct Marks<B: Gpu> {
    pub(super) profile: Arc<Profile>,
    pub(super) events: Vec<B::Event>,
    /// The marks that end a merge of a tensor split.
    pub(super) merges: Vec<usize>,
    /// The phase that ends at each event (the first event starts the step).
    pub(super) phases: Vec<Phase>,
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    // --- profile ---------------------------------------------------------------

    pub(crate) fn mark(&mut self, stream: &B::Stream, phase: Phase) -> Result<(), ModelError> {
        let Some(marks) = &mut self.marks else { return Ok(()) };
        let i = marks.phases.len();
        if marks.events.len() <= i {
            marks.events.push(B::Event::timed(&self.device)?);
        }
        marks.events[i].record(stream)?;
        marks.phases.push(phase);
        Ok(())
    }

    /// Notes that the last mark ended a merge of a tensor split.
    pub(super) fn mark_merge(&mut self) {
        if let Some(marks) = &mut self.marks {
            marks.merges.push(marks.phases.len().saturating_sub(1));
        }
    }

    /// Adds the marks of the last step to the profile. The step must have
    /// run: the next step's enqueue calls this, and a caller that reads the
    /// profile after the last step does.
    pub fn flush_profile(&mut self) -> Result<(), ModelError> {
        self.mtp_flush()?;
        let Some(marks) = &mut self.marks else { return Ok(()) };
        if marks.phases.len() > 1 {
            let mut ms = [0.0f64; 6];
            let mut merges = Vec::with_capacity(marks.merges.len());
            let (mut own, mut exchange, mut next) = (0.0f64, 0.0f64, 0);
            for i in 1..marks.phases.len() {
                let elapsed = f64::from(marks.events[i].elapsed_ms_since(&marks.events[i - 1])?);
                ms[marks.phases[i] as usize] += elapsed;
                match marks.phases[i] {
                    Phase::Exchange | Phase::Wait => exchange += elapsed,
                    _ => own += elapsed,
                }
                if marks.merges.get(next) == Some(&i) {
                    merges.push([own, exchange]);
                    (own, exchange, next) = (0.0, 0.0, next + 1);
                }
            }
            marks.profile.add(self.index, &ms, &merges);
        }
        marks.phases.clear();
        marks.merges.clear();
        Ok(())
    }
}
