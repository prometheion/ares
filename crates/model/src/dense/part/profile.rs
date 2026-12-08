//! The dense pipeline's phases of a step's kernels ([`Phase`]) for the pipelines' profile
//! ([`Profile`], `pipeline/profile.rs`), which a part adds its steps to from events it records
//! between its kernels when the options ask for a profile (`Options::profile`).

use ares_gpu::Gpu;
use ares_runtime::ModelError;

use super::Part;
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

/// The phases that are a merge's exchange with the other devices or its wait for them.
pub(super) const BETWEEN: [bool; 6] = [false, false, false, true, false, true];

/// Device time per phase and device, added up over steps (the pipelines' profile with the dense
/// pipeline's phases).
pub type Profile = crate::pipeline::profile::Profile<6>;

/// The marks of one step on a part's stream.
pub(super) type Marks<B> = crate::pipeline::profile::Marks<B, 6>;

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    // --- profile ---------------------------------------------------------------

    pub(crate) fn mark(&mut self, stream: &B::Stream, phase: Phase) -> Result<(), ModelError> {
        match &mut self.marks {
            Some(marks) => marks.mark(&self.device, stream, phase as usize),
            None => Ok(()),
        }
    }

    /// Notes that the last mark ended a merge of a tensor split.
    pub(super) fn mark_merge(&mut self) {
        if let Some(marks) = &mut self.marks {
            marks.mark_merge();
        }
    }

    /// Adds the marks of the last step to the profile. The step must have
    /// run: the next step's enqueue calls this, and a caller that reads the
    /// profile after the last step does.
    pub fn flush_profile(&mut self) -> Result<(), ModelError> {
        self.mtp_flush()?;
        match &mut self.marks {
            Some(marks) => marks.flush(self.index),
            None => Ok(()),
        }
    }
}
