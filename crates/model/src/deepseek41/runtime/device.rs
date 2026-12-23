//! One device's part behind the runtime's [`DeviceModel`] interface.

use ares_gpu::Gpu;
use ares_runtime::{DeviceModel, Logits, ModelError, SequenceFault, StepContext};

use crate::deepseek41::runtime::part::Part;

/// The device model of a `deepseek41` model on one device.
pub struct DeepSeek41Device<B: Gpu> {
    part: Part<B>,
    n_vocab: u32,
}

impl<B: Gpu> std::fmt::Debug for DeepSeek41Device<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41Device").field("vocab", &self.n_vocab).finish_non_exhaustive()
    }
}

impl<B: Gpu> DeepSeek41Device<B> {
    pub(crate) fn new(part: Part<B>, n_vocab: u32) -> Self {
        Self { part, n_vocab }
    }
}

impl<B: Gpu> DeviceModel<B> for DeepSeek41Device<B> {
    fn logits_per_row(&self) -> u32 {
        self.n_vocab
    }

    fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        self.part.enqueue(step)
    }

    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.part.take_faults(out);
    }

    fn step_failed(&mut self, _stream: &B::Stream) {
        self.part.clear_faults();
    }
}
