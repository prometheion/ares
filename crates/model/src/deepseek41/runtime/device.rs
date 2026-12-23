//! One device's part behind the runtime's [`DeviceModel`] interface.

use ares_runtime::{
    DeviceModel, DeviceTransfer, Logits, ModelError, SequenceFault, StepContext, TransferContext,
};

use crate::deepseek41::runtime::part::Part;
use crate::mixture::MixtureGpu;

/// The device model of a `deepseek41` model on one device.
pub struct DeepSeek41Device<B: MixtureGpu> {
    part: Part<B>,
    n_vocab: u32,
}

impl<B: MixtureGpu> std::fmt::Debug for DeepSeek41Device<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41Device").field("vocab", &self.n_vocab).finish_non_exhaustive()
    }
}

impl<B: MixtureGpu> DeepSeek41Device<B> {
    pub(crate) fn new(part: Part<B>, n_vocab: u32) -> Self {
        Self { part, n_vocab }
    }

    /// What the routers pruned since the last call.
    pub fn take_prune_stats(&mut self) -> crate::mixture::PruneStats {
        self.part.take_prune_stats()
    }
}

impl<B: MixtureGpu> DeviceModel<B> for DeepSeek41Device<B> {
    fn logits_per_row(&self) -> u32 {
        self.n_vocab
    }

    fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let r = self.part.enqueue(step);
        r
    }

    fn transfer(
        &mut self,
        cx: &TransferContext<'_, B>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.part.transfer(cx.stream, cx.pages, item)
    }

    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.part.take_faults(out);
    }

    fn step_failed(&mut self, _stream: &B::Stream) {
        self.part.clear_faults();
    }
}
