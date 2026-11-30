//! The sampler on the device (`ares_cuda::SamplerKernels`): every step of a pick, held to
//! `ares_sampler`'s reference bit for bit on both backends.

use ares_sampler::SampleRow;

use crate::{DevicePtr, Gpu, Result, SampleBatch};

/// Which kernels the picks of a batch run (`ares_cuda::SamplePlan`): made from the rows' settings.
pub trait SamplePlan: Copy + Send + Sync + std::fmt::Debug {
    fn of<'a>(rows: impl IntoIterator<Item = &'a SampleRow>) -> Self;
    /// Whether a row of the batch reports probabilities.
    fn logprobs(&self) -> bool;
}

/// The sampler's kernels on a device, with `ares_cuda::SamplerKernels`'s methods.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait SamplerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    fn device(&self) -> &B::Device;
    fn scratch_bytes(rows: u32) -> u64;
    fn exchange_values(rows: u32, devices: u32) -> u32;
    unsafe fn clear(&self, stream: &B::Stream, scratch: DevicePtr, rows: u32) -> Result<()>;
    unsafe fn invert(
        &self,
        stream: &B::Stream,
        tokens: DevicePtr,
        n_local: u32,
        inverse: DevicePtr,
        vocab: u32,
    ) -> Result<()>;
    unsafe fn scores(
        &self,
        stream: &B::Stream,
        batch: &SampleBatch,
        pairs: DevicePtr,
        n: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// Every part of the picks of `batch`; `exchange` adds up the values of all devices where
    /// the parts meet (a sum across devices, or nothing on one).
    unsafe fn sample<E: From<crate::Error>>(
        &self,
        stream: &B::Stream,
        batch: &SampleBatch,
        plan: B::SamplePlan,
        exchange: impl FnMut(DevicePtr, u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E>;
    unsafe fn draft_put(
        &self,
        stream: &B::Stream,
        picks: DevicePtr,
        n: u32,
        next_tokens: DevicePtr,
        n_next: u32,
        record_tokens: DevicePtr,
        record_rows: DevicePtr,
        drafts: DevicePtr,
        draft_at: DevicePtr,
    ) -> Result<()>;
    unsafe fn gather_hidden(
        &self,
        stream: &B::Stream,
        dst: DevicePtr,
        src: DevicePtr,
        index: DevicePtr,
        n: u32,
        d: u32,
    ) -> Result<()>;
}
