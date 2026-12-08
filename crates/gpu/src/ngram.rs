//! The device part of the hashed n-gram embedding (the `qwen4exp` architecture's n-gram
//! block): the decode of the table rows the host fetched, the gate, the dilated convolution
//! over the sequences' histories and their commit, with `ares_cuda::Q4Kernels`'s methods (read
//! `ares_cuda::q4` for what they compute). Both backends have them: `ares-vulkan`'s
//! `Q4Kernels` has the same entry points with the same arguments.

use ares_core::GgmlType;

use crate::{CommitSet, DevicePtr, Gpu, NgramShape, Result, StepDims};

/// The n-gram block's kernels on a device, with `ares_cuda::Q4Kernels`'s methods of these
/// names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait NgramKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    unsafe fn ngram_decode(
        &self,
        stream: &B::Stream,
        shape: NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn ngram_gate(
        &self,
        stream: &B::Stream,
        shape: NgramShape,
        eps: f32,
        key: DevicePtr,
        value: DevicePtr,
        r: DevicePtr,
        norm_key: DevicePtr,
        norm_query: DevicePtr,
        norm_conv: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        gate_out: Option<DevicePtr>,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn ngram_window(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        taps_type: GgmlType,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()>;
    unsafe fn ngram_commit(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        which: CommitSet,
        nrm: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()>;
}
