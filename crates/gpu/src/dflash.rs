//! The DFlash drafter's own kernels (`ares_cuda::DflashKernels`): its taps of the model's
//! residual stream, its convolution, heads, ring of keys and values, attention, SwiGLU and the
//! selector of its drafts. They are not built on Vulkan: `load` refuses there by name, so a
//! model that asks for the drafter on a Vulkan device is refused at open.

use crate::{DevicePtr, Gpu, Result, Ring, Selector};

/// The DFlash drafter's kernels on a device, with `ares_cuda::DflashKernels`'s methods.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait DflashKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    unsafe fn tap(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        n: u32,
        stream_pitch: u64,
        row_pitch: u32,
        dst: DevicePtr,
        dst_pitch: u32,
        d: u32,
        rows: u32,
    ) -> Result<()>;
    unsafe fn conv(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        dynamic: DevicePtr,
        base: DevicePtr,
        y: DevicePtr,
        d: u32,
        group: u32,
        kernel: u32,
        side: u32,
        block: u32,
        rows: u32,
    ) -> Result<()>;
    unsafe fn head_norm_rope(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        norm: Option<DevicePtr>,
        heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> Result<()>;
    unsafe fn head_norm_rope_qk(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        q_norm: Option<DevicePtr>,
        q_heads: u32,
        k: DevicePtr,
        k_norm: Option<DevicePtr>,
        k_heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> Result<()>;
    unsafe fn final_norm(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        block: u32,
        positions: u32,
        sequences: u32,
        eps: f32,
    ) -> Result<()>;
    unsafe fn ring_write(
        &self,
        stream: &B::Stream,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        slots: DevicePtr,
        positions: DevicePtr,
        layer: u32,
        rows: u32,
    ) -> Result<()>;
    unsafe fn attend(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        out: DevicePtr,
        seqs: DevicePtr,
        scratch: DevicePtr,
        layer: u32,
        window: u32,
        block: u32,
        causal: bool,
        heads: u32,
        kv_heads: u32,
        sequences: u32,
    ) -> Result<()>;
    unsafe fn swiglu(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()>;
    unsafe fn top(
        &self,
        stream: &B::Stream,
        logits: DevicePtr,
        n: u32,
        stride: u32,
        k: u32,
        cols: DevicePtr,
        vals: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
    ) -> Result<()>;
    unsafe fn select(
        &self,
        stream: &B::Stream,
        cols: DevicePtr,
        vals: DevicePtr,
        gate: DevicePtr,
        head_tokens: DevicePtr,
        selector: &Selector,
        positions: u32,
        seqs: DevicePtr,
        lattice: DevicePtr,
        record_tokens: DevicePtr,
        drafts: DevicePtr,
        probs: DevicePtr,
        sequences: u32,
    ) -> Result<()>;
    unsafe fn tree(
        &self,
        stream: &B::Stream,
        vals: DevicePtr,
        lattice: DevicePtr,
        seqs: DevicePtr,
        k: u32,
        positions: u32,
        tree: DevicePtr,
        sequences: u32,
    ) -> Result<()>;
}
