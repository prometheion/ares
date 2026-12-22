//! The image tower's kernels (the `qwen3vl_merger` and `muse-glimmer-1.5` projectors): what
//! their passes need besides the
//! matrix products, with `ares_cuda::TowerKernels`'s methods (read `ares_cuda::tower` for what
//! they compute). Both backends have them: `ares-vulkan`'s `TowerKernels` has the same entry
//! points with the same arguments and the same semantics (its module says where the numbers
//! differ), so the tower of `ares-model` is written once.

use crate::{DevicePtr, Gpu, HeadShape, PositionGrid, Result};

/// The tower's kernels on a device, with `ares_cuda::TowerKernels`'s methods of these names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait TowerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    /// Loads the kernels on a device for a tower whose heads have `head_dim` values, given the
    /// weight kernels of the same device (on Vulkan the kernel of the attention is chosen by
    /// them and by a check at load on the head size). A device that cannot run the tower is
    /// refused here, with the reason.
    fn load(device: &B::Device, kernels: &B::Kernels, head_dim: u32) -> Result<Self>;

    /// Whether [`TowerKernels::attention`] has a kernel for heads of `head_dim` values.
    fn has_attention(head_dim: u32) -> bool;

    /// Makes what the kernels need before their first launch (on Vulkan the pipelines), so
    /// that no pass pays for it.
    fn prepare(&self) -> Result<()>;

    /// What the attention runs on on this device, for the load log: on Vulkan which kernel the
    /// check at load picked and what it measured (cooperative matrices or tiles in shared
    /// memory, and why), on CUDA the one kernel it has.
    fn attention_note(&self) -> String;

    unsafe fn norm_f16(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        group: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()>;

    unsafe fn gelu_f16(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn residual(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        y: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn place(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        bias: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()>;

    unsafe fn positions(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        bias: DevicePtr,
        table: DevicePtr,
        grid: PositionGrid,
    ) -> Result<()>;

    unsafe fn rotate_heads(
        &self,
        stream: &B::Stream,
        qkv: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        nx: u32,
        step: f32,
    ) -> Result<()>;

    unsafe fn attention(
        &self,
        stream: &B::Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        scale: f32,
    ) -> Result<()>;

    unsafe fn attention_window(
        &self,
        stream: &B::Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()>;

    unsafe fn norm_f32(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()>;

    unsafe fn gelu_erf_f16(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn positions_at(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        table: DevicePtr,
        pos: DevicePtr,
        n: u32,
        side: u32,
        pw: u32,
        ph: u32,
    ) -> Result<()>;

    unsafe fn rotate_planes(
        &self,
        stream: &B::Stream,
        planes: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
    ) -> Result<()>;

    unsafe fn gather(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        index: DevicePtr,
        n_rows: u32,
        width: u32,
    ) -> Result<()>;
}
