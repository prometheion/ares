//! Attention over the stored K/V formats (`ares_cuda::AttentionKernels`) and its plan.
//!
//! The formats, geometry, rows and buffers are `ares-cuda`'s plain data; the planner, its
//! configuration and its plan are each backend's own (their items have other shapes), behind
//! the traits here.

use std::ops::Range;

use crate::{AttendBuffers, CacheFormat, CacheGeometry, DevicePtr, Gpu, Result};

/// The attention kernels of a device, with `ares_cuda::AttentionKernels`'s methods.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name. A backend
/// without the far pool of K and V beyond VRAM refuses a far pool that is not null.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait AttentionKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    fn device(&self) -> &B::Device;
    /// How the planner cuts a step on this device: for the workgroups it runs at once.
    fn plan_config(&self) -> B::PlanConfig;
    unsafe fn attend(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        plan: &B::PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
    ) -> Result<()>;
    unsafe fn append(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        rows: DevicePtr,
        n_rows: u32,
        k: DevicePtr,
        v: DevicePtr,
        tables: DevicePtr,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
    unsafe fn convert(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        jobs: DevicePtr,
        n_jobs: u32,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
    unsafe fn encode_tile_f32(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        rows: u32,
        head_dim: u32,
        format: CacheFormat,
        use_mean: bool,
        mean_out: DevicePtr,
        rows_out: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
}

/// How a planner cuts the work (`ares_cuda::PlanConfig`, `ares_vulkan::PlanConfig`), with the
/// bounds that size the room for its plans.
pub trait PlanConfig: Copy + Send + Sync + std::fmt::Debug {
    /// The work-groups (CUDA: blocks) a step aims for, which sizes the room for partial
    /// states.
    fn target_blocks(&self) -> u32;
    fn state_slots_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64;
    fn row_slots_bound(cells: u32) -> u64;
    fn plan_bytes_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64;
}

/// The planner of a step's attention (`ares_cuda::Planner`).
pub trait Planner<B: Gpu>: Sized {
    fn new(geo: CacheGeometry, cfg: B::PlanConfig, n_rows: u32) -> Self;
    fn dense(&mut self, table: u32, entries: &[u32], first_row: u32, n_rows: u32, pos0: u32);
    fn window(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        swap: Option<(u32, u32)>,
    );
    fn sparse(&mut self, table: u32, entries: &[u32], row: u32, pos: u32, ranges: &[Range<u32>]);
    fn finish(self) -> B::Plan;
}

/// A finished plan (`ares_cuda::Plan`).
pub trait Plan<B: Gpu>: Clone + Send + std::fmt::Debug {
    /// Bytes of state scratch the plan needs.
    fn state_bytes(&self, geo: &CacheGeometry) -> u64;
    /// The state slots it uses.
    fn state_slots(&self) -> u32;
    /// The bytes of its arrays as the kernels read them.
    fn bytes(&self) -> u64;
    /// Writes the arrays into `dst` (at least [`Plan::bytes`]).
    fn write(&self, dst: &mut [u8]);
    /// The arrays in a buffer of their own on `device`.
    fn upload(&self, device: &B::Device) -> Result<B::PlanBuffers>;
    /// The plan's buffers for arrays the caller wrote at `base` with [`Plan::write`].
    ///
    /// # Safety
    ///
    /// `base` must hold the bytes [`Plan::write`] wrote while the buffers are used.
    unsafe fn on_device(&self, base: DevicePtr) -> B::PlanBuffers;
}

/// A plan on a device (`ares_cuda::PlanBuffers`).
pub trait PlanBuffers: Send + Sync + std::fmt::Debug {
    /// The rows' records (`AttnRow`), which the merge and the kernels after attention read.
    fn rows(&self) -> DevicePtr;
}
