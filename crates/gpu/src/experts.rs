//! The routed experts of a mixture of experts (the mixture pipeline's feed-forward half): the
//! router of a layer, the picks and the route record, the prediction of later layers' picks,
//! the drafter's bytes of present experts, and the experts themselves, for the rows of a decode
//! step ([`ExpertKernels`]) and for any number of rows ([`ExpertRowKernels`]), with
//! `ares_cuda::ExpertKernels`'s and `ares_cuda::ExpertRowKernels`'s methods (read
//! `ares_cuda::experts` for what they compute and for the rules of the slot table, the far
//! experts and the host share, which are the handoff points of the expert store).
//!
//! The shapes, choices and records of the calls are `ares-cuda`'s plain data, as everywhere in
//! this crate; the Vulkan side converts them into its twins (`tests/expert_twins.rs` holds the
//! twins to each other). What Vulkan does not have it refuses by name: the experts read where
//! they lie in RAM (`far`, and so the price of one, #214) and the many-row kernels.

use crate::{
    DevicePtr, ExpertChoice, ExpertSample, ExpertShape, Gpu, InRamPrice, Prune, PruneLayer, Result,
};

/// The router and the decode kernels of the experts on a device, with
/// `ares_cuda::ExpertKernels`'s methods of these names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait ExpertKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    /// How the kernels run layers of `shape` on this device: what [`ExpertKernels::measure`] or
    /// [`ExpertKernels::keep_choice`] chose, else [`ExpertChoice::DEFAULT`].
    fn choice(&self, shape: &ExpertShape) -> ExpertChoice;
    fn keep_choice(&self, shape: &ExpertShape, choice: ExpertChoice);
    /// Measures which of the kernels (all of the same bits) run the layers of `shape`, once per
    /// device and shape in the process. A backend with one form of the kernels chooses it.
    fn measure(&self, shape: &ExpertShape, samples: &[ExpertSample<'_>]) -> Result<ExpertChoice>;
    /// The order of the hidden values of a pair in the scratch (`ares_cuda::hidden_position`).
    fn hidden_order(&self, shape: &ExpertShape) -> u32;
    /// The page-locked bytes [`ExpertKernels::price_in_ram`] takes for a moment.
    fn price_in_ram_bytes(shape: &ExpertShape) -> u64;
    /// What an expert read where it lies in RAM costs a step on this device (#219). Refused by
    /// name on a backend whose kernels read no experts in RAM.
    fn price_in_ram(&self, shape: &ExpertShape) -> Result<InRamPrice>;
    unsafe fn route(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()>;
    /// As `ares_cuda::ExpertKernels::route_sqrt_softplus`: the DeepSeek-V4.1
    /// router with `sqrt(softplus(logit))` scores, f32 bias, top-k and weights
    /// scaled by `route_scale`; Vulkan refuses it by name.
    unsafe fn route_sqrt_softplus(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        bias: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        route_scale: f32,
    ) -> Result<()>;
    unsafe fn route_pruned(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        prune: &Prune,
        layer: &PruneLayer,
    ) -> Result<()>;
    unsafe fn logits(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn select(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()>;
    unsafe fn predict(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        routers: &[DevicePtr],
        act: DevicePtr,
        logits: DevicePtr,
        lists: DevicePtr,
        list_bytes: u64,
        n_rows: u32,
        token: u32,
    ) -> Result<()>;
    unsafe fn present(
        &self,
        stream: &B::Stream,
        slot_table: DevicePtr,
        present: DevicePtr,
        n_experts: u32,
    ) -> Result<()>;
    unsafe fn count_picks(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        record: DevicePtr,
        counts: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn logits_rows(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn pick_rows(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn pick_rows_into(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
    ) -> Result<()>;
    /// As `ares_cuda::ExpertKernels::pick_rows_into_sqrt_softplus`: the
    /// DeepSeek-V4.1 router's picks and weights into a record of
    /// `record_rows` rows at row offset `row0`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pick_rows_into_sqrt_softplus(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        bias: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
        route_scale: f32,
    ) -> Result<()>;
    unsafe fn experts(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: DevicePtr,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
    ) -> Result<()>;
    /// As `ares_cuda::ExpertKernels::experts_clamped`: when `lim > 0`, the gate
    /// is capped at `lim` and the up value clamped to `[-lim, lim]` before
    /// `silu(gate) * up`; Vulkan refuses it by name.
    #[allow(clippy::too_many_arguments)]
    unsafe fn experts_clamped(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: DevicePtr,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
        lim: f32,
    ) -> Result<()>;
}

/// The experts for any number of rows (prompts and windows): the picks sorted by expert on
/// the device into a plan, and tile kernels over the plan's items, with
/// `ares_cuda::ExpertRowKernels`'s methods of these names. The routed experts of a row add
/// up in fixed point (`ares_cuda::ExpertShape::rows_sum_bytes`), the same bits in any order,
/// and [`ExpertRowKernels::rows_sum_fold`] adds them to the rows' outputs.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait ExpertRowKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    /// The tile (pairs of an item, one of `ares_cuda::ROWS_TILES`) the kernels take for
    /// `n_rows` rows of `shape`.
    fn tile_for(shape: &ExpertShape, n_rows: u32) -> u32;
    unsafe fn plan_rows(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        record: DevicePtr,
        plan: DevicePtr,
        token: u32,
    ) -> Result<()>;
    unsafe fn rows_gate_up(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()>;
    unsafe fn rows_down(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()>;
    unsafe fn rows_sum_add(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        sum: DevicePtr,
        x: DevicePtr,
    ) -> Result<()>;
    unsafe fn rows_sum_fold(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        out: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()>;
    unsafe fn rows_experts(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee covers both launches.
        unsafe {
            self.rows_gate_up(stream, shape, n_rows, tile, addresses, plan, act, hidden)?;
            self.rows_down(stream, shape, n_rows, tile, addresses, plan, act, hidden, sum)
        }
    }
    /// As `ares_cuda::ExpertRowKernels::rows_gate_up_clamped`: when `lim > 0`,
    /// the gate is capped at `lim` and the up value clamped to `[-lim, lim]`
    /// before `silu(gate) * up`; no backend has it on Vulkan.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_gate_up_clamped(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        lim: f32,
    ) -> Result<()>;
    /// As `ares_cuda::ExpertRowKernels::rows_experts_clamped`: gate and up with
    /// the clamp, then down unchanged.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_experts_clamped(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
        lim: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee covers both launches.
        unsafe {
            self.rows_gate_up_clamped(
                stream, shape, n_rows, tile, addresses, plan, act, hidden, lim,
            )?;
            self.rows_down(stream, shape, n_rows, tile, addresses, plan, act, hidden, sum)
        }
    }
}
