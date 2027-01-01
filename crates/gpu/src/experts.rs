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
//! they lie in RAM (`far`, and so the price of one, #214).

use crate::{
    DevicePtr, ExpertChoice, ExpertSample, ExpertShape, ExpertTable, Gpu, InRamPrice, PlannedRows,
    Prune, PruneLayer, Result, RowsChoice, RowsForm, RowsSection,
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
        bias: Option<DevicePtr>,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()>;
    unsafe fn route_pruned(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        bias: Option<DevicePtr>,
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
        bias: Option<DevicePtr>,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()>;
    unsafe fn predict(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        routers: &[(DevicePtr, Option<DevicePtr>)],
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
        bias: Option<DevicePtr>,
        record: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
    unsafe fn pick_rows_into(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        bias: Option<DevicePtr>,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
    ) -> Result<()>;
    unsafe fn experts(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: ExpertTable,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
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
    /// Loads the kernels on the device of `kernels`, whose dense tile kernels say which family
    /// of the experts' kernels the device runs (Vulkan: on cooperative matrices or on tiles).
    fn load(device: &B::Device, kernels: &B::Kernels) -> Result<Self>;
    /// Why `device` cannot run these kernels, if it cannot: its steps then take the rows of the
    /// decode kernels ([`ExpertKernels`]) at most.
    fn unsupported(device: &B::Device) -> Option<String>;
    /// Makes the kernels of the experts of `shapes` now where the backend makes a kernel at its
    /// first launch, so that no prompt pays for it.
    fn prepare(&self, shapes: &[ExpertShape]) -> Result<()>;
    /// Measures which of their kernels run experts of `shapes` on the device, where a backend has several
    /// that differ in their arithmetic (`ares_cuda::ExpertRowKernels::measure`). Without it the most exact run, as
    /// they do for the shapes it returns, which there was no room to measure.
    fn measure(&self, shapes: &[ExpertShape]) -> Result<Vec<ExpertShape>>;
    /// The form of the rows that a call for experts of `shape` reads whose plan has items of up to `tile`
    /// pairs.
    fn rows_form(&self, shape: &ExpertShape, tile: u32) -> RowsForm;
    /// What was measured for experts of `shape` at items of `tile` pairs.
    fn rows_choice(&self, shape: &ExpertShape, tile: u32) -> Option<RowsChoice>;
    /// Where the parts of `n_rows` rows of `form` lie, each at the same place for every row: the values,
    /// the scales of a row's chunks where the form has them, the row's factor.
    fn rows_sections(shape: &ExpertShape, form: RowsForm, n_rows: u32) -> [RowsSection; 3];
    /// Makes `n_rows` rows of `form` at `rows` of the f32 `values`.
    unsafe fn prepare_rows(
        &self,
        kernels: &B::Kernels,
        stream: &B::Stream,
        shape: &ExpertShape,
        form: RowsForm,
        n_rows: u32,
        values: DevicePtr,
        rows: DevicePtr,
    ) -> Result<()>;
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
        addresses: ExpertTable,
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
        addresses: ExpertTable,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()>;
    /// The bytes [`ExpertRowKernels::planned_experts`] needs for the hidden values of up to `pairs`
    /// pairs of up to `n_rows` rows: no fewer need more.
    fn planned_hidden_bytes(shape: &ExpertShape, n_rows: u32, pairs: u32) -> u64;
    unsafe fn planned_experts(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        n_rows: u32,
        plan: PlannedRows,
        addresses: ExpertTable,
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
        addresses: ExpertTable,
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
}
