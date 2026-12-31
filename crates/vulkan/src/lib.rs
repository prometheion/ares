//! The Vulkan device layer of the engine.
//!
//! This crate is the only place that talks to Vulkan. It has the role of
//! `ares-cuda` and, where Vulkan has an equivalent, the same surface:
//!
//! - [`devices`] describes the hardware without creating a logical device.
//! - [`Device`] opens one. [`DeviceBuffer`] and [`StagingBuffer`] own memory
//!   on it and next to it.
//! - [`Stream`] and [`Event`] order work on a device, by recording commands
//!   into batches (see the [`Stream`] docs for the design).
//! - [`Kernels`] holds the engine's weight kernels on a device, behind one call
//!   ([`Kernels::product`]) for a matrix in either [`Layout`]. In the file's layout:
//!   the decode kernels for every type a GGUF file can carry (integer dot products
//!   on the quantized data, one pipeline per number of activation rows) and the
//!   tile kernels on the tensor cores (`VK_KHR_cooperative_matrix`), or on tiles in shared
//!   memory where the device has none or they measured faster. In the device
//!   layout (twelve types, the bytes `ares_quant::layout` specifies and CUDA makes
//!   too): one family on the tensor cores for every number of rows, from one copy
//!   of the matrix, where the device's cooperative matrices allow it
//!   ([`Kernels::layout_for`]). A device without cooperative matrices keeps the
//!   file's layout.
//! - [`TowerKernels`] holds what the image tower of a vision projector computes besides its
//!   products: norms and GELU as f16 activations, the residual, the position table, the rotation
//!   of query and key, and the attention over the patches of an image.
//! - [`LayerKernels`] holds what a model computes between its products (embedding
//!   gather, norms, convolution window, the gated delta rule, the fused norm and
//!   SwiGLU, the rotary table), driven by the same step record as CUDA's.
//!
//! It deliberately has no tensor type and no graph. A model's forward pass is
//! ordinary code that enqueues kernels on streams; shapes are arguments, so a
//! batch of any shape runs without rebuilding anything. To keep that true on
//! Vulkan, kernels receive buffer addresses (`VK_KHR_buffer_device_address`)
//! and sizes in push constants: no pipeline is made and no descriptor is
//! written by a launch.
//!
//! # Against `ares-cuda`
//!
//! Same: `devices`, `device_count`, `DeviceInfo` (with a Vulkan UUID that
//! equals CUDA's for the same NVIDIA GPU), `Device`, `mem_info`, `MemInfo`,
//! `Wait`, `DeviceBuffer` (`new`, `slice`, bounds-checked synchronous `write`
//! and `read`), `DevicePtr`, `Stream` (`synchronize`, `is_idle`, `wait_event`,
//! `copy`, `fill`), `Event` (`new`, `timed`, `record`, `is_done`,
//! `synchronize`, `elapsed_ms_since`), `Module`, `Function`, `Args`, `Kernels`
//! with the same first four kernels, arguments, limits and results, the weight
//! layouts ([`Layout`], [`ActivationForm`], `layout_for`, `layout_bytes`,
//! `rearrange`, `measure_layout`, `activation_form`, `prepare_activations`,
//! `product`) and [`LayerKernels`] with CUDA's step record.
//!
//! Different, because Vulkan is:
//!
//! - `Device::open(index)` has no `Wait`; `open_with` takes one.
//! - A stream is a recorder: work is recorded and submitted in batches, and
//!   `flush` exists to submit early. There are no stream priorities (the
//!   device has one queue).
//! - [`PinnedBuffer`], [`HostRegistration`] and `copy_from_host` / `copy_to_host`
//!   take CUDA's calls, over imports of the host memory into every open device (the
//!   `host` module), except on AMD's drivers, which take no imported host pages and use
//!   memory the driver allocates ([`Device::host_rule`], [`PinnedBuffer::allocated`], #438);
//!   a pointer outside such memory is refused rather than copied through a
//!   buffer of the driver. `StagingBuffer` with `copy_from_staging` / `copy_to_staging`
//!   names the buffer on the host side. `fill` works on aligned 32-bit words.
//! - `Function::launch` takes no block size or shared memory size (they are
//!   part of the shader).
//! - `PciAddress` has a `function`; `DeviceInfo` has the vendor, the device
//!   type, the Vulkan version, the driver version and the subgroup width.
//! - One launch of a decode kernel takes at most [`MAX_BATCH`] rows; [`Kernels::product`] takes
//!   more rows for a matrix in the file's layout on the prefill kernels (on cooperative matrices
//!   or on tiles in shared memory), and refuses them only on a device that has neither (no
//!   `shaderFloat16`, or too little shared memory), where [`Kernels::matmul_decode`] runs them
//!   in batches.
//! - Pipelines of the weight and layer kernels are made on first use;
//!   [`Kernels::prepare`] and [`LayerKernels::prepare`] make them ahead of a step.
//! - [`SamplerKernels`] is the sampler of `ares-cuda`'s `SamplerKernels` with the same steps,
//!   records and exchange between devices, held to `ares-sampler`'s reference bit for bit
//!   (see the `sampler` module), also on a device without `shaderFloat64`. It needs 32 KiB of
//!   shared memory and workgroups of 256 invocations, and a device without them is refused at
//!   load.
//! - [`ExpertKernels`] has the router and the decode kernels of the experts with CUDA's entry
//!   points (one form per type and number of rows, and a bounded wait for a missing expert; see
//!   the `experts` module), and [`Q4Kernels`] the stream mixers' pointwise kernels, the n-gram
//!   block and the indexer of `qwen4exp` (the `q4` module). Still missing: the many-row expert
//!   kernels, the stream mixer's fused read, the far pool of the attention kernels and the
//!   exchange between two devices on every layer (`docs/dev/architecture/vulkan.md`, "The
//!   mixture models' kernels").
//! - Dropping a [`DeviceBuffer`], [`StagingBuffer`] or [`Function`] waits for
//!   the whole device (the way `cuMemFree` does), after flushing every stream.
//!
//! Several devices: [`Mesh`] sums partial results across devices and [`Lane`]
//! hands activations from one to the next, in the way of the CUDA layer's
//! `Mesh` and `Lane`, over whichever route the drivers allow (see the `mesh`
//! module's docs for what each route needs and what this machine's driver
//! does). What the layers below provide: [`SharedTimeline`] (a timeline
//! semaphore several devices share, the one cross-device event Vulkan has),
//! [`DeviceBuffer::import_host`] and [`HostPages`] (page-aligned host memory
//! imported by several devices), [`DeviceBuffer::new_exportable`],
//! [`DeviceBuffer::export`] and [`DeviceBuffer::import`] (video memory of one
//! device used by another, where the driver honours it). There is still no
//! `peer_access`, `enable_peer_access` or `Stream::copy_peer`: Vulkan has no
//! peer copy between logical devices (device groups would, see
//! [`device_groups`]; they are not built).

mod attention;
mod device;
mod dflash;
#[cfg(test)]
mod division;
mod error;
mod expert_rows;
mod experts;
mod fault;
mod gate;
mod host;
mod instance;
mod kernels;
mod layers;
mod memory;
mod mesh;
mod module;
mod multiprocessors;
mod placement;
mod prefill;
mod profile;
mod q4;
mod report;
mod sampler;
#[cfg(test)]
mod soft_double;
mod stream;
mod testing;
mod timeline;
mod tower;
mod transfer;
mod weights;

pub use ares_core::attention::{
    ATTN_STATUS_DIRECT_MEAN, ATTN_STATUS_NONFINITE, ATTN_STATUS_OVERFLOW, AttnItem, AttnRow,
    CacheFormat, ENTRY_CELLS, FAR_ENTRY, PlanLayout,
};
pub use ares_core::dflash::{
    DFLASH_HEAD_DIM, DFLASH_MAX_BLOCK, DFLASH_MAX_RANK, DFLASH_MAX_TOP_K, DflashSelect, DflashSeq,
    DflashTreeNode, Ring, Selector,
};
pub use ares_core::layers::{
    AttentionShape, CommitSet, EmbedRows, KeptRows, NormKind, RopeParams, RopeYarn, Segment,
    StateFormat, StepDims, StepRecord, StreamRead, Wire, partial_wire_bytes,
};
pub use ares_core::sampler::{Descent, PassMode, Phase, SAMPLE_MAX_VOCAB, SampleStep};
pub use ares_core::tower::{HeadShape, PositionGrid};
pub use ares_core::{Activation, BiasOn, DevicePtr, ExpertForm, RouterForm, Score};
pub use ares_core::{GatedNorm, OutputGate, RecurrentShape};
pub use ares_sampler::{SampleBatch, SamplePlan};
pub use attention::{
    AttendBuffers, AttentionKernels, AttnShape, CacheGeometry, FarTable, Plan, PlanBuffers,
    PlanConfig, Planner,
};
pub use device::{
    ComponentType, CooperativeMatrix, Device, DeviceInfo, DeviceType, MemInfo, PciAddress, Wait,
    device_count, devices,
};
pub use dflash::DflashKernels;
pub use error::{Error, HeapState, Result};
pub use expert_rows::{
    ExpertRowKernels, PlannedRows, ROWS_TILES, RowsItem, RowsPlan, RowsPlanLayout,
};
pub use experts::{
    EXPERT_DEFAULT_POLLS, EXPERT_MAX_EXPERTS, EXPERT_MAX_K, EXPERT_MAX_POLLS, ExpertChoice,
    ExpertKernels, ExpertSample, ExpertShape, HostShare, NearEntry, PredictedList, Prune,
    PruneLayer, PruneRule, PruneWeights, RouteGroup, RouteRecord,
};
pub use fault::{DeviceFault, FaultAddress, FaultReport, VendorFault};
pub use gate::{Architecture, MatrixGate};
pub use host::{HostRegistration, PinnedBuffer, reaches};
pub use instance::{
    AllocateWhy, HostRule, check_cooperative_matrices, require_subgroup_size,
    with_processor_devices, without_cooperative_matrices, without_doubles,
};
pub use kernels::{
    ActivationForm, Kernels, Layout, LayoutKernel, LayoutRows, LayoutTable, MAX_BATCH,
    PrefillChoice,
};
pub use layers::{LayerKernels, MAX_MERGE_WIDTH, MergeNorm};
pub use memory::{
    DeviceBuffer, ExpertTable, HostFill, HostPages, ShareKind, SharedMemory, StagingBuffer,
    WeightPtr, host_bytes_outside_rss,
};
pub use mesh::{Lane, MAX_DEVICES, Mesh, PUSH_MAX_VALUES, Parcel, Route, device_groups};
pub use module::{Args, Function, MAX_ARGS, Module};
pub use multiprocessors::Multiprocessors;
pub use placement::{
    HeapUse, KernelMemory, LARGE_ALLOCATION, LargeAllocation, MemoryLayout, MemoryTypeInfo, Region,
    on_large_allocation,
};
pub use prefill::{
    MatrixCheck, Outcome, PROBE_IN, PROBE_OUT, PROBE_ROWS, Precision, PrefillFamily,
    PrefillKernels, PrefillPath,
};
pub use profile::{KernelTime, WorkProfile};
pub use q4::{
    HAND_OVER_MAX_PIECES, INDEXER_MAX_KEY_DIM, INDEXER_MAX_QUERY_VALUES, IndexNorm, IndexerShape,
    KeyFormat, ListHandOver, MixerMatrix, NgramShape, Q4Kernels, ReadWrite, SELECT_MAX_BLOCKS,
    SELECT_MAX_PICKS, SelectionRule,
};
pub use report::{DeviceReport, device_reports};
pub use sampler::SamplerKernels;
pub use stream::{
    DEFAULT_BATCH, Event, FIRST_BATCH, MAX_IN_FLIGHT, SUBMISSION_BUDGET, Stream,
    turn_off_step_levers,
};
pub use testing::test_devices;
pub use timeline::{Handoff, HostGate, SharedTimeline};
pub use tower::{AttentionCheck, AttentionKind, TowerKernels};
