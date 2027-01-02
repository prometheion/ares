//! The CUDA device layer of the engine.
//!
//! This crate is the only place that talks to the NVIDIA driver. It binds the
//! driver API at run time (so the toolkit is a build dependency, not a run
//! time one), and wraps the handles the rest of the engine builds on. AMD's HIP
//! runtime has the same API under other names, so the same code drives AMD's cards
//! ([`Vendor`]; what differs is in `hip.rs`):
//!
//! - [`devices`] and [`peer_access`] describe the hardware without touching
//!   device memory.
//! - [`Device`] opens a device of a class this build runs ([`BUILT_CLASSES`]:
//!   the tested ones, and Turing when a build names it; other GPUs are for the
//!   Vulkan backend);
//!   [`Device::room`] is what the engine may take of it ([`vram`]: a cap or a
//!   reserve), and [`device_use`] what NVML says of its memory and displays.
//!   [`DeviceBuffer`] and [`DeviceRegion`] (memory that gives back pieces)
//!   and [`PinnedBuffer`] own memory on it and next to it; [`gate`] says when
//!   page-locked memory may change (never while a device runs a step).
//! - [`Stream`] and [`Event`] order work on a device and between devices.
//! - [`Kernels`] holds the engine's compiled kernels on a device;
//!   [`TowerKernels`] those of the image tower besides its products.
//! - [`Mesh`] sums partial results across devices (tensor split) and [`Lane`]
//!   hands activations from one device to the next (layer split), over peer
//!   access or the host, without the host waiting.
//!
//! It deliberately has no tensor type and no graph. A model's forward pass is
//! ordinary code that enqueues kernels on streams; shapes are arguments, so a
//! batch of any shape runs without rebuilding anything.

mod amdgpu;
mod attention;
mod calls;
mod device;
mod dflash;
mod driver;
mod error;
mod escape;
mod experts;
pub mod gate;
mod graph;
mod hip;
mod kernels;
mod layers;
mod memory;
mod mesh;
mod module;
mod nvml;
mod q4;
mod region;
mod sampler;
mod stream;
mod sys;
mod tower;
pub mod vram;

pub use amdgpu::{AmdGpu, amd_gpus, link_directory, visible_memory};
pub use ares_core::attention::{
    ATTN_STATUS_DIRECT_MEAN, ATTN_STATUS_NONFINITE, ATTN_STATUS_OVERFLOW, AttnItem, AttnRow,
    CacheFormat, CacheGeometry, ENTRY_CELLS, FAR_ENTRY, PlanLayout,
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
    AttendBuffers, AttentionKernels, AttnShape, FAR_BLOCK_CELLS, FAR_BLOCKS_PER_ENTRY,
    FAR_MIN_SLOTS, FarBlocks, FarCounters, PROMPT_BLOCKS_PER_MULTIPROCESSOR, PROMPT_WAVES, Plan,
    PlanBuffers, PlanConfig, Planner, UnionTiles,
};
pub use calls::{HipCalls, count_hip_calls, take_hip_calls};
pub use device::{
    BUILT_CLASSES, BUILT_GFX, Device, DeviceInfo, MemInfo, PciAddress, TESTED_GFX, TURING_PATHS,
    TURING_SHARED_PER_BLOCK, Wait, device_count, devices, devices_of, driver_peer_access,
    peer_access,
};
pub use dflash::{
    DFLASH_ATTEND_CHUNK, DFLASH_ATTEND_QUERIES, DFLASH_TOP_CHUNK, DflashKernels,
    dflash_attend_scratch_bytes, dflash_top_scratch_bytes,
};
pub use driver::{
    DRIVER_NEEDED, LIBRARY_ENV, Vendor, choose_vendor, chosen_vendor, devices_lost, driver_needed,
    driver_version, vendor,
};
pub use error::{Error, Result, driver_series_needed};
pub use escape::Escape;
pub use experts::{
    EXPERT_MAX_EXPERTS, EXPERT_MAX_K, ExpertChoice, ExpertKernels, ExpertRowKernels, ExpertSample,
    ExpertShape, FarExpert, HostShare, InRamPrice, NearEntry, PlannedRows, PredictedList, Prune,
    PruneLayer, PruneRule, PruneWeights, ROWS_TILES, RouteGroup, RouteRecord, RowsChoice, RowsForm,
    RowsItem, RowsPlan, RowsPlanLayout, RowsSection, hidden_position,
};
pub use graph::{Graph, GraphExec};
pub use hip::Gfx;
pub use kernels::{
    ActivationForm, FEW_ROWS, FewPlan, FewPlans, Fp4, Fp4Times, GANG_MIN_ROWS, GANG_STATUS_STUCK,
    GangAsk, GangChoice, Gangs, Kernels, LayoutKernel, LayoutRows, LayoutTable, Lent, MAX_BATCH,
    MatvecPart, MatvecTwo, Precision, PrefillChoice, PrefillPath, PrefillShape, WeightLayout,
    WeightRange,
};
pub use layers::{
    DELTA_CHUNK_MIN_ROWS, DELTA_CHUNK_ROWS, DELTA_CHUNK_STRIPES, DeltaPath, LayerKernels,
    chunk_stripe, chunks_by_default,
};
pub use layers::{MERGE_MAX_WIDTH, MergeNorm};
pub use memory::{DeviceBuffer, ExpertTable, HostRegistration, PinnedBuffer, WeightPtr};
pub use mesh::{Lane, Mesh, PUSH_MAX_ROWS, PUSH_MAX_VALUES, Parcel, PushSlot, Route};
pub use module::{Args, Function, MAX_ARGS, Module};
pub use nvml::{DeviceUse, Process, device_use, use_is_counted};
pub use q4::{
    Arrival, Arrivals, Departure, Departures, HAND_OVER_MAX_PIECES, INDEXER_MAX_KEY_DIM,
    INDEXER_MAX_QUERY_VALUES, IndexNorm, IndexerShape, KeyFormat, ListHandOver, MixerMatrix,
    MixerReadShape, NgramShape, Q4Kernels, READ_PROBE_ROUNDS, READ_ROWS, ReadChoice, ReadWrite,
    SELECT_MAX_BLOCKS, SELECT_MAX_PICKS, SelectionRule,
};
pub use region::DeviceRegion;
pub use sampler::SamplerKernels;
pub use stream::{Event, Stream};
pub use tower::TowerKernels;
