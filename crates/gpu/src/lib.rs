//! One surface over the two device layers, `ares-cuda` and `ares-vulkan`: what the model
//! layer and the runtime need of a GPU, so that the code above them is written once.
//!
//! [`Gpu`] names a backend by its types ([`Cuda`], [`Vulkan`]); code that runs on either is
//! generic over `B: Gpu` and calls the methods of the traits here, which have the names and
//! the arguments of `ares-cuda`'s own (the CUDA side forwards to them, so a generic caller on
//! CUDA runs exactly what a caller of `ares-cuda` runs). The mixture pipeline's kernels are
//! here too (`docs/dev/architecture/pipelines.md`, step 11, and "Qwen4 dense", step Q2): the
//! experts ([`ExpertKernels`], [`ExpertRowKernels`]), the stream mixer ([`MixerKernels`]), the
//! exchange of two devices on every layer ([`ExchangeKernels`]), the indexer
//! ([`IndexerKernels`]), the n-gram block ([`NgramKernels`]) and the image tower of a vision
//! projector ([`TowerKernels`]). What a backend does not have it refuses by name at the call or
//! at `load`.
//!
//! The plain data of the calls (addresses, shapes, formats, the step record) lives in
//! `ares-core`, and the sampler's plans in `ares-sampler`; the device layers re-export the
//! names. The remaining twins (the experts' and q4's data) are converted by the Vulkan side
//! until they move too (`Refs #42`). An address is `ares_core::DevicePtr` on both, a plain
//! number.
//!
//! Errors of either layer come back as one [`Error`].

mod arena;
mod attention;
mod cuda;
mod dflash;
mod experts;
mod host;
mod indexer;
mod kernels;
mod layers;
mod mesh;
mod mixer;
mod ngram;
mod sampler;
mod tower;
mod vulkan;

pub use arena::Arena;
pub use ares_vulkan::HostGate;
pub use attention::{AttentionKernels, ListedRow, Plan, PlanBuffers, PlanConfig, Planner};
pub use dflash::DflashKernels;
pub use experts::{ExpertKernels, ExpertRowKernels};
pub use host::{FarTable, HostDevice, HostLock, HostPinned, driver_host_bytes_outside_rss};
pub use indexer::IndexerKernels;
pub use kernels::Kernels;
pub use layers::LayerKernels;
pub use mesh::{Lane, Mesh};
pub use mixer::{ExchangeKernels, MixerKernels};
pub use ngram::NgramKernels;
pub use sampler::{SamplePlan, SamplerKernels};
pub use tower::TowerKernels;

pub use cuda::{
    Cuda, copy_beside_split_steps, record_hip_graphs, run_split_steps_ahead, split_at_experts,
    split_steps_run_ahead,
};
pub use vulkan::Vulkan;
pub use vulkan::vram::{OwnVram, VramCount, own_vram, set_vulkan_vram_limit, vulkan_vram_limit};

/// What the router and the experts of a mixture compute.
pub use ares_core::{Activation, BiasOn, ExpertForm, RouterForm, Score};
/// What the recurrent blocks of a model compute.
pub use ares_core::{GatedNorm, LayerForms, OutputGate, RecurrentForm, RecurrentShape};
pub use ares_cuda::{
    ActivationForm, AttendBuffers, AttentionShape, AttnRow, CacheFormat, CacheGeometry, CommitSet,
    DevicePtr, ENTRY_CELLS, EmbedRows, ExpertTable, FAR_BLOCK_CELLS, FAR_BLOCKS_PER_ENTRY,
    FAR_MIN_SLOTS, FarBlocks, FarCounters, Fp4Times, KeptRows, MatvecPart, MatvecTwo, MergeNorm,
    NormKind, Precision, PrefillChoice, PrefillPath, PushSlot, RopeParams, RopeYarn, SampleBatch,
    StateFormat, StepDims, StreamRead, WeightLayout, WeightPtr, Wire,
};
pub use ares_cuda::{
    Arrival, Arrivals, Departure, Departures, MixerMatrix, MixerReadShape, ReadChoice, ReadWrite,
};
pub use ares_cuda::{
    DFLASH_ATTEND_QUERIES, DFLASH_HEAD_DIM, DFLASH_MAX_BLOCK, DFLASH_MAX_RANK, DFLASH_MAX_TOP_K,
    DflashSelect, DflashSeq, Ring, Selector,
};
pub use ares_cuda::{
    EXPERT_MAX_EXPERTS, EXPERT_MAX_K, ExpertChoice, ExpertSample, ExpertShape, FarExpert,
    HostShare, InRamPrice, NearEntry, PlannedRows, PredictedList, Prune, PruneLayer, PruneRule,
    PruneWeights, ROWS_TILES, RouteGroup, RouteRecord, RowsChoice, RowsForm, RowsItem, RowsPlan,
    RowsPlanLayout, RowsSection, hidden_position,
};
pub use ares_cuda::{GANG_MIN_ROWS, GANG_STATUS_STUCK, GangAsk, GangChoice, Gangs, Lent};
pub use ares_cuda::{
    HAND_OVER_MAX_PIECES, IndexNorm, IndexerShape, KeyFormat, ListHandOver, NgramShape,
    SELECT_MAX_BLOCKS, SELECT_MAX_PICKS, SelectionRule,
};
pub use ares_cuda::{HeadShape, PositionGrid};
/// Plain data of a step and its route between devices, which both backends read (the step
/// record is uploaded as bytes; the route is the rule of `ares_cuda::Route::between`).
pub use ares_cuda::{MAX_BATCH, Route, Segment, StepRecord, WeightRange};

/// When page-locked host memory may change: never while a device runs a job. The rule is the
/// process's and holds for both backends (`ares_cuda::gate`, host logic only; Vulkan's
/// page-locked memory is given back through it too, so that an import is never freed under a
/// step that reads it).
pub use ares_cuda::gate;

/// A profile of a stream's work on the device (Vulkan's, `ares_vulkan::WorkProfile`).
pub use ares_vulkan::{KernelTime, WorkProfile};

/// Which kernels serve a Vulkan device's f16 tile path, for the load log.
pub use ares_vulkan::{MatrixCheck, Outcome as MatrixOutcome, PrefillFamily, PrefillKernels};

/// A table of the kernels of a device layout as a report and the log show it, for either
/// backend: per bucket of rows the kernel of each precision and its probe's time.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutSummary {
    pub ty: ares_core::GgmlType,
    /// Whether the table was measured on the device (otherwise it is the backend's rule).
    pub measured: bool,
    pub rows: Vec<LayoutBucket>,
}

/// One bucket of a [`LayoutSummary`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutBucket {
    /// The most rows of the bucket (`u32::MAX` for the last).
    pub up_to_rows: u32,
    /// The kernel of [`Precision::Fast`] and of [`Precision::Exact`].
    pub fast: LayoutKernelSummary,
    pub exact: LayoutKernelSummary,
}

/// A kernel of a [`LayoutBucket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutKernelSummary {
    pub name: &'static str,
    pub f32_accumulation: bool,
    /// The probe product's milliseconds; 0 in a table that was not measured.
    pub probe_ms: f32,
}

macro_rules! layout_summary {
    ($table:ty) => {
        impl From<$table> for LayoutSummary {
            fn from(table: $table) -> Self {
                Self {
                    ty: table.ty,
                    measured: table.measured,
                    rows: table
                        .rows
                        .iter()
                        .map(|bucket| LayoutBucket {
                            up_to_rows: bucket.up_to_rows,
                            fast: LayoutKernelSummary {
                                name: bucket.fast.name,
                                f32_accumulation: bucket.fast.f32_accumulation,
                                probe_ms: bucket.fast.probe_ms,
                            },
                            exact: LayoutKernelSummary {
                                name: bucket.exact.name,
                                f32_accumulation: bucket.exact.f32_accumulation,
                                probe_ms: bucket.exact.probe_ms,
                            },
                        })
                        .collect(),
                }
            }
        }
    };
}

layout_summary!(ares_cuda::LayoutTable);
layout_summary!(ares_vulkan::LayoutTable);

/// An error of either device layer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Cuda(#[from] ares_cuda::Error),
    #[error(transparent)]
    Vulkan(#[from] ares_vulkan::Error),
}

impl Error {
    /// The error of a launch that only some backends have, asked of one that says it does not.
    pub(crate) fn not_here(what: &'static str) -> Self {
        let detail = "this backend has no such kernel".into();
        ares_vulkan::Error::Invalid { what, detail }.into()
    }

    /// Whether the device refused an allocation for lack of memory.
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Error::Cuda(e) => e.is_out_of_memory(),
            Error::Vulkan(e) => e.is_out_of_memory(),
        }
    }

    /// Whether the device refused an allocation for want of room: lack of memory, or (Vulkan)
    /// as many live allocations as the device allows. A caller that allocates in pieces takes
    /// either as the limit of what it can hold (#438).
    pub fn is_no_room(&self) -> bool {
        match self {
            Error::Cuda(e) => e.is_out_of_memory(),
            Error::Vulkan(e) => e.is_out_of_memory() || e.is_too_many_objects(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A backend: the types of its device layer.
pub trait Gpu: Sized + Copy + Send + Sync + std::fmt::Debug + 'static {
    /// The name the logs give the backend.
    const NAME: &'static str;
    type Device: Device<Self> + GpuDevice<Gpu = Self>;
    type Stream: Stream<Self> + GpuStream<Gpu = Self>;
    type Event: Event<Self>;
    type DeviceBuffer: DeviceBuffer<Self> + GpuBuffer<Gpu = Self>;
    type PinnedBuffer: PinnedBuffer<Self>;
    type Kernels: Kernels<Self>;
    type LayerKernels: LayerKernels<Self>;
    type AttentionKernels: AttentionKernels<Self>;
    type PlanConfig: PlanConfig;
    type Planner: Planner<Self>;
    type Plan: Plan<Self>;
    type PlanBuffers: PlanBuffers;
    type SamplerKernels: SamplerKernels<Self>;
    type SamplePlan: SamplePlan;
    /// Which kernel of a device layout serves which number of rows, as measured at load
    /// (`ares_cuda::LayoutTable`, `ares_vulkan::LayoutTable`).
    type LayoutTable: Clone + Send + Sync + std::fmt::Debug + Into<LayoutSummary>;
    type Mesh: Mesh<Self>;
    type Lane: Lane<Self>;
    /// A hand-over in flight on a [`Lane`].
    type Parcel: Send + std::fmt::Debug;
    type DflashKernels: DflashKernels<Self>;
    type IndexerKernels: IndexerKernels<Self>;
    type NgramKernels: NgramKernels<Self>;
    type TowerKernels: TowerKernels<Self>;
    type ExpertKernels: ExpertKernels<Self>;
    type ExpertRowKernels: ExpertRowKernels<Self>;
    type MixerKernels: MixerKernels<Self>;
    type ExchangeKernels: ExchangeKernels<Self>;

    /// What exists on CUDA only and has no twin on this backend yet (CUDA graphs): the CUDA
    /// stream a stream of this backend is, or `None` on another backend and on an AMD card. The code that runs such
    /// a part asks here and refuses, or does without, by name.
    fn cuda_stream(stream: &Self::Stream) -> Option<&ares_cuda::Stream>;

    /// Has the backend count what the process asks of its driver, for [`Gpu::driver_calls`],
    /// where such calls have a price that nothing else shows (AMD's cards through HIP).
    fn count_driver_calls() {}

    /// What was counted since the last call, for a line of the step profile over `steps` steps:
    /// of the whole process, not of one device. `None` where nothing is counted.
    fn driver_calls(_steps: u32) -> Option<String> {
        None
    }
}

/// The backend a device is a device of. A function that takes a device, a stream or a buffer
/// of either backend is generic over its type (`D: GpuDevice`) rather than over the backend:
/// the backend follows from the argument (`&B::Device` names a backend's type and does not
/// name the backend, so a caller would have to), and [`device_of`] turns the argument into
/// the backend's type for the code that is generic over the backend.
pub trait GpuDevice: Clone + Send + Sync + std::fmt::Debug + 'static {
    type Gpu: Gpu<Device = Self>;
}

/// As [`GpuDevice`], for a stream.
pub trait GpuStream: Send + Sync + std::fmt::Debug + 'static {
    type Gpu: Gpu<Stream = Self>;
}

/// As [`GpuDevice`], for device memory.
pub trait GpuBuffer: Send + Sync + std::fmt::Debug + 'static {
    type Gpu: Gpu<DeviceBuffer = Self>;
}

impl GpuDevice for ares_cuda::Device {
    type Gpu = Cuda;
}

impl GpuDevice for ares_vulkan::Device {
    type Gpu = Vulkan;
}

impl GpuStream for ares_cuda::Stream {
    type Gpu = Cuda;
}

impl GpuStream for ares_vulkan::Stream {
    type Gpu = Vulkan;
}

impl GpuBuffer for ares_cuda::DeviceBuffer {
    type Gpu = Cuda;
}

impl GpuBuffer for ares_vulkan::DeviceBuffer {
    type Gpu = Vulkan;
}

/// A device as its backend's type: the same reference, for code generic over the backend
/// that was given a device generic over its type ([`GpuDevice`]).
pub fn device_of<D: GpuDevice>(device: &D) -> &<D::Gpu as Gpu>::Device {
    device
}

/// As [`device_of`], for a stream.
pub fn stream_of<S: GpuStream>(stream: &S) -> &<S::Gpu as Gpu>::Stream {
    stream
}

/// As [`device_of`], for device memory.
pub fn buffer_of<T: GpuBuffer>(buffer: &T) -> &<T::Gpu as Gpu>::DeviceBuffer {
    buffer
}

/// An opened device.
pub trait Device<B: Gpu>: Clone + Send + Sync + std::fmt::Debug {
    /// The index of the device among those of its backend.
    fn ordinal(&self) -> u32;
    /// The device's name, as its driver reports it.
    fn name(&self) -> &str;
    /// Waits for all work on the device.
    fn synchronize(&self) -> Result<()>;
    /// Bytes of device memory free and in total.
    fn mem_info(&self) -> Result<(u64, u64)>;
    /// What the engine may take of the device now: its free memory, less a reserve or under a
    /// cap where the server set one (`ares_cuda::Device::room`; on Vulkan the free memory, as
    /// `VK_EXT_memory_budget` reports it, and under a cap what that leaves, `vulkan/vram.rs`).
    fn room(&self) -> Result<u64>;
    /// What [`Device::room`] would be if nothing else held any of the device's memory: the
    /// whole memory, less the reserve or under the cap. It does not move between two loads,
    /// so a division of work by it (the experts' owners of devices that share every layer)
    /// is the same at every load. By default the whole memory.
    fn room_of_whole(&self) -> Result<u64> {
        Ok(self.mem_info()?.1)
    }
    /// The device for the books of page-locked host memory.
    fn host(&self) -> HostDevice;
    /// The bytes of the device's last-level cache as the driver reports it; 0 where it does
    /// not (Vulkan).
    fn l2_cache_bytes(&self) -> u32;
    /// The most bytes of one buffer the device makes: `u64::MAX` on CUDA, Vulkan's
    /// `maxBufferSize` (`ares_vulkan::Device::max_buffer_size`). An [`Arena`] is cut into
    /// buffers under it (#257).
    fn max_buffer_bytes(&self) -> u64 {
        u64::MAX
    }
    /// The backend in the device's name, as llama.cpp names devices: `CUDA`, `Vulkan`, and
    /// `ROCm` for an AMD card, which the CUDA backend drives through HIP.
    fn backend_name(&self) -> &'static str {
        B::NAME
    }
    /// Whether the device's memory is the system's (an integrated GPU): VRAM and RAM are one
    /// pool (#207). False on CUDA's tested classes, which are all discrete.
    fn unified_memory(&self) -> bool {
        false
    }
    /// How a step hands the decode kernels of the experts a route record with missing experts
    /// (#214, [`ExpertHandoff`]).
    fn expert_handoff(&self) -> ExpertHandoff {
        ExpertHandoff::Device
    }
    /// Whether a decode step that is split at the experts copies its route records to the host, and
    /// predicts the next layers' experts, on its own stream, and waits for the expert store's
    /// streams only where they got work: on a card where a stream that waits slows the others down
    /// (AMD's through HIP). Elsewhere streams beside the step do it while the step goes on.
    fn splits_on_one_stream(&self) -> bool {
        false
    }
}

/// How a step hands the decode kernels of the experts a route record whose missing experts the
/// host has yet to upload or claim (#214).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertHandoff {
    /// The kernels wait on the device for a slot's entry or the host's claim, written from
    /// another stream (CUDA's).
    Device,
    /// The step is split at the layer: the host reads the record, enqueues the uploads, then
    /// the experts (`ares_vulkan::Handoff::Split`, and AMD's cards through HIP).
    Split,
    /// The step is enqueued ahead; a layer's experts wait behind a gate the host opens once it
    /// has written the misses where the device reads them (`ares_vulkan::Handoff::Gate`,
    /// `ares_vulkan::HostGate`).
    Gate,
}

/// Ordered work on a device.
pub trait Stream<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    /// A stream on `device` of the default priority.
    fn new(device: &B::Device) -> Result<Self>;
    fn device(&self) -> &B::Device;
    /// Waits for everything enqueued so far.
    fn synchronize(&self) -> Result<()>;
    /// Whether everything enqueued so far has run.
    fn is_idle(&self) -> Result<bool>;
    /// Sends what was enqueued so far to the device without waiting for it, where a stream
    /// records its work before it submits it (Vulkan); a CUDA stream runs its work as it is
    /// enqueued, and nothing changes there.
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    /// The work enqueued after this waits for `event` (on the device).
    fn wait_event(&self, event: &B::Event) -> Result<()>;
    /// A copy from page-locked host memory to the device.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::copy_from_host`.
    unsafe fn copy_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()>;
    /// A copy from the device to page-locked host memory.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::copy_to_host`.
    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()>;
    /// A copy within the device.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::copy`.
    unsafe fn copy(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;
    /// A copy between any two addresses the device reaches: its memory, or page-locked host
    /// memory mapped for it (`HostRegistration::mapped`).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::copy_any`.
    unsafe fn copy_any(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;
    /// A copy from any address the device reaches (its memory, or page-locked host memory
    /// mapped for it: a slot of a far pool, [`FarTable::slot`]) into page-locked host memory.
    /// CUDA reads mapped memory at its host address and copies as [`Stream::copy_any`]; a
    /// Vulkan device reaches it at an address of its own and copies as
    /// [`Stream::copy_to_host`].
    ///
    /// # Safety
    ///
    /// As [`Stream::copy_any`]: both ranges live until the copy has run.
    unsafe fn copy_any_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()>;
    /// [`Stream::copy_any_to_host`] the other way.
    ///
    /// # Safety
    ///
    /// As [`Stream::copy_any`].
    unsafe fn copy_any_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()>;
    /// Fills `len` bytes at `dst` with `value` (Vulkan: 4-byte aligned, whole words).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::fill`.
    unsafe fn fill(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()>;
    /// The next command enqueued does not depend on the commands enqueued since the last one
    /// without this mark, nor do they on it: it reads nothing they write and writes nothing
    /// they read or write (the products of one input into separate outputs). On Vulkan it gets
    /// no barrier and runs beside them (`ares_vulkan::Stream::next_independent`); a CUDA stream
    /// runs its kernels in order, and nothing changes there.
    fn next_independent(&self) {}
    /// What the stream's finished work measured since the last call, on a device whose streams
    /// take a profile (`ares_vulkan::Device::profile_streams`); `None` elsewhere, and always on
    /// CUDA, whose steps run as graphs.
    fn take_profile(&self) -> Result<Option<WorkProfile>> {
        Ok(None)
    }
}

/// A point in a stream.
pub trait Event<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    fn new(device: &B::Device) -> Result<Self>;
    /// An event that also takes the time it is reached.
    fn timed(device: &B::Device) -> Result<Self>;
    fn record(&self, stream: &B::Stream) -> Result<()>;
    /// [`Event::record`] that does not submit the work before it on its own, for the start of a
    /// timed run: Vulkan sends the run in the same submission (`ares_vulkan::Event::mark`), so
    /// that the time holds no wait for the host. CUDA sends every launch as it is enqueued: a
    /// record like any other.
    fn mark(&self, stream: &B::Stream) -> Result<()> {
        self.record(stream)
    }
    /// [`Event::record`] on a stream that may be recording a CUDA graph: the graph records the
    /// event each time it runs, so that the host and other streams can wait for that point of
    /// it (`ares_cuda::Event::record_in_graph`). Elsewhere a record like any other.
    fn record_in_graph(&self, stream: &B::Stream) -> Result<()> {
        self.record(stream)
    }
    fn is_done(&self) -> Result<bool>;
    fn synchronize(&self) -> Result<()>;
    /// Milliseconds from `start` to this event, both timed and reached.
    fn elapsed_ms_since(&self, start: &Self) -> Result<f32>;
}

/// Device memory, freed when dropped.
pub trait DeviceBuffer<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    fn new(device: &B::Device, len: u64) -> Result<Self>;
    fn device(&self) -> &B::Device;
    fn ptr(&self) -> DevicePtr;
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The address `offset` bytes in, checked to hold `len` bytes.
    fn slice(&self, offset: u64, len: u64) -> Result<DevicePtr>;
    /// A synchronous, bounds-checked write.
    fn write(&self, offset: u64, data: &[u8]) -> Result<()>;
    /// A synchronous, bounds-checked read.
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()>;
}

/// Page-locked host memory that every device of the backend copies from and to.
pub trait PinnedBuffer<B: Gpu>:
    Send + Sync + std::fmt::Debug + std::ops::Deref<Target = [u8]> + std::ops::DerefMut + Sized
{
    fn new(device: &B::Device, len: usize) -> Result<Self>;
    fn as_ptr(&self) -> *const u8;
    fn as_mut_ptr(&mut self) -> *mut u8;
}

#[cfg(test)]
mod no_room_tests {
    use super::Error;

    fn vulkan(code: i32) -> Error {
        Error::Vulkan(ares_vulkan::Error::Vulkan {
            call: "vkAllocateMemory",
            code,
            name: String::new(),
        })
    }

    /// #438: a caller that allocates in pieces takes the device's count of live allocations
    /// (`VK_ERROR_TOO_MANY_OBJECTS`, -10) as the limit of what it can hold, as lack of memory
    /// (-1 host, -2 device); any other code is a failure.
    #[test]
    fn too_many_allocations_is_no_room_and_no_lack_of_memory() {
        for code in [-1, -2] {
            assert!(vulkan(code).is_out_of_memory() && vulkan(code).is_no_room(), "{code}");
        }
        let many = vulkan(-10);
        assert!(!many.is_out_of_memory(), "it is not a lack of memory");
        assert!(many.is_no_room());
        assert!(!vulkan(-4).is_no_room(), "a lost device is a failure");
    }
}
