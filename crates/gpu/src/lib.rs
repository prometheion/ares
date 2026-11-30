//! One surface over the two device layers, `ares-cuda` and `ares-vulkan`: what the model
//! layer and the runtime need of a GPU, so that the code above them is written once.
//!
//! [`Gpu`] names a backend by its types ([`Cuda`], [`Vulkan`]); code that runs on either is
//! generic over `B: Gpu` and calls the methods of the traits here, which have the names and
//! the arguments of `ares-cuda`'s own (the CUDA side forwards to them, so a generic caller on
//! CUDA runs exactly what a caller of `ares-cuda` runs). Code that exists for CUDA only (the
//! expert kernels and Flash-Next's) keeps using `ares-cuda` directly.
//!
//! The plain data of the calls (addresses, shapes, formats, the step record) are
//! `ares-cuda`'s types; the Vulkan side converts them into its twins, which hold the same
//! values. (The backend-free crate that both layers would share is a later move: `Refs #42`.)
//! An address is `ares_cuda::DevicePtr` on both, a plain number.
//!
//! Errors of either layer come back as one [`Error`].

mod attention;
mod cuda;
mod kernels;
mod layers;
mod sampler;
mod vulkan;

pub use attention::{AttentionKernels, Plan, PlanBuffers, PlanConfig, Planner};
pub use kernels::Kernels;
pub use layers::LayerKernels;
pub use sampler::{SamplePlan, SamplerKernels};

pub use cuda::Cuda;
pub use vulkan::Vulkan;

pub use ares_cuda::{
    ActivationForm, AttendBuffers, AttentionShape, AttnRow, CacheFormat, CacheGeometry, CommitSet,
    DevicePtr, ENTRY_CELLS, EmbedRows, KeptRows, MergeNorm, NormKind, OutputGate, Precision,
    PrefillChoice, PrefillPath, PushSlot, RecurrentShape, RopeParams, SampleBatch, StateFormat,
    StepDims, WeightLayout, Wire,
};

/// An error of either device layer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Cuda(#[from] ares_cuda::Error),
    #[error(transparent)]
    Vulkan(#[from] ares_vulkan::Error),
}

impl Error {
    /// Whether the device refused an allocation for lack of memory.
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Error::Cuda(e) => e.is_out_of_memory(),
            Error::Vulkan(e) => e.is_out_of_memory(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A backend: the types of its device layer.
pub trait Gpu: Sized + Send + Sync + std::fmt::Debug + 'static {
    /// The name the logs give the backend.
    const NAME: &'static str;
    type Device: Device<Self>;
    type Stream: Stream<Self>;
    type Event: Event<Self>;
    type DeviceBuffer: DeviceBuffer<Self>;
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
    type LayoutTable: Clone + Send + Sync + std::fmt::Debug;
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
    /// Fills `len` bytes at `dst` with `value` (Vulkan: 4-byte aligned, whole words).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Stream::fill`.
    unsafe fn fill(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()>;
}

/// A point in a stream.
pub trait Event<B: Gpu>: Send + Sync + std::fmt::Debug + Sized {
    fn new(device: &B::Device) -> Result<Self>;
    /// An event that also takes the time it is reached.
    fn timed(device: &B::Device) -> Result<Self>;
    fn record(&self, stream: &B::Stream) -> Result<()>;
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
