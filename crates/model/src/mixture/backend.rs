//! What the mixture asks of a backend beyond `ares-gpu`'s traits.
//!
//! The mixture's parts, flow and store are generic over the backend (`B: MixtureGpu`) and
//! monomorphized: every kernel goes through `ares-gpu`'s traits (`Kernels`, `LayerKernels`,
//! `AttentionKernels`, `ExpertKernels`, `ExpertRowKernels`, `MixerKernels`,
//! `ExchangeKernels`, `IndexerKernels`, `NgramKernels`). This trait holds the few things
//! those traits do not cover: the slot memory of the expert store (`SlotMemory`), the
//! planner's configuration the mixture sizes its partial states for, the route between
//! devices and their peer access, host memory the device reads and writes in place, and
//! the escape of kernels that wait for a peer. CUDA has all of them; Vulkan refuses by name
//! what it lacks (the exchange between devices on every layer, #42).

use ares_gpu::{Cuda, DevicePtr, Gpu, Route, Vulkan};
use ares_runtime::{DeviceContext, DeviceModel, ModelError};

use super::Qwen4Exp;
use ares_runtime::expert_store::SlotMemory;

use crate::blocks::invalid;

/// The stream mixer's, the exchange's, the indexer's and the n-gram block's kernels of one
/// device (one module on both backends, loaded once).
#[derive(Clone, Debug)]
pub struct Q4<B: Gpu> {
    pub mixer: B::MixerKernels,
    pub exchange: B::ExchangeKernels,
    pub indexer: B::IndexerKernels,
    pub ngram: B::NgramKernels,
}

/// A backend the mixture runs on.
pub trait MixtureGpu: SlotMemory {
    /// Whether the decode kernels read an expert where it lies in page-locked RAM
    /// (`ExpertKernels::experts` with `far`, `price_in_ram`).
    const READS_IN_RAM: bool;

    /// Whether a stream copies from and into ordinary (pageable) host memory; where not, a
    /// copy goes through page-locked memory (`PinnedBuffer`, a registration).
    const PAGEABLE_COPIES: bool;

    /// Whether devices of this backend can share every layer (the tensor split, whose
    /// exchange runs through a route into each other's memory or page-locked host memory).
    /// Where not, devices split the model by layers, and a tensor split is refused by name
    /// ([`MixtureGpu::route_between`]).
    const EXCHANGE: bool;

    /// Whether the attention reads K and V where they lie in page-locked RAM (the far pool,
    /// `blocks/far.rs`, [`Options::near_pages`](super::Options::near_pages)); where not, the K
    /// and V of every page lie in VRAM.
    const KV_IN_RAM: bool;

    /// Whether a DFlash drafter runs on devices of this backend (the MTP block runs on both).
    const DFLASH: bool;

    /// Whether the backend has the many-row expert kernels (`ExpertRowKernels`) a step of more
    /// than `MAX_BATCH` rows takes; where not, every step takes at most that many rows and a
    /// prompt goes through the decode kernels a step at a time.
    const EXPERT_ROWS: bool;

    /// The kernels of [`Q4`] on `device`.
    #[doc(hidden)]
    fn q4(device: &Self::Device) -> Result<Q4<Self>, ModelError>;

    /// The planner's configuration on the device of `attention`, where the part's frame sized
    /// the partial states for `sized` (CUDA's configuration without waves of prompt rows
    /// beyond the decode kernels' budget, `part/frame.rs`).
    fn plan_config(
        attention: &Self::AttentionKernels,
        sized: ares_cuda::PlanConfig,
    ) -> Self::PlanConfig;

    /// The planner's configuration that a part's frame on `device` sizes its attention plans'
    /// partial states for, before the part opens (the placement, the runtime's declared
    /// sizes): the same as [`MixtureGpu::plan_config`] gives the part's frame and steps.
    fn frame_plan(device: &Self::Device) -> Result<Self::PlanConfig, ModelError>;

    /// How the devices of `devices` reach each other's memory.
    fn route_between(devices: &[Self::Device]) -> Result<Route, ModelError>;

    /// Whether `n` devices of this backend may split the model by layers; refused by name
    /// where that is not held to the reference.
    fn split_by_layers(n: usize) -> Result<(), ModelError>;

    /// Lets `device` write into `peer`'s memory.
    fn enable_peer_access(device: &Self::Device, peer: &Self::Device) -> Result<(), ModelError>;

    /// `len` bytes of page-locked host memory that the device reads and writes in place, and
    /// the address the device sees them at.
    fn mapped_pinned(
        device: &Self::Device,
        len: usize,
    ) -> Result<(Self::PinnedBuffer, DevicePtr), ModelError>;

    /// What writes a device's flags from the host while kernels on it wait for them
    /// (`ares_cuda::Escape`).
    type Escape: Send + std::fmt::Debug;

    /// The escape of `flags` flags on `device`.
    fn escape(device: &Self::Device, flags: usize) -> Result<Self::Escape, ModelError>;

    /// Writes `number` into the flags at `flags`.
    ///
    /// # Safety
    ///
    /// `flags` must be flags of the escape's device that live until the write has run.
    unsafe fn escape_write(
        escape: &mut Self::Escape,
        flags: DevicePtr,
        number: u32,
    ) -> Result<(), ModelError>;

    /// The driver's version, for keys of measurements kept between runs.
    fn driver_version() -> String;

    /// A device's name and UUID, for keys of measurements kept between runs.
    fn identity(device: &Self::Device) -> (String, [u8; 16]);

    /// The multiprocessors (compute units) of `device`, of which CUDA's planner configuration
    /// is made ([`MixtureGpu::frame_plan`]); 0 on Vulkan, whose planner is configured by a
    /// measurement of the device.
    fn multiprocessors(device: &Self::Device) -> u32;

    /// [`Model::open`](ares_runtime::Model::open) of `model` on a CUDA device.
    #[doc(hidden)]
    fn open_cuda(
        model: &Qwen4Exp<Self>,
        cx: DeviceContext<'_, Cuda>,
    ) -> Result<Box<dyn DeviceModel<Cuda>>, ModelError>;

    /// [`Model::open_vulkan`](ares_runtime::Model::open_vulkan) of `model` on a Vulkan device.
    #[doc(hidden)]
    fn open_vulkan(
        model: &Qwen4Exp<Self>,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError>;

    /// The bytes of VRAM the engine may take of `device` at most: its memory, less a cap the
    /// operator set.
    fn memory_limit(device: &Self::Device) -> u64;
}

impl MixtureGpu for Cuda {
    const READS_IN_RAM: bool = true;
    const PAGEABLE_COPIES: bool = true;
    const EXCHANGE: bool = true;
    const KV_IN_RAM: bool = true;
    const DFLASH: bool = true;
    const EXPERT_ROWS: bool = true;

    fn open_cuda(
        model: &Qwen4Exp<Self>,
        cx: DeviceContext<'_, Cuda>,
    ) -> Result<Box<dyn DeviceModel<Cuda>>, ModelError> {
        model.open_here(cx)
    }

    fn open_vulkan(
        _model: &Qwen4Exp<Self>,
        _cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        Err(invalid("the model was opened for CUDA devices, not Vulkan ones"))
    }

    fn q4(device: &ares_cuda::Device) -> Result<Q4<Self>, ModelError> {
        let kernels = ares_cuda::Q4Kernels::load(device)?;
        Ok(Q4 {
            mixer: kernels.clone(),
            exchange: kernels.clone(),
            indexer: kernels.clone(),
            ngram: kernels,
        })
    }

    fn plan_config(
        _attention: &ares_cuda::AttentionKernels,
        sized: ares_cuda::PlanConfig,
    ) -> ares_cuda::PlanConfig {
        sized
    }

    fn frame_plan(device: &ares_cuda::Device) -> Result<ares_cuda::PlanConfig, ModelError> {
        Ok(super::part::frame_plan_config(device.info().multiprocessors))
    }

    fn route_between(devices: &[ares_cuda::Device]) -> Result<Route, ModelError> {
        Ok(Route::between(devices)?)
    }

    fn split_by_layers(_n: usize) -> Result<(), ModelError> {
        Ok(())
    }

    fn enable_peer_access(
        device: &ares_cuda::Device,
        peer: &ares_cuda::Device,
    ) -> Result<(), ModelError> {
        Ok(device.enable_peer_access(peer)?)
    }

    fn mapped_pinned(
        device: &ares_cuda::Device,
        len: usize,
    ) -> Result<(ares_cuda::PinnedBuffer, DevicePtr), ModelError> {
        Ok(ares_cuda::PinnedBuffer::mapped(device, len)?)
    }

    type Escape = ares_cuda::Escape;

    fn escape(device: &ares_cuda::Device, flags: usize) -> Result<ares_cuda::Escape, ModelError> {
        Ok(ares_cuda::Escape::new(device, flags)?)
    }

    unsafe fn escape_write(
        escape: &mut ares_cuda::Escape,
        flags: DevicePtr,
        number: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { escape.write(flags, number)? };
        Ok(())
    }

    fn driver_version() -> String {
        format!("{:?}", ares_cuda::driver_version().ok())
    }

    fn identity(device: &ares_cuda::Device) -> (String, [u8; 16]) {
        (device.info().name.clone(), device.info().uuid)
    }

    fn multiprocessors(device: &ares_cuda::Device) -> u32 {
        device.info().multiprocessors
    }

    fn memory_limit(device: &ares_cuda::Device) -> u64 {
        super::memory_of(device.info().total_memory, ares_cuda::vram::vram_limit(device.ordinal()))
    }
}

impl MixtureGpu for Vulkan {
    // Refused by name by `ares_vulkan::ExpertKernels` (#214).
    const READS_IN_RAM: bool = false;
    const PAGEABLE_COPIES: bool = false;
    // The exchange's kernels and a route into a peer's memory are not built on Vulkan (#42).
    const EXCHANGE: bool = false;
    // Vulkan's attention has no far pool (`ares_vulkan` refuses one by name).
    const KV_IN_RAM: bool = false;
    // DFlash's kernels are CUDA's.
    const DFLASH: bool = false;
    // `ares_gpu::NoExpertRows`: refused by name at load.
    const EXPERT_ROWS: bool = false;

    fn open_cuda(
        _model: &Qwen4Exp<Self>,
        _cx: DeviceContext<'_, Cuda>,
    ) -> Result<Box<dyn DeviceModel<Cuda>>, ModelError> {
        Err(invalid("the model was opened for Vulkan devices, not CUDA ones"))
    }

    fn open_vulkan(
        model: &Qwen4Exp<Self>,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        model.open_here(cx)
    }

    fn q4(device: &ares_vulkan::Device) -> Result<Q4<Self>, ModelError> {
        let kernels = ares_vulkan::Q4Kernels::load(device)?;
        Ok(Q4 {
            mixer: kernels.clone(),
            exchange: kernels.clone(),
            indexer: kernels.clone(),
            ngram: kernels,
        })
    }

    fn plan_config(
        attention: &ares_vulkan::AttentionKernels,
        _sized: ares_cuda::PlanConfig,
    ) -> ares_vulkan::PlanConfig {
        kept_plan::keep(attention.device(), attention.plan_config())
    }

    fn frame_plan(device: &ares_vulkan::Device) -> Result<ares_vulkan::PlanConfig, ModelError> {
        if let Some(plan) = kept_plan::kept(device) {
            return Ok(plan);
        }
        let attention = ares_vulkan::AttentionKernels::load(device)?;
        Ok(kept_plan::keep(device, attention.plan_config()))
    }

    fn route_between(devices: &[ares_vulkan::Device]) -> Result<Route, ModelError> {
        if devices.len() < 2 {
            return Ok(Route::Peer);
        }
        Err(invalid(
            "the mixture's exchange of devices on every layer is not built on Vulkan \
             (no route into a peer's memory)",
        ))
    }

    fn split_by_layers(n: usize) -> Result<(), ModelError> {
        if n < 2 {
            return Ok(());
        }
        // With the RTX 4070 before the RTX 3060 the second device's attention layers differ
        // from the reference once a step's rows select among blocks (`qwen4exp_device`,
        // chunk F's hand-back); the other order holds to it.
        Err(invalid(
            "the mixture's split by layers over Vulkan devices is not held to the reference \
             yet: open the model on one Vulkan device",
        ))
    }

    fn enable_peer_access(
        _device: &ares_vulkan::Device,
        _peer: &ares_vulkan::Device,
    ) -> Result<(), ModelError> {
        Err(invalid("Vulkan devices have no peer access"))
    }

    fn mapped_pinned(
        device: &ares_vulkan::Device,
        len: usize,
    ) -> Result<(ares_vulkan::PinnedBuffer, DevicePtr), ModelError> {
        // Host-visible memory of the device that the host maps, read and written by the kernels
        // over the bus at its device address.
        let buffer = ares_vulkan::PinnedBuffer::for_device(device, len)?;
        let at = DevicePtr::NULL.offset(buffer.device_ptr(device)?.as_raw());
        Ok((buffer, at))
    }

    type Escape = ();

    fn escape(_device: &ares_vulkan::Device, _flags: usize) -> Result<(), ModelError> {
        Err(invalid("the exchange of devices on every layer is not built on Vulkan"))
    }

    unsafe fn escape_write(
        _escape: &mut (),
        _flags: DevicePtr,
        _number: u32,
    ) -> Result<(), ModelError> {
        Err(invalid("the exchange of devices on every layer is not built on Vulkan"))
    }

    fn driver_version() -> String {
        "vulkan".into()
    }

    fn identity(device: &ares_vulkan::Device) -> (String, [u8; 16]) {
        (device.info().name.clone(), device.info().uuid)
    }

    fn multiprocessors(_device: &ares_vulkan::Device) -> u32 {
        0
    }

    fn memory_limit(device: &ares_vulkan::Device) -> u64 {
        ares_gpu::Device::<Vulkan>::mem_info(device).map_or(0, |(_, total)| total)
    }
}

/// The planner's configuration of each Vulkan device, kept for the process from its first
/// measurement (`AttentionKernels::load` measures the workgroups the device runs at once,
/// which may come out a step of its ladder apart from one load to the next): the placement,
/// the runtime's declared sizes, the part's frame and its steps' plans then agree on the
/// partial states, so a part never takes more than its placement counted.
mod kept_plan {
    use std::sync::{Mutex, PoisonError};

    use ares_vulkan::{Device, PlanConfig};

    type Key = (u32, [u8; 16]);

    static KEPT: Mutex<Vec<(Key, PlanConfig)>> = Mutex::new(Vec::new());

    fn key(device: &Device) -> Key {
        (ares_gpu::Device::<ares_gpu::Vulkan>::ordinal(device), device.info().uuid)
    }

    /// The configuration kept for `device`, if one is.
    pub(super) fn kept(device: &Device) -> Option<PlanConfig> {
        let kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        kept.iter().find(|(k, _)| *k == key(device)).map(|(_, plan)| *plan)
    }

    /// The configuration kept for `device`: the one kept before, or `measured`, kept now.
    pub(super) fn keep(device: &Device, measured: PlanConfig) -> PlanConfig {
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        let key = key(device);
        if let Some((_, plan)) = kept.iter().find(|(k, _)| *k == key) {
            return *plan;
        }
        kept.push((key, measured));
        measured
    }
}

/// The traits of `ares-gpu` whose methods the mixture calls, for `use prelude::*`.
pub(crate) mod prelude {
    pub(crate) use super::MixtureGpu;
    pub(crate) use ares_gpu::{
        AttentionKernels as _, Device as _, DeviceBuffer as _, Event as _, ExchangeKernels as _,
        ExpertKernels as _, ExpertRowKernels as _, Kernels as _, Lane as _, LayerKernels as _,
        Mesh as _, MixerKernels as _, NgramKernels as _, PinnedBuffer as _, Plan as _,
        PlanBuffers as _, PlanConfig as _, Planner as _, Stream as _,
    };
}
