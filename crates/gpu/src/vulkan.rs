//! The Vulkan backend: every method forwards to `ares-vulkan`'s twin, with the plain data
//! converted from `ares-cuda`'s types.

mod dflash;
mod mixture;

pub use mixture::NoExpertRows;

use ares_core::GgmlType;
use ares_vulkan::Stream;

use crate::{ActivationForm, DevicePtr, Gpu, Precision, PrefillChoice, PrefillPath, Result};
use crate::{
    AttendBuffers, AttentionShape, CacheFormat, CacheGeometry, CommitSet, EmbedRows, MergeNorm,
    NormKind, OutputGate, PushSlot, RecurrentShape, RopeParams, SampleBatch, StateFormat, StepDims,
    WeightLayout, Wire,
};

/// The Vulkan backend (`ares-vulkan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vulkan;

impl Gpu for Vulkan {
    const NAME: &'static str = "Vulkan";
    type Device = ares_vulkan::Device;
    type Stream = ares_vulkan::Stream;
    type Event = ares_vulkan::Event;
    type DeviceBuffer = ares_vulkan::DeviceBuffer;
    type PinnedBuffer = ares_vulkan::PinnedBuffer;
    type Kernels = ares_vulkan::Kernels;
    type LayerKernels = ares_vulkan::LayerKernels;
    type AttentionKernels = ares_vulkan::AttentionKernels;
    type PlanConfig = ares_vulkan::PlanConfig;
    type Planner = ares_vulkan::Planner;
    type Plan = ares_vulkan::Plan;
    type PlanBuffers = ares_vulkan::PlanBuffers;
    type SamplerKernels = ares_vulkan::SamplerKernels;
    type SamplePlan = ares_vulkan::SamplePlan;
    type LayoutTable = ares_vulkan::LayoutTable;
    type Mesh = ares_vulkan::Mesh;
    type Lane = ares_vulkan::Lane;
    type Parcel = ares_vulkan::Parcel;
    type DflashKernels = ares_vulkan::DflashKernels;
    type DeepSeek41Kernels = NoDeepSeek41;
    type IndexerKernels = ares_vulkan::Q4Kernels;
    type NgramKernels = ares_vulkan::Q4Kernels;
    type TowerKernels = ares_vulkan::TowerKernels;
    type ExpertKernels = ares_vulkan::ExpertKernels;
    type ExpertRowKernels = NoExpertRows;
    type MixerKernels = ares_vulkan::Q4Kernels;
    type ExchangeKernels = ares_vulkan::Q4Kernels;

    fn cuda_stream(_stream: &ares_vulkan::Stream) -> Option<&ares_cuda::Stream> {
        None
    }
}

/// Vulkan keeps no copies of far blocks in VRAM (`ares_cuda::FarBlocks`): a map or copies that
/// are not null are refused.
fn no_far_map(ptr: DevicePtr) -> Result<()> {
    if ptr == DevicePtr::NULL {
        return Ok(());
    }
    Err(ares_vulkan::Error::Invalid {
        what: "far blocks",
        detail: "Vulkan keeps no copies of far blocks in VRAM".into(),
    }
    .into())
}

/// An address of the Vulkan layer for one of the facade.
pub(crate) fn vk(ptr: DevicePtr) -> ares_vulkan::DevicePtr {
    ares_vulkan::DevicePtr::from_raw(ptr.as_raw())
}

/// An address of the facade for one of the Vulkan layer.
pub(crate) fn ptr(vk: ares_vulkan::DevicePtr) -> DevicePtr {
    DevicePtr::NULL.offset(vk.as_raw())
}

impl crate::Device<Vulkan> for ares_vulkan::Device {
    fn ordinal(&self) -> u32 {
        ares_vulkan::Device::ordinal(self)
    }

    fn name(&self) -> &str {
        &self.info().name
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_vulkan::Device::synchronize(self)?)
    }

    fn mem_info(&self) -> Result<(u64, u64)> {
        let info = ares_vulkan::Device::mem_info(self)?;
        Ok((info.free, info.total))
    }

    /// The free memory as the driver's budget reports it: the server's reserve and cap of
    /// VRAM (`ares_cuda::vram`) count CUDA devices only so far.
    fn room(&self) -> Result<u64> {
        Ok(ares_vulkan::Device::mem_info(self)?.free)
    }

    fn host(&self) -> crate::HostDevice {
        crate::HostDevice::Vulkan(self.clone())
    }

    fn l2_cache_bytes(&self) -> u32 {
        0
    }

    fn max_buffer_bytes(&self) -> u64 {
        ares_vulkan::Device::max_buffer_size(self)
    }

    fn unified_memory(&self) -> bool {
        ares_vulkan::Device::unified_memory(self)
    }

    fn expert_handoff(&self) -> crate::ExpertHandoff {
        match ares_vulkan::Device::handoff(self) {
            ares_vulkan::Handoff::Split => crate::ExpertHandoff::Split,
            ares_vulkan::Handoff::Gate => crate::ExpertHandoff::Gate,
        }
    }
}

impl crate::Stream<Vulkan> for ares_vulkan::Stream {
    fn new(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Stream::new(device)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::Stream::device(self)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_vulkan::Stream::synchronize(self)?)
    }

    fn is_idle(&self) -> Result<bool> {
        Ok(ares_vulkan::Stream::is_idle(self)?)
    }
    fn flush(&self) -> Result<()> {
        Ok(ares_vulkan::Stream::flush(self)?)
    }

    fn wait_event(&self, event: &ares_vulkan::Event) -> Result<()> {
        Ok(ares_vulkan::Stream::wait_event(self, event)?)
    }

    fn next_independent(&self) {
        ares_vulkan::Stream::next_independent(self);
    }

    fn take_profile(&self) -> Result<Option<crate::WorkProfile>> {
        Ok(ares_vulkan::Stream::take_profile(self)?)
    }

    unsafe fn copy_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe { ares_vulkan::Stream::copy_from_host(self, vk(dst), src, len) }?)
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy_to_host(self, dst, vk(src), len) }?)
    }

    unsafe fn copy(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy(self, vk(dst), vk(src), len) }?)
    }

    unsafe fn fill(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::fill(self, vk(dst), value, len) }?)
    }

    /// Host memory mapped for a Vulkan device is a buffer of the device (an import), at an
    /// address of its own: the copy between any two such addresses is the plain copy.
    unsafe fn copy_any(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy(self, vk(dst), vk(src), len) }?)
    }

    /// Mapped host memory is a buffer of the device, at its own address: a copy from the device.
    unsafe fn copy_any_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy_to_host(self, dst, vk(src), len) }?)
    }

    unsafe fn copy_any_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy_from_host(self, vk(dst), src, len) }?)
    }
}

impl crate::Event<Vulkan> for ares_vulkan::Event {
    fn new(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Event::new(device)?)
    }

    fn timed(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Event::timed(device)?)
    }

    fn record(&self, stream: &ares_vulkan::Stream) -> Result<()> {
        Ok(ares_vulkan::Event::record(self, stream)?)
    }

    fn is_done(&self) -> Result<bool> {
        Ok(ares_vulkan::Event::is_done(self)?)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_vulkan::Event::synchronize(self)?)
    }

    fn elapsed_ms_since(&self, start: &Self) -> Result<f32> {
        Ok(ares_vulkan::Event::elapsed_ms_since(self, start)?)
    }
}

impl crate::DeviceBuffer<Vulkan> for ares_vulkan::DeviceBuffer {
    fn new(device: &ares_vulkan::Device, len: u64) -> Result<Self> {
        Ok(ares_vulkan::DeviceBuffer::new(device, len)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::DeviceBuffer::device(self)
    }

    fn ptr(&self) -> DevicePtr {
        ptr(ares_vulkan::DeviceBuffer::ptr(self))
    }

    fn len(&self) -> u64 {
        ares_vulkan::DeviceBuffer::len(self)
    }

    fn slice(&self, offset: u64, len: u64) -> Result<DevicePtr> {
        Ok(ptr(ares_vulkan::DeviceBuffer::slice(self, offset, len)?))
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        Ok(ares_vulkan::DeviceBuffer::write(self, offset, data)?)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        Ok(ares_vulkan::DeviceBuffer::read(self, offset, out)?)
    }
}

impl crate::PinnedBuffer<Vulkan> for ares_vulkan::PinnedBuffer {
    fn new(device: &ares_vulkan::Device, len: usize) -> Result<Self> {
        Ok(ares_vulkan::PinnedBuffer::new(device, len)?)
    }

    fn as_ptr(&self) -> *const u8 {
        ares_vulkan::PinnedBuffer::as_ptr(self)
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        ares_vulkan::PinnedBuffer::as_mut_ptr(self)
    }
}

fn layout(layout: WeightLayout) -> ares_vulkan::Layout {
    match layout {
        WeightLayout::File => ares_vulkan::Layout::File,
        WeightLayout::Device => ares_vulkan::Layout::Device,
    }
}

fn path(path: PrefillPath) -> ares_vulkan::PrefillPath {
    match path {
        PrefillPath::Int8 => ares_vulkan::PrefillPath::Int8,
        PrefillPath::F16 => ares_vulkan::PrefillPath::F16,
        PrefillPath::F16Flush => ares_vulkan::PrefillPath::F16Flush,
    }
}

fn path_back(path: ares_vulkan::PrefillPath) -> PrefillPath {
    match path {
        ares_vulkan::PrefillPath::Int8 => PrefillPath::Int8,
        ares_vulkan::PrefillPath::F16 => PrefillPath::F16,
        ares_vulkan::PrefillPath::F16Flush => PrefillPath::F16Flush,
    }
}

fn precision(precision: Precision) -> ares_vulkan::Precision {
    match precision {
        Precision::Fast => ares_vulkan::Precision::Fast,
        Precision::Exact => ares_vulkan::Precision::Exact,
    }
}

fn form(form: ActivationForm) -> ares_vulkan::ActivationForm {
    match form {
        ActivationForm::Int8 => ares_vulkan::ActivationForm::Int8,
        ActivationForm::F16 => ares_vulkan::ActivationForm::F16,
    }
}

fn form_back(form: ares_vulkan::ActivationForm) -> ActivationForm {
    match form {
        ares_vulkan::ActivationForm::Int8 => ActivationForm::Int8,
        ares_vulkan::ActivationForm::F16 => ActivationForm::F16,
    }
}

impl crate::Kernels<Vulkan> for ares_vulkan::Kernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Kernels::load(device)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::Kernels::device(self)
    }

    unsafe fn add_f32(&self, stream: &Stream, y: DevicePtr, x: DevicePtr, n: u32) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_vulkan::Kernels::add_f32(self, stream, vk(y), vk(x), n) }?)
    }

    unsafe fn scale_softcap_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n: u32,
        scale: f32,
        cap: f32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Kernels::scale_softcap_f32(self, stream, vk(x), n, scale, cap) }?)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_rank(
        &self,
        stream: &Stream,
        x: DevicePtr,
        a: DevicePtr,
        tmp: DevicePtr,
        rows: u32,
        n_in: u32,
        rank: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::Kernels::lora_rank(self, stream, vk(x), vk(a), vk(tmp), rows, n_in, rank)
        }?)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_add(
        &self,
        stream: &Stream,
        tmp: DevicePtr,
        b: DevicePtr,
        y: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_out: u32,
        scale_stride: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::Kernels::lora_add(
                self,
                stream,
                vk(tmp),
                vk(b),
                vk(y),
                vk(scales),
                rows,
                rank,
                n_out,
                scale_stride,
            )
        }?)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_add_picked(
        &self,
        stream: &Stream,
        record: DevicePtr,
        tmp: DevicePtr,
        b: DevicePtr,
        y: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_out: u32,
        scale_stride: u32,
        row_offset: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::Kernels::lora_add_picked(
                self,
                stream,
                vk(record),
                vk(tmp),
                vk(b),
                vk(y),
                vk(scales),
                rows,
                rank,
                n_out,
                scale_stride,
                row_offset,
            )
        }?)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_embed_add(
        &self,
        stream: &Stream,
        record: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        x: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_embd: u32,
        n_vocab: u32,
        scale_stride: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::Kernels::lora_embed_add(
                self,
                stream,
                vk(record),
                vk(a),
                vk(b),
                vk(x),
                vk(scales),
                rows,
                rank,
                n_embd,
                n_vocab,
                scale_stride,
            )
        }?)
    }

    unsafe fn silu_mul_f32(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::Kernels::silu_mul_f32(self, stream, vk(gate), vk(up), vk(out), n)
        }?)
    }

    /// No kernel of its own: mapped host memory is a buffer of the device at its own address
    /// (`copy_any`), and the plain copy takes it.
    unsafe fn copy_bytes(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        src: DevicePtr,
        len: usize,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Stream::copy(stream, vk(dst), vk(src), len) }?)
    }

    unsafe fn add_to_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Kernels::add_to_f32(self, stream, vk(out), vk(a), vk(b), n) }?)
    }

    unsafe fn rms_norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::rms_norm_f32(self, stream, vk(x), vk(weight), vk(y), n, rows, eps)
        }?)
    }

    fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64 {
        ares_vulkan::Kernels::quantized_activation_bytes(n_in, n_batch)
    }

    fn has_fast_matvec(ty: GgmlType) -> bool {
        ares_vulkan::Kernels::has_fast_matvec(ty)
    }

    unsafe fn quantize_activations(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::quantize_activations(self, stream, vk(x), vk(q), n_in, n_batch)
        }?)
    }

    unsafe fn matvec(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::matvec(
                self,
                stream,
                ty,
                vk(w),
                vk(q),
                vk(y),
                n_in,
                n_out,
                n_batch,
            )
        }?)
    }

    unsafe fn matvec_exact(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::matvec_exact(
                self,
                stream,
                ty,
                vk(w),
                vk(q),
                vk(y),
                n_in,
                n_out,
                n_batch,
            )
        }?)
    }

    fn has_matvec_two(&self) -> bool {
        false
    }

    /// Not built on Vulkan: its products of one input are recorded without a barrier between
    /// them and overlap already. Refused.
    unsafe fn matvec_two(
        &self,
        _stream: &Stream,
        _two: &crate::MatvecTwo,
        _q: DevicePtr,
        _n_in: u32,
        _n_batch: u32,
    ) -> Result<()> {
        Err(ares_vulkan::Error::Unsupported {
            device: self.device().info().name.clone(),
            reason: "two products in one launch are not built on Vulkan".into(),
        }
        .into())
    }

    fn tensor_cores_full_rate(&self) -> bool {
        ares_vulkan::Kernels::tensor_cores_full_rate(self)
    }

    fn prefill_family(&self) -> Option<crate::PrefillFamily> {
        ares_vulkan::Kernels::prefill_family(self)
    }

    /// The decode kernels serve every step of up to `MAX_BATCH` rows: the file's layout takes
    /// them there and the tile kernels above (`Kernels::activation_form`).
    fn decode_kernel_rows(ty: GgmlType) -> Option<u32> {
        ares_vulkan::Kernels::has_fast_matvec(ty).then_some(ares_vulkan::MAX_BATCH)
    }

    fn has_prefill_path(&self, ty: GgmlType, p: PrefillPath) -> bool {
        ares_vulkan::Kernels::has_matmul(self, ty, path(p))
    }

    /// The device's path for `precision` (chosen at load by its rates), where `ty` has a tile
    /// kernel of it, and the f16 path where it has none (the int8 tile kernel is Q4_K's only).
    fn prefill_path_for(&self, ty: GgmlType, p: Precision) -> Result<PrefillPath> {
        let chosen = ares_vulkan::Kernels::prefill_path(self, precision(p))?;
        if ares_vulkan::Kernels::has_matmul(self, ty, chosen) {
            return Ok(path_back(chosen));
        }
        if ares_vulkan::Kernels::has_matmul(self, ty, ares_vulkan::PrefillPath::F16) {
            return Ok(PrefillPath::F16);
        }
        Err(ares_vulkan::Error::Unsupported {
            device: self.device().info().name.clone(),
            reason: format!("{ty} has no tile kernel on this device"),
        }
        .into())
    }

    fn prefill_activation_bytes(p: PrefillPath, n_in: u32, n_rows: u32) -> u64 {
        ares_vulkan::Kernels::prefill_activation_bytes(path(p), n_in, n_rows)
    }

    fn matmul_input_multiple(ty: GgmlType) -> u32 {
        ty.block_values().max(64)
    }

    unsafe fn prepare_prefill_activations(
        &self,
        stream: &Stream,
        p: PrefillPath,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::prepare_prefill_activations(
                self,
                stream,
                path(p),
                vk(x),
                vk(out),
                n_in,
                n_rows,
            )
        }?)
    }

    unsafe fn matmul(
        &self,
        stream: &Stream,
        ty: GgmlType,
        p: PrefillPath,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::matmul(
                self,
                stream,
                ty,
                path(p),
                vk(w),
                vk(act),
                vk(y),
                n_in,
                n_out,
                n_rows,
            )
        }?)
    }

    fn has_device_layout(ty: GgmlType, n_in: u32) -> bool {
        ares_vulkan::Kernels::has_device_layout(ty, n_in)
    }

    fn layout_for(&self, ty: GgmlType, n_in: u32) -> WeightLayout {
        match ares_vulkan::Kernels::layout_for(self, ty, n_in) {
            ares_vulkan::Layout::File => WeightLayout::File,
            ares_vulkan::Layout::Device => WeightLayout::Device,
        }
    }

    fn layout_bytes(ty: GgmlType, l: WeightLayout, n_out: u32, n_in: u32) -> Option<u64> {
        ares_vulkan::Kernels::layout_bytes(ty, layout(l), n_out, n_in)
    }

    fn layout_alignment(ty: GgmlType, l: WeightLayout) -> u64 {
        ares_vulkan::Kernels::layout_alignment(ty, layout(l))
    }

    unsafe fn rearrange(
        &self,
        stream: &Stream,
        ty: GgmlType,
        src: DevicePtr,
        dst: DevicePtr,
        n_out: u32,
        n_in: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::rearrange(self, stream, ty, vk(src), vk(dst), n_out, n_in)
        }?)
    }

    fn layout_table(&self, ty: GgmlType) -> Result<ares_vulkan::LayoutTable> {
        Ok(ares_vulkan::Kernels::layout_table(self, ty)?)
    }

    fn measure_layout(&self, ty: GgmlType) -> Result<ares_vulkan::LayoutTable> {
        Ok(ares_vulkan::Kernels::measure_layout(self, ty)?)
    }

    fn activation_form(
        &self,
        ty: GgmlType,
        l: WeightLayout,
        p: Precision,
        n_rows: u32,
    ) -> Result<ActivationForm> {
        Ok(form_back(ares_vulkan::Kernels::activation_form(
            self,
            ty,
            layout(l),
            precision(p),
            n_rows,
        )?))
    }

    fn activation_bytes(f: ActivationForm, n_in: u32, n_rows: u32) -> u64 {
        ares_vulkan::Kernels::activation_bytes(form(f), n_in, n_rows)
    }

    unsafe fn prepare_activations(
        &self,
        stream: &Stream,
        f: ActivationForm,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::prepare_activations(
                self,
                stream,
                form(f),
                vk(x),
                vk(out),
                n_in,
                n_rows,
            )
        }?)
    }

    unsafe fn product(
        &self,
        stream: &Stream,
        ty: GgmlType,
        l: WeightLayout,
        p: Precision,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Kernels::product(
                self,
                stream,
                ty,
                layout(l),
                precision(p),
                vk(w),
                vk(act),
                vk(y),
                n_in,
                n_out,
                n_rows,
            )
        }?)
    }

    /// Vulkan has no kernels of a few rows to tune: its device layout runs one family at
    /// every number of rows, by the table of `Kernels::measure_layout`.
    fn tune_layout(&self, _ty: GgmlType, _n_out: u32, _n_in: u32) -> Result<()> {
        Ok(())
    }

    fn tune_layout_over(
        &self,
        _ty: GgmlType,
        _n_out: u32,
        _n_in: u32,
        _region: &ares_vulkan::DeviceBuffer,
    ) -> Result<()> {
        Ok(())
    }

    /// Not measured: the device chose its path at load (`Kernels::prefill_path`).
    fn measure_prefill_path(&self, ty: GgmlType) -> Result<PrefillChoice> {
        crate::Kernels::prefill_choice(self, ty)
    }

    /// Vulkan chooses its path from the device's properties at load: never measured.
    fn prefill_choice(&self, ty: GgmlType) -> Result<PrefillChoice> {
        let path = crate::Kernels::prefill_path_for(self, ty, Precision::Fast)?;
        Ok(PrefillChoice { ty, measured: false, path, probe_ms: [0.0; 3] })
    }
}

fn vk_dims(d: StepDims) -> ares_vulkan::StepDims {
    ares_vulkan::StepDims {
        n_rows: d.n_rows,
        n_segs: d.n_segs,
        max_seg_rows: d.max_seg_rows,
        n_out: d.n_out,
    }
}

fn vk_indexer(s: crate::IndexerShape) -> ares_vulkan::IndexerShape {
    ares_vulkan::IndexerShape {
        n_head: s.n_head,
        key_dim: s.key_dim,
        block: s.block,
        top_k: s.top_k,
        rope_dim: s.rope_dim,
    }
}

fn vk_key_format(f: crate::KeyFormat) -> ares_vulkan::KeyFormat {
    match f {
        crate::KeyFormat::F32 => ares_vulkan::KeyFormat::F32,
        crate::KeyFormat::F16 => ares_vulkan::KeyFormat::F16,
    }
}

fn vk_selection(r: crate::SelectionRule) -> ares_vulkan::SelectionRule {
    match r {
        crate::SelectionRule::CellBudget => ares_vulkan::SelectionRule::CellBudget,
        crate::SelectionRule::WholeBlocks => ares_vulkan::SelectionRule::WholeBlocks,
    }
}

fn vk_ngram(s: crate::NgramShape) -> ares_vulkan::NgramShape {
    ares_vulkan::NgramShape {
        n_stream: s.n_stream,
        n_embd: s.n_embd,
        heads: s.heads,
        row_dim: s.row_dim,
        ty: s.ty,
        conv_kernel: s.conv_kernel,
        dilation: s.dilation,
    }
}

fn vk_embed_rows(r: &EmbedRows) -> ares_vulkan::EmbedRows {
    ares_vulkan::EmbedRows {
        ty: r.ty,
        n_vocab: r.n_vocab,
        n_embd: r.n_embd,
        kept: ares_vulkan::KeptRows {
            rows: vk(r.kept.rows),
            tokens: vk(r.kept.tokens),
            count: r.kept.count,
        },
        staged: vk(r.staged),
    }
}

fn vk_norm_kind(k: NormKind) -> ares_vulkan::NormKind {
    match k {
        NormKind::Rms => ares_vulkan::NormKind::Rms,
        NormKind::L2 => ares_vulkan::NormKind::L2,
    }
}

fn vk_rope(r: RopeParams) -> ares_vulkan::RopeParams {
    ares_vulkan::RopeParams {
        dim: r.dim,
        freq_base: r.freq_base,
        sections: r.sections,
        normal: r.normal,
        yarn: r.yarn.map(|y| ares_vulkan::RopeYarn {
            factor: y.factor,
            low: y.low,
            high: y.high,
            keep: y.keep,
            magnitude: y.magnitude,
        }),
    }
}

fn vk_attention_shape(s: AttentionShape) -> ares_vulkan::AttentionShape {
    ares_vulkan::AttentionShape {
        n_head: s.n_head,
        n_kv_head: s.n_kv_head,
        head_dim: s.head_dim,
        separate_gate: s.separate_gate,
        normal_rope: s.normal_rope,
    }
}

fn vk_recurrent_shape(s: RecurrentShape) -> ares_vulkan::RecurrentShape {
    ares_vulkan::RecurrentShape {
        n_k_heads: s.n_k_heads,
        n_v_heads: s.n_v_heads,
        head_dim: s.head_dim,
        conv_kernel: s.conv_kernel,
    }
}

fn vk_state_format(f: StateFormat) -> ares_vulkan::StateFormat {
    match f {
        StateFormat::F32 => ares_vulkan::StateFormat::F32,
        StateFormat::F16 => ares_vulkan::StateFormat::F16,
    }
}

fn vk_commit_set(c: CommitSet) -> ares_vulkan::CommitSet {
    match c {
        CommitSet::Deferred => ares_vulkan::CommitSet::Deferred,
        CommitSet::Direct => ares_vulkan::CommitSet::Direct,
        CommitSet::All => ares_vulkan::CommitSet::All,
    }
}

fn vk_output_gate(g: OutputGate) -> ares_vulkan::OutputGate {
    match g {
        OutputGate::Silu => ares_vulkan::OutputGate::Silu,
        OutputGate::Sigmoid => ares_vulkan::OutputGate::Sigmoid,
    }
}

fn vk_wire(w: Wire) -> ares_vulkan::Wire {
    match w {
        Wire::F16 => ares_vulkan::Wire::F16,
        Wire::F32 => ares_vulkan::Wire::F32,
    }
}

/// A merge's norm on Vulkan, which has no merge that writes f16 activations yet.
fn vk_merge_norm(n: MergeNorm) -> Result<ares_vulkan::MergeNorm> {
    Ok(match n {
        MergeNorm::None => ares_vulkan::MergeNorm::None,
        MergeNorm::Rows { weight, out } => {
            ares_vulkan::MergeNorm::Rows { weight: vk(weight), out: vk(out) }
        }
        MergeNorm::Quantized { weight, act } => {
            ares_vulkan::MergeNorm::Quantized { weight: vk(weight), act: vk(act) }
        }
        MergeNorm::PostNone { post_weight, post_eps } => {
            ares_vulkan::MergeNorm::PostNone { post_weight: vk(post_weight), post_eps }
        }
        MergeNorm::PostRows { post_weight, post_eps, weight, out } => {
            ares_vulkan::MergeNorm::PostRows {
                post_weight: vk(post_weight),
                post_eps,
                weight: vk(weight),
                out: vk(out),
            }
        }
        MergeNorm::PostQuantized { post_weight, post_eps, weight, act } => {
            ares_vulkan::MergeNorm::PostQuantized {
                post_weight: vk(post_weight),
                post_eps,
                weight: vk(weight),
                act: vk(act),
            }
        }
        MergeNorm::F16 { .. }
        | MergeNorm::Both { .. }
        | MergeNorm::PostF16 { .. }
        | MergeNorm::PostBoth { .. } => {
            return Err(ares_vulkan::Error::Invalid {
                what: "merge",
                detail: "the merges that write f16 activations are not built on Vulkan".into(),
            }
            .into());
        }
    })
}

impl crate::LayerKernels<Vulkan> for ares_vulkan::LayerKernels {
    /// Vulkan's fused f16 kernels compute a row twice instead of keeping it in registers, so
    /// they take any number of heads and any width (their widths and multiples are checked at
    /// the launch).
    const GATED_NORM_F16_MAX_HEADS: u32 = u32::MAX;
    const SWIGLU_F16_MAX_WIDTH: u32 = u32::MAX;

    fn load(kernels: &ares_vulkan::Kernels) -> Result<Self> {
        Ok(ares_vulkan::LayerKernels::load(kernels)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::LayerKernels::device(self)
    }

    unsafe fn embed_gather(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        source: &EmbedRows,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::embed_gather(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                &vk_embed_rows(source),
                vk(out),
            )
        }?)
    }

    unsafe fn head_norm(
        &self,
        stream: &Stream,
        kind: NormKind,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::head_norm(
                self,
                stream,
                vk_norm_kind(kind),
                vk(x),
                weight.map(vk),
                vk(y),
                rows,
                width,
                eps,
            )
        }?)
    }

    unsafe fn gather_rows(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::gather_rows(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk(x),
                weight.map(vk),
                vk(y),
                d,
                eps,
            )
        }?)
    }

    unsafe fn rope_table(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        table: DevicePtr,
        rope: RopeParams,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::rope_table(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk(table),
                vk_rope(rope),
            )
        }?)
    }

    unsafe fn attn_prep(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: AttentionShape,
        rope_dim: u32,
        eps: f32,
        qg: DevicePtr,
        k: DevicePtr,
        q_norm: DevicePtr,
        k_norm: DevicePtr,
        table: DevicePtr,
        q_out: DevicePtr,
        gate_out: Option<DevicePtr>,
        k_out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::attn_prep(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_attention_shape(shape),
                rope_dim,
                eps,
                vk(qg),
                vk(k),
                vk(q_norm),
                vk(k_norm),
                vk(table),
                vk(q_out),
                gate_out.map(vk),
                vk(k_out),
            )
        }?)
    }

    unsafe fn conv_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        l2_eps: Option<f32>,
        qkv: DevicePtr,
        taps: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        q_out: DevicePtr,
        kv_out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::conv_window(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_recurrent_shape(shape),
                l2_eps,
                vk(qkv),
                vk(taps),
                vk(conv_state),
                conv_slot_stride,
                vk(q_out),
                vk(kv_out),
            )
        }?)
    }

    unsafe fn delta_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        q: DevicePtr,
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        state: DevicePtr,
        state_slot_stride: u64,
        out: DevicePtr,
        tree_scratch: DevicePtr,
        tree_branch_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::delta_window(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_recurrent_shape(shape),
                vk_state_format(format),
                vk(q),
                vk(kv),
                vk(alpha),
                vk(beta_in),
                vk(dt_bias),
                vk(ssm_a),
                vk(state),
                state_slot_stride,
                vk(out),
                vk(tree_scratch),
                tree_branch_stride,
            )
        }?)
    }

    unsafe fn delta_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        state: DevicePtr,
        state_slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::delta_commit(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_recurrent_shape(shape),
                vk_state_format(format),
                vk(kv),
                vk(alpha),
                vk(beta_in),
                vk(dt_bias),
                vk(ssm_a),
                vk(state),
                state_slot_stride,
            )
        }?)
    }

    unsafe fn conv_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        which: CommitSet,
        qkv: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::conv_commit(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_recurrent_shape(shape),
                vk_commit_set(which),
                vk(qkv),
                vk(conv_state),
                conv_slot_stride,
            )
        }?)
    }

    unsafe fn commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        qkv: DevicePtr,
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        state: DevicePtr,
        state_slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::commit(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_recurrent_shape(shape),
                vk_state_format(format),
                vk(qkv),
                vk(kv),
                vk(alpha),
                vk(beta_in),
                vk(dt_bias),
                vk(ssm_a),
                vk(conv_state),
                conv_slot_stride,
                vk(state),
                state_slot_stride,
            )
        }?)
    }

    unsafe fn gated_norm_quant(
        &self,
        stream: &Stream,
        gate: OutputGate,
        o: DevicePtr,
        z: DevicePtr,
        weight: DevicePtr,
        act: DevicePtr,
        items: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::gated_norm_quant(
                self,
                stream,
                vk_output_gate(gate),
                vk(o),
                vk(z),
                vk(weight),
                vk(act),
                items,
                width,
                eps,
                f32_out.map(vk),
            )
        }?)
    }

    unsafe fn swiglu_quant(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::swiglu_quant(
                self,
                stream,
                vk(gate),
                vk(up),
                vk(act),
                n_values,
            )
        }?)
    }

    unsafe fn gated_norm_f16(
        &self,
        stream: &Stream,
        gate: OutputGate,
        o: DevicePtr,
        z: DevicePtr,
        weight: DevicePtr,
        act: DevicePtr,
        n_rows: u32,
        n_heads: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::gated_norm_f16(
                self,
                stream,
                vk_output_gate(gate),
                vk(o),
                vk(z),
                vk(weight),
                vk(act),
                n_rows,
                n_heads,
                width,
                eps,
                f32_out.map(vk),
            )
        }?)
    }

    unsafe fn swiglu_f16(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::swiglu_f16(
                self,
                stream,
                vk(gate),
                vk(up),
                vk(act),
                n_rows,
                n_in,
            )
        }?)
    }

    unsafe fn place_rows(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::place_rows(
                self,
                stream,
                vk(src),
                vk(dst),
                n_rows,
                width,
                dst_width,
                at,
            )
        }?)
    }

    unsafe fn partial_to_wire(
        &self,
        stream: &Stream,
        form: Wire,
        p: DevicePtr,
        wire: DevicePtr,
        n_rows: u32,
        d: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::partial_to_wire(
                self,
                stream,
                vk_wire(form),
                vk(p),
                vk(wire),
                n_rows,
                d,
            )
        }?)
    }

    unsafe fn merge_wire(
        &self,
        stream: &Stream,
        form: Wire,
        x: DevicePtr,
        own: DevicePtr,
        peers: DevicePtr,
        peer_stride: u64,
        n_peers: u32,
        own_rank: u32,
        n_rows: u32,
        d: u32,
        norm: MergeNorm,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_vulkan::LayerKernels::merge_wire(
                self,
                stream,
                vk_wire(form),
                vk(x),
                vk(own),
                vk(peers),
                peer_stride,
                n_peers,
                own_rank,
                n_rows,
                d,
                vk_merge_norm(norm)?,
                eps,
            )
        }?)
    }

    unsafe fn merge_push(
        &self,
        _stream: &Stream,
        _form: Wire,
        _p: DevicePtr,
        _x: DevicePtr,
        _slot: PushSlot,
        _n_rows: u32,
        _d: u32,
        _norm: MergeNorm,
        _eps: f32,
    ) -> Result<()> {
        Err(ares_vulkan::Error::Unsupported {
            device: self.device().info().name.clone(),
            reason: "the merge through push slots (CUDA's peer route) is not built on Vulkan"
                .into(),
        }
        .into())
    }
}

fn cache_format(f: CacheFormat) -> ares_vulkan::CacheFormat {
    match f {
        CacheFormat::F16 => ares_vulkan::CacheFormat::F16,
        CacheFormat::Q8 => ares_vulkan::CacheFormat::Q8,
        CacheFormat::Q7 => ares_vulkan::CacheFormat::Q7,
        CacheFormat::Q6 => ares_vulkan::CacheFormat::Q6,
        CacheFormat::Q5 => ares_vulkan::CacheFormat::Q5,
        CacheFormat::Q4 => ares_vulkan::CacheFormat::Q4,
    }
}

fn geometry(g: &CacheGeometry) -> ares_vulkan::CacheGeometry {
    ares_vulkan::CacheGeometry {
        k: cache_format(g.k),
        v: cache_format(g.v),
        head_dim: g.head_dim,
        kv_heads: g.kv_heads,
        kv_total: g.kv_total,
        first_kv_head: g.first_kv_head,
        q_per_kv: g.q_per_kv,
    }
}

impl crate::AttentionKernels<Vulkan> for ares_vulkan::AttentionKernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::AttentionKernels::load(device)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::AttentionKernels::device(self)
    }

    fn plan_config(&self) -> ares_vulkan::PlanConfig {
        ares_vulkan::AttentionKernels::plan_config(self)
    }

    unsafe fn attend(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        plan: &ares_vulkan::PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
    ) -> Result<()> {
        no_far_map(buffers.far_map)?;
        no_far_map(buffers.far_blocks)?;
        let buffers = ares_vulkan::AttendBuffers {
            tables: vk(buffers.tables),
            exact_pool: vk(buffers.exact_pool),
            converted_pool: vk(buffers.converted_pool),
            far_pool: vk(buffers.far_pool),
            q: vk(buffers.q),
            gate: buffers.gate.map(vk),
            out: vk(buffers.out),
            scratch: vk(buffers.scratch),
        };
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe {
            ares_vulkan::AttentionKernels::attend(
                self,
                stream,
                &geometry(geo),
                plan,
                &buffers,
                scale,
            )
        }?)
    }

    unsafe fn append(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        rows: DevicePtr,
        n_rows: u32,
        k: DevicePtr,
        v: DevicePtr,
        tables: DevicePtr,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        status: DevicePtr,
    ) -> Result<()> {
        no_far_map(far_map)?;
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::AttentionKernels::append(
                self,
                stream,
                &geometry(geo),
                vk(rows),
                n_rows,
                vk(k),
                vk(v),
                vk(tables),
                vk(exact_pool),
                vk(converted_pool),
                vk(far_pool),
                vk(status),
            )
        }?)
    }

    unsafe fn convert(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        jobs: DevicePtr,
        n_jobs: u32,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        status: DevicePtr,
    ) -> Result<()> {
        no_far_map(far_map)?;
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::AttentionKernels::convert(
                self,
                stream,
                &geometry(geo),
                vk(jobs),
                n_jobs,
                vk(exact_pool),
                vk(converted_pool),
                vk(far_pool),
                vk(status),
            )
        }?)
    }

    unsafe fn encode_tile_f32(
        &self,
        stream: &Stream,
        src: DevicePtr,
        rows: u32,
        head_dim: u32,
        format: CacheFormat,
        use_mean: bool,
        mean_out: DevicePtr,
        rows_out: DevicePtr,
        status: DevicePtr,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::AttentionKernels::encode_tile_f32(
                self,
                stream,
                vk(src),
                rows,
                head_dim,
                cache_format(format),
                use_mean,
                vk(mean_out),
                vk(rows_out),
                vk(status),
            )
        }?)
    }
}

impl crate::PlanConfig for ares_vulkan::PlanConfig {
    fn target_blocks(&self) -> u32 {
        self.target_blocks
    }

    fn state_slots_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64 {
        ares_vulkan::PlanConfig::state_slots_bound(
            self, kv_heads, q_per_kv, rows, alone, sequences, mean,
        )
    }

    fn row_slots_bound(cells: u32) -> u64 {
        ares_vulkan::PlanConfig::row_slots_bound(cells)
    }

    fn plan_bytes_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64 {
        ares_vulkan::PlanConfig::plan_bytes_bound(
            self, kv_heads, q_per_kv, rows, alone, sequences, mean,
        )
    }

    fn cut_items_bound(&self, _q_per_kv: u32) -> u64 {
        1
    }
}

impl crate::Planner<Vulkan> for ares_vulkan::Planner {
    fn new(geo: CacheGeometry, cfg: ares_vulkan::PlanConfig, n_rows: u32) -> Self {
        ares_vulkan::Planner::new(geometry(&geo), cfg, n_rows)
    }

    fn dense(&mut self, table: u32, entries: &[u32], first_row: u32, n_rows: u32, pos0: u32) {
        ares_vulkan::Planner::dense(self, table, entries, first_row, n_rows, pos0)
    }

    fn window(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        swap: Option<(u32, u32)>,
    ) {
        ares_vulkan::Planner::window(self, table, entries, first_row, n_rows, pos0, swap)
    }

    fn sparse(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[std::ops::Range<u32>],
    ) {
        ares_vulkan::Planner::sparse(self, table, entries, row, pos, ranges)
    }

    fn sparse_alone(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[std::ops::Range<u32>],
        swap: Option<(u32, u32)>,
    ) {
        ares_vulkan::Planner::sparse_alone(self, table, entries, row, pos, ranges, swap)
    }

    fn tree_row(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[std::ops::Range<u32>],
        swap: Option<(u32, u32)>,
    ) {
        ares_vulkan::Planner::tree_row(self, table, entries, row, pos, ranges, swap)
    }

    fn sliding(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        window: u32,
    ) {
        ares_vulkan::Planner::sliding(self, table, entries, first_row, n_rows, pos0, window)
    }

    fn finish(self) -> ares_vulkan::Plan {
        ares_vulkan::Planner::finish(self)
    }
}

impl crate::Plan<Vulkan> for ares_vulkan::Plan {
    fn state_bytes(&self, geo: &CacheGeometry) -> u64 {
        ares_vulkan::Plan::state_bytes(self, &geometry(geo))
    }

    fn state_slots(&self) -> u32 {
        self.state_slots
    }

    fn bytes(&self) -> u64 {
        self.layout().bytes
    }

    fn write(&self, dst: &mut [u8]) {
        ares_vulkan::Plan::write(self, dst)
    }

    fn upload(&self, device: &ares_vulkan::Device) -> Result<ares_vulkan::PlanBuffers> {
        Ok(ares_vulkan::Plan::upload(self, device)?)
    }

    unsafe fn on_device(&self, base: DevicePtr) -> ares_vulkan::PlanBuffers {
        // SAFETY: the caller's guarantee.
        unsafe { ares_vulkan::Plan::on_device(self, vk(base)) }
    }

    fn list_arrays(&self) -> (u64, u64) {
        let layout = self.layout();
        (layout.items, layout.ranges)
    }

    crate::attention::listed_plan!(ares_vulkan);
}

impl crate::PlanBuffers for ares_vulkan::PlanBuffers {
    fn rows(&self) -> DevicePtr {
        ptr(ares_vulkan::PlanBuffers::rows(self))
    }
}

fn sample_batch(b: &SampleBatch) -> ares_vulkan::SampleBatch {
    ares_vulkan::SampleBatch {
        logits: vk(b.logits),
        stride: b.stride,
        n_rows: b.n_rows,
        capacity: b.capacity,
        n_local: b.n_local,
        tokens: vk(b.tokens),
        first: b.first,
        inverse: vk(b.inverse),
        vocab: b.vocab,
        params: vk(b.params),
        entries: vk(b.entries),
        masks: vk(b.masks),
        mask_words: b.mask_words,
        out: vk(b.out),
        logprobs: vk(b.logprobs),
        scratch: vk(b.scratch),
        exchange: vk(b.exchange),
        devices: b.devices,
        rank: b.rank,
    }
}

impl crate::SamplePlan for ares_vulkan::SamplePlan {
    fn of<'a>(rows: impl IntoIterator<Item = &'a ares_sampler::SampleRow>) -> Self {
        ares_vulkan::SamplePlan::of(rows)
    }

    fn logprobs(&self) -> bool {
        ares_vulkan::SamplePlan::logprobs(self)
    }
}

impl crate::SamplerKernels<Vulkan> for ares_vulkan::SamplerKernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::SamplerKernels::load(device)?)
    }

    fn device(&self) -> &ares_vulkan::Device {
        ares_vulkan::SamplerKernels::device(self)
    }

    fn scratch_bytes(rows: u32) -> u64 {
        ares_vulkan::SamplerKernels::scratch_bytes(rows)
    }

    fn exchange_values(rows: u32, devices: u32) -> u32 {
        ares_vulkan::SamplerKernels::exchange_values(rows, devices)
    }

    unsafe fn clear(&self, stream: &Stream, scratch: DevicePtr, rows: u32) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_vulkan::SamplerKernels::clear(self, stream, vk(scratch), rows) }?)
    }

    unsafe fn invert(
        &self,
        stream: &Stream,
        tokens: DevicePtr,
        n_local: u32,
        inverse: DevicePtr,
        vocab: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::SamplerKernels::invert(
                self,
                stream,
                vk(tokens),
                n_local,
                vk(inverse),
                vocab,
            )
        }?)
    }

    unsafe fn scores(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        pairs: DevicePtr,
        n: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::SamplerKernels::scores(
                self,
                stream,
                &sample_batch(batch),
                vk(pairs),
                n,
                vk(out),
            )
        }?)
    }

    unsafe fn sample<E: From<crate::Error>>(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        plan: ares_vulkan::SamplePlan,
        mut exchange: impl FnMut(DevicePtr, u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        /// The error of either the kernels or the exchange, for `ares_cuda`'s `sample`.
        enum Either<E> {
            Kernels(ares_vulkan::Error),
            Exchange(E),
        }
        impl<E> From<ares_vulkan::Error> for Either<E> {
            fn from(e: ares_vulkan::Error) -> Self {
                Either::Kernels(e)
            }
        }
        // SAFETY: as above.
        let result = unsafe {
            ares_vulkan::SamplerKernels::sample(
                self,
                stream,
                &sample_batch(batch),
                plan,
                |at, n| exchange(ptr(at), n).map_err(Either::Exchange),
            )
        };
        match result {
            Ok(()) => Ok(()),
            Err(Either::Kernels(e)) => Err(E::from(e.into())),
            Err(Either::Exchange(e)) => Err(e),
        }
    }

    unsafe fn draft_put(
        &self,
        stream: &Stream,
        picks: DevicePtr,
        n: u32,
        next_tokens: DevicePtr,
        n_next: u32,
        record_tokens: DevicePtr,
        record_rows: DevicePtr,
        drafts: DevicePtr,
        draft_at: DevicePtr,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::SamplerKernels::draft_put(
                self,
                stream,
                vk(picks),
                n,
                vk(next_tokens),
                n_next,
                vk(record_tokens),
                vk(record_rows),
                vk(drafts),
                vk(draft_at),
            )
        }?)
    }

    unsafe fn gather_hidden(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        src: DevicePtr,
        index: DevicePtr,
        n: u32,
        d: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::SamplerKernels::gather_hidden(
                self,
                stream,
                vk(dst),
                vk(src),
                vk(index),
                n,
                d,
            )
        }?)
    }
}

/// What a device of a Vulkan mesh refuses: the parts of CUDA's mesh that are not built here.
fn not_built(mesh: &ares_vulkan::Mesh, what: &str) -> crate::Error {
    let device = mesh.devices().next().map_or_else(String::new, |d| d.info().name.clone());
    ares_vulkan::Error::Unsupported { device, reason: format!("{what} is not built on Vulkan") }
        .into()
}

impl crate::Mesh<Vulkan> for ares_vulkan::Mesh {
    fn new(devices: &[ares_vulkan::Device], max_values: u32) -> Result<Self> {
        Ok(ares_vulkan::Mesh::new(devices, max_values)?)
    }

    fn with_slots(self, _slots: u32, _slot_bytes: u64) -> Result<Self> {
        Err(not_built(
            &self,
            "the slots of a mesh, which a model's own merge reads its peers from,",
        ))
    }

    /// No kernel of a Vulkan mesh waits on the device for a peer's flag.
    fn release_waiters(&self) -> Result<()> {
        Ok(())
    }

    fn release_waiters_until_idle(
        &self,
        stream: &Stream,
        patience: std::time::Duration,
    ) -> Result<bool> {
        let until = std::time::Instant::now() + patience;
        loop {
            if ares_vulkan::Stream::is_idle(stream)? {
                return Ok(true);
            }
            if std::time::Instant::now() >= until {
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    unsafe fn sum_f32(&self, streams: &[&Stream], partials: &[DevicePtr], n: u32) -> Result<()> {
        if partials.len() > ares_vulkan::MAX_DEVICES {
            return Err(not_built(self, "a sum over more devices than a mesh holds"));
        }
        let mut at = [ares_vulkan::DevicePtr::from_raw(0); ares_vulkan::MAX_DEVICES];
        for (to, from) in at.iter_mut().zip(partials) {
            *to = vk(*from);
        }
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe { ares_vulkan::Mesh::sum_f32(self, streams, &at[..partials.len()], n) }?)
    }

    fn push_bytes(&self) -> u64 {
        0
    }

    fn push(&self, _rank: usize) -> Option<PushSlot> {
        None
    }

    fn slots(&self) -> u32 {
        0
    }

    fn slot_bytes(&self) -> u64 {
        0
    }

    fn outbox(&self, _rank: usize, _stream: &Stream, _slot: u32) -> Result<DevicePtr> {
        Err(not_built(self, "the slots of a mesh"))
    }

    unsafe fn post(&self, _rank: usize, _stream: &Stream, _slot: u32, _bytes: u64) -> Result<()> {
        Err(not_built(self, "the slots of a mesh"))
    }

    unsafe fn arrive(&self, _rank: usize, _stream: &Stream, _slot: u32) -> Result<DevicePtr> {
        Err(not_built(self, "the slots of a mesh"))
    }

    fn consumed(&self, _rank: usize, _stream: &Stream, _slot: u32) -> Result<()> {
        Err(not_built(self, "the slots of a mesh"))
    }
}

impl crate::Lane<Vulkan> for ares_vulkan::Lane {
    fn new(
        mesh: &ares_vulkan::Mesh,
        from: usize,
        to: usize,
        slots: u32,
        max_values: u32,
    ) -> Result<Self> {
        Ok(ares_vulkan::Lane::new(mesh, from, to, slots, max_values)?)
    }

    unsafe fn send_f32(
        &self,
        sender: &Stream,
        src: DevicePtr,
        n: u32,
    ) -> Result<ares_vulkan::Parcel> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_vulkan::Lane::send_f32(self, sender, vk(src), n) }?)
    }

    unsafe fn receive(&self, receiver: &Stream, parcel: &ares_vulkan::Parcel) -> Result<DevicePtr> {
        // SAFETY: as above.
        Ok(ptr(unsafe { ares_vulkan::Lane::receive(self, receiver, parcel) }?))
    }

    fn release(&self, receiver: &Stream, parcel: ares_vulkan::Parcel) -> Result<()> {
        Ok(ares_vulkan::Lane::release(self, receiver, parcel)?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::IndexerKernels<Vulkan> for ares_vulkan::Q4Kernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Q4Kernels::load(device)?)
    }

    unsafe fn indexer_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: crate::IndexerShape,
        format: crate::KeyFormat,
        eps: f32,
        attn_rows: DevicePtr,
        iq: DevicePtr,
        raw: DevicePtr,
        q_norm: DevicePtr,
        k_norm: DevicePtr,
        rope: DevicePtr,
        u_out: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
        key_table: DevicePtr,
        key_pool: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::indexer_window`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::indexer_window(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_indexer(shape),
                vk_key_format(format),
                eps,
                vk(attn_rows),
                vk(iq),
                vk(raw),
                vk(q_norm),
                vk(k_norm),
                vk(rope),
                vk(u_out),
                vk(carry),
                carry_stride,
                vk(key_table),
                vk(key_pool),
            )
        }?)
    }

    unsafe fn indexer_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: crate::IndexerShape,
        which: CommitSet,
        attn_rows: DevicePtr,
        raw: DevicePtr,
        rope: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
    ) -> Result<()> {
        // SAFETY: as in `indexer_window`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::indexer_commit(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_indexer(shape),
                vk_commit_set(which),
                vk(attn_rows),
                vk(raw),
                vk(rope),
                vk(carry),
                carry_stride,
            )
        }?)
    }

    unsafe fn block_scores(
        &self,
        stream: &Stream,
        shape: crate::IndexerShape,
        format: crate::KeyFormat,
        attn_rows: DevicePtr,
        u: DevicePtr,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        scores: DevicePtr,
        row0: u32,
        n_rows: u32,
        max_blocks: u32,
    ) -> Result<()> {
        // SAFETY: as in `indexer_window`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::block_scores(
                self,
                stream,
                vk_indexer(shape),
                vk_key_format(format),
                vk(attn_rows),
                vk(u),
                vk(key_table),
                vk(key_pool),
                vk(scores),
                row0,
                n_rows,
                max_blocks,
            )
        }?)
    }

    unsafe fn select(
        &self,
        stream: &Stream,
        shape: crate::IndexerShape,
        rule: crate::SelectionRule,
        attn_rows: DevicePtr,
        scores: DevicePtr,
        tables: Option<DevicePtr>,
        lists: DevicePtr,
        counts: DevicePtr,
        row0: u32,
        n_rows: u32,
        score_stride: u32,
        cap: u32,
    ) -> Result<()> {
        // SAFETY: as in `indexer_window`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::select(
                self,
                stream,
                vk_indexer(shape),
                vk_selection(rule),
                vk(attn_rows),
                vk(scores),
                tables.map(vk),
                vk(lists),
                vk(counts),
                row0,
                n_rows,
                score_stride,
                cap,
            )
        }?)
    }

    unsafe fn hand_over(
        &self,
        stream: &Stream,
        hands: DevicePtr,
        counts: DevicePtr,
        ranges: DevicePtr,
        items: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as in `indexer_window`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::hand_over(
                self,
                stream,
                vk(hands),
                vk(counts),
                vk(ranges),
                vk(items),
                n_rows,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::TowerKernels<Vulkan> for ares_vulkan::TowerKernels {
    fn load(
        _device: &ares_vulkan::Device,
        kernels: &ares_vulkan::Kernels,
        head_dim: u32,
    ) -> Result<Self> {
        Ok(ares_vulkan::TowerKernels::load(kernels, head_dim)?)
    }

    fn has_attention(head_dim: u32) -> bool {
        ares_vulkan::TowerKernels::has_attention(head_dim)
    }

    fn prepare(&self) -> Result<()> {
        Ok(ares_vulkan::TowerKernels::prepare(self)?)
    }

    fn attention_note(&self) -> String {
        self.attention_kind().to_string()
    }

    unsafe fn norm_f16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        group: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::norm_f16`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::norm_f16(
                self,
                stream,
                vk(x),
                vk(weight),
                vk(bias),
                vk(out),
                n,
                group,
                n_rows,
                eps,
            )
        }?)
    }

    unsafe fn gelu_f16(
        &self,
        stream: &Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gelu_f16`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::gelu_f16(
                self,
                stream,
                vk(y),
                vk(bias),
                vk(out),
                n,
                n_pad,
                n_rows,
            )
        }?)
    }

    unsafe fn residual(
        &self,
        stream: &Stream,
        x: DevicePtr,
        y: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::residual`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::residual(self, stream, vk(x), vk(y), vk(bias), n, n_rows)
        }?)
    }

    unsafe fn place(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        bias: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::place`, which the
        // Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::place(
                self,
                stream,
                vk(src),
                vk(dst),
                vk(bias),
                n_rows,
                width,
                dst_width,
                at,
            )
        }?)
    }

    unsafe fn positions(
        &self,
        stream: &Stream,
        x: DevicePtr,
        bias: DevicePtr,
        table: DevicePtr,
        grid: crate::PositionGrid,
    ) -> Result<()> {
        let grid = ares_vulkan::PositionGrid {
            n: grid.n,
            side: grid.side,
            pw: grid.pw,
            ph: grid.ph,
            sfx: grid.sfx,
            sfy: grid.sfy,
        };
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::positions`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::positions(self, stream, vk(x), vk(bias), vk(table), grid)
        }?)
    }

    unsafe fn rotate_heads(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        shape: crate::HeadShape,
        p0: u32,
        n_rows: u32,
        nx: u32,
        step: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::rotate_heads`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::rotate_heads(
                self,
                stream,
                vk(qkv),
                vk(bias),
                vk(heads),
                vk_head_shape(shape),
                p0,
                n_rows,
                nx,
                step,
            )
        }?)
    }

    unsafe fn attention(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: crate::HeadShape,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::attention`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::attention(
                self,
                stream,
                vk(heads),
                vk(out),
                vk_head_shape(shape),
                scale,
            )
        }?)
    }

    unsafe fn attention_window(
        &self,
        stream: &Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: crate::HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::attention_window`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::attention_window(
                self,
                stream,
                vk(heads),
                vk(out),
                vk_head_shape(shape),
                first,
                count,
                scale,
            )
        }?)
    }

    unsafe fn norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::norm_f32`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::norm_f32(
                self,
                stream,
                vk(x),
                vk(weight),
                vk(bias),
                n,
                n_rows,
                eps,
            )
        }?)
    }

    unsafe fn gelu_erf_f16(
        &self,
        stream: &Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gelu_erf_f16`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::gelu_erf_f16(
                self,
                stream,
                vk(y),
                vk(bias),
                vk(out),
                n,
                n_pad,
                n_rows,
            )
        }?)
    }

    unsafe fn positions_at(
        &self,
        stream: &Stream,
        x: DevicePtr,
        table: DevicePtr,
        pos: DevicePtr,
        n: u32,
        side: u32,
        pw: u32,
        ph: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::positions_at`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::positions_at(
                self,
                stream,
                vk(x),
                vk(table),
                vk(pos),
                n,
                side,
                pw,
                ph,
            )
        }?)
    }

    unsafe fn rotate_planes(
        &self,
        stream: &Stream,
        planes: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: crate::HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::rotate_planes`,
        // which the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::rotate_planes(
                self,
                stream,
                vk(planes),
                vk(bias),
                vk(heads),
                vk(pos),
                vk_head_shape(shape),
                p0,
                n_rows,
                step,
            )
        }?)
    }

    unsafe fn gather(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        index: DevicePtr,
        n_rows: u32,
        width: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gather`, which the
        // Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::TowerKernels::gather(
                self,
                stream,
                vk(src),
                vk(dst),
                vk(index),
                n_rows,
                width,
            )
        }?)
    }
}

fn vk_head_shape(s: crate::HeadShape) -> ares_vulkan::HeadShape {
    ares_vulkan::HeadShape { n_head: s.n_head, head_dim: s.head_dim, n_patches: s.n_patches }
}

#[allow(clippy::too_many_arguments)]
impl crate::NgramKernels<Vulkan> for ares_vulkan::Q4Kernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Q4Kernels::load(device)?)
    }

    unsafe fn ngram_decode(
        &self,
        stream: &Stream,
        shape: crate::NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::ngram_decode`, which
        // the Vulkan twin shares.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::ngram_decode(
                self,
                stream,
                vk_ngram(shape),
                vk(fetched),
                vk(emb),
                n_rows,
            )
        }?)
    }

    unsafe fn ngram_gate(
        &self,
        stream: &Stream,
        shape: crate::NgramShape,
        eps: f32,
        key: DevicePtr,
        value: DevicePtr,
        r: DevicePtr,
        norm_key: DevicePtr,
        norm_query: DevicePtr,
        norm_conv: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        gate_out: Option<DevicePtr>,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as in `ngram_decode`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::ngram_gate(
                self,
                stream,
                vk_ngram(shape),
                eps,
                vk(key),
                vk(value),
                vk(r),
                vk(norm_key),
                vk(norm_query),
                vk(norm_conv),
                vk(gated),
                vk(nrm),
                gate_out.map(vk),
                n_rows,
            )
        }?)
    }

    unsafe fn ngram_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: crate::NgramShape,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        taps_type: GgmlType,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: as in `ngram_decode`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::ngram_window(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_ngram(shape),
                vk(r),
                vk(gated),
                vk(nrm),
                vk(taps),
                taps_type,
                vk(history),
                slot_stride,
            )
        }?)
    }

    unsafe fn ngram_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: crate::NgramShape,
        which: CommitSet,
        nrm: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        // SAFETY: as in `ngram_decode`.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::ngram_commit(
                self,
                stream,
                vk(step),
                vk_dims(dims),
                vk_ngram(shape),
                vk_commit_set(which),
                vk(nrm),
                vk(history),
                slot_stride,
            )
        }?)
    }
}

#[cfg(test)]
mod tests {
    //! The conversions of the plain data: every value reaches `ares-vulkan`'s twin as it was,
    //! field by field and variant by variant, and what Vulkan does not have is refused.

    use super::*;

    fn at(n: u64) -> DevicePtr {
        DevicePtr::NULL.offset(n)
    }

    #[test]
    fn addresses_cross_both_ways_unchanged() {
        for raw in [0u64, 16, 0x7f12_3456_7890, u64::MAX] {
            assert_eq!(vk(at(raw)).as_raw(), raw);
            assert_eq!(ptr(vk(at(raw))), at(raw));
        }
    }

    #[test]
    fn the_enums_map_variant_by_variant() {
        for (from, to) in [
            (WeightLayout::File, ares_vulkan::Layout::File),
            (WeightLayout::Device, ares_vulkan::Layout::Device),
        ] {
            assert_eq!(layout(from), to);
        }
        for (from, to) in [
            (PrefillPath::Int8, ares_vulkan::PrefillPath::Int8),
            (PrefillPath::F16, ares_vulkan::PrefillPath::F16),
            (PrefillPath::F16Flush, ares_vulkan::PrefillPath::F16Flush),
        ] {
            assert_eq!(path(from), to);
            assert_eq!(path_back(to), from);
        }
        for (from, to) in [
            (Precision::Fast, ares_vulkan::Precision::Fast),
            (Precision::Exact, ares_vulkan::Precision::Exact),
        ] {
            assert_eq!(precision(from), to);
        }
        for (from, to) in [
            (ActivationForm::Int8, ares_vulkan::ActivationForm::Int8),
            (ActivationForm::F16, ares_vulkan::ActivationForm::F16),
        ] {
            assert_eq!(form(from), to);
            assert_eq!(form_back(to), from);
        }
        for (from, to) in
            [(NormKind::Rms, ares_vulkan::NormKind::Rms), (NormKind::L2, ares_vulkan::NormKind::L2)]
        {
            assert_eq!(vk_norm_kind(from), to);
        }
        for (from, to) in [
            (StateFormat::F32, ares_vulkan::StateFormat::F32),
            (StateFormat::F16, ares_vulkan::StateFormat::F16),
        ] {
            assert_eq!(vk_state_format(from), to);
        }
        for (from, to) in [
            (CommitSet::Deferred, ares_vulkan::CommitSet::Deferred),
            (CommitSet::Direct, ares_vulkan::CommitSet::Direct),
            (CommitSet::All, ares_vulkan::CommitSet::All),
        ] {
            assert_eq!(vk_commit_set(from), to);
        }
        for (from, to) in [
            (OutputGate::Silu, ares_vulkan::OutputGate::Silu),
            (OutputGate::Sigmoid, ares_vulkan::OutputGate::Sigmoid),
        ] {
            assert_eq!(vk_output_gate(from), to);
        }
        for (from, to) in [
            (crate::KeyFormat::F32, ares_vulkan::KeyFormat::F32),
            (crate::KeyFormat::F16, ares_vulkan::KeyFormat::F16),
        ] {
            assert_eq!(vk_key_format(from), to);
        }
        for (from, to) in [
            (crate::SelectionRule::CellBudget, ares_vulkan::SelectionRule::CellBudget),
            (crate::SelectionRule::WholeBlocks, ares_vulkan::SelectionRule::WholeBlocks),
        ] {
            assert_eq!(vk_selection(from), to);
        }
        for (from, to) in [(Wire::F16, ares_vulkan::Wire::F16), (Wire::F32, ares_vulkan::Wire::F32)]
        {
            assert_eq!(vk_wire(from), to);
        }
        for (from, to) in [
            (CacheFormat::F16, ares_vulkan::CacheFormat::F16),
            (CacheFormat::Q8, ares_vulkan::CacheFormat::Q8),
            (CacheFormat::Q7, ares_vulkan::CacheFormat::Q7),
            (CacheFormat::Q6, ares_vulkan::CacheFormat::Q6),
            (CacheFormat::Q5, ares_vulkan::CacheFormat::Q5),
            (CacheFormat::Q4, ares_vulkan::CacheFormat::Q4),
        ] {
            assert_eq!(cache_format(from), to);
        }
    }

    #[test]
    fn the_structures_keep_every_field() {
        assert_eq!(
            vk_dims(StepDims { n_rows: 1, n_segs: 2, max_seg_rows: 3, n_out: 4 }),
            ares_vulkan::StepDims { n_rows: 1, n_segs: 2, max_seg_rows: 3, n_out: 4 }
        );
        let rows = EmbedRows {
            ty: GgmlType::Q3_K,
            n_vocab: 248_320,
            n_embd: 5120,
            kept: crate::KeptRows { rows: at(0x1000), tokens: at(0x2000), count: 7 },
            staged: at(0x3000),
        };
        assert_eq!(
            vk_embed_rows(&rows),
            ares_vulkan::EmbedRows {
                ty: GgmlType::Q3_K,
                n_vocab: 248_320,
                n_embd: 5120,
                kept: ares_vulkan::KeptRows {
                    rows: ares_vulkan::DevicePtr::from_raw(0x1000),
                    tokens: ares_vulkan::DevicePtr::from_raw(0x2000),
                    count: 7,
                },
                staged: ares_vulkan::DevicePtr::from_raw(0x3000),
            }
        );
        assert_eq!(
            vk_rope(RopeParams {
                dim: 64,
                freq_base: 1e7,
                sections: [11, 11, 10, 0],
                normal: false,
                yarn: None,
            }),
            ares_vulkan::RopeParams {
                dim: 64,
                freq_base: 1e7,
                sections: [11, 11, 10, 0],
                normal: false,
                yarn: None,
            }
        );
        assert_eq!(
            vk_attention_shape(AttentionShape {
                n_head: 24,
                n_kv_head: 4,
                head_dim: 256,
                separate_gate: false,
                normal_rope: false
            }),
            ares_vulkan::AttentionShape {
                n_head: 24,
                n_kv_head: 4,
                head_dim: 256,
                separate_gate: false,
                normal_rope: false
            }
        );
        assert_eq!(
            vk_recurrent_shape(RecurrentShape {
                n_k_heads: 16,
                n_v_heads: 48,
                head_dim: 128,
                conv_kernel: 4
            }),
            ares_vulkan::RecurrentShape {
                n_k_heads: 16,
                n_v_heads: 48,
                head_dim: 128,
                conv_kernel: 4
            }
        );
        let geo = CacheGeometry {
            k: CacheFormat::Q8,
            v: CacheFormat::Q5,
            head_dim: 256,
            kv_heads: 4,
            kv_total: 8,
            first_kv_head: 2,
            q_per_kv: 6,
        };
        assert_eq!(
            geometry(&geo),
            ares_vulkan::CacheGeometry {
                k: ares_vulkan::CacheFormat::Q8,
                v: ares_vulkan::CacheFormat::Q5,
                head_dim: 256,
                kv_heads: 4,
                kv_total: 8,
                first_kv_head: 2,
                q_per_kv: 6,
            }
        );
        let batch = SampleBatch {
            logits: at(0x10),
            stride: 1,
            n_rows: 2,
            capacity: 3,
            n_local: 4,
            tokens: at(0x20),
            first: 5,
            inverse: at(0x30),
            vocab: 6,
            params: at(0x40),
            entries: at(0x50),
            masks: at(0x60),
            mask_words: 7,
            out: at(0x70),
            logprobs: at(0x80),
            scratch: at(0x90),
            exchange: at(0xa0),
            devices: 8,
            rank: 9,
        };
        let got = sample_batch(&batch);
        let addresses = [
            got.logits,
            got.tokens,
            got.inverse,
            got.params,
            got.entries,
            got.masks,
            got.out,
            got.logprobs,
            got.scratch,
            got.exchange,
        ]
        .map(ares_vulkan::DevicePtr::as_raw);
        assert_eq!(addresses, [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0]);
        let numbers = [
            got.stride,
            got.n_rows,
            got.capacity,
            got.n_local,
            got.first,
            got.vocab,
            got.mask_words,
            got.devices,
            got.rank,
        ];
        assert_eq!(numbers, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    /// The shapes of the indexer and the n-gram block keep every field: each is set to a value
    /// of its own.
    #[test]
    fn the_qwen4exp_shapes_keep_every_field() {
        let indexer =
            crate::IndexerShape { n_head: 3, key_dim: 96, block: 4, top_k: 2048, rope_dim: 64 };
        assert_eq!(
            vk_indexer(indexer),
            ares_vulkan::IndexerShape {
                n_head: 3,
                key_dim: 96,
                block: 4,
                top_k: 2048,
                rope_dim: 64
            }
        );
        let ngram = crate::NgramShape {
            n_stream: 4,
            n_embd: 2048,
            heads: 16,
            row_dim: 128,
            ty: GgmlType::IQ4_NL,
            conv_kernel: 4,
            dilation: 3,
        };
        assert_eq!(
            vk_ngram(ngram),
            ares_vulkan::NgramShape {
                n_stream: 4,
                n_embd: 2048,
                heads: 16,
                row_dim: 128,
                ty: GgmlType::IQ4_NL,
                conv_kernel: 4,
                dilation: 3,
            }
        );
    }

    #[test]
    fn what_vulkan_lacks_is_refused_and_the_rest_converted() {
        let (weight, out) = (at(0x100), at(0x200));
        assert_eq!(vk_merge_norm(MergeNorm::None).unwrap(), ares_vulkan::MergeNorm::None);
        assert_eq!(
            vk_merge_norm(MergeNorm::Rows { weight, out }).unwrap(),
            ares_vulkan::MergeNorm::Rows { weight: vk(weight), out: vk(out) }
        );
        assert_eq!(
            vk_merge_norm(MergeNorm::Quantized { weight, act: out }).unwrap(),
            ares_vulkan::MergeNorm::Quantized { weight: vk(weight), act: vk(out) }
        );
        for f16 in [
            MergeNorm::F16 { weight, act: out },
            MergeNorm::Both { weight, quantized: out, f16: out },
        ] {
            let error = vk_merge_norm(f16).unwrap_err();
            assert!(error.to_string().contains("f16"), "{error}");
        }
    }
}

/// The DeepSeek-V4.1 kernels on Vulkan: not built. [`crate::DeepSeek41Kernels::load`] refuses
/// every device by name, so no value of this type exists.
#[derive(Clone, Debug)]
pub enum NoDeepSeek41 {}

#[allow(clippy::too_many_arguments)]
impl crate::DeepSeek41Kernels<Vulkan> for NoDeepSeek41 {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Err(ares_vulkan::Error::Unsupported {
            device: device.info().name.clone(),
            reason: "DeepSeek-V4.1 kernels are CUDA-only".into(),
        }
        .into())
    }

    unsafe fn embed_streams(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn init_pre(&self, _: &Stream, _: DevicePtr, _: u32, _: u32) -> Result<()> {
        match *self {}
    }

    unsafe fn hc_mix(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: f32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn hc_split(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn hc_pre_norm(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: f32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn hc_post(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn swiglu_clamp_quant(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: f32,
        _: DevicePtr,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn swiglu_clamp_f16(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: f32,
        _: DevicePtr,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn engram_dequant(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: GgmlType,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn engram_gate(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rope_table(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
        _: f32,
        _: u32,
        _: f32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn finish_f32(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u64,
        _: Option<DevicePtr>,
        _: f32,
        _: u32,
        _: u32,
        _: Option<DevicePtr>,
        _: bool,
        _: u32,
        _: bool,
        _: Option<DevicePtr>,
        _: u64,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn store_entry_rows(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u64,
        _: Option<DevicePtr>,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: u32,
        _: Option<DevicePtr>,
        _: DevicePtr,
        _: &CacheGeometry,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn store_index_keys(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u64,
        _: u32,
        _: Option<DevicePtr>,
        _: DevicePtr,
        _: u32,
        _: DevicePtr,
        _: u64,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn compress_pool(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: i64,
        _: u32,
        _: u32,
        _: f32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn indexer_rope_table(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
        _: f32,
        _: u32,
        _: f32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn indexer_query_finish(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn indexer_key_finish(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn indexer_score(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: f32,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: Option<DevicePtr>,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn candidate_max(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn candidate_blocks(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn select_cells(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn sparse_attn(
        &self,
        _: &Stream,
        _: &CacheGeometry,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn attn_merge(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn attn_finish(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    /// DeepSeek-V4.1 kernels are CUDA-only; `load` refuses this type by name,
    /// so the Vulkan stub is unreachable. Its signature keeps the batch contract
    /// of `ares_cuda::DeepSeek41Kernels::matvec_precise` (`n_batch` rows, f32
    /// copy at `ares_act_x_offset(n_batch * n_in)`).
    unsafe fn matvec_precise(
        &self,
        _: &Stream,
        _: ares_core::GgmlType,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    /// As `matvec_precise`: unreachable on Vulkan, which refuses the
    /// DeepSeek-V4.1 kernels at load.
    unsafe fn matvec_precise_q6_fast(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rope_table_f64(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn finish_exact(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u64,
        _: Option<DevicePtr>,
        _: f32,
        _: u32,
        _: u32,
        _: Option<DevicePtr>,
        _: bool,
        _: u32,
        _: Option<DevicePtr>,
        _: u64,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn attn_exact(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn attn_f32(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn router_pick(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn output_a_grouped(
        &self,
        _: &Stream,
        _: GgmlType,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn weighted_add_f32(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn copy_strided(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn hc_mean(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn dspark_attn(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn dspark_conf_h(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: u32,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn markov_argmax_bf16(
        &self,
        _: &Stream,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }
}
