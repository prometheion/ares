//! The CUDA backend: every method forwards to `ares-cuda`'s own of the same name.

use ares_core::GgmlType;
use ares_cuda::Stream;

use crate::{ActivationForm, DevicePtr, Gpu, Precision, PrefillChoice, PrefillPath, Result};
use crate::{
    AttendBuffers, AttentionShape, CacheFormat, CacheGeometry, CommitSet, EmbedRows, MergeNorm,
    NormKind, OutputGate, PushSlot, RecurrentShape, RopeParams, SampleBatch, StateFormat, StepDims,
    WeightLayout, Wire,
};

/// The CUDA backend (`ares-cuda`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cuda;

impl Gpu for Cuda {
    const NAME: &'static str = "CUDA";
    type Device = ares_cuda::Device;
    type Stream = ares_cuda::Stream;
    type Event = ares_cuda::Event;
    type DeviceBuffer = ares_cuda::DeviceBuffer;
    type PinnedBuffer = ares_cuda::PinnedBuffer;
    type Kernels = ares_cuda::Kernels;
    type LayerKernels = ares_cuda::LayerKernels;
    type AttentionKernels = ares_cuda::AttentionKernels;
    type PlanConfig = ares_cuda::PlanConfig;
    type Planner = ares_cuda::Planner;
    type Plan = ares_cuda::Plan;
    type PlanBuffers = ares_cuda::PlanBuffers;
    type SamplerKernels = ares_cuda::SamplerKernels;
    type SamplePlan = ares_cuda::SamplePlan;
    type LayoutTable = ares_cuda::LayoutTable;
    type Mesh = ares_cuda::Mesh;
    type Lane = ares_cuda::Lane;
    type Parcel = ares_cuda::Parcel;
    type DflashKernels = ares_cuda::DflashKernels;
    type DeepSeek41Kernels = ares_cuda::DeepSeek41Kernels;
    type IndexerKernels = ares_cuda::Q4Kernels;
    type NgramKernels = ares_cuda::Q4Kernels;
    type TowerKernels = ares_cuda::TowerKernels;
    type ExpertKernels = ares_cuda::ExpertKernels;
    type ExpertRowKernels = ares_cuda::ExpertRowKernels;
    type MixerKernels = ares_cuda::Q4Kernels;
    type ExchangeKernels = ares_cuda::Q4Kernels;

    fn cuda_stream(stream: &ares_cuda::Stream) -> Option<&ares_cuda::Stream> {
        Some(stream)
    }
}

impl crate::Device<Cuda> for ares_cuda::Device {
    fn ordinal(&self) -> u32 {
        ares_cuda::Device::ordinal(self)
    }

    fn name(&self) -> &str {
        &self.info().name
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_cuda::Device::synchronize(self)?)
    }

    fn mem_info(&self) -> Result<(u64, u64)> {
        let info = ares_cuda::Device::mem_info(self)?;
        Ok((info.free, info.total))
    }

    fn room(&self) -> Result<u64> {
        Ok(ares_cuda::Device::room(self)?)
    }

    fn room_of_whole(&self) -> Result<u64> {
        Ok(ares_cuda::Device::room_of_whole(self)?)
    }

    fn host(&self) -> crate::HostDevice {
        crate::HostDevice::Cuda(self.clone())
    }

    fn l2_cache_bytes(&self) -> u32 {
        self.info().l2_cache_bytes
    }
}

impl crate::Stream<Cuda> for ares_cuda::Stream {
    fn new(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Stream::new(device, 0)?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::Stream::device(self)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_cuda::Stream::synchronize(self)?)
    }

    fn is_idle(&self) -> Result<bool> {
        Ok(ares_cuda::Stream::is_idle(self)?)
    }

    fn wait_event(&self, event: &ares_cuda::Event) -> Result<()> {
        Ok(ares_cuda::Stream::wait_event(self, event)?)
    }

    unsafe fn copy_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe { ares_cuda::Stream::copy_from_host(self, dst, src, len) }?)
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::copy_to_host(self, dst, src, len) }?)
    }

    unsafe fn copy(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::copy(self, dst, src, len) }?)
    }

    unsafe fn fill(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::fill(self, dst, value, len) }?)
    }

    unsafe fn copy_any(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::copy_any(self, dst, src, len) }?)
    }

    /// Page-locked host memory is at its host address for a CUDA device.
    unsafe fn copy_any_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()> {
        let dst = DevicePtr::NULL.offset(dst as u64);
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::copy_any(self, dst, src, len) }?)
    }

    unsafe fn copy_any_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()> {
        let src = DevicePtr::NULL.offset(src as u64);
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Stream::copy_any(self, dst, src, len) }?)
    }
}

impl crate::Event<Cuda> for ares_cuda::Event {
    fn new(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Event::new(device)?)
    }

    fn timed(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Event::timed(device)?)
    }

    fn record(&self, stream: &ares_cuda::Stream) -> Result<()> {
        Ok(ares_cuda::Event::record(self, stream)?)
    }

    fn record_in_graph(&self, stream: &ares_cuda::Stream) -> Result<()> {
        Ok(ares_cuda::Event::record_in_graph(self, stream)?)
    }

    fn is_done(&self) -> Result<bool> {
        Ok(ares_cuda::Event::is_done(self)?)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(ares_cuda::Event::synchronize(self)?)
    }

    fn elapsed_ms_since(&self, start: &Self) -> Result<f32> {
        Ok(ares_cuda::Event::elapsed_ms_since(self, start)?)
    }
}

impl crate::DeviceBuffer<Cuda> for ares_cuda::DeviceBuffer {
    fn new(device: &ares_cuda::Device, len: u64) -> Result<Self> {
        Ok(ares_cuda::DeviceBuffer::new(device, len)?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::DeviceBuffer::device(self)
    }

    fn ptr(&self) -> DevicePtr {
        ares_cuda::DeviceBuffer::ptr(self)
    }

    fn len(&self) -> u64 {
        ares_cuda::DeviceBuffer::len(self)
    }

    fn slice(&self, offset: u64, len: u64) -> Result<DevicePtr> {
        Ok(ares_cuda::DeviceBuffer::slice(self, offset, len)?)
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        Ok(ares_cuda::DeviceBuffer::write(self, offset, data)?)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        Ok(ares_cuda::DeviceBuffer::read(self, offset, out)?)
    }
}

impl crate::PinnedBuffer<Cuda> for ares_cuda::PinnedBuffer {
    fn new(device: &ares_cuda::Device, len: usize) -> Result<Self> {
        Ok(ares_cuda::PinnedBuffer::new(device, len)?)
    }

    fn as_ptr(&self) -> *const u8 {
        ares_cuda::PinnedBuffer::as_ptr(self)
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        ares_cuda::PinnedBuffer::as_mut_ptr(self)
    }
}

impl crate::Kernels<Cuda> for ares_cuda::Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Kernels::load(device)?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::Kernels::device(self)
    }

    unsafe fn add_f32(&self, stream: &Stream, y: DevicePtr, x: DevicePtr, n: u32) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_cuda::Kernels::add_f32(self, stream, y, x, n) }?)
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
        Ok(unsafe { ares_cuda::Kernels::scale_softcap_f32(self, stream, x, n, scale, cap) }?)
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
        Ok(unsafe { ares_cuda::Kernels::lora_rank(self, stream, x, a, tmp, rows, n_in, rank) }?)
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
            ares_cuda::Kernels::lora_add(
                self,
                stream,
                tmp,
                b,
                y,
                scales,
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
            ares_cuda::Kernels::lora_add_picked(
                self,
                stream,
                record,
                tmp,
                b,
                y,
                scales,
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
            ares_cuda::Kernels::lora_embed_add(
                self,
                stream,
                record,
                a,
                b,
                x,
                scales,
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
        Ok(unsafe { ares_cuda::Kernels::silu_mul_f32(self, stream, gate, up, out, n) }?)
    }

    unsafe fn copy_bytes(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        src: DevicePtr,
        len: usize,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Kernels::copy_bytes(self, stream, dst, src, len) }?)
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
        Ok(unsafe { ares_cuda::Kernels::add_to_f32(self, stream, out, a, b, n) }?)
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
        Ok(unsafe { ares_cuda::Kernels::rms_norm_f32(self, stream, x, weight, y, n, rows, eps) }?)
    }

    fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64 {
        ares_cuda::Kernels::quantized_activation_bytes(n_in, n_batch)
    }

    fn has_fast_matvec(ty: GgmlType) -> bool {
        ares_cuda::Kernels::has_fast_matvec(ty)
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
        Ok(unsafe { ares_cuda::Kernels::quantize_activations(self, stream, x, q, n_in, n_batch) }?)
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
        Ok(unsafe { ares_cuda::Kernels::matvec(self, stream, ty, w, q, y, n_in, n_out, n_batch) }?)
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
            ares_cuda::Kernels::matvec_exact(self, stream, ty, w, q, y, n_in, n_out, n_batch)
        }?)
    }

    fn has_matvec_two(&self) -> bool {
        true
    }

    unsafe fn matvec_two(
        &self,
        stream: &Stream,
        two: &crate::MatvecTwo,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Kernels::matvec_two(self, stream, two, q, n_in, n_batch) }?)
    }

    fn tensor_cores_full_rate(&self) -> bool {
        ares_cuda::Kernels::tensor_cores_full_rate(self)
    }

    fn decode_kernel_rows(ty: GgmlType) -> Option<u32> {
        ares_cuda::Kernels::decode_kernel_rows(ty)
    }

    fn has_prefill_path(&self, ty: GgmlType, path: PrefillPath) -> bool {
        ares_cuda::Kernels::has_prefill_path(self, ty, path)
    }

    fn prefill_path_for(&self, ty: GgmlType, precision: Precision) -> Result<PrefillPath> {
        Ok(ares_cuda::Kernels::prefill_path_for(self, ty, precision)?)
    }

    fn prefill_activation_bytes(path: PrefillPath, n_in: u32, n_rows: u32) -> u64 {
        ares_cuda::Kernels::prefill_activation_bytes(path, n_in, n_rows)
    }

    fn matmul_input_multiple(ty: GgmlType) -> u32 {
        ty.block_values().max(32)
    }

    unsafe fn prepare_prefill_activations(
        &self,
        stream: &Stream,
        path: PrefillPath,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::Kernels::prepare_prefill_activations(
                self, stream, path, x, out, n_in, n_rows,
            )
        }?)
    }

    unsafe fn matmul(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::Kernels::matmul(self, stream, ty, path, w, act, y, n_in, n_out, n_rows)
        }?)
    }

    fn has_device_layout(ty: GgmlType, n_in: u32) -> bool {
        ares_cuda::Kernels::has_device_layout(ty, n_in)
    }

    fn layout_for(&self, ty: GgmlType, n_in: u32) -> WeightLayout {
        ares_cuda::Kernels::layout_for(self, ty, n_in)
    }

    fn layout_bytes(ty: GgmlType, layout: WeightLayout, n_out: u32, n_in: u32) -> Option<u64> {
        ares_cuda::Kernels::layout_bytes(ty, layout, n_out, n_in)
    }

    fn layout_alignment(ty: GgmlType, layout: WeightLayout) -> u64 {
        ares_cuda::Kernels::layout_alignment(ty, layout)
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
        Ok(unsafe { ares_cuda::Kernels::rearrange(self, stream, ty, src, dst, n_out, n_in) }?)
    }

    fn layout_table(&self, ty: GgmlType) -> Result<ares_cuda::LayoutTable> {
        Ok(ares_cuda::Kernels::layout_table(self, ty)?)
    }

    fn measure_layout(&self, ty: GgmlType) -> Result<ares_cuda::LayoutTable> {
        Ok(ares_cuda::Kernels::measure_layout(self, ty)?)
    }

    fn activation_form(
        &self,
        ty: GgmlType,
        layout: WeightLayout,
        precision: Precision,
        n_rows: u32,
    ) -> Result<ActivationForm> {
        Ok(ares_cuda::Kernels::activation_form(self, ty, layout, precision, n_rows)?)
    }

    fn activation_bytes(form: ActivationForm, n_in: u32, n_rows: u32) -> u64 {
        ares_cuda::Kernels::activation_bytes(form, n_in, n_rows)
    }

    unsafe fn prepare_activations(
        &self,
        stream: &Stream,
        form: ActivationForm,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::Kernels::prepare_activations(self, stream, form, x, out, n_in, n_rows)
        }?)
    }

    unsafe fn product(
        &self,
        stream: &Stream,
        ty: GgmlType,
        layout: WeightLayout,
        precision: Precision,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::Kernels::product(
                self, stream, ty, layout, precision, w, act, y, n_in, n_out, n_rows,
            )
        }?)
    }

    fn tune_layout(&self, ty: GgmlType, n_out: u32, n_in: u32) -> Result<()> {
        ares_cuda::Kernels::tune_layout(self, ty, n_out, n_in)?;
        Ok(())
    }

    fn tune_layout_over(
        &self,
        ty: GgmlType,
        n_out: u32,
        n_in: u32,
        region: &ares_cuda::DeviceBuffer,
    ) -> Result<()> {
        ares_cuda::Kernels::tune_layout_over(self, ty, n_out, n_in, region)?;
        Ok(())
    }

    fn prefill_choice(&self, ty: GgmlType) -> Result<PrefillChoice> {
        Ok(ares_cuda::Kernels::prefill_choice(self, ty)?)
    }

    fn measure_prefill_path(&self, ty: GgmlType) -> Result<PrefillChoice> {
        Ok(ares_cuda::Kernels::measure_prefill_path(self, ty)?)
    }
}

impl crate::LayerKernels<Cuda> for ares_cuda::LayerKernels {
    const GATED_NORM_F16_MAX_HEADS: u32 = ares_cuda::LayerKernels::GATED_NORM_F16_MAX_HEADS;
    const SWIGLU_F16_MAX_WIDTH: u32 = ares_cuda::LayerKernels::SWIGLU_F16_MAX_WIDTH;

    fn load(kernels: &ares_cuda::Kernels) -> Result<Self> {
        Ok(ares_cuda::LayerKernels::load(kernels.device())?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::LayerKernels::device(self)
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
        Ok(unsafe { ares_cuda::LayerKernels::embed_gather(self, stream, step, dims, source, out) }?)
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
            ares_cuda::LayerKernels::head_norm(self, stream, kind, x, weight, y, rows, width, eps)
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
            ares_cuda::LayerKernels::gather_rows(self, stream, step, dims, x, weight, y, d, eps)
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
        Ok(unsafe { ares_cuda::LayerKernels::rope_table(self, stream, step, dims, table, rope) }?)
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
            ares_cuda::LayerKernels::attn_prep(
                self, stream, step, dims, shape, rope_dim, eps, qg, k, q_norm, k_norm, table,
                q_out, gate_out, k_out,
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
            ares_cuda::LayerKernels::conv_window(
                self,
                stream,
                step,
                dims,
                shape,
                l2_eps,
                qkv,
                taps,
                conv_state,
                conv_slot_stride,
                q_out,
                kv_out,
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
            ares_cuda::LayerKernels::delta_window(
                self,
                stream,
                step,
                dims,
                shape,
                format,
                q,
                kv,
                alpha,
                beta_in,
                dt_bias,
                ssm_a,
                state,
                state_slot_stride,
                out,
                tree_scratch,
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
            ares_cuda::LayerKernels::delta_commit(
                self,
                stream,
                step,
                dims,
                shape,
                format,
                kv,
                alpha,
                beta_in,
                dt_bias,
                ssm_a,
                state,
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
            ares_cuda::LayerKernels::conv_commit(
                self,
                stream,
                step,
                dims,
                shape,
                which,
                qkv,
                conv_state,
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
            ares_cuda::LayerKernels::commit(
                self,
                stream,
                step,
                dims,
                shape,
                format,
                qkv,
                kv,
                alpha,
                beta_in,
                dt_bias,
                ssm_a,
                conv_state,
                conv_slot_stride,
                state,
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
            ares_cuda::LayerKernels::gated_norm_quant(
                self, stream, gate, o, z, weight, act, items, width, eps, f32_out,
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
        Ok(unsafe { ares_cuda::LayerKernels::swiglu_quant(self, stream, gate, up, act, n_values) }?)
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
            ares_cuda::LayerKernels::gated_norm_f16(
                self, stream, gate, o, z, weight, act, n_rows, n_heads, width, eps, f32_out,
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
            ares_cuda::LayerKernels::swiglu_f16(self, stream, gate, up, act, n_rows, n_in)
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
            ares_cuda::LayerKernels::place_rows(
                self, stream, src, dst, n_rows, width, dst_width, at,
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
            ares_cuda::LayerKernels::partial_to_wire(self, stream, form, p, wire, n_rows, d)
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
            ares_cuda::LayerKernels::merge_wire(
                self,
                stream,
                form,
                x,
                own,
                peers,
                peer_stride,
                n_peers,
                own_rank,
                n_rows,
                d,
                norm,
                eps,
            )
        }?)
    }

    unsafe fn merge_push(
        &self,
        stream: &Stream,
        form: Wire,
        p: DevicePtr,
        x: DevicePtr,
        slot: PushSlot,
        n_rows: u32,
        d: u32,
        norm: MergeNorm,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to.
        Ok(unsafe {
            ares_cuda::LayerKernels::merge_push(
                self, stream, form, p, x, slot, n_rows, d, norm, eps,
            )
        }?)
    }
}

impl crate::AttentionKernels<Cuda> for ares_cuda::AttentionKernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::AttentionKernels::load(device)?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::AttentionKernels::device(self)
    }

    fn plan_config(&self) -> ares_cuda::PlanConfig {
        // The shapes this device's kernels hold (fewer on Turing), with the plan of every
        // class's count of prompt blocks.
        ares_cuda::PlanConfig {
            held_vecs: ares_cuda::AttentionKernels::plan_config(self).held_vecs,
            ..ares_cuda::PlanConfig::for_multiprocessors(self.device().info().multiprocessors)
        }
    }

    fn check(&self, geo: &CacheGeometry) -> Result<()> {
        Ok(ares_cuda::AttentionKernels::check(self, geo)?)
    }

    unsafe fn attend(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        plan: &ares_cuda::PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_cuda::AttentionKernels::attend(self, stream, geo, plan, buffers, scale) }?)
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
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::AttentionKernels::append(
                self,
                stream,
                geo,
                rows,
                n_rows,
                k,
                v,
                tables,
                exact_pool,
                converted_pool,
                far_pool,
                far_map,
                status,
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
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::AttentionKernels::convert(
                self,
                stream,
                geo,
                jobs,
                n_jobs,
                exact_pool,
                converted_pool,
                far_pool,
                far_map,
                status,
            )
        }?)
    }

    fn far_blocks(&self) -> bool {
        true
    }

    unsafe fn far_reset(&self, stream: &Stream, far: &ares_cuda::FarBlocks) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::AttentionKernels::far_reset(self, stream, far) }?)
    }

    unsafe fn far_resolve(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        far: &ares_cuda::FarBlocks,
        far_pool: DevicePtr,
        rows: (DevicePtr, u32),
        lists: (DevicePtr, DevicePtr, u32),
        window: u32,
        tables: DevicePtr,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::AttentionKernels::far_resolve(
                self, stream, geo, far, far_pool, rows, lists, window, tables,
            )
        }?)
    }

    unsafe fn far_forget(
        &self,
        stream: &Stream,
        far: &ares_cuda::FarBlocks,
        slots: std::ops::Range<u32>,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::AttentionKernels::far_forget(self, stream, far, slots) }?)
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
            ares_cuda::AttentionKernels::encode_tile_f32(
                self, stream, src, rows, head_dim, format, use_mean, mean_out, rows_out, status,
            )
        }?)
    }
}

impl crate::PlanConfig for ares_cuda::PlanConfig {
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
        ares_cuda::PlanConfig::state_slots_bound(
            self, kv_heads, q_per_kv, rows, alone, sequences, mean,
        )
    }

    fn row_slots_bound(cells: u32) -> u64 {
        ares_cuda::PlanConfig::row_slots_bound(cells)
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
        ares_cuda::PlanConfig::plan_bytes_bound(
            self, kv_heads, q_per_kv, rows, alone, sequences, mean,
        )
    }

    fn cut_items_bound(&self, q_per_kv: u32) -> u64 {
        ares_cuda::PlanConfig::cut_items_bound(self, q_per_kv)
    }
}

impl crate::Planner<Cuda> for ares_cuda::Planner {
    fn new(geo: CacheGeometry, cfg: ares_cuda::PlanConfig, n_rows: u32) -> Self {
        ares_cuda::Planner::new(geo, cfg, n_rows)
    }

    fn dense(&mut self, table: u32, entries: &[u32], first_row: u32, n_rows: u32, pos0: u32) {
        ares_cuda::Planner::dense(self, table, entries, first_row, n_rows, pos0)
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
        ares_cuda::Planner::window(self, table, entries, first_row, n_rows, pos0, swap)
    }

    fn sparse(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[std::ops::Range<u32>],
    ) {
        ares_cuda::Planner::sparse(self, table, entries, row, pos, ranges)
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
        ares_cuda::Planner::sparse_alone(self, table, entries, row, pos, ranges, swap)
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
        ares_cuda::Planner::tree_row(self, table, entries, row, pos, ranges, swap)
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
        ares_cuda::Planner::sliding(self, table, entries, first_row, n_rows, pos0, window)
    }

    fn finish(self) -> ares_cuda::Plan {
        ares_cuda::Planner::finish(self)
    }
}

impl crate::Plan<Cuda> for ares_cuda::Plan {
    fn state_bytes(&self, geo: &CacheGeometry) -> u64 {
        ares_cuda::Plan::state_bytes(self, geo)
    }

    fn state_slots(&self) -> u32 {
        self.state_slots
    }

    fn bytes(&self) -> u64 {
        self.layout().bytes
    }

    fn write(&self, dst: &mut [u8]) {
        ares_cuda::Plan::write(self, dst)
    }

    fn upload(&self, device: &ares_cuda::Device) -> Result<ares_cuda::PlanBuffers> {
        Ok(ares_cuda::Plan::upload(self, device)?)
    }

    unsafe fn on_device(&self, base: DevicePtr) -> ares_cuda::PlanBuffers {
        // SAFETY: the caller's guarantee.
        unsafe { ares_cuda::Plan::on_device(self, base) }
    }

    fn list_arrays(&self) -> (u64, u64) {
        let layout = self.layout();
        (layout.items, layout.ranges)
    }

    crate::attention::listed_plan!(ares_cuda);
}

impl crate::PlanBuffers for ares_cuda::PlanBuffers {
    fn rows(&self) -> DevicePtr {
        ares_cuda::PlanBuffers::rows(self)
    }
}

impl crate::SamplePlan for ares_cuda::SamplePlan {
    fn of<'a>(rows: impl IntoIterator<Item = &'a ares_sampler::SampleRow>) -> Self {
        ares_cuda::SamplePlan::of(rows)
    }

    fn logprobs(&self) -> bool {
        ares_cuda::SamplePlan::logprobs(self)
    }
}

impl crate::SamplerKernels<Cuda> for ares_cuda::SamplerKernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::SamplerKernels::load(device)?)
    }

    fn device(&self) -> &ares_cuda::Device {
        ares_cuda::SamplerKernels::device(self)
    }

    fn scratch_bytes(rows: u32) -> u64 {
        ares_cuda::SamplerKernels::scratch_bytes(rows)
    }

    fn exchange_values(rows: u32, devices: u32) -> u32 {
        ares_cuda::SamplerKernels::exchange_values(rows, devices)
    }

    unsafe fn clear(&self, stream: &Stream, scratch: DevicePtr, rows: u32) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_cuda::SamplerKernels::clear(self, stream, scratch, rows) }?)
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
            ares_cuda::SamplerKernels::invert(self, stream, tokens, n_local, inverse, vocab)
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
        Ok(unsafe { ares_cuda::SamplerKernels::scores(self, stream, batch, pairs, n, out) }?)
    }

    unsafe fn sample<E: From<crate::Error>>(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        plan: ares_cuda::SamplePlan,
        mut exchange: impl FnMut(DevicePtr, u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        /// The error of either the kernels or the exchange, for `ares_cuda`'s `sample`.
        enum Either<E> {
            Kernels(ares_cuda::Error),
            Exchange(E),
        }
        impl<E> From<ares_cuda::Error> for Either<E> {
            fn from(e: ares_cuda::Error) -> Self {
                Either::Kernels(e)
            }
        }
        // SAFETY: as above.
        let result = unsafe {
            ares_cuda::SamplerKernels::sample(self, stream, batch, plan, |ptr, n| {
                exchange(ptr, n).map_err(Either::Exchange)
            })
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
            ares_cuda::SamplerKernels::draft_put(
                self,
                stream,
                picks,
                n,
                next_tokens,
                n_next,
                record_tokens,
                record_rows,
                drafts,
                draft_at,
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
            ares_cuda::SamplerKernels::gather_hidden(self, stream, dst, src, index, n, d)
        }?)
    }
}

impl crate::Mesh<Cuda> for ares_cuda::Mesh {
    fn new(devices: &[ares_cuda::Device], max_values: u32) -> Result<Self> {
        Ok(ares_cuda::Mesh::new(devices, max_values)?)
    }

    fn with_slots(self, slots: u32, slot_bytes: u64) -> Result<Self> {
        Ok(ares_cuda::Mesh::with_slots(self, slots, slot_bytes)?)
    }

    fn release_waiters(&self) -> Result<()> {
        Ok(ares_cuda::Mesh::release_waiters(self)?)
    }

    fn release_waiters_until_idle(
        &self,
        stream: &Stream,
        patience: std::time::Duration,
    ) -> Result<bool> {
        Ok(ares_cuda::Mesh::release_waiters_until_idle(self, stream, patience)?)
    }

    unsafe fn sum_f32(&self, streams: &[&Stream], partials: &[DevicePtr], n: u32) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the call it forwards to (so below).
        Ok(unsafe { ares_cuda::Mesh::sum_f32(self, streams, partials, n) }?)
    }

    fn push_bytes(&self) -> u64 {
        ares_cuda::Mesh::push_bytes(self)
    }

    fn push(&self, rank: usize) -> Option<PushSlot> {
        ares_cuda::Mesh::push(self, rank)
    }

    fn slots(&self) -> u32 {
        ares_cuda::Mesh::slots(self)
    }

    fn slot_bytes(&self) -> u64 {
        ares_cuda::Mesh::slot_bytes(self)
    }

    fn outbox(&self, rank: usize, stream: &Stream, slot: u32) -> Result<DevicePtr> {
        Ok(ares_cuda::Mesh::outbox(self, rank, stream, slot)?)
    }

    unsafe fn post(&self, rank: usize, stream: &Stream, slot: u32, bytes: u64) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Mesh::post(self, rank, stream, slot, bytes) }?)
    }

    unsafe fn arrive(&self, rank: usize, stream: &Stream, slot: u32) -> Result<DevicePtr> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Mesh::arrive(self, rank, stream, slot) }?)
    }

    fn consumed(&self, rank: usize, stream: &Stream, slot: u32) -> Result<()> {
        Ok(ares_cuda::Mesh::consumed(self, rank, stream, slot)?)
    }
}

impl crate::Lane<Cuda> for ares_cuda::Lane {
    fn new(
        mesh: &ares_cuda::Mesh,
        from: usize,
        to: usize,
        slots: u32,
        max_values: u32,
    ) -> Result<Self> {
        Ok(ares_cuda::Lane::new(mesh, from, to, slots, max_values)?)
    }

    unsafe fn send_f32(
        &self,
        sender: &Stream,
        src: DevicePtr,
        n: u32,
    ) -> Result<ares_cuda::Parcel> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Lane::send_f32(self, sender, src, n) }?)
    }

    unsafe fn receive(&self, receiver: &Stream, parcel: &ares_cuda::Parcel) -> Result<DevicePtr> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::Lane::receive(self, receiver, parcel) }?)
    }

    fn release(&self, receiver: &Stream, parcel: ares_cuda::Parcel) -> Result<()> {
        Ok(ares_cuda::Lane::release(self, receiver, parcel)?)
    }
}

impl crate::DflashKernels<Cuda> for ares_cuda::DflashKernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::DflashKernels::load(device)?)
    }

    fn top_scratch_bytes(rows: u32, n: u32, k: u32) -> u64 {
        ares_cuda::dflash_top_scratch_bytes(rows, n, k)
    }

    fn attend_scratch_bytes(sequences: u32, heads: u32, block: u32, window: u32) -> u64 {
        ares_cuda::dflash_attend_scratch_bytes(sequences, heads, block, window)
    }

    unsafe fn tap(
        &self,
        stream: &Stream,
        src: DevicePtr,
        n: u32,
        stream_pitch: u64,
        row_pitch: u32,
        dst: DevicePtr,
        dst_pitch: u32,
        d: u32,
        rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::tap(
                self,
                stream,
                src,
                n,
                stream_pitch,
                row_pitch,
                dst,
                dst_pitch,
                d,
                rows,
            )
        }?)
    }

    unsafe fn conv(
        &self,
        stream: &Stream,
        x: DevicePtr,
        dynamic: DevicePtr,
        base: DevicePtr,
        y: DevicePtr,
        d: u32,
        group: u32,
        kernel: u32,
        side: u32,
        block: u32,
        rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::conv(
                self, stream, x, dynamic, base, y, d, group, kernel, side, block, rows,
            )
        }?)
    }

    unsafe fn head_norm_rope(
        &self,
        stream: &Stream,
        x: DevicePtr,
        norm: Option<DevicePtr>,
        heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::head_norm_rope(
                self, stream, x, norm, heads, dim, positions, base, eps, rows,
            )
        }?)
    }

    unsafe fn ring_write(
        &self,
        stream: &Stream,
        k: DevicePtr,
        v: DevicePtr,
        ring: &ares_cuda::Ring,
        slots: DevicePtr,
        positions: DevicePtr,
        layer: u32,
        rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::ring_write(
                self, stream, k, v, ring, slots, positions, layer, rows,
            )
        }?)
    }

    unsafe fn attend(
        &self,
        stream: &Stream,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        ring: &ares_cuda::Ring,
        out: DevicePtr,
        seqs: DevicePtr,
        scratch: DevicePtr,
        layer: u32,
        window: u32,
        block: u32,
        causal: bool,
        heads: u32,
        kv_heads: u32,
        sequences: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::attend(
                self, stream, q, k, v, ring, out, seqs, scratch, layer, window, block, causal,
                heads, kv_heads, sequences,
            )
        }?)
    }

    unsafe fn swiglu(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_cuda::DflashKernels::swiglu(self, stream, gate, up, out, n) }?)
    }

    unsafe fn top(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        n: u32,
        stride: u32,
        k: u32,
        cols: DevicePtr,
        vals: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::top(
                self, stream, logits, n, stride, k, cols, vals, scratch, rows,
            )
        }?)
    }

    unsafe fn select(
        &self,
        stream: &Stream,
        cols: DevicePtr,
        vals: DevicePtr,
        gate: DevicePtr,
        head_tokens: DevicePtr,
        selector: &ares_cuda::Selector,
        positions: u32,
        seqs: DevicePtr,
        lattice: DevicePtr,
        record_tokens: DevicePtr,
        drafts: DevicePtr,
        probs: DevicePtr,
        sequences: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::select(
                self,
                stream,
                cols,
                vals,
                gate,
                head_tokens,
                selector,
                positions,
                seqs,
                lattice,
                record_tokens,
                drafts,
                probs,
                sequences,
            )
        }?)
    }

    unsafe fn tree(
        &self,
        stream: &Stream,
        vals: DevicePtr,
        lattice: DevicePtr,
        seqs: DevicePtr,
        k: u32,
        positions: u32,
        tree: DevicePtr,
        sequences: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_cuda::DflashKernels::tree(
                self, stream, vals, lattice, seqs, k, positions, tree, sequences,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::IndexerKernels<Cuda> for ares_cuda::Q4Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Q4Kernels::load(device)?)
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::indexer_window`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::indexer_window(
                self,
                stream,
                step,
                dims,
                shape,
                format,
                eps,
                attn_rows,
                iq,
                raw,
                q_norm,
                k_norm,
                rope,
                u_out,
                carry,
                carry_stride,
                key_table,
                key_pool,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::indexer_commit`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::indexer_commit(
                self,
                stream,
                step,
                dims,
                shape,
                which,
                attn_rows,
                raw,
                rope,
                carry,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::block_scores`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::block_scores(
                self, stream, shape, format, attn_rows, u, key_table, key_pool, scores, row0,
                n_rows, max_blocks,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::select`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::select(
                self,
                stream,
                shape,
                rule,
                attn_rows,
                scores,
                tables,
                lists,
                counts,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::hand_over`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::hand_over(self, stream, hands, counts, ranges, items, n_rows)
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::TowerKernels<Cuda> for ares_cuda::TowerKernels {
    fn load(device: &ares_cuda::Device, _kernels: &ares_cuda::Kernels, _head: u32) -> Result<Self> {
        // One kernel per head size, nothing to check at load.
        Ok(ares_cuda::TowerKernels::load(device)?)
    }

    fn has_attention(head_dim: u32) -> bool {
        ares_cuda::TowerKernels::has_attention(head_dim)
    }

    fn prepare(&self) -> Result<()> {
        // The module was loaded with the kernels.
        Ok(())
    }

    fn attention_note(&self) -> String {
        "the attention runs on tensor cores (the one kernel CUDA has)".to_owned()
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::norm_f16`.
        Ok(unsafe {
            ares_cuda::TowerKernels::norm_f16(
                self, stream, x, weight, bias, out, n, group, n_rows, eps,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gelu_f16`.
        Ok(unsafe {
            ares_cuda::TowerKernels::gelu_f16(self, stream, y, bias, out, n, n_pad, n_rows)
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::residual`.
        Ok(unsafe { ares_cuda::TowerKernels::residual(self, stream, x, y, bias, n, n_rows) }?)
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::place`.
        Ok(unsafe {
            ares_cuda::TowerKernels::place(
                self, stream, src, dst, bias, n_rows, width, dst_width, at,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::positions`.
        Ok(unsafe { ares_cuda::TowerKernels::positions(self, stream, x, bias, table, grid) }?)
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::rotate_heads`.
        Ok(unsafe {
            ares_cuda::TowerKernels::rotate_heads(
                self, stream, qkv, bias, heads, shape, p0, n_rows, nx, step,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::attention`.
        Ok(unsafe { ares_cuda::TowerKernels::attention(self, stream, heads, out, shape, scale) }?)
    }

    unsafe fn attention_window(
        &self,
        stream: &ares_cuda::Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: crate::HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::attention_window`.
        Ok(unsafe {
            ares_cuda::TowerKernels::attention_window(
                self, stream, heads, out, shape, first, count, scale,
            )
        }?)
    }

    unsafe fn norm_f32(
        &self,
        stream: &ares_cuda::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::norm_f32`.
        Ok(unsafe {
            ares_cuda::TowerKernels::norm_f32(self, stream, x, weight, bias, n, n_rows, eps)
        }?)
    }

    unsafe fn gelu_erf_f16(
        &self,
        stream: &ares_cuda::Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gelu_erf_f16`.
        Ok(unsafe {
            ares_cuda::TowerKernels::gelu_erf_f16(self, stream, y, bias, out, n, n_pad, n_rows)
        }?)
    }

    unsafe fn positions_at(
        &self,
        stream: &ares_cuda::Stream,
        x: DevicePtr,
        table: DevicePtr,
        pos: DevicePtr,
        n: u32,
        side: u32,
        pw: u32,
        ph: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::positions_at`.
        Ok(unsafe {
            ares_cuda::TowerKernels::positions_at(self, stream, x, table, pos, n, side, pw, ph)
        }?)
    }

    unsafe fn rotate_planes(
        &self,
        stream: &ares_cuda::Stream,
        planes: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: crate::HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::rotate_planes`.
        Ok(unsafe {
            ares_cuda::TowerKernels::rotate_planes(
                self, stream, planes, bias, heads, pos, shape, p0, n_rows, step,
            )
        }?)
    }

    unsafe fn gather(
        &self,
        stream: &ares_cuda::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        index: DevicePtr,
        n_rows: u32,
        width: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::TowerKernels::gather`.
        Ok(unsafe {
            ares_cuda::TowerKernels::gather(self, stream, src, dst, index, n_rows, width)
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::NgramKernels<Cuda> for ares_cuda::Q4Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Q4Kernels::load(device)?)
    }

    unsafe fn ngram_decode(
        &self,
        stream: &Stream,
        shape: crate::NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::ngram_decode`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::ngram_decode(self, stream, shape, fetched, emb, n_rows)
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::ngram_gate`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::ngram_gate(
                self, stream, shape, eps, key, value, r, norm_key, norm_query, norm_conv, gated,
                nrm, gate_out, n_rows,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::ngram_window`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::ngram_window(
                self,
                stream,
                step,
                dims,
                shape,
                r,
                gated,
                nrm,
                taps,
                taps_type,
                history,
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
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::ngram_commit`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::ngram_commit(
                self,
                stream,
                step,
                dims,
                shape,
                which,
                nrm,
                history,
                slot_stride,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::ExpertKernels<Cuda> for ares_cuda::ExpertKernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::ExpertKernels::load(device)?)
    }

    fn choice(&self, shape: &crate::ExpertShape) -> crate::ExpertChoice {
        ares_cuda::ExpertKernels::choice(self, shape)
    }

    fn keep_choice(&self, shape: &crate::ExpertShape, choice: crate::ExpertChoice) {
        ares_cuda::ExpertKernels::keep_choice(self, shape, choice)
    }

    fn measure(
        &self,
        shape: &crate::ExpertShape,
        samples: &[crate::ExpertSample<'_>],
    ) -> Result<crate::ExpertChoice> {
        Ok(ares_cuda::ExpertKernels::measure(self, shape, samples)?)
    }

    fn hidden_order(&self, shape: &crate::ExpertShape) -> u32 {
        ares_cuda::ExpertKernels::hidden_order(self, shape)
    }

    fn price_in_ram_bytes(shape: &crate::ExpertShape) -> u64 {
        ares_cuda::ExpertKernels::price_in_ram_bytes(shape)
    }

    fn price_in_ram(&self, shape: &crate::ExpertShape) -> Result<crate::InRamPrice> {
        Ok(ares_cuda::ExpertKernels::price_in_ram(self, shape)?)
    }

    unsafe fn route(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::route`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::route(
                self, stream, shape, router, act, logits, slot_table, record, n_rows, token,
            )
        }?)
    }

    unsafe fn route_sqrt_softplus(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        bias: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        route_scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of
        // `ares_cuda::ExpertKernels::route_sqrt_softplus`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::route_sqrt_softplus(
                self,
                stream,
                shape,
                router,
                act,
                logits,
                bias,
                slot_table,
                record,
                n_rows,
                token,
                route_scale,
            )
        }?)
    }

    unsafe fn route_pruned(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        prune: &crate::Prune,
        layer: &crate::PruneLayer,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::route_pruned`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::route_pruned(
                self, stream, shape, router, act, logits, slot_table, record, n_rows, token, prune,
                layer,
            )
        }?)
    }

    unsafe fn logits(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::logits`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::logits(self, stream, shape, router, act, logits, n_rows)
        }?)
    }

    unsafe fn select(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::select`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::select(
                self, stream, shape, logits, slot_table, record, n_rows, token,
            )
        }?)
    }

    unsafe fn predict(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        routers: &[DevicePtr],
        act: DevicePtr,
        logits: DevicePtr,
        lists: DevicePtr,
        list_bytes: u64,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::predict`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::predict(
                self, stream, shape, routers, act, logits, lists, list_bytes, n_rows, token,
            )
        }?)
    }

    unsafe fn present(
        &self,
        stream: &Stream,
        slot_table: DevicePtr,
        present: DevicePtr,
        n_experts: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::present`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::present(self, stream, slot_table, present, n_experts)
        }?)
    }

    unsafe fn count_picks(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        record: DevicePtr,
        counts: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::count_picks`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::count_picks(self, stream, shape, record, counts, n_rows)
        }?)
    }

    unsafe fn logits_rows(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::logits_rows`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::logits_rows(self, stream, shape, router, act, logits, n_rows)
        }?)
    }

    unsafe fn pick_rows(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::pick_rows`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::pick_rows(self, stream, shape, logits, record, n_rows)
        }?)
    }

    unsafe fn pick_rows_into(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::pick_rows_into`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::pick_rows_into(
                self,
                stream,
                shape,
                logits,
                record,
                n_rows,
                row0,
                record_rows,
            )
        }?)
    }

    unsafe fn pick_rows_into_sqrt_softplus(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        logits: DevicePtr,
        bias: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
        route_scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of
        // `ares_cuda::ExpertKernels::pick_rows_into_sqrt_softplus`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::pick_rows_into_sqrt_softplus(
                self,
                stream,
                shape,
                logits,
                bias,
                record,
                n_rows,
                row0,
                record_rows,
                route_scale,
            )
        }?)
    }

    unsafe fn experts(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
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
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::experts`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::experts(
                self, stream, shape, pool, slot_table, far, record, act, hidden, out, host, n_rows,
                groups,
            )
        }?)
    }

    unsafe fn experts_clamped(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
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
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::experts_clamped`.
        Ok(unsafe {
            ares_cuda::ExpertKernels::experts_clamped(
                self, stream, shape, pool, slot_table, far, record, act, hidden, out, host, n_rows,
                groups, lim,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::ExpertRowKernels<Cuda> for ares_cuda::ExpertRowKernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::ExpertRowKernels::load(device)?)
    }

    fn tile_for(shape: &crate::ExpertShape, n_rows: u32) -> u32 {
        ares_cuda::ExpertRowKernels::tile_for(shape, n_rows)
    }

    unsafe fn plan_rows(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        record: DevicePtr,
        plan: DevicePtr,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::plan_rows`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::plan_rows(
                self, stream, shape, n_rows, tile, record, plan, token,
            )
        }?)
    }

    unsafe fn rows_gate_up(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::rows_gate_up`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_gate_up(
                self, stream, shape, n_rows, tile, addresses, plan, act, hidden,
            )
        }?)
    }

    unsafe fn rows_down(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::rows_down`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_down(
                self, stream, shape, n_rows, tile, addresses, plan, act, hidden, sum,
            )
        }?)
    }

    unsafe fn rows_sum_add(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        sum: DevicePtr,
        x: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::rows_sum_add`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_sum_add(self, stream, shape, n_rows, factors, sum, x)
        }?)
    }

    unsafe fn rows_sum_fold(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        factors: DevicePtr,
        out: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::rows_sum_fold`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_sum_fold(
                self, stream, shape, n_rows, factors, out, sum,
            )
        }?)
    }

    unsafe fn rows_experts(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertRowKernels::rows_experts`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_experts(
                self, stream, shape, n_rows, tile, addresses, plan, act, hidden, sum,
            )
        }?)
    }

    unsafe fn rows_gate_up_clamped(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        lim: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of
        // `ares_cuda::ExpertRowKernels::rows_gate_up_clamped`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_gate_up_clamped(
                self, stream, shape, n_rows, tile, addresses, plan, act, hidden, lim,
            )
        }?)
    }

    unsafe fn rows_experts_clamped(
        &self,
        stream: &Stream,
        shape: &crate::ExpertShape,
        n_rows: u32,
        tile: u32,
        addresses: DevicePtr,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
        lim: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of
        // `ares_cuda::ExpertRowKernels::rows_experts_clamped`.
        Ok(unsafe {
            ares_cuda::ExpertRowKernels::rows_experts_clamped(
                self, stream, shape, n_rows, tile, addresses, plan, act, hidden, sum, lim,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::MixerKernels<Cuda> for ares_cuda::Q4Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Q4Kernels::load(device)?)
    }

    fn reads_fused(&self, hc: u32, n: u32, rank: u32, matrices: &[GgmlType]) -> bool {
        ares_cuda::Q4Kernels::reads_fused(hc, n, rank, matrices)
    }

    fn read_partials(rows: u32, hc: u32, rank: u32) -> u64 {
        ares_cuda::Q4Kernels::read_partials(rows, hc, rank)
    }

    fn read_flags(rows: u32, n: u32) -> u32 {
        ares_cuda::Q4Kernels::read_flags(rows, n)
    }

    unsafe fn stream_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::stream_norm`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::stream_norm(self, stream, r, norm, xn, rows, hc, n, eps)
        }?)
    }

    unsafe fn stream_write(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::stream_write`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::stream_write(self, stream, r, block_out, inj, rows, hc, n)
        }?)
    }

    unsafe fn stream_write_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::stream_write_norm`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::stream_write_norm(
                self, stream, r, block_out, inj, norm, xn, rows, hc, n, eps,
            )
        }?)
    }

    unsafe fn squash(
        &self,
        stream: &Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::squash`.
        Ok(unsafe { ares_cuda::Q4Kernels::squash(self, stream, down, lo, n_values, hc) }?)
    }

    unsafe fn gate_scale(
        &self,
        stream: &Stream,
        y: DevicePtr,
        s: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::gate_scale`.
        Ok(unsafe { ares_cuda::Q4Kernels::gate_scale(self, stream, y, s, out, rows, n) }?)
    }

    unsafe fn mix_quant(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::mix_quant`.
        Ok(unsafe { ares_cuda::Q4Kernels::mix_quant(self, stream, xn, gate, act, rows, hc, n) }?)
    }

    unsafe fn read_down(
        &self,
        stream: &Stream,
        r_src: DevicePtr,
        r_dst: DevicePtr,
        write: Option<crate::ReadWrite>,
        norm: Option<(DevicePtr, DevicePtr, crate::MixerMatrix, Option<crate::MixerMatrix>)>,
        partials: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::read_down`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::read_down(
                self, stream, r_src, r_dst, write, norm, partials, rows, hc, n, rank, eps,
            )
        }?)
    }

    unsafe fn read_up(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        partials: DevicePtr,
        up: crate::MixerMatrix,
        act: DevicePtr,
        inj: Option<DevicePtr>,
        peers: Option<crate::Departures>,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::read_up`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::read_up(
                self, stream, xn, partials, up, act, inj, peers, rows, hc, n, rank,
            )
        }?)
    }

    fn measure_read(&self, shape: &crate::MixerReadShape) -> Result<crate::ReadChoice> {
        Ok(ares_cuda::Q4Kernels::measure_read(self, shape)?)
    }

    fn read_choices(&self) -> Vec<(crate::MixerReadShape, crate::ReadChoice)> {
        ares_cuda::Q4Kernels::read_choices(self)
    }

    unsafe fn read(
        &self,
        stream: &Stream,
        src_dst: (DevicePtr, DevicePtr),
        write: Option<crate::ReadWrite>,
        norm: (DevicePtr, DevicePtr, crate::MixerMatrix, Option<crate::MixerMatrix>),
        partials: DevicePtr,
        up: (crate::MixerMatrix, DevicePtr, Option<DevicePtr>),
        peers: Option<crate::Departures>,
        rows: u32,
        shape: (u32, u32, u32),
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::read`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::read(
                self, stream, src_dst, write, norm, partials, up, peers, rows, shape, eps,
            )
        }?)
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
impl crate::ExchangeKernels<Cuda> for ares_cuda::Q4Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::Q4Kernels::load(device)?)
    }

    unsafe fn swap(
        &self,
        stream: &Stream,
        push: Option<(Option<DevicePtr>, Option<DevicePtr>, Option<DevicePtr>, crate::Departure)>,
        wait: Option<(DevicePtr, u32, u32)>,
        gate: Option<(DevicePtr, DevicePtr, DevicePtr)>,
        zero: Option<DevicePtr>,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::swap`.
        Ok(unsafe { ares_cuda::Q4Kernels::swap(self, stream, push, wait, gate, zero, rows, n) }?)
    }

    unsafe fn route_split(
        &self,
        stream: &Stream,
        record: DevicePtr,
        owner: DevicePtr,
        own: DevicePtr,
        peers: crate::Departures,
        zero: Option<(DevicePtr, u32)>,
        cap: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::route_split`.
        Ok(unsafe {
            ares_cuda::Q4Kernels::route_split(self, stream, record, owner, own, peers, zero, cap)
        }?)
    }

    unsafe fn route_recv(
        &self,
        stream: &Stream,
        arrival: crate::Arrival,
        slot_table: DevicePtr,
        cap: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::route_recv`.
        Ok(unsafe { ares_cuda::Q4Kernels::route_recv(self, stream, arrival, slot_table, cap) }?)
    }

    unsafe fn relay(
        &self,
        stream: &Stream,
        from: crate::Arrival,
        to: crate::Departure,
        n_flags: u32,
        bytes: u64,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::relay`.
        Ok(unsafe { ares_cuda::Q4Kernels::relay(self, stream, from, to, n_flags, bytes) }?)
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::DeepSeek41Kernels<Cuda> for ares_cuda::DeepSeek41Kernels {
    fn load(device: &ares_cuda::Device) -> Result<Self> {
        Ok(ares_cuda::DeepSeek41Kernels::load(device)?)
    }

    unsafe fn embed_streams(
        &self,
        stream: &Stream,
        row: DevicePtr,
        h: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::embed_streams`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::embed_streams(self, stream, row, h, rows, dim, hc)
        }?)
    }

    unsafe fn init_pre(&self, stream: &Stream, pre: DevicePtr, rows: u32, hc: u32) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::init_pre`.

        Ok(unsafe { ares_cuda::DeepSeek41Kernels::init_pre(self, stream, pre, rows, hc) }?)
    }

    unsafe fn hc_mix(
        &self,
        stream: &Stream,
        h: DevicePtr,
        fn_ptr: DevicePtr,
        hcdim: u32,
        n_mix: u32,
        rows: u32,
        eps: f32,
        mixes: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::hc_mix`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::hc_mix(
                self, stream, h, fn_ptr, hcdim, n_mix, rows, eps, mixes,
            )
        }?)
    }

    unsafe fn hc_split(
        &self,
        stream: &Stream,
        mixes: DevicePtr,
        scale: DevicePtr,
        base: DevicePtr,
        hc: u32,
        iters: u32,
        eps: f32,
        rows: u32,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::hc_split`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::hc_split(
                self, stream, mixes, scale, base, hc, iters, eps, rows, pre, post, comb,
            )
        }?)
    }

    unsafe fn hc_pre_norm(
        &self,
        stream: &Stream,
        h: DevicePtr,
        mix: DevicePtr,
        weight: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        eps: f32,
        x: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::hc_pre_norm`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::hc_pre_norm(
                self, stream, h, mix, weight, dim, hc, rows, eps, x,
            )
        }?)
    }

    unsafe fn hc_post(
        &self,
        stream: &Stream,
        y: DevicePtr,
        res: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::hc_post`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::hc_post(
                self, stream, y, res, post, comb, dim, hc, rows, out,
            )
        }?)
    }

    unsafe fn swiglu_clamp_quant(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::swiglu_clamp_quant`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::swiglu_clamp_quant(
                self, stream, gate, up, lim, act, n_values,
            )
        }?)
    }

    unsafe fn swiglu_clamp_f16(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::swiglu_clamp_f16`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::swiglu_clamp_f16(
                self, stream, gate, up, lim, act, n_rows, n_in,
            )
        }?)
    }

    unsafe fn engram_dequant(
        &self,
        stream: &Stream,
        staged: DevicePtr,
        out: DevicePtr,
        rows: u32,
        row_bytes: u32,
        row_dim: u32,
        ty: GgmlType,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::engram_dequant`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::engram_dequant(
                self, stream, staged, out, rows, row_bytes, row_dim, ty,
            )
        }?)
    }

    unsafe fn engram_gate(
        &self,
        stream: &Stream,
        h: DevicePtr,
        kv: DevicePtr,
        w: DevicePtr,
        hc: u32,
        dim: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::engram_gate`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::engram_gate(self, stream, h, kv, w, hc, dim, rows, eps)
        }?)
    }

    unsafe fn rope_table(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::rope_table`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::rope_table(
                self,
                stream,
                positions,
                table,
                rot,
                rows,
                freq_base,
                factor,
                original_context,
                beta_fast,
                beta_slow,
            )
        }?)
    }

    unsafe fn finish_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n_vec: u32,
        len: u32,
        stride: u64,
        weight: Option<DevicePtr>,
        eps: f32,
        rope_dim: u32,
        vectors_per_position: u32,
        rope: Option<DevicePtr>,
        inverse: bool,
        quant: u32,
        dst_f16: bool,
        dst: Option<DevicePtr>,
        dst_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::finish_f32`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::finish_f32(
                self,
                stream,
                x,
                n_vec,
                len,
                stride,
                weight,
                eps,
                rope_dim,
                vectors_per_position,
                rope,
                inverse,
                quant,
                dst_f16,
                dst,
                dst_stride,
            )
        }?)
    }

    unsafe fn store_entry_rows(
        &self,
        stream: &Stream,
        src: DevicePtr,
        n_vec: u32,
        len: u32,
        src_stride: u64,
        cells: Option<DevicePtr>,
        cell0: u32,
        cell_step: u32,
        cells_per_page: u32,
        attn_table: DevicePtr,
        table_base: u32,
        exact_pool: Option<DevicePtr>,
        conv_pool: DevicePtr,
        geo: &CacheGeometry,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::store_entry_rows`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::store_entry_rows(
                self,
                stream,
                src,
                n_vec,
                len,
                src_stride,
                cells,
                cell0,
                cell_step,
                cells_per_page,
                attn_table,
                table_base,
                exact_pool,
                conv_pool,
                geo,
            )
        }?)
    }

    unsafe fn store_index_keys(
        &self,
        stream: &Stream,
        src: DevicePtr,
        n_vec: u32,
        key_dim: u32,
        src_stride: u64,
        cells_per_page: u32,
        cells: Option<DevicePtr>,
        key_table: DevicePtr,
        table_base: u32,
        key_pool: DevicePtr,
        slot_bytes: u64,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::store_index_keys`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::store_index_keys(
                self,
                stream,
                src,
                n_vec,
                key_dim,
                src_stride,
                cells_per_page,
                cells,
                key_table,
                table_base,
                key_pool,
                slot_bytes,
            )
        }?)
    }

    unsafe fn compress_pool(
        &self,
        stream: &Stream,
        kv_proj: DevicePtr,
        gate_proj: DevicePtr,
        weight: DevicePtr,
        kv_state: DevicePtr,
        score_state: DevicePtr,
        ratio: u32,
        p0: i64,
        rows: u32,
        dim: u32,
        eps: f32,
        latent: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::compress_pool`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::compress_pool(
                self,
                stream,
                kv_proj,
                gate_proj,
                weight,
                kv_state,
                score_state,
                ratio,
                p0,
                rows,
                dim,
                eps,
                latent,
            )
        }?)
    }

    unsafe fn indexer_rope_table(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::indexer_rope_table`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::indexer_rope_table(
                self,
                stream,
                positions,
                table,
                rot,
                rows,
                freq_base,
                factor,
                original_context,
                beta_fast,
                beta_slow,
            )
        }?)
    }

    unsafe fn indexer_query_finish(
        &self,
        stream: &Stream,
        q: DevicePtr,
        rope: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n_head: u32,
        key_dim: u32,
        rope_dim: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::indexer_query_finish`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::indexer_query_finish(
                self, stream, q, rope, out, rows, n_head, key_dim, rope_dim,
            )
        }?)
    }

    unsafe fn indexer_key_finish(
        &self,
        stream: &Stream,
        k: DevicePtr,
        k_norm: DevicePtr,
        rope: DevicePtr,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        table_base: u32,
        cell0: u32,
        cells_per_page: u32,
        rows: u32,
        key_dim: u32,
        rope_dim: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::indexer_key_finish`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::indexer_key_finish(
                self,
                stream,
                k,
                k_norm,
                rope,
                key_table,
                key_pool,
                table_base,
                cell0,
                cells_per_page,
                rows,
                key_dim,
                rope_dim,
                eps,
            )
        }?)
    }

    unsafe fn indexer_score(
        &self,
        stream: &Stream,
        q: DevicePtr,
        w: DevicePtr,
        wscale: f32,
        key_pool: DevicePtr,
        key_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        key_dim: u32,
        n_head: u32,
        n_cells: DevicePtr,
        cand_mask: Option<DevicePtr>,
        cand_block: u32,
        mask_stride_words: u32,
        rows: u32,
        max_cells: u32,
        scores: DevicePtr,
        score_stride: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::indexer_score`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::indexer_score(
                self,
                stream,
                q,
                w,
                wscale,
                key_pool,
                key_table,
                table_base,
                cells_per_page,
                key_dim,
                n_head,
                n_cells,
                cand_mask,
                cand_block,
                mask_stride_words,
                rows,
                max_cells,
                scores,
                score_stride,
            )
        }?)
    }

    unsafe fn candidate_max(
        &self,
        stream: &Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        block_scores: DevicePtr,
        rows: u32,
        score_stride: u32,
        block_stride: u32,
        block: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::candidate_max`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::candidate_max(
                self,
                stream,
                scores,
                n_cells,
                block_scores,
                rows,
                score_stride,
                block_stride,
                block,
            )
        }?)
    }

    unsafe fn candidate_blocks(
        &self,
        stream: &Stream,
        block_scores: DevicePtr,
        n_blocks: DevicePtr,
        mask_words: DevicePtr,
        rows: u32,
        block_stride: u32,
        topk_blocks: u32,
        mask_stride_words: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::candidate_blocks`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::candidate_blocks(
                self,
                stream,
                block_scores,
                n_blocks,
                mask_words,
                rows,
                block_stride,
                topk_blocks,
                mask_stride_words,
            )
        }?)
    }

    unsafe fn select_cells(
        &self,
        stream: &Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        cells: DevicePtr,
        counts: DevicePtr,
        rows: u32,
        score_stride: u32,
        top_k: u32,
        cell_stride: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::select_cells`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::select_cells(
                self,
                stream,
                scores,
                n_cells,
                cells,
                counts,
                rows,
                score_stride,
                top_k,
                cell_stride,
            )
        }?)
    }

    unsafe fn sparse_attn(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        items: DevicePtr,
        ranges: DevicePtr,
        rows: DevicePtr,
        row_ids: DevicePtr,
        n_items: u32,
        tables: DevicePtr,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        far_blocks: DevicePtr,
        q: DevicePtr,
        st_acc: DevicePtr,
        st_lse: DevicePtr,
        scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::sparse_attn`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::sparse_attn(
                self,
                stream,
                geo,
                items,
                ranges,
                rows,
                row_ids,
                n_items,
                tables,
                exact_pool,
                converted_pool,
                far_pool,
                far_map,
                far_blocks,
                q,
                st_acc,
                st_lse,
                scale,
            )
        }?)
    }

    unsafe fn attn_merge(
        &self,
        stream: &Stream,
        rows: DevicePtr,
        st_acc: DevicePtr,
        st_lse: DevicePtr,
        sinks: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::attn_merge`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::attn_merge(
                self, stream, rows, st_acc, st_lse, sinks, n_rows, n_head, dim, out,
            )
        }?)
    }

    unsafe fn attn_finish(
        &self,
        stream: &Stream,
        out: DevicePtr,
        positions: DevicePtr,
        freqs: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::DeepSeek41Kernels::attn_finish`.

        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::attn_finish(
                self, stream, out, positions, freqs, n_rows, n_head, dim,
            )
        }?)
    }

    /// Forwards to `ares_cuda::DeepSeek41Kernels::matvec_precise`, with the
    /// `1..=MAX_PRECISE_BATCH` rows and prepared-activation layout of its contract.
    unsafe fn matvec_precise(
        &self,
        stream: &Stream,
        ty: ares_core::GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::matvec_precise(
                self, stream, ty, w, q, y, n_in, n_out, n_batch,
            )
        }?)
    }

    /// Forwards to `ares_cuda::DeepSeek41Kernels::matvec_precise_q6_fast`, with
    /// the Q6_K single-row contract of its method.
    unsafe fn matvec_precise_q6_fast(
        &self,
        stream: &Stream,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::matvec_precise_q6_fast(self, stream, w, q, y, n_in, n_out)
        }?)
    }

    unsafe fn rope_table_f64(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freqs: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::rope_table_f64(
                self, stream, positions, table, rot, rows, freqs,
            )
        }?)
    }

    unsafe fn finish_exact(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n_vec: u32,
        len: u32,
        stride: u64,
        weight: Option<DevicePtr>,
        eps: f32,
        rope_dim: u32,
        vectors_per_position: u32,
        rope: Option<DevicePtr>,
        inverse: bool,
        quant: u32,
        dst: Option<DevicePtr>,
        dst_stride: u64,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::finish_exact(
                self,
                stream,
                x,
                n_vec,
                len,
                stride,
                weight,
                eps,
                rope_dim,
                vectors_per_position,
                rope,
                inverse,
                quant,
                dst,
                dst_stride,
            )
        }?)
    }

    unsafe fn attn_exact(
        &self,
        stream: &Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        win_pool: DevicePtr,
        pos: u32,
        win_cap: u32,
        win_rows: u32,
        comp_pool: DevicePtr,
        page_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        entry_bytes: u32,
        row_bytes: u32,
        cells: DevicePtr,
        n_cells: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::attn_exact(
                self,
                stream,
                q,
                sinks,
                win_pool,
                pos,
                win_cap,
                win_rows,
                comp_pool,
                page_table,
                table_base,
                cells_per_page,
                entry_bytes,
                row_bytes,
                cells,
                n_cells,
                out,
            )
        }?)
    }

    unsafe fn attn_f32(
        &self,
        stream: &Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        win_pool: DevicePtr,
        pos: u32,
        win_cap: u32,
        win_rows: u32,
        comp_pool: DevicePtr,
        page_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        entry_bytes: u32,
        row_bytes: u32,
        cells: DevicePtr,
        n_cells: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::attn_f32(
                self,
                stream,
                q,
                sinks,
                win_pool,
                pos,
                win_cap,
                win_rows,
                comp_pool,
                page_table,
                table_base,
                cells_per_page,
                entry_bytes,
                row_bytes,
                cells,
                n_cells,
                out,
            )
        }?)
    }

    unsafe fn router_pick(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        bias: DevicePtr,
        ids: DevicePtr,
        weights: DevicePtr,
        n_experts: u32,
        top_k: u32,
        route_scale: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::router_pick(
                self,
                stream,
                logits,
                bias,
                ids,
                weights,
                n_experts,
                top_k,
                route_scale,
            )
        }?)
    }

    unsafe fn output_a_grouped(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        groups: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::output_a_grouped(
                self, stream, ty, w, act, y, n_in, n_out, groups,
            )
        }?)
    }

    unsafe fn weighted_add_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        x: DevicePtr,
        n: u32,
        weight: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::weighted_add_f32(self, stream, out, x, n, weight)
        }?)
    }

    unsafe fn copy_strided(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
        src_stride: u32,
        src_at: u32,
        width: u32,
        dst_stride: u32,
        dst_at: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::copy_strided(
                self, stream, src, dst, rows, src_stride, src_at, width, dst_stride, dst_at,
            )
        }?)
    }

    unsafe fn hc_mean(
        &self,
        stream: &Stream,
        h: DevicePtr,
        out: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe { ares_cuda::DeepSeek41Kernels::hc_mean(self, stream, h, out, rows, dim, hc) }?)
    }

    unsafe fn dspark_attn(
        &self,
        stream: &Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        ring: DevicePtr,
        window: u32,
        ring_len: u32,
        ring_head: u32,
        block_kv: DevicePtr,
        n_block: u32,
        n_head: u32,
        scale: f32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::dspark_attn(
                self, stream, q, sinks, ring, window, ring_len, ring_head, block_kv, n_block,
                n_head, scale, out,
            )
        }?)
    }

    unsafe fn dspark_conf_h(
        &self,
        stream: &Stream,
        h: DevicePtr,
        pre: DevicePtr,
        conf_proj: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::dspark_conf_h(
                self, stream, h, pre, conf_proj, dim, hc, rows, out,
            )
        }?)
    }

    unsafe fn markov_argmax_bf16(
        &self,
        stream: &Stream,
        w2: DevicePtr,
        e: DevicePtr,
        logits: DevicePtr,
        n_vocab: u32,
        rank: u32,
        scratch: DevicePtr,
        out_token: DevicePtr,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of the CUDA method.
        Ok(unsafe {
            ares_cuda::DeepSeek41Kernels::markov_argmax_bf16(
                self, stream, w2, e, logits, n_vocab, rank, scratch, out_token,
            )
        }?)
    }
}
