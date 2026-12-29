//! The layer kernels of `ares_cuda::LayerKernels`: what a model computes between its products.

use crate::{
    Activation, AttentionShape, CommitSet, DevicePtr, EmbedRows, GatedNorm, Gpu, LayerForms,
    MergeNorm, NormKind, PushSlot, RecurrentShape, Result, RopeParams, StateFormat, StepDims,
    StreamRead, Wire,
};

/// The layer kernels of a device (`ares_cuda::LayerKernels`, `ares_vulkan::LayerKernels`), with
/// `ares_cuda::LayerKernels`'s methods and documentation.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait LayerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    /// The most heads [`LayerKernels::gated_norm_f16`] takes; above it a model runs the int8
    /// kernel and converts.
    const GATED_NORM_F16_MAX_HEADS: u32;
    /// The widest rows [`LayerKernels::hidden_f16`] takes.
    const HIDDEN_F16_MAX_WIDTH: u32;
    /// The layer kernels on the device of `kernels` (whose codebooks the gather reads).
    fn load(kernels: &B::Kernels) -> Result<Self>;
    fn device(&self) -> &B::Device;
    /// Makes ready what the steps of a model whose layers have `forms` launch, so that its first step
    /// does not: the pipelines on Vulkan, on all cores; nothing where the kernels come compiled.
    fn prepare(&self, forms: &LayerForms) -> Result<()>;

    unsafe fn embed_gather(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        source: &EmbedRows,
        out: DevicePtr,
    ) -> Result<()>;
    unsafe fn head_norm(
        &self,
        stream: &B::Stream,
        kind: NormKind,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Result<()>;
    unsafe fn gather_rows(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        y: DevicePtr,
        d: u32,
        eps: f32,
    ) -> Result<()>;
    unsafe fn rope_table(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        table: DevicePtr,
        rope: RopeParams,
    ) -> Result<()>;
    unsafe fn attn_prep(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: AttentionShape,
        rope_dim: u32,
        eps: f32,
        qg: DevicePtr,
        k: DevicePtr,
        q_norm: Option<DevicePtr>,
        k_norm: Option<DevicePtr>,
        table: DevicePtr,
        q_out: DevicePtr,
        gate_out: Option<DevicePtr>,
        k_out: DevicePtr,
    ) -> Result<()>;
    unsafe fn conv_window(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        l2_eps: Option<f32>,
        qkv: (DevicePtr, Option<u32>),
        taps: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        q_out: DevicePtr,
        kv_out: DevicePtr,
    ) -> Result<()>;
    /// What `q` and the keys of `kv` hold afterwards is the backend's: CUDA's chunks of a
    /// prompt keep their products there (`ares_cuda::LayerKernels::delta_window`).
    unsafe fn delta_window(
        &self,
        stream: &B::Stream,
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
    ) -> Result<()>;
    unsafe fn delta_commit(
        &self,
        stream: &B::Stream,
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
    ) -> Result<()>;
    unsafe fn conv_commit(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        which: CommitSet,
        qkv: (DevicePtr, Option<u32>),
        conv_state: DevicePtr,
        conv_slot_stride: u64,
    ) -> Result<()>;
    unsafe fn commit(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: RecurrentShape,
        format: StateFormat,
        qkv: (DevicePtr, Option<u32>),
        kv: DevicePtr,
        alpha: DevicePtr,
        beta_in: DevicePtr,
        dt_bias: DevicePtr,
        ssm_a: DevicePtr,
        conv_state: DevicePtr,
        conv_slot_stride: u64,
        state: DevicePtr,
        state_slot_stride: u64,
    ) -> Result<()>;
    unsafe fn stream_step(
        &self,
        stream: &B::Stream,
        streams: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        reads: &[StreamRead],
        rows: u32,
        sizes: (u32, u32),
        eps: f32,
    ) -> Result<()>;
    unsafe fn gated_norm_quant(
        &self,
        stream: &B::Stream,
        norm: GatedNorm,
        o: DevicePtr,
        z: DevicePtr,
        weight: (DevicePtr, u32),
        act: DevicePtr,
        items: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()>;
    unsafe fn hidden_quant(
        &self,
        stream: &B::Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()>;
    unsafe fn gated_norm_f16(
        &self,
        stream: &B::Stream,
        norm: GatedNorm,
        o: DevicePtr,
        z: DevicePtr,
        weight: (DevicePtr, u32),
        act: DevicePtr,
        n_rows: u32,
        n_heads: u32,
        width: u32,
        eps: f32,
        f32_out: Option<DevicePtr>,
    ) -> Result<()>;
    unsafe fn hidden_f16(
        &self,
        stream: &B::Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()>;
    unsafe fn place_rows(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()>;
    unsafe fn partial_to_wire(
        &self,
        stream: &B::Stream,
        form: Wire,
        p: DevicePtr,
        wire: DevicePtr,
        n_rows: u32,
        d: u32,
    ) -> Result<()>;
    unsafe fn merge_wire(
        &self,
        stream: &B::Stream,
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
    ) -> Result<()>;
    /// The merge of a few rows through the mesh's push slots (CUDA's peer route); a backend
    /// without it refuses, and the tensor split then merges through `merge_wire`.
    unsafe fn merge_push(
        &self,
        stream: &B::Stream,
        form: Wire,
        p: DevicePtr,
        x: DevicePtr,
        slot: PushSlot,
        n_rows: u32,
        d: u32,
        norm: MergeNorm,
        eps: f32,
    ) -> Result<()>;
}
