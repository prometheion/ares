//! The image tower's kernels (the `qwen3vl_merger`, `muse-glimmer-1.5` and `pixtral` projectors):
//! what their passes need besides the matrix products, with `ares_cuda::TowerKernels`'s methods
//! (read `ares_cuda::tower` for what they compute). Both backends have them: `ares-vulkan`'s
//! `TowerKernels` has the same entry points with the same arguments and the same semantics (its
//! module says where the numbers differ), so the tower of `ares-model` is written once.

use crate::{DevicePtr, Gpu, HeadShape, PositionGrid, Result};

/// The tower's kernels on a device, with `ares_cuda::TowerKernels`'s methods of these names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait TowerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    /// Loads the kernels on a device for a tower whose heads have `head_dim` values, given the
    /// weight kernels of the same device (on Vulkan the kernel of the attention is chosen by
    /// them and by a check at load on the head size). A device that cannot run the tower is
    /// refused here, with the reason.
    fn load(device: &B::Device, kernels: &B::Kernels, head_dim: u32) -> Result<Self>;

    /// Whether [`TowerKernels::attention`] has a kernel for heads of `head_dim` values.
    fn has_attention(head_dim: u32) -> bool;

    /// Makes what the kernels need before their first launch (on Vulkan the pipelines), so
    /// that no pass pays for it.
    fn prepare(&self) -> Result<()>;

    /// What the attention runs on on this device, for the load log: on Vulkan which kernel the
    /// check at load picked and what it measured (cooperative matrices or tiles in shared
    /// memory, and why), on CUDA the one kernel it has.
    fn attention_note(&self) -> String;

    unsafe fn norm_f16(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        group: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()>;

    unsafe fn gelu_f16(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn residual(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        y: DevicePtr,
        bias: DevicePtr,
        n: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn place(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        bias: DevicePtr,
        n_rows: u32,
        width: u32,
        dst_width: u32,
        at: u32,
    ) -> Result<()>;

    unsafe fn positions(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        bias: DevicePtr,
        table: DevicePtr,
        grid: PositionGrid,
    ) -> Result<()>;

    unsafe fn rotate_heads(
        &self,
        stream: &B::Stream,
        qkv: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        nx: u32,
        step: f32,
    ) -> Result<()>;

    unsafe fn attention(
        &self,
        stream: &B::Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        scale: f32,
    ) -> Result<()>;

    unsafe fn attention_window(
        &self,
        stream: &B::Stream,
        heads: DevicePtr,
        out: DevicePtr,
        shape: HeadShape,
        first: u32,
        count: u32,
        scale: f32,
    ) -> Result<()>;

    unsafe fn gelu_erf_f16(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()>;

    unsafe fn positions_at(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        table: DevicePtr,
        pos: DevicePtr,
        n: u32,
        side: u32,
        pw: u32,
        ph: u32,
    ) -> Result<()>;

    unsafe fn rotate_planes(
        &self,
        stream: &B::Stream,
        planes: DevicePtr,
        bias: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
    ) -> Result<()>;

    unsafe fn gather(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        index: DevicePtr,
        n_rows: u32,
        width: u32,
    ) -> Result<()>;

    /// RMS normalisation of `n_rows` rows of `n` f32 values with `weight` (no bias), written as
    /// `n_rows` rows of `n_pad` f16 activations (the form of
    /// [`Kernels::prepare_prefill_activations`](crate::Kernels::prepare_prefill_activations) with
    /// `PrefillPath::F16`): `scale = 1 / sqrt(mean(x^2) + eps)`, the sum of squares over a row
    /// accumulated in f32 in increasing index order, `mean = sum / n`, and
    /// `out[r][i] = (x[r][i] * scale) * weight[i]` in f32; values from `n` to `n_pad` are zero.
    /// Each output row is then divided by the power of two `2^e` of its largest magnitude
    /// (`frexpf`, `e` clamped to [-100, 100]), its values rounded to nearest f16
    /// (`__float2half_rn`), and `2^e` written as an f32 behind the rows at the factor offset of
    /// [`Kernels::f16_activation_sections`](crate::Kernels::f16_activation_sections) (row `r`
    /// at `factor_base + 4 * r`). `n` is a multiple of 4, `n_pad >= n` a multiple of 4.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address `n_rows * n`
    /// f32 values, `weight` `n` f32 values, `out` the activation bytes of `n_rows` rows of
    /// `n_pad` values ([`Kernels::prefill_activation_bytes`](crate::Kernels::prefill_activation_bytes)
    /// of `PrefillPath::F16`), 16-byte aligned, not overlapping `x` or `weight`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rms_norm_f16(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
        eps: f32,
    ) -> Result<()>;

    /// `hidden = silu(gate) * up` for `n_rows` rows of `n` f32 values, written as `n_rows` rows
    /// of `n_pad` f16 activations: `g = gate[r][i]`, `s = g / (1 + expf(-g))` in f32,
    /// `hidden = s * up[r][i]` in f32; values from `n` to `n_pad` are zero. Each row is then
    /// divided by the power of two of its largest magnitude, rounded to nearest f16, its factor
    /// written as f32 behind the rows, as [`TowerKernels::rms_norm_f16`] writes them. `n_pad >= n`
    /// is a multiple of 4.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `gate` and `up` must address
    /// `n_rows * n` f32 values, `out` the activation bytes of `n_rows` rows of `n_pad` values
    /// ([`Kernels::prefill_activation_bytes`](crate::Kernels::prefill_activation_bytes) of
    /// `PrefillPath::F16`), 16-byte aligned, not overlapping `gate` or `up`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gate_f16(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
        n_pad: u32,
        n_rows: u32,
    ) -> Result<()>;

    /// The pixtral 2D rotation of query and key and the f16 rows per head of query, key and
    /// value. `planes` holds three products of `n_rows` rows of `width = n_head * head_dim` f32
    /// values, `[part][row][width]` for `part = 0` query, 1 key, 2 value, with no bias. `pos`
    /// holds `2 * n_patches` u32 values: `pos[2 p]` is patch `p`'s column and `pos[2 p + 1]`
    /// its row, both from zero. Written into `heads` in the form of [`HeadShape::bytes`] at
    /// patches `p0 .. p0 + n_rows` of `n_patches`: f16 values `[part][head][patch][pitch]`,
    /// `pitch = head_dim.next_multiple_of(16)`, values from `head_dim` to `pitch` zero.
    ///
    /// A head of `d` values has `d / 2` pairs of neighbours `(2 j, 2 j + 1)`. The first `d / 4`
    /// pairs turn by the patch's row: `theta` starts at `row as f32` and is multiplied by `step`
    /// in f32 `j` times. The last `d / 4` pairs turn by the patch's column: `theta` starts at
    /// `column as f32`, is multiplied by `step` in f32 `t` times, and the angle is `odd * theta`
    /// in f32. `step = rope_base^(-2 / (d / 2))` and `odd = rope_base^(-2 / d)` as f32 values
    /// from the host. Cosine and sine are f32 of the angle; a pair `(a, b)` becomes
    /// `(a * cos - b * sin, a * sin + b * cos)` in f32 (a fused multiply-add allowed), rounded
    /// to nearest f16. Part 2 is copied to f16 without rotation. `head_dim` is a multiple of 4
    /// and `head_dim / 2 <= 128`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `planes` must address
    /// `3 * n_rows * shape.width()` f32 values, `pos` `2 * shape.n_patches` u32 values, `heads`
    /// [`HeadShape::bytes`]; `heads` must not overlap `planes` or `pos`, and `p0 + n_rows <=
    /// shape.n_patches`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rotate_2d(
        &self,
        stream: &B::Stream,
        planes: DevicePtr,
        heads: DevicePtr,
        pos: DevicePtr,
        shape: HeadShape,
        p0: u32,
        n_rows: u32,
        step: f32,
        odd: f32,
    ) -> Result<()>;

    /// The kernels of the tower this backend does not have written yet, by name: a load of a
    /// projector that needs one is refused with these names.
    fn missing(&self) -> Vec<&'static str>;

    /// The name of this backend's attention kernel for heads of `head_dim` values, for a refusal
    /// that names it.
    fn attention_kernel_name(head_dim: u32) -> String;
}
