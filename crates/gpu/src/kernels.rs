//! The weight kernels and the few others of `ares_cuda::Kernels`, which a model's step calls
//! between its layer kernels.

use ares_core::GgmlType;

use crate::WeightLayout;
use crate::{
    Activation, ActivationForm, DevicePtr, Error, GangAsk, GangChoice, Gpu, Lent, MatvecTwo,
    Precision, PrefillChoice, PrefillFamily, PrefillPath, Result, WeightPtr,
};

/// The weight kernels of a device (`ares_cuda::Kernels`, `ares_vulkan::Kernels`). The
/// methods are `ares_cuda::Kernels`'s, with its documentation; where a backend has no
/// counterpart of a choice CUDA measures, its method says what the backend does instead.
#[allow(clippy::too_many_arguments)]
pub trait Kernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    fn device(&self) -> &B::Device;

    /// `y[i] += x[i]` for `n` f32 values.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::add_f32`.
    unsafe fn add_f32(&self, stream: &B::Stream, y: DevicePtr, x: DevicePtr, n: u32) -> Result<()>;

    /// `tmp = A x` for a low-rank adapter: `rows` rows of `n_in` f32 values, `a` `rank` rows
    /// of `n_in` f32 values, `tmp` `rows * rank` f32 values.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::lora_rank`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_rank(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        a: DevicePtr,
        tmp: DevicePtr,
        rows: u32,
        n_in: u32,
        rank: u32,
    ) -> Result<()>;

    /// `y[row][j] += scales[row * scale_stride] * sum_r B[r][j] * tmp[row][r]`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::lora_add`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_add(
        &self,
        stream: &B::Stream,
        tmp: DevicePtr,
        b: DevicePtr,
        y: DevicePtr,
        scales: DevicePtr,
        rows: u32,
        rank: u32,
        n_out: u32,
        scale_stride: u32,
    ) -> Result<()>;

    /// [`Kernels::lora_add`] for wanted rows: the scale of row `row` is that of record row
    /// `row_offset + picked[row]` from the record's list of picked rows, and `record` is the
    /// step record on the device.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::lora_add_picked`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_add_picked(
        &self,
        stream: &B::Stream,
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
    ) -> Result<()>;

    /// The embedding table's low-rank delta: `x[row][j] += scales[row * scale_stride] *
    /// sum_r B[r][j] * A[token][r]`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::lora_embed_add`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn lora_embed_add(
        &self,
        stream: &B::Stream,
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
    ) -> Result<()>;

    /// `out[i]` is what `activation` makes of `gate[i]` and `up[i]`, for `n` f32 values; `out`
    /// may be `gate` or `up`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::hidden_f32`.
    unsafe fn hidden_f32(
        &self,
        stream: &B::Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()>;

    /// `out[i] = a[i] + b[i]` for `n` f32 values.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::add_to_f32`.
    unsafe fn add_to_f32(
        &self,
        stream: &B::Stream,
        out: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()>;

    /// Copies `len` bytes from `src` to `dst` with the device's cores, so that a copy from
    /// mapped host memory does not queue at the link's copy engine behind other streams'
    /// copies. A backend without such a kernel copies as [`crate::Stream::copy_any`] does.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::copy_bytes`.
    unsafe fn copy_bytes(
        &self,
        stream: &B::Stream,
        dst: DevicePtr,
        src: DevicePtr,
        len: usize,
    ) -> Result<()>;
    /// RMS normalisation of `rows` rows of `n` values with `weight` (null: none).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::rms_norm_f32`.
    unsafe fn rms_norm_f32(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()>;

    /// Layer norm of `rows` rows of `n` values with `weight` and `bias`; `y` may be `x`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::layer_norm_f32`.
    unsafe fn layer_norm_f32(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()>;

    /// Scales `n` logits by `scale` and applies the tanh soft cap `cap * tanh(v / cap)` when
    /// `cap > 0`, in place.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::scale_softcap_f32`.
    unsafe fn scale_softcap_f32(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n: u32,
        scale: f32,
        cap: f32,
    ) -> Result<()>;

    /// The bytes of the int8 form of `n_batch` rows of `n_in` activations
    /// (`ares_quant::act::Layout`, the f32 copy included, on both backends).
    fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64;

    /// Whether the decode kernels take weights of `ty`.
    fn has_fast_matvec(ty: GgmlType) -> bool;

    /// Quantizes `n_batch` rows of `n_in` activations for the decode kernels.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::quantize_activations`.
    unsafe fn quantize_activations(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()>;

    /// The decode kernel: `y[b] = W x[b]` for up to `MAX_BATCH` rows of quantized
    /// activations.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matvec`.
    unsafe fn matvec(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()>;

    /// Up to how many rows [`Kernels::matvec_rows`] is faster on the device than the tile kernels
    /// for the matrix at `w` (`ares_cuda::Kernels::measure_rows`); 0 on a backend without it.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::measure_rows`.
    unsafe fn measure_rows(
        &self,
        ty: GgmlType,
        w: WeightPtr,
        n_in: u32,
        n_out: u32,
        precision: Precision,
    ) -> Result<u32> {
        let _ = (ty, w, n_in, n_out, precision);
        Ok(0)
    }

    /// [`Kernels::matvec`] for a few more rows than a decode step has
    /// (`ares_cuda::Kernels::matvec_rows`). A backend without it keeps this, which refuses.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matvec_rows`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn matvec_rows(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        let _ = (stream, ty, w, q, y, n_in, n_out);
        Err(ares_vulkan::Error::Invalid {
            what: "weight kernel batch",
            detail: format!("{n_batch} rows in one launch on this backend"),
        }
        .into())
    }

    /// `y[b] = W x[b]` as [`Kernels::matvec`] with the activations as they are: the f32
    /// section of the prepared rows at `q` ([`Kernels::quantize_activations`]' layout), each
    /// weight decoded as ggml does and summed in f32. For the matrices the engine multiplies
    /// exactly whatever type the file stores: the stream mixers' separate read and the n-gram
    /// block (both backends have it).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matvec_exact`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn matvec_exact(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()>;

    /// Whether the backend has [`Kernels::matvec_two`]. Where it has not, a caller makes the
    /// separate launches.
    fn has_matvec_two(&self) -> bool;

    /// Two decode products of the same quantized activations in one launch, with an F32
    /// matrix beside them and the first matrix's outputs scaled by `sigmoid(scale[b])` if
    /// asked; the bits of the separate launches (#265). CUDA has it; Vulkan refuses it
    /// ([`Kernels::has_matvec_two`] is false there).
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matvec_two`.
    unsafe fn matvec_two(
        &self,
        stream: &B::Stream,
        two: &MatvecTwo,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()>;

    /// Whether the tensor cores run f16 products with f32 accumulation at full rate.
    fn tensor_cores_full_rate(&self) -> bool;

    /// Which kernels serve the f16 tile path of this device and the probe that chose them, for
    /// the load log: on Vulkan, cooperative matrices or tiles in shared memory
    /// (`ares_vulkan::Kernels::prefill_family`); `None` where the backend has one family
    /// (CUDA's tensor cores).
    fn prefill_family(&self) -> Option<PrefillFamily> {
        None
    }

    /// Up to how many rows the decode kernel of `ty` is the kernel of a step (None: the type
    /// has none).
    fn decode_kernel_rows(ty: GgmlType) -> Option<u32>;

    /// Whether [`Kernels::matmul`] has a kernel of `path` for weights of `ty`.
    fn has_prefill_path(&self, ty: GgmlType, path: PrefillPath) -> bool;

    /// The path of the tile kernels for `ty` at `precision`.
    fn prefill_path_for(&self, ty: GgmlType, precision: Precision) -> Result<PrefillPath>;

    /// The bytes of `n_rows` rows of `n_in` activations prepared for `path`.
    fn prefill_activation_bytes(path: PrefillPath, n_in: u32, n_rows: u32) -> u64;

    /// Where the parts of the f16 activations of `n_rows` rows of `n_in` values lie
    /// ([`Kernels::prefill_activation_bytes`] of [`PrefillPath::F16`]): the bytes from one row
    /// to the next, and where the factor of each row (an f32) starts behind the rows. For a
    /// caller that puts the rows of several calls together.
    fn f16_activation_sections(n_in: u32, n_rows: u32) -> (u64, u64);

    /// The step in which [`Kernels::matmul`] takes the inputs of a matrix of `ty` (its `n_in`),
    /// and [`Kernels::prepare_prefill_activations`] the values of a row: a whole number of the
    /// type's blocks and at least 32 on CUDA, 64 on Vulkan (the tile kernels' step of K). A
    /// matrix of floats whose inputs are not a multiple of it is padded with zero columns.
    fn matmul_input_multiple(ty: GgmlType) -> u32;

    /// Prepares `n_rows` rows of `n_in` activations for the tile kernels of `path`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::prepare_prefill_activations`.
    unsafe fn prepare_prefill_activations(
        &self,
        stream: &B::Stream,
        path: PrefillPath,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()>;

    /// Whether `n_rows` rows of `n_in` values take the FP4 product of class 12.0 with matrices of
    /// `ty` (`ares_cuda::Kernels::takes_fp4`): never on Vulkan, which has no such instruction.
    fn takes_fp4(&self, _ty: GgmlType, _n_in: u32, _n_rows: u32) -> bool {
        false
    }

    /// Prepares rows for [`Kernels::product_fp4`], where [`Kernels::takes_fp4`] says so.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::prepare_fp4`.
    unsafe fn prepare_fp4(
        &self,
        _stream: &B::Stream,
        _x: DevicePtr,
        _out: DevicePtr,
        _n_in: u32,
        _n_rows: u32,
    ) -> Result<()> {
        unreachable!("only a backend that takes FP4 products prepares rows for them")
    }

    /// The FP4 product of an NVFP4 matrix, where [`Kernels::takes_fp4`] says so.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::product_fp4`.
    unsafe fn product_fp4(
        &self,
        _stream: &B::Stream,
        _w: WeightPtr,
        _act: DevicePtr,
        _y: DevicePtr,
        _n_in: u32,
        _n_out: u32,
        _n_rows: u32,
    ) -> Result<()> {
        unreachable!("only a backend that takes FP4 products multiplies with them")
    }

    /// The tile kernels in the file's layout.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matmul`.
    unsafe fn matmul(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()>;

    /// Into how many pieces of K [`Kernels::matmul_parts`] cuts a product
    /// (`ares_cuda::Kernels::product_pieces`); 1, the whole product, where a backend cuts none.
    fn product_pieces(n_in: u32, n_out: u32) -> u32 {
        let _ = (n_in, n_out);
        1
    }

    /// [`Kernels::matmul`] in parts, whose sum is the product; returns how many.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matmul_parts`.
    unsafe fn matmul_parts(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: WeightPtr,
        act: DevicePtr,
        parts: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<u32> {
        // SAFETY: the caller's.
        unsafe { self.matmul(stream, ty, path, w, act, parts, n_in, n_out, n_rows)? };
        Ok(1)
    }

    /// Adds the parts of a product; only a backend that cuts products has it.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::sum_pieces`.
    unsafe fn sum_pieces(
        &self,
        stream: &B::Stream,
        parts: DevicePtr,
        y: DevicePtr,
        values: u32,
        pieces: u32,
    ) -> Result<()> {
        let _ = (stream, parts, y, values, pieces);
        Err(Error::not_here("sum of a product's pieces"))
    }

    /// [`Kernels::matmul`], the same bits, by a kernel that decodes every weight once a launch
    /// into memory the caller lends, where that was measured to be faster
    /// ([`Kernels::measure_gangs`]). A backend without such kernels takes its tile kernels.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::matmul_lent`.
    unsafe fn matmul_lent(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        _lent: Lent,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.matmul(stream, ty, path, w, act, y, n_in, n_out, n_rows) }
    }

    /// Whether some matrix of `ty` can be multiplied by a gang kernel on `device`
    /// (`ares_cuda::Kernels::has_gang`); not on a backend without them.
    fn has_gang(_device: &B::Device, _ty: GgmlType) -> bool {
        false
    }

    /// From how many rows on the gang kernels multiply the shapes of `ask`, measured
    /// (`ares_cuda::Kernels::measure_gangs`); nothing on a backend without them.
    fn measure_gangs(&self, _ask: GangAsk<'_>) -> Result<Vec<GangChoice>> {
        Ok(Vec::new())
    }

    /// Whether a matrix of `ty` with rows of `n_in` values has a device layout.
    fn has_device_layout(ty: GgmlType, n_in: u32) -> bool;

    /// The layout a matrix of `ty` gets on this device by default.
    fn layout_for(&self, ty: GgmlType, n_in: u32) -> WeightLayout;

    /// The bytes of a matrix of `ty` in `layout` (None: the layout does not exist for it).
    fn layout_bytes(ty: GgmlType, layout: WeightLayout, n_out: u32, n_in: u32) -> Option<u64>;

    /// The alignment a matrix of `ty` in `layout` needs.
    fn layout_alignment(ty: GgmlType, layout: WeightLayout) -> u64;

    /// Rearranges a matrix of `ty` from the file's layout into the device layout.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::rearrange`.
    unsafe fn rearrange(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        src: DevicePtr,
        dst: DevicePtr,
        n_out: u32,
        n_in: u32,
    ) -> Result<()>;

    /// The table of the device layout of `ty` this device keeps (measured or not).
    fn layout_table(&self, ty: GgmlType) -> Result<B::LayoutTable>;

    /// Measures the table of the device layout of `ty` on this device.
    fn measure_layout(&self, ty: GgmlType) -> Result<B::LayoutTable>;

    /// The form of the activations [`Kernels::product`] reads.
    fn activation_form(
        &self,
        ty: GgmlType,
        layout: WeightLayout,
        precision: Precision,
        n_rows: u32,
    ) -> Result<ActivationForm>;

    /// The bytes of `n_rows` rows of `n_in` activations in `form`.
    fn activation_bytes(form: ActivationForm, n_in: u32, n_rows: u32) -> u64;

    /// Prepares activations in `form`.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::prepare_activations`.
    unsafe fn prepare_activations(
        &self,
        stream: &B::Stream,
        form: ActivationForm,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()>;

    /// The product of a matrix in either layout with prepared activations.
    ///
    /// # Safety
    ///
    /// As `ares_cuda::Kernels::product`.
    unsafe fn product(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        layout: WeightLayout,
        precision: Precision,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()>;

    /// Tunes how the kernels of a few rows of the device layout launch for a matrix of this
    /// shape (CUDA); a backend without such kernels has nothing to tune.
    fn tune_layout(&self, ty: GgmlType, n_out: u32, n_in: u32) -> Result<()>;

    /// As [`Kernels::tune_layout`], reading the probe's weights from `region`.
    fn tune_layout_over(
        &self,
        ty: GgmlType,
        n_out: u32,
        n_in: u32,
        region: &B::DeviceBuffer,
    ) -> Result<()>;

    /// Which path of the tile kernels multiplies `ty` in the file's layout, measured where
    /// the backend measures it (CUDA); a backend that chooses its path from the device's
    /// properties at load gives that path, not measured.
    fn measure_prefill_path(&self, ty: GgmlType) -> Result<PrefillChoice>;

    /// The same, and from how many rows on [`Kernels::takes_fp4`] says yes, for a model whose
    /// prompts can take that product (`ares_cuda::Kernels::measure_fp4`).
    fn measure_fp4(&self, ty: GgmlType) -> Result<PrefillChoice> {
        self.measure_prefill_path(ty)
    }

    /// The path of the tile kernels for `ty` as chosen so far, without measuring: what
    /// [`Kernels::measure_prefill_path`] kept, else the kept rule (`measured` false). For the
    /// log of a wide step's paths (`ares_cuda::Kernels::prefill_choice`).
    fn prefill_choice(&self, ty: GgmlType) -> Result<PrefillChoice>;
}
