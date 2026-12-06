//! The kernels of the `qwen4exp` architecture (Qwen3.8-Flash-Next, Qwen4-35B-A3B) beyond the
//! layer, attention and expert kernels, the counterpart of `ares-cuda`'s `Q4Kernels` with the
//! same entry points and arguments (read `ares_cuda::q4` for what they compute): the pointwise
//! parts of the stream mixer and the shared expert's gate (`shaders/q4_stream.comp`,
//! `q4_pointwise.comp`, `q4_mix_quant.comp`) and the device part of the hashed n-gram embedding
//! (`q4_ngram_decode.comp`, `q4_ngram_gate.comp`, `q4_ngram_conv.comp`).
//!
//! Not built yet (`docs/dev/architecture/vulkan.md`, "The mixture models' kernels"): the fused
//! read of a mixer (`read_down`, `read_up`) and `Kernels::matvec_exact`, which multiply the
//! mixers' matrices of any type with unquantized values; the indexer (`indexer_window`,
//! `indexer_commit`, `block_scores`, `select`, `hand_over`); and the exchange between two devices
//! on every layer (`swap`, `route_split`, `route_recv`).

use ares_core::GgmlType;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::grid_1d;
use crate::layers::{CommitSet, StepDims};
use crate::memory::DevicePtr;
use crate::module::{Args, Function, Module};
use crate::stream::Stream;
use crate::weights::check_alignment;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &[u8]
    };
}

static STREAM: &[u8] = spv!("q4_stream");
static POINTWISE: &[u8] = spv!("q4_pointwise");
static MIX_QUANT: &[u8] = spv!("q4_mix_quant");
static NGRAM_DECODE: &[u8] = spv!("q4_ngram_decode");
static NGRAM_GATE: &[u8] = spv!("q4_ngram_gate");
static NGRAM_CONV: &[u8] = spv!("q4_ngram_conv");

/// The most taps of the n-gram convolution and the most cells of its history.
const NGRAM_MAX_TAPS: u32 = 8;
const NGRAM_MAX_BACK: u32 = 32;

/// The table types `ngram_decode` decodes here: the floats and the types of 32-value blocks the
/// tables of the files are stored in.
const NGRAM_TYPES: [GgmlType; 9] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::IQ4_NL,
];

/// The shapes of the hashed n-gram block. `ares_cuda::NgramShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramShape {
    /// Residual streams.
    pub n_stream: u32,
    /// The width of a stream.
    pub n_embd: u32,
    /// Table rows per position: the hash heads (16).
    pub heads: u32,
    /// Values of a table row (160).
    pub row_dim: u32,
    /// The type of the table's rows as the file stores them.
    pub ty: GgmlType,
    /// Taps of the convolution (4).
    pub conv_kernel: u32,
    /// Its dilation: the n-gram size (3).
    pub dilation: u32,
}

impl NgramShape {
    /// The width of the residual.
    pub const fn wide(&self) -> u32 {
        self.n_stream * self.n_embd
    }

    /// The cells of history the convolution reads.
    pub const fn back(&self) -> u32 {
        (self.conv_kernel - 1) * self.dilation
    }

    /// The f32 values of the history of one sequence slot.
    pub const fn history_len(&self) -> u64 {
        self.back() as u64 * self.wide() as u64
    }

    /// Bytes of one table row as the file stores it.
    pub const fn table_row_bytes(&self) -> u64 {
        let (values, bytes) = self.ty.block();
        (self.row_dim / values) as u64 * bytes as u64
    }

    /// Bytes the host supplies per row of a step: the table rows of all heads.
    pub const fn fetched_row_bytes(&self) -> u64 {
        self.heads as u64 * self.table_row_bytes()
    }

    fn check(&self) -> Result<()> {
        let bad = |detail: String| Err(Error::invalid("n-gram shape", detail));
        if self.n_stream == 0 || self.n_embd == 0 {
            return bad(format!("{} streams of {}", self.n_stream, self.n_embd));
        }
        if !self.ty.is_weight()
            || self.row_dim == 0
            || !self.row_dim.is_multiple_of(self.ty.block_values())
            || self.heads * self.row_dim != self.n_embd
        {
            return bad(format!(
                "{} rows of {} values of {} for a width of {}",
                self.heads, self.row_dim, self.ty, self.n_embd
            ));
        }
        if self.conv_kernel < 2
            || self.conv_kernel > NGRAM_MAX_TAPS
            || self.dilation == 0
            || self.back() > NGRAM_MAX_BACK
        {
            return bad(format!(
                "{} taps with dilation {} (2 to 8 taps, a history of at most 32 cells)",
                self.conv_kernel, self.dilation
            ));
        }
        Ok(())
    }
}

fn check_streams(what: &'static str, hc: u32, n: u32) -> Result<()> {
    if hc == 0 || n == 0 || !n.is_multiple_of(4) {
        return Err(Error::invalid(what, format!("{hc} streams of {n} values (a multiple of 4)")));
    }
    Ok(())
}

/// The `qwen4exp` kernels on one device that are built so far (see the module docs).
#[derive(Clone, Debug)]
pub struct Q4Kernels {
    device: Device,
    stream: Function,
    pointwise: Function,
    mix_quant: Function,
    ngram_decode: Function,
    /// The n-gram gate sums in f64: on a device without `shaderFloat64` it is not made.
    ngram_gate: Option<Function>,
    ngram_conv: Function,
}

impl Q4Kernels {
    /// Loads the kernels on `device`. Refused, with the reason, on a device without the
    /// quantized weight kernels (the gated mean writes quantized activations with their
    /// clustered operations); the n-gram gate is refused when it is launched on a device
    /// without `shaderFloat64`.
    pub fn load(device: &Device) -> Result<Self> {
        if let Some(reason) = &device.physical().quantized_unsupported {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!("the qwen4exp kernels need the quantized weight kernels: {reason}"),
            });
        }
        let main = |image: &[u8]| Module::load(device, image)?.function("main");
        Ok(Self {
            device: device.clone(),
            stream: main(STREAM)?,
            pointwise: main(POINTWISE)?,
            mix_quant: main(MIX_QUANT)?,
            ngram_decode: main(NGRAM_DECODE)?,
            ngram_gate: if device.physical().shader_float64 {
                Some(main(NGRAM_GATE)?)
            } else {
                None
            },
            ngram_conv: main(NGRAM_CONV)?,
        })
    }

    /// The device the kernels are loaded on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.device.physical().max_work_group_count[0])
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_stream(
        &self,
        stream: &Stream,
        r: DevicePtr,
        write: Option<(DevicePtr, DevicePtr)>,
        norm: Option<(DevicePtr, DevicePtr)>,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        check_streams("stream mixer", hc, n)?;
        let (block_out, inj) = write.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
        let (weight, xn) = norm.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
        for ptr in [r, block_out, weight, xn] {
            check_alignment("stream mixer", ptr, 16)?;
        }
        let groups = rows.checked_mul(hc).ok_or_else(|| {
            Error::invalid("stream mixer", format!("{rows} rows of {hc} streams"))
        })?;
        if groups == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(r)
            .ptr(block_out)
            .ptr(inj)
            .ptr(weight)
            .ptr(xn)
            .u32(rows)
            .u32(hc)
            .u32(n)
            .f32(eps);
        // SAFETY: the argument list matches q4_stream.comp; the ranges are the caller's.
        unsafe { self.stream.launch(stream, self.grid(groups), args) }
    }

    /// The norm of a read: `xn[row][c] = rms(r[row][c]) * norm[c]` for the `hc` streams of `n`
    /// values of every row, the RMS over the stream's own values. `norm` has a weight per value
    /// and stream (`hc * n`).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `r` and `xn` must address
    /// `rows * hc * n` f32 values, `norm` `hc * n`, all 16-byte aligned; `xn` must not overlap
    /// the others.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_norm(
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
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_stream(stream, r, None, Some((norm, xn)), rows, hc, n, eps) }
    }

    /// The write of a block's output back to the streams:
    /// `r[row][c] += block_out[row] * 2 * sigmoid(inj[row][c] / hc)`.
    ///
    /// # Safety
    ///
    /// As [`Q4Kernels::stream_norm`] for `r`; `block_out` must address `rows * n` f32 values
    /// (16-byte aligned) and `inj` `rows * hc`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_write(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_stream(stream, r, Some((block_out, inj)), None, rows, hc, n, 0.0) }
    }

    /// [`Q4Kernels::stream_write`] and the [`Q4Kernels::stream_norm`] of the read that follows
    /// it, in one pass over the residual.
    ///
    /// # Safety
    ///
    /// As the two.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stream_write_norm(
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
        // SAFETY: the caller's guarantee.
        unsafe {
            self.launch_stream(
                stream,
                r,
                Some((block_out, inj)),
                Some((norm, xn)),
                rows,
                hc,
                n,
                eps,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_pointwise(
        &self,
        stream: &Stream,
        x: DevicePtr,
        s: DevicePtr,
        y: DevicePtr,
        mode: u32,
        n_values: u32,
        n: u32,
        hc: f32,
    ) -> Result<()> {
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(s).ptr(y).u32(mode).u32(n_values).u32(n).f32(hc);
        // SAFETY: the argument list matches q4_pointwise.comp; the ranges are the caller's.
        unsafe { self.pointwise.launch(stream, self.grid(n_values.div_ceil(256)), args) }
    }

    /// The low-rank activation of a read: `lo = silu(down / hc)` over `n_values` values (rows
    /// times the mixer's rank).
    ///
    /// # Safety
    ///
    /// `down` and `lo` must address `n_values` f32 values on the stream's device, alive until
    /// the launch has run. In place is allowed.
    pub unsafe fn squash(
        &self,
        stream: &Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()> {
        if hc == 0 {
            return Err(Error::invalid("squash", "no streams"));
        }
        // SAFETY: the caller's guarantee.
        unsafe {
            self.launch_pointwise(stream, down, DevicePtr::NULL, lo, 0, n_values, 1, hc as f32)
        }
    }

    /// The scalar gate of the shared expert of the mixture of experts:
    /// `out[row] = y[row] * sigmoid(s[row])` for `rows` rows of `n` values, with one gate value
    /// per row.
    ///
    /// # Safety
    ///
    /// `y` and `out` must address `rows * n` f32 values and `s` `rows`, on the stream's device,
    /// alive until the launch has run. In place (`out == y`) is allowed.
    pub unsafe fn gate_scale(
        &self,
        stream: &Stream,
        y: DevicePtr,
        s: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        let n_values = rows
            .checked_mul(n)
            .ok_or_else(|| Error::invalid("gate", format!("{rows} rows of {n} values")))?;
        // SAFETY: the caller's guarantee.
        unsafe { self.launch_pointwise(stream, y, s, out, 1, n_values, n.max(1), 1.0) }
    }

    /// The gated mean of a read, `m[row] = (1 / hc) * sum_c xn[row][c] * sigmoid(gate[row][c])`,
    /// written as quantized activations over `rows * n` values (the layout of
    /// `Kernels::quantize_activations`, [`ares_quant::act::Layout`]; the f32 values are its last
    /// section). `n` is a multiple of 32.
    ///
    /// # Safety
    ///
    /// `xn` and `gate` must address `rows * hc * n` f32 values and `act` the bytes above,
    /// 16-byte aligned, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mix_quant(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        if hc == 0 || n == 0 || !n.is_multiple_of(32) {
            return Err(Error::invalid(
                "mix",
                format!("{hc} streams of {n} values (a multiple of 32)"),
            ));
        }
        for ptr in [xn, gate, act] {
            check_alignment("mix", ptr, 16)?;
        }
        let chunks = u64::from(rows) * u64::from(n / 4);
        let groups = u32::try_from(chunks.div_ceil(256))
            .map_err(|_| Error::invalid("mix", format!("{rows} rows of {n} values")))?;
        if groups == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(xn).ptr(gate).ptr(act).u32(rows).u32(hc).u32(n);
        // SAFETY: the argument list matches q4_mix_quant.comp.
        unsafe { self.mix_quant.launch(stream, self.grid(groups), args) }
    }

    /// Decodes the fetched table rows of the n-gram embedding: `fetched` holds
    /// [`NgramShape::fetched_row_bytes`] bytes per row of the step (the table rows of the heads
    /// in order, in the table's type), `emb` gets `n_rows * n_embd` f32. The table types are the
    /// floats, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and IQ4_NL (CUDA takes every type whose blocks divide
    /// a row); another is refused by name.
    ///
    /// # Safety
    ///
    /// `fetched` (4-byte aligned) and `emb` must address these sizes on the stream's device.
    pub unsafe fn ngram_decode(
        &self,
        stream: &Stream,
        shape: NgramShape,
        fetched: DevicePtr,
        emb: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        shape.check()?;
        if !NGRAM_TYPES.contains(&shape.ty) {
            return Err(Error::invalid(
                "n-gram rows",
                format!(
                    "a table of {} (Vulkan decodes {})",
                    shape.ty,
                    NGRAM_TYPES.map(GgmlType::name).join(", ")
                ),
            ));
        }
        check_alignment("n-gram rows", fetched, 4)?;
        let row_bytes = shape.table_row_bytes();
        let n_values = n_rows
            .checked_mul(shape.n_embd)
            .ok_or_else(|| Error::invalid("n-gram rows", format!("{n_rows} rows")))?;
        if n_values == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(fetched)
            .ptr(emb)
            .u32(shape.ty.id())
            .u32(shape.row_dim)
            .u32(row_bytes as u32)
            .u32(n_values);
        // SAFETY: the argument list matches q4_ngram_decode.comp.
        unsafe { self.ngram_decode.launch(stream, self.grid(n_values.div_ceil(256)), args) }
    }

    /// The gate of the n-gram block, the gated value and its norm (`ares_cuda`'s
    /// `Q4Kernels::ngram_gate`): `key`, `r`, `gated`, `nrm` are `[row][hc][n]`, `value`
    /// `[row][n]`, the three weights `[hc][n]`; `gate_out` (`[row][hc]`) receives the gate when
    /// given. Refused on a device without `shaderFloat64`: the sums are f64.
    ///
    /// # Safety
    ///
    /// The buffers must address these sizes (f32) on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_gate(
        &self,
        stream: &Stream,
        shape: NgramShape,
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
        shape.check()?;
        let gate = self.ngram_gate.as_ref().ok_or_else(|| Error::Unsupported {
            device: self.device.info().name.clone(),
            reason: "the n-gram gate sums in f64, and the device lacks shaderFloat64".into(),
        })?;
        let groups = n_rows
            .checked_mul(shape.n_stream)
            .ok_or_else(|| Error::invalid("n-gram gate", format!("{n_rows} rows")))?;
        if groups == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(key)
            .ptr(value)
            .ptr(r)
            .ptr(norm_key)
            .ptr(norm_query)
            .ptr(norm_conv)
            .ptr(gated)
            .ptr(nrm)
            .ptr(gate_out.unwrap_or(DevicePtr::NULL))
            .u32(n_rows)
            .u32(shape.n_stream)
            .u32(shape.n_embd)
            .f32(eps);
        // SAFETY: the argument list matches q4_ngram_gate.comp.
        unsafe { gate.launch(stream, self.grid(groups), args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_args(
        step: DevicePtr,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
        mode: u32,
        taps_f16: u32,
        shape: &NgramShape,
        chunk_rows: u32,
        which: u32,
    ) -> Args {
        Args::new()
            .ptr(step)
            .ptr(r)
            .ptr(gated)
            .ptr(nrm)
            .ptr(taps)
            .ptr(history)
            .u64(slot_stride)
            .u32(mode)
            .u32(taps_f16)
            .u32(shape.wide())
            .u32(shape.conv_kernel)
            .u32(shape.dilation)
            .u32(chunk_rows)
            .u32(shape.back())
            .u32(which)
    }

    fn check_grid(&self, what: &'static str, grid: [u32; 3]) -> Result<()> {
        let limit = self.device.physical().max_work_group_count;
        if grid.iter().zip(limit).any(|(g, l)| *g > l) {
            return Err(Error::invalid(
                what,
                format!("a grid of {grid:?} workgroups; the device allows {limit:?}"),
            ));
        }
        Ok(())
    }

    /// The dilated convolution of the n-gram block over the histories of the sequences' slots
    /// and the rows' `nrm`, and the residual update `r += gated + silu(conv)`. The histories are
    /// not written.
    ///
    /// - `taps`: `ple_conv1d` as the file stores it, `[wide][conv_kernel]` of `taps_type` (F16
    ///   or F32).
    /// - `history`: `[slot][back][wide]` f32, oldest first, `slot_stride` values per slot.
    ///
    /// # Safety
    ///
    /// `r`, `gated` and `nrm` must address `n_rows * wide` f32 values and the rest the sizes
    /// above, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_window(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        r: DevicePtr,
        gated: DevicePtr,
        nrm: DevicePtr,
        taps: DevicePtr,
        taps_type: GgmlType,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        shape.check()?;
        let taps_f16 = match taps_type {
            GgmlType::F16 => 1,
            GgmlType::F32 => 0,
            other => {
                return Err(Error::invalid("n-gram convolution", format!("taps of type {other}")));
            }
        };
        if dims.n_segs == 0 || dims.max_seg_rows == 0 {
            return Ok(());
        }
        let chunk_rows = 32u32;
        let args = Self::conv_args(
            step,
            r,
            gated,
            nrm,
            taps,
            history,
            slot_stride,
            0,
            taps_f16,
            &shape,
            chunk_rows,
            0,
        );
        let grid =
            [shape.wide().div_ceil(256), dims.max_seg_rows.div_ceil(chunk_rows), dims.n_segs];
        self.check_grid("n-gram convolution", grid)?;
        // SAFETY: the argument list matches q4_ngram_conv.comp.
        unsafe { self.ngram_conv.launch(stream, grid, args) }
    }

    /// The commit of the n-gram history: it becomes the last `back` of (the old history, then
    /// the `nrm` of the accepted rows). `which` selects the segments as in
    /// `LayerKernels::conv_commit`.
    ///
    /// # Safety
    ///
    /// `nrm` must still hold what [`Q4Kernels::ngram_gate`] wrote for the step.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ngram_commit(
        &self,
        stream: &Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: NgramShape,
        which: CommitSet,
        nrm: DevicePtr,
        history: DevicePtr,
        slot_stride: u64,
    ) -> Result<()> {
        shape.check()?;
        if dims.n_segs == 0 {
            return Ok(());
        }
        let args = Self::conv_args(
            step,
            DevicePtr::NULL,
            DevicePtr::NULL,
            nrm,
            DevicePtr::NULL,
            history,
            slot_stride,
            1,
            0,
            &shape,
            0,
            which as u32,
        );
        let grid = [shape.wide().div_ceil(256), dims.n_segs, 1];
        self.check_grid("n-gram commit", grid)?;
        // SAFETY: the argument list matches q4_ngram_conv.comp.
        unsafe { self.ngram_conv.launch(stream, grid, args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash_next() -> NgramShape {
        NgramShape {
            n_stream: 4,
            n_embd: 2560,
            heads: 16,
            row_dim: 160,
            ty: GgmlType::IQ4_NL,
            conv_kernel: 4,
            dilation: 3,
        }
    }

    #[test]
    fn the_ngram_shape_has_cudas_sizes() {
        let s = flash_next();
        assert_eq!(s.wide(), 10240);
        assert_eq!(s.back(), 9);
        assert_eq!(s.table_row_bytes(), 5 * 18);
        assert_eq!(s.fetched_row_bytes(), 1440);
        assert!(s.check().is_ok());
        assert!(NgramShape { conv_kernel: 9, ..s }.check().is_err());
        assert!(NgramShape { heads: 15, ..s }.check().is_err());
        // Every table type Vulkan decodes has blocks that divide a row of 160 values.
        for ty in NGRAM_TYPES {
            assert!(NgramShape { ty, ..s }.check().is_ok(), "{ty}");
        }
    }
}
