//! The products of steps with a few more rows than a decode step: 9 to 64 rows of activations
//! over the file's layout.
//!
//! Two families, by what a type's tile kernels can do. With an int8 form: the tensor cores over
//! weight tiles each warp decodes for itself (`kernels/mm_stream.cuh`), up to 64 rows. Without
//! (the float types among them): the decode kernels with room for 16 rows
//! (`kernels/mmvq_wide.cu`). Both read and decode a matrix once, while it streams, where the tile
//! kernels ([`Kernels::matmul`]) decode it into the shared memory of large blocks and take as
//! long for 9 rows as for 64. Up to how many rows one is the faster is a matter of the matrix and
//! the card: [`Kernels::measure_rows`].

use std::sync::{Arc, OnceLock};

use ares_core::GgmlType;

use super::timing::time_best;
use super::types::{self, TYPES};
use super::{
    DECODE_WALK_BLOCKS_PER_SM, Kernels, MAX_BATCH, MMVQ_THREADS, Precision, WeightLayout,
    check_factor,
};
use crate::device::Device;
use crate::error::{Error, Result, check_align};
use crate::memory::{DeviceBuffer, DevicePtr, WeightPtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::{Event, Stream};

static STREAM_IMAGE: Image = image!("mm_stream");
static WIDE_IMAGE: Image = image!("mmvq_wide");

/// The most rows each kernel over weight tiles of its own takes, `ares_mm_st<rows>_<type>`.
const STREAM_ROWS: [u32; 3] = [16, 32, 64];
/// The output rows a thread block of theirs computes: eight a warp.
const STREAM_ROWS_PER_BLOCK: u32 = 8 * MMVQ_THREADS / 32;
/// The most rows a decode kernel with room for more takes, `ares_mmvq_wide_<type>`, and the
/// output rows a thread block of it computes: one a warp.
const WIDE_ROWS: u32 = 16;
const WIDE_ROWS_PER_BLOCK: u32 = MMVQ_THREADS / 32;

/// Launches in a row of a measurement, and the rounds that count.
const BURST: usize = 4;
const ROUNDS: usize = 3;

/// Shared memory of a block of `ares_mm_st<rows>_*` for a type whose decoder keeps `table`
/// bytes: `AresStLayout` of `kernels/mm_stream.cuh`.
const fn stream_shared_bytes(rows: u32, table: u32) -> u32 {
    let activations = rows * (256 + 16) + 256 / 32 * rows * 8;
    let weights = 8 * (128 + 16) + 4 * 8 * 8;
    2 * activations + 4 * weights + table
}

/// The kernel of a type.
#[derive(Clone, Debug)]
enum Kernel {
    /// By [`STREAM_ROWS`], with the shared memory of a block.
    Stream([(Function, u32); 3]),
    /// Whether a thread block walks several tiles of rows, as the type's decode kernel.
    Wide(Function, bool),
}

/// The kernels by the index of their type in [`TYPES`]: none for an int8 type on a device
/// without the first family (AMD's).
#[derive(Debug)]
struct RowKernels(Vec<Option<Kernel>>);

impl RowKernels {
    fn load(kernels: &Kernels) -> Result<Self> {
        let device: &Device = &kernels.device;
        let stream = Module::built(device, &STREAM_IMAGE)?;
        let wide = Module::built(device, &WIDE_IMAGE)?;
        let of = |(index, t): (usize, &types::TypeInfo)| -> Result<Option<Kernel>> {
            if !t.tile.int8 {
                let f = wide.function(&format!("ares_mmvq_wide_{}", t.ty))?;
                return Ok(Some(Kernel::Wide(f, kernels.decode[index].walks)));
            }
            if device.info().gfx.is_some() {
                return Ok(None);
            }
            let load = |rows: u32| -> Result<(Function, u32)> {
                let f = stream.function(&format!("ares_mm_st{rows}_{}", t.ty))?;
                let bytes = stream_shared_bytes(rows, t.tile.table);
                f.allow_dynamic_shared(bytes)?;
                Ok((f, bytes))
            };
            let [a, b, c] = STREAM_ROWS.map(load);
            Ok(Some(Kernel::Stream([a?, b?, c?])))
        };
        Ok(Self(TYPES.iter().enumerate().map(of).collect::<Result<_>>()?))
    }
}

/// The kernels of the device, loaded at their first use: a dense model has none.
#[derive(Clone, Debug, Default)]
pub(super) struct Lazy(Arc<OnceLock<RowKernels>>);

impl Kernels {
    fn rows(&self, ty: GgmlType) -> Result<Option<&Kernel>> {
        let rows = &self.prefill.rows.0;
        if rows.get().is_none() {
            // Two threads may both load them; one set is kept.
            let _ = rows.set(RowKernels::load(self)?);
        }
        let kernels = rows.get().expect("set just above");
        Ok(types::index(ty).and_then(|index| kernels.0[index].as_ref()))
    }

    /// The most rows one launch of [`Kernels::matvec_rows`] takes of a matrix of `ty`.
    pub fn matvec_rows_most(ty: GgmlType) -> u32 {
        match types::info(ty) {
            Some(t) if t.tile.int8 => STREAM_ROWS[2],
            Some(_) => WIDE_ROWS,
            None => 0,
        }
    }

    /// [`Kernels::matvec`] for more rows than a decode step has, [`MAX_BATCH`] + 1 to
    /// [`Kernels::matvec_rows_most`]. The arithmetic is the decode kernels': the same quantized
    /// activations, exact integer sums of 32 values (a float type: f32 products). Rows of a type
    /// with an int8 tile kernel differ from theirs in the order of the f32 sums.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`], with the activations as
    /// [`Kernels::prepare_activations`] leaves them in [`ActivationForm::Int8`](super::ActivationForm).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_rows(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: impl Into<WeightPtr>,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        let w = w.into();
        let refuse = |detail: String| Err(Error::Invalid { what: "weight kernel batch", detail });
        let most = Self::matvec_rows_most(ty);
        if n_batch <= MAX_BATCH || n_batch > most {
            return refuse(format!(
                "{n_batch} activation rows; one launch of {ty} takes 9 to {most}"
            ));
        }
        let block = ty.block_values().max(32);
        if n_in == 0 || !n_in.is_multiple_of(block) {
            return refuse(format!("{n_in} columns are not a whole number of {block} values"));
        }
        let Some(kernel) = self.rows(ty)? else {
            return refuse(format!("no kernel of {ty} for {n_batch} rows on this device"));
        };
        check_factor(ty, w.factor)?;
        if n_out == 0 {
            return Ok(());
        }
        let info = types::info(ty).expect("a type with a kernel");
        check_align("quantized activations", q, 16)?;
        let args = Args::new().ptr(w.at).ptr(q).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
        let (function, blocks, shared, args) = match kernel {
            Kernel::Stream(sizes) => {
                check_align("weight matrix", w.at, info.tile.align)?;
                let (function, shared) =
                    &sizes[STREAM_ROWS.iter().position(|rows| n_batch <= *rows).unwrap_or(2)];
                (function, n_out.div_ceil(STREAM_ROWS_PER_BLOCK), *shared, args)
            }
            Kernel::Wide(function, walks) => {
                check_align("weight matrix", w.at, info.decode_align)?;
                let tiles = n_out.div_ceil(WIDE_ROWS_PER_BLOCK);
                let most = DECODE_WALK_BLOCKS_PER_SM * self.device.info().multiprocessors;
                let blocks = if *walks { tiles.min(most) } else { tiles };
                (function, blocks, 0, args.f32(w.factor))
            }
        };
        // SAFETY: the argument list matches the kernels'; the ranges are the caller's guarantee.
        unsafe { function.launch(stream, [blocks, 1, 1], [MMVQ_THREADS, 1, 1], shared, args) }
    }

    /// Up to how many rows [`Kernels::matvec_rows`] is faster on this device for the matrix at
    /// `w`, which is on it already, than the tile kernels at `precision`; 0 where it never is or
    /// has no kernel. Timed at 16 rows, and for a type that takes them at 32 and 64: some
    /// 1 ms a matrix.
    ///
    /// # Safety
    ///
    /// `w` must address the matrix as [`Kernels::matvec`] asks.
    pub unsafe fn measure_rows(
        &self,
        ty: GgmlType,
        w: impl Into<WeightPtr>,
        n_in: u32,
        n_out: u32,
        precision: Precision,
    ) -> Result<u32> {
        let w = w.into();
        let whole = n_in.is_multiple_of(ty.block_values().max(32));
        if !whole || n_out == 0 || self.rows(ty)?.is_none() {
            return Ok(0);
        }
        let most = Self::matvec_rows_most(ty);
        let stream = Stream::new(&self.device, 0)?;
        let (start, end) = (Event::timed(&self.device)?, Event::timed(&self.device)?);
        let y = DeviceBuffer::new(&self.device, 4 * u64::from(most) * u64::from(n_out))?;
        let zeros = |bytes: u64| -> Result<DeviceBuffer> {
            let buffer = DeviceBuffer::new(&self.device, bytes)?;
            // SAFETY: the whole buffer.
            unsafe { stream.fill(buffer.ptr(), 0, bytes as usize)? };
            Ok(buffer)
        };
        let int8 = zeros(Self::activation_bytes(super::ActivationForm::Int8, n_in, most))?;
        let form = self.activation_form(ty, WeightLayout::File, precision, most)?;
        let tile = zeros(Self::activation_bytes(form, n_in, most))?;
        let mut best = 0;
        for rows in STREAM_ROWS.into_iter().filter(|rows| *rows <= most) {
            let times = time_best(&stream, (&start, &end), 2, 1, ROUNDS, |way| {
                for _ in 0..BURST {
                    // SAFETY: the matrix is the caller's; the other buffers hold `most` rows.
                    unsafe {
                        if way == 0 {
                            self.matvec_rows(
                                &stream,
                                ty,
                                w,
                                int8.ptr(),
                                y.ptr(),
                                n_in,
                                n_out,
                                rows,
                            )?;
                        } else {
                            let layout = WeightLayout::File;
                            self.product(
                                &stream,
                                ty,
                                layout,
                                precision,
                                w,
                                tile.ptr(),
                                y.ptr(),
                                n_in,
                                n_out,
                                rows,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            if times[0] >= times[1] {
                break;
            }
            best = rows;
        }
        Ok(best)
    }
}
