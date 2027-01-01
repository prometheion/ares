//! The products of steps with a few more rows than a decode step: 9 to 32 rows of activations
//! over the file's layout.
//!
//! Two families, by what a type's tile kernels can do. With an int8 form: the tensor cores over
//! weight tiles each warp decodes for itself (`kernels/mm_stream.cuh`), up to 32 rows. Without
//! (the float types among them): the decode kernels with room for 16 rows
//! (`kernels/mmvq_wide.cu`). Both read and decode a matrix once, while it streams, where the tile
//! kernels ([`Kernels::matmul`]) decode it into the shared memory of large blocks and take as
//! long for 9 rows as for 64. [`Kernels::rows_in_one_launch`] says where a wide step takes them: a
//! rule and no measurement, so this choice adds no variation of its own to the bits of a step from
//! load to load.

use std::sync::{Arc, OnceLock};

use ares_core::GgmlType;

use super::types::{self, TYPES};
use super::{DECODE_WALK_BLOCKS_PER_SM, Kernels, MAX_BATCH, MMVQ_THREADS, check_factor};
use crate::device::Device;
use crate::error::{Error, Result, check_align};
use crate::memory::{DevicePtr, WeightPtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::Stream;

static STREAM_IMAGE: Image = image!("mm_stream");
static WIDE_IMAGE: Image = image!("mmvq_wide");

/// The most rows each kernel over weight tiles of its own takes, `ares_mm_st<rows>_<type>`.
const STREAM_ROWS: [u32; 2] = [16, 32];
/// The output rows a thread block of theirs computes: eight a warp.
const STREAM_ROWS_PER_BLOCK: u32 = 8 * MMVQ_THREADS / 32;
/// The most rows a decode kernel with room for more takes, `ares_mmvq_wide_<type>`, and the
/// output rows a thread block of it computes: one a warp.
const WIDE_ROWS: u32 = 16;
const WIDE_ROWS_PER_BLOCK: u32 = MMVQ_THREADS / 32;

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
    Stream([(Function, u32); 2]),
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
            let [a, b] = STREAM_ROWS.map(load);
            Ok(Some(Kernel::Stream([a?, b?])))
        };
        Ok(Self(TYPES.iter().enumerate().map(of).collect::<Result<_>>()?))
    }
}

/// The kernels of the device, loaded when a mixture with wide steps opens
/// ([`Kernels::prepare_rows`]): a dense model has none.
#[derive(Clone, Debug, Default)]
pub(super) struct Lazy(Arc<OnceLock<RowKernels>>);

impl Kernels {
    /// Loads the kernels of [`Kernels::matvec_rows`], which would else load in the first step that
    /// runs one. CUDA brings a kernel's code to the card at its first launch, so what VRAM it takes is
    /// neither booked nor taken here.
    pub fn prepare_rows(&self) -> Result<()> {
        if !self.has_row_kernels() {
            return Ok(());
        }
        self.rows(GgmlType::F32).map(|_| ())
    }

    /// Whether wide steps use the kernels here: on NVIDIA's cards from Ampere on.
    fn has_row_kernels(&self) -> bool {
        let info = self.device.info();
        !info.turing_paths() && info.gfx.is_none()
    }

    fn rows(&self, ty: GgmlType) -> Result<Option<&Kernel>> {
        let rows = &self.prefill.rows.0;
        if rows.get().is_none() {
            // Two threads may both load them; one set is kept.
            let _ = rows.set(RowKernels::load(self)?);
        }
        let kernels = rows.get().expect("set just above");
        Ok(types::index(ty).and_then(|index| kernels.0[index].as_ref()))
    }

    /// Up to how many rows a wide step multiplies a matrix of `ty` with `n_out` rows in one launch
    /// of [`Kernels::matvec_rows`]: 0 where the tile kernels are the faster from 9 rows on.
    ///
    /// Timed on an RTX 4070 and an RTX 3060 (`examples/few_rows_bench.rs`, docs/dev/experiments/
    /// prompt-attention.md): on the tensor cores faster up to 32 rows, where the
    /// tile kernels' blocks are full (but for IQ2_S, 14 % slower at 32 rows on the RTX 3060); for the other quantized types up to 16. A float matrix has
    /// nothing to decode, and its products on the CUDA cores gain only where the tile kernels leave
    /// the device idle: where its tiles of 64 rows are fewer than a quarter of the multiprocessors.
    /// Not on Turing nor on AMD's cards, where nothing of it was timed.
    pub fn rows_in_one_launch(&self, ty: GgmlType, n_out: u32) -> u32 {
        let Some(t) = types::info(ty).filter(|_| self.has_row_kernels()) else { return 0 };
        if t.tile.int8 {
            return STREAM_ROWS[1];
        }
        let float = matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
        if float && 4 * n_out.div_ceil(64) >= self.device.info().multiprocessors {
            0
        } else {
            WIDE_ROWS
        }
    }

    /// The most rows one launch of [`Kernels::matvec_rows`] takes of a matrix of `ty`.
    pub fn matvec_rows_most(ty: GgmlType) -> u32 {
        match types::info(ty) {
            Some(t) if t.tile.int8 => STREAM_ROWS[1],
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
                let (function, shared) = &sizes[usize::from(n_batch > STREAM_ROWS[0])];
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
}
