//! The engine's kernels, loaded on a device, with one typed launch per kernel.
//!
//! The launches are `unsafe` because the device trusts the addresses it is
//! given. The layers above hold the allocations and are the ones that can
//! promise the ranges are right; this layer turns shapes into grid sizes and
//! keeps the argument lists in one place next to the kernel names.
//!
//! The kernels are GLSL compute shaders (`shaders/`), compiled to SPIR-V by
//! `build.rs`. Every pipeline is made in [`Kernels::load`]; a launch never
//! creates one, and, because buffers are passed by device address in push
//! constants, never writes a descriptor either.

use std::sync::Arc;

use ares_core::{Activation, GgmlType};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::memory::{DevicePtr, WeightPtr};
use crate::module::{Args, Function, Lazy, Module};
use crate::prefill::{Precision, Prefill, PrefillFamily, PrefillPath};
use crate::stream::Stream;
use crate::weights::{self, Quantized};

mod layout;
mod paths;

pub use layout::{ActivationForm, Layout, LayoutKernel, LayoutRows, LayoutTable};
pub use paths::PrefillChoice;

static ADD_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add_f32.spv"));
static ADD_TO_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add_to_f32.spv"));
static LAYER_NORM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/layer_norm_f32.spv"));
static RMS_NORM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_f32.spv"));
static SCALE_SOFTCAP_F32: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/scale_softcap_f32.spv"));
static SUM32_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sum32_f32.spv"));
static MATVEC_Q4_K: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_K.spv"));
static LORA_RANK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora_rank.spv"));
static LORA_ADD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora_add.spv"));
static LORA_ADD_PICKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora_add_picked.spv"));
static LORA_EMBED_ADD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora_embed_add.spv"));
static HIDDEN_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hidden_f32.spv"));

/// The most activation rows one launch of a weight kernel handles
/// (`ARES_MAX_BATCH` in `shaders/common.glsl`).
pub const MAX_BATCH: u32 = 8;

include!(concat!(env!("OUT_DIR"), "/shader_constants.rs"));

/// Values in a Q4_K block, and bytes: 256 and 144.
const Q4K_VALUES: u32 = GgmlType::Q4_K.block_values();

/// The most warps in a workgroup of the matrix kernel, and so the number of
/// workgroup sizes it is compiled for: 32 to 32 * `MATVEC_MAX_WARPS` invocations
/// in steps of a warp. Like the CUDA kernel's block size, the size is chosen per
/// launch from the row length; unlike it, it is fixed in the pipeline, so there
/// is one pipeline per size, all made at load.
const MATVEC_MAX_WARPS: u32 = 4;
const MATVEC_SIZES: usize = MATVEC_MAX_WARPS as usize;

struct Set {
    device: Device,
    add_f32: Function,
    add_to_f32: Function,
    rms_norm_f32: Function,
    layer_norm_f32: Arc<Lazy>,
    scale_softcap_f32: Function,
    sum32_f32: Function,
    /// Index `i` has workgroups of `32 * (i + 1)` invocations.
    matvec_q4_k: Vec<Function>,
    /// The quantized weight kernels, on a device that can run them.
    quantized: Option<Quantized>,
    /// The kernels for many rows: on cooperative matrices where the device has them, else
    /// (or where they measured faster) on tiles in shared memory.
    prefill: Option<Prefill>,
    /// The kernels over the device layouts, on a device whose cooperative matrices can be
    /// built in registers.
    layouts: Option<layout::Layouts>,
    lora_rank: Function,
    lora_add: Function,
    lora_add_picked: Function,
    lora_embed_add: Function,
    hidden_f32: Function,
}

/// The kernels of the engine on one device.
#[derive(Clone)]
pub struct Kernels(Arc<Set>);

impl std::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Kernels(on {:?})", self.0.device)
    }
}

/// `f` over `items` on all cores, in order. Making a pipeline compiles a shader for the GPU, which
/// takes milliseconds, and Vulkan allows pipelines to be made on several threads at once; a
/// device has hundreds (a weight kernel for each type and number of activation rows), so
/// loading them one after the other would take seconds.
pub(crate) fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    f: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(items.len());
    let slots: Vec<std::sync::Mutex<Option<Result<R>>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    *slots[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(f(item));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every item was visited")
        })
        .collect()
}

/// A launch of `groups` workgroups along one logical dimension. A device may
/// cap a dispatch's x dimension below what a long vector needs; the excess
/// then goes into y, and the shaders fold the two back into one index.
pub(crate) fn grid_1d(groups: u32, limit_x: u32) -> [u32; 3] {
    if groups <= limit_x { [groups, 1, 1] } else { [limit_x, groups.div_ceil(limit_x), 1] }
}

/// The invocations per workgroup of the matrix kernel for rows of `n_in`
/// values: a warp for each block of 256 values of the row, up to four warps.
/// More warps leave fewer workgroups resident on a multiprocessor for the
/// registers the kernel needs, and measured slower on both test GPUs for the
/// shapes of a 27B model (a row of 5120 or 17408 values) with one and eight
/// activation rows.
pub(crate) fn matvec_threads(n_in: u32) -> u32 {
    32 * (n_in / Q4K_VALUES).clamp(1, MATVEC_MAX_WARPS)
}

impl Kernels {
    /// Compiles the small kernels for `device` (one pipeline per kernel, and one per
    /// workgroup size for the matrix kernel), measures what its tensor cores do (the speed
    /// of f16 accumulation, the element order of an operand: about 50 ms) and uploads the
    /// codebooks. The driver compiles the shaders for the GPU as pipelines are made, which
    /// takes a moment; do it once per device. The weight kernels (hundreds: each type has
    /// a pipeline for each number of activation rows, and the prefill kernels) are made when
    /// they are first launched, or ahead of that by [`Kernels::prepare`].
    pub fn load(device: &Device) -> Result<Self> {
        let main = |image: &[u8]| Module::load(device, image)?.function("main");
        let matvec = Module::load(device, MATVEC_Q4_K)?;
        let matvec_q4_k = (1..=MATVEC_SIZES as u32)
            .map(|i| matvec.function_with("main", &[(0, 32 * i)]))
            .collect::<Result<Vec<_>>>()?;
        let quantized = if device.physical().quantized_unsupported.is_none() {
            Some(Quantized::load(device)?)
        } else {
            None
        };
        let prefill = match &quantized {
            // The prefill kernels on cooperative matrices take a subgroup for 32 invocations
            // (four to a workgroup), and their pipelines require 32 where the other kernels run
            // at another width; those on tiles take any width.
            Some(q) if Prefill::runs_on(device) => Some(Prefill::load(device, q.tables())?),
            _ => None,
        };
        let layouts = match &prefill {
            // They run on the cooperative matrices of f16 whichever family serves the file's layout,
            // and take their shapes by those matrices' rate.
            Some(p) if p.register_operand() => {
                Some(layout::Layouts::load(device, p.matrix_full_rate())?)
            }
            _ => None,
        };
        Ok(Self(Arc::new(Set {
            device: device.clone(),
            add_f32: main(ADD_F32)?,
            add_to_f32: main(ADD_TO_F32)?,
            rms_norm_f32: main(RMS_NORM_F32)?,
            layer_norm_f32: Lazy::new(device, LAYER_NORM_F32),
            scale_softcap_f32: main(SCALE_SOFTCAP_F32)?,
            sum32_f32: main(SUM32_F32)?,
            matvec_q4_k,
            quantized,
            prefill,
            layouts,
            lora_rank: main(LORA_RANK)?,
            lora_add: main(LORA_ADD)?,
            lora_add_picked: main(LORA_ADD_PICKED)?,
            lora_embed_add: main(LORA_EMBED_ADD)?,
            hidden_f32: main(HIDDEN_F32)?,
        })))
    }

    pub fn device(&self) -> &Device {
        &self.0.device
    }

    fn grid(&self, groups: u32) -> [u32; 3] {
        grid_1d(groups, self.0.device.physical().max_work_group_count[0])
    }

    pub(crate) fn quantized(&self) -> Result<&Quantized> {
        self.0.quantized.as_ref().ok_or_else(|| Error::Unsupported {
            device: self.0.device.info().name.clone(),
            reason: self
                .0
                .device
                .physical()
                .quantized_unsupported
                .clone()
                .unwrap_or_else(|| "the quantized weight kernels are not loaded".into()),
        })
    }

    /// Makes the weight kernels for the types in `types` now, on all cores: the decode kernels
    /// (a pipeline for each number of activation rows) and the prefill kernels. A kernel is
    /// otherwise made when it is first launched, which takes milliseconds (tens for a
    /// prefill kernel) in the step that launches it: the runtime calls this with the types of
    /// the model when it loads it. [`Kernels::load`] itself makes only the small kernels.
    pub fn prepare(&self, types: &[GgmlType]) -> Result<()> {
        if let Some(q) = &self.0.quantized {
            q.prepare(types)?;
        }
        if let Some(p) = &self.0.prefill {
            p.prepare(types)?;
        }
        if let Some(l) = &self.0.layouts {
            l.prepare(types)?;
        }
        Ok(())
    }

    /// Whether this device runs the quantized weight kernels
    /// ([`Kernels::quantize_activations`], [`Kernels::matvec`]): they need integer
    /// dot products, 8- and 16-bit buffer access and 32-wide clustered subgroup
    /// operations, which every current desktop GPU has.
    pub fn has_quantized_kernels(&self) -> bool {
        self.0.quantized.is_some()
    }

    /// The bytes that [`Kernels::quantize_activations`] writes for `n_batch` rows
    /// of `n_in` activations ([`ares_quant::act::Layout`]): the int8 values, then (from
    /// the next multiple of 16 bytes) one `(scale, sum)` pair of f32 per group of 32
    /// values, then (from the next multiple of 16 bytes) the values as f32, which the
    /// kernels of the float types read. The format is the CUDA layer's
    /// (`kernels/quantize_act.cuh`), byte for byte.
    pub fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64 {
        weights::quantized_activation_bytes(n_in, n_batch)
    }

    /// Whether [`Kernels::matvec`] has a kernel for weights of type `ty`: every type a
    /// GGUF file can carry as a weight (F32, F16, BF16 and the 25 quantized ones).
    pub fn has_fast_matvec(ty: GgmlType) -> bool {
        weights::has_fast_matvec(ty)
    }

    /// Quantizes `n_batch` rows of `n_in` f32 activations to the int8 format the
    /// fast weight kernels read ([`Kernels::matvec`]). One quantization serves every
    /// matrix that multiplies the same activations, whatever their types. The codes
    /// and scales are exactly those the CUDA kernel produces.
    ///
    /// `n_in` must be a multiple of 32. `q` receives
    /// [`Kernels::quantized_activation_bytes`] bytes.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address
    /// `n_batch * n_in` f32 values and `q` the bytes above, 16-byte aligned, not
    /// overlapping `x`.
    pub unsafe fn quantize_activations(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        let limit = self.0.device.physical().max_work_group_count[0];
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantized()?.quantize_activations(stream, x, q, n_in, n_batch, limit) }
    }

    /// Quantizes `n_rows` (any number, at least 1) rows of `n_in` f32 activations to the
    /// format of [`Kernels::quantize_activations`], which the tensor-core kernels
    /// ([`Kernels::matmul`]) read too: one quantization serves both kernel families.
    ///
    /// # Safety
    ///
    /// As [`Kernels::quantize_activations`], for `n_rows` rows.
    pub unsafe fn quantize_activation_rows(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        let limit = self.0.device.physical().max_work_group_count[0];
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantized()?.quantize_rows(stream, x, q, n_in, n_rows, limit) }
    }

    fn prefill(&self) -> Result<&Prefill> {
        self.0.prefill.as_ref().ok_or_else(|| {
            let physical = self.0.device.physical();
            let reason = match &physical.quantized_unsupported {
                Some(reason) => {
                    format!("the prefill kernels need the quantized weight kernels: {reason}")
                }
                None => format!(
                    "the prefill kernels need cooperative matrices, or tiles in shared memory: {}",
                    crate::prefill::tiles_unsupported(physical).unwrap_or_default()
                ),
            };
            Error::Unsupported { device: self.0.device.info().name.clone(), reason }
        })
    }

    /// Which kernels serve the f16 prefill path on this device, and the probe that chose them
    /// where it has both (`None` without prefill kernels): for the load log.
    pub fn prefill_family(&self) -> Option<PrefillFamily> {
        self.0.prefill.as_ref().map(Prefill::family)
    }

    /// Whether the device has cooperative matrices of f16 into f32 that the load trusts: their
    /// shapes are there and, on a device whose driver and architecture are not known to compute
    /// them right, the load's check against the host passed. It is true whichever family serves
    /// the f16 prefill paths ([`Kernels::prefill_family`] picks that by the speed of a probe
    /// product), so a kernel of another shape that wants matrices (the tower's attention) asks
    /// this, and measures its own speed.
    pub fn f16_matrices(&self) -> bool {
        self.0.prefill.as_ref().is_some_and(Prefill::f16_matrices)
    }

    fn grid_limit(&self) -> u32 {
        self.0.device.physical().max_work_group_count[0]
    }

    /// Whether this device has the prefill kernels of `path` at all: they need
    /// `VK_KHR_cooperative_matrix` with int8 products of 16 x 32 by 32 x 16 into int32
    /// ([`PrefillPath::Int8`]) or f16 products of 16 x 16 by 16 x 16 into f16 and f32
    /// ([`PrefillPath::F16`], [`PrefillPath::F16Flush`]); without them, f16 arithmetic and
    /// shared memory for the tile kernels ([`PrefillPath::F16`], and [`PrefillPath::F16Flush`]
    /// where the device keeps f16 values below the normal range,
    /// `shaderDenormPreserveFloat16`).
    pub fn has_prefill_path(&self, path: PrefillPath) -> bool {
        self.0.prefill.as_ref().is_some_and(|p| p.has_path(path))
    }

    /// Whether [`Kernels::matmul`] has a kernel for weights of type `ty` on `path` on this
    /// device: a prompt kernel, or on the int8 path the decode kernels in batches (`paths.rs`).
    pub fn has_matmul(&self, ty: GgmlType, path: PrefillPath) -> bool {
        self.0.prefill.as_ref().is_some_and(|p| p.has_matmul(ty, path))
            || path == PrefillPath::Int8 && self.decodes_runs(ty).unwrap_or(false)
    }

    /// The bytes [`Kernels::prepare_prefill_activations`] writes for `n_rows` rows of
    /// `n_in` activations in the format of `path`.
    pub fn prefill_activation_bytes(path: PrefillPath, n_in: u32, n_rows: u32) -> u64 {
        Prefill::activation_bytes(path, n_in, n_rows)
    }

    /// Prepares `n_rows` rows of `n_in` f32 activations for the prefill kernels of `path`:
    /// quantizes them to int8 ([`PrefillPath::Int8`], the format of
    /// [`Kernels::quantize_activations`], so the same bytes serve the decode kernels) or
    /// converts them to f16 divided per row by a power of two ([`PrefillPath::F16`] and
    /// [`PrefillPath::F16Flush`]). One preparation serves every matrix that multiplies the
    /// same activations.
    ///
    /// `n_in` must be a multiple of 32 and `n_in * n_rows` must fit in 32 bits.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address
    /// `n_rows * n_in` f32 values and `out` the [`Kernels::prefill_activation_bytes`] of
    /// the path, 16-byte aligned (checked), not overlapping `x`.
    pub unsafe fn prepare_prefill_activations(
        &self,
        stream: &Stream,
        path: PrefillPath,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee is the one of the functions it forwards to.
        unsafe {
            match path {
                PrefillPath::Int8 => self.quantize_activation_rows(stream, x, out, n_in, n_rows),
                PrefillPath::F16 | PrefillPath::F16Flush => {
                    self.prefill()?.convert_f16(stream, x, out, n_in, n_rows, self.grid_limit())
                }
            }
        }
    }

    /// The path the prefill family takes on this device for the requested precision, chosen
    /// when the kernels were loaded. [`Precision::Exact`] is [`PrefillPath::F16`] where the
    /// device has the f16 kernels (else [`PrefillPath::Int8`]). [`Precision::Fast`] is the
    /// fastest path whose error is no worse than the decode kernels' (about 1 % rms):
    /// [`PrefillPath::F16`] where the tensor cores run f16 products with f32 accumulation
    /// as fast as with f16 accumulation ([`Kernels::tensor_cores_full_rate`]: measured at
    /// load), else [`PrefillPath::F16Flush`], which is as fast as int8 on the cards measured
    /// and 20 times more exact; [`PrefillPath::Int8`] on a device that has only int8
    /// cooperative matrices. On a device whose f16 paths run on tiles in shared memory
    /// ([`Kernels::prefill_family`]: one without cooperative matrices, or where the tiles
    /// measured faster) the rates compared are those of the tile kernels with f32 and with f16
    /// accumulation, measured at load on a probe product; a device whose cooperative matrices
    /// multiply int8 but not f16 takes [`PrefillPath::Int8`] for [`Precision::Fast`] there.
    pub fn prefill_path(&self, precision: Precision) -> Result<PrefillPath> {
        self.prefill()?.path(precision).ok_or_else(|| Error::Unsupported {
            device: self.0.device.info().name.clone(),
            reason: "no cooperative matrix shape the prefill kernels use".into(),
        })
    }

    /// Whether the tensor cores of this device run f16 products with f32 accumulation as
    /// fast as with f16 accumulation (measured when the kernels were loaded). GeForce cards
    /// run the second at twice the rate of the first. Where the f16 paths run on tiles in
    /// shared memory ([`Kernels::prefill_family`]), whether the tile kernel with f32
    /// accumulation is within a third of the speed of the one with f16 accumulation.
    pub fn tensor_cores_full_rate(&self) -> bool {
        self.0.prefill.as_ref().is_some_and(Prefill::full_rate)
    }

    /// Whether the elements of a cooperative matrix of use A are held in the order of an
    /// `mma` fragment on this device (checked when the kernels were loaded): the kernels over
    /// the device layouts, which decode the weights straight into the operand, need it
    /// ([`Kernels::has_layout_kernels`]).
    pub fn cooperative_operand_in_registers(&self) -> bool {
        self.0.prefill.as_ref().is_some_and(Prefill::register_operand)
    }

    /// `y[b] = W x[b]` for `n_rows` (any number) rows of f32 activations `x`, with the decode
    /// kernels: the rows are quantized and multiplied in batches of [`MAX_BATCH`], each batch
    /// through `scratch` (at least [`Kernels::quantized_activation_bytes`] of `n_in` and
    /// [`MAX_BATCH`] rows, 16-byte aligned). The reference for the tile paths: the weights are read once
    /// per batch of 8, so it is memory-bound up to 8 rows and not beyond. The float types
    /// read the f32 copy the quantization keeps of `x`.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`] for the matrix, `x` `n_rows * n_in` f32 values, `y`
    /// `n_rows * n_out` f32 values, `scratch` as above; all alive until the launches have run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_decode(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: impl Into<WeightPtr>,
        x: DevicePtr,
        scratch: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        let w = w.into();
        let mut done = 0;
        while done < n_rows {
            let n = (n_rows - done).min(MAX_BATCH);
            let x_chunk = x.offset(u64::from(done) * u64::from(n_in) * 4);
            let y_chunk = y.offset(u64::from(done) * u64::from(n_out) * 4);
            // SAFETY: the caller's guarantee covers the rows of this chunk.
            unsafe {
                self.quantize_activations(stream, x_chunk, scratch, n_in, n)?;
                self.matvec(stream, ty, w, scratch, y_chunk, n_in, n_out, n)?;
            }
            done += n;
        }
        Ok(())
    }

    /// `y[b] = W x[b]` for a matrix `w` of type `ty` with `n_out` rows and `n_in` columns as
    /// the file stores it, and `n_rows` (1 or more) rows of activations that
    /// [`Kernels::prepare_prefill_activations`] has prepared in the format of `path` into
    /// `act`: the prefill kernel, on the tensor cores (or, for the f16 path of a device whose
    /// [`Kernels::prefill_family`] is the tiles, on tiles in shared memory). It reads the
    /// weights once per 64 rows.
    ///
    /// [`PrefillPath::Int8`] computes with the same arithmetic as [`Kernels::matvec`]
    /// (integer products of the weight codes with int8 activations, scaled per sub-block in
    /// f32), so a row gives the same result in either; Q4_K only so far. The f16 paths
    /// decode the weights to f16 (`shaders/mmd_<type>.glsl`) and multiply f16 activations:
    /// they differ from the exact product by the rounding of weights and activations to f16
    /// (and, for [`PrefillPath::F16Flush`], of partial sums of 64 products). Check
    /// [`Kernels::has_matmul`]; `n_in` must be a whole number of blocks and of 64 values.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`], for `n_rows` rows of activations prepared for this `path`
    /// (16-byte aligned, checked) and `y` of `n_rows * n_out` f32 values; the alignment of
    /// the weights is that of [`Kernels::matvec`] for the int8 path and 16 bytes for Q4_K and
    /// Q5_K and the float types, 4 for Q4_1, Q5_1 and Q2_K and 2 for the others on the f16
    /// paths (checked).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        let w = w.into();
        if path == PrefillPath::Int8 && self.decodes_runs(ty)? {
            let (quantized, limit) = (self.quantized()?, self.grid_limit());
            // SAFETY: the caller's guarantee is the one of the function it forwards to.
            return unsafe { quantized.matmul(stream, ty, w, act, y, n_in, n_out, n_rows, limit) };
        }
        // SAFETY: as above.
        unsafe {
            self.prefill()?.matmul(
                stream,
                ty,
                path,
                w,
                act,
                y,
                n_in,
                n_out,
                n_rows,
                self.grid_limit(),
            )
        }
    }

    /// `y[b] = W x[b]` as [`Kernels::matvec`], with the activations as they are: the f32 section
    /// of the prepared rows at `q` (the layout of [`Kernels::quantize_activations`]; its int8
    /// codes are not read). The float types take their kernel of [`Kernels::matvec`], which reads
    /// the same section; every quantized type takes a kernel that decodes each weight as ggml
    /// does (`shaders/weight_value.glsl`) and sums in f32 in the order of the float kernel, so
    /// its product is that of its decoded copy in F32. `ares_cuda::Kernels::matvec_exact`, for
    /// the matrices the engine multiplies exactly whatever their type: the stream mixers and the
    /// n-gram block of qwen4exp.
    ///
    /// # Safety
    ///
    /// As [`Kernels::matvec`], except that only the f32 section of `q` is read and that `w` need
    /// only be 2-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_exact(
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
        let limit = self.grid_limit();
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantized()?.matvec_exact(stream, ty, w, q, y, n_in, n_out, n_batch, limit) }
    }

    /// `y[b] = W x[b]` for a matrix `w` of type `ty` with `n_out` rows and `n_in`
    /// columns and `n_batch` (1 to [`MAX_BATCH`]) rows of activations that
    /// [`Kernels::quantize_activations`] has quantized into `q`. The weights are
    /// read once however many rows there are.
    ///
    /// This is the decode kernel: integer dot products over the quantized
    /// activations, on the weight codes, with the arithmetic of the CUDA layer's
    /// `matvec`: the same activations give the same results up to f32 rounding of
    /// the sums. A type without a fast kernel (see [`Kernels::has_fast_matvec`]) is
    /// refused with an error.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` must address
    /// the matrix as GGUF stores it (`n_out` rows of `n_in` values in whole blocks
    /// of `ty`), aligned to 16 bytes for Q4_K and Q5_K, to 8 for IQ4_XS and to 2
    /// for the other types (checked); `q` the quantized activations of this `n_in`
    /// and `n_batch`, 16-byte aligned (checked); `y` `n_batch * n_out` f32 values.
    /// `y` must not overlap the inputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec(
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
        let limit = self.0.device.physical().max_work_group_count[0];
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantized()?.matvec(stream, ty, w, q, y, n_in, n_out, n_batch, limit) }
    }

    /// `tmp = A x` for a low-rank adapter: `x` has `rows` rows of `n_in` f32 values, `a` is
    /// `rank` rows of `n_in` f32 values, and `tmp` receives `rows * rank` f32 values.
    ///
    /// # Safety
    ///
    /// The buffers must be on the stream's device and alive until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_rank(
        &self,
        stream: &Stream,
        x: DevicePtr,
        a: DevicePtr,
        tmp: DevicePtr,
        rows: u32,
        n_in: u32,
        rank: u32,
    ) -> Result<()> {
        if rows == 0 || rank == 0 || n_in == 0 {
            return Ok(());
        }
        weights::check_alignment("lora input", x, 4)?;
        weights::check_alignment("lora a", a, 4)?;
        weights::check_alignment("lora tmp", tmp, 4)?;
        let args = Args::new().ptr(x).ptr(a).ptr(tmp).u32(rows).u32(n_in).u32(rank);
        let groups = rows.checked_mul(rank).ok_or_else(|| Error::Invalid {
            what: "lora rank",
            detail: format!("{rows} rows of rank {rank} are more workgroups than a launch has"),
        })?;
        // SAFETY: the argument list matches lora_rank.comp.
        unsafe { self.0.lora_rank.launch(stream, self.grid(groups), args) }
    }

    /// `y[row][j] += scales[row * scale_stride] * sum_r B[r][j] * tmp[row][r]`.
    ///
    /// # Safety
    ///
    /// The buffers must be on the stream's device and alive until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_add(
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
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        weights::check_alignment("lora tmp", tmp, 4)?;
        weights::check_alignment("lora b", b, 4)?;
        weights::check_alignment("lora output", y, 4)?;
        weights::check_alignment("lora scales", scales, 4)?;
        let args = Args::new()
            .ptr(tmp)
            .ptr(b)
            .ptr(y)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_out)
            .u32(scale_stride);
        let [x, y, _] = self.grid(rows);
        let grid = [x, y, n_out.div_ceil(256)];
        // SAFETY: the argument list matches lora_add.comp.
        unsafe { self.0.lora_add.launch(stream, grid, args) }
    }

    /// As [`Kernels::lora_add`], for wanted rows: the scale of row `row` is that of record
    /// row `row_offset + picked[row]` from the record's list of picked rows, and `record` is
    /// the step record on the device.
    ///
    /// # Safety
    ///
    /// As [`Kernels::lora_add`], with `record` addressing the step record whose picked rows
    /// the rows name.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_add_picked(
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
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        weights::check_alignment("lora record", record, 4)?;
        weights::check_alignment("lora tmp", tmp, 4)?;
        weights::check_alignment("lora b", b, 4)?;
        weights::check_alignment("lora output", y, 4)?;
        weights::check_alignment("lora scales", scales, 4)?;
        let args = Args::new()
            .ptr(record)
            .ptr(tmp)
            .ptr(b)
            .ptr(y)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_out)
            .u32(scale_stride)
            .u32(row_offset);
        let [x, y, _] = self.grid(rows);
        let grid = [x, y, n_out.div_ceil(256)];
        // SAFETY: the argument list matches lora_add_picked.comp.
        unsafe { self.0.lora_add_picked.launch(stream, grid, args) }
    }

    /// `x[row][j] += scales[row * scale_stride] * sum_r B[r][j] * A[token][r]` for the token of
    /// each row in the step record `record`.
    ///
    /// # Safety
    ///
    /// As [`Kernels::lora_add`], with `x` `rows * n_embd` f32 values and `record` the step record on
    /// the device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_embed_add(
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
        if rows == 0 || rank == 0 || n_embd == 0 || n_vocab == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(record)
            .ptr(a)
            .ptr(b)
            .ptr(x)
            .ptr(scales)
            .u32(rows)
            .u32(rank)
            .u32(n_embd)
            .u32(n_vocab)
            .u32(scale_stride);
        let [x, y, _] = self.grid(rows);
        let grid = [x, y, n_embd.div_ceil(256)];
        // SAFETY: the argument list matches lora_embed_add.comp.
        unsafe { self.0.lora_embed_add.launch(stream, grid, args) }
    }

    /// `out[i]` is what `activation` makes of `gate[i]` and `up[i]` (`silu(gate[i]) * up[i]`), for
    /// `n` f32 values; `out` may be `gate` or `up`.
    ///
    /// # Safety
    ///
    /// `gate` (where the activation has one), `up` and `out` must address `n` f32 values on the
    /// stream's device.
    pub unsafe fn hidden_f32(
        &self,
        stream: &Stream,
        activation: Activation,
        gate: Option<DevicePtr>,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> Result<()> {
        let gate = crate::layers::gate_of(activation, gate)?;
        if n == 0 {
            return Ok(());
        }
        let (act_form, clamp) = activation.code();
        let args = Args::new().ptr(gate).ptr(up).ptr(out).u32(n).u32(act_form).f32(clamp);
        // SAFETY: the argument list matches hidden_f32.comp.
        unsafe { self.0.hidden_f32.launch(stream, self.grid(n.div_ceil(256)), args) }
    }

    /// `y[i] += x[i]` for `n` f32 values.
    ///
    /// # Safety
    ///
    /// `y` and `x` must each address `n` f32 values on the stream's device,
    /// alive until the launch has run.
    pub unsafe fn add_f32(
        &self,
        stream: &Stream,
        y: DevicePtr,
        x: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(y).ptr(x).u32(n);
        // SAFETY: the argument list matches add_f32.comp; the ranges are the
        // caller's guarantee.
        unsafe { self.0.add_f32.launch(stream, self.grid(n.div_ceil(256)), args) }
    }

    /// `out[i] = a[i] + b[i]` for `n` f32 values. `out` may be `a` or `b`.
    ///
    /// # Safety
    ///
    /// `out`, `a` and `b` must each address `n` f32 values on the stream's
    /// device, alive until the launch has run.
    pub unsafe fn add_to_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(out).ptr(a).ptr(b).u32(n);
        // SAFETY: the argument list matches add_to_f32.comp; the ranges are
        // the caller's guarantee.
        unsafe { self.0.add_to_f32.launch(stream, self.grid(n.div_ceil(256)), args) }
    }

    /// RMS normalisation of `rows` rows of `n` values:
    /// `y = x / sqrt(mean(x^2) + eps) * weight`. `weight` holds `n` values or
    /// is [`DevicePtr::NULL`] for no weight. `y` may be `x`.
    ///
    /// # Safety
    ///
    /// `x` and `y` must each address `rows * n` f32 values and `weight`, when
    /// not null, `n` values, on the stream's device, alive until the launch
    /// has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(weight).ptr(y).u32(n).u32(rows).f32(eps);
        // SAFETY: the argument list matches rms_norm_f32.comp.
        unsafe { self.0.rms_norm_f32.launch(stream, self.grid(rows), args) }
    }

    /// Layer norm of `rows` rows of `n` f32 values:
    /// `y = (x - mean) / sqrt(variance + eps) * weight + bias`, the mean and variance in f32.
    /// `n` a multiple of 4. `y` may be `x`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` and `y` must address
    /// `rows * n` f32 values and `weight` and `bias` `n` each.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layer_norm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        y: DevicePtr,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        if n == 0 || !n.is_multiple_of(4) || n.checked_mul(rows).is_none() {
            let what = format!("{rows} rows of {n} values: n a multiple of 4");
            return Err(Error::invalid("layer norm", what));
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).ptr(weight).ptr(bias).ptr(y).u32(n).u32(rows).f32(eps);
        // SAFETY: the argument list matches layer_norm_f32.comp; the ranges are the caller's.
        unsafe { self.0.layer_norm_f32.get()?.launch(stream, self.grid(rows), args) }
    }

    /// Scales `n` logits by `scale` and applies the tanh soft cap `cap * tanh(v / cap)`
    /// when `cap > 0`, in place.
    ///
    /// # Safety
    ///
    /// `x` must address `n` f32 values on the stream's device, alive until the launch has run.
    pub unsafe fn scale_softcap_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n: u32,
        scale: f32,
        cap: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(x).u32(n).f32(scale).f32(cap);
        // SAFETY: the argument list matches scale_softcap_f32.comp.
        unsafe { self.0.scale_softcap_f32.launch(stream, self.grid(n.div_ceil(256)), args) }
    }

    /// `y[b] = W x[b]` for a Q4_K matrix `w` of `n_out` rows and `n_in`
    /// columns and `n_batch` activation rows.
    ///
    /// `scratch` receives `n_batch * n_in / 32` f32 values (the sums of the
    /// activations per 32 values, which the type's offsets need).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until both launches have run: `w`
    /// must address the matrix as GGUF stores it, 16-byte aligned; `x`
    /// `n_batch * n_in` f32 values, 4-byte aligned (16-byte aligned reads
    /// faster: the kernel then loads it four values at a time); `scratch`
    /// `n_batch * n_in / 32` f32 values; `y` `n_batch * n_out` f32 values. `y`
    /// and `scratch` must not overlap the inputs.
    ///
    /// The thread layout is not the CUDA kernel's (see
    /// `shaders/matvec_q4_K.comp` for why), so the sums are added in another
    /// order and agree with it to rounding, not bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_q4_k(
        &self,
        stream: &Stream,
        w: DevicePtr,
        x: DevicePtr,
        scratch: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        if !n_in.is_multiple_of(Q4K_VALUES) || n_in == 0 {
            return Err(Error::invalid(
                "Q4_K matrix",
                format!("{n_in} columns are not a whole number of {Q4K_VALUES}-value blocks"),
            ));
        }
        if n_batch == 0 || n_batch > MAX_BATCH {
            return Err(Error::invalid(
                "weight kernel batch",
                format!("{n_batch} activation rows; one launch takes 1 to {MAX_BATCH}"),
            ));
        }
        if n_out == 0 {
            return Ok(());
        }
        let n_groups = n_batch * (n_in / 32);
        let args = Args::new().ptr(x).ptr(scratch).u32(n_groups);
        // SAFETY: the argument list matches sum32_f32.comp.
        unsafe {
            self.0.sum32_f32.launch(stream, self.grid(n_groups.div_ceil(256)), args)?;
        }
        let function = &self.0.matvec_q4_k[(matvec_threads(n_in) / 32 - 1) as usize];
        let args = Args::new().ptr(w).ptr(x).ptr(scratch).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
        // SAFETY: the argument list matches matvec_q4_K.comp.
        unsafe { function.launch(stream, self.grid(n_out.div_ceil(MATVEC_ROWS)), args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workgroup_of_the_matrix_kernel_follows_the_row_length() {
        // A warp per block of 256 values, up to four.
        assert_eq!(matvec_threads(256), 32);
        assert_eq!(matvec_threads(512), 64);
        assert_eq!(matvec_threads(2560), 128);
        assert_eq!(matvec_threads(17408), 128);
        assert_eq!(matvec_threads(256 * 1000), 128);
        for n_in in (256..=40960).step_by(256) {
            let threads = matvec_threads(n_in);
            assert!(threads.is_multiple_of(32) && (32..=128).contains(&threads));
            assert!(((threads / 32 - 1) as usize) < MATVEC_SIZES);
        }
    }

    #[test]
    fn long_launches_fold_into_two_dimensions_when_the_device_caps_x() {
        assert_eq!(grid_1d(10, 65535), [10, 1, 1]);
        assert_eq!(grid_1d(65535, 65535), [65535, 1, 1]);
        assert_eq!(grid_1d(65536, 65535), [65535, 2, 1]);
        let [x, y, z] = grid_1d(300_000, 65535);
        assert!(u64::from(x) * u64::from(y) >= 300_000 && z == 1);
        // Less than one full extra row of waste, which the shaders' bounds
        // checks absorb.
        assert!(u64::from(x) * u64::from(y) - 300_000 < u64::from(x));
    }

    /// The batch limit and the row tile exist once in Rust and once in GLSL.
    #[test]
    fn the_limits_agree_with_the_shaders() {
        let common = include_str!("../shaders/common.glsl");
        let define = common
            .lines()
            .find_map(|line| line.strip_prefix("#define ARES_MAX_BATCH "))
            .expect("common.glsl defines ARES_MAX_BATCH");
        assert_eq!(define.trim().parse::<u32>().unwrap(), MAX_BATCH);
        // The row tile is handed to the shader by build.rs; the shader takes
        // it from the command line, not from a literal.
        let matvec = include_str!("../shaders/matvec_q4_K.comp");
        assert!(
            matvec.contains("ARES_MATVEC_ROWS") && !matvec.contains("#define ARES_MATVEC_ROWS")
        );
        const { assert!(MATVEC_ROWS >= 1) };
    }

    #[test]
    fn the_q4_k_geometry_comes_from_the_core_crate() {
        assert_eq!(Q4K_VALUES, 256);
        assert_eq!(GgmlType::Q4_K.block_bytes(), 144);
    }
}
