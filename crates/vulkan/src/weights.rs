//! The quantized weight kernels: activations quantized to int8, then a quantized
//! matrix times 1 to 8 rows of them with integer dot products on the weight codes.
//! The counterpart of the CUDA layer's `Kernels::quantize_activations` and
//! `Kernels::matvec`, with the same arithmetic; `shaders/mmvq.glsl` and
//! `shaders/mmvq_*.glsl` are the kernels.

use ares_core::GgmlType;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::MAX_BATCH;
use crate::memory::{DeviceBuffer, DevicePtr, WeightPtr};
use crate::module::{Args, Forms, Function, Lazy, Module};
use crate::stream::Stream;

// The shape of the launch of every weight kernel is `MMVQ_THREADS` threads and
// `MMVQ_WARPS` times the rows per warp of the shader's `Shape` output rows (build.rs hands
// the same numbers to the shaders): as in CUDA, a workgroup of 4 warps.
include!(concat!(env!("OUT_DIR"), "/shader_constants.rs"));

// The weight kernels, in the variants build.rs made of them (`Shape` there).
include!(concat!(env!("OUT_DIR"), "/shader_images.rs"));

/// The SPIR-V of the shader `name` (the first variant, for the shaders that have several).
pub(crate) fn image(name: &str) -> Result<&'static [u8]> {
    IMAGES
        .iter()
        .find(|i| i.name == name)
        .and_then(|i| i.variants.first().copied())
        .ok_or_else(|| Error::NoSuchKernel(name.to_owned()))
}

/// The shader `name` as build.rs listed it: its variants and the rows of a workgroup.
fn shader(name: &str) -> Result<&'static Image> {
    IMAGES.iter().find(|i| i.name == name).ok_or_else(|| Error::NoSuchKernel(name.to_owned()))
}

/// Every variant of the shader `name`, in the order build.rs made them.
#[cfg(test)]
pub(crate) fn variants(name: &str) -> Result<&'static [&'static [u8]]> {
    shader(name).map(|i| i.variants)
}

impl Image {
    /// The variants with their forms in narrower warps, where the shader has them.
    pub(crate) fn forms(&'static self) -> impl Iterator<Item = Forms> {
        self.variants
            .iter()
            .enumerate()
            .map(|(i, wide)| Forms { wide, narrow: self.narrow.get(i).copied() })
    }
}

/// The forms of every variant of the shader `name` ([`Image::forms`]).
pub(crate) fn forms(name: &str) -> Result<impl Iterator<Item = Forms> + use<>> {
    shader(name).map(Image::forms)
}

/// The name of the shader whose SPIR-V `spirv` is (with its variant's number after a `#` where
/// it has several that differ), for a profile; `None` for a binary of no shader of this crate.
pub(crate) fn image_name(spirv: &[u8]) -> Option<String> {
    let same = |a: &[u8], b: &[u8]| a.as_ptr() == b.as_ptr() && a.len() == b.len();
    let named = |image: &Image, at: usize| match at {
        0 => image.name.to_owned(),
        at if image.variants[at] == image.variants[0] => image.name.to_owned(),
        at => format!("{}#{}", image.name, at + 1),
    };
    let find = |equal: &dyn Fn(&[u8], &[u8]) -> bool| {
        IMAGES.iter().find_map(|image| {
            let narrow = || image.narrow.iter().position(|v| equal(v, spirv));
            let run = || image.runs.iter().find(|(.., v)| equal(v, spirv));
            image
                .variants
                .iter()
                .position(|v| equal(v, spirv))
                .map(|at| named(image, at))
                .or_else(|| narrow().map(|at| format!("{} narrow", named(image, at))))
                .or_else(|| run().map(|(n, m, _)| format!("{} narrow {n}x{m}", image.name)))
        })
    };
    find(&same).or_else(|| find(&|a: &[u8], b: &[u8]| a == b))
}

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &[u8]
    };
}

static QUANTIZE_ACT: &[u8] = spv!("quantize_act");

/// The large codebooks of the i-quants, in the layout of `shaders/iq_tables.glsl`
/// (generated from the CPU decoder's tables by `shaders/gen_iq_tables.py`). They are
/// uploaded once per device and the kernels copy what they need to shared memory.
static IQ_TABLES: &[u8] = include_bytes!("../shaders/iq_tables.bin");

/// How a kernel reads the activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Acts {
    /// int8 with a scale per 32 values (`quantize_activations`).
    Quantized,
    /// f32 as they are (the float weight types).
    Float,
}

/// The weight types that have a kernel: the type, the name of its shader, the alignment in bytes the
/// kernel needs of the matrix (the widest load it uses) and how it reads the activations.
/// Every type a GGUF file can carry (the 28 that `ares-quant` decodes) but the integer
/// ones and f64, which are not weights.
const FAST_TYPES: [(GgmlType, &str, u64, Acts); 28] = [
    (GgmlType::Q4_K, "mmvq_q4_K", 16, Acts::Quantized),
    (GgmlType::Q5_K, "mmvq_q5_K", 16, Acts::Quantized),
    (GgmlType::Q6_K, "mmvq_q6_K", 2, Acts::Quantized),
    (GgmlType::Q3_K, "mmvq_q3_K", 2, Acts::Quantized),
    (GgmlType::Q2_K, "mmvq_q2_K", 4, Acts::Quantized),
    (GgmlType::IQ4_XS, "mmvq_iq4_xs", 8, Acts::Quantized),
    (GgmlType::IQ4_NL, "mmvq_iq4_nl", 2, Acts::Quantized),
    (GgmlType::IQ3_S, "mmvq_iq3_s", 2, Acts::Quantized),
    (GgmlType::IQ3_XXS, "mmvq_iq3_xxs", 2, Acts::Quantized),
    (GgmlType::IQ2_S, "mmvq_iq2_s", 2, Acts::Quantized),
    (GgmlType::IQ2_XS, "mmvq_iq2_xs", 2, Acts::Quantized),
    (GgmlType::IQ2_XXS, "mmvq_iq2_xxs", 2, Acts::Quantized),
    (GgmlType::IQ1_S, "mmvq_iq1_s", 2, Acts::Quantized),
    (GgmlType::IQ1_M, "mmvq_iq1_m", 4, Acts::Quantized),
    (GgmlType::Q8_0, "mmvq_q8_0", 2, Acts::Quantized),
    (GgmlType::Q5_1, "mmvq_q5_1", 4, Acts::Quantized),
    (GgmlType::Q5_0, "mmvq_q5_0", 2, Acts::Quantized),
    (GgmlType::Q4_1, "mmvq_q4_1", 4, Acts::Quantized),
    (GgmlType::Q4_0, "mmvq_q4_0", 2, Acts::Quantized),
    (GgmlType::TQ1_0, "mmvq_tq1_0", 2, Acts::Quantized),
    (GgmlType::TQ2_0, "mmvq_tq2_0", 2, Acts::Quantized),
    (GgmlType::MXFP4, "mmvq_mxfp4", 1, Acts::Quantized),
    (GgmlType::NVFP4, "mmvq_nvfp4", 4, Acts::Quantized),
    (GgmlType::Q1_0, "mmvq_q1_0", 2, Acts::Quantized),
    (GgmlType::Q2_0, "mmvq_q2_0", 2, Acts::Quantized),
    (GgmlType::F32, "mmvf_f32", 16, Acts::Float),
    (GgmlType::F16, "mmvf_f16", 16, Acts::Float),
    (GgmlType::BF16, "mmvf_bf16", 16, Acts::Float),
];

/// Whether `matvec_exact` decodes `ty` value by value (`shaders/mmvx.glsl`): every quantized
/// weight type, as on CUDA; the floats take their kernels of `matvec`.
fn has_exact_kernel(ty: GgmlType) -> bool {
    ty.is_weight() && !matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// The codebooks of the i-quants (`IQ_TABLES`) in device memory, for kernels that decode such
/// weights (the weight kernels, the embedding gather, the n-gram rows).
pub(crate) fn upload_tables(device: &Device) -> Result<Arc<DeviceBuffer>> {
    let tables = DeviceBuffer::new(device, IQ_TABLES.len() as u64)?;
    tables.write(0, IQ_TABLES)?;
    Ok(Arc::new(tables))
}

/// The kernel of one weight type on one device.
#[derive(Debug, Clone)]
struct Weight {
    ty: GgmlType,
    /// The alignment in bytes the kernel needs of the matrix.
    align: u64,
    acts: Acts,
    /// Output rows a warp of 32 computes, and a narrower one.
    rows: (u32, u32),
    /// One pipeline, or one for each number of activation rows (1 to 8).
    functions: Vec<Arc<Lazy>>,
    /// The kernels in narrow warps for many rows: the activation rows of a launch, the output
    /// rows of a warp ([`Quantized::matmul`]).
    runs: Vec<(u32, u32, Arc<Lazy>)>,
    /// Which of `runs` the launches of [`Quantized::matmul`] take first, as measured
    /// ([`Quantized::set_run`]); past the last one: none, and each takes up to [`MAX_BATCH`] rows.
    run: Arc<AtomicUsize>,
}

/// The exact kernel of one quantized type on one device.
#[derive(Debug, Clone)]
struct Exact {
    ty: GgmlType,
    /// Output rows a warp of 32 computes, and a narrower one: kept here, since a launch that
    /// looked them up in [`IMAGES`] cost more host time than recording it (a decode step makes
    /// hundreds).
    rows: (u32, u32),
    /// One pipeline for each number of activation rows.
    functions: Vec<Arc<Lazy>>,
}

/// The kernels of this module on one device.
#[derive(Debug, Clone)]
pub(crate) struct Quantized {
    quantize_act: Function,
    types: Vec<Weight>,
    /// The exact kernels of the quantized types.
    exact: Vec<Exact>,
    /// The codebooks (`IQ_TABLES`) in device memory.
    tables: Arc<DeviceBuffer>,
}

/// The bytes that `quantize_activations` writes for `n_batch` rows of `n_in`
/// activations, [`ares_quant::act::Layout`]: the int8 values, then (from the next multiple
/// of 16 bytes) one `(scale, sum)` pair of f32 per group of 32 values, then (from the next
/// multiple of 16 bytes) the values as f32, which the kernels of the float types read.
pub(crate) fn quantized_activation_bytes(n_in: u32, n_batch: u32) -> u64 {
    ares_quant::act::Layout::of(u64::from(n_in) * u64::from(n_batch)).bytes
}

pub(crate) fn has_fast_matvec(ty: GgmlType) -> bool {
    FAST_TYPES.iter().any(|(t, ..)| *t == ty)
}

/// Only the kernels of NVFP4, whose matrices carry a factor in a file, apply one (`ARES_UNIT` in
/// the shaders).
pub(crate) fn check_factor(ty: GgmlType, factor: f32) -> Result<()> {
    if factor == 1.0 || ty == GgmlType::NVFP4 {
        return Ok(());
    }
    Err(Error::invalid(
        "weight matrix",
        format!("the kernels of {ty} apply no factor ({factor}) of a matrix"),
    ))
}

fn check_batch(n_batch: u32) -> Result<()> {
    if n_batch == 0 || n_batch > MAX_BATCH {
        return Err(Error::invalid(
            "weight kernel batch",
            format!("{n_batch} activation rows; one launch takes 1 to {MAX_BATCH}"),
        ));
    }
    Ok(())
}

pub(crate) fn check_alignment(what: &'static str, ptr: DevicePtr, align: u64) -> Result<()> {
    if !ptr.as_raw().is_multiple_of(align) {
        return Err(Error::invalid(
            what,
            format!("address {:#x} is not aligned to {align} bytes", ptr.as_raw()),
        ));
    }
    Ok(())
}

/// Where the (scale, sum) pairs of `n_rows` quantized rows of `n_in` values begin.
fn scales_at(n_in: u32, n_rows: u32) -> u64 {
    ares_quant::act::Layout::of(u64::from(n_in) * u64::from(n_rows)).pairs_at
}

impl Quantized {
    pub(crate) fn load(device: &Device) -> Result<Self> {
        let main = |image: &[u8]| Module::load(device, image)?.function("main");
        // The weight kernels are made on first use (`Lazy`), or ahead of it by `prepare`.
        let types = FAST_TYPES
            .iter()
            .map(|(ty, name, align, acts)| {
                let image = IMAGES.iter().find(|i| i.name == *name).expect("a shader per type");
                let functions = Lazy::family(device, image.forms());
                let runs = image
                    .runs
                    .iter()
                    .map(|&(n, rows, spirv)| (n, rows, Lazy::narrow_like(&functions[0], spirv)))
                    .collect();
                Weight {
                    ty: *ty,
                    align: *align,
                    acts: *acts,
                    rows: (image.rows, image.narrow_rows),
                    functions,
                    runs,
                    run: Arc::new(AtomicUsize::new(usize::MAX)),
                }
            })
            .collect();
        let exact = ares_core::ggml_type::ALL_TYPES
            .into_iter()
            .filter(|ty| has_exact_kernel(*ty))
            .map(|ty| {
                let image = shader(&format!("mmvx_{}", ty.name()))?;
                Ok(Exact {
                    ty,
                    rows: (image.rows, image.narrow_rows),
                    functions: Lazy::family(device, image.forms()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tables = upload_tables(device)?;
        Ok(Self { quantize_act: main(QUANTIZE_ACT)?, types, exact, tables })
    }

    /// Makes the decode kernels of `types` now, on all cores, so that no step pays for it.
    pub(crate) fn prepare(&self, types: &[GgmlType]) -> Result<()> {
        let wanted: Vec<&Weight> = self.types.iter().filter(|w| types.contains(&w.ty)).collect();
        let mut all: Vec<&Arc<Lazy>> = wanted.iter().flat_map(|w| w.functions.iter()).collect();
        all.extend(self.exact.iter().filter(|e| types.contains(&e.ty)).flat_map(|e| &e.functions));
        crate::module::make_all(self.tables.device(), &all)
    }

    /// The device address of the codebooks.
    pub(crate) fn tables(&self) -> DevicePtr {
        self.tables.ptr()
    }

    /// # Safety
    ///
    /// As `Kernels::quantize_activations`.
    pub(crate) unsafe fn quantize_activations(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
        grid_limit: u32,
    ) -> Result<()> {
        check_batch(n_batch)?;
        // SAFETY: the caller's guarantee is the one of the function it forwards to.
        unsafe { self.quantize_rows(stream, x, q, n_in, n_batch, grid_limit) }
    }

    /// The quantization for any number of rows.
    ///
    /// # Safety
    ///
    /// As `Kernels::quantize_activation_rows`.
    pub(crate) unsafe fn quantize_rows(
        &self,
        stream: &Stream,
        x: DevicePtr,
        q: DevicePtr,
        n_in: u32,
        n_batch: u32,
        grid_limit: u32,
    ) -> Result<()> {
        if n_batch == 0 {
            return Err(Error::invalid("activation quantization", "no rows"));
        }
        if n_in == 0 || !n_in.is_multiple_of(32) {
            return Err(Error::invalid(
                "activation quantization",
                format!("{n_in} values per row are not a whole number of groups of 32"),
            ));
        }
        check_alignment("quantized activations", q, 16)?;
        let n_values = n_in
            .checked_mul(n_batch)
            .ok_or_else(|| Error::invalid("activation quantization", "size overflows u32"))?;
        let args = Args::new().ptr(x).ptr(q).u32(n_values);
        // One invocation per 4 values, 256 to a workgroup.
        let groups = n_values.div_ceil(4).div_ceil(256);
        // SAFETY: the argument list matches quantize_act.comp; the ranges are the
        // caller's guarantee.
        unsafe {
            self.quantize_act.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args)
        }
    }

    /// # Safety
    ///
    /// As `Kernels::matvec`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matvec(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
        grid_limit: u32,
    ) -> Result<()> {
        let Some(Weight { align, acts, rows, functions, .. }) =
            self.types.iter().find(|w| w.ty == ty)
        else {
            return Err(Error::invalid(
                "weight kernel type",
                format!(
                    "{ty} has no fast weight kernel (it has one for {})",
                    FAST_TYPES.map(|(t, ..)| t.name()).join(", ")
                ),
            ));
        };
        // A float matrix has blocks of one value; its kernel reads 8 at a time.
        let block_values = if *acts == Acts::Float { 8 } else { ty.block_values() };
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::invalid(
                "weight matrix",
                format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
            ));
        }
        check_batch(n_batch)?;
        let function =
            functions[if functions.len() > 1 { n_batch as usize - 1 } else { 0 }].get()?;
        if n_out == 0 {
            return Ok(());
        }
        check_alignment("weight matrix", w.at, *align)?;
        check_factor(ty, w.factor)?;
        check_alignment("quantized activations", q, 16)?;
        let scales = q.offset(scales_at(n_in, n_batch));
        // The float kernels need no codebook, and read the f32 values behind the codes.
        let args = if *acts == Acts::Float {
            let values = ares_quant::act::Layout::of(u64::from(n_in) * u64::from(n_batch));
            Args::new().ptr(w.at).ptr(q.offset(values.values_at)).ptr(y)
        } else {
            Args::new().ptr(w.at).ptr(q).ptr(y).ptr(self.tables.ptr())
        };
        let args = args.u32(n_in).u32(n_out).u32(n_batch);
        let args = if *acts == Acts::Float { args } else { args.f32(w.factor) };
        let narrow = *acts != Acts::Float && function.warps_in_32() > 1;
        let args = if narrow { args.ptr(scales) } else { args };
        let groups = n_out.div_ceil(function.rows_per_group(MMVQ_THREADS, rows.0, rows.1));
        // SAFETY: the argument list matches the mmvq_* shaders; the ranges are the
        // caller's guarantee.
        unsafe { function.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args) }
    }

    /// Whether the decode kernels of `ty` run in warps narrower than 32 here and take some of the
    /// rows of a longer run of activations ([`Quantized::matmul`]).
    pub(crate) fn takes_runs(&self, ty: GgmlType) -> Result<bool> {
        let Some(weight) = self.types.iter().find(|w| w.ty == ty && w.acts != Acts::Float) else {
            return Ok(false);
        };
        Ok(weight.functions[0].get()?.warps_in_32() > 1)
    }

    /// The kernels [`Quantized::matmul`] of `ty` can take for many rows: the activation rows of a
    /// launch and the output rows of a warp.
    pub(crate) fn run_shapes(&self, ty: GgmlType) -> Vec<(u32, u32)> {
        let weight = self.types.iter().find(|w| w.ty == ty);
        weight.map_or(Vec::new(), |w| w.runs.iter().map(|(n, rows, _)| (*n, *rows)).collect())
    }

    /// Has [`Quantized::matmul`] of `ty` take the kernel at `run` of [`Quantized::run_shapes`]
    /// where the rows fill it, and past the last one those of a decode step alone.
    pub(crate) fn set_run(&self, ty: GgmlType, run: usize) {
        if let Some(weight) = self.types.iter().find(|w| w.ty == ty) {
            weight.run.store(run, Ordering::Relaxed);
        }
    }

    /// The product of a matrix with any number of rows whose activations are quantized as one run
    /// ([`Quantized::quantize_rows`]), in launches of up to [`MAX_BATCH`] rows that do not wait for
    /// each other. For a type that [`Quantized::takes_runs`].
    ///
    /// # Safety
    ///
    /// As `Kernels::matmul` for the int8 path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matmul(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        grid_limit: u32,
    ) -> Result<()> {
        let weight = self.types.iter().find(|t| t.ty == ty && t.acts != Acts::Float);
        let Some(Weight { align, rows, functions, runs, run, .. }) = weight else {
            return Err(Error::invalid(
                "weight kernel type",
                format!("{ty} has no weight kernel that reads quantized activations"),
            ));
        };
        if n_in == 0 || !n_in.is_multiple_of(ty.block_values()) {
            return Err(Error::invalid(
                "weight matrix",
                format!("{n_in} columns are not a whole number of {ty} blocks"),
            ));
        }
        if n_rows == 0 || n_in.checked_mul(n_rows).is_none() {
            return Err(Error::invalid(
                "prefill kernel batch",
                format!("{n_rows} rows of {n_in} values: not 1 or more, or too many"),
            ));
        }
        if n_out == 0 {
            return Ok(());
        }
        check_alignment("weight matrix", w.at, *align)?;
        check_factor(ty, w.factor)?;
        check_alignment("quantized activations", q, 16)?;
        let scales = q.offset(scales_at(n_in, n_rows));
        let chosen = runs.get(run.load(Ordering::Relaxed));
        let mut done = 0;
        while done < n_rows {
            let left = n_rows - done;
            // The chosen kernel where the rows left fill it, else the one of exactly so many.
            let (n, warp_rows, function) = match chosen.filter(|(rows, ..)| *rows <= left) {
                Some((n, warp_rows, lazy)) => (*n, *warp_rows, lazy.get()?),
                None => {
                    let n = MAX_BATCH.min(left);
                    (n, rows.1, functions[n as usize - 1].get()?)
                }
            };
            debug_assert!(function.warps_in_32() > 1, "{ty}: a wide kernel reads no run");
            if done > 0 {
                stream.next_independent();
            }
            let first = u64::from(done);
            done += n;
            let args = Args::new()
                .ptr(w.at)
                .ptr(q.offset(first * u64::from(n_in)))
                .ptr(y.offset(first * u64::from(n_out) * 4))
                .ptr(self.tables.ptr())
                .u32(n_in)
                .u32(n_out)
                .u32(n)
                .f32(w.factor)
                .ptr(scales.offset(first * u64::from(n_in / 32) * 8));
            let groups =
                n_out.div_ceil(function.rows_per_group(MMVQ_THREADS, warp_rows, warp_rows));
            // SAFETY: the argument list matches the narrow form of mmvq.glsl; the rows of the
            // launch lie in the ranges the caller guarantees.
            unsafe {
                function.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args)?;
            }
        }
        Ok(())
    }

    /// # Safety
    ///
    /// As `Kernels::matvec_exact`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matvec_exact(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: WeightPtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
        grid_limit: u32,
    ) -> Result<()> {
        if matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            // SAFETY: the float kernels read the f32 section only.
            return unsafe { self.matvec(stream, ty, w, q, y, n_in, n_out, n_batch, grid_limit) };
        }
        let Some(Exact { rows, functions, .. }) = self.exact.iter().find(|e| e.ty == ty) else {
            return Err(Error::invalid(
                "exact weight kernel type",
                format!("{ty} holds no weights"),
            ));
        };
        if n_in == 0 || !n_in.is_multiple_of(ty.block_values()) {
            return Err(Error::invalid(
                "weight matrix",
                format!("{n_in} columns are not a whole number of {ty} blocks"),
            ));
        }
        check_batch(n_batch)?;
        let function = functions[n_batch as usize - 1].get()?;
        if n_out == 0 {
            return Ok(());
        }
        check_alignment("activations", q, 16)?;
        // The decoder reads the f16 scales as 16-bit words (weight_value.glsl).
        check_alignment("weights", w.at, 2)?;
        check_factor(ty, w.factor)?;
        let values = ares_quant::act::Layout::of(u64::from(n_in) * u64::from(n_batch));
        let args = Args::new()
            .ptr(w.at)
            .ptr(q.offset(values.values_at))
            .ptr(y)
            .u32(n_in)
            .u32(n_out)
            .u32(n_batch)
            .ptr(self.tables.ptr())
            .f32(w.factor);
        let groups = n_out.div_ceil(function.rows_per_group(MMVQ_THREADS, rows.0, rows.1));
        // SAFETY: the argument list matches mmvx.glsl (mmvf.glsl's with `tables`); the ranges are the
        // caller's guarantee.
        unsafe { function.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers of the table `name` of `ares-quant`, read from its source.
    fn table(source: &str, name: &str) -> Vec<u64> {
        let start = source.find(&format!("static {name}:")).unwrap_or_else(|| panic!("{name}"));
        let body = &source[start..];
        let body = &body[body.find("= [").unwrap() + 3..];
        let body = &body[..body.find("];").unwrap()];
        body.split(|c: char| !c.is_ascii_hexdigit() && c != 'x')
            .filter(|t| t.starts_with("0x"))
            .map(|t| u64::from_str_radix(&t[2..], 16).unwrap())
            .collect()
    }

    /// The uploaded codebooks are the CPU decoder's, so a change of `tables.rs` without
    /// a run of `gen_iq_tables.py` fails here.
    #[test]
    fn the_codebooks_are_those_of_the_cpu_decoder() {
        let source = include_str!("../../quant/src/tables.rs");
        let mut at = 0usize;
        for (name, width) in [
            ("IQ2XXS_GRID", 8usize),
            ("IQ2XS_GRID", 8),
            ("IQ2S_GRID", 8),
            ("IQ1S_GRID", 2),
            ("IQ3XXS_GRID", 4),
            ("IQ3S_GRID", 4),
        ] {
            let values = table(source, name);
            for (i, v) in values.iter().enumerate() {
                let bytes = &IQ_TABLES[at + i * width..][..width];
                let mut le = [0u8; 8];
                le[..width].copy_from_slice(bytes);
                let stored = u64::from_le_bytes(le);
                if name == "IQ1S_GRID" {
                    // 2 bits per value: the value + 1 (the bytes are -1, 0, 1).
                    for j in 0..8 {
                        let byte = (*v >> (8 * j)) as u8 as i8;
                        assert_eq!(
                            i64::from(byte) + 1,
                            ((stored >> (2 * j)) & 3) as i64,
                            "{name}[{i}][{j}]"
                        );
                    }
                } else {
                    assert_eq!(stored, *v, "{name}[{i}]");
                }
            }
            at = (at + values.len() * width).next_multiple_of(16);
        }
        assert_eq!(at, IQ_TABLES.len());
        // The offsets the shaders use.
        let glsl = include_str!("../shaders/iq_tables.glsl");
        assert!(glsl.contains("TBL_IQ2XS = 2048;") && glsl.contains("TBL_IQ3S = 19456;"));
    }

    #[test]
    fn the_activation_format_has_the_size_of_the_cuda_one() {
        // values rounded up to 16, then 8 bytes per group of 32, rounded up to 16, then the
        // values as f32.
        assert_eq!(quantized_activation_bytes(32, 1), 48 + 32 * 4);
        assert_eq!(quantized_activation_bytes(256, 3), 768 + 24 * 8 + 768 * 4);
        assert_eq!(quantized_activation_bytes(5120, 8), 40960 + 1280 * 8 + 40960 * 4);
        // 96 values: 96 is a multiple of 16; the pairs start at 96 and end at 120.
        assert_eq!(quantized_activation_bytes(96, 1), 128 + 96 * 4);
    }

    #[test]
    fn the_types_are_those_of_the_cuda_layer() {
        let names: Vec<&str> = FAST_TYPES.iter().map(|(t, ..)| t.name()).collect();
        assert_eq!(names.len(), 28);
        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q3_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL,
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::Q8_0,
        ] {
            assert!(has_fast_matvec(ty), "{ty}");
        }
        assert!(!has_fast_matvec(GgmlType::F64));
        assert!(!has_fast_matvec(GgmlType::Q8_K));
        // The widest load of each type fits the block geometry the kernel assumes.
        for (ty, _, align, acts) in FAST_TYPES {
            let block = u64::from(ty.block_bytes());
            assert!(align <= 16 && (acts == Acts::Float || block % align == 0), "{ty}");
        }
        // Every weight type of a GGUF file that is not an integer or f64.
        for ty in ares_core::ggml_type::ALL_TYPES {
            assert_eq!(has_fast_matvec(ty), ty.is_weight(), "{ty}");
        }
    }

    /// On a device without narrow warps every kernel of a type is made once, even where its
    /// family is made on all cores.
    #[test]
    fn the_kernels_of_a_type_are_each_made_once() {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return;
        }
        for ordinal in crate::test_devices().expect("the Vulkan loader") {
            let device = Device::open(ordinal).expect("open device");
            if !device.physical().narrow_widths.is_empty() {
                continue;
            }
            let quantized = Quantized::load(&device).expect("load weight kernels");
            let covered: usize = quantized
                .types
                .iter()
                .filter(|w| w.ty == GgmlType::Q4_K)
                .map(|w| w.functions.len())
                .sum::<usize>()
                + quantized
                    .exact
                    .iter()
                    .filter(|e| e.ty == GgmlType::Q4_K)
                    .map(|e| e.functions.len())
                    .sum::<usize>();
            let (before, _) = device.pipelines_made();
            quantized.prepare(&[GgmlType::Q4_K]).expect("prepare weight kernels");
            let (after, _) = device.pipelines_made();
            assert_eq!(
                after - before,
                covered as u64,
                "{}: pipelines made for Q4_K",
                device.info().name
            );
        }
    }

    /// `matvec_exact` has a kernel for every quantized weight type (built by build.rs), one for
    /// each number of activation rows, as CUDA's: the floats take `matvec`'s.
    #[test]
    fn every_quantized_type_has_an_exact_kernel() {
        let mut quantized = 0;
        for ty in ares_core::ggml_type::ALL_TYPES {
            let image = variants(&format!("mmvx_{}", ty.name()));
            assert_eq!(image.is_ok(), has_exact_kernel(ty), "{ty}");
            if let Ok(variants) = image {
                assert_eq!(variants.len(), MAX_BATCH as usize, "{ty}");
                quantized += 1;
            }
        }
        assert_eq!(quantized, 25);
    }
}
