//! The prefill weight kernels: a quantized matrix times many rows of activations on the
//! tensor cores (`VK_KHR_cooperative_matrix`), for a matrix in the file's layout. The
//! counterpart of the CUDA layer's `PrefillPath`, `Kernels::prepare_prefill_activations` and
//! `Kernels::matmul`. (The kernels over the device layouts are in `kernels/layout.rs`.)
//!
//! Three ways to compute the product, chosen by the caller (see [`PrefillPath`]) and, for
//! the common case, by [`Precision`] and what the device does fastest:
//!
//! - int8: integer products of the weight codes with activations quantized to int8 (the
//!   decode kernels' format, `quantize_act.comp`), scaled per sub-block in f32;
//! - f16: weights decoded to f16, f16 activations, f32 accumulation;
//! - f16 with f16 accumulation, flushed to f32 every 64 values of K.
//!
//! `shaders/mm_q4_K.comp` is the int8 kernel, `shaders/mm_f16_core.glsl` with a decoder per
//! type (`mmd_<type>.glsl`) the f16 ones.
//!
//! A device without cooperative matrices (Intel's integrated GPUs, AMD before RDNA3, older
//! NVIDIA cards) runs the f16 paths on tiles in shared memory instead (`mm_tf_<type>` and
//! `mm_th_<type>`, `shaders/mm_tile_core.glsl`, the products of llama.cpp's `mul_mm.comp` without
//! cooperative matrices, with the same decoders and the same activations). A device with both
//! takes the faster family, by a measurement when the kernels are loaded ([`PrefillFamily`]).

use ares_core::GgmlType;

use std::sync::Arc;

use crate::device::{ComponentType, Device};
use crate::error::{Error, Result};
use crate::gate::MatrixGate;
use crate::instance::Physical;
use crate::memory::{DeviceBuffer, DevicePtr, WeightPtr};
use crate::module::{Args, Function, Lazy, Module};
use crate::stream::{Event, Stream};
use crate::weights::{check_alignment, image, quantized_activation_bytes};

mod check;

pub use check::Outcome;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &[u8]
    };
}

static MM_Q4_K: &[u8] = spv!("mm_q4_K");

/// The types with an f16 prefill kernel for the file's layout (`mm_{f,h}_<name>.comp`), the
/// shader name, and the alignment in bytes the decoder needs of the matrix (its widest
/// load). The decoder of a type is `shaders/mmd_<name>.glsl`; adding a type is writing one.
pub(crate) const GENERIC: [(GgmlType, &str, u64); 28] = [
    (GgmlType::Q4_K, "q4_K", 16),
    (GgmlType::Q5_K, "q5_K", 16),
    (GgmlType::Q6_K, "q6_K", 2),
    (GgmlType::Q3_K, "q3_K", 2),
    (GgmlType::Q2_K, "q2_K", 4),
    (GgmlType::Q8_0, "q8_0", 2),
    (GgmlType::Q4_0, "q4_0", 2),
    (GgmlType::Q4_1, "q4_1", 4),
    (GgmlType::Q5_0, "q5_0", 2),
    (GgmlType::Q5_1, "q5_1", 4),
    (GgmlType::F32, "f32", 16),
    (GgmlType::F16, "f16", 16),
    (GgmlType::BF16, "bf16", 16),
    (GgmlType::IQ4_NL, "iq4_nl", 2),
    (GgmlType::IQ4_XS, "iq4_xs", 8),
    (GgmlType::MXFP4, "mxfp4", 1),
    (GgmlType::NVFP4, "nvfp4", 4),
    (GgmlType::Q2_0, "q2_0", 2),
    (GgmlType::Q1_0, "q1_0", 2),
    (GgmlType::TQ2_0, "tq2_0", 2),
    (GgmlType::TQ1_0, "tq1_0", 2),
    (GgmlType::IQ2_XXS, "iq2_xxs", 2),
    (GgmlType::IQ2_XS, "iq2_xs", 2),
    (GgmlType::IQ2_S, "iq2_s", 2),
    (GgmlType::IQ3_XXS, "iq3_xxs", 2),
    (GgmlType::IQ3_S, "iq3_s", 2),
    (GgmlType::IQ1_S, "iq1_s", 2),
    (GgmlType::IQ1_M, "iq1_m", 4),
];
static CONVERT_F16: &[u8] = spv!("convert_act_f16");

/// The weight rows and activation rows one workgroup of the prefill kernels computes.
const TILE: u32 = 64;

/// The shared memory a workgroup of the tile kernels without cooperative matrices takes
/// (`shaders/mm_tile_head.glsl`): two stages of two tiles of 64 rows of 36 words, and the
/// table of the types whose codes index 16 values (`MD_TABLE16` in `mmd_common.glsl`).
const TILE_SHARED_BYTES: u32 = 2 * 2 * TILE * 36 * 4 + 16 * 32 * 4;

/// Which kernels compute the f16 paths of a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillKernels {
    /// On cooperative matrices (`mm_{f,h}_<type>.comp`): [`PrefillPath::F16`] and
    /// [`PrefillPath::F16Flush`].
    Cooperative,
    /// On tiles in shared memory, which every invocation multiplies with fused multiply-adds,
    /// in f32 or in pairs of f16 (`mm_tf_<type>` and `mm_th_<type>`,
    /// `shaders/mm_tile_core.glsl`): [`PrefillPath::F16`], and [`PrefillPath::F16Flush`] where
    /// the device keeps f16 values below the normal range (`shaderDenormPreserveFloat16`).
    Tiles,
}

/// Which kernels serve the f16 paths of a device and how they were chosen, for the load log.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillFamily {
    pub kernels: PrefillKernels,
    /// On a device that has both families: the probe product of each with f32 accumulation (a
    /// Q4_K matrix of [`PROBE_OUT`] x [`PROBE_IN`] times [`PROBE_ROWS`] rows, the best of three
    /// runs) in ms, on cooperative matrices and on tiles. `None` where the device has one family (or the
    /// probe failed, and the cooperative matrices were kept).
    pub probe_ms: Option<[f32; 2]>,
    /// On tiles: the probe product with f32 and with f16 accumulation in ms, which decided
    /// whether `Precision::Fast` takes [`PrefillPath::F16`] (the first within a third of the
    /// second) or [`PrefillPath::F16Flush`]. `None` on cooperative matrices (their rates are
    /// measured apart), where the tiles cannot sum in f16 (the device flushes small f16 values
    /// to zero) or where the probe failed: f32 accumulation then serves.
    pub accumulation_ms: Option<[f32; 2]>,
    /// Whether the device has cooperative matrices the prefill kernels use (of f16, or of
    /// int8 only), whichever family serves the f16 paths.
    pub matrix_units: bool,
    /// On a device with cooperative matrices of f16: whether they add f16 products into f32 as
    /// fast as into f16 (`coop_rate_*.comp`, measured at load whichever family serves the f16
    /// paths). The kernels over the device layouts run on them and take their shapes by it.
    pub matrix_full_rate: Option<bool>,
    /// Whether the cooperative matrices were checked against the host at load, and what the
    /// check found.
    pub matrix_check: MatrixCheck,
}

/// The load's check of a device's cooperative matrices against the host
/// ([`MatrixGate::Checked`]): a known problem on each path the device has, which a path that
/// is wrong on is not used for.
#[derive(Clone, Debug, PartialEq)]
pub enum MatrixCheck {
    /// No check ran: the device has no matrices the prefill kernels use, or its driver and
    /// architecture are ones the kernels were tested on.
    NotChecked,
    /// The check ran: each path's outcome, where the device has the path.
    Checked {
        /// The f16 kernels with f32 and with f16 sums, together.
        f16: Option<Outcome>,
        /// The int8 kernel.
        int8: Option<Outcome>,
        /// Whether the device can run the tiles in shared memory, which serve a path whose
        /// matrices failed.
        tiles: bool,
        /// Why a check could not run (a launch or a read failed), where one did not: that
        /// path counts as failed, and the log says why.
        error: Option<String>,
    },
}

/// The shape of the probe that chooses between the two families: about the matrices of a small
/// model, at a prompt's rows.
pub const PROBE_OUT: u32 = 1024;
pub const PROBE_IN: u32 = 4096;
pub const PROBE_ROWS: u32 = 256;

/// Why a device cannot run the tile kernels without cooperative matrices, if it cannot: they
/// decode the weights to f16 (`shaderFloat16`) and keep their tiles in [`TILE_SHARED_BYTES`] of
/// shared memory. (They need the quantized weight kernels' features too, as all prefill
/// kernels do, and nothing of the subgroups: they run at any width.)
pub(crate) fn tiles_unsupported(physical: &Physical) -> Option<String> {
    if !physical.shader_float16 {
        Some("it lacks shaderFloat16, in which the tile kernels decode the weights".into())
    } else if physical.max_shared_memory < TILE_SHARED_BYTES {
        Some(format!(
            "its workgroups have {} bytes of shared memory, the tile kernels need {TILE_SHARED_BYTES}",
            physical.max_shared_memory
        ))
    } else {
        None
    }
}

/// The path of `precision` on a device whose prefill kernels have the f16 paths (`f16`, on
/// either family) and the int8 path on cooperative matrices (`int8`); `f16_matrices` says
/// whether the device has cooperative matrices of f16, and `full_rate` whether f32 accumulation
/// is about as fast as f16 accumulation in the family that serves the f16 paths. `None` without
/// either path.
///
/// A device whose cooperative matrices multiply int8 but not f16 keeps the int8 path for
/// [`Precision::Fast`], as it had before the tiles: the matrix units against the tiles' fused
/// multiply-adds, not measured against each other (no such device has run).
pub(crate) fn path_for(
    precision: Precision,
    f16: bool,
    int8: bool,
    f16_matrices: bool,
    full_rate: bool,
) -> Option<PrefillPath> {
    Some(match precision {
        _ if !f16 && !int8 => return None,
        _ if !f16 => PrefillPath::Int8,
        Precision::Exact => PrefillPath::F16,
        Precision::Fast if int8 && !f16_matrices => PrefillPath::Int8,
        Precision::Fast if full_rate => PrefillPath::F16,
        Precision::Fast => PrefillPath::F16Flush,
    })
}

/// Whether the device has cooperative matrices the prefill kernels can use: some shape, and
/// subgroups of 32 for their pipelines.
fn has_cooperative(device: &Device) -> bool {
    !device.info().cooperative_matrix.is_empty() && device.physical().runs_32
}

/// How the prefill family reads its activations and which of its kernels it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPath {
    /// Integer products of the weights' codes with activations quantized to int8
    /// ([`crate::Kernels::quantize_activation_rows`]'s format, the decode kernels' too):
    /// the arithmetic of the decode kernels on the tensor cores.
    Int8,
    /// f16 products over the dequantized weights and f16 activations with f32
    /// accumulation: the direct product, which rounds nothing but the f16 inputs.
    F16,
    /// The f16 path with f16 accumulation, flushed to f32 after every 64 values of K: the
    /// same tiles and activations as [`PrefillPath::F16`], at the rate GeForce cards give
    /// f16 accumulation (twice that of f32 accumulation). The activations are divided per
    /// row by a power of two so that the largest is below 1, so a partial sum of 64
    /// products cannot overflow.
    F16Flush,
}

/// What a caller wants of the prefill product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The direct f16 product with f32 accumulation, on every device.
    Exact,
    /// The fastest kernel whose error is no worse than the decode kernels' (about 1 %
    /// rms): on a device that runs f16 products with f32 accumulation as fast as with f16
    /// accumulation that is [`PrefillPath::F16`], else the fastest of the others.
    Fast,
}

/// The f16 kernels of one type for the file's layout: the type, the alignment its decoder
/// needs, the kernel with f32 accumulation and (on cooperative matrices) the one with flushed
/// f16 accumulation.
type Generic = (GgmlType, u64, Arc<Lazy>, Option<Arc<Lazy>>);

/// The prefill kernels on one device.
#[derive(Debug, Clone)]
pub(crate) struct Prefill {
    int8: Vec<(GgmlType, Function)>,
    convert_f16: Option<Function>,
    /// The f16 kernels for the file's layout.
    generic: Vec<Generic>,
    /// Which kernels those are.
    family: PrefillFamily,
    /// The codebooks of the i-quants (`weights::Quantized::tables`).
    tables: DevicePtr,
    /// Whether the family that serves the f16 paths runs f16 products with f32 accumulation
    /// about as fast as with f16 accumulation (measured when the kernels are loaded: GeForce
    /// cards halve the rate of f32 accumulation on the tensor cores; on tiles the probe product
    /// with each). The rate of the cooperative matrices alone is `family.matrix_full_rate`.
    full_rate: bool,
    /// Whether the elements of a cooperative matrix of use A are held in the order of an
    /// `mma` fragment (checked when the kernels are loaded), so that a kernel can build the
    /// operand from the weights in registers.
    register_operand: bool,
    /// Why the cooperative matrices were not used, when the load's check found them wrong
    /// ([`MatrixCheck`]); `None` where they were not checked or passed.
    matrix_failure: Option<String>,
    /// Whether the device has cooperative matrices of f16 that the load trusts (their shapes
    /// are there and the check, where the device is one that is checked, passed), whichever
    /// family serves the f16 paths.
    f16_matrices: bool,
}

/// Whether the device has a cooperative matrix of the given shape and types.
pub(crate) fn has_shape(
    device: &Device,
    shape: (u32, u32, u32),
    a: ComponentType,
    b: ComponentType,
    c: ComponentType,
) -> bool {
    device
        .info()
        .cooperative_matrix
        .iter()
        .any(|p| (p.m, p.n, p.k) == shape && p.a == a && p.b == b && p.c == c && p.result == c)
}

impl Prefill {
    /// Whether the device has prefill kernels of either family (given the quantized weight
    /// kernels, which the caller checks).
    pub(crate) fn runs_on(device: &Device) -> bool {
        has_cooperative(device) || tiles_unsupported(device.physical()).is_none()
    }

    pub(crate) fn load(device: &Device, tables: DevicePtr) -> Result<Self> {
        let cooperative = has_cooperative(device);
        let main = |image: &[u8]| Module::load_32(device, image)?.function("main");
        // The int8 kernel multiplies int8 matrices of 16 x 32 by 32 x 16 into int32.
        let int8_shape = cooperative
            && has_shape(
                device,
                (16, 16, 32),
                ComponentType::I8,
                ComponentType::I8,
                ComponentType::I32,
            );
        // The f16 kernels multiply f16 matrices of 16 x 16 by 16 x 16 into f16 or f32.
        let f16_shape = cooperative
            && has_shape(
                device,
                (16, 16, 16),
                ComponentType::F16,
                ComponentType::F16,
                ComponentType::F16,
            )
            && has_shape(
                device,
                (16, 16, 16),
                ComponentType::F16,
                ComponentType::F16,
                ComponentType::F32,
            );
        let tiles = tiles_unsupported(device.physical()).is_none();
        // The kernels of the probes are made first, and kept for the model: a pipeline is made
        // once, when it first runs.
        let mut made: Vec<(String, Arc<Lazy>)> = Vec::new();
        let mut lazy = |name: String| -> Result<Arc<Lazy>> {
            if let Some((_, kept)) = made.iter().find(|(n, _)| *n == name) {
                return Ok(kept.clone());
            }
            let image = image(&name)?;
            // The tile kernels use no subgroup operation; their speed is in the registers a
            // lane has (8 x 4 sums), which a compiler that picks a width per pipeline (Intel's)
            // gives a narrower subgroup more of: on an Arrow Lake iGPU (Mesa's ANV) the probe
            // took 210 ms at the engine's required 32 and 19 ms at the 8 its compiler picks,
            // with no register spilled.
            let made_now = if name.starts_with("mm_t") {
                Lazy::new_any(device, image)
            } else {
                Lazy::new_32(device, image)
            };
            made.push((name, made_now.clone()));
            Ok(made_now)
        };
        // Where the driver and architecture are not known to compute the matrices right, one
        // known problem runs on each path first, and a path that is wrong is not used
        // (`check.rs`). A check that cannot run counts as wrong.
        let checked = matches!(device.physical().matrix_gate, MatrixGate::Checked(_));
        let (mut int8_product, mut f16_product) = (int8_shape, f16_shape);
        let mut int8 = Vec::new();
        let mut convert_32 = None;
        let mut outcomes = (None, None);
        let mut error = None;
        if checked {
            let run = check::Run { device, tables };
            // A check that cannot run counts as failed, and its error is kept for the log. A
            // lost device is no such failure: the matrix kernel may be what lost it, and the
            // load ends with that error, not later at an unrelated call.
            let mut failed = |what: &str, e: crate::error::Error| -> Result<Outcome> {
                if e.is_device_lost() {
                    return Err(e);
                }
                error.get_or_insert(format!("{what}: {e}"));
                Ok(Outcome::FAILED)
            };
            if f16_shape {
                let convert = main(CONVERT_F16)?;
                let (exact, flush) = (lazy("mm_f_q4_K".into())?, lazy("mm_h_q4_K".into())?);
                let outcome = check::check_f16(&run, &convert, &exact, &flush)
                    .or_else(|e| failed("the f16 check", e))?;
                f16_product = outcome.passed;
                convert_32 = f16_product.then_some(convert);
                outcomes.0 = Some(outcome);
            }
            if int8_shape {
                let function = main(MM_Q4_K)?;
                let outcome =
                    check::check_int8(&run, &function).or_else(|e| failed("the int8 check", e))?;
                int8_product = outcome.passed;
                if int8_product {
                    int8 = vec![(GgmlType::Q4_K, function)];
                }
                outcomes.1 = Some(outcome);
            }
        } else if int8_product {
            int8 = vec![(GgmlType::Q4_K, main(MM_Q4_K)?)];
        }
        let matrix_check = if checked {
            MatrixCheck::Checked { f16: outcomes.0, int8: outcomes.1, tiles, error: error.clone() }
        } else {
            MatrixCheck::NotChecked
        };
        let matrix_failure = check::failure_text(outcomes.0, outcomes.1, error.as_deref());
        // The conversion takes any width of 32 or more, which the quantized kernels ensure.
        let convert_f16 = match (f16_product, tiles) {
            (true, _) => Some(match convert_32 {
                Some(convert) => convert,
                None => main(CONVERT_F16)?,
            }),
            (false, true) => Some(Module::load(device, CONVERT_F16)?.function("main")?),
            (false, false) => None,
        };
        // Where the device has both families, the faster at f32 accumulation serves.
        let mut family = match (f16_product, tiles) {
            (true, true) => {
                let probe = [lazy("mm_f_q4_K".into())?, lazy("mm_tf_q4_K".into())?];
                match measure_probe(device, &probe, tables) {
                    Ok(ms) => PrefillFamily {
                        kernels: if ms[1] < ms[0] {
                            PrefillKernels::Tiles
                        } else {
                            PrefillKernels::Cooperative
                        },
                        probe_ms: Some([ms[0], ms[1]]),
                        accumulation_ms: None,
                        matrix_units: true,
                        matrix_full_rate: None,
                        matrix_check,
                    },
                    // A probe that cannot run keeps the matrices where they are trusted; where
                    // they were only checked, the tiles serve: speed was not shown for them.
                    Err(_) => PrefillFamily {
                        kernels: if checked {
                            PrefillKernels::Tiles
                        } else {
                            PrefillKernels::Cooperative
                        },
                        probe_ms: None,
                        accumulation_ms: None,
                        matrix_units: true,
                        matrix_full_rate: None,
                        matrix_check,
                    },
                }
            }
            (true, false) => PrefillFamily {
                kernels: PrefillKernels::Cooperative,
                probe_ms: None,
                accumulation_ms: None,
                matrix_units: true,
                matrix_full_rate: None,
                matrix_check,
            },
            _ => PrefillFamily {
                kernels: PrefillKernels::Tiles,
                probe_ms: None,
                accumulation_ms: None,
                matrix_units: int8_product,
                matrix_full_rate: None,
                matrix_check,
            },
        };
        // The tiles sum in f16 only where small products are kept (`mm_tile_head.glsl`).
        let tiles_in_f16 = device.physical().denorm_preserve_f16;
        // Whether f32 accumulation is about as fast as f16 accumulation: on cooperative
        // matrices by their rates (`coop_rate_*.comp`), measured wherever the device has them
        // (the kernels over the device layouts run on them even where the tiles serve the file's
        // layout), on tiles by the probe product with each.
        family.matrix_full_rate = f16_product.then(|| measure_full_rate(device).unwrap_or(false));
        let full_rate = match family.kernels {
            _ if !f16_product && !tiles => false,
            PrefillKernels::Cooperative => family.matrix_full_rate.unwrap_or(false),
            PrefillKernels::Tiles if !tiles_in_f16 => true,
            PrefillKernels::Tiles => {
                let probe = [lazy("mm_tf_q4_K".into())?, lazy("mm_th_q4_K".into())?];
                family.accumulation_ms = measure_probe(device, &probe, tables).ok();
                family.accumulation_ms.is_none_or(|ms| ms[0] < ms[1] * 1.3)
            }
        };
        let generic = if f16_product || tiles {
            let (exact, flush) = match family.kernels {
                PrefillKernels::Cooperative => ("mm_f", "mm_h"),
                PrefillKernels::Tiles => ("mm_tf", "mm_th"),
            };
            let with_flush = family.kernels == PrefillKernels::Cooperative || tiles_in_f16;
            GENERIC
                .iter()
                .map(|(ty, name, align)| {
                    let flush = match with_flush {
                        true => Some(lazy(format!("{flush}_{name}"))?),
                        false => None,
                    };
                    Ok((*ty, *align, lazy(format!("{exact}_{name}"))?, flush))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let register_operand = f16_product && check_register_operand(device).unwrap_or(false);
        Ok(Self {
            int8,
            convert_f16,
            generic,
            family,
            tables,
            full_rate,
            register_operand,
            matrix_failure,
            f16_matrices: f16_product,
        })
    }

    /// Whether the device has cooperative matrices of f16 that the load trusts, whichever
    /// family serves the f16 paths ([`Kernels::f16_matrices`]).
    pub(crate) fn f16_matrices(&self) -> bool {
        self.f16_matrices
    }

    /// Which kernels serve the f16 paths, and how they were chosen.
    pub(crate) fn family(&self) -> PrefillFamily {
        self.family.clone()
    }

    /// Makes the f16 prefill kernels of `types` now, on all cores.
    pub(crate) fn prepare(&self, types: &[GgmlType]) -> Result<()> {
        let all: Vec<&Arc<Lazy>> = self
            .generic
            .iter()
            .filter(|(ty, ..)| types.contains(ty))
            .flat_map(|(_, _, exact, flush)| std::iter::once(exact).chain(flush))
            .collect();
        let Some(first) = all.first().copied() else { return Ok(()) };
        crate::module::make_all(first.device(), &all)
    }

    /// Whether f16 products run as fast with f32 accumulation as with f16 accumulation.
    pub(crate) fn full_rate(&self) -> bool {
        self.full_rate
    }

    /// Whether the cooperative matrices of f16 run f16 products with f32 accumulation as fast
    /// as with f16 accumulation (`PrefillFamily::matrix_full_rate`; false without them): the
    /// rate the kernels over the device layouts take their shapes by.
    pub(crate) fn matrix_full_rate(&self) -> bool {
        self.family.matrix_full_rate.unwrap_or(false)
    }

    /// The path of `precision` on this device (see [`path_for`]).
    pub(crate) fn path(&self, precision: Precision) -> Option<PrefillPath> {
        path_for(
            precision,
            self.has_path(PrefillPath::F16),
            self.has_path(PrefillPath::Int8),
            self.family.matrix_full_rate.is_some(),
            self.full_rate,
        )
    }

    /// Whether the matrix operand can be built from registers (see `register_operand`).
    pub(crate) fn register_operand(&self) -> bool {
        self.register_operand
    }

    /// Whether a prefill path is available on this device.
    pub(crate) fn has_path(&self, path: PrefillPath) -> bool {
        match path {
            PrefillPath::Int8 => !self.int8.is_empty(),
            PrefillPath::F16 => self.convert_f16.is_some() && !self.generic.is_empty(),
            PrefillPath::F16Flush => {
                self.convert_f16.is_some() && self.generic.iter().any(|(.., f)| f.is_some())
            }
        }
    }

    /// Whether the kernel of `ty` on `path` is loaded.
    pub(crate) fn has_matmul(&self, ty: GgmlType, path: PrefillPath) -> bool {
        match path {
            PrefillPath::Int8 => self.int8.iter().any(|(t, _)| *t == ty),
            PrefillPath::F16 => self.generic.iter().any(|(t, ..)| *t == ty),
            PrefillPath::F16Flush => self.generic.iter().any(|(t, .., f)| *t == ty && f.is_some()),
        }
    }

    /// The bytes of `prepare_activations` for the path.
    pub(crate) fn activation_bytes(path: PrefillPath, n_in: u32, n_rows: u32) -> u64 {
        match path {
            PrefillPath::Int8 => quantized_activation_bytes(n_in, n_rows),
            PrefillPath::F16 | PrefillPath::F16Flush => {
                let values = u64::from(n_in) * u64::from(n_rows) * 2;
                // The f16 values, then at the next multiple of 16 bytes one f32 per row.
                values.next_multiple_of(16) + 4 * u64::from(n_rows)
            }
        }
    }

    /// Converts `n_rows` rows of f32 activations to the f16 format of the f16 paths.
    ///
    /// # Safety
    ///
    /// As `Kernels::prepare_prefill_activations`.
    pub(crate) unsafe fn convert_f16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
        grid_limit: u32,
    ) -> Result<()> {
        let Some(function) = &self.convert_f16 else {
            return Err(Error::Unsupported {
                device: stream.device().info().name.clone(),
                reason: match &self.matrix_failure {
                    Some(why) => format!(
                        "its cooperative matrices failed the load's check against the host \
                         ({why}), and the tile kernels cannot run: they need f16 arithmetic \
                         and shared memory"
                    ),
                    None => "the f16 prefill kernels need cooperative matrices of f16, or f16 \
                             arithmetic and shared memory for their tiles"
                        .into(),
                },
            });
        };
        if n_in == 0 || !n_in.is_multiple_of(32) || n_rows == 0 {
            return Err(Error::invalid(
                "prefill activations",
                format!(
                    "{n_rows} rows of {n_in} values: rows must be a whole number of groups of 32 and not empty"
                ),
            ));
        }
        n_in.checked_mul(n_rows)
            .ok_or_else(|| Error::invalid("prefill activations", "size overflows u32"))?;
        check_alignment("prefill activations", out, 16)?;
        let args = Args::new().ptr(x).ptr(out).u32(n_in).u32(n_rows);
        // SAFETY: the argument list matches convert_act_f16.comp; the ranges are the caller's
        // guarantee.
        unsafe { function.launch(stream, crate::kernels::grid_1d(n_rows, grid_limit), args) }
    }

    /// # Safety
    ///
    /// As `Kernels::matmul`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matmul(
        &self,
        stream: &Stream,
        ty: GgmlType,
        path: PrefillPath,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        grid_limit: u32,
    ) -> Result<()> {
        crate::weights::check_factor(ty, w.factor)?;
        let (exact, flush) = match self.generic.iter().find(|(t, ..)| *t == ty) {
            Some((_, align, exact, flush)) => {
                if path == PrefillPath::Int8 {
                    // SAFETY: the caller's guarantee is the one of the function it forwards to.
                    return unsafe {
                        self.matmul_int8(stream, ty, w.at, act, y, n_in, n_out, n_rows, grid_limit)
                    };
                }
                check_alignment("weight matrix", w.at, *align)?;
                (exact, flush)
            }
            None if path == PrefillPath::Int8 => {
                // SAFETY: as above.
                return unsafe {
                    self.matmul_int8(stream, ty, w.at, act, y, n_in, n_out, n_rows, grid_limit)
                };
            }
            None => {
                return Err(Error::invalid(
                    "prefill kernel type",
                    format!(
                        "{ty} has no f16 prefill kernel here (it has one for {})",
                        GENERIC.map(|(t, ..)| t.name()).join(", ")
                    ),
                ));
            }
        };
        let function = match (path, flush) {
            (PrefillPath::F16, _) => exact.get()?,
            (_, Some(flush)) => flush.get()?,
            (_, None) => {
                return Err(Error::invalid(
                    "prefill path",
                    "f16 accumulation on tiles needs f16 values below the normal range kept \
                     (shaderDenormPreserveFloat16), which this device does not do",
                ));
            }
        };
        let block_values = ty.block_values().max(64);
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::invalid(
                "weight matrix",
                format!(
                    "{n_in} columns are not a whole number of {ty} blocks and steps of 64 values"
                ),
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
        check_alignment("prepared activations", act, 16)?;
        let n_wt = n_out.div_ceil(TILE);
        let n_bt = n_rows.div_ceil(TILE);
        let group = group_of(n_in, n_bt);
        let groups = u32::try_from(u64::from(n_wt) * u64::from(n_bt)).map_err(|_| {
            Error::invalid(
                "prefill kernel batch",
                format!("{n_out} x {n_rows} needs too many workgroups"),
            )
        })?;
        let args = Args::new()
            .ptr(w.at)
            .ptr(act)
            .ptr(y)
            .ptr(self.tables)
            .u32(n_in)
            .u32(n_out)
            .u32(n_rows)
            .u32(group)
            .f32(w.factor);
        // SAFETY: the argument list matches mm_{f,h}_<type>.comp; the ranges are the caller's.
        unsafe { function.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args) }
    }

    /// # Safety
    ///
    /// As `Kernels::matmul` for the int8 path.
    #[allow(clippy::too_many_arguments)]
    unsafe fn matmul_int8(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
        grid_limit: u32,
    ) -> Result<()> {
        let Some((_, function)) = self.int8.iter().find(|(t, _)| *t == ty) else {
            let have: Vec<&str> = self.int8.iter().map(|(t, _)| t.name()).collect();
            return Err(Error::invalid(
                "prefill kernel type",
                format!(
                    "{ty} has no tensor-core kernel on this device (it has one for {})",
                    if have.is_empty() { "no type".to_owned() } else { have.join(", ") }
                ),
            ));
        };
        let block_values = ty.block_values();
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(Error::invalid(
                "weight matrix",
                format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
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
        check_alignment("weight matrix", w, 16)?;
        check_alignment("quantized activations", q, 16)?;
        let args = Args::new().ptr(w).ptr(q).ptr(y).u32(n_in).u32(n_out).u32(n_rows);
        let groups = u64::from(n_out.div_ceil(TILE)) * u64::from(n_rows.div_ceil(TILE));
        let groups = u32::try_from(groups).map_err(|_| {
            Error::invalid(
                "prefill kernel batch",
                format!("{n_out} x {n_rows} needs too many workgroups"),
            )
        })?;
        // SAFETY: the argument list matches mm_q4_K.comp; the ranges are the caller's guarantee.
        unsafe { function.launch(stream, crate::kernels::grid_1d(groups, grid_limit), args) }
    }
}

/// Whether a cooperative matrix of use A (f16, 16 x 16) holds its elements in the order of an
/// `mma` m16n8k16 A fragment, which `coop_layout_check.comp` finds out by setting them in
/// that order and multiplying by the identity.
fn check_register_operand(device: &Device) -> Result<bool> {
    let stream = Stream::new(device)?;
    let out = DeviceBuffer::new(device, 256 * 4)?;
    let function = Module::load_32(device, image("coop_layout_check")?)?.function("main")?;
    // SAFETY: `out` holds the 256 floats the kernel writes.
    unsafe { function.launch(&stream, [1, 1, 1], Args::new().ptr(out.ptr()))? };
    stream.synchronize()?;
    let mut bytes = [0u8; 256 * 4];
    out.read(0, &mut bytes)?;
    Ok((0..256).all(|i| {
        f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
            == i as f32
    }))
}

/// Times a loop of f16 products on the tensor cores (`coop_rate_*.comp`, the same loop
/// `vk_coop_rate` times) with f16 and with f32 accumulation, and says whether the second is
/// within a third of the speed of the first. A warm-up of a few milliseconds lets the clocks
/// of an idle card rise first; then the two alternate and the best of each counts. About 40
/// ms at load.
fn measure_full_rate(device: &Device) -> Result<bool> {
    let stream = Stream::new(device)?;
    let sink = DeviceBuffer::new(device, 1 << 20)?;
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    let half = Module::load_32(device, image("coop_rate_f16f16_16x16x16")?)?.function("main")?;
    let single = Module::load_32(device, image("coop_rate_f16f32_16x16x16")?)?.function("main")?;
    let (groups, iterations) = (2048u32, 512u32);
    let run = |function: &Function| -> Result<f64> {
        let args = Args::new().ptr(sink.ptr()).u32(iterations);
        start.record(&stream)?;
        // SAFETY: the sink is 1 MiB and the kernel writes to it only for a count of
        // iterations that never occurs.
        unsafe { function.launch(&stream, [groups, 1, 1], args)? };
        end.record(&stream)?;
        end.synchronize()?;
        Ok(f64::from(end.elapsed_ms_since(&start)?))
    };
    for _ in 0..4 {
        run(&single)?;
    }
    let (mut best_half, mut best_single) = (f64::MAX, f64::MAX);
    for _ in 0..5 {
        best_half = best_half.min(run(&half)?);
        best_single = best_single.min(run(&single)?);
    }
    Ok(best_single < best_half * 1.3)
}

/// Times the probe product (a Q4_K matrix of [`PROBE_OUT`] x [`PROBE_IN`] times [`PROBE_ROWS`]
/// rows of f16 activations, all zero) with each of `kernels` (f16 prefill kernels of Q4_K) and
/// returns the best of three runs of each in ms, in their order. A first run of each makes its
/// pipeline and lets the clocks of an idle card rise; then they alternate. A few ms at load.
fn measure_probe<const N: usize>(
    device: &Device,
    kernels: &[Arc<Lazy>; N],
    tables: DevicePtr,
) -> Result<[f32; N]> {
    let stream = Stream::new(device)?;
    let ty = GgmlType::Q4_K;
    let weight_bytes = u64::from(PROBE_OUT)
        * u64::from(PROBE_IN / ty.block_values())
        * u64::from(ty.block_bytes());
    let act_bytes = Prefill::activation_bytes(PrefillPath::F16, PROBE_IN, PROBE_ROWS);
    let w = DeviceBuffer::new(device, weight_bytes)?;
    let act = DeviceBuffer::new(device, act_bytes)?;
    let y = DeviceBuffer::new(device, u64::from(PROBE_OUT) * u64::from(PROBE_ROWS) * 4)?;
    w.write(0, &vec![0u8; weight_bytes as usize])?;
    act.write(0, &vec![0u8; act_bytes as usize])?;
    let n_bt = PROBE_ROWS.div_ceil(TILE);
    let groups = PROBE_OUT.div_ceil(TILE) * n_bt;
    let grid = crate::kernels::grid_1d(groups, device.physical().max_work_group_count[0]);
    let (start, end) = (Event::timed(device)?, Event::timed(device)?);
    let run = |lazy: &Arc<Lazy>| -> Result<f32> {
        let function = lazy.get()?;
        let args = Args::new()
            .ptr(w.ptr())
            .ptr(act.ptr())
            .ptr(y.ptr())
            .ptr(tables)
            .u32(PROBE_IN)
            .u32(PROBE_OUT)
            .u32(PROBE_ROWS)
            .u32(group_of(PROBE_IN, n_bt));
        start.record(&stream)?;
        // SAFETY: the buffers hold the matrix, the prepared activations and the result of the
        // probe's shape, and live until the stream is synchronised below.
        unsafe { function.launch(&stream, grid, args)? };
        end.record(&stream)?;
        end.synchronize()?;
        end.elapsed_ms_since(&start)
    };
    for lazy in kernels {
        run(lazy)?;
    }
    let mut best = [f32::MAX; N];
    for _ in 0..3 {
        for (lazy, best) in kernels.iter().zip(&mut best) {
            *best = best.min(run(lazy)?);
        }
    }
    Ok(best)
}

/// How many activation tiles run together on the same weight tiles: enough that their
/// activations (64 rows of `n_in` f16 each) fill about 8 MiB of L2, between 2 and 16, and a
/// divisor of the number of tiles where one is near.
fn group_of(n_in: u32, n_bt: u32) -> u32 {
    let tile_bytes = u64::from(TILE) * u64::from(n_in) * 2;
    let group = ((8u64 << 20) / tile_bytes).clamp(2, 16) as u32;
    let group = group.min(n_bt);
    (1..=group).rev().find(|g| n_bt.is_multiple_of(*g)).filter(|g| *g * 2 > group).unwrap_or(group)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every type of the f16 path has its kernels in both families, so that a device takes the
    /// same types whichever family serves it.
    #[test]
    fn every_f16_type_has_a_kernel_on_matrices_and_on_tiles() {
        for (ty, name, _) in GENERIC {
            for kernel in ["mm_f", "mm_h", "mm_tf", "mm_th"].map(|k| format!("{k}_{name}")) {
                assert!(image(&kernel).is_ok(), "{ty}: no {kernel}");
            }
        }
    }

    /// The path of each precision by what a device has: a device whose cooperative matrices
    /// multiply int8 but not f16 keeps the int8 path for `Fast` beside the f16 tiles, and the
    /// others take the f16 paths by their rate.
    #[test]
    fn each_precision_takes_the_path_the_device_has() {
        use Precision::{Exact, Fast};
        use PrefillPath::{F16, F16Flush, Int8};
        // (precision, f16, int8, f16 on cooperative matrices, full rate) -> path
        let cases = [
            ((Exact, false, false, false, false), None),
            ((Fast, false, false, false, true), None),
            // int8 cooperative matrices alone (no f16 arithmetic for the tiles)
            ((Exact, false, true, false, false), Some(Int8)),
            ((Fast, false, true, false, false), Some(Int8)),
            // int8 cooperative matrices and the f16 tiles
            ((Exact, true, true, false, true), Some(F16)),
            ((Fast, true, true, false, true), Some(Int8)),
            ((Fast, true, true, false, false), Some(Int8)),
            // both kinds of cooperative matrices (whichever family serves the f16 paths)
            ((Exact, true, true, true, false), Some(F16)),
            ((Fast, true, true, true, false), Some(F16Flush)),
            ((Fast, true, true, true, true), Some(F16)),
            // the tiles alone
            ((Exact, true, false, false, false), Some(F16)),
            ((Fast, true, false, false, false), Some(F16Flush)),
            ((Fast, true, false, false, true), Some(F16)),
        ];
        for ((precision, f16, int8, matrices, full_rate), want) in cases {
            assert_eq!(
                path_for(precision, f16, int8, matrices, full_rate),
                want,
                "{precision:?}, f16 {f16}, int8 {int8}, f16 matrices {matrices}, full rate \
                 {full_rate}"
            );
        }
    }

    /// The shared memory the host checks a device for is what the tile kernels declare: two
    /// stages of two tiles of 64 rows of 9 vectors of 16 bytes, and the 16-entry table.
    #[test]
    fn the_shared_memory_of_the_tile_kernels_agrees_with_the_shaders() {
        let head = include_str!("../shaders/mm_tile_head.glsl");
        for line in [
            "const uint MT = 64;",
            "const uint NT = 64;",
            "const uint ROW16 = 9;",
            "const uint ROW = ROW16 * 4;",
            "shared uint sa[2][MT * ROW];",
            "shared uint sb[2][NT * ROW];",
        ] {
            assert!(head.contains(line), "mm_tile_head.glsl no longer says {line}");
        }
        let table = include_str!("../shaders/mmd_common.glsl");
        assert!(table.contains("shared uint kvlut[16 * 32];"));
        assert_eq!(TILE, 64);
        assert_eq!(TILE_SHARED_BYTES, 2 * 2 * 64 * 9 * 16 + 16 * 32 * 4);
    }
}
