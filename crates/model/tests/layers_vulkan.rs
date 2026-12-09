//! The layer kernels of `ares-vulkan` (`LayerKernels`) held to the CPU reference. The tests are
//! in `layers/mod.rs`, which `tests/layers_gpu.rs` runs on `ares-cuda` with the same inputs,
//! references and limits; this file gives them what Vulkan does its own way.
//!
//! These tests open GPUs, so like the other GPU tests they run only with
//! `ARES_TEST_VULKAN=1`. The ones on the real 0.8B also need
//! `ARES_TEST_QWEN35_0_8B=<Qwen3.5-0.8B-Q4_K_M.gguf>` and say so when they skip:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_QWEN35_0_8B=/path/Qwen3.5-0.8B-Q4_K_M.gguf \
//!     cargo test -p ares-model --test layers_vulkan -- --nocapture
//! ```
//!
//! What is measured is printed as `ERR name value` lines (`--nocapture`).
//!
//! - `recurrent_protocol_*`: convolution, delta rule, commit on made-up inputs, several
//!   sequences of different lengths in one launch, a sequence at position 0 and
//!   others deep in their history, window / verify / commit / direct steps one
//!   after the other, for every compiled shape of the delta rule and for both
//!   state formats.
//! - `embedding_gather_*`: rows of the real q6_K token table.
//! - `a_recurrent_block_*`: a whole block of the real 0.8B (norm, five matrix
//!   products, convolution, delta rule, gated norm, output product, residual,
//!   feed-forward part) chained from Vulkan's weight kernels and its layer
//!   kernels, compared with `Reference::block` and, for the state it leaves,
//!   with `Reference::commit`.

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use std::sync::OnceLock;

use ares_quant::act;
use ares_vulkan as backend;
use backend::{
    Device, DeviceBuffer, DevicePtr, EmbedRows, KeptRows, Kernels, LayerKernels, MAX_BATCH,
    Precision, PrefillPath, StateFormat, StepDims, Stream, test_devices,
};
use layers::DeviceMatrix;

mod common;
mod layers;

/// The devices every test shares, opened once and never closed: the process leaves through
/// [`leave`].
static DEVICES: OnceLock<Option<&'static [Device]>> = OnceLock::new();

/// Ends the process at once when it exits, with the status it exits with (glibc's `on_exit`
/// hands it over): no exit handler of the driver runs and no device is destroyed. The NVIDIA
/// driver (615.78) compiles pipelines on threads of its own, and it crashes there when a
/// device is destroyed or its exit handlers run while one of them still works: seen as a
/// segmentation fault with devices that were never destroyed, and as an abort ("corrupted
/// size vs. prev_size" in `libnvidia-gpucomp`) with devices dropped by a handler at exit
/// after a long run that had made hundreds of pipelines. The kernel frees what the process
/// held.
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

/// Registers [`leave`] for the exit of the process.
fn leave_at_exit() {
    unsafe extern "C" {
        fn on_exit(
            callback: extern "C" fn(i32, *mut std::ffi::c_void),
            arg: *mut std::ffi::c_void,
        ) -> i32;
    }
    // SAFETY: registering a function that ends the process; it uses no argument.
    unsafe { on_exit(leave, std::ptr::null_mut()) };
}

fn gpus() -> Option<&'static [Device]> {
    *DEVICES.get_or_init(|| {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return None;
        }
        // The devices and switches of `ares_vulkan::test_devices` (`ARES_TEST_VULKAN_DEVICE`,
        // `ARES_TEST_VULKAN_SUBGROUP`, `ARES_TEST_VULKAN_PLAIN`).
        let ordinals = test_devices().expect("the Vulkan loader");
        if ordinals.is_empty() {
            eprintln!("skipped: the switches leave no device (the reasons are above)");
            return None;
        }
        let opened: Vec<Device> =
            ordinals.into_iter().map(|i| Device::open(i).expect("open device")).collect();
        leave_at_exit();
        Some(Box::leak(opened.into_boxed_slice()) as &'static [Device])
    })
}

struct Gpu {
    device: Device,
    stream: Stream,
    layers: LayerKernels,
    kernels: Kernels,
}

impl Gpu {
    fn new(device: &Device) -> Self {
        let kernels = Kernels::load(device).unwrap();
        Self {
            device: device.clone(),
            stream: Stream::new(device).unwrap(),
            layers: LayerKernels::load(&kernels).unwrap(),
            kernels,
        }
    }
}

/// Whether the delta rule rounds a state held in f16 after every row it advances it by, in a
/// window and in a commit, rather than once at the end of a commit: Vulkan's does, as CUDA's.
const ROUNDED_EVERY_ROW: bool = true;

/// The largest difference of a delta rule's outputs from the reference's with the state in
/// f16: a value the two compute a few f32 steps apart can round to different neighbours in
/// f16, and the rows after it go on from there (a neighbour is 1e-3 of one of 128 values).
/// Measured 4.9e-5 to 1.3e-4 over the shapes on both cards (2026-11-30); with the state rounded
/// by `packHalf2x16`, whose rounding Vulkan leaves open, the first step already gave 2.7e-4 on
/// the RTX 4070, so the shaders round it on its bits, to nearest even. The limit stays below
/// that (CUDA's twin takes 5e-4), so a return of the driver's rounding fails here.
const F16_OUTPUT_LIMIT: f64 = 2e-4;

/// Vulkan's delta rule walks every segment row by row: no chunks, no limits of theirs.
fn chunked_from(_gpu: &Gpu) -> u32 {
    u32::MAX
}
const CHUNK_LIMIT: f64 = 0.0;

/// The layer kernels with each shape of the delta rule the tests run in `format`: every
/// compiled shape, in both formats.
fn delta_shapes(gpu: &Gpu, _format: StateFormat) -> Vec<(&'static str, LayerKernels)> {
    LayerKernels::delta_variants()
        .map(|variant| {
            let mut layers = gpu.layers.clone();
            layers.select_delta_variant(variant).unwrap();
            (variant, layers)
        })
        .collect()
}

/// The embedding gather of the rows of `tokens` (in the step at `step`) from a table of
/// `n_vocab` rows of `n_embd` values of `ty` into `out`.
#[allow(clippy::too_many_arguments)]
fn embed_gather(
    gpu: &Gpu,
    step: &DeviceBuffer,
    dims: StepDims,
    ty: ares_core::GgmlType,
    table: &DeviceBuffer,
    n_vocab: u32,
    n_embd: usize,
    out: &DeviceBuffer,
) {
    let rows = EmbedRows {
        ty,
        n_vocab,
        n_embd: n_embd as u32,
        kept: KeptRows { rows: table.ptr(), tokens: DevicePtr::NULL, count: n_vocab },
        staged: DevicePtr::NULL,
    };
    unsafe { gpu.layers.embed_gather(&gpu.stream, step.ptr(), dims, &rows, out.ptr()).unwrap() };
}

/// `x + y` for `n` values, in the buffer of `y`.
fn add_residual(gpu: &Gpu, x: &DeviceBuffer, y: DeviceBuffer, n: u32) -> DeviceBuffer {
    unsafe { gpu.kernels.add_f32(&gpu.stream, y.ptr(), x.ptr(), n).unwrap() };
    y
}

/// How the matrix products of the chain prepare their activations.
#[derive(Clone, Copy, Debug)]
enum Mode {
    /// What a step takes for speed: up to 8 rows int8 activations and the decode kernels
    /// (about 1 % rms from the exact product), above that the tensor-core path of
    /// `Precision::Fast` (f16 activations; f16 accumulation on a capped card).
    Fast,
    /// f16 activations and the f16 tensor-core path with f32 accumulation: 0.03 % rms from
    /// the exact product.
    Exact,
}

/// How the products of a number of rows run.
enum Route {
    /// int8 activations and the decode kernels (up to `MAX_BATCH` rows).
    Decode,
    /// The tile kernels of this path.
    Tiles(PrefillPath),
    /// The decode kernels in batches of `MAX_BATCH` over f32 rows (no tile kernels).
    Batches,
}

/// Prepared activations of `n` rows of `n_in` values for the products that follow.
struct Prepared {
    /// The prepared form, with the buffer that holds it.
    act: DevicePtr,
    _buf: DeviceBuffer,
    /// The buffer the rows the form was made from lie in, when they are a fused kernel's
    /// own copy: kept alive while the products read the form.
    _x_owner: Option<DeviceBuffer>,
    n_in: u32,
    n: u32,
}

struct Chain<'a> {
    gpu: &'a Gpu,
    mode: Mode,
}

impl<'a> Chain<'a> {
    fn new(gpu: &'a Gpu, mode: Mode) -> Self {
        Self { gpu, mode }
    }

    /// How the products of `n` rows run in this mode on this device.
    fn route(&self, n: u32) -> Route {
        let precision = match self.mode {
            Mode::Fast if n <= MAX_BATCH => return Route::Decode,
            Mode::Fast => Precision::Fast,
            Mode::Exact => Precision::Exact,
        };
        match self.gpu.kernels.prefill_path(precision) {
            Ok(path) => Route::Tiles(path),
            // A device without tile kernels (no cooperative matrices) runs the decode kernels
            // in batches of `MAX_BATCH` over the f32 rows (`Kernels::matmul_decode`).
            Err(_) => Route::Batches,
        }
    }

    /// Whether this mode runs on the device: `Exact` needs the tile kernels.
    fn available(&self) -> bool {
        matches!(self.mode, Mode::Fast) || self.gpu.kernels.prefill_path(Precision::Exact).is_ok()
    }

    fn prepare_from(
        &self,
        x: DevicePtr,
        x_owner: Option<DeviceBuffer>,
        n_in: u32,
        n: u32,
    ) -> Prepared {
        let kernels = &self.gpu.kernels;
        let buf = match self.route(n) {
            Route::Decode => {
                let buf = self.gpu.empty(Kernels::quantized_activation_bytes(n_in, n));
                unsafe {
                    kernels.quantize_activations(&self.gpu.stream, x, buf.ptr(), n_in, n).unwrap();
                }
                buf
            }
            Route::Tiles(path) => {
                let buf = self.gpu.empty(Kernels::prefill_activation_bytes(path, n_in, n));
                unsafe {
                    kernels
                        .prepare_prefill_activations(&self.gpu.stream, path, x, buf.ptr(), n_in, n)
                        .unwrap();
                }
                buf
            }
            Route::Batches => {
                // The f32 rows themselves, copied so the form owns them as the others do.
                let bytes = u64::from(n_in) * u64::from(n) * 4;
                let buf = self.gpu.empty(bytes);
                unsafe { self.gpu.stream.copy(buf.ptr(), x, bytes as usize).unwrap() };
                buf
            }
        };
        Prepared { act: buf.ptr(), _buf: buf, _x_owner: x_owner, n_in, n }
    }

    fn prepare(&self, x: DevicePtr, n_in: u32, n: u32) -> Prepared {
        self.prepare_from(x, None, n_in, n)
    }

    /// Prepared activations from a fused kernel's output: its int8 layout as it is for the
    /// decode kernels, or the f32 values it keeps behind converted to f16.
    fn adopt_fused(&self, fused: DeviceBuffer, n_in: u32, n: u32) -> Prepared {
        let n_values = u64::from(n_in) * u64::from(n);
        let copy = fused.ptr().offset(act::Layout::of(n_values).values_at);
        match self.route(n) {
            Route::Decode => Prepared { act: fused.ptr(), _buf: fused, _x_owner: None, n_in, n },
            Route::Tiles(_) | Route::Batches => self.prepare_from(copy, Some(fused), n_in, n),
        }
    }

    fn product(&self, m: &DeviceMatrix, act: &Prepared) -> DeviceBuffer {
        assert_eq!(m.n_in, act.n_in);
        let y = self.gpu.empty(u64::from(m.n_out) * u64::from(act.n) * 4);
        let stream = &self.gpu.stream;
        let kernels = &self.gpu.kernels;
        unsafe {
            match self.route(act.n) {
                Route::Decode => {
                    let rows = act.act;
                    kernels
                        .matvec(stream, m.ty, m.w.ptr(), rows, y.ptr(), m.n_in, m.n_out, act.n)
                        .unwrap()
                }
                Route::Batches => {
                    let scratch =
                        self.gpu.empty(Kernels::quantized_activation_bytes(m.n_in, MAX_BATCH));
                    kernels
                        .matmul_decode(
                            stream,
                            m.ty,
                            m.w.ptr(),
                            act.act,
                            scratch.ptr(),
                            y.ptr(),
                            m.n_in,
                            m.n_out,
                            act.n,
                        )
                        .unwrap();
                    // The scratch is dropped here, which waits for the device.
                }
                Route::Tiles(path) => kernels
                    .matmul(stream, m.ty, path, m.w.ptr(), act.act, y.ptr(), m.n_in, m.n_out, act.n)
                    .unwrap(),
            }
        }
        y
    }
}
