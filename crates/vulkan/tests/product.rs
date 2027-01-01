//! Tests of the one product a model calls on a weight matrix (`Kernels::product`): the twin of
//! the product tests of `crates/cuda/tests/layout.rs`, held to the same references.
//!
//! - For every type that had a device layout before #42 (CUDA still has them), a matrix in the
//!   file's layout gives the exact f32 product (in f64) within the error of its kernels: the
//!   decode kernel's 8-bit activations, or the tile kernel's f16 rounding, from one row up to
//!   more than a tile, on shapes with partial tiles on both sides.
//!
//! They open the GPUs, so they run only with `ARES_TEST_VULKAN=1`:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test product -- --test-threads=1
//! ```

use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_vulkan::{
    ActivationForm, Device, DeviceBuffer, Kernels, MAX_BATCH, Precision, PrefillPath, Stream,
    test_devices,
};

/// The types of the tests and the byte offsets of the f16 fields of a block that must be
/// finite for the test data to be meaningful.
const TYPES: [(GgmlType, &[usize]); 12] = [
    (GgmlType::Q4_K, &[0, 2]),
    (GgmlType::Q5_K, &[0, 2]),
    (GgmlType::Q6_K, &[208]),
    (GgmlType::Q3_K, &[108]),
    (GgmlType::Q2_K, &[80, 82]),
    (GgmlType::Q4_0, &[0]),
    (GgmlType::Q4_1, &[0, 2]),
    (GgmlType::Q5_0, &[0]),
    (GgmlType::Q5_1, &[0, 2]),
    (GgmlType::Q8_0, &[0]),
    (GgmlType::IQ4_XS, &[0]),
    (GgmlType::IQ4_NL, &[0]),
];

struct Gpu {
    device: Device,
    kernels: Kernels,
}

/// The devices every test shares, opened once and never closed: the process leaves through
/// [`leave`].
static GPUS: OnceLock<Option<&'static [Gpu]>> = OnceLock::new();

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

fn gpus() -> Option<&'static [Gpu]> {
    *GPUS.get_or_init(|| {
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
        // A device that refuses the weight kernels (lavapipe: its subgroups are narrower than
        // 32) is skipped, with its reason.
        let reports = ares_vulkan::device_reports().expect("the Vulkan loader");
        let opened: Vec<Gpu> = ordinals
            .into_iter()
            .filter(|&i| match &reports[i as usize].quantized_unsupported {
                Some(reason) => {
                    eprintln!("skipped on {}: {reason}", reports[i as usize].driver_name);
                    false
                }
                None => true,
            })
            .map(|i| {
                let device = Device::open(i).expect("open device");
                let kernels = Kernels::load(&device).expect("load kernels");
                Gpu { device, kernels }
            })
            .collect();
        leave_at_exit();
        if opened.is_empty() {
            return None;
        }
        Some(Box::leak(opened.into_boxed_slice()) as &'static [Gpu])
    })
}

/// A small deterministic generator, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// A value of a normal distribution, occasionally an outlier.
    fn activation(&mut self) -> f32 {
        let u1 = (self.unit() + 1.0) * 0.5 + 1e-7;
        let u2 = self.unit();
        let normal = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::PI * u2).cos();
        if self.next().is_multiple_of(400) { normal * 30.0 } else { normal }
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buffer.read(0, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// `n_blocks` blocks of `ty` of random bytes with finite f16 scales of both signs (any
/// other bytes are valid in every one of these types).
fn random_blocks(rng: &mut Rng, ty: GgmlType, n_blocks: usize) -> Vec<u8> {
    let (_, scales) = TYPES.iter().find(|(t, _)| *t == ty).unwrap();
    let block = ty.block_bytes() as usize;
    let mut bytes: Vec<u8> = (0..n_blocks * block).map(|_| (rng.next() >> 32) as u8).collect();
    for b in 0..n_blocks {
        let blk = &mut bytes[b * block..(b + 1) * block];
        for &offset in *scales {
            let scale = (0.002 + 0.02 * (rng.unit() * 0.5 + 0.5))
                * if rng.next().is_multiple_of(4) { -1.0 } else { 1.0 };
            blk[offset..offset + 2].copy_from_slice(&ares_quant::f32_to_f16(scale).to_le_bytes());
        }
    }
    bytes
}

/// The exact product in f64 and, per output, the size of a sum (the root of the sum of the
/// squared terms): what an error is measured against.
fn exact_product(
    ty: GgmlType,
    w: &[u8],
    x: &[f32],
    n_in: usize,
    n_out: usize,
    n_rows: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut weights = vec![0f32; n_in * n_out];
    ares_quant::dequantize(ty, w, &mut weights).unwrap();
    let mut exact = vec![0f64; n_rows * n_out];
    let mut size = vec![0f64; n_rows * n_out];
    for b in 0..n_rows {
        let xb = &x[b * n_in..][..n_in];
        for r in 0..n_out {
            let (mut sum, mut squares) = (0f64, 0f64);
            for (wk, xk) in weights[r * n_in..][..n_in].iter().zip(xb) {
                let p = f64::from(*wk) * f64::from(*xk);
                sum += p;
                squares += p * p;
            }
            exact[b * n_out + r] = sum;
            size[b * n_out + r] = squares.sqrt();
        }
    }
    (exact, size)
}

/// `rms(have - exact)` over the rms size of a sum.
fn relative_error(have: &[f32], exact: &[f64], size: &[f64]) -> f64 {
    let n = have.len() as f64;
    let err: f64 = have.iter().zip(exact).map(|(h, e)| (f64::from(*h) - e).powi(2)).sum();
    let scale: f64 = size.iter().map(|s| s * s).sum();
    (err / n).sqrt() / (scale / n).sqrt().max(1e-30)
}

/// The product in the file's layout, on every type, for 1 row up to more than a tile of rows:
/// close to the exact product, in both precisions.
#[test]
fn the_product_of_a_matrix_in_the_files_layout_is_the_exact_product() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x51de_cafe_f00d_0002);
    let mut failures = Vec::new();
    let types = TYPES.map(|(ty, _)| ty);
    // The pipelines of all kernels are made up front on all cores: the driver takes up to a
    // second for each the first time it sees one.
    for gpu in gpus {
        gpu.kernels.prepare(&types).unwrap();
    }
    // The data and the exact product are made once per type and shape, off the devices.
    for (ty, _) in TYPES {
        for (n_in, n_out, n_rows) in [
            (256usize, 1usize, 1usize),
            (512, 70, 8),
            (1280, 130, 3),
            (2560, 64, 17),
            (5120, 129, 33),
            (768, 200, 100),
        ] {
            let blocks = n_in / ty.block_values() as usize * n_out;
            let w = random_blocks(&mut rng, ty, blocks);
            // Rows of different magnitudes: the kernels divide each by a power of two.
            let x: Vec<f32> = (0..n_in * n_rows)
                .map(|i| rng.activation() * 4f32.powi(((i / n_in) % 7) as i32 - 3))
                .collect();
            let (exact, size) = exact_product(ty, &w, &x, n_in, n_out, n_rows);
            for gpu in gpus {
                let name = &gpu.device.info().name;
                let stream = Stream::new(&gpu.device).unwrap();
                let weights =
                    DeviceBuffer::new(&gpu.device, w.len().next_multiple_of(16) as u64).unwrap();
                weights.write(0, &w).unwrap();
                let dx = DeviceBuffer::new(&gpu.device, x.len() as u64 * 4).unwrap();
                dx.write(0, &f32_bytes(&x)).unwrap();
                let act_bytes = [ActivationForm::F16, ActivationForm::Int8]
                    .map(|f| Kernels::activation_bytes(f, n_in as u32, n_rows as u32))
                    .into_iter()
                    .max()
                    .unwrap();
                let act = DeviceBuffer::new(&gpu.device, act_bytes).unwrap();
                let dy = DeviceBuffer::new(&gpu.device, (n_rows * n_out * 4) as u64).unwrap();
                let (ni, no, nr) = (n_in as u32, n_out as u32, n_rows as u32);
                // A device without tile kernels has the decode kernels only, up to one launch.
                let tile = gpu.kernels.has_matmul(ty, PrefillPath::F16);
                for (precision, limit) in [(Precision::Fast, 3e-2), (Precision::Exact, 2.5e-3)] {
                    if !tile && (precision == Precision::Exact || nr > MAX_BATCH) {
                        continue;
                    }
                    let form = gpu.kernels.activation_form(ty, precision, nr).unwrap();
                    // SAFETY: the buffers are sized for these shapes.
                    unsafe {
                        gpu.kernels
                            .prepare_activations(&stream, form, dx.ptr(), act.ptr(), ni, nr)
                            .unwrap();
                        stream.fill(dy.ptr(), 0xFF, n_rows * n_out * 4).unwrap();
                        gpu.kernels
                            .product(
                                &stream,
                                ty,
                                precision,
                                weights.ptr(),
                                act.ptr(),
                                dy.ptr(),
                                ni,
                                no,
                                nr,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    let have = read_f32(&dy, n_rows * n_out);
                    let error = relative_error(&have, &exact, &size);
                    // A handful of sums of 8-bit activations scatter more than many.
                    let limit = if n_out * n_rows < 64 { limit * 3.0 } else { limit };
                    if error.is_nan() || error >= limit {
                        failures.push(format!(
                            "{ty} product {precision:?} ({form:?}) {n_out}x{n_in} x{n_rows} on {name}: {error:.5}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// A matrix is as many bytes as the file holds it in.
#[test]
fn a_matrix_takes_the_bytes_of_the_files_rows() {
    for (ty, _) in TYPES {
        let (values, bytes) = ty.block();
        assert_eq!(
            Kernels::matrix_bytes(ty, 3, values * 5),
            Some(3 * 5 * u64::from(bytes)),
            "{ty}"
        );
        assert_eq!(Kernels::matrix_bytes(ty, 3, values * 5 + 1), None, "{ty}");
    }
}
