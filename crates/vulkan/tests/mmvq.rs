//! Tests of the quantized weight kernels (`Kernels::matvec`, `quantize_activations`).
//!
//! The generator, the weight blocks of every type and the CPU emulation with its deviations
//! are the ones `crates/cuda/tests/mmvq.rs` uses (`ares-testing`), and the shapes of the tests
//! are its shapes, so that the two backends are held to one standard; the quantization of the
//! activations is `ares_quant::act`, as there.
//!
//! They open the GPUs, so they run only with `ARES_TEST_VULKAN=1`, like
//! `tests/gpu.rs`:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test mmvq -- --test-threads=1
//! ```
//!
//! `ARES_TEST_GGUF=<model.gguf>` adds the check on real tensors: the
//! smallest matrix of every type with a fast kernel that the model contains.
//!
//! What the tests prove. The kernels multiply a quantized weight matrix with
//! activations that were quantized to int8, so there are two claims, checked
//! separately:
//!
//! - *The kernel computes what it says* (tight): its result equals the exact
//!   weights (`ares_quant::dequantize`) times the dequantized activations,
//!   which the test builds on the CPU with the same arithmetic as the
//!   quantizing kernel, up to f32 rounding of the sums.
//! - *Quantizing the activations costs little* (loose): the result is close to
//!   the exact product of the weights with the unquantized activations. The
//!   observed deviation is printed (`--nocapture`) so that a change that makes
//!   it worse can be noticed; the assertion only guards against a gross error.

use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_quant::act;
use ares_testing::Rng;
use ares_testing::blocks::{TYPES, is_float, random_blocks};
use ares_testing::matvec::{Deviation, deviation};
use ares_vulkan::{
    Device, DeviceBuffer, DevicePtr, Kernels, MAX_BATCH, PrefillPath, Stream, test_devices,
};

/// How many of `random_blocks`'s blocks a matrix of `n_out` rows of `n_in` values takes:
/// whole blocks, or one per value for the float types.
fn blocks_of(ty: GgmlType, n_in: usize, n_out: usize) -> usize {
    if is_float(ty) { n_in * n_out } else { n_in / ty.block_values() as usize * n_out }
}

/// Values per unit of a row of `ty` in the tests: a block, or for the float types a group of
/// the activations' quantization, which every row is made of (the kernels of the float types
/// read the f32 copy it keeps).
fn unit(ty: GgmlType) -> usize {
    if is_float(ty) { ares_quant::act::GROUP } else { ty.block_values() as usize }
}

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
        // A device that refuses the quantized kernels (lavapipe: its subgroups are narrower
        // than 32) is skipped, with its reason.
        let opened: Vec<Gpu> = ordinals
            .into_iter()
            .filter_map(|i| {
                let device = Device::open(i).expect("open device");
                let kernels = Kernels::load(&device).expect("load kernels");
                if !kernels.has_quantized_kernels() {
                    let report = &ares_vulkan::device_reports().unwrap()[i as usize];
                    eprintln!(
                        "skipped on {}: {}",
                        device.info().name,
                        report.quantized_unsupported.as_deref().unwrap_or("no quantized kernels")
                    );
                    return None;
                }
                Some(Gpu { device, kernels })
            })
            .collect();
        leave_at_exit();
        if opened.is_empty() {
            return None;
        }
        Some(Box::leak(opened.into_boxed_slice()) as &'static [Gpu])
    })
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buffer.read(0, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Runs `Kernels::matvec` on `w` (n_out rows of n_in values of `ty`) with the
/// activations `x` (n_batch rows) and compares it with both references.
#[allow(clippy::too_many_arguments)]
fn check_matvec(
    device: &Device,
    kernels: &Kernels,
    ty: GgmlType,
    w: &[u8],
    x: &[f32],
    n_in: usize,
    n_out: usize,
    n_batch: usize,
) -> Deviation {
    assert_eq!(x.len(), n_in * n_batch);
    let stream = Stream::new(device).unwrap();
    let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
    dw.write(0, w).unwrap();
    let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
    dx.write(0, &f32_bytes(x)).unwrap();
    let dq =
        DeviceBuffer::new(device, Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32))
            .unwrap();
    let dy = DeviceBuffer::new(device, (n_batch * n_out * 4) as u64).unwrap();
    // NaN in every output, so that one the kernel leaves unwritten fails the comparison.
    dy.write(0, &vec![0xFF; n_batch * n_out * 4]).unwrap();
    // SAFETY: the buffers were sized for these shapes just above.
    unsafe {
        kernels
            .quantize_activations(&stream, dx.ptr(), dq.ptr(), n_in as u32, n_batch as u32)
            .unwrap();
        let act = dq.ptr();
        kernels
            .matvec(&stream, ty, dw.ptr(), act, dy.ptr(), n_in as u32, n_out as u32, n_batch as u32)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let have = read_f32(&dy, n_batch * n_out);

    deviation(ty, w, x, n_in, n_out, n_batch, &have)
}

/// The values of the quantizing kernel are exactly the CPU's: the int8 codes,
/// the scales and the sums, for rows with all-zero groups, one large outlier
/// per group, negative values, and sizes that do not fill a thread block.
#[test]
fn activation_quantization_matches_the_cpu_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        for (n_in, n_batch) in [(32usize, 1usize), (256, 3), (5120, 8), (96, 5)] {
            let mut x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
            // A group of zeros, a group with a single value, a group of equal values.
            x[..32].fill(0.0);
            if x.len() >= 96 {
                x[32..64].fill(0.0);
                x[40] = -3.5;
                x[64..96].fill(0.25);
            }
            let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
            dx.write(0, &f32_bytes(&x)).unwrap();
            let bytes = Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32);
            let dq = DeviceBuffer::new(device, bytes).unwrap();
            // SAFETY: the buffers were sized for these shapes just above.
            unsafe {
                kernels
                    .quantize_activations(&stream, dx.ptr(), dq.ptr(), n_in as u32, n_batch as u32)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut got = vec![0u8; bytes as usize];
            dq.read(0, &mut got).unwrap();

            // Every group that differs, by part, so that a failure on a device says whether the
            // codes, the scale `d` or the sum `s` differ and for which inputs (the first few
            // are printed whole).
            let n_values = n_in * n_batch;
            let ds_at = act::Layout::of(n_values as u64).pairs_at as usize;
            let mut wrong = Vec::new();
            for (g, (group, values)) in act::groups(&x).zip(x.chunks(act::GROUP)).enumerate() {
                let codes: Vec<i8> =
                    got[act::GROUP * g..][..act::GROUP].iter().map(|b| *b as i8).collect();
                let at = ds_at + 8 * g;
                let gd = f32::from_le_bytes(got[at..at + 4].try_into().unwrap());
                let gs = f32::from_le_bytes(got[at + 4..at + 8].try_into().unwrap());
                let mut parts = Vec::new();
                if codes != group.codes {
                    let at: Vec<usize> =
                        (0..act::GROUP).filter(|&i| codes[i] != group.codes[i]).collect();
                    parts.push(format!(
                        "codes at {at:?}: {:?}, the CPU's {:?}",
                        at.iter().map(|&i| codes[i]).collect::<Vec<_>>(),
                        at.iter().map(|&i| group.codes[i]).collect::<Vec<_>>()
                    ));
                }
                if gd.to_bits() != group.d.to_bits() {
                    parts.push(format!(
                        "d {gd:e} ({:#010x}), the CPU's {:e} ({:#010x})",
                        gd.to_bits(),
                        group.d,
                        group.d.to_bits()
                    ));
                }
                if gs.to_bits() != group.s.to_bits() {
                    parts.push(format!("s {gs:e}, the CPU's {:e}", group.s));
                }
                if !parts.is_empty() {
                    wrong.push((g, parts.join("; "), values.to_vec()));
                }
            }
            for (g, parts, values) in wrong.iter().take(4) {
                eprintln!(
                    "{}, {n_batch} x {n_in}, group {g}: {parts}\n  values {:?}",
                    device.info().name,
                    values.iter().map(|v| format!("{:#010x}", v.to_bits())).collect::<Vec<_>>()
                );
            }
            let groups = n_values / act::GROUP;
            assert!(
                wrong.is_empty(),
                "{} of {groups} groups differ from the CPU's, {n_batch} x {n_in} (the first are \
                 printed above): groups {:?}",
                wrong.len(),
                wrong.iter().map(|w| w.0).take(32).collect::<Vec<_>>()
            );
        }
    }
}

/// Every fast kernel, for shapes around its edges: the smallest matrix (one
/// block), one row, row counts that do not fill a thread block of 8 rows, a
/// row longer than a warp's iteration, many thread blocks, and every batch
/// size. Random weights (valid in every type) and activations with outliers.
#[test]
fn fast_matvec_computes_the_dequantized_product_on_every_type() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    for Gpu { device, kernels } in gpus {
        for ty in TYPES {
            let bv = unit(ty);
            let shapes = [
                (bv, 1, 1),
                (bv, 3, 8),
                (bv * 5, 13, 4),
                (bv * 20, 33, 1),
                (bv * 20, 9, 7),
                (if bv == 256 { 17408 } else { 4096 }, 17, 2),
                // Many thread blocks.
                (bv * 4, 3000, 3),
            ];
            for (n_in, n_out, n_batch) in shapes {
                let w = random_blocks(&mut rng, ty, blocks_of(ty, n_in, n_out));
                let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
                let dev = check_matvec(device, kernels, ty, &w, &x, n_in, n_out, n_batch);
                eprintln!(
                    "{ty} {n_out}x{n_in} rows {n_batch} on {}: {}",
                    device.info().name,
                    dev.describe()
                );
                assert!(
                    dev.tight < 5e-5,
                    "{ty} {n_out}x{n_in} x{n_batch}: differs from the emulation: {}",
                    dev.describe()
                );
                // A handful of outputs say little about the error of quantizing the
                // activations (it is a statistic over many sums), so only shapes with
                // enough of them are held to the loose bound.
                if n_out * n_batch >= 16 {
                    assert!(
                        dev.loose_scaled < 0.03,
                        "{ty} {n_out}x{n_in} x{n_batch}: far from the f32 product: {}",
                        dev.describe()
                    );
                }
            }
        }
    }
}

/// The same on real tensors: the smallest 2-D matrix of each fast type in the
/// model, its first 512 rows, with activations of a normal distribution.
#[test]
fn fast_matvec_on_real_tensors() {
    let Some(gpus) = gpus() else { return };
    let Some(path) = std::env::var_os("ARES_TEST_GGUF") else {
        eprintln!("skipped: set ARES_TEST_GGUF=<model.gguf> to check real tensors");
        return;
    };
    let gguf = ares_gguf::Gguf::open(&path).unwrap();
    let mut rng = Rng(0x853c49e6748fea9b);
    let mut checked = Vec::new();
    for ty in TYPES {
        let Some(tensor) = gguf
            .tensors()
            .iter()
            // Expert tensors have a third dimension; the first rows of the first expert
            // are a matrix like any other.
            .filter(|t| {
                matches!(t.dims.as_slice().len(), 2 | 3)
                    && t.ty == ty
                    && (t.dims.get(0) as usize).is_multiple_of(unit(ty))
            })
            .min_by_key(|t| t.size)
        else {
            continue;
        };
        let (n_in, n_out) = (tensor.dims.get(0) as usize, tensor.dims.get(1) as usize);
        let rows = n_out.min(512);
        let row_bytes = ty.bytes_for(n_in as u64).unwrap() as usize;
        let w = &gguf.data(tensor)[..rows * row_bytes];
        for n_batch in [1usize, 3, 8] {
            let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
            for Gpu { device, kernels } in gpus {
                let dev = check_matvec(device, kernels, ty, w, &x, n_in, rows, n_batch);
                eprintln!(
                    "{} ({ty}, {rows} x {n_in}) rows {n_batch} on {}: {}",
                    tensor.name,
                    device.info().name,
                    dev.describe()
                );
                assert!(
                    dev.tight < 5e-5,
                    "{}: differs from the emulation: {}",
                    tensor.name,
                    dev.describe()
                );
                assert!(
                    dev.loose_scaled < 0.03,
                    "{}: far from the f32 product: {}",
                    tensor.name,
                    dev.describe()
                );
            }
        }
        checked.push(ty);
    }
    assert!(!checked.is_empty(), "the model has no 2-D tensor of a type with a fast kernel");
    eprintln!("checked types: {}", checked.iter().map(|t| t.name()).collect::<Vec<_>>().join(", "));
}

/// The kernels read every weight once: the result does not depend on how many
/// rows are in the batch, so row `b` of a batch of 8 equals the same row alone.
#[test]
fn a_row_gives_the_same_result_alone_and_in_a_batch() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0xda942042e4dd58b5);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        for ty in TYPES {
            let bv = unit(ty);
            for n_out in [19usize, 1500] {
                let n_in = bv * 8;
                let w = random_blocks(&mut rng, ty, blocks_of(ty, n_in, n_out));
                let x: Vec<f32> = (0..n_in * 8).map(|_| rng.activation()).collect();
                let run = |x: &[f32], n_batch: usize| -> Vec<f32> {
                    let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
                    dw.write(0, &w).unwrap();
                    let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
                    dx.write(0, &f32_bytes(x)).unwrap();
                    let dq = DeviceBuffer::new(
                        device,
                        Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32),
                    )
                    .unwrap();
                    let dy = DeviceBuffer::new(device, (n_batch * n_out * 4) as u64).unwrap();
                    // SAFETY: the buffers were sized for these shapes just above.
                    unsafe {
                        kernels
                            .quantize_activations(
                                &stream,
                                dx.ptr(),
                                dq.ptr(),
                                n_in as u32,
                                n_batch as u32,
                            )
                            .unwrap();
                        let act = dq.ptr();
                        kernels
                            .matvec(
                                &stream,
                                ty,
                                dw.ptr(),
                                act,
                                dy.ptr(),
                                n_in as u32,
                                n_out as u32,
                                n_batch as u32,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    read_f32(&dy, n_batch * n_out)
                };
                let batch = run(&x, 8);
                for b in [0usize, 3, 7] {
                    let alone = run(&x[b * n_in..][..n_in], 1);
                    assert_eq!(
                        &batch[b * n_out..][..n_out],
                        &alone[..],
                        "{ty}, {n_out} rows, batch row {b}"
                    );
                }
            }
        }
    }
}

/// Refusals happen before anything is launched: a type without a fast kernel
/// names the types that have one, and the sizes and alignments the kernels
/// rely on are checked.
#[test]
fn bad_arguments_are_refused() {
    let Some(gpus) = gpus() else { return };
    let Gpu { device, kernels } = &gpus[0];
    let stream = Stream::new(device).unwrap();
    let buffer = DeviceBuffer::new(device, 1 << 20).unwrap();
    let p = buffer.ptr();
    let null = DevicePtr::NULL;

    for ty in [GgmlType::F64, GgmlType::Q8_K, GgmlType::Q8_1, GgmlType::I32, GgmlType::I8] {
        assert!(!Kernels::has_fast_matvec(ty));
        // SAFETY: refused before anything is launched.
        let error =
            unsafe { kernels.matvec(&stream, ty, p, p, p, 256, 1, 1) }.unwrap_err().to_string();
        assert!(error.contains(ty.name()) && error.contains("no fast weight kernel"), "{error}");
        assert!(error.contains("q4_K") && error.contains("iq4_xs"), "{error}");
    }
    for ty in TYPES {
        assert!(Kernels::has_fast_matvec(ty));
    }

    // SAFETY: every call below is refused before anything is launched.
    unsafe {
        // Not a whole number of blocks.
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p, p, p, 300, 1, 1).is_err());
        assert!(kernels.matvec(&stream, GgmlType::Q8_0, p, p, p, 48, 1, 1).is_err());
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p, p, p, 0, 1, 1).is_err());
        // Batch sizes.
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p, p, p, 256, 1, 0).is_err());
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p, p, p, 256, 1, MAX_BATCH + 1).is_err());
        assert!(kernels.quantize_activations(&stream, p, p, 256, 0).is_err());
        assert!(kernels.quantize_activations(&stream, p, p, 256, MAX_BATCH + 1).is_err());
        assert!(kernels.quantize_activations(&stream, p, p, 48, 1).is_err());
        // Alignment: Q4_K needs 16 bytes of the weights, IQ4_XS 8, Q8_0 2; the activations 16.
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p.offset(8), p, p, 256, 1, 1).is_err());
        assert!(kernels.matvec(&stream, GgmlType::IQ4_XS, p.offset(4), p, p, 256, 1, 1).is_err());
        assert!(kernels.matvec(&stream, GgmlType::Q8_0, p.offset(1), p, p, 32, 1, 1).is_err());
        assert!(kernels.matvec(&stream, GgmlType::Q4_K, p, p.offset(8), p, 256, 1, 1).is_err());
        assert!(kernels.quantize_activations(&stream, p, p.offset(4), 256, 1).is_err());
        // No rows is nothing to do, not an error, and a null address is not touched.
        kernels.matvec(&stream, GgmlType::Q4_K, null, null, null, 256, 0, 1).unwrap();
    }
}

/// The quantizer against the CPU on a million random values of every magnitude: the
/// scales `d = max / 127` and the codes `round(x / d)` depend on a division that is
/// exact on the CPU, and GLSL's `/` is not required to be.
#[test]
fn activation_quantization_matches_the_cpu_on_random_values() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0xfeed_5eed_0dd5_a11e);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        let (n_in, n_batch) = (4096usize, 8usize);
        for round in 0..32 {
            // Magnitudes over many octaves, both signs, and groups with a single outlier.
            let x: Vec<f32> = (0..n_in * n_batch)
                .map(|i| {
                    let octave = ((rng.next() >> 20) % 24) as i32 - 12;
                    let v = rng.unit() * 2f32.powi(octave);
                    if i % 97 == 0 { v * 40.0 } else { v }
                })
                .collect();
            let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
            dx.write(0, &f32_bytes(&x)).unwrap();
            let bytes = Kernels::quantized_activation_bytes(n_in as u32, n_batch as u32);
            let dq = DeviceBuffer::new(device, bytes).unwrap();
            // SAFETY: the buffers were sized for these shapes just above.
            unsafe {
                kernels
                    .quantize_activations(&stream, dx.ptr(), dq.ptr(), n_in as u32, n_batch as u32)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut got = vec![0u8; bytes as usize];
            dq.read(0, &mut got).unwrap();
            let groups: Vec<act::Group> = act::groups(&x).collect();
            let codes: Vec<i8> = groups.iter().flat_map(|g| g.codes).collect();
            let wrong_codes: Vec<usize> =
                (0..x.len()).filter(|&i| got[i] as i8 != codes[i]).collect();
            let ds_at = act::Layout::of(x.len() as u64).pairs_at as usize;
            let mut wrong_ds = Vec::new();
            for (g, group) in groups.iter().enumerate() {
                let at = ds_at + 8 * g;
                let gd = f32::from_le_bytes(got[at..at + 4].try_into().unwrap());
                let gs = f32::from_le_bytes(got[at + 4..at + 8].try_into().unwrap());
                if (gd.to_bits(), gs.to_bits()) != (group.d.to_bits(), group.s.to_bits()) {
                    wrong_ds.push((g, gd, group.d, gs, group.s));
                }
            }
            assert!(
                wrong_codes.is_empty() && wrong_ds.is_empty(),
                "round {round} on {}: {} codes and {} (d, s) pairs differ; first pairs {:?}",
                device.info().name,
                wrong_codes.len(),
                wrong_ds.len(),
                &wrong_ds[..wrong_ds.len().min(4)]
            );
        }
    }
}

/// The int8 path of many rows against the same two references as the decode kernel: it must
/// compute what the decode kernel computes, to f32 rounding, for any number of rows, with
/// partial tiles on both sides (64 weight rows and 64 activation rows per workgroup). On
/// cooperative matrices it is Q4_K's kernel; on a device whose decode kernels run in narrow warps
/// it is those of every quantized type, over the rows in batches.
#[test]
fn matmul_on_the_int8_path_computes_the_dequantized_product() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x7a11_f00d_0bad_cafe);
    for Gpu { device, kernels } in gpus {
        let types: Vec<GgmlType> =
            TYPES.iter().copied().filter(|ty| kernels.has_matmul(*ty, PrefillPath::Int8)).collect();
        if types.is_empty() {
            eprintln!("skipped on {}: no int8 path", device.info().name);
            continue;
        }
        // Where the path is measured, the rows of a launch are too: the products below run as a
        // model's do.
        for ty in &types {
            kernels.measure_prefill_path(*ty).unwrap();
        }
        let stream = Stream::new(device).unwrap();
        let shapes = [
            (256usize, 1usize, 1usize),
            (256, 64, 64),
            (512, 70, 65),
            (1280, 130, 51),
            (5120, 129, 200),
            (2560, 64, 1000),
            (17408, 77, 70),
        ];
        // Every shape for Q4_K, which every device with the path has, and three for the others.
        let runs = types.iter().flat_map(|ty| {
            let some = if *ty == GgmlType::Q4_K { &shapes[..] } else { &shapes[1..4] };
            some.iter().map(|shape| (*ty, *shape))
        });
        for (ty, (n_in, n_out, n_rows)) in runs {
            let w = random_blocks(&mut rng, ty, blocks_of(ty, n_in, n_out));
            let x: Vec<f32> = (0..n_in * n_rows).map(|_| rng.activation()).collect();
            let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
            dw.write(0, &w).unwrap();
            let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
            dx.write(0, &f32_bytes(&x)).unwrap();
            let dq = DeviceBuffer::new(
                device,
                Kernels::quantized_activation_bytes(n_in as u32, n_rows as u32),
            )
            .unwrap();
            let dy = DeviceBuffer::new(device, (n_rows * n_out * 4) as u64).unwrap();
            // SAFETY: the buffers were sized for these shapes just above.
            unsafe {
                kernels
                    .quantize_activation_rows(
                        &stream,
                        dx.ptr(),
                        dq.ptr(),
                        n_in as u32,
                        n_rows as u32,
                    )
                    .unwrap();
                kernels
                    .matmul(
                        &stream,
                        ty,
                        PrefillPath::Int8,
                        dw.ptr(),
                        dq.ptr(),
                        dy.ptr(),
                        n_in as u32,
                        n_out as u32,
                        n_rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let have = read_f32(&dy, n_rows * n_out);
            let dev = deviation(ty, &w, &x, n_in, n_out, n_rows, &have);
            eprintln!(
                "{ty} matmul {n_out}x{n_in} rows {n_rows} on {}: {}",
                device.info().name,
                dev.describe()
            );
            assert!(dev.tight < 5e-5, "{ty} {n_out}x{n_in} x{n_rows}: {}", dev.describe());
            if n_out * n_rows >= 16 {
                assert!(
                    dev.loose_scaled < 0.03,
                    "{ty} {n_out}x{n_in} x{n_rows}: {}",
                    dev.describe()
                );
            }
        }
    }
}

/// The exact product of the dequantized weights with the unquantized activations in f64,
/// and the typical size of a sum of this kind (`sqrt(sum of (w x)^2)`) per output.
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

/// `rms(have - exact)` over the rms size of a sum, and `rms(have - exact) / rms(exact)`.
fn relative_error(have: &[f32], exact: &[f64], size: &[f64]) -> (f64, f64) {
    let n = have.len() as f64;
    let err: f64 = have.iter().zip(exact).map(|(h, e)| (f64::from(*h) - e).powi(2)).sum();
    let reference: f64 = exact.iter().map(|e| e * e).sum();
    let scale: f64 = size.iter().map(|s| s * s).sum();
    (
        (err / n).sqrt() / (scale / n).sqrt().max(1e-30),
        (err / n).sqrt() / (reference / n).sqrt().max(1e-30),
    )
}

/// The f16 prefill kernels on the file's layout, for every type that has one: the error
/// against the exact f32 product must be the rounding of weights and activations to f16
/// (and of partial sums, with f16 accumulation) and nothing more, for shapes with partial
/// tiles on both sides. On cooperative matrices, or on tiles in shared memory where the device
/// has none (`ARES_TEST_VULKAN_PLAIN=1` hides them, so the tiles run on any card).
#[test]
fn f16_prefill_on_the_file_layout_is_close_to_the_exact_product() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x51de_cafe_f00d_0002);
    let mut failures = Vec::new();
    for Gpu { device, kernels } in gpus {
        eprintln!("f16 prefill kernels on {}: {:?}", device.info().name, kernels.prefill_family());
        let stream = Stream::new(device).unwrap();
        for ty in TYPES {
            if !kernels.has_matmul(ty, PrefillPath::F16) {
                continue;
            }
            for (n_in, n_out, n_rows) in
                [(256usize, 1usize, 1usize), (256, 64, 64), (1280, 70, 65), (2560, 129, 130)]
            {
                let w = random_blocks(&mut rng, ty, blocks_of(ty, n_in, n_out));
                let x: Vec<f32> = (0..n_in * n_rows)
                    .map(|i| rng.activation() * 4f32.powi(((i / n_in) % 7) as i32 - 3))
                    .collect();
                let (exact, size) = exact_product(ty, &w, &x, n_in, n_out, n_rows);
                let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
                dw.write(0, &w).unwrap();
                let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
                dx.write(0, &f32_bytes(&x)).unwrap();
                for path in [PrefillPath::F16, PrefillPath::F16Flush] {
                    if !kernels.has_matmul(ty, path) {
                        continue;
                    }
                    let act = DeviceBuffer::new(
                        device,
                        Kernels::prefill_activation_bytes(path, n_in as u32, n_rows as u32),
                    )
                    .unwrap();
                    let dy = DeviceBuffer::new(device, (n_rows * n_out * 4) as u64).unwrap();
                    // SAFETY: the buffers are sized for these shapes just above.
                    unsafe {
                        kernels
                            .prepare_prefill_activations(
                                &stream,
                                path,
                                dx.ptr(),
                                act.ptr(),
                                n_in as u32,
                                n_rows as u32,
                            )
                            .unwrap();
                        kernels
                            .matmul(
                                &stream,
                                ty,
                                path,
                                dw.ptr(),
                                act.ptr(),
                                dy.ptr(),
                                n_in as u32,
                                n_out as u32,
                                n_rows as u32,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    let have = read_f32(&dy, n_rows * n_out);
                    let (scaled, rel) = relative_error(&have, &exact, &size);
                    eprintln!(
                        "{ty} {path:?} {n_out}x{n_in} rows {n_rows} on {}: {:.4}% of a sum's size, {:.4}% of the rms",
                        device.info().name,
                        scaled * 100.0,
                        rel * 100.0
                    );
                    // The tile kernels sum f16 products in f16 a pair at a time, rounding after
                    // each product, where the matrix units round a wider sum of 16: their
                    // flushed sums are about 1.6 times as far from the exact product (0.09 %
                    // against 0.055 % of a sum's size on 129 x 2560 by 130 rows), still far
                    // below the decode kernels' 1 %, and one output alone varies more.
                    let tiles = kernels
                        .prefill_family()
                        .is_some_and(|f| f.kernels == ares_vulkan::PrefillKernels::Tiles);
                    let bound = if tiles && path == PrefillPath::F16Flush { 3e-3 } else { 1.5e-3 };
                    if scaled.is_nan() || scaled >= bound {
                        failures.push(format!("{ty} {path:?} {n_out}x{n_in} x{n_rows}: {scaled}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The decode kernels in batches of 8 rows, the reference of the tile paths: any number of
/// rows gives what the decode kernel gives for each.
#[test]
fn matmul_decode_runs_any_number_of_rows_through_the_decode_kernels() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0xdec0_dede_0000_0004);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        for ty in [GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::IQ2_XS, GgmlType::F16] {
            for n_rows in [1usize, 8, 9, 19, 64] {
                let (n_in, n_out) = (unit(ty) * 20, 70usize);
                let w = random_blocks(&mut rng, ty, blocks_of(ty, n_in, n_out));
                let x: Vec<f32> = (0..n_in * n_rows).map(|_| rng.activation()).collect();
                let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
                dw.write(0, &w).unwrap();
                let dx = DeviceBuffer::new(device, x.len() as u64 * 4).unwrap();
                dx.write(0, &f32_bytes(&x)).unwrap();
                let scratch = DeviceBuffer::new(
                    device,
                    Kernels::quantized_activation_bytes(n_in as u32, MAX_BATCH),
                )
                .unwrap();
                let dy = DeviceBuffer::new(device, (n_rows * n_out * 4) as u64).unwrap();
                // SAFETY: the buffers are sized for these shapes just above.
                unsafe {
                    kernels
                        .matmul_decode(
                            &stream,
                            ty,
                            dw.ptr(),
                            dx.ptr(),
                            scratch.ptr(),
                            dy.ptr(),
                            n_in as u32,
                            n_out as u32,
                            n_rows as u32,
                        )
                        .unwrap();
                }
                stream.synchronize().unwrap();
                let have = read_f32(&dy, n_rows * n_out);
                let dev = deviation(ty, &w, &x, n_in, n_out, n_rows, &have);
                assert!(dev.tight < 5e-5, "{ty} x{n_rows}: {}", dev.describe());
            }
        }
    }
}
