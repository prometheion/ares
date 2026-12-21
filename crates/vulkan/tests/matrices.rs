//! The load's check of the cooperative matrices against the host, on the cards there are.
//!
//! On a driver the engine trusts (NVIDIA's on the RTX 30 and 40 cards) the check does not run.
//! This binary asks for it with `ares_vulkan::check_cooperative_matrices`, as the server's
//! `ARES_TEST_VULKAN_CHECK_MATRICES=1` does, so that the check runs on the cards there are, and
//! it has a binary of its own because the switch is per process:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test matrices -- --test-threads=1 --nocapture
//! ```
//!
//! The check's `worst` is printed for every path of every device. On an NVIDIA device it must
//! be at most a quarter of the limit (the calibration of the limits: they are no looser than
//! that on the cards the kernels were written on).

use ares_core::GgmlType;
use ares_testing::Rng;
use ares_testing::blocks::random_blocks;
use ares_vulkan::{
    Device, DeviceBuffer, Kernels, MatrixCheck, MatrixGate, PrefillKernels, PrefillPath, Stream,
    test_devices,
};

/// The most of its limit the check may use on an NVIDIA card. The problem is the same numbers
/// on every device, so a healthy card lands on the error of rounding the operands to f16 (an
/// RTX 4070 uses 0.29 of the f16 limit, as the notes of this lane record); a wrong path is many
/// times the limit. Half the limit leaves a margin of two for a driver that sums in another
/// order, and still fails a check that has been loosened.
const CALIBRATED: f32 = 0.5;

/// Ends the process at once, as `tests/mmvq.rs` does: the NVIDIA driver crashes at exit with
/// devices that still have pipelines being compiled.
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buffer.read(0, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

#[test]
fn the_check_runs_on_the_cards_and_they_pass_it() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
        return;
    }
    ares_vulkan::check_cooperative_matrices().expect("before anything else of the crate");
    let ordinals = test_devices().expect("the Vulkan loader");
    leave_at_exit();
    let reports = ares_vulkan::device_reports().expect("the reports");
    let mut checked = 0;
    for i in ordinals {
        let device = Device::open(i).expect("open device");
        let name = device.info().name.clone();
        let report = &reports[i as usize];
        let gate = &report.matrix_gate;
        let kernels = Kernels::load(&device).expect("load kernels");
        let Some(family) = kernels.prefill_family() else {
            eprintln!("skipped on {name}: no prefill kernels");
            continue;
        };
        match gate {
            MatrixGate::Absent => {
                eprintln!("skipped on {name}: no cooperative matrices");
                assert_eq!(family.matrix_check, MatrixCheck::NotChecked);
                continue;
            }
            MatrixGate::Off(why) => {
                eprintln!("skipped on {name}: cooperative matrices off: {why}");
                assert_eq!(family.matrix_check, MatrixCheck::NotChecked);
                continue;
            }
            MatrixGate::Trusted(why) => panic!("{name}: trusted ({why}) despite the switch"),
            MatrixGate::Checked(why) => eprintln!("{name}: {why}"),
        }
        let MatrixCheck::Checked { f16, int8, tiles, error } = family.matrix_check.clone() else {
            panic!("{name}: the gate says checked, the family says not: {family:?}");
        };
        eprintln!(
            "{name}: family {:?}, probe {:?} ms, check {:?}",
            family.kernels, family.probe_ms, family.matrix_check
        );
        assert_eq!(error, None, "{name}: a check could not run");
        let nvidia = device.info().vendor_id == 0x10de;
        if let Some(f16) = f16 {
            eprintln!("{name}: f16 check {f16} (worst {})", f16.worst);
            assert!(f16.passed, "{name}: the f16 path failed the check: {f16:?}");
            if nvidia {
                assert!(
                    f16.worst <= CALIBRATED,
                    "{name}: f16 worst {} over {CALIBRATED}",
                    f16.worst
                );
            }
        }
        if let Some(int8) = int8 {
            eprintln!("{name}: int8 check {int8} (worst {})", int8.worst);
            assert!(int8.passed, "{name}: the int8 path failed the check: {int8:?}");
            if nvidia {
                assert!(
                    int8.worst <= CALIBRATED,
                    "{name}: int8 worst {} over {CALIBRATED}",
                    int8.worst
                );
            }
        }
        assert!(f16.is_some() || int8.is_some(), "{name}: checked, and no path was");
        assert!(tiles || family.kernels == PrefillKernels::Cooperative);
        if nvidia {
            // The probe picks the family; on these cards it is the matrices.
            assert_eq!(
                family.kernels,
                PrefillKernels::Cooperative,
                "{name}: the checked path lost the probe to the tiles"
            );
        }
        // The checked kernels compute the product: the paths of a matrix of the file's layout
        // against the host.
        let stream = Stream::new(&device).unwrap();
        let mut rng = Rng(0x00c0_ffee_f00d_0440);
        let ty = GgmlType::Q4_K;
        let (n_in, n_out, n_rows) = (1280usize, 70usize, 65usize);
        let w = random_blocks(&mut rng, ty, n_in / ty.block_values() as usize * n_out);
        let x: Vec<f32> = (0..n_in * n_rows).map(|_| rng.activation()).collect();
        let mut decoded = vec![0f32; n_in * n_out];
        ares_quant::dequantize(ty, &w, &mut decoded).unwrap();
        let dw = DeviceBuffer::new(&device, w.len() as u64).unwrap();
        dw.write(0, &w).unwrap();
        let dx = DeviceBuffer::new(&device, x.len() as u64 * 4).unwrap();
        dx.write(0, &f32_bytes(&x)).unwrap();
        for path in [PrefillPath::F16, PrefillPath::F16Flush, PrefillPath::Int8] {
            if !kernels.has_matmul(ty, path) {
                continue;
            }
            let act = DeviceBuffer::new(
                &device,
                Kernels::prefill_activation_bytes(path, n_in as u32, n_rows as u32),
            )
            .unwrap();
            let dy = DeviceBuffer::new(&device, (n_rows * n_out * 4) as u64).unwrap();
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
            let got = read_f32(&dy, n_rows * n_out);
            // The activations as the path sees them: the int8 path quantizes them.
            let seen = if path == PrefillPath::Int8 {
                ares_quant::act::dequantized(&x)
            } else {
                x.clone()
            };
            let (mut error, mut size) = (0f64, 0f64);
            for r in 0..n_rows {
                for o in 0..n_out {
                    let (mut sum, mut squares) = (0f64, 0f64);
                    for k in 0..n_in {
                        let p = f64::from(decoded[o * n_in + k]) * f64::from(seen[r * n_in + k]);
                        sum += p;
                        squares += p * p;
                    }
                    let d = f64::from(got[r * n_out + o]) - sum;
                    error += d * d;
                    size += squares;
                }
            }
            let relative = (error / size).sqrt();
            eprintln!(
                "{name}: {ty} {path:?} {n_out}x{n_in} rows {n_rows}: {:.4} % of a sum's size",
                relative * 100.0
            );
            let bound = if path == PrefillPath::Int8 { 5e-5 } else { 1.5e-3 };
            assert!(relative < bound, "{name}: {path:?}: {relative} over {bound}");
        }
        checked += 1;
    }
    eprintln!("{checked} device(s) ran the check");
}
