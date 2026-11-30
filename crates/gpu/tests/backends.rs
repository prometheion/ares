//! The facade on real devices: one generic round trip (a stream, buffers, page-locked memory,
//! copies both ways, one kernel, events) through `ares_gpu`'s traits on each backend, and the
//! answers the Vulkan side gives where CUDA measures or tunes.
//!
//! They open the GPUs, so they run only when asked:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test backends -- --test-threads=1
//! ```

use ares_core::GgmlType;
use ares_gpu::{
    Cuda, Device as _, DeviceBuffer as _, Event as _, Gpu, Kernels as _, PinnedBuffer as _,
    Precision, Stream as _, Vulkan,
};

/// Ends the process at once when it exits (glibc's `on_exit`), so that no exit handler of the
/// NVIDIA Vulkan driver runs while its compiler threads still work (see
/// `crates/vulkan/tests/layers.rs`, where it crashed).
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

/// `y += x` over page-locked memory and the device, written once for any backend.
fn round_trip<B: Gpu>(device: &B::Device) {
    let name = device.name().to_owned();
    let (free, total) = device.mem_info().unwrap();
    assert!(0 < free && free <= total, "{name}: {free} of {total}");
    let stream = B::Stream::new(device).unwrap();
    let kernels = B::Kernels::load(device).unwrap();
    let n = 3000u32;
    let bytes = 4 * n as usize;
    let y: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let x: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
    let mut pinned = B::PinnedBuffer::new(device, 3 * bytes).unwrap();
    for (i, v) in y.iter().chain(&x).enumerate() {
        pinned[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let dev_y = B::DeviceBuffer::new(device, bytes as u64).unwrap();
    let dev_x = B::DeviceBuffer::new(device, bytes as u64).unwrap();
    let (start, stop) = (B::Event::timed(device).unwrap(), B::Event::timed(device).unwrap());
    start.record(&stream).unwrap();
    // SAFETY: every range is inside the pinned buffer or a device buffer of `n` floats, and
    // the stream is synchronized before any of them is read or dropped.
    unsafe {
        stream.copy_from_host(dev_y.ptr(), pinned.as_ptr(), bytes).unwrap();
        stream.copy_from_host(dev_x.ptr(), pinned.as_ptr().add(bytes), bytes).unwrap();
        kernels.add_f32(&stream, dev_y.ptr(), dev_x.ptr(), n).unwrap();
        stream.copy_to_host(pinned.as_mut_ptr().add(2 * bytes), dev_y.ptr(), bytes).unwrap();
    }
    stop.record(&stream).unwrap();
    stream.synchronize().unwrap();
    assert!(stream.is_idle().unwrap() && stop.is_done().unwrap());
    assert!(stop.elapsed_ms_since(&start).unwrap() >= 0.0);
    let mut read = vec![0u8; bytes];
    dev_y.read(0, &mut read).unwrap();
    assert_eq!(&read[..], &pinned[2 * bytes..], "{name}: the copy back");
    for i in 0..n as usize {
        let got = f32::from_le_bytes(read[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, y[i] + x[i], "{name}: value {i}");
    }
}

#[test]
fn a_round_trip_through_the_facade_on_vulkan() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
        return;
    }
    let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
    if ordinals.is_empty() {
        eprintln!("skipped: the switches leave no device (the reasons are above)");
        return;
    }
    leave_at_exit();
    // All devices are open before the page-locked memory is made, as in the runtime.
    let devices: Vec<ares_vulkan::Device> =
        ordinals.iter().map(|&i| ares_vulkan::Device::open(i).unwrap()).collect();
    for device in &devices {
        round_trip::<Vulkan>(device);
        // Where CUDA measures or tunes at load, the Vulkan side answers with what it chose
        // from the device's properties, and says so.
        let kernels = <ares_vulkan::Kernels as ares_gpu::Kernels<Vulkan>>::load(device).unwrap();
        kernels.tune_layout(GgmlType::Q4_K, 5120, 5120).unwrap();
        if let Ok(path) = kernels.prefill_path_for(GgmlType::Q4_K, Precision::Fast) {
            let choice = kernels.measure_prefill_path(GgmlType::Q4_K).unwrap();
            assert!(!choice.measured);
            assert_eq!(choice.path, path);
        }
        assert_eq!(
            <ares_vulkan::Kernels as ares_gpu::Kernels<Vulkan>>::decode_kernel_rows(GgmlType::Q4_K),
            Some(ares_vulkan::MAX_BATCH)
        );
    }
    // Keep the devices to the end of the process (see `leave`).
    std::mem::forget(devices);
}

#[test]
fn a_round_trip_through_the_facade_on_cuda() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return;
    }
    let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    round_trip::<Cuda>(&device);
}
