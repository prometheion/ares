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
            let choice =
                ares_gpu::Kernels::<Vulkan>::measure_prefill_path(&kernels, GgmlType::Q4_K)
                    .unwrap();
            // Only a device whose decode kernels run in narrow warps measures (Intel's integrated
            // GPUs), and takes what it measured from then on.
            assert!(choice.measured || choice.path == path);
            assert_eq!(
                kernels.prefill_path_for(GgmlType::Q4_K, Precision::Fast).unwrap(),
                choice.path
            );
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

/// A device takes host pages where they lie, or has memory the driver allocated for the host
/// (#438): `HostDevice` says which, and each way gives memory the CPU reads and writes at the
/// speed of RAM and the device copies from and to.
#[test]
fn host_memory_is_taken_in_place_or_allocated_as_the_device_says_on_vulkan() {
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
    let devices: Vec<ares_vulkan::Device> =
        ordinals.iter().map(|&i| ares_vulkan::Device::open(i).unwrap()).collect();
    for device in &devices {
        let host = ares_gpu::HostDevice::from(device);
        assert_eq!(host.imports_host_pages(), device.imports_host_pages());
        let len = 1 << 20;
        let stream = <Vulkan as Gpu>::Stream::new(device).unwrap();
        let copy = |memory: &mut ares_gpu::HostPinned| {
            for (i, byte) in memory.iter_mut().enumerate() {
                *byte = (i * 7 + 3) as u8;
            }
            let buffer = <Vulkan as Gpu>::DeviceBuffer::new(device, len as u64).unwrap();
            // SAFETY: the ranges are `len` bytes of the memory and of the buffer, and the stream
            // is synchronized before either is read or dropped.
            unsafe {
                stream.copy_from_host(buffer.ptr(), memory.as_ptr(), len).unwrap();
                stream.synchronize().unwrap();
                memory.fill(0);
                stream.copy_to_host(memory.as_mut_ptr(), buffer.ptr(), len).unwrap();
                stream.synchronize().unwrap();
            }
            assert!(memory.iter().enumerate().all(|(i, b)| *b == (i * 7 + 3) as u8));
        };
        // Allocated by the driver, which a device that takes no host pages must give, and one
        // that takes them may.
        let (mut memory, at) = host.allocated(len, true).unwrap();
        assert!(memory.iter().all(|b| *b == 0), "zeroed on request");
        assert_ne!(at, ares_gpu::DevicePtr::NULL);
        assert_eq!(memory.as_ptr() as usize % 4096, 0, "a page of its own");
        copy(&mut memory);
        let (mut memory, _) = host.allocated(len, false).unwrap();
        copy(&mut memory);
        if host.imports_host_pages() {
            // The device's own pages, locked where they lie.
            let mut pages = vec![0u8; 2 * len];
            let start = pages.as_mut_ptr() as usize;
            let aligned = start.next_multiple_of(4096) as *mut u8;
            // SAFETY: `len` bytes from the first page inside the vector, which outlives the lock.
            let lock = unsafe { host.register(aligned, len, false) }.unwrap();
            drop(lock);
            // SAFETY: as above, with the address the device reads them at.
            let (lock, _) = unsafe { host.mapped(aligned, len) }.unwrap();
            drop(lock);
        } else {
            // SAFETY: the range is not read: the device refuses it before.
            let refused = unsafe { host.register(std::ptr::null(), 4096, false) };
            assert!(refused.is_err(), "{} takes no host pages", host.name());
        }
    }
    std::mem::forget(devices);
}

/// CUDA locks the host's own pages and allocates none.
#[test]
fn cuda_takes_host_pages_in_place_and_refuses_to_allocate() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return;
    }
    let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    let host = ares_gpu::HostDevice::from(&device);
    assert!(host.imports_host_pages());
    let error = host.allocated(1 << 20, false).unwrap_err().to_string();
    assert!(error.contains("CUDA locks the host's own pages"), "{error}");
}

/// Under a cap (`--vram`) what a plan may take of a Vulkan device is what the cap leaves beside
/// what the process holds there, and falls by what it takes; without one it is what is free. What
/// the process holds is counted by the largest count there is, and never less than the driver's
/// own budget says.
#[test]
fn the_room_of_a_vulkan_device_follows_its_cap() {
    use ares_cuda::vram::VramLimit;
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
        return;
    }
    const MIB: u64 = 1 << 20;
    leave_at_exit();
    for ordinal in ares_vulkan::test_devices().expect("the Vulkan loader") {
        let device = ares_vulkan::Device::open(ordinal).unwrap();
        let name = device.info().name.clone();
        let own = ares_gpu::own_vram(&device);
        assert!(own.bytes >= device.own_usage().unwrap_or(0), "{name}: {own:?}");
        let (free, total) = device.mem_info().map(|m| (m.free, m.total)).unwrap();
        let cap = own.bytes + 512 * MIB;
        if free < cap {
            eprintln!("skipped: {name} has {} MiB free", free / MIB);
            continue;
        }
        let room = || ares_gpu::Device::room(&device).unwrap();
        ares_gpu::set_vulkan_vram_limit(ordinal, Some(VramLimit::Cap(cap)));
        let before = room();
        let held = ares_vulkan::DeviceBuffer::new(&device, 256 * MIB).unwrap();
        let after = room();
        eprintln!(
            "RES {name}: {} MiB held by {:?}, {} by VK_EXT_memory_budget; room under a cap {} MiB, \
             {} with 256 MiB taken",
            own.bytes / MIB,
            own.count,
            device.own_usage().unwrap_or(0) / MIB,
            before / MIB,
            after / MIB
        );
        assert!(before.abs_diff(512 * MIB) <= 16 * MIB, "{name}: {} MiB", before / MIB);
        assert!((before - after).abs_diff(256 * MIB) <= 16 * MIB, "{name}: {before} {after}");
        assert_eq!(ares_gpu::Device::room_of_whole(&device).unwrap(), total.min(cap));
        ares_gpu::set_vulkan_vram_limit(ordinal, None);
        assert!(room() > 512 * MIB, "{name}: without a cap");
        drop(held);
        std::mem::forget(device);
    }
}
