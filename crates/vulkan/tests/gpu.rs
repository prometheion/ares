//! Tests on real devices.
//!
//! Opening a device and running kernels uses the GPUs, which may be busy with
//! a production model. So these tests run only when `ARES_TEST_VULKAN=1` is
//! set and report themselves as skipped otherwise:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test gpu
//! ```
//!
//! `ARES_TEST_GGUF=<model.gguf>` adds a check of the weight kernel against a
//! real Q4_K matrix of that model.
//!
//! The Vulkan validation layers are not needed, and not used unless the
//! environment turns them on (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`);
//! then run with `-- --nocapture` to see what they say.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use ares_core::GgmlType;
use ares_vulkan::{
    Args, DEFAULT_BATCH, Device, DeviceBuffer, DevicePtr, DeviceType, Error, Event, FIRST_BATCH,
    HostFill, HostGate, HostPages, HostRegistration, Kernels, LARGE_ALLOCATION, LargeAllocation,
    MAX_BATCH, Module, PinnedBuffer, Result, StagingBuffer, Stream, Wait, device_count, devices,
    host_bytes_outside_rss, test_devices,
};

struct Gpu {
    device: Device,
    kernels: Kernels,
}

/// The opened devices with their kernels, shared by all tests of this binary so
/// each pipeline is compiled once. `None` when the tests are not enabled.
fn gpus() -> Option<&'static [Gpu]> {
    static GPUS: OnceLock<Option<Vec<Gpu>>> = OnceLock::new();
    GPUS.get_or_init(|| {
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
        Some(
            ordinals
                .into_iter()
                .map(|i| {
                    let device = Device::open(i).expect("open device");
                    let kernels = Kernels::load(&device).expect("load kernels");
                    Gpu { device, kernels }
                })
                .collect(),
        )
    })
    .as_deref()
}

/// Devices of their own, for tests that count what a stream has submitted.
/// Dropping a buffer synchronises its whole device (as `cuMemFree` does),
/// which flushes every stream on it, so the counts of a stream are only exact
/// on a device that no other test thread uses. A logical device costs next to
/// nothing, unlike a CUDA context, so tests can simply open their own.
fn isolated() -> Vec<Gpu> {
    test_devices()
        .unwrap()
        .into_iter()
        .map(|i| {
            let device = Device::open(i).expect("open device");
            let kernels = Kernels::load(&device).expect("load kernels");
            Gpu { device, kernels }
        })
        .collect()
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
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buffer.read(0, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn upload_f32(device: &Device, values: &[f32]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, values.len() as u64 * 4).unwrap();
    buffer.write(0, &f32_bytes(values)).unwrap();
    buffer
}

#[test]
fn describes_devices_without_opening_them() {
    if gpus().is_none() {
        return;
    }
    let infos = devices().unwrap();
    assert_eq!(infos.len() as u32, device_count().unwrap());
    assert!(!infos.is_empty());
    for (i, info) in infos.iter().enumerate() {
        assert_eq!(info.ordinal as usize, i);
        assert!(!info.name.is_empty());
        assert_ne!(info.vendor_id, 0, "{info:?}");
        assert!(info.api_version >= (1, 2, 0), "the engine needs Vulkan 1.2: {info:?}");
        assert!(info.total_memory > 1 << 30, "{info:?}");
        assert_ne!(info.uuid, [0; 16]);
        assert!(info.subgroup_size >= 8, "{info:?}");
        // llvmpipe and the like are never listed.
        assert!(matches!(
            info.device_type,
            DeviceType::Discrete | DeviceType::Integrated | DeviceType::Virtual | DeviceType::Other
        ));
        if info.vendor_id == 0x10de {
            // NVIDIA implements VK_EXT_pci_bus_info.
            let pci = info.pci.expect("an NVIDIA device reports its PCI address");
            let text = pci.to_string();
            assert_eq!(text.len(), "0000:01:00.0".len(), "{text}");
            assert_eq!(text.as_bytes()[4], b':');
            assert_eq!(text.as_bytes()[10], b'.');
        }
    }
    // Two devices are two different GPUs.
    for (i, a) in infos.iter().enumerate() {
        for b in &infos[i + 1..] {
            assert_ne!(a.uuid, b.uuid);
        }
    }
    let missing = infos.len() as u32;
    assert!(matches!(
        Device::open(missing),
        Err(Error::NoSuchDevice { ordinal, count }) if ordinal == missing && count == missing
    ));
}

#[test]
fn buffers_round_trip_and_check_their_bounds() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, .. } in gpus {
        let info = device.mem_info().unwrap();
        assert!(info.free <= info.total);
        assert_eq!(info.total, device.info().total_memory);

        let buffer = DeviceBuffer::new(device, 1 << 20).unwrap();
        let data: Vec<u8> = (0..1usize << 20).map(|i| (i * 31 % 251) as u8).collect();
        buffer.write(0, &data).unwrap();
        let mut back = vec![0u8; data.len()];
        buffer.read(0, &mut back).unwrap();
        assert_eq!(back, data);

        // A window in the middle.
        buffer.write(1000, &[1, 2, 3, 4]).unwrap();
        let mut window = [0u8; 6];
        buffer.read(999, &mut window).unwrap();
        assert_eq!(window, [data[999], 1, 2, 3, 4, data[1004]]);

        assert!(buffer.write((1 << 20) - 3, &[0; 4]).is_err());
        assert!(buffer.read(1 << 20, &mut [0; 1]).is_err());
        assert!(buffer.slice(u64::MAX, 2).is_err());
        assert!(DeviceBuffer::new(device, 0).is_err());
        assert!(StagingBuffer::new(device, 0).is_err());

        // Empty transfers are accepted and do nothing.
        buffer.write(5, &[]).unwrap();
        buffer.read(1 << 20, &mut []).unwrap();
    }
}

/// Transfers go through two 8 MiB slots of staging memory; sizes and offsets
/// around and across the chunk boundaries must all arrive intact.
#[test]
fn large_transfers_cross_chunk_boundaries() {
    let Some(gpus) = gpus() else { return };
    let chunk = 8usize << 20;
    for Gpu { device, .. } in gpus {
        let buffer = DeviceBuffer::new(device, 3 * chunk as u64 + 4096).unwrap();
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        let data: Vec<u8> = (0..buffer.len() as usize).map(|_| (rng.next() >> 33) as u8).collect();
        buffer.write(0, &data).unwrap();
        for (offset, len) in [
            (0, chunk - 1),
            (0, chunk),
            (0, chunk + 1),
            (7, 2 * chunk),
            (13, 2 * chunk + 5),
            (4096, 3 * chunk - 100),
            (0, 3 * chunk + 4096),
            (chunk - 3, 6),
        ] {
            let mut back = vec![0u8; len];
            buffer.read(offset as u64, &mut back).unwrap();
            assert!(back == data[offset..offset + len], "read {len} bytes at {offset}");

            // Write the complement, check, and put the original back.
            let flipped: Vec<u8> = data[offset..offset + len].iter().map(|b| !b).collect();
            buffer.write(offset as u64, &flipped).unwrap();
            let mut check = vec![0u8; len];
            buffer.read(offset as u64, &mut check).unwrap();
            assert!(check == flipped, "write {len} bytes at {offset}");
            // Nothing outside the range was touched.
            if offset > 0 {
                let mut before = [0u8; 1];
                buffer.read(offset as u64 - 1, &mut before).unwrap();
                assert_eq!(before[0], data[offset - 1]);
            }
            let end = offset + len;
            if end < data.len() {
                let mut after = [0u8; 1];
                buffer.read(end as u64, &mut after).unwrap();
                assert_eq!(after[0], data[end]);
            }
            buffer.write(offset as u64, &data[offset..end]).unwrap();
        }
    }
}

/// Page-locked host memory as CUDA's: a pinned buffer and a registration of memory the test
/// mapped, copied from and to at offsets inside them on every device's stream, and memory
/// that is not locked refused.
#[test]
fn page_locked_host_memory_is_copied_from_and_to_on_a_stream() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, .. } in gpus {
        let stream = Stream::new(device).unwrap();
        let mut pinned = PinnedBuffer::new(device, 10_000).unwrap();
        assert!(pinned.iter().all(|b| *b == 0), "zeroed");
        for (i, b) in pinned.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        let dev = DeviceBuffer::new(device, 4096).unwrap();
        // SAFETY: the ranges are inside the pinned buffer and the device buffer.
        unsafe {
            stream.copy_from_host(dev.ptr(), pinned.as_ptr().add(1000), 4096).unwrap();
            stream.copy_to_host(pinned.as_mut_ptr().add(5000), dev.ptr(), 4096).unwrap();
        }
        stream.synchronize().unwrap();
        let want: Vec<u8> = (1000..5096).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(&pinned[5000..9096], &want[..], "{}: the round trip", device.info().name);

        // Memory of the test's own, locked in place: only on a device that takes host pages
        // (AMD's drivers take none, #438; `a_device_that_takes_no_host_pages_refuses_imports_by_name`
        // has their side).
        if !device.imports_host_pages() {
            eprintln!(
                "skipped the registrations: {} takes no host pages in place ({})",
                device.info().name,
                device.host_rule()
            );
            continue;
        }
        let len = 3 * 4096;
        // SAFETY: an anonymous private mapping of `len` bytes, unmapped below.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(map, libc::MAP_FAILED);
        let ptr = map.cast::<u8>();
        // SAFETY: the mapping holds `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(ptr, len).fill(0x5a) };
        {
            // SAFETY: the mapping is page aligned and stays until after the registration.
            let registration = unsafe { HostRegistration::new(device, ptr, len, false) }.unwrap();
            // SAFETY: the ranges are inside the mapping and the device buffer.
            unsafe {
                stream.copy_to_host(ptr.add(4096 + 8), dev.ptr(), 100).unwrap();
            }
            stream.synchronize().unwrap();
            // SAFETY: the mapping holds `len` bytes and the copy has run.
            let got = unsafe { std::slice::from_raw_parts(ptr, len) };
            assert_eq!(&got[4096 + 8..4096 + 108], &want[..100], "into registered memory");
            assert!(got[..4096 + 8].iter().all(|b| *b == 0x5a), "nothing before the copy");
            drop(registration);
        }
        // Not locked (any more): refused, nothing recorded.
        // SAFETY: refused before anything is recorded.
        let refused = unsafe { stream.copy_from_host(dev.ptr(), ptr, 64) };
        assert!(refused.is_err(), "unlocked memory");
        let plain = [0u8; 64];
        // SAFETY: as above.
        let refused = unsafe { stream.copy_from_host(dev.ptr(), plain.as_ptr(), 64) };
        assert!(refused.unwrap_err().to_string().contains("page-locked"));
        // SAFETY: the mapping was made above and nothing uses it any more.
        unsafe { libc::munmap(map, len) };

        // A file mapped read-only (what a model file is), locked with CUDA's `read_only`:
        // refused by name, before the driver is asked (see `HostRegistration::new`).
        let path = std::env::temp_dir().join(format!(
            "ares-vulkan-readonly-{}-{}",
            std::process::id(),
            device.ordinal()
        ));
        std::fs::write(&path, vec![7u8; len]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: a shared read-only mapping of the file's `len` bytes, unmapped below.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                std::os::fd::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        assert_ne!(map, libc::MAP_FAILED);
        // SAFETY: the mapping is page aligned and stays until after the call.
        let refused = unsafe { HostRegistration::new(device, map.cast::<u8>(), len, true) };
        assert!(
            matches!(&refused, Err(Error::Unsupported { reason, .. }) if reason.contains("read-only")),
            "{}: {refused:?}",
            device.info().name
        );
        // SAFETY: the mapping was made above and nothing uses it any more.
        unsafe { libc::munmap(map, len) };
        drop(file);
        std::fs::remove_file(&path).unwrap();
        // The device still allocates and copies after the refusal.
        let after = DeviceBuffer::new(device, 4096).unwrap();
        // SAFETY: the ranges are inside the pinned buffer and the device buffer.
        unsafe { stream.copy_from_host(after.ptr(), pinned.as_ptr(), 4096).unwrap() };
        stream.synchronize().unwrap();
        let mut got = vec![0u8; 4096];
        after.read(0, &mut got).unwrap();
        let first: Vec<u8> = (0..4096).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(got, first, "{}: after the refusal", device.info().name);
    }
}

/// The host's mean time in a submission of one small command, over `submits` submissions, the
/// least of three rounds (other work on the machine only adds to it).
fn submit_ns(stream: &Stream, target: &DeviceBuffer, submits: u32) -> f64 {
    let mut least = f64::INFINITY;
    for _ in 0..3 {
        stream.synchronize().unwrap();
        stream.take_profile().unwrap();
        for _ in 0..submits {
            // SAFETY: the 4096 bytes are the whole live buffer.
            unsafe { stream.fill(target.ptr(), 1, 4096).unwrap() };
            stream.flush().unwrap();
        }
        stream.synchronize().unwrap();
        let profile = stream.take_profile().unwrap().expect("a profiled stream");
        assert!(profile.submits >= u64::from(submits), "{} submits", profile.submits);
        least = least.min(profile.submit_ns as f64 / profile.submits as f64);
    }
    least
}

/// The driver's cached host memory from `allocate`, or `None` where `device` has none
/// (`Error::Unsupported`, as on Intel's driver), printed as skipped. Other errors fail.
fn cached_host<T>(name: &str, allocate: impl FnOnce() -> Result<T>) -> Result<Option<T>> {
    match allocate() {
        Ok(value) => Ok(Some(value)),
        Err(error @ Error::Unsupported { .. }) => {
            eprintln!("skipped on {name}: {error}");
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// #182: a submission costs the host no more with much page-locked memory for the device than
/// without. On RADV an import of host pages is named in every submission and amdgpu looks up
/// every one of its pages each time, so after a long sequence had locked its checkpoints
/// (about a GiB) every submission of a step cost milliseconds and a step of one row 100 ms of
/// the host (an RX 9070 XT). Memory that the driver allocates for the device is in no
/// submission's list. The same bytes as an import of the test's own memory are measured too,
/// and only reported: that is the cost the engine no longer pays.
#[test]
fn a_submission_costs_the_host_no_more_with_much_memory_locked_for_the_device() {
    let Some(gpus) = gpus() else { return };
    const SUBMITS: u32 = 200;
    const CHUNK: usize = 128 << 20;
    const CHUNKS: usize = 8;
    for Gpu { device, .. } in gpus {
        let name = &device.info().name;
        if let Err(error) = device.profile_streams(true) {
            eprintln!("skipped on {name}: {error}");
            continue;
        }
        let stream = Stream::new(device).unwrap();
        device.profile_streams(false).unwrap();
        let target = DeviceBuffer::new(device, 4096).unwrap();
        let fresh = submit_ns(&stream, &target, SUBMITS);
        let locked: Vec<PinnedBuffer> =
            (0..CHUNKS).map(|_| PinnedBuffer::for_device(device, CHUNK).unwrap()).collect();
        assert!(locked.iter().all(|b| !b.is_import()), "the device's own memory");
        let with_pinned = submit_ns(&stream, &target, SUBMITS);
        drop(locked);
        // The same bytes as the driver's cached memory, which the tier and the far pool take
        // on a device that takes no host pages (#438).
        let allocated = cached_host(name, || -> Result<Vec<PinnedBuffer>> {
            (0..CHUNKS).map(|_| PinnedBuffer::allocated(device, CHUNK, HostFill::Any)).collect()
        })
        .unwrap();
        let with_allocated = allocated.as_ref().map(|_| submit_ns(&stream, &target, SUBMITS));
        drop(allocated);
        if let Some(with_allocated) = with_allocated {
            eprintln!(
                "{name}: a submission takes the host {:.1} us with {} MiB of the driver's cached \
                 memory ({})",
                with_allocated / 1e3,
                (CHUNK * CHUNKS) >> 20,
                device.host_rule()
            );
            assert!(
                with_allocated <= 2.0 * fresh + 50_000.0,
                "{name}: a submission takes {:.1} us with {} MiB of the driver's cached memory, \
                 {:.1} us without",
                with_allocated / 1e3,
                (CHUNK * CHUNKS) >> 20,
                fresh / 1e3
            );
        }
        if !device.imports_host_pages() {
            // The device takes no imports, so there is no cost of them to compare with.
            continue;
        }
        // The same bytes as imports of host pages: what every checkpoint cost before.
        let len = CHUNK * CHUNKS;
        // SAFETY: an anonymous private mapping of `len` bytes, unmapped below.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        assert_ne!(map, libc::MAP_FAILED);
        let imports: Vec<HostRegistration> = (0..CHUNKS)
            // SAFETY: each piece is page aligned inside the mapping, which outlives the locks.
            .map(|i| unsafe {
                HostRegistration::new(device, map.cast::<u8>().add(i * CHUNK), CHUNK, false)
                    .unwrap()
            })
            .collect();
        let with_imports = submit_ns(&stream, &target, SUBMITS);
        drop(imports);
        // SAFETY: mapped above; nothing uses it any more.
        unsafe { libc::munmap(map, len) };
        eprintln!(
            "{name}: a submission takes the host {:.1} us fresh, {:.1} us with {} MiB of pinned \
             memory for the device, {:.1} us with as much host memory imported",
            fresh / 1e3,
            with_pinned / 1e3,
            len >> 20,
            with_imports / 1e3
        );
        assert!(
            with_pinned <= 2.0 * fresh + 50_000.0,
            "{name}: a submission takes {:.1} us with {} MiB pinned for the device, {:.1} us \
             without",
            with_pinned / 1e3,
            len >> 20,
            fresh / 1e3
        );
    }
}

/// What the kernel counts of the driver's memory for the host in the process's resident set is
/// what `Device::host_memory_in_rss` says, and the bytes outside it are summed
/// (`host_bytes_outside_rss`): the engine's view of the machine's memory adds them to the
/// process's own (#438). Measured on 256 MiB that the CPU writes.
#[test]
fn the_rss_counts_the_drivers_host_memory_as_the_rule_says() {
    let Some(gpus) = gpus() else { return };
    const LEN: usize = 256 << 20;
    let rss = || -> i64 {
        let text = std::fs::read_to_string("/proc/self/statm").unwrap();
        text.split_whitespace().nth(1).unwrap().parse::<i64>().unwrap() * 4096
    };
    for Gpu { device, .. } in gpus {
        let name = &device.info().name;
        let (before, outside) = (rss(), host_bytes_outside_rss());
        let Some(buffer) =
            cached_host(name, || PinnedBuffer::allocated(device, LEN, HostFill::Zero)).unwrap()
        else {
            continue;
        };
        let (during, counted) = (rss(), host_bytes_outside_rss());
        let delta = during - before;
        eprintln!(
            "{name} ({}, driver id {}): 256 MiB of the driver's host memory, written: resident \
             set {:+} MiB; counted outside it {} MiB; the rule says {}",
            device.host_rule(),
            device.info().driver_id,
            delta >> 20,
            (counted - outside) >> 20,
            if device.host_memory_in_rss() { "in the set" } else { "outside it" },
        );
        assert_eq!(
            delta > (LEN as i64) * 3 / 4,
            device.host_memory_in_rss(),
            "{name}: the resident set grew {delta} bytes, the rule says {}",
            device.host_memory_in_rss()
        );
        let outside_expected = if device.host_memory_in_rss() { 0 } else { LEN as u64 };
        assert_eq!(counted - outside, outside_expected, "{name}: bytes counted outside");
        drop(buffer);
        assert_eq!(host_bytes_outside_rss(), outside, "{name}: given back with the buffer");
    }
}

/// #438: memory the driver allocates for the host, cached for the CPU: the tier of experts and
/// the far pool on a device that takes no host pages. The CPU writes it, the device copies from
/// and to it and its kernels reach it at an address of its own, and what comes back is what the
/// CPU wrote. `HostFill::Zero` gives zeros.
#[test]
fn memory_the_driver_allocates_for_the_host_is_cached_and_copied_from_and_to() {
    let Some(gpus) = gpus() else { return };
    const LEN: usize = 64 << 20;
    for Gpu { device, .. } in gpus {
        let name = &device.info().name;
        let stream = Stream::new(device).unwrap();
        let Some(mut source) =
            cached_host(name, || PinnedBuffer::allocated(device, LEN, HostFill::Any)).unwrap()
        else {
            continue;
        };
        assert!(!source.is_import(), "{name}: the driver's own memory");
        let begun = Instant::now();
        for (i, byte) in source.iter_mut().enumerate() {
            *byte = (i * 31 + i / 4096) as u8;
        }
        let wrote = begun.elapsed();
        let begun = Instant::now();
        let sum: u64 = source.iter().map(|b| u64::from(*b)).sum();
        let read = begun.elapsed();
        eprintln!(
            "{name} ({}): the CPU wrote {} MiB of the driver's cached memory in {wrote:.1?} and \
             read it in {read:.1?} (sum {sum})",
            device.host_rule(),
            LEN >> 20
        );
        let dev = DeviceBuffer::new(device, LEN as u64).unwrap();
        let Some(mut back) =
            cached_host(name, || PinnedBuffer::allocated(device, LEN, HostFill::Zero)).unwrap()
        else {
            continue;
        };
        assert!(back.iter().all(|b| *b == 0), "{name}: zeroed on request");
        assert!(source.device_ptr(device).is_ok(), "{name}: the kernels' address");
        assert!(back.device_ptr(device).is_ok(), "{name}: the kernels' address");
        // SAFETY: the ranges are the whole buffers.
        unsafe {
            stream.copy_from_host(dev.ptr(), source.as_ptr(), LEN).unwrap();
            stream.copy_to_host(back.as_mut_ptr(), dev.ptr(), LEN).unwrap();
        }
        stream.synchronize().unwrap();
        assert!(back[..] == source[..], "{name}: the round trip changed the bytes");
        // Inside the buffer, at offsets that are no multiple of anything.
        let Some(mut part) =
            cached_host(name, || PinnedBuffer::allocated(device, 1 << 20, HostFill::Zero)).unwrap()
        else {
            continue;
        };
        // SAFETY: both ranges are inside the buffers.
        unsafe {
            stream
                .copy_to_host(part.as_mut_ptr().add(12_345), dev.ptr().offset(777), 5000)
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(&part[12_345..12_345 + 5000], &source[777..777 + 5000], "{name}: a part");
        assert!(part[..12_345].iter().all(|b| *b == 0), "{name}: nothing before the copy");
        // The device does not reach another device's allocation.
        if gpus.len() > 1 {
            let other = gpus.iter().find(|g| g.device.ordinal() != device.ordinal()).unwrap();
            assert!(source.device_ptr(&other.device).is_err(), "{name}: one device's own memory");
        }
        // The count of a piece's own address is its range.
        assert!(ares_vulkan::reaches(device, source.as_ptr(), LEN));
        assert!(!ares_vulkan::reaches(device, source.as_ptr(), LEN + 1));
    }
}

/// #438: a pinned buffer that several devices share (a step's record) is an import into each
/// device that can import, whatever the rule says of the caller's own pages: every device reaches
/// it, as on main. Every other pinned buffer is the device's own memory where the device takes no
/// host pages, however many devices are open: an import into an AMD card costs every submission
/// on it. Where only one device is open both are that device's own memory.
#[test]
fn a_shared_pinned_buffer_reaches_each_device_and_a_pinned_buffer_stays_its_devices_own() {
    let Some(gpus) = gpus() else { return };
    let first = &gpus[0].device;
    if gpus.len() < 2 {
        let alone = PinnedBuffer::shared(first, 1 << 20).unwrap();
        assert!(!alone.is_import(), "the only device open has memory of its own");
        let plain = PinnedBuffer::new(first, 1 << 20).unwrap();
        assert!(!plain.is_import(), "the only device open has memory of its own");
        eprintln!("skipped the rest: one device");
        return;
    }
    let shared = PinnedBuffer::shared(first, 1 << 20).unwrap();
    assert!(shared.is_import(), "several devices share it");
    for Gpu { device, .. } in gpus {
        assert!(
            shared.device_ptr(device).is_ok(),
            "{} ({}) does not reach the shared buffer",
            device.info().name,
            device.host_rule()
        );
        assert!(ares_vulkan::reaches(device, shared.as_ptr(), 1 << 20));
        // The device's own buffer: an import only where the device takes host pages.
        let own = PinnedBuffer::new(device, 1 << 20).unwrap();
        assert_eq!(
            own.is_import(),
            device.imports_host_pages(),
            "{} ({}): PinnedBuffer::new with several devices open",
            device.info().name,
            device.host_rule()
        );
        assert!(own.device_ptr(device).is_ok(), "{}: its own address", device.info().name);
        if !device.imports_host_pages() {
            for other in gpus.iter().filter(|g| g.device.ordinal() != device.ordinal()) {
                assert!(
                    own.device_ptr(&other.device).is_err(),
                    "{}'s own buffer is not the other devices'",
                    device.info().name
                );
            }
        }
    }
}

/// #438: a device that takes no host pages (AMD's drivers, or any device under
/// `ARES_TEST_VULKAN_HOST_PAGES=allocated`) refuses imports by name, as `Unsupported`, never as
/// `Invalid` (the mesh stops at once on that); a pinned buffer is its own memory where the device
/// is the only one open.
#[test]
fn a_device_that_takes_no_host_pages_refuses_imports_by_name() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, .. } in gpus {
        let name = &device.info().name;
        if device.imports_host_pages() {
            eprintln!("skipped: {name} takes host pages in place ({})", device.host_rule());
            continue;
        }
        eprintln!("{name}: {}", device.host_rule());
        let named = |result: Result<()>, what: &str| match result {
            Err(Error::Unsupported { reason, .. }) => {
                assert!(reason.contains("takes no host pages in place"), "{what}: {reason}");
                assert!(reason.contains(&device.host_rule().to_string()), "{what}: {reason}");
            }
            other => panic!("{name}: {what} gave {other:?}, not Unsupported"),
        };
        let pages = std::sync::Arc::new(HostPages::new(&[device], 4096).unwrap());
        // SAFETY: the pages are a page long and stay allocated through the calls.
        unsafe {
            named(
                HostRegistration::new(device, pages.as_ptr(), 4096, false).map(drop),
                "HostRegistration::new",
            );
            named(
                HostRegistration::mapped(device, pages.as_ptr(), 4096).map(drop),
                "HostRegistration::mapped",
            );
        }
        // A pinned buffer is the device's own memory, not an import, whatever other devices are
        // open (`PinnedBuffer::shared` is the one that several devices import).
        let pinned = PinnedBuffer::new(device, 4096).unwrap();
        assert!(!pinned.is_import(), "{name}: PinnedBuffer::new");
        assert!(pinned.device_ptr(device).is_ok(), "{name}: its own address");
    }
}

/// The prompt cache writes its pages to the drive with direct I/O straight from memory pinned
/// for the device. Where the kernel cannot pin that mapping for I/O (amdgpu maps it with
/// `VM_IO | VM_PFNMAP`), direct I/O must fail with `EFAULT`, the error on which `ares-store`
/// carries the bytes through its transit buffer; any other error would send them through the
/// page cache. Where it works, the bytes must come back.
#[test]
fn direct_io_on_memory_pinned_for_the_device_works_or_fails_with_efault() {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};

    let Some(gpus) = gpus() else { return };
    const LEN: usize = 1 << 20;
    let dir = std::env::temp_dir().join(format!("ares-vulkan-direct-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pages");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_DIRECT)
        .open(&path);
    let Ok(file) = file else {
        eprintln!("skipped: the temp dir's filesystem has no direct I/O");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    for Gpu { device, .. } in gpus {
        let name = &device.info().name;
        let mut source = PinnedBuffer::for_device(device, LEN).unwrap();
        for (i, byte) in source.iter_mut().enumerate() {
            *byte = (i * 31 + i / 4096) as u8;
        }
        let written = file.write_all_at(&source, 0);
        if written.is_err() {
            // The bytes on the drive for the read, through the page cache.
            std::fs::write(&path, &source[..]).unwrap();
        }
        let mut back = PinnedBuffer::for_device(device, LEN).unwrap();
        let read = file.read_exact_at(&mut back, 0);
        eprintln!(
            "{name}: direct I/O from memory pinned for the device: {written:?}, into it: {read:?}"
        );
        for error in [written.as_ref().err(), read.as_ref().err()].into_iter().flatten() {
            assert_eq!(error.raw_os_error(), Some(libc::EFAULT), "{name}: {error}");
        }
        if read.is_ok() {
            assert!(back[..] == source[..], "{name}: the bytes came back changed");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Page-locked memory is portable, as CUDA's: one buffer made with the first device is copied
/// from and to on the stream of every device (the runtime keeps one for all its cards).
#[test]
fn page_locked_host_memory_is_copied_on_every_device() {
    let Some(gpus) = gpus() else { return };
    if gpus.len() < 2 {
        eprintln!("skipped: one device");
        return;
    }
    if let Some(refuses) = gpus.iter().find(|g| !g.device.imports_host_pages()) {
        eprintln!(
            "skipped: {} takes no host pages in place ({})",
            refuses.device.info().name,
            refuses.device.host_rule()
        );
        return;
    }
    let len = 4096 * gpus.len();
    let mut pinned = PinnedBuffer::new(&gpus[0].device, 2 * len).unwrap();
    for (i, b) in pinned[..len].iter_mut().enumerate() {
        *b = (i * 11 % 253) as u8;
    }
    let streams: Vec<Stream> = gpus.iter().map(|g| Stream::new(&g.device).unwrap()).collect();
    let buffers: Vec<DeviceBuffer> =
        gpus.iter().map(|g| DeviceBuffer::new(&g.device, 4096).unwrap()).collect();
    for (i, (stream, dev)) in streams.iter().zip(&buffers).enumerate() {
        // SAFETY: the ranges are inside the pinned buffer and the device buffer.
        unsafe {
            stream.copy_from_host(dev.ptr(), pinned.as_ptr().add(4096 * i), 4096).unwrap();
            stream.copy_to_host(pinned.as_mut_ptr().add(len + 4096 * i), dev.ptr(), 4096).unwrap();
        }
    }
    for stream in &streams {
        stream.synchronize().unwrap();
    }
    let (sent, back) = pinned.split_at(len);
    for (i, gpu) in gpus.iter().enumerate() {
        let range = 4096 * i..4096 * (i + 1);
        assert_eq!(
            &back[range.clone()],
            &sent[range],
            "{}: the round trip",
            gpu.device.info().name
        );
    }
}

#[test]
fn an_allocation_that_cannot_fit_is_reported_as_out_of_memory() {
    let Some(gpus) = gpus() else { return };
    let device = &gpus[0].device;
    // A device whose largest buffer is below the request refuses it by that name first (#257:
    // Mesa's ANV, 4 GiB); the request must be one the driver could make.
    if device.max_buffer_size() < 1 << 40 {
        eprintln!("{}: largest buffer below 1 TiB, skipped", device.info().name);
        return;
    }
    let error = DeviceBuffer::new(device, 1 << 40).unwrap_err();
    assert!(error.is_out_of_memory(), "{error}");
}

#[test]
fn large_allocations_take_device_memory_and_are_described() {
    let Some(gpus) = gpus() else { return };
    static SEEN: Mutex<Vec<LargeAllocation>> = Mutex::new(Vec::new());
    ares_vulkan::on_large_allocation(|a| SEEN.lock().unwrap().push(a.clone()));
    for gpu in gpus {
        let device = &gpu.device;
        let name = &device.info().name;
        let layout = device.memory_layout();
        let ty = layout.device_buffers.expect("a memory type for device buffers");
        let heap = &layout.heaps[layout.types[ty as usize].heap as usize];
        assert!(heap.device_local, "{name}: device buffers take a type of heap {heap:?}");
        let staging = layout.staging.expect("a memory type for staging buffers");
        assert!(layout.types[staging as usize].flags.contains("HOST_VISIBLE"), "{name}");
        // A large buffer is described; a small one is not.
        let bytes = LARGE_ALLOCATION * 2;
        let before = SEEN.lock().unwrap().len();
        let large = DeviceBuffer::new(device, bytes).unwrap();
        let small = DeviceBuffer::new(device, 1 << 20).unwrap();
        let seen: Vec<LargeAllocation> = SEEN.lock().unwrap()[before..].to_vec();
        assert_eq!(seen.len(), 1, "{name}: {seen:?}");
        let a = &seen[0];
        assert_eq!((a.device, a.memory_type), (device.ordinal(), ty), "{name}");
        assert!(a.bytes >= bytes && a.type_flags.contains("DEVICE_LOCAL"), "{name}: {a:?}");
        assert!(a.heap_flags.contains("DEVICE_LOCAL"), "{name}: {a:?}");
        // Memory that is free is not waited for, and lives where it was allocated.
        assert!(a.waited < std::time::Duration::from_millis(100), "{name}: {a:?}");
        assert_eq!(a.displaced.unwrap_or(0), 0, "{name}: {a:?}");
        assert!(!a.retried, "{name}: {a:?}");
        // On unified memory nothing is counted as displaced: the heap is system memory (#207).
        if device.unified_memory() {
            assert_eq!(a.displaced, None, "{name}: {a:?}");
        }
        // A buffer beyond the device's largest is refused by name before the driver is asked
        // (#257).
        let limit = device.max_buffer_size();
        assert!(limit >= 1 << 30, "{name}: the largest buffer is {limit} bytes");
        if limit < u64::MAX {
            let error = DeviceBuffer::new(device, limit + 1).unwrap_err().to_string();
            assert!(error.contains("maxBufferSize"), "{name}: {error}");
        }
        eprintln!("{name}: unified memory {}, largest buffer {limit}", device.unified_memory());
        let kernel = device.kernel_memory();
        eprintln!("{name}: {a:?}; the kernel's count {kernel:?}");
        assert!(kernel.and_then(|k| k.displaced()).unwrap_or(0) < bytes, "{name}");
        drop((large, small));
    }
}

/// A stream holds a batch to its budget of device time by the cost per command it measured
/// (#255): copies of 256 MiB, each longer than a budget of a millisecond, go one a batch once the
/// first batch was measured, where the stream's size would have taken them in a few batches.
/// The stream's own budget (half a second) keeps them in batches as before.
#[test]
fn a_stream_holds_its_batches_to_a_budget_of_device_time() {
    if gpus().is_none() {
        return;
    }
    for Gpu { device, .. } in &isolated() {
        if device.profile_streams(true).is_err() {
            eprintln!("{}: no timestamps, skipped", device.info().name);
            continue;
        }
        let len = 256usize << 20;
        let a = DeviceBuffer::new(device, len as u64).unwrap();
        let b = DeviceBuffer::new(device, len as u64).unwrap();
        let run = |stream: &Stream, copies: u32| {
            stream.take_profile().unwrap();
            for _ in 0..copies {
                // SAFETY: two whole buffers of `len` bytes, alive until the synchronisation.
                unsafe { stream.copy(b.ptr(), a.ptr(), len).unwrap() };
            }
            stream.synchronize().unwrap();
            stream.take_profile().unwrap().expect("a profiled stream").submits
        };
        let short =
            Stream::with_batch_and_budget(device, DEFAULT_BATCH, Duration::from_millis(1)).unwrap();
        // The first run measures the cost; the second is held to it.
        run(&short, 16);
        let submits = run(&short, 48);
        let usual = Stream::new(device).unwrap();
        run(&usual, 16);
        let usual_submits = run(&usual, 48);
        let name = &device.info().name;
        eprintln!("{name}: 48 copies of 256 MiB in {submits} batches, {usual_submits} as usual");
        assert!(submits >= 40, "{name}: {submits} batches");
        assert!(usual_submits <= 8, "{name}: {usual_submits} batches");
        device.profile_streams(false).unwrap();
    }
}

/// Whether the device's queue writes timestamps (a stream's clock, #255).
fn timestamps(device: &Device) -> bool {
    let on = device.profile_streams(true).is_ok();
    device.profile_streams(false).unwrap();
    on
}

/// Review 1 of #255: a heavy run of work after light ones, with no warm-up of the heavy work,
/// is held before its cost is measured. Light runs measure microseconds a command, so their
/// cost alone would size the heavy run's batches 16, 32, 64 and 16 copies of 64 MiB (four
/// batches, each but the first past a budget of 4 ms); the host records all 128 copies before
/// the first batch has finished, so the batches hold 16 copies at most until one is measured
/// and fewer after: at least eight batches.
#[test]
fn a_heavy_run_after_light_ones_is_held_before_its_cost_is_measured() {
    if gpus().is_none() {
        return;
    }
    for Gpu { device, .. } in &isolated() {
        if !timestamps(device) {
            eprintln!("{}: no timestamps, skipped", device.info().name);
            continue;
        }
        let stream =
            Stream::with_batch_and_budget(device, DEFAULT_BATCH, Duration::from_millis(4)).unwrap();
        let len = 64usize << 20;
        let a = DeviceBuffer::new(device, len as u64).unwrap();
        let b = DeviceBuffer::new(device, len as u64).unwrap();
        // Light runs: fills of 4 KiB.
        for _ in 0..3 {
            for _ in 0..512 {
                // SAFETY: 4 KiB of a buffer of `len` bytes, alive until the synchronisation.
                unsafe { stream.fill(a.ptr(), 1, 4096).unwrap() };
            }
            stream.synchronize().unwrap();
        }
        let light = stream.submissions();
        let heavy = 128u32;
        for _ in 0..heavy {
            // SAFETY: two whole buffers of `len` bytes, alive until the synchronisation.
            unsafe { stream.copy(b.ptr(), a.ptr(), len).unwrap() };
        }
        stream.synchronize().unwrap();
        let submits = stream.submissions() - light;
        let name = &device.info().name;
        eprintln!("{name}: 3 x 512 fills in {light} batches, {heavy} copies in {submits}");
        assert!(submits >= u64::from(heavy / FIRST_BATCH), "{name}: {submits} batches");
    }
}

/// Work behind a [`HostGate`] waits in the queue until the host opens the gate (#214): the
/// work before the gate has run, the work after it has not, and opening the gate lets it run.
/// A gate dropped while work waits for it opens first, so nothing waits for good.
#[test]
fn work_behind_a_host_gate_waits_for_the_host() {
    if gpus().is_none() {
        return;
    }
    for Gpu { device, .. } in &isolated() {
        let name = &device.info().name;
        let stream = Stream::new(device).unwrap();
        let gate = HostGate::new(device).unwrap();
        let a = DeviceBuffer::new(device, 4096).unwrap();
        let before = Event::new(device).unwrap();
        let after = Event::new(device).unwrap();
        // SAFETY: the whole buffer, alive until the synchronisation below.
        unsafe { stream.fill(a.ptr(), 1, 4096).unwrap() };
        before.record(&stream).unwrap();
        gate.wait(&stream, 1).unwrap();
        // SAFETY: as above.
        unsafe { stream.fill(a.ptr(), 2, 4096).unwrap() };
        after.record(&stream).unwrap();
        // Nothing else may use the queue while the gate is closed: a synchronous read would
        // queue behind the waiting batch. The events tell.
        before.synchronize().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert!(!after.is_done().unwrap(), "{name}: the work behind the gate ran");
        gate.open(1).unwrap();
        stream.synchronize().unwrap();
        let mut bytes = [0u8; 16];
        a.read(0, &mut bytes).unwrap();
        assert_eq!(bytes, [2; 16], "{name}");
        assert_eq!(gate.value().unwrap(), 1, "{name}");
        // A gate dropped while work waits for it opens first.
        gate.wait(&stream, 5).unwrap();
        // SAFETY: as above.
        unsafe { stream.fill(a.ptr(), 3, 4096).unwrap() };
        stream.flush().unwrap();
        drop(gate);
        stream.synchronize().unwrap();
    }
}

#[test]
fn a_stream_runs_its_work_in_order() {
    if gpus().is_none() {
        return;
    }
    for Gpu { device, .. } in &isolated() {
        let stream = Stream::new(device).unwrap();
        let len = 4usize << 20;
        let a = DeviceBuffer::new(device, len as u64).unwrap();
        let b = DeviceBuffer::new(device, len as u64).unwrap();
        let mut staging_in = StagingBuffer::new(device, len).unwrap();
        let staging_out = StagingBuffer::new(device, len).unwrap();
        for (i, byte) in staging_in.iter_mut().enumerate() {
            *byte = (i % 253) as u8;
        }
        let done = Event::new(device).unwrap();

        // SAFETY: all ranges are whole buffers of `len` bytes on this device
        // that outlive the synchronisation below; the staging buffers are not
        // touched until then.
        unsafe {
            stream.fill(a.ptr(), 7, len).unwrap();
            stream.copy_from_staging(a.ptr(), &staging_in, 0, len).unwrap();
            stream.copy(b.ptr(), a.ptr(), len).unwrap();
            stream.fill(a.ptr(), 9, len).unwrap();
            stream.copy_to_staging(&staging_out, 0, b.ptr(), len).unwrap();
        }
        // Nothing has reached the device yet: five commands are recorded.
        assert_eq!(stream.pending_commands(), 5);
        assert_eq!(stream.submissions(), 0);
        done.record(&stream).unwrap();
        // Recording the event submitted them.
        assert_eq!(stream.pending_commands(), 0);
        assert_eq!(stream.submissions(), 1);
        done.synchronize().unwrap();
        assert!(done.is_done().unwrap());
        stream.synchronize().unwrap();
        assert!(stream.is_idle().unwrap());

        // The host data went through `a` into `b` before `a` was overwritten.
        assert_eq!(&staging_out[..], &staging_in[..]);
        let mut first = [0u8; 16];
        a.read(0, &mut first).unwrap();
        assert_eq!(first, [9; 16]);
    }
}

#[test]
fn copies_and_fills_refuse_what_vulkan_cannot_do() {
    if gpus().is_none() {
        return;
    }
    // A logical device of its own, and no second buffer yet when past-the-end is checked:
    // another allocation may be adjacent to `buffer`, and a pointer at its end would then
    // be inside the other buffer (#155).
    for Gpu { device, .. } in &isolated() {
        let stream = Stream::new(device).unwrap();
        let buffer = DeviceBuffer::new(device, 1 << 16).unwrap();
        let staging = StagingBuffer::new(device, 1 << 10).unwrap();
        let outside = DevicePtr::NULL;
        let past_the_end = buffer.ptr().offset(1 << 16);
        // SAFETY: every call is refused before anything is recorded.
        unsafe {
            // Addresses that are not inside one live buffer.
            assert!(stream.fill(outside, 0, 16).is_err());
            assert!(stream.fill(past_the_end, 0, 4).is_err());
            assert!(stream.fill(buffer.ptr().offset((1 << 16) - 4), 0, 8).is_err());
            assert!(stream.copy(buffer.ptr(), outside, 16).is_err());
            assert!(stream.copy(outside, buffer.ptr(), 16).is_err());
        }
        let other = DeviceBuffer::new(device, 1 << 16).unwrap();
        // SAFETY: every call is refused before anything is recorded.
        unsafe {
            // A copy cannot straddle two buffers even if they were adjacent.
            assert!(stream.copy(other.ptr(), buffer.ptr().offset(1 << 15), 1 << 16).is_err());
            // Fills are in whole, aligned 32-bit words.
            assert!(stream.fill(buffer.ptr().offset(1), 0, 8).is_err());
            assert!(stream.fill(buffer.ptr(), 0, 6).is_err());
            // Overlapping ranges of one buffer.
            assert!(stream.copy(buffer.ptr().offset(8), buffer.ptr(), 16).is_err());
            // Staging bounds.
            assert!(stream.copy_from_staging(buffer.ptr(), &staging, 1000, 25).is_err());
            assert!(stream.copy_to_staging(&staging, usize::MAX, buffer.ptr(), 2).is_err());
        }
        // Nothing was recorded for any of them.
        assert_eq!(stream.pending_commands(), 0);

        // Adjacent ranges of one buffer are not an overlap.
        // SAFETY: both ranges are inside `buffer`.
        unsafe {
            stream.copy(buffer.ptr().offset(16), buffer.ptr(), 16).unwrap();
            // Zero-length operations do nothing, even on bad addresses.
            stream.copy(outside, outside, 0).unwrap();
            stream.fill(outside, 0, 0).unwrap();
        }
        stream.synchronize().unwrap();
    }
}

/// NVIDIA keeps its paths, and a device is opened with `VK_EXT_device_fault` where the driver
/// lists it and is safe to ask: the gate trusts NVIDIA's proprietary driver on cards with
/// matrices (so the load runs no check), the extension changes nothing in submissions, and the
/// kernels run and finish as before. (The driver is never asked for a report here: the
/// specification allows `vkGetDeviceFaultInfoEXT` on a lost device only, and a real loss is never
/// provoked, because the cards also run the owner's production.)
#[test]
fn nvidia_keeps_its_paths_and_a_device_works_with_the_fault_extension_on() {
    let Some(gpus) = gpus() else { return };
    let reports = ares_vulkan::device_reports().unwrap();
    let switched = std::env::var_os("ARES_TEST_VULKAN_CHECK_MATRICES").is_some();
    for Gpu { device, kernels } in gpus {
        let info = device.info();
        let report = &reports[info.ordinal as usize];
        // NVIDIA's proprietary driver (VkDriverId 4) lists the fault extension with its
        // feature; Qualcomm's own driver (VkDriverId 8) is never asked (llama.cpp #30649).
        let nvidia = info.vendor_id == 0x10de && info.driver_id == 4;
        if nvidia {
            assert!(report.device_faults, "{}: the fault extension is off", info.name);
        }
        if info.vendor_id == 0x5143 && info.driver_id == 8 {
            assert!(!report.device_faults, "{}: asked of Qualcomm's own driver", info.name);
        }
        // On NVIDIA's proprietary driver with matrices the gate trusts the kernels it was
        // tested with, and the load runs no check. (With the test switch every device is
        // checked: the whole suite also runs that way.)
        if nvidia && !report.cooperative_matrix.is_empty() && !switched {
            let family = kernels.prefill_family().expect("prefill kernels on a card with matrices");
            assert!(
                matches!(report.matrix_gate, ares_vulkan::MatrixGate::Trusted(_)),
                "{}: {:?}",
                info.name,
                report.matrix_gate
            );
            assert_eq!(family.matrix_check, ares_vulkan::MatrixCheck::NotChecked, "{}", info.name);
        }
        eprintln!(
            "{}: matrix gate {:?}, device faults {}",
            info.name, report.matrix_gate, report.device_faults
        );
        // Submission works with the extension on.
        let stream = Stream::new(device).unwrap();
        let n = 4096u32;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let (dx, dy) = (upload_f32(device, &x), upload_f32(device, &x));
        // SAFETY: both buffers hold `n` values on this device.
        unsafe { kernels.add_f32(&stream, dy.ptr(), dx.ptr(), n).unwrap() };
        stream.synchronize().unwrap();
        device.synchronize().unwrap();
        let want: Vec<f32> = x.iter().map(|v| v + v).collect();
        assert_eq!(read_f32(&dy, n as usize), want);
    }
}

#[test]
fn add_and_rms_norm_match_the_cpu() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();

        // Sizes around the block and warp boundaries.
        for n in [1u32, 31, 32, 255, 256, 257, 2560, 10240] {
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let (dx, dy) = (upload_f32(device, &x), upload_f32(device, &y));
            // SAFETY: both buffers hold `n` values on this device.
            unsafe { kernels.add_f32(&stream, dy.ptr(), dx.ptr(), n).unwrap() };
            stream.synchronize().unwrap();
            let got = read_f32(&dy, n as usize);
            let want: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
            assert_eq!(got, want, "add, n = {n}");
            // The sum into a third buffer, and into one of its operands.
            let out = DeviceBuffer::new(device, u64::from(n) * 4).unwrap();
            // SAFETY: the buffers hold `n` values on this device.
            unsafe { kernels.add_to_f32(&stream, out.ptr(), dx.ptr(), dy.ptr(), n).unwrap() };
            stream.synchronize().unwrap();
            let twice: Vec<f32> = x.iter().zip(&want).map(|(a, b)| a + b).collect();
            assert_eq!(read_f32(&out, n as usize), twice, "add into a third buffer, n = {n}");
            // SAFETY: as above.
            unsafe { kernels.add_to_f32(&stream, dx.ptr(), dx.ptr(), dy.ptr(), n).unwrap() };
            stream.synchronize().unwrap();
            assert_eq!(read_f32(&dx, n as usize), twice, "add into an operand, n = {n}");
        }

        for (n, rows) in [(32u32, 1u32), (160, 3), (2560, 4), (10240, 2), (1000, 5)] {
            let total = (n * rows) as usize;
            let x: Vec<f32> = (0..total).map(|_| rng.unit() * 3.0).collect();
            let weight: Vec<f32> = (0..n).map(|_| rng.unit() + 1.5).collect();
            let (dx, dw) = (upload_f32(device, &x), upload_f32(device, &weight));
            let dy = DeviceBuffer::new(device, total as u64 * 4).unwrap();
            let eps = 1e-6f32;
            for with_weight in [true, false] {
                let w = if with_weight { dw.ptr() } else { DevicePtr::NULL };
                // SAFETY: the buffers hold `rows * n` and `n` values on this device.
                unsafe {
                    kernels.rms_norm_f32(&stream, dx.ptr(), w, dy.ptr(), n, rows, eps).unwrap();
                }
                stream.synchronize().unwrap();
                let got = read_f32(&dy, total);
                for row in 0..rows as usize {
                    let xr = &x[row * n as usize..][..n as usize];
                    let mean: f64 =
                        xr.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / f64::from(n);
                    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
                    for (i, value) in xr.iter().enumerate() {
                        let w = if with_weight { f64::from(weight[i]) } else { 1.0 };
                        let want = f64::from(*value) * scale * w;
                        let have = f64::from(got[row * n as usize + i]);
                        assert!(
                            (have - want).abs() <= 2e-5 * want.abs().max(1.0),
                            "rms_norm n = {n}, row {row}, value {i}: {have} != {want}"
                        );
                    }
                }
            }
        }
    }
}

/// The layer norm of f32 rows, into another buffer and in place (one result), within f32
/// rounding of the f64 norm: rows around offsets, some large, and a row of one value, which is
/// its bias.
#[test]
fn the_layer_norm_matches_its_formula() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(53);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        for (n, rows, eps) in [(1536usize, 7usize, 1e-5f32), (3072, 3, 1e-6), (4096, 2, 1e-5)] {
            let mut x: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 3.0).collect();
            for (r, row) in x.chunks_mut(n).enumerate() {
                row.iter_mut().for_each(|v| *v += if r % 2 == 0 { 300.0 } else { -0.25 });
            }
            x[(rows - 1) * n..].fill(-1.7);
            let weight: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
            let bias: Vec<f32> = (0..n).map(|_| rng.unit() * 0.5).collect();
            let (xb, wb, bb) =
                (upload_f32(device, &x), upload_f32(device, &weight), upload_f32(device, &bias));
            let out = DeviceBuffer::new(device, (rows * n * 4) as u64).unwrap();
            // SAFETY: the buffers hold the rows, the weights and the biases.
            unsafe {
                for y in [out.ptr(), xb.ptr()] {
                    let (n, rows) = (n as u32, rows as u32);
                    kernels
                        .layer_norm_f32(&stream, xb.ptr(), wb.ptr(), bb.ptr(), y, n, rows, eps)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            let ours = read_f32(&out, rows * n);
            assert_eq!(ours, read_f32(&xb, rows * n), "in place");
            for (r, (row, out)) in x.chunks(n).zip(ours.chunks(n)).enumerate() {
                let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64;
                let var =
                    row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n as f64;
                let scale = 1.0 / (var + f64::from(eps)).sqrt();
                for i in 0..n {
                    let want = (f64::from(row[i]) - mean) * scale * f64::from(weight[i])
                        + f64::from(bias[i]);
                    let got = f64::from(out[i]);
                    assert!((got - want).abs() <= 2e-5 * (1.0 + want.abs()), "row {r}: {got}");
                }
            }
            assert_eq!(ours[(rows - 1) * n..], bias, "a row of one value is its bias");
        }
    }
}

/// Normalising in place gives the same result as normalising into another
/// buffer (the kernel documents that `y` may be `x`).
#[test]
fn rms_norm_can_work_in_place() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        let (n, rows) = (2560u32, 6u32);
        let total = (n * rows) as usize;
        let x: Vec<f32> = (0..total).map(|_| rng.unit() * 3.0).collect();
        let weight: Vec<f32> = (0..n).map(|_| rng.unit() + 1.5).collect();
        let (dx, dw) = (upload_f32(device, &x), upload_f32(device, &weight));
        let copy = upload_f32(device, &x);
        let out = DeviceBuffer::new(device, total as u64 * 4).unwrap();
        // SAFETY: the buffers hold `rows * n` and `n` values on this device.
        unsafe {
            kernels.rms_norm_f32(&stream, dx.ptr(), dw.ptr(), out.ptr(), n, rows, 1e-6).unwrap();
            kernels.rms_norm_f32(&stream, copy.ptr(), dw.ptr(), copy.ptr(), n, rows, 1e-6).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(read_f32(&copy, total), read_f32(&out, total));
    }
}

/// A Q4_K matrix of random blocks with finite scales.
fn random_q4k(rng: &mut Rng, n_in: usize, n_out: usize) -> Vec<u8> {
    // f16 bit patterns of small finite values, both signs.
    const SCALES: [u16; 6] = [0x2e66, 0x3266, 0xae66, 0x1c00, 0x3800, 0xb000];
    let blocks = n_in / 256 * n_out;
    let mut bytes = Vec::with_capacity(blocks * 144);
    for _ in 0..blocks {
        bytes.extend_from_slice(&SCALES[(rng.next() % 6) as usize].to_le_bytes());
        bytes.extend_from_slice(&SCALES[(rng.next() % 6) as usize].to_le_bytes());
        for _ in 0..140 {
            bytes.push((rng.next() >> 32) as u8);
        }
    }
    bytes
}

/// One launch of a Q4_K matrix kernel: stream, weights, activations, scratch,
/// output, columns, rows, activation rows.
type Launch<'a> =
    &'a dyn Fn(&Stream, DevicePtr, DevicePtr, DevicePtr, DevicePtr, u32, u32, u32) -> Result<()>;

/// Runs `launch` on `w` and checks it against decoding the matrix on the CPU
/// and multiplying in f64. The activations are placed `x_offset` bytes into
/// their buffer, which makes them as misaligned as that.
#[allow(clippy::too_many_arguments)]
fn check_matvec_with(
    device: &Device,
    launch: Launch<'_>,
    rng: &mut Rng,
    w: &[u8],
    n_in: usize,
    n_out: usize,
    n_batch: usize,
    x_offset: u64,
) {
    let stream = Stream::new(device).unwrap();
    let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.unit()).collect();
    let dw = DeviceBuffer::new(device, w.len() as u64).unwrap();
    dw.write(0, w).unwrap();
    let dx = DeviceBuffer::new(device, x_offset + (x.len() * 4) as u64).unwrap();
    dx.write(x_offset, &f32_bytes(&x)).unwrap();
    let scratch = DeviceBuffer::new(device, (n_batch * n_in / 32 * 4) as u64).unwrap();
    let dy = DeviceBuffer::new(device, (n_batch * n_out * 4) as u64).unwrap();
    launch(
        &stream,
        dw.ptr(),
        dx.ptr().offset(x_offset),
        scratch.ptr(),
        dy.ptr(),
        n_in as u32,
        n_out as u32,
        n_batch as u32,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got = read_f32(&dy, n_batch * n_out);

    let mut weights = vec![0f32; n_in * n_out];
    ares_quant::dequantize(GgmlType::Q4_K, w, &mut weights).unwrap();
    for b in 0..n_batch {
        let xb = &x[b * n_in..][..n_in];
        for r in 0..n_out {
            let row = &weights[r * n_in..][..n_in];
            let (mut want, mut magnitude) = (0f64, 0f64);
            for (weight, value) in row.iter().zip(xb) {
                let product = f64::from(*weight) * f64::from(*value);
                want += product;
                magnitude += product.abs();
            }
            let have = f64::from(got[b * n_out + r]);
            // The kernel sums f32 products in another order than this loop.
            assert!(
                (have - want).abs() <= 2e-5 * magnitude + 1e-6,
                "matvec {n_out}x{n_in}, batch row {b}, output {r}, activations {x_offset} bytes \
                 in: {have} != {want} (sum of magnitudes {magnitude})"
            );
        }
    }
}

/// Checks the shipped kernel.
fn check_matvec_q4k(
    device: &Device,
    kernels: &Kernels,
    rng: &mut Rng,
    w: &[u8],
    shape: (usize, usize, usize),
) {
    let (n_in, n_out, n_batch) = shape;
    let launch = |stream: &Stream, w, x, scratch, y, n_in, n_out, n_batch| {
        // SAFETY: the buffers were sized for this shape by the caller.
        unsafe { kernels.matvec_q4_k(stream, w, x, scratch, y, n_in, n_out, n_batch) }
    };
    check_matvec_with(device, &launch, rng, w, n_in, n_out, n_batch, 0);
}

#[test]
fn matvec_q4k_matches_the_cpu_decoder() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    for Gpu { device, kernels } in gpus {
        // One block per row; fewer units than a warp; more units than the
        // widest thread block (17408 columns are 272 units); every batch size.
        for (n_in, n_out, n_batch) in
            [(256, 3, 1), (2560, 67, 1), (2560, 5, 3), (5120, 33, 8), (17408, 9, 2)]
        {
            let w = random_q4k(&mut rng, n_in, n_out);
            check_matvec_q4k(device, kernels, &mut rng, &w, (n_in, n_out, n_batch));
        }

        let stream = Stream::new(device).unwrap();
        let null = DevicePtr::NULL;
        // SAFETY: both calls are refused before anything is launched.
        unsafe {
            assert!(kernels.matvec_q4_k(&stream, null, null, null, null, 300, 1, 1).is_err());
            let too_many = MAX_BATCH + 1;
            assert!(
                kernels.matvec_q4_k(&stream, null, null, null, null, 256, 1, too_many).is_err()
            );
            assert!(kernels.matvec_q4_k(&stream, null, null, null, null, 256, 1, 0).is_err());
        }
        assert_eq!(stream.pending_commands(), 0);
    }
}

/// Every workgroup size the matrix kernel is compiled for (32 to 256 in steps
/// of 32) gets used by some row length, and all of them must give the same
/// answer as the CPU.
#[test]
fn matvec_q4k_is_right_for_every_workgroup_size() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    for Gpu { device, kernels } in gpus {
        // 64 values per invocation: 256 columns want 32 invocations, 3072
        // want 64 (48 rounded up), ... up to 256 for 16384 and more.
        for blocks in [1usize, 5, 8, 11, 16, 20, 24, 28, 32, 40, 64, 80] {
            let n_in = blocks * 256;
            let w = random_q4k(&mut rng, n_in, 7);
            check_matvec_q4k(device, kernels, &mut rng, &w, (n_in, 7, 2));
        }
    }
}

/// The kernel reads activations that are only promised to be 4-byte aligned,
/// with 16-byte loads when they happen to be 16-byte aligned: both paths must
/// agree with the CPU, and so must row counts that are not a multiple of the
/// number of rows a workgroup computes.
#[test]
fn matvec_q4k_accepts_activations_at_any_4_byte_alignment() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x5eed_0fa1_19ed_cafe);
    for Gpu { device, kernels } in gpus {
        for (n_out, n_batch) in [(1usize, 1usize), (5, 8), (6, 3), (9, 8)] {
            let w = random_q4k(&mut rng, 1536, n_out);
            for offset in [0u64, 4, 8, 12, 16, 20] {
                let launch = |stream: &Stream, w, x, scratch, y, n_in, n_out, n_batch| {
                    // SAFETY: the buffers were sized for this shape by the caller.
                    unsafe { kernels.matvec_q4_k(stream, w, x, scratch, y, n_in, n_out, n_batch) }
                };
                check_matvec_with(device, &launch, &mut rng, &w, 1536, n_out, n_batch, offset);
            }
        }
    }
}

/// The port of the CUDA kernel's thread layout, which the benchmark compares
/// the shipped kernel with, loaded through the public `Module` interface (the
/// way a kernel outside this crate would be). It must be right too, or the
/// comparison is meaningless.
#[test]
fn the_port_of_the_cuda_thread_layout_matches_the_cpu_decoder() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x1234_dead_beef_5678);
    for Gpu { device, .. } in gpus {
        let sum32 =
            Module::load(device, include_bytes!(concat!(env!("OUT_DIR"), "/sum32_f32.spv")))
                .unwrap()
                .function("main")
                .unwrap();
        let matvec = Module::load(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_K_cuda_layout.spv")),
        )
        .unwrap();
        for (n_in, n_out, n_batch) in [(256usize, 3usize, 1usize), (5120, 33, 8), (17408, 9, 2)] {
            let threads = (n_in as u32 / 64).next_multiple_of(32).min(256);
            let function = matvec.function_with("main", &[(0, threads)]).unwrap();
            let launch = |stream: &Stream,
                          w,
                          x,
                          scratch,
                          y,
                          n_in: u32,
                          n_out: u32,
                          n_batch: u32| {
                let n_groups = n_batch * (n_in / 32);
                let args = Args::new().ptr(x).ptr(scratch).u32(n_groups);
                // SAFETY: the argument list matches sum32_f32.comp.
                unsafe { sum32.launch(stream, [n_groups.div_ceil(256), 1, 1], args)? };
                let args =
                    Args::new().ptr(w).ptr(x).ptr(scratch).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
                // SAFETY: the argument list matches the shader's push constants.
                unsafe { function.launch(stream, [n_out, 1, 1], args) }
            };
            let w = random_q4k(&mut rng, n_in, n_out);
            check_matvec_with(device, &launch, &mut rng, &w, n_in, n_out, n_batch, 0);
        }
    }
}

#[test]
fn matvec_q4k_matches_the_cpu_decoder_on_a_real_model() {
    let Some(gpus) = gpus() else { return };
    let Some(path) = std::env::var_os("ARES_TEST_GGUF") else {
        eprintln!("skipped: set ARES_TEST_GGUF=<model.gguf> to check a real Q4_K matrix");
        return;
    };
    let gguf = ares_gguf::Gguf::open(&path).unwrap();
    let tensor = gguf
        .tensors()
        .iter()
        .filter(|t| t.ty == GgmlType::Q4_K && t.dims.as_slice().len() == 2)
        .min_by_key(|t| t.size)
        .expect("the model has no 2-D Q4_K tensor");
    let (n_in, n_out) = (tensor.dims.get(0) as usize, tensor.dims.get(1) as usize);
    eprintln!("checking {} ({n_out} x {n_in})", tensor.name);
    let rows = n_out.min(512);
    let w = &gguf.data(tensor)[..rows * (n_in / 256) * 144];
    let mut rng = Rng(0x853c49e6748fea9b);
    for Gpu { device, kernels } in gpus {
        check_matvec_q4k(device, kernels, &mut rng, w, (n_in, rows, 2));
    }
}

/// Vulkan has no copy between two logical devices, so data between GPUs goes
/// through the host: device-to-staging on the first, then staging-to-device on
/// the second, ordered by the host's `synchronize`. (The CUDA layer's
/// counterpart moves it by peer copy, ordered by an event across devices.)
#[test]
fn data_moves_between_devices_through_the_host() {
    let Some(gpus) = gpus() else { return };
    let [first, second, ..] = gpus else {
        eprintln!("skipped: needs two devices");
        return;
    };
    let len = 1usize << 20;
    let data: Vec<u8> = (0..len).map(|i| (i * 7 % 241) as u8).collect();

    for (src_device, dst_device) in
        [(&first.device, &second.device), (&second.device, &first.device)]
    {
        let src = DeviceBuffer::new(src_device, len as u64).unwrap();
        let dst = DeviceBuffer::new(dst_device, len as u64).unwrap();
        let src_stream = Stream::new(src_device).unwrap();
        let dst_stream = Stream::new(dst_device).unwrap();
        src.write(0, &data).unwrap();
        let mut over_the_host = StagingBuffer::new(src_device, len).unwrap();
        let from_host = StagingBuffer::new(dst_device, len).unwrap();

        // SAFETY: whole buffers of `len` bytes on the named devices, alive
        // until both streams are synchronised below; the staging buffers are
        // not touched while a copy that names them runs.
        unsafe {
            dst_stream.fill(dst.ptr(), 0xee, len).unwrap();
            src_stream.copy_to_staging(&over_the_host, 0, src.ptr(), len).unwrap();
        }
        src_stream.synchronize().unwrap();
        // A staging buffer belongs to one device.
        // SAFETY: the call is refused before anything is recorded.
        let refused = unsafe { dst_stream.copy_from_staging(dst.ptr(), &over_the_host, 0, len) };
        assert!(refused.is_err());
        let mut from_host = from_host;
        from_host.copy_from_slice(&over_the_host);
        over_the_host.fill(0);
        // SAFETY: as above, with the right staging buffer.
        unsafe { dst_stream.copy_from_staging(dst.ptr(), &from_host, 0, len).unwrap() };
        dst_stream.synchronize().unwrap();
        let mut back = vec![0u8; len];
        dst.read(0, &mut back).unwrap();
        assert!(back == data, "{src_device:?} -> {dst_device:?}");
    }

    // Events do not span devices.
    let event = Event::new(&first.device).unwrap();
    let on_first = Stream::new(&first.device).unwrap();
    let on_second = Stream::new(&second.device).unwrap();
    event.record(&on_first).unwrap();
    assert!(on_second.wait_event(&event).is_err());
    assert!(event.record(&on_second).is_err());
}

/// `DeviceBuffer::write` copies from ordinary memory. A kernel launched right
/// after it returns, on any stream, must see the new data in full; the CUDA
/// layer once returned when the driver had staged the data and not when the
/// device had it, and the tail of large uploads read stale.
#[test]
fn a_kernel_launched_right_after_a_write_sees_all_of_it() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, kernels } in gpus {
        // The upload and the clearing are on one stream and the kernel on
        // another, so no stream order can be what makes this work.
        let setup = Stream::new(device).unwrap();
        let compute = Stream::new(device).unwrap();
        let n = 8u32 << 20;
        let bytes = n as usize * 4;
        let x = DeviceBuffer::new(device, bytes as u64).unwrap();
        let y = DeviceBuffer::new(device, bytes as u64).unwrap();
        for round in 0..4u32 {
            // Distinct, representable values, so a misplaced chunk shows up.
            let data: Vec<f32> = (0..n).map(|i| (i % 4093) as f32 + round as f32).collect();
            // SAFETY: whole buffers of `bytes` bytes on this device.
            unsafe {
                setup.fill(x.ptr(), 0, bytes).unwrap();
                setup.fill(y.ptr(), 0, bytes).unwrap();
            }
            setup.synchronize().unwrap();
            x.write(0, &f32_bytes(&data)).unwrap();
            // SAFETY: both buffers hold `n` values on this device.
            unsafe { kernels.add_f32(&compute, y.ptr(), x.ptr(), n).unwrap() };
            compute.synchronize().unwrap();
            let got = read_f32(&y, n as usize);
            let stale = got.iter().zip(&data).filter(|(g, d)| g != d).count();
            assert_eq!(
                stale, 0,
                "round {round}: {stale} of {n} values were read before the upload"
            );
        }
    }
}

/// Thousands of small launches in a row: they are recorded into batches, the
/// batches are submitted as they fill, and command buffers are reused. Each
/// launch depends on the previous one (they all add into the same buffer), so
/// a missing barrier or a lost command shows in the sum.
#[test]
fn thousands_of_launches_in_a_row_batch_and_reuse_their_resources() {
    if gpus().is_none() {
        return;
    }
    const LAUNCHES: u32 = 2_000;
    for Gpu { device, kernels } in &isolated() {
        let n = 1024u32;
        let x = upload_f32(device, &vec![1.0; n as usize]);
        // The default batch, a small one that cycles through command buffers
        // and the in-flight limit many times over, and one command per batch.
        for batch in [DEFAULT_BATCH, 7, 1] {
            let stream = Stream::with_batch(device, batch).unwrap();
            let y = upload_f32(device, &vec![0.0; n as usize]);
            let started = Instant::now();
            for _ in 0..LAUNCHES {
                // SAFETY: both buffers hold `n` values on this device and
                // outlive the synchronisation below.
                unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
            }
            let recorded = started.elapsed();
            stream.synchronize().unwrap();
            let total = started.elapsed();
            assert!(stream.is_idle().unwrap());
            assert_eq!(stream.pending_commands(), 0);
            eprintln!(
                "{:?}: {LAUNCHES} launches, batch {batch}: {} submissions, recorded in {:?} \
                 ({:?} each), done after {:?}",
                device,
                stream.submissions(),
                recorded,
                recorded / LAUNCHES,
                total
            );
            // A new stream's batches are `FIRST_BATCH` commands, then twice as many each, up
            // to `batch`, however fast the device keeps up; one more on `synchronize` for the
            // remainder. Where the queue writes timestamps, the batches stay at `FIRST_BATCH`
            // until the device has finished one of them (#255), which the host may outrun by
            // any number of batches.
            let (mut expected, mut limit, mut left) = (0u64, FIRST_BATCH.min(batch), LAUNCHES);
            while left > 0 {
                left -= limit.min(left);
                expected += 1;
                limit = limit.saturating_mul(2).min(batch);
            }
            let submissions = stream.submissions();
            if !timestamps(device) {
                assert_eq!(submissions, expected, "batch {batch}");
            } else {
                let most = u64::from(LAUNCHES.div_ceil(FIRST_BATCH.min(batch)));
                assert!((expected..=most).contains(&submissions), "batch {batch}: {submissions}");
            }
            // After the host waited, the device is idle: the next batch is `FIRST_BATCH`
            // commands again and goes out without a flush.
            let before = stream.submissions();
            for _ in 0..FIRST_BATCH.min(batch) {
                // SAFETY: as above.
                unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
            }
            assert_eq!(stream.submissions(), before + 1, "batch {batch}");
            assert_eq!(stream.pending_commands(), 0);
            stream.synchronize().unwrap();
            let total_launches = LAUNCHES + FIRST_BATCH.min(batch);
            let got = read_f32(&y, n as usize);
            assert!(
                got.iter().all(|v| *v == total_launches as f32),
                "batch {batch}: {} of {n} sums are not {total_launches}",
                got.iter().filter(|v| **v != total_launches as f32).count()
            );
        }
    }
}

/// Commands marked independent (`Stream::next_independent`) run without a barrier between
/// them and still give the right answers, and the command after them sees all their writes.
/// On a device whose streams take a profile, the profile counts every launch, and every
/// barrier by the kernel after it.
#[test]
fn independent_commands_run_side_by_side_and_the_profile_counts_them() {
    if gpus().is_none() {
        return;
    }
    const ROUNDS: u32 = 300;
    for Gpu { device, kernels } in &isolated() {
        let n = 4096u32;
        device.profile_streams(true).unwrap();
        let stream = Stream::new(device).unwrap();
        device.profile_streams(false).unwrap();
        let x = upload_f32(device, &vec![1.0; n as usize]);
        let [a, b, c] = [(); 3].map(|()| upload_f32(device, &vec![0.0; n as usize]));
        for _ in 0..ROUNDS {
            // SAFETY: every buffer holds `n` values on this device and outlives the
            // synchronisation below; `b += x` and `c += x` touch separate buffers.
            unsafe {
                kernels.add_f32(&stream, b.ptr(), x.ptr(), n).unwrap();
                stream.next_independent();
                kernels.add_f32(&stream, c.ptr(), x.ptr(), n).unwrap();
                kernels.add_f32(&stream, a.ptr(), b.ptr(), n).unwrap();
                kernels.add_f32(&stream, a.ptr(), c.ptr(), n).unwrap();
            }
        }
        stream.synchronize().unwrap();
        let k = ROUNDS as f32;
        assert!(read_f32(&b, n as usize).iter().all(|v| *v == k));
        assert!(read_f32(&c, n as usize).iter().all(|v| *v == k));
        let sums = read_f32(&a, n as usize);
        assert!(
            sums.iter().all(|v| *v == k * (k + 1.0)),
            "{} of {n} sums are not {}",
            sums.iter().filter(|v| **v != k * (k + 1.0)).count(),
            k * (k + 1.0)
        );
        let profile = stream.take_profile().unwrap().expect("a profiled stream");
        eprintln!("{device:?}: {}", profile.summary(u64::from(ROUNDS), 3));
        assert_eq!(profile.dispatches, u64::from(4 * ROUNDS));
        // The second launch of a round has no barrier and counts under the first's (the
        // batches of 16, 32, ... start at a round, so it is never the first of a batch).
        assert_eq!(profile.barriers, u64::from(3 * ROUNDS));
        assert_eq!(profile.kernels[&std::sync::Arc::from("add_f32")].count, u64::from(3 * ROUNDS));
        assert!(profile.busy_ns > 0.0 && profile.unread == 0, "{profile:?}");
        assert!(profile.submits >= 1 && profile.host_waits <= 2 * u64::from(ROUNDS));
        // What was taken is gone; a stream of an unprofiled device has none.
        assert_eq!(stream.take_profile().unwrap().map(|p| p.dispatches), Some(0));
        assert!(Stream::new(device).unwrap().take_profile().unwrap().is_none());
    }
}

/// Launches of different kernels in a row, so the pipeline changes between
/// commands (and is rebound), checked against the CPU.
#[test]
fn alternating_kernels_in_one_batch_give_the_right_answers() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0xfeed_face_0bad_cafe);
    for Gpu { device, kernels } in gpus {
        let stream = Stream::new(device).unwrap();
        let (n, rows) = (512u32, 3u32);
        let total = (n * rows) as usize;
        let x: Vec<f32> = (0..total).map(|_| rng.unit()).collect();
        let step: Vec<f32> = (0..total).map(|_| rng.unit() * 0.01).collect();
        let dx = upload_f32(device, &x);
        let dstep = upload_f32(device, &step);
        let rounds = 40;
        // x = rms_norm(x + step), `rounds` times, with no host involvement.
        for _ in 0..rounds {
            // SAFETY: the buffers hold `rows * n` values on this device.
            unsafe {
                kernels.add_f32(&stream, dx.ptr(), dstep.ptr(), total as u32).unwrap();
                kernels
                    .rms_norm_f32(&stream, dx.ptr(), DevicePtr::NULL, dx.ptr(), n, rows, 1e-6)
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let got = read_f32(&dx, total);

        let mut want: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        for _ in 0..rounds {
            for row in 0..rows as usize {
                let r = &mut want[row * n as usize..][..n as usize];
                for (v, s) in r.iter_mut().zip(&step[row * n as usize..]) {
                    *v += f64::from(*s);
                }
                let mean = r.iter().map(|v| v * v).sum::<f64>() / f64::from(n);
                let scale = 1.0 / (mean + 1e-6).sqrt();
                r.iter_mut().for_each(|v| *v *= scale);
            }
        }
        for (i, (have, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(*have) - want).abs() <= 1e-4 * want.abs().max(1.0),
                "value {i}: {have} != {want}"
            );
        }
    }
}

#[test]
fn recorded_work_is_not_lost_when_the_stream_is_dropped_or_a_buffer_is() {
    if gpus().is_none() {
        return;
    }
    for Gpu { device, kernels } in &isolated() {
        let n = 1u32 << 16;
        let x = upload_f32(device, &vec![1.0; n as usize]);
        let y = upload_f32(device, &vec![0.0; n as usize]);
        {
            let stream = Stream::new(device).unwrap();
            for _ in 0..10 {
                // SAFETY: both buffers hold `n` values on this device.
                unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
            }
            assert_eq!(stream.pending_commands(), 10);
            // Dropped without flush or synchronize.
        }
        device.synchronize().unwrap();
        assert!(read_f32(&y, n as usize).iter().all(|v| *v == 10.0));

        // `Device::synchronize` flushes streams that still hold recorded work.
        let stream = Stream::new(device).unwrap();
        // SAFETY: as above.
        unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
        assert_eq!(stream.pending_commands(), 1);
        device.synchronize().unwrap();
        assert_eq!(stream.pending_commands(), 0);
        assert!(stream.is_idle().unwrap());
        assert!(read_f32(&y, n as usize).iter().all(|v| *v == 11.0));

        // Freeing a buffer first runs the commands that name it, so this
        // neither crashes nor reads freed memory.
        let temporary = upload_f32(device, &vec![2.0; n as usize]);
        for _ in 0..5 {
            // SAFETY: both buffers hold `n` values; `temporary` is dropped
            // below, which waits for the launches.
            unsafe { kernels.add_f32(&stream, y.ptr(), temporary.ptr(), n).unwrap() };
        }
        drop(temporary);
        stream.synchronize().unwrap();
        assert!(read_f32(&y, n as usize).iter().all(|v| *v == 21.0));
    }
}

#[test]
fn events_order_streams_of_one_device_and_time_work() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, kernels } in gpus {
        let producer = Stream::new(device).unwrap();
        let consumer = Stream::new(device).unwrap();
        let n = 1u32 << 22;
        let x = upload_f32(device, &vec![1.0; n as usize]);
        let y = upload_f32(device, &vec![0.0; n as usize]);
        let z = DeviceBuffer::new(device, u64::from(n) * 4).unwrap();

        // A never-recorded event is done, and waiting for it does nothing.
        let never = Event::new(device).unwrap();
        assert!(never.is_done().unwrap());
        never.synchronize().unwrap();
        consumer.wait_event(&never).unwrap();

        let (start, stop) = (Event::timed(device).unwrap(), Event::timed(device).unwrap());
        let ready = Event::new(device).unwrap();
        start.record(&producer).unwrap();
        let rounds = 200;
        for _ in 0..rounds {
            // SAFETY: both buffers hold `n` values on this device.
            unsafe { kernels.add_f32(&producer, y.ptr(), x.ptr(), n).unwrap() };
        }
        stop.record(&producer).unwrap();
        ready.record(&producer).unwrap();

        // The consumer copies `y` once the producer has finished adding.
        consumer.wait_event(&ready).unwrap();
        // SAFETY: whole buffers of the same size.
        unsafe { consumer.copy(z.ptr(), y.ptr(), n as usize * 4).unwrap() };
        consumer.synchronize().unwrap();
        assert!(ready.is_done().unwrap());
        assert!(read_f32(&z, n as usize).iter().all(|v| *v == rounds as f32));

        let ms = stop.elapsed_ms_since(&start).unwrap();
        // 200 launches over 16 MiB of reads and 16 MiB of writes: at least
        // some microseconds each, and not longer than the host waited.
        eprintln!("{device:?}: {rounds} launches of {n} values took {ms:.3} ms on the device");
        assert!(ms > 0.05 && ms < 5000.0, "{ms}");
        // Events made without timing refuse to be timed.
        assert!(ready.elapsed_ms_since(&start).is_err());
        assert!(never.elapsed_ms_since(&start).is_err());

        // An event can be recorded again; it then means the new point.
        ready.record(&consumer).unwrap();
        ready.synchronize().unwrap();
        assert!(ready.is_done().unwrap());

        // A marked event leaves its batch open: a short run and both its stamps are one
        // submission, and none of its time is the device's wait for the host.
        let batches = producer.submissions();
        // SAFETY: both buffers hold `n` values on this device.
        let add = || unsafe { kernels.add_f32(&producer, y.ptr(), x.ptr(), n).unwrap() };
        add();
        start.mark(&producer).unwrap();
        assert_eq!(producer.submissions(), batches);
        std::thread::sleep(std::time::Duration::from_millis(100));
        add();
        stop.record(&producer).unwrap();
        assert_eq!(producer.submissions(), batches + 1);
        let ms = stop.elapsed_ms_since(&start).unwrap();
        assert!(ms > 0.0 && ms < 90.0, "{ms}");
        // Who waits for a marked event, or asks for it, submits the batch it is in.
        add();
        ready.mark(&producer).unwrap();
        ready.synchronize().unwrap();
        assert!(ready.is_done().unwrap());
        add();
        ready.mark(&producer).unwrap();
        consumer.wait_event(&ready).unwrap();
        // SAFETY: whole buffers of the same size.
        unsafe { consumer.copy(z.ptr(), y.ptr(), n as usize * 4).unwrap() };
        consumer.synchronize().unwrap();
        assert!(read_f32(&z, n as usize).iter().all(|v| *v == rounds as f32 + 4.0));
    }
}

#[test]
fn streams_can_be_recorded_from_several_threads() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, kernels } in gpus {
        let n = 4096u32;
        let shared = Stream::new(device).unwrap();
        let threads = 4usize;
        let per_thread = 300u32;
        let x = upload_f32(device, &vec![1.0; n as usize]);
        let outputs: Vec<DeviceBuffer> =
            (0..threads).map(|_| upload_f32(device, &vec![0.0; n as usize])).collect();
        std::thread::scope(|scope| {
            for output in &outputs {
                let (shared, x) = (&shared, &x);
                scope.spawn(move || {
                    // Each thread has its own stream as well as the shared one.
                    let own = Stream::new(device).unwrap();
                    for i in 0..per_thread {
                        let stream = if i % 2 == 0 { shared } else { &own };
                        // SAFETY: both buffers hold `n` values on this device
                        // and outlive the synchronisation below.
                        unsafe { kernels.add_f32(stream, output.ptr(), x.ptr(), n).unwrap() };
                    }
                    own.synchronize().unwrap();
                });
            }
        });
        shared.synchronize().unwrap();
        for output in &outputs {
            assert!(read_f32(output, n as usize).iter().all(|v| *v == per_thread as f32));
        }
    }
}

#[test]
fn kernels_can_be_loaded_again_and_the_modules_check_their_input() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, .. } in gpus {
        let started = Instant::now();
        let again = Kernels::load(device).unwrap();
        eprintln!("{device:?}: Kernels::load took {:?}", started.elapsed());
        assert_eq!(again.device().ordinal(), device.ordinal());

        assert!(ares_vulkan::Module::load(device, &[0u8; 64]).is_err());
        assert!(ares_vulkan::Module::load(device, b"abc").is_err());
        let image = std::fs::read(concat!(env!("OUT_DIR"), "/add_f32.spv")).unwrap();
        let module = ares_vulkan::Module::load(device, &image).unwrap();
        assert!(matches!(module.function("nope"), Err(Error::NoSuchKernel(_))));
        assert!(module.function("main").is_ok());
    }
}

/// Threads can wait for the device by blocking in the driver, by polling, or by
/// polling and yielding; every way must see the work finish.
#[test]
fn every_wait_mode_sees_the_work_finish() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device: shared, .. } in gpus {
        for wait in [Wait::Block, Wait::Spin, Wait::Yield] {
            let device = Device::open_with(shared.ordinal(), wait).unwrap();
            let kernels = Kernels::load(&device).unwrap();
            let stream = Stream::new(&device).unwrap();
            let n = 1u32 << 20;
            let x = upload_f32(&device, &vec![1.0; n as usize]);
            let y = upload_f32(&device, &vec![0.0; n as usize]);
            for _ in 0..20 {
                // SAFETY: both buffers hold `n` values on this device.
                unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
            }
            stream.synchronize().unwrap();
            assert!(stream.is_idle().unwrap());
            assert!(read_f32(&y, n as usize).iter().all(|v| *v == 20.0), "{wait:?}");
            let event = Event::new(&device).unwrap();
            event.record(&stream).unwrap();
            event.synchronize().unwrap();
        }
    }
}

/// A host that records far ahead of the device is held back by the limit on
/// batches in flight instead of piling up command buffers; nothing is lost.
#[test]
fn a_host_far_ahead_of_the_device_is_slowed_down_and_loses_nothing() {
    let Some(gpus) = gpus() else { return };
    for Gpu { device, kernels } in gpus {
        // One command per batch, each a kernel that takes the device a while,
        // so the limit of 32 unfinished batches is reached over and over.
        let stream = Stream::with_batch(device, 1).unwrap();
        let n = 1u32 << 22;
        let x = upload_f32(device, &vec![1.0; n as usize]);
        let y = upload_f32(device, &vec![0.0; n as usize]);
        let launches = 5 * ares_vulkan::MAX_IN_FLIGHT as u32;
        for _ in 0..launches {
            // SAFETY: both buffers hold `n` values on this device.
            unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
        }
        stream.synchronize().unwrap();
        assert_eq!(stream.submissions(), u64::from(launches));
        assert!(read_f32(&y, n as usize).iter().all(|v| *v == launches as f32));
    }
}
