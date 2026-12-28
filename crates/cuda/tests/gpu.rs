//! Tests on real devices.
//!
//! Opening a device takes a few hundred MiB of its memory, which is not
//! acceptable next to a production model that fills the cards. So these tests
//! run only when `ARES_TEST_CUDA=1` is set and report themselves as skipped
//! otherwise:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test gpu
//! ```

use ares_cuda::vram::{VramLimit, set_vram_limit};
use ares_cuda::{
    Device, DeviceBuffer, DevicePtr, DeviceRegion, Event, Kernels, PinnedBuffer, Stream, Vendor,
    Wait, device_count, device_use, devices, driver_needed, driver_version, peer_access,
};
use common::{Rng, f32_bytes, gpus, read_f32, upload_f32};

mod common;

#[test]
fn describes_devices_without_opening_them() {
    if gpus().is_none() {
        return;
    }
    let vendor = ares_cuda::vendor();
    let (found, needed) = (driver_version(vendor).unwrap(), driver_needed(vendor));
    assert!(found >= needed, "the engine needs {needed:?} or newer, found {found:?}");
    let infos = devices().unwrap();
    assert_eq!(infos.len() as u32, device_count().unwrap());
    for info in &infos {
        assert!(!info.name.is_empty());
        assert!(info.total_memory > 1 << 30, "{info:?}");
        // A class this build runs: the test opened every device.
        info.check_class().unwrap();
        assert!(info.multiprocessors > 0, "{info:?}");
        assert_ne!(info.uuid, [0; 16]);
        // A device can always reach itself; the question is about peers.
        peer_access(info.ordinal, info.ordinal).unwrap();
    }
    let missing = devices().unwrap().len() as u32;
    assert!(Device::open(missing, Wait::Block).is_err());
}

#[test]
fn buffers_round_trip_and_check_their_bounds() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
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
        assert!(PinnedBuffer::new(device, 0).is_err());
    }
}

#[test]
fn an_allocation_that_cannot_fit_is_reported_as_out_of_memory() {
    let Some(gpus) = gpus() else { return };
    let error = DeviceBuffer::new(&gpus[0], 1 << 40).unwrap_err();
    assert!(error.is_out_of_memory(), "{error}");
}

/// NVML counts what this process holds on a device, the context included, and a region
/// gives pieces of its memory back and takes them again while the others keep theirs; the
/// peer of the device writes into it when the two have peer access.
#[test]
fn a_region_gives_pieces_back_and_nvml_sees_it() {
    let Some(gpus) = gpus() else { return };
    let mib = 1u64 << 20;
    let device = &gpus[0];
    let peers: Vec<Device> = gpus
        .iter()
        .filter(|d| {
            d.ordinal() != device.ordinal() && peer_access(d.ordinal(), device.ordinal()).unwrap().0
        })
        .cloned()
        .collect();
    let own = || device_use(device.info().pci).unwrap().own;
    let before = own();
    assert!(before > 0, "the context counts for the process");
    let mut region = DeviceRegion::new(device, 250 * mib, 64 * mib, &peers).unwrap();
    let last = region.n_pieces() - 1;
    match ares_cuda::vendor() {
        Vendor::Nvidia => {
            assert_eq!((region.n_pieces(), region.piece_bytes()), (4, 64 * mib));
            assert_eq!(region.span(3), (192 * mib, 58 * mib), "the last piece is what is left");
        }
        Vendor::Amd => {
            assert_eq!((region.n_pieces(), region.piece_bytes()), (5, 50 * mib));
            assert_eq!(region.span(4), (200 * mib, 50 * mib), "all pieces have one size");
        }
    }
    assert_eq!(region.mapped_bytes(), 250 * mib);
    assert!(own() >= before + 250 * mib, "{} after {}", own(), before);
    let stream = Stream::new(device, 0).unwrap();
    for k in 0..=last {
        let (start, len) = region.span(k);
        // SAFETY: the piece is mapped and of `len` bytes.
        unsafe { stream.fill(region.ptr().offset(start), k as u8 + 1, len as usize).unwrap() };
    }
    stream.synchronize().unwrap();
    // Piece 1 goes back to the driver: no job runs, so at once.
    region.unmap(1);
    assert!(!region.is_mapped(1));
    let left = 250 * mib - region.span(1).1;
    assert_eq!(region.mapped_bytes(), left);
    assert!(own() < before + left + 14 * mib, "{} after {}", own(), before);
    assert!(region.map(1).unwrap());
    assert!(own() >= before + 250 * mib);
    // The other pieces kept their bytes.
    let mut back = vec![0u8; 4096];
    for k in (0..=last).filter(|k| *k != 1) {
        let at = region.ptr().offset(region.span(k).0 + 4096);
        let mut pinned = PinnedBuffer::new(device, 4096).unwrap();
        // SAFETY: a mapped range of the region and a pinned buffer of its size.
        unsafe { stream.copy_to_host(pinned.as_mut_ptr(), at, 4096).unwrap() };
        stream.synchronize().unwrap();
        back.copy_from_slice(&pinned[..]);
        assert!(back.iter().all(|b| *b == k as u8 + 1), "piece {k}");
    }
    if let Some(peer) = peers.first() {
        let on_peer = Stream::new(peer, 0).unwrap();
        let at = region.ptr().offset(region.span(1).0);
        // SAFETY: the piece is mapped and the peer may write it.
        unsafe { on_peer.fill(at, 0x5a, 1 << 20).unwrap() };
        on_peer.synchronize().unwrap();
        let mut pinned = PinnedBuffer::new(device, 4096).unwrap();
        // SAFETY: as above.
        unsafe { stream.copy_to_host(pinned.as_mut_ptr(), at, 4096).unwrap() };
        stream.synchronize().unwrap();
        assert!(pinned.iter().all(|b| *b == 0x5a), "the peer's write");
    }
    drop(region);
    assert!(own() < before + 16 * mib, "{} after {}", own(), before);
}

/// A region made within what a device has room for has memory behind its high pieces only, as
/// many as the bytes asked for hold, and takes the others as memory comes free; the pieces it
/// had keep their bytes.
#[test]
fn a_region_within_some_bytes_maps_its_high_pieces_and_grows_into_the_rest() {
    let Some(gpus) = gpus() else { return };
    let mib = 1u64 << 20;
    let device = &gpus[0];
    let own = || device_use(device.info().pci).unwrap().own;
    let before = own();
    // 130 MiB hold the two pieces at the high end (58 and 64 MiB on NVIDIA's cards, 50 each on
    // AMD's); a third would pass them.
    let mut region = DeviceRegion::within(device, 250 * mib, 64 * mib, &[], 130 * mib).unwrap();
    let n = region.n_pieces();
    let high = [n - 2, n - 1];
    let mapped: Vec<usize> = (0..n).filter(|k| region.is_mapped(*k)).collect();
    assert_eq!(mapped, high);
    let held = high.iter().map(|k| region.span(*k).1).sum::<u64>();
    assert_eq!(region.mapped_bytes(), held);
    assert!(own() >= before + held && own() < before + held + 40 * mib, "{} after {before}", own());
    let stream = Stream::new(device, 0).unwrap();
    for k in high {
        let (start, len) = region.span(k);
        // SAFETY: the piece is mapped and of `len` bytes.
        unsafe { stream.fill(region.ptr().offset(start), k as u8 + 1, len as usize).unwrap() };
    }
    stream.synchronize().unwrap();
    for k in (0..n - 2).rev() {
        assert!(region.map(k).unwrap(), "piece {k}");
    }
    assert_eq!(region.mapped_bytes(), 250 * mib);
    assert!(own() >= before + 250 * mib);
    for k in high {
        let at = region.ptr().offset(region.span(k).0 + 4096);
        let mut pinned = PinnedBuffer::new(device, 4096).unwrap();
        // SAFETY: a mapped range of the region and a pinned buffer of its size.
        unsafe { stream.copy_to_host(pinned.as_mut_ptr(), at, 4096).unwrap() };
        stream.synchronize().unwrap();
        assert!(pinned.iter().all(|b| *b == k as u8 + 1), "piece {k}");
    }
    // The pieces mapped later are written and read like the others.
    let (start, len) = region.span(0);
    // SAFETY: the piece is mapped now and of `len` bytes.
    unsafe { stream.fill(region.ptr().offset(start), 9, len as usize).unwrap() };
    stream.synchronize().unwrap();
    drop(region);
    assert!(own() < before + 16 * mib, "{} after {}", own(), before);
}

/// What a plan may take of a device: all that is free, that less a reserve, or what a cap
/// leaves beside what the process holds.
#[test]
fn the_room_of_a_device_follows_its_limit() {
    let Some(gpus) = gpus() else { return };
    let mib = 1u64 << 20;
    let device = &gpus[0];
    let ordinal = device.ordinal();
    let free = device.mem_info().unwrap().free;
    let room_is = |wanted: u64, when: &str| {
        let room = device.room().unwrap();
        assert!(
            room.abs_diff(wanted) <= 8 * mib,
            "{when}: room for {:.1} MiB, not {:.1} MiB; the driver has {:?}, by its files or NVML \
             {:?}",
            room as f64 / mib as f64,
            wanted as f64 / mib as f64,
            device.mem_info().unwrap(),
            device_use(device.info().pci)
        );
    };
    room_is(free, "without a limit");
    set_vram_limit(ordinal, Some(VramLimit::Reserve(1 << 30)));
    room_is(free - (1 << 30), "with a reserve of 1 GiB");
    let own = device_use(device.info().pci).unwrap().own;
    set_vram_limit(ordinal, Some(VramLimit::Cap(own + 512 * mib)));
    room_is(512 * mib, "under a cap 512 MiB above what the process holds");
    // What the process takes comes off the room under a cap.
    let held = DeviceBuffer::new(device, 256 * mib).unwrap();
    room_is(256 * mib, "with 256 MiB of it taken");
    drop(held);
    set_vram_limit(ordinal, None);
    room_is(free, "with the 256 MiB given back");
}

/// Memory taken and given back before anyone asked what the device has free is free again at the
/// first question, as in the first load of a server, which times a device's copies first. Run
/// alone (by its name) it is the first the process does.
#[test]
fn what_was_taken_and_given_back_before_the_first_count_is_free() {
    let Some(gpus) = gpus() else { return };
    let mib = 1u64 << 20;
    let device = &gpus[0];
    let before = device_use(device.info().pci).unwrap();
    drop(DeviceBuffer::new(device, 256 * mib).unwrap());
    let free = device.mem_info().unwrap().free;
    let after = device_use(device.info().pci).unwrap();
    assert!(
        after.others_bytes() <= before.others_bytes() + 16 * mib,
        "{:.1} MiB free; before {before:?}, after {after:?}",
        free as f64 / mib as f64
    );
}

#[test]
fn a_stream_runs_its_work_in_order() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let stream = Stream::new(device, 0).unwrap();
        let len = 4usize << 20;
        let a = DeviceBuffer::new(device, len as u64).unwrap();
        let b = DeviceBuffer::new(device, len as u64).unwrap();
        let mut pinned_in = PinnedBuffer::new(device, len).unwrap();
        let mut pinned_out = PinnedBuffer::new(device, len).unwrap();
        for (i, byte) in pinned_in.iter_mut().enumerate() {
            *byte = (i % 253) as u8;
        }
        let done = Event::new(device).unwrap();

        // SAFETY: all ranges are whole buffers of `len` bytes on this device
        // that outlive the synchronisation below; the pinned buffers are not
        // touched until then.
        unsafe {
            stream.fill(a.ptr(), 7, len).unwrap();
            stream.copy_from_host(a.ptr(), pinned_in.as_ptr(), len).unwrap();
            stream.copy(b.ptr(), a.ptr(), len).unwrap();
            stream.fill(a.ptr(), 9, len).unwrap();
            stream.copy_to_host(pinned_out.as_mut_ptr(), b.ptr(), len).unwrap();
        }
        done.record(&stream).unwrap();
        done.synchronize().unwrap();
        assert!(done.is_done().unwrap());
        stream.synchronize().unwrap();
        assert!(stream.is_idle().unwrap());

        // The host data went through `a` into `b` before `a` was overwritten.
        assert_eq!(&pinned_out[..], &pinned_in[..]);
        let mut first = [0u8; 16];
        a.read(0, &mut first).unwrap();
        assert_eq!(first, [9; 16]);
    }
}

/// A graph recorded from a stream's launches does what they do when it is launched, as often as
/// it is launched, and an instance updated from a graph recorded again with other arguments
/// takes them; one of another shape is refused and leaves the instance as it was.
#[test]
fn a_recorded_graph_runs_what_was_recorded() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let n = 1000u32;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let (dx, dy, dz) = (
            upload_f32(device, &x),
            upload_f32(device, &vec![0.0; n as usize]),
            upload_f32(device, &vec![0.0; n as usize]),
        );
        let record = |into: &DeviceBuffer, times: usize| {
            stream.begin_capture().unwrap();
            for _ in 0..times {
                // SAFETY: both buffers hold `n` values on this device.
                unsafe { kernels.add_f32(&stream, into.ptr(), dx.ptr(), n).unwrap() };
            }
            stream.end_capture().unwrap()
        };
        let graph = record(&dy, 3);
        assert_eq!(graph.nodes().unwrap(), 3);
        // Nothing ran while it was recorded.
        stream.synchronize().unwrap();
        assert!(read_f32(&dy, n as usize).iter().all(|v| *v == 0.0));
        let exec = graph.instantiate().unwrap();
        exec.upload(&stream).unwrap();
        exec.launch(&stream).unwrap();
        exec.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let six: Vec<f32> = x.iter().map(|v| 6.0 * v).collect();
        assert_eq!(read_f32(&dy, n as usize), six);
        // The same shape into another buffer: the instance takes the new argument.
        assert!(exec.update(&record(&dz, 3)).unwrap());
        exec.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let three: Vec<f32> = x.iter().map(|v| 3.0 * v).collect();
        assert_eq!(read_f32(&dz, n as usize), three);
        assert_eq!(read_f32(&dy, n as usize), six);
        // Another shape is refused; the instance still adds three times into `dz`.
        assert!(!exec.update(&record(&dy, 2)).unwrap());
        exec.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let six_z: Vec<f32> = x.iter().map(|v| 6.0 * v).collect();
        assert_eq!(read_f32(&dz, n as usize), six_z);
        assert_eq!(read_f32(&dy, n as usize), six);

        // An event recorded inside the graph is recorded by each launch: another stream that
        // waits for it after the launch runs behind the graph's kernels before it.
        let other = Stream::new(device, 0).unwrap();
        let (dw, event) = (upload_f32(device, &vec![0.0; n as usize]), Event::new(device).unwrap());
        stream.begin_capture().unwrap();
        // SAFETY: both buffers hold `n` values on this device.
        unsafe { kernels.add_f32(&stream, dw.ptr(), dx.ptr(), n).unwrap() };
        event.record_in_graph(&stream).unwrap();
        // SAFETY: as above.
        unsafe { kernels.add_f32(&stream, dw.ptr(), dx.ptr(), n).unwrap() };
        let graph = stream.end_capture().unwrap();
        assert_eq!(graph.nodes().unwrap(), 3);
        let exec = graph.instantiate().unwrap();
        for launch in 1..=2 {
            exec.launch(&stream).unwrap();
            other.wait_event(&event).unwrap();
            // SAFETY: as above; `dz` holds `n` values: it takes `dw` as the first add left it.
            unsafe { kernels.add_f32(&other, dz.ptr(), dw.ptr(), n).unwrap() };
            other.synchronize().unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                read_f32(&dw, n as usize),
                x.iter().map(|v| 2.0 * launch as f32 * v).collect::<Vec<_>>()
            );
        }
        // `dz` had six times `x`, then took `dw` after the first add of each launch (1x, then
        // 3x) or after more of it: at least 10 times `x`, at most 12.
        let z = read_f32(&dz, n as usize);
        for (got, v) in z.iter().zip(&x) {
            assert!(*got >= 10.0 * v && *got <= 12.0 * v, "{got} for {v}");
        }
    }
}

#[test]
fn add_and_rms_norm_match_the_cpu() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();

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
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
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

/// `copy_bytes` against a host copy: from mapped host memory (a pass's inbox) and from device
/// memory, at addresses that allow words of 16 bytes and at ones that do not, lengths around a
/// word and one past the largest grid (1024 blocks of 256 words), so that the byte loop, the
/// tail after the words and the stride loop all run. The bytes around the copy stay as they were.
#[test]
fn copy_bytes_matches_a_host_copy_at_any_alignment_and_length() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let largest = (16usize << 20) + 5;
    let room = largest + 64;
    let source: Vec<u8> = (0..room).map(|_| rng.next() as u8).collect();
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let (mut host, mapped) = PinnedBuffer::mapped(device, room).unwrap();
        host.copy_from_slice(&source);
        let on_device = DeviceBuffer::new(device, room as u64).unwrap();
        on_device.write(0, &source).unwrap();
        let dst = DeviceBuffer::new(device, room as u64).unwrap();
        // (source offset, destination offset): both words, then either one off a word.
        let places = [(0usize, 0usize), (16, 48), (1, 0), (0, 3), (7, 7), (15, 33)];
        for (from, src) in [("mapped host memory", mapped), ("device memory", on_device.ptr())] {
            for len in [0usize, 1, 15, 16, 17, 255, 4096 + 7, largest] {
                for (src_at, dst_at) in places {
                    // SAFETY: `dst` holds `room` bytes on this device; `src_at + len` and
                    // `dst_at + len` stay within `room`, and the two buffers are apart.
                    unsafe {
                        stream.fill(dst.ptr(), 0xa5, room).unwrap();
                        let (to, at) = (dst.ptr().offset(dst_at as u64), src.offset(src_at as u64));
                        kernels.copy_bytes(&stream, to, at, len).unwrap();
                    }
                    stream.synchronize().unwrap();
                    let seen = (dst_at + len + 16).min(room);
                    let mut got = vec![0u8; seen];
                    dst.read(0, &mut got).unwrap();
                    let case = format!("from {from}, {len} bytes, at {src_at} to {dst_at}");
                    assert!(got[..dst_at].iter().all(|b| *b == 0xa5), "{case}: wrote before");
                    assert!(got[dst_at..][..len] == source[src_at..][..len], "{case}: wrong bytes");
                    assert!(got[dst_at + len..].iter().all(|b| *b == 0xa5), "{case}: wrote after");
                }
            }
        }
    }
}

#[test]
fn data_moves_between_devices_in_stream_order() {
    let Some(gpus) = gpus() else { return };
    let [first, second, ..] = gpus else {
        eprintln!("skipped: needs two devices");
        return;
    };
    let len = 1usize << 20;
    let data: Vec<u8> = (0..len).map(|i| (i * 7 % 241) as u8).collect();

    let run = |label: &str| {
        for (src_device, dst_device) in [(first, second), (second, first)] {
            let src = DeviceBuffer::new(src_device, len as u64).unwrap();
            let dst = DeviceBuffer::new(dst_device, len as u64).unwrap();
            let src_stream = Stream::new(src_device, 0).unwrap();
            let dst_stream = Stream::new(dst_device, 0).unwrap();
            let filled = Event::new(src_device).unwrap();
            let mut pinned = PinnedBuffer::new(src_device, len).unwrap();
            pinned.copy_from_slice(&data);

            // The source is filled on its own stream; the destination's
            // stream waits for that before it pulls the data over, and
            // overwrites nothing until then.
            // SAFETY: whole buffers of `len` bytes on the named devices,
            // alive until both streams are synchronised below.
            unsafe {
                dst_stream.fill(dst.ptr(), 0xee, len).unwrap();
                src_stream.copy_from_host(src.ptr(), pinned.as_ptr(), len).unwrap();
                filled.record(&src_stream).unwrap();
                dst_stream.wait_event(&filled).unwrap();
                dst_stream.copy_peer(dst_device, dst.ptr(), src_device, src.ptr(), len).unwrap();
            }
            dst_stream.synchronize().unwrap();
            src_stream.synchronize().unwrap();
            let mut back = vec![0u8; len];
            dst.read(0, &mut back).unwrap();
            assert!(back == data, "{label}: {src_device:?} -> {dst_device:?}");
        }
    };

    run("without peer access");
    let (forward, _) = peer_access(first.ordinal(), second.ordinal()).unwrap();
    let (backward, _) = peer_access(second.ordinal(), first.ordinal()).unwrap();
    if forward && backward {
        first.enable_peer_access(second).unwrap();
        second.enable_peer_access(first).unwrap();
        // Enabling twice is not an error.
        first.enable_peer_access(second).unwrap();
        run("with peer access");
    } else {
        eprintln!("peer access is not available between these devices; host route only");
    }
}

/// `DeviceBuffer::write` copies from ordinary memory, for which the driver
/// returns as soon as the data is in its staging buffer. A kernel launched
/// right after, on a stream, must still see the new data in full; before
/// `write` waited for the device it read stale values in the tail of large
/// uploads.
#[test]
fn a_kernel_launched_right_after_a_write_sees_all_of_it() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let n = 8u32 << 20;
        let bytes = n as usize * 4;
        let x = DeviceBuffer::new(device, bytes as u64).unwrap();
        let y = DeviceBuffer::new(device, bytes as u64).unwrap();
        let ones = f32_bytes(&vec![1.0f32; n as usize]);
        for round in 0..4 {
            // SAFETY: whole buffers of `bytes` bytes on this device.
            unsafe {
                stream.fill(x.ptr(), 0, bytes).unwrap();
                stream.fill(y.ptr(), 0, bytes).unwrap();
            }
            stream.synchronize().unwrap();
            x.write(0, &ones).unwrap();
            // SAFETY: both buffers hold `n` values on this device.
            unsafe { kernels.add_f32(&stream, y.ptr(), x.ptr(), n).unwrap() };
            stream.synchronize().unwrap();
            let got = read_f32(&y, n as usize);
            let stale = got.iter().filter(|v| **v != 1.0).count();
            assert_eq!(
                stale, 0,
                "round {round}: {stale} of {n} values were read before the upload"
            );
        }
    }
}

/// A chain of sums across the devices, enqueued in one go: each round every
/// device scales nothing, adds the sum of all partials into its own, and the
/// next round builds on that. After `ROUNDS` rounds each device must hold
/// `initial sum * devices^(ROUNDS-1)` in every value, which only comes out
/// right if every exchange saw exactly the values of its own round (no device
/// read a partial too early or too late, on either route).
#[test]
fn sums_across_devices_stay_in_order_without_host_waits() {
    let Some(gpus) = gpus() else { return };
    if gpus.len() < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    const ROUNDS: u32 = 12;
    // A size the push kernel takes with peer access, and one that goes to the
    // copy engine.
    for n in [40_960u32, 200_000] {
        sums_chain(gpus, n, ROUNDS);
    }
}

fn sums_chain(gpus: &[Device], n: u32, rounds: u32) {
    use ares_cuda::{Mesh, Route};
    #[allow(non_snake_case)]
    let (N, ROUNDS) = (n, rounds);
    let peers = gpus.iter().all(|a| {
        gpus.iter()
            .all(|b| a.ordinal() == b.ordinal() || peer_access(a.ordinal(), b.ordinal()).unwrap().0)
    });
    let mut routes = vec![Route::Host];
    if peers {
        routes.push(Route::Peer);
    } else {
        eprintln!("peer access is not available between these devices; host route only");
        assert!(Mesh::with_route(gpus, N, Route::Peer).is_err());
    }
    assert_eq!(Mesh::new(gpus, N).unwrap().route(), if peers { Route::Peer } else { Route::Host });

    for route in routes {
        let mesh = Mesh::with_route(gpus, N, route).unwrap();
        let streams: Vec<Stream> = gpus.iter().map(|d| Stream::new(d, 0).unwrap()).collect();
        let stream_refs: Vec<&Stream> = streams.iter().collect();
        // Device i starts with i + 1 everywhere.
        let partials: Vec<DeviceBuffer> = gpus
            .iter()
            .enumerate()
            .map(|(i, d)| upload_f32(d, &vec![(i + 1) as f32; N as usize]))
            .collect();
        let pointers: Vec<DevicePtr> = partials.iter().map(|p| p.ptr()).collect();

        for _ in 0..ROUNDS {
            // SAFETY: each buffer holds N values on its device and outlives
            // the synchronisation below; the streams belong to the devices.
            unsafe { mesh.sum_f32(&stream_refs, &pointers, N).unwrap() };
        }
        for stream in &streams {
            stream.synchronize().unwrap();
        }

        let count = gpus.len() as f32;
        let initial: f32 = (1..=gpus.len()).map(|i| i as f32).sum();
        let want = initial * count.powi(ROUNDS as i32 - 1);
        for (device, partial) in gpus.iter().zip(&partials) {
            let got = read_f32(partial, N as usize);
            let wrong = got.iter().filter(|v| **v != want).count();
            assert_eq!(
                wrong, 0,
                "{route:?}, {device:?}: {wrong} values differ from {want} (first {})",
                got[0]
            );
        }

        // The same chain in the form that writes the sum elsewhere, going
        // back and forth between two sets of buffers.
        let others: Vec<DeviceBuffer> =
            gpus.iter().map(|d| DeviceBuffer::new(d, u64::from(N) * 4).unwrap()).collect();
        let other_pointers: Vec<DevicePtr> = others.iter().map(|p| p.ptr()).collect();
        for (i, (device, partial)) in gpus.iter().zip(&partials).enumerate() {
            partial.write(0, &f32_bytes(&vec![(i + 1) as f32; N as usize])).unwrap();
            let _ = device;
        }
        for round in 0..ROUNDS {
            let (from, to) = if round % 2 == 0 {
                (&pointers, &other_pointers)
            } else {
                (&other_pointers, &pointers)
            };
            // SAFETY: as above; the two sets of buffers do not overlap.
            unsafe { mesh.sum_f32_to(&stream_refs, from, to, N).unwrap() };
        }
        for stream in &streams {
            stream.synchronize().unwrap();
        }
        // ROUNDS is even, so the last sums were written to the first set.
        for (device, partial) in gpus.iter().zip(&partials) {
            let got = read_f32(partial, N as usize);
            let wrong = got.iter().filter(|v| **v != want).count();
            assert_eq!(wrong, 0, "{route:?} to, {device:?}: {wrong} values differ from {want}");
        }

        // Sizes the mesh was not built for are refused.
        // SAFETY: refused before anything is enqueued.
        unsafe {
            assert!(mesh.sum_f32(&stream_refs, &pointers, N + 1).is_err());
            assert!(mesh.sum_f32(&stream_refs[..1], &pointers, N).is_err());
            assert!(mesh.sum_f32_to(&stream_refs, &pointers, &other_pointers[..1], N).is_err());
        }
    }
}

/// A pipeline across the devices, enqueued in one go: in each step the
/// sender increments its values and sends them, and the receiver adds what it
/// received to a running total. The total only comes out right if every
/// parcel was read exactly once, complete, and before its slot was reused.
/// The ring has fewer slots than there are steps, so slots are reused many
/// times, and the sender runs ahead of the slower receiver.
#[test]
fn a_lane_delivers_every_parcel_once_while_the_sender_runs_ahead() {
    use ares_cuda::{Lane, Mesh, Route};
    let Some(gpus) = gpus() else { return };
    if gpus.len() < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    const N: u32 = 81_920;
    const STEPS: u32 = 64;
    const SLOTS: u32 = 3;
    let peers = peer_access(0, 1).unwrap().0 && peer_access(1, 0).unwrap().0;
    let routes = if peers { vec![Route::Host, Route::Peer] } else { vec![Route::Host] };
    for route in routes {
        let mesh = Mesh::with_route(&gpus[..2], N, route).unwrap();
        for (from, to) in [(0usize, 1usize), (1, 0)] {
            let lane = Lane::new(&mesh, from, to, SLOTS, N).unwrap();
            let (sender_dev, receiver_dev) = (&gpus[from], &gpus[to]);
            let (send_k, recv_k) =
                (Kernels::load(sender_dev).unwrap(), Kernels::load(receiver_dev).unwrap());
            let (sender, receiver) =
                (Stream::new(sender_dev, 0).unwrap(), Stream::new(receiver_dev, 0).unwrap());
            let values = upload_f32(sender_dev, &vec![1.0f32; N as usize]);
            let ones = upload_f32(sender_dev, &vec![1.0f32; N as usize]);
            let total = upload_f32(receiver_dev, &vec![0.0f32; N as usize]);

            for _ in 0..STEPS {
                // SAFETY: all buffers hold N values on the device of the
                // stream they are used with and outlive the synchronisation.
                unsafe {
                    send_k.add_f32(&sender, values.ptr(), ones.ptr(), N).unwrap();
                    let parcel = lane.send_f32(&sender, values.ptr(), N).unwrap();
                    let received = lane.receive(&receiver, &parcel).unwrap();
                    recv_k.add_f32(&receiver, total.ptr(), received, N).unwrap();
                    lane.release(&receiver, parcel).unwrap();
                }
            }
            sender.synchronize().unwrap();
            receiver.synchronize().unwrap();

            // Step k sends k + 1 (starting at 2): the total is the sum of 2..=STEPS+1.
            let want = (2..=STEPS + 1).sum::<u32>() as f32;
            let got = read_f32(&total, N as usize);
            let wrong = got.iter().filter(|v| **v != want).count();
            assert_eq!(
                wrong, 0,
                "{route:?} {from}->{to}: {wrong} values differ from {want} (first {})",
                got[0]
            );

            // More parcels in flight than slots are refused before anything
            // is enqueued, and parcels are released in order.
            // SAFETY: as above.
            unsafe {
                let parcels: Vec<_> =
                    (0..SLOTS).map(|_| lane.send_f32(&sender, values.ptr(), N).unwrap()).collect();
                assert!(lane.send_f32(&sender, values.ptr(), N).is_err());
                let mut parcels = parcels.into_iter();
                let (first, second) = (parcels.next().unwrap(), parcels.next().unwrap());
                assert!(lane.release(&receiver, second).is_err());
                lane.receive(&receiver, &first).unwrap();
                lane.release(&receiver, first).unwrap();
                assert!(lane.send_f32(&sender, values.ptr(), N + 1).is_err());
            }
            sender.synchronize().unwrap();
            receiver.synchronize().unwrap();
        }
        assert!(Lane::new(&mesh, 0, 0, SLOTS, N).is_err());
        assert!(Lane::new(&mesh, 0, 1, 0, N).is_err());
    }
}

/// A mesh's lanes take the route of their pair: through host memory where the
/// pair has no peer access, directly where it has. Three devices on two cards
/// (the first card twice), of which the first two are given no peer access:
/// every lane delivers what was sent, on its pair's route.
#[test]
fn a_lane_takes_the_route_of_its_pair() {
    use ares_cuda::{Lane, Mesh, Route};
    let Some(gpus) = gpus() else { return };
    if gpus.len() < 2 {
        eprintln!("skipped: needs two devices");
        return;
    }
    const N: u32 = 4096;
    let peers = peer_access(0, 1).unwrap().0 && peer_access(1, 0).unwrap().0;
    let devices = [gpus[0].clone(), gpus[1].clone(), gpus[0].clone()];
    let between = |a: usize, b: usize| match (a.min(b), a.max(b)) {
        (0, 1) => Route::Host,
        (0, 2) => Route::Peer,
        _ if peers => Route::Peer,
        _ => Route::Host,
    };
    let pairs = (0..3).flat_map(|a| (0..3).map(move |b| between(a, b))).collect();
    let mesh = Mesh::with_pairs(&devices, N, pairs).unwrap();
    assert_eq!(mesh.route(), Route::Host, "a pair without peer access: the sums go through host");
    assert!(Mesh::with_pairs(&devices, N, vec![Route::Peer; 4]).is_err());
    for (from, to) in [(0usize, 1usize), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)] {
        let lane = Lane::new(&mesh, from, to, 2, N).unwrap();
        assert_eq!(lane.route(), between(from, to), "{from}->{to}");
        let values: Vec<f32> = (0..N).map(|i| (i + 7 * from as u32 + to as u32) as f32).collect();
        let src = upload_f32(&devices[from], &values);
        let out = upload_f32(&devices[to], &vec![0.0f32; N as usize]);
        let kernels = Kernels::load(&devices[to]).unwrap();
        let (sender, receiver) =
            (Stream::new(&devices[from], 0).unwrap(), Stream::new(&devices[to], 0).unwrap());
        // SAFETY: the buffers hold N values on the device of the stream they
        // are used with and outlive the synchronisation.
        unsafe {
            let parcel = lane.send_f32(&sender, src.ptr(), N).unwrap();
            let received = lane.receive(&receiver, &parcel).unwrap();
            kernels.add_f32(&receiver, out.ptr(), received, N).unwrap();
            lane.release(&receiver, parcel).unwrap();
        }
        sender.synchronize().unwrap();
        receiver.synchronize().unwrap();
        assert_eq!(read_f32(&out, N as usize), values, "{from}->{to} on {:?}", lane.route());
    }
}
