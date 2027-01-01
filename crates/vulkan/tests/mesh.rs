//! Tests of several devices working together: lanes over every route that works on this
//! machine.
//!
//! They open every GPU, so they run only when `ARES_TEST_VULKAN=1` is set (and
//! need at least two devices):
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test mesh
//! ```
//!
//! Which routes exist depends on the driver; the tests run on all that the
//! mesh builds and verifies, and say which in their output (`--nocapture`).
//! The tests take a lock because the lanes of different meshes over the same devices must be
//! enqueued in one order on all of them.

use std::sync::{Mutex, MutexGuard, OnceLock};

use ares_vulkan::{
    Device, DeviceBuffer, HostPages, Kernels, Lane, Mesh, Route, SharedTimeline, Stream, Wait,
    device_count,
};

/// Two devices, opened to spin while they wait, shared by all tests; `None`
/// when the tests are not enabled or the machine has fewer than two.
fn pair() -> Option<(&'static [Device], MutexGuard<'static, ()>)> {
    static DEVICES: OnceLock<Option<Vec<Device>>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let devices = DEVICES
        .get_or_init(|| {
            if std::env::var_os("ARES_TEST_VULKAN").is_none() {
                eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
                return None;
            }
            if device_count().expect("the Vulkan loader") < 2 {
                eprintln!("skipped: needs two devices");
                return None;
            }
            Some((0..2).map(|i| Device::open_with(i, Wait::Spin).expect("open device")).collect())
        })
        .as_deref()?;
    Some((devices, LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)))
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

/// The sets of devices the exchanges are tested on: both GPUs, and the first
/// GPU twice (two logical devices of one GPU).
fn device_sets(gpus: &[Device]) -> Vec<(&'static str, Vec<Device>)> {
    vec![
        ("both GPUs", gpus.to_vec()),
        ("the first GPU twice", vec![gpus[0].clone(), Device::open_with(0, Wait::Spin).unwrap()]),
    ]
}

/// Every route that the mesh builds and verifies on these devices. The host route
/// and the staged one must be among them: both need nothing that a desktop driver
/// of the last years lacks, so a machine where they fail is a machine on which the
/// mesh is broken, and the tests say so instead of passing on the routes that are
/// left.
fn routes_that_work(devices: &[Device]) -> Vec<Route> {
    let mut working = Vec::new();
    // A device that takes no host pages (AMD's drivers, or any device under
    // `ARES_TEST_VULKAN_HOST_PAGES=allocated`, #438) has no host route.
    let refuses = devices.iter().any(|d| !d.imports_host_pages());
    for route in [Route::Host, Route::Staged] {
        match Mesh::with_route(devices, route) {
            Ok(_) => {
                assert!(!(refuses && route == Route::Host), "the host route needs host pages");
                working.push(route)
            }
            Err(error) => {
                eprintln!("  {route:?} does not work on these devices: {error}");
                assert!(route == Route::Host && refuses, "the {route:?} route must work: {error}");
            }
        }
    }
    working
}

#[test]
fn a_mesh_takes_the_best_route_that_works_and_says_why_it_did_not_take_the_others() {
    let Some((gpus, _guard)) = pair() else { return };
    let mesh = Mesh::new(gpus).unwrap();
    eprintln!("mesh: {mesh:?}");
    for (route, why) in mesh.rejected() {
        eprintln!("  not {route:?}: {why}");
    }
    let working = routes_that_work(gpus);
    eprintln!("routes that work: {working:?}");
    // The staged route needs nothing but host memory, and the mesh takes the
    // first route in the order Host, Staged that works.
    assert!(working.contains(&Route::Staged));
    assert_eq!(mesh.route(), working[0]);
    // Where a device takes no host pages the mesh does not take the host route and says why.
    if let Some(refuses) = gpus.iter().find(|d| !d.imports_host_pages()) {
        assert_ne!(mesh.route(), Route::Host);
        let said = mesh.rejected().iter().find(|(route, _)| *route == Route::Host);
        let said = said.expect("the host route is rejected").1.as_str();
        assert!(said.contains(&refuses.host_rule().to_string()), "{said}");
    }
    // What it did not take it rejected with a reason, and a rejected route is
    // refused when asked for, as an unsupported device and not as a mistake.
    let route = Route::Host;
    {
        let refused = Mesh::with_route(gpus, route);
        let listed = mesh.rejected().iter().any(|(r, why)| *r == route && !why.is_empty());
        assert_eq!(
            refused.is_err(),
            listed || (route != mesh.route() && !working.contains(&route))
        );
        if let Err(error) = refused {
            assert!(
                matches!(error, ares_vulkan::Error::Unsupported { .. }),
                "{route:?} was refused with {error}"
            );
        }
    }
    // Wrong requests are mistakes.
    assert!(Mesh::new(&[]).is_err());
    assert!(Mesh::new(&[gpus[0].clone(), gpus[0].clone()]).is_err());
}

/// A pipeline across the devices, enqueued in one go: in each step the sender
/// increments its values and sends them, and the receiver adds what it
/// received to a running total. The total only comes out right if every parcel
/// was read exactly once, complete, and before its slot was reused. The ring
/// has fewer slots than there are steps, so slots are reused many times, and
/// the sender runs ahead of the receiver; with `slow` the receiver is held up
/// by a long run of copies at its start, so the sender gets a whole ring ahead
/// and must be held back on the device.
fn lane_pipeline(devices: &[Device], route: Route, slow: bool) {
    const N: u32 = 81_920;
    const STEPS: u32 = 64;
    const SLOTS: u32 = 3;
    let mesh = Mesh::with_route(devices, route).unwrap();
    for (from, to) in [(0usize, 1usize), (1, 0)] {
        let lane = Lane::new(&mesh, from, to, SLOTS, N).unwrap();
        let (sender_dev, receiver_dev) = (&devices[from], &devices[to]);
        let (send_k, recv_k) =
            (Kernels::load(sender_dev).unwrap(), Kernels::load(receiver_dev).unwrap());
        let (sender, receiver) =
            (Stream::new(sender_dev).unwrap(), Stream::new(receiver_dev).unwrap());
        let values = upload_f32(sender_dev, &vec![1.0f32; N as usize]);
        let ones = upload_f32(sender_dev, &vec![1.0f32; N as usize]);
        let total = upload_f32(receiver_dev, &vec![0.0f32; N as usize]);
        let (big_a, big_b) = (
            DeviceBuffer::new(receiver_dev, 32 << 20).unwrap(),
            DeviceBuffer::new(receiver_dev, 32 << 20).unwrap(),
        );
        if slow {
            for _ in 0..8 {
                // SAFETY: two separate buffers of 32 MiB on the receiver.
                unsafe { receiver.copy(big_b.ptr(), big_a.ptr(), 32 << 20).unwrap() };
            }
        }
        for _ in 0..STEPS {
            // SAFETY: all buffers hold N values on the device of the stream they are
            // used with and outlive the synchronisation.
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

        // More parcels in flight than slots are refused before anything is
        // enqueued, and parcels are released in order.
        // SAFETY: as above.
        unsafe {
            let parcels: Vec<_> =
                (0..SLOTS).map(|_| lane.send_f32(&sender, values.ptr(), N).unwrap()).collect();
            assert!(lane.send_f32(&sender, values.ptr(), N).is_err());
            let mut parcels = parcels.into_iter();
            let (first, second, third) =
                (parcels.next().unwrap(), parcels.next().unwrap(), parcels.next().unwrap());
            assert!(lane.release(&receiver, second).is_err());
            lane.receive(&receiver, &first).unwrap();
            lane.release(&receiver, first).unwrap();
            assert!(lane.send_f32(&sender, values.ptr(), N + 1).is_err());
            let _ = third;
        }
        sender.synchronize().unwrap();
        receiver.synchronize().unwrap();
    }
    assert!(Lane::new(&mesh, 0, 0, SLOTS, N).is_err());
    assert!(Lane::new(&mesh, 0, 1, 0, N).is_err());
    assert!(Lane::new(&mesh, 0, 2, SLOTS, N).is_err());
}

#[test]
fn a_lane_delivers_every_parcel_once_while_the_sender_runs_ahead() {
    let Some((gpus, _guard)) = pair() else { return };
    for (label, devices) in device_sets(gpus) {
        for route in routes_that_work(&devices) {
            eprintln!("lane over {route:?} on {label}");
            lane_pipeline(&devices, route, false);
        }
    }
}

#[test]
fn a_sender_a_whole_ring_ahead_is_held_back_on_the_device() {
    let Some((gpus, _guard)) = pair() else { return };
    for (label, devices) in device_sets(gpus) {
        for route in routes_that_work(&devices) {
            // The Staged lane's receiving side waits for the sender on the host,
            // so the receiver cannot be held up behind its own queue without
            // blocking the test thread; it is covered by the plain test.
            if route == Route::Staged {
                continue;
            }
            eprintln!("slow receiver over {route:?} on {label}");
            lane_pipeline(&devices, route, true);
        }
    }
}

#[test]
fn a_shared_timeline_orders_work_between_devices() {
    let Some((gpus, _guard)) = pair() else { return };
    let timeline = SharedTimeline::new(gpus).unwrap();
    let streams: Vec<Stream> = gpus.iter().map(|d| Stream::new(d).unwrap()).collect();
    streams[0].link(&streams[1]);
    const N: usize = 1 << 20;
    if let Some(refuses) = gpus.iter().find(|d| !d.imports_host_pages()) {
        eprintln!(
            "skipped the host pages: {} takes none ({})",
            refuses.info().name,
            refuses.host_rule()
        );
        return;
    }
    let kernels: Vec<Kernels> = gpus.iter().map(|d| Kernels::load(d).unwrap()).collect();
    // Both devices import the same host pages. One device accumulates for a
    // while, copies its result into the pages and sets the counter; the other
    // waits for the counter and copies the pages. It sees the result only if
    // its copy ran after the counter was set, on the devices and not by luck
    // of the host's timing.
    let refs: Vec<&Device> = gpus.iter().collect();
    let pages = std::sync::Arc::new(HostPages::new(&refs, N * 4).unwrap());
    let views: Vec<DeviceBuffer> =
        gpus.iter().map(|d| DeviceBuffer::import_host(d, &pages).unwrap()).collect();
    let local: Vec<DeviceBuffer> = gpus.iter().map(|d| upload_f32(d, &vec![1.0f32; N])).collect();
    let scratch: Vec<DeviceBuffer> = gpus.iter().map(|d| upload_f32(d, &vec![0.0f32; N])).collect();
    for (w, r) in [(0usize, 1usize), (1, 0)] {
        let base = timeline.value(&gpus[0]).unwrap();
        // A long chain of work before the signal (in-place adds), then the data.
        for _ in 0..100 {
            // SAFETY: separate buffers of N values on the device.
            unsafe {
                kernels[w].add_f32(&streams[w], scratch[w].ptr(), local[w].ptr(), N as u32).unwrap()
            };
        }
        // SAFETY: whole buffers; the pages are 4 MiB.
        unsafe { streams[w].copy(views[w].ptr(), scratch[w].ptr(), N * 4).unwrap() };
        timeline.signal(&streams[w], base + 1).unwrap();
        timeline.wait(&streams[r], base + 1).unwrap();
        // SAFETY: as above.
        unsafe { streams[r].copy(local[r].ptr(), views[r].ptr(), N * 4).unwrap() };
        streams[r].synchronize().unwrap();
        streams[w].synchronize().unwrap();
        // The reader holds what the writer had accumulated (100 times 1), not
        // what the pages held before.
        let got = read_f32(&local[r], N);
        assert!(got.iter().all(|v| *v == 100.0), "{w}->{r}: first {} of {}", got[0], got.len());
        assert_eq!(timeline.value(&gpus[0]).unwrap(), base + 1);
        assert_eq!(timeline.value(&gpus[1]).unwrap(), base + 1);
        // Restore for the next round.
        for d in 0..2 {
            local[d].write(0, &f32_bytes(&vec![1.0f32; N])).unwrap();
            scratch[d].write(0, &f32_bytes(&vec![0.0f32; N])).unwrap();
        }
    }
    // A stream that is not of a device of the timeline is refused.
    let third = Device::open(0).unwrap();
    let stream = Stream::new(&third).unwrap();
    assert!(timeline.signal(&stream, 99).is_err());
    assert!(timeline.wait(&stream, 99).is_err());
}
