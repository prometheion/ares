//! What the expert store learns of an upload, on a real device: the device's own time for it,
//! however late the host looks. And the order of the device's two streams of copies where an expert
//! moves from slot to slot.
//!
//! The tests open the GPUs, so they run only when asked:
//!
//! ```sh
//! ARES_TEST_CUDA=1 ARES_TEST_VULKAN=1 \
//!     cargo test -p ares-runtime --test expert_uploads -- --test-threads=1
//! ```

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ares_core::Ledger;
use ares_gpu::{DeviceBuffer, Event, PinnedBuffer, Stream};
use ares_runtime::expert_store::{SlotDevice, SlotMemory, Slots};

/// The bytes of an expert, about those of the 35B's IQ3_XXS, and of its three matrices.
const PARTS: [(u64, usize); 3] = [(0, 512 << 10), (512 << 10, 512 << 10), (1 << 20, 256 << 10)];
const EXPERT: u64 = (1 << 20) + (256 << 10);

/// The slots time an upload of an expert as the device needs for it: within a factor of the time
/// of copies back to back, though the host looks 30 ms later each time.
fn uploads_are_timed_by_the_device<B: SlotMemory>(device: &B::Device) {
    let mut vram = Ledger::new("VRAM", 1 << 30);
    let mut pinned = Ledger::new("pinned RAM", 1 << 30);
    let pools = [(2 << 20, 4)];
    let mut slots =
        Slots::<B>::new(device, &[], &mut vram, &mut pinned, &pools, 1, 4, u64::MAX).unwrap();
    let host = B::PinnedBuffer::new(device, EXPERT as usize).unwrap();

    // Eight copies of an expert back to back, by the device's clock.
    let target = B::DeviceBuffer::new(device, EXPERT).unwrap();
    let stream = B::Stream::new(device).unwrap();
    let mut plain = f64::MAX;
    for _ in 0..4 {
        let (start, end) = (B::Event::timed(device).unwrap(), B::Event::timed(device).unwrap());
        start.mark(&stream).unwrap();
        for _ in 0..8 {
            // SAFETY: both buffers hold an expert and outlive the copies, which have run when
            // `end` has been waited for.
            unsafe {
                stream.copy_from_host(target.ptr(), host.as_ptr(), EXPERT as usize).unwrap();
            }
        }
        end.record(&stream).unwrap();
        end.synchronize().unwrap();
        plain = plain.min(f64::from(end.elapsed_ms_since(&start).unwrap()) / 8.0);
    }

    assert_eq!(slots.uploaded().unwrap(), None, "nothing was uploaded");
    let mut times = Vec::new();
    for slot in [0, 1, 2, 3, 0, 1, 2, 3] {
        // Two experts, of which the first is timed: nothing is while one is on its way.
        let mut mark = 0;
        for slot in [slot, (slot + 1) % 4] {
            for (offset, len) in PARTS {
                // SAFETY: the source holds an expert and outlives the marks waited for below.
                unsafe {
                    let src = host.as_ptr().add(offset as usize);
                    slots.upload(0, slot, offset, src, len).unwrap();
                }
            }
            mark = slots.mark(false).unwrap();
        }
        std::thread::sleep(Duration::from_millis(30));
        let deadline = Instant::now() + Duration::from_secs(20);
        while !slots.passed(mark).unwrap() {
            assert!(Instant::now() < deadline, "an upload does not end");
        }
        let (time, bytes) = slots.uploaded().unwrap().expect("an upload was timed");
        assert_eq!(bytes, EXPERT);
        assert_eq!(slots.uploaded().unwrap(), None, "and is told once");
        times.push(time.as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let typical = times[times.len() / 2];
    eprintln!("{}: an expert takes {typical:.3} ms, {plain:.3} back to back: {times:.3?}", B::NAME);
    assert!(typical > plain * 0.5 && typical < plain * 3.0 + 0.1, "{typical} ms against {plain}");
}

/// The move of an expert between two slots writes its table entry behind the entry of the slot it
/// leaves, which waits behind uploads on the other stream
/// ([`SlotDevice::order_moves`]).
fn a_move_writes_the_last_entry<B: SlotMemory>(device: &B::Device) {
    let mut vram = Ledger::new("VRAM", 1 << 30);
    let mut pinned = Ledger::new("pinned RAM", 1 << 30);
    let pools = [(2 << 20, 4)];
    let mut slots =
        Slots::<B>::new(device, &[], &mut vram, &mut pinned, &pools, 1, 4, u64::MAX).unwrap();
    let host = B::PinnedBuffer::new(device, EXPERT as usize).unwrap();
    for _ in 0..200 {
        // SAFETY: the source holds an expert and outlives the marks waited for below.
        unsafe { slots.upload(0, 3, 0, host.as_ptr(), EXPERT as usize).unwrap() };
    }
    slots.set_entry(0, 1, 0).unwrap();
    slots.order_moves().unwrap();
    slots.adopt(0, 0, 0, 2, &PARTS, 0, 1).unwrap();
    let marks = [slots.mark(false).unwrap(), slots.mark(true).unwrap()];
    let deadline = Instant::now() + Duration::from_secs(20);
    while !marks.iter().all(|mark| slots.passed(*mark).unwrap()) {
        assert!(Instant::now() < deadline, "the copies do not end");
    }
    let stream = B::Stream::new(device).unwrap();
    let mut table = B::PinnedBuffer::new(device, 16).unwrap();
    // SAFETY: the table has an entry for each of the four experts; the copy has run when the stream
    // has been waited for.
    unsafe { stream.copy_to_host(table.as_mut_ptr(), slots.table(0), 16).unwrap() };
    stream.synchronize().unwrap();
    let entries: Vec<i32> =
        table.as_chunks::<4>().0.iter().map(|entry| i32::from_ne_bytes(*entry)).collect();
    assert_eq!(entries, [-1, 2, -1, -1], "{}", B::NAME);
}

/// A step's stream waits for an expert that moved into a slot another was evicted from
/// ([`Slots::fence`]), though the move waits behind copies down: the step finds its entry and its bytes.
fn a_step_waits_for_a_move<B: SlotMemory>(device: &B::Device) {
    let mut vram = Ledger::new("VRAM", 1 << 30);
    let mut pinned = Ledger::new("pinned RAM", 1 << 30);
    let pools = [(2 << 20, 4)];
    let mut slots =
        Slots::<B>::new(device, &[], &mut vram, &mut pinned, &pools, 1, 4, u64::MAX).unwrap();
    // Expert 0 in slot 0 and expert 1 in slot 1, each of bytes of its own.
    let mut host = B::PinnedBuffer::new(device, 2 * EXPERT as usize).unwrap();
    let (first, second) = host.split_at_mut(EXPERT as usize);
    first.fill(10);
    second.fill(11);
    for slot in 0..2 {
        // SAFETY: the source holds both experts and outlives the marks waited for below.
        unsafe {
            let src = host.as_ptr().add(slot as usize * EXPERT as usize);
            slots.upload(0, slot, 0, src, EXPERT as usize).unwrap();
        }
        slots.set_entry(0, slot, slot as i32).unwrap();
    }
    let wait = |slots: &mut Slots<B>| {
        let marks = [slots.mark(false).unwrap(), slots.mark(true).unwrap()];
        let deadline = Instant::now() + Duration::from_secs(20);
        while !marks.iter().all(|mark| slots.passed(*mark).unwrap()) {
            assert!(Instant::now() < deadline, "the copies do not end");
        }
    };
    wait(&mut slots);
    // Expert 0 goes and expert 1 moves into its slot, behind other copies down.
    let mut down = B::PinnedBuffer::new(device, EXPERT as usize).unwrap();
    for _ in 0..200 {
        // SAFETY: the target holds an expert and outlives the marks waited for below.
        unsafe { slots.download(0, 3, 0, down.as_mut_ptr(), EXPERT as usize).unwrap() };
    }
    slots.set_entry(0, 0, -1).unwrap();
    slots.order_moves().unwrap();
    slots.adopt(0, 1, 0, 0, &PARTS, 0, 1).unwrap();
    slots.order().unwrap();
    // The step.
    let stream = B::Stream::new(device).unwrap();
    let mut seen = B::PinnedBuffer::new(device, 32).unwrap();
    slots.fence(&stream).unwrap();
    // SAFETY: the table has an entry for each of the four experts and slot 0 an expert; the copies have
    // run when the stream has been waited for.
    unsafe {
        stream.copy_to_host(seen.as_mut_ptr(), slots.table(0), 16).unwrap();
        stream.copy_to_host(seen.as_mut_ptr().add(16), slots.pool(0).0, 16).unwrap();
    }
    stream.synchronize().unwrap();
    let entries: Vec<i32> =
        seen[..16].as_chunks::<4>().0.iter().map(|entry| i32::from_ne_bytes(*entry)).collect();
    wait(&mut slots);
    assert_eq!((entries, &seen[16..]), (vec![-1, 0, -1, -1], &[11; 16][..]), "{}", B::NAME);
}

#[test]
fn cuda_times_an_upload_and_orders_a_move() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        return eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
    }
    let wanted = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0".into());
    for ordinal in wanted.split(',').filter_map(|d| d.trim().parse().ok()) {
        let device = ares_cuda::Device::open(ordinal, ares_cuda::Wait::Spin).unwrap();
        uploads_are_timed_by_the_device::<ares_gpu::Cuda>(&device);
        a_move_writes_the_last_entry::<ares_gpu::Cuda>(&device);
        a_step_waits_for_a_move::<ares_gpu::Cuda>(&device);
    }
}

#[test]
fn vulkan_times_an_upload_and_orders_a_move() {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        return eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
    }
    // Opened once and never closed, as in `expert_vulkan.rs`.
    static DEVICES: OnceLock<Vec<ares_vulkan::Device>> = OnceLock::new();
    let devices = DEVICES.get_or_init(|| {
        let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
        ordinals.iter().map(|o| ares_vulkan::Device::open(*o).expect("open")).collect()
    });
    for device in devices {
        uploads_are_timed_by_the_device::<ares_gpu::Vulkan>(device);
        a_move_writes_the_last_entry::<ares_gpu::Vulkan>(device);
        a_step_waits_for_a_move::<ares_gpu::Vulkan>(device);
    }
}
