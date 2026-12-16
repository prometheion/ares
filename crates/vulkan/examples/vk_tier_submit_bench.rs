//! Whether a submission and an upload cost more the more page-locked host memory the process
//! holds for a device (#345): the RAM tier of experts is that memory, tens of GiB of it on a
//! machine with much RAM. On RADV every buffer that is not the device's own is named in each
//! submission (#182); this measures the same on any driver.
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_tier_submit_bench -- [device] [GiB,...] [import]
//! ```
//!
//! For each size (default 0,4,8,16 GiB) the bench holds that much page-locked memory in pieces
//! of 64 MiB (the RAM tier's), then times: an empty submission (one fill of 4 bytes, submitted
//! and waited for), one upload of an expert's 1.75 MiB from the last piece and from the first,
//! and a step's worth of 32 uploads from the last piece in one submission. Medians of many.
//! `import` makes the pieces host pages that two devices import (`PinnedBuffer::new` with both
//! devices open), as a machine of several devices does; by default they are the device's own
//! memory that the host maps.

use std::time::Instant;

use ares_vulkan::{Device, DeviceBuffer, PinnedBuffer, Stream, devices};

const PIECE: usize = 64 << 20;
const EXPERT: usize = 1_835_008;
const STEP_UPLOADS: usize = 32;

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let ordinal: u32 = args.next().and_then(|a| a.parse().ok()).unwrap_or(0);
    let sizes: Vec<u64> = args
        .next()
        .map(|a| a.split(',').filter_map(|s| s.parse().ok()).collect())
        .unwrap_or_else(|| vec![0, 4, 8, 16]);
    let import = args.next().is_some_and(|a| a == "import");
    let device = Device::open(ordinal).expect("open");
    // With a second device open, page-locked memory is host pages that both import.
    let _other = match import {
        true => {
            let other = devices()
                .expect("devices")
                .iter()
                .map(|d| d.ordinal)
                .find(|&o| o != ordinal)
                .expect("a second device for imports");
            Some(Device::open(other).expect("open the second device"))
        }
        false => None,
    };
    let stream = Stream::new(&device).expect("stream");
    let target = DeviceBuffer::new(&device, (EXPERT * STEP_UPLOADS) as u64).expect("slots");
    // One small piece that is always there, the source of the uploads at size 0.
    let first = PinnedBuffer::new(&device, PIECE).expect("first piece");
    let mut held: Vec<PinnedBuffer> = Vec::new();
    println!(
        "device {ordinal} {}, pieces of {} MiB, {}",
        device.info().name,
        PIECE >> 20,
        if import { "imports into two devices" } else { "the device's own host memory" }
    );
    println!("held_gib submit_us upload_us upload_first_us step_of_{STEP_UPLOADS}_us alloc_s");
    for &gib in &sizes {
        let begun = Instant::now();
        let want = (gib << 30) as usize / PIECE;
        while held.len() < want {
            let mut piece = PinnedBuffer::new(&device, PIECE).expect("piece");
            // Touch it, as the tier writes experts into it.
            piece.iter_mut().step_by(4096).for_each(|b| *b = 1);
            held.push(piece);
        }
        let alloc = begun.elapsed().as_secs_f64();
        let source = held.last().unwrap_or(&first);
        let mut submit = Vec::new();
        for _ in 0..300 {
            let t = Instant::now();
            // SAFETY: the target holds 4 bytes at its start.
            unsafe { stream.fill(target.ptr(), 0, 4) }.expect("fill");
            stream.synchronize().expect("sync");
            submit.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let mut upload = Vec::new();
        for _ in 0..100 {
            let t = Instant::now();
            // SAFETY: the source is locked for the device and holds EXPERT bytes; the target too.
            unsafe { stream.copy_from_host(target.ptr(), source.as_ptr(), EXPERT) }.expect("copy");
            stream.synchronize().expect("sync");
            upload.push(t.elapsed().as_secs_f64() * 1e6);
        }
        // The same from the first piece, made before any other: whether a slower upload is the
        // amount held or where the newest piece lies.
        let mut upload_first = Vec::new();
        for _ in 0..100 {
            let t = Instant::now();
            // SAFETY: as above.
            unsafe { stream.copy_from_host(target.ptr(), first.as_ptr(), EXPERT) }.expect("copy");
            stream.synchronize().expect("sync");
            upload_first.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let mut step = Vec::new();
        for _ in 0..30 {
            let t = Instant::now();
            for i in 0..STEP_UPLOADS {
                let at = i * EXPERT;
                // SAFETY: as above; each upload goes to its own range of the target, and the
                // source's 32 ranges lie in its 64 MiB.
                unsafe {
                    stream.copy_from_host(
                        target.ptr().offset(at as u64),
                        source.as_ptr().add(at),
                        EXPERT,
                    )
                }
                .expect("copy");
            }
            stream.synchronize().expect("sync");
            step.push(t.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "{gib} {:.1} {:.1} {:.1} {:.1} {alloc:.1}",
            median(submit),
            median(upload),
            median(upload_first),
            median(step)
        );
    }
}
