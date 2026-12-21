//! Whether a submission and an upload cost more the more host memory the process holds for a
//! device (#345, #438): the RAM tier of experts is that memory, tens of GiB of it on a machine
//! with much RAM. On RADV every buffer that is not the device's own is named in each
//! submission (#182), and amdgpu faults the pages of every imported one in again each time
//! (#438); this measures the same on any driver.
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_tier_submit_bench -- [device] [GiB,...] [mode]
//! ```
//!
//! For each size (default 0,4,8,16 GiB) the bench holds that much host memory in pieces of
//! 64 MiB (the RAM tier's), then times: an empty submission (one fill of 4 bytes, submitted
//! and waited for), one upload of an expert's 1.75 MiB from the last piece and from the first,
//! and a step's worth of 32 uploads from the last piece in one submission. Medians of many.
//! The first line names the device and how its driver takes host memory (`Device::host_rule`).
//! The mode is how the pieces are made:
//!
//! - `allocated` (the default): memory the driver allocates, cached for the CPU, which the
//!   host maps (`PinnedBuffer::allocated`). The RAM tier of a device that takes no host
//!   pages, as AMD's drivers (#438).
//! - `register`: the host's own pages, mapped by the bench and imported into the device one
//!   piece at a time (`HostRegistration::new`). The RAM tier as it was before #438. A device
//!   that takes no host pages refuses it by name; `ARES_TEST_VULKAN_HOST_PAGES=imported` makes
//!   the device import anyway, to measure what that costs on its driver.
//! - `import`: host pages that two devices import (`PinnedBuffer::shared` with both devices
//!   open), as a machine of several devices has them.

use std::time::Instant;

use ares_vulkan::{
    Device, DeviceBuffer, HostFill, HostRegistration, PinnedBuffer, Stream, devices,
};

const PIECE: usize = 64 << 20;
const EXPERT: usize = 1_835_008;
const STEP_UPLOADS: usize = 32;

/// How the pieces are made.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Allocated,
    Register,
    Import,
}

/// One piece of the held memory.
enum Piece {
    /// The driver's memory, or pages two devices import.
    Pinned(PinnedBuffer),
    /// Anonymous pages of the bench, imported into the one device.
    Registered { map: *mut libc::c_void, registration: Option<HostRegistration> },
}

impl Piece {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Piece::Pinned(buffer) => buffer.as_ptr(),
            Piece::Registered { map, .. } => map.cast::<u8>().cast_const(),
        }
    }

    /// Writes a byte in every page, as the tier writes experts into it.
    fn touch(&mut self) {
        match self {
            Piece::Pinned(buffer) => buffer.iter_mut().step_by(4096).for_each(|b| *b = 1),
            // SAFETY: the map holds `PIECE` writable bytes.
            Piece::Registered { map, .. } => unsafe {
                std::slice::from_raw_parts_mut(map.cast::<u8>(), PIECE)
                    .iter_mut()
                    .step_by(4096)
                    .for_each(|b| *b = 1)
            },
        }
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        if let Piece::Registered { map, registration } = self {
            // The import goes before the memory it covers.
            drop(registration.take());
            // SAFETY: mapped in `register`; nothing uses the pages any more.
            unsafe { libc::munmap(*map, PIECE) };
        }
    }
}

/// Maps 64 MiB of anonymous pages and imports them into `device`.
fn register(device: &Device) -> Piece {
    // SAFETY: an anonymous private mapping of `PIECE` bytes, unmapped when the piece drops.
    let map = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            PIECE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(map, libc::MAP_FAILED, "mmap");
    // SAFETY: the mapping is page aligned and lives until the piece drops.
    let registration = unsafe { HostRegistration::new(device, map.cast::<u8>(), PIECE, false) }
        .unwrap_or_else(|error| {
            eprintln!("{error}");
            eprintln!("set ARES_TEST_VULKAN_HOST_PAGES=imported to measure imports on this driver");
            std::process::exit(2);
        });
    Piece::Registered { map, registration: Some(registration) }
}

fn make(device: &Device, mode: Mode) -> Piece {
    match mode {
        Mode::Allocated => Piece::Pinned(
            PinnedBuffer::allocated(device, PIECE, HostFill::Any).expect("an allocated piece"),
        ),
        Mode::Register => register(device),
        Mode::Import => Piece::Pinned(PinnedBuffer::shared(device, PIECE).expect("piece")),
    }
}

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
    let mode = match args.next().as_deref() {
        None | Some("allocated") => Mode::Allocated,
        Some("register") => Mode::Register,
        Some("import") => Mode::Import,
        Some(other) => {
            eprintln!("unknown mode '{other}': allocated, register or import");
            std::process::exit(2);
        }
    };
    let device = Device::open(ordinal).expect("open");
    println!("device {ordinal} {}: {}", device.info().name, device.host_rule());
    // With a second device open, page-locked memory is host pages that both import.
    let _other = match mode {
        Mode::Import => {
            if !device.imports_host_pages() {
                eprintln!(
                    "this device takes no host pages; set ARES_TEST_VULKAN_HOST_PAGES=imported to \
                     measure imports on this driver"
                );
                std::process::exit(2);
            }
            let other = devices()
                .expect("devices")
                .iter()
                .map(|d| d.ordinal)
                .find(|&o| o != ordinal)
                .expect("a second device for imports");
            Some(Device::open(other).expect("open the second device"))
        }
        _ => None,
    };
    let stream = Stream::new(&device).expect("stream");
    let target = DeviceBuffer::new(&device, (EXPERT * STEP_UPLOADS) as u64).expect("slots");
    // One small piece that is always there, the source of the uploads at size 0.
    let first = make(&device, mode);
    let mut held: Vec<Piece> = Vec::new();
    println!(
        "pieces of {} MiB, {}",
        PIECE >> 20,
        match mode {
            Mode::Allocated => "the driver's cached memory, which the host maps",
            Mode::Register => "the host's pages, each imported into the device",
            Mode::Import => "host pages imported into two devices",
        }
    );
    println!("held_gib submit_us upload_us upload_first_us step_of_{STEP_UPLOADS}_us alloc_s");
    for &gib in &sizes {
        let begun = Instant::now();
        let want = (gib << 30) as usize / PIECE;
        while held.len() < want {
            let mut piece = make(&device, mode);
            // Touch it, as the tier writes experts into it.
            piece.touch();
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
