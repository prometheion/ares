//! What a driver does when the host memory a device reads over the bus fills its heap, up to the
//! heap's size and past it (#568): whether an allocation is refused, a submission fails, the
//! device is lost or the machine swaps, and whether the driver's budget (`VK_EXT_memory_budget`)
//! follows what others hold. The headroom the engine keeps in that heap comes from it
//! (`crates/server/src/load/host_heap.rs`).
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_heap_fill -- [device] [register|allocated] [GiB] [seconds]
//! ```
//!
//! It takes pieces of 64 MiB, as the RAM tier of experts does, until it holds the GiB named
//! (default: past the heap's size by 1 GiB), the device refuses one, or the machine has less than
//! `ARES_FILL_LEAVE_MIB` (default 3072) left. After every eighth of the heap the device reads
//! every byte of every piece, in as few submissions as the stream makes of it, and a line says
//! what is held, the heap's budget and usage, the speed of the read, and what the machine has
//! free. At the end the device reads everything once more, a word of every page is checked, for
//! as long as the seconds named, and the memory is given back.
//!
//! `register` (the default) are the process's own pages, imported (`HostRegistration`);
//! `allocated` is memory the driver allocates (`PinnedBuffer::allocated`).
//!
//! It fills the machine's memory: run it only on a machine that may run out of it. In a
//! container the numbers of the whole machine are read as well (the memory of its nodes and its
//! swap), since the container's own do not show what the machine has left.

use std::time::{Duration, Instant};

use ares_vulkan::{Device, DeviceBuffer, HostFill, HostRegistration, PinnedBuffer, Stream};

const PIECE: usize = 64 << 20;
const PAGE: usize = 4096;
const GIB: f64 = (1u64 << 30) as f64;

/// One piece of the held memory.
enum Piece {
    Allocated(PinnedBuffer),
    Registered { map: *mut u8, registration: Option<HostRegistration> },
}

impl Piece {
    fn new(device: &Device, allocated: bool) -> Result<Self, ares_vulkan::Error> {
        if allocated {
            return PinnedBuffer::allocated(device, PIECE, HostFill::Any).map(Piece::Allocated);
        }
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
        let mut piece = Piece::Registered { map: map.cast(), registration: None };
        // SAFETY: the mapping is page aligned and lives until the piece drops.
        let made = unsafe { HostRegistration::new(device, map.cast(), PIECE, false) }?;
        if let Piece::Registered { registration, .. } = &mut piece {
            *registration = Some(made);
        }
        Ok(piece)
    }

    fn at(&self) -> *mut u8 {
        match self {
            Piece::Allocated(buffer) => buffer.as_ptr().cast_mut(),
            Piece::Registered { map, .. } => *map,
        }
    }

    /// Writes the word of each page: the piece's number and the page's.
    fn write(&self, number: usize) {
        for page in 0..PIECE / PAGE {
            // SAFETY: inside the piece, which nothing else uses now; pages are aligned for a u64.
            unsafe { self.at().add(page * PAGE).cast::<u64>().write(word(number, page)) };
        }
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        if let Piece::Registered { map, registration } = self {
            // The import goes before the memory it covers.
            drop(registration.take());
            // SAFETY: mapped in `new`; nothing uses the pages any more.
            unsafe { libc::munmap(map.cast(), PIECE) };
        }
    }
}

fn word(piece: usize, page: usize) -> u64 {
    ((piece as u64 + 1) << 32) | page as u64
}

/// A number of `file` in its own unit, by the start of its line.
fn number(file: &str, name: &str) -> u64 {
    let text = std::fs::read_to_string(file).unwrap_or_default();
    text.lines()
        .filter(|line| line.contains(name))
        .filter_map(|line| line.split_whitespace().find_map(|w| w.parse::<u64>().ok()))
        .next_back()
        .unwrap_or(0)
}

/// What the whole machine has left in MiB: free pages and the page cache of its first node.
fn left_mib() -> u64 {
    let node = |name: &str| {
        let text = std::fs::read_to_string("/sys/devices/system/node/node0/meminfo");
        text.unwrap_or_default()
            .lines()
            .find(|line| line.contains(name))
            .and_then(|line| line.split_whitespace().nth(3)?.parse::<u64>().ok())
            .unwrap_or(0)
            / 1024
    };
    node(" MemFree:") + node("Active(file):") + node("Inactive(file):")
}

struct Bench {
    device: Device,
    stream: Stream,
    /// The device reads the pieces into this, one over the other.
    target: DeviceBuffer,
    held: Vec<Piece>,
    /// The pages the machine had swapped out before.
    swapped: u64,
}

impl Bench {
    /// The device reads every piece whole: GiB per second.
    fn read(&self) -> Result<f64, String> {
        let begun = Instant::now();
        for piece in &self.held {
            // SAFETY: the piece is locked for the device and holds PIECE bytes, as the target
            // does; nothing writes it before the stream has finished.
            unsafe { self.stream.copy_from_host(self.target.ptr(), piece.at(), PIECE) }
                .map_err(|e| format!("a copy: {e}"))?;
        }
        self.stream.synchronize().map_err(|e| format!("a submission: {e}"))?;
        Ok(self.held.len() as f64 * PIECE as f64 / GIB / begun.elapsed().as_secs_f64())
    }

    /// Reads each piece through the device into `back` and compares the word of every page.
    fn check(&self, back: &mut PinnedBuffer) -> Result<(), String> {
        for (number, piece) in self.held.iter().enumerate() {
            // SAFETY: as in `read`; `back` holds PIECE bytes and is read after the wait.
            unsafe {
                self.stream
                    .copy_from_host(self.target.ptr(), piece.at(), PIECE)
                    .and_then(|()| {
                        self.stream.copy_to_host(back.as_mut_ptr(), self.target.ptr(), PIECE)
                    })
                    .and_then(|()| self.stream.synchronize())
            }
            .map_err(|e| format!("piece {number}: {e}"))?;
            for page in 0..PIECE / PAGE {
                // SAFETY: inside `back`, whose writes have finished.
                let got = unsafe { back.as_ptr().add(page * PAGE).cast::<u64>().read() };
                if got != word(number, page) {
                    return Err(format!("piece {number}, page {page}: read {got:#x}"));
                }
            }
        }
        Ok(())
    }

    fn line(&self, what: &str) {
        let heap = self.device.host_heap().expect("a host heap");
        let gib = |bytes: Option<u64>| bytes.map_or(-1.0, |b| b as f64 / GIB);
        println!(
            "held {:.2} GiB; heap {:.2}, budget {:.3}, usage {:.3}; available here {} MiB, left \
             on the machine {} MiB, swapped out since the start {} MiB; {what}",
            (self.held.len() * PIECE) as f64 / GIB,
            heap.size as f64 / GIB,
            gib(heap.budget),
            gib(heap.usage),
            number("/proc/meminfo", "MemAvailable:") / 1024,
            left_mib(),
            ((number("/proc/vmstat", "pswpout ") - self.swapped) * PAGE as u64) >> 20,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let named = |at: usize| args.get(at).and_then(|a| a.parse::<f64>().ok());
    let allocated = args.get(1).is_some_and(|mode| mode == "allocated");
    let leave = std::env::var("ARES_FILL_LEAVE_MIB").ok().and_then(|v| v.parse().ok());
    let leave: u64 = leave.unwrap_or(3072);
    let device = Device::open(named(0).unwrap_or(0.0) as u32).expect("open");
    let heap = device.host_heap().expect("a host heap");
    let upto = named(2).unwrap_or(heap.size as f64 / GIB + 1.0);
    println!("{}: {} pieces up to {upto} GiB", device.info().name, args.get(1).map_or("", |m| m));
    let mut back = PinnedBuffer::for_device(&device, PIECE).expect("the buffer read back into");
    let mut bench = Bench {
        stream: Stream::new(&device).expect("stream"),
        target: DeviceBuffer::new(&device, PIECE as u64).expect("target"),
        device,
        held: Vec::new(),
        swapped: number("/proc/vmstat", "pswpout "),
    };
    bench.line("nothing held");
    while ((bench.held.len() + 1) * PIECE) as f64 / GIB <= upto {
        if left_mib() < leave {
            bench.line("the machine has too little left: stopped");
            break;
        }
        let piece = match Piece::new(&bench.device, allocated) {
            Ok(piece) => piece,
            Err(error) => {
                bench.line(&format!("a piece is refused: {error}"));
                break;
            }
        };
        piece.write(bench.held.len());
        bench.held.push(piece);
        // Each eighth of the heap, and every second piece in its last half GiB and past it.
        let near = (bench.held.len() * PIECE) as u64 + (512 << 20) > heap.size;
        let eighth = (heap.size as usize / 8 / PIECE).max(1);
        if bench.held.len().is_multiple_of(if near { 2 } else { eighth }) {
            match bench.read() {
                Ok(speed) => bench.line(&format!("read whole at {speed:.1} GiB/s")),
                Err(error) => {
                    bench.line(&format!("FAILED: {error}"));
                    break;
                }
            }
        }
    }
    let begun = Instant::now();
    loop {
        match bench.read().and_then(|speed| bench.check(&mut back).map(|()| speed)) {
            Ok(speed) => bench.line(&format!("read whole at {speed:.1} GiB/s, every page right")),
            Err(error) => {
                bench.line(&format!("FAILED: {error}"));
                break;
            }
        }
        if begun.elapsed().as_secs_f64() >= named(3).unwrap_or(0.0) {
            break;
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    let begun = Instant::now();
    bench.held.clear();
    bench.line(&format!("given back in {:.1} s", begun.elapsed().as_secs_f64()));
}
