//! How a Vulkan step hands the decode kernels of the experts a route record whose missing
//! experts the host has seen to (#214), measured per device: what a layer costs more than the
//! same work with no host in it, for each way that works on one queue.
//!
//! A layer here is its two pieces of device work, the router (a fill of `ROUTER_BYTES` and the
//! route record copied to host memory) and the experts (a copy of `EXPERT_BYTES`), in a step of
//! `LAYERS` layers:
//!
//! - `inline`: the step as one stream of work; the host reads nothing. The floor.
//! - `split`: the step split at each layer: the host waits for the router's record, reads it,
//!   writes the slot table (a copy from host memory, as an upload of a missing expert would be)
//!   and enqueues the experts. Works on every device; the device idles while the host reacts.
//! - `gate`: the whole step enqueued ahead, the experts of each layer behind a gate the host
//!   opens ([`ares_vulkan::HostGate`], a timeline semaphore it signals) once it has read the
//!   layer's record and written the table itself into host memory the device reads
//!   ([`ares_vulkan::HostPages`] imported with [`DeviceBuffer::import_host`]), which the
//!   experts read behind the gate (a copy of the table into device memory): the same write and
//!   read as the split's upload, done the way the gate must do it, since an upload cannot be a
//!   later batch of the one queue. No submission in the host's reaction.
//!
//! (A kernel that polls host memory for the host's write, CUDA's way, never sees it on this
//! machine's NVIDIA driver, `src/mesh.rs`, and holds the queue: not measured here.)
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_handoff_bench [device]
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use std::sync::Arc;

use ares_vulkan::{
    Device, DeviceBuffer, Event, HostGate, HostPages, Result, StagingBuffer, Stream, devices,
};

const LAYERS: usize = 40;
const ROUTER_BYTES: usize = 1 << 20;
const RECORD_BYTES: usize = 4096;
const EXPERT_BYTES: usize = 8 << 20;
const TABLE_BYTES: usize = 1024;
const ROUNDS: usize = 7;

struct Rig {
    router: DeviceBuffer,
    record: DeviceBuffer,
    table: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    /// A record copied to the host per layer, and the table the host writes.
    host: Vec<StagingBuffer>,
    upload: StagingBuffer,
    /// The tables the host writes for the gate, one a layer, in host memory the device reads.
    written: Arc<HostPages>,
    written_buffer: DeviceBuffer,
}

impl Rig {
    fn new(device: &Device) -> Result<Self> {
        let written = Arc::new(HostPages::new(&[device], LAYERS * TABLE_BYTES)?);
        Ok(Self {
            router: DeviceBuffer::new(device, ROUTER_BYTES as u64)?,
            record: DeviceBuffer::new(device, RECORD_BYTES as u64)?,
            table: DeviceBuffer::new(device, TABLE_BYTES as u64)?,
            a: DeviceBuffer::new(device, EXPERT_BYTES as u64)?,
            b: DeviceBuffer::new(device, EXPERT_BYTES as u64)?,
            host: (0..LAYERS)
                .map(|_| StagingBuffer::new(device, RECORD_BYTES))
                .collect::<Result<_>>()?,
            upload: StagingBuffer::new(device, TABLE_BYTES)?,
            written: written.clone(),
            written_buffer: DeviceBuffer::import_host(device, &written)?,
        })
    }

    /// What the host writes for the gate: the layer's table, into the pages the device reads.
    fn write_table(&self, i: usize) {
        let table = [i as u8; TABLE_BYTES];
        // SAFETY: the pages hold a table a layer; the device reads layer `i`'s only behind its
        // gate, which opens after this write.
        unsafe {
            let at = self.written.as_ptr().add(i * TABLE_BYTES);
            std::ptr::copy_nonoverlapping(table.as_ptr(), at, TABLE_BYTES)
        };
    }

    /// The device's read of the table the host wrote, behind the gate.
    fn read_table(&self, stream: &Stream, i: usize) -> Result<()> {
        let from = self.written_buffer.ptr().offset((i * TABLE_BYTES) as u64);
        // SAFETY: the table and the imported pages are the rig's, alive until the stream is
        // synchronised.
        unsafe { stream.copy(self.table.ptr(), from, TABLE_BYTES) }
    }

    /// The router of layer `i`: its work and its record on the way to the host.
    fn router(&self, stream: &Stream, i: usize) -> Result<()> {
        // SAFETY: whole buffers of the rig, alive until the stream is synchronised.
        unsafe {
            stream.fill(self.router.ptr(), i as u8, ROUTER_BYTES)?;
            stream.copy(self.record.ptr(), self.router.ptr(), RECORD_BYTES)?;
            stream.copy_to_staging(&self.host[i], 0, self.record.ptr(), RECORD_BYTES)
        }
    }

    /// The experts of a layer.
    fn experts(&self, stream: &Stream) -> Result<()> {
        // SAFETY: as above.
        unsafe { stream.copy(self.b.ptr(), self.a.ptr(), EXPERT_BYTES) }
    }

    /// What the host does with a record: reads it.
    fn read(&self, i: usize) -> u8 {
        // SAFETY: the staging buffer holds RECORD_BYTES the device wrote before the host waited.
        let bytes = unsafe { std::slice::from_raw_parts(self.host[i].as_ptr(), RECORD_BYTES) };
        bytes.iter().fold(0u8, |a, b| a ^ b)
    }
}

fn inline(rig: &Rig, stream: &Stream) -> Result<Duration> {
    let start = Instant::now();
    for i in 0..LAYERS {
        rig.router(stream, i)?;
        rig.experts(stream)?;
    }
    stream.synchronize()?;
    Ok(start.elapsed())
}

fn split(rig: &Rig, stream: &Stream) -> Result<Duration> {
    let start = Instant::now();
    for i in 0..LAYERS {
        rig.router(stream, i)?;
        stream.synchronize()?;
        std::hint::black_box(rig.read(i));
        // SAFETY: the table and the upload buffer are the rig's.
        unsafe { stream.copy_from_staging(rig.table.ptr(), &rig.upload, 0, TABLE_BYTES)? };
        rig.experts(stream)?;
    }
    stream.synchronize()?;
    Ok(start.elapsed())
}

fn gate(rig: &Rig, device: &Device, stream: &Stream, base: u64) -> Result<Duration> {
    let gate = HostGate::new(device)?;
    let events: Vec<Event> = (0..LAYERS).map(|_| Event::new(device)).collect::<Result<_>>()?;
    let recorded = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let opener = scope.spawn(|| -> Result<()> {
            for (i, event) in events.iter().enumerate() {
                // The event is recorded by the other thread; wait until it is, then for it.
                while recorded.load(Ordering::Acquire) <= i {
                    std::hint::spin_loop();
                }
                event.synchronize()?;
                std::hint::black_box(rig.read(i));
                rig.write_table(i);
                gate.open(base + i as u64 + 1)?;
            }
            Ok(())
        });
        for (i, event) in events.iter().enumerate() {
            rig.router(stream, i)?;
            event.record(stream)?;
            recorded.store(i + 1, Ordering::Release);
            gate.wait(stream, base + i as u64 + 1)?;
            rig.read_table(stream, i)?;
            rig.experts(stream)?;
        }
        stream.synchronize()?;
        opener.join().expect("the opener")
    })?;
    Ok(start.elapsed())
}

fn main() -> Result<()> {
    let only: Option<u32> = std::env::args().nth(1).and_then(|a| a.parse().ok());
    for info in devices()? {
        if only.is_some_and(|d| d != info.ordinal) {
            continue;
        }
        let device = Device::open(info.ordinal)?;
        let rig = Rig::new(&device)?;
        let stream = Stream::new(&device)?;
        let mut best = [Duration::MAX; 3];
        for round in 0..ROUNDS {
            best[0] = best[0].min(inline(&rig, &stream)?);
            best[1] = best[1].min(split(&rig, &stream)?);
            best[2] = best[2].min(gate(&rig, &device, &stream, (round * LAYERS) as u64)?);
        }
        let per_layer = |d: Duration| d.as_secs_f64() * 1e6 / LAYERS as f64;
        println!(
            "Vulkan{} {}: a layer {:.1} us inline, {:.1} us split (+{:.1}), {:.1} us gated (+{:.1}); \
             fastest of {ROUNDS} rounds of {LAYERS} layers",
            info.ordinal,
            info.name,
            per_layer(best[0]),
            per_layer(best[1]),
            per_layer(best[1]) - per_layer(best[0]),
            per_layer(best[2]),
            per_layer(best[2]) - per_layer(best[0]),
        );
    }
    Ok(())
}
