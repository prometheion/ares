//! What the K and V of a page in page-locked RAM cost a decode step on a device, and what an
//! expert's upload costs there, measured when a model is loaded: the inputs of the rule that
//! decides how many pages of K and V stay in VRAM (`ares_runtime::worth::near_pages`, #195, #211).
//!
//! The attention of an indexed layer reads, per decode row, the cells its indexer picks: up to
//! `top_k` cells in blocks and the tail. Where those cells lie in page-locked RAM the kernels read
//! them over the link (`ares_model::blocks::far`); the measurement runs the decode attention of
//! the model's geometry over the same cells once in VRAM and once in RAM, and divides the
//! difference by the cells read: what a cell of one layer costs a decode row from RAM. A page
//! kept in VRAM saves that for every cell of it a row reads, and takes VRAM the expert slots
//! would have: a miss they would have spared costs an expert's upload over the same link, which
//! is timed too, where the tier of experts in RAM holds the expert, and a read from the drive
//! before it where no tier does; the server prices that part (`ares_runtime::worth::ExpertPrices`,
//! its `drive`), from what the RAM holds of the tier's want and the drive's rate.
//!
//! A step reads its far cells once and the weights it reads after them leave none in the
//! device's caches, so no timed launch or copy finds host memory there: each follows a write
//! of [`EVICT`] bytes of VRAM, and a launch then follows an untimed one over the VRAM pool, which
//! caches all it reads but the far cells, as launches back to back do. A device that caches
//! host memory (Vulkan on NVIDIA: the RTX 4070's L2 served a copy of 2 MiB it had read before
//! at 73 GB/s, the link gives 25) would otherwise price RAM as near as VRAM.
//!
//! What the measurement takes: a few MiB of VRAM and of page-locked RAM and [`EVICT`] bytes of
//! VRAM for a moment, the attention module once more, and some tens of milliseconds per device.
//! `crates/cuda/examples/far_attention_bench.rs` is the same measurement as a bench, over
//! contexts and shapes.

use std::time::{Duration, Instant};

use ares_gpu::{AttendBuffers, CacheFormat, DevicePtr, ENTRY_CELLS};

use super::super::part::geometry;
use super::OpenError;
use crate::blocks::far::converted_entry;
use crate::mixture::backend::prelude::*;
use crate::qwen4exp::Config;

/// What a device was measured to pay for K and V in RAM and for an expert's upload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearPrice {
    /// Seconds a decode row's attention takes more for one cell of one layer that it reads from
    /// page-locked RAM instead of VRAM.
    pub far_cell: f64,
    /// Seconds one expert of `expert_bytes` takes to upload from page-locked RAM.
    pub upload: f64,
    /// The cells of a layer the measured row read.
    pub cells: u32,
    /// The bytes of a page's K and V of one attention layer (a converted entry).
    pub layer_bytes: u64,
    /// How long the measurement took.
    pub took: Duration,
    /// Whether the device's attention keeps copies of the far blocks it reads in VRAM (#318,
    /// `AttentionKernels::far_blocks`).
    pub far_blocks: bool,
}

/// The launches timed per side and round, and the rounds, of which the fastest counts: other
/// work on the machine (a copy on the link, the CPU's) makes a round slower, never faster.
const LAUNCHES: u32 = 16;
const ROUNDS: u32 = 3;

/// The VRAM the measurement writes before each timed launch and round of copies, which leaves
/// nothing it read before in the device's caches: more than the largest last cache of a card
/// (the RTX 4090's L2 72 MiB, a Radeon RX 7900 XTX's Infinity Cache 96 MiB). Writing it, and
/// the untimed launch after it, keep the device busy while the timed launch and its events are
/// enqueued, so no gap is timed.
const EVICT: u64 = 128 << 20;

/// Measures [`NearPrice`] on `device` for the attention layers of `config` with K and V in `kv`
/// and experts of `expert_bytes` bytes. Nothing stays on the device.
pub fn near_price<B: MixtureGpu>(
    device: &B::Device,
    config: &Config,
    kv: (CacheFormat, CacheFormat),
    expert_bytes: u64,
) -> Result<NearPrice, OpenError> {
    let started = Instant::now();
    let cuda = |e: ares_gpu::Error| OpenError::Device(e.into());
    // A context four times what a row reads, so that the picks are spread over it as in a
    // long one, in whole pages.
    let read = config.indexer.dense_limit() as u32;
    let bench = Bench::<B>::new(device, geometry(config, kv), 4 * read)?;
    let picks = picks(config, bench.len);
    let cells: u32 = picks.iter().map(|r| r.end - r.start).sum();
    let (mut near, mut far) = (f64::MAX, f64::MAX);
    for _ in 0..ROUNDS {
        near = near.min(bench.time(&picks, false)?);
        far = far.min(bench.time(&picks, true)?);
    }
    let far_cell = (far - near).max(0.0) / f64::from(cells);
    let empty_caches = || bench.empty_caches();
    let upload =
        upload_time::<B>(device, &bench.stream, expert_bytes, &empty_caches).map_err(cuda)?;
    bench.stream.synchronize().map_err(cuda)?;
    Ok(NearPrice {
        far_cell,
        upload,
        cells,
        layer_bytes: bench.geo.converted_entry_bytes(),
        took: started.elapsed(),
        far_blocks: bench.kernels.far_blocks(),
    })
}

/// What a link of an MTP block was measured to pay for its attention on a device (#327): over
/// the indexer's picks of a long context, and over a window of the newest cells in VRAM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowPrice {
    /// Seconds a decode row's attention over the indexer's picks takes, the cells in VRAM and
    /// in page-locked RAM.
    pub picks_near: f64,
    pub picks_far: f64,
    /// The cells the picks are (the indexer's dense limit, in blocks and the tail).
    pub picks: u32,
    /// Seconds the attention over a window of the newest `short` cells in VRAM takes, and
    /// what each further cell of a window adds (over a window of `long` cells).
    pub window: f64,
    pub per_cell: f64,
    pub short: u32,
    pub long: u32,
    /// The bytes of a page's K and V of the block (a converted entry).
    pub layer_bytes: u64,
    /// How long the measurement took.
    pub took: Duration,
}

impl WindowPrice {
    /// Seconds a far cell costs a row more than one in VRAM, by the picks.
    pub fn far_cell(&self) -> f64 {
        (self.picks_far - self.picks_near).max(0.0) / f64::from(self.picks.max(1))
    }

    /// The seconds a row's attention over a window of `cells` newest cells in VRAM takes.
    pub fn window_at(&self, cells: u32) -> f64 {
        self.window + f64::from(cells.saturating_sub(self.short)) * self.per_cell
    }

    /// The seconds a row's attention over the indexer's picks takes where `kept` of the far
    /// cells it reads come from copies in VRAM (`ares_runtime::worth::FAR_KEPT`, 0 without
    /// copies): the far cells the copies miss at the price of RAM.
    pub fn picks_at(&self, kept: f64) -> f64 {
        self.picks_near + (1.0 - kept.clamp(0.0, 1.0)) * (self.picks_far - self.picks_near).max(0.0)
    }

    /// The widest window of the newest cells whose attention in VRAM costs a row no more than
    /// the indexer's picks with `kept` of them from copies ([`WindowPrice::picks_at`]), in
    /// blocks of `block` cells, from `least` cells (the indexer's dense limit: a window reads at
    /// least what a row within it reads) to `most`.
    pub fn widest(&self, kept: f64, block: u32, (least, most): (u32, u32)) -> u32 {
        let budget = self.picks_at(kept) - self.window;
        let more = if self.per_cell > 0.0 { (budget / self.per_cell).max(0.0) } else { 0.0 };
        let block = block.max(1);
        let least = least.next_multiple_of(block);
        let cells = (f64::from(self.short) + more).min(f64::from(most)) as u32;
        (cells / block * block).max(least)
    }
}

/// Measures [`WindowPrice`] on `device` for the attention of the MTP block of `config` (one layer
/// of the model's geometry, its K and V in the block's format, `MTP_KV`): the indexer's picks of
/// a context sixteen times what a row reads, in VRAM and in RAM, and windows of the newest cells
/// of a row's read and of that context in VRAM. Nothing stays on the device.
pub fn window_price<B: MixtureGpu>(
    device: &B::Device,
    config: &Config,
) -> Result<WindowPrice, OpenError> {
    let started = Instant::now();
    let read = config.indexer.dense_limit() as u32;
    let bench = Bench::<B>::new(device, geometry(config, crate::blocks::mtp::MTP_KV), 16 * read)?;
    let len = bench.len;
    let picks = picks(config, len);
    let cells: u32 = picks.iter().map(|r| r.end - r.start).sum();
    let short = read.min(len);
    let (window, long) = (len - short..len, 0..len);
    let (mut near, mut far, mut first, mut all) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
    for _ in 0..ROUNDS {
        near = near.min(bench.time(&picks, false)?);
        far = far.min(bench.time(&picks, true)?);
        first = first.min(bench.time(std::slice::from_ref(&window), false)?);
        all = all.min(bench.time(std::slice::from_ref(&long), false)?);
    }
    Ok(WindowPrice {
        picks_near: near,
        picks_far: far,
        picks: cells,
        window: first,
        per_cell: (all - first).max(0.0) / f64::from(len - short),
        short,
        long: len,
        layer_bytes: bench.geo.converted_entry_bytes(),
        took: started.elapsed(),
    })
}

/// The picks of a row at the last cell of a context of `len` cells: whole blocks of the indexer
/// spread evenly over it (the indexer's are where the scores are; how they spread does not
/// change what a cell costs from RAM), and the tail.
fn picks(config: &Config, len: u32) -> Vec<std::ops::Range<u32>> {
    let ix = &config.indexer;
    let block = ix.block.max(1) as u32;
    let blocks = len / block;
    let picked = (ix.top_k as u32 / block).min(blocks).max(1);
    let mut ranges: Vec<std::ops::Range<u32>> = Vec::new();
    for i in 0..picked {
        let start = (u64::from(i) * u64::from(blocks) / u64::from(picked)) as u32 * block;
        match ranges.last_mut() {
            Some(last) if last.end == start => last.end += block,
            _ => ranges.push(start..start + block),
        }
    }
    let tail_start = ranges.last().map_or(0, |r| r.end).max(blocks * block);
    if tail_start < len {
        ranges.push(tail_start..len);
    }
    ranges
}

/// A context of `len` cells of K and V of one layer of `geo` in VRAM and its copy in
/// page-locked RAM, which the kernels read as a far pool, and the decode attention of one row
/// at its last cell timed over cells of either.
struct Bench<'a, B: MixtureGpu> {
    device: &'a B::Device,
    kernels: B::AttentionKernels,
    stream: B::Stream,
    geo: ares_gpu::CacheGeometry,
    len: u32,
    pool: B::DeviceBuffer,
    _host: B::PinnedBuffer,
    _far_table: ares_gpu::FarTable,
    far_pool: DevicePtr,
    near_table: Vec<u32>,
    near_dev: B::DeviceBuffer,
    far_dev: B::DeviceBuffer,
    q: B::DeviceBuffer,
    out: B::DeviceBuffer,
    evict: B::DeviceBuffer,
}

impl<'a, B: MixtureGpu> Bench<'a, B> {
    fn new(
        device: &'a B::Device,
        geo: ares_gpu::CacheGeometry,
        cells: u32,
    ) -> Result<Self, OpenError> {
        let cuda = |e: ares_gpu::Error| OpenError::Device(e.into());
        let len = cells.next_multiple_of(ENTRY_CELLS);
        let pages = len / ENTRY_CELLS;
        let kernels = B::AttentionKernels::load(device).map_err(cuda)?;
        let stream = B::Stream::new(device).map_err(cuda)?;
        let entry = geo.converted_entry_bytes();
        let bytes = u64::from(pages) * entry;
        let pool = B::DeviceBuffer::new(device, bytes).map_err(cuda)?;
        // SAFETY: the pool holds `bytes`; zeros are valid entries (scales of 0).
        unsafe { stream.fill(pool.ptr(), 0, bytes as usize) }.map_err(cuda)?;
        let (mut host, at) = B::mapped_pinned(device, bytes as usize)?;
        // SAFETY: both hold `bytes`, and the copy has run when `synchronize` returns.
        unsafe { stream.copy_to_host(host.as_mut_ptr(), pool.ptr(), bytes as usize) }
            .map_err(cuda)?;
        stream.synchronize().map_err(cuda)?;
        // The kernels find the host copy as they find a far pool's slots: on Vulkan through the
        // table of its pieces, here one, which is the host copy (`ares_gpu::FarTable`).
        let far_table = device.host().far_table(&[at], &[entry], 1, pages).map_err(cuda)?;
        far_table.set(0, 0, Some(at)).map_err(cuda)?;
        far_table.publish().map_err(cuda)?;
        let far_pool = far_table.kernels(0).map_err(cuda)?;
        let table = |far: bool| -> Vec<u32> {
            (0..pages).map(|page| converted_entry(far.then_some(0), page)).collect()
        };
        let upload = |entries: &[u32]| -> Result<B::DeviceBuffer, OpenError> {
            let raw: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
            let buffer = B::DeviceBuffer::new(device, raw.len() as u64).map_err(cuda)?;
            buffer.write(0, &raw).map_err(cuda)?;
            Ok(buffer)
        };
        let (near_table, far_table_entries) = (table(false), table(true));
        let (near_dev, far_dev) = (upload(&near_table)?, upload(&far_table_entries)?);
        let q_bytes = u64::from(geo.kv_heads * geo.q_per_kv * geo.head_dim) * 4;
        let q = B::DeviceBuffer::new(device, q_bytes).map_err(cuda)?;
        // SAFETY: `q` holds `q_bytes`.
        unsafe { stream.fill(q.ptr(), 0, q_bytes as usize) }.map_err(cuda)?;
        let out = B::DeviceBuffer::new(device, q_bytes).map_err(cuda)?;
        let evict = B::DeviceBuffer::new(device, EVICT).map_err(cuda)?;
        Ok(Self {
            device,
            kernels,
            stream,
            geo,
            len,
            pool,
            _host: host,
            _far_table: far_table,
            far_pool,
            near_table,
            near_dev,
            far_dev,
            q,
            out,
            evict,
        })
    }

    /// Writes [`EVICT`] bytes of VRAM, which leaves nothing read before in the caches.
    fn empty_caches(&self) -> Result<(), ares_gpu::Error> {
        // SAFETY: `evict` holds `EVICT` bytes.
        unsafe { self.stream.fill(self.evict.ptr(), 1, EVICT as usize) }
    }

    /// Seconds the decode attention of a row at the context's last cell over the cells of
    /// `ranges` takes, those cells in RAM where `far`: the mean of [`LAUNCHES`] launches.
    fn time(&self, ranges: &[std::ops::Range<u32>], far: bool) -> Result<f64, OpenError> {
        let cuda = |e: ares_gpu::Error| OpenError::Device(e.into());
        let (device, geo, stream) = (self.device, self.geo, &self.stream);
        let mut planner = B::Planner::new(
            geo,
            B::plan_config(
                &self.kernels,
                ares_cuda::PlanConfig::for_multiprocessors(B::multiprocessors(device)),
            ),
            1,
        );
        planner.sparse(0, &self.near_table, 0, self.len - 1, ranges);
        let plan = planner.finish();
        let buffers = plan.upload(device).map_err(cuda)?;
        let scratch = B::DeviceBuffer::new(device, plan.state_bytes(&geo).max(16)).map_err(cuda)?;
        let scale = 1.0 / (geo.head_dim as f32).sqrt();
        let args = |far: bool| AttendBuffers {
            tables: if far { self.far_dev.ptr() } else { self.near_dev.ptr() },
            exact_pool: DevicePtr::NULL,
            converted_pool: self.pool.ptr(),
            far_pool: self.far_pool,
            far_map: DevicePtr::NULL,
            far_blocks: DevicePtr::NULL,
            q: self.q.ptr(),
            gate: None,
            out: self.out.ptr(),
            scratch: scratch.ptr(),
        };
        let near_args = args(false);
        // SAFETY: the plan names cells of the pages both tables name, which the pool and the
        // host copy hold; the buffers live until the stream is synchronized.
        let launch = |args: &AttendBuffers| unsafe {
            self.kernels.attend(stream, &geo, &buffers, args, scale)
        };
        let args = args(far);
        let timed = || -> Result<f64, ares_gpu::Error> {
            for _ in 0..3 {
                launch(&args)?;
            }
            let events = (0..LAUNCHES)
                .map(|_| Ok((B::Event::timed(device)?, B::Event::timed(device)?)))
                .collect::<Result<Vec<_>, ares_gpu::Error>>()?;
            for (start, stop) in &events {
                // The caches hold all a launch reads but the far cells, as for a decode step's
                // attention: the VRAM it reads is cached as in launches back to back, the far
                // cells it reads once (the step's weights evict them before the next).
                self.empty_caches()?;
                launch(&near_args)?;
                start.record(stream)?;
                launch(&args)?;
                stop.record(stream)?;
            }
            stream.synchronize()?;
            let mut ms = 0.0;
            for (start, stop) in &events {
                ms += f64::from(stop.elapsed_ms_since(start)?);
            }
            Ok(ms / 1e3 / f64::from(LAUNCHES))
        };
        timed().map_err(cuda)
    }
}

/// Seconds an upload of `bytes` from page-locked RAM to `device` takes on `stream`: the fastest
/// of [`ROUNDS`] rounds of four, each of other bytes and after `empty_caches`.
fn upload_time<B: MixtureGpu>(
    device: &B::Device,
    stream: &B::Stream,
    bytes: u64,
    empty_caches: &dyn Fn() -> Result<(), ares_gpu::Error>,
) -> Result<f64, ares_gpu::Error> {
    let len = bytes.max(4096) as usize;
    let host = B::PinnedBuffer::new(device, 4 * len)?;
    let target = B::DeviceBuffer::new(device, len as u64)?;
    let mut best = f64::MAX;
    for _ in 0..ROUNDS {
        let (start, stop) = (B::Event::timed(device)?, B::Event::timed(device)?);
        empty_caches()?;
        start.record(stream)?;
        for k in 0..4 {
            // SAFETY: the host buffer holds four times `len` bytes, the target `len`; both
            // outlive the copies, which have run when `stop` is waited for.
            unsafe { stream.copy_from_host(target.ptr(), host.as_ptr().add(k * len), len)? };
        }
        stop.record(stream)?;
        stop.synchronize()?;
        best = best.min(f64::from(stop.elapsed_ms_since(&start)?) / 1e3 / 4.0);
    }
    Ok(best)
}

/// Seconds a byte takes from page-locked RAM to `device`, uploaded in copies of `bytes`: the
/// fastest of [`ROUNDS`] rounds of four copies, each copy of bytes no copy read before, so that
/// no cache of the device serves them (other work on the link makes a round slower, never
/// faster). The price of a pass's stream (`stream.rs`) until the device has timed its own
/// uploads. Takes `4 * ROUNDS * bytes` of page-locked RAM and `bytes` of VRAM for a moment.
pub(super) fn link_price<B: MixtureGpu>(
    device: &B::Device,
    bytes: u64,
) -> Result<f64, ares_gpu::Error> {
    let len = bytes.max(4096) as usize;
    let copies = 4 * ROUNDS as usize;
    let host = B::PinnedBuffer::new(device, copies * len)?;
    let target = B::DeviceBuffer::new(device, len as u64)?;
    let stream = B::Stream::new(device)?;
    let mut best = f64::MAX;
    for round in 0..ROUNDS as usize {
        let (start, stop) = (B::Event::timed(device)?, B::Event::timed(device)?);
        start.record(&stream)?;
        for k in 0..4 {
            // SAFETY: the host buffer holds `copies` times `len` bytes, the target `len`; both
            // outlive the copies, which have run when `stop` is waited for.
            unsafe {
                stream.copy_from_host(
                    target.ptr(),
                    host.as_ptr().add((round * 4 + k) * len),
                    len,
                )?
            };
        }
        stop.record(&stream)?;
        stop.synchronize()?;
        best = best.min(f64::from(stop.elapsed_ms_since(&start)?) / 1e3 / 4.0);
    }
    Ok(best / len as f64)
}

/// The page-locked bytes [`link_price`] takes for a moment for copies of `bytes`.
pub(super) fn link_price_bytes(bytes: u64) -> u64 {
    4 * u64::from(ROUNDS) * bytes.max(4096)
}

/// The load's line of the link of device `name`: what an expert of `stride` bytes takes at the
/// price [`link_price`] measured, or why there is none.
pub(super) fn link_line(name: &str, stride: u64, measured: &Result<f64, String>) -> String {
    match measured {
        Ok(per_byte) => format!(
            "the link of {name}: an expert of {:.2} MiB goes up from page-locked RAM in {:.0} us \
             ({:.1} GB/s, measured at the load): what a pass's stream is priced at until its own \
             uploads are timed",
            stride as f64 / (1 << 20) as f64,
            per_byte * stride as f64 * 1e6,
            1e-9 / per_byte,
        ),
        Err(e) => format!(
            "the link of {name}: not measured ({e}); passes route their experts until a stream \
             is timed"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn price() -> WindowPrice {
        // A row over the picks: 20 us in VRAM, 160 us with every cell in RAM; a window of 2051
        // cells 18 us, and 5 ns more a cell.
        WindowPrice {
            picks_near: 20e-6,
            picks_far: 160e-6,
            picks: 2048,
            window: 18e-6,
            per_cell: 5e-9,
            short: 2051,
            long: 32816,
            layer_bytes: 73_728,
            took: Duration::ZERO,
        }
    }

    #[test]
    fn the_line_of_a_link_says_what_an_expert_takes_in_one_sentence() {
        // 1.5 MiB at 25 GB/s: 63 us.
        let line = link_line("CUDA0", 3 << 19, &Ok(4e-11));
        assert!(
            line.starts_with(
                "the link of CUDA0: an expert of 1.50 MiB goes up from page-locked RAM in 63 us \
                 (25.0 GB/s, measured at the load)"
            ),
            "{line}"
        );
        let line = link_line("Vulkan1", 1 << 20, &Err("no memory".into()));
        assert_eq!(
            line,
            "the link of Vulkan1: not measured (no memory); passes route their experts until a \
             stream is timed"
        );
        for line in [link_line("CUDA0", 1 << 20, &Ok(4e-11)), line] {
            assert!(!line.contains("  "), "a run of spaces in {line:?}");
        }
    }

    #[test]
    fn the_window_costs_a_link_what_the_indexers_picks_cost_it() {
        let p = price();
        // Without copies the picks cost 160 us: 142 us more than the short window buys
        // 28 400 cells more.
        let widest = p.widest(0.0, 4, (2051, 1 << 20));
        assert_eq!(widest, 30_448);
        assert!(p.window_at(widest) <= p.picks_at(0.0) + 1e-12);
        assert!(p.window_at(widest + 4) > p.picks_at(0.0) - 5e-9 * 4.0);
        // Copies that keep most of the picks leave less to spend.
        let kept = p.widest(0.75, 4, (2051, 1 << 20));
        assert!(kept < widest);
        assert!((p.picks_at(0.75) - 55e-6).abs() < 1e-12);
        // Never fewer cells than a row within the dense limit reads, never more than asked.
        assert_eq!(p.widest(1.0, 4, (2051, 1 << 20)), 2448);
        assert_eq!(WindowPrice { picks_near: 15e-6, ..p }.widest(1.0, 4, (2051, 1 << 20)), 2052);
        assert_eq!(p.widest(0.0, 4, (2051, 10_000)), 10_000);
        assert_eq!(WindowPrice { per_cell: 0.0, ..p }.widest(0.0, 4, (2051, 1 << 20)), 2052);
        assert!((p.far_cell() - 140e-6 / 2048.0).abs() < 1e-15);
    }
}
