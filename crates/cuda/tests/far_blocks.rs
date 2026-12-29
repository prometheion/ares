//! The far blocks in VRAM (`ares_cuda::FarBlocks`, `kernels/attn_far.cuh`): attention that reads
//! the copies the resolve keeps gives the bits of attention that reads the far pool in place,
//! with every hit, miss, forgotten block and overflow, on the direct kernel (8 vectors a row)
//! and on the tensor-core kernel (12), in a format with a tile mean and in one without.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test far_blocks -- --test-threads=1
//! ```

mod common;

use std::collections::BTreeSet;
use std::ops::Range;

use ares_cuda::{
    AttendBuffers, AttentionKernels, AttnRow, CacheFormat, CacheGeometry, Device, DeviceBuffer,
    DevicePtr, Event, FAR_ENTRY, FAR_MIN_SLOTS, FarBlocks, FarCounters, PinnedBuffer, Planner,
    Stream,
};
use common::{Rng, download, f32_bytes, gpus, u32_bytes, upload};

const TILE: u32 = 128;
const CONVERTED: u32 = 0x8000_0000;
const D: u32 = 256;
const TILES: u32 = 64;

/// The f16 bits of `x`, rounded to nearest, as zero below the normal range (test values).
fn f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    let mantissa = bits & 0x7f_ffff;
    let rounded = (((exponent as u32) << 10) | (mantissa >> 13)) + ((mantissa >> 12) & 1);
    sign | rounded.min(0x7bff) as u16
}

/// One layer of one sequence of `TILES` tiles whose converted entries lie in a far pool in
/// page-locked memory, converted there from random exact entries.
struct FarSequence {
    geo: CacheGeometry,
    host: PinnedBuffer,
    exact: DeviceBuffer,
    table: DeviceBuffer,
    status: DeviceBuffer,
}

impl FarSequence {
    fn new(
        device: &Device,
        kernels: &AttentionKernels,
        stream: &Stream,
        geo: CacheGeometry,
    ) -> Self {
        let mut rng = Rng(5);
        let exact_bytes = geo.exact_entry_bytes() * u64::from(TILES);
        let halves: Vec<u8> =
            (0..exact_bytes / 2).flat_map(|_| f16_bits(rng.normal()).to_le_bytes()).collect();
        let exact = upload(device, &halves);
        let host =
            PinnedBuffer::new(device, (geo.converted_entry_bytes() * u64::from(TILES)) as usize)
                .unwrap();
        let table: Vec<u32> = (0..TILES).map(|t| t | CONVERTED | FAR_ENTRY).collect();
        let sequence = Self {
            geo,
            host,
            exact,
            table: upload(device, &u32_bytes(&table)),
            status: upload(device, &[0u8; 16]),
        };
        sequence.convert(kernels, stream, 0..TILES, DevicePtr::NULL);
        sequence
    }

    fn far_pool(&self) -> DevicePtr {
        DevicePtr::NULL.offset(self.host.as_ptr() as u64)
    }

    /// Converts the exact tiles `tiles` into their far slots, forgetting through `far_map`.
    fn convert(
        &self,
        kernels: &AttentionKernels,
        stream: &Stream,
        tiles: Range<u32>,
        far_map: DevicePtr,
    ) {
        let jobs: Vec<u32> = tiles.clone().flat_map(|t| [t, t | FAR_ENTRY]).collect();
        let jobs = upload(kernels.device(), &u32_bytes(&jobs));
        // SAFETY: the exact pool holds every tile and the far pool every slot.
        unsafe {
            kernels
                .convert(
                    stream,
                    &self.geo,
                    jobs.ptr(),
                    tiles.len() as u32,
                    self.exact.ptr(),
                    DevicePtr::NULL,
                    self.far_pool(),
                    far_map,
                    self.status.ptr(),
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
    }

    /// Writes cell `pos` anew through the append (formats without a tile mean).
    fn append(&self, kernels: &AttentionKernels, stream: &Stream, pos: u32, far_map: DevicePtr) {
        let mut rng = Rng(u64::from(pos) + 11);
        let n = (self.geo.kv_heads * D) as usize;
        let k: Vec<f32> = (0..n).map(|_| 4.0 * rng.normal()).collect();
        let v: Vec<f32> = (0..n).map(|_| 4.0 * rng.normal()).collect();
        let device = kernels.device();
        let rows = upload(
            device,
            &AttnRow::to_bytes(&[AttnRow { table: 0, pos, slot_base: 0, n_slots: 0 }]),
        );
        let (k, v) = (upload(device, &f32_bytes(&k)), upload(device, &f32_bytes(&v)));
        // SAFETY: the row's entry is a far slot of the pool.
        unsafe {
            kernels
                .append(
                    stream,
                    &self.geo,
                    rows.ptr(),
                    1,
                    k.ptr(),
                    v.ptr(),
                    self.table.ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    self.far_pool(),
                    far_map,
                    self.status.ptr(),
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
    }
}

/// The copies of one layer, in buffers of their own.
struct Copies {
    map: DeviceBuffer,
    state: DeviceBuffer,
    _blocks: DeviceBuffer,
    totals: PinnedBuffer,
    far: FarBlocks,
}

impl Copies {
    fn new(device: &Device, geo: &CacheGeometry, slots: u32) -> Self {
        let map = DeviceBuffer::new(device, FarBlocks::map_bytes(TILES)).unwrap();
        let state = DeviceBuffer::new(device, FarBlocks::state_bytes(slots)).unwrap();
        let blocks =
            DeviceBuffer::new(device, FarBlocks::block_bytes(geo) * u64::from(slots)).unwrap();
        let (totals, at) = PinnedBuffer::mapped(device, FarCounters::TOTALS_BYTES).unwrap();
        let far = FarBlocks {
            map: map.ptr(),
            state: state.ptr(),
            blocks: blocks.ptr(),
            far_slots: TILES,
            slots,
            totals: at,
        };
        Self { map, state, _blocks: blocks, totals, far }
    }

    /// The counters in the state, which the host's mirror must have too once the stream is idle.
    fn counters(&self) -> FarCounters {
        let counters = FarCounters::from_bytes(&download(&self.state, FarCounters::BYTES));
        let words: Vec<u64> =
            self.totals.as_chunks::<8>().0.iter().map(|w| u64::from_le_bytes(*w)).collect();
        assert_eq!(FarCounters::from_totals(words.try_into().unwrap()), counters, "the mirror");
        counters
    }

    fn map(&self) -> Vec<i32> {
        download(&self.map, (FarBlocks::map_bytes(TILES)) as usize)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }
}

/// A row's picks: `blocks` blocks of 4 cells at random below `pos`, and the tail.
fn picks(pos: u32, blocks: usize, rng: &mut Rng) -> Vec<Range<u32>> {
    let n = (pos + 1) / 4;
    let mut chosen = BTreeSet::new();
    while chosen.len() < blocks.min(n as usize) {
        chosen.insert((rng.next() % u64::from(n)) as u32);
    }
    let mut ranges: Vec<Range<u32>> = Vec::new();
    for b in chosen {
        match ranges.last_mut() {
            Some(r) if r.end == 4 * b => r.end += 4,
            _ => ranges.push(4 * b..4 * b + 4),
        }
    }
    if 4 * n <= pos {
        ranges.push(4 * n..pos + 1);
    }
    ranges
}

/// A row's picks of an indexer that scores single cells: `cells` cells at random up to `pos`, some
/// of them neighbours, and each block of 4 with one to four of them.
fn single_picks(pos: u32, cells: usize, rng: &mut Rng) -> Vec<Range<u32>> {
    let mut chosen = BTreeSet::new();
    while chosen.len() < cells {
        let cell = (rng.next() % u64::from(pos + 1)) as u32;
        chosen.insert(cell);
        // Now and then another cell of its block, beside it or apart from it.
        if rng.next().is_multiple_of(3) {
            chosen.insert(cell ^ (1 + (rng.next() % 3) as u32));
        }
    }
    let mut ranges: Vec<Range<u32>> = Vec::new();
    for c in chosen {
        match ranges.last_mut() {
            Some(r) if r.end == c => r.end += 1,
            _ => ranges.push(c..c + 1),
        }
    }
    ranges
}

/// A step of `rows` rows at the sequence's last cell, each with picks of its own, as the plan
/// and as the select kernel's lists; or of rows that read every cell they see ([`Step::dense`]).
struct Step {
    plan: ares_cuda::PlanBuffers,
    state_bytes: u64,
    /// The lists and their counts; none for dense rows.
    lists: Option<(DeviceBuffer, DeviceBuffer)>,
    cap: u32,
    /// Rows without lists read the newest `window` cells they see, or all with 0.
    window: u32,
    rows: u32,
    q: DeviceBuffer,
    blocks: Vec<BTreeSet<u32>>,
}

impl Step {
    fn new(
        kernels: &AttentionKernels,
        geo: &CacheGeometry,
        rows: u32,
        per_row: usize,
        seed: u64,
    ) -> Self {
        let mut rng = Rng(seed);
        let all = (0..rows).map(|_| picks(TILES * TILE - 1, per_row, &mut rng)).collect();
        Self::of(kernels, geo, all, rng)
    }

    /// A step of a row for each of `all`, the cells it reads.
    fn of(
        kernels: &AttentionKernels,
        geo: &CacheGeometry,
        all: Vec<Vec<Range<u32>>>,
        mut rng: Rng,
    ) -> Self {
        let device = kernels.device();
        let (pos, rows) = (TILES * TILE - 1, all.len() as u32);
        let entries: Vec<u32> = (0..TILES).map(|t| t | CONVERTED | FAR_ENTRY).collect();
        // The device's plan: on the Turing paths the shapes hold fewer vectors.
        let mut planner = Planner::new(*geo, kernels.plan_config(), rows);
        let cap = all.iter().map(Vec::len).max().unwrap() as u32;
        let (mut lists, mut counts) = (Vec::new(), Vec::new());
        for (row, ranges) in all.iter().enumerate() {
            planner.sparse(0, &entries, row as u32, pos, ranges);
            let mut before = 0;
            let mut triples = vec![0u32; 3 * cap as usize];
            for (i, r) in ranges.iter().enumerate() {
                triples[3 * i..3 * i + 3].copy_from_slice(&[r.start, r.end, before]);
                before += r.end - r.start;
            }
            lists.extend(triples);
            counts.extend([ranges.len() as u32, before, 0, 0]);
        }
        let plan = planner.finish();
        let q_len = (rows * geo.kv_heads * geo.q_per_kv * D) as usize;
        let q: Vec<f32> = (0..q_len).map(|_| rng.normal()).collect();
        let blocks = all
            .iter()
            .map(|ranges| ranges.iter().flat_map(|r| r.start / 4..r.end.div_ceil(4)).collect())
            .collect();
        Self {
            state_bytes: plan.state_bytes(geo),
            plan: plan.upload(device).unwrap(),
            lists: Some((upload(device, &u32_bytes(&lists)), upload(device, &u32_bytes(&counts)))),
            cap,
            window: 0,
            rows,
            q: upload(device, &f32_bytes(&q)),
            blocks,
        }
    }

    /// `rows` consecutive rows of the sequence that end at cell `last` and read every cell they
    /// see: a dense plan, which has no lists.
    fn dense(
        kernels: &AttentionKernels,
        geo: &CacheGeometry,
        rows: u32,
        last: u32,
        seed: u64,
    ) -> Self {
        let device = kernels.device();
        let mut rng = Rng(seed);
        let entries: Vec<u32> = (0..TILES).map(|t| t | CONVERTED | FAR_ENTRY).collect();
        let mut planner = Planner::new(*geo, kernels.plan_config(), rows);
        let pos0 = last + 1 - rows;
        planner.dense(0, &entries, 0, rows, pos0);
        let plan = planner.finish();
        let q_len = (rows * geo.kv_heads * geo.q_per_kv * D) as usize;
        let q: Vec<f32> = (0..q_len).map(|_| rng.normal()).collect();
        let blocks = (pos0..=last).map(|pos| (0..(pos + 4) / 4).collect()).collect();
        Self {
            state_bytes: plan.state_bytes(geo),
            plan: plan.upload(device).unwrap(),
            lists: None,
            cap: 0,
            window: 0,
            rows,
            q: upload(device, &f32_bytes(&q)),
            blocks,
        }
    }

    /// One row at cell `pos` of the sequence that reads its newest `window` cells, as the
    /// links of an MTP block over a window do (#327): a range of the planner's, and no lists.
    fn window(
        kernels: &AttentionKernels,
        geo: &CacheGeometry,
        pos: u32,
        window: u32,
        seed: u64,
    ) -> Self {
        let device = kernels.device();
        let mut rng = Rng(seed);
        let entries: Vec<u32> = (0..TILES).map(|t| t | CONVERTED | FAR_ENTRY).collect();
        let mut planner = Planner::new(*geo, kernels.plan_config(), 1);
        let first = (pos + 1).saturating_sub(window);
        planner.sparse(0, &entries, 0, pos, std::slice::from_ref(&(first..pos + 1)));
        let plan = planner.finish();
        let q_len = (geo.kv_heads * geo.q_per_kv * D) as usize;
        let q: Vec<f32> = (0..q_len).map(|_| rng.normal()).collect();
        Self {
            state_bytes: plan.state_bytes(geo),
            plan: plan.upload(device).unwrap(),
            lists: None,
            cap: 0,
            window,
            rows: 1,
            q: upload(device, &f32_bytes(&q)),
            blocks: vec![(first / 4..=pos / 4).collect()],
        }
    }

    fn lookups(&self) -> u64 {
        self.blocks.iter().map(|b| b.len() as u64).sum()
    }

    /// The lookups of blocks `map` names and of those it does not.
    fn split(&self, map: &[i32]) -> (u64, u64) {
        let named = self.blocks.iter().flatten().filter(|b| map[**b as usize] >= 0).count() as u64;
        (named, self.lookups() - named)
    }

    fn distinct(&self) -> u64 {
        self.blocks.iter().flatten().collect::<BTreeSet<_>>().len() as u64
    }

    /// The attention's output bits, reading the far pool in place or through `copies` (after a
    /// resolve of this step).
    fn attend(
        &self,
        kernels: &AttentionKernels,
        stream: &Stream,
        seq: &FarSequence,
        copies: Option<&Copies>,
    ) -> Vec<u8> {
        let device = kernels.device();
        let geo = &seq.geo;
        let out_len = u64::from(self.rows * geo.kv_heads * geo.q_per_kv * D) * 4;
        let out = DeviceBuffer::new(device, out_len).unwrap();
        let scratch = DeviceBuffer::new(device, self.state_bytes.max(16)).unwrap();
        // SAFETY: the plan, the lists and the tables name the sequence's cells.
        unsafe {
            if let Some(c) = copies {
                kernels
                    .far_resolve(
                        stream,
                        geo,
                        &c.far,
                        seq.far_pool(),
                        (self.plan.rows(), self.rows),
                        self.lists.as_ref().map_or((DevicePtr::NULL, DevicePtr::NULL, 0), |l| {
                            (l.0.ptr(), l.1.ptr(), self.cap)
                        }),
                        self.window,
                        seq.table.ptr(),
                    )
                    .unwrap();
            }
            let buffers = AttendBuffers {
                tables: seq.table.ptr(),
                exact_pool: DevicePtr::NULL,
                converted_pool: DevicePtr::NULL,
                far_pool: seq.far_pool(),
                far_in_host: true,
                far_map: copies.map_or(DevicePtr::NULL, |c| c.far.map),
                far_blocks: copies.map_or(DevicePtr::NULL, |c| c.far.blocks),
                q: self.q.ptr(),
                gate: None,
                out: out.ptr(),
                scratch: scratch.ptr(),
            };
            kernels.attend(stream, geo, &self.plan, &buffers, 1.0 / (D as f32).sqrt()).unwrap();
        }
        stream.synchronize().unwrap();
        download(&out, out_len as usize)
    }

    /// Seconds the attention takes that reads the far pool in place, the fastest of some launches.
    fn seconds_in_place(
        &self,
        kernels: &AttentionKernels,
        stream: &Stream,
        seq: &FarSequence,
    ) -> f64 {
        let (device, geo) = (kernels.device(), &seq.geo);
        let out_len = u64::from(self.rows * geo.kv_heads * geo.q_per_kv * D) * 4;
        let out = DeviceBuffer::new(device, out_len).unwrap();
        let scratch = DeviceBuffer::new(device, self.state_bytes.max(16)).unwrap();
        let buffers = AttendBuffers {
            tables: seq.table.ptr(),
            exact_pool: DevicePtr::NULL,
            converted_pool: DevicePtr::NULL,
            far_pool: seq.far_pool(),
            far_in_host: true,
            far_map: DevicePtr::NULL,
            far_blocks: DevicePtr::NULL,
            q: self.q.ptr(),
            gate: None,
            out: out.ptr(),
            scratch: scratch.ptr(),
        };
        fastest(device, stream, || {
            // SAFETY: the plan and the tables name the sequence's cells, and the buffers live
            // until `fastest` has waited for the stream.
            unsafe {
                kernels.attend(stream, geo, &self.plan, &buffers, 1.0 / (D as f32).sqrt()).unwrap()
            }
        })
    }
}

/// Seconds the device takes for what `work` puts on `stream`, the fastest of 12 times.
fn fastest(device: &Device, stream: &Stream, mut work: impl FnMut()) -> f64 {
    let mut best = f32::MAX;
    for _ in 0..12 {
        let (start, stop) = (Event::timed(device).unwrap(), Event::timed(device).unwrap());
        start.record(stream).unwrap();
        work();
        stop.record(stream).unwrap();
        stop.synchronize().unwrap();
        best = best.min(stop.elapsed_ms_since(&start).unwrap());
    }
    f64::from(best) / 1e3
}

fn geometries() -> Vec<CacheGeometry> {
    let geo = |format, q_per_kv| CacheGeometry {
        k: format,
        v: format,
        head_dim: D,
        kv_heads: 2,
        kv_total: 2,
        first_kv_head: 0,
        q_per_kv,
    };
    // 8 vectors a row: the direct kernel; 12: the tensor cores.
    vec![
        geo(CacheFormat::Q8, 8),
        geo(CacheFormat::Q8, 12),
        geo(CacheFormat::Q4, 8),
        geo(CacheFormat::Q5, 12),
    ]
}

#[test]
fn reading_the_copies_gives_the_bits_of_reading_the_far_pool() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = AttentionKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        for geo in geometries() {
            let what = format!("{} {:?} x {}", device.info().name, geo.k, geo.q_per_kv);
            let seq = FarSequence::new(device, &kernels, &stream, geo);
            let copies = Copies::new(device, &geo, 4096);
            // SAFETY: the copies' buffers have their sizes.
            unsafe { kernels.far_reset(&stream, &copies.far).unwrap() };
            let step = Step::new(&kernels, &geo, 2, 300, 7);
            let in_place = step.attend(&kernels, &stream, &seq, None);
            // Every block a miss, then every block a hit.
            assert_eq!(
                step.attend(&kernels, &stream, &seq, Some(&copies)),
                in_place,
                "{what}: misses"
            );
            let first = copies.counters();
            assert_eq!(
                first,
                FarCounters {
                    lookups: step.lookups(),
                    copied: step.distinct(),
                    calls: 1,
                    short: 0,
                    in_place: 0
                },
                "{what}"
            );
            assert_eq!(first.hits(), step.lookups() - step.distinct(), "{what}: the other rows'");
            assert_eq!(
                step.attend(&kernels, &stream, &seq, Some(&copies)),
                in_place,
                "{what}: hits"
            );
            let second = copies.counters();
            assert_eq!(second.copied, first.copied, "{what}: the second resolve copies nothing");
            assert_eq!(second.lookups, 2 * first.lookups, "{what}");
            // Another step: some blocks there, the others taken in.
            let other = Step::new(&kernels, &geo, 1, 300, 8);
            let other_place = other.attend(&kernels, &stream, &seq, None);
            assert_eq!(
                other.attend(&kernels, &stream, &seq, Some(&copies)),
                other_place,
                "{what}: mixed"
            );
            assert!(
                copies.counters().copied < second.copied + other.distinct(),
                "{what}: some hits"
            );
            // Rows within the dense limit, which have no lists: every block they see. Three
            // rows of a window and a row alone, near the sequence's start (the tensor cores
            // take the window where its vectors are many).
            for (rows, last) in [(3, 1500), (1, 2000)] {
                let dense = Step::dense(&kernels, &geo, rows, last, 11);
                let in_place = dense.attend(&kernels, &stream, &seq, None);
                let before = copies.counters();
                assert_eq!(
                    dense.attend(&kernels, &stream, &seq, Some(&copies)),
                    in_place,
                    "{what}: {rows} dense rows"
                );
                let after = copies.counters();
                assert_eq!(after.lookups - before.lookups, dense.lookups(), "{what}: dense");
                assert_eq!(
                    dense.attend(&kernels, &stream, &seq, Some(&copies)),
                    in_place,
                    "{what}: {rows} dense rows, hits"
                );
                assert_eq!(copies.counters().copied, after.copied, "{what}: dense hits");
            }
        }
    }
}

/// An indexer that picks single cells reads the copies too, whose blocks have four: the bits of
/// reading the far pool where every block misses and where every block hits, each block copied
/// once however many of its cells are read.
#[test]
fn picks_of_single_cells_read_the_copies_of_their_blocks() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = AttentionKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        for geo in geometries() {
            let what = format!("{} {:?} x {}", device.info().name, geo.k, geo.q_per_kv);
            let seq = FarSequence::new(device, &kernels, &stream, geo);
            let copies = Copies::new(device, &geo, 4096);
            // SAFETY: the copies' buffers have their sizes.
            unsafe { kernels.far_reset(&stream, &copies.far).unwrap() };
            let mut rng = Rng(17);
            let pos = TILES * TILE - 1;
            let all = (0..2).map(|_| single_picks(pos, 700, &mut rng)).collect();
            let step = Step::of(&kernels, &geo, all, rng);
            let in_place = step.attend(&kernels, &stream, &seq, None);
            for round in ["misses", "hits"] {
                let read = step.attend(&kernels, &stream, &seq, Some(&copies));
                assert_eq!(read, in_place, "{what}: {round}");
                assert_eq!(copies.counters().copied, step.distinct(), "{what}: {round}");
            }
        }
    }
}

/// Cells read in place cost about what their bytes take over the link, on the direct kernel and on
/// the tensor-core kernel. With `cp.async.cg` the latter asked the link for 16 bytes at a time on
/// the RTX 5060 Ti: 16 times the link's time for single cells, where 1.3 to 1.8 are measured now.
#[test]
fn cells_in_host_memory_cost_about_their_bytes_over_the_link() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = AttentionKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        for q_per_kv in [8, 16] {
            let geo = CacheGeometry {
                k: CacheFormat::Q8,
                v: CacheFormat::Q8,
                head_dim: D,
                kv_heads: 1,
                kv_total: 1,
                first_kv_head: 0,
                q_per_kv,
            };
            let seq = FarSequence::new(device, &kernels, &stream, geo);
            // Every fourth cell: 2048 of them, none beside another.
            let every: Vec<Range<u32>> = (0..TILES * TILE / 4).map(|i| 4 * i..4 * i + 1).collect();
            let bytes = every.len() as u64 * geo.converted_entry_bytes() / u64::from(TILE);
            let step = Step::of(&kernels, &geo, vec![every], Rng(23));
            let target = DeviceBuffer::new(device, bytes).unwrap();
            let link = fastest(device, &stream, || {
                // SAFETY: the pool and the target hold `bytes`, and both outlive the copy.
                unsafe {
                    stream.copy_from_host(target.ptr(), seq.host.as_ptr(), bytes as usize).unwrap()
                }
            });
            let read = step.seconds_in_place(&kernels, &stream, &seq);
            let what = format!("{}, {q_per_kv} query heads", device.info().name);
            eprintln!(
                "{what}: 2048 far cells read in {:.0} us, their bytes copied in {:.0} us",
                read * 1e6,
                link * 1e6
            );
            assert!(read < 6.0 * link, "{what}: {read} s against {link} s over the link");
        }
    }
}

#[test]
fn a_window_of_the_newest_cells_takes_only_its_blocks() {
    // The links of an MTP block over a window (#327): a row reads the newest cells through a
    // range of the plan and the resolve brings only the window's blocks into the copies, from
    // a first cell inside a block or at its start.
    let Some(devices) = gpus() else { return };
    let device = &devices[0];
    let kernels = AttentionKernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    for geo in geometries() {
        let what = format!("{:?} x {}", geo.k, geo.q_per_kv);
        let seq = FarSequence::new(device, &kernels, &stream, geo);
        let copies = Copies::new(device, &geo, 4096);
        // SAFETY: the copies' buffers have their sizes.
        unsafe { kernels.far_reset(&stream, &copies.far).unwrap() };
        for (pos, window) in [(TILES * TILE - 1, 1000), (TILES * TILE - 2, 1024), (900, 4096)] {
            let step = Step::window(&kernels, &geo, pos, window, 13);
            let in_place = step.attend(&kernels, &stream, &seq, None);
            let before = copies.counters();
            assert_eq!(
                step.attend(&kernels, &stream, &seq, Some(&copies)),
                in_place,
                "{what}: a window of {window} at {pos}"
            );
            let after = copies.counters();
            assert_eq!(after.lookups - before.lookups, step.lookups(), "{what}: {window}");
            assert_eq!(after.in_place, before.in_place, "{what}: every block got a slot");
            let map = copies.map();
            assert_eq!(step.split(&map), (step.lookups(), 0), "{what}: the window is held");
            assert_eq!(
                step.attend(&kernels, &stream, &seq, Some(&copies)),
                in_place,
                "{what}: a window of {window} at {pos}, hits"
            );
            assert_eq!(copies.counters().copied, after.copied, "{what}: hits copy nothing");
        }
    }
}

#[test]
fn a_block_written_after_its_copy_is_read_anew() {
    let Some(devices) = gpus() else { return };
    let device = &devices[0];
    let kernels = AttentionKernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    for geo in geometries() {
        let what = format!("{:?} x {}", geo.k, geo.q_per_kv);
        let seq = FarSequence::new(device, &kernels, &stream, geo);
        let copies = Copies::new(device, &geo, 4096);
        // SAFETY: the copies' buffers have their sizes.
        unsafe { kernels.far_reset(&stream, &copies.far).unwrap() };
        let step = Step::new(&kernels, &geo, 1, 400, 9);
        let before = step.attend(&kernels, &stream, &seq, Some(&copies));
        let block = *step.blocks[0].iter().next().unwrap();
        let (tile, cell) = (4 * block / TILE, 4 * block);
        let map = copies.map();
        assert!(map[block as usize] >= 0, "{what}: block {block} has a copy");
        if geo.k.has_mean() {
            // A tile converted again: all its blocks forgotten.
            seq.convert(&kernels, &stream, tile..tile + 1, copies.far.map);
            let map = copies.map();
            assert!(
                map[(32 * tile) as usize..(32 * tile + 32) as usize].iter().all(|m| *m == -1),
                "{what}"
            );
        } else {
            seq.append(&kernels, &stream, cell, copies.far.map);
            assert_eq!(copies.map()[block as usize], -1, "{what}: the append forgets the block");
        }
        let in_place = step.attend(&kernels, &stream, &seq, None);
        if !geo.k.has_mean() {
            assert_ne!(in_place, before, "{what}: the written cell is read");
        }
        let copied = copies.counters().copied;
        assert_eq!(step.attend(&kernels, &stream, &seq, Some(&copies)), in_place, "{what}");
        assert!(copies.counters().copied > copied, "{what}: the block is copied again");
        // The host's own copy into a far slot: forgotten by a range of slots.
        // SAFETY: as above.
        unsafe { kernels.far_forget(&stream, &copies.far, tile..tile + 1).unwrap() };
        stream.synchronize().unwrap();
        let map = copies.map();
        assert!(
            map[(32 * tile) as usize..(32 * tile + 32) as usize].iter().all(|m| *m == -1),
            "{what}"
        );
    }
}

#[test]
fn a_step_with_more_misses_than_slots_reads_the_rest_in_place() {
    let Some(devices) = gpus() else { return };
    let device = &devices[0];
    let kernels = AttentionKernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    for geo in geometries() {
        let what = format!("{:?} x {}", geo.k, geo.q_per_kv);
        let seq = FarSequence::new(device, &kernels, &stream, geo);
        let copies = Copies::new(device, &geo, FAR_MIN_SLOTS);
        // SAFETY: the copies' buffers have their sizes.
        unsafe { kernels.far_reset(&stream, &copies.far).unwrap() };
        let step = Step::new(&kernels, &geo, 4, 500, 10);
        assert!(step.distinct() > u64::from(FAR_MIN_SLOTS), "{what}: {}", step.distinct());
        let in_place = step.attend(&kernels, &stream, &seq, None);
        assert_eq!(step.attend(&kernels, &stream, &seq, Some(&copies)), in_place, "{what}");
        let counters = copies.counters();
        assert_eq!((counters.copied, counters.short), (u64::from(FAR_MIN_SLOTS), 1), "{what}");
        let map = copies.map();
        let named = map.iter().filter(|m| **m >= 0).count();
        assert_eq!(named, FAR_MIN_SLOTS as usize, "{what}: the map names the slots it filled");
        // Every lookup of a block the map names now read a copy, every other one in place
        // (the claim's and those of the rows that followed it).
        let (read, unread) = step.split(&map);
        assert_eq!(counters.in_place, unread, "{what}: read in place");
        assert_eq!(counters.hits(), read - counters.copied, "{what}: hits");
        // Again: the slots this call uses are not taken by its own misses, so every block the
        // map names is a hit and the others are read in place again.
        assert_eq!(step.attend(&kernels, &stream, &seq, Some(&copies)), in_place, "{what}: again");
        let again = copies.counters();
        assert_eq!(copies.map(), map, "{what}: nothing taken");
        assert_eq!(
            (again.copied, again.in_place - counters.in_place, again.hits() - counters.hits()),
            (counters.copied, unread, read),
            "{what}: again"
        );
    }
}
