//! The rows of a prompt past the indexer's dense limit, read together: a tile of rows walks the
//! union of the cells they picked once (`kernels/attn_union.cuh` says why and how).

use std::ops::Range;

use ares_core::attention::{
    AttnItem, AttnRow, CacheFormat, CacheGeometry, ENTRY_CELLS, ITEM_CONVERTED, ITEM_FINAL,
};

use super::{AttendBuffers, AttentionKernels, AttnShape, Plan, PlanBuffers};
use crate::device::Device;
use crate::error::Result;
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Module};
use crate::stream::{Event, Stream};

/// The most vectors of a tile: what the prompt kernel holds.
const TILE_VECS: u32 = 128;
/// The most rows of a tile (`UNION_ROWS`).
const TILE_ROWS: u32 = 16;
/// The fewest rows that are worth a tile.
const TILE_MIN_ROWS: u32 = 2;
/// Words of a chunk's record (`UNION_RECORD`), and its cells.
const RECORD_WORDS: u64 = 24;
const CHUNK_CELLS: u32 = 32;
/// The most cells of a sequence whose rows are read together: two bits a block of 4 cells lie in
/// the 64 KiB of shared memory of the kernel that makes the records.
const MAX_CELLS: u32 = 1 << 20;
/// What an item costs beside its cells (its queries prepared, its result written and merged), as a
/// part of a tile in one piece: some 6 % of one of 16 rows on an RTX 4070
/// (docs/dev/experiments/prompt-attention.md). It only weighs cuts against each other.
const ITEM_COST: f32 = 0.06;
/// The most pieces of a tile.
const MAX_PIECES: u32 = 8;

/// [`UnionKernels::most`].
const MOST: u32 = 128;

/// The most rows of a tile whose rows have `geo`'s query heads.
fn rows_of_tile(geo: &CacheGeometry) -> u32 {
    (TILE_VECS / geo.q_per_kv.max(1)).min(TILE_ROWS)
}

/// The tiles of a plan ([`Plan::read_together`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnionTiles {
    /// Their items in [`Plan::items`], `[tile][piece][KV head]`.
    pub items: Range<usize>,
    pub pieces: u32,
    /// The pieces each of the tiles' rows has on its own.
    own_pieces: u32,
}

/// The tiles on the device.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnionBuffers {
    first: u64,
    tiles: u32,
    pieces: u32,
    own_pieces: u32,
    /// Cells of the longest row.
    cells: u32,
}

impl UnionBuffers {
    pub(super) fn of(plan: &Plan) -> Option<Self> {
        let union = plan.union.as_ref()?;
        let heads = plan.items[union.items.clone()].iter().map(|i| i.kv_head + 1).max()?;
        Some(Self {
            first: union.items.start as u64,
            tiles: union.items.len() as u32 / (union.pieces * heads),
            pieces: union.pieces,
            own_pieces: union.own_pieces,
            cells: plan.rows.iter().map(|r| r.pos + 1).max().unwrap_or(0),
        })
    }
}

impl Plan {
    /// Lets neighbouring rows of `prompts` (ranges of the step's rows that no reply waits on, each
    /// of one sequence) read the cells they picked together: for a plan of device-made lists whose
    /// rows read converted entries alone, in formats without a mean. The rows keep their own items,
    /// and the device decides for each tile which of the two run. `blocks` is how many blocks of
    /// the prompt kernel run at once ([`PlanConfig::prompt_blocks`](super::PlanConfig)) and
    /// `most_slots` the partial states reserved.
    pub fn read_together(
        &mut self,
        geo: &CacheGeometry,
        prompts: &[Range<u32>],
        blocks: u32,
        most_slots: u64,
    ) {
        let h = geo.kv_heads.max(1);
        let per = rows_of_tile(geo);
        let mean = geo.k.has_mean() || geo.v.has_mean();
        if mean || per < TILE_MIN_ROWS || (geo.k == CacheFormat::F16) != (geo.v == CacheFormat::F16)
        {
            return;
        }
        // Each row's first item, where all its pieces are of converted entries.
        let mut first = vec![None; self.rows.len()];
        let mut exact = vec![false; self.rows.len()];
        for (at, item) in self.items.iter().enumerate() {
            let row = self.row_ids[item.row0 as usize] as usize;
            if item.flags & ITEM_CONVERTED == 0 {
                exact[row] = true;
            } else if first[row].is_none() {
                first[row] = Some(at as u32);
            }
        }
        // Tiles of neighbouring rows of one sequence that are cut alike.
        let mut tiles: Vec<Range<u32>> = Vec::new();
        let mut own_pieces = None;
        for rows in prompts {
            let alike = rows.clone().all(|r| {
                let (row, r) = (&self.rows[r as usize], r as usize);
                let pieces = *own_pieces.get_or_insert(row.n_slots);
                first[r].is_some()
                    && !exact[r]
                    && row.n_slots == pieces
                    && row.table == self.rows[rows.start as usize].table
            });
            let n = rows.end - rows.start;
            if !alike || n < TILE_MIN_ROWS {
                continue;
            }
            // As equal as they can be.
            let count = n.div_ceil(per);
            tiles.extend(
                (0..count).map(|t| rows.start + n * t / count..rows.start + n * (t + 1) / count),
            );
        }
        let (Some(own_pieces), false) = (own_pieces, tiles.is_empty()) else { return };
        let in_tiles: u64 = tiles.iter().map(|t| u64::from(t.end - t.start)).sum();
        let others = u64::from(self.state_slots) - in_tiles * u64::from(own_pieces);
        let room = (most_slots.saturating_sub(others) / in_tiles).min(u64::from(MAX_PIECES)) as u32;
        let pieces = cut(tiles.len() as u32 * h, blocks, room.max(1));
        // The partial states: a row of a tile has room for the more of the two cuts, and none
        // where both are one piece.
        let slots = pieces.max(own_pieces);
        let alone = slots == 1;
        let mut tiled = vec![false; self.rows.len()];
        tiles.iter().flat_map(Clone::clone).for_each(|r| tiled[r as usize] = true);
        let mut next = 0;
        for (row, tiled) in self.rows.iter_mut().zip(&tiled) {
            row.slot_base = next;
            if *tiled {
                row.n_slots = if alone { 0 } else { own_pieces };
                next += if alone { 0 } else { slots };
            } else {
                next += row.n_slots;
            }
        }
        self.state_slots = next;
        self.needs_merge = self.rows.iter().any(|r| r.n_slots > 0);
        let last = if alone { ITEM_FINAL } else { 0 };
        for item in &mut self.items {
            if tiled[self.row_ids[item.row0 as usize] as usize] {
                item.flags |= last;
            }
        }
        let start = self.items.len();
        for tile in &tiles {
            let own = first[tile.start as usize].expect("a tile's rows have items");
            for slot in 0..pieces {
                for kv_head in 0..h {
                    self.items.push(AttnItem {
                        table: self.rows[tile.start as usize].table,
                        row0: tile.start,
                        n_rows: tile.end - tile.start,
                        kv_head,
                        flags: ITEM_CONVERTED | last,
                        slot,
                        swap_tile: own,
                        ..AttnItem::default()
                    });
                }
            }
        }
        self.union = Some(UnionTiles { items: start..self.items.len(), pieces, own_pieces });
    }
}

/// The pieces, at most `room`, in which `items` tiles of a KV head each run through a device that
/// holds `blocks` of them at once the soonest: the waves they take times what one wave takes.
fn cut(items: u32, blocks: u32, room: u32) -> u32 {
    let time = |pieces: u32| {
        (items * pieces).div_ceil(blocks.max(1)) as f32 * (1.0 / pieces as f32 + ITEM_COST)
    };
    (1..=room).min_by(|a, b| time(*a).total_cmp(&time(*b))).unwrap_or(1)
}

/// The kernels that read rows together.
#[derive(Clone, Debug)]
pub(super) struct UnionKernels {
    records: Function,
    /// By head size: with the scores in integers (K in `q8`), and in f16.
    integer: Vec<(u32, Function)>,
    half: Vec<(u32, Function)>,
    /// The share, in 256ths, that the cells of a tile's union may have of those its rows read on
    /// their own, all added up, for the tile to be taken.
    most: u32,
}

impl UnionKernels {
    pub(super) fn load(module: &Module) -> Result<Self> {
        let records = module.function("ares_attn_union")?;
        records.allow_dynamic_shared(MAX_CELLS / ENTRY_CELLS * 8)?;
        let (mut integer, mut half) = (Vec::new(), Vec::new());
        for d in [256u32, 128] {
            for (int, to) in [(true, &mut integer), (false, &mut half)] {
                let f = module
                    .function(&format!("ares_attn_d{d}_u128{}", if int { "i" } else { "" }))?;
                f.allow_dynamic_shared(AttnShape::prompt_smem_bytes(d, false, int))?;
                to.push((d, f));
            }
        }
        Ok(Self { records, integer, half, most: MOST })
    }
}

impl AttentionKernels {
    /// Whether rows of this geometry can be read together here ([`Plan::read_together`]).
    pub fn reads_together(&self) -> bool {
        self.union.is_some()
    }

    /// Takes every tile whose cells are at most `most` / 256 of its rows' (see `UnionKernels`), for
    /// a bench: 0 takes none.
    pub fn with_union_share(mut self, most: u32) -> Self {
        if let Some(union) = &mut self.union {
            union.most = most;
        }
        self
    }

    /// The attention of the rows of the plan's tiles that gain by it ([`Plan::read_together`]), in
    /// front of [`AttentionKernels::attend`], which computes the others and merges. `room` are
    /// bytes of scratch for the tiles' records; with too few of them, or without tiles, the rows
    /// read alone.
    ///
    /// # Safety
    ///
    /// As [`AttentionKernels::attend`], behind the hand-over of the lists, with the plan's bytes
    /// writable on the device; `room` must be live scratch no launch in flight uses.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend_together(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        plan: &PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
        room: (DevicePtr, u64),
    ) -> Result<()> {
        let (Some(kernels), Some(tiles)) = (&self.union, &plan.union) else { return Ok(()) };
        let d = geo.head_dim;
        let int = geo.k != CacheFormat::F16;
        let functions = if int { &kernels.integer } else { &kernels.half };
        let Some((_, function)) = functions.iter().find(|(dd, _)| *dd == d) else { return Ok(()) };
        let words = tiles.cells.div_ceil(ENTRY_CELLS);
        let records = (room.1 / (4 * RECORD_WORDS * u64::from(tiles.tiles)))
            .min(u64::from(words * (ENTRY_CELLS / CHUNK_CELLS))) as u32;
        if tiles.cells > MAX_CELLS || records == 0 {
            return Ok(());
        }
        let items = plan.items.offset(tiles.first * 48);
        let config = geo.config() | u64::from(buffers.far_in_host) << 52;
        let hq = u64::from(geo.kv_heads * geo.q_per_kv);
        let st_lse = buffers.scratch.offset(super::plan_state_floats(plan, hq, d) * 4);
        let args = Args::new()
            .ptr(plan.items)
            .ptr(items)
            .u32(tiles.pieces)
            .u32(tiles.own_pieces)
            .ptr(plan.rows)
            .ptr(plan.ranges)
            .ptr(buffers.tables)
            .ptr(buffers.far_map)
            .ptr(room.0)
            .u32(records)
            .u32(words)
            .u32(kernels.most)
            .u64(config);
        // SAFETY: the caller's contract; the argument list matches ares_attn_union.
        unsafe {
            kernels.records.launch(stream, [tiles.tiles, 1, 1], [256, 1, 1], words * 8, args)?
        };
        let args = Args::new()
            .ptr(items)
            .ptr(room.0)
            .ptr(plan.rows)
            .ptr(plan.row_ids)
            .ptr(buffers.tables)
            .ptr(buffers.converted_pool)
            .ptr(buffers.far_pool)
            .ptr(buffers.far_blocks)
            .ptr(buffers.q)
            .ptr(buffers.gate.unwrap_or(DevicePtr::NULL))
            .ptr(buffers.out)
            .ptr(buffers.scratch)
            .ptr(st_lse)
            .u64(config)
            .f32(scale * std::f32::consts::LOG2_E);
        // SAFETY: the caller's contract; the argument list matches the kernel's.
        unsafe {
            function.launch(
                stream,
                [tiles.tiles * tiles.pieces * geo.kv_heads, 1, 1],
                [256, 1, 1],
                AttnShape::prompt_smem_bytes(d, false, int),
                args,
            )
        }
    }
}

/// The steps the two ways are timed on: some rows, a whole number of tiles, that pick
/// `MEASURED_BLOCKS` blocks of 4 cells each, every other one; how often they run.
const MEASURED_ROWS: u32 = 256;
const MEASURED_BLOCKS: u32 = 512;
const MEASURED_ROUNDS: usize = 3;
/// How many of its blocks a row leaves for new ones behind the row before it, in the two
/// unions timed: none, and so that 16 rows have the cells of 2.9 in their union, as a text of some
/// 10K tokens has.
const MEASURED_STEPS: [u32; 2] = [0, 64];

/// The blocks of the union of `rows` measured rows.
fn measured_union(rows: u32, step: u32) -> u32 {
    MEASURED_BLOCKS + (rows - 1) * step
}

/// The cells of the sequence they pick from: whole entries.
fn measured_cells() -> u32 {
    (8 * measured_union(TILE_ROWS, MEASURED_STEPS[1])).next_multiple_of(ENTRY_CELLS)
}

/// The share of its rows' cells, in 256ths, at which the union of a tile of `rows` rows takes as
/// long as its rows alone: the time together goes linearly with the cells of the union.
/// `unions` are the two measured, in cells of one row, and `together` their times.
fn break_even(rows: u32, unions: [f32; 2], together: [f32; 2], alone: f32) -> u32 {
    let slope = (together[1] - together[0]) / (unions[1] - unions[0]);
    let even = unions[0] + (alone - together[0]) / slope;
    // Two times the wrong way round say that the cells of the union cost next to nothing.
    let share = if slope > 0.0 { even / rows as f32 } else { 1.0 };
    (256.0 * share).clamp(0.0, 256.0) as u32
}

impl AttentionKernels {
    /// Times both ways to read picked cells on this device for rows of `geo` and keeps how much
    /// of its rows' cells a tile's union may have ([`AttentionKernels::union_share`]): the rows
    /// alone, and together where all pick the same and where each leaves some of the cells of the
    /// one before. Nothing to do without the kernels or for a geometry they do not take; the
    /// rule stays as it is where the device has no room.
    pub fn measure_together(&mut self, geo: &CacheGeometry) -> Result<()> {
        if self.union.is_none() {
            return Ok(());
        }
        let per = rows_of_tile(geo).max(1);
        let rows = MEASURED_ROWS / per * per;
        let config = self.plan_config();
        let own = measured_plan(geo, rows, MEASURED_STEPS[1]);
        let mut plans = vec![own];
        for step in MEASURED_STEPS {
            let mut plan = measured_plan(geo, rows, step);
            let most = u64::from(rows * MAX_PIECES);
            plan.read_together(geo, std::slice::from_ref(&(0..rows)), config.prompt_blocks, most);
            if plan.union.is_none() {
                return Ok(());
            }
            plans.push(plan);
        }
        match self.time_together(geo, rows, &plans) {
            Ok(times) => {
                let unions = MEASURED_STEPS
                    .map(|step| measured_union(per, step) as f32 / MEASURED_BLOCKS as f32);
                let most = break_even(per, unions, [times[1], times[2]], times[0]);
                if let Some(union) = &mut self.union {
                    union.most = most;
                }
                Ok(())
            }
            Err(e) if e.is_out_of_memory() => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// The share, in 256ths, that the cells of a tile's union may have of the cells its rows
    /// read on their own for the tile to be read together; `None` without the kernels.
    pub fn union_share(&self) -> Option<u32> {
        self.union.as_ref().map(|union| union.most)
    }

    /// The milliseconds of each of `plans` of `rows` rows, with and without tiles.
    fn time_together(&self, geo: &CacheGeometry, rows: u32, plans: &[Plan]) -> Result<Vec<f32>> {
        let device = &self.device;
        let stream = Stream::new(device, 0)?;
        let kernels = self.clone().with_union_share(u32::MAX);
        let zeros = |bytes: u64| -> Result<DeviceBuffer> {
            let buffer = DeviceBuffer::new(device, bytes.max(16))?;
            // SAFETY: the whole buffer.
            unsafe { stream.fill(buffer.ptr(), 0, buffer.len() as usize)? };
            Ok(buffer)
        };
        let tiles = measured_cells() / ENTRY_CELLS;
        let table: Vec<u8> = (0..tiles).flat_map(|t| (t | 1 << 31).to_le_bytes()).collect();
        let tables = DeviceBuffer::new(device, table.len() as u64)?;
        tables.write(0, &table)?;
        let pool = zeros(u64::from(tiles) * geo.converted_entry_bytes())?;
        let values = u64::from(rows * geo.kv_total * geo.q_per_kv * geo.head_dim) * 4;
        let (q, out) = (zeros(values)?, zeros(values)?);
        let states = plans.iter().map(|plan| plan.state_bytes(geo)).max();
        let scratch = zeros(states.unwrap_or(0))?;
        let room = zeros(u64::from(measured_cells()) * 256)?;
        let buffers = AttendBuffers {
            tables: tables.ptr(),
            exact_pool: DevicePtr::NULL,
            converted_pool: pool.ptr(),
            far_pool: DevicePtr::NULL,
            far_in_host: false,
            far_map: DevicePtr::NULL,
            far_blocks: DevicePtr::NULL,
            q: q.ptr(),
            gate: None,
            out: out.ptr(),
            scratch: scratch.ptr(),
        };
        let plans = plans.iter().map(|plan| plan.upload(device)).collect::<Result<Vec<_>>>()?;
        let (start, stop) = (Event::timed(device)?, Event::timed(device)?);
        ares_core::timing::fastest(plans.len(), 2, MEASURED_ROUNDS, |way| -> Result<f32> {
            start.record(&stream)?;
            // SAFETY: the plans name the cells of the pool, whose buffers have their sizes.
            unsafe {
                if plans[way].union.is_some() {
                    let room = (room.ptr(), room.len());
                    kernels.attend_together(&stream, geo, &plans[way], &buffers, 1.0, room)?;
                }
                kernels.attend(&stream, geo, &plans[way], &buffers, 1.0)?;
            }
            stop.record(&stream)?;
            stop.synchronize()?;
            stop.elapsed_ms_since(&start)
        })
    }
}

/// The plan of `rows` rows that each read every other one of [`MEASURED_BLOCKS`] blocks of 4 cells,
/// a piece a row, as the selection's hand-over leaves it. A row of a tile begins `step` of them
/// behind the one before.
fn measured_plan(geo: &CacheGeometry, rows: u32, step: u32) -> Plan {
    let blocks = MEASURED_BLOCKS;
    let per = rows_of_tile(geo).max(1);
    let first = |r: u32| 8 * step * r;
    let mut plan = Plan {
        rows: (0..rows)
            .map(|r| AttnRow { table: 0, pos: measured_cells() - 1, slot_base: r, n_slots: 1 })
            .collect(),
        row_ids: (0..rows).collect(),
        ranges: (0..per)
            .flat_map(|r| (0..blocks).map(move |b| (first(r) + 8 * b, 4 * b)))
            .flat_map(|(at, sum)| [at, at + 4, sum])
            .collect(),
        state_slots: rows,
        needs_merge: true,
        ..Plan::default()
    };
    for row0 in 0..rows {
        plan.items.extend((0..geo.kv_heads).map(|kv_head| AttnItem {
            row0,
            n_rows: 1,
            kv_head,
            ranges_off: 3 * blocks * (row0 % per),
            n_ranges: blocks,
            total: 4 * blocks,
            flags: ITEM_CONVERTED,
            ..AttnItem::default()
        }));
    }
    plan.groups.push((AttnShape::for_vecs(geo.q_per_kv), 0..plan.items.len()));
    plan
}

/// Whether this device has the kernels: NVIDIA's from Ampere on.
pub(super) fn has_kernels(device: &Device) -> bool {
    !device.info().turing_paths() && device.info().gfx.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geo(format: CacheFormat, q_per_kv: u32) -> CacheGeometry {
        CacheGeometry {
            k: format,
            v: format,
            head_dim: 256,
            kv_heads: 2,
            kv_total: 2,
            first_kv_head: 0,
            q_per_kv,
        }
    }

    /// A listed plan of rows with `pieces` pieces each, the rows from `exact` on with a piece of
    /// exact entries beside them.
    fn listed(n_rows: u32, pieces: u32, exact: u32) -> Plan {
        let mut plan =
            Plan { row_ids: (0..n_rows).collect(), needs_merge: true, ..Plan::default() };
        for row0 in 0..n_rows {
            let n_slots = pieces + u32::from(row0 >= exact);
            plan.rows.push(AttnRow {
                table: 0,
                pos: 4000 + row0,
                slot_base: plan.state_slots,
                n_slots,
            });
            plan.state_slots += n_slots;
            for slot in 0..n_slots {
                let flags = if slot < pieces { ITEM_CONVERTED } else { 0 };
                plan.items.extend((0..2).map(|kv_head| AttnItem {
                    row0,
                    n_rows: 1,
                    kv_head,
                    flags,
                    slot,
                    ..AttnItem::default()
                }));
            }
        }
        plan
    }

    /// With a fixed part and a part that goes with the cells of the union the share is where the
    /// two ways meet, and all rows go together where the cells cost nothing.
    #[test]
    fn a_tile_may_have_the_cells_at_which_both_ways_take_as_long() {
        assert_eq!(break_even(16, [1.0, 3.0], [500.0, 1000.0], 2250.0), 128);
        assert_eq!(break_even(16, [1.0, 3.0], [500.0, 500.0], 2250.0), 256);
        assert_eq!(break_even(16, [1.0, 3.0], [500.0, 1000.0], 100.0), 0);
        assert!(measured_cells() >= 8 * measured_union(16, 64));
        assert!(measured_cells().is_multiple_of(ENTRY_CELLS));
    }

    /// Every row of the prompts is in one tile, the tiles are near equal and hold no more vectors
    /// than the kernel, and the partial states stay within what is reserved and do not overlap.
    #[test]
    fn the_tiles_hold_every_row_of_the_prompts_within_the_reserved_states() {
        for (g, n, pieces, blocks, slots) in [
            (8, 512, 1, 46, 1024),
            (8, 512, 1, 46, 512),
            (12, 37, 2, 28, 300),
            (16, 9, 3, 46, 4096),
        ] {
            let geo = geo(CacheFormat::Q8, g);
            let mut plan = listed(n + 3, pieces, u32::MAX);
            let prompts = [0..n / 2, n / 2..n];
            plan.read_together(&geo, &prompts, blocks, slots);
            let union = plan.union.clone().expect("tiles");
            assert!(u64::from(plan.state_slots) <= slots.max(u64::from((n + 3) * pieces)));
            let mut seen = vec![0; n as usize + 3];
            for item in &plan.items[union.items.clone()] {
                assert!(item.n_rows * g <= TILE_VECS && item.slot < union.pieces);
                assert!(item.row0 + item.n_rows <= n / 2 || item.row0 >= n / 2, "one sequence");
                let first = &plan.items[item.swap_tile as usize];
                assert_eq!((first.row0, first.kv_head, first.slot), (item.row0, 0, 0));
                if item.slot == 0 && item.kv_head == 0 {
                    (item.row0..item.row0 + item.n_rows).for_each(|r| seen[r as usize] += 1);
                }
            }
            assert!(seen[..n as usize].iter().all(|s| *s == 1) && seen[n as usize..] == [0; 3]);
            let whole = pieces.max(union.pieces) == 1;
            let tiled = if whole { 0 } else { pieces.max(union.pieces) };
            let mut end = 0;
            for (r, row) in plan.rows.iter().enumerate() {
                assert!(row.slot_base >= end, "row {r}");
                end = row.slot_base + if r < n as usize { tiled } else { pieces };
            }
            assert_eq!(plan.items[0].flags & ITEM_FINAL != 0, whole, "a row in one piece is done");
            assert_eq!(plan.rows[0].n_slots, if whole { 0 } else { pieces });
            assert!(plan.needs_merge);
        }
    }

    /// A step's tiles fill the device: few of them in many pieces, and no wave runs half empty
    /// where another cut has none.
    #[test]
    fn tiles_are_cut_to_fill_the_device() {
        assert_eq!(cut(64, 46, 8), 2);
        assert_eq!(cut(64, 46, 1), 1);
        assert_eq!(cut(8, 46, 8), 5);
        assert_eq!(cut(46, 46, 8), 1);
        assert_eq!(cut(64, 28, 2), 2);
    }

    /// Rows that read exact entries too, formats with a mean and single rows stay as they are.
    #[test]
    fn rows_no_tile_can_hold_keep_their_plan() {
        let all = std::slice::from_ref(&(0..32));
        for (format, exact, prompts) in [
            (CacheFormat::Q8, 20, all),
            (CacheFormat::Q6, u32::MAX, all),
            (CacheFormat::Q8, u32::MAX, std::slice::from_ref(&(3..4))),
            (CacheFormat::Q8, u32::MAX, &[]),
        ] {
            let mut plan = listed(32, 1, exact);
            let before = format!("{plan:?}");
            plan.read_together(&geo(format, 8), prompts, 46, 4096);
            assert_eq!(format!("{plan:?}"), before);
        }
    }
}
