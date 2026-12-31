//! The far blocks in VRAM (`kernels/attn_far.cuh`): copies of the blocks of 4 cells of a layer's
//! far slots ([`FAR_ENTRY`](super::FAR_ENTRY)) that the rows of a step read, kept from step to
//! step, so that a block the indexer picks again crosses the link once.
//!
//! After Strata's KV streaming (<https://github.com/Niko1221/Strata>,
//! `engine/src/kernels/cuda/kv_stream.cu` at 117c554a8, MIT; `THIRD-PARTY-NOTICES`): after the
//! selection, one thread block resolves the blocks the rows' lists name (a hit keeps its copy, a
//! miss takes a slot by a clock sweep with a second chance) and a copy kernel brings the misses
//! over the link. Unlike Strata's, the map is a cache and not the page table: what it does not
//! name is read in place from the far pool, so a step with more misses than slots reads the
//! rest where it lies. Writers forget: the append and the conversion clear the map entry of a
//! block they write ([`AttentionKernels::append`], [`AttentionKernels::convert`]), and a far
//! slot the host fills by a copy of its own is forgotten by [`AttentionKernels::far_forget`].

use super::{AttentionKernels, CacheGeometry, ENTRY_CELLS};
use crate::error::{Error, Result};
use crate::memory::DevicePtr;
use crate::module::Args;
use crate::stream::Stream;

/// Cells of a block: what one copy holds of a far slot (all the heads of the pools).
pub const FAR_BLOCK_CELLS: u32 = 4;

/// Blocks of a far slot (an entry of [`ENTRY_CELLS`] cells): the map's ints per far slot.
pub const FAR_BLOCKS_PER_ENTRY: u32 = ENTRY_CELLS / FAR_BLOCK_CELLS;

/// The fewest slots a layer's copies have: the resolve's threads look at as many consecutive
/// slots at once, and with fewer two would see the same slot.
pub const FAR_MIN_SLOTS: u32 = 1024;

/// The ints of the counters at the start of the state ([`FarBlocks::state`]).
const CTL_INTS: u64 = 16;

/// Where one layer's copies of far blocks lie on its device.
#[derive(Clone, Copy, Debug)]
pub struct FarBlocks {
    /// `[far slot][32]` i32: the slot of each block's copy, or -1.
    pub map: DevicePtr,
    /// The counters and the slots' bookkeeping, [`FarBlocks::state_bytes`].
    pub state: DevicePtr,
    /// The copies, [`FarBlocks::block_bytes`] each.
    pub blocks: DevicePtr,
    /// The far slots the map covers.
    pub far_slots: u32,
    /// The copies it holds, at least [`FAR_MIN_SLOTS`].
    pub slots: u32,
    /// Null, or 5 u64 of host memory mapped for the device where every resolve leaves the
    /// counters ([`FarCounters::from_totals`]), for the host to read without waiting for the
    /// device.
    pub totals: DevicePtr,
}

impl FarBlocks {
    /// Bytes of the map of `far_slots` far slots.
    pub const fn map_bytes(far_slots: u32) -> u64 {
        far_slots as u64 * FAR_BLOCKS_PER_ENTRY as u64 * 4
    }

    /// Bytes of the state of `slots` copies.
    pub const fn state_bytes(slots: u32) -> u64 {
        (CTL_INTS + 5 * slots as u64) * 4
    }

    /// Bytes of one copy: K and V rows of [`FAR_BLOCK_CELLS`] cells of every head of the pools.
    pub const fn block_bytes(geo: &CacheGeometry) -> u64 {
        FAR_BLOCK_CELLS as u64
            * (geo.k.row_bytes(geo.head_dim) + geo.v.row_bytes(geo.head_dim)) as u64
            * geo.kv_heads as u64
    }

    /// Bytes of a layer's copies, map and state: what they take in VRAM.
    pub const fn bytes(geo: &CacheGeometry, far_slots: u32, slots: u32) -> u64 {
        Self::map_bytes(far_slots)
            + Self::state_bytes(slots)
            + Self::block_bytes(geo) * slots as u64
    }

    /// Whether copies serve this geometry: the copy kernel moves whole 16-byte words, so the K
    /// and V rows of a block must be whole words (every head size the kernels take).
    pub const fn serves(geo: &CacheGeometry) -> bool {
        let (k, v) = (geo.k.row_bytes(geo.head_dim), geo.v.row_bytes(geo.head_dim));
        (FAR_BLOCK_CELLS * k).is_multiple_of(16) && (FAR_BLOCK_CELLS * v).is_multiple_of(16)
    }
}

/// What a layer's copies did since they were last reset, as the resolve counts it. Every
/// lookup is a hit, a copy or a read in place: `lookups = hits() + copied + in_place`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FarCounters {
    /// Blocks the rows' lists named in far slots, every row counted.
    pub lookups: u64,
    /// Blocks copied over the link (misses that took a slot).
    pub copied: u64,
    /// Resolves so far.
    pub calls: u32,
    /// Resolves that had more misses than they found slots for (the rest read in place).
    pub short: u32,
    /// Lookups of blocks that got no slot, read in place from the far pool: every row's lookup
    /// of such a block counted.
    pub in_place: u64,
}

impl FarCounters {
    /// Bytes of the counters at the start of the state, which [`FarCounters::from_bytes`] reads.
    pub const BYTES: usize = CTL_INTS as usize * 4;

    /// Bytes of the counters a resolve leaves in [`FarBlocks::totals`], 5 u64.
    pub const TOTALS_BYTES: usize = 5 * 8;

    /// The counters from the first [`FarCounters::BYTES`] bytes of a layer's state.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let int = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let long = |i: usize| u64::from(int(i)) | (u64::from(int(i + 1)) << 32);
        Self { lookups: long(6), copied: long(4), calls: int(0), short: int(3), in_place: long(8) }
    }

    /// The counters as a resolve left them in [`FarBlocks::totals`].
    pub fn from_totals(totals: [u64; 5]) -> Self {
        Self {
            lookups: totals[0],
            copied: totals[1],
            calls: totals[2] as u32,
            short: totals[3] as u32,
            in_place: totals[4],
        }
    }

    /// The hits: lookups read from a copy in VRAM that was there, or that the resolve made for
    /// another row's lookup of the block. Neither the lookup that copied a block nor those read
    /// in place count.
    pub fn hits(&self) -> u64 {
        self.lookups.saturating_sub(self.copied + self.in_place)
    }
}

impl std::ops::AddAssign for FarCounters {
    fn add_assign(&mut self, other: Self) {
        self.lookups += other.lookups;
        self.copied += other.copied;
        self.calls += other.calls;
        self.short += other.short;
        self.in_place += other.in_place;
    }
}

impl AttentionKernels {
    fn far_args(far: &FarBlocks) -> Result<Args> {
        if far.slots < FAR_MIN_SLOTS {
            return Err(Error::Invalid {
                what: "far blocks",
                detail: format!("{} slots, fewer than {FAR_MIN_SLOTS}", far.slots),
            });
        }
        let n_map = u64::from(far.far_slots) * u64::from(FAR_BLOCKS_PER_ENTRY);
        let n_map = u32::try_from(n_map).map_err(|_| Error::Invalid {
            what: "far blocks",
            detail: format!("a map of {n_map} blocks"),
        })?;
        Ok(Args::new().ptr(far.map).ptr(far.state).u32(n_map).u32(far.slots))
    }

    /// Forgets every copy of `far` and zeroes its counters: a layer's copies start so.
    ///
    /// # Safety
    ///
    /// `far` must address live device memory of its sizes ([`FarBlocks::bytes`]) on the
    /// stream's device.
    pub unsafe fn far_reset(&self, stream: &Stream, far: &FarBlocks) -> Result<()> {
        let args = Self::far_args(far)?;
        // SAFETY: the caller's contract.
        unsafe { self.far_reset.launch(stream, [64, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Brings the far blocks the rows of a step read into `far`'s copies: `n_rows` rows of the
    /// plan (`rows`, their `table`), each with its lists at `lists + row * cap` triples as
    /// `ares_q4_select` wrote them and their counts at `counts + row * 16` bytes, or, with null
    /// lists, every cell it sees (`pos` and those before: a plan for rows within the dense
    /// limit), or with `window` above 0 the newest `window` cells it sees (the links of an MTP
    /// block that attend over a window, #327); `tables` are the attention tables and `far_pool`
    /// the layer's far pool. Copies only
    /// blocks of far entries; a block the copies have no slot for this time stays where it is.
    ///
    /// # Safety
    ///
    /// As for [`AttentionKernels::far_reset`]; the lists, counts, rows and tables must be those
    /// of the step, and the far pool must hold every far slot the tables name.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn far_resolve(
        &self,
        stream: &Stream,
        geo: &CacheGeometry,
        far: &FarBlocks,
        far_pool: DevicePtr,
        (rows, n_rows): (DevicePtr, u32),
        (lists, counts, cap): (DevicePtr, DevicePtr, u32),
        window: u32,
        tables: DevicePtr,
    ) -> Result<()> {
        super::check_geometry(geo)?;
        if n_rows == 0 {
            return Ok(());
        }
        if !FarBlocks::serves(geo) {
            return Err(Error::Invalid {
                what: "far blocks",
                detail: format!(
                    "rows of {} and {} bytes",
                    geo.k.row_bytes(geo.head_dim),
                    geo.v.row_bytes(geo.head_dim)
                ),
            });
        }
        let args = Self::far_args(far)?
            .ptr(rows)
            .u32(n_rows)
            .ptr(lists)
            .ptr(counts)
            .u32(cap)
            .u32(window)
            .ptr(tables)
            .ptr(far.totals);
        let copy = Args::new()
            .ptr(far.state)
            .u32(far.slots)
            .ptr(far_pool)
            .ptr(far.blocks)
            .u64(geo.config());
        let grid = self.device.info().multiprocessors * 2;
        // SAFETY: the caller's contract.
        unsafe {
            self.far_resolve.launch(stream, [1, 1, 1], [1024, 1, 1], 0, args)?;
            self.far_copy.launch(stream, [grid, 1, 1], [128, 1, 1], 0, copy)
        }
    }

    /// Forgets the copies of the blocks of the far slots `slots`: the host filled them by a copy
    /// of its own.
    ///
    /// # Safety
    ///
    /// As for [`AttentionKernels::far_reset`].
    pub unsafe fn far_forget(
        &self,
        stream: &Stream,
        far: &FarBlocks,
        slots: std::ops::Range<u32>,
    ) -> Result<()> {
        let n = slots.end.saturating_sub(slots.start);
        if n == 0 {
            return Ok(());
        }
        let n_map = far.far_slots * FAR_BLOCKS_PER_ENTRY;
        let args = Args::new().ptr(far.map).u32(slots.start).u32(n).u32(n_map);
        let threads = n * FAR_BLOCKS_PER_ENTRY;
        // SAFETY: the caller's contract.
        unsafe {
            self.far_forget.launch(stream, [threads.div_ceil(256), 1, 1], [256, 1, 1], 0, args)
        }
    }
}
