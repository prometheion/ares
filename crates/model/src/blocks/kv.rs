//! The **K/V group**: attention layers on a device whose K and V share one
//! pair of formats (a model's attention layers, or an MTP block), with their
//! entries in the engine's pages, the pool of exact entries and the group's
//! page table. A group owns the rules of how the rows of a step touch them:
//!
//! - **Append**: the rows of a step write their K and V, except the rows of a
//!   replay, which read the cells their sequence has cached already and write
//!   none ([`Group::append`]).
//! - **Plan**: the rows of a prompt are planned together; a row that is
//!   generated, alone or in a draft window, attends as the only row of a step
//!   would, so that what was drafted changes no bit of it
//!   ([`Group::plan_rows`]).
//! - **Prepare and settle**: at the start of a step the tiles that left their
//!   sequence's newest cells are converted and the pages the rows write get
//!   exact slots ([`Group::prepare`]); the tiles of a draft window settle when
//!   its commit says how many of its rows count ([`Group::commit_windows`]).
//! - **Copy, transfer, release**: a page is copied, and moved to the host and
//!   back, in the form it has; a page the pool freed gives its exact slot back.
//! - **Far pages**: a group whose pages do not all fit in VRAM keeps the
//!   converted entries of the pages from `near` on in host memory
//!   ([`super::far`]); the device's table names them by their slot there.
//!
//! The formats `f16` and `q8` have no exact entries and no pool: the group
//! reads the step's page table, which names the converted entry of every page.
//! With a tile mean (`q7` to `q4`) the group's entries for the exact tiles name
//! slots of the exact pool, so it keeps a table of its own on the device (or,
//! for the model's attention layers, writes into the step's) and brings it up
//! to date at the start of every step, from [`Forms`].
//!
//! The layers with a sliding window keep their cells in rings of the sequences
//! instead of the engine's pages: a group of their own, with entries, a pool of
//! exact ones and a table of the same kind, which [`Rings`] fills in
//! ([`Group::prepare_rings`]).
//!
//! The products that feed a group, the norms, the queries and which kernel
//! runs at which row count are the model's.

use std::ops::Range;

use ares_core::Ledger;
use ares_cuda::Segment;
use ares_gpu::{
    AttendBuffers, AttnRow, CacheFormat, CacheGeometry, Cuda, DevicePtr, ENTRY_CELLS, Gpu,
    GpuDevice,
};
use ares_gpu::{
    AttentionKernels as _, DeviceBuffer as _, Event as _, PinnedBuffer as _, Plan as _,
    Planner as _, Stream as _,
};
use ares_runtime::ModelError;

use super::far::{FarCopies, FarLayers, converted_entry, far_copies_paused};
use super::forms::{Ahead, Convert, Exhausted, Forms, Reach, exact_slots, window_limit};
use super::rings::{Place, RingShape, Rings, Work};
use super::{PAGE_ENTRY, invalid};

/// The exact cells at the end of a sequence that a policy with these formats
/// keeps (`ares_quant::KvFormat::default_exact_newest_cells`): the larger of
/// the two formats' numbers.
pub(crate) fn newest_cells(k: CacheFormat, v: CacheFormat) -> u32 {
    let of = |format: CacheFormat| match format {
        CacheFormat::F16 | CacheFormat::Q8 => 0,
        CacheFormat::Q7 => 32,
        CacheFormat::Q6 => 64,
        CacheFormat::Q5 => 128,
        CacheFormat::Q4 => 256,
    };
    of(k).max(of(v))
}

/// The first cell a row at cell `pos` reads when it attends over the newest `window` cells of
/// its sequence (#327): 0 while it sees no more than those.
pub(crate) fn window_start(pos: u32, window: u32) -> u32 {
    (pos + 1).saturating_sub(window)
}

/// The cells a tree row sees: the canonical cells before the window's first
/// cell and the temporary cells of its ancestor rows (itself included).
/// `ancestors` are the local tree rows of the root-to-row path, root first.
pub(crate) fn tree_row_cells(base: u32, ancestors: &[u32]) -> Vec<Range<u32>> {
    let mut ranges: Vec<Range<u32>> = Vec::new();
    if base > 0 {
        ranges.push(0..base);
    }
    for &row in ancestors {
        let cell = base + row;
        if let Some(last) = ranges.last_mut().filter(|r| r.end == cell) {
            last.end = cell + 1;
        } else {
            ranges.push(cell..cell + 1);
        }
    }
    ranges
}

/// Whether a group with these formats keeps exact entries.
pub(crate) fn has_exact(k: CacheFormat, v: CacheFormat) -> bool {
    k.has_mean() || v.has_mean()
}

/// A copy of a sequence's row of the group's table in which the tile that leaves the newest
/// cells inside its draft window is named by its converted entry ([`Group::ahead`]): the row
/// that the window's rows read from the tile's leaving point on, where their cells are listed
/// on the device from the table (the rows past an indexer's dense limit). The planner's rows
/// read the converted entry by a swap of their own (`Group::plan_rows`); without the shadow a
/// row of a list plan read the tile exact where the same row alone reads it converted (GitHub
/// issue #75).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shadow {
    pub slot: u32,
    /// The first position whose row reads the shadow.
    pub from: u32,
    /// The row: `stride` entries.
    pub entries: Vec<u32>,
}

/// The shadow rows of the draft windows of `segments` ([`Shadow`]): for every window whose
/// sequence has a tile that leaves the newest cells inside it (`ahead`), the sequence's row of
/// `entries` (`stride` per slot) with that tile's entry made the converted one (`converted` of
/// its page).
pub(crate) fn shadows(
    segments: &[Segment],
    entries: &[u32],
    stride: u32,
    ahead: impl Fn(u32) -> Option<Ahead>,
    converted: impl Fn(u32) -> u32,
) -> Vec<Shadow> {
    segments
        .iter()
        .filter(|s| !s.direct)
        .filter_map(|s| {
            let a = ahead(s.slot)?;
            let (pos0, end) = (s.pos0 as u32, s.pos0 as u32 + s.n_rows);
            (pos0 < a.from && a.from < end).then(|| {
                let at = (s.slot * stride) as usize;
                let mut row = entries[at..at + stride as usize].to_vec();
                row[a.tile as usize] = converted(a.page);
                Shadow { slot: s.slot, from: a.from, entries: row }
            })
        })
        .collect()
}

/// The bytes of the exact pool for layers with these geometries: a slot is an
/// entry in every layer.
pub(crate) fn exact_pool_bytes(geos: &[CacheGeometry], slots: u32) -> u64 {
    geos.iter().map(|geo| geo.exact_entry_bytes()).sum::<u64>() * u64::from(slots)
}

/// What a group of layers with these `geos` and `slots` exact slots takes
/// besides the pages when its table is the step's (`entries` entries): bytes
/// on the device (the exact pool, the conversion jobs) and in page-locked host
/// memory (the stage of the table, the jobs). Nothing without exact slots.
pub(crate) fn group_bytes(geos: &[CacheGeometry], slots: u32, entries: u64) -> (u64, u64) {
    if slots == 0 {
        return (0, 0);
    }
    let jobs = 2 * (2 * u64::from(slots) + 8) * 8;
    (exact_pool_bytes(geos, slots) + jobs, (entries * 4).max(16) + jobs)
}

/// What a device needs to size the exact pool of a group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizing {
    /// Sequences at once.
    pub slots: u32,
    /// The most rows of a step.
    pub rows: u32,
    /// The partly used pages the prefix cache may hold.
    pub tails: u32,
}

/// The exact slots a group with these formats takes, 0 without exact entries.
pub(crate) fn slots_for(k: CacheFormat, v: CacheFormat, sizing: Sizing) -> u32 {
    if has_exact(k, v) {
        exact_slots(newest_cells(k, v), sizing.slots, sizing.rows, sizing.tails)
    } else {
        0
    }
}

/// A layer of a group: its geometry, and where its entries lie in the group's
/// exact pool and in the engine's pool of pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    pub geo: CacheGeometry,
    pub pool: u64,
    pub exact: u64,
    /// The sliding window of the layer in cells, if it attends only to the newest
    /// `window` cells up to its own position.
    pub window: Option<u32>,
    /// Whether the layer's K and V lie in a per-sequence ring instead of the
    /// engine's full-context pages.
    pub ring: bool,
}

/// The attention plans of a group: one per number of KV heads and sliding window.
pub(crate) type GroupPlans<B> = Vec<(u32, Option<u32>, <B as Gpu>::Plan)>;

/// What the segments of a step do to the sequences of a group: `replay` are
/// the rows of the step that are a replay (rows of the whole step), which read
/// the cells their sequence has cached already and write none to the shared
/// pages. A sliding-window ring rebuilds from its replay rows too, so its
/// append passes no replay exclusion.
pub(crate) fn reaches(segments: &[Segment], replay: &[Range<u32>], trees: &[bool]) -> Vec<Reach> {
    let mut out = Vec::new();
    let mut done = vec![false; segments.len()];
    for (i, s) in segments.iter().enumerate() {
        if done[i] {
            continue;
        }
        let tree = trees.get(i).copied().unwrap_or(false);
        if tree {
            let slot = s.slot;
            let mut lo = s.pos0 as u32;
            let mut hi = s.pos0 as u32 + s.n_rows;
            for (j, o) in segments.iter().enumerate().skip(i + 1) {
                if !done[j] && o.slot == slot && trees.get(j).copied().unwrap_or(false) {
                    done[j] = true;
                    lo = lo.min(o.pos0 as u32);
                    hi = hi.max(o.pos0 as u32 + o.n_rows);
                }
            }
            done[i] = true;
            out.push(Reach { slot, pos0: lo, rows: hi - lo, writes: true, settles: false });
            continue;
        }
        out.push(Reach {
            slot: s.slot,
            pos0: s.pos0 as u32,
            rows: s.n_rows,
            writes: !replay.iter().any(|r| r.start <= s.row0 && s.row0 < r.end),
            settles: s.direct,
        });
    }
    out
}

/// The rows of `first..first + n` of a step that write cells, as ranges of
/// rows counted from `first`: every row but those of the `replay` ranges
/// (rows of the whole step, in order).
pub(crate) fn writing_rows(
    replay: &[Range<u32>],
    first: u32,
    n: u32,
) -> impl Iterator<Item = Range<u32>> + '_ {
    let end = first + n;
    let mut at = first;
    std::iter::from_fn(move || {
        while at < end {
            // Inside a replay: its rows write nothing.
            if let Some(r) = replay.iter().find(|r| r.start <= at && at < r.end) {
                at = r.end;
                continue;
            }
            // Up to the next replay or the end.
            let stop = replay
                .iter()
                .map(|r| r.start)
                .filter(|s| *s > at)
                .min()
                .map_or(end, |s| s.min(end));
            let run = at - first..stop - first;
            at = stop;
            return Some(run);
        }
        None
    })
}

/// The pairs of a conversion job on the device: the exact slot, then the page
/// whose converted entry receives it.
#[derive(Debug)]
struct Jobs<B: Gpu> {
    host: B::PinnedBuffer,
    device: B::DeviceBuffer,
    /// Jobs one region holds; a record has two flushes, each with a region of
    /// its own so that the second does not overwrite what the first copy reads.
    room: usize,
}

/// One accepted tree path to commit: its slot, the canonical cell of the
/// window's first row, and the step rows of the accepted path in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeCommit {
    pub slot: u32,
    pub position: u32,
    pub rows: Vec<u32>,
}

/// The kept K and V rows of draft windows, for a tree's accepted path: per
/// layer, `rows` rows of K then `rows` rows of V; and the destination rows of
/// a tree commit.
#[derive(Debug)]
struct TreeSaved<B: Gpu> {
    rows: u32,
    /// Bytes of one row of K or V in each layer's slice (the layers of a
    /// tensor split may hold different numbers of heads).
    row_bytes: Vec<u64>,
    k: Vec<u64>,
    v: Vec<u64>,
    buffer: B::DeviceBuffer,
    rows_host: B::PinnedBuffer,
    rows_dev: B::DeviceBuffer,
}

/// One K/V group: its layers, their exact pool and the group's table.
#[derive(Debug)]
pub(crate) struct Group<B: Gpu = Cuda> {
    layers: Vec<Layer>,
    forms: Option<Forms>,
    /// Where the tiles of the rings lie, for the group of the sliding-window layers.
    rings: Option<Rings>,
    exact: Option<B::DeviceBuffer>,
    /// The table of the group on the device, when it is not the step's.
    own: Option<B::DeviceBuffer>,
    /// Page-table entries per sequence.
    stride: u32,
    /// What the group's table holds on the device, entry by entry; empty when
    /// the group reads the step's table as the conductor wrote it.
    mirror: Vec<u32>,
    stage: Option<B::PinnedBuffer>,
    jobs: Option<Jobs<B>>,
    /// Recorded behind the last copy from `stage` and from each region of the
    /// jobs, and whether it is on its way: a part that prepares several steps
    /// of its own within one step of the model (an MTP block's links), or a
    /// record with several page copies, writes a pinned buffer again only when
    /// the device has read it.
    sent: [B::Event; 3],
    sending: [bool; 3],
    /// The draft windows of the step last prepared: the slot and the position
    /// of the first row.
    windows: Vec<(u32, u32)>,
    /// Where the converted entries of the pages from `near` on are, when the
    /// pages do not all fit in VRAM.
    far: Option<FarLayers>,
    /// The copies in VRAM of the far blocks the steps read, when the part keeps some.
    copies: Option<FarCopies<B>>,
    /// K and V rows of draft windows kept until a tree's commit, with the
    /// destination rows of a commit.
    tree: Option<TreeSaved<B>>,
}

impl<B: Gpu> Group<B> {
    /// The group of `layers` in the engine's pages, whose K and V are in `formats`, with `slots`
    /// exact slots (none for a group without exact entries). `own_table` gives
    /// the group a table of its own; a group with exact entries has one when
    /// it is not the step's (`step_table`: its entries are written into the
    /// table the runtime keeps).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        what: &str,
        layers: Vec<Layer>,
        formats: (CacheFormat, CacheFormat),
        slots: u32,
        pages: u32,
        max_slots: u32,
        stride: u32,
        own_table: bool,
        tree_rows: u32,
    ) -> Result<Self, ModelError> {
        // Without layers in the pages (all of them in rings, or none on this device) there is
        // nothing to keep exact.
        let slots = if layers.is_empty() { 0 } else { slots };
        let forms =
            (slots > 0).then(|| Forms::new(slots, pages, newest_cells(formats.0, formats.1)));
        Self::with_tiles(
            device, ledger, what, layers, forms, None, slots, max_slots, stride, own_table,
            tree_rows,
        )
    }

    /// The group of the sliding-window `layers` whose cells lie in rings of `shape`, one per
    /// sequence, outside the engine's pages. Its table is its own.
    pub(crate) fn of_rings<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        what: &str,
        layers: Vec<Layer>,
        shape: RingShape,
        max_slots: u32,
        stride: u32,
    ) -> Result<Self, ModelError> {
        let rings = Rings::new(shape, max_slots);
        let exact = rings.exact_entries();
        // The rows of a draft tree have no commit into a ring: a model with rings verifies
        // chains (`Shape::draft_trees`).
        let tree_rows = 0;
        Self::with_tiles(
            device,
            ledger,
            what,
            layers,
            None,
            Some(rings),
            exact,
            max_slots,
            stride,
            true,
            tree_rows,
        )
    }

    /// The group of `layers` whose tiles `forms` or `rings` places, with `slots` entries in its
    /// exact pool.
    #[allow(clippy::too_many_arguments)]
    fn with_tiles<D: GpuDevice<Gpu = B>>(
        device: &D,
        ledger: &mut Ledger,
        what: &str,
        layers: Vec<Layer>,
        forms: Option<Forms>,
        rings: Option<Rings>,
        slots: u32,
        max_slots: u32,
        stride: u32,
        own_table: bool,
        tree_rows: u32,
    ) -> Result<Self, ModelError> {
        let device = ares_gpu::device_of(device);
        let geos: Vec<CacheGeometry> = layers.iter().map(|layer| layer.geo).collect();
        let entries = max_slots as usize * stride as usize;
        let exact_bytes = exact_pool_bytes(&geos, slots);
        if slots > 0 {
            ledger.reserve(format!("{what}: exact K/V entries"), exact_bytes)?;
        }
        let own = if own_table {
            let bytes = (entries as u64 * 4).max(16);
            ledger.reserve(format!("{what}: page table"), bytes)?;
            let table = B::DeviceBuffer::new(device, bytes)?;
            // The mirror of the table starts as zeros, and so must the table: a
            // step writes only the entries that differ from the mirror.
            table.write(0, &vec![0u8; bytes as usize])?;
            Some(table)
        } else {
            None
        };
        let synced = slots > 0 || own_table;
        let stage = synced
            .then(|| B::PinnedBuffer::new(device, (entries * 4).max(16)))
            .transpose()
            .map_err(ModelError::from)?;
        let jobs = if slots > 0 {
            let room = 2 * slots as usize + 8;
            let bytes = 2 * room * 8;
            ledger.reserve(format!("{what}: conversion jobs"), bytes as u64)?;
            Some(Jobs {
                host: B::PinnedBuffer::new(device, bytes)?,
                device: B::DeviceBuffer::new(device, bytes as u64)?,
                room,
            })
        } else {
            None
        };
        let tree = if tree_rows > 0 && !layers.is_empty() {
            let mut row_bytes = Vec::with_capacity(layers.len());
            let mut at = 0u64;
            let (mut k, mut v) =
                (Vec::with_capacity(layers.len()), Vec::with_capacity(layers.len()));
            for layer in &layers {
                let rb = layer.geo.kv_total as u64 * layer.geo.head_dim as u64 * 4;
                row_bytes.push(rb);
                k.push(at);
                at += rb * u64::from(tree_rows);
                v.push(at);
                at += rb * u64::from(tree_rows);
            }
            let bytes = at;
            ledger.reserve(format!("{what}: K/V of draft trees"), bytes)?;
            let rows_bytes = u64::from(tree_rows) * 16;
            Some(TreeSaved {
                rows: tree_rows,
                row_bytes,
                k,
                v,
                buffer: B::DeviceBuffer::new(device, bytes)?,
                rows_host: B::PinnedBuffer::new(device, rows_bytes as usize)?,
                rows_dev: B::DeviceBuffer::new(device, rows_bytes)?,
            })
        } else {
            None
        };
        Ok(Self {
            layers,
            forms,
            rings,
            exact: (slots > 0).then(|| B::DeviceBuffer::new(device, exact_bytes)).transpose()?,
            own,
            stride,
            mirror: if synced { vec![0; entries] } else { Vec::new() },
            stage,
            jobs,
            sent: [B::Event::new(device)?, B::Event::new(device)?, B::Event::new(device)?],
            sending: [false; 3],
            windows: Vec::new(),
            far: None,
            copies: None,
            tree,
        })
    }

    /// The converted entries of the pages from `far.near` on lie in a far pool
    /// ([`super::far::FarPool`]), whose table holds the group's layers in
    /// their order.
    pub(crate) fn set_far(&mut self, far: FarLayers) -> Result<(), ModelError> {
        if far.table.layers() != self.layers.len() {
            return Err(invalid(format!(
                "a far pool of {} layers for a group of {}",
                far.table.layers(),
                self.layers.len()
            )));
        }
        self.far = Some(far);
        Ok(())
    }

    /// The copies in VRAM of the far blocks the steps read (`blocks/far/copies.rs`), with the
    /// layers of the group in their order.
    pub(crate) fn set_copies(&mut self, copies: FarCopies<B>) {
        self.copies = Some(copies);
    }

    /// The copies of the far blocks, when the group keeps some.
    pub(crate) fn copies(&self) -> Option<&FarCopies<B>> {
        self.copies.as_ref()
    }

    /// The map of `layer`'s copies of far blocks as the writers take it (null without copies).
    fn far_map_of(&self, layer: &Layer) -> DevicePtr {
        match (&self.copies, self.index_of(layer)) {
            (Some(copies), Some(i)) => copies.map(i),
            _ => DevicePtr::NULL,
        }
    }

    /// Brings the far blocks the rows of a step read in `layer` into its copies (when the group
    /// keeps some): `rows` the plan's rows, `lists` the lists of the indexer's selection as the
    /// select kernel wrote them for `rows.1` rows with `cap` triples a row, and their counts.
    /// Rows without lists read every cell they see, or with `window` above 0 their newest
    /// `window` cells ([`Group::plan_windows`]).
    ///
    /// # Safety
    ///
    /// As for `ares_cuda::AttentionKernels::far_resolve`: the lists, counts and tables are the
    /// step's, and the far pool holds every far slot the tables name.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn resolve_far(
        &self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        layer: &Layer,
        rows: (DevicePtr, u32),
        lists: (DevicePtr, DevicePtr, u32),
        window: u32,
        step_table: DevicePtr,
    ) -> Result<(), ModelError> {
        let (Some(copies), Some(i)) = (&self.copies, self.index_of(layer)) else {
            return Ok(());
        };
        if far_copies_paused() {
            return Ok(());
        }
        let far_pool = self.far_of(layer)?;
        // SAFETY: the caller's contract; the copies live as long as the group.
        unsafe {
            kernels.far_resolve(
                stream,
                &layer.geo,
                copies.layer(i),
                far_pool,
                rows,
                lists,
                window,
                self.table(step_table),
            )?;
        }
        Ok(())
    }

    /// Forgets the copies of the blocks of `page` where it is far: the host fills it by a copy
    /// of its own on `stream`.
    fn forget_far(
        &self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        page: u32,
    ) -> Result<(), ModelError> {
        let (Some(copies), Some(far)) = (&self.copies, &self.far) else {
            return Ok(());
        };
        if page < far.near {
            return Ok(());
        }
        let kernels = kernels.ok_or_else(|| {
            invalid("a far page is filled without the attention kernels, which forget its copies")
        })?;
        copies.forget(kernels, stream, page - far.near)
    }

    /// The first page whose converted entry is far, when some are.
    pub(crate) fn near(&self) -> Option<u32> {
        self.far.as_ref().map(|far| far.near)
    }

    /// Copies the far slots `slots` of `layer` to `to` on the device, each to
    /// where its number puts it there (`to` holds slot 0 on): a copy per piece
    /// of the far pool (a copy of the driver's cannot cross from one locked
    /// range to the next).
    pub(crate) fn copy_far(
        &self,
        stream: &B::Stream,
        layer: &Layer,
        slots: Range<u32>,
        to: DevicePtr,
    ) -> Result<(), ModelError> {
        let Some(far) = &self.far else { return Ok(()) };
        let Some(i) = self.index_of(layer) else { return Ok(()) };
        let entry = layer.geo.converted_entry_bytes();
        let piece = far.piece_slots().max(1);
        let mut slot = slots.start;
        while slot < slots.end {
            let n = (slot / piece + 1) * piece - slot;
            let n = n.min(slots.end - slot);
            let at = u64::from(slot) * entry;
            // SAFETY: the slots in `slots` lie in pieces the step locked, `to`
            // holds them all (the caller's stage), and the copy stays inside
            // one piece.
            unsafe {
                stream.copy_any(
                    to.offset(at),
                    far.slot(i, slot),
                    (u64::from(n) * entry) as usize,
                )?
            };
            slot += n;
        }
        Ok(())
    }

    /// The device's entry of the converted entry of `page`.
    pub(crate) fn converted_entry(&self, page: u32) -> u32 {
        converted_entry(self.near(), page)
    }

    /// Whether the group keeps copies of far blocks and `entries` (the conductor's, a
    /// sequence's first pages) name a far page: from the last, where far pages are likeliest
    /// (the pool hands out its lowest pages first).
    pub(crate) fn copies_serve(&self, entries: &[u32]) -> bool {
        let (Some(_), Some(near)) = (&self.copies, self.near()) else {
            return false;
        };
        entries.iter().rev().any(|&e| e & PAGE_ENTRY != 0 && e & !PAGE_ENTRY >= near)
    }

    /// The device's entry for an entry the conductor wrote (a page with
    /// [`PAGE_ENTRY`]).
    pub(crate) fn device_entry(&self, entry: u32) -> u32 {
        if entry & PAGE_ENTRY != 0 { self.converted_entry(entry & !PAGE_ENTRY) } else { entry }
    }

    /// Which of the group's layers `layer` is.
    fn index_of(&self, layer: &Layer) -> Option<usize> {
        self.layers.iter().position(|l| l.pool == layer.pool && l.exact == layer.exact)
    }

    /// The far pool of `layer` as the kernels take it (null when no page is
    /// far).
    pub(crate) fn far_of(&self, layer: &Layer) -> Result<DevicePtr, ModelError> {
        match (&self.far, self.index_of(layer)) {
            (Some(far), Some(i)) => far.kernels(i),
            _ => Ok(DevicePtr::NULL),
        }
    }

    /// Where the converted entry of `page` lies in `layer` (`i`-th of the
    /// group), and whether that is in host memory.
    fn converted_place(&self, i: usize, pages: DevicePtr, page: u32) -> (DevicePtr, bool) {
        let layer = &self.layers[i];
        let entry = layer.geo.converted_entry_bytes();
        match &self.far {
            Some(far) if page >= far.near => (far.slot(i, page - far.near), true),
            _ => (pages.offset(layer.pool + u64::from(page) * entry), false),
        }
    }

    /// The layers of the group.
    pub(crate) fn layers(&self) -> std::slice::Iter<'_, Layer> {
        self.layers.iter()
    }

    /// The group has exact entries.
    pub(crate) fn has_exact(&self) -> bool {
        self.exact.is_some()
    }

    /// Bytes the pool and the table take on the device.
    pub(crate) fn bytes(&self) -> u64 {
        self.exact.as_ref().map_or(0, |buffer| buffer.len())
            + self.own.as_ref().map_or(0, |buffer| buffer.len())
    }

    /// The exact pool, for tests that read it.
    pub(crate) fn exact_buffer(&self) -> Option<&B::DeviceBuffer> {
        self.exact.as_ref()
    }

    /// The group's own page table, for tests that read it.
    #[cfg(test)]
    pub(crate) fn own_table(&self) -> Option<&B::DeviceBuffer> {
        self.own.as_ref()
    }

    /// Exact slots in the pool, and in use.
    pub(crate) fn slots(&self) -> (u32, u32) {
        self.forms.as_ref().map_or((0, 0), |f| (f.capacity(), f.in_use()))
    }

    /// The exact pool on the device (null without one).
    pub(crate) fn exact(&self) -> DevicePtr {
        self.exact.as_ref().map_or(DevicePtr::NULL, |buffer| buffer.ptr())
    }

    /// Where the exact entries of `layer` are: null when the formats have no
    /// exact entries.
    pub(crate) fn exact_pool(&self, layer: &Layer) -> DevicePtr {
        if self.has_exact() { self.exact().offset(layer.exact) } else { DevicePtr::NULL }
    }

    /// The table the group's kernels read: its own, or the step's.
    pub(crate) fn table(&self, step: DevicePtr) -> DevicePtr {
        self.own.as_ref().map_or(step, |buffer| buffer.ptr())
    }

    /// The group's page-table entries, which the plans of its attention are
    /// made from: what its table holds, or the conductor's entries.
    pub(crate) fn entries<'a>(&'a self, conductor: &'a [u32]) -> &'a [u32] {
        if self.mirror.is_empty() { conductor } else { &self.mirror }
    }

    /// The runtime wrote `entries` into the step's table at `at`.
    pub(crate) fn written(&mut self, at: usize, entries: &[u32]) {
        if self.own.is_none() && !self.mirror.is_empty() {
            self.mirror[at..at + entries.len()].copy_from_slice(entries);
        }
    }

    /// The exact slot of `page`, when the group holds it as an exact entry.
    pub(crate) fn exact_slot(&self, page: u32) -> Option<u32> {
        self.forms.as_ref()?.slot_of(page)
    }

    /// Makes `page` an exact entry, whatever the group kept for it before: a
    /// page that comes back from the prefix cache's levels in RAM or on SSD in
    /// that form, full or a tail ([`Forms::adopt`]). Returns its slot and the
    /// conversions that made room, which must run before the slot is written.
    pub(crate) fn adopt_exact(
        &mut self,
        page: u32,
        tail: bool,
    ) -> Result<(u32, Vec<Convert>), ModelError> {
        let forms = self.forms.as_mut().ok_or_else(|| invalid("the group has no exact entries"))?;
        let slot = forms.adopt(page, tail).map_err(exhausted)?;
        Ok((slot, forms.take_jobs()))
    }

    /// The conversion of `page` into its converted entry, when it is exact.
    pub(crate) fn convert_page(&mut self, page: u32) -> Vec<Convert> {
        match &mut self.forms {
            Some(forms) => {
                forms.convert_page(page);
                forms.take_jobs()
            }
            None => Vec::new(),
        }
    }

    /// The pool freed these pages.
    pub(crate) fn release(&mut self, pages: impl IntoIterator<Item = u32>) {
        if let Some(forms) = &mut self.forms {
            for page in pages {
                forms.release(page);
            }
        }
    }

    /// The first `cells` cells of the sequence in `slot` are settled: the
    /// pages they fill are full.
    pub(crate) fn settled(&mut self, slot: u32, cells: u32, conductor: &[u32]) {
        let base = (slot * self.stride) as usize;
        if let Some(forms) = &mut self.forms {
            forms.settle(|tile| conductor[base + tile as usize] & !PAGE_ENTRY, cells);
        }
    }

    /// Whether a row of the sequence in `slot` that writes cell `cell` would
    /// write into a tile the group holds converted: a tile the sequence filled
    /// before (the cell is not the tile's first) whose page has no exact
    /// entry, because it was cached and another sequence went past it or the
    /// pool needed room. Such a tile is not written again: its other cells
    /// exist only in the converted entry. `conductor` is the conductor's
    /// table, `stride` entries per slot.
    pub(crate) fn writes_converted(&self, slot: u32, cell: u32, conductor: &[u32]) -> bool {
        if !self.has_exact() || cell.is_multiple_of(ENTRY_CELLS) {
            return false;
        }
        let at = (slot * self.stride + cell / ENTRY_CELLS) as usize;
        conductor.get(at).is_some_and(|entry| self.exact_slot(entry & !PAGE_ENTRY).is_none())
    }

    /// The tile that the rows of the draft window of `slot` read converted
    /// from a position inside the window on, in the step last prepared, while
    /// the group's table names its exact entry.
    pub(crate) fn ahead(&self, slot: u32) -> Option<Ahead> {
        match &self.rings {
            Some(rings) => rings.ahead(slot),
            None => self.forms.as_ref().and_then(|forms| forms.ahead(slot)),
        }
    }

    /// The shadow rows of the draft windows of `segments` in the step last prepared
    /// ([`shadows`]): what the rows of a list plan read from a tile's leaving point on.
    pub(crate) fn shadows(
        &self,
        segments: &[Segment],
        conductor: &[u32],
        stride: u32,
    ) -> Vec<Shadow> {
        shadows(
            segments,
            self.entries(conductor),
            stride,
            |slot| self.ahead(slot),
            |page| self.converted_entry(page),
        )
    }

    /// Prepares a step: converts what left its window, gives the pages the rows
    /// write exact slots, writes the group's table where it differs from the
    /// entries those imply, and queues the conversions in front of the step's
    /// kernels (`pages` is the start of the engine's pool of pages, `status`
    /// the word the kernels report to). `windows`: the rows of a draft window
    /// attend together and must read every tile as they would alone
    /// ([`Group::ahead`]); a group whose rows attend one at a time has no use
    /// for that.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        reaches: &[Reach],
        conductor: &[u32],
        step_table: DevicePtr,
        pages: DevicePtr,
        status: DevicePtr,
        windows: bool,
    ) -> Result<(), ModelError> {
        let jobs = self.prepare_table(stream, reaches, conductor, step_table, windows)?;
        self.windows.clear();
        self.windows.extend(reaches.iter().filter(|r| !r.settles).map(|r| (r.slot, r.pos0)));
        self.convert(kernels, stream, pages, status, &jobs, 1)
    }

    /// The draft windows of the step last prepared ended: for each, its slot
    /// and the rows of it that count. The cells of its sequence up to them are
    /// settled.
    pub(crate) fn commit_windows(&mut self, accepted: &[(u32, u32)], conductor: &[u32]) {
        for &(slot, accepted) in accepted {
            let Some(&(_, pos0)) = self.windows.iter().find(|(s, _)| *s == slot) else { continue };
            self.settled(slot, pos0 + accepted, conductor);
            if let Some(rings) = &mut self.rings {
                rings.settled(slot, pos0 + accepted);
            }
        }
        self.windows.clear();
    }

    /// [`Group::prepare`] for the group of the rings, whose converted entries start at `pool`:
    /// settles what the steps before left, for every sequence, and names the entries of the
    /// tiles the rows read and write in the group's table.
    pub(crate) fn prepare_rings(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        reaches: &[Reach],
        pool: DevicePtr,
        status: DevicePtr,
    ) -> Result<(), ModelError> {
        let rings = self.rings.as_mut().ok_or_else(|| invalid("a group without rings"))?;
        let work = rings.prepare(reaches).map_err(invalid)?;
        let rings = &*rings;
        let place = |slot: u32, tile: u32| match rings.place(slot, tile) {
            Place::Exact(entry) => entry,
            Place::Converted(entry) => entry | PAGE_ENTRY,
        };
        let runs = reaches.iter().map(|r| (r.slot, rings.live(r.slot)));
        let table = self.own.as_ref().map(|buffer| buffer.ptr());
        let sent = &mut self.sent[0];
        write_table::<B>(
            stream,
            table.ok_or_else(|| invalid("the rings have no table"))?,
            (&mut self.mirror, self.stage.as_mut(), self.stride),
            (sent, &mut self.sending[0]),
            runs,
            place,
        )?;
        self.windows.clear();
        self.windows.extend(reaches.iter().filter(|r| !r.settles).map(|r| (r.slot, r.pos0)));
        self.carry_out(kernels, stream, pool, status, &work, 1)
    }

    /// Settles the rings, so that the entries of `slot` are those of its position and can be
    /// saved. An error when a commit of the slot is missing.
    pub(crate) fn settle_rings(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        slot: u32,
        pool: DevicePtr,
        status: DevicePtr,
    ) -> Result<(), ModelError> {
        let Some(rings) = &mut self.rings else { return Ok(()) };
        let work = rings.settle_for_save(slot).map_err(invalid)?;
        self.carry_out(kernels, stream, pool, status, &work, 0)
    }

    /// The ring of `slot` holds what a checkpoint saved.
    pub(crate) fn restored_ring(&mut self, slot: u32) {
        if let Some(rings) = &mut self.rings {
            rings.restored(slot);
        }
    }

    /// Settles the rings behind a step for checkpoints at positions inside its rows (`points`:
    /// the slot and the cells, by position for each slot), and calls `save` with the number of
    /// each once the slot's entries are those of its position.
    pub(crate) fn settle_rings_inside(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pool: DevicePtr,
        status: DevicePtr,
        points: &[(u32, u32)],
        mut save: impl FnMut(usize) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let rings = self.rings.as_mut().ok_or_else(|| invalid("a group without rings"))?;
        let works: Vec<Work> = points
            .iter()
            .map(|&(slot, cells)| rings.settle_inside(slot, cells))
            .collect::<Result<_, _>>()
            .map_err(invalid)?;
        // One upload for all of them: a second one would wait for the step to run.
        let jobs: Vec<Convert> = works.iter().flat_map(|w| w.convert.iter().copied()).collect();
        let mut at = match jobs.is_empty() {
            true => DevicePtr::NULL,
            false => self.upload(stream, &jobs, 0)?,
        };
        for (i, work) in works.iter().enumerate() {
            let n = work.convert.len() as u32;
            self.convert_uploaded(kernels, stream, pool, status, at, n)?;
            self.move_entries(stream, work)?;
            save(i)?;
            if n > 0 {
                at = at.offset(u64::from(n) * 8);
            }
        }
        Ok(())
    }

    /// Queues the conversions of `work` and the moves behind them, in every layer.
    fn carry_out(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pool: DevicePtr,
        status: DevicePtr,
        work: &Work,
        region: usize,
    ) -> Result<(), ModelError> {
        self.convert(kernels, stream, pool, status, &work.convert, region)?;
        self.move_entries(stream, work)
    }

    /// Queues the moves of `work` in every layer.
    fn move_entries(&self, stream: &B::Stream, work: &Work) -> Result<(), ModelError> {
        for layer in self.layers.iter().filter(|_| !work.moves.is_empty()) {
            let entry = layer.geo.exact_entry_bytes();
            let place = |number: u32| self.exact().offset(layer.exact + u64::from(number) * entry);
            for m in &work.moves {
                // SAFETY: both entries are in the exact pool of the layer, and a step entry is
                // never a sequence's own.
                unsafe { stream.copy(place(m.to), place(m.from), entry as usize)? };
            }
        }
        Ok(())
    }

    /// The first part of [`Group::prepare`]: the forms and the table. Returns
    /// the conversions to run.
    fn prepare_table(
        &mut self,
        stream: &B::Stream,
        reaches: &[Reach],
        conductor: &[u32],
        step_table: DevicePtr,
        windows: bool,
    ) -> Result<Vec<Convert>, ModelError> {
        let stride = self.stride as usize;
        if let Some(forms) = &mut self.forms {
            forms
                .prepare(
                    reaches,
                    |slot, tile| conductor[slot as usize * stride + tile as usize] & !PAGE_ENTRY,
                    windows,
                )
                .map_err(exhausted)?;
        }
        if self.mirror.is_empty() {
            return Ok(Vec::new());
        }
        let near = self.far.as_ref().map(|far| far.near);
        let forms = self.forms.as_ref();
        let entry = |slot: u32, tile: u32| {
            let page = conductor[slot as usize * stride + tile as usize] & !PAGE_ENTRY;
            match forms.map(|forms| forms.entry(page, PAGE_ENTRY)) {
                Some(exact) if exact & PAGE_ENTRY == 0 => exact,
                _ => converted_entry(near, page),
            }
        };
        write_table::<B>(
            stream,
            self.own.as_ref().map_or(step_table, |buffer| buffer.ptr()),
            (&mut self.mirror, self.stage.as_mut(), self.stride),
            (&mut self.sent[0], &mut self.sending[0]),
            reaches.iter().map(|r| (r.slot, r.tiles())),
            entry,
        )?;
        Ok(self.forms.as_mut().map(Forms::take_jobs).unwrap_or_default())
    }

    /// Queues the conversion of `jobs` in every layer of the group (`pages` is
    /// the start of the engine's pool of pages). `region` (0 or 1) is where
    /// the jobs lie on the device: a step's two flushes have one each.
    pub(crate) fn convert(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pages: DevicePtr,
        status: DevicePtr,
        jobs: &[Convert],
        region: usize,
    ) -> Result<(), ModelError> {
        if jobs.is_empty() {
            return Ok(());
        }
        let device_jobs = self.upload(stream, jobs, region)?;
        self.convert_uploaded(kernels, stream, pages, status, device_jobs, jobs.len() as u32)
    }

    /// Queues the `n` conversions that lie at `device_jobs`, in every layer of the group.
    fn convert_uploaded(
        &self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pages: DevicePtr,
        status: DevicePtr,
        device_jobs: DevicePtr,
        n: u32,
    ) -> Result<(), ModelError> {
        if n == 0 {
            return Ok(());
        }
        let kernels = kernels.ok_or_else(|| invalid("attention kernels"))?;
        for layer in &self.layers {
            let far = self.far_of(layer)?;
            // SAFETY: the jobs name exact slots and pages of the pools of this
            // layer, which hold `capacity` and `pages` entries, the far ones in
            // its far pool; the status word is in the part's scratch.
            unsafe {
                kernels.convert(
                    stream,
                    &layer.geo,
                    device_jobs,
                    n,
                    self.exact().offset(layer.exact),
                    pages.offset(layer.pool),
                    far,
                    self.far_map_of(layer),
                    status,
                )?;
            }
        }
        Ok(())
    }

    /// Copies page `from` into page `to` in every layer of the group: the
    /// converted entry, or, with exact entries, the exact one (a page that is
    /// copied is partly used, so it is exact; the copy gets an exact slot of its
    /// own, and a page that is converted to make room for it is converted first).
    pub(crate) fn copy_page(
        &mut self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        pages: DevicePtr,
        status: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        let Some(forms) = &mut self.forms else {
            return self.copy_converted(kernels, stream, pages, from, to);
        };
        let source = forms.slot_of(from).ok_or_else(|| {
            invalid(format!(
                "page {from} is copied while it is a converted entry: only a partly used page, \
                 which is exact, is"
            ))
        })?;
        let target = forms.ensure(to, Some(from)).map_err(exhausted)?;
        let jobs = forms.take_jobs();
        self.convert(Some(kernels), stream, pages, status, &jobs, 0)?;
        for layer in &self.layers {
            let entry = layer.geo.exact_entry_bytes();
            let place = |slot: u32| self.exact().offset(layer.exact + u64::from(slot) * entry);
            // SAFETY: both slots are in the exact pool of the layer, and they are different
            // slots (the target was free or given up for the copy).
            unsafe { stream.copy(place(target), place(source), entry as usize)? };
        }
        Ok(())
    }

    /// Copies the converted entry of page `from` into page `to` in every layer of the group.
    fn copy_converted(
        &self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        for (i, layer) in self.layers.iter().enumerate() {
            let entry = layer.geo.converted_entry_bytes() as usize;
            let ((dst, far_dst), (src, far_src)) =
                (self.converted_place(i, pages, to), self.converted_place(i, pages, from));
            if i > 0 {
                // Another layer's entries.
                stream.next_independent();
            }
            // SAFETY: both entries are in the layer's pools (on the device, or
            // locked in the far pool for a page in use), and they are different
            // entries (the caller checks).
            unsafe {
                if far_dst || far_src {
                    stream.copy_any(dst, src, entry)?;
                } else {
                    stream.copy(dst, src, entry)?;
                }
            }
        }
        self.forget_far(Some(kernels), stream, to)
    }

    /// The content of page `from` becomes page `to`'s, between steps, in the form it has: an
    /// exact entry stays in its slot, a converted one is copied.
    pub(crate) fn move_page(
        &mut self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        if let Some(forms) = &mut self.forms {
            forms.move_page(from, to);
            if forms.slot_of(to).is_some() {
                return Ok(());
            }
        }
        self.copy_converted(kernels, stream, pages, from, to)
    }

    /// Adds the rows of `segments` to `planner`, a planner for the geometry of
    /// the group's layers (`stride`: the entries per slot of the tables). The
    /// rows of a prompt (a direct segment of several rows) are planned
    /// together. A row that is generated, alone or in a window with drafts,
    /// attends as the only row of a step would: what was drafted must not
    /// change a bit of it. Where a tile leaves the newest cells inside the
    /// window, the rows from there on read it converted ([`Group::ahead`]).
    pub(crate) fn plan_rows(
        &self,
        planner: &mut B::Planner,
        segments: &[Segment],
        trees: &[bool],
        tree_parents: &[i32],
        conductor: &[u32],
        stride: u32,
    ) {
        for (i, s) in segments.iter().enumerate() {
            let table = s.slot * stride;
            let need = (s.pos0 as u32 + s.n_rows).div_ceil(ENTRY_CELLS) as usize;
            let entries = &self.entries(conductor)[table as usize..table as usize + need];
            let pos0 = s.pos0 as u32;
            if trees.get(i).copied().unwrap_or(false) {
                // One segment of a tree: row l is the local tree row l (the
                // newest token first, then the nodes). Its cell is the
                // temporary cell `base + l`; it sees the canonical cells before
                // the window and the cells of its ancestor rows (itself
                // included).
                let base = pos0;
                let ahead = self.ahead(s.slot);
                let parent = |row: u32| -> i32 {
                    let at = s.row0 + row;
                    tree_parents.get(at as usize).copied().unwrap_or(-1)
                };
                for l in 0..s.n_rows {
                    let pos = base + l;
                    let mut chain = Vec::new();
                    let mut cur = l as i32;
                    while cur >= 0 {
                        chain.push(cur as u32);
                        cur = parent(cur as u32);
                        if chain.len() > s.n_rows as usize {
                            break;
                        }
                    }
                    chain.reverse();
                    let depth = chain.len().saturating_sub(1) as u32;
                    let logical = base + depth;
                    let ranges = tree_row_cells(base, &chain);
                    let swap = ahead
                        .filter(|a| logical >= a.from)
                        .map(|a| (a.tile, self.converted_entry(a.page)));
                    planner.tree_row(table, entries, s.row0 + l, pos, &ranges, swap);
                }
                continue;
            }
            if s.direct && s.n_rows > 1 {
                // The rows of a prompt.
                planner.dense(table, entries, s.row0, s.n_rows, pos0);
                continue;
            }
            let end = pos0 + s.n_rows;
            match self.ahead(s.slot).filter(|a| pos0 < a.from && a.from < end) {
                None => planner.window(table, entries, s.row0, s.n_rows, pos0, None),
                Some(a) => {
                    let before = a.from - pos0;
                    let swap = Some((a.tile, self.converted_entry(a.page)));
                    planner.window(table, entries, s.row0, before, pos0, None);
                    planner.window(
                        table,
                        entries,
                        s.row0 + before,
                        s.n_rows - before,
                        a.from,
                        swap,
                    );
                }
            }
        }
    }

    /// Plans the rows of a group of layers, each kind of layer with its sliding window
    /// (`None`: the layer attends to every cell up to its own position). A generated row or a
    /// row of a draft window reads its newest `window` cells as a sparse row planned as it
    /// would be alone, and from the position a tile leaves the newest cells on it reads the
    /// tile converted ([`Group::ahead`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_rows_with_window(
        &self,
        planner: &mut B::Planner,
        segments: &[Segment],
        trees: &[bool],
        tree_parents: &[i32],
        conductor: &[u32],
        stride: u32,
        window: Option<u32>,
    ) {
        let Some(window) = window else {
            self.plan_rows(planner, segments, trees, tree_parents, conductor, stride);
            return;
        };
        // A model with sliding windows verifies chains only (`Shape::draft_trees`): the
        // rows of a tree would read their window over cells of other rows, and a ring has no
        // commit for the cells of an accepted path.
        debug_assert!(!trees.iter().any(|&tree| tree), "a draft tree in a sliding-window layer");
        for s in segments {
            let table = s.slot * stride;
            let pos0 = s.pos0 as u32;
            let end = pos0 + s.n_rows;
            let need = end.div_ceil(ENTRY_CELLS) as usize;
            let entries = &self.entries(conductor)[table as usize..table as usize + need];
            if !(s.direct && s.n_rows > 1) {
                let alone = |planner: &mut B::Planner, rows: Range<u32>, swap| {
                    for i in rows {
                        let pos = pos0 + i;
                        let range = window_start(pos, window)..pos + 1;
                        let ranges = std::slice::from_ref(&range);
                        planner.sparse_alone(table, entries, s.row0 + i, pos, ranges, swap);
                    }
                };
                // A decode row or a row of a draft window: planned as the row alone would
                // be, and from the position a tile leaves the newest cells on it reads the
                // tile converted ([`Group::ahead`]).
                match self.ahead(s.slot).filter(|a| pos0 < a.from && a.from < end) {
                    None => alone(planner, 0..s.n_rows, None),
                    Some(a) => {
                        let before = a.from - pos0;
                        alone(planner, 0..before, None);
                        let swap = Some((a.tile, self.converted_entry(a.page)));
                        alone(planner, before..s.n_rows, swap);
                    }
                }
                continue;
            }
            // A prompt segment: rows before the window starts are causal dense rows, rows past
            // it sliding prompt tiles; the prompt kernel batches both.
            let dense = if pos0 < window { (window - pos0).min(s.n_rows) } else { 0 };
            if dense > 0 {
                planner.dense(table, entries, s.row0, dense, pos0);
            }
            let rest = s.n_rows - dense;
            if rest == 0 {
                continue;
            }
            planner.sliding(table, entries, s.row0 + dense, rest, pos0 + dense, window);
        }
    }

    /// Plans the rows of the links of an MTP block that attend over the newest `window` cells
    /// of their sequences instead of the indexer's picks (#327): a row that sees no more than
    /// `window` cells reads them all, as a row alone ([`Group::plan_rows`]), a later one the
    /// range of its newest `window` cells. Links are rows of their own in every sequence: a
    /// segment of several rows is refused (a link reads no draft window).
    pub(crate) fn plan_windows(
        &self,
        planner: &mut B::Planner,
        segments: &[Segment],
        conductor: &[u32],
        stride: u32,
        window: u32,
    ) -> Result<(), ModelError> {
        for s in segments {
            if s.n_rows != 1 {
                return Err(invalid(format!(
                    "a link over a window of the newest cells has one row a sequence, not {}",
                    s.n_rows
                )));
            }
            let table = s.slot * stride;
            let pos = s.pos0 as u32;
            let need = (pos + 1).div_ceil(ENTRY_CELLS) as usize;
            let entries = &self.entries(conductor)[table as usize..table as usize + need];
            match window_start(pos, window) {
                0 => planner.window(table, entries, s.row0, 1, pos, None),
                first => {
                    let newest = first..pos + 1;
                    planner.sparse(table, entries, s.row0, pos, std::slice::from_ref(&newest))
                }
            }
        }
        Ok(())
    }

    /// The attention plans of a step of `n_rows` rows with `segments`
    /// ([`Group::plan_rows`]): one for each number of KV heads among the
    /// group's layers, with that number. `state_bytes` are the bytes of
    /// partial states the device reserved for a plan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plans(
        &self,
        config: B::PlanConfig,
        n_rows: u32,
        segments: &[Segment],
        trees: &[bool],
        tree_parents: &[i32],
        conductor: &[u32],
        stride: u32,
        state_bytes: u64,
    ) -> Result<GroupPlans<B>, ModelError> {
        let mut plans: GroupPlans<B> = Vec::new();
        for layer in &self.layers {
            if plans
                .iter()
                .any(|(heads, window, _)| *heads == layer.geo.kv_heads && *window == layer.window)
            {
                continue;
            }
            let mut planner = B::Planner::new(layer.geo, config, n_rows);
            self.plan_rows_with_window(
                &mut planner,
                segments,
                trees,
                tree_parents,
                conductor,
                stride,
                layer.window,
            );
            let plan = planner.finish();
            let state = plan.state_bytes(&layer.geo);
            if state > state_bytes {
                return Err(invalid(format!(
                    "the attention plan needs {state} bytes of partial states, {state_bytes} are \
                     reserved (a step of {n_rows} rows, {} KV heads, {} slots; segments (rows at \
                     cell, direct): {:?}; kinds {:?})",
                    layer.geo.kv_heads,
                    plan.state_slots(),
                    segments.iter().map(|s| (s.n_rows, s.pos0, s.direct)).collect::<Vec<_>>(),
                    segments
                        .iter()
                        .map(|s| {
                            let table = (s.slot * stride) as usize;
                            let need = (s.pos0 as u32 + s.n_rows).div_ceil(ENTRY_CELLS) as usize;
                            self.entries(conductor)[table..table + need]
                                .iter()
                                .map(|e| if e & PAGE_ENTRY != 0 { 'C' } else { 'E' })
                                .collect::<String>()
                        })
                        .collect::<Vec<_>>(),
                )));
            }
            plans.push((layer.geo.kv_heads, layer.window, plan));
        }
        Ok(plans)
    }

    /// Appends K and V of the rows `first..first + n` of a step to `layer`,
    /// except those of a `replay` (rows of the whole step, which read the
    /// cells their sequence has cached and write none): one launch per run of
    /// rows that write. `rows` are the plan's rows of the `n` rows, `k` and
    /// `v` their keys and values (`[row][kv head][head_dim]` f32 as the
    /// geometry says), `step_table` the step's page table and `pages` the start
    /// of the engine's pool of pages.
    ///
    /// # Safety
    ///
    /// As for [`AttentionKernels::append`], for the `n` rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn append(
        &self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        layer: &Layer,
        rows: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        step_table: DevicePtr,
        pages: DevicePtr,
        status: DevicePtr,
        replay: &[Range<u32>],
        first: u32,
        n: u32,
    ) -> Result<(), ModelError> {
        let geo = &layer.geo;
        let (tables, exact, pool) =
            (self.table(step_table), self.exact_pool(layer), pages.offset(layer.pool));
        let far = self.far_of(layer)?;
        let kv_row = u64::from(geo.kv_total) * u64::from(geo.head_dim) * 4;
        for run in writing_rows(replay, first, n) {
            let at = u64::from(run.start);
            // SAFETY: the run is inside the `n` rows, which the caller's
            // contract covers.
            unsafe {
                kernels.append(
                    stream,
                    geo,
                    rows.offset(at * std::mem::size_of::<AttnRow>() as u64),
                    run.end - run.start,
                    k.offset(at * kv_row),
                    v.offset(at * kv_row),
                    tables,
                    exact,
                    pool,
                    far,
                    self.far_map_of(layer),
                    status,
                )?;
            }
        }
        Ok(())
    }

    /// Saves the K and V rows of a step that verifies a draft tree in the
    /// group's kept buffer, at their row numbers, for the commit's accepted
    /// path. `layer` is one of the group's layers.
    pub(crate) unsafe fn save_tree_kv(
        &self,
        stream: &B::Stream,
        layer: &Layer,
        k: DevicePtr,
        v: DevicePtr,
        n_rows: u32,
    ) -> Result<(), ModelError> {
        let Some(tree) = &self.tree else { return Ok(()) };
        let Some(i) = self.index_of(layer).filter(|i| *i < tree.k.len()) else {
            return Ok(());
        };
        let n = n_rows.min(tree.rows);
        if n == 0 {
            return Ok(());
        }
        let bytes = u64::from(n) * tree.row_bytes[i];
        // SAFETY: the buffers hold `n_rows` rows of the layer's K and V, and the
        // saved buffer holds `tree.rows` rows of each layer on this device.
        unsafe {
            stream.copy(tree.buffer.ptr().offset(tree.k[i]), k, bytes as usize)?;
            stream.copy(tree.buffer.ptr().offset(tree.v[i]), v, bytes as usize)?;
        }
        Ok(())
    }

    /// Whether the group keeps K and V rows for a draft tree's commit.
    pub(crate) fn has_tree(&self) -> bool {
        self.tree.is_some()
    }

    /// Appends the accepted paths of draft trees at their canonical cells, from
    /// the K and V kept by [`Group::save_tree_kv`]: `windows` names each path's
    /// slot, canonical first cell and step rows.
    pub(crate) unsafe fn commit_tree_kv(
        &mut self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        windows: &[TreeCommit],
        step_table: DevicePtr,
        pages: DevicePtr,
        status: DevicePtr,
    ) -> Result<(), ModelError> {
        let total: u32 = windows.iter().map(|w| w.rows.len() as u32).sum();
        if self.tree.is_none() || total == 0 {
            return Ok(());
        }
        let tree = self.tree.as_mut().expect("tree buffer");
        if total > tree.rows {
            return Err(invalid(format!(
                "tree commit of {total} rows; the kept buffer holds {}",
                tree.rows
            )));
        }
        let rows_buf = tree.rows_host.as_mut_ptr();
        let mut offset = 0u32;
        // The rows the step already appended at their canonical cells (the
        // spine, where the source row and its path position agree) need no
        // append; the others go in runs of consecutive source rows.
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for w in windows {
            let row0 = w.rows.first().copied().unwrap_or(0);
            for t in 0..w.rows.len() as u32 {
                let row = ares_gpu::AttnRow {
                    table: w.slot * self.stride,
                    pos: w.position + t,
                    slot_base: 0,
                    n_slots: 1,
                };
                let at = ((offset + t) as usize) * 16;
                for (k, word) in
                    [row.table, row.pos, row.slot_base, row.n_slots].into_iter().enumerate()
                {
                    // SAFETY: `rows_buf` is the pinned buffer of `tree.rows` AttnRows, and
                    // `offset + t < total <= tree.rows`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            word.to_le_bytes().as_ptr(),
                            rows_buf.add(at + 4 * k),
                            4,
                        );
                    }
                }
            }
            let mut t = 0usize;
            while t < w.rows.len() {
                if w.rows[t] == row0 + t as u32 {
                    t += 1;
                    continue;
                }
                let start = t;
                let source = w.rows[t];
                t += 1;
                while t < w.rows.len()
                    && w.rows[t] != row0 + t as u32
                    && w.rows[t] == w.rows[t - 1] + 1
                {
                    t += 1;
                }
                runs.push((offset + start as u32, source, (t - start) as u32));
            }
            offset += w.rows.len() as u32;
        }
        {
            let tree = self.tree.as_ref().expect("tree buffer");
            // SAFETY: both buffers hold `total` AttnRows; the copy runs before the
            // append kernels on the same stream.
            unsafe {
                stream.copy_from_host(
                    tree.rows_dev.ptr(),
                    rows_buf.cast_const(),
                    total as usize * 16,
                )?;
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let tree = self.tree.as_ref().expect("tree buffer");
            let (tables, exact, pool) =
                (self.table(step_table), self.exact_pool(layer), pages.offset(layer.pool));
            let far = self.far_of(layer)?;
            let map = self.far_map_of(layer);
            for &(row_offset, src_row, rows) in &runs {
                let at = u64::from(src_row) * tree.row_bytes[i];
                let rows_ptr = tree.rows_dev.ptr().offset(u64::from(row_offset) * 16);
                let k = tree.buffer.ptr().offset(tree.k[i] + at);
                let v = tree.buffer.ptr().offset(tree.v[i] + at);
                // SAFETY: `src_row..src_row + rows` lies in the rows saved by the step
                // before, and the destination cells lie in the canonical cells of the
                // window's sequence.
                unsafe {
                    kernels.append(
                        stream, &layer.geo, rows_ptr, rows, k, v, tables, exact, pool, far, map,
                        status,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The attention of the rows of `plan` over the cells of `layer`, from the
    /// queries `q` into `out` (gated by `gate` where the model has one), with
    /// `scratch` for the partial states. `far` is where the kernels read the
    /// layer's far entries when not in the far pool: a copy of its first slots
    /// in VRAM.
    ///
    /// # Safety
    ///
    /// As for [`AttentionKernels::attend`]: the tables hold the entries the
    /// plan names and the pools the pages those entries name.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn attend(
        &self,
        kernels: &B::AttentionKernels,
        stream: &B::Stream,
        layer: &Layer,
        plan: &B::PlanBuffers,
        step_table: DevicePtr,
        pages: DevicePtr,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        out: DevicePtr,
        scratch: DevicePtr,
        scale: f32,
        far: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        // A copy of the far slots in VRAM is read whole; else the far blocks' copies where the
        // map names them, the far pool where it names none.
        let (far_pool, copies) = match far {
            Some(far) => (far, None),
            None => (
                self.far_of(layer)?,
                self.copies
                    .as_ref()
                    .filter(|_| !far_copies_paused())
                    .zip(self.index_of(layer))
                    .map(|(c, i)| *c.layer(i)),
            ),
        };
        let buffers = AttendBuffers {
            tables: self.table(step_table),
            exact_pool: self.exact_pool(layer),
            converted_pool: pages.offset(layer.pool),
            far_pool,
            far_in_host: far.is_none(),
            far_map: copies.map_or(DevicePtr::NULL, |c| c.map),
            far_blocks: copies.map_or(DevicePtr::NULL, |c| c.blocks),
            q,
            gate,
            out,
            scratch,
        };
        // SAFETY: the caller's contract.
        unsafe { kernels.attend(stream, &layer.geo, plan, &buffers, scale)? };
        Ok(())
    }

    /// Copies the entries of `page` in the group's layers to `dst` on the
    /// host, in the form the group holds them in. Returns the bytes and
    /// whether they are exact entries.
    ///
    /// # Safety
    ///
    /// `dst` must hold `room` bytes, which the caller reads only after it has
    /// waited for the stream.
    pub(crate) unsafe fn page_out(
        &self,
        stream: &B::Stream,
        pages: DevicePtr,
        page: u32,
        dst: *mut u8,
        room: usize,
    ) -> Result<(usize, bool), ModelError> {
        let (slot, exact_pool) = (self.exact_slot(page), self.exact());
        let mut at = 0usize;
        for (i, layer) in self.layers.iter().enumerate() {
            let (src, bytes, far) = match slot {
                Some(slot) => {
                    let entry = layer.geo.exact_entry_bytes();
                    (
                        exact_pool.offset(layer.exact + u64::from(slot) * entry),
                        entry as usize,
                        false,
                    )
                }
                None => {
                    let (src, far) = self.converted_place(i, pages, page);
                    (src, layer.geo.converted_entry_bytes() as usize, far)
                }
            };
            if at + bytes > room {
                return Err(invalid("a page in transit has less room than its entries"));
            }
            // SAFETY: the entry is in the layer's pool (the page and the slot
            // are below the pools' sizes; a far one is locked while the page
            // is in use) and `dst` has room for it (checked above); the caller
            // waits for the stream before it reads.
            unsafe {
                if far {
                    stream.copy_any_to_host(dst.add(at), src, bytes)?;
                } else {
                    stream.copy_to_host(dst.add(at), src, bytes)?;
                }
            }
            at += bytes;
        }
        Ok((at, slot.is_some()))
    }

    /// Copies the entries of `page` in the group's layers from `src` on the
    /// host, which holds them as exact entries (`exact`) or as converted ones.
    /// An exact page that is not to `keep` its form is converted at once; a
    /// `tail` of the prefix cache keeps it, and is not taken for a full page.
    /// Returns the bytes read. Runs between steps: conversions that it needs
    /// are waited for.
    ///
    /// # Safety
    ///
    /// `src` must hold `len` bytes, which stay as they are until the caller
    /// has waited for the stream.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn page_in(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pages: DevicePtr,
        status: DevicePtr,
        page: u32,
        src: *const u8,
        len: usize,
        exact: bool,
        keep: bool,
        tail: bool,
    ) -> Result<usize, ModelError> {
        let slot = if exact {
            let (slot, jobs) = self.adopt_exact(page, tail)?;
            self.convert_now(kernels, stream, pages, status, &jobs)?;
            Some(slot)
        } else {
            // Whatever the group kept for the page's number belongs to a page
            // that is gone.
            self.release([page]);
            None
        };
        let exact_pool = self.exact();
        let mut at = 0usize;
        for (i, layer) in self.layers.iter().enumerate() {
            let (dst, bytes, far) = match slot {
                Some(slot) => {
                    let entry = layer.geo.exact_entry_bytes();
                    (
                        exact_pool.offset(layer.exact + u64::from(slot) * entry),
                        entry as usize,
                        false,
                    )
                }
                None => {
                    let (dst, far) = self.converted_place(i, pages, page);
                    (dst, layer.geo.converted_entry_bytes() as usize, far)
                }
            };
            if at + bytes > len {
                return Err(invalid("a page in transit is shorter than its entries"));
            }
            // SAFETY: as in `page_out`, the other way; `src` holds `len` bytes
            // and stays as it is until the caller has waited for the stream.
            unsafe {
                if far {
                    stream.copy_any_from_host(dst, src.add(at), bytes)?;
                } else {
                    stream.copy_from_host(dst, src.add(at), bytes)?;
                }
            }
            at += bytes;
        }
        if slot.is_none() {
            self.forget_far(kernels, stream, page)?;
        }
        if exact && !keep && !tail {
            let jobs = self.convert_page(page);
            self.convert_now(kernels, stream, pages, status, &jobs)?;
        }
        Ok(at)
    }

    /// Runs conversions that a page on its way in made necessary, and waits
    /// for them: the group's list of jobs on the device is written once per
    /// step otherwise, and a transfer is no step.
    fn convert_now(
        &mut self,
        kernels: Option<&B::AttentionKernels>,
        stream: &B::Stream,
        pages: DevicePtr,
        status: DevicePtr,
        jobs: &[Convert],
    ) -> Result<(), ModelError> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.convert(kernels, stream, pages, status, jobs, 0)?;
        Ok(stream.synchronize()?)
    }

    /// Puts `jobs` on the device, in region `region` (0 or 1), and returns
    /// where. The stream orders the copy in front of its kernels.
    fn upload(
        &mut self,
        stream: &B::Stream,
        jobs: &[Convert],
        region: usize,
    ) -> Result<DevicePtr, ModelError> {
        self.wait_sent(1 + region)?;
        let slots = self.jobs.as_mut().ok_or_else(|| invalid("no conversion jobs"))?;
        if jobs.len() > slots.room {
            return Err(invalid(format!(
                "{} conversions in one step; the group has room for {}",
                jobs.len(),
                slots.room
            )));
        }
        let at = region * slots.room * 8;
        let near = self.far.as_ref().map(|far| far.near);
        for (i, job) in jobs.iter().enumerate() {
            let word = at + i * 8;
            let to = converted_entry(near, job.page) & !PAGE_ENTRY;
            slots.host[word..word + 4].copy_from_slice(&job.exact.to_le_bytes());
            slots.host[word + 4..word + 8].copy_from_slice(&to.to_le_bytes());
        }
        // SAFETY: both buffers hold `room` jobs per region; the pinned one is
        // not written again before the step has run.
        unsafe {
            stream.copy_from_host(
                slots.device.ptr().offset(at as u64),
                slots.host.as_ptr().add(at),
                jobs.len() * 8,
            )?;
        }
        let at = slots.device.ptr().offset(at as u64);
        self.sent[1 + region].record(stream)?;
        self.sending[1 + region] = true;
        Ok(at)
    }

    /// Waits until the device has read pinned buffer `which` (0: the stage of
    /// the table, 1 and 2: the regions of the jobs) since it was last sent.
    fn wait_sent(&mut self, which: usize) -> Result<(), ModelError> {
        if std::mem::take(&mut self.sending[which]) {
            self.sent[which].synchronize()?;
        }
        Ok(())
    }
}

/// Brings a group's `table` on the device up to date: for each run of tiles of a sequence's
/// slot, the entries `entry` gives that differ from the mirror of the table, staged and sent.
/// `sent` is the event behind the last copy from the stage, and whether it is on its way.
fn write_table<B: Gpu>(
    stream: &B::Stream,
    table: DevicePtr,
    (mirror, stage, stride): (&mut [u32], Option<&mut B::PinnedBuffer>, u32),
    (sent, sending): (&mut B::Event, &mut bool),
    runs: impl Iterator<Item = (u32, Range<u32>)>,
    entry: impl Fn(u32, u32) -> u32,
) -> Result<(), ModelError> {
    if std::mem::take(sending) {
        sent.synchronize()?;
    }
    let Some(stage) = stage else { return Ok(()) };
    let mut used = 0usize;
    for (slot, tiles) in runs {
        let base = (slot * stride) as usize;
        let (mut tile, end) = (tiles.start, tiles.end);
        while tile < end {
            if mirror[base + tile as usize] == entry(slot, tile) {
                tile += 1;
                continue;
            }
            // A run of entries that differ is written with one copy.
            let first = tile;
            while tile < end && mirror[base + tile as usize] != entry(slot, tile) {
                let value = entry(slot, tile);
                mirror[base + tile as usize] = value;
                let at = used * 4;
                stage[at..at + 4].copy_from_slice(&value.to_le_bytes());
                used += 1;
                tile += 1;
            }
            let n = (tile - first) as usize;
            // SAFETY: the run is `n` entries of the sequence's row of the
            // table, which holds `stride` entries per slot, and the staged
            // words are in the pinned buffer, which is not written again
            // before the step has run.
            unsafe {
                stream.copy_from_host(
                    table.offset((base as u64 + u64::from(first)) * 4),
                    stage.as_ptr().add((used - n) * 4),
                    n * 4,
                )?;
            }
        }
    }
    if used > 0 {
        sent.record(stream)?;
        *sending = true;
    }
    Ok(())
}

/// The most rows of a draft window of a group whose K and V are in these
/// formats, when the formats bound them (`forms::window_limit`).
pub fn draft_window_limit(k: CacheFormat, v: CacheFormat) -> Option<u32> {
    has_exact(k, v).then(|| window_limit(newest_cells(k, v)))
}

fn exhausted(e: Exhausted) -> ModelError {
    invalid(format!(
        "{e}: the exact entries of the K/V formats with a tile mean are sized for the sequences \
         the engine runs at once"
    ))
}

#[cfg(test)]
mod tests;
