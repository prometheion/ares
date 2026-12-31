//! The plan of a step's attention: which workgroups run, and what each reads.
//!
//! The host owns the page tables, so it knows for every row which entries are
//! exact and which converted, and it cuts the work into **items** accordingly.
//! An item is one workgroup of the attention kernel:
//!
//! - some rows of one sequence (the query heads of one KV head of these rows
//!   are the vectors of the product: `rows * q_per_kv` of them, at most 8 or 16
//!   by [`AttnShape`]),
//! - a list of ranges of cells (one range for dense attention),
//! - all of them in entries of one kind, exact or converted, so that a piece has
//!   one domain (rotated or not) and its formats are known to the kernel.
//!
//! A row covered by one item is finished by it (`FINAL`: the output with the
//! gate applied); a row covered by several gets a partial state (the log2 of the
//! sum of the exponentials and the weighted V, in the original domain) per item
//! in a state slot, and the merge kernel combines them. That is the composability
//! of the reference: pieces are independent, any cut of the cells is valid, and a
//! piece can be read by several rows at once: the rows of one window do, and so do
//! the rows of several sequences over a prefix of entries they have in common
//! ([`PlanConfig::min_shared_cells`]), where that is cheaper than each on its own.
//!
//! The data (items, rows, ranges, row lists) is the plan of `ares_cuda`, byte for byte
//! ([`Plan::write`]); what differs is the shapes the planner cuts for: the kernels here
//! hold up to 16 vectors in an item, where CUDA's go up to 64.

use std::ops::Range;

use super::{AttnRow, CacheGeometry, ENTRY_CELLS};

pub const ITEM_CONVERTED: u32 = 1;
pub const ITEM_CAUSAL: u32 = 2;
pub const ITEM_FINAL: u32 = 4;
const CONVERTED_BIT: u32 = 0x8000_0000;

/// One block of work, as the kernels read it (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnItem {
    /// Index of the first entry of the sequence's table in the table array.
    pub table: u32,
    /// Index in the row-id list of the item's first row.
    pub row0: u32,
    pub n_rows: u32,
    /// The KV head among those in the pools.
    pub kv_head: u32,
    /// Index in the range array of the item's `(start, end, cells before)` triples.
    pub ranges_off: u32,
    pub n_ranges: u32,
    /// Cells in all of the ranges.
    pub total: u32,
    pub flags: u32,
    /// Which piece of its rows the item is.
    pub slot: u32,
    /// One more than the tile whose entry the item takes from `swap_entry`
    /// instead of the table; 0 for none.
    pub swap_tile: u32,
    pub swap_entry: u32,
    /// For an item with `ITEM_SLIDING`: the newest cells each row reads.
    pub window: u32,
}

impl AttnItem {
    pub fn to_bytes(items: &[AttnItem]) -> Vec<u8> {
        items
            .iter()
            .flat_map(|i| {
                [
                    i.table,
                    i.row0,
                    i.n_rows,
                    i.kv_head,
                    i.ranges_off,
                    i.n_ranges,
                    i.total,
                    i.flags,
                    i.slot,
                    i.swap_tile,
                    i.swap_entry,
                    i.window,
                ]
            })
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// The compiled shapes of the attention kernel: its capacity in vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttnShape {
    /// Up to 8 vectors (one row of a decode step of a model with up to 8 query heads per KV
    /// head). Its shared memory fits the 16 KiB every Vulkan device has.
    Vec8,
    /// Up to 16 vectors, for devices with 28 KiB of shared memory (every desktop GPU of the
    /// last years).
    Vec16,
}

impl AttnShape {
    pub const ALL: [AttnShape; 2] = [AttnShape::Vec8, AttnShape::Vec16];

    pub const fn max_vecs(self) -> u32 {
        match self {
            AttnShape::Vec8 => 8,
            AttnShape::Vec16 => 16,
        }
    }

    /// The smallest shape that holds `vecs` vectors.
    pub fn for_vecs(vecs: u32) -> AttnShape {
        AttnShape::ALL
            .into_iter()
            .find(|s| vecs <= s.max_vecs())
            .expect("at most 16 vectors per item")
    }

    /// Bytes of shared memory a workgroup of this shape uses for a head size: the layout of
    /// `shaders/attn_item.glsl` (queries, weights of a chunk, row addresses, exchanges).
    pub const fn shared_bytes(self, head_dim: u32) -> u32 {
        let nv = self.max_vecs();
        nv * head_dim * 4 + 128 * nv * 4 + 2 * 128 * 8 + 2 * 4 * nv * 4 + 3 * nv * 4
    }

    /// The name of the compiled kernel (`build.rs` makes them).
    pub fn kernel_name(self, head_dim: u32) -> String {
        format!("attn_item_d{head_dim}_v{}", self.max_vecs())
    }
}

/// How the planner cuts the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanConfig {
    /// Workgroups to aim for in a launch; a decode step is cut into pieces until there are
    /// about this many (two to four per multiprocessor, see
    /// [`AttentionKernels::plan_config`](super::AttentionKernels::plan_config)).
    pub target_blocks: u32,
    /// The fewest cells a piece of a range list is cut into.
    pub min_piece_cells: u32,
    /// The most pieces a row is cut into: bounds the state scratch.
    pub max_pieces: u32,
    /// The fewest cells of a prefix that several sequences share for which their rows
    /// read it together as one item.
    pub min_shared_cells: u32,
    /// The most vectors of an item: the capacity of the largest kernel the device can run.
    pub max_vectors: u32,
}

impl PlanConfig {
    /// A configuration for a device that runs `blocks` workgroups at once and whose kernels
    /// hold `max_vectors` (8 or 16) vectors.
    pub fn new(blocks: u32, max_vectors: u32) -> Self {
        Self {
            target_blocks: blocks,
            min_piece_cells: 256,
            max_pieces: 64,
            min_shared_cells: 512,
            max_vectors,
        }
    }

    /// The rows of a tile of a window with more vectors than an item holds.
    fn tile_rows(&self, q_per_kv: u32) -> u64 {
        u64::from((self.max_vectors / q_per_kv.max(1)).max(1))
    }

    /// The most state slots ([`Plan::state_slots`]) a plan of [`Planner::finish`] takes for
    /// `kv_heads` KV heads of `q_per_kv` query heads each, in steps of at most `rows` rows
    /// of at most `sequences` sequences, of which at most `alone` rows are planned as alone
    /// ([`Planner::window`]: a generated row, the rows of draft windows). `mean` says that
    /// the formats keep exact and converted entries (a tile mean): a piece is of one kind,
    /// and a row reads the exact first tile, converted tiles and the exact newest ones (three
    /// runs of kinds instead of one).
    ///
    /// A row with more than one piece takes a slot per piece. A tile of `n` rows (at most
    /// `per`: the rows whose vectors fit an item) with `p` pieces takes `n * p` slots. The
    /// tiles share the budget (`target_blocks` over the heads) in proportion to their cells,
    /// and each has at least one piece and one more for every run of a kind of entry: so
    /// `per` times the budget and two pieces (with a tile mean four) a row. Dense tiles end at
    /// 128-cell entry boundaries, which can add one tile for each boundary a window crosses;
    /// the factor two above counts it. The prefix that
    /// several sequences read together adds as much again for the rows that read it. A row
    /// alone has the budget (at most `max_pieces`) and one piece more for every run. (This is
    /// CUDA's bound for the narrower items of this backend: CUDA's tiles of a prompt hold 128
    /// vectors.) Checked against random steps
    /// (`bound_tests::the_state_slots_stay_in_their_bound`).
    pub fn state_slots_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        _sequences: u32,
        mean: bool,
    ) -> u64 {
        let budget = u64::from((self.target_blocks / kv_heads.max(1)).max(1));
        let per = self.tile_rows(q_per_kv).min(u64::from(rows.max(1)));
        let runs = if mean { 3 } else { 1 };
        let together = 2 * (per * budget + u64::from(rows) * (1 + runs));
        let alone_pieces = budget.min(u64::from(self.max_pieces)) + runs;
        together + u64::from(alone) * alone_pieces
    }

    /// The most state slots one row takes in a plan of [`Planner::finish`] when no sequence
    /// is longer than `cells` cells: a piece is of whole entries ([`ENTRY_CELLS`]), and a
    /// row whose sequence reads a prefix with others has the pieces of the prefix and those
    /// of its own cells, which may cut an entry between them. Checked against random steps
    /// (`bound_tests::the_state_slots_stay_in_their_bound`).
    pub fn row_slots_bound(cells: u32) -> u64 {
        u64::from(cells.div_ceil(ENTRY_CELLS)) + 1
    }

    /// The most bytes ([`Plan::layout`]) a plan of [`Planner::finish`] of dense rows and
    /// windows (no lists of ranges) takes, for `kv_heads` KV heads of `q_per_kv` query
    /// heads each, in steps of at most `rows` rows of at most `sequences` sequences, of
    /// which at most `alone` rows are planned as alone; `mean` as for
    /// [`PlanConfig::state_slots_bound`]. A buffer of this size holds every such plan, so
    /// a step never needs memory of its own for one.
    ///
    /// An item is a piece for one KV head (48 bytes), and a piece is one range of whole
    /// entries (12 bytes). A sequence gives the planner at most two windows a step (its
    /// rows that read together and its rows alone). The rows that are not alone are cut
    /// into tiles of `per` rows, those of a shared prefix into chunks as wide: per window at
    /// most one more than the rows over a tile's rows, and dense tiles end at 128-cell entry
    /// boundaries, so a window takes at most one more tile for every boundary it crosses. The
    /// tiles and chunks share the budget
    /// in proportion to their cells, and each has at least one piece and one more for every
    /// run of a kind of entry; a tile of rows alone has the budget (at most `max_pieces`) and
    /// the runs. A row takes 16 bytes and at most 8 in the lists of rows, and each of the
    /// four arrays is padded to 16 bytes. Checked against random steps
    /// (`bound_tests::the_state_slots_stay_in_their_bound`).
    pub fn plan_bytes_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64 {
        let budget = u64::from((self.target_blocks / kv_heads.max(1)).max(1));
        let per = self.tile_rows(q_per_kv);
        let runs = if mean { 3 } else { 1 };
        let (rows, windows) = (u64::from(rows), 2 * u64::from(sequences));
        let tiles = 2 * (rows.div_ceil(per) + windows);
        let alone_pieces = budget.min(u64::from(self.max_pieces)) + runs;
        let pieces = budget + tiles * (1 + runs) + u64::from(alone) * alone_pieces;
        pieces * (48 * u64::from(kv_heads.max(1)) + 12) + rows * (16 + 8) + 4 * 16
    }
}

/// A window of consecutive rows of one sequence that attend causally: row `i`
/// is the cell `pos0 + i` and sees the cells `0..=pos0 + i`.
#[derive(Debug)]
struct Dense {
    table: u32,
    entries: Vec<u32>,
    kinds: Vec<bool>,
    first_row: u32,
    n_rows: u32,
    pos0: u32,
    /// Planned row by row as each row alone would be ([`Planner::window`]).
    alone: bool,
    /// The tile and the entry the rows read it from instead of the table's.
    swap: Option<(u32, u32)>,
}

/// One row that sees a list of ranges of cells.
#[derive(Debug)]
struct Sparse {
    table: u32,
    kinds: Vec<bool>,
    row: u32,
    pos: u32,
    ranges: Vec<Range<u32>>,
    /// Planned as the row alone would be ([`Planner::sparse_alone`], [`Planner::tree_row`]).
    alone: bool,
    /// A row of a draft tree ([`Planner::tree_row`]): cells that run on from the first are cut as
    /// a dense row alone is.
    tree: bool,
    /// The tile and the entry the row reads it from instead of the table's.
    swap: Option<(u32, u32)>,
}

/// A piece: cells in entries of one kind, as ranges.
struct Piece {
    converted: bool,
    ranges: Vec<Range<u32>>,
}

/// Dense windows that read their common prefix together.
struct Share {
    /// Indices of the windows.
    members: Vec<usize>,
    /// The rows of all members.
    rows: Vec<u32>,
    /// Cells of the common prefix: whole entries, all before every member's first row.
    cells: u32,
}

/// The finished plan of a step.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// All items, grouped by shape (heaviest first within a group).
    pub items: Vec<AttnItem>,
    /// Per launch: the shape and the range of `items`. The shape of up to 8 vectors has
    /// two launches, one per kind of entry (converted, then exact), where the kinds run
    /// on different kernels.
    pub groups: Vec<(AttnShape, Range<usize>)>,
    /// The ranges of cells of the items, three words each, as the host planned them.
    pub ranges: Vec<u32>,
    /// The words of ranges that a kernel writes and the host does not know, in place of `ranges`
    /// (an indexer's selection): the plan keeps room for them and sends nothing.
    pub device_ranges: usize,
    pub rows: Vec<AttnRow>,
    pub row_ids: Vec<u32>,
    /// State slots used (each is `q_heads_on_device * (head_dim + 1)` floats).
    pub state_slots: u32,
    /// Whether any row has more than one piece, so that the merge kernel runs.
    pub needs_merge: bool,
}

impl Plan {
    /// Bytes of state scratch the plan needs: partial outputs and their log sums.
    pub fn state_bytes(&self, geo: &CacheGeometry) -> u64 {
        let hq = u64::from(geo.kv_heads * geo.q_per_kv);
        u64::from(self.state_slots) * hq * (u64::from(geo.head_dim) + 1) * 4
    }
}

#[derive(Debug)]
pub struct Planner {
    geo: CacheGeometry,
    cfg: PlanConfig,
    dense: Vec<Dense>,
    sparse: Vec<Sparse>,
    n_rows: u32,
}

impl Planner {
    /// A planner for a step of `n_rows` rows.
    ///
    /// # Panics
    ///
    /// If the query heads of one KV head (`geo.q_per_kv`) are more than the vectors an item
    /// holds (`cfg.max_vectors`).
    pub fn new(geo: CacheGeometry, cfg: PlanConfig, n_rows: u32) -> Self {
        assert!(
            geo.q_per_kv <= cfg.max_vectors,
            "{} query heads per KV head are more than the {} vectors an item holds",
            geo.q_per_kv,
            cfg.max_vectors
        );
        Self { geo, cfg, dense: Vec::new(), sparse: Vec::new(), n_rows }
    }

    fn kinds(entries: &[u32]) -> Vec<bool> {
        entries.iter().map(|e| e & CONVERTED_BIT != 0).collect()
    }

    /// Rows `first_row..first_row + n_rows` of the step are consecutive cells of a
    /// sequence, starting at `pos0`; each sees everything before it and itself.
    /// `entries` is the host copy of the sequence's table, which is at `table`
    /// in the device array, and covers the cells up to the last row.
    pub fn dense(&mut self, table: u32, entries: &[u32], first_row: u32, n_rows: u32, pos0: u32) {
        let need = (pos0 + n_rows).div_ceil(ENTRY_CELLS) as usize;
        assert!(
            entries.len() >= need,
            "the table has {} entries, {need} are needed",
            entries.len()
        );
        self.dense.push(Dense {
            table,
            entries: entries[..need].to_vec(),
            kinds: Self::kinds(entries),
            first_row,
            n_rows,
            pos0,
            alone: false,
            swap: None,
        });
    }

    /// As [`Planner::dense`], for rows whose results must not depend on what
    /// else the step holds (the rows of a draft window, a row that is
    /// generated without drafts): every row gets the pieces it has as the only
    /// row of a step, and so the same bits (a vector's arithmetic in the kernel
    /// does not depend on the other vectors of its item). The window reads
    /// nothing together with other sequences. Rows whose pieces are the same
    /// share their items, so the cells are still read once per window where
    /// the vectors fit.
    ///
    /// `swap` names one tile and the entry these rows read it from instead of
    /// the table's: a tile that the rows before this window still read in
    /// another form (a tile that is converted for the rows from some position
    /// on, while the table has it as the rows before that position read it).
    pub fn window(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        swap: Option<(u32, u32)>,
    ) {
        let need = (pos0 + n_rows).div_ceil(ENTRY_CELLS) as usize;
        assert!(
            entries.len() >= need,
            "the table has {} entries, {need} are needed",
            entries.len()
        );
        let mut entries = entries[..need].to_vec();
        if let Some((tile, entry)) = swap {
            assert!((tile as usize) < need, "tile {tile} is past the window's cells");
            entries[tile as usize] = entry;
        }
        self.dense.push(Dense {
            table,
            kinds: Self::kinds(&entries),
            entries,
            first_row,
            n_rows,
            pos0,
            alone: true,
            swap,
        });
    }

    /// Consecutive rows of a sliding-window layer, each seeing its newest `window` cells up to
    /// its own position. This backend's kernel holds one row of a model with 16 query heads a
    /// KV head (Muse Glimmer) at most, so its rows are planned one by one as sparse rows.
    pub fn sliding(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        window: u32,
    ) {
        for i in 0..n_rows {
            let pos = pos0 + i;
            let first = (pos + 1).saturating_sub(window);
            self.sparse(
                table,
                entries,
                first_row + i,
                pos,
                std::slice::from_ref(&(first..pos + 1)),
            );
        }
    }

    /// Row `row` of the step is the cell `pos` of a sequence and sees the cells in
    /// `ranges` (sorted, disjoint) and nothing else.
    pub fn sparse(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[Range<u32>],
    ) {
        self.sparse.push(Sparse {
            table,
            kinds: Self::kinds(entries),
            row,
            pos,
            ranges: ranges.to_vec(),
            alone: false,
            tree: false,
            swap: None,
        });
    }

    /// As [`Planner::sparse`], for a row whose results must not depend on what else the step
    /// holds (a decode row, a row of a draft window; the rows of a link of an MTP block are not, a
    /// draft that differs by a bit costs no more than its acceptance): it gets the pieces it
    /// has as the only row of a step, so the same bits. `swap` names one tile and the entry the
    /// row reads it from instead of the table's, as in [`Planner::window`].
    pub fn sparse_alone(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[Range<u32>],
        swap: Option<(u32, u32)>,
    ) {
        let mut kinds = Self::kinds(entries);
        if let Some((tile, entry)) = swap {
            assert!((tile as usize) < kinds.len(), "tile {tile} is past the row's cells");
            kinds[tile as usize] = entry & CONVERTED_BIT != 0;
        }
        self.sparse.push(Sparse {
            table,
            kinds,
            row,
            pos,
            ranges: ranges.to_vec(),
            alone: true,
            tree: false,
            swap,
        });
    }

    /// A row of a draft tree that must have the bits it has alone in a step: the row at cell
    /// `pos` that sees `ranges` (the canonical cells before its window, then the cell of each
    /// of its ancestors and its own, root first) is the row alone at the position of its depth,
    /// whose cells are the same number from 0 on. It is cut into the pieces of that row alone
    /// (`Planner::tree_pieces`). `swap` names one tile and the entry the row reads it from
    /// instead of the table's, as in [`Planner::window`].
    pub fn tree_row(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[Range<u32>],
        swap: Option<(u32, u32)>,
    ) {
        let need = (pos + 1).div_ceil(ENTRY_CELLS) as usize;
        assert!(
            entries.len() >= need,
            "the table has {} entries, {need} are needed",
            entries.len()
        );
        // The row reads the swapped tile from its entry, so its pieces are cut by that entry's
        // kind, as a window's rows are.
        let mut kinds = Self::kinds(entries);
        if let Some((tile, entry)) = swap {
            assert!((tile as usize) < kinds.len(), "tile {tile} is past the row's cells");
            kinds[tile as usize] = entry & CONVERTED_BIT != 0;
        }
        self.sparse.push(Sparse {
            table,
            kinds,
            row,
            pos,
            ranges: ranges.to_vec(),
            alone: true,
            tree: true,
            swap,
        });
    }

    fn pieces_of_entries(kinds: &[bool], cells: Range<u32>, pieces_wanted: u32) -> Vec<Piece> {
        // Runs of entries of one kind inside the cell range, cut into pieces of whole
        // entries; the pieces share `pieces_wanted` in proportion to their length.
        let n_entries = cells.end.div_ceil(ENTRY_CELLS);
        let first = cells.start / ENTRY_CELLS;
        let mut runs: Vec<(bool, u32, u32)> = Vec::new();
        for e in first..n_entries {
            let kind = kinds[e as usize];
            match runs.last_mut() {
                Some(run) if run.0 == kind => run.2 = e + 1,
                _ => runs.push((kind, e, e + 1)),
            }
        }
        let total_entries = n_entries - first;
        let mut out = Vec::new();
        for (converted, e0, e1) in runs {
            let n = e1 - e0;
            let want = ((u64::from(pieces_wanted) * u64::from(n) + u64::from(total_entries) / 2)
                / u64::from(total_entries))
            .clamp(1, u64::from(n)) as u32;
            // `want` pieces of whole entries, the lengths differing by at most one entry.
            let (base, extra) = (n / want, n % want);
            let mut e = e0;
            for i in 0..want {
                let next = e + base + u32::from(i < extra);
                let start = (e * ENTRY_CELLS).max(cells.start);
                let end = (next * ENTRY_CELLS).min(cells.end);
                out.push(Piece { converted, ranges: std::iter::once(start..end).collect() });
                e = next;
            }
        }
        out
    }

    /// The pieces of a row of a draft tree that sees `ranges`: the pieces of the row alone at
    /// the position of its depth (`pieces_of_entries` over the cells `0..n`, `n` the cells the
    /// tree row sees), with the `j`-th of those cells read from the `j`-th cell of `ranges`.
    /// A shader walks an item's cells in the order of its ranges, in chunks counted from the
    /// item's first cell, so the tree row reads the same values in the same chunks and merges
    /// the same partial states as the row alone: its bits. The cells past the canonical ones
    /// are the window's own, in exact entries for both, so the kinds agree.
    fn tree_pieces(kinds: &[bool], ranges: &[Range<u32>], pieces_wanted: u32) -> Vec<Piece> {
        let total: u32 = ranges.iter().map(|r| r.end - r.start).sum();
        // `ranges` cut at the `j`-th cell: the cells `from..to` of the list.
        let cells = |from: u32, to: u32| -> Vec<Range<u32>> {
            let mut out: Vec<Range<u32>> = Vec::new();
            let mut before = 0;
            for r in ranges {
                let len = r.end - r.start;
                let (a, b) = (from.max(before), to.min(before + len));
                if a < b {
                    let cell = r.start + (a - before)..r.start + (b - before);
                    match out.last_mut() {
                        Some(last) if last.end == cell.start => last.end = cell.end,
                        _ => out.push(cell),
                    }
                }
                before += len;
            }
            out
        };
        Self::pieces_of_entries(kinds, 0..total, pieces_wanted)
            .into_iter()
            .map(|piece| {
                let ranges: Vec<Range<u32>> =
                    piece.ranges.iter().flat_map(|r| cells(r.start, r.end)).collect();
                debug_assert!(
                    ranges
                        .iter()
                        .flat_map(|r| r.clone())
                        .all(|cell| kinds[(cell / ENTRY_CELLS) as usize] == piece.converted),
                    "a tree row reads a cell of another kind than its row alone"
                );
                Piece { converted: piece.converted, ranges }
            })
            .collect()
    }

    fn pieces_of_ranges(
        kinds: &[bool],
        ranges: &[Range<u32>],
        pieces_wanted: u32,
        min_cells: u32,
    ) -> Vec<Piece> {
        // Cut at entry boundaries (the kind can change there), then group runs of
        // one kind into pieces of about total / pieces_wanted cells.
        let total: u32 = ranges.iter().map(|r| r.end - r.start).sum();
        let target = total.div_ceil(pieces_wanted.max(1)).max(min_cells);
        let mut out: Vec<Piece> = Vec::new();
        let mut cells_in_piece = 0;
        for r in ranges {
            let mut at = r.start;
            while at < r.end {
                let entry_end = (at / ENTRY_CELLS + 1) * ENTRY_CELLS;
                let end = entry_end.min(r.end);
                let converted = kinds[(at / ENTRY_CELLS) as usize];
                let open = matches!(out.last(), Some(p) if p.converted == converted)
                    && cells_in_piece < target;
                if !open {
                    out.push(Piece { converted, ranges: Vec::new() });
                    cells_in_piece = 0;
                }
                let piece = out.last_mut().unwrap();
                match piece.ranges.last_mut() {
                    Some(last) if last.end == at => last.end = end,
                    _ => piece.ranges.push(at..end),
                }
                cells_in_piece += end - at;
                at = end;
            }
        }
        out
    }

    /// The groups of dense windows that read a common prefix together. A window joins the
    /// group it shares the most entries with. A group reads its prefix together if that
    /// takes fewer tiles than reading it apart: a tile reads the cells once whatever its
    /// number of vectors (the kernel waits for memory, not for the products), so the tiles
    /// are what is counted.
    fn shared_prefixes(&self, g: u32) -> Vec<Share> {
        let max_vecs = self.cfg.max_vectors;
        let min_entries = self.cfg.min_shared_cells.div_ceil(ENTRY_CELLS).max(1);
        let mut groups: Vec<(Vec<usize>, u32)> = Vec::new();
        for (i, d) in self.dense.iter().enumerate() {
            // A window whose rows are planned as alone shares nothing.
            if d.alone {
                continue;
            }
            // Only entries that end before the window's first row can be shared: every row
            // of the item sees all of its cells.
            let own = d.pos0 / ENTRY_CELLS;
            let mut best: Option<(usize, u32, u64)> = None;
            for (gi, (members, shared)) in groups.iter().enumerate() {
                let first = &self.dense[members[0]];
                let common =
                    first.entries.iter().zip(&d.entries).take_while(|(a, b)| a == b).count() as u32;
                let common = common.min(*shared).min(own);
                let n = members.len() as u64;
                // cells read once instead of once per member, before and after joining
                let (before, after) = ((n - 1) * u64::from(*shared), n * u64::from(common));
                if common >= min_entries
                    && after > before
                    && best.is_none_or(|(_, _, gain)| after - before > gain)
                {
                    best = Some((gi, common, after - before));
                }
            }
            match best {
                Some((gi, common, _)) => {
                    groups[gi].0.push(i);
                    groups[gi].1 = common;
                }
                None => groups.push((vec![i], own)),
            }
        }
        groups
            .into_iter()
            .filter_map(|(members, shared)| {
                let rows: Vec<u32> = members
                    .iter()
                    .flat_map(|&m| {
                        let d = &self.dense[m];
                        d.first_row..d.first_row + d.n_rows
                    })
                    .collect();
                let tiles = |n: u32| -> u32 { n.div_ceil(rows_per_tile(n, g, max_vecs)) };
                let apart: u32 = members.iter().map(|&m| tiles(self.dense[m].n_rows)).sum();
                let together = tiles(rows.len() as u32);
                (members.len() > 1 && together < apart).then_some(Share {
                    members,
                    rows,
                    cells: shared * ENTRY_CELLS,
                })
            })
            .collect()
    }

    /// Cuts the step into items.
    pub fn finish(self) -> Plan {
        let geo = self.geo;
        let (g, h) = (geo.q_per_kv, geo.kv_heads);
        let max_vecs = self.cfg.max_vectors;
        let mut b = Builder {
            g,
            h,
            plan: Plan {
                rows: vec![AttnRow::default(); self.n_rows as usize],
                row_ids: (0..self.n_rows).collect(),
                ..Plan::default()
            },
            groups: Default::default(),
            next_slot: 0,
            swap: None,
        };
        // Windows whose sequences share a prefix of entries read it together: one item with
        // the rows of all of them, so the prefix is read once and not once per sequence.
        let shares = self.shared_prefixes(g);
        // Tiles: (cells, kind of tile). A tile gets pieces in proportion to its cells, rounded
        // down: a launch with a few blocks more than the device holds at once waits for a
        // second wave that runs almost alone.
        let mut work: u64 = 0;
        for share in &shares {
            let chunks =
                share
                    .rows
                    .len()
                    .div_ceil(rows_per_tile(share.rows.len() as u32, g, max_vecs) as usize);
            work += u64::from(share.cells) * chunks as u64;
        }
        for (i, d) in self.dense.iter().enumerate().filter(|(_, d)| !d.alone) {
            let from = shares.iter().find(|s| s.members.contains(&i)).map_or(0, |s| s.cells);
            let per = rows_per_tile(d.n_rows, g, max_vecs);
            let mut r = 0;
            while r < d.n_rows {
                let pos = d.pos0 + r;
                let entry_end = (pos / ENTRY_CELLS + 1) * ENTRY_CELLS;
                let n = per.min(d.n_rows - r).min(entry_end - pos);
                work += u64::from(pos + n - from);
                r += n;
            }
        }
        work += self
            .sparse
            .iter()
            .filter(|s| !s.alone)
            .map(|s| s.ranges.iter().map(|r| u64::from(r.end - r.start)).sum::<u64>())
            .sum::<u64>();
        let budget = u64::from((self.cfg.target_blocks / h.max(1)).max(1));
        let max_pieces = self.cfg.max_pieces;
        let pieces_for =
            |cells: u64| -> u32 { ((budget * cells / work.max(1)) as u32).clamp(1, max_pieces) };
        // The pieces of a row that is alone in its step: all of the budget.
        let alone_pieces = (budget as u32).clamp(1, max_pieces);

        // The shared prefixes: the rows of all members, in tiles of rows.
        let mut shared_pieces: Vec<usize> = vec![0; self.dense.len()];
        for share in &shares {
            let first = &self.dense[share.members[0]];
            let per = rows_per_tile(share.rows.len() as u32, g, max_vecs) as usize;
            let pieces = Self::pieces_of_entries(
                &first.kinds,
                0..share.cells,
                pieces_for(u64::from(share.cells)),
            );
            for &m in &share.members {
                shared_pieces[m] = pieces.len();
            }
            for chunk in share.rows.chunks(per) {
                // The rows of a tile are a list in `row_ids`; consecutive rows of the step
                // are already one (the identity at its start).
                let consecutive = chunk.windows(2).all(|w| w[1] == w[0] + 1);
                let row0 = if consecutive {
                    chunk[0]
                } else {
                    let at = b.plan.row_ids.len() as u32;
                    b.plan.row_ids.extend_from_slice(chunk);
                    at
                };
                b.items(first.table, row0, chunk.len() as u32, &pieces, 0, true, false);
            }
        }
        for d in self.dense.iter().filter(|d| d.alone) {
            // Rows share a tile while they have the same pieces, which are a function of
            // the entries a row reads, and while their vectors fit an item.
            let per = (max_vecs / g).max(1);
            let mut r = 0;
            while r < d.n_rows {
                let pos = d.pos0 + r;
                let entry_end = (pos / ENTRY_CELLS + 1) * ENTRY_CELLS;
                let n = per.min(d.n_rows - r).min(entry_end - pos);
                let pieces = Self::pieces_of_entries(&d.kinds, 0..pos + n, alone_pieces);
                b.swap = d.swap;
                b.tile(d.table, d.first_row + r, n, pos, pieces, true, 0);
                b.swap = None;
                r += n;
            }
        }
        for (i, d) in self.dense.iter().enumerate().filter(|(_, d)| !d.alone) {
            let from = shares.iter().find(|s| s.members.contains(&i)).map_or(0, |s| s.cells);
            let per = rows_per_tile(d.n_rows, g, max_vecs);
            let mut r = 0;
            while r < d.n_rows {
                // A tile ends at an entry boundary, as a window's do, so that every piece of
                // a row holds a cell it can see.
                let pos = d.pos0 + r;
                let entry_end = (pos / ENTRY_CELLS + 1) * ENTRY_CELLS;
                let n = per.min(d.n_rows - r).min(entry_end - pos);
                let last = pos + n - 1;
                let pieces = Self::pieces_of_entries(
                    &d.kinds,
                    from..last + 1,
                    pieces_for(u64::from(last + 1 - from)),
                );
                b.tile(d.table, d.first_row + r, n, pos, pieces, true, shared_pieces[i] as u32);
                r += n;
            }
        }
        for s in &self.sparse {
            let cells: u64 = s.ranges.iter().map(|r| u64::from(r.end - r.start)).sum();
            let wanted = if s.alone { alone_pieces } else { pieces_for(cells) };
            // A row of a draft tree is cut as the row alone at the position of its depth (a
            // branch too, whose ancestors' cells are not the ones before its own); every row
            // of a sparse layer keeps the cut of a sparse row alone.
            let pieces = if s.tree {
                Self::tree_pieces(&s.kinds, &s.ranges, alone_pieces)
            } else {
                Self::pieces_of_ranges(&s.kinds, &s.ranges, wanted, self.cfg.min_piece_cells)
            };
            b.swap = if s.alone { s.swap } else { None };
            b.tile(s.table, s.row, 1, s.pos, pieces, false, 0);
            b.swap = None;
        }
        let Builder { mut plan, groups, next_slot, .. } = b;
        for (shape, mut items) in AttnShape::ALL.into_iter().zip(groups) {
            if items.is_empty() {
                continue;
            }
            // The heaviest items first: the launch starts the long ones early.
            items.sort_by_key(|i| std::cmp::Reverse(i.total));
            let start = plan.items.len();
            plan.items.extend(items);
            plan.groups.push((shape, start..plan.items.len()));
        }
        plan.state_slots = next_slot;
        plan.needs_merge = plan.rows.iter().any(|r| r.n_slots > 0);
        plan
    }
}

struct Builder {
    g: u32,
    h: u32,
    plan: Plan,
    groups: [Vec<AttnItem>; 2],
    next_slot: u32,
    /// The swapped tile of the window whose items are emitted now ([`Planner::window`]).
    swap: Option<(u32, u32)>,
}

impl Builder {
    /// Emits the items of `n_rows` consecutive rows starting at `first_row`, whose
    /// first row is the cell `pos0`, cut into `pieces`. The rows have `before` more
    /// pieces from items emitted elsewhere (a prefix shared with other sequences),
    /// which take the first of the rows' state slots.
    #[allow(clippy::too_many_arguments)]
    fn tile(
        &mut self,
        table: u32,
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        pieces: Vec<Piece>,
        causal: bool,
        before: u32,
    ) {
        debug_assert!(!pieces.is_empty(), "a tile has no piece for its rows");
        let n_pieces = before + pieces.len() as u32;
        let single = n_pieces == 1;
        for i in 0..n_rows {
            let row = &mut self.plan.rows[(first_row + i) as usize];
            row.table = table;
            row.pos = pos0 + i;
            if !single {
                row.slot_base = self.next_slot + i * n_pieces;
                row.n_slots = n_pieces;
            }
        }
        if !single {
            self.next_slot += n_rows * n_pieces;
        }
        self.items(table, first_row, n_rows, &pieces, before, causal, single);
    }

    /// Emits one item per piece and KV head for the `n_rows` rows listed in `row_ids`
    /// from `row0` on. The pieces are the rows' pieces `slot0` and following.
    #[allow(clippy::too_many_arguments)]
    fn items(
        &mut self,
        table: u32,
        row0: u32,
        n_rows: u32,
        pieces: &[Piece],
        slot0: u32,
        causal: bool,
        single: bool,
    ) {
        let vecs = n_rows * self.g;
        let shape = AttnShape::ALL
            .iter()
            .position(|s| vecs <= s.max_vecs())
            .expect("at most 16 vectors per item");
        let (swap_tile, swap_entry) = self.swap.map_or((0, 0), |(tile, entry)| (tile + 1, entry));
        for (slot, piece) in pieces.iter().enumerate() {
            // An item reads the entries of one kind: the swapped tile in an item of the other
            // would send the shader to a slot by a page's number, or to a page by a slot's.
            if swap_tile != 0
                && piece.ranges.iter().any(|r| {
                    (r.start / ENTRY_CELLS..r.end.div_ceil(ENTRY_CELLS)).contains(&(swap_tile - 1))
                })
            {
                assert_eq!(
                    piece.converted,
                    swap_entry & CONVERTED_BIT != 0,
                    "the item of tile {} names an entry of the other kind",
                    swap_tile - 1
                );
            }
            let ranges_off = self.plan.ranges.len() as u32;
            let mut before = 0;
            for r in &piece.ranges {
                self.plan.ranges.extend([r.start, r.end, before]);
                before += r.end - r.start;
            }
            for kv_head in 0..self.h {
                self.groups[shape].push(AttnItem {
                    table,
                    row0,
                    n_rows,
                    kv_head,
                    ranges_off,
                    n_ranges: piece.ranges.len() as u32,
                    total: before,
                    flags: (if piece.converted { ITEM_CONVERTED } else { 0 })
                        | (if causal { ITEM_CAUSAL } else { 0 })
                        | (if single { ITEM_FINAL } else { 0 }),
                    slot: slot0 + slot as u32,
                    swap_tile,
                    swap_entry,
                    window: 0,
                });
            }
        }
    }
}

/// Rows per tile of a window: all of them while the vectors fit one item, otherwise as many
/// rows as fit `max_vecs` vectors.
fn rows_per_tile(n_rows: u32, g: u32, max_vecs: u32) -> u32 {
    if n_rows * g <= max_vecs { n_rows } else { (max_vecs / g).max(1) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::CacheFormat;

    fn geometry() -> CacheGeometry {
        CacheGeometry {
            k: CacheFormat::Q8,
            v: CacheFormat::Q8,
            head_dim: 256,
            kv_heads: 4,
            kv_total: 4,
            first_kv_head: 0,
            q_per_kv: 6,
        }
    }

    /// What a row is to see: its table, its position, and its ranges of cells (a causal
    /// window sees `0..=pos`).
    type Want = (u32, u32, Vec<Range<u32>>);

    fn window(table: u32, pos: u32) -> Want {
        (table, pos, std::iter::once(0..pos + 1).collect())
    }

    /// Every row must see each of its cells in exactly one item of every KV head, in
    /// entries of the item's kind, and its pieces must fill its state slots.
    fn check(plan: &Plan, geo: &CacheGeometry, tables: &[u32], want: &[Want]) {
        assert_eq!(plan.rows.len(), want.len());
        for (row, (table, pos, cells)) in want.iter().enumerate() {
            let (table, pos) = (*table, *pos);
            assert_eq!((plan.rows[row].table, plan.rows[row].pos), (table, pos), "row {row}");
            let mut expected = vec![0u32; pos as usize + 1];
            for cell in cells.iter().flat_map(|r| r.clone()) {
                expected[cell as usize] = 1;
            }
            for head in 0..geo.kv_heads {
                let mut seen = vec![0u32; pos as usize + 1];
                let mut slots = Vec::new();
                for item in plan.items.iter().filter(|i| i.kv_head == head) {
                    let list =
                        &plan.row_ids[item.row0 as usize..(item.row0 + item.n_rows) as usize];
                    if !list.contains(&(row as u32)) {
                        continue;
                    }
                    assert!(item.n_rows * geo.q_per_kv <= 16);
                    slots.push(item.slot);
                    assert_eq!(item.flags & ITEM_FINAL != 0, plan.rows[row].n_slots == 0);
                    let ranges = &plan.ranges[item.ranges_off as usize..];
                    let mut total = 0;
                    for r in 0..item.n_ranges as usize {
                        let (start, end, before) =
                            (ranges[3 * r], ranges[3 * r + 1], ranges[3 * r + 2]);
                        assert_eq!(before, total);
                        total += end - start;
                        for cell in start..end {
                            let entry = tables[(item.table + cell / ENTRY_CELLS) as usize];
                            assert_eq!(entry, tables[(table + cell / ENTRY_CELLS) as usize]);
                            assert_eq!(
                                entry & CONVERTED_BIT != 0,
                                item.flags & ITEM_CONVERTED != 0
                            );
                            if cell <= pos {
                                seen[cell as usize] += 1;
                            } else {
                                assert!(
                                    item.flags & ITEM_CAUSAL != 0,
                                    "cell {cell} beyond row {row}"
                                );
                            }
                        }
                    }
                    assert_eq!(total, item.total);
                }
                assert_eq!(seen, expected, "row {row} head {head}");
                slots.sort_unstable();
                let n = plan.rows[row].n_slots.max(1);
                assert_eq!(slots, (0..n).collect::<Vec<_>>(), "row {row} head {head}");
            }
        }
        let groups: usize = plan.groups.iter().map(|(_, r)| r.len()).sum();
        assert_eq!(groups, plan.items.len());
        for (shape, range) in &plan.groups {
            let items = &plan.items[range.clone()];
            assert!(items.iter().all(|i| i.n_rows * geo.q_per_kv <= shape.max_vecs()));
            assert!(items.windows(2).all(|w| w[0].total >= w[1].total), "heaviest first");
        }
    }

    #[test]
    fn a_causal_tile_across_an_entry_boundary_has_no_empty_piece() {
        // A step of 128 rows whose last row is the first cell of the next 128-cell entry.
        // Every piece of a row must hold a cell that row can see; an empty piece left the
        // shader to write a zero state, which on class 12.0 became a value that is not finite.
        let geo = CacheGeometry {
            k: CacheFormat::F16,
            v: CacheFormat::F16,
            head_dim: 256,
            kv_heads: 2,
            kv_total: 2,
            first_kv_head: 0,
            q_per_kv: 2,
        };
        let mut planner = Planner::new(geo, PlanConfig::new(108, 16), 128);
        planner.dense(0, &[0, 1], 0, 128, 1);
        let plan = planner.finish();
        for (i, item) in plan.items.iter().enumerate() {
            if item.flags & ITEM_CAUSAL == 0 {
                continue;
            }
            let ranges = &plan.ranges[item.ranges_off as usize..][..3 * item.n_ranges as usize];
            for k in 0..item.n_rows {
                let row = plan.row_ids[(item.row0 + k) as usize] as usize;
                let pos = plan.rows[row].pos;
                assert!(
                    ranges.chunks(3).any(|r| r[0] <= pos),
                    "item {i} has no cell for row {row} at {pos}: {ranges:?}"
                );
            }
        }
    }

    #[test]
    fn rows_of_sequences_with_a_common_prefix_read_it_as_one_item() {
        let geo = geometry();
        let cfg = PlanConfig::new(138, 16);
        // Three sequences: the first 40 entries are the same slots, then each has its own;
        // a fourth shares nothing. One row each, at different lengths.
        let mut tables = Vec::new();
        let mut want = Vec::new();
        let mut planner = Planner::new(geo, cfg, 4);
        for (s, len) in [(0u32, 6000u32), (1, 5500), (2, 7000), (3, 6100)] {
            let entries: Vec<u32> = (0..len.div_ceil(ENTRY_CELLS))
                .map(|e| {
                    let slot = if e < 40 && s < 3 { e } else { 1000 * (s + 1) + e };
                    // the tile that is still filling is exact
                    if e + 1 == len.div_ceil(ENTRY_CELLS) { slot } else { slot | CONVERTED_BIT }
                })
                .collect();
            let table = tables.len() as u32;
            planner.dense(table, &entries, s, 1, len - 1);
            want.push(window(table, len - 1));
            tables.extend(entries);
        }
        let plan = planner.finish();
        check(&plan, &geo, &tables, &want);
        // The prefix of 40 entries is read by two tiles (2 rows = 12 vectors, then 1 row), not
        // by one tile per sequence: the cells of the prefix that items of the first sequence's
        // table read, summed over the pieces, are two prefixes long.
        assert!(plan.items.iter().any(|i| i.n_rows == 2));
        let prefix = 40 * ENTRY_CELLS;
        let mut read = 0;
        for item in plan.items.iter().filter(|i| i.table == 0 && i.kv_head == 0) {
            for r in 0..item.n_ranges as usize {
                let at = item.ranges_off as usize + 3 * r;
                read += plan.ranges[at + 1].min(prefix).saturating_sub(plan.ranges[at]);
            }
        }
        assert_eq!(read, 2 * prefix);
        // No more blocks than the device holds at once, apart from the small tails.
        let large = plan.items.iter().filter(|i| i.total > 1024).count() as u32;
        assert!(large <= cfg.target_blocks, "{large} blocks");
    }

    #[test]
    fn a_tile_reads_its_cells_once_however_many_vectors_it_has() {
        // Two sequences of one row with the same 30 entries read them as one tile of two
        // rows (12 vectors), in either K format; 3 sequences with 18 vectors do not fit one.
        for k in [CacheFormat::Q8, CacheFormat::F16] {
            let geo = CacheGeometry { k, ..geometry() };
            let entries: Vec<u32> = (0..32u32).map(|e| e | CONVERTED_BIT).collect();
            let mut planner = Planner::new(geo, PlanConfig::new(138, 16), 2);
            planner.dense(0, &entries[..31], 0, 1, 3900);
            planner.dense(0, &entries, 1, 1, 4000);
            let plan = planner.finish();
            check(&plan, &geo, &entries, &[window(0, 3900), window(0, 4000)]);
            assert!(plan.items.iter().any(|i| i.n_rows == 2), "{k:?}");
        }
    }

    #[test]
    fn items_hold_what_the_device_can_run() {
        // With 8 vectors per item a row of 6 heads is a tile of its own.
        let geo = geometry();
        let entries: Vec<u32> = (0..32u32).map(|e| e | CONVERTED_BIT).collect();
        let mut planner = Planner::new(geo, PlanConfig::new(138, 8), 2);
        planner.dense(0, &entries[..31], 0, 1, 3900);
        planner.dense(0, &entries, 1, 1, 4000);
        let plan = planner.finish();
        assert!(plan.items.iter().all(|i| i.n_rows == 1));
        assert!(plan.groups.iter().all(|(s, _)| *s == AttnShape::Vec8));
    }

    #[test]
    #[should_panic(expected = "more than the 8 vectors an item holds")]
    fn query_heads_that_do_not_fit_an_item_are_refused() {
        let geo = CacheGeometry { q_per_kv: 12, ..geometry() };
        let _ = Planner::new(geo, PlanConfig::new(138, 8), 1);
    }

    #[test]
    fn windows_without_a_common_prefix_and_lists_of_ranges_are_cut_as_before() {
        let geo = geometry();
        let cfg = PlanConfig::new(84, 16);
        let mut tables = Vec::new();
        let mut want = Vec::new();
        let mut planner = Planner::new(geo, cfg, 9);
        // a window of 8 rows on a sequence with exact entries at both ends
        let entries: Vec<u32> = (0..80u32)
            .map(|e| if e == 0 || e >= 77 { 500 + e } else { e | CONVERTED_BIT })
            .collect();
        planner.dense(0, &entries, 0, 8, 10_000);
        want.extend((0..8).map(|i| window(0, 10_000 + i)));
        tables.extend(&entries);
        // one row of another sequence that sees a list of ranges
        let other: Vec<u32> = (0..20u32).map(|e| (2000 + e) | CONVERTED_BIT).collect();
        let ranges: Vec<Range<u32>> = (0..60u32).map(|i| i * 40..i * 40 + 4).collect();
        planner.sparse(80, &other, 8, 2500, &ranges);
        want.push((80, 2500, ranges));
        tables.extend(&other);
        let plan = planner.finish();
        check(&plan, &geo, &tables, &want);
        // the sparse row: its ranges exactly once
        let cells: u32 =
            plan.items.iter().filter(|i| i.table == 80 && i.kv_head == 0).map(|i| i.total).sum();
        assert_eq!(cells, 240);
        assert_eq!(plan.rows[8].pos, 2500);
    }

    /// What the items of `row` (at `pos`) read: per KV head and slot, the flags and the cut
    /// of its cells.
    fn seen(plan: &Plan, row: u32, pos: u32) -> Vec<(u32, u32, u32, Vec<Range<u32>>)> {
        let mut items: Vec<_> = plan
            .items
            .iter()
            .filter(|i| plan.row_ids[i.row0 as usize..(i.row0 + i.n_rows) as usize].contains(&row))
            .map(|i| {
                let ranges = &plan.ranges[i.ranges_off as usize..][..3 * i.n_ranges as usize];
                let cut = ranges.chunks(3).map(|r| r[0]..r[1].min(pos + 1)).collect();
                (i.kv_head, i.slot, i.flags, cut)
            })
            .collect();
        items.sort_by_key(|i| (i.0, i.1));
        items
    }

    #[test]
    fn a_tree_row_is_cut_as_the_chain_row_alone() {
        let geo = geometry();
        let cfg = PlanConfig::new(84, 16);
        // Entries exact at both ends, converted in between, and a row past
        // an entry boundary so the cut has pieces on both kinds.
        let entries: Vec<u32> = (0..40u32)
            .map(|e| if e == 0 || e >= 37 { 500 + e } else { e | CONVERTED_BIT })
            .collect();
        let base = 300u32;
        let n = 4u32;
        // The chain, a window of four rows alone.
        let mut chain = Planner::new(geo, cfg, n);
        chain.window(0, &entries, 0, n, base, None);
        let chain = chain.finish();
        // The root row and a straight-line tree of the same four rows.
        for r in 0..n {
            let mut tree = Planner::new(geo, cfg, 1);
            tree.tree_row(0, &entries, 0, base + r, std::slice::from_ref(&(0..base + r + 1)), None);
            let tree = tree.finish();
            let strip = |v: Vec<(u32, u32, u32, Vec<std::ops::Range<u32>>)>| {
                v.into_iter().map(|(h, s, f, r)| (h, s, f & !ITEM_CAUSAL, r)).collect::<Vec<_>>()
            };
            assert_eq!(
                strip(seen(&tree, 0, base + r)),
                strip(seen(&chain, r, base + r)),
                "tree row {r} differs from its chain row"
            );
        }
    }

    /// The cells an item reads in the order the shader walks them, each named by `name`.
    fn walked(plan: &Plan, item: &AttnItem, name: impl Fn(u32) -> u32) -> Vec<u32> {
        let ranges = &plan.ranges[item.ranges_off as usize..][..3 * item.n_ranges as usize];
        ranges.chunks(3).flat_map(|r| r[0]..r[1]).map(name).collect()
    }

    #[test]
    fn a_branch_of_a_tree_is_cut_as_the_row_alone_at_its_depth() {
        let geo = geometry();
        let cfg = PlanConfig::new(84, 16);
        // Converted entries up to the one before the window's, which is exact as the window's
        // are (a tile that leaves the newest cells: the swap below converts it for the row),
        // with more cells before the window than one piece takes, so the row alone has several
        // pieces.
        let entries: Vec<u32> =
            (0..40u32).map(|e| if e >= 36 { 500 + e } else { e | CONVERTED_BIT }).collect();
        let base = 37 * ENTRY_CELLS + 10;
        // Rows 0 (the newest token), 1 and 2 (two children of it), 3 (a child of row 2) and
        // 4 (a child of row 3): row 4 is at depth 3, behind the rows 0, 2 and 3.
        let path = [0u32, 2, 3, 4];
        let depth = path.len() as u32 - 1;
        let ranges: Vec<Range<u32>> = std::iter::once(0..base)
            .chain(path.iter().map(|&row| base + row..base + row + 1))
            .collect();
        let pos = base + 4;
        for swap in [None, Some((36u32, 900u32 | CONVERTED_BIT))] {
            let mut tree = Planner::new(geo, cfg, 1);
            tree.tree_row(0, &entries, 0, pos, &ranges, swap);
            let tree = tree.finish();
            let mut alone = Planner::new(geo, cfg, 1);
            alone.window(0, &entries, 0, 1, base + depth, swap);
            let alone = alone.finish();
            // The cell a tree row reads in place of a cell of the row alone.
            let logical = |cell: u32| match path.iter().position(|&row| base + row == cell) {
                Some(at) => base + at as u32,
                None => cell,
            };
            let items =
                |plan: &Plan, name: &dyn Fn(u32) -> u32| -> Vec<(u32, u32, u32, Vec<u32>)> {
                    let mut items: Vec<_> = plan
                        .items
                        .iter()
                        .map(|i| (i.kv_head, i.slot, i.flags & !ITEM_CAUSAL, walked(plan, i, name)))
                        .collect();
                    items.sort_by_key(|i| (i.0, i.1));
                    items
                };
            let tree_items = items(&tree, &logical);
            let alone_items = items(&alone, &|cell| cell);
            assert!(tree_items.len() > geo.kv_heads as usize, "several pieces");
            assert_eq!(tree_items, alone_items, "swap {swap:?}");
            assert_eq!(tree.rows[0].n_slots, alone.rows[0].n_slots);
            // The swapped tile is read from its converted entry, as the row alone reads it.
            if let Some((tile, _)) = swap {
                let swapped = tree.items.iter().find(|i| {
                    walked(&tree, i, |c| c).iter().any(|&cell| cell / ENTRY_CELLS == tile)
                });
                let swapped = swapped.expect("an item reads the swapped tile");
                assert_ne!(swapped.flags & ITEM_CONVERTED, 0);
                assert_eq!(
                    (swapped.swap_tile, swapped.swap_entry),
                    (tile + 1, 900 | CONVERTED_BIT)
                );
            }
        }
    }

    #[test]
    fn a_window_cuts_every_row_as_the_row_alone_whatever_else_the_step_holds() {
        let geo = geometry();
        // 21 pieces for a row; the sequence has 80 entries, exact at both ends.
        let cfg = PlanConfig::new(84, 16);
        let entries: Vec<u32> = (0..80u32)
            .map(|e| if e == 0 || e >= 77 { 500 + e } else { e | CONVERTED_BIT })
            .collect();
        // 11 rows across the entry that begins at 9984, where the pieces of a row change, and
        // more vectors than one item holds; next to them the rows of a prompt and a row of a
        // third sequence.
        let (pos0, n) = (9980u32, 11u32);
        let other: Vec<u32> = (0..40u32).map(|e| (2000 + e) | CONVERTED_BIT).collect();
        let mut planner = Planner::new(geo, cfg, n + 31);
        planner.dense(80, &other, 0, 30, 4000);
        planner.window(0, &entries, 30, n, pos0, None);
        planner.window(120, &other[..20], 30 + n, 1, 2500, None);
        let together = planner.finish();
        let mut tables = entries.clone();
        tables.extend(&other);
        tables.extend(&other[..20]);
        let mut want: Vec<Want> = (0..30).map(|i| window(80, 4000 + i)).collect();
        want.extend((0..n).map(|i| window(0, pos0 + i)));
        want.push(window(120, 2500));
        check(&together, &geo, &tables, &want);
        for r in 0..n {
            let mut planner = Planner::new(geo, cfg, 1);
            planner.window(0, &entries, 0, 1, pos0 + r, None);
            let alone = planner.finish();
            check(&alone, &geo, &entries, &[window(0, pos0 + r)]);
            assert_eq!(seen(&together, 30 + r, pos0 + r), seen(&alone, 0, pos0 + r), "row {r}");
            assert_eq!(together.rows[(30 + r) as usize].n_slots, alone.rows[0].n_slots);
        }
        // Rows share items where their pieces are the same and their vectors fit: the four
        // rows before the new entry two at a time (12 vectors of the 16 an item holds), and
        // the seven after it two at a time and the last alone.
        let rows_of = |row: u32| {
            let item = together.items.iter().find(|i| {
                i.table == 0 && (i.row0..i.row0 + i.n_rows).contains(&row) && i.kv_head == 0
            });
            item.map(|i| i.n_rows)
        };
        assert_eq!((rows_of(30), rows_of(34), rows_of(40)), (Some(2), Some(2), Some(1)));
    }

    #[test]
    fn a_sliding_row_alone_is_cut_as_the_row_alone_whatever_else_the_step_holds() {
        let geo = geometry();
        let cfg = PlanConfig::new(84, 16);
        let width = 2048u32;
        let (pos0, n) = (10_000u32, 8u32);
        let entries: Vec<u32> = (0..80u32).map(|e| (300 + e) | CONVERTED_BIT).collect();
        let other: Vec<u32> = (0..40u32).map(|e| (2000 + e) | CONVERTED_BIT).collect();
        let mut planner = Planner::new(geo, cfg, n + 30);
        planner.dense(80, &other, 0, 30, 4000);
        for r in 0..n {
            let pos = pos0 + r;
            let range = (pos + 1).saturating_sub(width)..pos + 1;
            planner.sparse_alone(0, &entries, 30 + r, pos, std::slice::from_ref(&range), None);
        }
        let together = planner.finish();
        let mut tables = entries.clone();
        tables.extend(&other);
        let mut want: Vec<Want> = (0..30).map(|i| window(80, 4000 + i)).collect();
        want.extend((0..n).map(|r| {
            let pos = pos0 + r;
            (0u32, pos, std::iter::once((pos + 1).saturating_sub(width)..pos + 1).collect())
        }));
        check(&together, &geo, &tables, &want);
        for r in 0..n {
            let pos = pos0 + r;
            let first = (pos + 1).saturating_sub(width);
            let range = first..pos + 1;
            let mut planner = Planner::new(geo, cfg, 1);
            planner.sparse_alone(0, &entries, 0, pos, std::slice::from_ref(&range), None);
            let alone = planner.finish();
            check(&alone, &geo, &entries, &[(0, pos, std::iter::once(range).collect())]);
            assert_eq!(seen(&together, 30 + r, pos), seen(&alone, 0, pos), "row {r}");
            assert_eq!(together.rows[(30 + r) as usize].n_slots, alone.rows[0].n_slots);
        }
        // An alone row gets the budget's pieces.
        let rows: Vec<&AttnItem> = together
            .items
            .iter()
            .filter(|i| i.table == 0 && i.kv_head == 0 && i.row0 == 30)
            .collect();
        assert!(rows.len() > 1, "the row is cut into the budget's pieces");
    }

    /// The nodes of a draft tree from the point on where a tile leaves the newest cells read it
    /// from the entry they are given, so their pieces are cut by that entry's kind. Until #469
    /// they were cut by the table's: an item for exact entries that named a converted one, whose
    /// page number the kernel took for a slot of the exact pool.
    #[test]
    fn a_row_of_a_tree_reads_a_tile_from_another_entry_in_an_item_of_its_kind() {
        let geo = CacheGeometry { k: CacheFormat::Q5, v: CacheFormat::Q5, ..geometry() };
        let cfg = PlanConfig::new(84, 16);
        // Tile 0 exact, tiles 1 and 2 converted, tile 3 exact in the table and read converted
        // (it leaves the newest cells inside the window), tiles 4 and 5 exact.
        let mut entries: Vec<u32> = (0..6u32).map(|e| 100 + e).collect();
        entries[1] |= CONVERTED_BIT;
        entries[2] |= CONVERTED_BIT;
        let swap = (3u32, 9 | CONVERTED_BIT);
        // A path of the tree (its cells follow each other), and a branch.
        let path: Vec<Range<u32>> = std::iter::once(0..645).collect();
        for ranges in [path, vec![0..641, 643..645]] {
            let mut planner = Planner::new(geo, cfg, 1);
            planner.tree_row(0, &entries, 0, 644, &ranges, Some(swap));
            let plan = planner.finish();
            let mut cells = 0;
            for item in plan.items.iter().filter(|i| i.kv_head == 0) {
                assert_eq!((item.swap_tile, item.swap_entry), (swap.0 + 1, swap.1));
                let list = &plan.ranges[item.ranges_off as usize..][..3 * item.n_ranges as usize];
                for cell in list.chunks(3).flat_map(|r| r[0]..r[1]) {
                    let tile = cell / ENTRY_CELLS;
                    let entry = if tile == swap.0 { swap.1 } else { entries[tile as usize] };
                    assert_eq!(
                        item.flags & ITEM_CONVERTED != 0,
                        entry & CONVERTED_BIT != 0,
                        "cell {cell} of {ranges:?}"
                    );
                    cells += 1;
                }
            }
            assert_eq!(cells, ranges.iter().map(|r| r.end - r.start).sum::<u32>());
        }
    }

    #[test]
    fn a_sparse_row_alone_names_the_tile_it_reads_from_another_entry() {
        let geo = CacheGeometry { k: CacheFormat::Q4, v: CacheFormat::Q4, ..geometry() };
        let cfg = PlanConfig::new(84, 16);
        let entries: Vec<u32> = (0..5u32).map(|e| 100 + e).collect();
        let mut planner = Planner::new(geo, cfg, 1);
        let swap = Some((1, 9 | CONVERTED_BIT));
        planner.sparse_alone(0, &entries, 0, 600, std::slice::from_ref(&(0..601)), swap);
        let plan = planner.finish();
        let items: Vec<&AttnItem> = plan.items.iter().filter(|i| i.kv_head == 0).collect();
        let cells: u32 = items.iter().map(|i| i.total).sum();
        assert_eq!(cells, 601);
        assert!(items.iter().all(|i| (i.swap_tile, i.swap_entry) == (2, 9 | CONVERTED_BIT)));
        for item in items {
            let ranges = &plan.ranges[item.ranges_off as usize..][..3 * item.n_ranges as usize];
            let converted = item.flags & ITEM_CONVERTED != 0;
            for r in ranges.chunks(3) {
                let (start, end) = (r[0], r[1]);
                assert_eq!(start >= 128 && end <= 256, converted, "{start}..{end}");
            }
        }
    }

    #[test]
    fn a_window_names_the_tile_it_reads_from_another_entry() {
        let geo = CacheGeometry { k: CacheFormat::Q4, v: CacheFormat::Q4, ..geometry() };
        let cfg = PlanConfig::new(138, 16);
        // Five entries, all exact; the rows read tile 1 from the converted entry 9.
        let entries: Vec<u32> = (0..5u32).map(|e| 100 + e).collect();
        let mut planner = Planner::new(geo, cfg, 4);
        planner.window(0, &entries, 0, 2, 510, None);
        planner.window(0, &entries, 2, 2, 512, Some((1, 9 | CONVERTED_BIT)));
        let plan = planner.finish();
        let swapped: Vec<&AttnItem> = plan.items.iter().filter(|i| i.swap_tile != 0).collect();
        assert!(!swapped.is_empty());
        assert!(swapped.iter().all(|i| (i.swap_tile, i.swap_entry) == (2, 9 | CONVERTED_BIT)));
        // A piece per entry (few entries): the rows from the position on read tile 1
        // converted, the rows before it read exact entries only.
        let kinds = |row: u32| -> Vec<bool> {
            let mut items: Vec<&AttnItem> = plan
                .items
                .iter()
                .filter(|i| i.kv_head == 0 && (i.row0..i.row0 + i.n_rows).contains(&row))
                .collect();
            items.sort_by_key(|i| i.slot);
            items.iter().map(|i| i.flags & ITEM_CONVERTED != 0).collect()
        };
        assert_eq!(kinds(0), [false; 4]);
        assert_eq!(kinds(2), [false, true, false, false, false]);
        assert!(plan.items.iter().filter(|i| i.row0 == 0).all(|i| i.swap_tile == 0));
    }
}

#[cfg(test)]
mod bound_tests {
    use super::*;
    use crate::attention::CacheFormat;

    /// The entries of a sequence of `cells` cells: page ids from `base`, the first `shared`
    /// of them from a prefix other sequences have too; with a tile mean the first tile and
    /// the tiles from `exact_from` on are exact.
    fn entries(cells: u32, base: u32, shared: u32, mean: bool, exact_from: u32) -> Vec<u32> {
        (0..cells.div_ceil(ENTRY_CELLS))
            .map(|e| {
                let id = if e < shared { 5_000_000 + e } else { base + e };
                let exact = mean && (e == 0 || e * ENTRY_CELLS >= exact_from);
                if exact { id } else { id | CONVERTED_BIT }
            })
            .collect()
    }

    /// Random steps of prompts of one or two sequences (apart or reading a common
    /// prefix), with and without rows alone next to them, and of rows alone only, for
    /// devices of several sizes and head counts, with and without a tile mean: no plan
    /// takes more state slots than [`PlanConfig::state_slots_bound`], and no row more than
    /// [`PlanConfig::row_slots_bound`] of the step's longest sequence, for sequences of up
    /// to 60 000 cells and of up to a thousand. (The bound of before, twenty tiles of the
    /// budget, was passed by a prompt that read its prefix with another sequence, and by
    /// any prompt past its first tile with a tile mean: three pieces a row, the step of 256
    /// rows that the 27B failed on in `q5`.)
    #[test]
    fn the_state_slots_stay_in_their_bound() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = |n: u32| -> u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(n.max(1))) as u32
        };
        let (max_rows, sequences, alone_rows) = (512u32, 2u32, 16u32);
        // The entries of a shared prefix, the cells a sequence starts at, and those a
        // sequence that reads a shared prefix starts at after it.
        for (prefixes, apart, after) in [(40, 60_000, 4000), (3, 900, 400)] {
            for (kv_heads, q_per_kv, sms, max_vectors) in [
                (1, 6, 28, 16),
                (3, 6, 28, 16),
                (4, 6, 46, 16),
                (2, 8, 34, 16),
                (1, 4, 46, 16),
                (4, 6, 27, 8),
                (2, 8, 46, 8),
            ] {
                for mean in [false, true] {
                    let format = if mean { CacheFormat::Q5 } else { CacheFormat::Q8 };
                    let geo = CacheGeometry {
                        k: format,
                        v: format,
                        head_dim: 256,
                        kv_heads,
                        kv_total: kv_heads,
                        first_kv_head: 0,
                        q_per_kv,
                    };
                    let cfg = PlanConfig::new(3 * sms, max_vectors);
                    let bound = cfg.state_slots_bound(
                        kv_heads, q_per_kv, max_rows, alone_rows, sequences, mean,
                    );
                    let bytes_bound = cfg.plan_bytes_bound(
                        kv_heads, q_per_kv, max_rows, alone_rows, sequences, mean,
                    );
                    let (mut worst, mut worst_bytes) = (0, 0);
                    for _ in 0..1500 {
                        // 0: prompts; 1: prompts and rows alone; 2: rows alone.
                        let kind = random(3);
                        let alone = if kind == 0 { 0 } else { 1 + random(alone_rows / 2) };
                        let mut dense = Vec::new();
                        let mut row = 0;
                        let shared = random(2) == 1;
                        let prefix = 1 + random(prefixes);
                        for s in 0..if kind == 2 { 0 } else { 1 + random(sequences) } {
                            let left = max_rows - 2 * alone - row;
                            if left < 2 {
                                break;
                            }
                            let n = 2 + random(left - 1);
                            let pos0 = if shared {
                                prefix * ENTRY_CELLS + random(after)
                            } else {
                                random(apart)
                            };
                            let newest =
                                pos0.saturating_sub(ENTRY_CELLS) / ENTRY_CELLS * ENTRY_CELLS;
                            let cells = entries(
                                pos0 + n,
                                100_000 * (s + 1),
                                if shared { prefix } else { 0 },
                                mean,
                                newest,
                            );
                            dense.push((1000 * s, cells, row, n, pos0));
                            row += n;
                        }
                        let mut windows = Vec::new();
                        for w in 0..if kind == 0 { 0 } else { 2 } {
                            let n = 1 + random(alone_rows / 2);
                            let pos = 8 + random(apart);
                            let newest =
                                pos.saturating_sub(ENTRY_CELLS) / ENTRY_CELLS * ENTRY_CELLS;
                            windows.push((
                                10_000 + 1000 * w,
                                entries(pos + n, 300_000 * (w + 1), 0, mean, newest),
                                row,
                                n,
                                pos,
                            ));
                            row += n;
                        }
                        let mut planner = Planner::new(geo, cfg, row.max(1));
                        for (table, cells, first, n, pos0) in &dense {
                            planner.dense(*table, cells, *first, *n, *pos0);
                        }
                        for (table, cells, first, n, pos) in &windows {
                            planner.window(*table, cells, *first, *n, *pos, None);
                        }
                        let longest = dense
                            .iter()
                            .map(|(_, _, _, n, pos0)| pos0 + n)
                            .chain(windows.iter().map(|(_, _, _, n, pos)| pos + n))
                            .max()
                            .unwrap_or(0);
                        let plan = planner.finish();
                        let row_bound = PlanConfig::row_slots_bound(longest);
                        for (i, r) in plan.rows.iter().enumerate() {
                            assert!(
                                u64::from(r.n_slots) <= row_bound,
                                "{kv_heads} heads, mean {mean}: row {i} at {} of {longest} cells \
                                 takes {} slots, more than {row_bound}",
                                r.pos,
                                r.n_slots
                            );
                        }
                        worst = worst.max(plan.state_slots);
                        worst_bytes = worst_bytes.max(plan.layout().bytes);
                    }
                    eprintln!(
                        "{kv_heads} KV heads of {q_per_kv}, {sms} SMs, tile mean {mean}, sequences \
                         from {apart} cells: worst {worst} of {bound} slots, {worst_bytes} of \
                         {bytes_bound} bytes"
                    );
                    assert!(
                        u64::from(worst) <= bound,
                        "{kv_heads} heads, mean {mean}: {worst} > {bound}"
                    );
                    assert!(
                        worst_bytes <= bytes_bound,
                        "{kv_heads} heads, mean {mean}: a plan of {worst_bytes} bytes > \
                         {bytes_bound}"
                    );
                }
            }
        }
    }
}
