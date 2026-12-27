//! The plan of a step's attention: which blocks run, and what each reads.
//!
//! The host owns the page tables, so it knows for every row which entries are
//! exact and which converted, and it cuts the work into **items** accordingly.
//! An item is one thread block of an attention kernel:
//!
//! - some rows of one sequence (the query heads of one KV head of these rows
//!   are the vectors of the product: `rows * q_per_kv` of them, at most 8, 16, 48
//!   or 64 by [`AttnShape`]),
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
//! **Rows that must not depend on the step** ([`Planner::window`]). A row of a
//! draft window has to give the bits it gives as the only row of a step, or a
//! reply would depend on what was drafted. Three things decide the bits of a
//! row, and such a window fixes all three by the row alone: the pieces (the
//! cut of the row's cells: the pieces merge as rounded sums), which are those
//! of a step that holds nothing but the row; the kernel, which is the
//! tensor-core kernel in its decode shapes for one row and for several (a
//! vector has the same arithmetic in each of them, whatever shares the item);
//! and the entries, which the caller names per window. Rows whose pieces are
//! the same share their items, so the cells are still read once per window.

use std::ops::Range;

use super::{AttnRow, CacheFormat, CacheGeometry, ENTRY_CELLS};

pub const ITEM_CONVERTED: u32 = 1;
pub const ITEM_CAUSAL: u32 = 2;
pub const ITEM_FINAL: u32 = 4;
/// The item runs on the tensor-core kernels whatever its vectors and formats.
pub const ITEM_TENSOR: u32 = 8;
/// The item's rows see only their newest `window` cells up to their position (a sliding window).
pub const ITEM_SLIDING: u32 = 16;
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
    /// Whether the item may run on the direct kernel, as far as the item
    /// says: it reads converted entries and is not bound to the tensor cores.
    pub fn direct(&self) -> bool {
        self.flags & ITEM_CONVERTED != 0 && self.flags & ITEM_TENSOR == 0
    }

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

/// The compiled shapes of the attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttnShape {
    /// Up to 8 vectors (one row of a decode step). Over quantized K and V in converted
    /// entries such an item runs on the direct kernel and this shape's layout is not used;
    /// otherwise the cells are the rows of the product, the vectors one tile of 8 columns,
    /// 2 warps do the product and 6 load and decode.
    Decode8,
    /// Up to 16 vectors, the same with two tiles of columns.
    Decode16,
    /// Up to 48 vectors (eight rows of 6 heads): three warps share the vectors.
    Decode48,
    /// Up to 64 vectors, for wide steps: the vectors are the rows, 4 warps, 16 cells per chunk.
    /// Items of a list of ranges; an item of one range runs on [`AttnShape::Prompt128`].
    Wide64,
    /// Up to 128 vectors over one range of cells that starts at a multiple of 32, for the rows
    /// of a prompt: 8 warps of 16 vectors, 32 cells per chunk (`kernels/attn_prompt.cuh`).
    Prompt128,
}

impl AttnShape {
    pub const ALL: [AttnShape; 5] = [
        AttnShape::Decode8,
        AttnShape::Decode16,
        AttnShape::Decode48,
        AttnShape::Wide64,
        AttnShape::Prompt128,
    ];

    pub const fn max_vecs(self) -> u32 {
        match self {
            AttnShape::Decode8 => 8,
            AttnShape::Decode16 => 16,
            AttnShape::Decode48 => 48,
            AttnShape::Wide64 => 64,
            AttnShape::Prompt128 => 128,
        }
    }

    /// The smallest shape that holds `vecs` vectors.
    pub fn for_vecs(vecs: u32) -> AttnShape {
        AttnShape::ALL
            .into_iter()
            .find(|s| vecs <= s.max_vecs())
            .expect("at most 64 vectors per item")
    }

    /// (warps sharing the vectors, cell groups, cells per chunk, helper warps, tiles of 8
    /// vectors per warp or 0 for the orientation with the vectors as rows) of the shape's
    /// kernel for heads of `head_dim` values, as `kernels/attention.cu` builds it; `turing`
    /// for the kernels' Turing paths ([`DeviceInfo::turing_paths`](crate::DeviceInfo)), whose
    /// 64 KiB of shared memory per block take, at a head size of 256, chunks of 16 cells in one
    /// cell group in the two smallest shapes and 4 warps (64 vectors) in the prompt kernel.
    /// Decode48 and Wide64 do not fit there at all ([`AttnShape::vecs_held`]).
    pub const fn layout(self, head_dim: u32, turing: bool) -> (u32, u32, u32, u32, u32) {
        let small = turing && head_dim == 256;
        match self {
            AttnShape::Decode8 if small => (1, 1, 16, 6, 1),
            AttnShape::Decode16 if small => (1, 1, 16, 6, 2),
            AttnShape::Prompt128 if small => (4, 1, 32, 0, 0),
            AttnShape::Decode8 => (1, 2, 32, 6, 1),
            AttnShape::Decode16 => (1, 2, 32, 6, 2),
            AttnShape::Decode48 => (3, 2, 32, 2, 2),
            AttnShape::Wide64 => (4, 1, 16, 4, 0),
            AttnShape::Prompt128 => (8, 1, 32, 0, 0),
        }
    }

    pub const fn threads(self, head_dim: u32, turing: bool) -> u32 {
        let (mt, cg, _, xw, _) = self.layout(head_dim, turing);
        32 * (mt * cg + xw)
    }

    /// The vectors an item of this shape may have on a device whose blocks may ask for
    /// `shared_limit` bytes of shared memory: [`AttnShape::max_vecs`] (fewer for the prompt
    /// kernel with fewer warps), or 0 where the kernel does not fit (Decode48 and Wide64 on
    /// Turing at a head size of 256). The planner cuts the items of more vectors by rows
    /// ([`PlanConfig::held_vecs`]).
    pub const fn vecs_held(self, head_dim: u32, turing: bool, shared_limit: u32) -> u32 {
        if self.smem_bytes(head_dim, turing) > shared_limit {
            return 0;
        }
        match self {
            AttnShape::Prompt128 => 16 * self.layout(head_dim, turing).0,
            _ => self.max_vecs(),
        }
    }

    /// Whether the prompt kernel that computes the scores in integers (`ares_attn_d*_p128i`)
    /// fits a device whose blocks may ask for `shared_limit` bytes: its queries take twice the
    /// bytes of the f16 kernel's tiles. Where it does not (Turing at a head size of 256), the
    /// f16 prompt kernel takes the converted items too.
    pub const fn integer_prompt_fits(head_dim: u32, turing: bool, shared_limit: u32) -> bool {
        Self::prompt_smem_bytes(head_dim, turing, true) <= shared_limit
    }

    pub fn kernel_name(self, head_dim: u32) -> String {
        let suffix = match self {
            AttnShape::Decode8 => "s8",
            AttnShape::Decode16 => "s16",
            AttnShape::Decode48 => "s48",
            AttnShape::Wide64 => "w64",
            AttnShape::Prompt128 => "p128",
        };
        format!("ares_attn_d{head_dim}_{suffix}")
    }

    /// Bytes of shared memory per raw stage and side: the larger of a chunk of
    /// q8 rows and 16 rows of f16.
    pub const fn rawcap(self, head_dim: u32, turing: bool) -> u32 {
        let (_, _, chunk, _, _) = self.layout(head_dim, turing);
        let q8 = chunk * (head_dim / 32 * 34);
        let f16 = 16 * 2 * head_dim;
        (if q8 > f16 { q8 } else { f16 }).div_ceil(16) * 16
    }

    /// Dynamic shared memory of a launch: the layout of `attn_body` in
    /// `kernels/attn_kernel.cuh`. For the prompt kernel that of its kernel with integer
    /// scores, the larger of its two, except on Turing at a head size of 256, where that one
    /// does not fit ([`AttnShape::integer_prompt_fits`]): there that of the f16 kernel.
    pub const fn smem_bytes(self, head_dim: u32, turing: bool) -> u32 {
        let (mt, cg, chunk, _, nvw) = self.layout(head_dim, turing);
        if let AttnShape::Prompt128 = self {
            return Self::prompt_smem_bytes(head_dim, turing, !(turing && head_dim == 256));
        }
        let rows = if nvw > 0 {
            let r = mt * nvw * 8;
            if r < 16 { 16 } else { r }
        } else {
            16 * mt
        };
        let me = if rows <= 16 { 32 } else { 4 };
        (rows + 2 * chunk) * (head_dim + 8) * 2
            + 4 * self.rawcap(head_dim, turing)
            + 3 * chunk * 3 * 4
            + 3 * (me + 1) * 4
            + rows * 4
            + rows * me * 4
            + 16
            + mt * cg * nvw * 8 * 24 * 2
            + 64
    }

    /// `prompt_smem_bytes` of `kernels/attn_prompt.cuh`: with `integer` the queries as
    /// integers (two bytes a value), two K tiles of codes, a V tile of f16, the scales of K of
    /// both tiles, and the tile mean of K as three rows of codes with a scale per group;
    /// otherwise the queries and a K and a V tile in f16.
    pub const fn prompt_smem_bytes(head_dim: u32, turing: bool, integer: bool) -> u32 {
        let (mt, _, chunk, _, _) = AttnShape::Prompt128.layout(head_dim, turing);
        let queries = 16 * mt * head_dim * 2;
        if integer {
            queries
                + 2 * chunk * head_dim
                + chunk * head_dim * 2
                + 2 * (head_dim / 32) * chunk * 4
                + 3 * head_dim
                + (head_dim / 32) * 4
        } else {
            queries + 2 * chunk * head_dim * 2
        }
    }
}

/// How the planner cuts the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanConfig {
    /// Blocks to aim for in a launch; a decode step is cut into pieces until
    /// there are about this many (two to four per multiprocessor).
    pub target_blocks: u32,
    /// The fewest cells a piece of a range list is cut into.
    pub min_piece_cells: u32,
    /// The most pieces a row is cut into: bounds the state scratch.
    pub max_pieces: u32,
    /// The fewest cells of a prefix that several sequences share for which their rows
    /// read it together as one item.
    pub min_shared_cells: u32,
    /// Blocks of the prompt kernel ([`AttnShape::Prompt128`]) that run at once:
    /// [`PROMPT_BLOCKS_PER_MULTIPROCESSOR`] on each multiprocessor, or as many as the device
    /// holds, measured at load (`AttentionKernels::plan_config`). The converted cells of a
    /// prompt's tiles are cut into as many pieces as make the fewest, fullest waves of them.
    pub prompt_blocks: u32,
    /// The waves of those blocks that the tiles of a prompt's rows may take pieces for
    /// ([`PlanConfig::prompt_budget`]): [`PROMPT_WAVES`], or 0 for a model whose dense steps end
    /// after few cells (Flash-Next's), where more pieces than the budget's are not worth the
    /// partial states they reserve.
    pub prompt_waves: u32,
    /// The vectors an item of each shape ([`AttnShape::ALL`]) may have on this device, at a
    /// head size of 256 and of 128 ([`AttnShape::vecs_held`]): each shape's own
    /// ([`AttnShape::max_vecs`]), except on Turing at 256, whose 64 KiB of shared memory per
    /// block hold 64 vectors in the prompt kernel and none in Decode48 and Wide64. The planner
    /// cuts an item of more vectors by rows (`fit_items`).
    pub held_vecs: [[u32; 5]; 2],
}

/// Each shape's own vectors ([`AttnShape::max_vecs`]), at both head sizes.
const ALL_VECS: [[u32; 5]; 2] = {
    let own = [
        AttnShape::ALL[0].max_vecs(),
        AttnShape::ALL[1].max_vecs(),
        AttnShape::ALL[2].max_vecs(),
        AttnShape::ALL[3].max_vecs(),
        AttnShape::ALL[4].max_vecs(),
    ];
    [own, own]
};

impl PlanConfig {
    pub fn for_multiprocessors(sm: u32) -> Self {
        Self {
            target_blocks: 3 * sm,
            min_piece_cells: 256,
            max_pieces: 64,
            min_shared_cells: 512,
            prompt_blocks: sm * PROMPT_BLOCKS_PER_MULTIPROCESSOR,
            prompt_waves: PROMPT_WAVES,
            held_vecs: ALL_VECS,
        }
    }

    /// [`PlanConfig::held_vecs`] for heads of `head_dim` values.
    fn held(&self, head_dim: u32) -> [u32; 5] {
        self.held_vecs[usize::from(head_dim != 256)]
    }

    /// The shape whose items of rows of `q_per_kv` vectors this device's kernels hold in no
    /// shape the planner cuts them into (`target_of`), at a head size of `head_dim`: None where
    /// every item the planner makes has a kernel. On Turing at a head size of 256, rows of more
    /// than 16 query heads a KV head (Decode48 and Wide64 do not run there, the prompt kernel
    /// holds 64 vectors and no smaller shape a row). The pipelines refuse such a model when its
    /// attention opens (`AttentionKernels::check`), not at its first step.
    pub fn unheld(&self, head_dim: u32, q_per_kv: u32) -> Option<AttnShape> {
        let (g, held) = (q_per_kv.max(1), self.held(head_dim));
        let last = AttnShape::ALL.len() - 1;
        if g > AttnShape::ALL[last].max_vecs() {
            return Some(AttnShape::ALL[last]);
        }
        // A row goes to every shape that holds its vectors, alone or with others.
        (0..AttnShape::ALL.len())
            .filter(|s| AttnShape::ALL[*s].max_vecs() >= g)
            .find(|s| target_of(*s, g, held).is_none())
            .map(|s| AttnShape::ALL[s])
    }

    /// The most items one item of the planner becomes when `fit_items` cuts it to
    /// [`PlanConfig::held_vecs`], for `q_per_kv` vectors a row: 1 where every shape holds its
    /// own vectors.
    pub fn cut_items_bound(&self, q_per_kv: u32) -> u64 {
        let g = q_per_kv.max(1);
        let mut most = 1;
        for held in self.held_vecs {
            for (shape, own) in AttnShape::ALL.into_iter().enumerate() {
                if held[shape] >= own.max_vecs() {
                    continue;
                }
                let rows = (own.max_vecs() / g).max(1);
                let per = match target_of(shape, g, held) {
                    Some(target) => held[target] / g,
                    None => continue,
                };
                most = most.max(u64::from(rows.div_ceil(per.max(1))));
            }
        }
        most
    }

    /// The pieces the tiles of a prompt's rows ([`AttnShape::Prompt128`]) of a step may take
    /// per KV head, in all: `prompt_waves` waves of the prompt kernel's blocks over the
    /// heads, or the budget of pieces (`target_blocks` over the heads) where that is more.
    /// The budget is three blocks per multiprocessor, for the decode kernels; the prompt
    /// kernel holds one, so on a device with several KV heads the budget alone gave the
    /// tiles of a long prompt's steps too few waves (issue #15). How much of it a step
    /// takes, `prompt_pieces` decides.
    pub fn prompt_budget(&self, kv_heads: u32) -> u64 {
        let heads = u64::from(kv_heads.max(1));
        let budget = u64::from((self.target_blocks / kv_heads.max(1)).max(1));
        budget.max(u64::from(self.prompt_waves) * u64::from(self.prompt_blocks) / heads)
    }

    /// The most state slots ([`Plan::state_slots`]) a plan of [`Planner::finish`] takes for
    /// `kv_heads` KV heads of `q_per_kv` query heads each, in steps of at most `rows` rows
    /// of at most `sequences` sequences, of which at most `alone` rows are planned as alone
    /// ([`Planner::window`]: a generated row, the rows of draft windows). `mean` says that
    /// the formats keep exact and converted entries (a tile mean): a piece is of one kind,
    /// and a row reads the exact first tile, converted tiles and the exact newest ones.
    ///
    /// A row with more than one piece takes a slot per piece. The rows of a prompt are cut
    /// into tiles of `per` rows (64 vectors of queries), and a tile gets pieces in proportion
    /// to its cells, at least one: over all tiles at most the budget (`target_blocks` over
    /// the heads; for the tiles of the prompt kernel [`PlanConfig::prompt_budget`], which is
    /// at least as much) and one per tile. A tile whose cells are of two or three runs of kinds
    /// has a piece more for every run after the first (one more for the cells of a prefix
    /// that sequences read together, whose tiles are full and whose newest are converted),
    /// and a row whose sequence reads a prefix with others has the pieces of both its
    /// tiles: so `per` times the budget and two tiles per sequence, and two (with a tile
    /// mean five) slots a row. A row alone has the budget (at most `max_pieces`) and two
    /// more with a tile mean. Checked against random steps
    /// (`bound_tests::the_state_slots_stay_in_their_bound`).
    pub fn state_slots_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64 {
        let budget = u64::from((self.target_blocks / kv_heads.max(1)).max(1));
        let per = u64::from((128 / q_per_kv.max(1)).max(1)).min(u64::from(rows.max(1)));
        let (row_pieces, extra) = if mean { (5, 2) } else { (2, 0) };
        let prompts = per * (self.prompt_budget(kv_heads) + 2 * u64::from(sequences))
            + row_pieces * u64::from(rows);
        let alone_pieces = budget.min(u64::from(self.max_pieces)) + extra;
        prompts + u64::from(alone) * alone_pieces
    }

    /// The most state slots one row takes in a plan of [`Planner::finish`] when no sequence
    /// is longer than `cells` cells: a piece is of whole entries ([`ENTRY_CELLS`]), and a
    /// row whose sequence reads a prefix with others has the pieces of the prefix and those
    /// of its own cells, which may cut an entry between them. For short sequences this is
    /// far below [`PlanConfig::state_slots_bound`]'s share of a row (a tile of a prompt
    /// with the whole budget). Checked against random steps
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
    /// into tiles of up to 128 query vectors, those of a shared prefix into chunks as
    /// wide: per window at most one more than the rows over a tile's rows. The tiles and
    /// chunks share the budget (the prompt kernel's tiles [`PlanConfig::prompt_budget`],
    /// which is at least as much) in proportion to their cells, and each has at least one
    /// piece and one more for every run of a kind of entry (one run, or three with a tile
    /// mean); a tile of rows alone has the budget (at most `max_pieces`) and the runs. A
    /// row takes 16 bytes and at most 8 in the lists of rows, and each of the four arrays
    /// is padded to 16 bytes. Checked against random steps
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
        let per = u64::from((128 / q_per_kv.max(1)).max(1));
        let runs = if mean { 3 } else { 1 };
        let (rows, windows) = (u64::from(rows), 2 * u64::from(sequences));
        let tiles = 2 * (rows.div_ceil(per) + windows);
        let alone_pieces = budget.min(u64::from(self.max_pieces)) + runs;
        let pieces =
            self.prompt_budget(kv_heads) + tiles * (1 + runs) + u64::from(alone) * alone_pieces;
        let items = 48 * u64::from(kv_heads.max(1)) * self.cut_items_bound(q_per_kv);
        pieces * (items + 12) + rows * (16 + 8) + 4 * 16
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
    /// The tile whose entry the rows take from here, not from the table.
    swap: Option<(u32, u32)>,
}

/// Consecutive rows of a sliding-window layer, starting at cell `pos0`, read by the prompt
/// kernel over aligned prompt tiles with a per-row sliding mask (`window` in the item).
#[derive(Debug)]
struct Sliding {
    table: u32,
    kinds: Vec<bool>,
    first_row: u32,
    n_rows: u32,
    pos0: u32,
    window: u32,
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
    /// The tile whose entry the row takes from here, not from the table.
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
    sliding: Vec<Sliding>,
    sparse: Vec<Sparse>,
    n_rows: u32,
}

impl Planner {
    /// A planner for a step of `n_rows` rows.
    pub fn new(geo: CacheGeometry, cfg: PlanConfig, n_rows: u32) -> Self {
        Self { geo, cfg, dense: Vec::new(), sliding: Vec::new(), sparse: Vec::new(), n_rows }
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
    /// generated without drafts): every row gets the pieces and the kernel it
    /// has as the only row of a step, and so the same bits. The window reads
    /// nothing together with other sequences.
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

    /// Consecutive rows `first_row..first_row + n_rows` of a sequence starting at cell `pos0`,
    /// each seeing only its newest `window` cells up to its own position. Rows whose vectors fit
    /// an item of the prompt kernel (`AttnShape::Prompt128`) are grouped into prompt tiles of
    /// rows; the remaining few rows are planned one by one as sparse rows. `entries` is the host
    /// copy of the sequence's table covering the cells up to the last row.
    pub fn sliding(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        window: u32,
    ) {
        let need = (pos0 + n_rows).div_ceil(ENTRY_CELLS) as usize;
        assert!(
            entries.len() >= need,
            "the table has {} entries, {need} are needed",
            entries.len()
        );
        assert!(window > 0, "a sliding window needs at least one cell");
        let g = self.geo.q_per_kv.max(1);
        let prompt_held = self.cfg.held(self.geo.head_dim)
            [AttnShape::ALL.iter().position(|s| *s == AttnShape::Prompt128).unwrap()];
        let per = (AttnShape::Prompt128.max_vecs() / g).max(1);
        let min_rows = AttnShape::Decode48.max_vecs() / g + 1;
        if prompt_held >= g && per >= min_rows && n_rows >= min_rows {
            let full = n_rows / per;
            let leftover = n_rows % per;
            let grouped = if leftover >= min_rows { n_rows } else { full * per };
            if leftover >= min_rows || full > 0 {
                let kinds = Self::kinds(&entries[..need]);
                self.sliding.push(Sliding {
                    table,
                    kinds,
                    first_row,
                    n_rows: grouped,
                    pos0,
                    window,
                });
            }
            if grouped < n_rows {
                for i in grouped..n_rows {
                    let pos = pos0 + i;
                    let first = window_start(pos, window);
                    self.sparse(
                        table,
                        entries,
                        first_row + i,
                        pos,
                        std::slice::from_ref(&(first..pos + 1)),
                    );
                }
            }
            return;
        }
        for i in 0..n_rows {
            let pos = pos0 + i;
            let first = window_start(pos, window);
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
    /// draft that differs by a bit costs no more than its acceptance): it gets the pieces and
    /// the kernel it has as the only row of a step, so the same bits. `swap` names one tile and
    /// the entry the row reads it from instead of the table's, as in [`Planner::window`].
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
    /// A kernel walks an item's cells in the order of its ranges, in chunks counted from the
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
    /// is cheaper than apart, by the cost of a cell in the kernel each tile runs on: a
    /// tile of up to 8 vectors over quantized K and V runs on the direct kernel, every
    /// other on the tensor-core kernels, which take 1.6 to 3 times as long per cell
    /// (measured at 262144 cells: `q8` 1.6 to 1.75, `q6`/`q5` 2.6, `q4` 2.3 to 3.0).
    /// Counted as 2.5: two sequences of one row share with an `f16` format and stay
    /// apart with quantized ones, three or more always share.
    fn shared_prefixes(&self, g: u32) -> Vec<Share> {
        let quantized = self.geo.k.id() != 0 && self.geo.v.id() != 0;
        // cost of a cell of a tile of `rows` rows, in halves of the direct kernel's
        let cost = |rows: u32| -> u32 {
            if quantized && rows * g <= AttnShape::Decode8.max_vecs() { 2 } else { 5 }
        };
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
                let tiles = |n: u32| -> u32 {
                    let per = rows_per_tile(n, g);
                    n.div_ceil(per) * cost(per.min(n))
                };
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
                share.rows.len().div_ceil(rows_per_tile(share.rows.len() as u32, g) as usize);
            work += u64::from(share.cells) * chunks as u64;
        }
        for (i, d) in self.dense.iter().enumerate().filter(|(_, d)| !d.alone) {
            let from = shares.iter().find(|s| s.members.contains(&i)).map_or(0, |s| s.cells);
            for (r, n) in row_tiles(d.n_rows, g) {
                work += u64::from(d.pos0 + r + n - from);
            }
        }
        for s in &self.sliding {
            let per = (AttnShape::Prompt128.max_vecs() / g.max(1)).max(1);
            let mut r = 0;
            while r < s.n_rows {
                let n = per.min(s.n_rows - r);
                let pos0 = s.pos0 + r;
                let start = (window_start(pos0, s.window) / 32) * 32;
                work += u64::from(pos0 + n - start);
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
            let per = rows_per_tile(share.rows.len() as u32, g) as usize;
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
                b.items(first.table, row0, chunk.len() as u32, &pieces, 0, true, false, None, None);
            }
        }
        for d in self.dense.iter().filter(|d| d.alone) {
            // Rows share a tile while they have the same pieces, which are a
            // function of the entries a row reads, and while their vectors fit
            // the decode shapes of the kernel.
            let per = (AttnShape::Decode48.max_vecs() / g).max(1);
            let mut r = 0;
            while r < d.n_rows {
                let pos = d.pos0 + r;
                let entry_end = (pos / ENTRY_CELLS + 1) * ENTRY_CELLS;
                let n = per.min(d.n_rows - r).min(entry_end - pos);
                let pieces = Self::pieces_of_entries(&d.kinds, 0..pos + n, alone_pieces);
                b.tile(d.table, d.first_row + r, n, pos, pieces, true, 0, Some(d.swap), None);
                r += n;
            }
        }
        // The tiles of the prompt kernel (more vectors than the decode shapes hold) get the
        // same number of pieces each: the one that runs them in the fewest, fullest waves of
        // blocks, within the budget.
        let (mut prompt_tiles, mut prompt_cells, mut longest) = (0u32, 0u64, 0u64);
        for (i, d) in self.dense.iter().enumerate().filter(|(_, d)| !d.alone) {
            let from = shares.iter().find(|s| s.members.contains(&i)).map_or(0, |s| s.cells);
            for (r, n) in row_tiles(d.n_rows, g) {
                if n * g > AttnShape::Decode48.max_vecs() {
                    prompt_tiles += 1;
                    let cells = u64::from(d.pos0 + r + n - from);
                    prompt_cells += cells;
                    longest = longest.max(cells);
                }
            }
        }
        for s in &self.sliding {
            let per = (AttnShape::Prompt128.max_vecs() / g.max(1)).max(1);
            let mut r = 0;
            while r < s.n_rows {
                let n = per.min(s.n_rows - r);
                let pos0 = s.pos0 + r;
                let start = (window_start(pos0, s.window) / 32) * 32;
                let cells = u64::from(pos0 + n - start);
                prompt_tiles += 1;
                prompt_cells += cells;
                longest = longest.max(cells);
                r += n;
            }
        }
        // Their share of a budget, in proportion to their cells as `pieces_for` gives the budget
        // to the other tiles.
        let share = |budget: u64| -> u32 {
            ((budget * prompt_cells / work.max(1)) as u32 / prompt_tiles.max(1))
                .clamp(1, max_pieces)
        };
        let overhead = if geo.k == CacheFormat::F16 || geo.v == CacheFormat::F16 {
            PIECE_OVERHEAD_CELLS_F16
        } else {
            PIECE_OVERHEAD_CELLS
        };
        let prompt_pieces = prompt_pieces(
            PromptTiles {
                tiles: prompt_tiles,
                cells: prompt_cells,
                longest,
                heads: h,
                blocks: self.cfg.prompt_blocks,
            },
            share(budget),
            share(self.cfg.prompt_budget(h)),
            overhead,
        );
        for (i, d) in self.dense.iter().enumerate().filter(|(_, d)| !d.alone) {
            let from = shares.iter().find(|s| s.members.contains(&i)).map_or(0, |s| s.cells);
            for (r, n) in row_tiles(d.n_rows, g) {
                let last = d.pos0 + r + n - 1;
                let wanted = if n * g > AttnShape::Decode48.max_vecs() {
                    prompt_pieces
                } else {
                    pieces_for(u64::from(last + 1 - from))
                };
                let pieces = Self::pieces_of_entries(&d.kinds, from..last + 1, wanted);
                b.tile(
                    d.table,
                    d.first_row + r,
                    n,
                    d.pos0 + r,
                    pieces,
                    true,
                    shared_pieces[i] as u32,
                    None,
                    None,
                );
            }
        }
        // Sliding-window prompt rows: tiles of rows read their windows together through the
        // prompt kernel's sliding mask, one aligned range from the earliest window's start to the
        // last row's cell. The pieces are whole entries of one kind, sharing the prompt budget
        // with the dense prompt tiles (at least one piece, up to one per entry).
        for s in &self.sliding {
            let per = (AttnShape::Prompt128.max_vecs() / g.max(1)).max(1);
            let mut r = 0;
            while r < s.n_rows {
                let n = per.min(s.n_rows - r);
                let pos0 = s.pos0 + r;
                let start = (window_start(pos0, s.window) / 32) * 32;
                let end = pos0 + n;
                let pieces = Self::pieces_of_entries(&s.kinds, start..end, prompt_pieces);
                b.tile(s.table, s.first_row + r, n, pos0, pieces, true, 0, None, Some(s.window));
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
            b.tile(s.table, s.row, 1, s.pos, pieces, false, 0, s.alone.then_some(s.swap), None);
        }
        let Builder { mut plan, groups, next_slot, .. } = b;
        let groups = fit_items(groups, g, self.cfg.held(geo.head_dim));
        for (shape, mut items) in AttnShape::ALL.into_iter().zip(groups) {
            if items.is_empty() {
                continue;
            }
            // The heaviest items first. Where the two kinds of entry run on different
            // kernels (up to 8 vectors over quantized K and V: converted entries on the
            // direct kernel, exact ones on the tensor cores) each kind is a launch of its
            // own, the converted items first; otherwise one launch takes both.
            // Items that must run on the tensor cores go with the exact ones.
            // The same for the prompt kernel, whose converted items compute their scores in
            // integers when K is quantized.
            let split = (shape == AttnShape::Decode8 && geo.k.id() != 0 && geo.v.id() != 0)
                || (shape == AttnShape::Prompt128 && geo.k.id() != 0);
            // The prompt kernel's items piece by piece, then KV head: the blocks that run at
            // once read the same cells, which the L2 cache then holds for all of them.
            if shape == AttnShape::Prompt128 {
                items.sort_by_key(|i| {
                    (i.flags & ITEM_SLIDING != 0, split && !i.direct(), i.slot, i.kv_head, i.row0)
                });
            } else {
                items.sort_by_key(|i| (split && !i.direct(), std::cmp::Reverse(i.total)));
            }
            // One launch per contiguous run of items with the same sliding flag and, where the
            // converted and exact kinds run on different kernels, the same kind.
            let start = plan.items.len();
            let mut parts = Vec::new();
            let mut at = 0;
            while at < items.len() {
                let sliding = items[at].flags & ITEM_SLIDING != 0;
                let direct = items[at].direct();
                let mut end = at + 1;
                while end < items.len()
                    && (items[end].flags & ITEM_SLIDING != 0) == sliding
                    && (!split || items[end].direct() == direct)
                {
                    end += 1;
                }
                parts.push(start + at..start + end);
                at = end;
            }
            plan.items.extend(items);
            for part in parts {
                plan.groups.push((shape, part));
            }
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
    groups: [Vec<AttnItem>; 5],
    next_slot: u32,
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
        alone: Option<Option<(u32, u32)>>,
        sliding: Option<u32>,
    ) {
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
        self.items(table, first_row, n_rows, &pieces, before, causal, single, alone, sliding);
    }

    /// Emits one item per piece and KV head for the `n_rows` rows listed in `row_ids`
    /// from `row0` on. The pieces are the rows' pieces `slot0` and following. `alone`
    /// is given for rows planned as alone ([`Planner::window`]), with their swapped
    /// tile: their items are bound to the tensor-core kernels.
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
        alone: Option<Option<(u32, u32)>>,
        sliding: Option<u32>,
    ) {
        let (swap_tile, swap_entry) =
            alone.flatten().map_or((0, 0), |(tile, entry)| (tile + 1, entry));
        let vecs = n_rows * self.g;
        let shape = AttnShape::ALL
            .iter()
            .position(|s| vecs <= s.max_vecs())
            .expect("at most 128 vectors per item");
        for (slot, piece) in pieces.iter().enumerate() {
            // More vectors than the decode shapes hold: the prompt kernel takes an item of
            // one range that starts at a multiple of its chunk, the wide kernel any other.
            let prompt = piece.ranges.len() == 1 && piece.ranges[0].start.is_multiple_of(32);
            let shape = if vecs <= AttnShape::Decode48.max_vecs() {
                shape
            } else if prompt {
                4
            } else {
                assert!(
                    vecs <= AttnShape::Wide64.max_vecs(),
                    "at most 64 vectors per item of ranges"
                );
                3
            };
            if let Some(window) = sliding {
                assert_eq!(shape, 4, "a sliding item runs on the prompt kernel (shape Prompt128)");
                assert!(window > 0, "a sliding item needs a window");
            }
            // An item reads the entries of one kind: the swapped tile in an item of the other
            // would send the kernel to a slot by a page's number, or to a page by a slot's.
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
                        | (if single { ITEM_FINAL } else { 0 })
                        | (if alone.is_some() { ITEM_TENSOR } else { 0 })
                        | (if sliding.is_some() { ITEM_SLIDING } else { 0 }),
                    slot: slot0 + slot as u32,
                    swap_tile,
                    swap_entry,
                    window: sliding.unwrap_or(0),
                });
            }
        }
    }
}

/// Cells a piece of the prompt kernel costs besides its cells, over quantized K and V: loading the
/// queries, writing a partial state and merging it. Measured 2026-11-30 with every number of
/// pieces forced (`docs/dev/experiments/kernel-profile.md`, "Lever 5: the pieces of a prompt's
/// tiles"): it is the ratio of two kinds of a block's own work, so a property of the kernel more
/// than of the card, and 384 to 512 cells choose as well on an RTX 4070 as on an RTX 3060.
const PIECE_OVERHEAD_CELLS: u64 = 448;

/// The same where K or V is `f16`, whose cells cost about twice as much each, so that the same
/// work is worth half the cells (measured the same way).
const PIECE_OVERHEAD_CELLS_F16: u64 = 224;

/// Cells a piece costs in [`prompt_pieces`]' cut within the budget of the decode kernels.
const BUDGET_OVERHEAD_CELLS: u64 = 64;

/// Costs that differ by less than one part in this many are alike. The waves are a model: it
/// does not know that the blocks of a launch of several waves drift apart and so read less of
/// their cells from the L2 cache.
const PIECE_MARGIN: u64 = 20;

/// The same for a cut of fewer pieces than the budget's. What it saves are the overheads of its
/// pieces, and those are the model's least certain part: a cut of fewer pieces that the model has
/// 5 % cheaper was measured up to 6 % slower.
const FEWER_PIECES_MARGIN: u64 = 10;

/// Blocks of the prompt kernel a multiprocessor holds: its 8 warps of up to 255 registers a
/// thread take the 64 Ki registers of a multiprocessor of every class of NVIDIA's built (HIP's
/// multiprocessor is a pair of compute units, which holds two). The count of
/// [`PlanConfig::for_multiprocessors`]; `AttentionKernels::plan_config` has the device's own,
/// measured at load from its registers and shared memory.
pub const PROMPT_BLOCKS_PER_MULTIPROCESSOR: u32 = 1;

/// The waves of the prompt kernel's blocks the tiles of a step's prompt may take
/// ([`PlanConfig::prompt_waves`]): with seven, the blocks a last wave leaves idle cost at
/// most a seventh of the launch. Whether a step's cut takes that many is `prompt_pieces`'
/// choice.
pub const PROMPT_WAVES: u32 = 7;

/// The tiles of the prompt kernel in a step: how many, their cells in all and those of the
/// longest, the KV heads each is read for, and the blocks of the kernel that run at once.
#[derive(Clone, Copy)]
struct PromptTiles {
    tiles: u32,
    cells: u64,
    longest: u64,
    heads: u32,
    blocks: u32,
}

impl PromptTiles {
    /// What a cut into `pieces` pieces a tile costs: the waves of blocks it takes, times the
    /// cells of a piece and the `overhead` a piece has besides them.
    fn cost(&self, pieces: u32, overhead: u64) -> u64 {
        let units = u64::from(self.tiles) * u64::from(self.heads.max(1));
        let cells = self.cells.div_ceil(u64::from(self.tiles.max(1)));
        let waves = (units * u64::from(pieces)).div_ceil(u64::from(self.blocks.max(1)));
        waves * (cells.div_ceil(u64::from(pieces)) + overhead)
    }
}

/// Pieces per tile of the prompt kernel. The cut to beat is the one that fills the waves best
/// within the tiles' share of the budget of the decode kernels, `budget` pieces. Of the cuts
/// within their share of the prompt budget, `most` pieces, the one of the fewest pieces that
/// costs at most one part in [`PIECE_MARGIN`] more than the cheapest takes its place if it is
/// clearly cheaper: by one part in [`PIECE_MARGIN`] if it has more pieces, by one in
/// [`FEWER_PIECES_MARGIN`] if it has fewer. It never has fewer where the longest tile has more
/// than half as many cells again as the mean (a wide step after a short history): the cost takes
/// the tiles for alike, but the few blocks of such a cut wait for the longest (measured up to 10 %
/// slower than the budget's cut).
fn prompt_pieces(step: PromptTiles, budget: u32, most: u32, overhead: u64) -> u32 {
    if step.tiles == 0 {
        return 1;
    }
    let most = most.max(budget).max(1);
    let first =
        (1..=budget.max(1)).min_by_key(|&p| (step.cost(p, BUDGET_OVERHEAD_CELLS), p)).unwrap_or(1);
    let cheapest = (1..=most).map(|p| step.cost(p, overhead)).min().unwrap_or(0);
    let fewest = (1..=most)
        .find(|&p| step.cost(p, overhead) <= cheapest + cheapest / PIECE_MARGIN)
        .unwrap_or(1);
    if fewest < first && 2 * step.longest * u64::from(step.tiles) > 3 * step.cells {
        return first;
    }
    let margin = if fewest < first { FEWER_PIECES_MARGIN } else { PIECE_MARGIN };
    let cheaper = step.cost(fewest, overhead) * margin <= step.cost(first, overhead) * (margin - 1);
    if cheaper { fewest } else { first }
}

/// The shape (index in [`AttnShape::ALL`]) that takes the items of shape `shape` whose vectors
/// its kernel on this device does not hold (`held`, [`PlanConfig::held_vecs`]), `g` vectors a
/// row: the shape itself where its kernel holds a row (the prompt kernel with fewer warps),
/// else the largest smaller one that does. None where no shape holds a row.
fn target_of(shape: usize, g: u32, held: [u32; 5]) -> Option<usize> {
    if held[shape] >= g {
        return Some(shape);
    }
    (0..shape).rev().find(|t| held[*t] >= g)
}

/// The items of `groups` cut to what this device's kernels of their shapes hold (`held`,
/// [`PlanConfig::held_vecs`]; `g` vectors a row): an item of more vectors becomes items of as
/// many of its rows as the kernel of its shape holds (`target_of`), the last one with the rest.
/// The pieces, slots and flags stay, so each state slot of a row is still written by one item;
/// the kernels read an item's rows from `row0` on. Where no shape holds a row the item stays,
/// and its launch is refused (`AttentionKernels::attend`).
fn fit_items(groups: [Vec<AttnItem>; 5], g: u32, held: [u32; 5]) -> [Vec<AttnItem>; 5] {
    if held == ALL_VECS[0] {
        return groups;
    }
    let mut out: [Vec<AttnItem>; 5] = Default::default();
    for (shape, items) in groups.into_iter().enumerate() {
        for item in items {
            let target = target_of(shape, g, held);
            match target {
                Some(target) if item.n_rows * g > held[shape] => {
                    let per = held[target] / g;
                    let mut r = 0;
                    while r < item.n_rows {
                        let n = per.min(item.n_rows - r);
                        out[target].push(AttnItem { row0: item.row0 + r, n_rows: n, ..item });
                        r += n;
                    }
                }
                _ => out[shape].push(item),
            }
        }
    }
    out
}

/// The first cell a row at `pos` sees with a sliding `window`: the newest `window` cells up to
/// the row's own.
fn window_start(pos: u32, window: u32) -> u32 {
    (pos + 1).saturating_sub(window)
}

/// The tiles of the `n_rows` rows of a prompt of `g` query heads a KV head, as (first row, rows):
/// as many as [`rows_per_tile`] makes, and as equal as they can be, the longer ones first. (With
/// full tiles and a rest, 512 rows of 6 heads were 24 tiles of 21 rows and one of 8. Its 48
/// vectors are a decode shape's, so a few blocks read the whole context for it in a launch of
/// their own: with 27 000 cells behind them, half as much again as the other tiles took on two
/// cards.)
fn row_tiles(n_rows: u32, g: u32) -> impl Iterator<Item = (u32, u32)> {
    let tiles = n_rows.div_ceil(rows_per_tile(n_rows, g).max(1)).max(1);
    let (rows, longer) = (n_rows / tiles, n_rows % tiles);
    (0..tiles)
        .map(move |t| (t * rows + t.min(longer), rows + u32::from(t < longer)))
        .filter(|(_, n)| *n > 0)
}

/// Rows per tile of a window: all of them while the vectors fit a decode shape (up to 48),
/// otherwise as many as make the fewest tiles of up to 128 vectors (the prompt kernel).
fn rows_per_tile(n_rows: u32, g: u32) -> u32 {
    if n_rows * g <= 48 {
        return n_rows;
    }
    let most = (128 / g).max(1);
    n_rows.div_ceil(n_rows.div_ceil(most))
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
                    assert!(item.n_rows * geo.q_per_kv <= AttnShape::Prompt128.max_vecs());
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
                            let sliding = item.flags & ITEM_SLIDING != 0;
                            let low = if sliding { window_start(pos, item.window) } else { 0 };
                            if cell <= pos && cell >= low {
                                seen[cell as usize] += 1;
                            } else if cell > pos {
                                assert!(
                                    item.flags & ITEM_CAUSAL != 0,
                                    "cell {cell} beyond row {row}"
                                );
                            } else {
                                assert!(sliding, "cell {cell} before the window of row {row}");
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
            // A launch is of one kernel: the direct one, or the tensor cores.
            if *shape == AttnShape::Decode8 && geo.k.id() != 0 && geo.v.id() != 0 {
                let direct = items[0].direct();
                assert!(items.iter().all(|i| i.direct() == direct));
            }
        }
    }

    #[test]
    fn rows_of_sequences_with_a_common_prefix_read_it_as_one_item() {
        let geo = geometry();
        let cfg = PlanConfig::for_multiprocessors(46);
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
        // The prefix of 40 entries is one tile of 3 rows (18 vectors), read once.
        let shared: Vec<&AttnItem> = plan.items.iter().filter(|i| i.n_rows == 3).collect();
        assert!(!shared.is_empty());
        let cells: u32 = shared.iter().filter(|i| i.kv_head == 0).map(|i| i.total).sum();
        assert_eq!(cells, 40 * ENTRY_CELLS);
        // No more blocks than the device holds at once, apart from the small tails.
        let large = plan.items.iter().filter(|i| i.total > 1024).count() as u32;
        assert!(large <= cfg.target_blocks, "{large} blocks");
    }

    /// What a plan has row `row` (the cell `pos`) read: per item of the row its KV head,
    /// its piece, its flags, and its ranges cut at the row's own cell.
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
        let cfg = PlanConfig::for_multiprocessors(28);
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

    /// The cells an item reads in the order the kernel walks them, each named by `name`.
    fn walked(plan: &Plan, item: &AttnItem, name: impl Fn(u32) -> u32) -> Vec<u32> {
        let ranges = &plan.ranges[item.ranges_off as usize..][..3 * item.n_ranges as usize];
        ranges.chunks(3).flat_map(|r| r[0]..r[1]).map(name).collect()
    }

    #[test]
    fn a_branch_of_a_tree_is_cut_as_the_row_alone_at_its_depth() {
        let geo = geometry();
        let cfg = PlanConfig::for_multiprocessors(28);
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
        let cfg = PlanConfig::for_multiprocessors(28);
        let entries: Vec<u32> = (0..80u32)
            .map(|e| if e == 0 || e >= 77 { 500 + e } else { e | CONVERTED_BIT })
            .collect();
        // 11 rows across the entry that begins at 9984, where the pieces of a row
        // change, and more vectors than one tile holds; next to them the rows of a
        // prompt and a row of a third sequence.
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
        // Rows share items where their pieces are the same: the four rows before the
        // new entry, and the seven after it (42 vectors, one tile).
        let rows_of = |row: u32| {
            let item = together.items.iter().find(|i| {
                together.row_ids[i.row0 as usize..(i.row0 + i.n_rows) as usize].contains(&row)
            });
            item.map(|i| i.n_rows)
        };
        assert_eq!((rows_of(30), rows_of(34), rows_of(40)), (Some(4), Some(7), Some(7)));
        // None of the window's items may run on the direct kernel, one row or many.
        let windows = together.items.iter().filter(|i| i.table != 80);
        assert!(windows.clone().count() > 0 && windows.clone().all(|i| !i.direct()));
    }

    #[test]
    fn a_sliding_row_alone_is_cut_as_the_row_alone_whatever_else_the_step_holds() {
        let geo = geometry();
        let cfg = PlanConfig::for_multiprocessors(28);
        let width = 2048u32;
        let (pos0, n) = (10_000u32, 8u32);
        let entries: Vec<u32> = (0..80u32).map(|e| (300 + e) | CONVERTED_BIT).collect();
        let other: Vec<u32> = (0..40u32).map(|e| (2000 + e) | CONVERTED_BIT).collect();
        let mut planner = Planner::new(geo, cfg, n + 30);
        planner.dense(80, &other, 0, 30, 4000);
        for r in 0..n {
            let pos = pos0 + r;
            let range = window_start(pos, width)..pos + 1;
            planner.sparse_alone(0, &entries, 30 + r, pos, std::slice::from_ref(&range), None);
        }
        let together = planner.finish();
        let mut tables = entries.clone();
        tables.extend(&other);
        let mut want: Vec<Want> = (0..30).map(|i| window(80, 4000 + i)).collect();
        want.extend((0..n).map(|r| {
            let pos = pos0 + r;
            (0u32, pos, std::iter::once(window_start(pos, width)..pos + 1).collect())
        }));
        check(&together, &geo, &tables, &want);
        for r in 0..n {
            let pos = pos0 + r;
            let first = window_start(pos, width);
            let range = first..pos + 1;
            let mut planner = Planner::new(geo, cfg, 1);
            planner.sparse_alone(0, &entries, 0, pos, std::slice::from_ref(&range), None);
            let alone = planner.finish();
            check(&alone, &geo, &entries, &[(0, pos, std::iter::once(range).collect())]);
            assert_eq!(seen(&together, 30 + r, pos), seen(&alone, 0, pos), "row {r}");
            assert_eq!(together.rows[(30 + r) as usize].n_slots, alone.rows[0].n_slots);
        }
        // An alone row gets the budget's pieces, and runs on the tensor-core kernels.
        let rows: Vec<&AttnItem> = together
            .items
            .iter()
            .filter(|i| i.table == 0 && i.kv_head == 0 && i.row0 == 30)
            .collect();
        assert!(rows.len() > 1, "the row is cut into the budget's pieces");
        assert!(rows.iter().all(|i| !i.direct()));
    }

    /// The nodes of a draft tree from the point on where a tile leaves the newest cells read it
    /// from the entry they are given, so their pieces are cut by that entry's kind. Until #469
    /// they were cut by the table's: an item for exact entries that named a converted one, whose
    /// page number the kernel took for a slot of the exact pool.
    #[test]
    fn a_row_of_a_tree_reads_a_tile_from_another_entry_in_an_item_of_its_kind() {
        let geo = CacheGeometry { k: CacheFormat::Q5, v: CacheFormat::Q5, ..geometry() };
        let cfg = PlanConfig::for_multiprocessors(28);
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
        let cfg = PlanConfig::for_multiprocessors(28);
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

    /// The tiles of a prompt step may take pieces for seven waves of the prompt kernel's
    /// blocks (issue #15), and take them where the waves are worth it: at the end of a long
    /// history.
    ///
    /// On 28 multiprocessors with three KV heads (the RTX 3060's share of the 27B at the
    /// owner's settings), a group of 256 rows at the end of 98 304 cells in `q5` cuts the
    /// converted cells of every tile into 5 pieces (the budget of the decode kernels gave 2),
    /// at the end of 8192 and 32 768 into the same 2. On 46 with one head (the RTX 4070's) the
    /// budget's 7 is kept from 8192 cells on and 3 are taken at 4096. On 46 with all four heads
    /// (one card) a step of 512 rows takes 3 at the end of 98 304 and of 32 768 cells, 2 at 8192
    /// and 1 at 1024 (the budget gave 1 in all of them), and 3 from 16 384 cells in `f16`, whose
    /// cells cost more.
    #[test]
    fn a_prompt_step_takes_the_pieces_that_are_worth_their_waves() {
        let (q, f) = (CacheFormat::Q5, CacheFormat::F16);
        for (format, sms, kv_heads, rows, hist, want) in [
            (q, 28, 3, 256, 98_304u32, 5),
            (q, 28, 3, 256, 32_768, 2),
            (q, 28, 3, 256, 8192, 2),
            (q, 46, 1, 256, 98_304, 7),
            (q, 46, 1, 256, 16_384, 7),
            (q, 46, 1, 256, 4096, 3),
            (q, 46, 4, 512, 98_304, 3),
            (q, 46, 4, 512, 32_768, 3),
            (q, 46, 4, 512, 8192, 2),
            (q, 46, 4, 512, 1024, 1),
            (f, 46, 4, 512, 16_384, 3),
            (f, 46, 4, 512, 1024, 1),
        ] {
            let geo =
                CacheGeometry { k: format, v: format, kv_heads, first_kv_head: 0, ..geometry() };
            let n_entries = (hist + rows).div_ceil(ENTRY_CELLS);
            // the first tile and the newest 256 cells exact, the others converted
            let entries: Vec<u32> = (0..n_entries)
                .map(
                    |e| if e == 0 || e * ENTRY_CELLS >= hist - 256 { e } else { e | CONVERTED_BIT },
                )
                .collect();
            let cfg = PlanConfig::for_multiprocessors(sms);
            let mut planner = Planner::new(geo, cfg, rows);
            planner.dense(0, &entries, 0, rows, hist);
            let plan = planner.finish();
            let want_rows: Vec<Want> = (0..rows).map(|i| window(0, hist + i)).collect();
            check(&plan, &geo, &entries, &want_rows);
            // The converted pieces of each tile: all are the prompt kernel's.
            let mut tiles = std::collections::BTreeMap::<u32, u32>::new();
            for (shape, range) in &plan.groups {
                let items = plan.items[range.clone()].iter();
                for item in items.filter(|i| i.kv_head == 0 && i.direct()) {
                    if *shape == AttnShape::Prompt128 {
                        *tiles.entry(item.row0).or_default() += 1;
                    }
                }
            }
            assert_eq!(tiles.len(), row_tiles(rows, geo.q_per_kv).count());
            assert!(
                tiles.values().all(|&n| n == want),
                "{sms} SMs, {kv_heads} heads, {hist} cells: {tiles:?}"
            );
        }
    }

    /// The tiles of a prompt's rows cover them once and differ by one row at most, so that no
    /// short last tile goes to a decode kernel, whose few blocks would read the whole context in
    /// a launch of their own.
    #[test]
    fn the_tiles_of_a_prompts_rows_are_as_equal_as_they_can_be() {
        for g in [1, 4, 6, 8, 12, 16] {
            for rows in 1..=1100u32 {
                let tiles: Vec<(u32, u32)> = row_tiles(rows, g).collect();
                let mut at = 0;
                for (first, n) in &tiles {
                    assert_eq!(*first, at, "{rows} rows of {g}");
                    at += n;
                }
                assert_eq!(at, rows);
                let (least, most) = (tiles.last().unwrap().1, tiles[0].1);
                assert!(most - least <= 1 && most * g <= 128, "{rows} rows of {g}: {tiles:?}");
                if tiles.len() > 1 {
                    let short = AttnShape::Decode48.max_vecs();
                    assert!(least * g > short, "{rows} rows of {g}: {tiles:?}");
                }
            }
        }
        assert_eq!(row_tiles(512, 6).map(|t| t.1).collect::<Vec<_>>(), {
            let mut want = vec![21; 12];
            want.extend([20; 13]);
            want
        });
    }

    /// A cut of fewer pieces than the budget's must be a tenth cheaper: on 46 multiprocessors
    /// with four KV heads the 13 tiles of 256 rows at the end of 512 cells keep the 2 pieces of
    /// the budget, where one is 5.5 % cheaper in the model (and was measured 5.6 % slower). At
    /// the end of 32 768 cells, where more pieces are 5 % cheaper or more, they take 4.
    #[test]
    fn fewer_pieces_than_the_budget_must_be_clearly_cheaper() {
        let step = |cells: u64| PromptTiles {
            tiles: 13,
            cells: 13 * cells,
            longest: cells,
            heads: 4,
            blocks: 46,
        };
        assert_eq!(prompt_pieces(step(652), 2, 6, PIECE_OVERHEAD_CELLS), 2);
        assert_eq!(prompt_pieces(step(32_908), 2, 6, PIECE_OVERHEAD_CELLS), 4);
        // A tenth cheaper is enough: at 340 cells a tile one piece takes the budget's 2's place.
        let short = step(340);
        let (one, two) = (short.cost(1, PIECE_OVERHEAD_CELLS), short.cost(2, PIECE_OVERHEAD_CELLS));
        assert!(one * 10 <= two * 9);
        assert_eq!(prompt_pieces(short, 3, 3, PIECE_OVERHEAD_CELLS), 1);
        // But not where the longest tile is far from the mean.
        let wide = |longest: u64| PromptTiles { longest, ..short };
        assert_eq!(prompt_pieces(wide(510), 3, 3, PIECE_OVERHEAD_CELLS), 1);
        assert_eq!(prompt_pieces(wide(511), 3, 3, PIECE_OVERHEAD_CELLS), 2);
    }

    /// The planner gives `prompt_pieces` the longest of a step's tiles: on 46 multiprocessors
    /// with one KV head, the 25 tiles of 512 rows after a short history read 149 to 640 cells at
    /// 128, the longest more than 1.5 times the mean, so they keep the budget's 3 pieces (a tile
    /// as many as its entries allow), where the cost alone takes 1 (measured 6 to 10 % slower on
    /// the RTX 4070).
    #[test]
    fn a_wide_step_after_a_short_history_keeps_the_pieces_of_the_budget() {
        for format in [CacheFormat::Q5, CacheFormat::Q8] {
            for hist in [64u32, 128, 192] {
                let geo = CacheGeometry {
                    k: format,
                    v: format,
                    kv_heads: 1,
                    first_kv_head: 0,
                    ..geometry()
                };
                let rows = 512;
                // a history this short is all exact (the newest 256 cells are)
                let entries: Vec<u32> = (0..(hist + rows).div_ceil(ENTRY_CELLS)).collect();
                let mut planner = Planner::new(geo, PlanConfig::for_multiprocessors(46), rows);
                planner.dense(0, &entries, 0, rows, hist);
                let plan = planner.finish();
                let want_rows: Vec<Want> = (0..rows).map(|i| window(0, hist + i)).collect();
                check(&plan, &geo, &entries, &want_rows);
                // pieces and cells of each tile of the prompt kernel
                let mut tiles = std::collections::BTreeMap::<u32, (u32, u32)>::new();
                for (shape, range) in &plan.groups {
                    let items = plan.items[range.clone()].iter();
                    for item in items.filter(|i| i.kv_head == 0) {
                        if *shape == AttnShape::Prompt128 {
                            let tile = tiles.entry(item.row0).or_default();
                            tile.0 += 1;
                            tile.1 += item.total;
                        }
                    }
                }
                assert_eq!(tiles.len(), 25, "{format:?} at {hist} cells");
                for (pieces, cells) in tiles.values() {
                    assert_eq!(
                        *pieces,
                        cells.div_ceil(ENTRY_CELLS).min(3),
                        "{format:?} at {hist} cells: {tiles:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_window_names_the_tile_it_reads_from_another_entry() {
        let geo = CacheGeometry { k: CacheFormat::Q4, v: CacheFormat::Q4, ..geometry() };
        let cfg = PlanConfig::for_multiprocessors(46);
        // Five entries, all exact; the rows read tile 1 from the converted entry 9.
        let entries: Vec<u32> = (0..5u32).map(|e| 100 + e).collect();
        let mut planner = Planner::new(geo, cfg, 4);
        planner.window(0, &entries, 0, 2, 510, None);
        planner.window(0, &entries, 2, 2, 512, Some((1, 9 | CONVERTED_BIT)));
        let plan = planner.finish();
        let swapped: Vec<&AttnItem> = plan.items.iter().filter(|i| i.swap_tile != 0).collect();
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

    #[test]
    fn two_rows_share_a_prefix_only_where_reading_it_together_is_cheaper() {
        // Two sequences of one row with the same 30 entries. Quantized, each row runs on
        // the direct kernel and a tile of two rows would not: they stay apart. With an f16
        // format every tile runs on the tensor cores: together.
        for (k, shared) in [(CacheFormat::Q8, false), (CacheFormat::F16, true)] {
            let geo = CacheGeometry { k, ..geometry() };
            let entries: Vec<u32> = (0..32u32).map(|e| e | CONVERTED_BIT).collect();
            let mut planner = Planner::new(geo, PlanConfig::for_multiprocessors(46), 2);
            planner.dense(0, &entries[..31], 0, 1, 3900);
            planner.dense(0, &entries, 1, 1, 4000);
            let plan = planner.finish();
            check(&plan, &geo, &entries, &[window(0, 3900), window(0, 4000)]);
            assert_eq!(plan.items.iter().any(|i| i.n_rows == 2), shared, "{k:?}");
        }
    }

    #[test]
    fn windows_without_a_common_prefix_and_lists_of_ranges_are_cut_as_before() {
        let geo = geometry();
        let cfg = PlanConfig::for_multiprocessors(28);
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

    /// [`PlanConfig::held_vecs`] of a Turing card (or a test build of its paths).
    fn turing_vecs() -> [[u32; 5]; 2] {
        [256, 128]
            .map(|d| AttnShape::ALL.map(|s| s.vecs_held(d, true, crate::TURING_SHARED_PER_BLOCK)))
    }

    /// The rows a device's kernels hold in no shape the planner cuts them into: on Turing at a
    /// head size of 256 those of more than 16 query heads a KV head, refused at load; elsewhere
    /// every row of up to 128.
    #[test]
    fn unheld_names_the_rows_no_kernel_holds() {
        let turing = PlanConfig { held_vecs: turing_vecs(), ..PlanConfig::for_multiprocessors(28) };
        let other = PlanConfig::for_multiprocessors(28);
        for g in 1..=128 {
            let expect = match g {
                ..=16 => None,
                17..=48 => Some(AttnShape::Decode48),
                49..=64 => Some(AttnShape::Wide64),
                _ => Some(AttnShape::Prompt128),
            };
            assert_eq!(turing.unheld(256, g), expect, "Turing, 256, {g}");
            assert_eq!(turing.unheld(128, g), None, "Turing, 128, {g}");
            assert_eq!(other.unheld(256, g), None, "other, 256, {g}");
        }
        assert_eq!(other.unheld(128, 129), Some(AttnShape::Prompt128));
        // Every geometry it lets through has a kernel for each item `fit_items` makes.
        for g in [1, 4, 6, 8, 12, 16] {
            for shape in 0..AttnShape::ALL.len() {
                if AttnShape::ALL[shape].max_vecs() >= g {
                    let target = target_of(shape, g, turing_vecs()[0]).unwrap();
                    assert!(turing_vecs()[0][target] >= g, "{g} {shape}");
                }
            }
        }
    }

    /// Turing's 64 KiB of shared memory per block: at a head size of 256 the prompt kernel
    /// takes 64 vectors and Decode48 and Wide64 none; at 128 every shape holds its own; and
    /// every kernel the host launches there fits. The other classes hold every shape.
    #[test]
    fn turing_holds_the_shapes_that_fit_its_shared_memory() {
        assert_eq!(turing_vecs(), [[8, 16, 0, 0, 64], [8, 16, 48, 64, 128]]);
        for d in [256, 128] {
            for shape in AttnShape::ALL {
                if shape.vecs_held(d, true, crate::TURING_SHARED_PER_BLOCK) > 0 {
                    assert!(shape.smem_bytes(d, true) <= crate::TURING_SHARED_PER_BLOCK);
                }
                // 99 KiB, an RTX 30, 40 or 50 card
                assert_eq!(shape.vecs_held(d, false, 101_376), shape.max_vecs(), "{shape:?} {d}");
                assert_eq!(shape.layout(d, false), shape.layout(128, false));
            }
        }
        assert!(!AttnShape::integer_prompt_fits(256, true, crate::TURING_SHARED_PER_BLOCK));
        assert!(AttnShape::integer_prompt_fits(128, true, crate::TURING_SHARED_PER_BLOCK));
        assert!(AttnShape::integer_prompt_fits(256, false, 101_376));
        // The prompt kernel's queries at 256 fill Turing's limit exactly.
        assert_eq!(AttnShape::Prompt128.smem_bytes(256, true), crate::TURING_SHARED_PER_BLOCK);
        assert_eq!(AttnShape::Prompt128.threads(256, true), 128);
        assert_eq!(AttnShape::Prompt128.threads(256, false), 256);
    }

    /// On Turing at a head size of 256 the items of a prompt, of a window and of a list of
    /// ranges are cut by rows to the vectors the kernels there hold, with every cell and
    /// state slot of a row as before; the plan of the other classes does not change.
    #[test]
    fn items_are_cut_to_the_vectors_turing_holds() {
        for (q_per_kv, rows) in [(6u32, 64u32), (8, 40), (5, 50), (9, 30), (16, 20)] {
            let geo = CacheGeometry { q_per_kv, ..geometry() };
            let mut plans = Vec::new();
            for held_vecs in [PlanConfig::for_multiprocessors(28).held_vecs, turing_vecs()] {
                let cfg = PlanConfig { held_vecs, ..PlanConfig::for_multiprocessors(28) };
                let mut tables = Vec::new();
                let mut want = Vec::new();
                let mut planner = Planner::new(geo, cfg, rows + 8 + 1);
                // a prompt of `rows` rows from cell 4096 on (32-aligned: the prompt kernel)
                let entries: Vec<u32> = (0..80u32)
                    .map(|e| if e == 0 || e >= 70 { 500 + e } else { e | CONVERTED_BIT })
                    .collect();
                planner.dense(0, &entries, 0, rows, 4096);
                want.extend((0..rows).map(|i| window(0, 4096 + i)));
                tables.extend(&entries);
                // a window of 8 rows alone (Decode48 and Wide64 where they run)
                let other: Vec<u32> = (0..40u32).map(|e| (3000 + e) | CONVERTED_BIT).collect();
                planner.window(80, &other, rows, 8, 3000, None);
                want.extend((0..8).map(|i| window(80, 3000 + i)));
                tables.extend(&other);
                // one row that sees a list of ranges
                let third: Vec<u32> = (0..20u32).map(|e| (6000 + e) | CONVERTED_BIT).collect();
                let ranges: Vec<Range<u32>> = (0..60u32).map(|i| i * 40..i * 40 + 4).collect();
                planner.sparse(120, &third, rows + 8, 2500, &ranges);
                want.push((120, 2500, ranges));
                tables.extend(&third);
                let plan = planner.finish();
                check(&plan, &geo, &tables, &want);
                let held = held_vecs[0];
                for (shape, range) in &plan.groups {
                    let index = AttnShape::ALL.iter().position(|s| s == shape).unwrap();
                    for item in &plan.items[range.clone()] {
                        assert!(
                            item.n_rows * q_per_kv <= held[index],
                            "G {q_per_kv}: {shape:?} with {} rows",
                            item.n_rows
                        );
                    }
                }
                let items = plan.items.len() as u64;
                plans.push((plan.state_slots, plan.rows.clone(), items));
            }
            // The same rows and slots, in as many more items as the bound allows.
            let (slots, rows_of, items) = &plans[0];
            let (turing_slots, turing_rows, turing_items) = &plans[1];
            assert_eq!((slots, rows_of), (turing_slots, turing_rows), "G {q_per_kv}");
            let cfg =
                PlanConfig { held_vecs: turing_vecs(), ..PlanConfig::for_multiprocessors(28) };
            assert!(*turing_items <= items * cfg.cut_items_bound(q_per_kv), "G {q_per_kv}");
            assert!(turing_items > items, "G {q_per_kv}: nothing was cut");
        }
    }
    /// Sliding-window rows of a prompt are read in prompt tiles of rows over an aligned
    /// range, each tile flagged with the window, and only the rows of each row's window reach it.
    /// With a tile mean the newest tiles are exact: the pieces are of one kind each.
    #[test]
    fn sliding_rows_are_prompt_tiles_with_a_window_flag() {
        for (format, exact_tiles) in [(CacheFormat::Q8, 0), (CacheFormat::Q6, 2)] {
            sliding_rows_of(format, exact_tiles);
        }
    }

    fn sliding_rows_of(format: CacheFormat, exact_tiles: usize) {
        let geo = CacheGeometry {
            k: format,
            v: format,
            head_dim: 128,
            kv_heads: 2,
            kv_total: 2,
            first_kv_head: 0,
            q_per_kv: 16,
        };
        let (pos0, rows, window) = (6000usize, 12usize, 2048usize);
        let tiles = (pos0 + rows).div_ceil(ENTRY_CELLS as usize);
        let mut entries = vec![CONVERTED_BIT | 1; tiles];
        entries[tiles - exact_tiles..].fill(1);
        let mut planner = Planner::new(geo, PlanConfig::for_multiprocessors(46), rows as u32);
        planner.sliding(0, &entries, 0, rows as u32, pos0 as u32, window as u32);
        let plan = planner.finish();
        let want: Vec<Want> = (pos0..pos0 + rows)
            .map(|pos| {
                (
                    0u32,
                    pos as u32,
                    std::iter::once(window_start(pos as u32, window as u32)..pos as u32 + 1)
                        .collect(),
                )
            })
            .collect();
        check(&plan, &geo, &entries, &want);
        let sliding: Vec<_> = plan.items.iter().filter(|i| i.flags & ITEM_SLIDING != 0).collect();
        assert!(!sliding.is_empty());
        assert!(sliding.iter().all(|i| i.window == window as u32), "window in the item");
        assert!(sliding.iter().all(|i| i.n_rows * geo.q_per_kv <= AttnShape::Prompt128.max_vecs()));
        // The tiles are 8 and 4 rows of 16 heads: both on the prompt kernel, one or more pieces
        // each and KV head.
        let tiles: std::collections::BTreeSet<_> =
            sliding.iter().map(|i| (i.row0, i.kv_head)).collect();
        assert_eq!(tiles.len(), 4, "two tiles of rows, two KV heads");
        assert!(sliding.iter().any(|i| {
            sliding.iter().filter(|j| j.row0 == i.row0 && j.kv_head == i.kv_head).count() > 1
        }));
        let prompt = plan.groups.iter().find(|(shape, _)| *shape == AttnShape::Prompt128);
        assert!(prompt.is_some(), "the prompt kernel takes the sliding tiles");
        // A range of the prompt kernel starts at a multiple of 32 cells.
        for item in &sliding {
            let start = plan.ranges[item.ranges_off as usize];
            assert_eq!(start % 32, 0, "range start {start} is aligned");
        }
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
            for (kv_heads, q_per_kv, sms) in
                [(1, 6, 28), (3, 6, 28), (4, 6, 46), (2, 8, 34), (1, 4, 46)]
            {
                for (mean, turing) in [(false, false), (true, false), (false, true), (true, true)] {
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
                    // Turing's kernels at 256 hold fewer vectors: the planner cuts more items.
                    let held_vecs = if turing {
                        [256, 128].map(|d| {
                            AttnShape::ALL
                                .map(|s| s.vecs_held(d, true, crate::TURING_SHARED_PER_BLOCK))
                        })
                    } else {
                        ALL_VECS
                    };
                    let cfg = PlanConfig { held_vecs, ..PlanConfig::for_multiprocessors(sms) };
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
