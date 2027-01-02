//! The indexer of sparse attention (QSA, Qwen Sparse Attention: the attention of the
//! `qwen4exp` architecture, whose rows past the dense limit read the cells an indexer picks), as
//! a block both pipelines run: one launch sequence for each thing the indexer does in a step,
//! over the backend's indexer kernels ([`ares_gpu::IndexerKernels`]).
//!
//! What the indexer keeps (`docs/dev/studies/qwen4exp-architecture.md`, section 3.5):
//!
//! - **Pooled keys**, per page and attention layer, one per block of `block` cells: the mean of
//!   the block's raw keys, normed and rotated to the block's first cell. They lie in the key
//!   pool beside the layer's K and V and go wherever the page goes ([`Indexer::key_slot_bytes`]).
//!   The key table names each page's slot in the pool.
//! - **The carry**, per sequence slot and attention layer: the raw keys of the block that is not
//!   complete yet ([`Indexer::carry_bytes`]), which the next rows complete.
//!
//! What a step does with them, in the model's order:
//!
//! - [`Indexer::window`]: the rows' indexer queries normed and rotated, and the blocks the
//!   rows complete pooled into the key pool from the carry and the rows' raw keys;
//! - [`Indexer::commit`]: the raw keys of the rows that count go into the carry (a direct row
//!   at once, a draft window's accepted rows at the next step's commit);
//! - [`Indexer::select`]: the rows past the dense limit score the blocks they see
//!   ([`score_rows`] rows at a time or more, into one buffer of scores), select their cells as lists
//!   by the kind of entry the tables name, and hand the lists over to the attention's plan.
//!
//! Which products make the queries and raw keys, where the scratch lies and how the lists are
//! read are the model's and its pipeline's; the formats, the shapes and the order of the
//! launches are the block's.

use ares_cuda::Segment;
use ares_gpu::{
    CommitSet, DevicePtr, ENTRY_CELLS, Gpu, IndexNorm, IndexerKernels, IndexerShape, KeyFormat,
    ListedRow, MAX_BATCH, SELECT_MAX_BLOCKS, SelectionRule, StepDims,
};
use ares_runtime::ModelError;

use super::{PAGE_ENTRY, invalid, kv};
use crate::pipeline::Shape;

/// The rows the buffer of the block scores has room for where a sequence has all its cells. The rows past the
/// dense limit score and select so many at a time, or more while the sequences are shorter
/// ([`Indexer::rows_at_once`]): the buffer does not grow with the rows of a step. A row's scores take 4 bytes per block
/// of the longest sequence, so the rows go by the cells of a block, and the buffer takes 256
/// bytes a cell whatever a block is: 256 rows of blocks of four, 64 of single cells.
pub(crate) const fn score_rows(block: u32) -> u32 {
    64 * block
}

/// The most pieces a row of a step of device-made lists reads its converted entries in
/// ([`listed_rows`]).
pub(crate) const MAX_PIECES: u32 = 16;

/// The rows of a step whose rows read device-made lists (`ares_gpu::Plan::listed`, a step with
/// a row past the dense limit), for a K/V group whose table holds `entries` (`stride` a slot)
/// and the step's `shadows` (`kv::Group::shadows`, at `shadow_base` of the tables): a row of a
/// prompt reads its converted entries in the step's pieces (the plan's blocks over its rows), a
/// row alone (generated, or of a draft window) in the pieces it has alone; each reads one
/// piece of exact entries where its table names one. `target_blocks` is the device's
/// (`ares_gpu::PlanConfig::target_blocks`), `kv_heads` the group's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn listed_rows(
    segments: &[Segment],
    n_rows: u32,
    entries: &[u32],
    stride: u32,
    shadows: &[kv::Shadow],
    shadow_base: u32,
    target_blocks: u32,
    kv_heads: u32,
) -> Vec<ListedRow> {
    let step_pieces = (target_blocks / (n_rows * kv_heads).max(1)).clamp(1, MAX_PIECES);
    let alone_pieces = (target_blocks / kv_heads.max(1)).clamp(1, MAX_PIECES);
    let mut rows = Vec::with_capacity(n_rows as usize);
    for s in segments {
        let pieces = if s.direct && s.n_rows > 1 { step_pieces } else { alone_pieces };
        let table = s.slot * stride;
        let shadow = shadows.iter().find(|sh| sh.slot == s.slot);
        for t in 0..s.n_rows {
            let (row, pos) = (s.row0 + t, s.pos0 as u32 + t);
            let need = (pos / ENTRY_CELLS + 1) as usize;
            let (table, tiles) = match shadow.filter(|sh| pos >= sh.from) {
                Some(sh) => (shadow_base + table, &sh.entries[..need]),
                None => (table, &entries[table as usize..][..need]),
            };
            let converted = if tiles.iter().any(|e| e & PAGE_ENTRY != 0) { pieces } else { 0 };
            let exact = u32::from(tiles.iter().any(|e| e & PAGE_ENTRY == 0));
            rows.push(ListedRow { row, table, pos, converted, exact });
        }
    }
    rows
}

/// The rows of a step that belong to prompts, a range for each segment ([`listed_rows`]).
pub(crate) fn prompt_rows(segments: &[Segment]) -> Vec<std::ops::Range<u32>> {
    let prompts = segments.iter().filter(|s| s.direct && s.n_rows > 1);
    prompts.map(|s| s.row0..s.row0 + s.n_rows).collect()
}

/// The most partial states a plan of device-made lists takes ([`listed_rows`]): a row of a
/// prompt has the step's pieces of converted entries (the plan's blocks over the rows, at least
/// one) and one of exact entries, a row alone (a generated row, a row of a draft window; at
/// most `alone` in a step) the pieces it has alone and one of exact entries.
pub(crate) fn list_state_slots(target_blocks: u32, kv_heads: u32, rows: u64, alone: u32) -> u64 {
    let budget = u64::from(target_blocks / kv_heads.max(1));
    let alone_pieces = budget.clamp(1, u64::from(MAX_PIECES));
    budget.max(rows) + rows + u64::from(alone) * (alone_pieces + 1)
}

/// The indexer of a model's attention layers: its shape and how it keeps and selects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Indexer {
    pub shape: IndexerShape,
    /// How the pooled keys are stored.
    pub keys: KeyFormat,
    /// How a row past the dense limit picks its cells.
    pub rule: SelectionRule,
    /// The norm of the queries and the keys.
    pub norm: IndexNorm,
}

/// Where a layer's carries lie: the first sequence slot's, and the words from one slot to the
/// next.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Carry {
    pub at: DevicePtr,
    pub stride: u64,
}

/// A layer's pooled keys: the key table (a page's slot in the pool) and the layer's pool.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Keys {
    pub table: DevicePtr,
    pub pool: DevicePtr,
}

/// The inputs and outputs of the selection of a step's rows ([`Indexer::select`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Selection {
    /// The rows of the attention's plan (each row's sequence, cell and window).
    pub plan_rows: DevicePtr,
    /// The rows' indexer queries, as [`Indexer::window`] left them.
    pub u: DevicePtr,
    /// The weights of the rows' query heads, where the indexer has some.
    pub weights: Option<DevicePtr>,
    pub keys: Keys,
    /// The buffer of scores of [`score_rows`] rows ([`Indexer::scores_bytes`]).
    pub scores: DevicePtr,
    /// The page tables, where entries of two kinds (exact and converted) are listed apart;
    /// `None` where every entry is of one kind: one list.
    pub kinds: Option<DevicePtr>,
    /// The rows' lists (of [`Indexer::list_cap`] ranges of 12 bytes each) and counts (16 bytes
    /// a row).
    pub ranges: DevicePtr,
    pub counts: DevicePtr,
    pub rows: u32,
    /// The blocks of the longest sequence a row may see.
    pub max_blocks: u32,
    /// The cells the buffer of scores was made for, as [`Indexer::scores_bytes`] was told.
    pub cells: u32,
    /// Where the lists are handed over to: the hand-over records and the plan's items.
    pub hands: DevicePtr,
    pub items: DevicePtr,
}

impl Indexer {
    /// The indexer of the attention layers of `c`, where they have one.
    pub fn of(c: &Shape, keys: KeyFormat, rule: SelectionRule) -> Option<Self> {
        let indexer = c.attention_indexer()?;
        let shape = indexer.kernel_shape(c.indexer_rope());
        Some(Self { shape, keys, rule, norm: indexer.norm })
    }

    /// Refuses sequences of `cells` cells that the selection cannot take: past
    /// [`SELECT_MAX_BLOCKS`] blocks its kernels' digit counts and lists would overflow (#236 was
    /// the same kind of bound, met at 262 144 cells and checked nowhere).
    pub fn check_cells(&self, cells: u32) -> Result<(), ModelError> {
        if cells.div_ceil(self.shape.block) > SELECT_MAX_BLOCKS {
            return Err(invalid(format!(
                "sequences of {cells} cells: the indexer's selection takes at most {} cells",
                u64::from(SELECT_MAX_BLOCKS) * u64::from(self.shape.block)
            )));
        }
        Ok(())
    }

    /// Bytes of a page's pooled keys in one layer.
    pub fn key_slot_bytes(&self) -> u64 {
        self.shape.key_slot_bytes(self.keys)
    }

    /// Bytes of a sequence's carry in one layer: none with blocks of one cell.
    pub fn carry_bytes(&self) -> u64 {
        self.shape.carry_len() * 4
    }

    /// The blocks a row of a sequence of up to `cells` cells may see.
    pub fn max_blocks(&self, cells: u32) -> u64 {
        u64::from(cells.div_ceil(self.shape.block)).max(1)
    }

    /// Bytes of the buffer of scores of a step of up to `rows` rows over sequences of up to
    /// `cells` cells, in `layers` attention layers that keep their scores apart.
    pub fn scores_bytes(&self, rows: u64, layers: u64, cells: u32) -> u64 {
        rows.min(u64::from(score_rows(self.shape.block))) * layers * self.max_blocks(cells) * 4
    }

    /// The rows whose scores fit the buffer made for sequences of up to `cells` cells
    /// ([`Indexer::scores_bytes`]) at once, where the longest one has `max_blocks` blocks now.
    fn rows_at_once(&self, max_blocks: u32, cells: u32) -> u32 {
        let least = score_rows(self.shape.block);
        let room = u64::from(least) * self.max_blocks(cells) / u64::from(max_blocks.max(1));
        u32::try_from(room).unwrap_or(u32::MAX).max(least)
    }

    /// The key table's entry of a page whose page-table entry is `entry`: the keys of every
    /// page are in VRAM, in the pool's slot of the page's number, whatever form and place its
    /// K and V have.
    pub fn key_entry(entry: u32) -> u32 {
        entry & !super::PAGE_ENTRY
    }

    /// The most ranges of a row's list.
    pub fn list_cap(&self) -> u32 {
        self.shape.max_ranges(0)
    }

    /// The rows' indexer queries normed and rotated (into `u`, which may be `iq`; without an `iq`
    /// no queries, and `u` and the first of `norms` are not looked at), and the
    /// blocks the rows complete pooled into the key pool, from the carry and `raw`, the rows'
    /// raw keys. `step` is the step's record on the device, `rope` its rotary table.
    ///
    /// # Safety
    ///
    /// The contract of `ares_cuda::Q4Kernels::indexer_window`: every pointer holds what the
    /// step's `dims` and the shape ask of it, on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn window<B: Gpu>(
        &self,
        kernels: &B::IndexerKernels,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        plan_rows: DevicePtr,
        iq: Option<DevicePtr>,
        raw: DevicePtr,
        norms: (DevicePtr, DevicePtr),
        rope: DevicePtr,
        u: DevicePtr,
        carry: Carry,
        keys: Keys,
    ) -> Result<(), ModelError> {
        let (q_norm, k_norm) = norms;
        // SAFETY: the caller's.
        unsafe {
            kernels.indexer_window(
                stream,
                step,
                dims,
                self.shape,
                self.keys,
                self.norm,
                plan_rows,
                iq,
                raw,
                q_norm,
                k_norm,
                rope,
                u,
                carry.at,
                carry.stride,
                keys.table,
                keys.pool,
            )?;
        }
        Ok(())
    }

    /// The raw keys of the rows of `which` into their sequences' carries: the direct rows of a
    /// step, or the accepted rows of the draft windows of the step before.
    ///
    /// # Safety
    ///
    /// The contract of `ares_cuda::Q4Kernels::indexer_commit`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn commit<B: Gpu>(
        &self,
        kernels: &B::IndexerKernels,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        which: CommitSet,
        plan_rows: DevicePtr,
        raw: DevicePtr,
        rope: DevicePtr,
        carry: Carry,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe {
            kernels.indexer_commit(
                stream,
                step,
                dims,
                self.shape,
                which,
                plan_rows,
                raw,
                rope,
                carry.at,
                carry.stride,
            )?;
        }
        Ok(())
    }

    /// The selection of the cells each row past the dense limit reads: the rows' block scores
    /// and lists, as many rows at a time as the buffer of the scores holds of the longest sequence
    /// ([`Indexer::rows_at_once`]), and the hand-over of the lists to the attention's plan. The scores of a
    /// step of more than [`MAX_BATCH`] rows come from the kernels for many, on the tensor cores where the
    /// backend has such.
    ///
    /// # Safety
    ///
    /// The contracts of `ares_cuda::Q4Kernels::{block_scores, block_scores_of_many, select, hand_over}`.
    pub unsafe fn select<B: Gpu>(
        &self,
        kernels: &B::IndexerKernels,
        stream: &B::Stream,
        s: &Selection,
    ) -> Result<(), ModelError> {
        let cap = self.list_cap();
        let at_once = self.rows_at_once(s.max_blocks, s.cells);
        // The rows of a step of many are scored by the kernels for many, whatever a launch
        // has of them: a row's scores are the same however a prompt is cut into such steps.
        let many = s.rows > MAX_BATCH;
        let mut row0 = 0;
        // SAFETY: the caller's.
        unsafe {
            while row0 < s.rows {
                let n = at_once.min(s.rows - row0);
                let (shape, keys, weights, table) = (self.shape, self.keys, s.weights, s.keys);
                let (rows, scores, u) = (s.plan_rows, s.scores, s.u);
                let (table, pool, blocks) = (table.table, table.pool, s.max_blocks);
                if many {
                    kernels.block_scores_of_many(
                        stream, shape, keys, rows, u, weights, table, pool, scores, row0, n, blocks,
                    )?;
                } else {
                    kernels.block_scores(
                        stream, shape, keys, rows, u, weights, table, pool, scores, row0, n, blocks,
                    )?;
                }
                kernels.select(
                    stream,
                    self.shape,
                    self.rule,
                    s.plan_rows,
                    s.scores,
                    s.kinds,
                    s.ranges.offset(u64::from(row0) * u64::from(cap) * 12),
                    s.counts.offset(u64::from(row0) * 16),
                    row0,
                    n,
                    s.max_blocks,
                    cap,
                )?;
                row0 += n;
            }
            kernels.hand_over(stream, s.hands, s.counts, s.ranges, s.items, s.rows)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indexer() -> Indexer {
        let shape = IndexerShape { n_head: 4, key_dim: 128, block: 64, top_k: 2048, rope_dim: 64 };
        let norm = IndexNorm::Rms(1e-6);
        Indexer { shape, keys: KeyFormat::F32, rule: SelectionRule::CellBudget, norm }
    }

    #[test]
    fn sequences_past_what_the_selection_takes_are_refused_by_name() {
        let ix = indexer();
        let most = SELECT_MAX_BLOCKS * ix.shape.block;
        assert!(ix.check_cells(most).is_ok());
        let error = ix.check_cells(most + 1).unwrap_err().to_string();
        assert!(error.contains("the indexer's selection takes at most"), "{error}");
    }

    #[test]
    fn the_scores_do_not_grow_past_the_rows_scored_at_a_time() {
        let ix = indexer();
        assert_eq!(ix.max_blocks(0), 1);
        assert_eq!(ix.max_blocks(65), 2);
        let cells = 262_144;
        assert_eq!(ix.scores_bytes(8, 1, cells), 8 * 4096 * 4);
        assert_eq!(ix.scores_bytes(8192, 2, cells), 64 * 64 * 2 * 4096 * 4);
        // The same bytes for every size of a block.
        let of = |block| Indexer { shape: IndexerShape { block, ..ix.shape }, ..ix };
        assert_eq!(of(4).scores_bytes(4096, 1, cells), 256 * 65_536 * 4);
        assert_eq!(of(1).scores_bytes(4096, 1, cells), 64 * 262_144 * 4);
        // A shorter sequence has more rows in them.
        let single = of(1);
        assert_eq!(single.rows_at_once(cells, cells), 64);
        assert_eq!(single.rows_at_once(12_000, cells), 1398);
        assert!(1398 * 12_000 * 4 <= single.scores_bytes(4096, 1, cells));
        assert_eq!(of(4).rows_at_once(1, 4), 256);
    }
}
