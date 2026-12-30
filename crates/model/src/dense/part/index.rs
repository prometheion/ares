//! The indexer of sparse attention in the dense part (Q7 of
//! `docs/dev/architecture/pipelines.md`): what the part keeps for it beside its blocks' pools,
//! and what a step does for it before its blocks run. The launches are the indexer block's
//! (`blocks/indexer.rs`), the same as the mixture's.
//!
//! Where things lie:
//!
//! - the pooled keys of a page, in the engine's pages behind each block's K and V
//!   ([`super::IndexAt::key_pool`]): the slot of the page's number, so that they go wherever
//!   the page goes (the prefix cache copies them with it, `resume.rs`);
//! - a sequence's carry (the raw keys of its unfinished block), in its slot of the state arena
//!   ([`super::IndexAt::carry`]), and so in its checkpoints;
//! - the raw keys of a draft window's rows, in the kept buffer until the window is committed
//!   ([`super::IndexAt::kept_raw`]);
//! - the step's tables ([`Index::tables`]): four regions of `max_slots * stride` entries on the
//!   device, as the mixture's (`mixture/part/frame.rs`): the K/V group's entries of the step's
//!   sequences, the key table (each entry's page, the slot of its pooled keys), the shadow rows
//!   of the step's draft windows (`kv::Shadow`) and their key rows.
//!
//! A step with a row past the dense limit reads device-made lists: its plan is
//! `ares_gpu::Plan::listed` over [`crate::blocks::indexer::listed_rows`], its rows read their
//! tables from the step's copy (where the shadow rows lie beside them), and each attention
//! block's selection writes the lists into the plan and hands them over ([`Listed`]).

use ares_core::Ledger;
use ares_cuda::Segment;
use ares_gpu::{
    CommitSet, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, Gpu, IndexerKernels as _, Kernels as _,
    PlanBuffers as _, StepDims, Stream as _,
};
use ares_runtime::ModelError;

use super::{AttentionAt, IndexAt, Part, StepEnv};
use crate::blocks::indexer::{Carry, Indexer, Keys, Selection};
use crate::blocks::{PAGE_ENTRY, invalid, kv};
use crate::pipeline::shape::QueryNorm;
use crate::pipeline::weights::IndexerW;

/// What a group of a step's rows that reads device-made lists has the selection write: the
/// plan's items and ranges of cells, the hand-over of each row, on the device; and the blocks
/// its longest sequence has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Listed {
    pub(crate) group: usize,
    pub(crate) items: DevicePtr,
    pub(crate) ranges: DevicePtr,
    pub(crate) hands: DevicePtr,
    pub(crate) max_blocks: u32,
}

/// The indexer of a part's attention blocks and what it keeps beside their pools.
#[derive(Debug)]
pub(crate) struct Index<B: Gpu> {
    pub(crate) indexer: Indexer,
    pub(crate) kernels: B::IndexerKernels,
    /// The step's tables: four regions of `entries` entries (the module's documentation).
    tables: B::DeviceBuffer,
    /// The host side of the copies into `tables`. A step ends before the next one is enqueued,
    /// so a step writes it again only when the copies of the one before have run.
    stage: B::PinnedBuffer,
    entries: u32,
    stride: u32,
    /// The raw keys of a draft window's rows, per block; `None` without windows.
    kept: Option<B::DeviceBuffer>,
    /// The groups of the step being enqueued that read device-made lists.
    pub(crate) listed: Vec<Listed>,
}

impl<B: Gpu> Index<B> {
    /// The indexer's tables for `max_slots` sequences of `stride` entries, and `kept` bytes of
    /// a draft window's raw keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        device: &B::Device,
        ledger: &mut Ledger,
        what: &str,
        indexer: Indexer,
        max_slots: u32,
        stride: u32,
        kept: u64,
    ) -> Result<Self, ModelError> {
        indexer.check_cells(stride.saturating_mul(ENTRY_CELLS))?;
        let entries = max_slots * stride;
        let bytes = (16 * u64::from(entries)).max(16);
        ledger.reserve(format!("{what}: the indexer's tables"), bytes)?;
        let tables = B::DeviceBuffer::new(device, bytes)?;
        let stage = <B::PinnedBuffer as ares_gpu::PinnedBuffer<B>>::new(device, bytes as usize)?;
        let kept = match kept {
            0 => None,
            bytes => {
                ledger.reserve(format!("{what}: the indexer's keys of draft windows"), bytes)?;
                Some(B::DeviceBuffer::new(device, bytes)?)
            }
        };
        let kernels = B::IndexerKernels::load(device)?;
        Ok(Self { indexer, kernels, tables, stage, entries, stride, kept, listed: Vec::new() })
    }

    /// The tables a step of device-made lists reads: the first region, with the shadow rows at
    /// [`Index::shadow_base`].
    pub(crate) fn tables(&self) -> DevicePtr {
        self.tables.ptr()
    }

    /// The key table: an entry's page, parallel to the tables.
    pub(crate) fn key_table(&self) -> DevicePtr {
        self.tables.ptr().offset(4 * u64::from(self.entries))
    }

    /// Where the shadow rows of the tables begin, in entries.
    pub(crate) fn shadow_base(&self) -> u32 {
        2 * self.entries
    }

    /// Where a draft window's raw keys of a block go: `at` in the kept buffer.
    pub(crate) fn kept(&self, at: u64) -> Result<DevicePtr, ModelError> {
        let kept = self.kept.as_ref().ok_or_else(|| invalid("no draft windows were reserved"))?;
        Ok(kept.ptr().offset(at))
    }

    /// Copies `words` to entry `at` of the tables (all regions counted together) on the
    /// device, through the stage, on `stream`.
    fn put(
        &mut self,
        stream: &B::Stream,
        at: usize,
        words: impl ExactSizeIterator<Item = u32>,
    ) -> Result<(), ModelError> {
        let n = words.len();
        if at + n > 4 * self.entries as usize {
            return Err(invalid("a row past the indexer's tables"));
        }
        for (dst, word) in
            self.stage[4 * at..4 * (at + n)].as_chunks_mut::<4>().0.iter_mut().zip(words)
        {
            *dst = word.to_le_bytes();
        }
        // SAFETY: both ranges are inside the tables and the stage (checked above); the stage is
        // not written again before the copy has run (a step ends before the next one begins).
        unsafe {
            stream.copy_from_host(
                self.tables.ptr().offset(4 * at as u64),
                self.stage.as_ptr().add(4 * at),
                4 * n,
            )?;
        }
        Ok(())
    }

    /// The key rows of the step's sequences, as far as its rows reach: the page of each entry
    /// the conductor wrote (`conductor`, `stride` a slot).
    pub(crate) fn put_keys(
        &mut self,
        stream: &B::Stream,
        segments: &[Segment],
        conductor: &[u32],
    ) -> Result<(), ModelError> {
        let total = self.entries as usize;
        for s in segments {
            let at = (s.slot * self.stride) as usize;
            let need = reach(s);
            let keys = conductor[at..at + need].iter().map(|e| e & !PAGE_ENTRY);
            self.put(stream, total + at, keys)?;
        }
        Ok(())
    }

    /// The step's copy of the tables for the rows of a group that reads device-made lists: the
    /// K/V group's `entries` of its sequences, and the shadow rows of its draft windows with
    /// their key rows (the pages the sequence's row names).
    pub(crate) fn put_tables(
        &mut self,
        stream: &B::Stream,
        segments: &[Segment],
        entries: &[u32],
        conductor: &[u32],
        shadows: &[kv::Shadow],
    ) -> Result<(), ModelError> {
        let total = self.entries as usize;
        for s in segments {
            let at = (s.slot * self.stride) as usize;
            self.put(stream, at, entries[at..at + reach(s)].iter().copied())?;
        }
        for shadow in shadows {
            let at = (shadow.slot * self.stride) as usize;
            let row = self.stride as usize;
            self.put(stream, 2 * total + at, shadow.entries.iter().copied())?;
            let keys = conductor[at..at + row].iter().map(|e| e & !PAGE_ENTRY);
            self.put(stream, 3 * total + at, keys)?;
        }
        Ok(())
    }
}

/// The entries of its table a segment's rows reach.
fn reach(s: &Segment) -> usize {
    (s.pos0 as u32 + s.n_rows).div_ceil(ENTRY_CELLS) as usize
}

impl<B: Gpu> Part<B> {
    /// Where block `at`'s indexer keeps its keys, and the part's indexer.
    fn index_of(&self, at: &AttentionAt) -> Result<(IndexAt, &Index<B>), ModelError> {
        match (at.index, &self.indexer) {
            (Some(index), Some(ix)) => Ok((index, ix)),
            _ => Err(invalid("an attention block without its indexer's places")),
        }
    }

    /// The carry of block `index`: the first slot's, and the words from one slot to the next.
    fn carry_of(&self, index: &IndexAt) -> Carry {
        Carry { at: self.state.ptr().offset(index.carry), stride: self.state.slot_bytes() / 4 }
    }

    /// Where the indexer's raw keys of the step's rows go before its window: the scratch, or
    /// the kept buffer of a step that verifies drafts (never cut into groups: its rows start
    /// at the first), which the commit of its windows reads.
    pub(crate) fn index_keys(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
    ) -> Result<DevicePtr, ModelError> {
        let (index, ix) = self.index_of(at)?;
        if env.segments.iter().any(|s| !s.direct) {
            return ix.kept(index.kept_raw);
        }
        Ok(self.rows(self.s.raw, ix.indexer.shape.key_dim))
    }

    /// The norm of the half's plain f32 input that the indexer's queries are made of, into `to`.
    ///
    /// # Safety
    ///
    /// `to` must hold the step's rows of `n_embd` values; the read of the half was enqueued.
    pub(crate) unsafe fn index_input(
        &self,
        env: &StepEnv<'_, B>,
        w: &IndexerW,
        to: DevicePtr,
    ) -> Result<(), ModelError> {
        let ix = self.indexer.as_ref().ok_or_else(|| invalid("no indexer"))?;
        let (weight, eps) = (self.w.at(w.q_norm), ix.indexer.norm.eps());
        let (x, bias) = (self.half_input(), weight.offset(u64::from(self.d) * 4));
        let rows = env.dims.n_rows;
        // SAFETY: the caller's; the biases lie behind the weights (`IndexerTensors::checked`).
        Ok(unsafe {
            self.kernels.layer_norm_f32(env.stream, x, weight, bias, to, self.d, rows, eps)
        }?)
    }

    /// The indexer's window over the raw keys `raw` with the queries `iq` (normed and rotated
    /// in place, unless their input was normed), the blocks the rows complete pooled into the key
    /// pool, and the commit of the direct rows' raw keys into their carries.
    ///
    /// # Safety
    ///
    /// The buffers must hold the step's rows of the indexer's widths; the state arena and the
    /// key pool every slot and page the record and the key table name.
    pub(crate) unsafe fn index(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        w: &IndexerW,
        iq: DevicePtr,
        raw: DevicePtr,
    ) -> Result<(), ModelError> {
        let (index, ix) = self.index_of(at)?;
        let plan_rows = self.attention_plan(at.kv.ring, at.geo.kv_heads, at.kv.window)?.rows();
        let rope = self.rows(self.s.rope, self.rope.dim);
        let carry = self.carry_of(&index);
        let keys = Keys { table: ix.key_table(), pool: env.pages.offset(index.key_pool) };
        let norms = (self.w.at(w.q_norm), self.w.at(w.k_norm));
        let (stream, step, dims) = (env.stream, env.step, env.dims);
        // SAFETY: the caller's; the key table names a slot of the pool for every entry the
        // step's rows reach (`Index::put_keys`).
        unsafe {
            ix.indexer.window::<B>(
                &ix.kernels,
                stream,
                step,
                dims,
                plan_rows,
                (w.query_norm == QueryNorm::Heads).then_some(iq),
                raw,
                norms,
                rope,
                iq,
                carry,
                keys,
            )?;
            ix.indexer.commit::<B>(
                &ix.kernels,
                stream,
                step,
                dims,
                CommitSet::Direct,
                plan_rows,
                raw,
                rope,
                carry,
            )
        }
    }

    /// The selection of the cells each row of a group past the dense limit reads, into the
    /// group's plan of device-made lists; nothing for a group within the limit, whose rows
    /// read every cell.
    ///
    /// # Safety
    ///
    /// As [`Part::index`], behind it: `iq` holds the queries its window left, `weights` the
    /// weights of their heads.
    pub(crate) unsafe fn select(
        &self,
        env: &StepEnv<'_, B>,
        at: &AttentionAt,
        iq: DevicePtr,
        weights: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let (index, ix) = self.index_of(at)?;
        let Some(listed) = ix.listed.iter().find(|l| l.group == self.group) else {
            return Ok(());
        };
        let selection = Selection {
            plan_rows: self.attention_plan(at.kv.ring, at.geo.kv_heads, at.kv.window)?.rows(),
            u: iq,
            weights,
            keys: Keys { table: ix.key_table(), pool: env.pages.offset(index.key_pool) },
            scores: self.at(self.s.scores),
            // Without exact entries every entry is in the pool of stored formats: one list.
            kinds: self.kv.has_exact().then(|| ix.tables()),
            ranges: listed.ranges,
            counts: self.at(self.s.counts),
            rows: env.dims.n_rows,
            max_blocks: listed.max_blocks,
            cells: self.table_stride.saturating_mul(ENTRY_CELLS),
            hands: listed.hands,
            items: listed.items,
        };
        // SAFETY: the caller's; the plan's bytes are on the device for the whole step.
        unsafe { ix.indexer.select::<B>(&ix.kernels, env.stream, &selection) }
    }

    /// The commit of the raw keys of the rows of the last step's draft windows that count
    /// into their carries (`step` and `dims`: its record with the accepted rows), from the
    /// kept buffer; the last step's plan rows and rotary table are still in place.
    ///
    /// # Safety
    ///
    /// Enqueued before anything of the next step: the kept buffer, the plan and the rotary
    /// rows hold what the last step left.
    pub(crate) unsafe fn commit_index(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        trees: bool,
        pages: DevicePtr,
    ) -> Result<(), ModelError> {
        let Some(ix) = &self.indexer else { return Ok(()) };
        for (block, at) in self.attention_at.iter().enumerate() {
            let Some(at) = at else { continue };
            let Some(index) = at.index else { continue };
            let plan = self
                .plans
                .iter()
                .find(|(group, ring, heads, window, _)| {
                    *group == 0 && !*ring && *heads == at.geo.kv_heads && *window == at.kv.window
                })
                .ok_or_else(|| invalid("the last step had no plan"))?;
            let raw = ix.kept(index.kept_raw)?;
            let carry = self.carry_of(&index);
            // SAFETY: the caller's.
            unsafe {
                if trees
                    && let Some(ixw) = self.w.blocks.get(block).and_then(|b| match &b.mixer {
                        crate::pipeline::weights::MixerW::Attention(a) => a.indexer.as_ref(),
                        _ => None,
                    })
                {
                    let launch = StepDims {
                        n_rows: 1,
                        n_segs: dims.n_segs,
                        max_seg_rows: dims.max_seg_rows.max(1),
                        n_out: 0,
                    };
                    let scratch = self.at(self.s.raw);
                    let keys = Keys { table: ix.key_table(), pool: pages.offset(index.key_pool) };
                    ix.indexer.window::<B>(
                        &ix.kernels,
                        stream,
                        step,
                        launch,
                        plan.4.rows(),
                        None,
                        raw,
                        (self.w.at(ixw.q_norm), self.w.at(ixw.k_norm)),
                        self.at(self.s.rope),
                        scratch,
                        carry,
                        keys,
                    )?;
                }
                ix.indexer.commit::<B>(
                    &ix.kernels,
                    stream,
                    step,
                    dims,
                    CommitSet::Deferred,
                    plan.4.rows(),
                    raw,
                    self.at(self.s.rope),
                    carry,
                )?;
            }
        }
        Ok(())
    }
}
