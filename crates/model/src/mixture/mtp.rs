//! The MTP block of a mixture (Flash-Next's, section 4 of its specification, and
//! those of the same form, [`StreamsBlockTensors`]) as the layer of
//! the shared MTP driver (`blocks/mtp.rs`), which runs its chains, its picks
//! on the device, its carry and its following of the model.
//!
//! The layer is a part of one layer on the device that holds the output head
//! ([`Part::open_mtp`]): attention with its indexer and a mixture of experts
//! between stream mixers, which runs steps of its own in front of the
//! model's. The model gives the driver its hidden state where it is tapped:
//! the residual streams after the last layer (`hc` streams of `n` values a
//! row), or for a block on a plain residual (Mistral 5 Nano's,
//! [`BlockResidual::Plain`](crate::pipeline::BlockResidual)) the `n` values its head reads,
//! which the model part keeps until its next step begins. The block's cell `i`
//! pairs the residual at cell `i` with the token at cell `i + 1`, so a pair of
//! the token at position `p` is cell `p - 1` (the driver's lag of 1).
//!
//! - **Rows that only write.** A cell the model has passed gets its keys and
//!   values and the indexer's key, and reads nothing
//!   ([`Part::enqueue_keys`]), in steps of up to [`keys_rows`] rows: an eighth
//!   of the parts' own steps, on the many-row kernels, so that a prompt costs
//!   the block a few launches a piece and not one for every eight rows. Their
//!   scratch holds only what writing keys needs ([`Options::whole_rows`]).
//!   (Until 2026-12-07 it took launches of eight rows: 1 580 for a prompt of
//!   9 637 tokens, 0.5 s.)
//! - **Links.** The whole layer, the final mixer and the draft head: the first
//!   rows of the model's output head as the head view orders them. The
//!   block's experts are layer 0 of the expert store, a drafter's layer in the
//!   tiers by its heat: a link leaves out a pick that VRAM does not hold
//!   (`kernels/expert_drafter.cuh`), so it never waits for the store, and the
//!   chain stays on the device: the host neither waits for a link nor reads
//!   its picks before the step ends. The store learns the links' picks from
//!   counts the device keeps, after the step ([`MtpBlock::take_picks`]).
//! - **The embedding of a drafted token.** The next link starts from the row
//!   of the embedding table of the token the link before drafted, which only
//!   the device knows: the rows of every token a link can pick lie in
//!   page-locked RAM, and a link reads its one row over the bus.
//! - **State that is put back.** The indexer's carried keys of a sequence are
//!   saved behind link 0 and put back behind the last link; keys and values of
//!   the links' cells are written again when the model has passed them.
//!
//! The block's pages are its own memory, addressed through the page tables
//! the conductor gives the model: page `p` of a sequence holds the same cells
//! of the model's attention layers and of the block.
//!
//! **The prefix cache** (`resume.rs`). A checkpoint keeps the block's slot
//! (its indexer's carried keys) and the sequence's carry; a page copy and a
//! page in transit take the block's cells and keys with the model's. The rows
//! of a replay have their cells in the cache, the block's too (whoever
//! computed them had the same tokens), so the block follows a replay with the
//! carry alone and writes nothing. Since cell `i` waits for the token of
//! cell `i + 1`, the last cell of a page is written one step after the page
//! is full, when the sequence goes on: a page whose sequence ended at its end
//! is settled without it (its tile can then be converted when the pool needs
//! room), and a row that would write into a tile that is converted already
//! (a cached page that another sequence went past) reads the cell and writes
//! nothing, as a replay. Either way only the drafts can differ.

use std::ops::Range;
use std::sync::Arc;

use ares_core::Ledger;
use ares_gguf::Gguf;
use ares_gpu::{DevicePtr, KeptRows, MAX_BATCH, PlanConfig, Segment};
use ares_runtime::ModelError;

use super::describe;
use super::load::block_bytes;
use super::part::{
    ExpertAt, Frame, Options, Part, PartShape, StepEnv, frame_plan_config, own_bytes,
};
use super::runtime::{OpenError, block_of};
use crate::blocks::head::HeadView;
use crate::blocks::invalid;
use crate::blocks::mtp::{Driver, DriverSetup, DriverSizes, LinkLogits, MtpLayer, Rows};
pub use crate::blocks::mtp::{MtpStep, MtpTimes};
use crate::blocks::rows::{HostTable, TableShape};
use crate::blocks::slots::{Extent, PageArray, PageGroup};
use crate::mixture::backend::prelude::*;
use crate::mixture::load::Mat;
use crate::pipeline::shape::FeedForward;
use crate::pipeline::{Shape, StreamsBlockTensors};
use ares_gpu::Cuda;

/// The launches in which the block follows a step of the parts' own rows (a piece of a
/// prompt): the rows of a launch that only writes keys are an eighth of those
/// ([`keys_rows`]). A launch costs about 0.4 ms whatever its rows up to 32 and 3 us more a
/// row (the RTX 4070, Qwen4-35B-A3B), so in launches of eight rows the block followed a
/// prompt of 9 637 tokens in 509 ms, in launches of 64 in 82 ms and of 512 in 36 ms; the
/// scratch of those rows grows by 325 KiB a row (18 MiB for 64 rows, 164 MiB for 512).
const KEY_LAUNCHES: u32 = 8;

/// The most rows of a launch of the block that only writes keys and values, for a
/// model whose parts' own steps have `own_rows` rows: [`KEY_LAUNCHES`] of them follow
/// such a step, and never fewer rows than a link has.
pub(super) fn keys_rows(own_rows: u32) -> u32 {
    (own_rows / KEY_LAUNCHES).max(MAX_BATCH)
}

/// The options of the block's part beside a head's part opened with `part`: links of up
/// to the decode kernels' rows, steps that only write keys of up to [`keys_rows`], in the
/// block's cache format ([`MTP_KV`](super::part::MTP_KV)), with the model's sequences and
/// pages. Links over a window of the newest cells (`part.mtp_window`, #327) keep the copies
/// of far blocks that hold the windows; links over the indexer's picks keep those the model's
/// layers keep.
pub(super) fn block_options(part: &Options) -> Options {
    let window = part.mtp_window;
    Options {
        far_copies: if window.cells > 0 { window.copies } else { part.far_copies },
        kv: super::part::MTP_KV,
        max_rows: keys_rows(part.own_rows()),
        own_rows: 0,
        whole_rows: MAX_BATCH,
        logit_rows: MAX_BATCH,
        window_rows: 0,
        host_logits: false,
        profile: None,
        cpu_rows: 0,
        pass_rows: 0,
        mtp_block: None,
        ..part.clone()
    }
}

/// The block `w` of the model `c` as a model of one layer ([`Shape::draft_block`]), with the
/// experts its own matrices hold, as the store takes them; a token uses as many as in the model.
pub(super) fn block_shape(c: &Shape, w: &StreamsBlockTensors<'_>) -> Shape {
    let experts = w.layer.ffn.experts().numbers(&c.experts());
    c.draft_block(FeedForward::Experts(experts), w.residual)
}

/// The setup of the block's driver beside parts opened with `part`: `width` values of a hidden
/// state, a draft head of `head_rows` rows.
fn driver_setup(part: &Options, width: u32, head_rows: u32, table: TableShape) -> DriverSetup {
    DriverSetup {
        label: String::new(),
        width,
        max_slots: part.max_slots,
        // The model's steps, which the block follows, have up to this many rows.
        max_rows: part.max_rows,
        window_rows: MAX_BATCH,
        head_rows,
        head_tokens: DevicePtr::NULL,
        table,
        kept: KeptRows::NONE,
        host: None,
    }
}

/// An MTP block as the plan of its model counts it, on the device with the head.
#[derive(Clone, Debug)]
pub struct BlockPlan {
    /// The block as a model of one layer.
    shape: Shape,
    weights: u64,
    table: TableShape,
    /// What its part takes beside any part of its shape (`part::mtp::own_bytes`), and what its
    /// driver takes, on the backend of the model.
    own: fn(&Shape, &Options, u64) -> u64,
    driver: fn(&DriverSetup, u32) -> u64,
}

/// What an MTP block takes on its device but its experts, which are in the tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockBytes {
    /// Its dense weights.
    pub weights: u64,
    /// Its K and V in VRAM and its indexer's keys.
    pub pools: u64,
    /// Everything else.
    pub buffers: u64,
}

impl BlockPlan {
    /// The block that `file` holds (a file of its own, or the model's) for the model in `model`.
    pub fn of<B: MixtureGpu>(model: &Gguf, file: &Gguf) -> Result<Self, OpenError> {
        let (architecture, c) = describe(model)?;
        let block = block_of(architecture, file, model)?;
        let shape = block_shape(&c, &block);
        let weights = block_bytes(&shape, &block)?;
        let embedding = (architecture.tensors)(model)?.embedding;
        let table =
            TableShape { ty: embedding.ty(), n_vocab: c.n_vocab as u32, n_embd: c.n_embd as u32 };
        let driver = |setup: &DriverSetup, keys_rows: u32| {
            DriverSizes::of::<B>(setup, keys_rows, false, |_, _| 0).bytes()
        };
        Ok(Self { shape, weights, table, own: own_bytes::<B>, driver })
    }

    /// The frame of the block's part beside parts opened with `part`, and its options.
    fn frame<C: PlanConfig>(
        &self,
        part: &Options,
        (multiprocessors, plan): (u32, C),
    ) -> Result<(Frame, Options), ModelError> {
        let (c, opts) = (&self.shape, block_options(part));
        let shape = PartShape::whole(c, 0..1, true);
        Ok((Frame::new_for(c, &opts, &shape, multiprocessors, &[], plan)?, opts))
    }

    /// What the block takes beside parts opened with `part`: what its opening reserves, and of the
    /// logits of a link with a draft vocabulary at most that ([`MtpReport`]).
    pub fn bytes<C: PlanConfig>(
        &self,
        part: &Options,
        device: (u32, C),
    ) -> Result<BlockBytes, ModelError> {
        let (frame, opts) = self.frame(part, device)?;
        let slot = frame.state_bytes_per_slot();
        let state = (slot * u64::from(opts.max_slots)).max(64);
        let setup = driver_setup(part, self.shape.wide() as u32, self.table.n_vocab, self.table);
        Ok(BlockBytes {
            weights: self.weights,
            pools: frame.pool_bytes(),
            buffers: state
                + frame.step_bytes(&opts)
                + (self.own)(&self.shape, &opts, slot)
                + (self.driver)(&setup, opts.max_rows),
        })
    }

    /// What a page takes of the block: its K and V, and its indexer's keys.
    pub(super) fn page_parts(&self, part: &Options) -> Result<(u64, u64), ModelError> {
        Ok(self.frame(part, (1, frame_plan_config(1)))?.0.page_parts())
    }
}

impl BlockBytes {
    /// All of it.
    pub fn total(&self) -> u64 {
        self.weights + self.pools + self.buffers
    }
}

/// What the block took, for reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MtpReport {
    /// The device part that holds the block.
    pub index: usize,
    /// Bytes of its dense weights on the device.
    pub weights: u64,
    /// Bytes of its keys, values and indexer keys for all pages.
    pub pools: u64,
    /// Bytes of its scratch, carries, tables and step records.
    pub buffers: u64,
    /// The most rows of a launch that only writes keys: an eighth of the parts' own step
    /// rows, and at least a link's.
    pub key_rows: u32,
    /// Rows of the embedding table kept in page-locked RAM for the tokens a
    /// link can pick (the head view's), and their bytes.
    pub kept_rows: u32,
    pub kept_bytes: u64,
}

pub use crate::blocks::mtp::MtpDrafted;

/// What an MTP block tells whoever watches it.
#[derive(Debug, Default)]
pub(super) struct Watch {
    pub times: MtpTimes,
    /// The newest chains, oldest first, at most [`Watch::KEPT`].
    pub recent: std::collections::VecDeque<MtpDrafted>,
}

impl Watch {
    const KEPT: usize = 1024;
}

/// A chain of the step that ran last, until its drafts are read.
#[derive(Clone, Copy, Debug)]
struct Asked {
    slot: u32,
    position: u32,
    token: u32,
    place: u32,
    links: u32,
}

pub(super) struct MtpBlock<B: MixtureGpu = Cuda> {
    part: Part<B>,
    driver: Driver<B>,
    layers: B::LayerKernels,
    /// Keys, values and indexer keys of the block's cells, for every page.
    pools: B::DeviceBuffer,
    /// The rows of the embedding table of the tokens a link can pick, in
    /// page-locked RAM the device reads over the bus, and their tokens when
    /// they are not the first ones: the driver reads them.
    _kept: B::PinnedBuffer,
    _kept_tokens: Option<B::DeviceBuffer>,
    serial: u32,
    wide: u64,
    head_rows: u32,
    watch: Arc<std::sync::Mutex<Watch>>,
    asked: Vec<Asked>,
    /// The step that ran last counted the picks of its links.
    counted: bool,
    report: MtpReport,
}

impl<B: MixtureGpu> std::fmt::Debug for MtpBlock<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MtpBlock").field("report", &self.report).finish_non_exhaustive()
    }
}

/// The block's part as the driver drives it.
struct BlockLayer<'a, B: MixtureGpu = Cuda> {
    part: &'a mut Part<B>,
    serial: &'a mut u32,
    pools: DevicePtr,
    wide: u64,
    head_rows: u32,
}

impl<B: MixtureGpu> BlockLayer<'_, B> {
    /// The step of the block for `rows`, whose input starts from the rows'
    /// hidden states and embeddings.
    fn env<'b>(&mut self, rows: &'b Rows<'b, B>, input: DevicePtr) -> StepEnv<'b, B> {
        // The token marks the block's route records: never 0, and never the
        // same for two steps that follow each other.
        *self.serial = self.serial.wrapping_add(1).max(1);
        StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: rows.stream,
            record: rows.record,
            segments: rows.segments,
            token: *self.serial,
            tokens: &[],
            ngram: None,
            inbound: Some(input),
            xbase: 0,
            pools: self.pools,
            replay: rows.replay,
        }
    }
}

impl<B: MixtureGpu> MtpLayer<B> for BlockLayer<'_, B> {
    fn lag(&self) -> u32 {
        1
    }

    fn keys_inputs(&self) -> Option<(DevicePtr, DevicePtr)> {
        None
    }

    fn bytes(&mut self, _: &[Segment], _: bool, _: &mut [u8]) -> Result<usize, ModelError> {
        // The part sends its records and plans itself, from its ring.
        Ok(0)
    }

    fn keys(&mut self, rows: &Rows<'_, B>) -> Result<(), ModelError> {
        let n = rows.record.dims().n_rows;
        // SAFETY: the driver's rows hold `n` hidden states and embeddings.
        let input = unsafe { self.part.mtp_input(rows.stream, rows.h, rows.e, n)? };
        let env = self.env(rows, input);
        self.part.begin_keys(&env)?;
        self.part.enqueue_keys(&env, 0)?;
        self.part.end_keys(&env)
    }

    fn link(
        &mut self,
        rows: &Rows<'_, B>,
        out: DevicePtr,
        _logits: DevicePtr,
    ) -> Result<LinkLogits, ModelError> {
        let n = rows.record.dims().n_rows;
        // SAFETY: as in `keys`.
        let input = unsafe { self.part.mtp_input(rows.stream, rows.h, rows.e, n)? };
        let env = self.env(rows, input);
        self.part.begin(&env)?;
        self.part.enqueue_layer(&env, 0)?;
        self.part.end(&env)?;
        // The residual of the link's rows is the next link's hidden state (of a block on a plain
        // residual their states behind its norm, [`Part::leave_states`]).
        // SAFETY: the part's residual holds the link's rows, `out` the
        // driver's room for them.
        unsafe {
            let bytes = (u64::from(n) * self.wide * 4) as usize;
            rows.stream.copy(out, self.part.residual(), bytes)?;
        }
        Ok(LinkLogits { ptr: self.part.head_logits(), stride: self.head_rows })
    }

    fn forget_links(&mut self) {
        // Nothing is kept: the part plans a link when it runs it.
    }

    fn save(&mut self, stream: &B::Stream, slots: &[u32]) -> Result<(), ModelError> {
        slots.iter().try_for_each(|&slot| self.part.save_slot(stream, slot))
    }

    fn restore(&mut self, stream: &B::Stream, slots: &[u32]) -> Result<(), ModelError> {
        slots.iter().try_for_each(|&slot| self.part.restore_slot(stream, slot))
    }

    fn writes_converted(&self, slot: u32, cell: u32) -> bool {
        self.part.writes_converted(slot, cell)
    }

    fn settle(&mut self, slot: u32, cells: u32) {
        self.part.settle(slot, cells);
    }
}

impl<B: MixtureGpu> MtpBlock<B> {
    /// Builds the block on `device`, next to the model part `index` that
    /// holds the output head `output` (in the order of `view`, whose tokens
    /// `head_tokens` names on the device). `opts` are the model part's: the
    /// block has the same sequences, pages and formats, and steps of up to
    /// [`MAX_BATCH`] rows. `table` is the embedding table on the host.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        name: &str,
        c: &Shape,
        w: &StreamsBlockTensors<'_>,
        opts: &Options,
        index: usize,
        output: (Mat, DevicePtr),
        head_tokens: DevicePtr,
        view: &HeadView,
        table: Arc<HostTable>,
        watch: Arc<std::sync::Mutex<Watch>>,
        device: &B::Device,
        ledger: &mut Ledger,
    ) -> Result<Self, ModelError> {
        let block = block_shape(c, w);
        // Its links have up to `MAX_BATCH` rows, its steps that only write keys up to
        // `keys_rows`.
        let model = opts;
        let opts = block_options(opts);
        let keys_rows = opts.max_rows;
        let before = ledger.reserved();
        // The draft head is the first rows of the head in the view's order.
        let (mat, at) = output;
        if view.rows == 0 || view.rows > mat.n_out {
            return Err(invalid(format!(
                "a draft head of {} rows of a head of {}",
                view.rows, mat.n_out
            )));
        }
        let head = (Mat { n_out: view.rows, ..mat }, at);
        let part = Part::open_mtp(name, &block, w, &opts, index, head, device, ledger)?;
        let weights = part.weight_bytes();
        let pool_bytes = part.pool_bytes();
        ledger.reserve(format!("{name} MTP block K, V and keys"), pool_bytes)?;
        let pools = B::DeviceBuffer::new(device, pool_bytes.max(64))?;
        // The rows of the embedding table of the tokens a link can pick, in
        // page-locked RAM (the model counts them in what it needs of `--ram`):
        // a link reads one row of them over the bus.
        let shape = table.shape();
        let tokens = view.draft_tokens();
        let kept_bytes = u64::from(view.rows) * shape.row_bytes();
        let (mut kept, kept_at) = B::mapped_pinned(device, kept_bytes.max(64) as usize)?;
        table.stage(&tokens, &mut kept[..kept_bytes as usize])?;
        let kept_tokens = if view.order.is_none() {
            None
        } else {
            let list: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            let buffer = B::DeviceBuffer::new(device, list.len() as u64)?;
            buffer.write(0, &list)?;
            Some(buffer)
        };
        let wide = block.wide() as u64;
        let kept_rows = KeptRows {
            rows: kept_at,
            tokens: kept_tokens.as_ref().map_or(DevicePtr::NULL, B::DeviceBuffer::ptr),
            count: view.rows,
        };
        let driver = Driver::open(
            device,
            ledger,
            DriverSetup {
                label: format!("{name} MTP block"),
                head_tokens,
                kept: kept_rows,
                host: Some(table),
                ..driver_setup(model, wide as u32, view.rows, shape)
            },
            keys_rows,
            false,
            |_, _| 0,
        )?;
        let report = MtpReport {
            index,
            weights,
            pools: pool_bytes,
            buffers: ledger.reserved() - before - weights - pool_bytes,
            key_rows: keys_rows,
            kept_rows: view.rows,
            kept_bytes,
        };
        Ok(Self {
            layers: part.layers(),
            part,
            driver,
            pools,
            _kept: kept,
            _kept_tokens: kept_tokens,
            serial: 0,
            wide,
            head_rows: view.rows,
            watch,
            asked: Vec::new(),
            counted: false,
            report,
        })
    }

    /// Tells the block where its experts are: layer 0 of the store.
    pub(super) fn set_experts(&mut self, at: ExpertAt) -> Result<(), ModelError> {
        self.part.set_experts(vec![at])
    }

    /// The far pool of the block's K and V, when the model keeps the K and V
    /// of some pages in host memory ([`Part::open_far`]): the flow locks its
    /// pieces with the model's.
    pub(super) fn open_far(
        &mut self,
        ram: &ares_runtime::PinnedRam,
    ) -> Result<Option<crate::blocks::far::FarPool>, ModelError> {
        self.part.open_far(ram)
    }

    pub(super) fn report(&self) -> MtpReport {
        self.report
    }

    /// Entries `first..` of the page table of `slot` are now `entries`: the
    /// block reads the tables the model reads.
    pub(super) fn update_table(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        first: u32,
        entries: impl IntoIterator<Item = u32>,
    ) -> Result<(), ModelError> {
        self.part.update_table(stream, slot, first, entries)
    }

    /// What a checkpoint keeps of the block: its slot (the carried keys of
    /// its indexer) and the sequence's carry.
    pub(super) fn extents(&self) -> [Extent; 2] {
        let row = self.wide * 4;
        [
            self.part.arena_extent(),
            Extent { base: self.driver.carry().ptr(), stride: row, bytes: row },
        ]
    }

    /// What a page holds of the block: its K/V group and its indexer's pooled
    /// keys, in the block's own pools. A tail whose one cell is its sequence's
    /// last has none of the block's cells yet.
    pub(super) fn page_parts(
        &mut self,
    ) -> Result<(Option<PageGroup<'_, B>>, Vec<PageArray>), ModelError> {
        self.part.page_parts(self.pools.ptr(), true)
    }

    /// The pool freed these pages: the block gives back what it kept for them.
    pub(super) fn release_pages(&mut self, pages: &[u32]) {
        self.part.release_pages(pages.iter().copied());
    }

    /// Runs `f` with the driver and the block's part as its layer.
    fn with_layer<T>(
        &mut self,
        f: impl FnOnce(
            &mut Driver<B>,
            &mut BlockLayer<'_, B>,
            &B::LayerKernels,
        ) -> Result<T, ModelError>,
    ) -> Result<T, ModelError> {
        let mut layer = BlockLayer {
            part: &mut self.part,
            serial: &mut self.serial,
            pools: self.pools.ptr(),
            wide: self.wide,
            head_rows: self.head_rows,
        };
        f(&mut self.driver, &mut layer, &self.layers)
    }

    /// Step 1, before the tables of the step are written: the cells the
    /// model's last step has passed. `accepted` says how many rows of the
    /// window of a slot that started at a row count (`None` when the record
    /// names no outcome for it), and `residual` is where the model's part
    /// left the residual of that step's rows (`D` f32 a row).
    pub(super) fn follow(
        &mut self,
        stream: &B::Stream,
        accepted: &dyn Fn(u32, u32) -> Option<(u32, u32, Vec<u32>)>,
        residual: DevicePtr,
    ) -> Result<(), ModelError> {
        self.with_layer(|driver, layer, layers| {
            let pools = layer.pools;
            driver.follow(layer, layers, stream, accepted, residual, DevicePtr::NULL, pools)
        })?;
        self.watch.lock().unwrap_or_else(|e| e.into_inner()).times = self.driver.times();
        Ok(())
    }

    /// The rotary positions of the rows of the step enqueued next, where they
    /// are not their cells (see `blocks::mtp::Driver::set_rotary`).
    pub(super) fn set_rotary(&mut self, rotary: Vec<[i32; 4]>) {
        self.driver.set_rotary(rotary);
    }

    /// Steps 2 and 3, after the tables of the step are written: the newest
    /// cell of every sequence of the step and the chains of `step`. `tokens`
    /// are the tokens of the step's rows, `replay` its rows that are a
    /// replay. `only` is a step that only drafts. Unless `only`, the step's
    /// rows are kept for the next step to follow.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self,
        stream: &B::Stream,
        segments: &[Segment],
        tokens: &[u32],
        replay: &[Range<u32>],
        step: Option<MtpStep>,
        only: bool,
    ) -> Result<(), ModelError> {
        self.asked.clear();
        if let Some(step) = step.filter(|s| !s.chains.is_empty()) {
            for chain in &step.chains {
                let s = segments
                    .get(chain.segment as usize)
                    .ok_or_else(|| invalid(format!("the step has no segment {}", chain.segment)))?;
                self.asked.push(Asked {
                    slot: s.slot,
                    position: s.pos0 as u32 + 1,
                    token: tokens[s.row0 as usize],
                    place: chain.place,
                    links: chain.rows.len() as u32,
                });
            }
            self.driver.draft_step(step)?;
        }
        self.with_layer(|driver, layer, layers| {
            let pools = layer.pools;
            driver.step(
                layer,
                layers,
                stream,
                segments,
                tokens,
                replay,
                DevicePtr::NULL,
                pools,
                only,
            )
        })?;
        // The picks of the step's links, for the store once the step has run.
        if !self.asked.is_empty() {
            self.part.enqueue_pick_counts(stream)?;
            self.counted = true;
        }
        Ok(())
    }

    /// The picks per expert of the links of the step that ran last, for the
    /// store's heat of the block's layer; empty when it ran no link. Call it
    /// once the step has ended on the device.
    pub(super) fn take_picks(&mut self) -> Vec<u32> {
        match std::mem::take(&mut self.counted) {
            true => self.part.pick_counts(),
            false => Vec::new(),
        }
    }

    /// The step's list of drafts, which every drafter of the device writes at
    /// the places of its windows.
    pub(super) fn list(&self) -> DevicePtr {
        self.driver.list()
    }

    /// The shared driver, whose drafts of a step the part hands out
    /// (`blocks/step.rs`).
    pub(super) fn driver(&self) -> &Driver<B> {
        &self.driver
    }

    pub(super) fn driver_mut(&mut self) -> &mut Driver<B> {
        &mut self.driver
    }

    /// The chains of the step that ran last, with their drafts as the host
    /// reads them now that the step has ended: the slot, and the newest token
    /// followed by the drafts the chain made. They go to the watchers too.
    pub(super) fn chains(&mut self) -> Vec<(u32, Vec<u32>)> {
        if self.asked.is_empty() {
            return Vec::new();
        }
        let end = self.asked.iter().map(|a| a.place + a.links).max().unwrap_or(0);
        let mut drafts = vec![u32::MAX; end as usize];
        self.driver.picked(&mut drafts);
        let mut out = Vec::with_capacity(self.asked.len());
        let mut watch = self.watch.lock().unwrap_or_else(|e| e.into_inner());
        for a in std::mem::take(&mut self.asked) {
            let made: Vec<u32> = drafts[a.place as usize..(a.place + a.links) as usize]
                .iter()
                .copied()
                .take_while(|t| *t != u32::MAX)
                .collect();
            if watch.recent.len() == Watch::KEPT {
                watch.recent.pop_front();
            }
            watch.recent.push_back(MtpDrafted {
                slot: a.slot,
                position: a.position,
                token: a.token,
                drafts: made.clone(),
            });
            let mut tokens = vec![a.token];
            tokens.extend(made);
            out.push((a.slot, tokens));
        }
        watch.times = self.driver.times();
        out
    }
}

#[cfg(test)]
mod tests {
    use ares_gguf::Gguf;

    use super::*;
    use crate::mixture::describe;
    use crate::mixture::load::expert_shape;
    use crate::mixture::part::{Frame, PartShape};
    use crate::pipeline::BlockResidual;
    use crate::qwen4exp::synthetic::Synthetic;

    /// The part of a block has room for the experts of the block's own matrices, the numbers its
    /// layer of the store has, also where they are not the model's. No reader lets such a block
    /// through yet, so it is read as the block of a model with experts like its own.
    #[test]
    fn a_blocks_part_takes_the_experts_of_the_blocks_own_matrices() {
        let open = |name: &str, bytes: Vec<u8>| {
            let name = format!("ares-block-experts-{}-{name}.gguf", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, bytes).unwrap();
            let gguf = Gguf::open(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            gguf
        };
        let small = Synthetic::small(1);
        let mut other = small.clone();
        (other.shape.n_expert, other.shape.expert_ff) = (24, 2 * small.shape.expert_ff);
        let (model, others) = (open("model", small.bytes()), open("others", other.bytes()));
        let file = open("block", other.draft_bytes(None));
        let (architecture, c) = describe(&model).unwrap();
        let crate::pipeline::DraftBlock::Streams(w) =
            architecture.block_of(&file, &others).unwrap()
        else {
            panic!("the block of a mixture is a layer of the model's kind");
        };
        let block = block_shape(&c, &w);
        let (own, models) = (block.experts(), c.experts());
        assert_eq!((own.count, own.ff), (24, 2 * models.ff));
        assert_eq!((own.used, own.shared_ff), (models.used, models.shared_ff));
        let stored = expert_shape(w.layer.ffn.experts(), &models);
        assert_eq!((stored.n_experts as usize, stored.n_ff as usize), (own.count, own.ff));
        // The step's buffers follow: the scores of the router, the inner rows of an expert.
        let opts = block_options(&Options { max_slots: 2, cells: 4096, ..Options::default() });
        let scratch = |c: &Shape| {
            Frame::new(c, &opts, &PartShape::whole(c, 0..1, true), 1).unwrap().step_bytes(&opts)
        };
        let models = FeedForward::Experts(models);
        assert!(scratch(&block) > scratch(&c.draft_block(models, BlockResidual::Streams)));

        // The model's own block has the model's numbers.
        let file = open("own", small.draft_bytes(None));
        let crate::pipeline::DraftBlock::Streams(w) = architecture.block_of(&file, &model).unwrap()
        else {
            panic!("the block of a mixture is a layer of the model's kind");
        };
        assert_eq!(block_shape(&c, &w), c.draft_block(c.ff[0], BlockResidual::Streams));
    }
}
