//! One device's part of the model: a range of layers with their dense
//! weights, the recurrent state of every sequence slot, the K/V and key pools
//! of its attention layers, the scratch of a step, and the kernels of a step.
//!
//! A step is enqueued layer by layer on the device's stream and nothing here
//! waits for the device. A layer is, in the order of section 3 of the
//! specification:
//!
//! ```text
//! (layer with the n-gram block)  decode the fetched rows, key and value, gate, window, commit
//! read                           stream norm, down, squash, up, inject, mix
//! recurrent or attention         window, and the commit of the rows that are certain
//! write + read                   one pass over the residual
//! router                         logits, picks, the route record (copied to the host on a side stream)
//! shared expert                  gate, up, down, the scalar gate
//! routed experts                 by id through the slot table; a missing one is waited for on the device
//! ```
//!
//! The write of a layer's mixture of experts is fused with the norm of the
//! next layer's read ([`Part::flush`] does it alone where a caller needs the
//! residual between layers).
//!
//! A read of a stream mixer is two launches (`Q4Kernels::read_down`,
//! `read_up`) when the mixer's matrices are float types, which they are in
//! every file seen so far, or one where the backend has it and a probe at load
//! found it faster (`MixerKernels::read`, `Part::measure_mixers`); the first
//! of them also writes the output of the half block before it, so the residual
//! alternates between two buffers.
//!
//! **Devices on every layer.** A part is then a *mixer* or one of its
//! *workers* ([`Role`]). The mixer holds the streams and runs every read; its
//! read writes the mixed input of the half block into the memory of each
//! worker that computes a share of it (its lists of departures,
//! [`regions`]). A worker computes its share of the half (key heads of a
//! recurrent layer, the shared expert, the routed experts it owns) and writes
//! its partial output into its region of the mixer's exchange buffer, where
//! the next read waits for every region and adds them to the mixer's own
//! partial in the order of the workers. The router runs on the mixer, whose
//! split kernel gives each device the record of the experts it owns. Each
//! worker and the mixer exchange on the route of their pair: with peer access
//! nothing of this passes through the host; without it the writes go to a
//! mailbox in host memory that the receiving part relays.
//!
//! Windows and commits: rows of a segment that is *direct* (a slice of a
//! prompt, a generated token without drafts) advance the recurrent state in
//! their own launches. Rows of any other segment are a window that leaves
//! the state untouched; the window keeps what a commit needs, and
//! [`Part::enqueue_commit`] replays the accepted prefix before the next
//! step.

use std::ops::Range;
use std::sync::Arc;

use ares_core::{GgmlType, Ledger};
use ares_gpu::{
    ActivationForm, Arrival, Arrivals, CacheFormat, CommitSet, Departure, Departures, DevicePtr,
    ENTRY_CELLS, ExpertChoice, ExpertSample, ExpertShape, GatedNorm, KeptRows, KeyFormat,
    ListHandOver, ListedRow, MAX_BATCH, MixerMatrix, Precision, ReadWrite, RopeParams, Route,
    Segment, SelectionRule, StateFormat, StepDims, StepRecord, StreamRead, WeightLayout,
};
use ares_quant::act;
use ares_runtime::expert_store::cpu::act_bytes as cpu_act_bytes;
use ares_runtime::{ModelError, PinnedRam};

mod core;
mod dflash;
mod frame;
mod graphs;
mod halves;
mod latent;
mod mailbox;
mod mtp;
mod pass;
mod predict;
pub(in crate::mixture) mod regions;
mod resume;
mod rounds;
mod two;
mod wide;

pub use frame::Pieces;
pub(super) use frame::ngram_shape;
pub(crate) use frame::{Frame, PartShape, frame_plan_config, geometry};
use frame::{Scratch, act_bytes, kv_layer};
pub(super) use mailbox::HostFlags;
use mailbox::Mailbox;
pub(super) use mtp::own_bytes;
#[cfg(test)]
pub use pass::ChunkAt;
pub use pass::{
    MicroPlan, PASS_RING, PassAt, PassLayout, PassPieces, PassSizes, chunks_of, micro_batches_at,
};
use regions::{LIST_CORE, LIST_MOE, LIST_RECORD};

use super::board::Board;
use super::load::{
    DeviceWeights, FfnW, FixedReadW, LayerShare, LayerW, Mat, MixerW, MoeW, NgramW, Role, SharedW,
    StreamMixerW, StreamsW,
};
use super::prune::{PartPrune, PruneMask, PruneSetup};
use super::session::IndexerOut;
use crate::blocks::far::{FarCopies, FarPool, copies};
use crate::blocks::graphs::StepGraphs;
use crate::blocks::indexer::{self, Carry, Indexer, Keys};
use crate::blocks::mixer::{Chain, Mixer, MixerWeights, Product, Read};
use ares_gpu::Cuda;

use self::core::Core;
use crate::blocks::invalid;
use crate::blocks::kv;
use crate::blocks::recurrent::{self, Recurrent};
use crate::blocks::rows::{self, HostTable};
use crate::blocks::slots::Arena;
use crate::blocks::step;
use crate::mixture::backend::prelude::*;
use crate::pipeline::shape::StreamMix;
use crate::pipeline::weights::layer_forms;
use crate::pipeline::{ExpertTensors, Shape, Tensors};

pub use crate::blocks::PAGE_ENTRY;

pub use crate::blocks::mtp::MTP_KV;

/// How many of a layer's experts in the file the measurement of the expert kernels times
/// ([`Part::measure_experts`]): they are read from the file once, 12 to 35 MB for
/// Flash-Next's files.
const SAMPLED_EXPERTS: usize = 8;

/// The choices of a device implementation.
#[derive(Clone, Debug)]
pub struct Options {
    /// The formats of K and of V of the attention layers, chosen separately.
    /// With a tile mean (`q7` to `q4`) the K/V group keeps a second, small
    /// pool of exact entries and converts tiles as they leave the newest cells
    /// ([`PAGE_ENTRY`] names the converted entry of a page).
    pub kv: (CacheFormat, CacheFormat),
    /// How the pooled keys of the indexer are stored.
    pub keys: KeyFormat,
    /// How the delta-rule matrices are stored.
    pub state: StateFormat,
    /// How a row past the dense limit picks its cells.
    pub rule: SelectionRule,
    /// The most rows of a step. A step of up to [`MAX_BATCH`] rows runs the
    /// decode kernels; a wider one (a slice of a prompt) runs the many-row kernels
    /// (see the module `wide`).
    pub max_rows: u32,
    /// The most rows of a step whose scratch the part keeps for good; 0 for
    /// `max_rows`. A wider step's scratch lies in VRAM that the expert slots
    /// lend for it ([`Part::set_lent`], `expert_store/scratch.rs`); everything
    /// else a step needs is sized for `max_rows`.
    pub own_rows: u32,
    /// The most rows of a step that runs whole layers (attention that reads, the experts,
    /// the head); 0 for `max_rows`. A wider step only writes keys and values
    /// ([`Part::begin_keys`]: an MTP block following the model's rows), and the buffers
    /// of what it does not run are sized for these rows.
    pub whole_rows: u32,
    /// The most rows of a step whose logits are wanted.
    pub logit_rows: u32,
    /// The most rows of a step that verifies drafts (a window whose rows may
    /// be rejected keeps its inputs per layer); 0 for none.
    pub window_rows: u32,
    /// Sequences at once: the slots of recurrent state.
    pub max_slots: u32,
    /// The most cells of a sequence: decides the length of a page table.
    pub cells: u32,
    /// Pages in the pools of K/V and keys, which the driver of the part lays
    /// out (`StepEnv::pools`); 0 for as many as the page tables have entries,
    /// so that every sequence slot can own pages of its own.
    pub pool_pages: u32,
    /// The pages whose K and V lie in VRAM, when not all of them do: the
    /// attention layers keep the converted entries of the pages from this one
    /// on in page-locked host memory, which the device reads over its link
    /// (`blocks/far.rs`, [`Part::open_far`]); the indexer's keys of every
    /// page stay in VRAM. `None`: every page is in VRAM.
    pub near_pages: Option<u32>,
    /// The blocks of 4 cells of the far pages that each attention layer keeps copies of in
    /// VRAM (`blocks/far/copies.rs`, #318): the blocks the indexer picks, from step to step.
    /// 0 for none; otherwise at least [`ares_gpu::FAR_MIN_SLOTS`], and only where some pages
    /// are far and the backend keeps such copies.
    pub far_copies: u32,
    /// What it costs a step that the other pages lie in host memory, as the load measured it, by
    /// which the runtime moves pages into VRAM (`ares_runtime::Model::far_price`); `None` where
    /// nobody did.
    pub far_price: Option<ares_runtime::FarPrice>,
    /// The precision of the products with the dense weights in wide steps. The
    /// server always runs [`Precision::Fast`]; the exact products are a tool of
    /// the tests.
    pub precision: Precision,
    /// Whether the logits of the wanted rows are copied to the host
    /// ([`Part::logits`]). A driver whose sampler reads them on the device
    /// ([`Part::head_logits`]) leaves it off: a row is a megabyte.
    pub host_logits: bool,
    /// Where the parts add up the device time of their kernels, by kind.
    pub profile: Option<Arc<Profile>>,
    /// What the routers do with a pick whose expert only the file holds, in
    /// steps of up to [`MAX_BATCH`] rows (`device/prune.rs`); `None`, the
    /// default, prunes nothing.
    pub prune: Option<PruneSetup>,
    /// How many layers after a layer the part that routes predicts the picks of, in a step
    /// of the decode kernels (`part/predict.rs`): 0 to 2. The expert store reads ahead what
    /// no tier holds of them; the model computes the same with any number.
    pub predict: u32,
    /// The order of the output head's rows when a draft vocabulary changes it
    /// (`blocks/head.rs`): row `r` is token `head_order[r]`, and the logits
    /// come in that order. `None`: row `r` is token `r`.
    pub head_order: Option<Arc<[u32]>>,
    /// The most rows of a wide step in which the CPU computes experts that the step misses
    /// (`wide.rs`), those that few rows picked first; a wider step brings every miss through transit.
    /// The part keeps the buffers for it: the sums on the device, and the rows' activations
    /// and the sums in page-locked memory, which bound the rows too ([`Options::wide_cpu_rows`]).
    pub cpu_rows: u32,
    /// The most rows of a prompt the part reads layer by layer (`part/pass.rs`); 0 for none.
    /// The buffers of the CPU's share are sized for passes of up to [`Options::cpu_rows`] rows
    /// too.
    pub pass_rows: u32,
    /// How large the pieces of a pass are: for tests.
    pub pieces: PassPieces,
    /// Bytes the drafters take on the device with the output head beside the model: the MTP
    /// block, whose experts stay resident there, and a DFlash drafter. A split by layers counts
    /// them on the device that takes the head, so that every device's share of its layers'
    /// experts in VRAM is what the split balances.
    pub drafter_bytes: u64,
    /// The MTP block that is to draft beside the head, whose bytes and pages the placement counts
    /// there by what it takes with these options. With it `drafter_bytes` is the DFlash drafter's
    /// alone.
    pub mtp_block: Option<Arc<super::mtp::BlockPlan>>,
    /// The window of the newest cells the MTP block's links attend over instead of the
    /// indexer's picks, and the copies in VRAM that hold it (#327). The model's parts carry it
    /// for the block (`mtp::block_options`) and attend as before.
    pub mtp_window: MtpWindow,
    /// Whether the drafters offer best-first draft trees and the model
    /// verifies them. False offers chains only, for alternating measurements;
    /// tree-only memory is then not allocated.
    pub trees: bool,
    /// The LoRA adapters loaded with the model (llama.cpp's GGUF adapters).
    pub lora: Option<Arc<crate::lora::LoraSet>>,
}

/// The window of the newest cells an MTP block's links attend over past the indexer's dense
/// limit (#327): no scores and no selection over the context, so a link's cost does not grow
/// with it (after Strata's drafter, which attends densely over its newest 32 768 cells in a
/// ring in VRAM). The ring is the block's copies of far blocks (`blocks/far/copies.rs`), sized
/// to hold the windows of the sequences a step drafts for; a cell of a near page is read where
/// it lies. The load chooses both by a measurement (`server/src/load/mixture.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpWindow {
    /// Cells of the window; 0: the links attend over the indexer's picks, as the model's
    /// layers do.
    pub cells: u32,
    /// The blocks of 4 cells the block keeps copies of in VRAM while it attends over windows
    /// (its [`Options::far_copies`]); 0 where its K and V lie in VRAM or the backend keeps no
    /// copies, and the window is read where it lies.
    pub copies: u32,
}

/// Whether [`pause_mtp_window`] paused the windows.
static MTP_WINDOW_PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For measurements only (an A B of the window against the indexer on one fill): while paused,
/// the links of every MTP block in the process attend over the indexer's picks as the model's
/// layers do, though a window was chosen. Their indexer's keys are written either way, so
/// either reads a context whole. Takes effect from the next link enqueued.
pub fn pause_mtp_window(paused: bool) {
    MTP_WINDOW_PAUSED.store(paused, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`pause_mtp_window`] paused the windows.
pub(crate) fn mtp_window_paused() -> bool {
    MTP_WINDOW_PAUSED.load(std::sync::atomic::Ordering::Relaxed)
}

impl Default for Options {
    fn default() -> Self {
        Self {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            keys: KeyFormat::F16,
            state: StateFormat::F32,
            rule: SelectionRule::CellBudget,
            max_rows: MAX_BATCH,
            own_rows: 0,
            whole_rows: 0,
            logit_rows: 1,
            window_rows: 0,
            max_slots: 1,
            cells: 4096,
            pool_pages: 0,
            near_pages: None,
            far_copies: 0,
            far_price: None,
            precision: Precision::Fast,
            host_logits: true,
            profile: None,
            prune: None,
            predict: 2,
            head_order: None,
            cpu_rows: u32::MAX,
            pass_rows: 0,
            pieces: PassPieces::default(),
            drafter_bytes: 0,
            mtp_block: None,
            mtp_window: MtpWindow::default(),
            trees: true,
            lora: None,
        }
    }
}

impl Options {
    /// The most rows of a wide step or a pass in which the CPU takes part
    /// ([`Options::cpu_rows`]), where the experts read rows of `width` values: as many as
    /// `wide::CPU_ACT_BYTES` hold, and none with [`Precision::Exact`], whose wide steps multiply the
    /// experts' f16 rows, where the CPU's are 8-bit.
    pub fn wide_cpu_rows(&self, width: u64) -> u32 {
        // A byte a value, and a scale and a sum for 32 of them.
        let held = wide::CPU_ACT_BYTES / (width + width / 4).max(1);
        match self.precision {
            Precision::Exact => 0,
            _ => self.cpu_rows.min(self.max_rows.max(self.pass_rows)).min(held as u32),
        }
    }

    /// The rows of a piece of the CPU's sums ([`PassPieces::sums_rows`]).
    pub(crate) fn cpu_sums_rows(&self, width: u64) -> u32 {
        self.wide_cpu_rows(width).min(self.pieces.sums_rows)
    }

    /// The most rows of a step on the part's own scratch.
    pub fn own_rows(&self) -> u32 {
        if self.own_rows == 0 { self.max_rows } else { self.own_rows.min(self.max_rows) }
    }

    /// The most rows of a step that runs whole layers ([`Options::whole_rows`]).
    pub fn whole_rows(&self) -> u32 {
        if self.whole_rows == 0 { self.max_rows } else { self.whole_rows.min(self.max_rows) }
    }

    /// Table entries per sequence.
    pub fn table_stride(&self) -> u32 {
        self.cells.div_ceil(ENTRY_CELLS).max(1)
    }

    /// Table entries of all sequence slots together.
    pub fn table_entries(&self) -> u32 {
        self.max_slots * self.table_stride()
    }

    /// Pages of the pools.
    pub fn pages(&self) -> u32 {
        if self.pool_pages == 0 { self.table_entries() } else { self.pool_pages }
    }

    /// The pages whose K and V lie in VRAM: at least page 0, which a table
    /// names before a driver writes it.
    pub fn near_pages(&self) -> u32 {
        self.near_pages.map_or(self.pages(), |near| near.clamp(1, self.pages()))
    }

    /// The copies of far blocks each attention layer keeps ([`Options::far_copies`]): none
    /// where every page is near.
    pub fn far_copies(&self) -> u32 {
        if self.near_pages() >= self.pages() { 0 } else { self.far_copies }
    }
}

/// What a stretch of a step's kernels is, for [`Profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Products with the dense weights of the recurrent and attention
    /// layers, the shared experts and the output head, and the preparation
    /// of their activations.
    Dense = 0,
    /// The stream mixers: norm, write, squash, mix and their three products
    /// (down, up, inject) per read.
    Mixers = 1,
    /// Convolution, delta rule and gated norm of the recurrent layers.
    Recurrent = 2,
    /// The attention path: preparing q and k, writing K and V, the indexer,
    /// block scores, selection, hand-over and attention.
    Attention = 3,
    /// Router and routed experts, with the wait for experts that were not in
    /// a slot.
    Experts = 4,
    /// Hand-overs between devices and the copies of a step's inputs.
    Exchange = 5,
    /// Everything else: the n-gram block's kernels, the gather for the head.
    Other = 6,
    /// The stream idle in front of the n-gram block: the host had not yet
    /// received the rows of the table.
    Rows = 7,
}

/// The phases, in the order of their numbers.
pub const PHASES: [Phase; 8] = [
    Phase::Dense,
    Phase::Mixers,
    Phase::Recurrent,
    Phase::Attention,
    Phase::Experts,
    Phase::Exchange,
    Phase::Other,
    Phase::Rows,
];

/// The phases that are an exchange with the other devices.
const BETWEEN: [bool; 8] = [false, false, false, false, false, true, false, false];

/// Device time per phase and device, added up over steps (the pipelines' profile with the
/// mixture's phases).
pub type Profile = crate::pipeline::profile::Profile<8>;

type Marks<B> = crate::pipeline::profile::Marks<B, 8>;

/// One step, as a part needs it.
#[derive(Clone, Copy)]
pub struct StepEnv<'a, B: MixtureGpu = Cuda> {
    /// The stream the step is enqueued on.
    pub stream: &'a B::Stream,
    /// The step record: segments, tokens, positions, the rows whose logits
    /// are wanted.
    pub record: &'a StepRecord,
    /// The segments of the record.
    pub segments: &'a [Segment],
    /// Per segment: whether it is one draft tree (empty: none).
    pub trees: &'a [bool],
    /// Per row: its parent row in a tree segment (empty: none).
    pub tree_parents: &'a [i32],
    /// A number that differs from step to step: it marks the route records.
    pub token: u32,
    /// The tokens of the rows: the part that holds the first layer stages
    /// their rows of the embedding table.
    pub tokens: &'a [u32],
    /// The stored bytes of the n-gram table rows of every row, in head
    /// order: for the layer with the n-gram block, when it is enqueued.
    pub ngram: Option<&'a [u8]>,
    /// Where the residual of the previous device arrives on this device (the
    /// stream waits for it already), for a part that does not hold the first
    /// layer.
    pub inbound: Option<DevicePtr>,
    /// The number of the step's first exchange between a mixer and its
    /// worker; the exchanges of a step are numbered from it, alike on both.
    pub xbase: u32,
    /// The memory of the pools of K/V and keys on this device: the pages
    /// times [`Part::page_bytes`] bytes; the part lays out what is in it.
    pub pools: DevicePtr,
    /// The rows of the step that are a replay (rows of the whole step): they
    /// read the cells their sequence has cached already and write neither K
    /// and V nor pooled keys. Their segments carry the replay flag in
    /// `record`.
    pub replay: &'a [Range<u32>],
}

impl<B: MixtureGpu> std::fmt::Debug for StepEnv<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepEnv").field("dims", &self.record.dims()).finish_non_exhaustive()
    }
}

/// Where a layer's experts are on the device: its slot table, its pool and
/// its host share, all the expert store's.
#[derive(Clone, Copy, Debug)]
pub struct ExpertAt {
    /// The layer's slot table (`n_experts` i32).
    pub table: DevicePtr,
    /// The pool the layer's slots are in.
    pub pool: DevicePtr,
    /// The layer's experts that the decode kernels read where they lie in RAM
    /// (`ares_cuda::FarExpert`, #219); `None` where the device does not read
    /// its misses so.
    pub far: Option<DevicePtr>,
    /// Where the host claims experts it computes itself and delivers their
    /// sums (`ares_cuda::HostShare`); `None` when every missing expert is
    /// uploaded.
    pub host: Option<DevicePtr>,
}

/// Where a recurrent layer keeps its state and what a draft window keeps: a
/// layer of the recurrent block.
type RecurrentAt = recurrent::Layer;

/// Where an attention layer has its pools and state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionAt {
    /// Offsets in the pool arena.
    kv_pool: u64,
    key_pool: u64,
    /// Offset of the carried indexer state in a slot of the state arena.
    carry: u64,
    /// Offset in the indexer's kept inputs: the raw keys of a window.
    kept_raw: u64,
    /// Offset in the exact pool of the K/V group (0 without one).
    exact: u64,
}

/// What the peer of a part needs to know of it: where the kernels of the peer
/// write what they send, in this part's memory.
#[derive(Clone, Copy, Debug)]
pub struct Ports {
    /// The flags that announce arrivals (`u32`): one per row for a partial
    /// output, one per block of the read for a mixed input.
    pub flags: DevicePtr,
    /// The flag of a route record.
    pub record_flag: DevicePtr,
    /// Where a partial output arrives: rows of `n_embd` f32.
    pub partial: DevicePtr,
    /// Where the mixed input of a recurrent half arrives, as activations.
    pub m: DevicePtr,
    /// Where the mixed input of a half block arrives in a wide step: `rows` rows of
    /// `n_embd` f32 and a flag per row.
    pub raw: DevicePtr,
    /// Where the mixed input of each layer's mixture of experts arrives, and
    /// the bytes from one layer to the next.
    pub acts: DevicePtr,
    pub act_stride: u64,
    /// Where each layer's route record arrives, and the bytes between them.
    pub records: DevicePtr,
    pub record_stride: u64,
}

/// The flags of a region of a part's exchange buffer, and on the host route its mailbox's.
pub(super) type RegionFlags = (DevicePtr, Option<HostFlags>);

/// A device a part exchanges with on every layer: a mixer's worker, or a worker's mixer.
#[derive(Clone, Debug)]
pub struct PeerLink {
    /// Where its kernels take what this part sends (memory this part's device can write): its
    /// ports, or on the host route its mailbox.
    pub ports: Ports,
    /// Per layer whether it computes a share of the recurrent or attention half.
    pub core: Vec<bool>,
    /// Where it takes the input of a half block in a step on the VRAM its expert slots lend,
    /// when the parts run such steps.
    pub lent_raw: Option<DevicePtr>,
    /// The route of the pair: on [`Route::Host`] what it sends this part arrives in this
    /// part's mailbox, and what this part sends it goes to its mailbox.
    pub route: Route,
}

/// What a mixer sends a layer's workers in a read: the input of the recurrent half (to
/// the workers that compute a share of it) or the experts' input (to every worker).
#[derive(Clone, Copy, Debug)]
struct Push {
    /// The list of departures in [`Frame::departure_bytes`]: 0 or 1.
    list: usize,
    /// The part's layer.
    layer: usize,
    /// How many workers get it.
    count: u32,
    token: u32,
}

/// The exchanges of a layer between a mixer and its workers, in the order
/// they happen: the number of an exchange is the step's base plus eight
/// times the layer plus one of these.
const X_CORE_INPUT: u32 = 0;
const X_CORE_PARTIAL: u32 = 1;
const X_MOE_INPUT: u32 = 2;
const X_RECORD: u32 = 3;
const X_MOE_PARTIAL: u32 = 4;

/// The mixed input a worker waits for: of the recurrent half, or of layer `i`'s mixture of
/// experts (in the layer's buffer of expert inputs).
#[derive(Clone, Copy, Debug)]
enum Input {
    Core,
    Moe(usize),
}

/// The output of a half block that is not yet in the residual (mixer, whole
/// part) or not yet sent (worker).
#[derive(Clone, Copy, Debug)]
enum Pending {
    /// The recurrent or attention half: whether this part computed a share
    /// of it, and the exchange in which the peers' shares cross ([`Crossing`]).
    Core { own: bool, exchange: Option<Crossing>, by: Option<DevicePtr> },
    /// The mixture of experts: the exchange in which the peers' shares
    /// cross, and whether this part computed the shared expert.
    ///
    /// `by` of either half has the constants the streams take the output with
    /// ([`StreamsW::Fixed`]); `None` where the half's read made what weighs it.
    Moe { exchange: Option<Crossing>, shared: bool, by: Option<DevicePtr> },
}

/// An exchange of partial outputs: its number and, on a mixer, how many of its workers send
/// (into the first that many regions of its exchange buffer), on a worker the region it
/// sends into.
#[derive(Clone, Copy, Debug)]
struct Crossing {
    no: u32,
    regions: u32,
    /// On a mixer, the regions whose worker sends on the host route, into the mailbox: bit
    /// `k` for region `k`, which the mixer's relays carry to its exchange buffer.
    relayed: u64,
}

/// The attention plan of a step on the device.
struct StepPlan<B: MixtureGpu = Cuda> {
    plan: B::Plan,
    /// What the hand-over of each row's lists reads, when the lists are made
    /// on the device; `None` for a plan the planner made for dense rows.
    hands: Option<Vec<ListHandOver>>,
    /// The blocks the longest row sees.
    max_blocks: u32,
    /// Whether a row's lists can name far blocks that the K/V group keeps copies of
    /// (`kv::Group::copies_serve`): the step resolves them before its attention.
    far: bool,
    /// The shadow rows of the tables that rows of draft windows read from a tile's leaving point
    /// on (`kv::Shadow`, #75), to be written in front of the step.
    shadows: Vec<kv::Shadow>,
}

impl<B: MixtureGpu> StepPlan<B> {
    /// Writes the plan, and the hand-overs of its lists where it has them, into their sections of
    /// the inbox at `host`, and returns the bytes that a step sends, the record among them. The
    /// ranges the device writes are behind them: they are room and nothing else.
    ///
    /// # Safety
    ///
    /// `host` must address the sections of `ib`, which no copy reads.
    unsafe fn stage(&self, ib: &frame::Inbox, host: *mut u8) -> Result<Range<u64>, ModelError> {
        let (bytes, written) = (self.plan.bytes(), self.plan.written());
        if bytes > ib.plan_cap {
            return Err(invalid(format!("an attention plan of {bytes} bytes")));
        }
        let mut from = ib.record;
        // SAFETY: the caller's; the plan section holds `plan_cap` bytes, the room in front of the
        // record a hand-over per row.
        unsafe {
            let to = std::slice::from_raw_parts_mut(host.add(ib.plan as usize), written as usize);
            self.plan.write(to);
            if let Some(hands) = &self.hands {
                let bytes = ListHandOver::to_bytes(hands);
                from = ib.hands_at(hands.len() as u64);
                let to = host.add(from as usize);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
            }
        }
        Ok(from..ib.plan + written)
    }
}

/// One device's part of the model.
pub struct Part<B: MixtureGpu = Cuda> {
    index: usize,
    role: Role,
    /// Whether the part starts the residual from the embeddings.
    first: bool,
    /// The layers of the part that have experts.
    moes: Vec<usize>,
    /// Whether the reads run as two fused launches.
    fused: bool,
    /// Whether the streams are mixed by constants ([`StreamMix::Fixed`]).
    fixed: bool,
    /// Whether a step leaves what the head reads of its rows where their residual was
    /// ([`Part::leave_states`]).
    leaves_states: bool,
    /// Which of the two residual buffers holds the residual.
    flipped: bool,
    opts: Options,
    device: B::Device,
    kernels: B::Kernels,
    layers: B::LayerKernels,
    q4: crate::mixture::backend::Q4<B>,
    attention: Option<B::AttentionKernels>,
    experts: B::ExpertKernels,
    side: B::Stream,
    w: DeviceWeights<B>,
    f: Frame,
    // Model sizes.
    n: u32,
    /// What the routed experts read and write: `n`, or a narrower width (`part/latent.rs`).
    width: u32,
    hc: u32,
    wide: u32,
    rank: u32,
    eps: f32,
    /// The stream mixers (`blocks/mixer.rs`).
    mixer: Mixer,
    n_vocab: u32,
    rope: RopeParams,
    /// The width of an attention head.
    attn_head_dim: u32,
    /// How a recurrent block gates and norms its output ([`crate::pipeline::shape::Recurrent::norm`]).
    recurrent_norm: GatedNorm,
    /// The values a row of the scratch of the mixers' gate holds ([`frame::parts_width`]).
    parts_width: u64,
    /// The scratch the part keeps for good, laid out as `f.own`.
    scratch: B::DeviceBuffer,
    /// Where the scratch of the running step starts: `scratch`, or the VRAM
    /// lent for a step wider than it, laid out as `lent_s` (`f.s` is the
    /// layout of the running step).
    base: DevicePtr,
    lent_s: Scratch,
    /// The most rows of a step on lent VRAM (`lent_s` is laid out for them).
    lent_rows: u32,
    /// The VRAM the expert slots lend for wide steps, when they do: its pieces, each where
    /// it starts in the layout `lent_s` and where it lies ([`Pieces`]).
    lent: Option<Pieces>,
    /// Whether the running step runs on lent VRAM.
    on_loan: bool,
    /// The far slots the sequences of the step reach: the K and V of their
    /// pages in host memory, as runs of neighbouring slots.
    far_runs: Vec<Range<u32>>,
    /// The slot arena: per sequence slot the recurrent state, the carried
    /// keys of the indexer and the n-gram history.
    state: Arena<B>,
    tables: B::DeviceBuffer,
    /// The tables as the host last wrote them, in page-locked memory, which
    /// the copies of an update read; and the entries of the attention tables
    /// for the planner.
    tables_host: B::PinnedBuffer,
    entries: Vec<u32>,
    /// The K/V group of the part's attention layers: their exact pool, the
    /// entries of the table that name it, and the rules of their rows.
    kv: Option<kv::Group<B>>,
    /// The recurrent layers: their state's format and a draft window's kept
    /// inputs.
    rec: Recurrent<B>,
    /// The raw keys of the indexer that a draft window keeps.
    kept_raw: Option<B::DeviceBuffer>,
    records: B::DeviceBuffer,
    /// Per layer the input rows of its mixture of experts as activations.
    acts: B::DeviceBuffer,
    /// The same of what its routed experts read, where they are narrower than the model.
    latents: Option<B::DeviceBuffer>,
    /// What the host reads of the routers: the records and the rows.
    board: Arc<Board<B>>,
    routed: Vec<B::Event>,
    inbox_host: B::PinnedBuffer,
    inbox: B::DeviceBuffer,
    /// For a part whose steps follow each other without the host waiting (an
    /// MTP block's): buffers the records and plans are sent from in turn, the
    /// event behind each one's copy, and the next to use.
    inbox_ring: Vec<(B::PinnedBuffer, B::Event)>,
    ring_at: usize,
    logits_host: B::PinnedBuffer,
    expert_at: Vec<ExpertAt>,
    /// The plan of the step being enqueued.
    plan: Option<StepPlan<B>>,
    /// The output of the last half block, not yet written to the residual
    /// (or, on a worker, not yet sent).
    pending: Option<Pending>,
    /// The routed experts of a decode layer, enqueued up to their launch and held there
    /// ([`Part::enqueue_layer_held`]): the layer's number among those with
    /// experts and its weights.
    held: Option<(usize, MoeW)>,
    /// The layers of the running step that are not split at their experts
    /// ([`Part::run_ahead`]).
    ahead: Vec<bool>,
    /// The instances of the decode layers' pieces recorded as CUDA graphs (`part/graphs.rs`).
    graphs: StepGraphs<usize>,
    /// Whether decode steps record their layers ([`Part::set_graphs`]).
    use_graphs: bool,
    /// The per-row LoRA scales of the step being enqueued (its device pointer and adapter
    /// count), or `None` for a step without adapters.
    lora_step: std::cell::Cell<Option<(DevicePtr, u32)>>,
    /// The adapters with a non-zero scale on some row of the step.
    lora_active: Vec<bool>,
    /// The first row of the step being enqueued in its record: 0 for a whole step, and the
    /// micro-batch's first row during a pass.
    lora_row: std::cell::Cell<u32>,
    /// A piece of layers is being recorded: what follows each router waits for its launch.
    recording: bool,
    /// What follows the routers of the piece being recorded ([`Part::after_router`]).
    behind: Vec<graphs::Behind>,
    /// The step being enqueued only writes keys ([`Part::begin_keys`]).
    keys_step: bool,
    /// The flags and the partial output a peer writes here.
    exchange: Option<B::DeviceBuffer>,
    /// Where the peers on the host route write (devices without peer access), which the
    /// part relays to its ports ([`mailbox`]); `None` when every peer is on the peer route.
    mailbox: Option<Mailbox<B>>,
    /// Per layer and expert, which worker owns the expert (a mixer's: 0 for its own, `k + 1`
    /// for worker `k`).
    owner: Option<B::DeviceBuffer>,
    /// The devices the part exchanges with, in the order of the devices: a mixer's workers,
    /// a worker's mixer.
    peers: Vec<PeerLink>,
    /// A mixer's: per layer, how many of its workers compute a share of the recurrent or
    /// attention half (they are the first of the layer's list of departures).
    core_peers: Vec<u32>,
    /// A mixer's lists of departures ([`Frame::departure_bytes`]).
    departures: Option<B::DeviceBuffer>,
    /// A worker's regions of the mixer's exchange buffer: per layer the one its share of the
    /// recurrent half goes to, and the one its experts' output goes to.
    regions: Option<(Vec<u32>, u32)>,
    /// The record of a step whose deferred segments wait for their commit,
    /// and the slot of each of its segments and whether it was direct.
    deferred: Option<(StepRecord, Vec<(u32, bool)>)>,
    status_host: B::PinnedBuffer,
    status_pending: bool,
    /// Recorded behind the copy of the status word.
    status_copied: B::Event,
    marks: Option<Marks<B>>,
    /// What steps wider than the decode kernels take need; `None` when no step has more
    /// than [`MAX_BATCH`] rows.
    wide_state: Option<wide::State<B>>,
    /// A prompt read layer by layer (`pass.rs`), while one is open.
    pass: Option<pass::State<B>>,
    /// The page-locked buffers a pass sends its inbox from, taken when the part
    /// is opened ([`Part::prepare_passes`]) and kept by the first pass.
    pass_ring: Vec<(B::PinnedBuffer, DevicePtr, B::Event)>,
    /// For a test: how long the thread of a worker stands still in the next layer it enqueues before
    /// it reads the experts' input ([`Part::read_input_late`]).
    input_late: Option<std::time::Duration>,
    pass_plans: Option<pass::PlanStage<B>>,
    /// What a part that runs the model's MTP block needs besides a layer.
    mtp: Option<mtp::State<B>>,
    /// The pruning of the routers of a part that routes.
    prune: Option<PartPrune<B>>,
    /// The predictions of the picks of the next layers, for a part that routes.
    predict: Option<predict::State<B>>,
    /// A DFlash drafter, on the part that holds the streams and the head.
    dflash: crate::pipeline::dflash::Hooks<B>,
    /// The tap the DFlash drafter reads of this model.
    dflash_tap: crate::dflash::Tap,
    /// The token embedding table on the host, for the part that embeds.
    token_rows: Option<Arc<HostTable>>,
    /// Rows of the next step that another source computed (`blocks/rows.rs`).
    spliced: Vec<rows::Splice>,
    /// The tokens of the head's rows (u32 each) when a draft vocabulary
    /// orders them, on the part with the head.
    head_tokens: Option<B::DeviceBuffer>,
}

impl<B: MixtureGpu> std::fmt::Debug for Part<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part")
            .field("index", &self.index)
            .field("layers", &self.w.layers.len())
            .field("weights", &self.w.bytes())
            .finish_non_exhaustive()
    }
}

/// What a part is built from.
#[derive(Debug)]
pub struct PartSetup<'a, B: MixtureGpu = Cuda> {
    /// The architecture of the model, which the memory accounts name the part's memory by.
    pub name: &'a str,
    /// Which part of the placement this is.
    pub index: usize,
    /// What the part is to the residual streams.
    pub role: Role,
    /// The first layer the part holds or shares.
    pub first: usize,
    /// What it holds of each layer from `first` on.
    pub shares: Vec<LayerShare>,
    /// Whether the part holds the final mixer and the output head.
    pub head: bool,
    /// How many devices it exchanges with on every layer.
    pub peers: usize,
    pub device: &'a B::Device,
    /// The device's memory accounts.
    pub ledger: &'a mut Ledger,
}

impl<B: MixtureGpu> Part<B> {
    /// Builds a part: uploads its dense weights and reserves and allocates
    /// its state, pools and scratch.
    pub fn open(
        c: &Shape,
        weights: &Tensors<'_>,
        opts: &Options,
        setup: PartSetup<'_, B>,
    ) -> Result<Self, ModelError> {
        let PartSetup { name, index, role, first, shares, head, peers, device, ledger } = setup;
        if shares.is_empty() || first + shares.len() > c.n_layer() {
            return Err(invalid(format!(
                "part {index} holds {} layers from layer {first} on",
                shares.len()
            )));
        }
        let shape = PartShape { role, first, shares, head, peers };
        let (f, attention) = Self::frame(c, opts, &shape, device)?;
        // The head's rows in the view's order, and the token of each.
        let order = opts.head_order.as_deref().filter(|_| head && role != Role::Worker);
        let w = DeviceWeights::load(
            name,
            device,
            ledger,
            c,
            weights,
            role,
            first,
            &shape.shares,
            head,
            order,
            opts.lora.clone(),
        )?;
        let starts = first == 0 && role != Role::Worker;
        let layers = first..first + shape.shares.len();
        let moes: Vec<&ExpertTensors<'_>> =
            weights.layers[layers.clone()].iter().filter_map(|layer| layer.ffn.routed()).collect();
        let mut part = Self::assemble(
            c,
            opts,
            index,
            role,
            head,
            (f, attention),
            w,
            device,
            ledger,
            starts,
            name,
        )?;
        if let Some(order) = order {
            let bytes: Vec<u8> = order.iter().flat_map(|t| t.to_le_bytes()).collect();
            ledger.reserve(format!("{name} head view tokens"), bytes.len() as u64)?;
            let tokens = B::DeviceBuffer::new(device, bytes.len() as u64)?;
            tokens.write(0, &bytes)?;
            part.head_tokens = Some(tokens);
        }
        if let Some(setup) = opts.prune.as_ref().filter(|_| role != Role::Worker) {
            part.prune = Some(PartPrune::new(
                name,
                device,
                ledger,
                setup,
                c.moe_range(layers),
                c.experts().count,
            )?);
        }
        part.measure_mixers();
        part.measure_experts(&moes);
        Ok(part)
    }

    /// Measures for each shape of the part's stream mixers (their types) how a fused read is
    /// fastest: in one launch, in two, or on the tensor cores where f16 holds the weights of all
    /// of them (`MixerKernels::measure_read`, CUDA's `Q4Kernels::measure_read`; a backend with
    /// one way measures nothing): mixers read through the chain have nothing to measure; a probe
    /// that fails leaves the shape on the two launches.
    pub(super) fn measure_mixers(&self) {
        let mixers = self.w.layers.iter().flat_map(LayerW::stream_mixers);
        let mut shapes: Vec<(ares_gpu::MixerReadShape, bool)> = Vec::new();
        for m in mixers.chain(self.w.head.and_then(|h| h.mixer.low_rank().copied())) {
            let f16 = [Some(m.down), m.inject, Some(m.up)]
                .into_iter()
                .flatten()
                .all(|m| m.range.path(Some(ares_gpu::PrefillPath::F16)).is_some());
            let shape = ares_gpu::MixerReadShape {
                hc: self.hc,
                n: self.n,
                rank: self.rank,
                down: m.down.ty,
                inject: m.inject.map(|i| i.ty),
                up: m.up.ty,
            };
            let types = [Some(shape.down), shape.inject, Some(shape.up)];
            let types: Vec<_> = types.into_iter().flatten().collect();
            if !self.q4.mixer.reads_fused(self.hc, self.n, self.rank, &types) {
                continue;
            }
            match shapes.iter_mut().find(|(s, _)| *s == shape) {
                Some((_, all)) => *all &= f16,
                None => shapes.push((shape, f16)),
            }
        }
        for (shape, f16) in shapes {
            let _ = self.q4.mixer.measure_read(&shape, f16);
        }
    }

    /// What `Part::measure_mixers` chose, per shape.
    pub fn mixer_read_choices(&self) -> Vec<(ares_gpu::MixerReadShape, ares_gpu::ReadChoice)> {
        self.q4.mixer.read_choices()
    }

    /// The shapes of the routed experts of the part's layers, each once.
    fn expert_shapes(&self) -> Vec<ExpertShape> {
        let mut shapes: Vec<ExpertShape> = Vec::new();
        for moe in self.w.moes() {
            if !shapes.contains(&moe.shape) {
                shapes.push(moe.shape);
            }
        }
        shapes
    }

    /// Measures which of the experts' decode kernels the device runs for each shape of the
    /// part's layers (`ExpertKernels::measure`: once per device and shape in the process,
    /// before the slots are filled), on the first [`SAMPLED_EXPERTS`] experts of the first of
    /// its layers in the file; `moes` are the layers' experts in the file, in the part's order.
    /// A probe that fails, as one that finds no memory, leaves the kernels that run
    /// unmeasured, and the report says so.
    pub(super) fn measure_experts(&self, moes: &[&ExpertTensors<'_>]) {
        for shape in self.expert_shapes() {
            let samples: Vec<ExpertSample<'_>> = self
                .w
                .moes()
                .zip(moes)
                .find(|(moe, _)| moe.shape == shape)
                .map(|(_, moe)| {
                    (0..moe.n_expert().min(SAMPLED_EXPERTS))
                        .map(|e| moe.matrices(e))
                        .map(|[gate, up, down]| ExpertSample { gate, up, down })
                        .collect()
                })
                .unwrap_or_default();
            if self.experts.measure(&shape, &samples).is_err() {
                self.experts.keep_choice(&shape, ExpertChoice::DEFAULT);
            }
        }
    }

    /// What `Part::measure_experts` chose, per shape.
    pub fn expert_choices(&self) -> Vec<(ExpertShape, ExpertChoice)> {
        self.expert_shapes().into_iter().map(|s| (s, self.experts.choice(&s))).collect()
    }

    /// The frame of a part of `shape` on `device`, and its attention kernels when it has
    /// attention layers: the partial states of the plans sized as the device's planner
    /// bounds them (on CUDA the frame's own configuration, so the same frame).
    fn frame(
        c: &Shape,
        opts: &Options,
        shape: &PartShape,
        device: &B::Device,
    ) -> Result<(Frame, Option<B::AttentionKernels>), ModelError> {
        let mp = B::multiprocessors(device);
        let f = Frame::new(c, opts, shape, mp)?;
        if !f.attention.iter().any(Option::is_some) {
            return Ok((f, None));
        }
        let kernels = B::AttentionKernels::load(device)?;
        // Refused here where the device's kernels cannot attend for the geometry (Turing at a
        // head size of 256 and more than 16 query heads a KV head), not at the first step.
        kernels.check(&f.geo)?;
        let config = B::plan_config(&kernels, f.plan_config);
        Ok((Frame::new_for(c, opts, shape, mp, &[], config)?, Some(kernels)))
    }

    /// The part around its weights `w` and its frame `f`: reserves (under
    /// names that start with `label`) and allocates state, pools' tables and
    /// scratch. `starts` says whether the part starts the residual from the
    /// embeddings.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        c: &Shape,
        opts: &Options,
        index: usize,
        role: Role,
        head: bool,
        (f, attention): (Frame, Option<B::AttentionKernels>),
        w: DeviceWeights<B>,
        device: &B::Device,
        ledger: &mut Ledger,
        starts: bool,
        label: &str,
    ) -> Result<Self, ModelError> {
        let mut mixer_types = Vec::new();
        let head_mixer = w.head.and_then(|h| h.mixer.low_rank().copied());
        let mixers = w.layers.iter().flat_map(LayerW::stream_mixers);
        for mixer in mixers.chain(head_mixer) {
            mixer_types.extend([mixer.down.ty, mixer.up.ty]);
            mixer_types.extend(mixer.inject.map(|m| m.ty));
        }
        let q4 = B::q4(device)?;
        let lora_mixers =
            w.layers.iter().flat_map(LayerW::stream_mixers).chain(head_mixer).any(|m| {
                m.down.lora != crate::pipeline::weights::NO_LORA
                    || m.up.lora != crate::pipeline::weights::NO_LORA
                    || m.inject.is_some_and(|m| m.lora != crate::pipeline::weights::NO_LORA)
            });
        let fused = c.stream_mix != StreamMix::Fixed
            && !lora_mixers
            && q4.mixer.reads_fused(
                c.n_stream as u32,
                c.n_embd as u32,
                c.stream_mix.rank() as u32,
                &mixer_types,
            );
        if role != Role::Whole && !fused {
            return Err(invalid(
                "two devices share layers only when the mixers run as fused reads (float \
                 matrices, a rank that is a multiple of 4 and at most 1024, and no LoRA \
                 adapter on a mixer matrix)",
            ));
        }
        ledger.reserve(format!("{label} step scratch"), f.own.len)?;
        let records_bytes = (f.record_stride * f.moe_layers).max(64);
        ledger.reserve(format!("{label} route records"), records_bytes)?;
        let acts_bytes = (f.act_stride * f.moe_layers).max(64);
        ledger.reserve(format!("{label} expert inputs"), acts_bytes)?;
        let latents_bytes = f.latent_stride * f.moe_layers;
        if latents_bytes > 0 {
            ledger.reserve(format!("{label} narrow expert inputs"), latents_bytes)?;
        }
        ledger.reserve(format!("{label} step inputs"), f.inbox.len)?;
        let tables_bytes = f.tables_bytes(opts);
        ledger.reserve(format!("{label} page tables"), tables_bytes)?;
        let exchange = if f.x_bytes > 0 {
            ledger.reserve(format!("{label} exchange"), f.x_bytes)?;
            let buffer = B::DeviceBuffer::new(device, f.x_bytes)?;
            buffer.write(0, &vec![0u8; f.x_bytes as usize])?;
            Some(buffer)
        } else {
            None
        };
        let departures = if f.departure_bytes > 0 {
            ledger.reserve(format!("{label} departures"), f.departure_bytes)?;
            Some(B::DeviceBuffer::new(device, f.departure_bytes)?)
        } else {
            None
        };
        let owner = if f.owner_bytes > 0 {
            ledger.reserve(format!("{label} expert owners"), f.owner_bytes)?;
            let buffer = B::DeviceBuffer::new(device, f.owner_bytes)?;
            buffer.write(0, &vec![0u8; f.owner_bytes as usize])?;
            Some(buffer)
        } else {
            None
        };
        if f.raw_bytes > 0 {
            ledger.reserve(format!("{label} draft window keys of the indexer"), f.raw_bytes)?;
        }
        let predict = (f.ahead_layers > 0)
            .then(|| {
                ledger.reserve(format!("{label} predicted picks"), f.predict_bytes())?;
                predict::State::open(device, &f)
            })
            .transpose()?;
        let scratch = B::DeviceBuffer::new(device, f.own.len)?;
        // A defined start: the state of a slot is cleared again when a
        // sequence starts in it.
        let state = Arena::new(
            device,
            ledger,
            &format!("{label} recurrent state"),
            f.slot_bytes,
            opts.max_slots,
        )?;
        let tables = B::DeviceBuffer::new(device, tables_bytes)?;
        let rec = Recurrent::new(device, ledger, label, &f.rec, opts.trees)?;
        let kept_raw =
            (f.raw_bytes > 0).then(|| B::DeviceBuffer::new(device, f.raw_bytes)).transpose()?;
        // The zeros stay zeros.
        scratch.write(f.own.zeros, &vec![0u8; (f.own.xn - f.own.zeros) as usize])?;
        scratch.write(f.own.status, &[0u8; 16])?;
        // The page tables start as page 0 everywhere: a row that reads an
        // entry nobody wrote reads a page that exists. A driver writes the
        // entries of the pages its sequences own ([`Part::update_table`], or
        // [`Part::own_pages`] for a session without a page pool).
        let entries = vec![PAGE_ENTRY; opts.table_entries() as usize];
        let mut start = vec![0u8; tables_bytes as usize];
        for (word, entry) in start.as_chunks_mut::<4>().0.iter_mut().zip(&entries) {
            word.copy_from_slice(&entry.to_le_bytes());
        }
        tables.write(0, &start)?;
        let mut tables_host = B::PinnedBuffer::new(device, tables_bytes as usize)?;
        // SAFETY: the buffer is `tables_bytes` long and nothing reads it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(start.as_ptr(), tables_host.as_mut_ptr(), start.len());
        }

        let stream_events = |n: usize| -> Result<Vec<B::Event>, ModelError> {
            (0..n).map(|_| B::Event::new(device).map_err(ModelError::from)).collect()
        };
        // The K/V group writes the entries of its exact tiles into the
        // attention half of the tables, which hold the conductor's entries.
        let has_attention = attention.is_some();
        let kv = has_attention
            .then(|| {
                let layers = f.attention.iter().flatten().map(|at| kv_layer(&f, at)).collect();
                kv::Group::new(
                    device,
                    ledger,
                    &format!("{label} attention layers"),
                    layers,
                    opts.kv,
                    f.exact_slots,
                    opts.pages(),
                    opts.max_slots,
                    opts.table_stride(),
                    false,
                    if opts.trees { opts.window_rows } else { 0 },
                )
            })
            .transpose()?
            .map(|mut group| {
                group.written(0, &entries);
                group
            });
        // The copies in VRAM of the far blocks the steps read (#318), where some pages are far.
        let mut kv = kv;
        if let (Some(group), Some(kernels)) = (kv.as_mut(), attention.as_ref())
            && opts.far_copies() > 0
            && kernels.far_blocks()
        {
            let geos: Vec<_> =
                f.attention.iter().flatten().map(|at| kv_layer(&f, at).geo).collect();
            let far_slots = opts.pages() - opts.near_pages();
            // The counters the resolves leave for the host, read without waiting (`/metrics`).
            let totals = B::mapped_pinned(device, geos.len() * copies::TOTALS_BYTES)?;
            group.set_copies(FarCopies::new(
                device,
                ledger,
                &format!("{label} attention layers"),
                &geos,
                (far_slots, opts.far_copies().max(ares_gpu::FAR_MIN_SLOTS)),
                Some(totals),
            )?);
        }
        let marks = opts.profile.as_ref().map(|profile| Marks::new(profile.clone(), BETWEEN));
        let kernels = B::Kernels::load(device)?;
        let wide_state = (opts.max_rows > MAX_BATCH)
            .then(|| wide::State::open(device, &kernels, &w, opts, &f))
            .transpose()?;
        let layers = B::LayerKernels::load(&kernels)?;
        layers.prepare(&layer_forms(c, w.layers.iter().map(|layer| &layer.core), opts.state))?;
        let a = &c.attention;
        let with_experts = |(i, layer): (usize, &LayerW)| layer.ffn.moe().map(|_| i);
        let moes: Vec<usize> = w.layers.iter().enumerate().filter_map(with_experts).collect();
        // Steps run on the own scratch until one is wider.
        let mut f = f;
        let lent_s = f.s;
        f.s = f.own;
        // The arena holds the adapter slices; the part no longer needs the host's copies, only
        // the rank that sizes the LoRA temporary of a frame on lent VRAM (`lend_rows`).
        let mut stored_opts = opts.clone();
        stored_opts.lora = opts.lora.as_ref().map(|set| Arc::new(set.rank_only()));
        Ok(Self {
            index,
            role,
            first: starts,
            fused,
            fixed: c.stream_mix == StreamMix::Fixed,
            leaves_states: false,
            flipped: false,
            opts: stored_opts,
            device: device.clone(),
            layers,
            kernels,
            q4,
            attention,
            experts: B::ExpertKernels::load(device)?,
            side: B::Stream::new(device)?,
            n: c.n_embd as u32,
            width: c.experts().width as u32,
            hc: c.n_stream as u32,
            wide: c.wide() as u32,
            rank: c.stream_mix.rank() as u32,
            eps: c.rms_eps,
            mixer: Mixer {
                hc: c.n_stream as u32,
                n: c.n_embd as u32,
                rank: c.stream_mix.rank() as u32,
                eps: c.rms_eps,
            },
            n_vocab: c.n_vocab as u32,
            rope: RopeParams {
                dim: a.rope.dim as u32,
                freq_base: a.rope.freq_base,
                sections: a.rope.sections.map(|s| s as u32),
                normal: a.rope.normal,
                yarn: a.rope.yarn.map(|y| y.device(a.rope.dim, a.rope.freq_base)),
            },
            attn_head_dim: a.head_dim as u32,
            recurrent_norm: c.recurrent.norm,
            parts_width: frame::parts_width(c),
            base: scratch.ptr(),
            scratch,
            lent_s,
            lent_rows: opts.max_rows,
            lent: None,
            on_loan: false,
            far_runs: Vec::new(),
            state,
            tables,
            tables_host,
            entries,
            kv,
            rec,
            kept_raw,
            records: B::DeviceBuffer::new(device, records_bytes)?,
            acts: B::DeviceBuffer::new(device, acts_bytes)?,
            latents: (latents_bytes > 0)
                .then(|| B::DeviceBuffer::new(device, latents_bytes))
                .transpose()?,
            board: Arc::new(Board::new(
                device,
                moes.len(),
                f.record_stride as usize,
                f.act_host_stride as usize,
                c.experts().width,
                (f.ahead_layers as usize, f.ahead_list_bytes as usize, f.wide_ids_bytes as usize),
            )?),
            routed: stream_events(moes.len())?,
            inbox_host: B::PinnedBuffer::new(device, f.inbox.host_len as usize)?,
            inbox: B::DeviceBuffer::new(device, f.inbox.len)?,
            inbox_ring: Vec::new(),
            ring_at: 0,
            logits_host: B::PinnedBuffer::new(
                device,
                (u64::from(opts.logit_rows)
                    * c.n_vocab as u64
                    * 4
                    * u64::from(head && opts.host_logits))
                .max(16) as usize,
            )?,
            expert_at: Vec::new(),
            plan: None,
            pending: None,
            held: None,
            ahead: Vec::new(),
            graphs: StepGraphs::default(),
            use_graphs: true,
            lora_step: std::cell::Cell::new(None),
            lora_active: Vec::new(),
            lora_row: std::cell::Cell::new(0),
            recording: false,
            behind: Vec::new(),
            keys_step: false,
            exchange,
            mailbox: None,
            owner,
            peers: Vec::new(),
            core_peers: Vec::new(),
            departures,
            regions: None,
            deferred: None,
            status_host: B::PinnedBuffer::new(device, 16)?,
            status_pending: false,
            status_copied: B::Event::new(device)?,
            marks,
            wide_state,
            pass: None,
            pass_ring: Vec::new(),
            input_late: None,
            pass_plans: None,
            mtp: None,
            prune: None,
            predict,
            dflash: Default::default(),
            dflash_tap: crate::dflash::Tap::LayerInput,
            token_rows: None,
            spliced: Vec::new(),
            head_tokens: None,
            moes,
            w,
            f,
        })
    }

    // --- facts -------------------------------------------------------------

    /// The device the part is on.
    pub fn device(&self) -> &B::Device {
        &self.device
    }

    /// The layers of the model the part holds.
    pub fn layer_range(&self) -> Range<usize> {
        let first = self.w.layers.first().map_or(0, |l| l.layer);
        first..first + self.w.layers.len()
    }

    /// Bytes of dense weights on the device.
    pub fn weight_bytes(&self) -> u64 {
        self.w.bytes()
    }

    /// How long the upload of the dense weights took.
    pub fn upload_time(&self) -> std::time::Duration {
        self.w.upload_time()
    }

    /// Whether the device's tensor cores add f16 products into f32 as fast as into
    /// f16 (`Kernels::tensor_cores_full_rate`).
    pub fn tensor_cores_full_rate(&self) -> bool {
        self.kernels.tensor_cores_full_rate()
    }

    /// The path of the tile kernels each quantized dense type takes in wide steps,
    /// measured on the device when the part was opened; none without wide steps.
    pub fn prefill_paths(&self) -> Vec<ares_gpu::PrefillChoice> {
        self.wide_state.as_ref().map_or_else(Vec::new, |wide| wide.paths(&self.kernels))
    }

    /// Bytes of recurrent state per sequence slot.
    pub fn state_bytes_per_slot(&self) -> u64 {
        self.f.slot_bytes
    }

    /// Bytes of K, V and pooled keys per page of [`ENTRY_CELLS`] cells.
    pub fn page_bytes(&self) -> u64 {
        self.f.pool_bytes / u64::from(self.opts.pages().max(1))
    }

    /// Of those, the bytes of pooled keys.
    pub fn key_page_bytes(&self) -> u64 {
        self.f.attention.iter().flatten().count() as u64 * self.f.indexer.key_slot_bytes()
    }

    /// Bytes of the step scratch, the kept window inputs, the route records
    /// and the step's inputs.
    pub fn scratch_bytes(&self) -> u64 {
        self.f.step_bytes(&self.opts)
    }

    /// The width of a residual stream, `N`.
    pub fn n_embd(&self) -> u32 {
        self.n
    }

    /// Whether the part holds attention layers, and with them pages of K/V and
    /// keys in the pools.
    pub fn has_attention(&self) -> bool {
        self.attention.is_some()
    }

    /// Whether the part holds the output head.
    pub fn has_head(&self) -> bool {
        self.w.head.is_some()
    }

    /// Whether the part holds the layer with the n-gram block, and which of
    /// its layers that is.
    pub fn ngram_layer(&self) -> Option<usize> {
        self.w.layers.iter().position(|l| l.ngram.is_some())
    }

    /// The number of layers of the part.
    pub fn n_layers(&self) -> usize {
        self.w.layers.len()
    }

    /// The number of layers of the part that have experts. The route records, the inputs and the
    /// places of the experts, and the expert store behind them, are numbered by these.
    pub fn n_moes(&self) -> usize {
        self.moes.len()
    }

    /// The number layer `i` of the part has among those with experts; `None` without any.
    pub fn moe_of(&self, i: usize) -> Option<usize> {
        self.moes.binary_search(&i).ok()
    }

    /// The first of the part's layers with experts from layer `i` on, by its number among them.
    pub fn next_moe(&self, i: usize) -> Option<usize> {
        Some(self.moes_before(i)).filter(|k| *k < self.moes.len())
    }

    /// How many of the part's layers before layer `i` have experts.
    pub fn moes_before(&self, i: usize) -> usize {
        self.moes.partition_point(|layer| *layer < i)
    }

    /// The layer of the model that is the part's `k`-th with experts.
    pub fn moe_layer(&self, k: usize) -> usize {
        self.w.layers[self.moes[k]].layer
    }

    /// The weights of the part's `k`-th layer with experts.
    fn moe_at(&self, k: usize) -> &MoeW {
        self.w.layers[self.moes[k]].ffn.moe().expect("a layer with experts")
    }

    /// Tells the part where the expert store keeps the experts of its
    /// layers, in the order of the part's layers with experts.
    pub fn set_experts(&mut self, at: Vec<ExpertAt>) -> Result<(), ModelError> {
        if at.len() != self.moes.len() {
            return Err(invalid(format!(
                "{} expert places for {} layers with experts",
                at.len(),
                self.moes.len()
            )));
        }
        self.expert_at = at;
        Ok(())
    }

    /// From now on a step ends with the rows' states behind the norm in front of the head, `n_embd`
    /// f32 a row, where their residual was ([`Part::residual`], [`Part::pass_residual`]): what the
    /// rows of an MTP block with a plain residual start from
    /// ([`BlockResidual::Plain`](crate::pipeline::BlockResidual)). Nothing else reads the residual
    /// behind the head. For a part with the head.
    pub(crate) fn leave_states(&mut self) {
        self.leaves_states = true;
    }

    /// The layer kernels of the part, for a block that drives it.
    pub(crate) fn layers(&self) -> B::LayerKernels {
        self.layers.clone()
    }

    /// The tokens of the columns of the head's logits (a u32 each) when a
    /// draft vocabulary orders the head's rows; null when column `i` is token
    /// `i`.
    pub fn head_tokens(&self) -> DevicePtr {
        self.head_tokens.as_ref().map_or(DevicePtr::NULL, B::DeviceBuffer::ptr)
    }

    /// Gives the part `n` buffers to send the records and plans of its steps
    /// from in turn, so that its steps can follow each other without the host
    /// waiting for the device between them (an MTP block's).
    pub(crate) fn set_inbox_ring(
        &mut self,
        device: &B::Device,
        n: usize,
    ) -> Result<(), ModelError> {
        // The record, the plan and the hands, which come first in the inbox.
        let len = self.f.inbox.ngram as usize;
        self.inbox_ring = (0..n)
            .map(|_| Ok((B::PinnedBuffer::new(device, len.max(64))?, B::Event::new(device)?)))
            .collect::<Result<_, ModelError>>()?;
        self.ring_at = 0;
        Ok(())
    }

    /// Gives the part that embeds the step's tokens the embedding table on
    /// the host: it stages the rows of a step's tokens and gathers them on
    /// the device (`blocks/rows.rs`).
    pub(crate) fn set_token_rows(&mut self, table: Arc<HostTable>) {
        self.token_rows = Some(table);
    }

    /// Rows of the next step whose values another source computed: row `r`
    /// of the step takes the `n_embd` f32 at the address over its gathered
    /// row (the image tower's rows at an image's positions). The addresses
    /// stay valid until the step has run.
    pub fn splice_rows(&mut self, rows: Vec<rows::Splice>) {
        self.spliced = rows;
    }

    /// Gives the routers of the part the mask of what the tiers hold, which
    /// the host writes at the start of every step; without it a part opened
    /// with [`Options::prune`] prunes nothing.
    pub fn set_prune_mask(&mut self, mask: Arc<PruneMask<B>>) {
        if let Some(prune) = &mut self.prune {
            prune.set_mask(mask);
        }
    }

    /// What the part is to the residual streams.
    pub fn role(&self) -> Role {
        self.role
    }

    /// Where a peer's kernels write what they send to this part; `None` for
    /// a part that holds whole layers.
    pub fn ports(&self) -> Option<Ports> {
        let exchange = self.exchange.as_ref()?;
        let flags = u64::from(self.f.x_flags) * 4;
        Some(Ports {
            flags: exchange.ptr(),
            record_flag: exchange.ptr().offset(flags - 4),
            partial: exchange.ptr().offset(flags.next_multiple_of(64)),
            m: self.scratch.ptr().offset(self.f.own.m),
            raw: self.scratch.ptr().offset(self.f.own.m_raw),
            acts: self.acts.ptr(),
            act_stride: self.f.act_stride,
            records: self.records.ptr(),
            record_stride: self.f.record_stride,
        })
    }

    /// The flags this part's kernels wait for (those a peer's kernels write, the record's
    /// among them), per region of the exchange buffer (a mixer's has one per worker) with on
    /// the host route the mailbox's, which its relays wait for, and how many a region has;
    /// `None` for a part that holds whole layers.
    pub(super) fn exchange_flags(&self) -> Result<Option<(Vec<RegionFlags>, u32)>, ModelError> {
        let Some(exchange) = &self.exchange else { return Ok(None) };
        let n = self.f.x_flags;
        let regions = (self.f.x_bytes / self.f.x_region.max(1)).max(1);
        let mut flags = Vec::with_capacity(regions as usize);
        for k in 0..regions {
            let at = k * self.f.x_region;
            let host = self.mailbox.as_ref().map(|m| m.host_flags(at, n)).transpose()?;
            flags.push((exchange.ptr().offset(at), host));
        }
        Ok(Some((flags, n)))
    }

    /// Takes the route to its peers: on [`Route::Host`] (a worker's pair with its mixer, or a
    /// mixer any of whose workers is on it) the part opens its mailbox, where the peers on the
    /// host route write instead of into its ports ([`Part::mailbox_ports`]), and relays what
    /// arrives there from them in front of every kernel that waits for it. Before
    /// [`Part::set_peers`] on every part.
    pub fn take_route(&mut self, route: Route) -> Result<(), ModelError> {
        if route == Route::Host && self.role != Role::Whole && self.mailbox.is_none() {
            self.mailbox = Some(Mailbox::new(&self.device, &self.f)?);
        }
        Ok(())
    }

    /// The bytes of page-locked memory of the mailbox of a part of `f`'s layout on the host
    /// route.
    pub(super) fn mailbox_bytes(f: &Frame) -> u64 {
        Mailbox::<B>::bytes(f)
    }

    /// Where a peer's kernels write what they send to this part on the host route: its
    /// mailbox's ports; `None` for a part without a mailbox ([`Part::take_route`]).
    pub fn mailbox_ports(&self) -> Option<Ports> {
        self.ports().and(self.mailbox.as_ref().map(|m| m.ports()))
    }

    /// On the host route, enqueues the relay of exchange `token` in front of the kernel that
    /// waits for it: `at` names the data and the flags in a part's ports (the mailbox's and this
    /// part's are laid out alike), `to` where the data goes when it is not this part's port
    /// (a wide step's rows on lent VRAM). Nothing on the peer route.
    fn relay(
        &self,
        stream: &B::Stream,
        token: u32,
        at: impl Fn(&Ports) -> (DevicePtr, DevicePtr),
        to: Option<DevicePtr>,
        n_flags: u32,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let (Some(mailbox), Some(own)) = (&self.mailbox, self.ports()) else { return Ok(()) };
        let ((from, from_flags), (port, flags)) = (at(&mailbox.ports()), at(&own));
        let from = Arrival { data: from, flags: from_flags, token };
        let to = Departure { data: to.unwrap_or(port), flags, token };
        // SAFETY: the mailbox is page-locked memory mapped for every device, laid out like the
        // ports (`Mailbox::new`); the ports are this part's memory; `bytes` fit both, rounded
        // within the 64-byte places of both.
        unsafe { self.q4.exchange.relay(stream, from, to, n_flags, bytes.next_multiple_of(16))? };
        Ok(())
    }

    /// Tells a mixer about its workers or a worker about its mixer, in the order of the
    /// devices (`PeerLink`): per peer its ports (memory this device can write: the peer's,
    /// or its mailbox on the host route), per layer whether it computes a share of the
    /// recurrent or attention half, where it takes the input of a half block in a step on the
    /// VRAM its expert slots lend, when the parts run such steps, and the route of the pair. A
    /// worker is told its regions of the mixer's exchange buffer as well: per layer the one its
    /// share of the recurrent half goes to, and the one of its experts' output. A mixer writes
    /// its lists of departures (waits for the device).
    pub fn set_peers(
        &mut self,
        peers: Vec<PeerLink>,
        regions: Option<(Vec<u32>, u32)>,
    ) -> Result<(), ModelError> {
        let layers = self.w.layers.len();
        let fits = match self.role {
            Role::Whole => false,
            Role::Worker => {
                peers.len() == 1 && regions.as_ref().is_some_and(|r| r.0.len() == layers)
            }
            Role::Mixer => !peers.is_empty() && regions.is_none(),
        };
        if !fits || peers.iter().any(|p| p.core.len() != layers) {
            return Err(invalid("peers for a part that shares no layers, or of other layers"));
        }
        if peers.iter().any(|p| p.route == Route::Host) && self.mailbox.is_none() {
            return Err(invalid("a peer on the host route of a part without its mailbox"));
        }
        if peers.len() > 64 {
            return Err(invalid(format!("{} workers: a mixer relays for 64 at most", peers.len())));
        }
        // The mixer waits for as many regions as the list of the recurrent half's input has
        // entries; its workers write into theirs (`regions::worker_regions`).
        let core = |k: usize, i: usize| peers[k].core[i];
        self.core_peers = (0..layers)
            .map(|i| regions::receivers(peers.len(), LIST_CORE, |k| core(k, i)).count() as u32)
            .collect();
        if let Some(buffer) = &self.departures {
            let ports: Vec<Ports> = peers.iter().map(|p| p.ports).collect();
            buffer
                .write(0, &regions::departure_table(&ports, layers, buffer.len() as usize, core))?;
        } else if self.role == Role::Mixer {
            return Err(invalid("a mixer without its lists of departures"));
        }
        self.peers = peers;
        self.regions = regions;
        Ok(())
    }

    /// The regions of a mixer's exchange buffer that the workers of list `list` of layer `i`
    /// write on the host route: bit `k` for region `k` ([`Crossing::relayed`]).
    fn relayed(&self, list: usize, i: usize) -> u64 {
        let core = |k: usize| self.peers[k].core[i];
        let host = |k: usize| self.peers[k].route == Route::Host;
        regions::relayed(self.peers.len(), list, core, host)
    }

    /// The departures of a mixer's push: its list in the table.
    fn departures(&self, push: Push) -> Result<Departures, ModelError> {
        let table = self.departures.as_ref().ok_or_else(|| invalid("no lists of departures"))?;
        let at = regions::departure_at(push.layer, push.list, self.peers.len(), 0);
        Ok(Departures { list: table.ptr().offset(at), count: push.count, token: push.token })
    }

    /// Where a wide step sends a peer the mixed input of a half block: its
    /// `raw`, on its lent VRAM when the step runs on a loan.
    fn peer_raw(&self, peer: &PeerLink) -> Result<DevicePtr, ModelError> {
        // On the host route the rows go to the peer's mailbox, and the peer's relay carries
        // them to its lent VRAM.
        if !self.on_loan || peer.route == Route::Host {
            return Ok(peer.ports.raw);
        }
        peer.lent_raw.ok_or_else(|| invalid("the peer's lent VRAM is not known"))
    }

    /// Tells a mixer which experts its workers own: a byte per layer and
    /// expert, 0 for its own, `k + 1` for worker `k`'s. Waits for the device.
    pub fn set_owner(&mut self, owner: &[u8]) -> Result<(), ModelError> {
        match &self.owner {
            Some(buffer) if owner.len() as u64 <= buffer.len() => Ok(buffer.write(0, owner)?),
            _ => Err(invalid("an owner table for a part that is no mixer, or of another size")),
        }
    }

    /// Whether the part computes a share of the recurrent or attention half
    /// of its layer `i`.
    pub fn has_core(&self, i: usize) -> bool {
        self.w.layers.get(i).is_some_and(|l| !matches!(l.core, MixerW::Empty))
    }

    fn at(&self, offset: u64) -> DevicePtr {
        // A micro-batch of a pass keeps its rows of some ranges elsewhere.
        if let Some(pass) = &self.pass {
            for &(start, len, at) in &pass.redirects {
                if offset >= start && offset < start + len {
                    return at.offset(offset - start);
                }
            }
        }
        match (&self.lent, self.on_loan) {
            (Some(pieces), true) => pieces.address(offset),
            _ => self.base.offset(offset),
        }
    }

    /// Bytes of VRAM a step wider than the part's own scratch runs on: what
    /// the expert slots of this device lend ([`Part::set_lent`]); 0 when no step
    /// is wider.
    pub fn lent_bytes(&self) -> u64 {
        if self.f.lends { self.lent_s.len } else { 0 }
    }

    /// The most rows of a step on the part's own scratch.
    pub fn own_rows(&self) -> u32 {
        self.opts.own_rows()
    }

    /// Lays the scratch of a step on lent VRAM out for steps of up to `rows`
    /// rows (at most the `max_rows` the part was opened with), when the slots
    /// cannot lend for wider ones; `shape` is the part's. Returns the bytes the
    /// slots lend for it, 0 when `rows` is no more than the own scratch holds.
    pub(crate) fn lend_rows(
        &mut self,
        c: &Shape,
        shape: &PartShape,
        rows: u32,
        pieces: &[u64],
    ) -> Result<u64, ModelError> {
        let own = self.opts.own_rows();
        let rows = rows.min(self.opts.max_rows);
        self.lent_rows = rows.max(own);
        if rows <= own {
            self.f.lends = false;
            return Ok(0);
        }
        let opts = Options { max_rows: rows, own_rows: own, ..self.opts.clone() };
        let (mp, plan) = (B::multiprocessors(&self.device), B::frame_plan(&self.device)?);
        self.lent_s = Frame::new_for(c, &opts, shape, mp, pieces, plan)?.s;
        Ok(self.lent_s.len)
    }

    /// Where the VRAM lent for steps wider than the own scratch starts, at
    /// least [`Part::lent_bytes`] of it, or `None` when it is given back. The
    /// memory is the part's until the step after the last one that ran on it
    /// has ended on the device.
    pub fn set_lent(&mut self, at: Option<Pieces>) {
        self.lent = at;
    }

    /// Lays the scratch out for a step of `rows` rows: on the own scratch, or
    /// on lent VRAM, whose zeros and status word it writes first.
    fn lay_out(&mut self, stream: &B::Stream, rows: u32) -> Result<(), ModelError> {
        if rows <= self.opts.own_rows() {
            self.on_loan = false;
            self.base = self.scratch.ptr();
            self.f.s = self.f.own;
            return Ok(());
        }
        if rows > self.lent_rows {
            return Err(invalid(format!(
                "a step of {rows} rows; the expert slots lend VRAM for {}",
                self.lent_rows
            )));
        }
        let at = self.lent.as_ref().map(|pieces| pieces.address(0)).ok_or_else(|| {
            invalid(format!(
                "a step of {rows} rows runs on VRAM the expert slots lend, and none is lent"
            ))
        })?;
        self.on_loan = true;
        self.base = at;
        self.f.s = self.lent_s;
        let s = self.lent_s;
        // SAFETY: both ranges are inside the lent scratch, which the caller
        // keeps lent while the step runs.
        unsafe {
            stream.fill(self.at(s.zeros), 0, s.zeros_len as usize)?;
            stream.fill(self.at(s.status), 0, 16)?;
        }
        Ok(())
    }

    /// The residual buffer that holds the residual, and the other one.
    fn r(&self) -> DevicePtr {
        self.at(if self.flipped { self.f.s.r2 } else { self.f.s.r })
    }

    fn r_other(&self) -> DevicePtr {
        self.at(if self.flipped { self.f.s.r } else { self.f.s.r2 })
    }

    /// The number of exchange `kind` of the part's layer `i` in the step.
    fn exchange_no(&self, env: &StepEnv<'_, B>, i: usize, kind: u32) -> u32 {
        let layer = self.w.layers.get(i).map_or(i, |l| l.layer) as u32;
        env.xbase.wrapping_add(layer * 8 + kind)
    }

    /// Where the peers' partial outputs of an exchange arrive here: into the first
    /// `crossing.regions` regions of the exchange buffer.
    fn arrivals(&self, crossing: Crossing) -> Option<Arrivals> {
        let ports = self.ports()?;
        Some(Arrivals {
            first: Arrival { data: ports.partial, flags: ports.flags, token: crossing.no },
            count: crossing.regions,
            stride: self.f.x_region,
        })
    }

    /// The f32 values of the activations of `rows` rows of `n_in` values at
    /// `offset` of the scratch.
    fn act_values(&self, offset: u64, n_in: u32, rows: u32) -> DevicePtr {
        self.at(offset + act::Layout::of(u64::from(n_in) * u64::from(rows)).values_at)
    }

    fn inbox_at(&self, offset: u64) -> DevicePtr {
        self.inbox.ptr().offset(offset)
    }

    /// The residual of the step's rows on the device, `rows * D` values:
    /// where it is once everything enqueued so far has run.
    pub fn residual(&self) -> DevicePtr {
        self.r()
    }

    /// Reads the residual of `rows` rows back. Waits for the device: for
    /// tests and measurements, after [`Part::flush`].
    pub fn read_residual(&self, rows: usize) -> Result<Vec<f32>, ModelError> {
        let at = if self.flipped { self.f.s.r2 } else { self.f.s.r };
        self.read_scratch(at, rows * self.wide as usize)
    }

    /// Overwrites the residual of the step's rows. Waits for the device.
    pub fn write_residual(&self, r: &[f32]) -> Result<(), ModelError> {
        let bytes: Vec<u8> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = if self.flipped { self.f.s.r2 } else { self.f.s.r };
        // SAFETY: the residual section holds the rows of a step; the copy
        // reads its source before the stream is waited for.
        unsafe {
            if B::PAGEABLE_COPIES {
                self.side.copy_from_host(self.at(at), bytes.as_ptr(), bytes.len())?;
            } else {
                // Staged in page-locked memory (a probe's path: allocated for the copy).
                let mut host = B::PinnedBuffer::new(&self.device, bytes.len().max(4))?;
                host[..bytes.len()].copy_from_slice(&bytes);
                self.side.copy_from_host(self.at(at), host.as_ptr(), bytes.len())?;
                self.side.synchronize()?;
            }
        }
        Ok(self.side.synchronize()?)
    }

    /// The output of the recurrent or attention part of the layer enqueued
    /// last (`rows * N` values). Waits for the device.
    pub fn read_core_out(&self, rows: usize) -> Result<Vec<f32>, ModelError> {
        self.read_scratch(self.f.s.p, rows * self.n as usize)
    }

    /// The output of the mixture of experts of the layer enqueued last
    /// (`rows * N` values), as far as this part computed it. Waits for the
    /// device.
    pub fn read_ffn_out(&self, rows: usize) -> Result<Vec<f32>, ModelError> {
        self.read_scratch(self.f.s.out, rows * self.n as usize)
    }

    /// The partial output that arrived last in `region` of the exchange buffer (`rows * N`
    /// values): after a layer and its flush, on a mixer the share of the layer's mixture of
    /// experts of its worker `region`. Waits for the device.
    pub fn read_peer_partial(&self, rows: usize, region: usize) -> Result<Vec<f32>, ModelError> {
        let Some(exchange) = &self.exchange else { return Ok(vec![0.0; rows * self.n as usize]) };
        let mut bytes = vec![0u8; rows * self.n as usize * 4];
        let at = region as u64 * self.f.x_region;
        exchange.read(at + (u64::from(self.f.x_flags) * 4).next_multiple_of(64), &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The cells of a block of the indexer's pooled keys.
    pub fn indexer_block(&self) -> u32 {
        self.f.indexer.shape.block
    }

    /// What the indexer of the part's attention layer `i` holds once the layer has run, for a
    /// probe: the queries of the step's `rows` rows as the block scores read them (normed and
    /// rotated, `rows * heads * key_dim` values) and the pooled keys of the first `blocks`
    /// blocks of the sequence in `slot` (`blocks * key_dim` values, widened to f32 from the
    /// pool's format), out of the pools at `pools`. `None` where the part holds no attention of
    /// the layer. Waits for the device: for measurements, after [`Part::flush`].
    pub fn read_indexer(
        &self,
        pools: DevicePtr,
        i: usize,
        rows: usize,
        slot: u32,
        blocks: u32,
    ) -> Result<Option<IndexerOut>, ModelError> {
        let Some(at) = self.f.attention.get(i).copied().flatten() else { return Ok(None) };
        let indexer = self.f.indexer;
        let (heads, id) = (indexer.shape.n_head as usize, indexer.shape.key_dim as usize);
        let queries = self.read_scratch(self.f.s.iq, rows * heads * id)?;
        // The pool of the layer: a slot per page, the keys of the page's blocks in order.
        let slot_bytes = indexer.key_slot_bytes() as usize;
        let per_slot = indexer.shape.blocks_per_entry() as usize;
        let pool =
            self.read_device(pools.offset(at.key_pool), self.opts.pages() as usize * slot_bytes)?;
        let stride = self.opts.table_stride() as usize;
        let table = &self.entries[slot as usize * stride..][..stride];
        let value_bytes = indexer.keys.bytes() as usize;
        let mut keys = Vec::with_capacity(blocks as usize * id);
        for j in 0..blocks as usize {
            let page = Indexer::key_entry(table[j / per_slot]) as usize;
            let at = page * slot_bytes + (j % per_slot) * id * value_bytes;
            let key = &pool[at..at + id * value_bytes];
            match indexer.keys {
                KeyFormat::F32 => {
                    keys.extend(key.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)))
                }
                KeyFormat::F16 => keys.extend(
                    key.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| ares_quant::f16_to_f32(u16::from_le_bytes(*b))),
                ),
            }
        }
        let shape = indexer.shape;
        Ok(Some(IndexerOut { queries, keys, shape, format: indexer.keys }))
    }

    fn read_scratch(&self, offset: u64, n: usize) -> Result<Vec<f32>, ModelError> {
        let bytes = self.read_device(self.at(offset), n * 4)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// `n` bytes of the device's memory at `at`, once everything enqueued so far has run.
    fn read_device(&self, at: DevicePtr, n: usize) -> Result<Vec<u8>, ModelError> {
        let mut bytes = vec![0u8; n];
        // SAFETY: the caller names memory of the part that holds `n` bytes; the stream is
        // waited for before the copy's target is read.
        unsafe {
            if B::PAGEABLE_COPIES {
                self.side.copy_to_host(bytes.as_mut_ptr(), at, n)?;
                self.side.synchronize()?;
            } else {
                // Through page-locked memory (a probe's path: allocated for the copy).
                let mut host = B::PinnedBuffer::new(&self.device, n.max(4))?;
                self.side.copy_to_host(host.as_mut_ptr(), at, n)?;
                self.side.synchronize()?;
                bytes.copy_from_slice(&host[..n]);
            }
        }
        Ok(bytes)
    }

    /// What the host reads of the part's routers, shared with whoever feeds
    /// the expert store.
    pub fn board(&self) -> Arc<Board<B>> {
        self.board.clone()
    }

    /// The route record of the part's `i`-th layer with experts as the host has it (see
    /// [`Board::record`]).
    pub fn route_record(&self, i: usize) -> &[u8] {
        self.board.record(i)
    }

    /// Bytes of the pools of K/V and keys the part needs on its device
    /// (`StepEnv::pools`), for [`Options::pages`] pages.
    pub fn pool_bytes(&self) -> u64 {
        self.f.pool_bytes
    }

    /// Entries `first..` of the page table of `slot` are now `entries` (pages
    /// as the model's `page_entry` writes them); the copies to the device are
    /// enqueued on `stream` and run before what is enqueued after them.
    pub fn update_table(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        first: u32,
        entries: impl IntoIterator<Item = u32>,
    ) -> Result<(), ModelError> {
        let stride = self.opts.table_stride();
        let total = self.opts.table_entries() as usize;
        let at = (slot * stride + first) as usize;
        let mut count = 0usize;
        // SAFETY: the mirror holds the kv entries and then the key pages,
        // `total` words each (`tables_bytes`); `at + count` is checked against
        // the slot's table before each word is written; the copies of the
        // step before have run (its stream ran empty).
        let words = unsafe {
            std::slice::from_raw_parts_mut(
                self.tables_host.as_mut_ptr().cast::<u32>(),
                self.tables_host.len() / 4,
            )
        };
        for entry in entries {
            if slot >= self.opts.max_slots || first as usize + count >= stride as usize {
                return Err(invalid(format!(
                    "page-table entry {} of slot {slot} ({} slots of {stride} entries)",
                    first as usize + count,
                    self.opts.max_slots
                )));
            }
            let i = at + count;
            self.entries[i] = entry;
            // The device names a page whose K and V are in host memory by its
            // slot there; the keys of every page are in VRAM.
            words[i] = self.kv.as_ref().map_or(entry, |kv| kv.device_entry(entry));
            words[total + i] = Indexer::key_entry(entry);
            count += 1;
        }
        if let Some(kv) = &mut self.kv {
            kv.written(at, &words[at..at + count]);
        }
        if count > 0 {
            // SAFETY: both ranges are inside the tables and the mirror.
            unsafe {
                stream.copy_from_host(
                    self.tables.ptr().offset(4 * at as u64),
                    self.tables_host.as_ptr().add(4 * at),
                    4 * count,
                )?;
                stream.copy_from_host(
                    self.tables.ptr().offset(4 * (total + at) as u64),
                    self.tables_host.as_ptr().add(4 * (total + at)),
                    4 * count,
                )?;
            }
        }
        Ok(())
    }

    /// Gives every sequence slot pages of its own: entry `i` of slot `s` is
    /// page `s * stride + i`. For a session without a page pool; waits for
    /// the device.
    pub fn own_pages(&mut self) -> Result<(), ModelError> {
        let total = self.opts.table_entries() as usize;
        if self.opts.pages() as usize != total {
            return Err(invalid("pages of their own need as many pages as table entries"));
        }
        let mut bytes = Vec::with_capacity(8 * total);
        let mut device = Vec::with_capacity(total);
        for i in 0..total as u32 {
            self.entries[i as usize] = PAGE_ENTRY | i;
            device.push(self.kv.as_ref().map_or(PAGE_ENTRY | i, |kv| kv.converted_entry(i)));
            bytes.extend(device[i as usize].to_le_bytes());
        }
        if let Some(kv) = &mut self.kv {
            kv.written(0, &device);
        }
        bytes.extend((0..total as u32).flat_map(u32::to_le_bytes));
        // SAFETY: the mirror is `bytes.len()` long, up to its padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.tables_host.as_mut_ptr(),
                bytes.len(),
            );
        }
        Ok(self.tables.write(0, &bytes)?)
    }

    /// The logits of the wanted rows of the step that ran last, `n_vocab`
    /// values per row: valid when the step's stream has run empty.
    pub fn logits(&self, rows: usize) -> &[f32] {
        let n = (rows * self.n_vocab as usize).min(self.logits_host_len() / 4);
        // SAFETY: the pinned buffer holds `logit_rows * n_vocab` f32 values
        // and is aligned to pages.
        unsafe { std::slice::from_raw_parts(self.logits_host.as_ptr().cast::<f32>(), n) }
    }

    /// Where the part left the logits of the wanted rows of the step being
    /// enqueued, on the device: a row of `n_vocab` f32 values each, valid
    /// once [`Part::end`] has enqueued the head.
    pub fn head_logits(&self) -> DevicePtr {
        self.at(self.f.s.head)
    }

    fn logits_host_len(&self) -> usize {
        if self.w.head.is_some() && self.opts.host_logits {
            self.opts.logit_rows as usize * self.n_vocab as usize * 4
        } else {
            0
        }
    }

    // --- profile -------------------------------------------------------------

    fn mark(&mut self, stream: &B::Stream, phase: Phase) -> Result<(), ModelError> {
        match &mut self.marks {
            Some(marks) => marks.mark(&self.device, stream, phase as usize),
            None => Ok(()),
        }
    }

    /// Adds the device time of the step that ran last to the profile. Waits
    /// for the device; call it when the step has ended.
    pub fn flush_profile(&mut self) -> Result<(), ModelError> {
        match &mut self.marks {
            Some(marks) => marks.flush(self.index),
            None => Ok(()),
        }
    }

    // --- the step ------------------------------------------------------------

    fn check(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let dims = env.record.dims();
        let most = if self.keys_step { self.opts.max_rows } else { self.opts.whole_rows() };
        if dims.n_rows == 0 || dims.n_rows > most {
            return Err(invalid(format!(
                "a step of {} rows; the part takes 1 to {most}{}",
                dims.n_rows,
                if self.keys_step { " that only write keys" } else { "" }
            )));
        }
        if dims.n_out > self.opts.logit_rows {
            return Err(invalid(format!(
                "logits of {} rows; the part holds {}",
                dims.n_out, self.opts.logit_rows
            )));
        }
        let cells = u64::from(self.opts.table_stride()) * u64::from(ENTRY_CELLS);
        step::check_segments(env.segments, self.opts.max_slots, cells, self.opts.kv)?;
        let unkept = self.holds_state() && !self.keeps_windows();
        if let Some(s) =
            env.segments.iter().find(|s| !s.direct && (unkept || s.n_rows > self.opts.window_rows))
        {
            return Err(invalid(format!(
                "a draft window of {} rows; {} were reserved",
                s.n_rows, self.opts.window_rows
            )));
        }
        if self.expert_at.len() != self.moes.len() {
            return Err(invalid("the part was not told where its experts are"));
        }
        if self.deferred.is_some() {
            return Err(invalid("the draft windows of the last step were not committed"));
        }
        Ok(())
    }

    /// The cells of the window of the newest cells the links of this part attend over (an MTP
    /// block's, [`MtpWindow`]), or 0 for the indexer's picks: the model's parts, a block
    /// without a window, and every block while [`pause_mtp_window`] holds.
    pub(crate) fn link_window(&self) -> u32 {
        match &self.mtp {
            Some(_) if !mtp_window_paused() => self.opts.mtp_window.cells,
            _ => 0,
        }
    }

    /// The attention plan of the step. While every row is within the dense
    /// limit the planner cuts dense causal attention: the K/V group plans the
    /// rows of a prompt together and a generated row as the only row of a step
    /// (`kv::Group::plan_rows`). A step with a row past the limit gets a plan
    /// whose lists the selection kernel fills on the device (rows within the
    /// limit get all their cells from it): a list of the cells in converted
    /// entries and one of those in exact entries, each with its pieces. A
    /// generated row has the pieces it has alone in a step; the rows of a
    /// prompt share the step's.
    fn build_plan(&self, env: &StepEnv<'_, B>) -> Result<StepPlan<B>, ModelError> {
        let (geo, ix) = (self.f.geo, self.f.ix);
        let kv = self.kv.as_ref().ok_or_else(|| invalid("no K/V group"))?;
        let n_rows = env.record.dims().n_rows;
        let stride = self.opts.table_stride();
        let last = env.segments.iter().map(|s| s.pos0 as u32 + s.n_rows).max().unwrap_or(0);
        let max_blocks = (last / ix.block).max(1);
        let attention = self.attention.as_ref().ok_or_else(|| invalid("no attention kernels"))?;
        let config = B::plan_config(attention, self.f.plan_config);
        let far = env.segments.iter().any(|s| {
            let row = (s.slot * stride) as usize;
            let pages = (s.pos0 as u32 + s.n_rows).div_ceil(ENTRY_CELLS).min(stride) as usize;
            self.entries.get(row..row + pages).is_some_and(|entries| kv.copies_serve(entries))
        });
        // The links of an MTP block over a window of the newest cells (#327): no lists and no
        // selection, every row its window.
        let window = self.link_window();
        let any_tree = env.trees.iter().any(|&tree| tree);
        if last > ix.dense_limit() && any_tree {
            return Err(invalid(format!(
                "a draft tree row past the indexer's dense limit ({}) is verified as a chain",
                ix.dense_limit()
            )));
        }
        if window > 0 && last > ix.dense_limit() {
            let mut planner = B::Planner::new(geo, config, n_rows);
            kv.plan_windows(&mut planner, env.segments, &self.entries, stride, window)?;
            let plan = planner.finish();
            self.check_states(&plan)?;
            return Ok(StepPlan { plan, hands: None, max_blocks, shadows: Vec::new(), far });
        }
        if last <= ix.dense_limit() {
            let mut planner = B::Planner::new(geo, config, n_rows);
            kv.plan_rows(
                &mut planner,
                env.segments,
                env.trees,
                env.tree_parents,
                &self.entries,
                stride,
            );
            let plan = planner.finish();
            self.check_states(&plan)?;
            return Ok(StepPlan { plan, hands: None, max_blocks, shadows: Vec::new(), far });
        }
        let entries = kv.entries(&self.entries);
        // A window's rows from a tile's leaving point on read a shadow row of the tables, behind
        // the rows of the sequences and their keys' (`Frame::tables_bytes`).
        let shadows = kv.shadows(env.segments, &self.entries, stride);
        let shadow_base = 2 * self.opts.table_entries();
        let cap = ix.max_ranges(0);
        // Per row: its pieces of the converted list and of the exact list.
        let rows = indexer::listed_rows(
            env.segments,
            n_rows,
            entries,
            stride,
            &shadows,
            shadow_base,
            config.target_blocks(),
            geo.kv_heads,
        );
        let (plan, hands) =
            <B::Plan as ares_gpu::Plan<B>>::listed(n_rows, &rows, geo.kv_heads, geo.q_per_kv, cap);
        self.check_states(&plan)?;
        Ok(StepPlan { plan, hands: Some(hands), max_blocks, shadows, far })
    }

    /// Writes the shadow rows of the step's tables (`kv::Shadow`) behind the rows of the
    /// sequences and their keys: the entries of the shadow, and the keys of the sequence's row,
    /// which name the same pages.
    fn write_shadows(
        &mut self,
        stream: &B::Stream,
        shadows: &[kv::Shadow],
    ) -> Result<(), ModelError> {
        if shadows.is_empty() {
            return Ok(());
        }
        let (total, stride) =
            (self.opts.table_entries() as usize, self.opts.table_stride() as usize);
        if self.tables_host.len() < 4 * 4 * total {
            return Err(invalid("shadow rows of the tables of a group without exact entries"));
        }
        // SAFETY: the mirror holds four regions of `total` words where the group keeps exact
        // entries (`Frame::tables_bytes`); the copies of the step before have run (its stream
        // ran empty).
        let words = unsafe {
            std::slice::from_raw_parts_mut(
                self.tables_host.as_mut_ptr().cast::<u32>(),
                self.tables_host.len() / 4,
            )
        };
        for shadow in shadows {
            let row = shadow.slot as usize * stride;
            let at = 2 * total + row;
            words[at..at + stride].copy_from_slice(&shadow.entries);
            for (key, entry) in words[at + total..at + total + stride]
                .iter_mut()
                .zip(&self.entries[row..row + stride])
            {
                *key = Indexer::key_entry(*entry);
            }
            for at in [at, at + total] {
                // SAFETY: both ranges are inside the tables and the mirror.
                unsafe {
                    stream.copy_from_host(
                        self.tables.ptr().offset(4 * at as u64),
                        self.tables_host.as_ptr().add(4 * at),
                        4 * stride,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The attention plan of a step whose rows only write keys and values: the
    /// rows (the cell each writes and its sequence's table), which the append and
    /// the indexer's keys read, and nothing to read.
    fn keys_plan(&self, env: &StepEnv<'_, B>) -> StepPlan<B> {
        let n_rows = env.record.dims().n_rows;
        let stride = self.opts.table_stride();
        let rows: Vec<ListedRow> = env
            .segments
            .iter()
            .flat_map(|s| {
                (0..s.n_rows).map(move |t| ListedRow {
                    row: s.row0 + t,
                    table: s.slot * stride,
                    pos: s.pos0 as u32 + t,
                    ..ListedRow::default()
                })
            })
            .collect();
        let plan = B::Plan::keys_only(n_rows, &rows);
        StepPlan { plan, hands: None, max_blocks: 1, shadows: Vec::new(), far: false }
    }

    /// The far slots that the sequences of the step reach: those of the pages
    /// their tables name up to their last row, in runs of neighbouring slots.
    /// Only the pieces of the far pool with a page in use are locked, so a slot
    /// between two runs may have no memory.
    fn far_runs(&self, env: &StepEnv<'_, B>) -> Vec<Range<u32>> {
        let Some(near) = self.kv.as_ref().and_then(kv::Group::near) else { return Vec::new() };
        let stride = self.opts.table_stride() as usize;
        let mut slots = Vec::new();
        for s in env.segments {
            let tiles = ((s.pos0 as u32 + s.n_rows).saturating_sub(1) / ENTRY_CELLS + 1) as usize;
            let base = s.slot as usize * stride;
            for entry in self.entries.get(base..base + tiles.min(stride)).into_iter().flatten() {
                let page = entry & !PAGE_ENTRY;
                if *entry & PAGE_ENTRY != 0 && page >= near {
                    slots.push(page - near);
                }
            }
        }
        crate::blocks::far::runs_of(slots)
    }

    /// The first far slot of a page the rows of the step write (the tiles of their own
    /// cells), `u32::MAX` when they write none.
    fn far_written(&self, env: &StepEnv<'_, B>) -> u32 {
        let Some(near) = self.kv.as_ref().and_then(kv::Group::near) else { return u32::MAX };
        let stride = self.opts.table_stride() as usize;
        let mut first = u32::MAX;
        for s in env.segments.iter().filter(|s| s.n_rows > 0) {
            let from = (s.pos0 as u32 / ENTRY_CELLS) as usize;
            let to = ((s.pos0 as u32 + s.n_rows - 1) / ENTRY_CELLS + 1) as usize;
            let base = s.slot as usize * stride;
            let tiles = base + from.min(stride)..base + to.min(stride);
            for entry in self.entries.get(tiles).into_iter().flatten() {
                let page = entry & !PAGE_ENTRY;
                if *entry & PAGE_ENTRY != 0 && page >= near {
                    first = first.min(page - near);
                }
            }
        }
        first
    }

    /// Whether the partial states of `plan` fit the scratch.
    fn check_states(&self, plan: &B::Plan) -> Result<(), ModelError> {
        let state = plan.state_bytes(&self.f.geo);
        if state > self.f.attn_state_bytes {
            return Err(invalid(format!(
                "the attention plan needs {state} bytes of partial states, {} are reserved",
                self.f.attn_state_bytes
            )));
        }
        Ok(())
    }

    /// Starts a step: sends the record, the embeddings and the attention
    /// plan to the device, starts the residual (from the embeddings, or
    /// from what the previous device handed over) and builds the rotary
    /// table.
    pub fn begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.keys_step = false;
        self.begin_step(env)
    }

    /// [`Part::begin`] for a step whose rows only write keys and values
    /// ([`Part::enqueue_keys`], an MTP block's): it may have up to `max_rows` rows,
    /// past [`Options::whole_rows`], and its attention plan holds the rows alone.
    pub fn begin_keys(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.keys_step = true;
        self.begin_step(env)
    }

    fn begin_step(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.check(env)?;
        let stream = env.stream;
        let dims = env.record.dims();
        let n = dims.n_rows;
        self.lay_out(stream, n)?;
        self.far_runs = self.far_runs(env);
        if let Some(marks) = &mut self.marks {
            marks.begin();
        }
        self.mark(stream, Phase::Other)?;
        if let Some(prune) = self.prune.as_ref().filter(|_| n <= MAX_BATCH) {
            if prune.reads_table() {
                // A drafter's layer: what its slot table names now is what the step reads.
                let table = self.expert_at[0].table;
                let n_experts = self.moe_at(0).shape.n_experts;
                // SAFETY: the table is the store's for the layer, the bytes the pruning's.
                unsafe { self.experts.present(stream, table, prune.layer(0).cached, n_experts)? };
            } else {
                prune.begin(stream)?;
            }
        }
        // The predictions of the step before read rows this step writes again.
        self.predictions_done(stream)?;
        // The status of the step before, once its copy has run: a part whose
        // steps follow each other without the host waiting reads it later.
        if self.status_pending && self.status_copied.is_done()? {
            self.status_pending = false;
            // SAFETY: the status of the step before, copied when it ended.
            let status =
                unsafe { u32::from_le_bytes(*self.status_host.as_ptr().cast::<[u8; 4]>()) };
            if status != 0 {
                return Err(invalid(format!(
                    "writing K and V reported status {status:#x} in the step before"
                )));
            }
        }
        let record = env.record.as_bytes();
        if record.len() as u64 > self.f.inbox.record_cap {
            return Err(invalid(format!("a step record of {} bytes", record.len())));
        }
        let has_attention = self.attention.is_some();
        // The exact K/V entries of the step: tiles that left their sequence's
        // newest cells are converted, the pages the rows write get exact slots,
        // and the table names them; the conversions run in front of the step.
        let status = self.at(self.f.s.status);
        if let Some(kv) = &mut self.kv {
            let reaches = kv::reaches(env.segments, env.replay, env.trees);
            let (tables, pools) = (self.tables.ptr(), env.pools);
            let kernels = self.attention.as_ref();
            kv.prepare(kernels, stream, &reaches, &self.entries, tables, pools, status, true)?;
        }
        let plan = match (has_attention, self.keys_step) {
            (false, _) => None,
            (true, false) => Some(self.build_plan(env)?),
            (true, true) => Some(self.keys_plan(env)),
        };
        if let Some(step_plan) = &plan {
            self.write_shadows(stream, &step_plan.shadows)?;
        }
        let ib = self.f.inbox;
        // The record and the plan go from the inbox, or from the next buffer
        // of the ring once the device has read what it held.
        let ring = (!self.inbox_ring.is_empty()).then_some(self.ring_at);
        let host = match ring {
            Some(k) => {
                self.ring_at = (k + 1) % self.inbox_ring.len();
                let (buffer, sent) = &mut self.inbox_ring[k];
                sent.synchronize()?;
                buffer.as_mut_ptr()
            }
            None => self.inbox_host.as_mut_ptr(),
        };
        // SAFETY: the pinned buffer has the sections of `Inbox`; the copies
        // of the step before have run (its stream ran empty), or of the
        // buffer of the ring.
        unsafe {
            std::ptr::copy_nonoverlapping(
                record.as_ptr(),
                host.add(ib.record as usize),
                record.len(),
            );
        }
        // The part that embeds stages the rows of the step's tokens from the
        // table on the host (`blocks/rows.rs`) and gathers them on the device
        // below.
        let staged = match (&self.token_rows, self.first) {
            (Some(table), true) => {
                if env.tokens.len() != n as usize {
                    return Err(invalid(format!("{} tokens for {n} rows", env.tokens.len())));
                }
                // SAFETY: the rows section of the pinned buffer ends where the
                // device's own section begins; no copy reads it now.
                let section = unsafe {
                    std::slice::from_raw_parts_mut(
                        host.add(ib.rows as usize),
                        (ib.host_len - ib.rows) as usize,
                    )
                };
                Some(table.stage(env.tokens, section)?)
            }
            (None, true) => return Err(invalid("the part that embeds has no token rows")),
            _ => None,
        };
        let mut sent = ib.record..ib.record + ib.record_cap;
        if let Some(step_plan) = &plan {
            // SAFETY: the pinned buffer has the sections of `Inbox`, and no copy reads it now.
            sent = unsafe { step_plan.stage(&ib, host) }?;
        }
        self.plan = plan;
        self.pending = None;
        self.flipped = false;
        let r = self.r();
        // SAFETY: the inbox and the scratch are this part's, sized for the
        // most rows; the inbound residual is the caller's guarantee.
        unsafe {
            let (to, bytes) = (self.inbox_at(sent.start), (sent.end - sent.start) as usize);
            stream.copy_from_host(to, host.add(sent.start as usize).cast_const(), bytes)?;
            if let Some(k) = ring {
                self.inbox_ring[k].1.record(stream)?;
            }
            if let (Some(bytes), Some(table)) = (staged, &self.token_rows) {
                // The rows of the step, and their values where the write
                // reads them; rows another source computed go over theirs.
                let (at, x) = (self.inbox_at(ib.rows), self.inbox_at(ib.x));
                let from = self.inbox_host.as_ptr().add(ib.rows as usize);
                stream.copy_from_host(at, from, bytes)?;
                let source = rows::source(&table.shape(), KeptRows::NONE, at);
                self.layers.embed_gather(stream, self.inbox_at(ib.record), dims, &source, x)?;
                self.lora_embed(stream, self.inbox_at(ib.record), x, dims.n_rows)?;
                rows::splice(stream, x, self.n, &std::mem::take(&mut self.spliced))?;
            }
            if self.first {
                // 3.1: the embedding in every stream. The write kernel adds
                // `x * 2 sigmoid(0)`, which is `x`, to the zeroed streams.
                stream.fill(r, 0, (n * self.wide * 4) as usize)?;
                self.q4.mixer.stream_write(
                    stream,
                    r,
                    self.inbox_at(ib.x),
                    self.at(self.f.s.zeros),
                    n,
                    self.hc,
                    self.n,
                )?;
            } else if self.role == Role::Whole {
                let from =
                    env.inbound.ok_or_else(|| invalid("no residual from the device before"))?;
                stream.copy(r, from, (n * self.wide * 4) as usize)?;
            }
            self.mark(stream, Phase::Exchange)?;
            if has_attention {
                self.rotary_rows(stream, dims)?;
            }
        }
        // A sequence that starts in a slot starts from zero state.
        self.state.clear_starting(stream, env.segments)?;
        self.mark(stream, Phase::Other)
    }

    /// The rotary table of the rows of the record in the inbox, of a model whose attention rotates
    /// something.
    ///
    /// # Safety
    ///
    /// The inbox holds the record of `dims`, whose rows the scratch has room for.
    unsafe fn rotary_rows(&self, stream: &B::Stream, dims: StepDims) -> Result<(), ModelError> {
        if self.rope.dim == 0 {
            return Ok(());
        }
        let (step, table) = (self.inbox_at(self.f.inbox.record), self.at(self.f.s.rope));
        // SAFETY: the caller's.
        unsafe { self.layers.rope_table(stream, step, dims, table, self.rope)? };
        Ok(())
    }

    /// `y = m x` for the `rows` rows of activations at `act`, with the decode
    /// kernels.
    ///
    /// # Safety
    ///
    /// `act` must hold the activations of `rows` rows of `m.n_in` values in
    /// the form the matrix's type reads, `y` `rows * m.n_out` f32 values.
    unsafe fn product(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.product_weight(stream, m, act, y, rows)? };
        // SAFETY: the caller's.
        unsafe { self.lora_add(stream, m, x, y, rows) }
    }

    /// [`Part::product`] for the wanted rows of the output head, whose scales are those of
    /// the record rows `record`'s list of picked rows names (plus the pass's row offset).
    ///
    /// # Safety
    ///
    /// As [`Part::product`], with `record` addressing the step record on the device and `rows`
    /// the number of its picked rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn product_picked(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        rows: u32,
        record: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.product_weight(stream, m, act, y, rows)? };
        // SAFETY: the caller's.
        unsafe { self.lora_add_picked(stream, m, x, y, rows, record) }
    }

    /// The weight product of [`Part::product`], without its LoRA delta.
    ///
    /// # Safety
    ///
    /// As [`Part::product`] for the weight product alone.
    unsafe fn product_weight(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the matrix is in the arena as the file stores it; the rest is the caller's
        // guarantee.
        unsafe {
            if Self::is_wide(rows) {
                self.wide_product(stream, m, act, y, rows)
            } else {
                Ok(self.kernels.matvec(
                    stream,
                    m.ty,
                    self.w.mat(m),
                    act,
                    y,
                    m.n_in,
                    m.n_out,
                    rows,
                )?)
            }
        }
    }

    /// Adds the LoRA delta of `m` to the product `y` from the plain f32 rows `x`.
    ///
    /// # Safety
    ///
    /// `x` must address `rows * m.n_in` f32 values, `y` `rows * m.n_out` f32 values, and the
    /// scratch holds the low-rank temporary.
    pub(super) unsafe fn lora_add(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        if m.lora == crate::pipeline::weights::NO_LORA || rows == 0 {
            return Ok(());
        }
        let Some((scales, count)) = self.lora_step.get() else { return Ok(()) };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL {
            return Ok(());
        }
        let Some(group) = self.w.lora_groups.get(m.lora as usize) else {
            return Err(invalid("a LoRA group past the model's groups"));
        };
        let scales = scales.offset(u64::from(self.lora_row.get()) * u64::from(count) * 4);
        let tmp = self.at(self.f.s.lora);
        for entry in &group.entries {
            if !self.lora_active.get(entry.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter matrices and the scratch are in the arena and sized for the
            // entry; the scales address `rows * count` f32 values.
            unsafe {
                self.kernels.lora_rank(
                    stream,
                    x,
                    self.w.at(entry.a),
                    tmp,
                    rows,
                    entry.n_in,
                    entry.rank,
                )?;
                self.kernels.lora_add(
                    stream,
                    tmp,
                    self.w.at(entry.b),
                    y,
                    scales.offset(u64::from(entry.adapter) * 4),
                    rows,
                    entry.rank,
                    entry.n_out,
                    count,
                )?;
            }
        }
        Ok(())
    }

    /// The plain f32 values in an activation layout at `act` for `n` values a row.
    pub(super) fn act_f32(&self, act: DevicePtr, n: u32, rows: u32) -> DevicePtr {
        act.offset(act::Layout::of(u64::from(n) * u64::from(rows)).values_at)
    }

    /// The LoRA scales of the next step.
    pub fn set_lora_step(&mut self, lora: Option<(DevicePtr, u32)>, active: Vec<bool>) {
        self.lora_step.set(lora);
        self.lora_active = if lora.is_some() { active } else { Vec::new() };
        self.lora_row.set(0);
    }

    /// Which `(adapter, tensor)` pairs the part's device bound.
    pub(crate) fn lora_bound_pairs(&self) -> &[(u32, String)] {
        &self.w.lora_bound
    }

    /// Whether the adapter group `id` has any adapter active on this step.
    pub(super) fn lora_group_active(&self, id: u32) -> bool {
        let Some(group) = self.w.lora_groups.get(id as usize) else { return false };
        group
            .entries
            .iter()
            .any(|e| self.lora_active.get(e.adapter as usize).copied().unwrap_or(false))
    }

    /// [`Part::lora_add`] for the wanted rows of the output head: the scale of row `row` is
    /// that of record row `lora_row + picked[row]` in the record's list of picked rows.
    ///
    /// # Safety
    ///
    /// As [`Part::lora_add`], with `record` addressing the step record on the device.
    unsafe fn lora_add_picked(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        rows: u32,
        record: DevicePtr,
    ) -> Result<(), ModelError> {
        if m.lora == crate::pipeline::weights::NO_LORA || rows == 0 {
            return Ok(());
        }
        let Some((scales, count)) = self.lora_step.get() else { return Ok(()) };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL {
            return Ok(());
        }
        let Some(group) = self.w.lora_groups.get(m.lora as usize) else {
            return Err(invalid("a LoRA group past the model's groups"));
        };
        let tmp = self.at(self.f.s.lora);
        for entry in &group.entries {
            if !self.lora_active.get(entry.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter matrices and the scratch are in the arena and sized for the
            // entry; `record` is the step record whose picked rows name the scales.
            unsafe {
                self.kernels.lora_rank(
                    stream,
                    x,
                    self.w.at(entry.a),
                    tmp,
                    rows,
                    entry.n_in,
                    entry.rank,
                )?;
                self.kernels.lora_add_picked(
                    stream,
                    record,
                    tmp,
                    self.w.at(entry.b),
                    y,
                    scales.offset(u64::from(entry.adapter) * 4),
                    rows,
                    entry.rank,
                    entry.n_out,
                    count,
                    self.lora_row.get(),
                )?;
            }
        }
        Ok(())
    }

    /// Adds the embedding table's LoRA delta to the gathered rows at `x`.
    pub(super) unsafe fn lora_embed(
        &self,
        stream: &B::Stream,
        record: DevicePtr,
        x: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let Some((scales, count)) = self.lora_step.get() else { return Ok(()) };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL || self.w.lora_embed.is_empty() {
            return Ok(());
        }
        let scales = scales.offset(u64::from(self.lora_row.get()) * u64::from(count) * 4);
        for e in &self.w.lora_embed {
            if !self.lora_active.get(e.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter table and the rows are on the device.
            unsafe {
                self.kernels.lora_embed_add(
                    stream,
                    record,
                    self.w.at(e.a),
                    self.w.at(e.b),
                    x,
                    scales.offset(u64::from(e.adapter) * 4),
                    rows,
                    e.rank,
                    self.n,
                    self.n_vocab,
                    count,
                )?;
            }
        }
        Ok(())
    }

    /// `y = m x` for a matrix the step multiplies with unquantized values, whatever type
    /// the file stores it in: the stream mixers' and the n-gram block's. Reads the f32
    /// section of the rows at `act` ([`Kernels::matvec_exact`]; in a wide step
    /// [`Part::wide_float`]).
    ///
    /// # Safety
    ///
    /// As [`Part::product`], with only the f32 section of the rows written.
    unsafe fn exact_product(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.exact_weight(stream, m, act, y, rows)? };
        // SAFETY: the caller's.
        unsafe { self.lora_add(stream, m, x, y, rows) }
    }

    /// The weight product of [`Part::exact_product`], without its LoRA delta.
    ///
    /// # Safety
    ///
    /// As [`Part::exact_product`] for the weight product alone.
    unsafe fn exact_weight(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the matrix is in the arena as the file stores it; the rest is the caller's
        // guarantee.
        unsafe {
            if Self::is_wide(rows) {
                self.wide_float(stream, m, act, y, rows)
            } else {
                let w = self.w.mat(m);
                Ok(self.kernels.matvec_exact(stream, m.ty, w, act, y, m.n_in, m.n_out, rows)?)
            }
        }
    }

    /// The step between two halves of a residual whose streams are mixed by constants
    /// ([`StreamsW::Fixed`]): the write `write` of the half before, then the read of every one of
    /// `reads`, whose rows go to the address beside it as activations.
    fn fixed_step(
        &mut self,
        stream: &B::Stream,
        write: Option<ReadWrite>,
        reads: &[(FixedReadW, DevicePtr)],
        rows: u32,
    ) -> Result<(), ModelError> {
        let own = |w: ReadWrite| w.own.ok_or_else(|| invalid("nothing of this part to write"));
        let write = write.map(|w| Ok::<_, ModelError>((own(w)?, w.inj))).transpose()?;
        let (r, hc, n) = (self.r(), self.hc, self.n);
        let reads: Vec<StreamRead> = reads
            .iter()
            .map(|(w, act)| StreamRead {
                read: self.w.at(w.read),
                norm: self.w.at(w.norm),
                act: *act,
            })
            .collect();
        // SAFETY: scratch of this part sized for the most rows; weights in the arena.
        unsafe { self.layers.stream_step(stream, r, write, &reads, rows, (hc, n), self.eps)? };
        self.mark(stream, Phase::Mixers)
    }

    /// The read in front of a half or of the head, after the write `write` of the half block
    /// before it: by constants, with what router and experts read there (`early`) in the same
    /// launch, or through the mixer of low rank ([`Part::read_low_rank`]).
    #[allow(clippy::too_many_arguments)]
    fn read(
        &mut self,
        stream: &B::Stream,
        mixer: &StreamsW,
        (write, relayed): (Option<ReadWrite>, u64),
        inj: Option<DevicePtr>,
        m: DevicePtr,
        early: Option<(FixedReadW, DevicePtr)>,
        push: Option<Push>,
        rows: u32,
    ) -> Result<(), ModelError> {
        match mixer {
            StreamsW::Fixed(read, _) => {
                if push.is_some() {
                    return Err(invalid("streams mixed by constants are read on one device"));
                }
                let reads = [Some((*read, m)), early];
                let reads: Vec<_> = reads.into_iter().flatten().collect();
                self.fixed_step(stream, write, &reads, rows)
            }
            StreamsW::LowRank(_) if early.is_some() => {
                Err(invalid("a read in front of the mixer from streams mixed by weights"))
            }
            StreamsW::LowRank(mixer) => {
                self.read_low_rank(stream, mixer, (write, relayed), inj, m, push, rows)
            }
        }
    }

    /// The read of a stream mixer, after the write `write` of the half block
    /// before it (with the regions its peers on the host route send, [`Part::take_write`]):
    /// leaves the mixed input as activations at `m` (with `push` in the peer's memory as
    /// well) and the inject values in `inj`.
    #[allow(clippy::too_many_arguments)]
    fn read_low_rank(
        &mut self,
        stream: &B::Stream,
        mixer: &StreamMixerW,
        (write, relayed): (Option<ReadWrite>, u64),
        inj: Option<DevicePtr>,
        m: DevicePtr,
        push: Option<Push>,
        rows: u32,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let (n, wide, rank) = (self.n, self.wide, self.rank);
        self.relay_partial(stream, write, relayed, rows)?;
        let xn = self.act_values(s.xn, wide, rows);
        // A mixer has no factors ([`Table::plain`](crate::files)).
        let matrix = |m: &Mat| MixerMatrix { ptr: self.w.mat(m).at, ty: m.ty };
        let weights = MixerWeights {
            norm: self.w.at(mixer.norm),
            down: matrix(&mixer.down),
            up: matrix(&mixer.up),
            inject: mixer.inject.as_ref().map(matrix),
        };
        let read = Read { write, xn, partials: self.at(s.partials), m, inj, rows };
        // The fused read is made for a few rows: each block multiplies its rows by the
        // mixer's matrices out of the cache. A wide step takes the separate kernels instead,
        // whose products multiply eight rows at a time over several streams.
        let wide_step = Self::is_wide(rows);
        if self.fused && !wide_step {
            // A read that writes goes from one residual buffer to the other:
            // every block of the launch reads the streams.
            let writes = write.is_some_and(|w| w.own.is_some() || w.peers.is_some());
            let (src, dst) = (self.r(), if writes { self.r_other() } else { self.r() });
            let push = push.map(|p| self.departures(p)).transpose()?;
            // SAFETY: scratch of this part sized for the most rows; weights
            // in the arena; a peer's memory as `set_peers` was told.
            let wrote = unsafe {
                self.mixer.fused_read::<B>(
                    &self.q4.mixer,
                    stream,
                    &weights,
                    (src, dst),
                    &read,
                    push,
                )?
            };
            self.flipped ^= wrote;
            return self.mark(stream, Phase::Mixers);
        }
        if !wide_step
            && (push.is_some() || write.is_some_and(|w| w.peers.is_some() || w.own.is_none()))
        {
            return Err(invalid("an exchange with a peer needs the fused read"));
        }
        let chain = Chain {
            xn_in: self.at(s.xn),
            down: self.at(s.down),
            lo: self.act_values(s.lo, rank, rows),
            lo_in: self.at(s.lo),
            gate: self.at(s.gate),
        };
        if wide_step && B::MixerKernels::reads_wide(self.mixer.hc, n, rank) {
            // SAFETY: as below.
            unsafe { self.wide_read(stream, mixer, &weights, &read)? };
            self.push_mixed(stream, push, rows)?;
            return self.mark(stream, Phase::Mixers);
        }
        let product = |which: Product, input: DevicePtr, output: DevicePtr| {
            let m = match which {
                Product::Down => &mixer.down,
                Product::Up => &mixer.up,
                Product::Inject => mixer.inject.as_ref().ok_or_else(|| invalid("no inject"))?,
            };
            let src = match which {
                Product::Up => self.act_values(s.lo, rank, rows),
                Product::Down | Product::Inject => self.act_values(s.xn, wide, rows),
            };
            // SAFETY: as the read's.
            unsafe { self.exact_product(stream, m, input, src, output, rows) }
        };
        // SAFETY: scratch of this part sized for the most rows; weights in
        // the arena; a peer's memory as `set_peers` was told.
        unsafe {
            let r = self.r();
            self.mixer.chain_read::<B>(
                &self.q4.mixer,
                stream,
                &weights,
                r,
                &read,
                &chain,
                &product,
            )?;
        }
        self.push_mixed(stream, push, rows)?;
        self.mark(stream, Phase::Mixers)
    }

    /// Sends the mixed values of a read of separate kernels to every worker that takes part,
    /// which prepares them itself: those that compute a share of the recurrent half (the first
    /// in the departures' lists), or all for the experts.
    fn push_mixed(
        &self,
        stream: &B::Stream,
        push: Option<Push>,
        rows: u32,
    ) -> Result<(), ModelError> {
        let Some(push) = push else {
            return Ok(());
        };
        let values = self.act_values(self.f.s.m, self.n, rows);
        let core = |k: usize| self.peers[k].core[push.layer];
        for k in regions::receivers(self.peers.len(), push.list, core) {
            let peer = &self.peers[k];
            let to = Departure {
                data: self.peer_raw(peer)?,
                flags: peer.ports.flags,
                token: push.token,
            };
            // SAFETY: the mixed values are this part's scratch; a peer's memory as `set_peers`
            // was told.
            unsafe {
                self.q4.exchange.swap(
                    stream,
                    Some((Some(values), None, None, to)),
                    None,
                    None,
                    None,
                    rows,
                    self.n,
                )?;
            }
        }
        Ok(())
    }

    /// The relays of the partial outputs that `write` waits for from the peers on the host
    /// route (the regions of `relayed`): per peer a row of `n` values and a flag per row, in
    /// its region.
    fn relay_partial(
        &self,
        stream: &B::Stream,
        write: Option<ReadWrite>,
        relayed: u64,
        rows: u32,
    ) -> Result<(), ModelError> {
        let Some(arrivals) = write.and_then(|w| w.peers) else { return Ok(()) };
        let bytes = u64::from(rows) * u64::from(self.n) * 4;
        for k in (0..arrivals.count).filter(|k| relayed >> k & 1 == 1) {
            let at = u64::from(k) * arrivals.stride;
            let place = |p: &Ports| (p.partial.offset(at), p.flags.offset(at));
            self.relay(stream, arrivals.first.token, place, None, rows, bytes)?;
        }
        Ok(())
    }

    /// The pending output as the write in front of a read takes it, with the regions of the
    /// exchange buffer whose peers send on the host route ([`Crossing::relayed`]).
    fn take_write(&mut self) -> (Option<ReadWrite>, u64) {
        let s = self.f.s;
        let relayed = |x: Option<Crossing>| x.map_or(0, |x| x.relayed);
        let write = match self.pending.take() {
            None => return (None, 0),
            Some(Pending::Core { own, exchange, by }) => (
                ReadWrite {
                    own: own.then(|| self.at(s.p)),
                    inj: by.unwrap_or_else(|| self.at(s.inj_a)),
                    peers: exchange.and_then(|x| self.arrivals(x)),
                },
                relayed(exchange),
            ),
            Some(Pending::Moe { exchange, by, .. }) => (
                ReadWrite {
                    own: Some(self.at(s.out)),
                    inj: by.unwrap_or_else(|| self.at(s.inj_f)),
                    peers: exchange.and_then(|x| self.arrivals(x)),
                },
                relayed(exchange),
            ),
        };
        (Some(write.0), write.1)
    }

    /// A worker's exchange: sends the pending partial output to the mixer,
    /// then waits for the mixed input of exchange `wait`. After the wait it
    /// computes the scalar gate of the shared expert (`gate`: its weights,
    /// the rows that arrived, where the gate goes) and clears `zero`.
    fn swap(
        &mut self,
        env: &StepEnv<'_, B>,
        wait: Option<(u32, Input)>,
        gate: Option<(DevicePtr, DevicePtr, DevicePtr)>,
        zero: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        let rows = env.record.dims().n_rows;
        let (Some(to), Some(own)) = (self.peers.first().map(|p| p.ports), self.ports()) else {
            return Err(invalid("a worker without its mixer"));
        };
        // Into the worker's region of the mixer's exchange buffer.
        let depart = |x: Crossing| {
            let at = u64::from(x.regions) * self.f.x_region;
            Departure { data: to.partial.offset(at), flags: to.flags.offset(at), token: x.no }
        };
        let push = match self.pending.take() {
            Some(Pending::Core { exchange: Some(x), .. }) => {
                Some((Some(self.at(s.p)), None, None, depart(x)))
            }
            Some(Pending::Moe { exchange: Some(x), shared, .. }) => Some((
                Some(self.at(s.out)),
                shared.then(|| self.at(s.ysh)),
                shared.then(|| self.at(s.s)),
                depart(x),
            )),
            _ => None,
        };
        // A wide step's input arrives with a flag per row, not per block of the read.
        let wide = Self::is_wide(rows);
        let flags = if wide { rows } else { B::MixerKernels::read_flags(rows, self.n) };
        let input = wait.map(|(_, input)| input);
        let wait = wait.map(|(no, _)| (own.flags, flags, no));
        // SAFETY: scratch of this part; the peer's ports are memory of a
        // device this one has peer access to (`set_peers`), or its mailbox.
        unsafe {
            if let (Some(_), Some((_, _, no)), Some(input)) = (&self.mailbox, wait, input) {
                // The host route: what this part sends goes first, then the relay of what
                // it waits for, which comes only after the mixer has what was sent.
                if push.is_some() {
                    self.q4.exchange.swap(env.stream, push, None, None, None, rows, self.n)?;
                }
                let n = u64::from(self.n);
                if wide {
                    let (to, bytes) = (self.at(s.m_raw), u64::from(rows) * n * 4);
                    self.relay(env.stream, no, |p| (p.raw, p.flags), Some(to), flags, bytes)?;
                } else {
                    let bytes = act_bytes(n, u64::from(rows));
                    let at = |p: &Ports| match input {
                        Input::Core => (p.m, p.flags),
                        Input::Moe(i) => (p.acts.offset(i as u64 * p.act_stride), p.flags),
                    };
                    self.relay(env.stream, no, at, None, flags, bytes)?;
                }
                self.q4.exchange.swap(env.stream, None, wait, gate, zero, rows, self.n)?;
            } else if wide && push.is_some() && wait.is_some() {
                // A block of the kernel per row, and the blocks that wait must not keep
                // the ones that push from running: the mixer needs every row pushed before
                // it sends what the waits are for, and a wide step has more rows than
                // blocks that fit the device at once. So the push is a launch of its own.
                self.q4.exchange.swap(env.stream, push, None, None, None, rows, self.n)?;
                self.q4.exchange.swap(env.stream, None, wait, gate, zero, rows, self.n)?;
            } else {
                self.q4.exchange.swap(env.stream, push, wait, gate, zero, rows, self.n)?;
            }
        }
        self.mark(env.stream, Phase::Exchange)
    }

    /// Writes the pending output of the last half block to the residual, or
    /// on a worker sends it to the mixer: for a caller that needs the
    /// residual between layers, and at the end of a step.
    pub fn flush(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.role == Role::Worker {
            return if self.pending.is_some() { self.swap(env, None, None, None) } else { Ok(()) };
        }
        let (Some(write), relayed) = self.take_write() else { return Ok(()) };
        let s = self.f.s;
        let rows = env.record.dims().n_rows;
        if self.fixed {
            return self.fixed_step(env.stream, Some(write), &[], rows);
        }
        self.relay_partial(env.stream, Some(write), relayed, rows)?;
        let r = self.r();
        // SAFETY: scratch of this part; the write names the last half
        // block's results, a peer's share arrives in the exchange buffer.
        unsafe {
            if self.fused {
                self.q4.mixer.read_down(
                    env.stream,
                    r,
                    r,
                    Some(write),
                    None,
                    self.at(s.partials),
                    rows,
                    self.hc,
                    self.n,
                    self.rank,
                    self.eps,
                )?;
            } else {
                let out = write.own.ok_or_else(|| invalid("nothing of this part to write"))?;
                self.q4.mixer.stream_write(env.stream, r, out, write.inj, rows, self.hc, self.n)?;
            }
        }
        self.mark(env.stream, Phase::Mixers)
    }

    /// Enqueues layer `i` of the part for the rows of the step.
    pub fn enqueue_layer(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        self.layer(env, i, false).map(|_| ())
    }

    /// [`Part::enqueue_layer`] up to the launch of the routed experts of a decode layer: the
    /// router, the copies of its record and rows to the host and the shared expert are
    /// enqueued, the experts are held until [`Part::enqueue_held_experts`]. Returns whether
    /// they are held; a wide layer and a worker's are enqueued whole. A device whose kernels
    /// cannot wait for a missing expert inside a step (`ares_gpu::ExpertHandoff::Split`, #214)
    /// enqueues its layers so: the host sees to the record's misses in between
    /// (`Flow::enqueue_layer`).
    pub(super) fn enqueue_layer_held(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
    ) -> Result<bool, ModelError> {
        self.layer(env, i, true)
    }

    /// Whether the part holds back the experts of its decode layers until the host has seen to
    /// their misses ([`Part::enqueue_layer_held`]): on a device whose expert kernels cannot
    /// wait for a missing expert inside a step (`ares_gpu::Device::expert_handoff` other than
    /// `Device`, #214). A device whose handoff is `Gate` (unified memory) splits too until the
    /// gate is built.
    pub(super) fn splits_steps(&self) -> bool {
        self.device.expert_handoff() != ares_gpu::ExpertHandoff::Device
    }

    /// Whether the part's decode steps copy what the host reads behind their routers on their own
    /// stream (`ares_gpu::Device::splits_on_one_stream`).
    fn keeps_one_stream(&self) -> bool {
        self.device.splits_on_one_stream() && self.role != Role::Worker
    }

    /// Whether the running step is split at the experts of layer `i`: where the part splits its
    /// steps ([`Part::splits_steps`]) and the layer may need the host ([`Part::run_ahead`]).
    pub(super) fn splits_at_experts(&self, i: usize) -> bool {
        let Some(moe) = self.moe_of(i) else { return false };
        self.splits_steps() && !self.ahead.get(moe).copied().unwrap_or(false)
    }

    /// Whether the part's steps are split at the experts and each layer's are all its own: the
    /// steps that may run ahead ([`Part::run_ahead`]).
    pub(super) fn may_run_ahead(&self) -> bool {
        self.splits_steps() && self.role == Role::Whole && self.peers.is_empty()
    }

    /// The layers with experts of the step just begun that find every one without the host, a flag
    /// each: they are enqueued whole ([`Flow::look_ahead`](super::flow::Flow::look_ahead)). Empty:
    /// none.
    pub(super) fn run_ahead(&mut self, layers: Vec<bool>) {
        self.ahead = layers;
    }

    /// The routed experts [`Part::enqueue_layer_held`] held, now.
    pub(super) fn enqueue_held_experts(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let (i, w) = self.held.take().ok_or_else(|| invalid("no experts were held"))?;
        self.routed_experts(env, i, &w)
    }

    fn layer(&mut self, env: &StepEnv<'_, B>, i: usize, hold: bool) -> Result<bool, ModelError> {
        if self.held.is_some() {
            return Err(invalid("a layer enqueued while the experts of another are held"));
        }
        let layer: LayerW =
            *self.w.layers.get(i).ok_or_else(|| {
                invalid(format!("layer {i} of a part of {}", self.w.layers.len()))
            })?;
        if self.role == Role::Worker {
            return self.worker_layer(env, i, &layer).map(|_| false);
        }
        let stream = env.stream;
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        let (attn_mixer, ffn_mixer) =
            layer.mixers.ok_or_else(|| invalid("a layer without its mixers"))?;
        // How many workers compute a share of this layer's first half, and how many there
        // are.
        let (core_peers, n_peers) =
            (self.core_peers.get(i).copied().unwrap_or(0), self.peers.len() as u32);
        if let Some(g) = &layer.ngram {
            // The host enqueues this layer when the rows of the table have
            // arrived; the stream may have run empty before that.
            self.mark(stream, Phase::Rows)?;
            // The n-gram block changes the residual in front of the read.
            self.flush(env)?;
            self.ngram(env, g)?;
        }
        // The recurrent or attention half.
        let write = self.take_write();
        let push = (core_peers > 0).then(|| Push {
            list: LIST_CORE,
            layer: i,
            count: core_peers,
            token: self.exchange_no(env, i, X_CORE_INPUT),
        });
        // Router and experts that read the streams as they are here.
        let early = layer.ffn.moe().and_then(|moe| moe.early).zip(self.moe_of(i));
        // In a pass they may have, for every micro-batch, before this one's mixer.
        let early = early.filter(|_| !self.has_routed(i));
        let early = early.map(|(read, k)| (read, self.router_rows(k, rows, true)));
        let (inj, m) = (self.at(s.inj_a), self.at(s.m));
        self.read(stream, &attn_mixer, write, Some(inj), m, early, push, rows)?;
        // The residual streams before this layer are in place now.
        self.dflash_tap(env, layer.layer)?;
        let own = match self.core(i, &layer.core)? {
            Some(core) => {
                core::core(self, env, core)?;
                true
            }
            None => false,
        };
        self.pending = Some(Pending::Core {
            own,
            by: self.taken_by(&attn_mixer),
            exchange: push.map(|_| Crossing {
                no: self.exchange_no(env, i, X_CORE_PARTIAL),
                regions: core_peers,
                relayed: self.relayed(LIST_CORE, i),
            }),
        });
        let Some(ffn_mixer) = ffn_mixer else {
            // A layer that is its mixer alone. The next read could write its output with its own
            // launch, but where that output lies, the next micro-batch of a pass puts another, and
            // what weighs it in streams mixed by weights is what that read makes anew: it is
            // written now, unless constants weigh it and the next layer comes next.
            if !self.fixed || self.pass_record().is_some() {
                self.flush(env)?;
            }
            return Ok(false);
        };
        // The mixture of experts. Its input stays where the host can copy it
        // from until the next step: a miss is computed from it. A dense part's is read here only.
        let moe = self.moe_of(i);
        // Where router and experts have rows of their own already, it is the shared expert's.
        let m = match moe {
            Some(moe) if early.is_none() && !self.has_routed(i) => {
                self.router_rows(moe, rows, false)
            }
            _ => self.at(s.m),
        };
        let write = self.take_write();
        let push = (n_peers > 0).then(|| Push {
            list: LIST_MOE,
            layer: i,
            count: n_peers,
            token: self.exchange_no(env, i, X_MOE_INPUT),
        });
        self.read(stream, &ffn_mixer, write, Some(self.at(s.inj_f)), m, None, push, rows)?;
        let shared = match &layer.ffn {
            FfnW::Experts(moe) => {
                self.moe(env, i, moe, hold)?;
                moe.shared.is_some()
            }
            FfnW::Dense(w) => {
                // SAFETY: the read before wrote the rows at `m`; the output is this part's
                // scratch.
                unsafe {
                    self.prepare_mixed(stream, rows)?;
                    self.shared(stream, w, m, self.at(s.out), rows)?;
                }
                self.mark(stream, Phase::Dense)?;
                false
            }
            FfnW::None => return Err(invalid("a read in front of no feed-forward part")),
        };
        self.pending = Some(Pending::Moe {
            by: self.taken_by(&ffn_mixer),
            exchange: push.map(|_| Crossing {
                no: self.exchange_no(env, i, X_MOE_PARTIAL),
                regions: n_peers,
                relayed: self.relayed(LIST_MOE, i),
            }),
            shared,
        });
        Ok(self.held.is_some())
    }

    /// The constants the streams take the output of the half behind `mixer` with, where they are
    /// constants ([`Pending`]).
    fn taken_by(&self, mixer: &StreamsW) -> Option<DevicePtr> {
        match mixer {
            StreamsW::LowRank(_) => None,
            StreamsW::Fixed(_, by) => by.map(|by| self.w.at(by)),
        }
    }

    /// Where the rows lie that the router and the routed experts of the part's `k`-th layer with
    /// experts read in a step of `rows` rows, as activations. In a decode step the host copies them
    /// until the next one: a buffer of each layer's own. In a wide step it is the mixed input of
    /// the half, or with `early` rows that were read in front of the layer's mixer.
    fn router_rows(&self, k: usize, rows: u32, early: bool) -> DevicePtr {
        match (Self::is_wide(rows), early) {
            (false, _) => self.acts.ptr().offset(k as u64 * self.f.act_stride),
            (true, false) => self.at(self.f.s.m),
            (true, true) => self.at(self.f.s.early),
        }
    }

    /// The recurrent or attention half of layer `i` with where its state lies, for the Qwen4
    /// halves (`part/core.rs`); `None` where the part holds no head of the layer.
    fn core<'w>(&self, i: usize, w: &'w MixerW) -> Result<Option<Core<'w, Part<B>>>, ModelError> {
        Ok(match w {
            MixerW::Recurrent(r) => {
                let at = self.f.recurrent[i].ok_or_else(|| invalid("not a recurrent layer"))?;
                Some(Core::Recurrent(r, at))
            }
            MixerW::Attention(a) => {
                let at = self.f.attention[i].ok_or_else(|| invalid("not an attention layer"))?;
                Some(Core::Attention(a, (i, at)))
            }
            MixerW::Empty => None,
        })
    }

    /// For a test ([`WorkerLag::Input`](super::WorkerLag::Input)): the thread of this worker stands
    /// still for `late` in the next layer it enqueues, before it reads the experts' input.
    pub(super) fn read_input_late(&mut self, late: std::time::Duration) {
        self.input_late = Some(late);
    }

    /// A layer on a worker: its share of the two halves, each between two
    /// exchanges with the mixer.
    fn worker_layer(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        layer: &LayerW,
    ) -> Result<(), ModelError> {
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        match &layer.core {
            MixerW::Recurrent(r) => {
                let wait = (self.exchange_no(env, i, X_CORE_INPUT), Input::Core);
                self.swap(env, Some(wait), None, None)?;
                self.prepare_arrival(env.stream, rows)?;
                let at = self.f.recurrent[i].ok_or_else(|| invalid("not a recurrent layer"))?;
                core::core(self, env, Core::Recurrent(r, at))?;
                let regions = self.regions.as_ref().map_or(0, |r| r.0[i]);
                self.pending = Some(Pending::Core {
                    by: None,
                    own: true,
                    exchange: Some(Crossing {
                        no: self.exchange_no(env, i, X_CORE_PARTIAL),
                        regions,
                        relayed: 0,
                    }),
                });
            }
            MixerW::Attention(_) => return Err(invalid("an attention layer on a worker")),
            MixerW::Empty => {}
        }
        // Devices share only layers with experts (`Placement::tensor`).
        let FfnW::Experts(moe) = &layer.ffn else {
            return Err(invalid("a layer without experts on a worker"));
        };
        // The mixer writes the input of the mixture of experts straight into
        // this layer's buffer. The shared expert's scalar gate is computed
        // from it while the kernel that waited is still there, and the
        // experts' output starts from zero.
        let m_values = if Self::is_wide(rows) {
            self.at(s.m_raw)
        } else {
            let m = self.acts.ptr().offset(i as u64 * self.f.act_stride);
            m.offset(act::Layout::of(u64::from(rows) * u64::from(self.n)).values_at)
        };
        let scale = moe.shared.and_then(|sh| sh.inp);
        let gate = scale.map(|inp| (self.w.mat(&inp).at, m_values, self.at(s.s)));
        let wait = (self.exchange_no(env, i, X_MOE_INPUT), Input::Moe(i));
        self.swap(env, Some(wait), gate, Some(self.at(s.out)))?;
        if moe.shared.is_some() && scale.is_none() {
            // What scales the shared expert's output reads a value a row through a sigmoid: one of
            // 3.4e38 (every byte 0x7f) is exactly 1 behind it, and the output goes as it is.
            // SAFETY: scratch of this part, a value a row.
            unsafe { env.stream.fill(self.at(s.s), 0x7f, rows as usize * 4)? };
        }
        if let Some(late) = self.input_late.take() {
            std::thread::sleep(late);
        }
        self.prepare_arrival(env.stream, rows)?;
        self.moe(env, i, moe, false)?;
        // In a pass the shared expert's gated output is in the experts' output already.
        let in_pass = self.pass_record().is_some();
        self.pending = Some(Pending::Moe {
            by: None,
            exchange: Some(Crossing {
                no: self.exchange_no(env, i, X_MOE_PARTIAL),
                regions: self.regions.as_ref().map_or(0, |r| r.1),
                relayed: 0,
            }),
            shared: moe.shared.is_some() && !in_pass,
        });
        Ok(())
    }

    fn ngram(&mut self, env: &StepEnv<'_, B>, g: &NgramW) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.record.dims());
        let rows = dims.n_rows;
        let s = self.f.s;
        let ib = self.f.inbox;
        let shape = self.f.ng.ok_or_else(|| invalid("the model has no n-gram block"))?;
        let history =
            self.f.ngram_history.ok_or_else(|| invalid("the part has no n-gram history"))?;
        let fetched = env.ngram.ok_or_else(|| invalid("no n-gram table rows for the step"))?;
        let bytes = (u64::from(rows) * shape.fetched_row_bytes()) as usize;
        if fetched.len() != bytes {
            return Err(invalid(format!(
                "{} bytes of n-gram table rows, {bytes} are needed",
                fetched.len()
            )));
        }
        let emb = self.act_values(s.emb, self.n, rows);
        let step = self.inbox_at(ib.record);
        // The page-locked buffer the step's inbox is sent from: the part's own, or the one
        // of a pass's ring its micro-batch is sent from.
        let host = self.staging_host();
        // SAFETY: the inbox section holds the rows of the most rows; the
        // scratch and the state arena are this part's. A pass's buffer is mapped for the
        // device, whose cores read it, as the inbox of the micro-batch (`pass_enter`).
        unsafe {
            std::ptr::copy_nonoverlapping(fetched.as_ptr(), host.add(ib.ngram as usize), bytes);
            match self.staging_mapped() {
                Some(mapped) => self.kernels.copy_bytes(
                    stream,
                    self.inbox_at(ib.ngram),
                    mapped.offset(ib.ngram),
                    bytes,
                )?,
                None => stream.copy_from_host(
                    self.inbox_at(ib.ngram),
                    host.add(ib.ngram as usize).cast_const(),
                    bytes,
                )?,
            }
            self.mark(stream, Phase::Exchange)?;
            self.q4.ngram.ngram_decode(stream, shape, self.inbox_at(ib.ngram), emb, rows)?;
            self.mark(stream, Phase::Other)?;
            self.exact_product(stream, &g.key, self.at(s.emb), emb, self.at(s.key), rows)?;
            self.exact_product(stream, &g.value, self.at(s.emb), emb, self.at(s.value), rows)?;
            self.mark(stream, Phase::Dense)?;
            self.q4.ngram.ngram_gate(
                stream,
                shape,
                self.eps,
                self.at(s.key),
                self.at(s.value),
                self.r(),
                self.w.at(g.norm_key),
                self.w.at(g.norm_query),
                self.w.at(g.norm_conv),
                self.at(s.gated),
                self.at(s.nrm),
                None,
                rows,
            )?;
            let history = self.state.ptr().offset(history);
            let stride = self.f.slot_bytes / 4;
            self.q4.ngram.ngram_window(
                stream,
                step,
                dims,
                shape,
                self.r(),
                self.at(s.gated),
                self.at(s.nrm),
                self.w.at(g.taps),
                GgmlType::F32,
                history,
                stride,
            )?;
            self.q4.ngram.ngram_commit(
                stream,
                step,
                dims,
                shape,
                CommitSet::Direct,
                self.at(s.nrm),
                history,
                stride,
            )?;
        }
        // The `nrm` of a draft window stays in its own buffer, which no other
        // layer writes, until the commit.
        self.mark(stream, Phase::Other)
    }

    fn moe(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        w: &MoeW,
        hold: bool,
    ) -> Result<(), ModelError> {
        let stream = env.stream;
        let rows = env.record.dims().n_rows;
        // The layer's number among those with experts, by which everything behind the router goes.
        let k = self.moe_of(i).ok_or_else(|| invalid("a router in a layer without experts"))?;
        if Self::is_wide(rows) {
            if !self.has_routed(i) {
                self.route_wide(env, k, w)?;
            }
            return self.shared_wide(env, k, w);
        }
        let s = self.f.s;
        let at = self.expert_at[k];
        let m = self.router_rows(k, rows, w.early.is_some());
        // The shared expert's, which are the router's but where that read in front of the mixer.
        let half = if w.early.is_some() { self.at(s.m) } else { m };
        let record = self.records.ptr().offset(k as u64 * self.f.record_stride);
        let cap = w.shape.top_k * rows;
        let n_peers = self.peers.len() as u32;
        // SAFETY: scratch and weights as in `recurrent`; the slot table and
        // the pool are the expert store's, which keeps the rules of the
        // table (`kernels/expert_layout.cuh`); the record of this layer is
        // not written again before the next step; a peer's ports are memory
        // of a device this one has peer access to.
        unsafe {
            if self.role == Role::Worker {
                // The shared expert while the mixer routes: its output is
                // scaled by the scalar gate when it is sent.
                if let Some(shared) = &w.shared {
                    self.shared(stream, shared, m, self.at(s.ysh), rows)?;
                    self.mark(stream, Phase::Dense)?;
                }
                let flag = self.ports().ok_or_else(|| invalid("a worker without ports"))?;
                let token = self.exchange_no(env, i, X_RECORD);
                let arrival = Arrival { data: record, flags: flag.record_flag, token };
                let place =
                    |p: &Ports| (p.records.offset(i as u64 * p.record_stride), p.record_flag);
                self.relay(stream, token, place, None, 1, self.f.record_stride)?;
                self.q4.exchange.route_recv(stream, arrival, at.table, cap)?;
            } else {
                // The router first: the host learns of a missing expert
                // while the shared expert is computed.
                let router = w.router.ok_or_else(|| invalid("a layer without its router"))?;
                let full = if n_peers > 0 { self.at(s.rec_full) } else { record };
                let (router, logits) = (self.w.at(router), self.at(s.logits));
                let bias = w.router_bias.map(|bias| self.w.at(bias));
                match &self.prune {
                    Some(prune) => self.experts.route_pruned(
                        stream,
                        &w.shape,
                        router,
                        bias,
                        m,
                        logits,
                        at.table,
                        full,
                        rows,
                        env.token,
                        prune.prune(),
                        &prune.layer(k),
                    )?,
                    None => self.experts.route(
                        stream, &w.shape, router, bias, m, logits, at.table, full, rows, env.token,
                    )?,
                }
                if let (true, Some(owner)) = (n_peers > 0, &self.owner) {
                    // Each device gets the record of the experts it owns.
                    // Without the shared expert this part's experts add to
                    // zero.
                    let to = self.departures(Push {
                        list: LIST_RECORD,
                        layer: i,
                        count: n_peers,
                        token: self.exchange_no(env, i, X_RECORD),
                    })?;
                    let zero = w.shared.is_none().then(|| (self.at(s.out), rows * self.n));
                    let owner = owner.ptr().offset(i as u64 * u64::from(w.shape.n_experts));
                    self.q4.exchange.route_split(stream, full, owner, record, to, zero, cap)?;
                }
            }
            if let Some(block) = &self.mtp {
                // The store learns a drafter's picks from these, after the step.
                self.experts.count_picks(stream, &w.shape, record, block.counts(), rows)?;
            }
            let input = self.expert_rows(k);
            if let Some(latent) = &w.latent {
                self.enter_experts(stream, latent, m, input, rows)?;
            }
            if self.recording {
                self.routed[k].record_in_graph(stream)?;
            } else if !self.keeps_one_stream() {
                self.routed[k].record(stream)?;
            }
            let behind = graphs::Behind {
                moe: k,
                record,
                record_bytes: w.shape.record_bytes(rows) as usize,
                rows_at: m,
                input,
                rows,
                token: env.token,
            };
            if self.recording {
                // It waits for the launch of the piece ([`Part::enqueue_piece`]).
                self.behind.push(behind);
            } else {
                self.after_router(behind, self.keeps_one_stream().then_some(stream))?;
            }
            self.mark(stream, Phase::Experts)?;
            if self.role != Role::Worker
                && let Some(shared) = &w.shared
            {
                // The shared expert, scaled by its scalar gate: what the
                // routed experts add their weighted outputs to.
                self.shared_gated(stream, shared, half, rows)?;
                self.mark(stream, Phase::Dense)?;
            }
        }
        if hold && self.role != Role::Worker {
            self.held = Some((k, *w));
            return Ok(());
        }
        self.routed_experts(env, k, w)
    }

    /// The rows the routed experts of the part's `i`-th layer with experts read in a decode step,
    /// as activations: the input of the layer's mixture of experts, or what [`Part::enter_experts`]
    /// made of it.
    fn expert_rows(&self, i: usize) -> DevicePtr {
        match &self.latents {
            Some(latents) => latents.ptr().offset(i as u64 * self.f.latent_stride),
            None => self.acts.ptr().offset(i as u64 * self.f.act_stride),
        }
    }

    /// The routed experts of the part's `i`-th layer with experts through the slot table, behind
    /// its router, in a decode step.
    fn routed_experts(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        w: &MoeW,
    ) -> Result<(), ModelError> {
        let (stream, rows, s) = (env.stream, env.record.dims().n_rows, self.f.s);
        let at = self.expert_at[i];
        let record = self.records.ptr().offset(i as u64 * self.f.record_stride);
        let out = self.at(s.out);
        // The experts add to the layer's output, or to a sum of their own that a norm waits for.
        let sum = if w.latent.is_some() { self.at(s.z) } else { out };
        // SAFETY: as in `moe`: scratch of this part, the store's slot table and pool, the
        // record and the rows of this layer, written by its router.
        unsafe {
            if w.latent.is_some() {
                stream.fill(sum, 0, rows as usize * self.width as usize * 4)?;
            }
            self.experts.experts(
                stream,
                &w.shape,
                at.pool,
                self.w.experts(w, at.table),
                at.far,
                record,
                self.expert_rows(i),
                self.at(s.hidden),
                sum,
                at.host,
                rows,
                None,
            )?;
            if let Some(latent) = &w.latent {
                self.leave_experts(stream, latent, sum, out, rows)?;
            }
        }
        self.mark(stream, Phase::Experts)
    }

    /// The shared expert of a layer for the rows at `m`, without its scalar
    /// gate, into `out`.
    ///
    /// # Safety
    ///
    /// `m` must hold the activations of `rows` rows, and `out` their outputs.
    unsafe fn shared(
        &self,
        stream: &B::Stream,
        shared: &SharedW,
        m: DevicePtr,
        out: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let s = self.f.s;
        // SAFETY: scratch and weights of this part; `m` and `out` are the caller's.
        unsafe {
            self.shared_up(stream, shared, m, rows, None)?;
            let down_lora = shared.down.lora != crate::pipeline::weights::NO_LORA
                && self.lora_group_active(shared.down.lora);
            let down_act = if down_lora {
                self.kernels.hidden_f32(
                    stream,
                    shared.activation,
                    shared.gate.map(|_| self.at(s.sg)),
                    self.at(s.su),
                    self.at(s.su),
                    rows * shared.up.n_out,
                )?;
                self.at(s.su)
            } else {
                self.act_f32(self.at(s.act), shared.down.n_in, rows)
            };
            self.product(stream, &shared.down, self.at(s.act), down_act, out, rows)?;
        }
        Ok(())
    }

    /// Ends the part's share of a step. A part without the output head
    /// writes the last layer's output to the residual, which the caller
    /// hands to the next device ([`Part::residual`]). The part with the head
    /// computes the logits of the wanted rows and copies them to the host
    /// ([`Part::logits`]); it returns how many rows that is.
    pub fn end(&mut self, env: &StepEnv<'_, B>) -> Result<u32, ModelError> {
        let stream = env.stream;
        let dims = env.record.dims();
        let s = self.f.s;
        if self.attention.is_some() {
            // SAFETY: the status word of the scratch and its pinned copy.
            unsafe {
                stream.copy_to_host(self.status_host.as_mut_ptr(), self.at(s.status), 4)?;
            }
            self.status_copied.record(stream)?;
            self.status_pending = true;
        }
        if env.segments.iter().any(|s| !s.direct) {
            let segments = env.segments.iter().map(|s| (s.slot, s.direct)).collect();
            self.deferred = Some((env.record.clone(), segments));
        }
        let Some(head) = self.w.head.filter(|_| self.role != Role::Worker) else {
            self.flush(env)?;
            return Ok(0);
        };
        if dims.n_out == 0 && !self.leaves_states {
            self.flush(env)?;
            return Ok(0);
        }
        let rows = dims.n_rows;
        let write = self.take_write();
        self.read(stream, &head.mixer, write, None, self.at(s.m), None, None, rows)?;
        if self.leaves_states {
            let (states, bytes) = (self.act_values(s.m, self.n, rows), rows * self.n * 4);
            // SAFETY: the read wrote the rows' values; a row of the residual is at least one
            // stream.
            unsafe { stream.copy(self.r(), states, bytes as usize)? };
            if dims.n_out == 0 {
                return self.mark(stream, Phase::Mixers).map(|()| 0);
            }
        }
        let bytes = dims.n_out as usize * self.n_vocab as usize * 4;
        // SAFETY: `picked`, `act_p` and `head` hold `logit_rows` rows
        // (`check` bounds `n_out`), the pinned buffer the same.
        unsafe {
            self.layers.gather_rows(
                stream,
                self.inbox_at(self.f.inbox.record),
                dims,
                self.act_values(s.m, self.n, rows),
                None,
                self.at(s.picked),
                self.n,
                self.eps,
            )?;
            self.kernels.quantize_activations(
                stream,
                self.at(s.picked),
                self.at(s.act_p),
                self.n,
                dims.n_out,
            )?;
            self.mark(stream, Phase::Other)?;
            self.product_picked(
                stream,
                &head.output,
                self.at(s.act_p),
                self.at(s.picked),
                self.at(s.head),
                dims.n_out,
                self.inbox_at(self.f.inbox.record),
            )?;
            self.mark(stream, Phase::Dense)?;
            if self.opts.host_logits {
                stream.copy_to_host(self.logits_host.as_mut_ptr(), self.at(s.head), bytes)?;
            }
        }
        self.mark(stream, Phase::Exchange)?;
        Ok(dims.n_out)
    }

    /// Enqueues the whole share of the part in a step: [`Part::begin`],
    /// every layer, [`Part::end`]. The n-gram rows must be in `env` when the
    /// part holds that layer.
    pub fn enqueue(&mut self, env: &StepEnv<'_, B>) -> Result<u32, ModelError> {
        self.begin(env)?;
        for i in 0..self.w.layers.len() {
            self.enqueue_layer(env, i)?;
        }
        self.end(env)
    }

    /// The K/V group of the part's attention layers.
    fn group(&self) -> Result<&kv::Group<B>, ModelError> {
        self.kv.as_ref().ok_or_else(|| invalid("no K/V group"))
    }

    /// What the copies in VRAM of the far blocks the steps read did since the part opened
    /// (`blocks/far/copies.rs`), over its attention layers; `None` where it keeps none. Reads
    /// the device: between steps.
    pub fn far_counters(&self) -> Result<Option<ares_gpu::FarCounters>, ModelError> {
        self.kv.as_ref().and_then(|group| group.copies()).map(|c| c.counters()).transpose()
    }

    /// The handle of those counters in host memory, which reads them while steps run.
    pub(crate) fn far_totals(&self) -> Option<crate::blocks::far::FarTotals<B>> {
        self.kv.as_ref().and_then(|group| group.copies()).and_then(|c| c.totals())
    }

    /// The far pool of the part's attention layers, when its options keep the
    /// K and V of some pages in host memory ([`Options::near_pages`]): booked
    /// and locked in `ram` as it comes into use. The part's K/V group reads
    /// and writes it from now on; whoever drives the part locks its pieces
    /// before a step names a far page (`FarPool::ensure`). `None` when every
    /// page is in VRAM or the part has no attention layer.
    pub fn open_far(&mut self, ram: &PinnedRam) -> Result<Option<FarPool>, ModelError> {
        let (near, pages) = (self.opts.near_pages(), self.opts.pages());
        let Some(kv) = self.kv.as_mut().filter(|_| near < pages) else { return Ok(None) };
        let layers = self.f.attention.iter().flatten().count();
        let entries = vec![self.f.geo.converted_entry_bytes(); layers];
        let pool = FarPool::new(ram, self.device.host(), near, pages, &entries)?;
        kv.set_far(pool.layers())?;
        // The tables name page 0 everywhere until a driver writes them: page 0
        // is in VRAM whatever the split.
        Ok(Some(pool))
    }

    /// Tells the part that the pool freed these pages, so that the K/V group
    /// gives back what it kept for them.
    pub fn release_pages(&mut self, pages: impl IntoIterator<Item = u32>) {
        if let Some(kv) = &mut self.kv {
            kv.release(pages);
        }
    }

    /// The exact slots of the K/V group: how many there are and how many hold
    /// a page now.
    pub fn exact_slots(&self) -> (u32, u32) {
        self.kv.as_ref().map_or((0, 0), kv::Group::slots)
    }

    /// Whether the part keeps what draft windows need for their commit.
    fn keeps_windows(&self) -> bool {
        self.rec.kept_bytes() > 0 || self.kept_raw.is_some()
    }

    /// Whether a step changes state of the part that a draft window's commit
    /// settles: recurrent heads, attention layers, the n-gram history. A worker
    /// that holds experts only has none; its windows need nothing kept, and their
    /// commit nothing done.
    fn holds_state(&self) -> bool {
        self.w.layers.iter().any(|l| l.ngram.is_some() || !matches!(l.core, MixerW::Empty))
    }

    /// Whether the last step left draft windows that wait for their commit.
    pub fn has_deferred(&self) -> bool {
        self.deferred.is_some()
    }

    /// Commits the draft windows of the step enqueued last: `accepted[j]`
    /// rows of its `j`-th segment that was not direct count. The recurrent
    /// state, the n-gram history and the carried indexer state advance over
    /// the accepted rows; K and V of rejected rows are overwritten by the
    /// rows that take their cells. Enqueue it before the next step.
    pub fn enqueue_commit(
        &mut self,
        stream: &B::Stream,
        accepted: &[u32],
        outcomes: &[step::WindowOutcome],
        pages: DevicePtr,
    ) -> Result<(), ModelError> {
        let Some((mut record, segments)) = self.deferred.take() else {
            return Err(invalid("no draft windows wait for a commit"));
        };
        let dims = record.dims();
        for j in 0..segments.len() {
            record.mark_commit(j)?;
        }
        let mut given = accepted.iter();
        let mut given_outcomes = outcomes.iter();
        let mut windows = Vec::new();
        let mut tree_windows = Vec::new();
        let mut has_tree = false;
        for (j, (slot, direct)) in segments.iter().enumerate() {
            if !direct {
                let count =
                    given.next().ok_or_else(|| invalid("an outcome per draft window is needed"))?;
                let outcome = given_outcomes.next();
                record.set_accepted(j, *count)?;
                if record.tree(j) {
                    has_tree = true;
                    if let Some(o) = outcome {
                        record.set_position(j, o.position as i32)?;
                        let want = *count as usize;
                        if o.path.len() != want && !(o.path.is_empty() && *count <= 1) {
                            return Err(invalid(format!(
                                "a tree commit of {count} accepted rows has {} path rows",
                                o.path.len()
                            )));
                        }
                        if *count > 0 && !o.path.is_empty() {
                            record.set_commit_path(j, &o.path)?;
                            tree_windows.push(crate::blocks::kv::TreeCommit {
                                slot: *slot,
                                position: o.position,
                                rows: o.path.clone(),
                            });
                        }
                    } else if *count > 1 {
                        return Err(invalid(format!(
                            "a tree commit of {count} accepted rows has no path"
                        )));
                    } else {
                        let pos = record.segment(j)?.pos0;
                        record.set_position(j, pos)?;
                    }
                } else if let Some(o) = outcome {
                    record.set_position(j, o.position as i32)?;
                }
                if *count > 0 {
                    windows.push((*slot, *count));
                }
            }
        }
        if given.next().is_some() || given_outcomes.next().is_some() {
            return Err(invalid("more outcomes than draft windows"));
        }
        // The cells the windows accepted are settled in the K/V group, and the
        // accepted paths of trees write their K and V at their canonical cells.
        let status = self.at(self.f.s.status);
        if let Some(kv) = &mut self.kv {
            kv.commit_windows(&windows, &self.entries);
            if !tree_windows.is_empty()
                && let Some(kernels) = self.attention.as_ref()
            {
                // SAFETY: the kept tree rows are the step before's, the tables
                // and pools hold its entries and pages until the next step.
                unsafe {
                    kv.commit_tree_kv(
                        kernels,
                        stream,
                        &tree_windows,
                        self.tables.ptr(),
                        pages,
                        status,
                    )?;
                }
            }
        }
        let ib = self.f.inbox;
        let bytes = record.as_bytes();
        if bytes.len() as u64 > ib.record_cap {
            return Err(invalid(format!(
                "a commit record of {} bytes; the inbox holds {}",
                bytes.len(),
                ib.record_cap
            )));
        }
        if !self.holds_state() {
            return Ok(());
        }
        if !self.keeps_windows() {
            return Err(invalid("no draft windows were reserved"));
        }
        let step = self.inbox_at(ib.commit);
        let s = self.f.s;
        // SAFETY: the commit section of the inbox holds a record; the kept
        // buffers, the plan rows and the rotary table still hold what the
        // window of the step left (nothing was enqueued since).
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.inbox_host.as_mut_ptr().add(ib.commit as usize),
                bytes.len(),
            );
            stream.copy_from_host(
                step,
                self.inbox_host.as_ptr().add(ib.commit as usize),
                bytes.len(),
            )?;
            for (i, layer) in self.w.layers.iter().enumerate() {
                if let (Some(_), Some(shape), Some(history)) =
                    (&layer.ngram, self.f.ng, self.f.ngram_history)
                {
                    self.q4.ngram.ngram_commit(
                        stream,
                        step,
                        dims,
                        shape,
                        CommitSet::Deferred,
                        self.at(s.nrm),
                        self.state.ptr().offset(history),
                        self.f.slot_bytes / 4,
                    )?;
                }
                match (&layer.core, self.f.recurrent[i], self.f.attention[i]) {
                    (MixerW::Recurrent(r), Some(at), _) => {
                        self.rec.commit(
                            &self.layers,
                            stream,
                            step,
                            dims,
                            &at,
                            r.qkv.is_apart(),
                            self.w.at(r.dt_bias),
                            self.w.at(r.ssm_a),
                            self.state.ptr(),
                            self.f.slot_bytes,
                        )?;
                    }
                    (MixerW::Attention(_), _, Some(at)) => {
                        let plan =
                            self.plan.as_ref().ok_or_else(|| invalid("the step had no plan"))?;
                        let kept = self
                            .kept_raw
                            .as_ref()
                            .ok_or_else(|| invalid("no draft windows were reserved"))?;
                        let plan_rows = plan.plan.on_device(self.inbox_at(ib.plan)).rows();
                        let carry = Carry {
                            at: self.state.ptr().offset(at.carry),
                            stride: self.f.slot_bytes / 4,
                        };
                        if has_tree
                            && let Some(ixw) = match &layer.core {
                                MixerW::Attention(a) => a.indexer.as_ref(),
                                _ => None,
                            }
                        {
                            let launch = StepDims {
                                n_rows: 1,
                                n_segs: dims.n_segs,
                                max_seg_rows: dims.max_seg_rows.max(1),
                                n_out: 0,
                            };
                            let keys = Keys {
                                table: self
                                    .tables
                                    .ptr()
                                    .offset(4 * u64::from(self.opts.table_entries())),
                                pool: pages.offset(at.key_pool),
                            };
                            let scratch = self.at(s.raw);
                            self.f.indexer.window::<B>(
                                &self.q4.indexer,
                                stream,
                                step,
                                launch,
                                plan_rows,
                                None,
                                kept.ptr().offset(at.kept_raw),
                                (self.w.at(ixw.q_norm), self.w.at(ixw.k_norm)),
                                self.at(s.rope),
                                scratch,
                                carry,
                                Keys { table: keys.table, pool: keys.pool },
                            )?;
                        }
                        self.f.indexer.commit::<B>(
                            &self.q4.indexer,
                            stream,
                            step,
                            dims,
                            CommitSet::Deferred,
                            plan_rows,
                            kept.ptr().offset(at.kept_raw),
                            self.at(s.rope),
                            carry,
                        )?;
                    }
                    (MixerW::Empty, _, _) => {}
                    _ => return Err(invalid("a layer without its state")),
                }
            }
        }
        Ok(())
    }
}
