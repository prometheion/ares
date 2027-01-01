//! One device's part of the model: its weights, its recurrent state, its
//! scratch, and the kernels of a step.
//!
//! A step is enqueued whole on the device's stream and nothing here waits for
//! the device or allocates: the attention plans of a step go into room the
//! part keeps for the largest plans its steps can make ([`stage_plan`]).
//!
//! Under a tensor split a part is a narrower model (fewer heads, fewer inner
//! rows) whose two outputs per block are partial sums; under a layer split it
//! is a range of whole blocks.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use ares_core::Ledger;
use ares_cuda::{PUSH_MAX_ROWS, PUSH_MAX_VALUES, Segment};
use ares_gpu::{
    AttentionKernels as _, Device as _, DeviceBuffer as _, LayerKernels as _, PinnedBuffer as _,
    Plan as _, PlanBuffers as _, PlanConfig as _, Planner as _, Stream as _,
};
use ares_gpu::{
    CacheFormat, CacheGeometry, Cuda, DevicePtr, ENTRY_CELLS, EmbedRows, GANG_MIN_ROWS,
    GANG_STATUS_STUCK, Gangs, GatedNorm, Gpu, KeyFormat, ListHandOver, Precision, PushSlot,
    RopeParams, SelectionRule, StateFormat, StepDims, Wire,
};
use ares_runtime::{GraphCounts, Links, Logits, ModelError, PinnedRam, Split};

use super::choose::{Balance, LayoutReport, Layouts};
use super::load::{DeviceWeights, LoadOptions, Mat, MixerW, read_matrix};
use super::placement::Placement;
use super::steps::{group_rows, most_groups};
use crate::blocks::rows::{self, EmbeddingReport, HostTable, Stage};
use crate::pipeline::Shape;
use crate::pipeline::weights::layer_forms;
use crate::pipeline::{DraftBlock, Tensors};

mod block;
mod dflash;
mod graph;
mod handover;
mod index;
#[path = "mtp.rs"]
mod mtp;
mod ops;
mod products;
mod profile;
mod progress;
mod resume;
mod scratch;
mod streams;
mod tensor;

use products::{Normed, Prepared};
use profile::{BETWEEN, Marks};
pub use profile::{PHASES, Phase, Profile};
use scratch::{Planned, Scratch, Survey, group_bytes, plan_bytes, stage_plan};

use crate::blocks::far::FarPool;
use crate::blocks::forms::Reach;
use crate::blocks::graphs::{self, StepGraphs};
use crate::blocks::indexer::{self, Indexer};
use crate::blocks::invalid;
use crate::blocks::kv;
use crate::blocks::recurrent::{self, Recurrent};
use crate::blocks::rings::RingShape;
use crate::blocks::slots::{Arena, Checkpoint, Extent, Places};
use crate::blocks::step;

pub use crate::blocks::slots::CopyTimes;
pub use block::{block_input_bytes, block_rows};
pub(crate) use handover::{parcel_rows, taps_bytes, taps_crossing};
pub use mtp::{MtpBytes, MtpChain, MtpStep, MtpTimes};
pub use resume::{checkpoint_bytes, state_slot_bytes};
pub(crate) use resume::{declared, rings_alone};

pub use crate::blocks::PAGE_ENTRY;

pub use crate::blocks::mtp::MTP_KV;

/// The partly used pages (tails) per sequence slot that the prefix cache may
/// hold. A tail keeps an exact entry for as long as it exists, so the exact
/// pool is sized for them: one per slot serves a conversation that goes on from
/// its last answer (`blocks/slots.rs`, the same for every model).
pub const TAILS_PER_SLOT: u32 = crate::blocks::slots::TAILS_PER_SLOT;

/// The most rows of a step whose blocks run as CUDA graphs: the steps of a generating
/// sequence and its draft windows. A wider step reads a prompt, whose row counts differ from
/// step to step, and whose kernels are long enough that the time between them does not
/// count.
pub const GRAPH_ROWS: u32 = 16;

/// The choices of a device implementation.
#[derive(Clone, Debug)]
pub struct Options {
    /// How the matrix products round. A matrix in its device layout is
    /// multiplied with f16 operands at any number of rows, and the two
    /// differ only in how the tensor cores add up: [`Precision::Exact`]
    /// always in f32. For a matrix in the file's layout
    /// [`Precision::Fast`] takes the decode kernels (8-bit activations) for
    /// steps of up to eight rows and each type's fastest tensor-core path
    /// above; [`Precision::Exact`] takes the f16 tensor-core path for every
    /// product. The server always runs [`Precision::Fast`]; the exact products
    /// are a tool of the tests, which hold the device to the CPU reference.
    pub precision: Precision,
    /// How the partial results of a tensor split cross between the devices
    /// ([`Options::wire`]): f16 by default, f32 in the exact mode whatever
    /// this says. The server always runs the default; f32 with the fast
    /// products is a tool of the tests and the reference of the measurement
    /// of fewer bits on the link (`docs/dev/experiments/merge-bits.md`).
    pub wire: Wire,
    /// How each matrix gets its layout on the device: by default measured
    /// per matrix when the model is loaded, decode steps first.
    pub layouts: Layouts,
    /// How the delta-rule matrices are stored.
    pub state: StateFormat,
    /// The formats of K and of V of the model's attention blocks. With a tile
    /// mean (`q7` to `q4`) the device keeps a second, small pool of exact
    /// entries and converts tiles as they leave the newest cells
    /// ([`PAGE_ENTRY`] names the converted entry of a page).
    pub kv: (CacheFormat, CacheFormat),
    /// The most rows of a step: decides the scratch. Every weight type has
    /// a tile kernel, so a wide step pays for every file. The default is
    /// where the rate of reading a prompt stopped growing on Qwen3.8-27B
    /// (2026-11-12, an RTX 4070 and an RTX 3060, prompts of 2048 tokens): the
    /// `Q4_K_S` file on a tensor split of 0.625 / 0.375 read 870, 952, 1238,
    /// 1358, 1363 and 1370 tokens per second in steps of 128, 256, 384, 512,
    /// 768 and 1024 rows (a scratch of 59, 90, 122, 153, 216 and 279 MiB on
    /// the RTX 4070), the `IQ2_XXS` file on one RTX 4070 1008, 1131, 1172 and
    /// 1213 in steps of 128, 256, 512 and 1024 rows (76, 119, 205 and 377
    /// MiB). Files in `f32`, `f16` or `bf16` have not been measured.
    pub max_rows: u32,
    /// The most rows of a step whose logits are wanted.
    pub logit_rows: u32,
    /// The most rows of a step that verifies drafts (a window whose rows may
    /// be rejected keeps its inputs per recurrent block); 0 for none.
    pub window_rows: u32,
    /// The tokens the model's MTP block may propose (a model with a
    /// next-token-prediction block drafts with it whenever `window_rows`
    /// allows drafts): the rows of these tokens come first in the output
    /// head, and the draft head reads only them. `None`: the tokens whose
    /// rows are on the block's device, which are all of them unless a tensor
    /// split cuts the head.
    pub draft_vocabulary: Option<Arc<[u32]>>,
    /// Whether the next-token-prediction block drafts, when the model has one
    /// and windows may carry drafts.
    pub mtp: bool,
    /// The MTP block from a file of its own (architecture
    /// [`crate::qwen35::MTP_ARCHITECTURE`]), in place of the model file's.
    pub mtp_file: Option<Arc<ares_gguf::Gguf>>,
    /// A DFlash drafter from a file of its own: it drafts when windows may
    /// carry drafts, on the device with the first rows of the output head (the last one of a
    /// layer split, which gets the taps of the others' layers, `part/handover.rs`).
    pub dflash: Option<Arc<crate::dflash::File>>,
    /// Whether the drafters offer best-first draft trees and the model
    /// verifies them. False offers chains only, for alternating measurements;
    /// tree-only memory is then not allocated.
    pub trees: bool,
    /// Under a layer split, the most rows a device hands to the next at a time: a
    /// step of at least twice as many certain rows is cut into groups of this
    /// size, and the devices work on different groups of the step at once.
    /// Under a tensor split, a step of more certain rows than this is cut
    /// into two groups of this size or, for a wider step, of up to twice as
    /// many rows, and a group's partial results travel while the device
    /// computes the next group (`dense/steps.rs`, `group_rows`). 0 keeps every
    /// step whole.
    ///
    /// The default of 256 is a measurement on compute capabilities 8.6 and
    /// 8.9 (RTX 3060 and RTX 4070, Qwen3.8-27B: 128 rows read a prompt 25 %
    /// slower, 512 rows without a second group 34 % slower). No other class
    /// was measured; the right size is where the tensor-core kernels of a
    /// class reach their rate and a group's parcel still crosses the link
    /// in less time than the next group computes.
    pub pipeline_rows: u32,
    /// Where the parts add up the device time of their kernels, by kind.
    pub profile: Option<Arc<Profile>>,
    /// Whether steps of few rows run their blocks as CUDA graphs (`GRAPH_ROWS`,
    /// `blocks/graphs.rs`). The server always runs them; the launches kernel by kernel are a
    /// tool of the tests and of `qwen35_run --launches`, which hold the graphs to the bits of
    /// the launches.
    pub graphs: bool,
    /// Which products of wide steps take the kernels that decode a weight once a launch
    /// (`ares_cuda::Kernels::measure_gangs`). The server always runs the measured choice; all and
    /// none are a tool of the tests, which hold the two to the same bits.
    pub gangs: Gangs,
    /// The LoRA adapters loaded with the model (llama.cpp's GGUF adapters).
    pub lora: Option<Arc<crate::lora::LoraSet>>,
    /// Pages of the pool of K/V and keys as the runtime lays it out (`DeviceContext::pages`):
    /// what the bytes of a page in VRAM are counted over where some pages are far
    /// ([`Options::near_pages`]); 0 where every page is in VRAM.
    pub pool_pages: u32,
    /// The pages whose K and V lie in VRAM, when not all of them do (Q9 of
    /// `docs/dev/architecture/pipelines.md`): the attention blocks keep the converted entries
    /// of the pages from this one on in page-locked host memory, which the device reads over
    /// its link (`blocks/far.rs`, [`Part::open_far`]), and the indexer's pooled keys of every
    /// page in VRAM. Only an attention with an indexer reads few enough cells a row for it; a
    /// part with an attention block without one refuses it. `None`: every page is in VRAM.
    pub near_pages: Option<u32>,
}

impl Options {
    /// The pages of a pool of `pages` whose K and V lie in VRAM, when some do not: at least
    /// page 0, which a table names before a sequence writes it. `None` where every page is in
    /// VRAM.
    pub fn near_of(&self, pages: u32) -> Option<u32> {
        self.near_pages.map(|near| near.clamp(1, pages.max(1))).filter(|near| *near < pages)
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            precision: Precision::Fast,
            wire: Wire::F16,
            layouts: Layouts::default(),
            state: StateFormat::F32,
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: 512,
            logit_rows: 8,
            window_rows: 0,
            draft_vocabulary: None,
            mtp: true,
            mtp_file: None,
            dflash: None,
            trees: true,
            pipeline_rows: 256,
            profile: None,
            graphs: true,
            gangs: Gangs::default(),
            lora: None,
            pool_pages: 0,
            near_pages: None,
        }
    }
}

/// Where an attention block keeps a tile of a sequence, for tests that read
/// the stored keys and values ([`Part::kv_place`]).
#[derive(Clone, Copy, Debug)]
pub struct KvPlace {
    pub geo: CacheGeometry,
    /// A converted entry, at `offset` in the engine's pool of pages; otherwise
    /// an exact entry, at `offset` in [`Part::exact_kv`].
    pub converted: bool,
    pub offset: u64,
}

/// The paths to the other devices, as a part uses them: the runtime's links
/// seen from device `index`, whose stream waits for them.
#[derive(Clone, Copy, Debug)]
pub struct Exchange<'a, B: Gpu = Cuda> {
    pub links: &'a Links<B>,
    pub index: usize,
    pub stream: &'a B::Stream,
}

impl<B: Gpu> Exchange<'_, B> {
    /// The bytes one pushed sum may write, or 0 when the devices have no
    /// push path.
    fn push_bytes(&self) -> u64 {
        self.links.push_bytes()
    }

    /// The next pushed sum of this device, for its merge kernel.
    fn push(&self) -> Result<PushSlot, ModelError> {
        self.links.push(self.index)
    }

    /// Where this device writes its next parcel of `slot`.
    fn outbox(&self, slot: u32) -> Result<DevicePtr, ModelError> {
        self.links.outbox(self.index, slot)
    }

    /// Sends `bytes` bytes of this device's parcel of `slot` to the other
    /// devices; the stream does not wait for it.
    fn post(&self, slot: u32, bytes: u64) -> Result<(), ModelError> {
        self.links.post(self.index, slot, bytes)
    }

    /// Makes the stream wait for the other devices' parcels of `slot` and
    /// returns where they are, in device order, until [`Exchange::consumed`].
    /// They are [`Links::slot_bytes`] apart.
    fn arrive(&self, slot: u32) -> Result<DevicePtr, ModelError> {
        self.links.arrive(self.index, slot)
    }

    /// Ends the use of the parcels of `slot` that arrived.
    fn consumed(&self, slot: u32) -> Result<(), ModelError> {
        self.links.consumed(self.index, slot)
    }

    /// Hands `n` f32 values at `src` to the next device.
    fn send(&self, src: DevicePtr, n: u32) -> Result<(), ModelError> {
        self.links.send(self.index, self.stream, src, n)
    }

    /// Where the values the previous device handed over are, until
    /// [`Exchange::release`].
    fn receive(&self) -> Result<DevicePtr, ModelError> {
        self.links.receive(self.index - 1, self.stream)
    }

    /// Ends the use of the received values.
    fn release(&self) -> Result<(), ModelError> {
        self.links.release(self.index - 1, self.stream)
    }
}

/// What a part is built from.
#[derive(Debug)]
pub struct PartSetup<'a, B: Gpu = Cuda> {
    /// Whose memory it is, in front of the ledger's entries: the architecture's name.
    pub name: &'a str,
    /// Which part of the placement this is.
    pub index: usize,
    pub device: &'a B::Device,
    pub kernels: &'a B::Kernels,
    /// The device's memory accounts.
    pub ledger: &'a mut Ledger,
    /// Sequences at once: the slots of recurrent state.
    pub max_slots: u32,
    /// Pages of the pool: the K/V entries of every attention block.
    pub pages: u32,
    /// Entries per sequence in the page tables.
    pub table_stride: u32,
    /// The places for checkpoints of recurrent state, locked in `ram` when
    /// they are first used.
    pub checkpoints: u32,
    pub ram: &'a PinnedRam,
    /// The token embedding table on the host, which the parts of a model
    /// share (`blocks/rows.rs`); `None` and a part that needs it reads one.
    pub table: Option<Arc<HostTable>>,
}

/// One step, as a part needs it.
pub struct StepEnv<'a, B: Gpu = Cuda> {
    pub stream: &'a B::Stream,
    /// The step record on the device, in the layout of the layer kernels.
    pub step: DevicePtr,
    pub dims: StepDims,
    /// The token of each row of the step, as the host knows it: the device
    /// that embeds gets the rows of these tokens from the host. A row whose
    /// token the model's own draft chain picks on the device holds any token
    /// here (the record's placeholder); the chain's pick is what the gather
    /// reads.
    pub tokens: &'a [u32],
    /// The segments of the record.
    pub segments: &'a [Segment],
    /// Per segment: whether it is one draft tree (empty: none).
    pub trees: &'a [bool],
    /// Per row: its parent row in a tree segment (empty: none).
    pub tree_parents: &'a [i32],
    /// The page tables on the device (`table_stride` entries per slot) and the
    /// memory of the pages.
    pub tables: DevicePtr,
    pub pages: DevicePtr,
    pub exchange: Option<&'a Exchange<'a, B>>,
    /// The rows of the step that are a replay (rows of the whole step): they
    /// read the cells their sequence has cached already and append none to the
    /// shared pages; ring layers still write them to rebuild the rings.
    pub replay: &'a [Range<u32>],
}

impl<B: Gpu> std::fmt::Debug for StepEnv<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepEnv").field("dims", &self.dims).finish_non_exhaustive()
    }
}

/// Where a recurrent block keeps its state and what a draft window keeps: a
/// layer of the recurrent block.
pub(crate) type RecurrentAt = recurrent::Layer;

/// Where an attention block has its pool, and its geometry (a layer of its K/V group), and
/// where its indexer keeps what it keeps, where the attention has one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionAt {
    pub kv: kv::Layer,
    pub index: Option<IndexAt>,
}

impl std::ops::Deref for AttentionAt {
    type Target = kv::Layer;

    fn deref(&self) -> &kv::Layer {
        &self.kv
    }
}

/// Where the indexer of an attention block keeps its pooled keys, its carry and a draft
/// window's raw keys (`blocks/indexer.rs`, `part/index.rs`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexAt {
    /// The block's key pool in the engine's pages: a slot of pooled keys per page, at the
    /// page's number.
    pub key_pool: u64,
    /// The block's carry in a sequence's slot of the state arena.
    pub carry: u64,
    /// The block's raw keys of the rows of a draft window, in the kept buffer.
    pub kept_raw: u64,
}

/// A group of consecutive rows of a step that a layer split hands over on
/// its own, or whose partial results a tensor split sums on their own: a
/// smaller step, whose record is at `record` of the group records.
#[derive(Clone, Debug)]
struct Group {
    first_row: u32,
    dims: StepDims,
    segments: Vec<Segment>,
    record: u64,
}

/// Where an attention plan of the step is: its group, whether it is the ring group's
/// plan, its number of KV heads and its sliding window, with the plan on the device.
type StepPlan<B> = (usize, bool, u32, Option<u32>, <B as Gpu>::PlanBuffers);

/// How a draft window of the last step ended, for the MTP block to follow it.
#[derive(Clone, Debug)]
struct WindowEnd {
    slot: u32,
    /// The window's first row in its step, where the commit names it; `None` where the caller
    /// knows only its cells.
    row0: Option<u32>,
    /// The rows of the window that count.
    rows: u32,
    /// The window's first cell.
    position: u32,
    /// The step rows of a tree's accepted path; empty for a chain.
    path: Vec<u32>,
}

/// One device's part of the model.
pub struct Part<B: Gpu = Cuda> {
    index: usize,
    n_devices: usize,
    split: Split,
    opts: Options,
    device: B::Device,
    kernels: B::Kernels,
    layers: B::LayerKernels,
    attention: Option<B::AttentionKernels>,
    w: DeviceWeights<B>,
    /// The embedding table in host memory, when this part embeds and the
    /// host stages rows (`blocks/rows.rs`).
    embed: Option<Stage>,
    /// Rows of the next step that another source computed (`blocks/rows.rs`).
    spliced: Vec<rows::Splice>,
    /// The rotary positions of the next step's rows when they are not their
    /// cells (a sequence with images): what the records of its groups carry.
    /// Empty for a step whose rows are at their cells.
    rotary: Vec<[i32; 4]>,
    // Model sizes.
    d: u32,
    eps: f32,
    post_norm_eps: f32,
    logit_scale: f32,
    logit_softcap: Option<f32>,
    /// How the gated norm of a recurrent block gates its output ([`super::Recurrent::gate`]).
    recurrent_norm: GatedNorm,
    rope: RopeParams,
    attn_head_dim: u32,
    scratch: B::DeviceBuffer,
    s: Scratch,
    /// Per block of `w.blocks`.
    recurrent_at: Vec<Option<RecurrentAt>>,
    attention_at: Vec<Option<AttentionAt>>,
    /// The slot arena: the recurrent state of every sequence slot.
    state: Arena<B>,
    /// What a checkpoint of a sequence keeps, and the places for checkpoints
    /// on the host (`resume.rs`).
    checkpoint: Checkpoint,
    places: Places<B>,
    /// Pages of the pool.
    n_pages: u32,
    /// The recurrent blocks: their state's format and a draft window's kept
    /// inputs.
    rec: Recurrent<B>,
    /// The step whose deferred segments wait for their commit.
    has_deferred: bool,
    /// The outcome of the last step's draft windows, until the MTP block has
    /// followed that step.
    outcomes: Vec<WindowEnd>,
    /// Whether every row of the step being enqueued is generated: a single
    /// row or a row of a draft window, none of a prompt.
    generating: bool,
    table_stride: u32,
    max_slots: u32,
    /// The page tables as the conductor wrote them: the entries of the pool's
    /// pages.
    page_tab: Vec<u32>,
    /// The K/V group of the full-context attention blocks: their exact pool and
    /// table, and the rules of their rows.
    kv: kv::Group<B>,
    /// The K/V group of the sliding layers kept in per-sequence rings, where there are any.
    ring_kv: Option<kv::Group<B>>,
    /// The per-sequence rings of those sliding layers, layer-major, outside the engine's pages.
    ring_pool: Option<B::DeviceBuffer>,
    /// The entries of those rings.
    rings: Option<RingShape>,
    plan_config: B::PlanConfig,
    /// The attention plans of the step, by group, whether of the ring group, number of KV
    /// heads and sliding window.
    plans: Vec<StepPlan<B>>,
    /// Where the plans of a step are written on the host and where one copy
    /// on the step's stream puts them on the device.
    plan_host: B::PinnedBuffer,
    plan_device: B::DeviceBuffer,
    /// The groups of the step, when it is cut into groups; their records on
    /// the host and on the device.
    groups: Vec<Group>,
    group_host: B::PinnedBuffer,
    group_records: B::DeviceBuffer,
    /// The group being enqueued and its first row: buffers of the step's
    /// rows are addressed from there.
    group: usize,
    row_base: u32,
    status_host: B::PinnedBuffer,
    status_pending: bool,
    marks: Option<Marks<B>>,
    /// The most rows of a sum that is pushed (tensor split).
    push_rows: u32,
    /// Per slot of the exchange: where this device's parcel is.
    parcels: Vec<DevicePtr>,
    /// What the last merge left for the half block that follows it.
    normed: Normed,
    /// Whether the last [`Part::prepare`] or fused kernel prepared for the
    /// decode kernels in several launches ([`Part::in_batches`]).
    batched: std::cell::Cell<bool>,
    /// Whether it prepared for the FP4 products ([`Forms::fp4`](products::Forms)).
    fp4: std::cell::Cell<bool>,
    /// The per-row LoRA scales of the step being enqueued (its device pointer and adapter
    /// count), or `None` for a step without adapters.
    lora_step: std::cell::Cell<Option<(DevicePtr, u32)>>,
    /// The adapters with a non-zero scale on some row of the step.
    lora_active: Vec<bool>,
    page_bytes: u64,
    /// The model's MTP block, on the device that holds it.
    mtp: Option<mtp::Mtp<B>>,
    /// What a part that is a draft block of the model's own kind keeps besides
    /// (`part/block.rs`); `None` for a part of the model.
    inbound: Option<block::Inbound<B>>,
    /// A DFlash drafter from a file of its own, on the device of the draft
    /// plan.
    dflash: crate::pipeline::dflash::Hooks<B>,
    /// The taps of a drafter on the last device of a layer split that devices before it give
    /// (`part/handover.rs`).
    taps: Option<handover::Taps<B>>,
    /// The token embedding table on the host, where the drafter decodes the row of a token.
    dflash_table: Option<Arc<HostTable>>,
    /// The blocks of steps of few rows, recorded as CUDA graphs in pieces (by the piece's
    /// first block), and whether steps use them.
    graphs: StepGraphs<usize>,
    use_graphs: bool,
    /// A residual of several streams (`part/streams.rs`), for a shape of more than one.
    streams: Option<streams::Streams<B>>,
    /// The most cells a row sees without the indexer's selection, where the attention has an
    /// indexer: a step with a row past it reads device-made lists (`part/index.rs`).
    dense_limit: Option<u32>,
    /// The indexer of the attention blocks and what it keeps beside their pools, where they
    /// have one (`part/index.rs`).
    indexer: Option<index::Index<B>>,
    /// The marks behind the blocks of a step of a prompt, which say how far it has got
    /// (`part/progress.rs`), on the part that holds the output head.
    progress: progress::Progress<B>,
    /// Whether the embeddings pass through a norm before the first layer.
    embedding_norm: bool,
    /// Whether draft trees are verified ([`Shape::draft_trees`]).
    draft_trees: bool,
}

impl<B: Gpu> std::fmt::Debug for Part<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part")
            .field("index", &self.index)
            .field("blocks", &self.w.blocks.len())
            .field("weights", &self.w.bytes())
            .finish_non_exhaustive()
    }
}

/// The bytes one page (128 cells) takes on a device under `placement`, for K
/// and V in the formats of `opts`, every page in VRAM: the converted entries of
/// the attention blocks the device holds, and the pooled keys of those with an
/// indexer ([`page_parts`]).
pub fn page_bytes(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> u64 {
    let (kv, keys) = page_parts(c, placement, index, opts);
    kv + keys
}

/// What one page takes on a device under `placement`: the converted entries of
/// K and V of the attention blocks it holds (and of the MTP block, on the device
/// that holds it), which lie in host memory for a page beyond VRAM
/// ([`Options::near_pages`]), and the indexer's pooled keys, which are in VRAM
/// for every page.
pub fn page_parts(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> (u64, u64) {
    let keys =
        |indexer: Option<crate::pipeline::shape::Indexer>| indexer.map_or(0, |ix| ix.page_bytes());
    let blocks = placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty() && !c.ringed(layer, opts.max_rows))
                .then(|| {
                    (
                        geometry(c, opts.kv, slice.heads.len() as u32).converted_entry_bytes(),
                        keys(c.indexer(layer)),
                    )
                })
        })
        // The MTP block's keys and values, on the device that holds it.
        .chain(placement.mtp().filter(|d| d.device == index).map(|_| {
            (
                geometry(c, MTP_KV, c.attention.n_head_kv as u32).converted_entry_bytes(),
                keys(c.attention_indexer()),
            )
        }));
    blocks.fold((0, 0), |(kv, k), (a, b)| (kv + a, k + b))
}

/// The rings of the sliding layers and the geometry of each such layer on device `index`;
/// nothing where the layers stay in the pages.
fn ring_layers(
    c: &Shape,
    placement: &Placement,
    index: usize,
    opts: &Options,
) -> Option<(RingShape, Vec<CacheGeometry>)> {
    let rings = c.rings(opts.kv, opts.max_rows)?;
    let layers = placement.devices[index].blocks.iter().enumerate();
    let geos = layers.filter_map(|(layer, slice)| {
        let slice = slice.as_ref()?;
        (c.ringed(layer, opts.max_rows) && !slice.heads.is_empty())
            .then(|| geometry(c, opts.kv, slice.heads.len() as u32))
    });
    Some((rings, geos.collect()))
}

/// The bytes one sequence's rings of the sliding layers take on device `index`.
pub(crate) fn ring_bytes(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> u64 {
    let Some((rings, geos)) = ring_layers(c, placement, index, opts) else { return 0 };
    let of = |geo| {
        let (converted, exact) = rings.sequence_bytes(geo);
        converted + exact
    };
    geos.iter().map(of).sum()
}

/// The bytes of VRAM a page takes on average on a device under `placement` in a
/// pool of `pages` pages of which the first `near` keep their K and V in VRAM
/// (`None`: all of them): what the runtime reserves a page for the pool.
pub fn vram_page_bytes(
    c: &Shape,
    placement: &Placement,
    index: usize,
    opts: &Options,
    (pages, near): (u32, Option<u32>),
) -> u64 {
    let (kv, keys) = page_parts(c, placement, index, opts);
    match near {
        Some(near) if near < pages => {
            (kv * u64::from(near) + keys * u64::from(pages)).div_ceil(u64::from(pages))
        }
        _ => kv + keys,
    }
}

/// The bytes of exact K/V entries a device holds for `slots` sequences beside
/// their rings, when the formats of `opts` have a tile mean: the exact pool of
/// its attention blocks and of its MTP block, and the step entries of the
/// rings.
pub fn exact_bytes(
    c: &Shape,
    placement: &Placement,
    index: usize,
    opts: &Options,
    slots: u32,
) -> u64 {
    let sizing = kv::Sizing { slots, rows: opts.max_rows, tails: slots * TAILS_PER_SLOT };
    let main: Vec<CacheGeometry> = placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty() && !c.ringed(layer, opts.max_rows))
                .then(|| geometry(c, opts.kv, slice.heads.len() as u32))
        })
        .collect();
    let draft: Vec<CacheGeometry> = placement
        .mtp()
        .filter(|d| d.device == index)
        .map(|_| geometry(c, MTP_KV, c.attention.n_head_kv as u32))
        .into_iter()
        .collect();
    let steps = ring_layers(c, placement, index, opts)
        .map_or(0, |(rings, geos)| geos.iter().map(|geo| rings.step_bytes(geo, slots)).sum());
    steps
        + kv::exact_pool_bytes(&main, kv::slots_for(opts.kv.0, opts.kv.1, sizing))
        + kv::exact_pool_bytes(&draft, kv::slots_for(MTP_KV.0, MTP_KV.1, sizing))
}

/// The bytes of partial states the attention plans of an attention block with geometry
/// `geo` can take on a device with `opts` and `slots` sequences
/// ([`ares_gpu::PlanConfig::state_slots_bound`]): a step of up to `max_rows` rows, of which the
/// generated rows (one per sequence) or the rows of draft windows (`window_rows`) are
/// planned alone. A state is, per query head, the weighted V and the log of the sum.
pub fn partial_state_bytes<C: ares_gpu::PlanConfig>(
    config: C,
    geo: &CacheGeometry,
    opts: &Options,
    slots: u32,
) -> u64 {
    let alone = opts.window_rows.max(slots);
    let mean = opts.kv.0.has_mean() || opts.kv.1.has_mean();
    let state_slots =
        config.state_slots_bound(geo.kv_heads, geo.q_per_kv, opts.max_rows, alone, slots, mean);
    state_slots * u64::from(geo.kv_heads * geo.q_per_kv) * (u64::from(geo.head_dim) + 1) * 4
}

/// The most bytes of partial states any attention block of device `index` of
/// `placement` can take ([`partial_state_bytes`]), for a CUDA device of
/// `multiprocessors` multiprocessors (the estimate before a model is opened; a
/// part sizes its own by its device's plan).
pub fn attention_state_bytes(
    c: &Shape,
    placement: &Placement,
    index: usize,
    opts: &Options,
    slots: u32,
    multiprocessors: u32,
) -> u64 {
    let config = ares_cuda::PlanConfig::for_multiprocessors(multiprocessors);
    placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty()).then(|| {
                partial_state_bytes(
                    config,
                    &geometry(c, opts.kv, slice.heads.len() as u32),
                    opts,
                    slots,
                )
            })
        })
        .max()
        .unwrap_or(0)
}

fn geometry(c: &Shape, kv: (CacheFormat, CacheFormat), kv_heads: u32) -> CacheGeometry {
    let a = &c.attention;
    CacheGeometry {
        k: kv.0,
        v: kv.1,
        head_dim: a.head_dim as u32,
        kv_heads,
        kv_total: kv_heads,
        first_kv_head: 0,
        q_per_kv: (a.n_head / a.n_head_kv) as u32,
    }
}

impl<B: Gpu> Part<B> {
    /// Builds part `setup.index` of `placement`: uploads its weights and
    /// reserves and allocates its state and scratch.
    pub fn open(
        c: &Shape,
        weights: &Tensors<'_>,
        placement: &Placement,
        opts: &Options,
        setup: PartSetup<'_, B>,
    ) -> Result<Self, ModelError> {
        Self::open_balanced(c, weights, placement, opts, setup, None)
    }

    /// [`Part::open`] for the parts of a tensor split that are opened at the
    /// same time, one per device: through `balance` they tell each other
    /// what the weight products cost them, and each chooses the layouts of
    /// its matrices knowing where a step waits for it ([`Layouts`]). Every
    /// part of the placement must be opened with the same `balance`, or the
    /// ones that are wait for the others in vain before they decide alone.
    pub fn open_balanced(
        c: &Shape,
        weights: &Tensors<'_>,
        placement: &Placement,
        opts: &Options,
        setup: PartSetup<'_, B>,
        balance: Option<&Balance>,
    ) -> Result<Self, ModelError> {
        Self::open_with(c, weights, placement, opts, setup, balance, None)
    }

    /// [`Part::open_balanced`], for a draft block of the model's own kind with `block`
    /// (`part/block.rs`).
    fn open_with(
        c: &Shape,
        weights: &Tensors<'_>,
        placement: &Placement,
        opts: &Options,
        setup: PartSetup<'_, B>,
        balance: Option<&Balance>,
        block: Option<block::BlockSetup>,
    ) -> Result<Self, ModelError> {
        let PartSetup {
            name: model,
            index,
            device,
            kernels,
            ledger,
            max_slots,
            pages,
            table_stride,
            checkpoints,
            ram,
            table,
        } = setup;
        // A draft block of the model's kind reserves in the same ledger under its own name.
        let name = &match &block {
            Some(_) => format!("{model} MTP block"),
            None => model.to_owned(),
        };
        let plan = placement
            .devices
            .get(index)
            .ok_or_else(|| invalid(format!("the placement has no device {index}")))?;
        if opts.max_rows == 0 || opts.logit_rows == 0 || max_slots == 0 {
            return Err(invalid("a part needs at least one row, one logit row and one slot"));
        }
        // K and V beyond VRAM are for an attention that reads few cells a row: one with an
        // indexer, past its dense limit.
        if opts.near_of(pages).is_some() && opts.pool_pages != pages {
            return Err(invalid(format!(
                "near pages of K and V counted over a pool of {} pages; the pool has {pages}",
                opts.pool_pages
            )));
        }
        if opts.near_of(pages).is_some()
            && (0..c.n_layer()).any(|layer| c.is_attention(layer) && c.indexer(layer).is_none())
        {
            return Err(invalid(
                "K and V beyond VRAM for an attention without an indexer, which reads every cell \
                 of the context each row",
            ));
        }
        // The rows the matrices will be multiplied with, for the choice of
        // their layouts: a decode step is one row, and so is the probe of a
        // model that verifies windows of drafts. The layout decides the
        // arithmetic of a product (the device layout's is the same for a row
        // in any window, the file's integer kernels' is not that of its tile
        // kernels), so a choice that depended on the window would let drafts
        // change the text; prompts are read in groups under a split
        // (`Part::plan_groups`) and in whole steps otherwise.
        let decode_rows = 1;
        let prompt_rows =
            group_rows(placement.split, opts.pipeline_rows, opts.max_rows).unwrap_or(opts.max_rows);
        let layers = B::LayerKernels::load(kernels)?;
        let w = DeviceWeights::load(
            device,
            kernels,
            &layers,
            ledger,
            name,
            c,
            weights,
            plan,
            placement.draft.as_ref(),
            index,
            LoadOptions {
                layouts: opts.layouts,
                lora: opts.lora.clone(),
                precision: opts.precision,
                decode_rows,
                prompt_rows,
                step_rows: opts.max_rows,
                gangs: opts.gangs,
                merged: placement.split == Split::Tensor && placement.n_devices() > 1,
            },
            balance,
        )?;

        layers.prepare(&layer_forms(c, w.blocks.iter().map(|block| &block.mixer), opts.state))?;
        let (d, rows) = (c.n_embd as u64, u64::from(opts.max_rows));
        let sizing =
            kv::Sizing { slots: max_slots, rows: opts.max_rows, tails: max_slots * TAILS_PER_SLOT };
        let exact_slots = kv::slots_for(opts.kv.0, opts.kv.1, sizing);
        // How the planner cuts a step on this device (for its multiprocessors on CUDA, for
        // what it was measured to run at once on Vulkan).
        let mut attention_kernels = B::AttentionKernels::load(device)?;
        // A geometry the device's kernels cannot attend for (Turing at a head size of 256 and
        // more than 16 query heads a KV head) is refused here, not at the first step.
        let whole = geometry(c, opts.kv, c.attention.n_head_kv as u32);
        attention_kernels.check(&whole)?;
        if c.attention_indexer().is_some() && opts.max_rows > ares_gpu::MAX_BATCH {
            attention_kernels.measure_together(&whole)?;
        }
        let plan_config = attention_kernels.plan_config();
        // The pages count f32 keys (`pipeline::shape::Indexer::page_bytes`); the rule of the
        // specification, as the mixture's default.
        let indexer = Indexer::of(c, KeyFormat::F32, SelectionRule::CellBudget);
        let cells = table_stride.saturating_mul(ENTRY_CELLS);
        let mut survey =
            Survey::of(c, &w, opts, pages, exact_slots, max_slots, cells, indexer, plan_config);
        // A draft block's own cells, before they move behind the model's in the model's pages:
        // what a page holds of its own.
        let own_pool = block.map(|_| survey.pool);
        if let Some(block) = &block {
            block.place(&mut survey)?;
        }
        // The K/V group of the attention blocks, with the exact pool when their
        // formats have a tile mean.
        let kv = kv::Group::new(
            device,
            ledger,
            &format!("{name} attention blocks"),
            survey.attention_at.iter().flatten().filter(|at| !at.kv.ring).map(|at| at.kv).collect(),
            opts.kv,
            exact_slots,
            pages,
            max_slots,
            table_stride,
            // A draft block keeps a table of its own where the model's names exact entries, and
            // so does a group whose K and V lie partly in host memory: its table names a far
            // page by its far slot (`kv::converted_entry`), the step's by its page, and without
            // exact entries nothing else would write the far slots (Q9).
            block.is_some_and(|b| b.main_exact || exact_slots > 0) || opts.near_of(pages).is_some(),
            if opts.trees { opts.window_rows } else { 0 },
        )?;
        // The sliding layers kept in per-sequence rings: their own K/V group and
        // table, outside the engine's full-context pages.
        let ring_layers: Vec<kv::Layer> =
            survey.attention_at.iter().flatten().filter(|at| at.kv.ring).map(|at| at.kv).collect();
        let ring_kv = match survey.rings.filter(|_| !ring_layers.is_empty()) {
            Some(rings) => Some(kv::Group::of_rings(
                device,
                ledger,
                &format!("{name} sliding-window layers"),
                ring_layers,
                rings,
                max_slots,
                table_stride,
            )?),
            None => None,
        };
        let ring_pool = if survey.ring_pool > 0 {
            ledger.reserve(format!("{name} sliding-window rings"), survey.ring_pool)?;
            Some(B::DeviceBuffer::new(device, survey.ring_pool)?)
        } else {
            None
        };
        // The MTP block: its pool after the blocks', and room in the step's
        // buffers for the rows it computes there (`mtp.rs`).
        let mtp_sizes =
            mtp::sizes(c, &w, max_slots, pages, plan_config.target_blocks(), survey.pool);
        let without_mtp = (survey.hq, survey.hkv, survey.state_slots);
        if let Some(sizes) = &mtp_sizes {
            survey.pool += sizes.pool;
            survey.hq = survey.hq.max(sizes.kv_values);
            survey.hkv = survey.hkv.max(sizes.kv_values);
            survey.state_slots = survey.state_slots.max(sizes.attn_state);
        }
        // A draft block of the model's kind on this device lies in the pages behind the rest.
        let streams_block = match (&weights.mtp, placement.mtp()) {
            (Some(DraftBlock::Streams(b)), Some(d)) if d.device == index && block.is_none() => {
                let setup = block::BlockSetup {
                    pool_base: survey.pool,
                    pool_bytes: block::block_pool_bytes(
                        c,
                        pages,
                        opts.near_of(pages).unwrap_or(pages),
                    ),
                    main_exact: exact_slots > 0,
                };
                survey.pool += setup.pool_bytes;
                Some((b, setup))
            }
            _ => None,
        };
        let page_bytes = own_pool.unwrap_or(survey.pool) / u64::from(pages.max(1));

        // The rows of the embedding table the host staged (`blocks/rows.rs`).
        // A part that stages none has no such buffer: nothing in front of the
        // others.
        // The table on the host is the model's, or read here when a part
        // needs it alone: to stage the step's rows when it embeds, or the
        // rows of the tokens the MTP block reads that it does not keep.
        let needs_table = w.embedding.is_some_and(|e| e.stages());
        let given = table.clone();
        let table = match (table, needs_table, &w.embedding) {
            (Some(table), true, _) => Some(table),
            (None, true, Some(e)) => {
                let m = &weights.embedding;
                let host = device.host();
                Some(Arc::new(HostTable::pinned(&host, e.table, |bytes| read_matrix(m, bytes))?))
            }
            _ => None,
        };
        let host_table = given.or_else(|| table.clone());
        let embed = match (&w.embedding, &table) {
            (Some(e), Some(table)) if e.embeds => {
                Some(Stage::new(&device.host(), table.clone(), opts.max_rows)?)
            }
            _ => None,
        };
        let stage_bytes = embed.as_ref().map(|host| rows * host.row_bytes() as u64);
        let s = Scratch::lay_out::<B>(c, opts, &survey, &w, stage_bytes, mtp_sizes.as_ref());

        ledger.reserve(format!("{name} step scratch"), s.len)?;
        let scratch = B::DeviceBuffer::new(device, s.len)?;
        let state_label = format!("{name} recurrent state");
        let state = Arena::new(device, ledger, &state_label, survey.slot.bytes(), max_slots)?;
        let rec = Recurrent::new(device, ledger, name, &survey.rec_layout, opts.trees)?;
        scratch.write(s.status, &[0u8; 16])?;

        let group_bytes = group_bytes(placement, opts, max_slots);
        ledger.reserve(format!("{name} group records"), group_bytes)?;
        let plan_bytes = plan_bytes::<B>(&survey, placement, opts, plan_config, max_slots);
        ledger.reserve(format!("{name} attention plans"), plan_bytes)?;
        // A draft block of either form is an attention layer, whatever the part's own layers are.
        let has_attention = survey.attention_at.iter().any(Option::is_some)
            || mtp_sizes.is_some()
            || streams_block.is_some();
        let attention = has_attention.then_some(attention_kernels);
        let marks = opts.profile.as_ref().map(|profile| Marks::new(profile.clone(), BETWEEN));
        // What the step's buffers grew by for the MTP block, at most: K and
        // V of all its heads, queries as wide, partial states.
        let mtp_growth =
            rows * 4 * (2 * (survey.hkv - without_mtp.1) + 5 * (survey.hq - without_mtp.0))
                + (survey.state_slots - without_mtp.2);
        let mtp_setup =
            mtp::Setup { name: model, max_slots, pages, table_stride, main_exact: exact_slots > 0 };
        let mtp = match streams_block {
            Some((tensors, at)) => Some(mtp::Mtp::open_block(
                c,
                tensors,
                &weights.embedding,
                &w,
                opts,
                PartSetup {
                    name: model,
                    index: 0,
                    device,
                    kernels,
                    ledger: &mut *ledger,
                    max_slots,
                    pages,
                    table_stride,
                    checkpoints: 0,
                    ram,
                    table: None,
                },
                mtp_setup,
                at,
                table,
            )?),
            None => mtp::Mtp::open(
                c, device, ledger, &w, opts, mtp_setup, mtp_sizes, mtp_growth, table,
            )?,
        };
        let dflash =
            dflash::open(c, weights, placement, opts, index, device, kernels, ledger, max_slots)?;
        // The drafter's device decodes the rows of the tokens a pass begins with on the host.
        let dflash_table = match (&dflash, host_table) {
            (None, _) => None,
            (Some(_), Some(table)) => Some(table),
            (Some(_), None) => {
                let m = &weights.embedding;
                let (host, shape) = (device.host(), super::load::table_shape(m));
                Some(Arc::new(HostTable::pinned(&host, shape, |bytes| read_matrix(m, bytes))?))
            }
        };
        let streams = streams_of(c, &w, dflash.is_some(), device)?;
        let taps = handover::Taps::open(placement, opts, index, c.n_embd as u32, device, ledger)?;
        let dense_limit = c.layers.iter().find_map(|kind| match kind {
            crate::pipeline::LayerKind::Attention { indexer: Some(ix) } => {
                Some(ix.dense_limit() as u32)
            }
            _ => None,
        });
        // The marks of a step of a prompt, where the part holds the output head: a block's of
        // each group under a layer split, a block's under a tensor split (whose groups go
        // through each block together) or on one device.
        let groups = most_groups(placement.split, opts.pipeline_rows, opts.max_rows).0 as usize;
        let progress_marks = if w.head.is_some() { w.blocks.len() * groups } else { 0 };
        let progress = progress::Progress::new(device, progress_marks)?;
        // The indexer's tables and kept keys, where a block of this part has an indexer.
        let indexer = match survey.indexer {
            Some(ix) if survey.attention_at.iter().flatten().any(|at| at.index.is_some()) => {
                Some(index::Index::open(
                    device,
                    ledger,
                    name,
                    ix,
                    max_slots,
                    table_stride,
                    survey.kept_raw,
                )?)
            }
            _ => None,
        };
        // A checkpoint is the slot's recurrent state and, where the draft
        // block is, one row of its carry.
        let mut checkpoint = Checkpoint { extents: vec![state.extent()], host: 0 };
        if let Some(m) = &mtp {
            let base = m.driver.carry().ptr();
            let row = u64::from(m.driver.width()) * 4;
            checkpoint.extents.push(Extent { base, stride: row, bytes: row });
            // A draft block of the model's kind carries its indexer's keys in its own slots.
            checkpoint.extents.extend(m.block().map(|b| b.state.extent()));
        }
        // The sequence's rings: the converted entries of every layer, and its exact ones.
        if let (Some(rings), Some(pool), Some(group)) = (&survey.rings, &ring_pool, &ring_kv) {
            for layer in group.layers() {
                let (converted, exact) = rings.sequence_bytes(&layer.geo);
                let mut push = |base: DevicePtr, bytes: u64| {
                    checkpoint.extents.push(Extent { base, stride: bytes, bytes });
                };
                push(pool.ptr().offset(layer.pool), converted);
                if exact > 0 {
                    push(group.exact_pool(layer), exact);
                }
            }
        }
        let places =
            Places::new(device, ram, checkpoint.bytes(), checkpoints, opts.profile.is_some())?;
        let rope = &c.attention.rope;
        // The device weights hold the adapter slices; the part does not need the host's
        // dequantized copies after this point.
        let mut stored_opts = opts.clone();
        stored_opts.lora = None;
        Ok(Self {
            index,
            n_devices: placement.n_devices(),
            split: placement.split,
            opts: stored_opts,
            device: device.clone(),
            kernels: kernels.clone(),
            layers,
            attention,
            w,
            embed,
            spliced: Vec::new(),
            rotary: Vec::new(),
            d: d as u32,
            eps: c.rms_eps,
            post_norm_eps: c.post_norm_eps,
            logit_scale: c.logit_scale.unwrap_or(1.0),
            logit_softcap: c.logit_softcap,
            recurrent_norm: c.recurrent.norm,
            rope: RopeParams {
                dim: rope.dim as u32,
                freq_base: rope.freq_base,
                sections: rope.sections.map(|s| s as u32),
                normal: rope.normal,
                yarn: rope.yarn.map(|y| y.device(rope.dim, rope.freq_base)),
            },
            attn_head_dim: c.attention.head_dim as u32,
            scratch,
            s,
            recurrent_at: survey.recurrent_at,
            attention_at: survey.attention_at,
            state,
            checkpoint,
            places,
            n_pages: pages,
            rec,
            has_deferred: false,
            outcomes: Vec::new(),
            generating: false,
            table_stride,
            max_slots,
            page_tab: vec![0; max_slots as usize * table_stride as usize],
            kv,
            ring_kv,
            ring_pool,
            rings: survey.rings,
            plan_config,
            plans: Vec::new(),
            plan_host: B::PinnedBuffer::new(device, plan_bytes as usize)?,
            plan_device: B::DeviceBuffer::new(device, plan_bytes)?,
            groups: Vec::new(),
            group_host: B::PinnedBuffer::new(device, group_bytes as usize)?,
            group_records: B::DeviceBuffer::new(device, group_bytes)?,
            group: 0,
            row_base: 0,
            status_host: B::PinnedBuffer::new(device, 16)?,
            status_pending: false,
            marks,
            push_rows: (PUSH_MAX_VALUES / d as u32).clamp(1, opts.max_rows).min(PUSH_MAX_ROWS),
            parcels: Vec::new(),
            normed: Normed::No,
            batched: std::cell::Cell::new(false),
            fp4: std::cell::Cell::new(false),
            lora_step: std::cell::Cell::new(None),
            lora_active: Vec::new(),
            page_bytes,
            mtp,
            inbound: None,
            dflash: crate::pipeline::dflash::Hooks::new(dflash),
            taps,
            dflash_table,
            graphs: StepGraphs::default(),
            // The pending write and the residual's buffer of several streams are the host's
            // state between the halves, which a recorded step would not move.
            use_graphs: opts.graphs && streams.is_none(),
            streams,
            dense_limit,
            indexer,
            progress,
            embedding_norm: c.embedding_norm,
            draft_trees: c.draft_trees(),
        })
    }

    // --- facts -------------------------------------------------------------

    /// Bytes of weights on the device, the MTP block's included: a draft block of the model's
    /// kind keeps its weights in a part of its own (`part/block.rs`).
    pub fn weight_bytes(&self) -> u64 {
        self.w.bytes() + self.mtp.as_ref().and_then(|m| m.block()).map_or(0, Part::weight_bytes)
    }

    /// How long the upload of the weights took.
    pub fn upload_time(&self) -> std::time::Duration {
        self.w.upload
    }

    /// Which matrices got which layout on this device, and what the choice
    /// took.
    pub fn layouts(&self) -> &LayoutReport {
        &self.w.layouts
    }

    /// What the DFlash drafter's load measured for the device layout, on the device that
    /// holds the drafter.
    pub fn dflash_layouts(&self) -> Option<crate::dflash::LayoutLoad> {
        self.dflash.get().map(|d| d.layouts().clone())
    }

    /// Whether the fused reads of the stream mixers take one launch or two on this device, per
    /// shape, as measured when the part was built (empty for one stream).
    pub fn mixer_read_choices(&self) -> Vec<(ares_gpu::MixerReadShape, ares_gpu::ReadChoice)> {
        use ares_gpu::MixerKernels as _;
        self.streams.as_ref().map_or_else(Vec::new, |s| s.kernels.read_choices())
    }

    /// The entries of one sequence's sliding-window ring in a layer: converted (or the only
    /// ones, for formats without a tile mean) and exact.
    pub fn ring_entries(&self) -> (u32, u32) {
        self.rings.map_or((0, 0), |rings| (rings.converted(), rings.exact()))
    }

    /// The layers in the sliding-window rings, with the bytes of a sequence's entries in each.
    fn ring_parts(&self) -> impl Iterator<Item = (&kv::Layer, (u64, u64))> {
        let layers = self.ring_kv.iter().flat_map(|group| group.layers());
        self.rings
            .into_iter()
            .flat_map(move |rings| layers.clone().map(move |l| (l, rings.sequence_bytes(&l.geo))))
    }

    /// Bytes of the sliding-window rings per sequence on this device.
    pub fn ring_bytes_per_slot(&self) -> u64 {
        self.ring_parts().map(|(_, (converted, exact))| converted + exact).sum()
    }

    /// Bytes of state per sequence on this device: the recurrent state, and the
    /// sliding-window rings where the model keeps any.
    pub fn state_bytes_per_slot(&self) -> u64 {
        self.state.slot_bytes() + self.ring_bytes_per_slot()
    }

    /// Attention layers of this device with a sliding window.
    pub fn sliding_layers(&self) -> usize {
        self.attention_at.iter().flatten().filter(|at| at.kv.window.is_some()).count()
    }

    /// Attention layers of this device whose sliding window keeps K and V in a ring.
    pub fn ringed_layers(&self) -> usize {
        self.attention_at.iter().flatten().filter(|at| at.kv.ring).count()
    }

    /// Bytes of scratch for a step of the most rows.
    pub fn scratch_bytes(&self) -> u64 {
        self.s.len
    }

    /// Bytes a draft window's kept inputs take.
    pub fn kept_bytes(&self) -> u64 {
        self.rec.kept_bytes()
    }

    /// Bytes of K and V per page (128 cells) on this device; for a draft block of the model's
    /// kind, what a page of the model's holds of the block's own (its K and V and keys).
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Bytes of exact K/V entries of the attention blocks (and their page
    /// table), when their formats have a tile mean, beside those of the
    /// sequences' rings.
    pub fn exact_bytes(&self) -> u64 {
        let slots = u64::from(self.max_slots);
        let own: u64 = self.ring_parts().map(|(_, (_, exact))| exact * slots).sum();
        let rings = self.ring_kv.as_ref().and_then(|rings| rings.exact_buffer());
        self.kv.bytes() + rings.map_or(0, |pool| pool.len() - own)
    }

    /// The exact slots of the attention blocks and of the MTP block: how many
    /// there are and how many hold a page now.
    pub fn exact_slots(&self) -> [(u32, u32); 2] {
        let mtp = self.mtp.as_ref().map_or((0, 0), |m| match &m.layer {
            mtp::Draft::Layer(layer) => layer.kv.slots(),
            mtp::Draft::Block(block) => block.kv.slots(),
        });
        [self.kv.slots(), mtp]
    }

    /// Logits per row this part produces: its slice of the vocabulary.
    pub fn logits_per_row(&self) -> u32 {
        self.w.head.as_ref().map_or(0, |h| h.n_out)
    }

    /// The number of blocks (slices of blocks) on this device.
    pub fn n_blocks(&self) -> usize {
        self.w.blocks.len()
    }

    /// The model's block index of block `i` of this part.
    pub fn layer_of(&self, i: usize) -> usize {
        self.w.blocks[i].layer
    }

    fn at(&self, offset: u64) -> DevicePtr {
        self.scratch.ptr().offset(offset)
    }

    /// Where the rows of the group being enqueued start in a buffer of the
    /// step's rows with `width` f32 values per row.
    pub(crate) fn rows(&self, offset: u64, width: u32) -> DevicePtr {
        self.at(offset + u64::from(self.row_base) * u64::from(width) * 4)
    }

    /// The scratch buffer, for reading results in tests.
    pub fn scratch(&self) -> &B::DeviceBuffer {
        &self.scratch
    }

    /// Offset of the residual stream in [`Part::scratch`].
    pub fn x_offset(&self) -> u64 {
        self.s.x
    }

    /// Offset of the logits in [`Part::scratch`].
    pub fn logits_offset(&self) -> u64 {
        self.s.logits
    }

    // --- page tables ---------------------------------------------------------

    /// Tells the part that entries `first..` of the table of `slot` are now
    /// `entries` (as the device copy will be when the step runs).
    pub fn update_table(
        &mut self,
        slot: u32,
        first: u32,
        entries: impl ExactSizeIterator<Item = u32>,
    ) -> Result<(), ModelError> {
        if slot >= self.max_slots || first as usize + entries.len() > self.table_stride as usize {
            return Err(invalid(format!(
                "table update of slot {slot} at {first} is outside {} slots of {} entries",
                self.max_slots, self.table_stride
            )));
        }
        let at = slot as usize * self.table_stride as usize + first as usize;
        let count = entries.len();
        for (dst, entry) in self.page_tab[at..].iter_mut().zip(entries) {
            *dst = entry;
        }
        self.kv.written(at, &self.page_tab[at..at + count]);
        // A draft block of the model's kind keeps the same table.
        if let Some(mtp::Draft::Block(block)) = self.mtp.as_mut().map(|m| &mut m.layer) {
            block.update_table(slot, first, self.page_tab[at..at + count].iter().copied())?;
        }
        Ok(())
    }

    // --- the step ------------------------------------------------------------------

    fn check(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let dims = env.dims;
        if dims.n_rows > self.opts.max_rows || dims.n_out > self.opts.logit_rows {
            return Err(invalid(format!(
                "a step of {} rows with {} logit rows; the model was opened for {} and {}",
                dims.n_rows, dims.n_out, self.opts.max_rows, self.opts.logit_rows
            )));
        }
        if env.tokens.len() != dims.n_rows as usize {
            return Err(invalid(format!(
                "{} tokens for the {} rows of the step",
                env.tokens.len(),
                dims.n_rows
            )));
        }
        let cells = u64::from(self.table_stride) * u64::from(ENTRY_CELLS);
        step::check_segments(env.segments, self.max_slots, cells, self.opts.kv)?;
        let deferred = env.segments.iter().any(|s| !s.direct);
        if deferred && dims.n_rows > self.opts.window_rows {
            return Err(invalid(format!(
                "a step of {} rows verifies drafts; the model keeps the inputs of {} rows",
                dims.n_rows, self.opts.window_rows
            )));
        }
        Ok(())
    }

    /// What must happen before the kernels of a step are enqueued: the result
    /// of the last step's checks, its profile, and the attention plans.
    fn begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.check(env)?;
        self.streams_begin();
        if self.has_deferred {
            return Err(invalid(
                "the draft windows of the last step were not committed before this step",
            ));
        }
        if std::mem::take(&mut self.status_pending) {
            let status = u32::from_le_bytes([
                self.status_host[0],
                self.status_host[1],
                self.status_host[2],
                self.status_host[3],
            ]);
            if status & GANG_STATUS_STUCK != 0 {
                return Err(invalid(
                    "a product of the last step waited in vain for the blocks that decode its \
                     weights (ares_cuda::GANG_STATUS_STUCK); its results are wrong",
                ));
            }
            if status != 0 {
                return Err(invalid(format!(
                    "the K/V writer reported status {status:#x} in the last step \
                     (1: a value that is not finite, 2: overflow)"
                )));
            }
        }
        self.flush_profile()?;
        if let Some(marks) = &mut self.marks {
            marks.begin();
        }
        self.generating = env.segments.iter().all(|s| !s.direct || s.n_rows == 1);
        // A step of a prompt that launches block by block says how far it has got.
        self.progress.arm(!self.generating && env.dims.n_rows > GRAPH_ROWS);
        self.prepare_kv(env)?;
        self.plan_groups(env)?;
        self.plan_step(env)?;
        self.mark(env.stream, Phase::Other)
    }

    /// The attention plans of the step's groups (or of the whole step) and the indexer's key
    /// rows, staged and sent with one copy in front of the step's kernels. A draft block of the
    /// model's kind (`part/block.rs`) launches several steps back to back without the host: its
    /// plans go one behind the other into the room, a ring.
    pub(super) fn plan_step(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.plans.clear();
        if !self.draft_trees && env.trees.iter().any(|&tree| tree) {
            return Err(invalid(
                "a draft tree in a model with sliding windows, which verifies chains only",
            ));
        }
        if let Some(index) = &mut self.indexer {
            index.listed.clear();
            index.put_keys(env.stream, env.segments, &self.page_tab)?;
        }
        let first = self.ring_start(env.stream)?;
        let mut planned = Planned { used: first, written: first };
        let whole =
            [Group { first_row: 0, dims: env.dims, segments: env.segments.to_vec(), record: 0 }];
        // (A copy: a group past the dense limit is planned by a method of the part.)
        let groups = if self.groups.is_empty() { whole.to_vec() } else { self.groups.clone() };
        for (g, group) in groups.iter().enumerate() {
            // A group with a row past the indexer's dense limit reads device-made lists.
            let last = group.segments.iter().map(|s| s.pos0 as u32 + s.n_rows).max().unwrap_or(0);
            if self.indexer.is_some() && self.dense_limit.is_some_and(|limit| last > limit) {
                if env.trees.iter().any(|&tree| tree) {
                    return Err(invalid(
                        "a draft tree row past the indexer's dense limit is verified as a chain",
                    ));
                }
                self.plan_lists(env.stream, g, group, last, &mut planned)?;
                continue;
            }
            // The K/V groups plan the rows: a prompt's together, a generated
            // row as the only row of a step.
            let plans = self.kv.plans(
                self.plan_config,
                group.dims.n_rows,
                &group.segments,
                env.trees,
                env.tree_parents,
                &self.page_tab,
                self.table_stride,
                self.s.attn_state_bytes,
            )?;
            let ring_plans = match &self.ring_kv {
                Some(ring) => ring.plans(
                    self.plan_config,
                    group.dims.n_rows,
                    &group.segments,
                    env.trees,
                    env.tree_parents,
                    &self.page_tab,
                    self.table_stride,
                    self.s.attn_state_bytes,
                )?,
                None => Vec::new(),
            };
            let plans = plans.into_iter().map(|(h, w, p)| (false, h, w, p));
            let ring_plans = ring_plans.into_iter().map(|(h, w, p)| (true, h, w, p));
            for (ring, heads, window, plan) in plans.chain(ring_plans) {
                // The plan goes to the device with the one copy below, which
                // the stream orders in front of the step's kernels; nothing
                // is allocated and the host does not wait.
                let at =
                    stage_plan::<B>(&mut self.plan_host, &mut planned, &plan).ok_or_else(|| {
                        invalid(format!(
                            "an attention plan of {} bytes ({heads} KV heads, a step of {} rows) \
                         does not fit the {} bytes kept for the plans of a step, {} of \
                         them taken",
                            plan.bytes(),
                            env.dims.n_rows,
                            self.plan_host.len(),
                            planned.used
                        ))
                    })?;
                // SAFETY: the copy below puts the plan's bytes at `at` of the
                // device's room before any launch of the step reads them, and
                // the room lives as long as the part.
                let buffers = unsafe { plan.on_device(self.plan_device.ptr().offset(at)) };
                self.plans.push((g, ring, heads, window, buffers));
            }
        }
        if planned.written > first {
            // SAFETY: both buffers hold the `planned` bytes (the plans were
            // written inside the pinned one), and the pinned one is not
            // written again before the next step, when this step has run (a ring's
            // bytes not before the device has passed them, `ring_start`).
            unsafe {
                env.stream.copy_from_host(
                    self.plan_device.ptr().offset(first as u64),
                    self.plan_host.as_ptr().add(first),
                    planned.written - first,
                )?;
            }
        }
        self.ring_end(planned.used);
        Ok(())
    }

    /// The plan of group `g` of the step, whose longest sequence reaches `last` cells, past the
    /// indexer's dense limit: its rows read device-made lists (`ares_gpu::Plan::listed`), which
    /// each attention block's selection writes into the plan and hands over (`part/index.rs`).
    /// The plan and the hand-overs go into the room for plans; the rows' tables are the step's
    /// copy, with the shadow rows of its draft windows.
    fn plan_lists(
        &mut self,
        stream: &B::Stream,
        g: usize,
        group: &Group,
        last: u32,
        planned: &mut Planned,
    ) -> Result<(), ModelError> {
        let index = self.indexer.as_ref().ok_or_else(|| invalid("no indexer"))?;
        let geo = self.attention_at.iter().flatten().map(|at| at.geo).next();
        let geo = geo.ok_or_else(|| invalid("an indexer without attention blocks"))?;
        if self.attention_at.iter().flatten().any(|at| at.geo.kv_heads != geo.kv_heads) {
            return Err(invalid("device-made lists for blocks of several numbers of KV heads"));
        }
        let stride = self.table_stride;
        let entries = self.kv.entries(&self.page_tab);
        let shadows = self.kv.shadows(&group.segments, &self.page_tab, stride);
        let n_rows = group.dims.n_rows;
        let rows = indexer::listed_rows(
            &group.segments,
            n_rows,
            entries,
            stride,
            &shadows,
            index.shadow_base(),
            self.plan_config.target_blocks(),
            geo.kv_heads,
        );
        let cap = index.indexer.list_cap();
        let (mut plan, hands) =
            <B::Plan as ares_gpu::Plan<B>>::listed(n_rows, &rows, geo.kv_heads, geo.q_per_kv, cap);
        // The rows of a wide step's prompts may read the cells they picked together.
        if n_rows > ares_gpu::MAX_BATCH {
            let prompts = indexer::prompt_rows(&group.segments);
            let slots = self.s.attn_state_bytes / geo.state_slot_bytes();
            plan.read_together(&geo, &self.plan_config, &prompts, slots);
        }
        let state = plan.state_bytes(&geo);
        if state > self.s.attn_state_bytes {
            return Err(invalid(format!(
                "a plan of device-made lists needs {state} bytes of partial states, {} are \
                 reserved (a step of {n_rows} rows)",
                self.s.attn_state_bytes
            )));
        }
        let room_bytes = self.plan_host.len();
        let room = |what: &str| {
            invalid(format!(
                "{what} of a step of {n_rows} rows does not fit the {room_bytes} bytes kept for \
                 the plans of a step"
            ))
        };
        // The hand-overs in front of the plan, which ends with the ranges the device writes.
        let hands = ListHandOver::to_bytes(&hands);
        planned
            .take(&mut self.plan_host, hands.len())
            .ok_or_else(|| room("the hand-overs of a plan"))?
            .copy_from_slice(&hands);
        let hands_at = planned.used - hands.len();
        let at = stage_plan::<B>(&mut self.plan_host, planned, &plan)
            .ok_or_else(|| room("a plan of device-made lists"))?;
        let base = self.plan_device.ptr().offset(at);
        let (items, ranges) = plan.list_arrays();
        // SAFETY: the copy at the end of `begin` puts the plan's bytes at `at` of the device's
        // room before any launch of the step reads them, and the room lives as long as the part.
        let buffers = unsafe { plan.on_device(base) };
        self.plans.push((g, false, geo.kv_heads, None, buffers));
        let listed = index::Listed {
            group: g,
            items: base.offset(items),
            ranges: base.offset(ranges),
            hands: self.plan_device.ptr().offset(hands_at as u64),
            max_blocks: (last / index.indexer.shape.block).max(1),
        };
        let index = self.indexer.as_mut().ok_or_else(|| invalid("no indexer"))?;
        let entries = self.kv.entries(&self.page_tab);
        index.put_tables(stream, &group.segments, entries, &self.page_tab, &shadows)?;
        index.listed.push(listed);
        Ok(())
    }

    /// The tables the step's rows read: the indexer's copy where the group being enqueued reads
    /// device-made lists, else the step's.
    pub(crate) fn step_tables(&self, env: &StepEnv<'_, B>) -> DevicePtr {
        match &self.indexer {
            Some(index) if index.listed.iter().any(|l| l.group == self.group) => index.tables(),
            _ => env.tables,
        }
    }

    /// Brings the exact K/V entries of the step up to date: tiles that left
    /// their sequence's newest cells are converted, the pages the rows write
    /// get exact slots, and the tables of the groups that have exact entries
    /// name them. The conversions are queued here, in front of the step's
    /// kernels.
    fn prepare_kv(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let reaches = kv::reaches(env.segments, env.replay, env.trees);
        let (kernels, status) = (self.attention.as_ref(), self.at(self.s.status));
        let (stream, tables, pages) = (env.stream, env.tables, env.pages);
        self.kv.prepare(kernels, stream, &reaches, &self.page_tab, tables, pages, status, true)?;
        if let (Some(group), Some(pool)) = (&mut self.ring_kv, &self.ring_pool) {
            group.prepare_rings(kernels, stream, &reaches, pool.ptr(), status)?;
        }
        self.prepare_mtp_kv(env, &reaches)
    }

    /// The MTP block's part of [`Part::prepare_kv`]: its exact entries and
    /// table for the cells the step's rows reach.
    fn prepare_mtp_kv(
        &mut self,
        env: &StepEnv<'_, B>,
        reaches: &[Reach],
    ) -> Result<(), ModelError> {
        let (kernels, status) = (self.attention.as_ref(), self.at(self.s.status));
        let (stream, tables, pages) = (env.stream, env.tables, env.pages);
        if let Some(m) = &mut self.mtp {
            // The MTP block attends a link at a time: no window reads its tiles.
            let (kv, page_tab) = m.kv_mut(&self.page_tab);
            kv.prepare(kernels, stream, reaches, page_tab, tables, pages, status, false)?;
        }
        Ok(())
    }

    /// A step that only drafts: the MTP block follows the last step, and
    /// makes the chains for the windows of [`Part::mtp_step`]; nothing of the
    /// model runs. The cells of links after the first are provisional; the
    /// step after the round that verifies the drafts writes them from the
    /// model's hidden states.
    pub fn enqueue_chains(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.check(env)?;
        if self.has_deferred {
            return Err(invalid(
                "the draft windows of the last step were not committed before this step",
            ));
        }
        self.mtp_follow(env.stream, env.tables, env.pages)?;
        let reaches = kv::reaches(env.segments, env.replay, env.trees);
        self.prepare_mtp_kv(env, &reaches)?;
        self.mtp_before(env, true)
    }

    /// The far pools of the part's attention blocks and of the draft block of the model's own
    /// kind it holds, when its options keep the K and V of some pages in host memory
    /// ([`Options::near_pages`]): booked and locked in `ram` as they come into use. The K/V
    /// groups read and write them from now on; whoever drives the part locks their pieces before
    /// a step names a far page (`blocks/far/pools.rs`). Empty when every page is in VRAM.
    pub fn open_far(&mut self, ram: &PinnedRam) -> Result<Vec<FarPool>, ModelError> {
        let mut pools = Vec::new();
        // At least page 0 is near: the tables name it everywhere until a driver writes them.
        let Some(near) = self.opts.near_of(self.n_pages) else { return Ok(pools) };
        let entries: Vec<u64> = (self.attention_at.iter().flatten())
            .filter(|at| !at.kv.ring)
            .map(|at| at.kv.geo.converted_entry_bytes())
            .collect();
        if !entries.is_empty() {
            let pool = FarPool::new(ram, self.device.host(), near, self.n_pages, &entries)?;
            self.kv.set_far(pool.layers())?;
            pools.push(pool);
        }
        // The draft block's own K and V, in a pool of its own.
        if let Some(block) = self.mtp.as_mut().and_then(|m| m.block_mut()) {
            pools.extend(block.open_far(ram)?);
        }
        Ok(pools)
    }

    /// Tells the part that the pool freed these pages, so it gives back what
    /// it kept for them.
    pub fn release_pages(&mut self, pages: impl IntoIterator<Item = u32> + Clone) {
        self.kv.release(pages.clone());
        if let Some(m) = &mut self.mtp {
            m.kv_mut(&self.page_tab).0.release(pages);
        }
    }

    /// Tells the part how the draft windows of the last step ended: for each,
    /// the slot, the first cell of its window and the rows of it that count.
    /// The cells of its sequence up to them are settled, and the MTP block
    /// follows those rows.
    pub fn commit_windows(&mut self, accepted: impl IntoIterator<Item = (u32, u32, u32)>) {
        let accepted: Vec<(u32, u32, u32)> = accepted.into_iter().collect();
        let settled: Vec<(u32, u32)> =
            accepted.iter().map(|&(slot, _, rows)| (slot, rows)).collect();
        self.kv.commit_windows(&settled, &self.page_tab);
        if let Some(rings) = &mut self.ring_kv {
            rings.commit_windows(&settled, &self.page_tab);
        }
        if let Some(m) = &mut self.mtp {
            let (kv, page_tab) = m.kv_mut(&self.page_tab);
            kv.commit_windows(&settled, page_tab);
        }
        // The caller names the cells of a window, not its rows in the step: the block finds
        // the outcome of a slot by the slot alone.
        self.outcomes = accepted
            .into_iter()
            .map(|(slot, position, rows)| WindowEnd {
                slot,
                row0: None,
                rows,
                position,
                path: Vec::new(),
            })
            .collect();
    }

    /// The windows of the step before as the runtime's commit names them, each as (slot, its
    /// first row in that step, rows that count, its first cell, the rows of its accepted path
    /// for a tree, none for a chain): their accepted paths commit their K and V at the
    /// canonical cells, and the MTP block follows them.
    pub fn commit_tree_windows(
        &mut self,
        commits: impl IntoIterator<Item = (u32, u32, u32, u32, Vec<u32>)>,
    ) {
        self.outcomes = commits
            .into_iter()
            .map(|(slot, row0, rows, position, path)| WindowEnd {
                slot,
                row0: Some(row0),
                rows,
                position,
                path,
            })
            .collect();
    }

    /// Appends the accepted paths of trees at their canonical K and V cells.
    pub fn commit_tree_kv(
        &mut self,
        stream: &B::Stream,
        windows: &[kv::TreeCommit],
        tables: DevicePtr,
        pages: DevicePtr,
    ) -> Result<(), ModelError> {
        if !self.kv.has_tree() {
            return Ok(());
        }
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        // SAFETY: the caller's; the kept tree rows are the step before's and the
        // tables now hold its entries.
        unsafe {
            self.kv.commit_tree_kv(&kernels, stream, windows, tables, pages, self.at(self.s.status))
        }
    }

    /// Cuts a step into groups of rows, which a layer split hands over one by
    /// one and a tensor split sums one by one, and enqueues the upload of
    /// their records. A step that verifies drafts, or a short one, stays
    /// whole.
    fn plan_groups(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.groups.clear();
        let n = env.dims.n_rows;
        let Some(per) = group_rows(self.split, self.opts.pipeline_rows, n) else {
            return Ok(());
        };
        if env.segments.iter().any(|s| !s.direct) {
            return Ok(());
        }
        let mut at = 0u64;
        let mut first = 0;
        while first < env.dims.n_rows {
            let end = (first + per).min(env.dims.n_rows);
            // The parts of the step's segments inside the group, with rows
            // counted from the group's first.
            let segments: Vec<Segment> = env
                .segments
                .iter()
                .filter_map(|s| {
                    let (a, b) = (s.row0.max(first), (s.row0 + s.n_rows).min(end));
                    (a < b).then(|| Segment {
                        row0: a - first,
                        n_rows: b - a,
                        slot: s.slot,
                        pos0: s.pos0 + (a - s.row0) as i32,
                        direct: true,
                    })
                })
                .collect();
            // The rows' rotary positions, where they are not their cells.
            let rotary =
                (!self.rotary.is_empty()).then(|| &self.rotary[first as usize..end as usize]);
            let record = ares_cuda::StepRecord::new(
                &segments,
                &vec![0; (end - first) as usize],
                rotary,
                &[],
            )?;
            let bytes = record.as_bytes();
            if at as usize + bytes.len() > self.group_host.len() {
                return Err(invalid("the records of the step's groups do not fit their buffer"));
            }
            // SAFETY: the range is inside the pinned buffer (checked above),
            // which no copy reads now: the last step has run.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.group_host.as_mut_ptr().add(at as usize),
                    bytes.len(),
                );
            }
            self.groups.push(Group { first_row: first, dims: record.dims(), segments, record: at });
            at = (at + bytes.len() as u64).next_multiple_of(64);
            first = end;
        }
        // SAFETY: both buffers hold `at` bytes; the pinned one stays unchanged
        // until the step has run.
        unsafe {
            env.stream.copy_from_host(
                self.group_records.ptr(),
                self.group_host.as_ptr(),
                at as usize,
            )?;
        }
        Ok(())
    }

    /// Clears the recurrent state of the slots in which a sequence starts.
    fn start_sequences(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.state.clear_starting(env.stream, env.segments)
    }

    /// Enqueues one step: the embedding (or the hand-over from the device
    /// before), this device's blocks, and the head or the hand-over to the
    /// next device. Returns where the logits of the wanted rows will be.
    pub fn enqueue(&mut self, env: &StepEnv<'_, B>) -> Result<Option<Logits>, ModelError> {
        // The MTP block follows the last step before anything of this one
        // converts the tiles it writes.
        self.mtp_follow(env.stream, env.tables, env.pages)?;
        self.begin(env)?;
        self.dflash_begin(env)?;
        self.start_sequences(env)?;
        self.stage_embedding(env)?;
        // The MTP block's newest cells and chains come first: the rows that
        // verify drafts read them from the step record.
        self.mtp_before(env, false)?;
        if self.split == Split::Tensor {
            self.enqueue_tensor(env)?;
        } else if self.groups.is_empty() {
            self.enqueue_input(env)?;
            self.enqueue_blocks(env, |part, i| part.enqueue_block(env, i))?;
            self.enqueue_handover(env)?;
        } else {
            // The first device embeds the whole step; every device then takes
            // the step group by group, so that the next device has a group to
            // work on while this one computes the following.
            if self.index == 0 {
                self.enqueue_input(env)?;
            } else {
                self.enqueue_rope(env)?;
            }
            let groups = std::mem::take(&mut self.groups);
            let mut result = Ok(());
            for (g, group) in groups.iter().enumerate() {
                let group_env = StepEnv {
                    trees: env.trees,
                    tree_parents: &[],
                    stream: env.stream,
                    step: self.group_records.ptr().offset(group.record),
                    dims: group.dims,
                    tokens: &env.tokens[group.first_row as usize..][..group.dims.n_rows as usize],
                    segments: &group.segments,
                    tables: env.tables,
                    pages: env.pages,
                    exchange: env.exchange,
                    replay: env.replay,
                };
                (self.group, self.row_base) = (g, group.first_row);
                result = self.enqueue_group(&group_env);
                if result.is_err() {
                    break;
                }
            }
            (self.group, self.row_base) = (0, 0);
            self.groups = groups;
            result?;
        }
        let logits = self.enqueue_head(env)?;
        self.mtp_after(env)?;
        self.dflash_inject(env)?;
        self.finish(env)?;
        Ok(logits)
    }

    /// One group of a step under a layer split: its rows from the device
    /// before, this device's blocks, its rows to the device after.
    fn enqueue_group(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        // Every group's rows start in `x`: the first device embedded the whole step there, the
        // others receive each group there.
        self.streams_begin();
        if self.index > 0 {
            self.enqueue_receive(env)?;
        }
        for i in 0..self.w.blocks.len() {
            self.enqueue_block(env, i)?;
            self.progress.mark(env.stream)?;
        }
        // The next group's rows start from the residual alone: the write of this group's last
        // half goes into its rows now.
        if self.streams.is_some() {
            self.streams_hand_over(env)?;
        }
        self.enqueue_handover(env)
    }

    /// Takes the rows of the step (or group) from the device before.
    fn enqueue_receive(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.receive_residual(env)?;
        self.streams_received();
        self.mark(env.stream, Phase::Exchange)
    }

    /// Hands the rows of the step (or group) to the device after, under a
    /// layer split.
    fn enqueue_handover(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.split == Split::Layer && self.index + 1 < self.n_devices {
            let (residual, width) = match self.streams.is_some() {
                true => (self.streams_hand_over(env)?, self.residual_width()),
                false => (self.rows(self.s.x, self.d), self.d),
            };
            self.send_residual(env, residual, width)?;
            self.mark(env.stream, Phase::Exchange)?;
        }
        Ok(())
    }

    /// Enqueues the commit of the deferred segments of the last step:
    /// `step` is a record with those segments and their accepted rows.
    pub fn enqueue_commit(
        &mut self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        trees: bool,
        pages: DevicePtr,
    ) -> Result<(), ModelError> {
        if !std::mem::take(&mut self.has_deferred) {
            return Err(invalid("there is no draft window to commit"));
        }
        for (block, at) in self.w.blocks.iter().zip(&self.recurrent_at) {
            let (MixerW::Recurrent(r), Some(at)) = (&block.mixer, at) else { continue };
            // (A part without recurrent blocks keeps no inputs and has
            // nothing to commit here.)
            // SAFETY: the kept buffers hold the inputs of the last step's
            // rows (it had at most `window_rows` rows), the state arena every
            // slot the record names; all on this device.
            unsafe {
                self.rec.commit(
                    &self.layers,
                    stream,
                    step,
                    dims,
                    at,
                    r.qkv.is_apart(),
                    self.w.at(r.dt_bias),
                    self.w.at(r.ssm_a),
                    self.state.ptr(),
                    self.state.slot_bytes(),
                )?;
            }
        }
        // SAFETY: nothing of the next step was enqueued yet: the kept keys, the plan and the
        // rotary rows are the last step's.
        unsafe { self.commit_index(stream, step, dims, trees, pages) }
    }

    /// The first stage of [`Part::enqueue`], for tests that drive a block
    /// alone: checks and plans.
    pub fn enqueue_begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.begin(env)
    }

    /// The last stage of [`Part::enqueue`].
    pub fn enqueue_finish(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.finish(env)
    }

    fn finish(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        // The writers of K and V report there, and the products of wide steps.
        if self.attention.is_some() || env.dims.n_rows >= GANG_MIN_ROWS {
            // SAFETY: the pinned word lives as long as the part and is read
            // only after the step has run.
            unsafe {
                env.stream.copy_to_host(
                    self.status_host.as_mut_ptr(),
                    self.at(self.s.status),
                    4,
                )?;
            }
            self.status_pending = true;
        }
        self.has_deferred = env.segments.iter().any(|s| !s.direct);
        self.mark(env.stream, Phase::Other)
    }

    /// Copies the rows of the embedding table that the step's tokens need to
    /// the stage and enqueues their upload, beside the step record. The
    /// copy of the step before has run: a step ends before the next one is
    /// enqueued. A part that does not embed, or keeps the whole table, has
    /// nothing to stage.
    pub(super) fn stage_embedding(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let Some(host) = &mut self.embed else { return Ok(()) };
        if env.tokens.is_empty() {
            return Ok(());
        }
        // SAFETY: the stage of the scratch holds a row of the table's form for
        // every row of the largest step.
        unsafe { host.upload::<B>(env.stream, self.scratch.ptr().offset(self.s.stage), env.tokens) }
    }

    /// Where the gather finds the rows of the embedding: the rows this part
    /// keeps, and the staged rows of the step when the host stages any.
    fn embed_rows(&self) -> Result<EmbedRows, ModelError> {
        let staged = self.embed.as_ref().map_or(DevicePtr::NULL, |_| self.at(self.s.stage));
        self.w.embed_rows(staged).ok_or_else(|| invalid("this part does not embed the tokens"))
    }

    /// Rows of the next step whose values another source computed: row `r`
    /// of the step takes the `d` f32 at the address over its gathered row
    /// (the image tower's rows at an image's positions). The addresses stay
    /// valid until the step has run.
    pub fn splice_rows(&mut self, rows: Vec<rows::Splice>) {
        self.spliced = rows;
    }

    /// The model's width: the values of a row of the residual stream.
    pub fn width(&self) -> u32 {
        self.d
    }

    /// The rotary positions of the next step's rows, a set of four per row, or
    /// none when every row is at its cell (`(p, p, p, 0)` for cell `p`).
    pub fn set_rotary(&mut self, rotary: Vec<[i32; 4]>) {
        self.rotary = rotary;
    }

    /// The LoRA scales of the next step: the device pointer to the per-row scales and the
    /// number of adapters each row has, or `None` for no LoRA on this step.
    pub fn set_lora_step(&mut self, lora: Option<(DevicePtr, u32)>, active: Vec<bool>) {
        self.lora_step.set(lora);
        self.lora_active = if lora.is_some() { active } else { Vec::new() };
    }

    /// Which `(adapter, tensor)` pairs the part's device bound.
    pub(crate) fn lora_bound_pairs(&self) -> &[(u32, String)] {
        &self.w.lora_bound
    }

    /// Whether the adapter group `id` has any adapter active on this step.
    pub(crate) fn lora_group_active(&self, id: u32) -> bool {
        let Some(group) = self.w.lora_groups.get(id as usize) else { return false };
        group
            .entries
            .iter()
            .any(|e| self.lora_active.get(e.adapter as usize).copied().unwrap_or(false))
    }

    /// The rotary positions of the step's rows, as [`Part::set_rotary`] gave them.
    pub(super) fn rotary_of_step(&self) -> Vec<[i32; 4]> {
        self.rotary.clone()
    }

    /// What the embedding takes on this part and where it lies.
    pub fn embedding_report(&self) -> EmbeddingReport {
        let Some(e) = &self.w.embedding else { return EmbeddingReport::default() };
        let kept = e.kept;
        EmbeddingReport {
            embeds: e.embeds,
            table_bytes: e.table.bytes(),
            host_bytes: self.embed.as_ref().map_or(0, |s| s.locked() + s.table().locked()),
            kept_rows: kept.map_or(0, |k| k.rows.n_out),
            kept_bytes: kept.filter(|k| !k.shared_with_head).map_or(0, |k| k.rows.bytes()),
            shared_with_head: kept.is_some_and(|k| k.shared_with_head),
            staged_bytes: self
                .embed
                .as_ref()
                .map_or(0, |host| u64::from(self.opts.max_rows) * host.row_bytes() as u64),
        }
    }

    fn enqueue_input(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        // With several streams the embedding goes into every stream, from `xn`.
        let x = self.at(if self.streams.is_some() { self.s.xn } else { self.s.x });
        if self.w.embedding.is_some_and(|e| e.embeds) {
            let source = self.embed_rows()?;
            // SAFETY: the kept rows are in the arena, the staged rows in the
            // scratch, `x` holds the step's rows; the spliced rows are the
            // caller's.
            unsafe {
                self.layers.embed_gather(stream, env.step, dims, &source, x)?;
                self.lora_embed(stream, env.step, x, dims.n_rows)?;
                rows::splice(stream, x, self.d, &std::mem::take(&mut self.spliced))?;
            }
            self.norm_embedding(env, x)?;
            if self.streams.is_some() {
                self.embed_into_streams(env)?;
            }
            self.mark(stream, Phase::Layers)?;
        }
        if self.split == Split::Layer && self.index > 0 {
            self.enqueue_receive(env)?;
        }
        self.enqueue_rope(env)
    }

    /// Enqueues the rotary table of the step's rows, which every attention
    /// block of the step reads. [`Part::enqueue`] does this with the input.
    pub fn enqueue_rope(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        if self.attention.is_some() {
            // SAFETY: the table buffer holds a row of pairs per step row.
            unsafe {
                self.layers.rope_table(
                    env.stream,
                    env.step,
                    env.dims,
                    self.at(self.s.rope),
                    self.rope,
                )?;
            }
            self.mark(env.stream, Phase::Attention)?;
        }
        Ok(())
    }

    fn enqueue_head(&mut self, env: &StepEnv<'_, B>) -> Result<Option<Logits>, ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        let Some(head) = self.w.head.clone() else { return Ok(None) };
        if dims.n_out == 0 {
            return Ok(None);
        }
        let (picked, logits) = (self.at(self.s.picked), self.at(self.s.logits));
        let parts: Vec<&Mat> = head.parts.iter().collect();
        // The wanted rows into `picked`.
        match self.streams.is_some() {
            true => self.stream_head(env)?,
            false => self.normed_head(env)?,
        }
        // SAFETY: `picked` holds `logit_rows` rows of `d` values, `logits`
        // as many rows of this device's slice of the vocabulary and, for a
        // head in parts, `logit_parts` the same; `n_out` is at most
        // `logit_rows` (checked in `check`).
        unsafe {
            self.prepare(stream, picked, self.d, dims.n_out, &parts, Prepared::default())?;
            match (parts.as_slice(), dims.n_out) {
                ([whole], n) => self.product_picked(stream, whole, picked, n, logits, env.step)?,
                // One row: every part writes its columns where they belong.
                (parts, 1) => {
                    let mut at = 0u64;
                    for part in parts {
                        self.product_picked(
                            stream,
                            part,
                            picked,
                            1,
                            logits.offset(at * 4),
                            env.step,
                        )?;
                        at += u64::from(part.n_out);
                    }
                }
                // Several rows: a part's rows lie as far apart as it is wide,
                // so they are computed aside and put in their place.
                (parts, n) => {
                    let (mut aside, mut at) = (self.at(self.s.logit_parts), 0u32);
                    for part in parts {
                        self.product_picked(stream, part, picked, n, aside, env.step)?;
                        self.layers
                            .place_rows(stream, aside, logits, n, part.n_out, head.n_out, at)?;
                        aside = aside.offset(u64::from(n) * u64::from(part.n_out) * 4);
                        at += part.n_out;
                    }
                }
            }
        }
        self.mark(stream, Phase::Weights)?;
        self.transform_logits(stream, logits, dims.n_out, head.n_out)?;
        Ok(Some(Logits { ptr: logits, stride: head.n_out, first_token: head.first_token }))
    }

    /// Enqueues every block of the step with `block`: for a step of few rows (at most
    /// [`GRAPH_ROWS`]) in pieces recorded as CUDA graphs (`blocks/graphs.rs`), otherwise
    /// launch by launch. The profile's marks are events the
    /// host reads, which a graph does not record: a part that keeps a profile launches.
    pub(super) fn enqueue_blocks(
        &mut self,
        env: &StepEnv<'_, B>,
        mut block: impl FnMut(&mut Self, usize) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let n_blocks = self.w.blocks.len();
        let rows = env.dims.n_rows;
        // CUDA graphs are CUDA's: a part on another backend launches.
        let cuda = B::cuda_stream(env.stream);
        let Some(stream) = cuda.filter(|_| {
            self.use_graphs && !self.graphs.failed && self.marks.is_none() && rows <= GRAPH_ROWS
        }) else {
            return (0..n_blocks).try_for_each(|i| {
                block(self, i)?;
                self.progress.mark(env.stream)
            });
        };
        let mut step_graphs = std::mem::take(&mut self.graphs);
        let result = graphs::pieces(n_blocks).into_iter().try_for_each(|piece| {
            step_graphs.run(
                stream,
                piece.start,
                self,
                |part| piece.clone().try_for_each(|i| block(part, i)),
                || Ok(()),
            )
        });
        self.graphs = step_graphs;
        result
    }

    /// Waits for `end`, behind everything of the step, saying how far a step of a prompt has
    /// got in `share` as it goes (`part/progress.rs`).
    pub fn wait_sharing(&self, end: &B::Event, share: &AtomicU32) -> Result<(), ModelError> {
        self.progress.wait(end, share)
    }

    /// The marks the last step recorded behind its blocks, which its wait goes through.
    pub fn progress_marks(&self) -> usize {
        self.progress.used()
    }

    /// Whether steps of few rows run their blocks as CUDA graphs (`Part::enqueue_blocks`):
    /// on unless a test compares them with the launches.
    pub fn set_graphs(&mut self, on: bool) {
        self.use_graphs = on;
    }

    /// How many pieces of steps ran as graphs, and how many of them needed an instance of
    /// their own.
    pub fn graph_counts(&self) -> GraphCounts {
        self.graphs.counts
    }

    // --- access for tests ------------------------------------------------------------

    /// Where block `i` of this part keeps the convolution windows and the
    /// delta-rule matrices of `slot`, as offsets and lengths in bytes of
    /// [`Part::state`]; `None` for a block that is not recurrent here.
    pub fn recurrent_state_at(&self, i: usize, slot: u32) -> Option<[(u64, u64); 2]> {
        let (MixerW::Recurrent(r), Some(at)) = (&self.w.blocks[i].mixer, self.recurrent_at[i])
        else {
            return None;
        };
        let base = u64::from(slot) * self.state.slot_bytes();
        Some([
            (base + at.conv, r.shape.conv_state_len() * 4),
            (base + at.delta, r.shape.delta_state_len() * self.opts.state.bytes()),
        ])
    }

    /// The arena of recurrent state.
    pub fn state(&self) -> &B::DeviceBuffer {
        self.state.buffer()
    }

    /// The bytes of `slot`'s state on the device: its arena slot followed by its
    /// sliding-window rings, layer by layer.
    pub fn read_slot_state(&self, slot: u32) -> Result<Vec<u8>, ModelError> {
        self.state.check(slot)?;
        let slot_bytes = self.state.slot_bytes();
        let mut out = Vec::with_capacity(self.state_bytes_per_slot() as usize);
        if slot_bytes > 0 {
            let mut arena = vec![0u8; slot_bytes as usize];
            self.state.buffer().read(u64::from(slot) * slot_bytes, &mut arena)?;
            out.extend_from_slice(&arena);
        }
        let mut read = |pool: Option<&B::DeviceBuffer>, at: u64, bytes: u64| {
            let mut entries = vec![0u8; bytes as usize];
            if let Some(pool) = pool.filter(|_| bytes > 0) {
                pool.read(at + u64::from(slot) * bytes, &mut entries)?;
            }
            out.extend_from_slice(&entries);
            Ok::<_, ModelError>(())
        };
        for (layer, (converted, exact)) in self.ring_parts() {
            read(self.ring_pool.as_ref(), layer.pool, converted)?;
            read(self.ring_kv.as_ref().and_then(|g| g.exact_buffer()), layer.exact, exact)?;
        }
        Ok(out)
    }

    /// Where attention block `i` keeps tile `tile` of the sequence in `slot`,
    /// by the table of the last step; `None` for a block that is not
    /// attention here.
    pub fn kv_place(&self, i: usize, slot: u32, tile: u32) -> Option<KvPlace> {
        let at = self.attention_at.get(i).copied().flatten()?;
        let entry = self.kv.entries(&self.page_tab)[(slot * self.table_stride + tile) as usize];
        let (converted, index) = (entry & PAGE_ENTRY != 0, u64::from(entry & !PAGE_ENTRY));
        let offset = if converted {
            at.pool + index * at.geo.converted_entry_bytes()
        } else {
            at.exact + index * at.geo.exact_entry_bytes()
        };
        Some(KvPlace { geo: at.geo, converted, offset })
    }

    /// The pool of exact K/V entries of the attention blocks, when their
    /// formats have a tile mean.
    pub fn exact_kv(&self) -> Option<&B::DeviceBuffer> {
        self.kv.exact_buffer()
    }

    /// Writes K and V rows of `n` consecutive cells from cell `pos0` of the
    /// sequence in `slot` into the pool of block `i`, as a step does:
    /// `k` and `v` are `[cell][kv head][head_dim]` f32 on the device. Waits
    /// for the device.
    #[allow(clippy::too_many_arguments)]
    pub fn write_kv(
        &mut self,
        stream: &B::Stream,
        tables: DevicePtr,
        pages: DevicePtr,
        i: usize,
        slot: u32,
        pos0: u32,
        n: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError> {
        let at = self.attention_at[i].ok_or_else(|| invalid("not an attention block"))?;
        if self.kv.has_exact() {
            return Err(invalid("write_kv is for K/V formats without a tile mean"));
        }
        let kernels = self.attention.clone().ok_or_else(|| invalid("attention kernels"))?;
        let table = slot * self.table_stride;
        let need = (pos0 + n).div_ceil(ENTRY_CELLS) as usize;
        let mut planner = B::Planner::new(at.geo, self.plan_config, n);
        planner.dense(table, &self.page_tab[table as usize..table as usize + need], 0, n, pos0);
        let plan = planner.finish().upload(&self.device)?;
        // SAFETY: the caller's buffers hold `n` rows of the block's KV heads;
        // tables and pool as in `attend`.
        unsafe {
            kernels.append(
                stream,
                &at.geo,
                plan.rows(),
                n,
                k,
                v,
                tables,
                DevicePtr::NULL,
                pages.offset(at.pool),
                DevicePtr::NULL,
                DevicePtr::NULL,
                self.at(self.s.status),
            )?;
        }
        stream.synchronize()?;
        Ok(())
    }
}

/// The residual of several streams of a part of shape `c` (`part/streams.rs`), or `None` for
/// one stream: refused by name where it is not built yet (a drafter) and where the device
/// cannot read the model's mixers fused.
fn streams_of<B: Gpu>(
    c: &Shape,
    w: &DeviceWeights<B>,
    drafter: bool,
    device: &B::Device,
) -> Result<Option<streams::Streams<B>>, ModelError> {
    use ares_gpu::MixerKernels as _;
    if c.n_stream <= 1 {
        return Ok(None);
    }
    if drafter {
        return Err(invalid(
            "a model of several residual streams drafts with DFlash in the dense pipeline only \
             once DFlash reads the streams",
        ));
    }
    let mixer = crate::blocks::mixer::Mixer {
        hc: c.n_stream as u32,
        n: c.n_embd as u32,
        rank: c.stream_mix.rank() as u32,
        eps: c.rms_eps,
    };
    let kernels = B::MixerKernels::load(device)?;
    let streams = w.streams.as_ref().ok_or_else(|| invalid("no stream mixers"))?;
    let types: Vec<ares_core::GgmlType> = streams
        .blocks
        .iter()
        .flatten()
        .chain(&streams.head)
        .flat_map(|m| [Some(m.down.ty), Some(m.up.ty), m.inject.map(|i| i.ty)])
        .flatten()
        .collect();
    // A device without the fused read for these mixers, or a mixer matrix adapted by LoRA
    // (whose delta the chain of separate products adds), reads through the chain of separate
    // kernels (`part/streams.rs`).
    let lora_mixers = streams.blocks.iter().flatten().chain(&streams.head).any(|m| {
        m.down.lora != crate::pipeline::weights::NO_LORA
            || m.up.lora != crate::pipeline::weights::NO_LORA
            || m.inject.is_some_and(|i| i.lora != crate::pipeline::weights::NO_LORA)
    });
    let fused = !lora_mixers && kernels.reads_fused(mixer.hc, mixer.n, mixer.rank, &types);
    if fused {
        // How each shape's fused read is fastest on this device: in one launch, in two, or on
        // the tensor cores where f16 holds the weights of all its mixers; a probe that fails
        // leaves the shape on the two launches.
        let mut shapes: Vec<(ares_gpu::MixerReadShape, bool)> = Vec::new();
        for m in streams.blocks.iter().flatten().chain(&streams.head) {
            let f16 = [Some(&m.down), m.inject.as_ref(), Some(&m.up)]
                .into_iter()
                .flatten()
                .all(|m| m.range.path(Some(ares_gpu::PrefillPath::F16)).is_some());
            let shape = ares_gpu::MixerReadShape {
                hc: mixer.hc,
                n: mixer.n,
                rank: mixer.rank,
                down: m.down.ty,
                inject: m.inject.map(|i| i.ty),
                up: m.up.ty,
            };
            match shapes.iter_mut().find(|(s, _)| *s == shape) {
                Some((_, all)) => *all &= f16,
                None => shapes.push((shape, f16)),
            }
        }
        for (shape, f16) in &shapes {
            let _ = kernels.measure_read(shape, *f16);
        }
    }
    Ok(Some(streams::Streams::new(mixer, kernels, fused)))
}
