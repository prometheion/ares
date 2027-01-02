//! What an architecture implements to run in the step loop.
//!
//! The runtime knows steps, rows, devices and streams; it does not know what
//! a layer is. A model tells the runtime a few facts about itself (its
//! vocabulary, how it is spread over devices, what the host must supply per
//! row) and then, on each device's thread, enqueues the kernels of one step
//! for a batch of rows. [`SyntheticModel`](crate::SyntheticModel) is the one
//! implementation today, built from kernels that exist; the first real
//! architecture replaces it without touching the step loop.

use ares_api::{ChatFormat, EngineError, ModelCard, Prompt};
use ares_core::Ledger;
use ares_gpu::{Cuda, DevicePtr, Event as _, Gpu, Vulkan};
use ares_sampler::SampleParams;
use ares_state::{Boundary, PageLayout};

use crate::exec::Pick;
use crate::image::{ImageInput, ImageSpan};
use crate::links::Links;
use crate::ram::PinnedRam;
use crate::record::RecordView;

/// How a model is spread over the devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// One device holds everything.
    Single,
    /// Every layer is on every device, each holding a slice; the devices sum
    /// their partial results twice per layer. All devices work on the same
    /// rows at the same time.
    Tensor,
    /// Each device holds a range of layers and hands the activations to the
    /// next at the boundary. The rows of a step flow through as a pipeline.
    Layer,
    /// Every layer is on every device, which exchange what they need among
    /// themselves, in memory they write to each other directly, ordered by
    /// the model's own kernels. The runtime builds no path between them, and
    /// the picks are made on the one device that holds the output head.
    Shared,
}

/// The sizes of the paths between devices that a model needs, so the runtime
/// can build them: the biggest sum (tensor split) and the ring of a hand-over
/// (layer split).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkSpec {
    /// The most f32 values one sum across devices takes.
    pub sum_values: u32,
    /// Parcels in flight on each hand-over between neighbouring devices. At
    /// least the number of groups of rows a step can be cut into.
    pub lane_slots: u32,
    /// The most f32 values one parcel takes.
    pub lane_values: u32,
}

/// What the host condenses of a sequence's tokens into the one number per row
/// that the step record carries (its *context*).
///
/// This exists because the synthetic model has no attention kernel to read
/// the sequence's earlier tokens: instead, the row's context selects a row of
/// a table that is added to the token's embedding. A model with attention
/// leaves it unused.
///
/// Two settings decide how repetitive the model's text is, which in turn
/// decides how well n-gram drafts do:
///
/// - `window`: the context is a function of the last `window` tokens (0: of
///   all tokens). A short window makes the text fall into a loop quickly,
///   because the next token is then a function of a small state.
/// - `epoch`: the function changes every `epoch` positions. In a loop, a draft
///   copied from earlier text is right until the epoch changes, and wrong
///   after it, so drafts are accepted and rejected both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSpec {
    /// How many tokens the context reads, or 0 for all of them.
    pub window: u32,
    /// Positions per epoch, or 0 for one epoch.
    pub epoch: u32,
    /// The number of distinct contexts.
    pub buckets: u32,
}

/// The state before the first token.
const CONTEXT_SEED: u32 = 0x9e37_79b9;

fn mix(a: u32, b: u32) -> u32 {
    let mut h = u64::from(a) << 32 | u64::from(b);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h as u32
}

impl ContextSpec {
    /// A model that needs no context from the host.
    pub const NONE: ContextSpec = ContextSpec { window: 1, epoch: 0, buckets: 1 };

    /// The state of the token that ends `tail`, from the state of the token
    /// before it. `tail` holds the tokens up to and including this one; at
    /// least the last `window` of them (all of them for `window == 0` is not
    /// needed: the previous state stands for them).
    pub fn advance(&self, previous: u32, tail: &[u32]) -> u32 {
        let last = *tail.last().expect("a row has a token");
        if self.window == 0 {
            return mix(previous, last);
        }
        let from = tail.len().saturating_sub(self.window as usize);
        tail[from..].iter().fold(CONTEXT_SEED, |state, token| mix(state, *token))
    }

    /// The state before any token, for [`ContextSpec::advance`].
    pub fn start(&self) -> u32 {
        CONTEXT_SEED
    }

    /// The number the record carries for a row at `position` whose state is
    /// `state`.
    pub fn reduce(&self, state: u32, position: u32) -> u32 {
        let state = match position.checked_div(self.epoch) {
            Some(epoch) => mix(state, epoch),
            None => state,
        };
        state % self.buckets.max(1)
    }
}

/// The kinds of drafter a model runs on its devices, besides the runtime's own
/// n-gram drafter. A model lists them ([`Model::drafters`]); what the
/// conductor needs of one is its kind and the most drafts it makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrafterKind {
    /// `mtp`: one more layer of the model's own kind (multi-token
    /// prediction), from the model file or a file of its own: a chain of
    /// links, each of which costs device time, and which can end early by its
    /// probabilities.
    Mtp,
    /// `dflash`: a block drafter from a file of its own that reads taps of
    /// the model (DFlash2): one pass makes every draft of a window, so a draft more
    /// costs no device time once the pass runs.
    Dflash,
}

impl DrafterKind {
    /// The name the statistics and the logs use.
    pub fn name(self) -> &'static str {
        match self {
            DrafterKind::Mtp => "mtp",
            DrafterKind::Dflash => "dflash",
        }
    }

    /// Whether a chain of this drafter ends by the bars of its links: a
    /// drafter that makes its links one after the other can stop where the
    /// next would not pay; one pass makes all of a window's drafts at once.
    pub fn ends_chains_by_bars(self) -> bool {
        match self {
            DrafterKind::Mtp => true,
            DrafterKind::Dflash => false,
        }
    }

    /// Where the statistics count the drafts of this kind
    /// ([`Counters::drafts_tested_at`](crate::Counters)): the n-gram drafter is 0.
    pub fn source(self) -> usize {
        match self {
            DrafterKind::Mtp => 1,
            DrafterKind::Dflash => 2,
        }
    }
}

/// A drafter a model runs on its devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafter {
    pub kind: DrafterKind,
    /// The most drafts it makes per sequence and step.
    pub drafts: u32,
}

/// Why a model's part of a step could not be built or enqueued.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Gpu(#[from] ares_gpu::Error),
    #[error(transparent)]
    Memory(#[from] ares_core::LedgerError),
    /// The configuration cannot be built on these devices.
    #[error("{0}")]
    Invalid(String),
    /// A device thread of the same step failed, so the exchange this one
    /// waited for will not happen.
    #[error("another device failed in the same step")]
    Aborted,
    /// The devices have no room for what is asked of them (a placement whose
    /// share does not fit its budget): next to other models, unloading one
    /// may make it.
    #[error("{0}")]
    NoRoom(String),
    /// A check found one sequence's state wrong: the slot it names, and why.
    /// The part that made the check goes on with the step and reports it
    /// ([`DeviceModel::sequence_faults`]); one that returns it fails the step,
    /// which takes the engine down as any failed step does.
    #[error(transparent)]
    Sequence(#[from] crate::exec::SequenceFault),
}

impl ModelError {
    /// Whether the error is a lack of memory: no room in a placement or a
    /// budget, or an allocation the driver refused.
    pub fn is_no_room(&self) -> bool {
        match self {
            Self::NoRoom(_) | Self::Memory(_) => true,
            Self::Gpu(e) => e.is_out_of_memory(),
            Self::Invalid(_) | Self::Aborted | Self::Sequence(_) => false,
        }
    }
}

impl From<ares_cuda::Error> for ModelError {
    fn from(error: ares_cuda::Error) -> Self {
        Self::Gpu(error.into())
    }
}

impl From<ares_vulkan::Error> for ModelError {
    fn from(error: ares_vulkan::Error) -> Self {
        Self::Gpu(error.into())
    }
}

impl From<ares_core::Invalid> for ModelError {
    fn from(error: ares_core::Invalid) -> Self {
        Self::Invalid(error.to_string())
    }
}

/// What a model's adapters are, for the runtime's scales and the prefix cache's names.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraFile {
    pub path: String,
    /// What of the file identifies it in the state fingerprint.
    pub fingerprint: Vec<u8>,
    pub initial_scale: f32,
}

/// The LoRA adapters a model was loaded with.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraModel {
    pub files: Vec<LoraFile>,
}

/// What a model offers the prefix cache: its device side carries out the
/// copies and the replay segments of the step record (see [`RecordView`](crate::RecordView)),
/// so that a prompt can start from pages and checkpoints that earlier requests
/// left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixCache {
    /// The bytes one checkpoint of the model's recurrent state takes on each
    /// device, in the order of the device parts. All zero for a model without
    /// recurrent state, which needs no checkpoints and replays nothing.
    pub checkpoint_bytes: Vec<u64>,
    /// The most partly used pages (tails) the cache keeps for each slot of the
    /// runtime, or `None` for no limit. A model that keeps something on its
    /// devices for each of them, which cannot be dropped without the page, sizes
    /// it for this.
    pub tails_per_slot: Option<u32>,
    /// The least the devices lock checkpoint places in on each device part:
    /// places of half of it or less share a chunk of it, which is locked
    /// whole when the first of them is used
    /// ([`PinnedRam::place_chunks`](crate::PinnedRam::place_chunks)). 0
    /// where every place is locked alone.
    pub chunk_bytes: u64,
}

impl PrefixCache {
    /// The bytes of one checkpoint on all devices together.
    pub fn bytes(&self) -> u64 {
        self.checkpoint_bytes.iter().sum()
    }

    /// The bytes the devices lock for the checkpoint places the prompt cache
    /// keeps whatever the machine has ([`crate::floor_places`]): those
    /// places on each device part, which the books lock in a chunk of their own where
    /// places share one (`PlaceChunks`; review 1 of #198: with place 0 alone,
    /// the second place locked a chunk of up to `per_chunk` places). It is what
    /// the cache keeps as its floor; the server plans and names it (#78 review:
    /// the plan named one place, about 19 MiB for a small qwen35 model split over two
    /// cards, while the cache kept a chunk of three places on each, about
    /// 58 MiB).
    pub fn floor_bytes(&self, slots: u32, drive: bool) -> u64 {
        self.bytes() * u64::from(crate::floor_places(slots, drive))
    }
}

/// Pages a model keeps in host memory ([`Model::far_pages`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarPages {
    /// The first page in host memory: every page from it on is.
    pub first: u32,
    /// Bytes of host memory one such page takes, over all devices.
    pub page_bytes: u64,
}

/// What it costs that such a page lies in host memory, as the load measured it
/// ([`Model::far_price`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FarPrice {
    /// Seconds a decode row takes more for a cell it reads there and not in VRAM, over all
    /// layers that read it.
    pub cell: f64,
    /// The most cells a row reads: one of a longer sequence reads this many of all.
    pub read_cells: u32,
    /// Seconds a copy of a page between host memory and VRAM takes.
    pub copy: f64,
}

impl FarPrice {
    /// Seconds a decode row of a sequence of `cells` cells takes more for a page of `page_cells`
    /// cells of it in host memory.
    pub fn page(&self, cells: u64, page_cells: u32) -> f64 {
        let read = (f64::from(self.read_cells) / cells.max(1) as f64).min(1.0);
        f64::from(page_cells) * read * self.cell
    }
}

/// What a model offers the level of the prefix cache that is on SSD: its
/// device side moves pages and checkpoints between the devices and host
/// memory ([`DeviceModel::transfer`]), in a form that another load of the same
/// model can take back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Durable {
    /// Everything besides the tokens that changes the bytes of a page or of a
    /// checkpoint in transit: the weights, the formats and the precision of
    /// the state, and how the bytes are laid out over the devices. State
    /// written under another fingerprint is never read.
    pub fingerprint: Vec<u8>,
    /// Per device, the most bytes its share of a page takes in transit.
    pub page_bytes: Vec<u64>,
    /// Per device, the bytes of its share of a checkpoint.
    pub state_bytes: Vec<u64>,
    /// The cells before the start of a step that the device keeps in another
    /// form than the one a page ends in (a device brings pages into that form
    /// at the start of a step, by where the sequence stands then): a page is
    /// written when its sequence's last step began this far past it, or when
    /// the sequence ends. 0 for a model that stores a page in one form.
    pub settle_cells: u32,
}

impl Durable {
    /// The bytes a page takes in RAM and on the drive, its share of every
    /// device each padded to a block of direct I/O.
    pub fn page_room(&self) -> u64 {
        Self::padded(&self.page_bytes)
    }

    /// The bytes a checkpoint takes in transit and on the drive, padded as a
    /// page's.
    pub fn state_room(&self) -> u64 {
        Self::padded(&self.state_bytes)
    }

    fn padded(shares: &[u64]) -> u64 {
        shares.iter().map(|bytes| ares_store::padded(*bytes as usize) as u64).sum()
    }
}

/// What a device part is given to carry out a transfer.
#[derive(Debug)]
pub struct TransferContext<'a, B: Gpu = Cuda> {
    pub stream: &'a B::Stream,
    /// The memory of the state pages on this device, as in [`StepContext`].
    pub pages: DevicePtr,
}

/// One device's share of a [`Transfer`](crate::Transfer).
#[derive(Debug)]
pub struct DeviceTransfer {
    pub kind: crate::TransferKind,
    /// The pool page, or the checkpoint place.
    pub object: u32,
    pub keep_form: bool,
    /// A page on the way in is a tail ([`Transfer::tail`](crate::Transfer::tail)).
    pub tail: bool,
    /// Host memory with `room` bytes, aligned to 4096.
    pub ptr: *mut u8,
    pub room: usize,
    /// The bytes in use and their tag: read on the way in, set on the way out.
    pub len: usize,
    pub tag: u32,
}

// SAFETY: the pointer names memory of a transfer the conductor handed over
// and does not touch until every device has finished with it.
unsafe impl Send for DeviceTransfer {}

/// What a device part is built from.
#[derive(Debug)]
pub struct DeviceContext<'a, B: Gpu = Cuda> {
    /// Which device part this is, in `0..devices`.
    pub index: usize,
    pub devices: usize,
    pub device: &'a B::Device,
    pub kernels: &'a B::Kernels,
    pub stream: &'a B::Stream,
    /// The device's memory accounts: a part reserves every allocation here
    /// first, so a configuration that does not fit is refused at load, naming
    /// who holds what.
    pub ledger: &'a mut Ledger,
    /// The most rows a step has.
    pub max_rows: u32,
    /// The most sequences at once: slots of state that is kept per sequence.
    pub max_slots: u32,
    /// The pages of the pool and the cells of a page. The runtime has
    /// reserved and allocated `pages` times the model's bytes per page.
    pub pages: u32,
    pub cells_per_page: u32,
    /// Page-table entries per slot.
    pub table_stride: u32,
    /// The places for checkpoints of recurrent state that the conductor uses
    /// (the number [`GpuConfig::checkpoints`](crate::GpuConfig) names): a
    /// place holds [`PrefixCache::checkpoint_bytes`] of this device. 0 for a
    /// model without a prefix cache or a budget of none.
    pub checkpoints: u32,
    /// The engine's page-locked RAM. The places are locked here, in chunks, as
    /// they come into use ([`PinnedRam::lock_checkpoints`]).
    pub ram: &'a PinnedRam,
}

/// What the runtime gives a device part to enqueue one step.
#[derive(Debug)]
pub struct StepContext<'a, B: Gpu = Cuda> {
    pub index: usize,
    pub devices: usize,
    pub device: &'a B::Device,
    pub kernels: &'a B::Kernels,
    pub stream: &'a B::Stream,
    /// The step's rows, as the conductor wrote them.
    pub record: RecordView<'a>,
    /// The device copy of the record, uploaded on `stream` before the model
    /// is called.
    pub record_on_device: DevicePtr,
    /// The sequences' page tables on this device, `table_stride` entries per
    /// slot (a page number as [`Model::page_entry`] writes it), updated from
    /// the record before the model is called.
    pub tables: DevicePtr,
    pub table_stride: u32,
    /// The memory of the state pages on this device: the pool's pages times
    /// `bytes_per_page` bytes, which the model lays out (an array of pages per
    /// part of its state). Null when the model keeps no state in pages.
    pub pages: DevicePtr,
    pub bytes_per_page: u64,
    /// The paths to the other devices.
    pub links: &'a Links<B>,
    /// The image stage: the rows of the step's image cells, `f32` rows of
    /// [`Vision::width`] values in page-locked memory, which the record's
    /// image runs name ([`RecordView::image_run`](crate::RecordView)). Null
    /// for a model without images. Unchanged until the step has ended.
    pub image_stage: *const f32,
    /// A count the engine raises whenever it is asked something (a request, a
    /// cancellation): a model that runs a long step in pieces pauses it between
    /// two pieces when the count (its low 32 bits) has moved past what the
    /// record says the conductor had seen
    /// ([`RecordView::asked`](crate::record::RecordView::asked)), so that the
    /// conductor can answer ([`DeviceModel::paused`]).
    pub asks: &'a std::sync::atomic::AtomicU64,
    /// Where a model that runs a long step in pieces (a prompt read layer by
    /// layer) says how far it has got, for the progress of the prompt the
    /// conductor reports while the step runs ([`Executor::step_share`](crate::Executor)):
    /// the share of the step's work done in millionths, plus one, raised with
    /// `fetch_max` (so that the devices of a split can all write it); 0, as the
    /// step begins, says nothing. A paused step that goes on counts from where
    /// its rows began, not from where it was paused.
    pub share: &'a std::sync::atomic::AtomicU32,
}

/// The value of [`StepContext::share`] for `done` of `of` pieces of a step.
pub fn share_of(done: u64, of: u64) -> u32 {
    (done.min(of) * 1_000_000).checked_div(of).map_or(0, |share| share as u32 + 1)
}

/// What a model that reads images tells the runtime ([`Model::vision`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vision {
    /// The `f32` values of an image row: the model's width.
    pub width: u32,
    /// The most rows of one image.
    pub max_rows: u32,
    /// The device part that runs the image tower.
    pub device: usize,
    /// The units of the tower's pass, which a job runs a range of
    /// ([`TowerJob::units`]).
    pub units: u32,
}

/// One piece of work of the image tower, run on the device part that holds it
/// between steps ([`DeviceModel::tower`]): units `units` of the pass over
/// `image`. A pass may take several jobs; the part keeps what the pass has
/// computed between them, and the jobs of one pass come one after the other,
/// with no other image's in between. The job that runs the last unit reads the
/// image's rows back into `rows`.
#[derive(Debug)]
pub struct TowerJob {
    pub image: std::sync::Arc<ImageInput>,
    pub units: std::ops::Range<u32>,
    /// `image.rows() * width` values, filled by the job that ends the pass.
    pub rows: Vec<f32>,
    /// What the job took on the device, in milliseconds.
    pub ms: f64,
}

/// Where a device part left the logits of a step.
#[derive(Clone, Copy, Debug)]
pub struct Logits {
    /// The `i`-th row whose logits are wanted (in the order of the record's
    /// runs) has them at `ptr + i * stride * 4`, as f32. Rows nobody asked
    /// for have none: a row of a real vocabulary is a megabyte.
    pub ptr: DevicePtr,
    /// Values per row.
    pub stride: u32,
    /// The token of the first value of a row: a device that holds a slice of
    /// the vocabulary reports where its slice starts.
    pub first_token: u32,
}

/// Where a device part left the tokens it drafted itself for the windows of a
/// step: `tokens` u32 on the device, the drafts of each window with the
/// record's model-drafts flag in the order of the record's segments, window
/// after window, whichever of the model's drafters made them. `u32::MAX` is a
/// draft the part could not make.
#[derive(Clone, Copy, Debug)]
pub struct ModelDrafts {
    pub ptr: DevicePtr,
    pub tokens: u32,
}

/// One node of a drafter's best-first draft tree, in the order of
/// [`DeviceModel::model_drafts`]'s places: its token, its parent node in the
/// window (`-1` for a child of the newest token, `-2` for an unused place),
/// its depth and the chance of its path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftTreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u32,
    pub chance: f32,
}

impl Default for DraftTreeNode {
    fn default() -> Self {
        Self { token: 0, parent: -2, depth: 0, chance: 0.0 }
    }
}

/// How a device part ran the pieces of its steps as CUDA graphs, counted since it was made
/// ([`DeviceModel::graph_counts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphCounts {
    /// Pieces recorded and launched as graphs.
    pub pieces: u64,
    /// Of those, the ones that needed an instance of their own: the rest updated one they had.
    pub instantiated: u64,
    /// Instances the driver could not make at the first try (out of memory, most likely).
    pub failed: u64,
}

/// A prompt as the model's tokens, where the parts of a conversation end in
/// them ([`Model::encode_with_boundaries`]), and the images in it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EncodedPrompt {
    /// An image's cells carry the model's pad token.
    pub tokens: Vec<u32>,
    /// Ascending, each at most the number of tokens; none for plain text.
    pub boundaries: Vec<Boundary>,
    /// The images, ascending by their first cell.
    pub images: Vec<ImageSpan>,
}

/// One device's part of a model, on a device of backend `B` (CUDA unless named).
pub trait DeviceModel<B: Gpu = Cuda>: Send {
    /// The number of logits per row this device part produces (0 for a part
    /// without an output head), so the runtime can size its read-back buffer
    /// before the first step.
    fn logits_per_row(&self) -> u32;

    /// Enqueues the kernels of one step for all rows of `step` on its stream,
    /// after the commit of the draft windows of the step before, whose
    /// outcome the record carries.
    ///
    /// Must not wait for the device: not for a stream, an event or a copy.
    /// The order between devices is kept on the devices, through the links.
    /// Returns where this device left the logits, or `None` for a device
    /// that holds no output head.
    fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError>;

    /// Waits until the step has ended on the device: `end` is recorded behind
    /// everything the step enqueued, the sampler's kernels and the read-back
    /// included. The default blocks in the driver. A model whose step needs
    /// the host to go on while the device runs (kernels that wait for an
    /// expert the host brings) serves it here and returns when `end` has
    /// happened and the host has nothing left to do for the step.
    fn wait(&mut self, end: &B::Event) -> Result<(), ModelError> {
        Ok(end.synchronize()?)
    }

    /// [`DeviceModel::wait`] for a model that says how far a long step has got while the host
    /// waits for it: it raises `share` as [`StepContext::share`] says (the step's share done in
    /// millionths, plus one, with `fetch_max`), which the conductor reads about once a second
    /// for the progress of the prompts the step reads. The worker calls this; the default
    /// waits as [`DeviceModel::wait`] and says nothing.
    fn wait_sharing(
        &mut self,
        end: &B::Event,
        share: &std::sync::atomic::AtomicU32,
    ) -> Result<(), ModelError> {
        let _ = share;
        self.wait(end)
    }

    /// What the model has to say of the last `steps` steps in the step profile's line
    /// (`--step-profile`), behind what the runtime measured; it is asked once a line. `None`,
    /// the default: nothing.
    fn profile_note(&mut self, steps: u32) -> Option<String> {
        let _ = steps;
        None
    }

    /// The tokens picked for the wanted rows of the step that has just ended,
    /// in the order of the record's runs, before the conductor has seen them.
    /// Only the device that holds the output head is told.
    fn picked(&mut self, _picks: &[Pick]) {}

    /// The tokens of the columns of this part's logits, a u32 per column on
    /// the device, when column `i` is not token `first_token + i`; null
    /// otherwise.
    fn logit_tokens(&self) -> DevicePtr {
        DevicePtr::NULL
    }

    /// Where the step enqueued last left the tokens this part drafted itself
    /// (a model with an MTP block); `None` when it drafted none.
    fn model_drafts(&self) -> Option<ModelDrafts> {
        None
    }

    /// Carries out this device's share of a transfer of the prefix cache's
    /// level on SSD, between steps. The part may enqueue copies on the stream;
    /// the runtime waits for the stream afterwards. Only a part of a model
    /// that says it is [`Model::durable`] is asked.
    fn transfer(
        &mut self,
        _cx: &TransferContext<'_, B>,
        _item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        Err(ModelError::Invalid("this model moves no state to the host".into()))
    }

    /// Runs a job of the image tower, between steps, and returns when it has
    /// run: only the part [`Vision::device`] names is asked. The default is a
    /// part without a tower.
    fn tower(&mut self, _stream: &B::Stream, _job: &mut TowerJob) -> Result<(), ModelError> {
        Err(ModelError::Invalid("this part has no image tower".into()))
    }

    /// How the part ran pieces of its steps as CUDA graphs so far; zero for a part that
    /// launches kernel by kernel. Asked after each step.
    fn graph_counts(&self) -> GraphCounts {
        GraphCounts::default()
    }

    /// Device milliseconds the part's own drafter took in the step that ran
    /// last. Asked after that step has ended.
    fn model_draft_ms(&mut self) -> f64 {
        0.0
    }

    /// The probability the part's drafter gave each draft of the step that ran
    /// last, in the order of [`DeviceModel::model_drafts`], appended to `out`:
    /// as many as there are drafts, or none from a drafter that does not
    /// report them. A link that was not made (the chain ended before it) is
    /// NaN, and its draft is not a draft whatever the device holds there.
    /// Asked after the step has ended.
    fn model_draft_probs(&mut self, _out: &mut Vec<f32>) {}

    /// The best-first tree of the part's model drafters for the step that ran
    /// last, one node per place in the order of [`DeviceModel::model_drafts`]
    /// (a place without a tree node has the default, parent `-2`). Asked after
    /// the step has ended.
    fn model_draft_tree(&mut self, _out: &mut Vec<DraftTreeNode>) {}

    /// The rows of the step that ran last whose results are not what each row
    /// would give alone, appended to `out` in any order. Only rows of a window
    /// past its first may be such a row, and only together with every row of
    /// the window after it: a model that leaves a row that verifies a draft
    /// without something it would have had to wait for (an expert in no tier
    /// but the file) says so, and the conductor accepts no draft from that row
    /// on. Asked after the step has ended, on every device.
    fn rows_not_exact(&mut self, _out: &mut Vec<u32>) {}

    /// The sequences whose state a check of this part found wrong in the step
    /// that ran last, a [`SequenceFault`](crate::SequenceFault) each, appended
    /// to `out`: the part went on with the step, and only those sequences'
    /// rows have results that are not to be used. The conductor ends their
    /// requests alone. Asked after the step has ended, on every device; a part
    /// that wraps another must pass it on. The default finds none.
    fn sequence_faults(&mut self, _out: &mut Vec<crate::SequenceFault>) {}

    /// Whether the step that ended last was paused between two of its pieces:
    /// the model runs some steps in pieces (a long prompt layer by layer) and may
    /// stop one between two of them, when the engine was asked something
    /// ([`StepContext::asks`]) or the record's time for it has passed
    /// ([`RecordView::pause_after`](crate::record::RecordView::pause_after)).
    /// Nothing of a paused step is done, and no logits are made; the conductor
    /// runs its rows again in a later record, alone, and the model goes on where
    /// it stopped, or says in a record that the step is given up
    /// ([`RecordView::gives_up_paused`](crate::record::RecordView::gives_up_paused)).
    /// Every device part of a model pauses the same steps. The default never
    /// pauses.
    fn paused(&self) -> bool {
        false
    }

    /// This part's step failed, also where the part did not see it fail (a
    /// panic in it, or an error around it): a model whose parts wait for each
    /// other inside a step lets the others give up now, instead of when their
    /// own patience runs out, and lets the kernels go that wait for what the
    /// step no longer brings, its own devices' and the others', until what is
    /// enqueued on `stream` (this part's) has run. Called on the part's thread
    /// before the waits of the other devices are released. The default does
    /// nothing; a part that wraps another must pass it on, or a failed step
    /// leaves the wrapped part's threads waiting (#135).
    fn step_failed(&mut self, _stream: &B::Stream) {}
}

/// An architecture.
pub trait Model: Send + Sync + 'static {
    /// The model as clients see it.
    fn card(&self) -> ModelCard;

    /// The number of tokens; picks are below it.
    fn vocab(&self) -> u32;

    /// Whether `token` ends a generation.
    fn ends(&self, token: u32) -> bool;

    /// The tokens of a prompt. Tokenizing is the model's business; refusing
    /// what it cannot tokenize is too.
    fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError>;

    /// The tokens of a prompt, with the places where the parts of a
    /// conversation end in them: the system prompt, the tool list, every
    /// message. The prefix cache keeps the state of the recurrent layers
    /// there, so that a later prompt that changes the conversation after such
    /// a place (an edited message, an older tool result cut, a new
    /// conversation with the same system prompt) replays only the rows from
    /// there. The chat template knows the places; the default knows none.
    ///
    /// The engine refuses a prompt of `limit` tokens or more. A model may refuse it here with
    /// [`EngineError::ContextOverflow`], before work that such a prompt is not worth (its images
    /// made ready).
    fn encode_with_boundaries(
        &self,
        prompt: &Prompt,
        _limit: u32,
    ) -> Result<EncodedPrompt, EngineError> {
        Ok(EncodedPrompt { tokens: self.encode(prompt)?, ..EncodedPrompt::default() })
    }

    /// The image tower the model reads images through, if it has one: a model
    /// without one refuses prompts with images in [`Model::encode`].
    fn vision(&self) -> Option<Vision> {
        None
    }

    /// What the model's chat template declares: how the model marks its
    /// thinking, which the front end needs to tell the reasoning in a reply
    /// from the answer. The default is `None`, a model whose template is not
    /// read: its replies are one text. Cheap, since it is asked for every
    /// chat request.
    fn chat_format(&self) -> Option<ChatFormat> {
        None
    }

    /// Appends the bytes of a generated token's text to `text`: nothing for
    /// a token that prints nothing, and possibly a part of a character, which
    /// the next tokens complete (the conductor holds bytes back until they
    /// are whole characters).
    fn piece(&self, token: u32, text: &mut Vec<u8>);

    /// What the host supplies per row besides sequence, position and token.
    fn context(&self) -> ContextSpec;

    fn split(&self) -> Split;

    /// The number of device parts, which is the number of devices needed.
    fn devices(&self) -> usize;

    /// The paths between devices the model needs.
    fn links(&self) -> LinkSpec;

    /// How the experts the routers picked were found since the engine
    /// started, for a model that streams them; `None` for any other.
    fn expert_stats(&self) -> Option<ares_api::ExpertStats> {
        None
    }

    /// The counts of [`Model::expert_stats`] that a request's report is made of, as they are
    /// now, without taking from the model's books: cheap enough for the conductor to read after
    /// every step and give each request the counts of the steps it ran in. `None` for a model
    /// that does not stream its experts.
    fn expert_counts(&self) -> Option<ares_api::ExpertCounts> {
        None
    }

    /// The VRAM the model holds now beside what its parts reserved in the runtime's ledgers when
    /// they were opened, by the device's ordinal: what the tier of experts has taken since (less
    /// than 0: given back), and what a drafter took of a device of its own. Never waits for a
    /// step. The default holds what was reserved.
    fn vram_beside_booked(&self) -> Vec<(u32, i64)> {
        Vec::new()
    }

    /// What each drive gave the model since the engine started, for a model that reads from
    /// its files while it runs; empty for any other.
    fn drive_reads(&self) -> Vec<ares_api::DriveReads> {
        Vec::new()
    }

    /// The copies of the model's files that it makes on other drives; empty without any.
    fn model_copies(&self) -> Vec<ares_api::ModelCopy> {
        Vec::new()
    }

    /// What the copies in VRAM of the far blocks of K and V did since the engine started, for
    /// a model that keeps such copies; `None` for any other.
    fn far_block_stats(&self) -> Option<ares_api::FarBlockStats> {
        None
    }

    /// Whether the model saves a sequence's state at positions inside a step of
    /// one prompt wider than [`Model::own_rows`] (a prompt read layer by layer
    /// saves each layer's state as it goes past the position), as the fewest
    /// rows such a position lies from either end of the step; 0 for none. The
    /// conductor does not end such a step where a checkpoint of the prefix
    /// cache is due that far inside it, and names the checkpoint in the record
    /// ([`RecordWriter::inner_saves`](crate::RecordWriter::inner_saves)).
    fn saves_inside_steps(&self) -> u32 {
        0
    }

    /// Whether [`Model::saves_inside_steps`] holds for every step of prompt rows, also one no
    /// wider than [`Model::own_rows`]: a model whose only state of a sequence is the window of
    /// its sliding layers, whose ring after a step still holds the window of every position
    /// inside it.
    fn saves_inside_every_step(&self) -> bool {
        false
    }

    /// Whether a step of the model can wait for what it fetches while it
    /// runs (experts that no tier in VRAM holds). The dearest of its steps is
    /// then the step's own cost and not other work on the machine, and the
    /// conductor prices its steps by the plain mean of what they took
    /// ([`ares_sched::Estimate::Mean`]). The first round behind a prompt, which waits for
    /// what the prompt's step took the room of, teaches no price.
    fn steps_wait_for_fetches(&self) -> bool {
        false
    }

    /// Whether the model runs a step of one prompt wider than
    /// [`Model::own_rows`] in pieces that it pauses between when the record's
    /// time for it has passed ([`DeviceModel::paused`]): a prompt read layer by
    /// layer. The conductor then reads a long prompt in such steps also while
    /// other sequences generate, their rounds running between the pieces, so
    /// that the wide step's economy (every expert read once for all its rows)
    /// holds next to generation. The default does not pause.
    fn pauses_wide_steps(&self) -> bool {
        false
    }

    /// Whether a step of one prompt wider than [`Model::own_rows`] reads weights from the
    /// drive: the tiers in VRAM and RAM lack a place for some expert. Each such step then
    /// reads every expert its rows pick that no tier holds, so the conductor cuts a prompt
    /// longer than a step at the widest step, and the last step's few rows pick fewer
    /// experts; where every expert has a place it reads the prompt in steps of equal rows
    /// (Flash-Next's prompt of 33 678 tokens on an RTX 4070 read 101 GiB from the drive in
    /// steps of 32 768 and 910 rows and took 90 s, in two of 16 839 rows 119 GiB and 104 s).
    /// The default reads nothing from the drive.
    fn passes_read_the_drive(&self) -> bool {
        false
    }

    /// The page-locked RAM the model's device parts hold besides what the
    /// runtime books for the step record and the read-back (the buffers a
    /// step needs, whatever the cache of checkpoints or a tier of experts
    /// holds), so that the engine's RAM limit counts it.
    fn pinned_ram(&self) -> u64 {
        0
    }

    /// The most rows of one step the model's buffers hold. A step of more
    /// rows than [`Model::own_rows`] borrows memory for its time, which only a
    /// prompt read alone gets.
    fn max_rows(&self) -> u32;

    /// The most rows of a step that runs in the memory the model keeps for
    /// good; a wider one, up to [`Model::max_rows`], borrows memory for its time
    /// (Flash-Next's scratch on VRAM its expert slots lend). At least
    /// [`Model::prompt_rows`]; [`Model::max_rows`] by default.
    fn own_rows(&self) -> u32 {
        self.max_rows()
    }

    /// The LoRA adapters the model was loaded with, `None` when it has none.
    fn lora(&self) -> Option<LoraModel> {
        None
    }

    /// The number of LoRA adapters the model was loaded with.
    fn lora_count(&self) -> u32 {
        self.lora().map_or(0, |l| l.files.len() as u32)
    }

    /// The rows of a piece of prompt: where the model's prompt kernels reach
    /// their rate. The conductor reads a prompt next to generating sequences
    /// in steps of this many rows (a smaller step pays the pass over the
    /// weights again and reads the prompt slower, a larger one stops the
    /// generating sequences for longer), and a prompt with no more rows left
    /// is read whole. At most [`Model::max_rows`]; that is the default.
    fn prompt_rows(&self) -> u32 {
        self.max_rows()
    }

    /// The rows a piece of prompt that is cut to its time bound is a whole number of
    /// ([`crate::RuntimeConfig::piece_ms`]), where the model's prompt kernels take any such
    /// number from two on at about one price a row (one alone costs more a row, under a split
    /// about 1.5 times as much). 0, the default: a piece too dear is halved.
    fn piece_multiple(&self) -> u32 {
        0
    }

    /// The most rows of one step whose logits can be wanted: every row of a
    /// generating sequence (its newest token and its drafts) and the last
    /// row of a prompt.
    fn logit_rows(&self) -> u32;

    /// The most rows of a step in which a sequence verifies drafts, or 0 for
    /// a model that takes none. A model with recurrent state keeps the
    /// inputs of such a step's rows until the next step commits the accepted
    /// ones, so it bounds them.
    fn draft_rows(&self) -> u32;

    /// The branch state slots a draft tree of a window can save: the most
    /// branching nodes a forest of all the step's windows, whose rows are at
    /// most `draft_rows`, can have.
    fn tree_branch_slots(&self) -> u32 {
        branch_slots_for(self.draft_rows())
    }

    /// How a request's tokens are picked where the request does not say: the
    /// sampling settings that suit a model are the model's.
    fn sampling(&self) -> SampleParams {
        SampleParams::GREEDY
    }

    /// The most cells of its sequence a row reads through attention:
    /// everything before it for dense attention (the default), the cells a
    /// sparse attention selects at most, 0 for a model without attention.
    /// The step time model counts the cells a step reads with it, so that a
    /// row deep in a long context is known to cost more than one at its start.
    fn attention_span(&self) -> u32 {
        u32::MAX
    }

    /// The longest sequence (in cells) in which a draft tree can be verified:
    /// a model whose sparse attention selects cells past a dense limit verifies
    /// chains there, not trees. `None`: a tree can be verified anywhere.
    fn attention_tree_rows(&self) -> Option<u32> {
        None
    }

    /// Whether the model's drafters offer best-first draft trees and the
    /// runtime verifies them. False makes every drafter offer its chain, for
    /// alternating measurements; a model then keeps no tree memory either.
    fn draft_trees(&self) -> bool {
        true
    }

    /// The drafters the model runs on its devices, none by default. The
    /// record names a drafter by its place in this list plus one (0 is the
    /// runtime's n-gram drafter, whose drafts are tokens of the record): a window
    /// whose drafts drafter `i` makes has the record's model-drafts flag, the
    /// drafter's id, and no tokens for its draft rows.
    fn drafters(&self) -> Vec<Drafter> {
        Vec::new()
    }

    /// Whether the model's own drafters ([`Model::drafters`]) cannot draft now: what
    /// they read is lent for a while (an MTP block's experts, to a prompt read alone).
    /// The conductor asks them for no drafts meanwhile. Asked on the conductor's thread
    /// before it chooses a round's windows; false by default.
    fn drafters_paused(&self) -> bool {
        false
    }

    /// `Some` when the model's device side carries out the state copies, the
    /// page copies and the replay segments of the step record and keeps the
    /// places for checkpoints, which makes the runtime cache the pages and
    /// the recurrent state of prompts and start new prompts from them. The
    /// default is `None`: a model whose device side does not do this has no
    /// prefix cache, and every prompt is computed from its first token. A model
    /// with recurrent state must not answer `Some` before its device side
    /// restores, saves and replays: it would resume from state that is not there.
    fn prefix_cache(&self) -> Option<PrefixCache> {
        None
    }

    /// `Some` when the model's device side also moves pages and checkpoints
    /// to host memory and back ([`DeviceModel::transfer`]), which lets the
    /// prefix cache keep them on SSD. Only asked of a model with a prefix
    /// cache, for pages of `cells_per_page` cells.
    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        let _ = cells_per_page;
        None
    }

    /// Where the model keeps the state of pool pages from some page on in
    /// page-locked host memory (the K and V of a context beyond VRAM) and not
    /// on the devices: the first such page and the bytes of host memory one
    /// takes over all devices. `None` (the default) when every page is on
    /// the devices. Such a page that only the prefix cache holds ranks as
    /// prompt cache in the engine's RAM (the owner's rule of 2026-11-22): it
    /// leaves the devices first when the prompt cache must give memory back.
    fn far_pages(&self) -> Option<FarPages> {
        None
    }

    /// What it costs a step that the pages of [`Model::far_pages`] lie in host memory. `None`
    /// (the default) where nobody measured it: the pages stay where they are then.
    fn far_price(&self) -> Option<FarPrice> {
        None
    }

    /// The page-table entry of pool page `page`, as the model's kernels read
    /// it (a model may mark which of its pools a page is in).
    fn page_entry(&self, page: u32) -> u32;

    /// The state the model keeps per position of a sequence, on each device,
    /// for pages of `cells_per_page` cells. The runtime reserves the pool's
    /// pages on each device from it, in the device's ledger, before the model
    /// is built.
    fn page_layout(&self, cells_per_page: u32) -> PageLayout;

    /// Device part `part` could not be built (or its thread ended before it
    /// was): a model whose parts wait for each other while they open, to tell
    /// each other what they measured, lets the others go. Called on the
    /// thread of the part that failed, once, and not for a part that is open.
    fn abandon(&self, part: usize) {
        let _ = part;
    }

    /// The K and V beyond VRAM of the pool pages `live` (a flag per pool
    /// page: held by a sequence or by the prompt cache) are about to be in
    /// use: the model locks what they need in host memory and gives back what
    /// no page in use needs, before the conductor writes the next step. The
    /// elastic users above the prompt cache give what their allowances no
    /// longer hold (the tier of experts, down to its floor). Returns the bytes
    /// the RAM limit still lacks, 0 when it had room: the conductor then makes
    /// the prompt cache give up what it holds and asks again, and ends a
    /// request when nothing more can go, so that no step fails for it. Called
    /// on the conductor's thread while no step runs; a model without state in
    /// host memory has nothing to do.
    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        let _ = live;
        Ok(0)
    }

    /// [`Model::make_room`] once the prompt cache has given up all it can now and the RAM
    /// limit still lacks room: the elastic users above the prompt cache give past their
    /// allowances too (the tier of experts down to its floor), since the K and V of running
    /// sequences rank above them. Their allowances leave the prompt cache its floor, and what
    /// the cache holds above it may be in a transfer or with the writer for a while (#258).
    /// Returns the bytes still lacking; the conductor then ends a request. By default what
    /// [`Model::make_room`] does.
    fn make_room_past_allowances(&self, live: &[bool]) -> Result<u64, ModelError> {
        self.make_room(live)
    }

    /// The first of the free pages `free`, all of them beyond VRAM ([`Model::far_pages`]), that
    /// can come into use now without the model locking host memory for it: it lies beside pages
    /// that were in use at the last [`Model::make_room`]. `None` where every one needs a lock. By
    /// default the first.
    fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        free.next()
    }

    /// The checkpoint places of the next step lack `short` bytes of the RAM limit once the
    /// prompt cache has given up the saves it may: what is left are saves that a restore of
    /// the step reads. The elastic users above the prompt cache give past their allowances
    /// what the places lack, down to their floors, as for the K and V
    /// ([`Model::make_room_past_allowances`]); the conductor then ends the request that
    /// restores when the room is still not there. Called on the conductor's thread while no
    /// step runs. By default nothing.
    fn make_room_for_places(&self, short: u64) -> Result<(), ModelError> {
        let _ = short;
        Ok(())
    }

    /// The step of `record` is about to be handed to the devices: the place
    /// where the model's page-locked memory changes (pieces locked for what
    /// the step reads, others given back). Called on the conductor's thread
    /// while no step runs; inside a step page-locked memory does not change
    /// (see "Host memory" in `docs/dev/architecture/host-memory.md`). An error fails the step.
    fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        let _ = record;
        Ok(())
    }

    /// The tokens the next step of a prompt will most likely read: `tokens`
    /// from cell `position` of the sequence in `slot`, said as the step
    /// before is handed to the devices. A model that fetches something for
    /// each token from the drive (the n-gram table of the 35B) starts on them
    /// behind that step's own, so that they arrive while it computes. Called
    /// on the conductor's thread while no step runs.
    fn prompt_ahead(&self, slot: u32, position: u64, tokens: &[u32]) {
        let _ = (slot, position, tokens);
    }

    /// The request that has just taken `slot` has a long prompt to read, in a pass of its own:
    /// its first will most likely read `tokens` from cell `position`, behind the tokens
    /// `before`. Until then steps of others run, perhaps for seconds. A model that fetches
    /// something for each token from the drive starts on them now, behind what the running steps
    /// wait for, so that the pass finds them there. Called on the conductor's thread while no
    /// step runs; [`Model::prompt_left`] says that the pass will not come.
    fn prompt_waits(&self, slot: u32, position: u64, before: &[u32], tokens: &[u32]) {
        let _ = (slot, position, before, tokens);
    }

    /// The request in `slot` has left it. What [`Model::prompt_waits`] fetched for it and no
    /// step took is not needed any more. Called on the conductor's thread while no step runs.
    fn prompt_left(&self, slot: u32) {
        let _ = slot;
    }

    /// The drafted nodes of a round's draft tree, each as `(token before it
    /// on its path, its token, its path chance)`: told before the step that
    /// verifies them is handed to the devices, so that a model with an expert
    /// store can read their likely experts ahead while that step runs.
    fn draft_ahead(&self, nodes: &[(u32, u32, f32)]) {
        let _ = nodes;
    }

    /// The steps that measure what a step costs begin (`true`) or have ended
    /// (`false`): the conductor's warm-up, its first steps too, or
    /// [`crate::Runtime::measure_prices`] before the first request. They read a
    /// made-up text, token 0 at every position, so what a model learns from the
    /// text of its steps (which experts a text picks) does not learn from them,
    /// and what it learned before stays as it was. Called on the conductor's
    /// thread while no step runs, once each way.
    fn measuring(&self, on: bool) {
        let _ = on;
    }

    /// Nothing runs and nobody waits: the conductor is about to sleep until a
    /// request comes. A model gives back here what it holds only for the
    /// steps of running requests (VRAM it borrowed for a prompt), instead of
    /// at its next step. Called on the conductor's thread while no step runs,
    /// each time the conductor finds nothing to do.
    fn idle(&self) {}

    /// Whether the start of the next record still reads what the last step left in memory that
    /// [`Model::idle`] gives back (an MTP block that follows the rows of a prompt's step, from
    /// VRAM borrowed for it). The conductor then runs a record without rows before it calls
    /// `idle`. Asked on the conductor's thread while no step runs; false by default.
    fn follow_is_due(&self) -> bool {
        false
    }

    /// Builds device part `cx.index`. Called on that device's thread.
    fn open(&self, cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError>;

    /// [`Model::open`] on a Vulkan device. The default is a model that runs on CUDA only.
    fn open_vulkan(
        &self,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        let _ = cx;
        Err(ModelError::Invalid(format!("{} does not run on Vulkan", self.card().id)))
    }
}

/// A backend the executor runs a model on: which of the model's ways to build a device part
/// ([`Model::open`], [`Model::open_vulkan`]) serves its devices.
pub trait Backend: Gpu {
    fn open_part(
        model: &dyn Model,
        cx: DeviceContext<'_, Self>,
    ) -> Result<Box<dyn DeviceModel<Self>>, ModelError>;
}

impl Backend for Cuda {
    fn open_part(
        model: &dyn Model,
        cx: DeviceContext<'_, Cuda>,
    ) -> Result<Box<dyn DeviceModel<Cuda>>, ModelError> {
        model.open(cx)
    }
}

impl Backend for Vulkan {
    fn open_part(
        model: &dyn Model,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        model.open_vulkan(cx)
    }
}

/// The branch state slots of a step whose draft trees have at most `rows` rows: the most
/// branching nodes they can have, up to what the step words number
/// ([`MAX_TREE_BRANCH_SLOTS`](crate::MAX_TREE_BRANCH_SLOTS)).
pub(crate) fn branch_slots_for(rows: u32) -> u32 {
    if rows <= 1 { 0 } else { ((rows - 1) / 2).min(crate::MAX_TREE_BRANCH_SLOTS) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(window: u32, epoch: u32) -> ContextSpec {
        ContextSpec { window, epoch, buckets: 1024 }
    }

    /// The reduced contexts of every position of `tokens`, as the conductor
    /// builds them: one `advance` per token from the state of the one before.
    fn contexts(spec: &ContextSpec, tokens: &[u32]) -> Vec<u32> {
        let mut state = spec.start();
        (0..tokens.len())
            .map(|i| {
                state = spec.advance(state, &tokens[..=i]);
                spec.reduce(state, i as u32)
            })
            .collect()
    }

    #[test]
    fn a_window_context_depends_only_on_the_last_tokens() {
        let spec = spec(2, 0);
        let a = contexts(&spec, &[9, 9, 5, 6, 7]);
        let b = contexts(&spec, &[1, 2, 3, 6, 7]);
        assert_eq!(a[4], b[4], "the same last two tokens give the same context");
        assert_ne!(a[3], a[4]);
        assert_ne!(a[4], contexts(&spec, &[1, 2, 3, 5, 7])[4]);
    }

    #[test]
    fn a_full_context_depends_on_every_token() {
        let spec = spec(0, 0);
        let a = contexts(&spec, &[1, 2, 3, 4]);
        assert_ne!(a[3], contexts(&spec, &[9, 2, 3, 4])[3]);
        assert_ne!(a[3], contexts(&spec, &[1, 2, 4, 4])[3]);
        // A prefix gives the same contexts as the longer sequence at those positions.
        assert_eq!(a[..2], contexts(&spec, &[1, 2])[..]);
    }

    #[test]
    fn an_epoch_changes_the_context_of_the_same_tokens() {
        let spec = spec(1, 4);
        let tokens = [7; 12];
        let c = contexts(&spec, &tokens);
        assert_eq!(c[0], c[3], "within an epoch the same token has the same context");
        assert_ne!(c[3], c[4], "the next epoch differs");
        assert_eq!(c[4], c[7]);
        assert!(c.iter().all(|c| *c < 1024));
    }
}
