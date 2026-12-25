//! A dense model as the runtime drives it: the [`Model`] that tells the runtime
//! what it is and builds a [`Part`] on each device's thread, and the
//! [`DeviceModel`] that turns the runtime's step into the part's.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ares_gguf::Gguf;
use ares_gpu::Device as _;
use ares_gpu::{DevicePtr, ENTRY_CELLS, Gpu, Vulkan};
use ares_runtime::{
    DeviceContext, DeviceModel, DeviceTransfer, Drafter, Durable, FarPages, GraphCounts, LinkSpec,
    Logits, LoraModel, Model, ModelDrafts, ModelError, PrefixCache, RecordView, Split, StepContext,
    TowerJob, TransferContext, TransferKind,
};
use ares_state::PageLayout;
use ares_tokenizer::{ChatOptions, Tokenizer};

use super::choose::{Balance, LayoutReport};
use super::load::{read_matrix, table_shape};
use super::part::{
    Exchange, MTP_KV, MtpBytes, MtpStep, Options, Part, PartSetup, StepEnv, declared, page_parts,
    parcel_rows, taps_crossing, vram_page_bytes,
};
use super::placement::{HalfShares, Placement, PlacementError};
use super::plan::Estimate;
use crate::architectures::{self, Architecture};
use crate::blocks::far::{FarPools, NoTier};
use crate::blocks::mtp::MtpDrafted;
use crate::blocks::rows::{self, EmbeddingReport, HostTable};
use crate::blocks::slots::Declared;
use crate::blocks::step::{self, DrafterIds, StepInputs};
use crate::chat::ModelText;
use crate::dense::Shape;
use crate::dense::Tensors;
use crate::pipeline::model::{self, text_half};
use crate::pipeline::{self, step::Settle};
use crate::vision::{Projector, TowerAt};

/// The rows a piece of prompt beside other requests is a whole number of on one device: the
/// activation rows a block of the prompt kernels takes, and the cells of a tile of K and V.
/// From 256 rows on a step of any whole number of them costs about the same a row.
const PIECE_MULTIPLE: u32 = 128;

/// How to spread the model over the devices.
#[derive(Clone, Debug, PartialEq)]
pub enum Spread {
    /// Everything on one device.
    Single,
    /// A tensor split with these shares per device.
    Tensor(Vec<f64>),
    /// A tensor split with shares per half block, and these for the head.
    TensorByHalf(Vec<f64>, HalfShares),
    /// A tensor split with these shares per device, whose attention blocks
    /// follow the second shares: the KV heads with their K and V
    /// ([`Placement::tensor_with_attention`]).
    TensorWithAttention(Vec<f64>, Vec<f64>),
    /// A layer split with these shares of the weights' bytes per device.
    Layer(Vec<f64>),
}

impl Spread {
    /// Where the weights go, without a drafter ([`Placement::with_mtp`] and
    /// [`Placement::with_head_view`] add one).
    pub fn place(&self, c: &Shape, w: &Tensors<'_>) -> Result<Placement, PlacementError> {
        match self {
            Spread::Single => Ok(Placement::single(c)),
            Spread::Tensor(shares) => Placement::tensor(c, shares),
            Spread::TensorByHalf(shares, halves) => Placement::tensor_by_half(c, shares, halves),
            Spread::TensorWithAttention(shares, attention) => {
                Placement::tensor_with_attention(c, shares, attention)
            }
            Spread::Layer(shares) => Placement::layer(c, w, shares),
        }
    }
}

/// What one device's part took, for the report at start.
#[derive(Clone, Debug, PartialEq)]
pub struct PartReport {
    /// The part's index in the placement.
    pub index: usize,
    /// The device's name.
    pub device: String,
    /// The number of blocks (or slices of blocks) on the device.
    pub blocks: usize,
    pub weight_bytes: u64,
    /// How long the upload of the weights took.
    pub upload: Duration,
    /// State per sequence: the recurrent state and any sliding-window rings.
    pub state_bytes_per_slot: u64,
    /// The part of [`PartReport::state_bytes_per_slot`] in sliding-window rings.
    pub ring_bytes_per_slot: u64,
    /// Attention layers with a sliding window on this device, those of them in a ring, and
    /// the entries of one sequence's ring in a layer ([`Part::ring_entries`]).
    pub sliding_layers: usize,
    pub ringed_layers: usize,
    pub ring_entries: (u32, u32),
    /// One checkpoint of this device's share: the recurrent state of a
    /// sequence and, where the MTP block is, its carry row.
    pub checkpoint_bytes: u64,
    /// The scratch of a step of the most rows.
    pub scratch_bytes: u64,
    /// The kept inputs of draft windows.
    pub kept_bytes: u64,
    /// K and V per page of 128 cells.
    pub page_bytes: u64,
    /// The exact K/V entries of the attention blocks, when their formats have a
    /// tile mean: the second, small pool.
    pub exact_bytes: u64,
    /// What the model's MTP block takes, on the device that holds it.
    pub mtp: Option<MtpBytes>,
    /// Where the token embedding lies and what it takes.
    pub embedding: EmbeddingReport,
    /// Which weight matrices got which layout, and what the choice took.
    pub layouts: LayoutReport,
    /// What the DFlash drafter's load measured for the device layout, on the device that holds
    /// the drafter.
    pub dflash: Option<crate::dflash::LayoutLoad>,
    /// Whether the fused reads of the stream mixers take one launch or two, per shape,
    /// measured on the device (empty for a model of one stream).
    pub mixer_reads: Vec<(ares_gpu::MixerReadShape, ares_gpu::ReadChoice)>,
    /// Every reservation in the device's ledger once the part was built: the
    /// runtime's (step record, page tables, pool of pages) and the part's own.
    pub ledger: Vec<(String, u64)>,
    /// What the attention of the image tower runs on, on the part that runs
    /// the tower (`None` on the others and without a projector): for the log.
    pub tower_attention: Option<String>,
}

/// Why a model could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    /// The architecture refused the file.
    #[error(transparent)]
    Model(#[from] architectures::Error),
    #[error(transparent)]
    Placement(#[from] PlacementError),
    #[error("the projector: {0}")]
    Projector(String),
}

/// A model file of a dense architecture, placed.
pub struct Dense {
    gguf: Gguf,
    shape: Shape,
    placement: Placement,
    options: Options,
    /// The model's name, tokenizer and chat, and the projector images are
    /// read through.
    text: ModelText,
    reports: Mutex<Vec<PartReport>>,
    /// Where the parts of a tensor split, which the runtime opens at the
    /// same time, tell each other what the weight products cost them.
    balance: Option<Balance>,
    /// The page-locked host memory the device that embeds holds for the token
    /// embedding: none when it keeps the whole table.
    pinned: u64,
    /// The token embedding table in page-locked host memory, which the part
    /// that embeds and the part of the MTP block share; read by the first
    /// of them to open.
    table: Mutex<Option<Arc<HostTable>>>,
    /// The newest chains the MTP block made, oldest first, for tests that compare them with
    /// the reference's ([`Dense::take_mtp_chains`]).
    mtp_chains: Arc<Mutex<VecDeque<MtpDrafted>>>,
    /// The pages whose K and V lie in host memory, where some do ([`Options::near_pages`]),
    /// and the far pools the parts opened for them (`blocks/far/pools.rs`), which the steps
    /// lock before they run.
    far_pages: Option<FarPages>,
    far: Arc<FarPools>,
    /// The adapters' dequantized matrices, kept only until every device part has uploaded its
    /// slices; then dropped so they do not stay in host RAM.
    lora_set: Mutex<Option<Arc<crate::lora::LoraSet>>>,
    /// The adapters' metadata, for the model's listing and cache keys.
    lora_info: Option<LoraModel>,
    /// Which pairs the opened parts bound, and how many parts have opened.
    lora_bound: Mutex<HashSet<(u32, String)>>,
    lora_opened: AtomicUsize,
    /// Its row in the table of architectures: how its file is read.
    architecture: &'static Architecture,
}

impl std::fmt::Debug for Dense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dense")
            .field("architecture", &self.architecture.name)
            .field("name", &self.text.name)
            .field("split", &self.placement.split)
            .field("devices", &self.placement.n_devices())
            .finish_non_exhaustive()
    }
}

impl Dense {
    /// Reads the configuration of `gguf`, whose text `tokenizer` reads and
    /// writes (`Tokenizer::from_gguf` of the same file), and decides the
    /// placement. `context` is the longest sequence the model is served with
    /// (at most the model's own context, or what YaRN reaches past it,
    /// `crate::yarn::served_context`). Nothing is uploaded until the
    /// runtime opens the parts.
    pub fn new(
        gguf: Gguf,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        spread: &Spread,
        mut options: Options,
        context: u32,
    ) -> Result<Self, OpenError> {
        // Where the weights and the drafter go: the placement the server's
        // estimate was made for.
        let (architecture, shape, placement, pinned) = {
            let estimate = Estimate::for_options(&gguf, &options)?;
            let placement = estimate.place(spread, &options)?;
            let pinned = estimate.pinned_table(&placement, &options);
            (estimate.architecture(), estimate.shape().clone(), placement, pinned)
        };
        // A model that verifies chains only keeps no tree memory.
        options.trees = options.trees && shape.draft_trees();
        if let Some(file) = &options.dflash {
            file.config
                .fits(shape.n_embd, shape.n_layer(), shape.n_vocab)
                .map_err(|e| PlacementError(e.to_string()))?;
        }
        let trained = u32::try_from(shape.n_ctx).ok().filter(|&n| n > 0).ok_or_else(|| {
            OpenError::Placement(PlacementError(format!(
                "the model's context length {} cannot be served",
                shape.n_ctx
            )))
        })?;
        // Past the trained context the positions are scaled by YaRN (#344).
        let mut shape = shape;
        let scalable = shape.rotates_whole_context();
        let rope = &mut shape.attention.rope;
        let longest = crate::yarn::served_context(trained, rope.yarn, scalable, context);
        let context = context.clamp(1, longest);
        rope.yarn = crate::yarn::served(rope.yarn, scalable, context, trained);
        let balance = (placement.split == Split::Tensor && placement.n_devices() > 1)
            .then(|| Balance::new(placement.n_devices()));
        let text = ModelText::new(name.into(), context, tokenizer, shape.n_embd as u32);
        // The K and V of the pages from the near ones on lie in host memory, over every device.
        let far_pages = options.near_of(options.pool_pages).map(|first| FarPages {
            first,
            page_bytes: (0..placement.n_devices())
                .map(|d| page_parts(&shape, &placement, d, &options).0)
                .sum(),
        });
        let lora_info = options.lora.as_ref().map(|set| LoraModel {
            files: set
                .adapters
                .iter()
                .zip(set.fingerprints())
                .map(|(a, fingerprint)| ares_runtime::LoraFile {
                    path: a.path.display().to_string(),
                    fingerprint,
                    initial_scale: a.initial_scale,
                })
                .collect(),
        });
        let lora_set = options.lora.take();
        Ok(Self {
            gguf,
            shape,
            placement,
            options,
            text,
            reports: Mutex::new(Vec::new()),
            balance,
            pinned,
            table: Mutex::new(None),
            mtp_chains: Arc::default(),
            far_pages,
            far: Arc::default(),
            lora_set: Mutex::new(lora_set),
            lora_info,
            lora_bound: Mutex::new(HashSet::new()),
            lora_opened: AtomicUsize::new(0),
            architecture,
        })
    }

    /// Reads images through `projector`, whose tower runs on device part
    /// `device`. Refused for a projector whose rows are not the model's width.
    pub fn with_projector(
        mut self,
        projector: Arc<Projector>,
        device: usize,
    ) -> Result<Self, OpenError> {
        let devices = self.placement.n_devices();
        self.text.set_projector(projector, device, devices).map_err(OpenError::Projector)?;
        Ok(self)
    }

    /// The projector images are read through, if there is one.
    pub fn projector(&self) -> Option<&Arc<Projector>> {
        self.text.projector()
    }

    /// Renders chat prompts with `options`: whether the model thinks, and the
    /// variables a server passes to the chat template (`reasoning_effort`
    /// and the like).
    pub fn with_chat_options(mut self, options: ChatOptions) -> Self {
        self.text.set_chat_options(options);
        self
    }

    /// The model's shape, as the pipeline reads it.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Where the model's parts are.
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// The tokenizer of the model file.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.text.tokenizer
    }

    /// What the parts took, by part index, once the runtime has opened them.
    pub fn reports(&self) -> Vec<PartReport> {
        let mut reports = self.reports.lock().unwrap_or_else(|e| e.into_inner()).clone();
        reports.sort_by_key(|r| r.index);
        reports
    }

    /// The newest chains the MTP block made, oldest first (the last 1024), which
    /// this call takes: what a test compares with the reference's chains.
    pub fn take_mtp_chains(&self) -> Vec<MtpDrafted> {
        self.mtp_chains.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect()
    }

    /// The drafts of one pass of the DFlash drafter, when it drafts: a block's
    /// less the newest token.
    fn dflash_drafts(&self) -> Option<u32> {
        let file = self.options.dflash.as_ref()?;
        self.placement.draft.as_ref()?;
        Some(file.config.drafts() as u32)
    }

    /// The model's tensors by role, with the MTP block of the file the options name in place
    /// of the model file's own.
    fn tensors(&self) -> Result<Tensors<'_>, architectures::Error> {
        let mut tensors = (self.architecture.tensors)(&self.gguf)?;
        if let Some(file) = &self.options.mtp_file {
            tensors.mtp = Some(self.architecture.block_of(file, &self.gguf)?);
        }
        Ok(tensors)
    }

    /// The most rows of a sum across the devices that is pushed.
    fn rows_per_sum(&self) -> u32 {
        (ares_cuda::PUSH_MAX_VALUES / self.shape.n_embd as u32).clamp(1, self.options.max_rows)
    }
}

impl Dense {
    /// What each device part keeps of a sequence and of a page
    /// (`part/resume.rs`), which the prefix cache is told.
    fn declared(&self) -> Vec<Declared> {
        (0..self.placement.n_devices())
            .map(|d| declared(&self.shape, &self.placement, d, &self.options))
            .collect()
    }

    /// Everything besides the tokens that changes the bytes of a page or of a
    /// checkpoint as the device parts hand them out
    /// ([`ares_runtime::Durable::fingerprint`]):
    ///
    /// - the model's files (size, header and samples of the weights);
    /// - the formats of K and of V of the attention blocks, and the draft
    ///   block's when the model drafts (its keys, values and carry are part
    ///   of the state);
    /// - the format of the recurrent state, and how the products round;
    /// - which heads of every block each device holds, since the bytes are
    ///   laid out per device.
    fn state_fingerprint(&self) -> Vec<u8> {
        let drafter = self.options.mtp_file.as_deref().filter(|_| self.placement.mtp().is_some());
        let mut out = model::fingerprint_files(self.architecture.name, &self.gguf, drafter);
        let draft = self.placement.mtp().map(|draft| (draft.device, MTP_KV));
        let settings = format!(
            "kv {:?} draft {:?} state {:?} precision {:?} split {:?}",
            self.options.kv,
            draft,
            self.options.state,
            self.options.precision,
            self.placement.split
        );
        out.extend_from_slice(settings.as_bytes());
        // K is stored rotated: another scaling is another store.
        if let Some(yarn) = &self.shape.attention.rope.yarn {
            out.extend_from_slice(format!(" yarn {yarn:?}").as_bytes());
        }
        for device in &self.placement.devices {
            out.push(0xff);
            for block in &device.blocks {
                let heads = block.as_ref().map_or(0..0, |slice| slice.heads.clone());
                out.extend_from_slice(&heads.start.to_le_bytes());
                out.extend_from_slice(&heads.end.to_le_bytes());
            }
        }
        out
    }
}

impl Model for Dense {
    text_half!();

    fn vocab(&self) -> u32 {
        self.shape.n_vocab as u32
    }

    fn split(&self) -> Split {
        self.placement.split
    }

    fn devices(&self) -> usize {
        self.placement.n_devices()
    }

    fn lora(&self) -> Option<ares_runtime::LoraModel> {
        self.lora_info.clone()
    }

    fn lora_count(&self) -> u32 {
        self.lora_info.as_ref().map_or(0, |l| l.files.len() as u32)
    }

    fn links(&self) -> LinkSpec {
        let d = self.shape.n_embd as u32;
        let o = &self.options;
        // A split hands a long step over in groups of `pipeline_rows` rows
        // (`Part::plan_groups`).
        let parcels = match o.pipeline_rows {
            0 => 1,
            per => o.max_rows.div_ceil(per),
        };
        if self.placement.split == Split::Tensor {
            // A tensor split sums a long step in groups of at most
            // `pipeline_rows` rows, each in a slot of its own, and any other
            // step whole. A parcel is the wire form of a group's partial
            // result, counted here in words of four bytes.
            let rows = match o.pipeline_rows {
                0 => o.max_rows,
                per => o.max_rows.min(per.max(o.window_rows)),
            };
            return LinkSpec {
                sum_values: self.rows_per_sum() * d,
                lane_slots: parcels,
                lane_values: ares_cuda::partial_wire_bytes(o.wire(), rows, d).div_ceil(4) as u32,
            };
        }
        LinkSpec {
            sum_values: self.rows_per_sum() * d,
            // A slot more than the groups of a step, so the sender is not held back by a
            // receiver that still reads, and one for each tap of a drafter that goes with a
            // group (`part/handover.rs`).
            lane_slots: parcels + 1 + taps_crossing(&self.placement, o),
            // A layer split hands the residual over, all its streams.
            lane_values: parcel_rows(o) * self.shape.wide() as u32,
        }
    }

    fn pinned_ram(&self) -> u64 {
        self.pinned + self.text.pinned_ram()
    }

    fn max_rows(&self) -> u32 {
        self.options.max_rows
    }

    fn prompt_rows(&self) -> u32 {
        // Where a long step reaches the prompt kernels' rate. Under a split it
        // is cut into groups (`Options::pipeline_rows`), and a step of one
        // group runs without the overlap of a second: one device computes a
        // group while the partial results of the other cross the link. The
        // 27B on an RTX 4070 and an RTX 3060 reads a prompt in steps of 512
        // rows (two groups) 1.5 times as fast as in steps of 256 (one).
        match (self.placement.split, self.options.pipeline_rows) {
            (Split::Single, _) | (_, 0) => self.options.max_rows,
            (_, rows) => (2 * rows).min(self.options.max_rows),
        }
    }

    fn piece_multiple(&self) -> u32 {
        // A split works on whole groups.
        match (self.placement.split, self.options.pipeline_rows) {
            (Split::Single, _) | (_, 0) => PIECE_MULTIPLE,
            (_, rows) => rows,
        }
    }

    fn logit_rows(&self) -> u32 {
        self.options.logit_rows
    }

    fn draft_rows(&self) -> u32 {
        self.options.window_rows
    }

    fn attention_tree_rows(&self) -> Option<u32> {
        self.shape.attention_tree_rows()
    }

    fn draft_trees(&self) -> bool {
        self.options.trees
    }

    fn drafters(&self) -> Vec<Drafter> {
        let mtp = self.placement.mtp().is_some();
        step::drafters(mtp, self.dflash_drafts(), self.options.window_rows)
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        Some(model::prefix_cache(&self.declared()))
    }

    fn saves_inside_steps(&self) -> u32 {
        u32::from(self.saves_inside_every_step())
    }

    fn saves_inside_every_step(&self) -> bool {
        super::part::rings_alone(&self.shape, &self.placement, &self.options)
    }

    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        model::durable(&self.declared(), cells_per_page, || self.state_fingerprint())
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        // The attention kernels store 128 cells per entry; `open` refuses any
        // other page size, so the bytes are those of 128 cells.
        (0..self.placement.n_devices()).fold(
            PageLayout::new(self.placement.n_devices(), cells_per_page),
            |layout, device| {
                // Where some pages keep their K and V in host memory, what the pool's pages
                // take in VRAM on average: the K and V of the near ones and the keys of all.
                let o = &self.options;
                let pages = (o.pool_pages, o.near_of(o.pool_pages));
                let bytes = vram_page_bytes(&self.shape, &self.placement, device, o, pages);
                layout.per_page(device, "K and V", bytes)
            },
        )
    }

    fn far_pages(&self) -> Option<FarPages> {
        self.far_pages
    }

    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        // Nothing of a dense model gives way to K and V: what the limit lacks is the prompt
        // cache's to give.
        self.far.make_room(live, &mut NoTier)
    }

    fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        self.far.page_beside(free)
    }

    fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        self.far.before_step(record, &mut NoTier)
    }

    fn abandon(&self, part: usize) {
        // The parts of a tensor split open at the same time and tell each
        // other what they measured: one that fails first must not keep the
        // others waiting for it.
        if let Some(balance) = &self.balance {
            balance.give_up(part);
        }
    }

    fn open(&self, cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> {
        self.open_on(cx)
    }

    fn open_vulkan(
        &self,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        self.open_on(cx)
    }
}

impl Dense {
    /// Records the pairs one part bound, and once every device part has opened checks that
    /// every adapter pair was bound somewhere and drops the host's dequantized copies.
    fn note_lora_part<B: Gpu>(&self, part: &Part<B>) -> Result<(), ModelError> {
        let Some(set) = self.lora_set.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
            return Ok(());
        };
        {
            let mut bound = self.lora_bound.lock().unwrap_or_else(|e| e.into_inner());
            bound.extend(part.lora_bound_pairs().iter().cloned());
        }
        let opened = self.lora_opened.fetch_add(1, Ordering::AcqRel) + 1;
        if opened == self.placement.n_devices() {
            let bound = self.lora_bound.lock().unwrap_or_else(|e| e.into_inner()).clone();
            set.check_bound(&bound).map_err(|e| ModelError::Invalid(e.to_string()))?;
            *self.lora_set.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        Ok(())
    }

    /// [`Model::open`] on a device of either backend.
    fn open_on<B: Gpu>(
        &self,
        cx: DeviceContext<'_, B>,
    ) -> Result<Box<dyn DeviceModel<B>>, ModelError> {
        if cx.cells_per_page != ENTRY_CELLS {
            return Err(ModelError::Invalid(format!(
                "pages of {} cells; the K/V entries of this model hold {ENTRY_CELLS}",
                cx.cells_per_page
            )));
        }
        let weights = self.tensors().map_err(|e| ModelError::Invalid(e.to_string()))?;
        let index = cx.index;
        // The table on the host, for a part that stages the rows of a step or
        // of the tokens its MTP block reads.
        let plan = &self.placement.devices[index];
        let mtp_here = self.placement.mtp().is_some_and(|d| d.device == index);
        let stages = self.placement.stages_rows(&self.shape);
        // A DFlash drafter reads the rows of the tokens its passes begin with there.
        let dflash_here = self.options.dflash.is_some()
            && self.placement.draft.as_ref().is_some_and(|d| d.device == index);
        let table = if (plan.embedding || mtp_here) && stages || dflash_here {
            let mut shared = self.table.lock().unwrap_or_else(|e| e.into_inner());
            if shared.is_none() {
                let m = &weights.embedding;
                let shape = table_shape(m);
                let host = cx.device.host();
                let table = HostTable::pinned(&host, shape, |bytes| read_matrix(m, bytes))?;
                *shared = Some(Arc::new(table));
            }
            shared.clone()
        } else {
            None
        };
        // The image tower, on the part that runs it, before the part takes
        // what is left of the device.
        let tower = match &self.text.projector {
            Some((projector, device)) if *device == index => {
                cx.ledger.reserve("image tower", projector.vram_bytes())?;
                let tower = projector
                    .load::<B>(cx.device, cx.kernels)
                    .map_err(|e| ModelError::Invalid(format!("the image tower: {e}")))?;
                Some(tower)
            }
            _ => None,
        };
        let mut load_options = self.options.clone();
        load_options.lora = self.lora_set.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut part = Part::<B>::open_balanced(
            &self.shape,
            &weights,
            &self.placement,
            &load_options,
            PartSetup {
                name: self.architecture.name,
                index,
                device: cx.device,
                kernels: cx.kernels,
                ledger: cx.ledger,
                max_slots: cx.max_slots,
                pages: cx.pages,
                table_stride: cx.table_stride,
                checkpoints: cx.checkpoints,
                ram: cx.ram,
                table,
            },
            self.balance.as_ref(),
        )?;
        // The K and V of the pages beyond VRAM: host memory locked as the pages come into use,
        // before each step that names them (`Model::before_step`).
        for pool in part.open_far(cx.ram)? {
            self.far.add(pool, cx.ram);
        }
        self.note_lora_part(&part)?;
        self.reports.lock().unwrap_or_else(|e| e.into_inner()).push(PartReport {
            index,
            device: cx.device.name().to_owned(),
            blocks: part.n_blocks(),
            weight_bytes: part.weight_bytes(),
            upload: part.upload_time(),
            state_bytes_per_slot: part.state_bytes_per_slot(),
            ring_bytes_per_slot: part.ring_bytes_per_slot(),
            sliding_layers: part.sliding_layers(),
            ringed_layers: part.ringed_layers(),
            ring_entries: part.ring_entries(),
            checkpoint_bytes: part.checkpoint_bytes(),
            scratch_bytes: part.scratch_bytes(),
            kept_bytes: part.kept_bytes(),
            page_bytes: part.page_bytes(),
            exact_bytes: part.exact_bytes(),
            mtp: part.mtp_bytes(),
            embedding: part.embedding_report(),
            layouts: part.layouts().clone(),
            dflash: part.dflash_layouts(),
            mixer_reads: part.mixer_read_choices(),
            ledger: cx.ledger.entries().map(|(name, bytes)| (name.to_owned(), bytes)).collect(),
            tower_attention: tower.as_ref().map(TowerAt::attention_note),
        });
        // The ids of the drafters in the record, in the order of `drafters`.
        let ids = DrafterIds::new(self.placement.mtp().is_some(), self.dflash_drafts().is_some());
        Ok(Box::new(DenseDevice {
            part,
            tower,
            inputs: StepInputs::default(),
            ids,
            n_vocab: self.shape.n_vocab as u32,
            asked: Vec::new(),
            chains: self.mtp_chains.clone(),
            far: self.far.clone(),
        }))
    }
}

/// A part behind the runtime's interface.
#[derive(Debug)]
struct DenseDevice<B: Gpu> {
    part: Part<B>,
    /// The image tower, on the part that runs it.
    tower: Option<TowerAt<B>>,
    /// The step being enqueued as the record says it, kept to reuse the
    /// memory, and the ids the record names the model's drafters by.
    inputs: StepInputs,
    ids: DrafterIds,
    n_vocab: u32,
    /// The MTP block's chains of the step enqueued last, until the step has ended and their
    /// drafts go to the model's watchers (`chains`).
    asked: Vec<MtpDrafted>,
    chains: Arc<Mutex<VecDeque<MtpDrafted>>>,
    /// The model's far pools, which a page that comes in keeps in use, and which a step must
    /// have been prepared in.
    far: Arc<FarPools>,
}

impl<B: Gpu> DenseDevice<B> {
    /// The drafts of the MTP block's chains of the step that has ended, to the model's
    /// watchers: the links a chain did not make are left out.
    fn watch_chains(&mut self) {
        let asked = std::mem::take(&mut self.asked);
        let Some(end) = asked.iter().filter_map(|a| a.drafts.last()).max() else { return };
        let mut drafts = vec![u32::MAX; *end as usize + 1];
        self.part.mtp_picked(&mut drafts);
        let mut chains = self.chains.lock().unwrap_or_else(|e| e.into_inner());
        for mut chain in asked {
            chain.drafts = (chain.drafts.iter())
                .map(|place| drafts[*place as usize])
                .take_while(|t| *t != u32::MAX)
                .collect();
            if chains.len() == KEPT_CHAINS {
                chains.pop_front();
            }
            chains.push_back(chain);
        }
    }
}

/// How many of the MTP block's newest chains a model keeps for its watchers.
const KEPT_CHAINS: usize = 1024;

impl<B: Gpu> Settle<StepContext<'_, B>> for DenseDevice<B> {
    fn commit(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        let record = &step.record;
        // The draft windows of the step before settle the cells they accepted (in the tables
        // of that step, which this record's updates may replace), and are committed to
        // recurrent state.
        let commits: Vec<ares_runtime::Commit> =
            (0..record.commits()).map(|i| record.commit(i)).collect();
        let accepted: Vec<(u32, u32, u32)> = commits
            .iter()
            .filter(|c| c.accepted > 0)
            .map(|c| (c.slot, c.position, c.accepted))
            .collect();
        self.part.commit_windows(accepted);
        let trees: Vec<crate::blocks::kv::TreeCommit> = commits
            .iter()
            .filter(|c| c.tree && !c.path.is_empty())
            .map(|c| crate::blocks::kv::TreeCommit {
                slot: c.slot,
                position: c.position,
                rows: c.path.clone(),
            })
            .collect();
        if !trees.is_empty() {
            self.part.commit_tree_kv(step.stream, &trees, step.tables, step.pages)?;
        }
        let injects: Vec<crate::dflash::TreeInject> = trees
            .iter()
            .map(|w| crate::dflash::TreeInject {
                slot: w.slot,
                rows: w.rows.clone(),
                position: w.position,
            })
            .collect();
        self.part.dflash_tree_commit(step.kernels, step.stream, &injects)?;
        self.part.commit_tree_windows(
            commits.iter().map(|c| (c.slot, c.row0, c.accepted, c.position, c.path.clone())),
        );
        if let Some((offset, dims)) = record.commit_record() {
            self.part.enqueue_commit(
                step.stream,
                step.record_on_device.offset(offset),
                dims,
                !trees.is_empty(),
                step.pages,
            )?;
        }
        Ok(())
    }

    fn release(&mut self, pages: &[u32]) {
        self.part.release_pages(pages.iter().copied());
    }

    fn update_table(
        &mut self,
        _: &StepContext<'_, B>,
        slot: u32,
        first: u32,
        entries: &[u32],
    ) -> Result<(), ModelError> {
        self.part.update_table(slot, first, entries.iter().copied())
    }

    fn follow(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        self.part.mtp_follow(step.stream, step.tables, step.pages)
    }

    fn copies(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        self.part.enqueue_copies(step.stream, step.pages, &step.record)
    }
}

impl<B: Gpu> DeviceModel<B> for DenseDevice<B> {
    fn logits_per_row(&self) -> u32 {
        self.part.logits_per_row()
    }

    fn wait_sharing(
        &mut self,
        end: &B::Event,
        share: &std::sync::atomic::AtomicU32,
    ) -> Result<(), ModelError> {
        self.part.wait_sharing(end, share)
    }

    fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let record = &step.record;
        // The K and V beyond VRAM that the step names were locked before the step was handed
        // over (`Model::before_step`); without that the device would reach pages that nobody
        // locked.
        if !self.far.prepared(u64::from(record.step()) + 1) {
            return Err(ModelError::Invalid(format!(
                "step {} begins with K and V beyond VRAM that were not locked for it: \
                 `Model::before_step` was not called (a wrapper of the model that does not pass \
                 it on?)",
                record.step()
            )));
        }
        // The LoRA scales of the step's rows, from its record's section.
        self.part.set_lora_step(
            (record.rows() > 0)
                .then(|| {
                    record
                        .lora_section()
                        .map(|(at, count)| (step.record_on_device.offset(at as u64), count))
                })
                .flatten(),
            record.lora_active(),
        );
        // The commit of the step before, the pages, the tables, the MTP block's following
        // and the copies of the prefix cache (`pipeline::step`); then this step.
        pipeline::step::settle(self, record, step)?;
        let saves: Vec<ares_runtime::InnerSave> =
            (0..record.inner_saves()).map(|i| record.inner_save(i)).collect();
        self.part.hold_places(&saves)?;
        // A record without rows carries the commit and the copies alone (the
        // saves that wait for a record when the engine ends): nothing of the
        // model runs.
        if record.rows() == 0 {
            return Ok(None);
        }
        self.inputs.read(record, self.ids, self.n_vocab)?;
        // The rotary positions: the records of the part's groups and the MTP
        // block's take them.
        self.part.set_rotary(self.inputs.rotary.clone());
        if self.part.has_mtp() {
            // The chain of a sequence starts from its segment's first row, the newest token.
            let segments = &self.inputs.segments;
            self.asked = (self.inputs.chains.iter())
                .filter_map(|chain| {
                    let s = segments.get(chain.segment as usize)?;
                    Some(MtpDrafted {
                        slot: s.slot,
                        position: s.pos0.max(0) as u32 + 1,
                        token: chain.token,
                        // The places of its drafts, until the drafts are read.
                        drafts: (chain.place..chain.place + chain.rows.len() as u32).collect(),
                    })
                })
                .collect();
            self.part.mtp_step(MtpStep {
                tokens: step.record_on_device.offset(record.tokens_offset()),
                chains: std::mem::take(&mut self.inputs.chains),
                chances: record.draft_chances(),
            })?;
        }
        if self.part.has_dflash() && self.inputs.passes.is_empty() {
            self.part.dflash_no_pass();
        }
        let exchange = Exchange { links: step.links, index: step.index, stream: step.stream };
        if record.drafts_only() {
            // The drafts and nothing of the model: the round that verifies
            // them is the next record. The MTP block's chains first, then
            // the DFlash drafter's passes into the same list.
            if self.part.has_mtp() {
                self.part.enqueue_chains(&StepEnv {
                    trees: &self.inputs.trees,
                    tree_parents: &self.inputs.tree_parents,
                    stream: step.stream,
                    step: step.record_on_device,
                    dims: record.dims(),
                    tokens: &self.inputs.tokens,
                    segments: &self.inputs.segments,
                    tables: step.tables,
                    pages: step.pages,
                    exchange: None,
                    replay: &self.inputs.replay,
                })?;
            }
            // The drafter is on one device; the others have nothing to do.
            if !self.inputs.passes.is_empty() && self.part.has_dflash() {
                let list = self.part.draft_list();
                let tokens = step.record_on_device.offset(record.tokens_offset());
                self.part.dflash_pass(step.stream, tokens, &self.inputs.passes, list)?;
            }
            return Ok(None);
        }
        // The rows of the step's image cells, which the part that embeds copies
        // over the rows it gathers.
        self.part.splice_rows(rows::image_splices(record, step.image_stage, self.part.width()));
        let logits = self.part.enqueue(&StepEnv {
            trees: &self.inputs.trees,
            tree_parents: &self.inputs.tree_parents,
            stream: step.stream,
            step: step.record_on_device,
            dims: record.dims(),
            tokens: &self.inputs.tokens,
            segments: &self.inputs.segments,
            tables: step.tables,
            pages: step.pages,
            exchange: (step.devices > 1).then_some(&exchange),
            replay: &self.inputs.replay,
        })?;
        self.part.save_inside(step.stream, &saves)?;
        Ok(logits)
    }

    fn tower(&mut self, stream: &B::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        match &mut self.tower {
            Some(tower) => tower.run(stream, job),
            None => Err(ModelError::Invalid("this part has no image tower".into())),
        }
    }

    fn transfer(
        &mut self,
        cx: &TransferContext<'_, B>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        // A page that comes in is in use from now on, before a step's tables name it: the piece
        // of the far pool it lies in is not given back.
        match item.kind {
            TransferKind::PageIn => self.far.page_came_in(item.object),
            TransferKind::PageMove { to } => self.far.page_came_in(to),
            _ => {}
        }
        self.part.transfer(cx.stream, cx.pages, item)
    }

    fn logit_tokens(&self) -> DevicePtr {
        self.part.head_tokens()
    }

    fn sequence_faults(&mut self, out: &mut Vec<ares_runtime::SequenceFault>) {
        self.part.take_refused(out);
    }

    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.part.drafters().drafted()
    }

    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.part.drafters().probs(out);
    }

    fn model_draft_tree(&mut self, out: &mut Vec<ares_runtime::DraftTreeNode>) {
        self.part.drafters().tree(out);
    }

    fn model_draft_ms(&mut self) -> f64 {
        self.watch_chains();
        self.part.draft_ms()
    }

    fn graph_counts(&self) -> GraphCounts {
        self.part.graph_counts()
    }
}
