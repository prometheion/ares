//! A mixture as the runtime drives it: the [`Model`] that tells the runtime
//! what it is, and on each device's thread the part it opens (`parts.rs`)
//! behind the [`DeviceModel`] that turns the runtime's step into the part's
//! (`device.rs`). `plan.rs` answers what the server asks before it opens the
//! model (the rows of a step, the placement, the pages); `pass.rs` reads a
//! long prompt layer by layer.
//!
//! # How a step waits for experts
//!
//! The experts of a layer are known when its router has run, and an expert
//! that is in no slot has to be brought (uploaded, or computed by the CPU)
//! while the device waits for it. So a step is not enqueued blind to its end,
//! and the host has work in it besides enqueuing: following the route records
//! the routers leave and serving the expert store, which the device threads
//! share through the [`Flow`] (`flow.rs`). A thread serves the store
//! whenever it would otherwise wait: for the lead over the route records, for
//! the rows of the n-gram table, for a wide step's missed experts, and for the
//! end of its step ([`DeviceModel::wait`], which the runtime calls where it
//! would otherwise block in the driver).
//!
//! The conductor sees nothing of this. It dispatches a step and collects it
//! when every device has ended; a step that misses experts is a longer step.
//! Cancellation and new requests are handled between steps, as for any model.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use ares_api::{ExpertCounts, ExpertStats};
use ares_gguf::Gguf;
use ares_gpu::MAX_BATCH;
use ares_runtime::expert_store::cpu::{Features, LayerJob, RowsJob};
use ares_runtime::expert_store::{ExpertTypes, FillStats, Serve, StoreStats};
use ares_runtime::{
    DeviceContext, DeviceModel, Drafter, DropLatch, DropWatch, Durable, FarPages, LinkSpec,
    LoraModel, Model, ModelError, PrefixCache, RecordView, Split,
};
use ares_state::PageLayout;
use ares_tokenizer::{ChatOptions, Tokenizer};

use super::feed::{Fill, Layout, MtpExperts};
use super::flow::{Flow, wide_wait_us};
use super::misses::WideStats;
use super::mtp::{MtpDrafted, MtpReport, MtpTimes, Watch, block_options, block_shape};
use super::ngram;
use super::open::PartReport;
use super::options::ModelOptions;
use super::part::{Frame, MTP_KV, Part, PartShape, Pieces};
use super::placement::{PartPlan, Placement};
use super::prune::PruneMask;
use super::usage::{Log, ProfileReport, Usage, UsageStats};
use crate::architectures::{self, Architecture};
use crate::blocks::head::HeadView;
use crate::blocks::rows::{HostTable, TOKEN_EMBD};
use crate::blocks::slots::Declared;
use crate::blocks::step;
use crate::chat::ModelText;
use crate::mixture::indexer_of;
use crate::pipeline::model::{self, text_half};
use crate::pipeline::{DraftBlock, Shape, StreamsBlockTensors, Tensors};
use crate::vision::Projector;

mod device;
mod hand_over;
mod near;
mod parts;
mod pass;
mod plan;

use crate::mixture::backend::prelude::*;
use crate::pipeline::away::AwayReport;
use crate::pipeline::meeting::Meeting;
use ares_gpu::GpuDevice;
use ares_gpu::{Cuda, Vulkan};
pub(super) use hand_over::{Choice, StageCost};
pub use near::{NearPrice, near_price};
use parts::Build;
pub(super) use pass::{PassKey, PassLoan};
pub use plan::{
    DRAFTER_MARGIN, TierWant, away_bytes, away_bytes_of, batch_rows, drafter_bytes, memory_of,
    page_parts, page_parts_for, place, place_for, reads_layer_by_layer, slot_floors, step_growth,
    step_rows, step_rows_for, tier_want,
};
use plan::{place_in, widest_rows};

/// What the expert store measured of serving a miss on this machine
/// ([`Mixture::expert_costs`]).
#[derive(Clone, Debug, Default)]
pub struct ExpertCosts {
    /// Per pair of types of the experts (gate and up, down): the seconds a
    /// CPU job takes per (expert, row) pair with one row and with eight.
    pub cpu: Vec<(ExpertTypes, Option<f64>, Option<f64>)>,
    /// Per device: the seconds of one upload, once one was timed.
    pub upload: Vec<Option<f64>>,
}

/// Why a model could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error(transparent)]
    File(#[from] architectures::Error),
    #[error(transparent)]
    Device(#[from] super::Error),
    #[error(transparent)]
    Model(#[from] ModelError),
    /// A choice that a model on the runtime cannot carry out.
    #[error("{0}")]
    Choice(String),
}

impl OpenError {
    /// Whether the model cannot be opened for lack of memory (a placement
    /// that does not fit, an allocation the driver refused): next to other
    /// models, unloading one may make room.
    pub fn is_no_room(&self) -> bool {
        match self {
            Self::Device(e) => e.is_no_room(),
            Self::Model(e) => e.is_no_room(),
            Self::File(_) | Self::Choice(_) => false,
        }
    }
}

/// For tests: the fused rows of a DFlash drafter's steps, each with its step's rows.
pub type DflashFused = Arc<Mutex<Vec<(u32, Vec<f32>)>>>;

/// The model file of a mixture, placed.
pub struct Mixture<B: MixtureGpu = Cuda> {
    gguf: Arc<Gguf>,
    /// Its row in the table of architectures: how its file is read.
    architecture: &'static Architecture,
    shape: Shape,
    opts: ModelOptions,
    placement: Placement,
    layout: Layout,
    /// The model's name, tokenizer and chat, and the projector images are
    /// read through.
    text: ModelText,
    meeting: Meeting<Build<B>>,
    flow: OnceLock<Arc<Flow<B>>>,
    reports: Mutex<Vec<PartReport>>,
    /// The page-locked memory of the parts, besides the tier of experts.
    pinned: u64,
    /// The bytes one page of the pools takes on each device.
    page_bytes: Vec<u64>,
    /// The pages whose K and V lie in host memory, when some do.
    far: Option<FarPages>,
    /// What each device keeps of a sequence and of a page, for the prefix
    /// cache (`resume.rs`).
    declared: Vec<Declared>,
    /// The file of the model's MTP block, when it drafts.
    mtp: Option<Arc<Gguf>>,
    /// A DFlash drafter, when it drafts.
    dflash: Option<Arc<crate::dflash::File>>,
    /// The tap the DFlash drafter reads of this model.
    dflash_tap: crate::dflash::Tap,
    /// For tests: the fused rows of the drafter's last steps, with their rows.
    dflash_fused: Option<DflashFused>,
    mtp_report: Mutex<Option<MtpReport>>,
    mtp_watch: Arc<Mutex<Watch>>,
    /// The device the drafter runs on when it is not the head's (`pipeline::away`), and
    /// what it took there once the parts are open.
    draft_device: Option<B::Device>,
    away_report: Mutex<Option<AwayReport>>,
    /// The ordinals of the model's devices, in the order of its parts.
    ordinals: Vec<u32>,
    /// The UUIDs of the GPUs those devices are (`MixtureGpu::identity`), in the same order: on
    /// Vulkan one GPU may be listed twice, once for each of two drivers.
    uuids: Vec<[u8; 16]>,
    /// The usage profile of the experts, for a model that keeps one.
    usage: Usage<B>,
    /// Set by the model's owner when it does not want the model any more:
    /// the fills of the tiers read nothing more ([`Mixture::with_stop`]).
    stop: Arc<AtomicBool>,
    /// Where the lines go that the owner should hear of while the model
    /// serves ([`Mixture::with_log`]).
    log: Option<Log>,
    /// The token embedding table where the file is mapped (`blocks/rows.rs`).
    rows: Arc<HostTable>,
    /// The rows of the widest step, once the parts are open: what the expert
    /// slots can lend the scratch for, at most `opts.part.max_rows`.
    lone_rows: OnceLock<u32>,
    /// The most rows of a prompt read layer by layer, once the parts are open: what the
    /// expert slots can lend for its kept rows, at most `opts.pass_rows`; 0 for none.
    pass_span: OnceLock<u32>,
    /// Whether the tiers lack a place for some expert of the model's layers, once the store is
    /// made: a pass then reads experts from the drive ([`places_for_every_expert`]).
    drive_passes: OnceLock<bool>,
    /// The order of the output head's rows and the draft head's rows, which
    /// every drafter reads (`blocks/head.rs`).
    view: HeadView,
    /// The adapters' dequantized matrices, kept only until every part has uploaded their slices.
    lora_set: Mutex<Option<Arc<crate::lora::LoraSet>>>,
    /// The adapters' metadata, for the model's listing and cache keys.
    lora_info: Option<LoraModel>,
    /// Which pairs the opened parts bound, and how many parts have opened.
    lora_bound: Mutex<HashSet<(u32, String)>>,
    lora_opened: AtomicUsize,
    /// Says when everything above has been dropped. It stays the last field.
    gone: DropLatch,
}

impl<B: MixtureGpu> std::fmt::Debug for Mixture<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mixture")
            .field("name", &self.text.name)
            .field("devices", &self.placement.n_devices())
            .field("shared", &self.placement.tensor.is_some())
            .finish_non_exhaustive()
    }
}

/// The MTP block that `file` holds, for the model of `gguf`, a mixture of `architecture`: a layer of
/// the model's own kind behind an input of its own, which is the one form of block the mixture
/// pipeline runs.
pub(super) fn block_of<'g>(
    architecture: &Architecture,
    file: &'g Gguf,
    gguf: &Gguf,
) -> Result<Box<StreamsBlockTensors<'g>>, OpenError> {
    match architecture.block_of(file, gguf)? {
        DraftBlock::Streams(block) => Ok(block),
        DraftBlock::Layer(_) => Err(OpenError::Choice(
            "the mixture pipeline does not run an MTP block of a layer of its own kind".into(),
        )),
    }
}

/// What a part measured of its layers ([`Mixture::pass_stage_costs`]), in nanoseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageReport {
    /// A row of a layer, without the wait for experts, in the passes read so far.
    pub own: Option<f64>,
    /// What its first layer waited for experts in the last pass read whole.
    pub whole_wait: Option<f64>,
    /// What its first layer waited in a group of the last pass handed over in groups.
    pub group_wait: Option<f64>,
}

impl<B: MixtureGpu> Mixture<B> {
    /// Reads the configuration of `gguf` and decides the placement on
    /// `devices`. `tokenizer` is the model's (`Tokenizer::from_gguf`);
    /// `context` is the longest sequence the model is served with
    /// (`opts.part.cells`); the pools hold `opts.part.pool_pages` pages in
    /// all. Nothing is uploaded until the runtime opens the parts.
    pub fn new<D: GpuDevice<Gpu = B>>(
        gguf: Gguf,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        devices: &[D],
        opts: ModelOptions,
        context: u32,
    ) -> Result<Self, OpenError> {
        let architecture = architectures::read(&gguf)?;
        Self::described(architecture, gguf, tokenizer, name, devices, opts, context)
    }

    /// [`Mixture::new`] for a file that `architecture` describes, which need not be a row of the
    /// table: the made-up models of the tests have parts no file of an architecture has
    /// ([`crate::synthetic::Case::architecture`]).
    pub fn described<D: GpuDevice<Gpu = B>>(
        architecture: &'static Architecture,
        gguf: Gguf,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        devices: &[D],
        mut opts: ModelOptions,
        context: u32,
    ) -> Result<Self, OpenError> {
        let devices: Vec<B::Device> =
            devices.iter().map(|d| ares_gpu::device_of(d).clone()).collect();
        let devices = devices.as_slice();
        let ordinals: Vec<u32> = devices.iter().map(|d| d.ordinal()).collect();
        let uuids: Vec<[u8; 16]> = devices.iter().map(|d| B::identity(d).1).collect();
        let choice = |why: &str| Err(OpenError::Choice(why.to_owned()));
        if opts.part.pool_pages == 0 {
            return choice("the pools of K/V and keys need a number of pages");
        }
        let mut shape = super::shape_of(architecture, &gguf)?;
        let trained = u32::try_from(shape.n_ctx).ok().filter(|&n| n > 0).ok_or_else(|| {
            OpenError::Choice(format!(
                "the model's context length {} cannot be served",
                shape.n_ctx
            ))
        })?;
        // Past the trained context the positions are scaled by YaRN (#344).
        let scalable = shape.rotates_whole_context();
        let rope = &mut shape.attention.rope;
        let longest = crate::yarn::served_context(trained, rope.yarn, scalable, context);
        let context = context.clamp(1, longest);
        rope.yarn = crate::yarn::served(rope.yarn, scalable, context, trained);
        if opts.part.cells != context {
            return choice("the cells of a sequence are the context of the model");
        }
        // The sampler reads the logits on the device.
        opts.part.host_logits = false;
        // The parts read prompts layer by layer up to this many rows. A model that cannot
        // read them layer by layer (own rows below a micro-batch, exact K/V tiles) takes
        // steps on lent VRAM, whose frame carries the wide step's far copy and predictions;
        // it gets no pass rows to size its frames for passes.
        let pass_rows = plan::pass_rows_in_effect(opts.pass_rows, &opts.part, false);
        opts.pass_rows = pass_rows;
        opts.part.pass_rows = pass_rows;
        let weights = (architecture.tensors)(&gguf)?;
        let (placement, page_bytes) = place_in::<B>(&gguf, &shape, &weights, devices, &opts)?;
        let (layout, _map) = Layout::new(&gguf, &shape, &weights, &placement, None)?;
        let mut pinned = 0;
        let mut far_bytes = 0;
        let mut declared = Vec::with_capacity(devices.len());
        for (index, device) in devices.iter().enumerate() {
            let PartPlan { role, first, shares, head, peers } = placement.part(&shape, index);
            let layers = shares.len();
            // The part that holds the n-gram block drives the feed of its rows,
            // whose checkpoint keeps what the feed knows of a sequence.
            let feeds = role != super::Role::Worker
                && shape.lookup.as_ref().is_some_and(|g| {
                    g.layers.iter().any(|l| (first..first + layers).contains(&l.layer))
                });
            let part = PartShape { role, first, shares, head, peers };
            let (mp, plan) = (B::multiprocessors(device), B::frame_plan(device)?);
            let frame = Frame::new_for(&shape, &opts.part, &part, mp, &[], plan)?;
            far_bytes += frame.page_parts().0;
            let mut declares = frame.declared(&opts.part);
            if feeds {
                declares.checkpoint += ngram::saved_bytes(shape.lookup.as_ref());
            }
            declared.push(declares);
            let shares = if opts.serve == Serve::Stream {
                0
            } else {
                (frame.moe_layers * layout.per_layer as u64)
                    * layout.shapes[0].host_share_bytes(opts.part.max_rows.min(MAX_BATCH))
            };
            // What the CPU's job for a layer of a pass takes, one at a time: ordinary memory, which
            // the engine needs to run as well.
            let job = if opts.serve == Serve::Stream || frame.moe_layers == 0 {
                0
            } else {
                let features = Features::detect();
                let threads = || std::thread::available_parallelism().map_or(1, |n| n.get());
                let workers = opts.cpu_workers.unwrap_or_else(threads);
                shape
                    .moe_range(first..first + layers)
                    .map(|layer| {
                        let shape = &layout.shapes[layout.store_layer(index, layer)];
                        let width = shape.n_embd;
                        let rows = opts.part.wide_cpu_rows(u64::from(width)) as usize;
                        if RowsJob::takes(features, shape) {
                            RowsJob::most_bytes(width as usize, rows, workers)
                        } else {
                            LayerJob::most_bytes(features, shape, rows)
                        }
                    })
                    .max()
                    .unwrap_or(0) as u64
            };
            // The entries the store copies through are a ring of 256 KiB.
            pinned += frame.pinned_bytes(&opts.part) + shares + job + (256 << 10);
            // A peer without peer access to the part writes to it through host memory.
            if placement.tensor.as_ref().is_some_and(|t| t.route_of(index) == ares_gpu::Route::Host)
            {
                pinned += super::part::Part::<B>::mailbox_bytes(&frame);
            }
        }
        if opts.part.prune.is_some() {
            pinned += PruneMask::<B>::bytes(shape.n_moe(), shape.experts().count);
        }
        // The n-gram table is read from the file row by row as tokens need them, never held
        // whole; the cache of its rows, the buffers of its reads and the rows of the widest
        // step's gathers are the engine's memory to run, counted in `--ram`.
        let widest = opts.pass_rows.max(opts.part.max_rows);
        pinned += ngram::most_bytes(shape.lookup.as_ref(), opts.row_cache, widest);
        let lora_info = opts.part.lora.as_ref().map(|set| LoraModel {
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
        // The runtime keeps only the rank in its options, so that the frames of lent VRAM it
        // plans after the parts opened (`lend`) carry the temporary the parts' own do.
        let lora_set = opts.part.lora.take();
        opts.part.lora = lora_set.as_ref().map(|set| Arc::new(set.rank_only()));
        let n = placement.n_devices();
        let text = ModelText::new(name.into(), context, tokenizer, shape.n_embd as u32);
        let gguf = Arc::new(gguf);
        let rows = Arc::new(HostTable::mapped(gguf.clone(), TOKEN_EMBD)?);
        let n_vocab = shape.n_vocab as u32;
        let near = opts.part.near_pages();
        let far =
            (near < opts.part.pages()).then_some(FarPages { first: near, page_bytes: far_bytes });
        Ok(Self {
            gguf,
            architecture,
            shape,
            opts,
            placement,
            layout,
            text,
            meeting: parts::meeting::<B>(n),
            flow: OnceLock::new(),
            reports: Mutex::new(Vec::new()),
            pinned,
            page_bytes,
            far,
            declared,
            mtp: None,
            dflash: None,
            dflash_tap: crate::dflash::Tap::LayerInput,
            dflash_fused: None,
            mtp_report: Mutex::new(None),
            mtp_watch: Arc::default(),
            draft_device: None,
            away_report: Mutex::new(None),
            ordinals,
            uuids,
            usage: Usage::default(),
            stop: Arc::default(),
            log: None,
            rows,
            lone_rows: OnceLock::new(),
            pass_span: OnceLock::new(),
            drive_passes: OnceLock::new(),
            view: HeadView::new(n_vocab, n_vocab, None).map_err(OpenError::Choice)?,
            lora_set: Mutex::new(lora_set),
            lora_info,
            lora_bound: Mutex::new(HashSet::new()),
            lora_opened: AtomicUsize::new(0),
            gone: DropLatch::new(),
        })
    }

    /// Reads images through `projector`, whose tower runs on device part
    /// `device`. Refused for a projector whose rows are not the model's width,
    /// and for a model whose n-gram embedding hashes another token for an image
    /// cell than the pad token the chat's markers write. Before the runtime
    /// opens the parts.
    pub fn with_projector(
        mut self,
        projector: Arc<Projector>,
        device: usize,
    ) -> Result<Self, OpenError> {
        // The n-gram embedding hashes its image token for an image cell; the
        // record carries the pad token the chat's markers write there.
        let pad = self.text.image_pad();
        if let Some(ngram) = &self.shape.lookup
            && pad != Some(ngram.image_token)
        {
            return Err(OpenError::Choice(format!(
                "the n-gram embedding hashes token {} for an image cell, and the chat writes \
                 {pad:?} there",
                ngram.image_token
            )));
        }
        let devices = self.placement.n_devices();
        self.text
            .set_projector(projector, device, devices)
            .map_err(|why| OpenError::Choice(format!("the projector: {why}")))?;
        Ok(self)
    }

    /// The projector images are read through, if there is one.
    pub fn projector(&self) -> Option<&Arc<Projector>> {
        self.text.projector()
    }

    /// Gives every drafter of the model a draft vocabulary (`blocks/head.rs`):
    /// the output head's rows of its tokens come first, the drafters read only
    /// them, and the device of the head keeps the rows of the embedding table
    /// of only them. Before the runtime opens the parts.
    pub fn with_draft_vocabulary(mut self, tokens: &[u32]) -> Result<Self, OpenError> {
        let n = self.shape.n_vocab as u32;
        self.view = HeadView::new(n, n, Some(tokens)).map_err(OpenError::Choice)?;
        self.opts.part.head_order = self.view.order.clone();
        Ok(self)
    }

    /// Sends `log` the lines the owner should hear of while the model serves:
    /// the tier of experts in RAM giving memory back to the machine. Before
    /// the runtime opens the parts.
    pub fn with_log(mut self, log: Log) -> Self {
        self.log = Some(log);
        self
    }

    /// Ends the fills of the tiers once `stop` is set: the fill at the start
    /// ([`Mixture::serving`], [`Mixture::fill_from_heat`]) returns at its
    /// next turn with what it brought, and the empty slots are no longer
    /// filled while nothing runs. For an owner that may stop wanting the
    /// model while its tiers fill (a server that stops). Before the runtime
    /// opens the parts.
    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = stop;
        self
    }

    /// Keeps the usage profile of the model's experts in `dir` (see
    /// `usage.rs`): a profile that is there for this model file fills the
    /// tiers when the engine begins to serve ([`Mixture::serving`]), and the
    /// profile is written while the engine serves and when the model is
    /// dropped. `log` gets what the owner should hear of (a profile that
    /// cannot be written). Before the runtime opens the parts.
    pub fn with_usage_profile(mut self, dir: &std::path::Path, log: Log) -> Self {
        self.usage = Usage::open(dir, &self.gguf, &self.shape, log);
        self
    }

    /// The engine serves from now on: the heat of the experts becomes the
    /// usage profile's (the steps that measured the price of a step are no
    /// text), the tiers are filled from it, and the profile is kept, the
    /// empty slots filled whenever nothing runs. Call it once the runtime
    /// runs and before the first request; it returns when the tiers are
    /// filled, with what was found and filled; `None` without a profile, or
    /// before the runtime has opened the parts.
    pub fn serving(&self) -> Option<ProfileReport> {
        self.usage.serving(&self.stop)
    }

    /// Writes the usage profile now if steps ran since it was last written:
    /// its path, or why it could not be written; `None` when there was
    /// nothing to write.
    pub fn save_profile(&self) -> Option<Result<std::path::PathBuf, String>> {
        self.usage.save()
    }

    /// For tests: a handle that keeps the model's flow (the slots of experts in VRAM, the RAM
    /// tier and the far pools) until it is dropped, as a look of a watch of the memory does
    /// through its weak handle. `None` before the parts are open.
    pub fn hold_tiers(&self) -> Option<Box<dyn std::any::Any + Send>> {
        let flow = self.flow.get()?.clone();
        Some(Box::new(flow))
    }

    /// What says when the model's memory is free: the model itself (its usage profile is
    /// written then) and, once the parts are open, its flow, which holds the slots of
    /// experts in VRAM, the RAM tier and the far pools. Other threads can hold either a moment
    /// after the runtime's last handle has gone (a watch of the memory upgrades a weak handle of
    /// the flow for each look, the threads that log upgrade one of the model); the owner of the
    /// runtime waits on these before it gives the memory to another model.
    pub fn gone(&self) -> Vec<(&'static str, DropWatch)> {
        let mut watches = vec![("the model", self.gone.watch())];
        if let Some(flow) = self.flow.get() {
            watches.push(("the tiers of experts", flow.gone.watch()));
        }
        watches
    }

    /// Fills the tiers from the heat the steps so far left, in one sweep
    /// through the file at the pace of a start, as a start from a profile
    /// does: after a warm-up, so that VRAM holds the hottest experts of every
    /// layer before the first request. Returns what it brought and how long
    /// it took; `None` without a usage profile or before the engine serves.
    /// Call it while no request runs.
    pub fn fill_from_heat(&self) -> Option<(FillStats, Duration)> {
        self.usage.fill_from_heat(&self.stop)
    }

    /// What the fill of the empty slots did while nothing ran, and what the
    /// tiers of the model's layers hold; `None` without a usage profile.
    pub fn usage_stats(&self) -> Option<UsageStats> {
        self.usage.stats()
    }

    /// Gives the model its MTP block from `draft`, a file of the block as
    /// Strata packs it, or under the names of the model's own layers: windows then take the block's
    /// drafts, as many rows as `opts.part.window_rows` allows. The block runs
    /// on the device that holds the output head, in every placement, and its
    /// routed experts go through the expert store with the model's. Before the
    /// runtime opens the parts.
    /// Takes a DFlash drafter: windows then take its drafts as well, as many
    /// rows as `opts.part.window_rows` allows. It runs on the device that
    /// holds the output head: one device, the mixer of two devices on every
    /// layer, or the last device of a split by layers, to which the devices
    /// before send the taps of their layers (`opts.part.dflash_layers` names
    /// them before the placement). Before the runtime opens the parts.
    pub fn with_dflash(mut self, file: Arc<crate::dflash::File>) -> Result<Self, OpenError> {
        let choice = |why: String| Err(OpenError::Choice(why));
        if self.opts.part.window_rows < 2 {
            return choice("the DFlash drafter needs windows of at least two rows".into());
        }
        if self.opts.part.window_rows > MAX_BATCH {
            return choice(
                "a step that verifies drafts runs the decode kernels, which take eight rows".into(),
            );
        }
        let c = &self.shape;
        if let Err(e) = file.config.fits(c.n_embd, c.n_layer(), c.n_vocab) {
            return choice(e.to_string());
        }
        let tap = file.config.tap_for(c).map_err(|e| OpenError::Choice(e.to_string()))?;
        // A DFlash drafter reads taps of a step's rows, so a model placed for prompts
        // read layer by layer (its frames and its slot plan sized for passes) cannot take it:
        // the parts would open with the larger frames of a lent step, which the placement did
        // not count.
        if self.opts.part.pass_rows > 0 {
            return choice(format!(
                "the DFlash drafter reads taps of a step's rows, which a prompt read layer \
                 by layer does not give: the model was placed for passes of {} rows, open it \
                 with no pass rows",
                self.opts.part.pass_rows
            ));
        }
        let layers: Vec<usize> =
            file.config.target_layers.iter().map(|layer| *layer as usize).collect();
        if let Err(why) =
            dflash_layers_refusal(&self.placement, &self.opts.part.dflash_layers, &layers)
        {
            return choice(why);
        }
        self.dflash = Some(file);
        self.dflash_tap = tap.tap;
        Ok(self)
    }

    /// The model with the MTP block of `file`, its own or one of the block alone. The plan of the
    /// model has to count the block already ([`mtp_block`](crate::mixture::Options::mtp_block)):
    /// it is where the expert slots, the near pages and the widest step are told what is left
    /// beside it.
    pub fn with_mtp(mut self, file: Gguf) -> Result<Self, OpenError> {
        let choice = |why: &str| Err(OpenError::Choice(why.to_owned()));
        if self.opts.part.mtp_block.is_none() {
            return choice("an MTP block that the plan of the model does not count (`mtp_block`)");
        }
        if self.opts.part.window_rows < 2 {
            return choice("an MTP block needs windows of at least two rows");
        }
        if self.opts.part.window_rows > MAX_BATCH {
            return choice(
                "a step that verifies drafts runs the decode kernels, which take eight rows",
            );
        }
        let (c, n) = (&self.shape, self.placement.n_devices());
        let head = block_of(self.architecture, &file, &self.gguf)?;
        let weights = (self.architecture.tensors)(&self.gguf)?;
        let device = self.head_device();
        let layer = MtpExperts { block: &head, device };
        let (layout, _map) = Layout::new(&self.gguf, c, &weights, &self.placement, Some(&layer))?;
        // What the block keeps of a sequence (its slot and the carry) and of
        // a page (its K/V group and pooled keys), next to the head's part.
        let block = block_shape(c, &head);
        let block_opts = block_options(&self.opts.part);
        let frame = Frame::new(&block, &block_opts, &PartShape::whole(&block, 0..1, true), 1)?;
        // The block's K and V of a far page lie in host memory beside the model's.
        if let Some(far) = &mut self.far {
            far.page_bytes += frame.page_parts().0;
        }
        let mut declared = frame.declared(&block_opts);
        let part = &mut self.declared[device];
        let carry = block.wide() as u64 * 4;
        part.checkpoint += declared.checkpoint + carry;
        part.groups.append(&mut declared.groups);
        part.arrays += declared.arrays;
        // The block's host share and its staged rows and picks.
        if self.opts.serve != Serve::Stream {
            self.pinned += layout.shapes[0].host_share_bytes(MAX_BATCH);
        }
        self.pinned += u64::from(MAX_BATCH) * carry + (64 << 10);
        self.layout = layout;
        debug_assert!(device < n);
        drop((head, weights));
        self.mtp = Some(Arc::new(file));
        Ok(self)
    }

    /// Runs the model's drafter on `device`, which the model does not use: its
    /// weights, its keys and values and its step buffers lie there, with a copy
    /// of the draft head, and the device with the head drives it. The rows the
    /// drafter reads go there and its drafts come back (`pipeline::away`). After
    /// the drafter is given, before the runtime opens the parts. The DFlash
    /// drafter goes alone; the MTP block is not built there yet.
    pub fn with_draft_device<D: GpuDevice<Gpu = B>>(
        mut self,
        device: &D,
    ) -> Result<Self, OpenError> {
        let device = ares_gpu::device_of(device).clone();
        let choice = |why: String| Err(OpenError::Choice(why));
        if let Err(why) =
            draft_device_refusal(&self.placement, self.mtp.is_some(), self.dflash.is_some())
        {
            return choice(why);
        }
        let (_, uuid) = B::identity(&device);
        if let Some(index) = part_on(&self.ordinals, &self.uuids, device.ordinal(), uuid) {
            return choice(format!(
                "--draft-device {}: the model is on that device or its GPU (part {index}); the \
                 drafter goes to a device the model does not use",
                device.ordinal()
            ));
        }
        self.draft_device = Some(device);
        Ok(self)
    }

    /// What the drafter took on its own device, once the runtime has opened
    /// the parts; `None` for a drafter beside the head, or none.
    pub fn away_report(&self) -> Option<AwayReport> {
        self.away_report.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The model's tensors by role.
    fn tensors(&self) -> Result<Tensors<'_>, architectures::Error> {
        (self.architecture.tensors)(&self.gguf)
    }

    /// The device part that holds the final mixer and the output head.
    fn head_device(&self) -> usize {
        (0..self.placement.n_devices())
            .find(|d| self.placement.part(&self.shape, *d).head)
            .unwrap_or(0)
    }

    /// What the MTP block took on its device, once the runtime has opened
    /// the parts; `None` for a model without one.
    pub fn mtp_report(&self) -> Option<MtpReport> {
        *self.mtp_report.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the MTP block's steps took and how its drafts fared since the
    /// engine started.
    pub fn mtp_times(&self) -> MtpTimes {
        self.mtp_watch.lock().unwrap_or_else(|e| e.into_inner()).times
    }

    /// The newest chains the MTP block made, oldest first (the last 1024),
    /// and forgets them: for tests and measurements that compare its drafts
    /// with the reference's.
    pub fn take_mtp_chains(&self) -> Vec<MtpDrafted> {
        self.mtp_watch.lock().unwrap_or_else(|e| e.into_inner()).recent.drain(..).collect()
    }

    /// For tests: records on the head device the fused rows of every DFlash step, with the
    /// step's rows, for a comparison of the taps across placements. Before the runtime opens
    /// the parts.
    pub fn watch_dflash_fused(&mut self) -> DflashFused {
        let watch = Arc::new(Mutex::new(Vec::new()));
        self.dflash_fused = Some(watch.clone());
        watch
    }

    /// Renders chat prompts with `options`: whether the model thinks, and the
    /// variables a server passes to the chat template.
    pub fn with_chat_options(mut self, options: ChatOptions) -> Self {
        self.text.set_chat_options(options);
        self
    }

    /// The model's shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Where its layers lie, and what the plan counts on each device.
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// What the parts took, by device, once the runtime has opened them.
    pub fn reports(&self) -> Vec<PartReport> {
        let mut reports = self.reports.lock().unwrap_or_else(|e| e.into_inner()).clone();
        reports.sort_by_key(|r| r.index);
        reports
    }

    /// What the wide steps found missing and waited for since the engine started; `None`
    /// before the parts are open.
    pub fn wide_stats(&self) -> Option<WideStats> {
        let flow = self.flow.get()?;
        flow.fold_wide();
        Some(*flow.wide.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The counters of the reader of the model file (reads by class, bytes, latencies); `None`
    /// before the parts are open.
    pub fn read_stats(&self) -> Option<ares_io::Stats> {
        Some(self.flow.get()?.lock_feed().store.reader_stats())
    }

    /// The copies of the model's files that stopped giving reads since the engine started, as
    /// (the file, what it failed with), each once; empty before the parts are open.
    pub fn dropped_copies(&self) -> Vec<(std::path::PathBuf, String)> {
        let Some(flow) = self.flow.get() else { return Vec::new() };
        let mut dropped = flow.lock_feed().store.reader().dropped_copies();
        dropped.extend(flow.lock_ngram().reader().map(|r| r.dropped_copies()).unwrap_or_default());
        let mut said: Vec<(std::path::PathBuf, String)> = Vec::new();
        for copy in dropped {
            if said.iter().all(|(path, _)| *path != copy.path) {
                said.push((copy.path, copy.why));
            }
        }
        said
    }

    /// Starts to make the copies of the model's files that
    /// [`ModelCopies::make_own`](ares_io::ModelCopies::make_own) opened in the background, in the
    /// order the model uses them: the experts no tier holds, by their heat, then the rest of them,
    /// then the n-gram table. `news` gets what there is to say. It ends when what this returns is
    /// dropped, and holds nothing of the model: an unload need not wait for it. `None` without such
    /// copies, or before the parts are open.
    pub fn start_copies(
        self: &Arc<Self>,
        news: Box<dyn Fn(ares_io::CopyNews) + Send>,
    ) -> Result<Option<ares_io::Copier>, ares_io::Error> {
        let Some(flow) = self.flow.get() else { return Ok(None) };
        let mut readers = vec![flow.lock_feed().store.reader().activity()];
        readers.extend(flow.lock_ngram().reader().map(ares_io::Reader::activity));
        let of = |model: &std::sync::Weak<Self>| model.upgrade()?.flow.get().map(Arc::clone);
        let (order, steps) = (Arc::downgrade(self), Arc::downgrade(self));
        let parts = self.gguf.n_parts();
        let order = ares_io::CopyOrder {
            ranges: Box::new(move || {
                let mut ranges =
                    of(&order).map_or_else(Vec::new, |flow| flow.lock_feed().store.drive_order());
                // The file of an MTP block lies behind the model's own and has no copy.
                ranges.retain(|range| usize::from(range.file.0) < parts);
                ranges
            }),
            steps: Box::new(move || {
                of(&steps).map_or(0, |flow| flow.begun.load(Ordering::Relaxed))
            }),
        };
        let config = ares_io::CopierConfig::default();
        ares_io::Copier::start(&self.opts.copies, readers, order, config, news)
    }

    /// Whether the dropped copy `path` is one that Ares made. Its record says so then: the next load
    /// compares the copy and writes again what cannot be read.
    pub fn own_copy_failed(&self, path: &std::path::Path) -> bool {
        let Some((_, own)) = self.opts.copies.own().find(|(_, own)| own.path() == path) else {
            return false;
        };
        // A drive that takes no record either is found out by the next load.
        let _ = own.save();
        true
    }

    /// How often the predictions of steps of up to eight rows named an expert that no tier
    /// held and that was then picked, by kind of step, distance and place (see
    /// `ExpertStore::ahead_odds`); `None` before the parts are open.
    pub fn ahead_odds(&self) -> Option<[[(f32, f32); 16]; 4]> {
        Some(self.flow.get()?.lock_feed().store.ahead_odds())
    }

    /// How often the guesses of wide steps were then named, by class (see
    /// `ExpertStore::transit_odds`); `None` before the parts are open.
    pub fn guess_odds(&self) -> Option<[(f32, f32); 9]> {
        Some(self.flow.get()?.lock_feed().store.transit_odds())
    }

    /// The prompt steps read layer by layer since the engine started (passes, among them the
    /// steps of the own rows that copy the far K and V to a loan); `None` before the parts are
    /// open.
    pub fn passes(&self) -> Option<u64> {
        Some(self.flow.get()?.pass_count.load(std::sync::atomic::Ordering::Acquire))
    }

    /// For tests with [`WorkerLag::AwaitAsk`](super::WorkerLag::AwaitAsk): turns the hold of a pass on or off, so
    /// that a pass before the one a request must cut into (one that warms a checkpoint)
    /// can run free.
    pub fn set_await_ask(&self, on: bool) {
        if let Some(flow) = self.flow.get() {
            flow.await_ask_armed.store(on, std::sync::atomic::Ordering::Release);
        }
    }

    /// For tests with the layers lag: whether the last part of a split by layers has
    /// reached its hold; `None` before the parts are open.
    pub fn layers_lag_at(&self) -> Option<bool> {
        Some(self.flow.get()?.layers_lag_at.load(std::sync::atomic::Ordering::Acquire))
    }

    /// For tests with [`WorkerLag::BetweenLooks`](super::WorkerLag::BetweenLooks): whether the
    /// worker has reached its hold; `None` before the parts are open.
    pub fn between_looks(&self) -> Option<bool> {
        Some(self.flow.get()?.between_looks.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Per part, what its layers took and waited in the passes read so far (what the choice of
    /// the hand-over from one part to the next rests on); `None` before the parts are open.
    pub fn pass_stage_costs(&self) -> Option<Vec<StageReport>> {
        let costs = self.flow.get()?.pass_stage.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some(
            costs
                .iter()
                .map(|c| StageReport {
                    own: c.own_per_row(),
                    whole_wait: c.wait(0),
                    group_wait: c.group_wait(0),
                })
                .collect(),
        )
    }

    /// How the last pass of several groups on a split by layers was handed over, and what decided
    /// it: `true` for group by group, `false` for each device reading all its rows in turn;
    /// `None` before such a pass.
    pub fn pass_hand_over(&self) -> Option<(bool, String)> {
        let choice = self.flow.get()?.pass_choice.lock().unwrap_or_else(|e| e.into_inner()).clone();
        choice.map(|choice| (choice.groups, choice.why))
    }

    /// Whether a device has VRAM of its expert slots lent now (for wide steps or a pass);
    /// `None` before the parts are open.
    pub fn holds_loan(&self) -> Option<bool> {
        let flow = self.flow.get()?;
        let feed = flow.lock_feed();
        Some((0..self.placement.n_devices()).any(|d| feed.store.has_scratch(d)))
    }

    /// What the expert store counted since the last call; `None` before the
    /// parts are open.
    pub fn take_store_stats(&self) -> Option<StoreStats> {
        let flow = self.flow.get()?;
        let n_experts = self.shape.experts().count as u32;
        flow.fold_wide();
        let mut feed = flow.lock_feed();
        let (vram, ram) = self.layout.model_layers().fold((0, 0), |(vram, ram), at| {
            let (in_vram, in_ram) = feed.store.held(at);
            (vram + in_vram as u64, ram + in_ram as u64)
        });
        let layers: Vec<usize> = self.layout.model_layers().collect();
        let outside = experts_outside(&layers, self.layout.per_layer, n_experts, |at, e| {
            feed.store.holds(at, e)
        });
        let held = (vram, ram, outside);
        let (stats, ram_bytes) = (feed.store.take_stats(), feed.store.ram_bytes().0);
        // The totals take what the store counted while the feed is still held, so that
        // `expert_counts` never finds a count in neither.
        let mut totals = flow.totals.lock().unwrap_or_else(|e| e.into_inner());
        totals.ram_tier_bytes = ram_bytes;
        (totals.vram_experts, totals.ram_experts, totals.outside_experts) = held;
        totals.total_experts =
            self.layout.model_layers().len() as u64 * self.shape.experts().count as u64;
        totals.picks += stats.picks;
        totals.hits += stats.hits;
        totals.from_ram += stats.miss_from_ram;
        totals.from_disk += stats.miss_from_disk;
        totals.on_their_way += stats.miss_on_its_way;
        totals.cpu_experts += stats.cpu_experts;
        totals.read_in_place += stats.far_reads;
        totals.uploads += stats.uploads + stats.transit_uploads;
        totals.read_bytes +=
            stats.demand_read_bytes + stats.guess_read_bytes + stats.transit_read_bytes;
        totals.reads += stats.demand_reads
            + stats.guess_reads
            + stats.transit_reads
            + stats.transit_ahead_reads;
        totals.demand_reads += stats.demand_reads;
        totals.demand_read_us += (stats.demand_read_ms * 1e3) as u64;
        totals.wait_us += (stats.wait_ms * 1e3) as u64;
        for (total, ms) in totals.wait_last_us.iter_mut().zip(stats.wait_last_ms) {
            *total += (ms * 1e3) as u64;
        }
        totals.predicted += stats.predicted;
        totals.predicted_picked += stats.predicted_picked;
        // Wide steps read their predicted picks ahead through transit's guesses.
        totals.ahead_reads += stats.ahead_reads + stats.transit_ahead_reads;
        totals.ahead_read_bytes += stats.ahead_read_bytes;
        totals.ahead_used += stats.ahead_used + stats.transit_ahead_used;
        totals.ahead_wasted += stats.ahead_wasted + stats.transit_ahead_unused;
        totals.transit_admitted += stats.transit_admitted;
        totals.transit_adopted += stats.transit_adopted;
        totals.transit_guess_uploads += stats.transit_guess_uploads;
        totals.transit_guess_uploads_used += stats.transit_guess_uploads_used;
        drop(totals);
        drop(feed);
        Some(stats)
    }

    /// The slots of the experts in VRAM and in the RAM tier, over all layers,
    /// and the bytes of the RAM tier, as they are now (the RAM tier follows
    /// the memory the machine has); `None` before the parts are open.
    pub fn expert_slots(&self) -> Option<(usize, usize, u64)> {
        let flow = self.flow.get()?;
        let feed = flow.lock_feed();
        let (vram, ram) = self.layout.model_layers().fold((0, 0), |(v, r), at| {
            let (vram, ram) = feed.store.slots(at);
            (v + vram, r + ram)
        });
        let ram_bytes = feed.store.ram_bytes().0;
        Some((vram, ram, ram_bytes))
    }

    /// Of the RAM tier, the slots in ordinary memory, which no device reaches, and their bytes.
    pub fn ordinary_slots(&self) -> Option<(usize, u64)> {
        Some(self.flow.get()?.lock_feed().store.ordinary_slots())
    }

    /// What the expert store measured of serving a miss on this machine: per
    /// pair of types of the experts (gate and up, down), the seconds a CPU job
    /// takes per (expert, row) pair for one row and for eight, and per device
    /// the seconds of one upload (`None` before one was timed). `None` before
    /// the parts are open or without a CPU half.
    pub fn expert_costs(&self) -> Option<ExpertCosts> {
        let flow = self.flow.get()?;
        let feed = flow.lock_feed();
        let model = feed.store.cost_model()?;
        let cpu = model
            .timed_types()
            .into_iter()
            .map(|types| {
                let per = |pairs: usize| model.job_time(types, pairs).map(|t| t / pairs as f64);
                (types, per(1), per(8))
            })
            .collect();
        let devices = self.placement.n_devices();
        let upload = (0..devices).map(|d| feed.store.upload_time(d)).collect();
        Some(ExpertCosts { cpu, upload })
    }

    /// The slots of the MTP block's experts in VRAM and in the RAM tier;
    /// `None` without an MTP block or before the parts are open.
    pub fn mtp_slots(&self) -> Option<(usize, usize)> {
        self.mtp.as_ref()?;
        Some(self.flow.get()?.lock_feed().store.slots(0))
    }

    /// Brings the experts `experts_of(layer)` names for every layer with experts (by its number
    /// among them) into the tiers before anything is served, most wanted first, as far as the slots
    /// go (a recorded routing, or every expert for a model that fits); the
    /// MTP block is asked for as the layer behind the model's last. Call it
    /// while no request runs; `None` before the parts are open.
    pub fn fill(
        &self,
        experts_of: &mut dyn FnMut(usize) -> Vec<u32>,
    ) -> Option<Result<Fill, ModelError>> {
        let flow = self.flow.get()?;
        let placement = &self.placement;
        let c = &self.shape;
        Some(
            flow.lock_feed()
                .fill(
                    c.n_moe(),
                    c.experts().count,
                    &|layer, expert| placement.owner(layer, expert),
                    experts_of,
                )
                .map_err(ModelError::from),
        )
    }
}

impl<B: MixtureGpu> Mixture<B> {
    /// Whether the model on `devices` devices reads a prompt wider than the parts' own
    /// scratch layer by layer: asked for, with micro-batches the many-row kernels take, K and
    /// V without an exact pool (whose tiles convert per step for every layer at once), no
    /// DFlash drafter (which reads taps of a step's rows at some layers), and a
    /// placement the pass is built for.
    fn reads_layer_by_layer(&self) -> bool {
        self.opts.part.pass_rows > self.opts.part.own_rows()
            && reads_layer_by_layer(&self.opts.part, self.dflash.is_some())
    }

    /// The most rows of a micro-batch of a prompt read layer by layer, once the parts are
    /// open: the parts' own rows, or more where the expert slots lend the scratch of wider
    /// micro-batches for the pass (#409). `None` before the parts are open.
    pub fn pass_micro(&self) -> Option<u32> {
        Some(self.flow.get()?.pass_micro)
    }

    /// Everything besides the tokens that changes the bytes of a page or of a
    /// checkpoint as the device parts hand them out
    /// ([`ares_runtime::Durable::fingerprint`]):
    ///
    /// - the model's files and the MTP block's (size, header and samples
    ///   of the weights);
    /// - the formats of K and V, of the pooled keys and of the recurrent
    ///   state, and how the products of a prompt round;
    /// - what each device holds of every layer (its role, its heads, the
    ///   shared expert), since the bytes are laid out per device.
    ///
    /// How a missed expert is served is not in it: the CPU's sums of a miss
    /// differ from a device's by rounding, as two runs differ in their misses.
    fn state_fingerprint(&self) -> Vec<u8> {
        let mut out =
            model::fingerprint_files(self.architecture.name, &self.gguf, self.mtp.as_deref());
        let o = &self.opts.part;
        let settings = format!(
            "kv {:?} keys {:?} state {:?} precision {:?} mtp {:?}",
            o.kv,
            o.keys,
            o.state,
            o.precision,
            self.mtp.as_ref().map(|_| MTP_KV)
        );
        out.extend_from_slice(settings.as_bytes());
        // K and the indexer's keys are stored rotated: another scaling is another store.
        if let Some(yarn) = &self.shape.attention.rope.yarn {
            out.extend_from_slice(format!(" yarn {yarn:?}").as_bytes());
        }
        for device in 0..self.placement.n_devices() {
            let PartPlan { role, first, shares, head, .. } =
                self.placement.part(&self.shape, device);
            out.push(0xff);
            out.extend_from_slice(format!("{role:?} {first} {head}").as_bytes());
            for share in shares {
                out.extend_from_slice(&share.heads.start.to_le_bytes());
                out.extend_from_slice(&share.heads.end.to_le_bytes());
                out.push(u8::from(share.shared));
            }
        }
        out
    }
}

impl<B: MixtureGpu> Model for Mixture<B> {
    text_half!();

    fn vocab(&self) -> u32 {
        self.shape.n_vocab as u32
    }

    fn split(&self) -> Split {
        match (&self.placement.tensor, self.placement.n_devices()) {
            (Some(_), _) => Split::Shared,
            (None, 1) => Split::Single,
            (None, _) => Split::Layer,
        }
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
        // A split by layers hands the residual of all rows of a step over at
        // once, in a ring of two parcels; the devices that share every layer
        // write to each other themselves.
        match self.split() {
            Split::Layer => LinkSpec {
                sum_values: 0,
                lane_slots: pass::PARCELS as u32,
                lane_values: self.opts.part.max_rows * self.shape.wide() as u32,
            },
            _ => LinkSpec::default(),
        }
    }

    fn saves_inside_steps(&self) -> u32 {
        // A pass saves each layer's state as it goes past a checkpoint, between two
        // micro-batches, each wider than the decode kernels take.
        match self.pass_span.get() {
            Some(&span) if span > 0 => 2 * MAX_BATCH,
            _ => 0,
        }
    }

    fn steps_wait_for_fetches(&self) -> bool {
        // An expert that no tier in VRAM holds is brought while the step
        // waits for it.
        true
    }

    fn pauses_wide_steps(&self) -> bool {
        // A pass pauses between two micro-batches once the record's time has
        // passed.
        self.pass_span.get().is_some_and(|&span| span > 0)
    }

    fn passes_read_the_drive(&self) -> bool {
        self.drive_passes.get().is_some_and(|&drive| drive)
    }

    fn pinned_ram(&self) -> u64 {
        // The MTP block reads the embedding row of a drafted token from page-locked RAM.
        let kept = match self.mtp {
            Some(_) => u64::from(self.view.rows) * self.rows.shape().row_bytes(),
            None => 0,
        };
        self.pinned + self.text.pinned_ram() + kept
    }

    fn expert_stats(&self) -> Option<ExpertStats> {
        self.take_store_stats()?;
        let totals = self.flow.get()?.totals.lock().unwrap_or_else(|e| e.into_inner());
        Some(*totals)
    }

    fn vram_beside_booked(&self) -> Vec<(u32, i64)> {
        let mut beside = self.flow.get().map_or_else(Vec::new, |flow| flow.vram_since_booked());
        beside.extend(self.away_report().map(|away| (away.ordinal, away.taken as i64)));
        beside
    }

    fn drive_reads(&self) -> Vec<ares_api::DriveReads> {
        self.flow.get().map(|flow| flow.drive_reads()).unwrap_or_default()
    }

    fn model_copies(&self) -> Vec<ares_api::ModelCopy> {
        let of = |(_, own): (usize, Arc<ares_io::OwnCopy>)| ares_api::ModelCopy {
            drive: own.drive().name.clone(),
            file: own.path().file_name().unwrap_or_default().to_string_lossy().into_owned(),
            wanted: own.wanted(),
            ready: own.ready(),
        };
        self.opts.copies.own().map(of).collect()
    }

    fn expert_counts(&self) -> Option<ExpertCounts> {
        // What the store and the wide steps counted and the totals have not taken yet, beside
        // the totals: both under the feed lock, under which the totals take them, so that each
        // count is in one of them. Nothing is taken: `take_store_stats` keeps its meaning.
        let flow = self.flow.get()?;
        let feed = flow.lock_feed();
        let (store, wide) = (feed.store.stats(), feed.wide());
        let totals = flow.totals.lock().unwrap_or_else(|e| e.into_inner());
        let found = wide.picked - wide.missing;
        Some(ExpertCounts {
            picks: totals.picks + store.picks + found,
            hits: totals.hits + store.hits + found,
            from_ram: totals.from_ram + store.miss_from_ram,
            from_disk: totals.from_disk + store.miss_from_disk,
            on_their_way: totals.on_their_way + store.miss_on_its_way,
            wait_us: totals.wait_us + (store.wait_ms * 1e3) as u64 + wide_wait_us(wide),
        })
    }

    fn far_block_stats(&self) -> Option<ares_api::FarBlockStats> {
        let flow = self.flow.get()?;
        if flow.far_totals.is_empty() {
            return None;
        }
        let mut sum = ares_gpu::FarCounters::default();
        for totals in &flow.far_totals {
            sum += totals.read();
        }
        Some(ares_api::FarBlockStats {
            reads: sum.lookups,
            hits: sum.hits(),
            copies: sum.copied,
            short: u64::from(sum.short),
            in_place: sum.in_place,
        })
    }

    fn max_rows(&self) -> u32 {
        // Once the parts are open: the rows the slots can lend for, a prompt read layer by
        // layer's or a lent step's.
        match (self.pass_span.get(), self.lone_rows.get()) {
            (Some(&pass), _) if pass > 0 => pass,
            (_, Some(&lone)) => lone,
            _ => self.opts.part.max_rows.max(self.opts.pass_rows),
        }
    }

    fn prompt_rows(&self) -> u32 {
        self.opts.part.own_rows()
    }

    fn own_rows(&self) -> u32 {
        self.opts.part.own_rows()
    }
    fn logit_rows(&self) -> u32 {
        self.opts.part.logit_rows
    }

    fn draft_rows(&self) -> u32 {
        self.opts.part.window_rows
    }

    fn drafters(&self) -> Vec<Drafter> {
        let dflash = self.dflash.as_ref().map(|file| file.config.drafts() as u32);
        step::drafters(self.mtp.is_some(), dflash, self.opts.part.window_rows)
    }

    /// The MTP block's experts are lent to a prompt read alone (`expert_store/scratch.rs`):
    /// its links would find none of them in VRAM.
    fn drafters_paused(&self) -> bool {
        self.flow
            .get()
            .is_some_and(|flow| flow.drafter_lent.load(std::sync::atomic::Ordering::Acquire))
    }

    fn attention_span(&self) -> u32 {
        indexer_of(&self.shape).dense_limit() as u32
    }

    fn attention_tree_rows(&self) -> Option<u32> {
        Some(indexer_of(&self.shape).dense_limit() as u32)
    }

    fn draft_trees(&self) -> bool {
        self.opts.part.trees
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        Some(model::prefix_cache(&self.declared))
    }

    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        model::durable(&self.declared, cells_per_page, || self.state_fingerprint())
    }

    fn far_pages(&self) -> Option<FarPages> {
        self.far
    }

    fn far_price(&self) -> Option<ares_runtime::FarPrice> {
        self.opts.part.far_price
    }

    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        match self.flow.get() {
            Some(flow) => flow.make_room(live, false),
            None => Ok(0),
        }
    }

    fn make_room_past_allowances(&self, live: &[bool]) -> Result<u64, ModelError> {
        match self.flow.get() {
            Some(flow) => flow.make_room(live, true),
            None => Ok(0),
        }
    }

    fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        self.flow.get()?.far_page_beside(free)
    }

    fn make_room_for_places(&self, short: u64) -> Result<(), ModelError> {
        match self.flow.get() {
            Some(flow) => flow.make_room_for_places(short),
            None => Ok(()),
        }
    }

    fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        match self.flow.get() {
            Some(flow) => flow.before_step(record),
            None => Ok(()),
        }
    }

    fn prompt_ahead(&self, slot: u32, position: u64, tokens: &[u32]) {
        if let Some(flow) = self.flow.get() {
            let position = u32::try_from(position).unwrap_or(u32::MAX);
            flow.lock_ngram().hint(slot, position, tokens.to_vec());
        }
    }

    fn prompt_waits(&self, slot: u32, position: u64, before: &[u32], tokens: &[u32]) {
        if let Some(flow) = self.flow.get() {
            let position = u32::try_from(position).unwrap_or(u32::MAX);
            // Rows that cannot be asked for ahead are asked for by the step, which says why.
            let _ = flow.lock_ngram().prompt_waits(slot, position, before, tokens);
        }
    }

    fn prompt_left(&self, slot: u32) {
        if let Some(flow) = self.flow.get() {
            flow.lock_ngram().prompt_left(slot);
        }
    }

    fn draft_ahead(&self, nodes: &[(u32, u32, f32)]) {
        if let Some(flow) = self.flow.get() {
            flow.draft_ahead(nodes);
        }
    }

    fn idle(&self) {
        if let Some(flow) = self.flow.get() {
            flow.idle();
        }
    }

    /// The MTP block follows the rows of a step at the start of the next record, from the
    /// residual the step left: in a step wider than the parts' own scratch that lies in the
    /// VRAM the expert slots lent, which goes back when the engine idles. (A pass copies the
    /// rows its block has not followed to the own scratch.)
    fn follow_is_due(&self) -> bool {
        self.mtp.is_some()
            && self.flow.get().is_some_and(|f| f.on_loan.load(std::sync::atomic::Ordering::Acquire))
    }

    fn measuring(&self, on: bool) {
        // The measurement's picks are no text's: the heat learns nothing from
        // them, and keeps what the usage profile or the requests gave it.
        if let Some(flow) = self.flow.get() {
            flow.lock_feed().store.learn(!on);
        }
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        // The attention kernels store 128 cells per entry; `open` refuses any
        // other page size.
        (0..self.placement.n_devices())
            .fold(PageLayout::new(self.placement.n_devices(), cells_per_page), |layout, device| {
                layout.per_page(device, "K, V and keys", self.page_bytes[device])
            })
    }

    fn open(&self, cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> {
        B::open_cuda(self, cx)
    }

    fn open_vulkan(
        &self,
        cx: DeviceContext<'_, Vulkan>,
    ) -> Result<Box<dyn DeviceModel<Vulkan>>, ModelError> {
        B::open_vulkan(self, cx)
    }

    fn abandon(&self, part: usize) {
        // The parts rendezvous while they open: one that cannot be built must
        // not leave the others waiting for it at the meeting.
        self.meeting.fail(format!("device part {part} could not be built"));
    }
}

impl<B: MixtureGpu> Mixture<B> {
    /// Records the pairs one part bound, and once every part has opened checks that every
    /// adapter pair was bound somewhere and drops the host's dequantized copies.
    pub(super) fn note_lora_part(&self, part: &Part<B>) -> Result<(), ModelError> {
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

    /// [`Model::open`] on a device of the model's backend.
    pub(crate) fn open_here(
        &self,
        cx: DeviceContext<'_, B>,
    ) -> Result<Box<dyn DeviceModel<B>>, ModelError> {
        self.open_part(cx).inspect_err(|error| self.meeting.fail(error.to_string()))
    }
}

/// The experts of the model's layers that no tier holds: `layers` are the store's layers of
/// the model, `per_layer` of them for each layer of the model (one per device when the devices
/// share every layer, each holding its own experts of it), and `holds(at, e)` says whether
/// store layer `at` holds expert `e` in VRAM or RAM. An expert counts once for its layer, as
/// outside only when no device's store layer holds it.
fn experts_outside(
    layers: &[usize],
    per_layer: usize,
    n_experts: u32,
    holds: impl Fn(usize, u32) -> bool,
) -> u64 {
    layers
        .chunks(per_layer.max(1))
        .map(|group| (0..n_experts).filter(|e| !group.iter().any(|at| holds(*at, *e))).count())
        .sum::<usize>() as u64
}

/// Whether the tiers start with a place for every expert of the model's layers: `layers` are
/// the store's layers of the model, `per_layer` of them for each layer of the model (one per
/// device when the devices share every layer), and `slots(at)` the slots store layer `at`
/// starts with in VRAM and in RAM. Else a pass of a prompt reads experts from the drive
/// ([`Model::passes_read_the_drive`]).
fn places_for_every_expert(
    layers: &[usize],
    per_layer: usize,
    n_experts: u32,
    slots: impl Fn(usize) -> (usize, usize),
) -> bool {
    layers.chunks(per_layer.max(1)).all(|group| {
        let places: usize = group.iter().map(|at| slots(*at)).map(|(vram, ram)| vram + ram).sum();
        places >= n_experts as usize
    })
}

/// The part of a model on the devices `ordinals` (the GPUs `uuids`, in the order of its parts)
/// that is on the device `ordinal`, or on its GPU `uuid` through another driver; `None` where the
/// device is one the model does not use. A UUID of zeros, which some drivers give, says nothing.
fn part_on(ordinals: &[u32], uuids: &[[u8; 16]], ordinal: u32, uuid: [u8; 16]) -> Option<usize> {
    let known = uuid != [0; 16];
    ordinals.iter().zip(uuids).position(|(o, u)| *o == ordinal || (known && *u == uuid))
}

/// Why a mixture split by layers cannot take a DFlash drafter whose target layers its options
/// did not name, or `Ok(())` where they match or no layer split holds the taps.
fn dflash_layers_refusal(
    placement: &Placement,
    named: &[usize],
    target: &[usize],
) -> Result<(), String> {
    if placement.tensor.is_none() && placement.n_devices() > 1 && named != target {
        return Err(format!(
            "a mixture split by layers counts its DFlash drafter's taps when it is placed: the \
             options must name the drafter's target layers {target:?}, not {named:?}"
        ));
    }
    Ok(())
}

/// Why a mixture cannot run its DFlash drafter on a device of its own under `placement` or
/// without that drafter, or `Ok(())` when its own device is allowed.
fn draft_device_refusal(placement: &Placement, mtp: bool, dflash: bool) -> Result<(), String> {
    if mtp {
        return Err("--draft-device: the MTP block on a device of its own is not built yet; the \
                    DFlash drafter goes there"
            .into());
    }
    if !dflash {
        return Err("--draft-device without a model drafter does nothing".into());
    }
    if placement.tensor.is_none() && placement.n_devices() > 1 {
        return Err(
            "--draft-device: a mixture split by layers keeps its DFlash drafter on the device \
             with the output head, not on a card of its own"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixture::placement::DevicePlan;

    /// A mixture split by layers keeps its DFlash drafter on the device with the head; a
    /// `--draft-device` is refused in plain words. One device still allows a drafter of its own.
    #[test]
    fn with_draft_device_refuses_a_layer_split() {
        let plan = |head: bool| DevicePlan {
            layers: 0..4,
            head,
            weights: 0,
            state: 0,
            pools: 0,
            step: 0,
            slots: 0,
            room: 0,
            experts: 0,
        };
        let layer = Placement {
            devices: vec![plan(false), plan(true)],
            tensor: None,
            trial: None,
            layers: None,
        };
        let said = draft_device_refusal(&layer, false, true).unwrap_err();
        assert!(said.contains("split by layers") && said.contains("card of its own"), "{said}");
        assert!(said.contains("output head"), "{said}");
        let one = Placement { devices: vec![plan(true)], tensor: None, trial: None, layers: None };
        assert!(draft_device_refusal(&one, false, true).is_ok());
    }

    /// A layer split refuses a DFlash drafter whose target layers its options did not name, as
    /// placement counted its taps from them. Matching layers pass, and one device needs none.
    #[test]
    fn with_dflash_refuses_a_layer_split_without_the_drafters_target_layers() {
        let plan = |head: bool| DevicePlan {
            layers: 0..4,
            head,
            weights: 0,
            state: 0,
            pools: 0,
            step: 0,
            slots: 0,
            room: 0,
            experts: 0,
        };
        let layer = Placement {
            devices: vec![plan(false), plan(true)],
            tensor: None,
            trial: None,
            layers: None,
        };
        let said = dflash_layers_refusal(&layer, &[], &[1, 3]).unwrap_err();
        assert!(said.contains("split by layers") && said.contains("target layers"), "{said}");
        assert!(said.contains("[1, 3]"), "{said}");
        assert!(dflash_layers_refusal(&layer, &[1, 3], &[1, 3]).is_ok());
        assert!(dflash_layers_refusal(&layer, &[1, 5], &[1, 3]).is_err());
        let one = Placement { devices: vec![plan(true)], tensor: None, trial: None, layers: None };
        assert!(dflash_layers_refusal(&one, &[], &[1, 3]).is_ok());
    }

    /// The drafter's own device is refused where the model has a part on it, by its number or,
    /// on Vulkan, by its GPU: one card listed once for each of two drivers (RADV and AMDVLK)
    /// is one GPU under two numbers.
    #[test]
    fn a_device_of_the_models_gpu_is_not_a_device_of_its_own() {
        let (a, b, c) = ([1; 16], [2; 16], [3; 16]);
        assert_eq!(super::part_on(&[0, 2], &[a, b], 2, b), Some(1));
        assert_eq!(
            super::part_on(&[0, 2], &[a, b], 1, a),
            Some(0),
            "the first's GPU, another number"
        );
        assert_eq!(super::part_on(&[0, 2], &[a, b], 1, c), None);
        assert_eq!(super::part_on(&[0], &[[0; 16]], 1, [0; 16]), None, "zeros say nothing");
        assert_eq!(super::part_on(&[0], &[[0; 16]], 0, [0; 16]), Some(0));
    }

    /// Two devices that share every layer hold their own experts of it, each in a store layer
    /// of its own: an expert one of them holds is not outside, though the other's store layer
    /// lacks it (the gauge counted 9900 of 10 240 experts outside on two cards, #248).
    #[test]
    fn an_expert_counts_as_outside_only_when_no_device_holds_it() {
        // Two layers of four experts on two devices: store layers 0 and 1 are the first
        // layer's, 2 and 3 the second's. The first device holds experts 0 and 1, the second 2.
        let holds = |at: usize, e: u32| match at % 2 {
            0 => e < 2,
            _ => e == 2,
        };
        assert_eq!(super::experts_outside(&[0, 1, 2, 3], 2, 4, holds), 2);
        // One store layer a layer: each counts on its own.
        assert_eq!(super::experts_outside(&[0, 1], 1, 4, holds), 2 + 3);
    }

    /// A layer has a place for every expert when its store layers' slots in VRAM and RAM
    /// together reach its experts; one layer short is enough for passes to read the drive.
    #[test]
    fn the_tiers_place_every_expert_only_when_every_layer_has_room() {
        // Two layers of 8 experts on two devices: store layers 0 and 1 are the first layer's.
        let even = |_: usize| (3, 1);
        assert!(super::places_for_every_expert(&[0, 1, 2, 3], 2, 8, even));
        let short = |at: usize| if at == 3 { (2, 1) } else { (3, 1) };
        assert!(!super::places_for_every_expert(&[0, 1, 2, 3], 2, 8, short));
        // One store layer a layer: each must hold all 8 on its own.
        assert!(!super::places_for_every_expert(&[0, 1], 1, 8, even));
        assert!(super::places_for_every_expert(&[0, 1], 1, 4, even));
    }
}
