//! Loading a dense model, all of it on the devices, through the dense pipeline: a `qwen35`
//! model (Qwen3.5, Qwen3.8 27B) and a `qwen4exp` file without experts (a dense Qwen4, Q8 of
//! `docs/dev/architecture/pipelines.md`), one load for every dense architecture;
//! what the pipeline does not run of a shape is refused by its name.
//!
//! The phases are the skeleton's ([`super::phases`]): the plan, what can be
//! refused before a device is touched ([`Asked`]); the devices, then on them
//! the split, the shares of a split, the context, the plan in the log and the
//! model built ([`DenseLoad`]); the budget, the start ([`super::start`], where
//! the runtime's warm-up measures the price of a step) and what each device
//! took ([`DensePlaced`]). Which devices, which split, which shares and how much
//! context are decided by an estimate of what each device takes
//! ([`Estimate`], in `ares-model`): the runtime reserves the pages of sequence
//! state before the model's parts are built, and a part's sizes cannot be
//! asked without a device. After the load the log states what each part
//! really took next to the estimate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ares_core::units::Bytes;
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_gpu::GpuDevice;
use ares_model::dense::{
    Dense, EmbeddingReport, Estimate, Footprint, Options, Placement, Spread, WIDE_ROWS,
    checkpoint_bytes, draft_window_limit, fit_shares, may_gain, wide_steps,
};
use ares_model::mixture::MixtureGpu;
use ares_model::pipeline::Shape;
use ares_model::vision::{self, Projector};
use ares_runtime::{Backend, Runtime, RuntimeConfig, SsdConfig, worth};
use ares_tokenizer::Tokenizer;

use super::devices::{
    DeviceFacts, Held, Opened, describe_links, facts, hold_devices, ordinals, tower_of,
};
use super::files::{
    chat_options, drafter_files, lora_set, mtp_takes_part, open_projector, read_vocabulary,
};
use super::host_heap::{Booking, HeapCap};
use super::phases::{self, Built, Pipeline, Placed};
use super::products::{
    dflash_layouts_line, gangs_line, layouts_line, mixer_reads_line, probes_line, products_line,
};
use super::ram::{Budget, Rest};
use super::split;
use super::start::Engine;
use super::{
    LoadError, Loaded, VRAM_HEADROOM, join, log_all_in_vram, log_context, model_error, refuse,
    shares_text, short,
};
use crate::models::Site;
use crate::plan::{
    self, AttentionShares, CELLS_PER_PAGE, DEFAULT_PARALLEL, DEFAULT_WINDOW, LoadOptions, Room,
    SplitKind,
};

/// How the log and the refusals name the model of `gguf`.
fn named(gguf: &Gguf) -> String {
    format!("a dense {} model", gguf.architecture().unwrap_or_default())
}

/// Why a model of this shape does not draft with a DFlash drafter, where it does not.
fn no_dflash(shape: &Shape) -> Option<&'static str> {
    (shape.n_stream > 1).then_some(
        "a DFlash drafter does not read a residual of several streams on the dense pipeline yet",
    )
}

/// The shape of the model of `gguf` as the load plans with it: its whole context (an attention
/// with an indexer reads the cells the indexer selects past its dense limit, Q7).
fn planned(gguf: &Gguf) -> Result<Shape, LoadError> {
    Ok(Estimate::new(gguf).map_err(model_error)?.shape().clone())
}

/// The dense limit of the model's indexer, where its attention has one.
fn dense_limit(shape: &Shape) -> Option<usize> {
    (0..shape.n_layer()).find_map(|layer| shape.indexer(layer)).map(|ix| ix.dense_limit())
}

/// The streams of the residual and the indexer, for the model's line in the log.
fn streams_note(shape: &Shape) -> String {
    let mut note = String::new();
    if shape.n_stream > 1 {
        note += &format!(
            " in {} streams (a mixer of rank {})",
            shape.n_stream,
            shape.stream_mix.rank()
        );
    }
    if let Some(limit) = dense_limit(shape) {
        note += &format!(
            ", attention with an indexer: a row past its dense limit of {limit} cells reads the \
             cells the indexer selects"
        );
    }
    note
}

/// Loads a dense model from `gguf`, which is open, with `options` at `site`; `begun`
/// is when the load began. The phases are the skeleton's ([`phases::run`]).
pub(super) fn load(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    let load = DenseLoad { gguf, options, site, ordinals: 0 };
    phases::run(load, options, site, begun)
}

/// The dense load of a model, as the skeleton's phases ([`Pipeline`]).
struct DenseLoad<'a> {
    gguf: Gguf,
    options: &'a LoadOptions,
    site: &'a Site,
    /// The devices the operator named, or all, as [`hold_devices`] found them.
    ordinals: usize,
}

/// What the plan of a dense load read.
struct DensePlan {
    config: Shape,
    asked: Asked,
    /// Whether K and V of all but the first pages lie in page-locked RAM.
    kv_in_ram: bool,
    /// The LoRA adapters loaded with the model.
    lora: Option<Arc<ares_model::lora::LoraSet>>,
    /// The wish for the context when `--context` names none.
    wish: plan::Wish,
    /// The least context a device is chosen for.
    smallest: u32,
}

impl Pipeline for DenseLoad<'_> {
    type Plan = DensePlan;

    fn plan(&mut self) -> Result<DensePlan, LoadError> {
        let config = planned(&self.gguf)?;
        tracing::info!(
            "model: {}, {} blocks of width {}{}, {} tokens, trained for a context of {}, {}",
            named(&self.gguf),
            config.n_layer(),
            config.n_embd,
            streams_note(&config),
            config.n_vocab,
            config.n_ctx,
            if config.n_nextn == 1 { "with an MTP block" } else { "no MTP block" },
        );
        let asked = Asked::read(&self.gguf, &config, self.options, false)?;
        // Where K and V lie is the attention's kind (Q9): an attention with an indexer reads a
        // bounded number of cells a row, so the K and V of all but the first pages lie in
        // page-locked RAM.
        let kv_in_ram = plan::AttentionKind::of(&self.gguf).kv_in_ram();
        let lora = lora_set(&self.gguf, self.options)?;
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, self.options.parallel);
        let smallest = plan::smallest_context(self.options, wish);
        Ok(DensePlan { config, asked, kv_in_ram, lora, wish, smallest })
    }

    fn hold_devices(&mut self, _plan: &DensePlan) -> Result<Vec<Held>, LoadError> {
        let (ordinals, held) = hold_devices(self.options)?;
        self.ordinals = ordinals.len();
        Ok(held)
    }

    fn place<D: GpuDevice>(
        self,
        plan: DensePlan,
        mut held: Vec<Held>,
        mut devices: Vec<D>,
    ) -> Result<Built<impl Placed, D>, LoadError>
    where
        D::Gpu: MixtureGpu + Backend,
    {
        let DenseLoad { gguf, options, site, .. } = self;
        let DensePlan { config, asked, kv_in_ram, lora, wish, smallest } = plan;
        let parallel = asked.parallel;
        // The image tower's VRAM is held back on the device that runs it before anything is
        // planned there.
        let tower_bytes = asked.projector.as_ref().map_or(0, Projector::vram_bytes);
        let mut tower_at = asked.projector.as_ref().map(|p| tower_of(&held, p.home()));
        if let Some(t) = tower_at {
            held[t].room = held[t].room.saturating_sub(tower_bytes);
        }
        let mut part_options = asked.part_options(options)?;
        part_options.lora = lora.clone();
        // The merges of a tensor split are not built on Vulkan.
        let tensor_split = held.iter().all(|h| h.device.cuda().is_some());
        let mut plan = Planning {
            tensor_split,
            estimate: Estimate::for_options(&gguf, &part_options).map_err(model_error)?,
            part: &part_options,
            parallel,
            smallest,
            wish,
            kv_in_ram,
            tower_ram: asked.projector.as_ref().map_or(0, Projector::pinned_bytes),
            tower: tower_at
                .filter(|_| {
                    asked.projector.as_ref().is_some_and(|p| p.home() == vision::Home::Vram)
                })
                .map(|at| (at, tower_bytes)),
            heap: HeapCap::of_held(&held, gguf.file_size()),
        };

        // Which devices, and how the model is spread over them.
        let (split, why_split) = plan.split(options, &facts(&held), self.ordinals)?;
        if split == SplitKind::Single {
            if options.shares.is_some() {
                return Err(refuse(
                    "--shares is for a split over several devices, and there is one",
                ));
            }
            if held.len() > 1 {
                let chosen = plan.single_device(&facts(&held))?;
                let mut keep = held.swap_remove(chosen);
                devices = vec![devices.swap_remove(chosen)];
                // The tower runs on the one device left.
                if let Some(t) = tower_at
                    && t != chosen
                {
                    keep.room = keep.room.saturating_sub(tower_bytes);
                }
                tower_at = tower_at.map(|_| 0);
                held = vec![keep];
                plan.heap = HeapCap::of_held(&held, gguf.file_size());
            }
        }
        if options.attention != AttentionShares::ByContext && split != SplitKind::Tensor {
            return Err(refuse(format!(
                "shares of the attention heads are for a tensor split, where every device holds \
                 heads of every attention block{}",
                if tensor_split { "" } else { ", which is not built on Vulkan" }
            )));
        }
        let known = facts(&held);
        let (spread, why_shares, to_keep) = match split {
            SplitKind::Single => {
                let (spread, why) = plan.spread(options, site, &known, split)?;
                (spread, why, None)
            }
            _ => {
                let key = SplitKey::of(
                    &gguf,
                    devices.iter().map(split::identity::<D::Gpu>).collect(),
                    held[0].device.backend(),
                    options,
                    plan.wish,
                    &part_options,
                    split,
                );
                plan.spread_of(options, site, &known, split, &key)?
            }
        };
        describe_links(&held)?;
        let placement = plan.estimate.place(&spread, &part_options).map_err(model_error)?;
        if asked.vocabulary.is_some() && placement.draft.is_none() {
            return Err(refuse(
                "a draft vocabulary is for the model's drafter, and with windows of one row \
                 (--window) nothing drafts",
            ));
        }
        let footprint = plan.footprint_of(&placement, &known);
        let fit = plan.pages_that_fit(&known, &footprint);

        // Context: tokens of state for all sequences together, and the first pages whose K and V
        // stay in VRAM where the rest lie in RAM.
        let (context, why_context, near, default_line) = if kv_in_ram {
            let in_ram =
                plan.context_in_ram(options, &config, site, &known, &footprint, &placement)?;
            (in_ram.context, in_ram.why, in_ram.near, in_ram.default_line)
        } else {
            let (context, why, line) = plan.context(options, site, &known, &footprint, fit)?;
            (context, why, Near::all(), line)
        };
        // Wider steps for a prompt, from what the context leaves.
        let pages = plan::pool_pages(context, parallel);
        let on_cuda = |h: &Held| h.device.backend() == plan::Backend::Cuda.name();
        let split_pays = held.iter().all(on_cuda);
        let wide = plan.wide_steps(options, &known, &placement, (pages, near.pages), split_pays);
        let wide = match wide {
            Some(wide) if plan.widens(&devices, &known, &wide)? => Some(wide),
            _ => None,
        };
        let narrow_rows = part_options.max_rows;
        let max_rows = if wide.is_some() { WIDE_ROWS } else { narrow_rows };
        let footprint = wide.map_or(footprint, |wide| wide.footprint);
        let (trained, file) = (config.n_ctx as u32, config.attention.rope.yarn);
        let scalable = config.rotates_whole_context();
        let served = super::served_context(options, trained, file, scalable);
        super::log_rope(options, trained, file, scalable, served);
        let longest = context.min(served);
        let pages = plan::pool_pages(context, parallel);
        if let Some((file, text)) = to_keep {
            split::write(&file, &text);
        }
        log_split(&held, split, why_split, &spread, why_shares);
        log_context(
            options,
            context,
            &why_context,
            pages,
            longest,
            parallel,
            default_line.as_deref(),
        );
        near.log(&held, &footprint, pages);
        log_drafting(options, &asked, &held, &placement);
        for (h, f) in held.iter().zip(&footprint) {
            tracing::info!(
                "estimate, device {}: weights {}, step scratch and small buffers {}, recurrent \
                 state {} per sequence, K and V {} per 1000 tokens; with this plan {} of the {} a \
                 plan may take",
                h.device.ordinal(),
                Bytes(f.weights),
                Bytes(f.step),
                Bytes(f.per_sequence),
                Bytes(f.per_page * 1000 / u64::from(CELLS_PER_PAGE)),
                Bytes(plan.vram_of(f, pages, near.pages)),
                Bytes(h.room),
            );
        }
        let heap = plan.final_heap(&known, &footprint, pages, near.pages);
        drop(plan);
        part_options.max_rows = max_rows;
        part_options.pool_pages = pages;
        part_options.near_pages = near.pages;

        // The model, built for the plan.
        let name =
            options.name.clone().unwrap_or_else(|| crate::preset::id_of_file(&options.model));
        let (window, drafts) = (asked.window, asked.drafts());
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(model_error)?;
        let (chat, template) = chat_options(options, &tokenizer)?;
        let model = Dense::new(gguf, tokenizer, name.clone(), &spread, part_options, longest)
            .map_err(model_error)?
            .with_chat_options(chat);
        let model = match (asked.projector, tower_at) {
            (Some(projector), Some(t)) => {
                tracing::info!(
                    "plan: the image tower on device {}, {} of its VRAM held back for it",
                    held[t].device.ordinal(),
                    Bytes(tower_bytes)
                );
                model.with_projector(Arc::new(projector), t).map_err(model_error)?
            }
            _ => model,
        };
        let model = Arc::new(model);

        Ok(Built {
            load: DensePlaced {
                options,
                site,
                parallel,
                pages,
                context,
                window,
                drafts,
                lone_rows: if max_rows > narrow_rows { narrow_rows } else { 0 },
                near,
                footprint,
                held,
                heap,
                name,
            },
            model,
            template,
            devices,
        })
    }
}

/// A dense load once its model is built: what the phases from the budget on need of the plan.
struct DensePlaced<'a> {
    options: &'a LoadOptions,
    site: &'a Site,
    parallel: u32,
    /// The pages of the pool of sequence state, and the tokens of context they hold.
    pages: u32,
    context: u32,
    /// The rows of a sequence's window, and whether the model drafts.
    window: u32,
    drafts: bool,
    /// The rows a prompt read alone takes a step whatever it costs, where the plan chose wider
    /// ones ([`RuntimeConfig::lone_rows`]); 0: all.
    lone_rows: u32,
    /// The first pages whose K and V stay in VRAM.
    near: Near,
    /// What each device was estimated to take.
    footprint: Vec<Footprint>,
    held: Vec<Held>,
    /// The cap of the devices' host heap on page-locked memory (Vulkan; `None` on CUDA).
    heap: Option<HeapCap>,
    name: String,
}

impl Placed for DensePlaced<'_> {
    type Model = Dense;

    fn budget(&mut self, model: &Arc<Dense>) -> Result<(Budget, Engine), LoadError> {
        // Host RAM: the step buffers, and where the token embedding table lies in host memory,
        // the table and the rows of a step. A limit below that is refused: the table does not
        // go back to a device, whose memory is what bounds the context. The rest is the prompt
        // cache's in RAM (the only other user in a model without experts).
        let (options, parallel) = (self.options, self.parallel);
        let tower_ram = model.projector().map_or(0, |p| p.pinned_bytes());
        let table = ares_runtime::Model::pinned_ram(&**model) - tower_ram;
        let rest = Rest::Cache;
        let heap = self.heap.as_ref();
        let budget =
            Budget::of(&**model, options, self.site, parallel, (table, tower_ram), rest, heap)?;
        let engine = Engine {
            pages: self.pages,
            parallel,
            window: if self.drafts { self.window } else { 1 },
            max_rows: options.batch.unwrap_or(0),
            lone_rows: self.lone_rows,
            context: self.context,
            prices_later: false,
        };
        Ok((budget, engine))
    }

    fn started(&mut self, _model: &Arc<Dense>) {
        super::devices::log_pipelines(&self.held);
    }

    fn log(
        self,
        runtime: Runtime,
        model: &Arc<Dense>,
        budget: &Budget,
    ) -> Result<Loaded, LoadError> {
        let (context, pages) = (self.context, self.pages);
        log_taken(model, &self.held, &self.footprint, self.parallel, pages)?;
        match self.near.pages {
            Some(first) => tracing::info!(
                "context: {context} tokens of sequence state: the recurrent state and the \
                 indexer's keys of every page in VRAM, K and V of the first {first} pages in VRAM \
                 and of the other {} in page-locked RAM as the sequences grow into them",
                pages - first
            ),
            None => log_all_in_vram(context),
        }
        let booking = Booking::of(&self.held, budget.page_locked());
        Ok(Loaded::new(runtime, self.name, self.held, budget.takes(self.site)).booking(booking))
    }
}

/// What the operator asked for, read and checked before a device is touched.
struct Asked {
    kv: (CacheFormat, CacheFormat),
    parallel: u32,
    /// The most rows of a sequence's window.
    window: u32,
    /// Whether the model's MTP block drafts.
    mtp: bool,
    /// The MTP block's own file, when `--drafters` names one.
    mtp_file: Option<Arc<Gguf>>,
    dflash: Option<Arc<ares_model::dflash::File>>,
    /// A drafter that is not there yet takes part.
    promised: bool,
    vocabulary: Option<Arc<[u32]>>,
    projector: Option<Projector>,
}

impl Asked {
    /// Reads and checks what `options` ask of the model of `gguf`, where a
    /// drafter takes part that is not there yet (`promised`) with that one.
    fn read(
        gguf: &Gguf,
        config: &Shape,
        options: &LoadOptions,
        promised: bool,
    ) -> Result<Self, LoadError> {
        if options.expert_prune.is_some() {
            return Err(refuse(
                "--expert-prune does nothing for this model: it has no mixture of experts",
            ));
        }
        if !options.model_copies.is_empty() {
            return Err(refuse(
                "--model-copy does nothing for this model: it has no mixture of experts, and a \
                 dense model is read at the load alone",
            ));
        }
        // Where K and V lie is the attention kind's, read from the metadata as for every
        // pipeline (`plan::AttentionKind`). An indexed attention keeps the K and V of the pages
        // beyond its near ones in RAM (Q9, `plan::KvRam::new` with no tier), and its rows read
        // there only the cells its indexer selects. A file whose metadata names an indexer but
        // whose layers have none would read every cell over the link: it is refused.
        if plan::AttentionKind::of(gguf).kv_in_ram() && dense_limit(config).is_none() {
            return Err(refuse(
                "this model's metadata names an indexer (attention.indexer.top_k), so its K and \
                 V lie in RAM, but none of its attention layers has an indexer to select the \
                 cells read there",
            ));
        }
        let kv = options.kv.unwrap_or(Options::default().kv);
        let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
        if parallel == 0 {
            return Err(refuse("--parallel must be at least 1"));
        }
        // The model drafters that take part: all the model has unless the
        // operator names them, the MTP block of the model file or of a file of
        // its own. Nothing speculates without one, the n-gram drafter included.
        let files = drafter_files(options, super::architecture_of(gguf)?)?;
        let mtp_file = match files.mtp {
            Some((path, file)) => {
                // Read before a device is touched: a block of another model
                // is refused by name.
                Estimate::new(gguf)
                    .and_then(|estimate| estimate.with_mtp_file(&file).map(drop))
                    .map_err(|e| refuse(format!("--drafters {}: {e}", path.display())))?;
                tracing::info!("drafter: the MTP block of {}", path.display());
                Some(Arc::new(file))
            }
            None => None,
        };
        let mtp = mtp_file.is_some()
            || mtp_takes_part(
                options,
                config.n_nextn == 1,
                "this model file has no MTP block (multi-token prediction); a file of one is \
                 named by its path",
            )?;
        // A DFlash drafter from a file: it reads taps of the model's layers on the device
        // that holds the first rows of the head.
        let dflash = files.dflash;
        if let Some(file) = &dflash {
            if let Some(why) = no_dflash(config) {
                return Err(refuse(format!("--drafters: {why} ({})", named(gguf))));
            }
            file.config
                .fits(config.n_embd, config.n_layer(), config.n_vocab)
                .map_err(|e| refuse(format!("--drafters: {e}")))?;
            let tap =
                file.config.tap_for(config).map_err(|e| refuse(format!("--drafters: {e}")))?;
            tracing::info!(
                "drafter: DFlash from {}, {} layers, blocks of {} tokens, taps of layers {:?}, \
                 tap {}, {} of weights",
                file.gguf.path(0).display(),
                file.config.n_layer,
                file.config.block,
                file.config.target_layers,
                tap,
                Bytes(file.bytes()),
            );
        }
        if options.draft_device.is_some() {
            return Err(refuse(
                "--draft-device: a drafter on a device of its own is built for the mixtures \
                 (Flash-Next, Qwen4 35B-A3B) with their DFlash drafter, not yet for this model",
            ));
        }
        let window = options.window.unwrap_or(DEFAULT_WINDOW);
        let drafts = mtp || dflash.is_some() || promised;
        if options.window.is_some() && !drafts {
            return Err(refuse("--window without a model drafter does nothing"));
        }
        if let Some(most) = draft_window_limit(kv.0, kv.1).filter(|most| window > *most) {
            return Err(refuse(format!(
                "--window {window}: with --kv {},{} a window has at most {most} rows, no more than \
                 the newest cells these formats keep exact",
                plan::format_name(kv.0),
                plan::format_name(kv.1),
            )));
        }
        let vocabulary = match &options.draft_vocabulary {
            Some(_) if !drafts => {
                return Err(refuse(
                    "a draft vocabulary is for the model's MTP block, and no drafter of that \
                     kind takes part",
                ));
            }
            Some(path) => Some(read_vocabulary(path, gguf)?),
            None => None,
        };
        if options.context == Some(0) {
            return Err(refuse("--context must be at least 1"));
        }
        let projector = open_projector(options, config.n_embd)?;
        Ok(Self { kv, parallel, window, mtp, mtp_file, dflash, promised, vocabulary, projector })
    }

    /// Whether a model drafter takes part.
    fn drafts(&self) -> bool {
        self.mtp || self.dflash.is_some() || self.promised
    }

    /// The model's settings, which do not depend on the placement. A dense
    /// model runs every step in its own memory: a step of prompt has at most
    /// the rows of its scratch, which must hold the windows of every sequence.
    fn part_options(&self, options: &LoadOptions) -> Result<Options, LoadError> {
        let parallel = self.parallel;
        let window_rows = if self.drafts() { parallel.saturating_mul(self.window) } else { 0 };
        let defaults = Options::default();
        let part = Options {
            kv: self.kv,
            max_rows: options.ubatch.unwrap_or(defaults.max_rows),
            logit_rows: window_rows.max(parallel),
            window_rows,
            draft_vocabulary: self.vocabulary.clone(),
            mtp: self.mtp,
            mtp_file: self.mtp_file.clone(),
            dflash: self.dflash.clone(),
            trees: plan::SERVED_TREES,
            ..defaults
        };
        if let Some(batch) = options.batch.filter(|b| *b > part.max_rows) {
            return Err(refuse(format!(
                "--batch-size {batch}: this model runs no step wider than its scratch of {} rows \
                 (--ubatch-size); only a mixture of experts lends VRAM for wider ones",
                part.max_rows
            )));
        }
        if part.max_rows < window_rows {
            return Err(refuse(format!(
                "{parallel} sequences with windows of {} rows are {window_rows} rows in a step, \
                 more than the {} a step has: lower --parallel or --window",
                self.window, part.max_rows
            )));
        }
        Ok(part)
    }
}

/// What a load plans with: the model's [`Estimate`], the options its parts
/// are opened with, the sequences that run at once, and the least context a
/// device is chosen for (the one asked for, else
/// [`SINGLE_DEVICE_MIN_CONTEXT`] or the model's own if that is less).
struct Planning<'a> {
    /// Whether the devices' backend has the merges of a tensor split (CUDA). Without them
    /// several devices split by layers.
    tensor_split: bool,
    estimate: Estimate<'a>,
    part: &'a Options,
    parallel: u32,
    smallest: u32,
    /// The wish for the context when `--context` names none.
    wish: plan::Wish,
    /// Whether the K and V of all pages but the near ones lie in page-locked RAM
    /// ([`plan::AttentionKind::kv_in_ram`]): the VRAM of a page is then the indexer's keys
    /// and scores, and of page 0 its K and V too.
    kv_in_ram: bool,
    /// The page-locked RAM of the image tower's weights (`--mmproj-weights ram`), 0 without
    /// one: the plan of K and V in RAM leaves it out, as the runtime does.
    tower_ram: u64,
    /// The device whose room has the VRAM of an image tower with its weights in VRAM
    /// (`--mmproj-weights vram`) held back already, and that VRAM: a model that goes on another
    /// device alone takes the tower there ([`Planning::alone`]). `None` without one and for a
    /// tower whose weights stay in RAM.
    tower: Option<(usize, u64)>,
    /// The cap of the devices' host heap on page-locked memory (Vulkan; `None` on CUDA).
    heap: Option<HeapCap>,
}

fn multiprocessors_of(devices: &[DeviceFacts]) -> Vec<u32> {
    devices.iter().map(|device| device.multiprocessors).collect()
}

impl Planning<'_> {
    /// What each of `devices` takes with the model placed as `placement`.
    fn footprint_of(&self, placement: &Placement, devices: &[DeviceFacts]) -> Vec<Footprint> {
        let sms = multiprocessors_of(devices);
        self.estimate.footprint(placement, self.part, self.parallel, &sms)
    }

    /// What the plan puts on the device that shares the host's pool, with what was held back
    /// there: its part less the device's room plus what the plan gives the device.
    fn pool_takes(
        &self,
        devices: &[DeviceFacts],
        footprint: &[Footprint],
        pages: u32,
        near: Option<u32>,
    ) -> u64 {
        let Some((ordinal, pool)) = self.heap.and_then(|h| h.pool) else { return 0 };
        devices
            .iter()
            .zip(footprint)
            .filter(|(d, _)| d.ordinal == ordinal)
            .map(|(d, f)| pool.device().saturating_sub(d.room) + self.vram_of(f, pages, near))
            .sum()
    }

    /// The cap of the devices' host heap once the model is placed: what the pool leaves after
    /// what the plan takes there ([`Planning::pool_takes`]).
    fn final_heap(
        &self,
        devices: &[DeviceFacts],
        footprint: &[Footprint],
        pages: u32,
        near: Option<u32>,
    ) -> Option<HeapCap> {
        self.heap.map(|h| h.planned(self.pool_takes(devices, footprint, pages, near)))
    }

    /// What `f` takes of a device with a pool of `pages` pages of which the first `near` keep
    /// their K and V in VRAM where they lie in RAM beyond ([`Planning::kv_in_ram`]; `None`: all
    /// of them).
    fn vram_of(&self, f: &Footprint, pages: u32, near: Option<u32>) -> u64 {
        match near.filter(|_| self.kv_in_ram) {
            Some(near) => {
                f.fixed(self.parallel)
                    + (f.per_page - f.per_page_kv) * u64::from(pages)
                    + f.per_page_kv * u64::from(near.min(pages))
            }
            None => f.total(self.parallel, pages),
        }
    }

    /// The pages of sequence state that fit on `devices` next to `footprint`: where K and V lie
    /// in RAM ([`Planning::kv_in_ram`]), the pages whose indexer's keys fit beside the K and V
    /// of page 0.
    fn pages_that_fit(&self, devices: &[DeviceFacts], footprint: &[Footprint]) -> u32 {
        self.pages_that_fit_near(devices, footprint, 1)
    }

    /// [`Planning::pages_that_fit`] with the K and V of the first `near` pages in VRAM where
    /// they lie in RAM beyond.
    fn pages_that_fit_near(
        &self,
        devices: &[DeviceFacts],
        footprint: &[Footprint],
        near: u32,
    ) -> u32 {
        let rooms: Vec<Room> = devices
            .iter()
            .zip(footprint)
            .map(|(device, f)| {
                let (fixed, per_page) = match self.kv_in_ram {
                    true => (f.per_page_kv * u64::from(near), f.per_page - f.per_page_kv),
                    false => (0, f.per_page),
                };
                Room {
                    usable: device.room.saturating_sub(VRAM_HEADROOM),
                    fixed: f.weights + f.step + f.exact + fixed,
                    per_sequence: f.per_sequence,
                    per_page,
                    largest_buffer: device.largest_buffer.saturating_sub(fixed),
                }
            })
            .collect();
        plan::pages_that_fit(&rooms, self.parallel)
    }

    /// Whether `devices` hold the model spread as `spread` with the least
    /// context a device is chosen for.
    fn holds(&self, devices: &[DeviceFacts], spread: &Spread) -> Result<bool, LoadError> {
        let placement = self.estimate.place(spread, self.part).map_err(model_error)?;
        let fit = self.pages_that_fit(devices, &self.footprint_of(&placement, devices));
        Ok(fit >= plan::pool_pages(self.smallest, self.parallel))
    }

    /// The first of `devices`, in the order given, that holds the model alone, with the image
    /// tower beside it, which then runs there ([`Planning::tower`]).
    fn alone(&self, devices: &[DeviceFacts]) -> Result<Option<usize>, LoadError> {
        for (i, device) in devices.iter().enumerate() {
            let mut device = device.clone();
            if let Some((_, bytes)) = self.tower.filter(|(at, _)| *at != i) {
                device.room = device.room.saturating_sub(bytes);
            }
            if self.holds(std::slice::from_ref(&device), &Spread::Single)? {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }

    /// The split, as asked, or one device if one holds the model with a
    /// useful context, else a tensor split, or a split by layers for an
    /// architecture that does not take a tensor split by default
    /// ([`Shape::splits_by_tensor`]) and on devices without
    /// one ([`Planning::tensor_split`]); with why, for the log.
    fn split(
        &self,
        options: &LoadOptions,
        devices: &[DeviceFacts],
        named: usize,
    ) -> Result<(SplitKind, &'static str), LoadError> {
        let by_tensor = self.tensor_split && self.estimate.shape().splits_by_tensor();
        let split = match options.split {
            Some(SplitKind::Single)
                if options.devices.as_ref().is_some_and(|list| list.len() > 1) =>
            {
                return Err(refuse(
                    "--split single takes one device and --devices names several: name one, or \
                     choose tensor or layer",
                ));
            }
            Some(SplitKind::Tensor) if !self.tensor_split => {
                return Err(refuse(
                    "--split tensor: a dense model's tensor split is not built on Vulkan; \
                     --split layer gives each device a range of layers",
                ));
            }
            Some(kind @ (SplitKind::Tensor | SplitKind::Layer)) if devices.len() < 2 => {
                return Err(refuse(format!(
                    "--split {} needs at least two devices and there is one",
                    kind.name()
                )));
            }
            Some(kind) => kind,
            None if devices.len() == 1 => SplitKind::Single,
            None => match (self.alone(devices)?, by_tensor) {
                (Some(_), _) => SplitKind::Single,
                (None, true) => SplitKind::Tensor,
                (None, false) => SplitKind::Layer,
            },
        };
        let why = match (options.split, split) {
            (Some(_), _) => "as asked",
            (None, SplitKind::Single) if named == 1 => "one device to place it on",
            (None, SplitKind::Single) => "one device holds the model and its context",
            (None, _) => "no single device holds the model and its context",
        };
        Ok((split, why))
    }

    /// The device of `devices` the model goes on alone: the first, in the order given, that
    /// holds it with the image tower beside it. If none does (`--split single`), the first that
    /// holds it without the tower: beside the tower it may still have room for a shorter context.
    /// Else the first one, so that its ledger says what is missing.
    fn single_device(&self, devices: &[DeviceFacts]) -> Result<usize, LoadError> {
        if let Some(at) = self.alone(devices)? {
            return Ok(at);
        }
        if self.tower.is_some() {
            for (i, device) in devices.iter().enumerate() {
                if self.holds(std::slice::from_ref(device), &Spread::Single)? {
                    return Ok(i);
                }
            }
        }
        Ok(0)
    }

    /// How `split` spreads the model over `devices`: the shares of the weights
    /// as asked or by the devices' memory bandwidth, lowered where a device's
    /// memory is too small for its share, and under a tensor split the shares
    /// of the attention heads, given or placed for the context; with why the
    /// shares are what they are, for the log.
    fn spread(
        &self,
        options: &LoadOptions,
        site: &Site,
        devices: &[DeviceFacts],
        split: SplitKind,
    ) -> Result<(Spread, &'static str), LoadError> {
        if split == SplitKind::Single {
            return Ok((Spread::Single, ""));
        }
        let (shares, why) = match &options.shares {
            Some(shares) if shares.len() != devices.len() => {
                return Err(refuse(format!(
                    "--shares has {} values for {} devices",
                    shares.len(),
                    devices.len()
                )));
            }
            Some(shares) => {
                let total: f64 = shares.iter().sum();
                if shares.iter().any(|s| !s.is_finite() || *s <= 0.0) || total <= 0.0 {
                    return Err(refuse("--shares must be positive numbers"));
                }
                (shares.iter().map(|s| s / total).collect::<Vec<_>>(), "as asked")
            }
            None => self.shares_by_bandwidth(site, devices)?,
        };
        match (split, &options.attention) {
            (SplitKind::Tensor, AttentionShares::Given(attention))
                if attention.len() != devices.len() =>
            {
                Err(refuse(format!(
                    "{} shares of the attention heads for {} devices",
                    attention.len(),
                    devices.len()
                )))
            }
            (SplitKind::Tensor, AttentionShares::Given(attention)) => {
                Ok((Spread::TensorWithAttention(shares, attention.clone()), why))
            }
            // Where K and V lie in RAM, the VRAM of the context is the indexer's keys, which
            // every device that holds heads of a block holds whole: the heads follow the
            // weights.
            (SplitKind::Tensor, AttentionShares::ByContext) if self.kv_in_ram => {
                Ok((Spread::Tensor(shares), why))
            }
            (SplitKind::Tensor, AttentionShares::ByContext) => {
                let wanted = options.context.unwrap_or(self.wish.tokens);
                let attention = self
                    .estimate
                    .attention_for_context(
                        self.part,
                        self.parallel,
                        &devices.iter().map(|d| d.room).collect::<Vec<_>>(),
                        &multiprocessors_of(devices),
                        &shares,
                        VRAM_HEADROOM,
                        plan::pool_pages(wanted, self.parallel),
                    )
                    .map_err(model_error)?
                    .ok_or_else(|| {
                        refuse(
                            "no device has room for the attention heads next to its share of \
                             the weights",
                        )
                    })?;
                Ok((Spread::TensorWithAttention(shares, attention), why))
            }
            _ => Ok((Spread::Layer(shares), why)),
        }
    }

    /// The shares of the weights by the copy rate measured at load where every device has one
    /// (`devices::copy_rate`), else by the memory bandwidth the devices report, lowered where a
    /// device's memory is too small for its share of a model that is shared out evenly in
    /// everything: weights, state and context.
    fn shares_by_bandwidth(
        &self,
        site: &Site,
        devices: &[DeviceFacts],
    ) -> Result<(Vec<f64>, &'static str), LoadError> {
        let wanted =
            plan::shares_by_bandwidth(&devices.iter().map(|d| d.bandwidth).collect::<Vec<_>>());
        let most_sms = devices.iter().map(|d| d.multiprocessors).max();
        let whole = self.estimate.whole(
            self.part,
            self.parallel,
            plan::pool_pages(self.smallest, self.parallel),
            most_sms.unwrap_or(1),
        );
        let most: Vec<f64> = devices
            .iter()
            .map(|h| {
                let usable = h.room.saturating_sub(VRAM_HEADROOM + whole.per_device);
                usable as f64 / whole.shared.max(1) as f64
            })
            .collect();
        let measured = devices.iter().all(|d| d.rate_measured);
        match fit_shares(&wanted, &most) {
            Some(shares) if shares == wanted && measured => {
                Ok((shares, "by the copy rate measured at load"))
            }
            Some(shares) if shares == wanted => {
                Ok((shares, "by the memory bandwidth the devices report"))
            }
            Some(shares) if measured => Ok((
                shares,
                "by the copy rate measured at load, lowered where a device's memory is too small \
                 for its share",
            )),
            Some(shares) => Ok((
                shares,
                "by the memory bandwidth the devices report, lowered where a device's memory is \
                 too small for its share",
            )),
            None => {
                let error = refuse(format!(
                    "the model does not fit on the devices: it needs about {} with a context of \
                     {} tokens, and a plan may take {} of them{}",
                    Bytes(whole.shared + whole.per_device * devices.len() as u64),
                    self.smallest,
                    Bytes(devices.iter().map(|h| h.room.saturating_sub(VRAM_HEADROOM)).sum()),
                    join(devices.iter().map(others_note), ""),
                ));
                Err(short(site, error))
            }
        }
    }

    /// The shares of `devices` under `split`: the ones kept in the prompt cache's directory for
    /// `key`, where there are and fit the memory of this load as it is, else chosen as the load
    /// chooses them. The last value is the file and text to keep for shares chosen now, where
    /// the directory is given and the operator named no shares.
    fn spread_of(
        &self,
        options: &LoadOptions,
        site: &Site,
        devices: &[DeviceFacts],
        split: SplitKind,
        key: &SplitKey,
    ) -> Result<(Spread, &'static str, ToKeep), LoadError> {
        if split == SplitKind::Single {
            let (spread, why) = self.spread(options, site, devices, split)?;
            return Ok((spread, why, None));
        }
        let keep = options.cache.as_deref().filter(|_| {
            options.shares.is_none() && !matches!(options.attention, AttentionShares::Given(_))
        });
        let mut chosen = None;
        if let Some(dir) = keep
            && let Some(kept) = KeptSplit::read(dir, &options.model, key, split, devices.len())
        {
            match self.fits_kept(devices, &kept.spread) {
                Ok(fit) => match self.holds_clearly_more(options, site, devices, split, fit) {
                    None => {
                        tracing::info!(
                            "plan: the shares of the split are the ones kept before for the \
                             prompt cache's state on SSD ({})",
                            kept.file.display()
                        );
                        return Ok((kept.spread, "kept from an earlier load", None));
                    }
                    Some((spread, why, fresh)) => {
                        tracing::info!(
                            "plan: the shares kept in {} hold {} tokens of context where shares \
                             chosen now hold {}: the store of the load before cannot be used, \
                             and the shares are chosen anew",
                            kept.file.display(),
                            plan::pool_tokens(fit, self.parallel),
                            plan::pool_tokens(fresh, self.parallel)
                        );
                        chosen = Some((spread, why));
                    }
                },
                Err(why) => tracing::info!(
                    "plan: the shares kept in {} do not fit the memory of this load as it is \
                     ({why}): the store of the load before cannot be used, and the shares are \
                     chosen anew",
                    kept.file.display()
                ),
            }
        }
        let (spread, why) = match chosen {
            Some(chosen) => chosen,
            None => self.spread(options, site, devices, split)?,
        };
        let to_keep = match (keep, KeptSplit::text(key, &spread)) {
            (Some(dir), Some(text)) => {
                Some((split::keyed_file(dir, &options.model, &key.text()), text))
            }
            _ => None,
        };
        Ok((spread, why, to_keep))
    }

    /// The pages of sequence state `devices` hold with the model spread as `spread`, where that
    /// is the least context a device is chosen for or more; `Err` says what is short where it
    /// is not.
    fn fits_kept(&self, devices: &[DeviceFacts], spread: &Spread) -> Result<u32, String> {
        let placement = self.estimate.place(spread, self.part).map_err(|e| e.to_string())?;
        let footprint = self.footprint_of(&placement, devices);
        let fit = self.pages_that_fit(devices, &footprint);
        let need = plan::pool_pages(self.smallest, self.parallel);
        if fit >= need {
            return Ok(fit);
        }
        let short = join(
            devices.iter().zip(&footprint).filter_map(|(device, f)| {
                let usable = device.room.saturating_sub(VRAM_HEADROOM);
                let takes = self.vram_of(f, need, Some(1));
                (takes > usable).then(|| {
                    format!(
                        "device {} takes {} where {} is free",
                        device.ordinal,
                        Bytes(takes),
                        Bytes(usable)
                    )
                })
            }),
            ", ",
        );
        Err(if short.is_empty() {
            format!("they hold {fit} pages of sequence state where the plan needs {need}")
        } else {
            format!("they hold {fit} pages of sequence state where the plan needs {need}: {short}")
        })
    }

    /// The shares chosen now with the pages they hold, where the shares kept hold `kept` pages
    /// and that is clearly less (by more than a sixteenth) than these, and short of the context
    /// wanted: with no `--context` the plan wants the model's default as far as the devices hold
    /// it, and shares kept while another program held memory, or beside another model, would
    /// hold it to less for ever. `None` where the kept shares do as well.
    fn holds_clearly_more(
        &self,
        options: &LoadOptions,
        site: &Site,
        devices: &[DeviceFacts],
        split: SplitKind,
        kept: u32,
    ) -> Option<(Spread, &'static str, u32)> {
        if options.context.is_some() || kept >= plan::pool_pages(self.wish.tokens, self.parallel) {
            return None;
        }
        let (spread, why) = self.spread(options, site, devices, split).ok()?;
        let placement = self.estimate.place(&spread, self.part).ok()?;
        let fit = self.pages_that_fit(devices, &self.footprint_of(&placement, devices));
        (u64::from(kept) * 16 < u64::from(fit) * 15).then_some((spread, why, fit))
    }

    /// The context, as asked when `fit` pages hold it, else what fits of the
    /// context wanted; with why and the default-context line, for the log. Next
    /// to other models (`site`) a context that does not fit is no room, which
    /// one of them makes.
    fn context(
        &self,
        options: &LoadOptions,
        site: &Site,
        devices: &[DeviceFacts],
        footprint: &[Footprint],
        fit: u32,
    ) -> Result<(u32, String, Option<String>), LoadError> {
        let parallel = self.parallel;
        let taken = |without_k_and_v: &str| {
            join(
                devices.iter().zip(footprint).map(|(h, f)| {
                    format!(
                        "a plan may take {} of device {}{} and the model takes \
                         {}{without_k_and_v}",
                        Bytes(h.room),
                        h.ordinal,
                        others_note(h),
                        Bytes(f.fixed(parallel))
                    )
                }),
                ", ",
            )
        };
        match options.context {
            // The estimate decides before the weights are read: a plan is
            // never above what the devices have free. Next to other models
            // that is no room, which one of them makes; alone the context is
            // refused.
            Some(context) if fit < plan::pool_pages(context, parallel) => {
                let held_tokens = plan::pool_tokens(fit, parallel);
                // The pages are one buffer a device: a device's largest buffer bounds them
                // whatever is loaded beside (#257).
                let buffers = buffer_bound(devices, footprint, plan::pool_pages(context, parallel));
                if !buffers.is_empty() {
                    return Err(refuse(format!(
                        "--context {context}: the pages of K and V are one buffer a device and                          {buffers}, which holds about {held_tokens} tokens of context for                          {parallel} sequence{}; name a smaller context, fewer sequences with                          --parallel or K and V in fewer bits with --kv",
                        if parallel == 1 { "" } else { "s" },
                    )));
                }
                if site.beside {
                    return Err(LoadError::NoRoom(format!(
                        "the devices cannot hold the model with its context of {context} tokens \
                         next to what is loaded (by estimate: {})",
                        taken(" without K and V")
                    )));
                }
                Err(refuse(format!(
                    "--context {context}: the devices hold about {held_tokens} tokens of context \
                     for {parallel} sequence{} with this plan (by estimate: {}; K and V take {} \
                     per 1000 tokens); name a smaller context, fewer sequences with --parallel, K \
                     and V in fewer bits with --kv{}",
                    if parallel == 1 { "" } else { "s" },
                    taken(" without K and V"),
                    join(
                        devices.iter().zip(footprint).map(|(h, f)| format!(
                            "{} on device {}",
                            Bytes(f.per_page * 1000 / u64::from(CELLS_PER_PAGE)),
                            h.ordinal
                        )),
                        " and "
                    ),
                    if options.shares.is_some() {
                        " or other shares of the weights with --shares (the heads of the \
                         attention blocks are placed for the context already)"
                    } else {
                        ""
                    },
                )))
            }
            Some(context) => Ok((context, "as asked".to_owned(), None)),
            None => {
                let plan = plan::ContextPlan::new(None, self.wish, fit, parallel, None);
                let context = plan.context();
                // Next to other models a context below the least a device is
                // chosen for is no room: one of them makes way.
                if site.beside && context < self.smallest {
                    return Err(LoadError::NoRoom(format!(
                        "the devices have room for a context of {context} tokens next to what is \
                         loaded, less than the {} a model is loaded for (by estimate: {})",
                        self.smallest,
                        taken(" without K and V")
                    )));
                }
                if context == 0 {
                    return Err(refuse(format!(
                        "the devices have no room for sequence state next to the model (by \
                         estimate: {}); name fewer sequences with --parallel, another split, or \
                         a context with --context to try it anyway",
                        taken("")
                    )));
                }
                Ok((context, plan.why(), plan.default_line()))
            }
        }
    }

    /// The context of a model whose K and V lie in page-locked RAM (an attention with an
    /// indexer, Q9 of `docs/dev/architecture/pipelines.md`): the operator's (`--context`), or the
    /// model's default or own context as far as the indexer's keys of every page fit in VRAM
    /// beside the weights and the RAM holds the K and V of the pages beyond the near ones
    /// ([`plan::ContextPlan`] with a [`plan::KvRam`]: a dense model has no tier of experts, so
    /// its K and V may take all the RAM the engine may lock beside what it needs to run, and the
    /// prompt cache has what the sequences do not use). The near pages are the first pages whose K and V stay in VRAM,
    /// placed by the rule both pipelines place them with ([`worth::near_pages`]) against what
    /// competes for that VRAM: on a mixture the expert slots, on a dense model nothing, since
    /// its weights are all on the devices and placed first. So the near pages take all the room
    /// beside the weights, the step and the indexer's keys of the context wanted, as far as the
    /// pool's one buffer a device holds them (#257). A named context whose keys do not fit is
    /// refused, and one whose K and V the RAM cannot hold at all; one whose K and V take more
    /// than the plan gives them loads with a warning.
    fn context_in_ram(
        &self,
        options: &LoadOptions,
        config: &Shape,
        site: &Site,
        devices: &[DeviceFacts],
        footprint: &[Footprint],
        placement: &Placement,
    ) -> Result<InRam, LoadError> {
        let parallel = self.parallel;
        let asked = options.context;
        let wanted = plan::pool_pages(asked.unwrap_or(self.wish.tokens), parallel);
        // What a page takes on each device: its K and V, and the indexer's keys and scores,
        // which stay in VRAM for every page.
        let parts: Vec<(u64, u64)> =
            footprint.iter().map(|f| (f.per_page_kv, f.per_page - f.per_page_kv)).collect();
        let largest: Vec<u64> = devices.iter().map(|d| d.largest_buffer).collect();
        // The near pages take the room the keys of the context wanted leave (as many of them
        // as fit beside page 0 alone).
        let keys = wanted.min(self.pages_that_fit(devices, footprint));
        let read_cells = dense_limit(config).unwrap_or(0) as u32;
        let asks: Vec<worth::NearDevice> = (devices.iter().zip(footprint).zip(&parts))
            .enumerate()
            .filter(|(_, (_, (kv, _)))| *kv > 0)
            .map(|(d, ((h, f), (kv, keys_page)))| {
                let taken = f.fixed(parallel) + kv + keys_page * u64::from(keys);
                worth::NearDevice {
                    // A far cell's price is not measured: nothing bids for the VRAM a near page
                    // takes, so it decides nothing (the mixture measures it,
                    // `ares_model::mixture::near_price`).
                    kv: worth::KvPages {
                        page_cells: CELLS_PER_PAGE,
                        read_cells,
                        far_cell: 0.0,
                        layers: attention_layers(config, placement, d),
                    },
                    page_bytes: *kv,
                    room: h.room.saturating_sub(VRAM_HEADROOM).saturating_sub(taken),
                    slots: worth::Curve::default(),
                }
            })
            .collect();
        let chosen = worth::near_pages(&asks, wanted).pages;
        // The pool of K/V and keys is one buffer a device: the near pages yield to the keys of
        // the context wanted.
        let near = plan::buffer_near(&largest, &parts, wanted, chosen, 0);
        let fit = self.pages_that_fit_near(devices, footprint, near);
        let checkpoint: u64 = (0..placement.n_devices())
            .map(|d| checkpoint_bytes(config, placement, d, self.part))
            .sum();
        let far_page: u64 = parts.iter().map(|(kv, _)| kv).sum();
        // The rest of the pool is for page-locked RAM.
        let used = self.pool_takes(devices, footprint, keys, Some(near));
        let heap = self.heap.map(|h| h.planned(used));
        // The runtime gives K and V what the limit leaves beside what the engine needs to run
        // (`ares_runtime::required_ram`), which holds the model's page-locked RAM: the token
        // embedding table where the host stages its rows, and the image tower's weights in RAM.
        let (lockable, from) = super::ram::lockable(options.ram, heap.as_ref());
        let held = self.estimate.pinned_table(placement, self.part) + self.tower_ram;
        let ram = plan::KvRam::new(
            (lockable.saturating_sub(held), from),
            super::ram::checkpoints_kept(
                checkpoint,
                parallel,
                options.cache.is_some(),
                heap.as_ref(),
            ),
            (0, 0),
            far_page,
        )
        .with_near(near);
        let plan = plan::ContextPlan::new(asked, self.wish, fit, parallel, Some(ram));
        let taken = || {
            join(
                devices.iter().zip(footprint).zip(&parts).map(|((h, f), (kv, keys))| {
                    format!(
                        "a plan may take {} of device {}{}, the model takes {} and K and V of \
                         page 0 {}, the indexer's keys {} a page",
                        Bytes(h.room),
                        h.ordinal,
                        others_note(h),
                        Bytes(f.fixed(parallel)),
                        Bytes(*kv),
                        Bytes(*keys)
                    )
                }),
                ", ",
            )
        };
        if let Some(context) = asked
            && fit < wanted
        {
            // The pool of K/V and keys is one buffer a device: a device's largest buffer bounds
            // the keys whatever is loaded beside (review 1 of #257), so that is no room no other
            // model can make.
            let pools: Vec<u64> = parts
                .iter()
                .map(|(kv, keys)| {
                    keys.saturating_mul(u64::from(wanted)).saturating_add(kv * u64::from(near))
                })
                .collect();
            let buffers = pools_past_buffers(devices, &pools);
            if !buffers.is_empty() {
                return Err(refuse(format!(
                    "--context {context}: the indexer's keys of every page and the K and V of the \
                     near pages are one buffer a device and {buffers}, which holds the keys of \
                     about {} tokens of context for {parallel} sequence{}; name a smaller \
                     context or fewer sequences with --parallel",
                    plan::pool_tokens(fit, parallel),
                    if parallel == 1 { "" } else { "s" },
                )));
            }
            if site.beside {
                return Err(LoadError::NoRoom(format!(
                    "the devices cannot hold the indexer's keys of a context of {context} tokens \
                     next to what is loaded (by estimate: {})",
                    taken()
                )));
            }
            return Err(refuse(format!(
                "--context {context}: the devices hold the indexer's keys of about {} tokens of \
                 context for {parallel} sequence{} beside the weights (by estimate: {}); name a \
                 smaller context or fewer sequences with --parallel",
                plan::pool_tokens(fit, parallel),
                if parallel == 1 { "" } else { "s" },
                taken()
            )));
        }
        if plan.context() == 0 {
            return Err(refuse(format!(
                "the devices have no room for sequence state next to the model (by estimate: \
                 {}); name fewer sequences with --parallel or another split",
                taken()
            )));
        }
        if site.beside && asked.is_none() && plan.context() < self.smallest {
            return Err(LoadError::NoRoom(format!(
                "the devices have room for the indexer's keys of a context of {} tokens next to \
                 what is loaded, less than the {} a model is loaded for (by estimate: {})",
                plan.context(),
                self.smallest,
                taken()
            )));
        }
        if let Some(least) = plan.too_short() {
            return Err(refuse(match plan.bound {
                plan::Bound::Vram => format!(
                    "the devices have room for the indexer's keys of {} tokens beside the \
                     weights, fewer than the {least} a model is served with; name a smaller \
                     context with --context to take it all the same (by estimate: {})",
                    plan.context(),
                    taken()
                ),
                plan::Bound::Ram => format!(
                    "the RAM holds the K and V of {} tokens ({}), fewer than the {least} a model \
                     is served with; name a smaller context with --context to take it all the \
                     same, or a larger --ram",
                    plan.context(),
                    plan.why()
                ),
            }));
        }
        let all = plan::pool_pages(plan.context(), parallel);
        let pages = plan::AttentionKind::Indexed.near_pages(near, all);
        // Where every page of the context is near, nothing of K and V lies in RAM.
        let verdict = pages.and_then(|_| plan.ram_verdict(parallel));
        match verdict {
            Some(Err(why)) => {
                return Err(refuse(format!(
                    "--context {}: {why}; name a smaller context or a larger --ram",
                    plan.wanted
                )));
            }
            Some(Ok(verdict)) if !verdict.within => tracing::warn!(
                "--context {}: {}; the prompt cache gives way to K and V as the sequences grow \
                 into them",
                plan.wanted,
                verdict.said
            ),
            Some(Ok(verdict)) => tracing::info!("plan: {}", verdict.said),
            None => {}
        }
        let why = match pages {
            Some(_) => plan.why(),
            None => plan::ContextPlan::new(asked, self.wish, fit, parallel, None).why(),
        };
        let said = match pages {
            None => String::new(),
            Some(first) => format!(
                "K and V of the first {first} pages stay in VRAM: {}",
                if near < chosen {
                    "as many as the pool's one buffer a device holds beside the indexer's keys of \
                     the context wanted"
                        .to_owned()
                } else {
                    format!(
                        "as many as the room beside the weights, the step and the indexer's keys \
                         of {keys} pages holds (nothing else of a dense model takes that VRAM)"
                    )
                }
            ),
        };
        Ok(InRam {
            context: plan.context(),
            why,
            default_line: plan.default_line(),
            near: Near { pages, said, far_page },
        })
    }
}

/// Steps of [`WIDE_ROWS`] rows as the plan's last word ([`Planning::wide_steps`]).
struct Wide {
    /// Whether every device has the room for them beside the context.
    fits: bool,
    /// What the engine locks to run with them, where the RAM it may lock is less.
    short_of_ram: Option<ShortOfRam>,
    /// What the devices take with them.
    footprint: Vec<Footprint>,
    /// What each takes more than with the steps planned before.
    more: Vec<Bytes>,
}

/// What steps of [`WIDE_ROWS`] rows need of the host's RAM, and what there is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShortOfRam {
    needs: Bytes,
    more: Bytes,
    /// The most the engine may take, its ordinary memory included.
    limit: Bytes,
}

impl Planning<'_> {
    /// What the devices take with steps of [`WIDE_ROWS`] rows for prompts, and whether that fits
    /// beside `pages` pages of context (the K and V of the first `near` in VRAM, `None`: of
    /// all), the sequences and the drafter. These steps come last: no context gives way for them,
    /// named or not, so what a measurement finds never changes how much a server holds.
    /// An operator who names the rows (`--ubatch-size`, or `--batch-size`) has what they name.
    /// Nor may they make a load fail that has the RAM for narrower ones: they stage more rows,
    /// and the checkpoints of a model with sliding windows grow with its rings.
    ///
    /// `split_pays`: whether a split over several devices of this backend was measured to read
    /// prompts faster with them: CUDA's. On Vulkan the 27B read 8K tokens 35 % slower with them
    /// (and Muse Glimmer 9 % faster), and no split was measured on HIP.
    fn wide_steps(
        &self,
        options: &LoadOptions,
        devices: &[DeviceFacts],
        placement: &Placement,
        (pages, near): (u32, Option<u32>),
        split_pays: bool,
    ) -> Option<Wide> {
        let rows = self.part.max_rows;
        let named = options.ubatch.is_some() || options.batch.is_some();
        if named || rows >= WIDE_ROWS || (devices.len() > 1 && !split_pays) {
            return None;
        }
        let part = Options { max_rows: WIDE_ROWS, ..self.part.clone() };
        let sms = multiprocessors_of(devices);
        let footprint = self.estimate.footprint(placement, &part, self.parallel, &sms);
        let narrow = self.footprint_of(placement, devices);
        let fixed = |f: &Footprint| f.fixed(self.parallel);
        let more: Vec<Bytes> = footprint
            .iter()
            .zip(&narrow)
            .map(|(wide, narrow)| Bytes(fixed(wide).saturating_sub(fixed(narrow))))
            .collect();
        let has_room = |(d, f): (&DeviceFacts, &Footprint)| {
            self.vram_of(f, pages, near) <= d.room.saturating_sub(VRAM_HEADROOM)
        };
        let fits = devices.iter().zip(&footprint).all(has_room);
        let page: u64 = footprint.iter().map(|f| f.per_page).sum();
        let ram = |part: &Options| self.ram_to_run(options, placement, part, page);
        let ((needs, transit), (now, _)) = (ram(&part), ram(self.part));
        // As the budget has it (`Budget::cut_to`): the cap of the devices' host heap on Vulkan
        // holds for what is page-locked, and on a heap of its own what is in transit comes on
        // top of it; on a pool it is the same RAM.
        let (ram, _) = super::ram::lockable(options.ram, None);
        let heap = self.heap.map(|h| h.planned(self.pool_takes(devices, &footprint, pages, near)));
        let over = match heap {
            Some(heap) if heap.pool.is_some() => 0,
            _ => transit,
        };
        let limit = heap.map_or(ram, |heap| ram.min(heap.cap + over));
        let short_of_ram = (needs > limit).then(|| ShortOfRam {
            needs: Bytes(needs),
            more: Bytes(needs.saturating_sub(now)),
            limit: Bytes(limit),
        });
        Some(Wide { fits, short_of_ram, footprint, more })
    }

    /// The RAM the engine takes to run with the options `part`, as known before the model is
    /// built ([`Budget::of`] counts it exactly after): the token embedding table and the staged
    /// rows, the image tower's weights, the checkpoints the prompt cache always keeps, with
    /// `--cache` what passes through RAM to the drive (`page`: a page over all devices), and
    /// [`plan::RUN_RAM`] for the step buffers. And what of it is ordinary memory, not
    /// page-locked: the checkpoints in transit to the drive and back ([`SsdConfig::transit_ram`]).
    fn ram_to_run(
        &self,
        options: &LoadOptions,
        placement: &Placement,
        part: &Options,
        page: u64,
    ) -> (u64, u64) {
        let drive = options.cache.is_some();
        let checkpoint: u64 = (0..placement.n_devices())
            .map(|d| checkpoint_bytes(self.estimate.shape(), placement, d, part))
            .sum();
        let through = |page| if drive { SsdConfig::planned_ram(checkpoint, page) } else { 0 };
        let needs = self.estimate.pinned_table(placement, part)
            + self.tower_ram
            + checkpoint * u64::from(ares_runtime::floor_places(self.parallel, drive))
            + through(page)
            + plan::RUN_RAM;
        (needs, through(0))
    }

    /// Whether prompts are read in the steps `wide` on `opened`: where these and the RAM have
    /// the room.
    /// Several devices read them faster so whatever the file (`dense/steps.rs` of `ares-model`:
    /// more or larger groups overlap). One device is measured ([`wide_steps`]). Without the room
    /// the log says what a smaller context would give, where the file may gain at all.
    fn widens<D: GpuDevice>(
        &self,
        opened: &[D],
        devices: &[DeviceFacts],
        wide: &Wide,
    ) -> Result<bool, LoadError> {
        let rows = self.part.max_rows;
        let more = on_devices(&wide.more, devices);
        let may_gain = || match opened {
            [device] => may_gain::<D::Gpu>(&self.estimate, device, rows).map_err(model_error),
            _ => Ok(true),
        };
        if !wide.fits {
            if may_gain()? {
                tracing::info!(
                    "prompts: steps of {rows} rows; steps of {WIDE_ROWS} may read them faster and \
                     take {more} more of VRAM, which the context does not leave: a smaller \
                     --context does{}",
                    self.context_beside(devices, wide)
                        .map_or(String::new(), |tokens| format!(" (by estimate {tokens})"))
                );
            }
            return Ok(false);
        }
        if let Some(ram) = wide.short_of_ram {
            if may_gain()? {
                tracing::info!(
                    "prompts: steps of {rows} rows; steps of {WIDE_ROWS} may read them faster and \
                     take {} more of RAM: the engine needs up to {} to run with them, and may \
                     take {}",
                    ram.more,
                    ram.needs,
                    ram.limit
                );
            }
            return Ok(false);
        }
        if opened.len() > 1 {
            tracing::info!(
                "prompts: steps of {WIDE_ROWS} rows, in groups the devices work on side by side; \
                 {more} more of VRAM than steps of {rows}"
            );
            return Ok(true);
        }
        let begun = Instant::now();
        let measured =
            wide_steps::<D::Gpu>(&self.estimate, &opened[0], rows).map_err(model_error)?;
        let Some(steps) = measured else { return Ok(false) };
        let pays = steps.pay(RuntimeConfig::default().lone_ms);
        tracing::info!(
            "prompts: steps of {} rows; the weight products of {rows} rows take {:.1} ms in steps \
             of {rows} rows and {:.1} ms in steps of {WIDE_ROWS}, which take {more} more of VRAM \
             (measured in {:.0} ms)",
            if pays { WIDE_ROWS } else { rows },
            steps.products_ms[0],
            steps.products_ms[1],
            begun.elapsed().as_secs_f64() * 1e3
        );
        Ok(pays)
    }

    /// The most tokens of context that leave the room for `wide`, where all K and V lie in VRAM.
    fn context_beside(&self, devices: &[DeviceFacts], wide: &Wide) -> Option<u32> {
        let tokens =
            plan::pool_tokens(self.pages_that_fit(devices, &wide.footprint), self.parallel);
        (!self.kv_in_ram && tokens >= 1024).then_some(tokens / 1024 * 1024)
    }
}

/// `bytes` of each of `devices`, for the log.
fn on_devices(bytes: &[Bytes], devices: &[DeviceFacts]) -> String {
    let each = bytes.iter().zip(devices);
    join(each.map(|(bytes, d)| format!("{bytes} on device {}", d.ordinal)), " and ")
}

/// The attention blocks device `index` of `placement` holds heads of.
fn attention_layers(config: &Shape, placement: &Placement, index: usize) -> u32 {
    let blocks = &placement.devices[index].blocks;
    let held = |layer: usize| blocks[layer].as_ref().is_some_and(|s| !s.heads.is_empty());
    (0..blocks.len()).filter(|layer| config.is_attention(*layer) && held(*layer)).count() as u32
}

/// The context of a model whose K and V lie in RAM ([`Planning::context_in_ram`]): its tokens,
/// why, and its near pages.
struct InRam {
    context: u32,
    why: String,
    default_line: Option<String>,
    near: Near,
}

/// The first pages of the pool whose K and V stay in VRAM where the rest lie in page-locked RAM
/// (Q9), and why, for the log.
struct Near {
    /// `None`: every page's K and V are in VRAM.
    pages: Option<u32>,
    said: String,
    /// The K and V of a page beyond VRAM, over all devices.
    far_page: u64,
}

impl Near {
    /// Every page in VRAM: an attention that reads every cell of the context each row.
    fn all() -> Self {
        Self { pages: None, said: String::new(), far_page: 0 }
    }

    /// The plan's line of the near pages, for a pool of `pages` pages on `held` as `footprint`
    /// takes them.
    fn log(&self, held: &[Held], footprint: &[Footprint], pages: u32) {
        let Some(near) = self.pages else { return };
        tracing::info!(
            "plan: {}; K and V of the other {} pages in page-locked RAM as sequences grow into \
             them, {} at most ({} a page); the indexer's keys of every page in VRAM ({})",
            self.said,
            pages.saturating_sub(near),
            Bytes(self.far_page * u64::from(pages.saturating_sub(near))),
            Bytes(self.far_page),
            join(
                held.iter().zip(footprint).map(|(h, f)| format!(
                    "{} a page on device {}",
                    Bytes(f.per_page - f.per_page_kv),
                    h.device.ordinal()
                )),
                ", "
            )
        );
    }
}

/// The devices whose largest buffer is below the pool of `pages` pages (the pages are one
/// buffer a device, #257), for a refusal: empty where none is.
fn buffer_bound(devices: &[DeviceFacts], footprint: &[Footprint], pages: u32) -> String {
    let pools: Vec<u64> =
        footprint.iter().map(|f| u64::from(pages).saturating_mul(f.per_page)).collect();
    pools_past_buffers(devices, &pools)
}

/// The devices whose pool of `pools[d]` bytes passes their largest buffer, for a refusal: empty
/// when every pool fits.
fn pools_past_buffers(devices: &[DeviceFacts], pools: &[u64]) -> String {
    join(
        devices.iter().zip(pools).filter(|(h, pool)| **pool > h.largest_buffer).map(|(h, _)| {
            format!("device {} makes no buffer over {}", h.ordinal, Bytes(h.largest_buffer))
        }),
        ", ",
    )
}

/// What other programs and this process already hold of device `h`, for a refusal, where the
/// driver says and either is enough to matter: the room of a plan is what they leave (#133).
fn others_note(h: &DeviceFacts) -> String {
    match h.others {
        Some(e) if e.others.max(e.process) >= OTHERS_WORTH_SAYING => format!(
            " (held elsewhere: {} of device {}, by this process already: {})",
            Bytes(e.others),
            h.ordinal,
            Bytes(e.process)
        ),
        _ => String::new(),
    }
}

/// What other programs hold of a device before a refusal names it: a desktop holds a few
/// hundred MiB of a card that drives its display.
const OTHERS_WORTH_SAYING: u64 = 1 << 30;

/// What a load of a model would come to on devices that are not open.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Outlook {
    pub(crate) split: SplitKind,
    /// The devices the model would be on, by their numbers.
    pub(crate) devices: Vec<u32>,
    /// The tokens of context that fit, for all sequences together, at most the wish (default or
    /// own).
    pub(crate) context: u32,
    /// What the model takes with the least context it is loaded for, and what a plan may take.
    pub(crate) needs: u64,
    pub(crate) room: u64,
}

/// What a load with `options` would do with the model of `gguf` on `devices`, by the same plan. The
/// options that name files are left out: they are checked when the model is loaded.
pub(super) fn outlook(
    gguf: &Gguf,
    options: &LoadOptions,
    devices: &[DeviceFacts],
    backend: plan::Backend,
) -> Result<Outlook, LoadError> {
    let config = planned(gguf)?;
    let options = LoadOptions {
        drafters: options.drafters.as_ref().filter(|list| list.is_empty()).cloned(),
        window: None,
        draft_vocabulary: None,
        mmproj: None,
        mmproj_weights: plan::ProjectorWeights::Ram,
        image_max_tokens: None,
        expert_prune: None,
        ..options.clone()
    };
    let asked = Asked::read(gguf, &config, &options, false)?;
    let part = asked.part_options(&options)?;
    let parallel = asked.parallel;
    let wish = plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
    let plan = Planning {
        tensor_split: backend != plan::Backend::Vulkan,
        estimate: Estimate::for_options(gguf, &part).map_err(model_error)?,
        part: &part,
        parallel,
        smallest: plan::smallest_context(&options, wish),
        wish,
        kv_in_ram: plan::AttentionKind::of(gguf).kv_in_ram(),
        tower_ram: 0,
        tower: None,
        heap: None,
    };
    let (split, _) = plan.split(&options, devices, devices.len())?;
    let on = match split {
        SplitKind::Single => vec![devices[plan.single_device(devices)?].clone()],
        _ => devices.to_vec(),
    };
    let room = on.iter().map(|device| device.room.saturating_sub(VRAM_HEADROOM)).sum();
    let site = Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
    let mut outlook = Outlook {
        split,
        devices: on.iter().map(|device| device.ordinal).collect(),
        context: 0,
        needs: 0,
        room,
    };
    // Spread for the whole context, as a load without a named one.
    let Ok((spread, _)) = plan.spread(&options, &site, &on, split) else {
        let pages = plan::pool_pages(plan.smallest, parallel);
        let sms = multiprocessors_of(&on).into_iter().max().unwrap_or(1);
        let whole = plan.estimate.whole(&part, parallel, pages, sms);
        outlook.needs = whole.shared + whole.per_device * on.len() as u64;
        return Ok(outlook);
    };
    let placement = plan.estimate.place(&spread, &part).map_err(model_error)?;
    let footprint = plan.footprint_of(&placement, &on);
    let fit = plan.pages_that_fit(&on, &footprint);
    outlook.context = plan::pool_tokens(fit, parallel).min(wish.tokens);
    let pages = plan::pool_pages(plan.smallest, parallel);
    outlook.needs = footprint.iter().map(|f| plan.vram_of(f, pages, Some(1))).sum();
    Ok(outlook)
}

/// Refuses what `options` ask of the model of `gguf` that no load would do, before a device is
/// touched and before the file is there; with a drafter that is not there either when one is
/// `promised`.
pub(super) fn check(gguf: &Gguf, options: &LoadOptions, promised: bool) -> Result<(), LoadError> {
    let config = planned(gguf)?;
    Asked::read(gguf, &config, options, promised)?.part_options(options).map(drop)
}

/// What the shares of a dense split depend on besides the memory the devices have now: the
/// model file, the devices in the load's order (name and UUID), the backend, and the options
/// the shares follow (#626).
#[derive(Clone, Debug, PartialEq)]
struct SplitKey {
    model: String,
    devices: Vec<String>,
    backend: String,
    context: u32,
    parallel: u32,
    kv: (CacheFormat, CacheFormat),
    drafters: String,
    split: SplitKind,
}

impl SplitKey {
    fn of(
        gguf: &Gguf,
        devices: Vec<String>,
        backend: &str,
        options: &LoadOptions,
        wish: plan::Wish,
        part: &Options,
        split: SplitKind,
    ) -> Self {
        Self {
            model: ares_model::files::fingerprint(gguf),
            devices,
            backend: backend.to_owned(),
            context: options.context.unwrap_or(wish.tokens),
            parallel: options.parallel.unwrap_or(plan::DEFAULT_PARALLEL),
            kv: part.kv,
            drafters: drafter_key(part),
            split,
        }
    }

    fn text(&self) -> String {
        format!(
            "model {}\ndevices {}\nbackend {}\ncontext {}\nparallel {}\nkv {} {}\ndrafters \
             {}\nsplit {}\n",
            self.model,
            join(&self.devices, ", "),
            self.backend,
            self.context,
            self.parallel,
            plan::format_name(self.kv.0),
            plan::format_name(self.kv.1),
            self.drafters,
            self.split.name(),
        )
    }

    /// Whether `kept` holds this key: every line of the key is there and equals it. A file of
    /// another key (or without these lines) is another key, not damaged.
    fn matches(&self, kept: &split::Kept) -> bool {
        self.text().lines().all(|line| {
            let (key, want) = line.split_once(' ').expect("a key line");
            kept.value(key) == Some(want)
        })
    }
}

/// What the drafters of a load are, for the key of its kept shares: which take part, their
/// files' fingerprints (the model file's own is its fingerprint), the rows of a draft window
/// and the draft vocabulary.
fn drafter_key(part: &Options) -> String {
    let mut parts = Vec::new();
    if part.mtp {
        parts.push("mtp".to_owned());
    }
    if let Some(file) = &part.mtp_file {
        parts.push(format!("mtp-file {}", ares_model::files::fingerprint(file)));
    }
    if let Some(drafter) = &part.dflash {
        parts.push(format!("dflash {}", ares_model::files::fingerprint(&drafter.gguf)));
    }
    if part.window_rows > 0 {
        parts.push(format!("window-rows {}", part.window_rows));
    }
    if let Some(list) = &part.draft_vocabulary {
        parts.push(format!("vocabulary {} tokens", list.len()));
    }
    if parts.is_empty() { "none".to_owned() } else { parts.join("; ") }
}

/// The file and text to write for the shares a load chose now.
type ToKeep = Option<(PathBuf, String)>;

/// A dense split kept in `<model>-<hash>.split` in the prompt cache's directory: for which key
/// and the shares it holds.
struct KeptSplit {
    file: PathBuf,
    spread: Spread,
}

impl KeptSplit {
    /// Reads the split kept in `dir` for `key` and `devices` of `split`, if there is one. A key
    /// that matches no file is simply none kept; a damaged file is ignored with a warning;
    /// neither is an error.
    fn read(
        dir: &Path,
        model: &Path,
        key: &SplitKey,
        split: SplitKind,
        devices: usize,
    ) -> Option<Self> {
        let file = split::keyed_file(dir, model, &key.text());
        let kept = split::Kept::read(&file)?;
        if !key.matches(&kept) {
            return None;
        }
        match Self::parse(&kept, split, devices) {
            Ok(spread) => Some(Self { file: kept.file().to_path_buf(), spread }),
            Err(why) => {
                tracing::warn!(
                    "the split kept in {} is damaged ({why}): the shares are chosen anew",
                    kept.file().display()
                );
                None
            }
        }
    }

    fn parse(kept: &split::Kept, split: SplitKind, devices: usize) -> Result<Spread, String> {
        let shares = kept.value("shares").ok_or("no shares line")?;
        let shares = shares_of(shares, devices)?;
        match split {
            SplitKind::Tensor => match kept.value("attention") {
                Some(attention) => {
                    Ok(Spread::TensorWithAttention(shares, shares_of(attention, devices)?))
                }
                None => Ok(Spread::Tensor(shares)),
            },
            SplitKind::Layer => {
                if kept.value("attention").is_some() {
                    return Err("a split by layers has no shares of the attention heads".into());
                }
                Ok(Spread::Layer(shares))
            }
            SplitKind::Single => Err("one device has no shares".into()),
        }
    }

    /// The file's text for `spread` under `key`, or `None` where there are no shares to keep.
    fn text(key: &SplitKey, spread: &Spread) -> Option<String> {
        let mut text = key.text();
        match spread {
            Spread::Tensor(shares) => {
                text += &format!("shares {}\n", shares_text_of(shares));
            }
            Spread::TensorWithAttention(shares, attention) => {
                text += &format!(
                    "shares {}\nattention {}\n",
                    shares_text_of(shares),
                    shares_text_of(attention)
                );
            }
            Spread::Layer(shares) => {
                text += &format!("shares {}\n", shares_text_of(shares));
            }
            Spread::Single | Spread::TensorByHalf(..) => return None,
        }
        Some(text)
    }
}

/// The shares of a line of a kept split, as written.
fn shares_text_of(shares: &[f64]) -> String {
    join(shares.iter(), ", ")
}

/// The shares of a line of a kept split, checked for `devices` devices.
fn shares_of(text: &str, devices: usize) -> Result<Vec<f64>, String> {
    let shares: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>().map_err(|_| format!("'{s}' is no share")))
        .collect::<Result<_, _>>()?;
    if shares.len() != devices {
        return Err(format!("{} shares for {devices} devices", shares.len()));
    }
    if shares.iter().any(|s| !s.is_finite() || *s < 0.0) || shares.iter().sum::<f64>() <= 0.0 {
        return Err("the shares are not usable".into());
    }
    Ok(shares)
}

/// The plan's line of the split and its shares.
fn log_split(held: &[Held], split: SplitKind, why_split: &str, spread: &Spread, why_shares: &str) {
    tracing::info!(
        event = "load_plan",
        split = match split {
            SplitKind::Single => "single",
            SplitKind::Tensor => "tensor",
            SplitKind::Layer => "layer",
        },
        devices = %ordinals(held),
        "plan: {} on device{} {} ({why_split}){}",
        match split {
            SplitKind::Single => "everything",
            SplitKind::Tensor => "tensor split",
            SplitKind::Layer => "layer split",
        },
        if held.len() == 1 { "" } else { "s" },
        ordinals(held),
        match spread {
            Spread::Tensor(shares) | Spread::Layer(shares) =>
                format!(", shares {} ({why_shares})", shares_text(shares)),
            Spread::TensorWithAttention(shares, attention) => format!(
                ", shares {} ({why_shares}), of the attention heads with their K and V {}",
                shares_text(shares),
                shares_text(attention)
            ),
            _ => String::new(),
        }
    );
}

/// The plan's line of the formats of K and V and the drafters.
fn log_drafting(options: &LoadOptions, asked: &Asked, held: &[Held], placement: &Placement) {
    super::log_formats(asked.kv);
    tracing::info!(
        event = "load_formats",
        k_format = plan::format_name(asked.kv.0),
        v_format = plan::format_name(asked.kv.1),
        "plan: K in {}, V in {}; {}",
        plan::format_name(asked.kv.0),
        plan::format_name(asked.kv.1),
        match (asked.drafts(), &placement.draft) {
            (false, _) => match options.drafters {
                Some(_) => "no drafters (--drafters none): no speculation".to_owned(),
                None => "no model drafter (the file has no MTP block): no speculation".to_owned(),
            },
            (true, Some(draft)) => format!(
                "drafts from {} on device {} ({}) and from earlier text, windows of up to {} \
                 rows; whose drafts and how many are chosen for every step from the price of a \
                 step, measured at load, and the acceptance, measured while running",
                match (asked.mtp, &asked.dflash) {
                    (true, Some(_)) => "the model's MTP block and the DFlash drafter",
                    (true, None) => "the model's MTP block",
                    (false, _) => "the DFlash drafter",
                },
                held[draft.device].device.ordinal(),
                match &asked.vocabulary {
                    Some(list) => format!("a vocabulary of {} tokens", list.len()),
                    None => format!("the {} tokens whose head rows are there", draft.head_rows),
                },
                asked.window,
            ),
            (true, None) => {
                "no speculation: the model has no MTP block on a device of this placement"
                    .to_owned()
            }
        }
    );
}

/// What each device took, by the parts' reports and the device's own, next to
/// the estimate (`footprint`).
fn log_taken(
    model: &Dense,
    held: &[Held],
    footprint: &[Footprint],
    parallel: u32,
    pages: u32,
) -> Result<(), LoadError> {
    for ((h, report), f) in held.iter().zip(model.reports()).zip(footprint) {
        let state = report.state_bytes_per_slot * u64::from(parallel);
        let rings = report.ring_bytes_per_slot * u64::from(parallel);
        let state_line = if rings > 0 {
            format!(
                "state {} ({} per sequence, of which sliding-window rings {}),",
                Bytes(state),
                Bytes(report.state_bytes_per_slot),
                Bytes(rings),
            )
        } else {
            format!(
                "recurrent state {} ({} per sequence),",
                Bytes(state),
                Bytes(report.state_bytes_per_slot),
            )
        };
        let kv_bytes = report.page_bytes * u64::from(pages);
        let draft = report.mtp.as_ref().map_or(0, |d| d.carry + d.scratch + d.records);
        let exact = report.exact_bytes + report.mtp.as_ref().map_or(0, |d| d.exact);
        let known = report.weight_bytes
            + state
            + kv_bytes
            + exact
            + report.scratch_bytes
            + report.kept_bytes
            + draft;
        let (taken, free) = h.taken()?;
        crate::progress::fact(
            &format!("Device {}", h.device.ordinal()),
            format_args!(
                "holds weights {}, K and V {}; {} taken, {} free",
                Bytes(report.weight_bytes),
                Bytes(kv_bytes),
                Bytes(taken),
                Bytes(free)
            ),
        );
        tracing::info!(
            event = "device_loaded",
            device = h.device.ordinal(),
            weight_bytes = report.weight_bytes,
            upload_ms = u64::try_from(report.upload.as_millis()).unwrap_or(u64::MAX),
            state_bytes = state,
            kv_bytes = kv_bytes,
            taken_bytes = taken,
            free_bytes = free,
            "device {} ({}): weights {} in {:.1} s{}{}, {} K and V {} ({} per 1000 tokens), \
             exact K/V entries {}, step scratch {}, inputs kept for draft windows {}, MTP block \
             buffers {}, everything else {}; taken {}, free {}",
            h.device.ordinal(),
            report.device,
            Bytes(report.weight_bytes),
            report.upload.as_secs_f64(),
            report
                .mtp
                .as_ref()
                .map(|d| format!(" (of which the MTP block {})", Bytes(d.weights)))
                .unwrap_or_default(),
            embedding_note(&report.embedding),
            state_line,
            Bytes(kv_bytes),
            Bytes(report.page_bytes * 1000 / u64::from(CELLS_PER_PAGE)),
            Bytes(exact),
            Bytes(report.scratch_bytes),
            Bytes(report.kept_bytes),
            Bytes(draft),
            Bytes(taken.saturating_sub(known)),
            Bytes(taken),
            Bytes(free),
        );
        tracing::info!(
            "device {}: the ledger holds {} in {} reservations: {}; {} of what the device took \
             are in no reservation (the sampler's buffers, allocation granularity)",
            h.device.ordinal(),
            Bytes(report.ledger.iter().map(|(_, bytes)| bytes).sum()),
            report.ledger.len(),
            join(
                report.ledger.iter().map(|(name, bytes)| format!("{name} {}", Bytes(*bytes))),
                "; "
            ),
            Bytes(taken.saturating_sub(report.ledger.iter().map(|(_, bytes)| bytes).sum())),
        );
        let really = taken.saturating_sub(kv_bytes);
        // What a plan could still take there: under the cap, or beside the
        // reserve.
        let room = h.device.room()?;
        tracing::info!(
            "device {}: the model without K and V took {} (estimated {}); a plan may take {} \
             more beyond the {} left unreserved, room for about {} more tokens of context",
            h.device.ordinal(),
            Bytes(really),
            Bytes(f.fixed(parallel)),
            Bytes(room.saturating_sub(VRAM_HEADROOM)),
            Bytes(VRAM_HEADROOM),
            (room.saturating_sub(VRAM_HEADROOM) / report.page_bytes.max(1))
                .saturating_mul(u64::from(CELLS_PER_PAGE)),
        );
        if let Opened::Vulkan(device, _) = &h.device {
            super::placement::check_placement(device);
        }
        if report.sliding_layers > 0 {
            tracing::info!(
                "device {}: {}",
                h.device.ordinal(),
                rings_line(&Rings {
                    sliding_layers: report.sliding_layers,
                    ringed_layers: report.ringed_layers,
                    ring_entries: report.ring_entries,
                    ring_bytes_per_sequence: report.ring_bytes_per_slot,
                    parallel,
                    kv_bytes,
                    pages,
                })
            );
        }
        let layouts = &report.layouts;
        tracing::info!(
            "device {}: {}",
            h.device.ordinal(),
            products_line(
                layouts.full_rate,
                h.device.nvidia(),
                layouts.prefill_family.clone(),
                &layouts.paths,
                &layouts.layout_tables
            )
        );
        tracing::info!("device {}: {}", h.device.ordinal(), layouts_line(layouts));
        if let Some(line) = gangs_line(&layouts.gangs) {
            tracing::info!("device {}: {line}", h.device.ordinal());
        }
        if !layouts.probes.is_empty() {
            tracing::debug!("device {}: {}", h.device.ordinal(), probes_line(layouts));
        }
        if let Some(line) = mixer_reads_line(&report.mixer_reads) {
            tracing::info!("device {}: {line}", h.device.ordinal());
        }
        if let Some(load) = &report.dflash {
            tracing::info!("device {}: {}", h.device.ordinal(), dflash_layouts_line(load));
        }
        if let Some(note) = &report.tower_attention {
            tracing::info!("device {}: the image tower: {note}", h.device.ordinal());
        }
    }
    Ok(())
}

/// What the load log says of the sliding-window rings of a device.
struct Rings {
    sliding_layers: usize,
    ringed_layers: usize,
    ring_entries: (u32, u32),
    ring_bytes_per_sequence: u64,
    parallel: u32,
    /// The K and V pages of every attention layer of the device, sliding or not.
    kv_bytes: u64,
    pages: u32,
}

/// The line of the load log about the sliding-window rings: what they take, or why they are off
/// and what the sliding layers keep instead.
fn rings_line(r: &Rings) -> String {
    if r.ringed_layers > 0 {
        let (pages, exact) = r.ring_entries;
        let exact = match exact {
            0 => String::new(),
            tiles => format!(" with {tiles} more tiles kept exact"),
        };
        return format!(
            "{} of {} sliding-window layers keep their K and V in {pages}-page per-sequence \
             rings{exact} ({} per sequence, {} for {} sequences)",
            r.ringed_layers,
            r.sliding_layers,
            Bytes(r.ring_bytes_per_sequence),
            Bytes(r.ring_bytes_per_sequence * u64::from(r.parallel)),
            r.parallel,
        );
    }
    format!(
        "sliding-window rings are off: the context is no larger than a ring would be; the {} \
         sliding layers keep full-context pages instead (the K and V of all layers take {} in \
         all, up to {} pages)",
        r.sliding_layers,
        Bytes(r.kv_bytes),
        r.pages,
    )
}

/// Where the token embedding of a device lies, for the report at start.
fn embedding_note(e: &EmbeddingReport) -> String {
    if !e.embeds {
        return String::new();
    }
    let on_device = match (e.kept_rows, e.shared_with_head) {
        (0, _) => "no rows on the device".to_owned(),
        (rows, true) => format!("{rows} rows on the device, the first rows of the head"),
        (rows, false) => format!("{rows} rows on the device ({})", Bytes(e.kept_bytes)),
    };
    match e.host_bytes {
        0 => format!(", token embedding {} on the device ({on_device})", Bytes(e.table_bytes)),
        host => format!(
            ", token embedding {} in page-locked RAM ({} locked, with the rows of a step; \
             {on_device}; {} of the step scratch for the rows the host stages)",
            Bytes(e.table_bytes),
            Bytes(host),
            Bytes(e.staged_bytes)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::devices::Elsewhere;
    use super::*;

    fn rings(ringed: usize, ring_entries: (u32, u32)) -> Rings {
        Rings {
            sliding_layers: 39,
            ringed_layers: ringed,
            ring_entries,
            ring_bytes_per_sequence: 50 << 20,
            parallel: 2,
            kv_bytes: 3 << 30,
            pages: 1000,
        }
    }

    /// Muse Glimmer's default context is a wish: without `--context` and
    /// without `--parallel` 262144 of its 1048576 tokens; with `--parallel 4`
    /// still 262144; with 8 524288; memory holds less: less; its own is less:
    /// that; `--context` above and below the default is exactly what was
    /// asked.
    #[test]
    fn a_dense_models_default_context_is_a_wish() {
        use ares_model::muse_glimmer::synthetic::Shape as Made;
        let dir = ares_testing::temp::TempDir::new("dense-default-context");
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let device = device(None);

        let made = Made { n_ctx: 1_048_576, ..Made::small(&[true, false], 64) };
        let path = dir.file("model.gguf", &made.bytes());
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        assert_eq!(config.default_context, Some(262_144));
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: plan::smallest_context(
                &options,
                plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel),
            ),
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel),
            kv_in_ram: false,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let placement = plan.estimate.place(&Spread::Single, &part).unwrap();
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&device));
        let fit_plenty = plan::pool_pages(1_048_576, asked.parallel);
        let (context, why, line) = plan
            .context(&options, &site, std::slice::from_ref(&device), &footprint, fit_plenty)
            .unwrap();
        assert_eq!(context, 262_144);
        assert!(why.starts_with("the model's default context is 262144 tokens"), "{why}");
        assert!(
            line.as_deref()
                .unwrap_or_default()
                .contains("context: 262144 tokens is this model's default"),
            "{line:?}"
        );
        // Memory holds less than the default: fewer tokens, rounded down to 1024.
        let held = 100_000u32;
        let fit_less = plan::pool_pages(held, asked.parallel);
        let (context, _, _) = plan
            .context(&options, &site, std::slice::from_ref(&device), &footprint, fit_less)
            .unwrap();
        assert_eq!(context, plan::pool_tokens(fit_less, asked.parallel) / 1024 * 1024);
        assert!(context < 262_144);
        // --context above and below the default is exactly what was asked.
        for named in [524_288u32, 131_072] {
            let options = LoadOptions { context: Some(named), ..options.clone() };
            let (context, why, line) = plan
                .context(&options, &site, std::slice::from_ref(&device), &footprint, fit_plenty)
                .unwrap();
            assert_eq!((context, why.as_str(), line), (named, "as asked", None));
        }
        // --parallel 4 named leaves 262144 at 262144 (262144 / 4 = 65536);
        // --parallel 8 grows it to 8 * 65536 = 524288.
        for (count, want) in [(4u32, 262_144u32), (8, 524_288)] {
            let named = LoadOptions { parallel: Some(count), ..options.clone() };
            let asked = Asked::read(&gguf, &config, &named, false).unwrap();
            let part = asked.part_options(&named).unwrap();
            let wish =
                plan::default_wish(config.n_ctx as u32, config.default_context, named.parallel);
            let plan = Planning {
                tensor_split: true,
                estimate: Estimate::for_options(&gguf, &part).unwrap(),
                part: &part,
                parallel: asked.parallel,
                smallest: plan::smallest_context(&named, wish),
                wish,
                kv_in_ram: false,
                tower_ram: 0,
                tower: None,
                heap: None,
            };
            let placement = plan.estimate.place(&Spread::Single, &part).unwrap();
            let footprint = plan.footprint_of(&placement, std::slice::from_ref(&device));
            let fit = plan::pool_pages(1_048_576, asked.parallel);
            let (context, why, line) = plan
                .context(&named, &site, std::slice::from_ref(&device), &footprint, fit)
                .unwrap();
            assert_eq!(context, want);
            if count == 4 {
                assert!(why.starts_with("the model's default context is 262144 tokens"), "{why}");
                assert!(line.unwrap().contains("is this model's default"), "{count}");
            } else {
                assert!(why.contains(&format!("grown to {want} for {count} sequences")), "{why}");
                assert!(line.unwrap().contains("grown for"), "{count}");
            }
        }

        // The model's own context is less than the default: its own.
        let made = Made { n_ctx: 65_536, ..Made::small(&[true, false], 64) };
        let path = dir.file("model-short.gguf", &made.bytes());
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        let plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: plan::SINGLE_DEVICE_MIN_CONTEXT,
            wish,
            kv_in_ram: false,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let placement = plan.estimate.place(&Spread::Single, &part).unwrap();
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&device));
        let fit = plan::pool_pages(1_048_576, asked.parallel);
        let (context, _, _) =
            plan.context(&options, &site, std::slice::from_ref(&device), &footprint, fit).unwrap();
        assert_eq!(context, 65_536);
    }

    /// The attention shares of a tensor split follow the default wish: the same
    /// devices hold the pages of 262144 tokens (Muse's default) where they do
    /// not hold the model's own 1048576.
    #[test]
    fn a_dense_models_spread_uses_the_default_wish() {
        use ares_model::muse_glimmer::synthetic::Shape as Made;
        let dir = ares_testing::temp::TempDir::new("dense-spread-default");
        let made = Made { n_ctx: 1_048_576, ..Made::kernels() };
        let path = dir.file("model.gguf", &made.bytes());
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        let mut plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: plan::SINGLE_DEVICE_MIN_CONTEXT,
            wish,
            kv_in_ram: false,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let tensor = Spread::Tensor(vec![0.5, 0.5]);
        let placement = plan.estimate.place(&tensor, &part).unwrap();
        let sms = [device(None).multiprocessors; 2];
        let f = plan.estimate.footprint(&placement, &part, plan.parallel, &sms)[0];
        let pages = plan::pool_pages(wish.tokens, plan.parallel);
        let room = VRAM_HEADROOM + f.fixed(plan.parallel) + 2 * f.per_page * u64::from(pages);
        let devices = [
            DeviceFacts { room, bandwidth: 3.0, ..device(None) },
            DeviceFacts { ordinal: 1, room, bandwidth: 1.0, ..device(None) },
        ];
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let default_spread = plan
            .spread(&options, &site, &devices, SplitKind::Tensor)
            .expect("the default wish's pages fit")
            .0;
        plan.wish = plan::default_wish(config.n_ctx as u32, None, None);
        let own = plan.spread(&options, &site, &devices, SplitKind::Tensor);
        if let Ok((spread, _)) = own {
            assert_ne!(spread, default_spread);
        }
    }

    /// `context_in_ram` reads the wish: an indexed dense model with a default
    /// holds the default where 1 GiB of RAM lets the model's own 1048576 take
    /// more.
    #[test]
    fn a_dense_indexed_models_context_in_ram_uses_the_default_wish() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let dir = ares_testing::temp::TempDir::new("dense-ram-default");
        let made = Synthetic {
            shape: Made { n_ctx: 1_048_576, ..Made::small_dense_kernels() },
            ..Synthetic::small(5)
        };
        let path = dir.file("model.gguf", &made.bytes_merged(None, true));
        let gguf = Gguf::open(&path).unwrap();
        let mut config = planned(&gguf).unwrap();
        assert_eq!(config.default_context, None, "a dense Qwen4 has no default");
        config.default_context = Some(262_144);
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = Options { mtp: false, ..asked.part_options(&options).unwrap() };
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        assert_eq!(wish.tokens, 262_144);
        let mut plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: plan::SINGLE_DEVICE_MIN_CONTEXT,
            wish,
            kv_in_ram: true,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let placement = plan.estimate.place(&Spread::Single, &part).unwrap();
        let probe = DeviceFacts { room: 64 << 30, ..device(None) };
        let f = plan.footprint_of(&placement, std::slice::from_ref(&probe))[0];
        let keys_page = f.per_page - f.per_page_kv;
        let pages_own = u64::from(plan::pool_pages(1_048_576, plan.parallel));
        let room = VRAM_HEADROOM + f.fixed(plan.parallel) + keys_page * pages_own + (32 << 20);
        let tight = DeviceFacts { room, ..device(None) };
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&tight));
        let little = LoadOptions { ram: Some(1 << 30), ..options.clone() };
        let found = plan
            .context_in_ram(
                &little,
                &config,
                &site,
                std::slice::from_ref(&tight),
                &footprint,
                &placement,
            )
            .unwrap();
        assert_eq!(found.context, 262_144, "{}", found.why);
        assert!(
            found.default_line.as_deref().unwrap_or_default().contains("262144 tokens")
                || found.why.contains("262144 tokens"),
            "{}",
            found.why
        );
        plan.wish = plan::default_wish(config.n_ctx as u32, None, None);
        let own = plan
            .context_in_ram(
                &little,
                &config,
                &site,
                std::slice::from_ref(&tight),
                &footprint,
                &placement,
            )
            .unwrap();
        assert!(own.context > 262_144, "{}", own.context);
        assert_ne!(found.near.pages, own.near.pages);
    }

    /// The dense outlook reports min(fit, wish): Muse Glimmer's default 262144
    /// (still 262144 with `--parallel 4`, 524288 with 8); a dense Qwen4 has no
    /// default and its own 1048576 is reported where it fits.
    #[test]
    fn a_dense_outlook_uses_the_default_wish() {
        use ares_model::muse_glimmer::synthetic::Shape as Muse;
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let dir = ares_testing::temp::TempDir::new("dense-outlook-default");
        let big = DeviceFacts { room: 64 << 30, ..device(None) };
        let muse_path = dir.file(
            "muse.gguf",
            &Muse { n_ctx: 1_048_576, ..Muse::small(&[true, false], 64) }.bytes(),
        );
        let muse = Gguf::open(&muse_path).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let context = |options: &LoadOptions| {
            super::super::outlook::dense(
                &muse,
                options,
                std::slice::from_ref(&big),
                plan::Backend::Cuda,
            )
            .unwrap()
            .context
        };
        assert_eq!(context(&options), 262_144);
        for (count, want) in [(4u32, 262_144u32), (8, 524_288)] {
            let named = LoadOptions { parallel: Some(count), ..options.clone() };
            assert_eq!(context(&named), want);
        }
        let dense = Synthetic {
            shape: Made { n_ctx: 1_048_576, ..Made::small_dense_kernels() },
            ..Synthetic::small(5)
        };
        let dense_path = dir.file("dense.gguf", &dense.bytes_merged(None, true));
        let gguf = Gguf::open(&dense_path).unwrap();
        let found = super::super::outlook::dense(
            &gguf,
            &options,
            std::slice::from_ref(&big),
            plan::Backend::Cuda,
        )
        .unwrap();
        assert_eq!(found.context, 1_048_576, "a dense Qwen4 keeps its own context");
    }

    /// `Pipeline::plan` computes the wish once and its smallest context is the
    /// shared helper's.
    #[test]
    fn a_dense_plans_smallest_context_is_the_shared_helper() {
        use ares_model::muse_glimmer::synthetic::Shape as Made;
        let dir = ares_testing::temp::TempDir::new("dense-plan-smallest");
        let path = dir.file(
            "model.gguf",
            &Made { n_ctx: 1_048_576, ..Made::small(&[true, false], 64) }.bytes(),
        );
        let gguf = Gguf::open(&path).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let mut load = DenseLoad { gguf, options: &options, site: &site, ordinals: 1 };
        let plan = load.plan().unwrap();
        assert_eq!(plan.wish.tokens, 262_144);
        assert_eq!(plan.smallest, plan::smallest_context(&options, plan.wish));
        assert_eq!(plan.smallest, 8192);
    }

    /// The formats of K and V are fields of a dense model's line too (#310), each its own.
    #[test]
    fn the_line_of_the_formats_has_them_as_fields() {
        let asked = Asked {
            kv: (CacheFormat::Q8, CacheFormat::Q5),
            parallel: 1,
            window: 1,
            mtp: false,
            mtp_file: None,
            dflash: None,
            promised: false,
            vocabulary: None,
            projector: None,
        };
        let placement =
            Placement { split: ares_runtime::Split::Single, devices: Vec::new(), draft: None };
        let options = LoadOptions::new("model.gguf");
        let lines = crate::load::json_lines(|| log_drafting(&options, &asked, &[], &placement));
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "load_formats");
        assert_eq!(fields["k_format"], "q8");
        assert_eq!(fields["v_format"], "q5");
        assert!(fields.get("indexer_key_format").is_none(), "{fields}");
    }

    #[test]
    fn the_ring_line_says_per_sequence_and_for_all_of_them() {
        let line = rings_line(&rings(39, (20, 0)));
        assert!(line.contains("39 of 39 sliding-window layers"), "{line}");
        assert!(line.contains("20-page per-sequence rings"), "{line}");
        assert!(
            line.contains("rings (50.0 MiB per sequence, 100.0 MiB for 2 sequences)"),
            "{line}"
        );
        // A format with a tile mean keeps the first and the newest tiles exact.
        let line = rings_line(&rings(39, (16, 3)));
        assert!(line.contains("16-page per-sequence rings with 3 more tiles kept exact"), "{line}");
    }

    #[test]
    fn the_ring_line_names_why_the_rings_are_off() {
        let line = rings_line(&rings(0, (0, 0)));
        assert!(line.contains("the context is no larger than a ring would be"), "{line}");
        assert!(line.contains("the K and V of all layers take"), "{line}");
        assert!(line.contains("the 39 sliding layers keep full-context pages"), "{line}");
    }

    fn device(others: Option<Elsewhere>) -> DeviceFacts {
        DeviceFacts {
            ordinal: 0,
            room: 9 << 30,
            multiprocessors: 32,
            bandwidth: 1.0,
            rate_measured: false,
            total: 16 << 30,
            others,
            largest_buffer: u64::MAX,
        }
    }

    /// Q8: a `qwen4exp` file without experts is the dense pipeline's by the file, and its plan
    /// takes its whole context (past the indexer's dense limit its rows read the cells the
    /// indexer selects, Q7); one with experts is the mixture's. The outlook (`ares setup`'s
    /// rule) takes the same way.
    #[test]
    fn a_dense_qwen4_is_planned_by_the_dense_load_with_its_whole_context() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let dense =
            Synthetic { shape: Made { ngram: None, ..Made::small_dense() }, ..Synthetic::small(3) };
        let open = |name: &str, bytes: Vec<u8>| {
            let path = std::env::temp_dir()
                .join(format!("ares-server-dense-{name}-{}.gguf", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            Gguf::open(&path).unwrap()
        };
        let gguf = open("qwen4", dense.bytes_merged(None, true));
        assert!(super::super::is_dense(&gguf).unwrap());
        let shape = planned(&gguf).unwrap();
        let limit = dense_limit(&shape).expect("the indexer's dense limit");
        assert_eq!(shape.n_ctx, dense.shape.n_ctx);
        assert!(dense.shape.n_ctx > limit, "the made-up model's context passes the limit");
        assert!(streams_note(&shape).contains(&format!("dense limit of {limit} cells")));
        let options = LoadOptions::new("dense.gguf");
        let found =
            super::super::outlook::dense(&gguf, &options, &[device(None)], plan::Backend::Cuda)
                .unwrap();
        assert!(found.context as usize > limit, "{} within {limit}", found.context);
        assert!(found.needs > 0);
        let mixture = Synthetic::small(3);
        assert!(
            !super::super::is_dense(&open("mixture", mixture.bytes_merged(None, true))).unwrap()
        );
    }

    /// Review B of the mixture pipeline's part 2, finding 1, and Q10: where no single device holds
    /// a dense Qwen4 the load chooses a split by layers (its tensor split decodes faster and reads
    /// prompts slower: `Shape::splits_by_tensor`); `--split tensor` and shares
    /// of the attention heads put it under a tensor split.
    #[test]
    fn a_dense_qwen4_no_single_device_holds_is_split_by_layers_unless_asked() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let made = Synthetic { shape: Made::small_dense_kernels(), ..Synthetic::small(3) };
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-qwen4-split-{}.gguf", std::process::id()));
        std::fs::write(&path, made.bytes_merged(None, true)).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let options = LoadOptions { parallel: Some(64), ..LoadOptions::new("dense.gguf") };
        let outlook = |devices: &[DeviceFacts], options: &LoadOptions| {
            super::super::outlook::dense(&gguf, options, devices, plan::Backend::Cuda).unwrap()
        };
        let big = DeviceFacts { room: 64 << 30, ..device(None) };
        let alone = outlook(std::slice::from_ref(&big), &options);
        assert_eq!(alone.split, SplitKind::Single);
        assert!(alone.context > 0 && alone.needs > 0);
        // Two devices, each with the headroom and 90 % of what the model needs on one. Each keeps
        // the branch state of the step's draft trees whole, which a split by layers does not
        // halve: with trees on 85 % no longer holds the split here, 88 % does.
        let room = VRAM_HEADROOM + alone.needs * 90 / 100;
        let two = [
            DeviceFacts { room, ..device(None) },
            DeviceFacts { ordinal: 1, room, ..device(None) },
        ];
        let found = outlook(&two, &options);
        assert_eq!(found.split, SplitKind::Layer);
        assert_eq!(found.devices, [0, 1]);
        assert!(found.context > 0, "no context split by layers: {found:?}");

        let tensor = LoadOptions { split: Some(SplitKind::Tensor), ..options.clone() };
        // The split as asked; this small model's heads of 128 values are no whole blocks of its
        // weights' 256, so no context is found for it (the GPU tests cut T1 and T2).
        super::super::outlook::check(&gguf, &tensor, false).unwrap();
        assert_eq!(outlook(&two, &tensor).split, SplitKind::Tensor);
    }

    /// On Vulkan, whose devices share no layer, a dense model that takes a tensor split by default
    /// on CUDA is split by layers where no device holds it alone, and a tensor split is refused by
    /// name. The plan's numbers are the split's: each device takes its layers and no more.
    #[test]
    fn on_vulkan_a_dense_model_no_single_device_holds_is_split_by_layers() {
        use ares_model::qwen35::synthetic::{Shape as Made, Synthetic};
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-vulkan-{}.gguf", std::process::id()));
        std::fs::write(&path, Synthetic::new(Made::served()).bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let options = LoadOptions { parallel: Some(64), ..LoadOptions::new("dense.gguf") };
        let outlook = |devices: &[DeviceFacts], options: &LoadOptions, backend| {
            super::super::outlook::dense(&gguf, options, devices, backend)
        };
        let big = DeviceFacts { room: 64 << 30, ..device(None) };
        let one = std::slice::from_ref(&big);
        let alone = outlook(one, &options, plan::Backend::Vulkan).unwrap();
        assert_eq!(alone.split, SplitKind::Single);
        let room = VRAM_HEADROOM + alone.needs * 90 / 100;
        let two = [
            DeviceFacts { room, ..device(None) },
            DeviceFacts { ordinal: 1, room, ..device(None) },
        ];
        let on = |backend| outlook(&two, &options, backend).unwrap();
        assert_eq!(on(plan::Backend::Cuda).split, SplitKind::Tensor);
        let found = on(plan::Backend::Vulkan);
        assert_eq!((found.split, found.devices.as_slice()), (SplitKind::Layer, &[0, 1][..]));
        assert!(found.context > 0, "no context split by layers: {found:?}");
        let tensor = LoadOptions { split: Some(SplitKind::Tensor), ..options.clone() };
        let refused = outlook(&two, &tensor, plan::Backend::Vulkan).unwrap_err().to_string();
        assert!(refused.contains("tensor split is not built on Vulkan"), "{refused}");
        assert!(refused.contains("--split layer"), "{refused}");
    }

    /// Steps of 1024 rows take what the context leaves and nothing of it: a context that fills a
    /// device, named or not, keeps every page and the steps their rows; so do rows the operator
    /// names, and a split of a backend whose splits were not measured.
    #[test]
    fn wide_steps_take_only_what_the_context_leaves() {
        use ares_model::qwen35::synthetic::{Shape as Made, Synthetic};
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-wide-{}.gguf", std::process::id()));
        std::fs::write(&path, Synthetic::new(Made::served()).bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        // A named limit: the test does not depend on what this machine has free.
        let options = LoadOptions { ram: Some(8 << 30), ..LoadOptions::new("dense.gguf") };
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel),
            kv_in_ram: false,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let one = plan.estimate.place(&Spread::Single, &part).unwrap();
        let on = |room: u64| [DeviceFacts { room, ..device(None) }];
        let room =
            |options: &LoadOptions, devices: &[DeviceFacts], placement: &Placement, pages| {
                plan.wide_steps(options, devices, placement, (pages, None), true)
                    .filter(|wide| wide.fits)
            };
        let pages = plan::pool_pages(1024, asked.parallel);
        let big = on(64 << 30);
        let narrow = plan.footprint_of(&one, &big)[0];
        let wide = room(&options, &big, &one, pages).expect("room on 64 GiB");
        let (taken, more) = (plan.vram_of(&wide.footprint[0], pages, None), wide.more[0].0);
        assert_eq!(taken, plan.vram_of(&narrow, pages, None) + more);
        assert!(more > 0);

        // Exactly the room, and a byte less.
        assert!(room(&options, &on(taken + VRAM_HEADROOM), &one, pages).is_some());
        assert!(room(&options, &on(taken + VRAM_HEADROOM - 1), &one, pages).is_none());
        // All the pages that fit with steps of 512 rows: nobody named them and they stay.
        let full = on(taken + VRAM_HEADROOM + 40 * narrow.per_page);
        let fit = plan.pages_that_fit(&full, &plan.footprint_of(&one, &full));
        assert!(fit > pages);
        assert!(room(&options, &full, &one, fit).is_none());
        // The context the log names leaves the room.
        let wide = plan.wide_steps(&options, &full, &one, (fit, None), true).unwrap();
        let less = plan.context_beside(&full, &wide).expect("a context of 1024 tokens or more");
        let less = plan::pool_pages(less, asked.parallel);
        assert!(less < fit && room(&options, &full, &one, less).is_some());

        for named in [
            LoadOptions { ubatch: Some(512), ..options.clone() },
            LoadOptions { batch: Some(256), ..options.clone() },
        ] {
            assert!(room(&named, &big, &one, pages).is_none());
        }

        let spread = Spread::Layer(vec![0.5, 0.5]);
        let split = plan.estimate.place(&spread, &part).unwrap();
        let two = [big[0].clone(), DeviceFacts { ordinal: 1, ..big[0].clone() }];
        assert_eq!(room(&options, &two, &split, pages).unwrap().more.len(), 2);
        assert!(plan.wide_steps(&options, &two, &split, (pages, None), false).is_none());
        let tight = [big[0].clone(), DeviceFacts { ordinal: 1, ..on(VRAM_HEADROOM)[0].clone() }];
        assert!(room(&options, &tight, &split, pages).is_none(), "every device needs the room");
    }

    /// Steps of 1024 rows never make a load fail for RAM that steps of 512 have the RAM for: the
    /// checkpoints of a model with sliding windows hold its rings, which grow with the step, and
    /// so do the staged rows. A limit between the two keeps the narrow steps; so it is with
    /// checkpoints on their way to a drive, and with an image tower in RAM.
    #[test]
    fn wide_steps_take_no_ram_the_engine_needs_to_run() {
        use ares_model::muse_glimmer::synthetic::Shape as Made;
        let path =
            std::env::temp_dir().join(format!("ares-server-wide-ram-{}.gguf", std::process::id()));
        let made = Made { n_ctx: 1 << 16, ..Made::small(&[true, false], 64) };
        std::fs::write(&path, made.bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let tower = 5 << 20;
        let mut plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: asked.parallel,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel),
            kv_in_ram: false,
            tower_ram: tower,
            tower: None,
            heap: None,
        };
        let one = plan.estimate.place(&Spread::Single, &part).unwrap();
        let device = [DeviceFacts { room: 64 << 30, ..device(None) }];
        let wide = Options { max_rows: WIDE_ROWS, ..part.clone() };
        let checkpoint = |part: &Options| checkpoint_bytes(&config, &one, 0, part);
        assert!(checkpoint(&wide) > checkpoint(&part), "the rings grow");
        let page = plan.footprint_of(&one, &device)[0].per_page;

        for cache in [None, Some(std::path::PathBuf::from("/cache"))] {
            // Without a drive a checkpoint for each sequence and two; with one three, and three
            // in transit with 16 pages.
            let (places, pages) = match cache {
                None => (u64::from(asked.parallel) + 2, 0),
                Some(_) => (6, 16),
            };
            let needs = |part: &Options| {
                plan.estimate.pinned_table(&one, part)
                    + tower
                    + places * checkpoint(part)
                    + pages * page
                    + plan::RUN_RAM
            };
            let wide_on = |ram: u64| {
                let options =
                    LoadOptions { ram: Some(ram), cache: cache.clone(), ..options.clone() };
                plan.wide_steps(&options, &device, &one, (8, None), true).unwrap()
            };
            assert!(needs(&wide) > needs(&part));
            assert_eq!(wide_on(needs(&wide)).short_of_ram, None);
            let short = wide_on(needs(&wide) - 1);
            assert!(short.fits, "the devices have the room");
            let ram = short.short_of_ram.expect("a byte too little RAM");
            assert_eq!(ram.needs.0, needs(&wide));
            assert_eq!(ram.more.0, needs(&wide) - needs(&part));
            assert!(wide_on(needs(&part)).short_of_ram.is_some(), "what narrow steps need");
        }

        // On Vulkan the cap of the host heap holds for what is page-locked: the three
        // checkpoints in transit to the drive are ordinary memory and come on top of it.
        let locked = plan.estimate.pinned_table(&one, &wide)
            + tower
            + 3 * checkpoint(&wide)
            + 16 * page
            + plan::RUN_RAM;
        let transit = 3 * checkpoint(&wide);
        let mut wide_under = |cap: u64, ram: u64| {
            let heap = ares_vulkan::HeapState {
                index: 0,
                size: 0,
                budget: None,
                usage: None,
                device_local: false,
            };
            plan.heap = Some(HeapCap { cap, ..HeapCap::of((0, 3), heap, 0) });
            let cache = Some(std::path::PathBuf::from("/cache"));
            let options = LoadOptions { ram: Some(ram), cache, ..options.clone() };
            plan.wide_steps(&options, &device, &one, (8, None), true).unwrap().short_of_ram
        };
        assert_eq!(wide_under(locked, 1 << 40), None, "what is locked fits the heap");
        let short = wide_under(locked - 1, 1 << 40).expect("a byte too little of the heap");
        assert_eq!((short.needs.0, short.limit.0), (locked + transit, locked - 1 + transit));
        // `--ram` holds for both.
        assert_eq!(wide_under(1 << 40, locked + transit), None);
        assert!(wide_under(1 << 40, locked + transit - 1).is_some(), "a byte too little RAM");
        // On a pool the plan leaves it what the pool's bytes do less the wide footprint; the
        // cap from the file alone is ample.
        let wide_footprint =
            plan.estimate.footprint(&one, &wide, plan.parallel, &[device[0].multiprocessors]);
        let takes = plan.vram_of(&wide_footprint[0], 8, None);
        let mut wide_pool = |pool_bytes: u64| {
            let pool = crate::load::pool::Pool { bytes: pool_bytes, host: 0 };
            let heap = ares_vulkan::HeapState {
                index: 0,
                size: pool.bytes,
                budget: None,
                usage: None,
                device_local: true,
            };
            plan.heap = Some(HeapCap {
                ordinal: 0,
                heap,
                others: 0,
                kept: 0,
                // A cap from the file, ample beside the wide footprint.
                cap: locked + (1 << 20),
                pool: Some((0, pool)),
                beside: u64::MAX,
            });
            let cache = Some(std::path::PathBuf::from("/cache"));
            let options =
                LoadOptions { ram: Some(1 << 40), cache, ..LoadOptions::new("dense.gguf") };
            plan.wide_steps(&options, &device, &one, (8, None), true).unwrap().short_of_ram
        };
        let needed = locked + transit;
        assert!(wide_pool(takes + needed - 1).is_some(), "a byte too little of the pool");
        assert_eq!(wide_pool(takes + needed), None, "the wide footprint and the lockable RAM fit");
        std::fs::remove_file(&path).unwrap();
    }

    /// The budget takes the cap the plan leaves of a shared pool, not what the driver counts
    /// before the model is on the device.
    #[test]
    fn the_budget_of_a_shared_pool_is_what_the_plan_leaves() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let made = Synthetic { shape: Made::small_dense_kernels(), ..Synthetic::small(5) };
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-pool-budget-{}.gguf", std::process::id()));
        std::fs::write(&path, made.bytes_merged(None, true)).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = Options { mtp: false, ..asked.part_options(&options).unwrap() };
        let estimate = Estimate::for_options(&gguf, &part).unwrap();
        let placement = estimate.place(&Spread::Single, &part).unwrap();
        let on = |room: u64| DeviceFacts { room, ..device(None) };
        let pool = crate::load::pool::Pool { bytes: 8 << 30, host: 2 << 30 };
        let heap = ares_vulkan::HeapState {
            index: 0,
            size: pool.bytes,
            budget: None,
            usage: None,
            device_local: true,
        };
        let plan = Planning {
            tensor_split: true,
            estimate,
            part: &part,
            parallel: 1,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, None),
            kv_in_ram: false,
            tower_ram: 0,
            tower: None,
            // What the driver counts at the budget, before anything is on the device.
            heap: Some(HeapCap {
                ordinal: 0,
                heap,
                others: 0,
                kept: 0,
                cap: pool.left(0),
                pool: Some((0, pool)),
                beside: u64::MAX,
            }),
        };
        let d = on(pool.device());
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&d));
        let pages = plan::pool_pages(config.n_ctx as u32, 1);
        let takes = plan.pool_takes(std::slice::from_ref(&d), &footprint, pages, None);
        assert!(takes > 0, "the model takes bytes of the pool");
        let planned = plan.final_heap(std::slice::from_ref(&d), &footprint, pages, None).unwrap();
        assert!(planned.cap < pool.bytes, "{} of {}", Bytes(planned.cap), Bytes(pool.bytes));
        assert!(
            planned.cap + takes <= pool.bytes,
            "{} + {} > {}",
            Bytes(planned.cap),
            Bytes(takes),
            Bytes(pool.bytes)
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// The pool's cap counts the device whose pool it is, not the plain heap's ordinal when a
    /// card beside it has the smaller cap.
    #[test]
    fn a_pool_cap_counts_the_device_whose_pool_it_is() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let made = Synthetic { shape: Made::small_dense_kernels(), ..Synthetic::small(5) };
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-pool-device-{}.gguf", std::process::id()));
        std::fs::write(&path, made.bytes_merged(None, true)).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = Options { mtp: false, ..asked.part_options(&options).unwrap() };
        let estimate = Estimate::for_options(&gguf, &part).unwrap();
        let placement = estimate.place(&Spread::Single, &part).unwrap();
        let f = estimate.footprint(&placement, &part, 1, &[device(None).multiprocessors])[0];
        let pool = crate::load::pool::Pool { bytes: 52 << 30, host: 13 << 30 };
        let plain = 23 << 30;
        let heap = HeapCap {
            ordinal: 1,
            heap: ares_vulkan::HeapState {
                index: 0,
                size: (31.35 * (1u64 << 30) as f64) as u64,
                budget: None,
                usage: None,
                device_local: false,
            },
            others: 0,
            kept: 0,
            cap: plain,
            beside: plain,
            pool: Some((0, pool)),
        };
        let plan = Planning {
            tensor_split: true,
            estimate,
            part: &part,
            parallel: 1,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, None),
            kv_in_ram: true,
            tower_ram: 0,
            tower: None,
            heap: Some(heap),
        };
        let devices = [
            DeviceFacts { ordinal: 0, room: pool.device(), ..device(None) },
            DeviceFacts { ordinal: 1, room: 0, ..device(None) },
        ];
        let footprint = [f, f];
        let (pages, near) = (8, Some(2));
        let expected = plan.vram_of(&f, pages, near);
        assert_eq!(plan.pool_takes(&devices, &footprint, pages, near), expected);
        std::fs::remove_file(&path).unwrap();
    }

    /// A dense model on an integrated GPU's pool: the near pages, the indexer's keys and the far
    /// pages in RAM come out of one pool, so the plan cannot spend what the file's size alone
    /// left for K and V in RAM.
    #[test]
    fn a_shared_pool_holds_the_near_and_the_far_pages_of_a_dense_model_together() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let shape = Made { n_ctx: 131_072, ..Made::small_dense_kernels() };
        let made = Synthetic { shape, ..Synthetic::small(5) };
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-pool-{}.gguf", std::process::id()));
        std::fs::write(&path, made.bytes_merged(None, true)).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let options = LoadOptions { ram: Some(8 << 30), ..LoadOptions::new("dense.gguf") };
        let asked = Asked::read(&gguf, &config, &options, false);
        let part = Options { mtp: false, ..asked.unwrap().part_options(&options).unwrap() };
        let estimate = Estimate::for_options(&gguf, &part).unwrap();
        let placement = estimate.place(&Spread::Single, &part).unwrap();
        let on = |room: u64| DeviceFacts { room, ..device(None) };
        let f = estimate.footprint(&placement, &part, 1, &[on(64 << 30).multiprocessors])[0];
        let keys_page = f.per_page - f.per_page_kv;
        let model_context = config.n_ctx as u32;
        let all = plan::pool_pages(model_context, 1);
        // A pool whose device part holds the model and the keys of the whole context, and whose
        // host share, with the machine's headroom, leaves less RAM than all the far pages need.
        let bytes = VRAM_HEADROOM + f.fixed(1) + f.per_page_kv + keys_page * u64::from(all);
        let pool = crate::load::pool::Pool { bytes, host: 0 };
        let heap = ares_vulkan::HeapState {
            index: 0,
            size: pool.bytes,
            budget: None,
            usage: None,
            device_local: true,
        };
        let plan = Planning {
            tensor_split: true,
            estimate,
            part: &part,
            parallel: 1,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, None),
            kv_in_ram: true,
            tower_ram: 0,
            tower: None,
            heap: Some(HeapCap {
                ordinal: 0,
                heap,
                others: 0,
                kept: 0,
                // What `of_held` reckoned before the plan: the file's size alone.
                cap: pool.left(gguf.file_size().min(pool.device())),
                pool: Some((0, pool)),
                beside: u64::MAX,
            }),
        };
        let d = on(pool.device());
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&d));
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let found = plan
            .context_in_ram(
                &options,
                &config,
                &site,
                std::slice::from_ref(&d),
                &footprint,
                &placement,
            )
            .unwrap();
        assert!(found.context < model_context, "{} of {}", found.context, model_context);
        let pages = plan::pool_pages(found.context, 1);
        let near = found.near.pages.unwrap_or(pages);
        let far = pages - near;
        let total = f.fixed(1)
            + keys_page * u64::from(all)
            + f.per_page_kv * u64::from(near)
            + f.per_page_kv * u64::from(far)
            + plan::RUN_RAM;
        assert!(total <= pool.bytes, "{} > {}", Bytes(total), Bytes(pool.bytes));

        // An image tower with its weights in VRAM is held back from the device's room; the plan
        // counts it in what the device takes of the pool too.
        let tower = 1u64 << 30;
        let pool = crate::load::pool::Pool { bytes: pool.bytes + tower, host: 0 };
        let heap = ares_vulkan::HeapState {
            index: 0,
            size: pool.bytes,
            budget: None,
            usage: None,
            device_local: true,
        };
        let plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: 1,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, None),
            kv_in_ram: true,
            tower_ram: 0,
            tower: None,
            heap: Some(HeapCap {
                ordinal: 0,
                heap,
                others: 0,
                kept: 0,
                cap: pool.left(gguf.file_size().min(pool.device())),
                pool: Some((0, pool)),
                beside: u64::MAX,
            }),
        };
        let d = on(pool.device() - tower);
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&d));
        let found = plan
            .context_in_ram(
                &options,
                &config,
                &site,
                std::slice::from_ref(&d),
                &footprint,
                &placement,
            )
            .unwrap();
        assert!(found.context < model_context, "{} of {}", found.context, model_context);
        let pages = plan::pool_pages(found.context, 1);
        let near = found.near.pages.unwrap_or(pages);
        let far = pages - near;
        let total = f.fixed(1)
            + keys_page * u64::from(all)
            + f.per_page_kv * u64::from(near)
            + f.per_page_kv * u64::from(far)
            + tower
            + plan::RUN_RAM;
        assert!(total <= pool.bytes, "{} > {}", Bytes(total), Bytes(pool.bytes));
        std::fs::remove_file(&path).unwrap();
    }

    /// Q9: a dense Qwen4 (an attention with an indexer) keeps the K and V of all pages but the
    /// near ones in page-locked RAM. With VRAM for all of it every page stays near (no far
    /// pool); with VRAM for the weights, the step, the indexer's keys of the whole context and
    /// the K and V of three pages, three pages are near (`worth::near_pages`: nothing of a dense
    /// model bids for that VRAM) and the model's own context is all there; with a RAM limit that
    /// holds the K and V of fewer pages the model's own context is what the RAM holds, and a
    /// named context the RAM cannot hold is refused. Where K and V lie in RAM a device that holds
    /// the keys and page 0 beside the weights holds the model alone.
    #[test]
    fn a_dense_qwen4s_context_takes_its_k_and_v_from_ram_and_its_near_pages_from_vram() {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let made = Synthetic { shape: Made::small_dense_kernels(), ..Synthetic::small(5) };
        let path = std::env::temp_dir()
            .join(format!("ares-server-dense-qwen4-ram-{}.gguf", std::process::id()));
        std::fs::write(&path, made.bytes_merged(None, true)).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        assert!(plan::AttentionKind::of(&gguf).kv_in_ram());
        let config = planned(&gguf).unwrap();
        let options = LoadOptions::new("dense.gguf");
        // Nothing of it is read while it runs: copies on other drives would do nothing.
        let copies = vec![std::env::temp_dir()];
        let mirrored = LoadOptions { model_copies: copies, ..options.clone() };
        let refused = Asked::read(&gguf, &config, &mirrored, false).err().unwrap().to_string();
        assert!(refused.contains("--model-copy does nothing"), "{refused}");
        let asked = Asked::read(&gguf, &config, &options, false);
        // Without the MTP block's drafts, whose head keeps every row of this small vocabulary on
        // the device, the host stages the table's rows: the table lies in page-locked RAM.
        let part = Options { mtp: false, ..asked.unwrap().part_options(&options).unwrap() };
        let plan = Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: 1,
            smallest: 1024,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, None),
            kv_in_ram: true,
            tower_ram: 0,
            tower: None,
            heap: None,
        };
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let placement = plan.estimate.place(&Spread::Single, &part).unwrap();
        let on = |room: u64| DeviceFacts { room, ..device(None) };
        let model_context = config.n_ctx as u32;
        let all = plan::pool_pages(model_context, 1);
        let gib = 1u64 << 30;
        let ram = |bytes: u64| LoadOptions { ram: Some(bytes), ..options.clone() };
        let found = |options: &LoadOptions, d: &DeviceFacts| {
            let footprint = plan.footprint_of(&placement, std::slice::from_ref(d));
            plan.context_in_ram(
                options,
                &config,
                &site,
                std::slice::from_ref(d),
                &footprint,
                &placement,
            )
        };

        let big = on(64 * gib);
        let whole = found(&ram(8 * gib), &big).unwrap();
        assert_eq!((whole.context, whole.near.pages), (model_context, None));
        assert!(whole.why.contains("all of it in VRAM"), "{}", whole.why);

        let f = plan.footprint_of(&placement, std::slice::from_ref(&big))[0];
        assert!(f.per_page_kv > 0 && f.per_page > f.per_page_kv, "{f:?}");
        let keys = (f.per_page - f.per_page_kv) * u64::from(all);
        let tight = on(VRAM_HEADROOM + f.fixed(1) + keys + 3 * f.per_page_kv);
        let three = found(&ram(8 * gib), &tight).unwrap();
        assert_eq!((three.context, three.near.pages), (model_context, Some(3)), "{}", three.why);
        assert_eq!(plan.vram_of(&f, all, Some(3)), tight.room - VRAM_HEADROOM);
        // The device holds the model alone: the keys of the least context beside page 0.
        assert!(plan.holds(std::slice::from_ref(&tight), &Spread::Single).unwrap());

        // A RAM limit that holds the K and V of ten pages beyond the near ones, beside what the
        // engine needs to run and the token embedding table the host stages rows of (review 1:
        // the runtime gives K and V what the limit leaves beside it): 12 pages of a sequence
        // (one may be partly used), 1536 tokens, fewer than the least a model is served with
        // (its whole context of 4096) unless named.
        let checkpoint = checkpoint_bytes(&config, &placement, 0, &part);
        let table = plan.estimate.pinned_table(&placement, &part);
        assert!(table > f.per_page_kv, "the table lies in page-locked RAM: {table}");
        let run =
            plan::RUN_RAM + checkpoint * u64::from(ares_runtime::floor_places(1, false)) + table;
        let little = ram(run + 10 * f.per_page_kv);
        let held = plan::pool_tokens(13, 1);
        let refused = found(&little, &tight).err().expect("too short a context of its own");
        let said = format!("the RAM holds the K and V of {held} tokens");
        assert!(refused.to_string().contains(&said), "{refused}");
        let named = LoadOptions { context: Some(held), ..little.clone() };
        let short = found(&named, &tight).unwrap();
        // The keys of 13 pages leave the near pages the keys' room of the other 20 too.
        let keys_page = f.per_page - f.per_page_kv;
        let near = 3 + u32::try_from(20 * keys_page / f.per_page_kv).unwrap();
        assert_eq!(short.context, held, "{}", short.why);
        assert_eq!(short.near.pages, (near < 13).then_some(near), "{}", short.why);
        let named = LoadOptions { context: Some(model_context), ..little };
        let refused = found(&named, &tight).err().expect("no RAM for the context named");
        assert!(refused.to_string().contains("--ram"), "{refused}");

        // Review 2: a named context whose keys pass a device's largest buffer is refused by that
        // buffer next to other models too, not as no room that unloads one for nothing (#257).
        let bound = DeviceFacts { largest_buffer: keys / 2, ..big };
        let beside =
            Site { beside: true, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let named = LoadOptions { context: Some(model_context), ..ram(8 * gib) };
        let footprint = plan.footprint_of(&placement, std::slice::from_ref(&bound));
        let refused = plan
            .context_in_ram(
                &named,
                &config,
                &beside,
                std::slice::from_ref(&bound),
                &footprint,
                &placement,
            )
            .err()
            .expect("the keys of the context pass the largest buffer");
        assert!(!matches!(refused, LoadError::NoRoom(_)), "{refused}");
        assert!(refused.to_string().contains("makes no buffer over"), "{refused}");
    }

    /// A window longer than the formats of K and V let a step verify is refused at the load, and
    /// not at the first step that drafts so many rows.
    #[test]
    fn a_window_past_the_exact_cells_is_refused_at_the_load() {
        let named = ares_hub::table::named("muse-glimmer").unwrap();
        let (header, bytes) = named.header(named.quant("UD-IQ2_XXS").unwrap(), false);
        let gguf = Gguf::hollow(&header, bytes).unwrap();
        let config = planned(&gguf).unwrap();
        let read = |kv: CacheFormat, window: u32| {
            let (kv, window) = (Some((kv, kv)), Some(window));
            let options = LoadOptions { kv, window, ..LoadOptions::new("m.gguf") };
            // A drafter is promised: it is fetched later.
            Asked::read(&gguf, &config, &options, true).map(drop)
        };
        assert!(read(CacheFormat::Q7, 32).is_ok() && read(CacheFormat::Q8, 200).is_ok());
        assert!(read(CacheFormat::Q4, 128).is_ok());
        let refused = read(CacheFormat::Q7, 33).unwrap_err().to_string();
        assert!(refused.contains("--window 33") && refused.contains("at most 32"), "{refused}");
    }

    /// #481: a device holds a model alone only with the image tower beside it where the tower's
    /// weights lie in VRAM (`--mmproj-weights vram`). Two devices that each hold Muse Glimmer
    /// alone and not beside a tower of a tenth of it split it; one with room for both takes both;
    /// without a tower in VRAM the first device that holds the model takes it, as ever.
    #[test]
    fn a_model_no_device_holds_beside_its_image_tower_is_split() {
        let named = ares_hub::table::named("muse-glimmer").unwrap();
        let (header, bytes) = named.header(named.quant("UD-IQ2_XXS").unwrap(), false);
        let gguf = Gguf::hollow(&header, bytes).unwrap();
        let config = planned(&gguf).unwrap();
        let options =
            LoadOptions { context: Some(8192), parallel: Some(1), ..LoadOptions::new("m.gguf") };
        let asked = Asked::read(&gguf, &config, &options, false);
        let part = asked.unwrap().part_options(&options).unwrap();
        let planning = |tower| Planning {
            tensor_split: true,
            estimate: Estimate::for_options(&gguf, &part).unwrap(),
            part: &part,
            parallel: 1,
            smallest: 8192,
            wish: plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel),
            kv_in_ram: false,
            tower_ram: 0,
            tower,
            heap: None,
        };
        let plain = planning(None);
        let one = device(None);
        let placement = plain.estimate.place(&Spread::Single, &part).unwrap();
        let f = plain.footprint_of(&placement, std::slice::from_ref(&one))[0];
        let model = VRAM_HEADROOM + f.total(1, plan::pool_pages(8192, 1));
        let tower = f.weights / 10;
        // Devices of these rooms, with the tower held back on the first as the load does.
        let on = |rooms: [u64; 2], held_back: u64| {
            [
                DeviceFacts { room: rooms[0] - held_back, ..device(None) },
                DeviceFacts { ordinal: 1, room: rooms[1], ..device(None) },
            ]
        };
        let split = |plan: &Planning<'_>, devices: &[DeviceFacts]| {
            plan.split(&options, devices, 2).unwrap().0
        };
        let just = model + tower / 2;
        let with_tower = planning(Some((0, tower)));

        // Neither holds both: split, and the split has room for the context asked for.
        let devices = on([just, just], tower);
        assert_eq!(split(&with_tower, &devices), SplitKind::Tensor);
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let (spread, _) = with_tower.spread(&options, &site, &devices, SplitKind::Tensor).unwrap();
        assert!(with_tower.holds(&devices, &spread).unwrap());

        // The other device holds both, or the tower's own does.
        let devices = on([just, model + tower], tower);
        assert_eq!(split(&with_tower, &devices), SplitKind::Single);
        assert_eq!(with_tower.single_device(&devices).unwrap(), 1);
        let devices = on([model + tower, just], tower);
        assert_eq!(split(&with_tower, &devices), SplitKind::Single);
        assert_eq!(with_tower.single_device(&devices).unwrap(), 0);

        // `--split single` where no device holds both: the one that holds the model, which has
        // room for a shorter context beside the tower, not the first, which holds nothing.
        let nearly = model + tower - 1;
        let devices = on([model / 2, nearly], tower);
        assert_eq!(with_tower.alone(&devices).unwrap(), None);
        assert_eq!(with_tower.single_device(&devices).unwrap(), 1);
        let beside = DeviceFacts { room: nearly - tower, ..devices[1].clone() };
        assert!(with_tower.pages_that_fit(&[beside], &[f]) > 0);
        // No device holds even the model: the first.
        assert_eq!(with_tower.single_device(&on([model / 2, model / 2], tower)).unwrap(), 0);

        // No projector: the first that holds the model. A tower in the RAM home holds back its
        // slots and scratch on its device, and the plan is told of no tower in VRAM.
        assert_eq!(split(&plain, &on([just, just], 0)), SplitKind::Single);
        assert_eq!(plain.single_device(&on([just, just], 0)).unwrap(), 0);
        assert_eq!(split(&plain, &on([just, just], tower)), SplitKind::Single);
        assert_eq!(plain.single_device(&on([just, just], tower)).unwrap(), 1);
    }

    /// Review 1 of #257: a named context whose pages pass a device's largest buffer is refused
    /// by that buffer, not as no room (which would make another model unload for nothing).
    #[test]
    fn a_context_past_a_devices_largest_buffer_names_it() {
        let gib = 1u64 << 30;
        let igpu = DeviceFacts { ordinal: 1, largest_buffer: 4 * gib, ..device(None) };
        let footprint = Footprint {
            weights: 0,
            step: 0,
            per_sequence: 0,
            per_page: 30 << 20,
            per_page_kv: 30 << 20,
            exact: 0,
        };
        let pages = (4 * gib / (30 << 20)) as u32;
        assert_eq!(buffer_bound(&[device(None), igpu.clone()], &[footprint; 2], pages), "");
        assert_eq!(
            buffer_bound(&[device(None), igpu], &[footprint; 2], pages + 1),
            "device 1 makes no buffer over 4.00 GiB"
        );
    }

    /// #133: a refusal for room says what other programs and this process held of the device
    /// once either comes to a GiB, and nothing below that or where the driver does not say.
    #[test]
    fn a_refusal_for_room_names_what_is_held_elsewhere_from_a_gib() {
        const MIB: u64 = 1 << 20;
        let held = |others, process| device(Some(Elsewhere { others, process }));
        assert_eq!(
            others_note(&held(2 << 30, 300 * MIB)),
            " (held elsewhere: 2.00 GiB of device 0, by this process already: 300.0 MiB)"
        );
        assert_eq!(
            others_note(&held(300 * MIB, 6 << 30)),
            " (held elsewhere: 300.0 MiB of device 0, by this process already: 6.00 GiB)"
        );
        assert!(others_note(&held(1 << 30, 0)).contains("held elsewhere"));
        assert_eq!(others_note(&held((1 << 30) - 1, (1 << 30) - 1)), "");
        assert_eq!(others_note(&device(None)), "");
    }

    fn site() -> Site {
        Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    }

    fn dense_planning<'a>(
        gguf: &'a Gguf,
        part: &'a Options,
        options: &LoadOptions,
    ) -> Planning<'a> {
        let config = planned(gguf).unwrap();
        let parallel = options.parallel.unwrap_or(plan::DEFAULT_PARALLEL);
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        Planning {
            tensor_split: true,
            estimate: Estimate::for_options(gguf, part).unwrap(),
            part,
            parallel,
            smallest: plan::smallest_context(options, wish),
            wish,
            kv_in_ram: plan::AttentionKind::of(gguf).kv_in_ram(),
            tower_ram: 0,
            tower: None,
            heap: None,
        }
    }

    fn kept_case(
        tag: &str,
    ) -> (
        ares_testing::temp::TempDir,
        PathBuf,
        Gguf,
        LoadOptions,
        Options,
        SplitKey,
        Vec<DeviceFacts>,
    ) {
        kept_case_asking(tag, Some(1024))
    }

    /// [`kept_case`] with `context` as the `--context` of the load.
    fn kept_case_asking(
        tag: &str,
        context: Option<u32>,
    ) -> (
        ares_testing::temp::TempDir,
        PathBuf,
        Gguf,
        LoadOptions,
        Options,
        SplitKey,
        Vec<DeviceFacts>,
    ) {
        use ares_model::qwen35::synthetic::{Shape as Made, Synthetic};
        let dir = ares_testing::temp::TempDir::new(tag);
        let model = dir.file("model.gguf", &Synthetic::new(Made::served()).bytes());
        let gguf = Gguf::open(&model).unwrap();
        let options = LoadOptions {
            context,
            parallel: Some(2),
            cache: Some(dir.path().to_path_buf()),
            ..LoadOptions::new(&model)
        };
        let config = planned(&gguf).unwrap();
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        let part = asked.part_options(&options).unwrap();
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        let key = SplitKey::of(
            &gguf,
            vec!["card A 00112233".to_owned(), "card B 44556677".to_owned()],
            "CUDA",
            &options,
            wish,
            &part,
            SplitKind::Tensor,
        );
        let wide = vec![
            DeviceFacts {
                ordinal: 0,
                bandwidth: 4.0,
                rate_measured: true,
                room: 64 << 30,
                ..device(None)
            },
            DeviceFacts {
                ordinal: 1,
                bandwidth: 1.0,
                rate_measured: true,
                room: 64 << 30,
                ..device(None)
            },
        ];
        (dir, model, gguf, options, part, key, wide)
    }

    /// #626: the shares kept from an earlier load are taken again although the copy rate
    /// measured at this load differs; the plan's line says they are kept, not measured.
    #[test]
    fn a_kept_split_is_taken_although_the_measured_rate_differs() {
        let (_dir, _model, gguf, options, part, key, wide) = kept_case("dense-kept-rate");
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let (first, why, pending) =
            plan.spread_of(&options, &site, &wide, SplitKind::Tensor, &key).unwrap();
        assert_eq!(why, "by the copy rate measured at load");
        let (file, text) = pending.expect("the split is kept");
        split::write(&file, &text);
        let equal = vec![
            DeviceFacts { ordinal: 0, bandwidth: 1.0, ..wide[0].clone() },
            DeviceFacts { ordinal: 1, bandwidth: 1.0, ..wide[1].clone() },
        ];
        let measured = plan.spread(&options, &site, &equal, SplitKind::Tensor).unwrap().0;
        assert_ne!(first, measured, "the measured rate would choose other shares");
        let (again, why, pending) =
            plan.spread_of(&options, &site, &equal, SplitKind::Tensor, &key).unwrap();
        assert_eq!(again, first);
        assert_eq!(why, "kept from an earlier load");
        assert!(pending.is_none(), "the kept split is not written again");
    }

    /// #626: each part of the key changed measures the shares anew and writes them.
    #[test]
    fn a_changed_key_measures_the_shares_anew() {
        let (dir, model, gguf, options, part, key, wide) = kept_case("dense-kept-key");
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let saved = Spread::Tensor(vec![0.8, 0.2]);
        let saved_file = split::keyed_file(dir.path(), &model, &key.text());
        split::write(&saved_file, &KeptSplit::text(&key, &saved).unwrap());
        let equal = vec![
            DeviceFacts { ordinal: 0, bandwidth: 1.0, ..wide[0].clone() },
            DeviceFacts { ordinal: 1, bandwidth: 1.0, ..wide[1].clone() },
        ];
        let same = SplitKey::of(
            &gguf,
            key.devices.clone(),
            "CUDA",
            &options,
            plan.wish,
            &part,
            SplitKind::Tensor,
        );
        assert_eq!(same, key);
        let other_context = LoadOptions { context: Some(2048), ..options.clone() };
        assert_ne!(
            SplitKey::of(
                &gguf,
                key.devices.clone(),
                "CUDA",
                &other_context,
                plan.wish,
                &part,
                SplitKind::Tensor,
            ),
            key
        );
        let other_kv = Options { kv: (CacheFormat::F16, CacheFormat::F16), ..part.clone() };
        assert_ne!(
            SplitKey::of(
                &gguf,
                key.devices.clone(),
                "CUDA",
                &options,
                plan.wish,
                &other_kv,
                SplitKind::Tensor,
            ),
            key
        );
        let other_drafters = Options { mtp: !part.mtp, window_rows: 4, ..part.clone() };
        assert_ne!(
            SplitKey::of(
                &gguf,
                key.devices.clone(),
                "CUDA",
                &options,
                plan.wish,
                &other_drafters,
                SplitKind::Tensor,
            ),
            key
        );
        let changed = |f: fn(&mut SplitKey)| -> SplitKey {
            let mut changed = key.clone();
            f(&mut changed);
            changed
        };
        let variants = [
            ("model", changed(|k| k.model = "another model".into())),
            ("devices", changed(|k| k.devices[0] = "card C 88990011".into())),
            ("backend", changed(|k| k.backend = "Vulkan".into())),
            ("context", changed(|k| k.context += 1)),
            ("parallel", changed(|k| k.parallel += 1)),
            ("kv", changed(|k| k.kv = (CacheFormat::F16, CacheFormat::F16))),
            ("drafters", changed(|k| k.drafters = "mtp".into())),
            ("split", changed(|k| k.split = SplitKind::Layer)),
        ];
        for (what, variant) in variants {
            let (spread, why, pending) =
                plan.spread_of(&options, &site, &equal, variant.split, &variant).unwrap();
            assert_ne!(why, "kept from an earlier load", "{what}: {why}");
            assert_ne!(spread, saved, "{what}: the shares were measured anew");
            let (file, text) = pending.unwrap_or_else(|| panic!("{what}: the new shares are kept"));
            assert_eq!(file, split::keyed_file(dir.path(), &model, &variant.text()), "{what}");
            assert!(text.starts_with(&variant.text()), "{what}: {text}");
        }
        assert!(saved_file.exists());
    }

    /// #626 round 2: two set-ups of one model file in one cache folder keep their shares in
    /// files of their own and each load takes its own, in turn.
    #[test]
    fn two_keys_in_one_folder_each_take_their_own() {
        let (dir, model, gguf, options, part, key_a, wide) = kept_case("dense-kept-two-keys");
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let key_b = SplitKey { context: key_a.context + 4096, ..key_a.clone() };
        let file_a = split::keyed_file(dir.path(), &model, &key_a.text());
        let file_b = split::keyed_file(dir.path(), &model, &key_b.text());
        assert_ne!(file_a, file_b);
        let name = file_a.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("model-") && name.ends_with(".split"), "{name}");
        assert_eq!(name.len(), "model-".len() + 12 + ".split".len(), "{name}");
        let rate_a = vec![
            DeviceFacts { ordinal: 0, bandwidth: 4.0, ..wide[0].clone() },
            DeviceFacts { ordinal: 1, bandwidth: 1.0, ..wide[1].clone() },
        ];
        let rate_b = vec![
            DeviceFacts { ordinal: 0, bandwidth: 1.0, ..wide[0].clone() },
            DeviceFacts { ordinal: 1, bandwidth: 4.0, ..wide[1].clone() },
        ];
        let (spread_a, why_a, pending_a) =
            plan.spread_of(&options, &site, &rate_a, SplitKind::Tensor, &key_a).unwrap();
        assert_eq!(why_a, "by the copy rate measured at load");
        let (kept_a, text_a) = pending_a.expect("key A keeps its shares");
        assert_eq!(kept_a, file_a);
        split::write(&kept_a, &text_a);
        let (spread_b, _, pending_b) =
            plan.spread_of(&options, &site, &rate_b, SplitKind::Tensor, &key_b).unwrap();
        let (kept_b, text_b) = pending_b.expect("key B keeps its shares");
        assert_eq!(kept_b, file_b);
        split::write(&kept_b, &text_b);
        assert_ne!(spread_a, spread_b);
        let equal = vec![
            DeviceFacts { ordinal: 0, bandwidth: 1.0, ..wide[0].clone() },
            DeviceFacts { ordinal: 1, bandwidth: 1.0, ..wide[1].clone() },
        ];
        for _ in 0..2 {
            let (got_a, why_a, pending_a) =
                plan.spread_of(&options, &site, &equal, SplitKind::Tensor, &key_a).unwrap();
            assert_eq!(got_a, spread_a);
            assert_eq!(why_a, "kept from an earlier load");
            assert!(pending_a.is_none());
            let (got_b, why_b, pending_b) =
                plan.spread_of(&options, &site, &equal, SplitKind::Tensor, &key_b).unwrap();
            assert_eq!(got_b, spread_b);
            assert_eq!(why_b, "kept from an earlier load");
            assert!(pending_b.is_none());
        }
        assert!(file_a.exists() && file_b.exists());
    }

    /// #626: kept shares that no longer fit the devices' memory as it is are not taken; the
    /// load chooses shares as it does without a kept split, and keeps them for the next load.
    #[test]
    fn kept_shares_that_no_longer_fit_are_measured_anew() {
        let (dir, model, gguf, options, part, key, wide) = kept_case("dense-kept-fit");
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let saved = Spread::Tensor(vec![0.5, 0.5]);
        let placement = plan.estimate.place(&saved, &part).unwrap();
        let footprint = plan.footprint_of(&placement, &wide);
        let need = plan::pool_pages(plan.smallest, plan.parallel);
        assert!(need > 1);
        let tight = vec![
            wide[0].clone(),
            DeviceFacts {
                ordinal: 1,
                room: VRAM_HEADROOM
                    + footprint[1].fixed(plan.parallel)
                    + footprint[1].per_page * u64::from(need - 1),
                ..wide[1].clone()
            },
        ];
        let file = split::keyed_file(dir.path(), &model, &key.text());
        split::write(&file, &KeptSplit::text(&key, &saved).unwrap());
        let (spread, why, pending) =
            plan.spread_of(&options, &site, &tight, SplitKind::Tensor, &key).unwrap();
        assert_ne!(why, "kept from an earlier load");
        assert_ne!(spread, saved);
        let (kept_file, text) = pending.expect("the new shares are kept");
        split::write(&kept_file, &text);
        let (again, why, pending) =
            plan.spread_of(&options, &site, &tight, SplitKind::Tensor, &key).unwrap();
        assert_eq!(again, spread);
        assert_eq!(why, "kept from an earlier load");
        assert!(pending.is_none());
    }

    /// #626: a damaged kept split is ignored and the shares are measured anew, never an error.
    #[test]
    fn a_damaged_kept_split_is_ignored() {
        let (dir, model, gguf, options, part, key, wide) = kept_case("dense-kept-damaged");
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let file = split::keyed_file(dir.path(), &model, &key.text());
        let (expected, why) = plan.spread(&options, &site, &wide, SplitKind::Tensor).unwrap();
        for text in [
            "not a line of pairs\n".to_owned(),
            format!("{}shares nope\n", key.text()),
            format!("{}shares 0.5\n", key.text()),
            format!("{}shares 0.5,0.5\nattention nope\n", key.text()),
        ] {
            std::fs::write(&file, text).unwrap();
            let (spread, measured, pending) =
                plan.spread_of(&options, &site, &wide, SplitKind::Tensor, &key).unwrap();
            assert_eq!(measured, why, "the shares are measured anew");
            assert_eq!(spread, expected);
            assert!(pending.is_some(), "the new shares are kept over the damaged file");
        }
    }

    /// #626: with no `--context`, kept shares that fit the least context but hold clearly less
    /// of the context wanted than shares chosen now are not taken (they were chosen while
    /// another program held memory, or beside another model); kept shares that hold the context
    /// wanted, or about as much as shares chosen now (those chosen before), are.
    #[test]
    fn kept_shares_that_hold_clearly_less_context_are_measured_anew() {
        let (dir, model, gguf, options, part, key, wide) =
            kept_case_asking("dense-kept-less", None);
        let plan = dense_planning(&gguf, &part, &options);
        let site = site();
        let wished = plan::pool_pages(plan.wish.tokens, plan.parallel);
        let need = plan::pool_pages(plan.smallest, plan.parallel);
        // Shares kept where the second device had little room: most of the attention heads
        // (and so of K and V) on the first.
        let saved = Spread::TensorWithAttention(vec![0.5, 0.5], vec![0.9, 0.1]);
        let placement = plan.estimate.place(&saved, &part).unwrap();
        let footprint = plan.footprint_of(&placement, &wide);
        let rooms = |pages: u32| {
            let room = |i: usize| {
                VRAM_HEADROOM
                    + footprint[i].fixed(plan.parallel)
                    + footprint[i].per_page * u64::from(pages)
            };
            vec![
                DeviceFacts { room: room(0), ..wide[0].clone() },
                DeviceFacts { room: 64 << 30, ..wide[1].clone() },
            ]
        };
        let file = split::keyed_file(dir.path(), &model, &key.text());
        let tight = rooms(wished / 2);
        let held = |devices: &[DeviceFacts], spread: &Spread| {
            let placement = plan.estimate.place(spread, &part).unwrap();
            plan.pages_that_fit(devices, &plan.footprint_of(&placement, devices))
        };
        let kept_fit = held(&tight, &saved);
        let (fresh, _) = plan.spread(&options, &site, &tight, SplitKind::Tensor).unwrap();
        let fresh_fit = held(&tight, &fresh);
        assert!(need < kept_fit && kept_fit < wished, "{need} {kept_fit} {wished}");
        assert!(
            kept_fit * 16 < fresh_fit * 15,
            "kept {kept_fit}, fresh {fresh_fit}, wished {wished}"
        );
        split::write(&file, &KeptSplit::text(&key, &saved).unwrap());
        let (spread, why, pending) =
            plan.spread_of(&options, &site, &tight, SplitKind::Tensor, &key).unwrap();
        assert_ne!(why, "kept from an earlier load", "{spread:?}");
        assert_eq!(spread, fresh);
        let (kept_file, text) = pending.expect("the new shares are kept over the old");
        assert_eq!(kept_file, file);
        split::write(&kept_file, &text);
        // The new shares are taken the next time.
        let (again, why, pending) =
            plan.spread_of(&options, &site, &tight, SplitKind::Tensor, &key).unwrap();
        assert_eq!((again, why), (fresh, "kept from an earlier load"));
        assert!(pending.is_none());
        // Kept shares are taken where they hold the context wanted.
        split::write(&file, &KeptSplit::text(&key, &saved).unwrap());
        let roomy = rooms(wished * 2);
        let (spread, why, pending) =
            plan.spread_of(&options, &site, &roomy, SplitKind::Tensor, &key).unwrap();
        assert_eq!((spread, why), (saved.clone(), "kept from an earlier load"));
        assert!(pending.is_none());
    }
}
