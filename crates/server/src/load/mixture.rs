//! Loading a mixture of experts (Qwen3.8-Flash-Next, Qwen4-35B-A3B), of which
//! only the dense parts fit in VRAM.
//!
//! The phases are the skeleton's ([`super::phases`]), as for a dense model:
//! the plan, what can be refused before a device is touched ([`Asked`]); the
//! devices and the split, then on them the context, the rows of a step, the
//! plan in the log and the model built ([`MixtureLoad`]); the budget, the
//! start ([`super::start`]), the warm-up (the tiers filled, `tiers.rs`), the
//! price of a step measured on the filled tiers, and what each device took
//! ([`MixturePlaced`]). What differs is what there is to decide: the dense parts
//! are small and sit on the devices; the rest of the VRAM holds slots for
//! experts, which follow the router, with the RAM the engine may use as a
//! tier in front of the file and the CPU computing what no tier brings in
//! time. So the plan is where the layers go (a range per device, or both
//! devices on every layer), how much context costs slots, and how much of the
//! RAM limit the tier takes. The model places itself on the devices and
//! measures what it must (`ares_model::mixture::place`).

mod tiers;
mod value;
mod watch;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ares_core::units::Bytes;
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_gpu::GpuDevice;
use ares_model::architectures::{self, Architecture};
use ares_model::dflash::LayoutLoad;
use ares_model::mixture::placement::{DevicePlan, READ_ROUNDS, layer_bounds};
use ares_model::mixture::{AwayReport, PartReport};
use ares_model::mixture::{
    BlockPlan, Copier, CopierConfig, CopyNews, DRAFTER_MARGIN, DeviceMemory, Mixture, MixtureGpu,
    ModelCopies, ModelOptions, NoOwnCopy, OpenError, Options, Placement, PruneSetup, RoleMemory,
    Spread, TensorChoice, away_bytes, away_bytes_of, batch_rows, drafter_bytes, indexer_of,
    memory_of, near_price, page_parts, page_parts_for, place, place_for, profile_key,
    reads_layer_by_layer, slot_floors, step_growth, step_rows, step_rows_for, tier_want,
};
use ares_model::pipeline::Shape;
use ares_model::vision::Projector;
use ares_runtime::expert_store::{ExpertNeighbours, ExpertProfile};
use ares_runtime::worth::{self, ExpertPrices};
use ares_runtime::{FarPrice, Model, Runtime};
use ares_tokenizer::Tokenizer;

use super::devices::{
    DeviceFacts, Held, backend, backend_of, describe_links, hold_devices_on, ordinals, tower_of,
};
use super::files::{chat_options, drafter_files, lora_set, open_projector, read_vocabulary};
use super::host_heap::{Booking, HeapCap};
use super::phases::{self, Built, Pipeline, Placed};
use super::products::{
    dflash_layouts_line, expert_rows_line, experts_line, mixer_reads_line, products_line,
};
use super::ram::{Budget, Rest};
use super::split;
use super::start::Engine;
use super::{
    LoadError, Loaded, VRAM_HEADROOM, join, log_all_in_vram, log_context, model_error, refuse,
    short,
};
use crate::models::Site;
use crate::plan::{
    self, Backend, CELLS_PER_PAGE, DEFAULT_PARALLEL, DraftDevice, Drafter, LoadOptions, SplitKind,
};
pub(in crate::load) use tiers::profile_dir;
use tiers::{fill_tiers, log_expert_costs};
use watch::{watch_drafts, watch_reads};

/// The most rows of a step that generates (the newest token of every sequence and the drafts
/// they verify): what the decode kernels of the experts take. Only the slices of a prompt are
/// wider.
const MAX_ROWS: u32 = ares_cuda::MAX_BATCH;

/// The rows of the step a prompt read alone takes unless `--batch-size` says
/// otherwise, as far as the expert slots can lend its scratch: every expert a
/// prompt picks is read once a step, so a long prompt reads the experts of
/// the file once per this many rows (chosen by measurement, see "Large prompt
/// steps on lent VRAM" in `docs/dev/architecture/flash-next-prompts.md`).
const DEFAULT_BATCH: u32 = 8192;

/// The same for a prompt read layer by layer, which keeps about 56 KiB of a row (Flash-Next)
/// where a step keeps 0.5 to 0.7 MiB: a long prompt reads each expert once per this many
/// rows (Strata's chunks of prompt reach the same).
const DEFAULT_PASS: u32 = 32768;

/// The rows of a sequence's window unless `--window` says otherwise: the
/// newest token and three drafts. A row of this model routes to experts of
/// its own, so a draft that is rejected has cost what a token costs; on
/// German and English prose and code the block's fourth link was accepted 7
/// times of 18 where the first three were accepted two times of three
/// (2026-11-15, both cards on every layer).
const DRAFT_WINDOW: u32 = 4;

/// The tokens of K/V a first plan counts with to learn what a page costs on
/// each device, before the context is decided.
const TRIAL_CONTEXT: u32 = 8192;

/// The bytes a load reads of the model's file at random places in a round, where the tier of
/// experts cannot hold what it wants, to price an expert read from the drive for the near pages
/// of K and V (`ares_runtime::worth::ExpertPrices::drive`): 32 reads of 1 MiB from four
/// threads, some tens of milliseconds on an NVMe drive and 0.2 s on a slow one. The fastest of
/// [`NEAR_DRIVE_ROUNDS`] rounds counts (`selfcheck::drive::random_rate`).
const NEAR_DRIVE_READ: u64 = 32 << 20;
const NEAR_DRIVE_ROUNDS: u32 = 3;

/// The rows of the micro-batches a prompt read alone runs in (#409): `asked` (the own rows, or
/// what `--ubatch-size` asks above them), never more than `--batch-size` `batch` where it is
/// given, and never fewer than the `own` rows.
fn micro_rows(asked: u32, own: u32, batch: Option<u32>) -> u32 {
    batch.map_or(asked, |batch| asked.min(batch.max(own)))
}

/// The shape of the mixture in `gguf`, which this load runs. A dense model is the dense
/// pipeline's, which the dispatch sends there ([`super::pipeline_of`]).
fn planned(gguf: &Gguf) -> Result<Shape, LoadError> {
    Ok(ares_model::mixture::describe(gguf).map_err(model_error)?.1)
}

/// Loads the model of `options`, whose file `gguf` is open, at `site`, and
/// starts the runtime over it; `begun` is when the load began. Once `stop` is
/// set (the server stops) the tiers of experts are filled no further. The phases are the
/// skeleton's ([`phases::run`]).
pub(super) fn load(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    stop: &Arc<AtomicBool>,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    let load = MixtureLoad { gguf, options, site, stop, spread: None, draft: false };
    phases::run(load, options, site, begun)
}

/// The load of a mixture, as the skeleton's phases ([`Pipeline`]).
struct MixtureLoad<'a> {
    gguf: Gguf,
    options: &'a LoadOptions,
    site: &'a Site,
    stop: &'a Arc<AtomicBool>,
    /// How the model is spread over the devices held, why, and the device the image tower
    /// runs on: decided as they were held ([`hold_and_spread`]).
    spread: Option<(Spread, &'static str, Option<usize>)>,
    /// Whether the last of the devices held is the drafter's own (`--draft-device`), which the
    /// model does not use ([`Pipeline::hold_devices`]).
    draft: bool,
}

/// What the plan of a mixture's load read.
struct MixturePlan {
    config: Shape,
    asked: Asked,
    /// The LoRA adapters loaded with the model.
    lora: Option<Arc<ares_model::lora::LoraSet>>,
}

impl Pipeline for MixtureLoad<'_> {
    type Plan = MixturePlan;

    fn plan(&mut self) -> Result<MixturePlan, LoadError> {
        let config = planned(&self.gguf)?;
        tracing::info!(
            "model: {} layers of width {} in {} streams, {} experts per layer of which {} are \
             used, {} tokens, trained for a context of {}",
            config.n_layer(),
            config.n_embd,
            config.n_stream,
            config.experts().count,
            config.experts().used,
            config.n_vocab,
            config.n_ctx,
        );
        let mut asked = Asked::read(&self.gguf, &config, self.options, false)?;
        use_copies(&self.gguf, &config, &mut asked.copies)?;
        // The tiers of experts of every mixture the server loads are one pool: the log says who
        // holds what of it.
        ares_runtime::expert_store::ExpertPool::system()
            .on_log(Arc::new(|line| tracing::info!("{line}")));
        let lora = lora_set(&self.gguf, self.options)?;
        Ok(MixturePlan { config, asked, lora })
    }

    fn hold_devices(&mut self, plan: &MixturePlan) -> Result<Vec<Held>, LoadError> {
        let OnDevices { mut held, spread, why_split, tower_at, draft } =
            hold_and_spread(self.options, &plan.asked)?;
        self.spread = Some((spread, why_split, tower_at));
        // The drafter's own device goes last, so that the skeleton opens it with the model's,
        // of the same backend (`hold_draft_device`); `place` takes it back off.
        self.draft = draft.is_some();
        held.extend(draft);
        Ok(held)
    }

    fn place<D: GpuDevice>(
        self,
        plan: MixturePlan,
        mut held: Vec<Held>,
        mut devices: Vec<D>,
    ) -> Result<Built<impl Placed, D>, LoadError>
    where
        D::Gpu: MixtureGpu + ares_runtime::Backend,
    {
        let MixtureLoad { gguf, options, site, stop, spread, draft } = self;
        let MixturePlan { config, asked, lora } = plan;
        let (spread, why_split, tower_at) =
            spread.expect("the devices are held before they are placed on");
        // The drafter on a device of its own (`--draft-device`), the last of those held: the
        // model's are the others.
        debug_assert_eq!(held.len(), devices.len());
        let (draft, draft_held) = if draft { (devices.pop(), held.pop()) } else { (None, None) };
        let parallel = asked.parallel;
        // How the devices share every layer is measured at load, and the state of
        // a sequence is laid out by it: the prompt cache on SSD keeps state that
        // another load reads only with the same split. With `--cache` the split
        // measured once for this model on these devices is kept next to the
        // stores and taken again; every placement of one load takes one split.
        let saved = options.cache.as_ref().and_then(|dir| {
            let saved = SavedSpread::read::<D::Gpu>(dir, &options.model, &devices)?;
            tracing::info!(
                "plan: the split of the devices is the one measured before for the prompt \
                 cache's state on SSD ({})",
                saved.file.display()
            );
            Some(saved)
        });
        let spread = match (spread, &saved) {
            (Spread::Auto, Some(saved)) => saved.spread(),
            (Spread::Tensor { .. }, Some(saved)) if saved.choice.is_some() => saved.spread(),
            (spread, _) => spread,
        };
        // The rows of a step in the memory the parts keep: the devices decide, by
        // the memory a step's scratch may take, unless --ubatch-size says. Above what
        // the devices would give a mixture of experts, --ubatch-size asks for the
        // width of the micro-batches a prompt read layer by layer runs in: their
        // scratch is VRAM the expert slots lend for the pass and give back after it,
        // where a scratch kept for good takes slots from every step that decodes
        // (#409).
        let no_wide = <D::Gpu as MixtureGpu>::no_expert_rows(&devices);
        if let Some(why) = &no_wide {
            for (rows, option) in
                [(options.ubatch, "--ubatch-size"), (options.batch, "--batch-size")]
            {
                if let Some(rows) = rows.filter(|rows| *rows > MAX_ROWS) {
                    return Err(refuse(format!(
                        "{option} {rows}: a mixture's steps take {MAX_ROWS} rows at most here: a \
                         device cannot run the many-row expert kernels: {why}"
                    )));
                }
            }
        }
        let wide = no_wide.is_none();
        let default_rows = match wide {
            false => MAX_ROWS,
            true => step_rows::<D::Gpu>(
                &options.open_model()?,
                &devices,
                &Options {
                    kv: asked.kv,
                    keys: plan::SERVED_KEYS,
                    logit_rows: asked.logit_rows(),
                    window_rows: asked.window_rows(),
                    max_slots: parallel,
                    trees: plan::SERVED_TREES,
                    ..Options::default()
                },
            )
            .map_err(model_error)?,
        };
        let (own_rows, prompt_rows) = match options.ubatch {
            Some(rows) if wide && rows > default_rows => (default_rows, rows),
            Some(rows) => (rows, rows),
            None => (default_rows, default_rows),
        };
        let asked_rows = prompt_rows;
        let prompt_rows = micro_rows(prompt_rows, own_rows, options.batch);
        if prompt_rows < asked_rows {
            tracing::info!(
                "--ubatch-size {asked_rows}: micro-batches are no wider than --batch-size {}: \
                 they take {prompt_rows} rows",
                options.batch.unwrap_or(0)
            );
        }
        let bounds = shares_bounds(options, config.n_layer(), devices.len())?;
        // On Vulkan the page-locked memory stays under the devices' host heap (#346).
        let heap = HeapCap::of_held(&held, gguf.file_size());
        // The longest sequence, as the load serves it (YaRN past the trained context, #344);
        // the default context stays the file's own, as in the dense pipeline.
        let (trained, file) = (config.n_ctx as u32, config.attention.rope.yarn);
        let scalable = config.rotates_whole_context();
        let longest_request = super::served_context(options, trained, file, scalable);
        super::log_rope(options, trained, file, scalable, longest_request);
        let block = match &asked.mtp {
            Some((_, file)) => {
                Some(Arc::new(BlockPlan::of::<D::Gpu>(&gguf, file).map_err(model_error)?))
            }
            None => None,
        };
        let mut planning = Planning::<D::Gpu> {
            options,
            block,
            site,
            asked: &asked,
            held: &held,
            devices: &devices,
            bounds,
            own_rows,
            prompt_rows,
            model_context: config.n_ctx as u32,
            longest_request,
            heap,
            lora: lora.clone(),
        };

        // Context: tokens of state for all sequences together, then the rows of
        // the steps, then the placement for both.
        let context = planning.context(&config, spread)?;
        // The bounds of a split by layers the first placement measured hold for the rest of
        // the load, as its split does: every later placement and the model take them.
        if let Some(bounds) = context.bounds.clone() {
            planning.bounds = Some(bounds);
        }
        let (pages, near) = (context.pages, context.in_vram());
        let longest = context.tokens.min(planning.longest_request);
        let (spread, max_rows, pass_rows) =
            planning.steps(longest, pages, near, context.spread.clone())?;
        let opts = planning.session(longest, pages, near, spread, max_rows, pass_rows);
        let (placement, page_bytes) = planning.place(&opts)?;
        let tower = asked.projector.as_ref().map_or(0, Projector::vram_bytes);
        let heap = final_heap(heap, &placement, tower);
        // What a load measured: every device on every layer, or by layers where a trial chose it.
        let measured = match &placement.tensor {
            Some(tensor) => Some(Some(&tensor.choice)),
            None => placement.trial.as_ref().map(|_| None),
        };
        if let (Some(dir), None, Some(choice)) = (&options.cache, &saved, measured) {
            SavedSpread::write::<D::Gpu>(dir, &options.model, &devices, choice);
        }
        log_split(&held, &placement, why_split);
        log_context(
            options,
            context.tokens,
            &context.why,
            pages,
            longest,
            parallel,
            context.default_line.as_deref(),
        );
        log_drafting(&asked, architectures::of(&gguf), draft_held.as_ref());
        for ((plan, h), per_page) in placement.devices.iter().zip(&held).zip(&page_bytes) {
            let kv_per_1000 = per_page * 1000 / u64::from(CELLS_PER_PAGE);
            log_estimate(h.device.ordinal(), plan, kv_per_1000, h.room);
        }

        // The model, built for the plan.
        let name =
            options.name.clone().unwrap_or_else(|| crate::preset::id_of_file(&options.model));
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(model_error)?;
        let (chat, template) = chat_options(options, &tokenizer)?;
        let model = Mixture::new(gguf, tokenizer, name.clone(), &devices, opts, longest)
            .map_err(model_error)?
            .with_chat_options(chat)
            .with_stop(stop.clone());
        let (window, drafts) = (asked.window, asked.drafts());
        let model = Arc::new(asked.attach(model, options, &held, tower_at, draft.as_ref())?);

        Ok(Built {
            load: MixturePlaced {
                options,
                site,
                stop,
                config,
                held,
                draft: draft_held,
                heap,
                name,
                parallel,
                context,
                longest,
                window,
                drafts,
                rows: (own_rows, max_rows, pass_rows),
                every_layer: placement.tensor.is_some(),
                _backend: PhantomData,
            },
            model,
            template,
            devices,
        })
    }
}

/// A mixture's load once its model is built: what the phases from the budget on need of the
/// plan.
struct MixturePlaced<'a, B> {
    options: &'a LoadOptions,
    site: &'a Site,
    stop: &'a Arc<AtomicBool>,
    config: Shape,
    held: Vec<Held>,
    /// The device the drafter runs on, which the model does not use (`--draft-device`).
    draft: Option<Held>,
    /// The cap of the devices' host heap on page-locked memory (Vulkan; `None` on CUDA).
    heap: Option<HeapCap>,
    name: String,
    parallel: u32,
    context: Context,
    /// The most tokens a request holds.
    longest: u32,
    /// The rows of a sequence's window, and whether the model drafts.
    window: u32,
    drafts: bool,
    /// The rows of a step in the memory the parts keep, the most rows of a step, and the rows
    /// of a pass ([`log_steps_taken`]).
    rows: (u32, u32, u32),
    /// Whether every device holds a part of every layer, as the placement says.
    every_layer: bool,
    _backend: PhantomData<B>,
}

impl<B: MixtureGpu> Placed for MixturePlaced<'_, B> {
    type Model = Mixture<B>;

    const WARMS_UP: bool = true;

    fn budget(&mut self, model: &Arc<Mixture<B>>) -> Result<(Budget, Engine), LoadError> {
        // Host RAM: the step buffers of the devices and the parts' first; the tier of experts
        // takes the rest, as far as the experts that VRAM has no slot for can use it, and the
        // prompt cache in RAM what the tier leaves, and the room of the conversations that spare
        // more than the experts they displace. A few checkpoint places the prompt cache keeps
        // whatever the tier holds, booked before the tier: without a checkpoint a hit replays
        // every row it found.
        let (options, parallel, context) = (self.options, self.parallel, &self.context);
        let tower_ram = model.projector().map_or(0, |p| p.pinned_bytes());
        let rest = Rest::Experts;
        let heap = self.heap.as_ref();
        let budget =
            Budget::of(&**model, options, self.site, parallel, (0, tower_ram), rest, heap)?;
        let beside = budget.required + budget.floor;
        if context.near.is_some() && beside + context.far_most > budget.page_locked() {
            tracing::warn!(
                "--ram {}: the K and V of the whole context beyond VRAM take up to {}, more than \
                 the limit leaves beside what the engine needs to run; a sequence that grows \
                 into the rest fails its step",
                Bytes(budget.ram),
                Bytes(context.far_most)
            );
        }
        let engine = Engine {
            pages: context.pages,
            parallel,
            window: if self.drafts { self.window } else { 1 },
            max_rows: 0,
            lone_rows: 0,
            context: context.tokens,
            prices_later: true,
        };
        Ok((budget, engine))
    }

    fn started(&mut self, model: &Arc<Mixture<B>>) {
        super::devices::log_pipelines(&self.held);
        let (own_rows, max_rows, pass_rows) = self.rows;
        log_steps_taken(model, own_rows, max_rows, pass_rows);
        if let (Some(report), Some(h)) = (model.away_report(), &self.draft) {
            tracing::info!(
                "drafter: device {} holds the DFlash drafter, {} of the {} it had room for (its \
                 weights, keys and values, buffers and a copy of the draft head)",
                h.name(),
                Bytes(report.taken),
                Bytes(report.room)
            );
        }
    }

    fn warm_up(&mut self, runtime: &Runtime, model: &Arc<Mixture<B>>) -> Result<(), LoadError> {
        fill_tiers(runtime, model, &self.name, self.stop)
    }

    fn stopped(&self) -> bool {
        self.stop.load(std::sync::atomic::Ordering::Acquire)
    }

    fn prices(&mut self, runtime: &Runtime, model: &Arc<Mixture<B>>) -> Result<(), LoadError> {
        tiers::measure_prices(runtime, model)
    }

    fn log(
        self,
        runtime: Runtime,
        model: &Arc<Mixture<B>>,
        budget: &Budget,
    ) -> Result<Loaded, LoadError> {
        let (context, longest) = (&self.context, self.longest);
        log_expert_costs(model);
        log_taken(model, &self.config, &self.held, self.parallel, self.options.ram)?;
        match context.near {
            Some(near) => tracing::info!(
                "context: {} tokens of sequence state; K and V in page-locked RAM as the \
                 sequences grow into it (booked in --ram above the tier of experts, which gives \
                 the memory up; in VRAM the first {near} {}, as many as the measurement at load \
                 says pay{}), the indexer's keys all in VRAM; the K and V in RAM that only the \
                 prompt cache holds rank below the tier of experts and give it their memory when \
                 it wants more ({} for a request of {longest} tokens): a conversation's next \
                 turn then reads its history again{}",
                context.tokens,
                if near == 1 { "page" } else { "pages" },
                if context.far_copies > 0 {
                    format!(
                        ", and copies of {} blocks a layer that the steps read of the rest",
                        context.far_copies
                    )
                } else {
                    String::new()
                },
                Bytes(
                    u64::from(longest.div_ceil(plan::CELLS_PER_PAGE).saturating_sub(near))
                        * context.far_page
                ),
                if self.options.cache.is_some() {
                    ", or brings it back from the drive"
                } else {
                    ""
                },
            ),
            None => log_all_in_vram(context.tokens),
        }
        let gone = model.gone();
        let booking = Booking::of(&self.held, budget.page_locked());
        let loaded = Loaded::new(runtime, self.name, self.held, budget.takes(self.site));
        let copied = Arc::downgrade(model);
        Ok(loaded
            .waiting_for(gone)
            .copying_with(Box::new(move || make_copies(&copied.upgrade()?)))
            .booking(booking)
            .on_every_layer(self.every_layer)
            .reading_the_drive(model.passes_read_the_drive()))
    }
}

/// What the operator asked for, read and checked before a device is touched.
struct Asked {
    kv: (CacheFormat, CacheFormat),
    parallel: u32,
    /// The most rows of a sequence's window.
    window: u32,
    /// The MTP block and the file it is read from: the model file
    /// (`--drafters mtp`) or a file of its own.
    mtp: Option<(PathBuf, Gguf)>,
    dflash: Option<Arc<ares_model::dflash::File>>,
    /// The tap the DFlash drafter reads, and what chose it.
    dflash_tap: Option<ares_model::dflash::TapChoice>,
    /// What the DFlash drafter takes on the device with the head ([`drafter_bytes`]).
    dflash_bytes: u64,
    vocabulary: Option<Arc<[u32]>>,
    prune: Option<PruneSetup>,
    projector: Option<Projector>,
    /// The copies of the model's files on other drives (`--model-copy`).
    copies: ModelCopies,
    /// The model's file with the most bytes of experts, and which of its parts that is: what a
    /// miss is read from.
    experts_file: (PathBuf, usize),
}

/// The file of `gguf` with the most bytes of experts, and which part it is.
fn experts_file(gguf: &Gguf) -> (PathBuf, usize) {
    let mut bytes = vec![0u64; gguf.n_parts()];
    for tensor in gguf.tensors().iter().filter(|tensor| tensor.name.contains("_exps.")) {
        bytes[usize::from(tensor.part)] += tensor.size;
    }
    // Of equals the first, as in a file whose experts have other names.
    let part = (0..bytes.len()).rev().max_by_key(|part| bytes[*part]).unwrap_or(0);
    (gguf.path(part as u16).to_owned(), part)
}

/// Takes the copies of the model's files that lie on drives of their own, and says in the log
/// what is read from where: a copy on a drive that is read already is left out. In the directories
/// without a copy Ares's own are opened, which are made once the model serves ([`make_copies`]).
fn use_copies(gguf: &Gguf, config: &Shape, copies: &mut ModelCopies) -> Result<(), LoadError> {
    let name = |part: usize| {
        let name = gguf.path(part as u16).file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    };
    let left_out = copies.on_other_drives(gguf).map_err(model_error)?;
    for copy in &left_out {
        tracing::warn!(
            "--model-copy: {} is left out: it is on the same drive ({}) as {}, and two files on \
             one drive are no faster than one",
            copy.path.display(),
            copy.drive,
            copy.beside.display()
        );
    }
    let wanted = read_while_it_runs(gguf, config);
    // One line for a directory, however many parts the model has.
    let mut said = Vec::new();
    for left_out in copies.make_own(gguf, &wanted).map_err(model_error)? {
        match left_out {
            NoOwnCopy::SameDrive(dir) if said.contains(&dir.path) => {}
            NoOwnCopy::SameDrive(dir) => {
                tracing::warn!(
                    "--model-copy: no copy is made in {}: it is on the same drive ({}) as {}, and \
                     two files on one drive are no faster than one",
                    dir.path.display(),
                    dir.drive,
                    dir.beside.display()
                );
                said.push(dir.path);
            }
            NoOwnCopy::Refused { dir, why } => {
                tracing::warn!("--model-copy: no copy is made in {}: {why}", dir.display());
            }
        }
    }
    for (part, own) in copies.own() {
        tracing::info!(
            "{} is read from drive {} too where Ares has copied it: {} of {} are ready at {}",
            name(part),
            own.drive().name,
            Bytes(own.ready()),
            Bytes(own.wanted()),
            own.path().display()
        );
        if let Some((bytes, why)) = own.take_voided() {
            tracing::warn!(
                "{}: the {} copied there before are thrown away and copied anew: {why}",
                own.path().display(),
                Bytes(bytes)
            );
        }
    }
    for part in (0..gguf.n_parts()).filter(|part| !copies.of_part(*part).is_empty()) {
        tracing::info!(
            "{} is read from {} drives: it has a copy at {}",
            name(part),
            1 + copies.of_part(part).len(),
            join(copies.of_part(part).iter().map(|copy| copy.display().to_string()), ", ")
        );
    }
    let mut missing = copies.missing();
    missing.retain(|part| wanted.iter().any(|(of, _)| of == part));
    if !missing.is_empty() {
        tracing::warn!(
            "--model-copy: no copy on another drive of {}: read where the model is",
            join(missing.into_iter().map(name), ", ")
        );
    }
    Ok(())
}

/// What a mixture reads of its files while it runs, as byte ranges of its parts: its experts and the
/// table of its n-gram lookup.
fn read_while_it_runs(gguf: &Gguf, config: &Shape) -> Vec<(usize, std::ops::Range<u64>)> {
    let table = |name: &str| config.lookup.is_some() && name == ares_model::pipeline::Lookup::TABLE;
    let tensors = gguf.tensors().iter().filter(|t| t.name.contains("_exps.") || table(&t.name));
    tensors.map(|t| (usize::from(t.part), t.offset..t.offset + t.size)).collect()
}

/// Starts to make Ares's own copies of the model in the background, and says in the log how far
/// they are ([`Loaded::copying_with`]).
fn make_copies<B: MixtureGpu>(model: &Arc<Mixture<B>>) -> Option<Copier> {
    let share = CopierConfig::default().share;
    let news = move |news| match news {
        CopyNews::Begun { path, drive, wanted, ready, recorded, free, margin } => tracing::info!(
            "copying what the model reads while it runs to {} on drive {drive}, in the background \
             (at most {:.0} % of the time of the model's drive while the model works): {} in all, {} are ready{}; the \
             drive has {} free, of which {} stay free",
            path.display(),
            share * 100.0,
            Bytes(wanted),
            Bytes(ready),
            match recorded {
                0 => String::new(),
                // The times of the copy are not those of its record.
                bytes => format!(
                    ", {} were copied before and are compared first (the copy was not left in \
                     order)",
                    Bytes(bytes)
                ),
            },
            Bytes(free),
            Bytes(margin)
        ),
        CopyNews::Compared { path, right, wrong: 0 } => tracing::info!(
            "{}: {} copied before are right and are read from there",
            path.display(),
            Bytes(right)
        ),
        CopyNews::Compared { path, right, wrong } => tracing::warn!(
            "{}: {} copied before are not what was written and are copied again; {} are right",
            path.display(),
            Bytes(wrong),
            Bytes(right)
        ),
        CopyNews::Progress { path, wanted, ready } => tracing::info!(
            "{}: {} of {} are there and read from there",
            path.display(),
            Bytes(ready),
            Bytes(wanted)
        ),
        CopyNews::Done { path, wanted, took } => tracing::info!(
            "{} is done: {} ({:.0} s in this load); the next load finds it",
            path.display(),
            Bytes(wanted),
            took.as_secs_f64()
        ),
        CopyNews::Stopped { path, wanted, ready, why } => tracing::warn!(
            "{}: nothing more is copied there: {why}. The model goes on with {} of {} there",
            path.display(),
            Bytes(ready),
            Bytes(wanted)
        ),
    };
    model.start_copies(Box::new(news)).unwrap_or_else(|e| {
        tracing::warn!("--model-copy: no copy is made: {e}");
        None
    })
}

/// Why `--draft-device <DEVICE>` is refused for the MTP block.
pub(super) const MTP_AWAY: &str = "--draft-device: the MTP block on a device of its own is not \
                                   built yet; the DFlash drafter goes there (--drafters dflash)";

/// Why `--draft-device` is refused for a mixture split by layers.
pub(super) const LAYER_SPLIT_AWAY: &str = "--draft-device: a mixture split by layers keeps its \
                                           DFlash drafter on the device with the output head, not \
                                           on a card of its own";

/// Whether `options` alone say that a mixture is split by layers: `--split layer`, or devices
/// named without a split that share no layer ([`hold_and_spread`]): several on Vulkan or HIP, more
/// than two on CUDA. Two CUDA devices that cannot write each other's memory are split by layers too,
/// which only the open devices say.
pub(super) fn split_by_layers(options: &LoadOptions) -> bool {
    match (options.split, options.devices.as_ref().map_or(0, Vec::len)) {
        (Some(split), _) => split == SplitKind::Layer,
        (None, 0 | 1) => false,
        (None, 2) => backend_of(options).is_ok_and(|(backend, _)| backend != Backend::Cuda),
        (None, _) => true,
    }
}

/// What the DFlash drafter of `file_bytes` that reads `layers` takes of the head's device, for an
/// outlook of the model of `gguf` with `options`: what a load counts there.
pub(super) fn dflash_bytes(
    gguf: &Gguf,
    options: &LoadOptions,
    file_bytes: u64,
    layers: &[u32],
) -> Result<u64, LoadError> {
    Ok(match options.draft_device {
        Some(DraftDevice::Own(..)) => away_bytes_of(layers.len(), planned(gguf)?.n_embd),
        _ => file_bytes + DRAFTER_MARGIN,
    })
}

/// Why `--draft-device` is refused for a load that drafts with no DFlash drafter.
pub(super) const NO_DFLASH: &str = "--draft-device without a DFlash drafter does nothing";

impl Asked {
    /// Reads and checks what `options` ask of the model of `gguf`, where a
    /// drafter takes part that is not there yet (`promised`) with that one.
    fn read(
        gguf: &Gguf,
        config: &Shape,
        options: &LoadOptions,
        promised: bool,
    ) -> Result<Self, LoadError> {
        let kv = options.kv.unwrap_or((CacheFormat::Q8, CacheFormat::Q8));
        if options.shares.is_some() && options.split != Some(SplitKind::Layer) {
            return Err(refuse(
                "--shares does nothing for this model unless --split layer: two devices that \
                 share every layer split its recurrent heads by what each computes faster, \
                 measured at load; with --split layer --shares names each device's share of \
                 the layers",
            ));
        }
        if options.attention != plan::AttentionShares::ByContext {
            return Err(refuse(
                "shares of the attention heads do nothing for this model: its attention layers, \
                 their keys and values are on the device that mixes the streams",
            ));
        }
        if options.split == Some(SplitKind::Tensor) {
            ares_model::mixture::refuse_unshared(config)
                .map_err(|error| refuse(error.to_string()))?;
        }
        // The model's MTP block: in the model file (`--drafters mtp`, a file
        // that carries the `mtp.*` tensors) or a file of its own, which
        // --drafters names by its path or `super::drafters` found. A DFlash
        // drafter (a file of architecture `dflash`) may come with it. Without a
        // model drafter nothing speculates (the n-gram drafter takes part only
        // next to one), no window is reserved, and the options of drafting mean
        // nothing.
        let architecture = architectures::of(gguf).ok_or(LoadError::NoArchitecture)?;
        let files = drafter_files(options, architecture)?;
        let dflash = files.dflash;
        let dflash_tap = dflash
            .as_ref()
            .map(|file| file.config.tap_for(config))
            .transpose()
            .map_err(|e| refuse(format!("--drafters: {e}")))?;
        let in_model = options.drafters.iter().flatten().any(|d| *d == Drafter::Mtp);
        let mtp = match files.mtp {
            Some(found) => Some(found),
            None if in_model => {
                let path = gguf.path(0).to_owned();
                if !architectures::carries_block(gguf) {
                    return Err(refuse(
                        "--drafters mtp: this model file carries no MTP block; the server \
                         fetches the official one, and a file of one is named by its path",
                    ));
                }
                // A header alone (a load by name checked before its file is there): the block
                // in it is read at the load.
                if gguf.is_hollow() {
                    None
                } else {
                    let file = gguf.reopen().map_err(|e| refuse(format!("--drafters mtp: {e}")))?;
                    Some((path, file))
                }
            }
            None => None,
        };
        // The block is read before a device is touched: one that is no MTP
        // block of this model is refused by name.
        if let Some((path, file)) = &mtp {
            architecture
                .block_of(file, gguf)
                .map_err(|e| refuse(format!("--drafters {}: {e}", path.display())))?;
        }
        let window = options.window.unwrap_or(DRAFT_WINDOW);
        let drafts =
            mtp.is_some() || dflash.is_some() || promised || (in_model && gguf.is_hollow());
        if options.window.is_some() && !drafts {
            return Err(refuse("--window without a model drafter does nothing"));
        }
        if drafts && !(2..=MAX_ROWS).contains(&window) {
            return Err(refuse(format!(
                "--window {window}: a window is the newest token and its drafts, 2 to {MAX_ROWS} \
                 rows (a step that verifies drafts has {MAX_ROWS} rows for all sequences together)"
            )));
        }
        // A draft vocabulary is the head view of every drafter of the model.
        let vocabulary = match &options.draft_vocabulary {
            Some(_) if !drafts => {
                return Err(refuse("--draft-vocab without a model drafter does nothing"));
            }
            Some(path) => Some(read_vocabulary(path, gguf)?),
            None => None,
        };
        // A drafter on a device of its own takes nothing of the head's but the rows of its taps
        // before they go (`ares_model::pipeline::away`).
        if let Some(DraftDevice::Own(..)) = options.draft_device
            && split_by_layers(options)
        {
            return Err(refuse(LAYER_SPLIT_AWAY));
        }
        if let Some(DraftDevice::Own(..)) = options.draft_device
            && mtp.is_some()
        {
            return Err(refuse(MTP_AWAY));
        }
        // An official DFlash drafter that is not fetched yet is promised: `super::drafters::check`
        // refuses the option where no DFlash drafter is wanted at all.
        if options.draft_device.is_some() && dflash.is_none() && !promised {
            return Err(refuse(NO_DFLASH));
        }
        let dflash_bytes = match options.draft_device {
            Some(DraftDevice::Own(..)) => dflash.as_deref().map_or(0, away_bytes),
            _ => drafter_bytes(None, dflash.as_deref()),
        };
        let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
        if parallel > MAX_ROWS {
            return Err(refuse(format!(
                "--parallel {parallel}: a step has {MAX_ROWS} rows at most, one for each sequence"
            )));
        }
        if options.context == Some(0) {
            return Err(refuse("--context must be at least 1"));
        }
        let prune = expert_prune(options, gguf, config)?;
        let projector = open_projector(options, config.n_embd)?;
        // A header alone (a load by name checked before its file is there) has no copies yet.
        let copies = match gguf.is_hollow() {
            true => ModelCopies::default(),
            false => ModelCopies::find(gguf, &options.model_copies)
                .map_err(|e| refuse(format!("--model-copy: {e}")))?,
        };
        Ok(Self {
            kv,
            parallel,
            window,
            mtp,
            dflash,
            dflash_tap,
            dflash_bytes,
            vocabulary,
            prune,
            projector,
            copies,
            experts_file: experts_file(gguf),
        })
    }

    /// Whether a model drafter takes part.
    fn drafts(&self) -> bool {
        self.mtp.is_some() || self.dflash.is_some()
    }

    /// The rows of a step that verifies drafts, for all sequences together.
    fn window_rows(&self) -> u32 {
        if self.drafts() { MAX_ROWS } else { 0 }
    }

    /// The rows whose logits a step can want.
    fn logit_rows(&self) -> u32 {
        self.window_rows().max(self.parallel)
    }

    /// `model` with what was asked of it besides its options: the usage
    /// profile of its experts, the draft vocabulary, the drafters and the
    /// projector, whose tower runs on device `tower_at` of `held`.
    fn attach<B: MixtureGpu>(
        self,
        mut model: Mixture<B>,
        options: &LoadOptions,
        held: &[Held],
        tower_at: Option<usize>,
        draft: Option<&B::Device>,
    ) -> Result<Mixture<B>, LoadError> {
        if let Some(dir) = profile_dir(options) {
            model = model.with_usage_profile(&dir, Arc::new(|line| tracing::warn!("{line}")));
        }
        // The tier of experts in RAM giving memory back to the machine.
        model = model.with_log(Arc::new(|line| tracing::info!("{line}")));
        if let Some(tokens) = &self.vocabulary {
            model = model
                .with_draft_vocabulary(tokens)
                .map_err(|e| LoadError::Model(format!("--draft-vocab: {e}")))?;
        }
        if let Some((path, file)) = self.mtp {
            model = model
                .with_mtp(file)
                .map_err(|e| LoadError::Model(format!("--drafters {}: {e}", path.display())))?;
        }
        if let Some(file) = self.dflash {
            let path = file.gguf.path(0).to_owned();
            model = model
                .with_dflash(file)
                .map_err(|e| LoadError::Model(format!("--drafters {}: {e}", path.display())))?;
        }
        if let Some(device) = draft {
            model = model
                .with_draft_device(device)
                .map_err(|e| LoadError::Model(format!("--draft-device: {e}")))?;
        }
        if let (Some(projector), Some(t)) = (self.projector, tower_at) {
            tracing::info!(
                "plan: the image tower on device {}, {} of its VRAM held back for it",
                held[t].device.ordinal(),
                Bytes(projector.vram_bytes())
            );
            model = model
                .with_projector(Arc::new(projector), t)
                .map_err(|e| LoadError::Model(format!("--mmproj: {e}")))?;
        }
        Ok(model)
    }
}

/// Whether a load that was left to choose (no `--split`, no `--devices`) takes one device only:
/// several are open and one takes no host pages (AMD's Vulkan drivers), so the model's RAM tier
/// of experts, which every mixture has, would be refused over them (#438). A load that named its
/// devices or its split keeps what it asked for, and is refused by name where that cannot be.
fn one_device_for_ram_tier(options: &LoadOptions, takes_host_pages: &[bool]) -> bool {
    options.split.is_none()
        && options.devices.is_none()
        && takes_host_pages.len() > 1
        && takes_host_pages.contains(&false)
}

/// The devices of a load and how the model is spread over them.
struct OnDevices {
    held: Vec<Held>,
    spread: Spread,
    /// Why the spread is what it is, for the log.
    why_split: &'static str,
    /// The device the image tower runs on.
    tower_at: Option<usize>,
    /// The device the drafter runs on, which the model does not use (`--draft-device`).
    draft: Option<Held>,
}

/// Opens the devices and decides how the model is spread over them, and the
/// device the image tower runs on, whose VRAM is held back before anything
/// is planned (the expert slots take less).
fn hold_and_spread(options: &LoadOptions, asked: &Asked) -> Result<OnDevices, LoadError> {
    let backend = backend(options)?;
    // Refused before a device is opened: the exchange of devices that share every layer is
    // CUDA's. Several Vulkan or AMD devices split the model by layers.
    if backend != Backend::Cuda && options.split == Some(SplitKind::Tensor) {
        return Err(refuse(format!(
            "--split tensor: devices that share every layer of a mixture exchange its values in \
             each other's memory, which is not built on {}; --split layer gives each device \
             a range of layers",
            backend.name()
        )));
    }
    let (_, mut held) = hold_devices_on(options, backend)?;
    match options.split {
        Some(SplitKind::Single) if options.devices.as_ref().is_some_and(|d| d.len() > 1) => {
            return Err(refuse(
                "--split single takes one device and --devices names several: name one, or \
                 choose tensor or layer",
            ));
        }
        Some(kind @ (SplitKind::Tensor | SplitKind::Layer)) if held.len() < 2 => {
            return Err(refuse(format!(
                "--split {} needs at least two devices and there is one",
                kind.name()
            )));
        }
        _ => {}
    }
    if options.split == Some(SplitKind::Single) && held.len() > 1 {
        // The main device: the first of the devices' order (`devices::order_by_role`, the
        // fastest by the copy rate measured at load), which the dense parts go to first.
        held.truncate(1);
        tracing::info!("one device, as --split single asks: {}, the main device", held[0].name());
    }
    let takes: Vec<bool> = held.iter().map(|h| h.device.imports_host_pages()).collect();
    if one_device_for_ram_tier(options, &takes) {
        held.truncate(1);
        tracing::info!(
            "one device: {}, the main device. A device of the load takes no host pages, so the \
             RAM tier of experts could not be shared between the devices (#438); --devices \
             names the one to use",
            held[0].name()
        );
    }
    let (spread, why_split) = match options.split {
        Some(SplitKind::Tensor) => {
            // Devices `--devices` names in an order make the first the mixer (the main device);
            // else the fastest at a read of a stream mixer, measured at open.
            let mixer = options.devices.is_some().then_some(0);
            let spread = Spread::Tensor {
                mixer,
                core_share: None,
                shared_on_mixer: None,
                worker_shares: None,
            };
            (spread, "as asked")
        }
        Some(SplitKind::Layer) => (Spread::Layers, "as asked"),
        Some(SplitKind::Single) => (Spread::Layers, "as asked"),
        None if held.len() == 1 => (Spread::Layers, "one device to place it on"),
        None if backend == Backend::Vulkan => {
            (Spread::Layers, "a range of layers each (Vulkan devices share no layer)")
        }
        None if backend == Backend::Hip => {
            (Spread::Layers, "a range of layers each (AMD's cards share no layer yet)")
        }
        None if held.len() == 2 => (
            Spread::Auto,
            "both on every layer when each can write the other's memory, otherwise a range of \
             layers each",
        ),
        None => (
            Spread::Auto,
            "a range of layers each (more than two devices share every layer only when asked: \
             --split tensor)",
        ),
    };
    let tower_at = asked.projector.as_ref().map(|p| tower_of(&held, p.home()));
    if let (Some(t), Some(projector)) = (tower_at, &asked.projector) {
        held[t].room = held[t].room.saturating_sub(projector.vram_bytes());
    }
    describe_links(&held)?;
    let draft = match options.draft_device {
        Some(DraftDevice::Own(ordinal, named)) => {
            Some(hold_draft_device(options, backend, &held, ordinal, named)?)
        }
        Some(DraftDevice::Head) | None => None,
    };
    Ok(OnDevices { held, spread, why_split, tower_at, draft })
}

/// The device `--draft-device` names, `ordinal` of the backend `named` says or of the model's,
/// opened: one of `backend` the model does not use (`held`).
fn hold_draft_device(
    options: &LoadOptions,
    backend: Backend,
    held: &[Held],
    ordinal: u32,
    named: Option<Backend>,
) -> Result<Held, LoadError> {
    if named.is_some_and(|named| named != backend) {
        return Err(refuse(format!(
            "--draft-device {}: the model runs on {}, and a drafter on a device of another \
             backend in the same process is not built yet",
            named.map_or(String::new(), |b| b.device_name(ordinal)),
            backend.name(),
        )));
    }
    if let Some(h) = held.iter().find(|h| h.device.ordinal() == ordinal) {
        return Err(refuse(format!(
            "--draft-device {}: the model is on that device; the drafter goes to one it does not \
             use (--devices names the model's)",
            h.name()
        )));
    }
    let one = LoadOptions {
        devices: Some(vec![ordinal]),
        device_backend: named,
        split: None,
        ..options.clone()
    };
    let (_, mut opened) = hold_devices_on(&one, backend)?;
    let device =
        opened.pop().ok_or_else(|| refuse(format!("--draft-device {ordinal}: no such device")))?;
    tracing::info!("plan: the drafter runs on {}, a device of its own", device.name());
    Ok(device)
}

/// The context of a load: its tokens, its pages, and where they lie.
struct Context {
    /// Tokens of state for all sequences together.
    tokens: u32,
    pages: u32,
    /// The pages whose K and V lie in VRAM when the rest overflows into RAM.
    near: Option<u32>,
    /// The copies of far blocks each attention layer keeps in VRAM (#318), 0 for none.
    far_copies: u32,
    /// What the pages beyond VRAM cost a step where they are.
    far_price: Option<FarPrice>,
    /// What the K and V of the pages beyond VRAM take at their most.
    far_most: u64,
    /// What the K and V of one page beyond VRAM take, the MTP block's with the model's.
    far_page: u64,
    /// Why, for the log.
    why: String,
    /// The load's line about the model's default context, where it has one.
    default_line: Option<String>,
    /// The spread with the split a trial placement measured pinned.
    spread: Spread,
    /// The bounds of a split by layers the trial placement measured (`Placement::layers`),
    /// to pin for the later placements; `None` where none were measured.
    bounds: Option<Vec<usize>>,
}

impl Context {
    /// What of the K and V lies in VRAM, for the model's options.
    fn in_vram(&self) -> InVram {
        InVram { near: self.near, far_copies: self.far_copies, far_price: self.far_price }
    }
}

/// What of the K and V lies in VRAM ([`Planning::session`]).
#[derive(Clone, Copy, Debug, Default)]
struct InVram {
    /// The first pages, when not all do.
    near: Option<u32>,
    /// The copies of far blocks a layer.
    far_copies: u32,
    /// What the other pages cost a step where they are.
    far_price: Option<FarPrice>,
}

/// The near pages of K and V and the copies of far blocks a load keeps in VRAM
/// ([`Planning::near`]).
struct NearPlan {
    pages: u32,
    /// Copies of far blocks a layer, 0 for none.
    far_copies: u32,
    /// What the other pages cost a step where they are (`ares_runtime::Model::far_price`).
    far_price: Option<FarPrice>,
    /// The VRAM the copies take per part (empty for none).
    copies_bytes: Vec<u64>,
}

/// The price pages move into VRAM by (`ares_runtime::Model::far_price`), where a measurement showed
/// that they gain by it (2026-12-25, `docs/dev/experiments/several-agents.md`). None moves
/// - beside `copies` of far blocks: 97 % of the reads come from them;
/// - where the tier of experts holds only a part (`held`) of what it wants: VRAM keeps a few tens
///   of pages then, no gain showed, and the idle pages that leave them compete with the experts
///   for RAM.
fn price_to_move(price: FarPrice, copies: u32, held: f64) -> Option<FarPrice> {
    (copies == 0 && held >= 1.0).then_some(price)
}

/// The bytes of a copy's state beside its K and V (`ares_cuda::FarBlocks::state_bytes`).
const FAR_SLOT_STATE: u64 = 20;

/// The map of the copies of far blocks: an int per block of every far page, per layer.
struct FarBlocksMap;

impl FarBlocksMap {
    fn bytes(pages: u32, layers: u32) -> u64 {
        u64::from(pages) * u64::from(ares_cuda::FAR_BLOCKS_PER_ENTRY) * 4 * u64::from(layers)
    }
}

/// What a load plans with: what was asked, the devices, and the rows of a
/// step in the parts' own memory.
struct Planning<'a, B: MixtureGpu> {
    options: &'a LoadOptions,
    /// The MTP block of [`Asked::mtp`] as every placement counts it.
    block: Option<Arc<BlockPlan>>,
    lora: Option<Arc<ares_model::lora::LoraSet>>,
    site: &'a Site,
    asked: &'a Asked,
    held: &'a [Held],
    devices: &'a [B::Device],
    /// The first layer of every device and the number of layers: `--split layer --shares`'s,
    /// or after the first placement the ones it measured ([`Context::bounds`]); `None` for the
    /// split the placement chooses.
    bounds: Option<Vec<usize>>,
    own_rows: u32,
    /// The rows a prompt read alone takes in micro-batches where the model reads layer by
    /// layer, or in a step on lent VRAM where it does not: the own rows, or what
    /// `--ubatch-size` asks above them (#409).
    prompt_rows: u32,
    /// The file's own context: the context when `--context` names none.
    model_context: u32,
    /// The most one sequence holds: the file's context, or what YaRN reaches (#344).
    longest_request: u32,
    /// The cap of the devices' host heap on page-locked memory (Vulkan; `None` on CUDA).
    heap: Option<HeapCap>,
}

impl<B: MixtureGpu> Planning<'_, B> {
    /// The model's options for `context` tokens in `pages` pages (`near` of
    /// them in VRAM, with `far_copies` copies of far blocks a layer), spread as `spread`, with
    /// steps of up to `max_rows` rows and, where the model reads prompts layer by layer, passes
    /// of up to `pass_rows` rows (0 for none). The frames the planner builds from these options
    /// carry `pass_rows` as the model's do.
    fn session(
        &self,
        context: u32,
        pages: u32,
        InVram { near, far_copies, far_price }: InVram,
        spread: Spread,
        max_rows: u32,
        pass_rows: u32,
    ) -> ModelOptions {
        let asked = self.asked;
        ModelOptions {
            part: Options {
                kv: asked.kv,
                keys: plan::SERVED_KEYS,
                max_rows,
                own_rows: self.own_rows,
                pass_rows,
                logit_rows: asked.logit_rows(),
                window_rows: asked.window_rows(),
                max_slots: asked.parallel,
                cells: context.min(self.longest_request),
                pool_pages: pages,
                near_pages: near,
                far_copies,
                far_price,
                prune: asked.prune.clone(),
                drafter_bytes: asked.dflash_bytes,
                mtp_block: self.block.clone(),
                trees: plan::SERVED_TREES,
                lora: self.lora.clone(),
                dflash_layers: asked
                    .dflash
                    .as_ref()
                    .map(|file| {
                        file.config.target_layers.iter().map(|layer| *layer as usize).collect()
                    })
                    .unwrap_or_default(),
                ..Options::default()
            },
            pass_rows,
            headroom: VRAM_HEADROOM,
            spread,
            roles_dir: profile_dir(self.options),
            bounds: self.bounds.clone(),
            copies: asked.copies.clone(),
            ..ModelOptions::default()
        }
    }

    /// The pass rows the model of a probe `ModelOptions` reads prompts layer by layer in, as
    /// [`steps`](Self::steps) plans them: what `--batch-size` asks or the default pass, at
    /// least the own rows, where the model can read prompts layer by layer and the passes are
    /// wider than the own rows; 0 otherwise.
    fn planned_pass_rows(&self, probe: &ModelOptions) -> u32 {
        let rows = self.options.batch.unwrap_or(DEFAULT_PASS).max(self.own_rows);
        if B::no_expert_rows(self.devices).is_none()
            && rows > self.own_rows
            && reads_layer_by_layer(&probe.part, self.asked.dflash.is_some())
        {
            rows
        } else {
            0
        }
    }

    /// A placement's error, named by the split that was asked; one that does
    /// not fit is, next to other models, no room.
    fn named_split(&self, e: OpenError) -> LoadError {
        let no_room = e.is_no_room();
        let error = LoadError::Model(match self.options.split {
            Some(kind) => format!("--split {}: {e}", kind.name()),
            None => e.to_string(),
        });
        if no_room { short(self.site, error) } else { error }
    }

    /// Where the model opened with `opts` goes, and what a page takes on each
    /// device ([`place`]).
    fn place(&self, opts: &ModelOptions) -> Result<(Placement, Vec<u64>), LoadError> {
        let gguf = self.options.open_model()?;
        place::<B>(&gguf, self.devices, opts).map_err(|e| self.named_split(e))
    }

    /// The context: the operator's (`--context`, for all sequences together;
    /// a request holds at most the model's own), or without a number from the
    /// operator the model's own (the owner's rule of 2026-11-22), as far as the
    /// devices and the RAM hold it. Where the attention is indexed (the file's
    /// metadata, [`plan::AttentionKind`]) a step reads only the cells the indexer
    /// picks, so the K and V of every page but the first lie in page-locked RAM as
    /// the sequences grow into them (`ares_model::blocks::far`), as many of the
    /// first in VRAM as pay ([`Planning::near`]), and the VRAM is the experts';
    /// the indexer's keys of every page stay in VRAM. A named context whose keys
    /// do not fit beside the slots' floors is refused, and one whose K and V the
    /// RAM cannot hold at all;
    /// one whose K and V take more than the plan gives them loads with a warning
    /// that says what is left for the tier of experts and the prompt cache. Of
    /// the model's own the devices hold as much as its keys fit in half of the
    /// room above the floors ([`plan::KEYS_SHARE`]) and its K and V in what the
    /// tier of experts leaves of the free RAM, at least half of it
    /// ([`plan::KvRam::share`]).
    fn context(&self, config: &Shape, spread: Spread) -> Result<Context, LoadError> {
        let parallel = self.asked.parallel;
        let model_context = self.model_context;
        let (asked, wish, wanted, share) = self.wanted_context(config);
        let context = asked.unwrap_or(wish.tokens);
        let longest = self.near_longest(wish);
        let trial = TRIAL_CONTEXT.min(model_context);
        let gguf = self.options.open_model()?;
        let kind = plan::AttentionKind::of(&gguf);
        if !kind.kv_in_ram() {
            return Err(refuse(
                "this model's attention layers name no indexer (attention.indexer.top_k), and \
                 the mixture pipeline keeps the K and V of an indexed attention only",
            ));
        }
        let trial_pages = plan::pool_pages(trial, parallel);
        let probe =
            self.session(trial, trial_pages, InVram::default(), spread.clone(), self.own_rows, 0);
        let pass_rows = self.planned_pass_rows(&probe);
        let trial_options = self.session(
            trial,
            trial_pages,
            InVram::default(),
            spread.clone(),
            self.own_rows,
            pass_rows,
        );
        let (placement, page_bytes) =
            place::<B>(&gguf, self.devices, &trial_options).map_err(|e| self.named_split(e))?;
        log_trial(&placement, self.held);
        log_layer_bounds(&placement);
        let spread = pinned(spread, &placement);
        // The pools of the trial are slots again.
        let pages_of_trial = u64::from(plan::pool_pages(trial, parallel));
        let slots: Vec<u64> = placement
            .devices
            .iter()
            .zip(&page_bytes)
            .map(|(d, page)| d.slots + page * pages_of_trial)
            .collect();
        let rooms = rooms_of(&placement, page_bytes.iter().copied(), pages_of_trial);
        // What a pool's device takes that the trial does not hold: the image tower, and what the
        // widest step `steps` may choose adds.
        let widest = self.options.batch.unwrap_or(DEFAULT_BATCH).max(self.prompt_rows);
        let given = placement.taps_before(&trial_options.part.dflash_layers);
        let taps = given.iter().map(Vec::len).max().unwrap_or(0);
        let later = self.asked.projector.as_ref().map_or(0, Projector::vram_bytes)
            + step_growth(config, &trial_options.part, self.own_rows, widest, taps)
                .map_err(model_error)?;
        let floors = slot_floors(config, &placement);
        let parts = page_parts::<B>(&gguf, self.devices, &trial_options, &placement)
            .map_err(model_error)?;
        // The MTP block's K and V of a far page lie in host memory beside the model's.
        let far_page = parts.iter().map(|(kv, _)| kv).sum::<u64>();
        let mtp = self.asked.mtp.as_ref().map(|(_, file)| file);
        let ram_of = |near| {
            kv_ram(
                (self.options, self.heap.as_ref(), later),
                &gguf,
                (mtp, &self.asked.copies),
                &placement,
                (&rooms, &parts),
                (context, near),
                far_page,
                parallel,
            )
        };
        // What the tier of experts holds of what it wants beside the K and V of the context
        // (the model's own as far as the RAM's share for it holds), with page 0 alone near:
        // where a miss of the slots is served from.
        let alone = ram_of(1)?;
        let in_ram = match asked {
            Some(_) => wanted,
            None => wanted.min(alone.pages_in(alone.share())),
        };
        let held = alone.tier_held(in_ram);
        // The first pages of K and V that pay to stay in VRAM, measured on the devices, in room
        // the keys of the context wanted leave above the slots' floors as they are fitted.
        let heat = value::usage_heat(self.options, &gguf, config);
        let units = value::layer_experts(&gguf)?;
        let NearPlan { pages: near, far_copies, far_price, copies_bytes } = self.near(
            (config, &units),
            &placement,
            (&slots, &floors),
            &parts,
            (wanted, share, longest),
            (held, heat.as_ref()),
        );
        // The pool of K/V and keys is one buffer a device, under its largest (#322): the near
        // pages yield to the keys of the context wanted, and the keys are bound beside them.
        let largest: Vec<u64> =
            self.devices.iter().map(ares_gpu::Device::max_buffer_bytes).collect();
        let slack = plan::pool_slack(config.n_layer());
        let near = plan::buffer_near(&largest, &parts, wanted, near, slack);
        let in_buffer = plan::buffer_key_pages(&largest, &parts, near, slack);
        let ram = match near {
            1 => alone,
            pages => ram_of(pages)?,
        };
        // The near pages' K and V and the copies of far blocks take the room above the floors
        // before the keys.
        let near_floors: Vec<u64> = floors
            .iter()
            .zip(&parts)
            .zip(copies_bytes.iter().chain(std::iter::repeat(&0)))
            .map(|((floor, (kv, _)), copies)| floor + kv * u64::from(near) + copies)
            .collect();
        let fit = plan::key_pages(&slots, &near_floors, &parts, share).min(in_buffer);
        let plan = plan::ContextPlan::new(asked, wish, fit, parallel, Some(ram));
        let all = plan::pool_pages(plan.context(), parallel);
        let numbers = || {
            join(
                self.held.iter().zip(slots.iter().zip(&floors)).zip(&parts).map(
                    |((h, (room, floor)), (_, keys))| {
                        format!(
                            "device {} has {} for expert slots and keys, of which the fewest \
                             slots its layers need take {} and the keys {}",
                            h.device.ordinal(),
                            Bytes(*room),
                            Bytes(*floor),
                            Bytes(keys * u64::from(wanted))
                        )
                    },
                ),
                "; ",
            )
        };
        if asked.is_some() && in_buffer < wanted {
            let error = refuse(format!(
                "--context {}: the indexer's keys of so many tokens and the K and V of the first {} \
                 pages are one buffer on a device, larger than its largest buffer ({}); name a \
                 smaller context",
                plan.wanted,
                near,
                join(
                    self.held
                        .iter()
                        .zip(&largest)
                        .zip(&parts)
                        .filter(|(_, (_, keys))| *keys > 0)
                        .map(|((h, largest), _)| format!(
                            "device {} makes no buffer over {}",
                            h.device.ordinal(),
                            Bytes(*largest)
                        )),
                    ", "
                )
            ));
            return Err(short(self.site, error));
        }
        if asked.is_some() && fit < wanted {
            let error = refuse(format!(
                "--context {}: the devices have no room for the indexer's keys of so many tokens \
                 next to the experts' slots ({}); name a smaller context",
                plan.wanted,
                numbers()
            ));
            return Err(short(self.site, error));
        }
        if let Some(least) = plan.too_short() {
            let error = refuse(match plan.bound {
                plan::Bound::Vram => format!(
                    "the devices have room for the indexer's keys of {} tokens beside the \
                     experts' slots, fewer than the {least} a model is served with; name a \
                     smaller context with --context to take it all the same ({})",
                    plan.context(),
                    numbers()
                ),
                plan::Bound::Ram => format!(
                    "the RAM holds the K and V of {} tokens ({}), fewer than the {least} a model \
                     is served with; name a smaller context with --context to take it all the \
                     same, or a larger --ram",
                    plan.context(),
                    plan.why()
                ),
            });
            return Err(short(self.site, error));
        }
        match plan.ram_verdict(parallel) {
            Some(Err(why)) => {
                let error = refuse(format!(
                    "--context {}: {why}; name a smaller context or a larger --ram",
                    plan.wanted
                ));
                return Err(short(self.site, error));
            }
            Some(Ok(verdict)) if !verdict.within => tracing::warn!(
                "--context {}: {}; the tier of experts and the prompt cache give way to K and V \
                 as the sequences grow into them",
                plan.wanted,
                verdict.said
            ),
            Some(Ok(verdict)) => tracing::info!("plan: {}", verdict.said),
            None => {}
        }
        let near_pages = kind.near_pages(near, all);
        let near = near_pages.unwrap_or(all);
        let far_most = far_page * u64::from(all - near);
        tracing::info!(
            "plan: the context takes {} of the bytes for expert slots (the indexer's keys of \
             every page{}; at least {} stay for the fewest slots each layer needs); K and V of \
             the other {} pages in RAM as sequences grow into them, {} at most",
            join(
                parts.iter().zip(&slots).map(|((kv, keys), room)| format!(
                    "{} of {}",
                    Bytes(keys * u64::from(all) + kv * u64::from(near)),
                    Bytes(*room)
                )),
                " and "
            ),
            if near == 1 {
                " and K and V of page 0, which the page tables name before a sequence writes them"
                    .to_owned()
            } else {
                format!(" and K and V of the first {near} pages")
            },
            join(floors.iter().map(|b| Bytes(*b).to_string()), " and "),
            all - near,
            Bytes(far_most)
        );
        Ok(Context {
            tokens: plan.context(),
            pages: all,
            near: near_pages,
            far_copies: if near_pages.is_some() { far_copies } else { 0 },
            far_price: near_pages.and(far_price),
            far_most,
            far_page,
            why: plan.why(),
            default_line: plan.default_line(),
            spread,
            bounds: placement.layers.as_ref().map(|trial| trial.bounds.clone()),
        })
    }

    /// The context asked (`--context`) or wished when none was named: the asked
    /// value, the wish, the pages of all sequences, and the keys' share.
    fn wanted_context(&self, config: &Shape) -> (Option<u32>, plan::Wish, u32, u64) {
        let asked = self.options.context;
        let wish =
            plan::default_wish(self.model_context, config.default_context, self.options.parallel);
        let tokens = asked.unwrap_or(wish.tokens);
        let pages = plan::pool_pages(tokens, self.asked.parallel);
        let share = if asked.is_some() { 1 } else { plan::KEYS_SHARE };
        (asked, wish, pages, share)
    }

    /// The longest sequence the near-page weighing uses: the context asked or
    /// wished, or less where one request holds less than the pool.
    fn near_longest(&self, wish: plan::Wish) -> u32 {
        self.options.context.unwrap_or(wish.tokens).min(self.longest_request)
    }

    /// The first pages of K and V that stay in VRAM, by value per byte (#211,
    /// [`ares_runtime::worth::near_pages`]): what a page spares a decode step in VRAM (measured
    /// on every device with attention layers of the trial `placement`) against what its VRAM
    /// spares as expert slots there, layer by layer by the usage profile's `heat` (`slots` and
    /// `floors` per device, `parts` what a page takes there in K and V and in the indexer's
    /// keys). At most page 0 and half of the room the indexer's keys of `wanted` pages leave
    /// above the slots' floors, the keys counted at the `share` they are fitted with
    /// ([`plan::near_room`]). A slot spares a pick from the tier in RAM, which holds `held` of
    /// what it wants ([`plan::KvRam::tier_held`]); where it holds less than all, the drive's rate
    /// is measured too and the picks it pushes out to the drive count. A slot of a layer takes
    /// that layer's expert size in the file (`units`, [`value::layer_experts`]), and a layer keeps a
    /// row's picks. The log says why per device, with what the last slot of a layer spares in
    /// this model of the slots; the store's own split per layer follows the load
    /// (`log_taken`). A device whose measurement fails keeps page 0 alone near, and the log
    /// says why.
    fn near(
        &self,
        (config, units): (&Shape, &[u64]),
        placement: &Placement,
        (slots, floors): (&[u64], &[u64]),
        parts: &[(u64, u64)],
        (wanted, share, longest): (u32, u64, u32),
        (held, heat): (f64, Option<&ExpertProfile>),
    ) -> NearPlan {
        let experts: u64 = placement.devices.iter().map(|d| d.experts).sum();
        let expert = experts / (config.n_moe() * config.experts().count).max(1) as u64;
        let most = plan::near_room(slots, floors, parts, wanted, share);
        // The experts no tier holds are read from the drive when a step picks them: what such
        // a read takes, from the model's file as the self-check reads it at random places.
        let rate_of = |file: &Path| {
            crate::selfcheck::drive::random_rate(file, NEAR_DRIVE_READ, NEAR_DRIVE_ROUNDS)
        };
        let (file, part) = &self.asked.experts_file;
        let drive = (held < 1.0).then(|| rate_of(file));
        // The copies on other drives add their rates: each read goes to the drive that has it
        // first. One that cannot be read here is the reader's to drop.
        let copies = match held < 1.0 {
            true => self.asked.copies.of_part(*part),
            false => &[],
        };
        // One that Ares makes itself counts once it is whole: before that the experts that are
        // read the least may be those that are there.
        let own = self.asked.copies.own_of_part(*part).iter();
        let own: Vec<_> = own.filter(|copy| held < 1.0 && copy.is_complete()).collect();
        let more: Vec<f64> = copies
            .iter()
            .filter_map(|copy| Some(rate_of(copy).ok()?.fastest.bytes_per_second))
            .chain(own.iter().filter_map(|copy| {
                let rate = crate::selfcheck::drive::random_rate_in(
                    copy.path(),
                    copy.longest_ready(),
                    NEAR_DRIVE_READ,
                    NEAR_DRIVE_ROUNDS,
                );
                Some(rate.ok()?.fastest.bytes_per_second)
            }))
            .collect();
        let (drive_rate, drive_said) = match drive {
            None => {
                (None, "the tier of experts holds all it wants: a miss is an upload".to_owned())
            }
            Some(Ok(rate)) => (
                Some(rate.fastest.bytes_per_second + more.iter().sum::<f64>()),
                format!(
                    "the tier of experts holds {:.0} % of what it wants, the rest is read from \
                     the drive at {}/s (the fastest of {} rounds of {} at random places{}, {} \
                     ms; the slowest {}/s){}",
                    held * 100.0,
                    Bytes(rate.fastest.bytes_per_second as u64),
                    rate.rounds,
                    Bytes(NEAR_DRIVE_READ),
                    if rate.direct { "" } else { " through the page cache" },
                    (rate.fastest.seconds * 1e3).round(),
                    Bytes(rate.slowest as u64),
                    match more.as_slice() {
                        [] => String::new(),
                        more => format!(
                            " and from its copies on other drives at {}/s",
                            join(more.iter().map(|rate| Bytes(*rate as u64).to_string()), ", ")
                        ),
                    },
                ),
            ),
            Some(Err(e)) => (
                None,
                format!(
                    "the tier of experts holds {:.0} % of what it wants; the drive's rate could \
                     not be measured ({e}), so a miss counts as an upload alone",
                    held * 100.0
                ),
            ),
        };
        let read = indexer_of(config).dense_limit() as u32;
        let mut far_price = FarPrice { read_cells: read, ..FarPrice::default() };
        let mut devices = Vec::new();
        let mut copies = Vec::new();
        // The parts' indices of `devices` and `copies`: those with attention layers.
        let mut indices = Vec::new();
        let mut asks = Vec::new();
        let mut said = Vec::new();
        for (d, (kv, keys)) in parts.iter().enumerate().filter(|(_, (kv, _))| *kv > 0) {
            let ordinal = self.held[d].device.ordinal();
            let price = match near_price::<B>(&self.devices[d], config, self.asked.kv, expert) {
                Ok(price) => price,
                Err(e) => {
                    tracing::warn!(
                        "plan: the price of K and V in RAM could not be measured on device \
                         {ordinal} ({e}); K and V of page 0 alone stay in VRAM"
                    );
                    return NearPlan {
                        pages: 1,
                        far_copies: 0,
                        far_price: None,
                        copies_bytes: Vec::new(),
                    };
                }
            };
            // The MTP block's K and V are part of a page, and no layer a decode row reads.
            let own = placement.devices[d].layers.clone();
            let layers = own.filter(|layer| config.is_attention(*layer)).count() as u32;
            let prices = ExpertPrices {
                ram: price.upload,
                drive: drive_rate.map(|rate| price.upload + expert as f64 / rate),
            };
            said.push(format!(
                "device {ordinal}: a cell read from RAM costs a decode row {:.1} ns more per layer \
                 than from VRAM ({layers} attention layers, measured over {} cells), an \
                 expert's upload ({}) {:.0} us (measured in {} ms)",
                price.far_cell * 1e9,
                price.cells,
                Bytes(expert),
                price.upload * 1e6,
                price.took.as_millis(),
            ));
            let own = value::slot_asks(config, placement, d, heat, (prices, held), (expert, units));
            let only: Vec<_> = own.iter().map(|(_, ask)| ask.clone()).collect();
            // The room of the slots beside page 0 and the keys of the context wanted.
            let room = slots[d].saturating_sub(kv + keys * u64::from(wanted));
            let kv_pages = worth::KvPages {
                page_cells: plan::CELLS_PER_PAGE,
                read_cells: read,
                far_cell: price.far_cell,
                layers,
            };
            // Devices that share every layer read at the same time, those with layers of their own
            // one after the other. All copy their shares of a page at the same time.
            let cell = price.far_cell * f64::from(layers);
            far_price.cell = match placement.tensor {
                Some(_) => far_price.cell.max(cell),
                None => far_price.cell + cell,
            };
            far_price.copy = far_price.copy.max(price.upload * *kv as f64 / expert.max(1) as f64);
            devices.push(worth::NearDevice {
                kv: kv_pages,
                page_bytes: *kv,
                room,
                slots: worth::Curve::of(&only),
            });
            // A copy of a far block (#318): its K and V of every layer, and the state beside. The
            // blocks have their own cells, however few the indexer picks at a time.
            let copy_cells = ares_cuda::FAR_BLOCK_CELLS;
            let slot_bytes = u64::from(layers)
                * (price.layer_bytes * u64::from(copy_cells) / u64::from(plan::CELLS_PER_PAGE)
                    + FAR_SLOT_STATE);
            let cell_bytes = price.layer_bytes as f64 / f64::from(plan::CELLS_PER_PAGE);
            copies.push(price.far_blocks.then_some(worth::FarCopies {
                kv: kv_pages,
                pick_cells: indexer_of(config).block.max(1) as u32,
                copy_cells,
                link_cell: price.upload * cell_bytes / expert.max(1) as f64,
                slot_bytes,
                kept: worth::FAR_KEPT,
                sequences: self.asked.parallel,
            }));
            indices.push(d);
            asks.push((ordinal, own, room, *kv, kv_pages));
        }
        let mut choice = worth::near_pages(&devices, most);
        // The copies of far blocks, where every device keeps them: weighed at the longest
        // sequence, the context or less where one request holds less than the pool, with the
        // near pages chosen without them, which they only shorten. With them a near page spares
        // only the reads they miss.
        let far = copies
            .iter()
            .zip(&devices)
            .map(|(c, d)| {
                c.map(|copies| worth::FarDevice {
                    copies,
                    fixed: FarBlocksMap::bytes(wanted, copies.kv.layers),
                    room: d.room,
                    slots: d.slots.clone(),
                })
            })
            .collect::<Option<Vec<_>>>();
        let cells = |pages: u32| pages.saturating_mul(plan::CELLS_PER_PAGE);
        let far_choice = match &far {
            Some(far) if !far.is_empty() => {
                worth::far_copies(far, (longest, cells(choice.pages)), ares_cuda::FAR_MIN_SLOTS)
            }
            _ => worth::FarChoice::default(),
        };
        let mut copies_bytes = Vec::new();
        let copies_said = match &far {
            None => format!("no copies of far blocks in VRAM ({} keeps none)", B::NAME),
            Some(_) if far_choice.slots == 0 => format!(
                "no copies of far blocks in VRAM: {} a layer would spare a decode row at {longest} \
                 tokens {:.1} us of reads from RAM, and cost the slots {:.1} us",
                far_choice.weighed,
                far_choice.gain * 1e6,
                far_choice.loss * 1e6
            ),
            Some(far) => {
                let before = choice.pages;
                let bytes: Vec<u64> = far.iter().map(|d| d.bytes(far_choice.slots)).collect();
                copies_bytes = vec![0; parts.len()];
                for (d, b) in indices.iter().zip(&bytes) {
                    copies_bytes[*d] = *b;
                }
                let devices: Vec<_> = devices
                    .iter()
                    .zip(far)
                    .zip(&bytes)
                    .map(|((d, f), bytes)| worth::NearDevice {
                        kv: f.copies.near_pages(),
                        room: d.room.saturating_sub(*bytes),
                        ..d.clone()
                    })
                    .collect();
                choice = worth::near_pages(&devices, most);
                format!(
                    "copies of {} far blocks of {} cells a layer in VRAM ({}): at {longest} tokens \
                     they spare a decode row {:.1} us of reads from RAM ({:.0} % of the far blocks \
                     a row reads are taken as kept from the step before), their VRAM as slots \
                     {:.1} us; with them {} near pages pay instead of {before}",
                    far_choice.slots,
                    far[0].copies.copy_cells,
                    join(bytes.iter().map(|b| Bytes(*b).to_string()), " and "),
                    far_choice.gain * 1e6,
                    worth::FAR_KEPT * 100.0,
                    far_choice.loss * 1e6,
                    choice.pages,
                )
            }
        };
        let verdict = if choice.pages >= most {
            format!(
                "K and V of the first {} pages stay in VRAM, {}",
                choice.pages,
                if most == wanted {
                    "all the pages of the pool"
                } else {
                    "as many as half of the room above the slots' floors beside the indexer's \
                     keys holds"
                }
            )
        } else {
            format!(
                "K and V of the first {} pages stay in VRAM: the next would spare a decode step \
                 {:.1} us of attention and cost the slots {:.1} us of misses",
                choice.pages,
                choice.next_gain * 1e6,
                choice.next_loss * 1e6,
            )
        };
        let splits = asks.iter().map(|(ordinal, own, room, kv, kv_pages)| {
            let gain = kv_pages.gain(choice.pages.saturating_sub(1));
            value::split_line(*ordinal, own, *room, (choice.pages, *kv, gain))
        });
        tracing::info!(
            "plan: near pages of K and V by value per byte: {}; {drive_said}; the slots' worth \
             from {}; {copies_said}; {verdict}; per device: {}",
            join(said.iter(), "; "),
            if heat.is_some() {
                "the usage profile's heat per layer"
            } else {
                "no usage profile yet (every expert of a layer counts as picked as often as any)"
            },
            join(splits, "; "),
        );
        NearPlan {
            pages: choice.pages,
            far_copies: far_choice.slots,
            far_price: price_to_move(far_price, far_choice.slots, held),
            copies_bytes,
        }
    }

    /// The rows of the steps for `longest` tokens in `pages` pages: a prompt
    /// read alone runs layer by layer where the model can
    /// (`device/runtime/pass.rs`): its steps are passes of up to as many rows
    /// as asked or the default, as far as the expert slots lend for the rows
    /// they keep, in micro-batches of the parts' own rows or, where that costs
    /// the pass no rows, of as many rows as `--ubatch-size` asks above them,
    /// whose scratch the slots lend for the pass. Elsewhere it takes steps as
    /// many rows wide as asked or the default, as far as the expert slots can
    /// lend the scratch for them. Returns the spread with the split pinned, the
    /// most rows of a step and the most rows of a pass (0 for none).
    fn steps(
        &self,
        longest: u32,
        pages: u32,
        near: InVram,
        spread: Spread,
    ) -> Result<(Spread, u32, u32), LoadError> {
        let (own_rows, batch) = (self.own_rows, self.options.batch);
        let probe = self.session(longest, pages, near, spread.clone(), own_rows, 0);
        let planned_pass_rows = self.planned_pass_rows(&probe);
        let passes = planned_pass_rows > 0;
        let trial = self.session(longest, pages, near, spread.clone(), own_rows, planned_pass_rows);
        let (placement, page_bytes) = self.place(&trial)?;
        log_trial(&placement, self.held);
        let spread = pinned(spread, &placement);
        let own = self.session(longest, pages, near, spread.clone(), own_rows, planned_pass_rows);
        if let Some(why) = B::no_expert_rows(self.devices) {
            tracing::info!(
                "steps of up to {own_rows} rows: a device cannot run the many-row expert kernels \
                 ({why}), so a prompt goes through the decode kernels {own_rows} rows a step"
            );
            return Ok((spread, own_rows, 0));
        }
        let (max_rows, pass_rows) = if passes {
            // The parts are opened for micro-batches of up to `prompt_rows` rows: the own
            // rows, or what --ubatch-size asks above them (never more than a pass's rows),
            // whose scratch the expert slots lend for a pass. The plan sizes it by what the
            // slots would lend for such a step (`batch_rows`); the model takes the rows the
            // slots lend beside the rows of the pass, or else the own rows.
            let pass_rows = planned_pass_rows;
            let asked = self.prompt_rows.max(own_rows).min(pass_rows);
            // Only a pass longer than the micro-batches takes them wider than the own rows
            // (`micro_width`): where `--batch-size` is not wider than the width asked, no
            // pass would run on the scratch, and nothing is laid out for it.
            let wide = asked > own_rows && asked < pass_rows;
            let max_rows = match wide {
                true => batch_rows::<B>(
                    &self.options.open_model()?,
                    self.devices,
                    &own,
                    &placement,
                    pages,
                    &page_bytes,
                    asked,
                )
                .map_err(model_error)?,
                false => own_rows,
            };
            if self.prompt_rows > own_rows && !wide {
                tracing::info!(
                    "--ubatch-size {}: not taken, a prompt read layer by layer is read in passes \
                     of up to {pass_rows} rows (--batch-size), which the micro-batches would not \
                     be narrower than: they take {own_rows} rows",
                    self.prompt_rows
                );
            } else if self.prompt_rows > own_rows && max_rows < self.prompt_rows {
                if max_rows > own_rows {
                    tracing::info!(
                        "--ubatch-size {}: the expert slots can lend the scratch of micro-batches \
                         of {max_rows} rows at most, beside steps of {own_rows} rows in the parts' \
                         own memory",
                        self.prompt_rows
                    );
                } else {
                    tracing::info!(
                        "--ubatch-size {}: no wider scratch fits beside the rows of a prompt read \
                         layer by layer, so its micro-batches take {own_rows} rows",
                        self.prompt_rows
                    );
                }
            }
            (max_rows, pass_rows)
        } else {
            let asked = batch.unwrap_or(DEFAULT_BATCH).max(own_rows).max(self.prompt_rows);
            let max_rows = batch_rows::<B>(
                &self.options.open_model()?,
                self.devices,
                &own,
                &placement,
                pages,
                &page_bytes,
                asked,
            )
            .map_err(model_error)?;
            if batch.is_some_and(|b| max_rows < b) {
                return Err(refuse(if max_rows > own_rows {
                    format!(
                        "--batch-size {asked}: the expert slots can lend the scratch of a step of \
                         {max_rows} rows at most, beside steps of {own_rows} rows in the parts' own \
                         memory"
                    )
                } else {
                    format!(
                        "--batch-size {asked}: no wider scratch fits beside steps of {own_rows} \
                         rows in the parts' own memory"
                    )
                }));
            }
            // A prompt read alone takes the rows the slots lend, as the passes' micro-batches
            // do, where that is fewer than `--ubatch-size` asked: the load goes on.
            if self.prompt_rows > own_rows && max_rows < self.prompt_rows {
                if max_rows > own_rows {
                    tracing::info!(
                        "--ubatch-size {}: the expert slots can lend the scratch of a step of \
                         {max_rows} rows at most, beside steps of {own_rows} rows in the parts' \
                         own memory",
                        self.prompt_rows
                    );
                } else {
                    tracing::info!(
                        "--ubatch-size {}: no wider scratch fits beside steps of {own_rows} rows \
                         in the parts' own memory",
                        self.prompt_rows
                    );
                }
            }
            (max_rows, 0)
        };
        tracing::info!(
            "steps of up to {own_rows} rows in the parts' own memory{}",
            if pass_rows > own_rows {
                format!(
                    ", and a prompt read alone layer by layer in steps of up to {pass_rows} rows, \
                     its rows kept on VRAM the expert slots lend for the step{}",
                    match max_rows > own_rows {
                        true => format!(
                            ", in micro-batches of up to {max_rows} rows where the slots can lend \
                             their scratch as well (the parts' own line says what they lent)"
                        ),
                        false => String::new(),
                    }
                )
            } else if max_rows > own_rows {
                format!(
                    ", and of up to {max_rows} rows for a prompt read alone, on VRAM the expert \
                     slots lend for the step ({}: each step reads every layer's missing experts \
                     again)",
                    if own.part.own_rows() < 2 * MAX_ROWS {
                        format!(
                            "not layer by layer: the parts' own steps of {} rows are below the \
                             {} a pass's micro-batches take (--ubatch-size)",
                            own.part.own_rows(),
                            2 * MAX_ROWS
                        )
                    } else if self.asked.dflash.is_some() {
                        "not layer by layer: the DFlash drafter reads taps of a step's \
                         rows"
                            .to_owned()
                    } else {
                        format!(
                            "not layer by layer: K and V in {} keep exact tiles, which a pass \
                             does not take; with q8 or f16 a long prompt is read in one pass",
                            match own.part.kv {
                                (k, v) if k == v => plan::format_name(k).to_owned(),
                                (k, v) => {
                                    format!("{},{}", plan::format_name(k), plan::format_name(v))
                                }
                            }
                        )
                    }
                )
            } else {
                String::new()
            }
        );
        Ok((spread, max_rows, pass_rows))
    }
}

/// The bytes a plan gives the device that shares the host's pool: its part less what the slots
/// cannot fill. `room` is what the keys and near pages leave for slots, `experts` what all the
/// experts of the device take; a tenth more counts for the rounding of slots, as `slot_floors`
/// counts it. With several devices none of the part is left spare.
fn pooled_device(device_part: u64, room: u64, experts: u64, devices: usize) -> u64 {
    let spare = match devices {
        1 => room.saturating_sub(experts + experts / 10),
        _ => 0,
    };
    device_part.saturating_sub(spare)
}

/// What the plan gives the device that shares the host's pool: its part less what the slots
/// cannot fill, or 0 without a pool. `room` is what the keys and near pages leave for slots, and
/// `beside` what else the device takes out of that room, which `placement` does not count.
fn pool_takes(heap: &HeapCap, placement: &Placement, room: u64, beside: u64) -> u64 {
    let Some((_, pool)) = heap.pool else { return 0 };
    let experts: u64 = placement.devices.iter().map(|d| d.experts).sum();
    let room = room.saturating_sub(beside);
    pooled_device(pool.device(), room, experts, placement.devices.len())
}

/// Per device, what the trial placement of a context's plan leaves for slots, keys and pages, not
/// cut to what the experts can fill: its room and its own `pages` pages of `page_bytes` each.
fn rooms_of(placement: &Placement, page_bytes: impl Iterator<Item = u64>, pages: u64) -> Vec<u64> {
    placement.devices.iter().zip(page_bytes).map(|(d, page)| d.room + page * pages).collect()
}

/// The cap of the devices' host heap once the model is placed: what the pool leaves after what
/// the placement takes there and the image tower's `tower` bytes, which the model books when it
/// is opened; the spare room of the device goes to the host ([`pool_takes`]).
fn final_heap(heap: Option<HeapCap>, placement: &Placement, tower: u64) -> Option<HeapCap> {
    heap.map(|h| h.planned(pool_takes(&h, placement, placement.devices[0].room, tower)))
}

/// The RAM for the K and V of a model whose K and V lie in RAM, for the context's plan
/// ([`plan::KvRam::new`], the same for every pipeline): what the engine may lock
/// ([`super::ram::lockable`], under the devices' host heap `heap` on Vulkan) beside the prompt
/// cache's floor of checkpoints of recurrent state ([`ares_runtime::floor_places`]), and the tier
/// of experts
/// as the store books it ([`tier_want`]: its want and its floor) when device `d` has `rooms[d]`
/// bytes for slots and keys, of which the indexer's keys of `context` tokens and the K and V of
/// the near pages (`parts`) are taken out; the MTP block of `mtp` counts as the store counts it.
/// `per_page` is what a page's K and V take in RAM. On a pool `later` bytes stay with the device:
/// what it takes that the trial's `placement` does not hold.
#[allow(clippy::too_many_arguments)]
fn kv_ram(
    (options, heap, later): (&LoadOptions, Option<&HeapCap>, u64),
    gguf: &Gguf,
    (mtp, copies): (Option<&Gguf>, &ModelCopies),
    placement: &Placement,
    (rooms, parts): (&[u64], &[(u64, u64)]),
    (context, near): (u32, u32),
    per_page: u64,
    parallel: u32,
) -> Result<plan::KvRam, LoadError> {
    let pages = plan::pool_pages(context, parallel);
    let near_pages = near.clamp(1, pages.max(1));
    let near = u64::from(near_pages);
    let room: Vec<u64> = rooms
        .iter()
        .zip(parts)
        .map(|(room, (kv, keys))| {
            room.saturating_sub(keys.saturating_mul(u64::from(pages)) + kv.saturating_mul(near))
        })
        .collect();
    let tier = tier_want(gguf, mtp, copies, placement, &room).map_err(model_error)?;
    let checkpoint =
        placement.devices.iter().map(|d| d.state).sum::<u64>() / u64::from(parallel.max(1));
    let room_for_slots = room.first().copied().unwrap_or(0);
    let planned = heap.map(|h| h.planned(pool_takes(h, placement, room_for_slots, later)));
    // K and V stay in memory the devices reach; the tier of experts goes on past the cap, but on a
    // pool, whose RAM is the device's too.
    let (lockable, from) = super::ram::lockable(options.ram, planned.as_ref());
    let ordinary = match planned.is_some_and(|heap| heap.pool.is_some()) {
        true => 0,
        false => super::ram::lockable(options.ram, None).0.saturating_sub(lockable),
    };
    Ok(plan::KvRam::new(
        (lockable, from),
        super::ram::checkpoints_kept(
            checkpoint,
            parallel,
            options.cache.is_some(),
            planned.as_ref(),
        ),
        (tier.want, tier.floor),
        per_page,
    )
    .with_near(near_pages)
    .with_ordinary(ordinary))
}

/// What a load of a model would come to on devices that are not open.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Outlook {
    /// The bytes of expert slots on each device that keep experts, and of all experts of the model.
    pub(crate) slots: Vec<u64>,
    pub(crate) experts: u64,
    /// The bytes of one expert.
    pub(crate) expert: u64,
    /// The context the plan gives, for all sequences together, and what its K and V take of the
    /// RAM at their most (0 where `--ram` is not named: the outlook knows no RAM then).
    pub(crate) context: u32,
    pub(crate) kv_ram: u64,
}

/// What a load with `options` would do with the model of `gguf` on `devices` (CUDA devices, of
/// which two can write each other's memory or not: `peers`), by the same placement and the same
/// rule for the context, with `drafter_bytes` for the drafters, whose DFlash drafter reads
/// `dflash_layers`, and the layers where `--split layer --shares` puts them. Nothing is measured:
/// where a load measures how two devices share the layers or where a split by layers puts its
/// bounds, a nominal choice stands in.
pub(super) fn outlook(
    gguf: &Gguf,
    options: &LoadOptions,
    devices: &[DeviceFacts],
    peers: bool,
    drafter_bytes: u64,
    dflash_layers: &[u32],
    backend: Backend,
) -> Result<Outlook, LoadError> {
    let failed = |e: OpenError| match e.is_no_room() {
        true => LoadError::NoRoom(e.to_string()),
        false => LoadError::Model(e.to_string()),
    };
    // On Vulkan as a load there: a range of layers on each device (no device reaches
    // another's memory); steps of at most `MAX_ROWS` rows; K and V beyond the near pages in
    // page-locked RAM, as on CUDA.
    let vulkan = backend == Backend::Vulkan;
    if backend != Backend::Cuda && options.split == Some(SplitKind::Tensor) {
        return Err(refuse(format!(
            "--split tensor: a mixture's tensor split is not built on {}",
            backend.name()
        )));
    }
    let peers = peers && backend == Backend::Cuda;
    let config = planned(gguf)?;
    let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL).min(MAX_ROWS);
    let model_context = config.n_ctx as u32;
    // The longest sequence, as the load serves it (YaRN past the trained context, #344), without
    // the load's lines: an outlook estimates and says nothing of the rotation.
    let (file, scalable) = (config.attention.rope.yarn, config.rotates_whole_context());
    let longest_request = super::served_context(options, model_context, file, scalable);
    let memory: Vec<DeviceMemory> = devices
        .iter()
        .map(|device| {
            DeviceMemory::cuda(device.room.saturating_sub(VRAM_HEADROOM), device.multiprocessors)
        })
        .collect();
    let sms: Vec<u32> = devices.iter().map(|device| device.multiprocessors).collect();
    // The device of the most bandwidth (the first of equals).
    let faster = (0..devices.len())
        .fold(0, |b, d| if devices[d].bandwidth > devices[b].bandwidth { d } else { b });
    let window_rows = if drafter_bytes > 0 { MAX_ROWS } else { 0 };
    let base = Options {
        kv: options.kv.unwrap_or((CacheFormat::Q8, CacheFormat::Q8)),
        keys: plan::SERVED_KEYS,
        logit_rows: window_rows.max(parallel),
        window_rows,
        max_slots: parallel,
        drafter_bytes,
        trees: plan::SERVED_TREES,
        dflash_layers: if drafter_bytes > 0 {
            dflash_layers.iter().map(|layer| *layer as usize).collect()
        } else {
            Vec::new()
        },
        ..Options::default()
    };
    let total: Vec<(u64, u64)> = devices
        .iter()
        .map(|device| {
            let limit = match vulkan {
                true => ares_gpu::vulkan_vram_limit(device.ordinal),
                false => ares_cuda::vram::vram_limit(device.ordinal),
            };
            let total = memory_of(device.total, limit);
            (total, device.largest_buffer)
        })
        .collect();
    let default_rows = match vulkan {
        true => MAX_ROWS,
        false => step_rows_for(&config, &total, &base).map_err(failed)?,
    };
    // Above what the devices would give, --ubatch-size asks for the width of the
    // micro-batches a prompt read alone runs in, whose scratch the expert slots lend for
    // the pass (#409): the parts keep their own rows, the device default. Below a load
    // without the flag, --ubatch-size still sizes the scratch they keep.
    let rows = match options.ubatch {
        Some(rows) if !vulkan && rows > default_rows => default_rows,
        Some(rows) => rows,
        None => default_rows,
    };
    let base = Options { max_rows: rows, own_rows: rows, ..base };
    // `--split layer --shares` places the layers as a load does.
    let bounds = shares_bounds(options, config.n_layer(), devices.len())?;
    let place = |opts: &Options| {
        // Two devices share every layer by default where they reach each other's memory, and
        // through host memory, or more devices, where `--split tensor` asks for it.
        let route = if peers { ares_cuda::Route::Peer } else { ares_cuda::Route::Host };
        let shared = match options.split {
            Some(SplitKind::Layer) => None,
            Some(SplitKind::Tensor) => Some(route),
            _ => peers.then_some(route).filter(|_| devices.len() == 2),
        };
        place_for(gguf, &config, opts, &memory, shared, bounds.as_deref(), faster).map_err(failed)
    };

    let trial_tokens = TRIAL_CONTEXT.min(model_context);
    let trial_pages = plan::pool_pages(trial_tokens, parallel);
    let trial = Options { cells: trial_tokens, pool_pages: trial_pages, ..base.clone() };
    let placement = place(&trial)?;
    let parts = page_parts_for(&config, &sms, &trial, &placement).map_err(failed)?;
    let slots: Vec<u64> = placement
        .devices
        .iter()
        .zip(&parts)
        .map(|(device, (kv, keys))| device.slots + (kv + keys) * u64::from(trial_pages))
        .collect();
    let pages = parts.iter().map(|(kv, keys)| kv + keys);
    let rooms = rooms_of(&placement, pages, u64::from(trial_pages));
    let floors = slot_floors(&config, &placement);
    let share = if options.context.is_some() { 1 } else { plan::KEYS_SHARE };
    let fit = plan::key_pages(&slots, &floors, &parts, share);
    let wish = plan::default_wish(model_context, config.default_context, options.parallel);
    // Without a limit named the outlook knows no RAM of the machine it describes: the keys in
    // VRAM alone bound its context.
    let ram = options.ram.map(|_| {
        let per_page = parts.iter().map(|(kv, _)| kv).sum();
        let context = options.context.unwrap_or(wish.tokens);
        // The drafters' files are not open here: the MTP block's experts count in
        // `drafter_bytes` alone.
        // The outlook measures nothing: page 0 alone is near, the most slots a load can have.
        let near = (context, 1);
        kv_ram(
            (options, None, 0),
            gguf,
            (None, &ModelCopies::default()),
            &placement,
            (&rooms, &parts),
            near,
            per_page,
            parallel,
        )
    });
    let ram = ram.transpose()?;
    let context = plan::ContextPlan::new(options.context, wish, fit, parallel, ram);
    let all = plan::pool_pages(context.context(), parallel);
    if options.context.is_some_and(|_| fit < all) || context.too_short().is_some() {
        return Err(LoadError::NoRoom(
            "the devices have no room for the indexer's keys next to the experts' slots".to_owned(),
        ));
    }
    // K and V are required memory: a context whose K and V the RAM cannot hold beside the tier's
    // floor is one on paper (the owner on #187, 2026-12-06).
    if let Some(Err(why)) = context.ram_verdict(parallel) {
        return Err(LoadError::NoRoom(why));
    }
    let kv_ram = ram.map_or(0, |ram| ram.bytes(all));
    let near = 1.min(all);
    let opts = Options {
        cells: context.context().min(longest_request),
        pool_pages: all,
        near_pages: (near < all).then_some(near),
        ..base
    };
    let placement = place(&opts)?;
    let experts: u64 = placement.devices.iter().map(|device| device.experts).sum();
    let expert = experts / (config.n_moe() * config.experts().count).max(1) as u64;
    // What a step uploads its misses through is taken out of the slots, as the store plans it
    // (`plan_transit` in `ares-model`): half of the experts of a layer that have no slot, at least
    // two rows' picks, at most an eighth of the slots.
    let slots = || placement.devices.iter().map(|device| device.slots);
    let outside = 1.0 - (slots().sum::<u64>() as f64 / experts.max(1) as f64).min(1.0);
    let sharing = if placement.tensor.is_some() { 2.0 } else { 1.0 };
    let batch = (config.experts().count as f64 / sharing * outside / 2.0).ceil() as u64;
    let transit = batch.max(2 * config.experts().used as u64) * expert;
    Ok(Outlook {
        slots: slots().map(|bytes| bytes - transit.min(bytes / 8)).collect(),
        experts,
        expert,
        context: context.context(),
        kv_ram,
    })
}

/// What the MTP block keeps on the device with the head besides its dense tensors: its pools
/// and its buffers (its experts are in the tiers, the rows of the embedding table it reads in
/// page-locked RAM).
pub(super) fn drafter_rows(gguf: &Gguf) -> u64 {
    drafter_bytes(Some(gguf), None) - architectures::block_bytes_but_experts(gguf)
}

/// Refuses what `options` ask of the model of `gguf` that no load would do, before a device is
/// touched and before the file is there; with a drafter that is not there either when one is
/// `promised`.
pub(super) fn check(gguf: &Gguf, options: &LoadOptions, promised: bool) -> Result<(), LoadError> {
    let config = planned(gguf)?;
    // A table of the experts is kept for a model file by its own data, which is not there yet.
    let prune = options.expert_prune.filter(|prune| prune.rule != ares_cuda::PruneRule::Similar);
    let options = LoadOptions { expert_prune: prune, ..options.clone() };
    Asked::read(gguf, &config, &options, promised).map(drop)
}

/// What the load measured of the bounds of a split by layers, when it measured them
/// (`roles.rs`): the splits it timed with the time of a step of the model's rows, those that
/// do not fit, the one it kept, and where the measurement is kept for the next load.
fn log_layer_bounds(placement: &Placement) {
    let Some(trial) = &placement.layers else { return };
    let words =
        |bounds: &[usize]| bounds.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("/");
    let kept = words(&trial.bounds);
    match &trial.memory {
        RoleMemory::Remembered(path) => {
            tracing::info!(
                "plan: the bounds of the split by layers {kept}, measured before ({})",
                path.display()
            );
        }
        memory => {
            let timed: Vec<String> = trial
                .times
                .iter()
                .map(|(bounds, time)| {
                    let ms = time.wide.unwrap_or(time.decode).as_secs_f64() * 1e3;
                    format!("{}: {ms:.1} ms", words(bounds))
                })
                .collect();
            let refused: String = trial
                .refused
                .iter()
                .map(|(bounds, why)| format!("; {} does not fit: {why}", words(bounds)))
                .collect();
            tracing::info!(
                "plan: the bounds of the split by layers {kept}, measured now in {:.1} s ({}): \
                 a step of the model's rows takes {}{refused}",
                trial.took.as_secs_f64(),
                match memory {
                    RoleMemory::Written(path) => format!("kept in {}", path.display()),
                    RoleMemory::NotWritten(why) => format!("not kept: {why}"),
                    _ => "not kept".to_owned(),
                },
                timed.join(", ")
            );
        }
    }
}

/// The bounds of the split by layers `--split layer --shares` names (#413): each of the
/// `devices` devices its share of the `layers` layers. `None` without both.
fn shares_bounds(
    options: &LoadOptions,
    layers: usize,
    devices: usize,
) -> Result<Option<Vec<usize>>, LoadError> {
    let Some(shares) = options.shares.as_ref().filter(|_| options.split == Some(SplitKind::Layer))
    else {
        return Ok(None);
    };
    layer_bounds(layers, devices, shares).map(Some).ok_or_else(|| {
        refuse(format!(
            "--shares: name one positive share per device ({devices} devices), each with a layer \
             of the {layers}"
        ))
    })
}

/// The plan's line of the split: where the layers go.
fn log_split(held: &[Held], placement: &Placement, why_split: &str) {
    tracing::info!(
        event = "load_plan",
        split = if placement.tensor.is_some() { "tensor" } else { "layer" },
        devices = %ordinals(held),
        "plan: {} ({why_split})",
        match &placement.tensor {
            Some(tensor) => format!(
                "{} devices on every layer: device {} holds the streams and runs the mixers, \
                 every other {}",
                held.len(),
                held[tensor.mixer].device.ordinal(),
                match (tensor.choice.core_share >= 1.0, tensor.choice.shared_on_mixer) {
                    (true, true) => "holds and computes the experts it owns, nothing else",
                    (true, false) => "computes the shared experts and the experts it owns",
                    (false, true) => {
                        "computes its share of every layer's recurrent heads and the experts it \
                         owns"
                    }
                    (false, false) => {
                        "computes its share of every layer's recurrent heads, the shared experts \
                         and the experts it owns"
                    }
                }
            ),
            None if held.len() == 1 => format!("all layers on device {}", ordinals(held)),
            None => join(
                placement.devices.iter().zip(held).map(|(plan, h)| {
                    format!(
                        "layers {}..{} on device {}",
                        plan.layers.start,
                        plan.layers.end,
                        h.device.ordinal()
                    )
                }),
                ", ",
            ),
        }
    );
    if let Some(tensor) = &placement.tensor {
        let devices: Vec<u32> = held.iter().map(|h| h.device.ordinal()).collect();
        let share = tensor.choice.core_share;
        if let Some(line) = mixer_reads_choice(&tensor.reads, tensor.mixer, &devices, share) {
            tracing::info!("plan: {line}");
        }
    }
}

/// What the load measured of the devices that share every layer and what it chose by it: the
/// time of a read of a stream mixer on each (`devices`: their ordinals), the mixer (`mixer`,
/// an index into both) and by how much it is the fastest, or how much slower it is where it
/// was given, and the mixer's share of the recurrent heads (`core_share`), which follows the
/// times. `None` where nothing was measured.
fn mixer_reads_choice(
    reads: &[std::time::Duration],
    mixer: usize,
    devices: &[u32],
    core_share: f64,
) -> Option<String> {
    if reads.len() != devices.len() || mixer >= reads.len() {
        return None;
    }
    let us = |d: usize| reads[d].as_secs_f64() * 1e6;
    let times =
        join((0..reads.len()).map(|d| format!("device {} {:.1} us", devices[d], us(d))), ", ");
    let others = (0..reads.len()).filter(|d| *d != mixer);
    let next = others.min_by(|a, b| reads[*a].cmp(&reads[*b]))?;
    let margin = |slow: usize, fast: usize| format!("{:.1} us", us(slow) - us(fast));
    let choice = if reads[mixer] <= reads[next] {
        format!("device {} mixes, the fastest by {}", devices[mixer], margin(next, mixer))
    } else {
        format!(
            "device {} mixes as given, {} slower than device {}",
            devices[mixer],
            margin(mixer, next),
            devices[next]
        )
    };
    let heads = if core_share < 1.0 {
        format!(" and computes {:.0} % of every layer's recurrent heads", 100.0 * core_share)
    } else {
        String::new()
    };
    Some(format!(
        "a read of a stream mixer at load, the fastest of {READ_ROUNDS} rounds: {times}; \
         {choice}{heads}"
    ))
}

/// The plan's line of what one device takes, of the `room` a plan may take there, with K and V of
/// `kv_per_1000` bytes for 1000 tokens.
fn log_estimate(device: u32, plan: &DevicePlan, kv_per_1000: u64, room: u64) {
    tracing::info!(
        event = "load_estimate",
        device,
        weight_bytes = plan.weights,
        state_bytes = plan.state,
        kv_bytes_per_1000_tokens = kv_per_1000,
        step_bytes = plan.step,
        expert_slot_bytes = plan.slots,
        expert_bytes = plan.experts,
        room_bytes = room,
        "estimate, device {device}: dense weights {}, recurrent state {}, K and V {} per 1000 \
         tokens, step buffers {}; room for expert slots {}, {:.1} % of the {} of experts it owns; \
         of the {} a plan may take",
        Bytes(plan.weights),
        Bytes(plan.state),
        Bytes(kv_per_1000),
        Bytes(plan.step),
        Bytes(plan.slots),
        100.0 * plan.slot_share(),
        Bytes(plan.experts),
        Bytes(room),
    );
}

/// The plan's line of the formats of K and V and of the drafters.
fn log_drafting(asked: &Asked, architecture: Option<&Architecture>, draft: Option<&Held>) {
    super::log_formats(asked.kv);
    let window = asked.window;
    let on = match draft {
        Some(h) => format!("on {}, a device of its own", h.name()),
        None => "on the device that holds the output head".to_owned(),
    };
    tracing::info!(
        event = "load_formats",
        k_format = plan::format_name(asked.kv.0),
        v_format = plan::format_name(asked.kv.1),
        indexer_key_format = plan::key_format_name(plan::SERVED_KEYS),
        "plan: K in {}, V in {}, the indexer's pooled keys in {}; {}",
        plan::format_name(asked.kv.0),
        plan::format_name(asked.kv.1),
        plan::key_format_name(plan::SERVED_KEYS),
        match (&asked.mtp, &asked.dflash) {
            (None, None) => no_speculation(architecture),
            (block, dflash) => format!(
                "{}{}{} draft{}, {on}: windows of up to {window} rows a sequence, {MAX_ROWS} \
                 rows a step, as long as they pay; the n-gram drafter joins",
                block
                    .as_ref()
                    .map(|(path, _)| format!("the model's MTP block ({})", path.display()))
                    .unwrap_or_default(),
                if block.is_some() && dflash.is_some() { " and " } else { "" },
                dflash
                    .as_ref()
                    .map(|f| {
                        let path = f.gguf.path(0).display();
                        match &asked.dflash_tap {
                            Some(tap) => format!("the DFlash drafter ({path}, tap {tap})"),
                            None => format!("the DFlash drafter ({path})"),
                        }
                    })
                    .unwrap_or_default(),
                if block.is_some() && dflash.is_some() { "" } else { "s" },
            ),
        },
    );
}

/// Why a model of `architecture` drafts with nothing: it could with its MTP block, or Ares has none
/// of its architecture.
fn no_speculation(architecture: Option<&Architecture>) -> String {
    let why = match architecture.filter(|architecture| architecture.block.is_none()) {
        Some(architecture) => architecture.described_block(),
        None => "the model drafts with its MTP block (--drafters mtp)".to_owned(),
    };
    format!("no speculation: {why}, and earlier text alone is not a drafter")
}

/// Says what a prompt read alone takes once the parts are open: the rows the
/// expert slots lend for, which the model knows then, against the rows
/// planned (`own_rows` in the parts' own memory, `max_rows` on lent VRAM,
/// `pass_rows` of a pass, 0 for none). Nothing when it is what the plan's
/// line said.
fn log_steps_taken<B: MixtureGpu>(
    model: &Mixture<B>,
    own_rows: u32,
    max_rows: u32,
    pass_rows: u32,
) {
    let planned = if pass_rows > own_rows { pass_rows } else { max_rows };
    if model.max_rows() == planned {
        return;
    }
    if model.max_rows() > own_rows && pass_rows > own_rows {
        tracing::info!(
            "a prompt read alone runs layer by layer in steps of up to {} rows, kept on VRAM \
             the expert slots lend",
            model.max_rows()
        );
    } else if pass_rows > own_rows {
        tracing::warn!(
            "the expert slots cannot lend for a prompt read layer by layer: a prompt read \
             alone takes steps of {own_rows} rows"
        );
    } else if model.max_rows() > own_rows {
        tracing::info!(
            "a prompt read alone takes steps of up to {} rows on VRAM the expert slots lend",
            model.max_rows()
        );
    } else if max_rows > own_rows {
        tracing::warn!(
            "the expert slots cannot lend the scratch of a step wider than {own_rows} rows: a \
             prompt read alone takes steps of {own_rows} rows"
        );
    }
}

/// The line of what device `device` took (`taken`, `free` left) by its part's report, for
/// `parallel` sequences: `state_bytes` is the state of all of them, as a dense model's line
/// has it (a mixture's state is all recurrent).
fn log_device_loaded(device: u32, report: &PartReport, parallel: u32, taken: u64, free: u64) {
    crate::progress::fact(
        &format!("Device {device}"),
        format_args!(
            "holds weights {}, experts {}; {} taken, {} free",
            Bytes(report.weights),
            Bytes(report.slots),
            Bytes(taken),
            Bytes(free)
        ),
    );
    tracing::info!(
        event = "device_loaded",
        device,
        weight_bytes = report.weights,
        upload_ms = u64::try_from(report.upload.as_millis()).unwrap_or(u64::MAX),
        expert_slots = report.n_slots,
        expert_slot_bytes = report.slots,
        state_bytes = report.state_per_slot * u64::from(parallel),
        taken_bytes = taken,
        free_bytes = free,
        "device {} ({}): {:?} of layers {:?}, dense weights {} in {:.1} s, {} slots for experts \
         in {}, recurrent state {} per sequence, K and V {} per 1000 tokens, step buffers {}; \
         taken {}, free {}",
        device,
        report.device,
        report.role,
        report.layers,
        Bytes(report.weights),
        report.upload.as_secs_f64(),
        report.n_slots,
        Bytes(report.slots),
        Bytes(report.state_per_slot),
        Bytes(report.kv_per_1000),
        Bytes(report.scratch),
        Bytes(taken),
        Bytes(free),
    );
}

/// What the load of the DFlash drafter measured, under the device it was measured on: the
/// drafter's own (`away`), or `beside`, the one with the head.
fn log_drafter_layouts(beside: u32, away: Option<&AwayReport>, load: &LayoutLoad) {
    let device = away.map_or(beside, |a| a.ordinal);
    tracing::info!("device {device}: {}", dflash_layouts_line(load));
}

/// What each device took, by the parts' reports and the device's own, the
/// slots of experts and the MTP block; starts the threads that log, while
/// the model is served, what its reads and its MTP block do.
fn log_taken<B: MixtureGpu>(
    model: &Arc<Mixture<B>>,
    config: &Shape,
    held: &[Held],
    parallel: u32,
    asked_ram: Option<u64>,
) -> Result<(), LoadError> {
    for (h, report) in held.iter().zip(model.reports()) {
        let free = h.device.mem_info()?.free;
        let taken = h.free.saturating_sub(free);
        log_device_loaded(h.device.ordinal(), &report, parallel, taken, free);
        if !report.layer_slots.is_empty() {
            // The split the store planned (`Tier::plan`: by the usage profile's heat, value per
            // byte where a pool's slots cost the same upload), not the plan's model of it.
            tracing::info!(
                "device {}: the expert store's VRAM slots per layer, layers {} on: [{}]",
                h.device.ordinal(),
                report.layers.start,
                join(report.layer_slots.iter().map(|n| n.to_string()), " "),
            );
        }
        tracing::info!(
            "device {}: {}",
            h.device.ordinal(),
            products_line(report.full_rate, true, None, &report.paths, &[])
        );
        if let Some(line) = experts_line(&report.experts) {
            tracing::info!("device {}: {line}", h.device.ordinal());
        }
        if let Some(line) = expert_rows_line(&report.expert_rows) {
            tracing::info!("device {}: {line}", h.device.ordinal());
        }
        if let Some(line) = mixer_reads_line(&report.mixer_reads) {
            tracing::info!("device {}: {line}", h.device.ordinal());
        }
        if let Some(load) = &report.dflash {
            log_drafter_layouts(h.device.ordinal(), model.away_report().as_ref(), load);
        }
        if let Some(note) = &report.tower_attention {
            tracing::info!("device {}: the image tower: {note}", h.device.ordinal());
        }
        tracing::info!(
            "device {}: the ledger holds {} in {} reservations when the part is open: {}",
            h.device.ordinal(),
            Bytes(report.ledger.iter().map(|(_, bytes)| bytes).sum()),
            report.ledger.len(),
            join(
                report.ledger.iter().map(|(name, bytes)| format!("{name} {}", Bytes(*bytes))),
                "; "
            ),
        );
    }
    if let Some((vram, ram_slots, ram_bytes)) = model.expert_slots() {
        let all = config.n_moe() * config.experts().count;
        let ordinary = model.ordinary_slots().filter(|(slots, _)| *slots > 0);
        let beyond = ordinary.map_or(String::new(), |(slots, bytes)| {
            format!(", {slots} of them in {} the devices do not reach", Bytes(bytes))
        });
        tracing::info!(
            "experts: {all} in the file; {vram} slots in VRAM ({:.1} %), {ram_slots} in the RAM \
             tier of {} now ({:.1} %){beyond}; the slots fill from what the routers pick",
            100.0 * vram as f64 / all as f64,
            Bytes(ram_bytes),
            100.0 * ram_slots as f64 / all as f64,
        );
        if let Some((_, bytes)) = ordinary {
            log_unlocked(bytes);
        }
        let outside = all.saturating_sub(vram + ram_slots);
        crate::progress::fact(
            "Experts",
            format_args!(
                "{all} in the file: {vram} fit in VRAM, {ram_slots} in RAM ({}{beyond}){}",
                Bytes(ram_bytes),
                match outside {
                    0 if vram + ram_slots > all => ", some of them in both".to_owned(),
                    0 => String::new(),
                    more => format!(", {more} are read from the drive when they are needed"),
                }
            ),
        );
        log_on_the_drive(outside, ram_slots, ram_bytes, asked_ram);
    }
    watch_reads(Arc::downgrade(model));
    if let Some(report) = model.mtp_report() {
        watch_drafts(Arc::downgrade(model));
        let (vram, ram_slots) = model.mtp_slots().unwrap_or((0, 0));
        tracing::info!(
            "MTP block, on device {}: dense weights {}, K, V and keys {}, buffers {} (it \
             follows the model in launches of up to {} rows); its {} experts share the tiers: \
             {vram} slots in VRAM, {ram_slots} in RAM",
            held[report.index].device.ordinal(),
            Bytes(report.weights),
            Bytes(report.pools),
            Bytes(report.buffers),
            report.key_rows,
            config.experts().count,
        );
    }
    Ok(())
}

/// Says whether the kernel may write to swap what of the tier lies in ordinary RAM (`bytes`): the
/// server may not lock it, and the machine has swap.
fn log_unlocked(bytes: u64) {
    match ares_runtime::unlocked_bytes() {
        0 => tracing::info!(
            "experts: the {} of the tier that the devices do not reach are locked in RAM (mlock)",
            Bytes(bytes)
        ),
        open if ares_runtime::Meminfo::has_swap() => tracing::warn!(
            "experts: the system may write {} of the tier to swap, where a step would wait for \
             them: the server may not lock that much RAM. Raise its limit (LimitMEMLOCK=infinity \
             in the systemd unit, ulimit -l unlimited, --ulimit memlock=-1 for a container) or \
             turn swap off",
            Bytes(open)
        ),
        open => tracing::info!(
            "experts: {} of the tier are ordinary RAM the server may not lock; the machine has no \
             swap to write them to",
            Bytes(open)
        ),
    }
}

/// Says what of the experts no tier holds, so that a step reads it from the
/// drive whenever it picks it (`outside` experts, at least: the RAM tier may
/// hold copies of experts VRAM holds), and, when `--ram` keeps the tier from
/// the memory the machine has available, what a larger limit would hold.
/// `--ram` stays the upper limit; this only says what it costs.
fn log_on_the_drive(outside: usize, ram_slots: usize, ram_bytes: u64, asked_ram: Option<u64>) {
    use ares_runtime::MemorySource;
    if outside == 0 || ram_slots == 0 {
        return;
    }
    let more = outside as u64 * (ram_bytes / ram_slots as u64);
    let available = ares_runtime::Meminfo.available().unwrap_or(0);
    match asked_ram {
        Some(limit) if available > more => tracing::warn!(
            "experts: {outside} ({}) are in no tier and are read from the drive whenever a step \
             picks them; --ram {} leaves them there while the machine has {} available beside \
             the engine: --ram {}G would hold every expert in RAM (the tier still gives memory \
             back when other programs need it)",
            Bytes(more),
            Bytes(limit),
            Bytes(available),
            (limit + more).div_ceil(1 << 30),
        ),
        _ => tracing::info!(
            "experts: {outside} ({}) are in no tier and are read from the drive whenever a step \
             picks them; the machine has {} available beside the engine",
            Bytes(more),
            Bytes(available),
        ),
    }
}

/// What `--expert-prune` asks of the routers, with the table of similar
/// experts for the rule `similar`, which is kept beside the usage profile.
fn expert_prune(
    options: &LoadOptions,
    gguf: &Gguf,
    config: &Shape,
) -> Result<Option<PruneSetup>, LoadError> {
    let Some(asked) = options.expert_prune else { return Ok(None) };
    if asked.from_rank > config.experts().used as u32 {
        return Err(refuse(format!(
            "--expert-prune: rank {} of the {} picks of a row",
            asked.from_rank,
            config.experts().used
        )));
    }
    let prune = ares_cuda::Prune::new(asked.rule, asked.from_rank - 1);
    let near = if asked.rule == ares_cuda::PruneRule::Similar {
        let dir = profile_dir(options).ok_or_else(|| {
            refuse("--expert-prune similar: no directory for the table of similar experts")
        })?;
        let key = profile_key(gguf, config);
        let path = ExpertNeighbours::path(&key, &dir);
        let table = ExpertNeighbours::read(&dir, &key)
            .map_err(|e| refuse(format!("--expert-prune similar: {}: {e}", path.display())))?
            .ok_or_else(|| {
                refuse(format!(
                    "--expert-prune similar: there is no table of similar experts for this \
                     model file ({})",
                    path.display()
                ))
            })?;
        Some(Arc::new(table))
    } else {
        None
    };
    tracing::info!(
        "expert pruning: {:?} from the {}. pick of a row on, for experts only the SSD holds; \
         this changes the output",
        asked.rule,
        asked.from_rank
    );
    Ok(Some(PruneSetup { prune, near }))
}

/// Says what the trial of the workers' roles measured, when `placement` made one (every
/// device on every layer, or under `Spread::Trial` against the split by layers).
fn log_trial(placement: &Placement, held: &[Held]) {
    let Some(trial) = &placement.trial else { return };
    let ordinals = |devices: &mut dyn Iterator<Item = usize>| {
        join(devices.map(|d| held.get(d).map_or(d, |h| h.device.ordinal() as usize)), ", ")
    };
    let mixer = trial.times.iter().find_map(|t| t.choice.as_ref().map(|c| c.mixer));
    let workers = match mixer {
        Some(mixer) => ordinals(&mut (0..held.len()).filter(|d| *d != mixer)),
        None => ordinals(&mut (0..held.len())),
    };
    let role = |choice: Option<&TensorChoice>| match choice {
        None => "a range of layers each".to_owned(),
        Some(choice) if choice.core_share >= 1.0 && choice.shared_on_mixer => {
            "experts only".to_owned()
        }
        Some(choice) => {
            let shares = match choice.worker_shares.as_slice() {
                [] | [_] => String::new(),
                shares => format!(
                    " (between them {})",
                    join(shares.iter().map(|s| format!("{:.0} %", 100.0 * s)), " : ")
                ),
            };
            format!(
                "{:.0} % of the recurrent heads{shares}{}",
                100.0 * (1.0 - choice.core_share),
                if choice.shared_on_mixer { "" } else { " and the shared experts" }
            )
        }
    };
    let (when, kept_in) = match &trial.memory {
        RoleMemory::Remembered(path) => {
            (format!("remembered from {} (timed in", path.display()), String::new())
        }
        RoleMemory::Written(path) => {
            ("timed at load (in".to_owned(), format!("; remembered in {}", path.display()))
        }
        RoleMemory::NotWritten(why) => {
            ("timed at load (in".to_owned(), format!("; not remembered: {why}"))
        }
        RoleMemory::None => ("timed at load (in".to_owned(), String::new()),
    };
    tracing::info!(
        "plan: the role of device(s) {workers}, {when} {:.1} s: {}): {}; kept: {}{kept_in}",
        trial.took.as_secs_f64(),
        if trial.wide_rows > 0 {
            format!("a decode step and a step of {} rows each", trial.wide_rows)
        } else {
            "a decode step each".to_owned()
        },
        join(
            trial
                .times
                .iter()
                .map(|t| format!(
                    "{} {:.2} ms{}",
                    role(t.choice.as_ref()),
                    t.decode.as_secs_f64() * 1e3,
                    t.wide
                        .map_or(String::new(), |w| format!(" and {:.0} ms", w.as_secs_f64() * 1e3))
                ))
                .chain(
                    trial
                        .refused
                        .iter()
                        .map(|(c, why)| format!("{} refused: {why}", role(c.as_ref())))
                ),
            ", "
        ),
        role(trial.kept.as_ref()),
    );
}

/// The spread that places the model again as `placement` does: its split of
/// devices that share every layer, measured or given, or by layers where a trial chose it.
fn pinned(spread: Spread, placement: &Placement) -> Spread {
    match &placement.tensor {
        Some(tensor) => Spread::Tensor {
            mixer: Some(tensor.choice.mixer),
            core_share: Some(tensor.choice.core_share),
            shared_on_mixer: Some(tensor.choice.shared_on_mixer),
            worker_shares: Some(tensor.choice.worker_shares.clone()),
        },
        None if placement.trial.is_some() => Spread::Layers,
        None => spread,
    }
}

/// The split of devices that share every layer as a load measured it (or the split by layers,
/// where a trial that timed it chose it: `Spread::Trial`), kept in a file next to the prompt
/// cache's stores, by model file and for the devices it was measured on.
struct SavedSpread {
    /// `None`: by layers.
    choice: Option<TensorChoice>,
    file: PathBuf,
}

impl SavedSpread {
    /// The split kept for `model` on `devices`, if there is one for them.
    fn read<B: MixtureGpu>(dir: &Path, model: &Path, devices: &[B::Device]) -> Option<Self> {
        let file = split::file(dir, model);
        let kept = split::Kept::read(&file)?;
        Self::parse(&kept, devices.len(), &split::names::<B>(devices))
    }

    /// The split `kept` holds for `devices` devices whose names line is `devices_key`.
    fn parse(kept: &split::Kept, devices: usize, devices_key: &str) -> Option<Self> {
        let file = kept.file().to_path_buf();
        if devices < 2 || kept.value("devices")? != devices_key {
            return None;
        }
        if kept.value("split") == Some("layers") {
            return Some(Self { choice: None, file });
        }
        let damaged = |why: &str| {
            tracing::warn!(
                "the split kept in {} is damaged ({why}): the load measures it anew",
                file.display()
            );
        };
        let Some(mixer) = kept.value("mixer").and_then(|value| value.parse().ok()) else {
            damaged("the mixer is no device number");
            return None;
        };
        let Some(core_share) = kept.value("core_share").and_then(|value| value.parse().ok()) else {
            damaged("the core share is no number");
            return None;
        };
        let Some(shared_on_mixer) =
            kept.value("shared_on_mixer").and_then(|value| value.parse().ok())
        else {
            damaged("the shared-on-mixer flag is no boolean");
            return None;
        };
        let worker_shares = match kept.value("worker_shares") {
            None | Some("") => Vec::new(),
            Some(list) => {
                match list.split(',').map(|s| s.trim().parse().ok()).collect::<Option<_>>() {
                    Some(shares) => shares,
                    None => {
                        damaged("the worker shares are no numbers");
                        return None;
                    }
                }
            }
        };
        let choice = TensorChoice { mixer, core_share, shared_on_mixer, worker_shares };
        if !(choice.mixer < devices && (0.0..=1.0).contains(&choice.core_share)) {
            damaged("the mixer or the core share is outside the devices");
            return None;
        }
        Some(Self { choice: Some(choice), file })
    }

    /// Keeps `choice` (`None`: by layers) for `model` on `devices`.
    fn write<B: MixtureGpu>(
        dir: &Path,
        model: &Path,
        devices: &[B::Device],
        choice: Option<&TensorChoice>,
    ) {
        let file = split::file(dir, model);
        let text = match choice {
            None => format!("devices {}\nsplit layers\n", split::names::<B>(devices)),
            Some(choice) => {
                let worker_shares: Vec<String> =
                    choice.worker_shares.iter().map(|s| s.to_string()).collect();
                format!(
                    "devices {}\nmixer {}\ncore_share {}\nshared_on_mixer {}\nworker_shares \
                     {}\n",
                    split::names::<B>(devices),
                    choice.mixer,
                    choice.core_share,
                    choice.shared_on_mixer,
                    worker_shares.join(",")
                )
            }
        };
        split::write(&file, &text);
    }

    fn spread(&self) -> Spread {
        match &self.choice {
            None => Spread::Layers,
            Some(choice) => Spread::Tensor {
                mixer: Some(choice.mixer),
                core_share: Some(choice.core_share),
                shared_on_mixer: Some(choice.shared_on_mixer),
                worker_shares: Some(choice.worker_shares.clone()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_testing::temp::TempDir;

    /// #438: a load left to choose takes one device where several are open and one takes no host
    /// pages (AMD's Vulkan drivers), as the RAM tier of a mixture cannot be shared with it. A
    /// load that named a split or its devices keeps them, and is refused by name where they
    /// cannot be had.
    #[test]
    fn a_load_left_to_choose_takes_one_device_where_one_takes_no_host_pages() {
        let options = LoadOptions::new("m.gguf");
        assert!(one_device_for_ram_tier(&options, &[true, false]));
        assert!(one_device_for_ram_tier(&options, &[false, true]));
        assert!(one_device_for_ram_tier(&options, &[false, false, false]));
        assert!(!one_device_for_ram_tier(&options, &[true, true]), "both take host pages");
        assert!(!one_device_for_ram_tier(&options, &[false]), "one device already");
        assert!(!one_device_for_ram_tier(&options, &[]));
        let split = LoadOptions { split: Some(SplitKind::Layer), ..options.clone() };
        assert!(!one_device_for_ram_tier(&split, &[true, false]), "a split was asked for");
        let devices = LoadOptions { devices: Some(vec![0, 1]), ..options };
        assert!(!one_device_for_ram_tier(&devices, &[true, false]), "devices were named");
    }

    /// A program that reads the JSON log takes a mixture's recurrent state from a field, as a
    /// dense model's line has it: the state of all sequences (#310).
    #[test]
    fn a_mixtures_device_line_has_the_state_of_all_sequences_as_a_field() {
        const MIB: u64 = 1 << 20;
        let report = PartReport {
            index: 0,
            device: "a card".into(),
            role: ares_model::mixture::Role::Whole,
            layers: 0..40,
            weights: 2048 * MIB,
            slots: 8192 * MIB,
            n_slots: 3280,
            layer_slots: Vec::new(),
            state_per_slot: 63 * MIB,
            kv_per_1000: MIB,
            keys_per_1000: 0,
            scratch: 800 * MIB,
            reserved: 0,
            upload: std::time::Duration::from_millis(988),
            full_rate: false,
            paths: Vec::new(),
            experts: Vec::new(),
            expert_rows: Vec::new(),
            mixer_reads: Vec::new(),
            dflash: None,
            ledger: Vec::new(),
            tower_attention: None,
        };
        let lines =
            crate::load::json_lines(|| log_device_loaded(0, &report, 4, 13_000 * MIB, 1_200 * MIB));
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "device_loaded");
        assert_eq!(fields["device"], 0);
        assert_eq!(fields["state_bytes"], 4 * 63 * MIB);
        assert_eq!(fields["weight_bytes"], 2048 * MIB);
        assert_eq!(fields["upload_ms"], 988);
        assert_eq!(fields["expert_slots"], 3280);
        assert_eq!(fields["expert_slot_bytes"], 8192 * MIB);
        assert_eq!(fields["taken_bytes"], 13_000 * MIB);
        assert_eq!(fields["free_bytes"], 1_200 * MIB);
        // The text says the state of one sequence, as it did.
        let message = fields["message"].as_str().unwrap();
        assert!(message.contains("recurrent state 63.0 MiB per sequence"), "{message}");
    }

    /// A model without an MTP block is not told to draft with it.
    #[test]
    fn a_model_without_a_drafter_is_not_offered_one() {
        let of = |name| no_speculation(architectures::named(name));
        assert!(of("qwen4exp").contains("(--drafters mtp)"));
        assert!(of("nemochonk").contains("(--drafters mtp)"));
        let muse = of("muse-glimmer");
        assert!(muse.contains("has no MTP block") && !muse.contains("--drafters"), "{muse}");
    }

    /// What the drafter's load measured is told under the device it was measured on: the one with
    /// the head, or the drafter's own.
    #[test]
    fn a_mixtures_drafter_tells_its_layouts_under_its_device() {
        let load = LayoutLoad { matrices: 40, shapes: 7, ..LayoutLoad::default() };
        let away = AwayReport { ordinal: 1, taken: 1, room: 2 };
        let lines = crate::load::json_lines(|| {
            log_drafter_layouts(0, None, &load);
            log_drafter_layouts(0, Some(&away), &load);
        });
        let said: Vec<&str> =
            lines.iter().map(|l| l["fields"]["message"].as_str().unwrap()).collect();
        assert_eq!(said.len(), 2, "{said:?}");
        assert!(said[0].starts_with("device 0: DFlash drafter: 40 matrices"), "{said:?}");
        assert!(said[1].starts_with("device 1: DFlash drafter: 40 matrices"), "{said:?}");
    }

    /// The plan's line on a mixture's DFlash drafter names its tap and whether the file or the
    /// model chose it.
    #[test]
    fn a_mixtures_drafter_line_names_its_tap() {
        let dir = TempDir::new("mixture-drafter-tap");
        let path = dir.path().join("dflash.gguf");
        let file = crate::load::test_dflash_file(&path, None);
        let asked = Asked {
            copies: ModelCopies::default(),
            experts_file: (PathBuf::new(), 0),
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            parallel: 1,
            window: 4,
            mtp: None,
            dflash: Some(Arc::new(file)),
            dflash_tap: Some(ares_model::dflash::TapChoice {
                tap: ares_model::dflash::Tap::AttentionInput,
                source: ares_model::dflash::TapSource::Model,
            }),
            dflash_bytes: 0,
            vocabulary: None,
            prune: None,
            projector: None,
        };
        let lines = crate::load::json_lines(|| {
            log_drafting(&asked, architectures::named("qwen4exp"), None)
        });
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let message = line["fields"]["message"].as_str().unwrap();
        assert!(message.contains("dflash.gguf"), "{message}");
        assert!(message.contains("tap attn_input (from the model)"), "{message}");
    }

    /// A mixture's estimate and formats have each figure under its own name (#310): no two here are
    /// the same, so one in another's place shows.
    #[test]
    fn a_mixtures_estimate_and_formats_have_their_figures_as_fields() {
        const MIB: u64 = 1 << 20;
        let plan = DevicePlan {
            layers: 0..40,
            head: true,
            weights: 2400 * MIB,
            state: 252 * MIB,
            pools: 700 * MIB,
            step: 802 * MIB,
            slots: 8192 * MIB,
            room: 13_445 * MIB,
            experts: 32_768 * MIB,
        };
        let lines = crate::load::json_lines(|| log_estimate(1, &plan, 7 * MIB, 13_445 * MIB));
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "load_estimate");
        assert_eq!(fields["device"], 1);
        assert_eq!(fields["weight_bytes"], 2400 * MIB);
        assert_eq!(fields["state_bytes"], 252 * MIB);
        assert_eq!(fields["kv_bytes_per_1000_tokens"], 7 * MIB);
        assert_eq!(fields["step_bytes"], 802 * MIB);
        assert_eq!(fields["expert_slot_bytes"], 8192 * MIB);
        assert_eq!(fields["expert_bytes"], 32_768 * MIB);
        assert_eq!(fields["room_bytes"], 13_445 * MIB);
        assert_eq!(
            fields["message"],
            "estimate, device 1: dense weights 2.34 GiB, recurrent state 252.0 MiB, K and V 7.0 \
             MiB per 1000 tokens, step buffers 802.0 MiB; room for expert slots 8.00 GiB, 25.0 % \
             of the 32.00 GiB of experts it owns; of the 13.13 GiB a plan may take"
        );

        let asked = Asked {
            copies: ModelCopies::default(),
            experts_file: (PathBuf::new(), 0),
            kv: (CacheFormat::Q8, CacheFormat::Q5),
            parallel: 4,
            window: 8,
            mtp: None,
            dflash: None,
            dflash_tap: None,
            dflash_bytes: 0,
            vocabulary: None,
            prune: None,
            projector: None,
        };
        let lines = crate::load::json_lines(|| {
            log_drafting(&asked, architectures::named("qwen4exp"), None)
        });
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "load_formats");
        assert_eq!(fields["k_format"], "q8");
        assert_eq!(fields["v_format"], "q5");
        assert_eq!(fields["indexer_key_format"], "f16");
    }

    /// #363: the start log says how fast each device read a stream mixer and by how much the
    /// mixer won, so a start that mixed on the slower card shows why.
    #[test]
    fn the_log_names_the_mixers_read_times_and_its_margin() {
        let us = |us: u64| std::time::Duration::from_nanos(us * 100);
        let reads = [us(248), us(391)];
        assert_eq!(
            mixer_reads_choice(&reads, 0, &[0, 1], 1.0).as_deref(),
            Some(
                "a read of a stream mixer at load, the fastest of 9 rounds: device 0 24.8 us, \
                 device 1 39.1 us; device 0 mixes, the fastest by 14.3 us"
            )
        );
        assert_eq!(
            mixer_reads_choice(&reads, 1, &[0, 1], 0.4).as_deref(),
            Some(
                "a read of a stream mixer at load, the fastest of 9 rounds: device 0 24.8 us, \
                 device 1 39.1 us; device 1 mixes as given, 14.3 us slower than device 0 and \
                 computes 40 % of every layer's recurrent heads"
            )
        );
        // Three devices: the margin is to the next fastest.
        let three = [us(300), us(250), us(260)];
        let line = mixer_reads_choice(&three, 1, &[2, 0, 1], 1.0).unwrap();
        assert!(line.ends_with("device 0 mixes, the fastest by 1.0 us"), "{line}");
        // Nothing measured (a plan by numbers), or reads that are not one a device.
        assert_eq!(mixer_reads_choice(&[], 0, &[0, 1], 1.0), None);
        assert_eq!(mixer_reads_choice(&reads, 0, &[0], 1.0), None);
    }

    /// A mixture file with YaRN keys of its own (#344) keeps its own context as the context a
    /// load gives when `--context` names none, as the dense pipeline does: the scaling's reach
    /// bounds one sequence, not the pool (review of #475).
    #[test]
    fn a_files_own_yarn_does_not_raise_the_default_context() {
        use ares_model::qwen4exp::synthetic::{Shape, Synthetic, Types};
        // At sizes the kernels take, as the server's tests of the mixture make it.
        let small = Shape::small();
        let trained = small.n_ctx;
        let shape = Shape {
            n_embd: 256,
            mixer_rank: 32,
            n_head: 8,
            n_head_kv: 2,
            head_dim: 128,
            rope_dim: 64,
            rope_sections: [11, 11, 10, 0],
            rope_scaling: Some((4.0, trained)),
            indexer_heads: 3,
            indexer_dim: 128,
            n_k_heads: 2,
            n_v_heads: 4,
            state_size: 128,
            n_expert: 48,
            n_expert_used: 3,
            expert_ff: 64,
            shared_ff: 64,
            ngram: None,
            ..small
        };
        let model = Synthetic { shape, seed: 1, types: Types::Shipped, lazy_type: None };
        let dir = std::env::temp_dir().join(format!("ares-yarn-outlook-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        model.write(&path).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let card = DeviceFacts {
            ordinal: 0,
            room: 16 << 30,
            multiprocessors: 80,
            bandwidth: 7e11,
            rate_measured: false,
            total: 16 << 30,
            others: None,
            largest_buffer: u64::MAX,
        };
        let options = LoadOptions::new(path.to_str().unwrap());
        let found = outlook(&gguf, &options, &[card], false, 0, &[], Backend::Cuda);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(found.unwrap().context, trained as u32);
    }

    /// The 35B's default context is 262144 of its 1048576 tokens, a wish
    /// bounded by memory and the model's own; `--context` above and below it is
    /// exactly what was asked; `--parallel 8` grows it to 524288.
    #[test]
    fn a_mixtures_default_context_is_a_wish_bounded_by_memory_and_parallel() {
        use ares_model::qwen4exp::synthetic::{Shape, Synthetic};
        let dir = std::env::temp_dir().join(format!("ares-default-context-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Small indexer keys, so the keys of the default's pages fit beside
        // the made-up model's few expert slots.
        let keys = |n_ctx| Shape {
            n_ctx,
            indexer_dim: 64,
            block: 32,
            top_k: 64,
            ..Shape::small_kernels()
        };
        let made = Synthetic { shape: keys(1_048_576), ..Synthetic::small_kernels(1) };
        let path = dir.join("model.gguf");
        made.write(&path).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let card = DeviceFacts {
            ordinal: 0,
            room: 64 << 30,
            multiprocessors: 80,
            bandwidth: 7e11,
            rate_measured: false,
            total: 64 << 30,
            others: None,
            largest_buffer: u64::MAX,
        };
        let base = LoadOptions { ram: Some(64 << 30), ..LoadOptions::new(path.to_str().unwrap()) };
        let of = |options: &LoadOptions| {
            outlook(&gguf, options, std::slice::from_ref(&card), false, 0, &[], Backend::Cuda)
                .unwrap()
        };
        assert_eq!(of(&base).context, 262_144);
        for named in [524_288u32, 131_072] {
            let options = LoadOptions { context: Some(named), ..base.clone() };
            assert_eq!(of(&options).context, named);
        }
        let eight = of(&LoadOptions { parallel: Some(8), ..base.clone() });
        assert_eq!(eight.context, 524_288);
        // Memory holds less than the default: fewer tokens (from the share of
        // `--ram`), still at least the least a model is served with.
        let little = of(&LoadOptions { ram: Some(300 << 20), ..base.clone() });
        assert!(
            little.context < 262_144 && little.context >= plan::SINGLE_DEVICE_MIN_CONTEXT,
            "{}",
            little.context
        );
        // Flash-Next's files name context_length 262144 and keep the model's
        // own context (no default).
        let flash = Synthetic { shape: keys(262_144), ..Synthetic::small_kernels(1) };
        let flash_path = dir.join("flash.gguf");
        flash.write(&flash_path).unwrap();
        let flash_gguf = Gguf::open(&flash_path).unwrap();
        let flash_options = LoadOptions::new(flash_path.to_str().unwrap());
        let found = outlook(
            &flash_gguf,
            &flash_options,
            std::slice::from_ref(&card),
            false,
            0,
            &[],
            Backend::Cuda,
        )
        .unwrap();
        assert_eq!(found.context, 262_144);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `--ubatch-size` above the device default is the width of the micro-batches of a prompt
    /// read alone, which `--batch-size` bounds, and never below the parts' own rows (#409).
    #[test]
    fn micro_batches_are_no_wider_than_the_batch_size() {
        assert_eq!(micro_rows(8192, 512, None), 8192);
        assert_eq!(micro_rows(8192, 512, Some(32768)), 8192);
        assert_eq!(micro_rows(8192, 512, Some(4096)), 4096);
        assert_eq!(micro_rows(8192, 512, Some(512)), 512);
        assert_eq!(micro_rows(8192, 512, Some(64)), 512);
        assert_eq!(micro_rows(512, 512, Some(64)), 512);
    }

    /// Pages move only where a gain was measured: every expert in VRAM or RAM, and no copies of
    /// far blocks that serve the reads.
    #[test]
    fn pages_move_only_where_that_was_measured_to_gain() {
        let price = FarPrice { cell: 1e-7, read_cells: 2048, copy: 2e-4 };
        assert_eq!(price_to_move(price, 0, 1.0), Some(price));
        assert_eq!(price_to_move(price, 4096, 1.0), None);
        assert_eq!(price_to_move(price, 0, 0.52), None);
    }

    /// A plan on a shared pool gives the device its part less what its expert slots cannot fill,
    /// counting a tenth more of the experts for the rounding of slots; two devices give all.
    #[test]
    fn the_plan_gives_a_pool_only_what_the_slots_can_fill() {
        let part = 100 << 30;
        let room = 12 << 30;
        // Experts fill the room, with their tenth: all of the device's part is given.
        assert_eq!(pooled_device(part, room, room, 1), part);
        // Experts take a third of it: the rest is spare, out of the device's part.
        let experts = room / 3;
        let spare = room - (experts + experts / 10);
        assert_eq!(pooled_device(part, room, experts, 1), part - spare);
        // Two devices take no spare.
        assert_eq!(pooled_device(part, room, experts, 2), part);
    }

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_drive_is_priced_by_the_file_that_holds_the_experts() {
        use ares_gguf::GgufBuilder;
        let dir = std::env::temp_dir().join(format!("ares-server-experts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (first, second) =
            (dir.join("m-00001-of-00002.gguf"), dir.join("m-00002-of-00002.gguf"));
        let head = GgufBuilder::new().u16("split.count", 2);
        let head = head.tensor_f32("output.weight", &[64, 64], &[0.0; 4096]);
        let experts = head.tensor_f32("blk.0.ffn_up_exps.weight", &[4, 4, 4], &[0.0; 64]);
        std::fs::write(&first, experts.build()).unwrap();
        let more =
            GgufBuilder::new().tensor_f32("blk.1.ffn_up_exps.weight", &[8, 8, 8], &[0.0; 512]);
        std::fs::write(&second, more.build()).unwrap();
        let found = experts_file(&Gguf::open(&first).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(found, (second, 1));
    }

    /// `--model-copy`: a copy is found beside the model's name, one on the model's own drive is
    /// left out, none is made there either, and a place that is not there is refused with the
    /// option's name.
    #[test]
    fn copies_of_the_model_are_checked_and_those_on_its_own_drive_left_out() {
        use ares_model::qwen4exp::synthetic::Synthetic;
        let dir = std::env::temp_dir().join(format!("ares-server-copies-{}", std::process::id()));
        let (place, empty) = (dir.join("copy"), dir.join("empty"));
        std::fs::create_dir_all(&place).unwrap();
        std::fs::create_dir_all(&empty).unwrap();
        let path = dir.join("model.gguf");
        Synthetic::small(5).write(&path).unwrap();
        std::fs::copy(&path, place.join("model.gguf")).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let read = |places: &[&PathBuf]| {
            let model_copies = places.iter().map(|place| (*place).clone()).collect();
            let options = LoadOptions { model_copies, ..LoadOptions::new(&path) };
            Asked::read(&gguf, &config, &options, false)
        };
        let found = read(&[&place]).map(|asked| asked.copies);
        let refused = read(&[&place, &dir.join("gone")]).err().map(|e| e.to_string());
        let mut copies = found.unwrap();
        let of_part = copies.of_part(0).to_vec();
        use_copies(&gguf, &config, &mut copies).unwrap();
        // A directory without a copy is where Ares makes its own, but not on the model's drive.
        let mut own = read(&[&place, &empty]).unwrap().copies;
        use_copies(&gguf, &config, &mut own).unwrap();
        let left = std::fs::read_dir(&empty).unwrap().count();
        let wanted = read_while_it_runs(&gguf, &config);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(of_part, [place.join("model.gguf")]);
        assert!(copies.is_empty(), "both are on one drive");
        assert!(own.is_empty() && left == 0, "{left} files were made on the model's drive");
        let refused = refused.expect("a place that is not there is refused");
        assert!(refused.contains("--model-copy") && refused.contains("gone"), "{refused}");
        // What Ares copies: the experts and the n-gram table, whole, and nothing else.
        let bytes: u64 = wanted.iter().map(|(_, range)| range.end - range.start).sum();
        let of = |what: &str| -> u64 {
            gguf.tensors().iter().filter(|t| t.name.contains(what)).map(|t| t.size).sum()
        };
        assert_eq!(bytes, of("_exps.") + of(ares_model::pipeline::Lookup::TABLE));
        assert!(of("_exps.") > 0 && of(ares_model::pipeline::Lookup::TABLE) > 0);
    }

    /// A made-up mixture placed on one device with far more memory than its experts need: a pool
    /// of 42 GiB with 31.5 GiB for the device.
    fn roomy_mixture(
        name: &str,
    ) -> (std::path::PathBuf, Gguf, Shape, Placement, Vec<(u64, u64)>, u32) {
        use ares_model::qwen4exp::synthetic::Synthetic;
        let made = Synthetic::small_kernels(3);
        let path =
            std::env::temp_dir().join(format!("ares-server-{name}-{}.gguf", std::process::id()));
        made.write(&path).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        let parallel = DEFAULT_PARALLEL.min(MAX_ROWS);
        let trial = TRIAL_CONTEXT.min(config.n_ctx as u32);
        let trial_pages = plan::pool_pages(trial, parallel);
        let opts = Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            keys: plan::SERVED_KEYS,
            logit_rows: parallel,
            max_rows: MAX_ROWS,
            own_rows: MAX_ROWS,
            max_slots: parallel,
            cells: trial,
            pool_pages: trial_pages,
            ..Options::default()
        };
        let device = 42 * GIB - 42 * GIB / 4;
        let memory = [DeviceMemory::cuda(device.saturating_sub(VRAM_HEADROOM), 46)];
        let placement = place_for(&gguf, &config, &opts, &memory, None, None, 0).unwrap();
        let parts = page_parts_for(&config, &[46], &opts, &placement).unwrap();
        (path, gguf, config, placement, parts, trial_pages)
    }

    /// On a shared pool what a mixture's experts cannot fill of the device's part goes to the
    /// host (#207).
    #[test]
    fn a_pool_larger_than_the_model_leaves_the_host_the_rest() {
        let (path, gguf, config, placement, parts, trial_pages) = roomy_mixture("pool-room");
        let pool = crate::load::pool::Pool { bytes: 42 * GIB, host: 42 * GIB / 4 };
        let heap = HeapCap {
            ordinal: 0,
            heap: ares_vulkan::HeapState {
                index: 0,
                size: pool.bytes,
                budget: None,
                usage: None,
                device_local: true,
            },
            others: 0,
            kept: 0,
            cap: pool.left(gguf.file_size().min(pool.device())),
            pool: Some((0, pool)),
            beside: u64::MAX,
        };
        let planned = final_heap(Some(heap), &placement, 0).unwrap();
        // The tower's bytes on the device are not the host's.
        let beside = final_heap(Some(heap), &placement, GIB).unwrap();
        assert_eq!(planned.cap - beside.cap, GIB);
        let host_share = pool.bytes - pool.device();
        assert!(
            planned.cap > host_share + pool.device() / 2,
            "{} of {}, the host's share is {}",
            Bytes(planned.cap),
            Bytes(pool.bytes),
            Bytes(host_share)
        );
        let plan = &placement.devices[0];
        let taken = plan.weights + plan.state + plan.pools + plan.step + plan.experts;
        assert!(
            planned.cap + taken <= pool.bytes,
            "{} + {} > {}",
            Bytes(planned.cap),
            Bytes(taken),
            Bytes(pool.bytes)
        );
        // The context is planned on no more RAM than the final cap leaves, and what the device
        // takes later is not the host's; a wider step's growth is such a part.
        let options =
            LoadOptions { ram: Some(1 << 40), ..LoadOptions::new(path.to_str().unwrap()) };
        let pages = parts.iter().map(|(kv, keys)| kv + keys);
        let rooms = rooms_of(&placement, pages, u64::from(trial_pages));
        let rows = DEFAULT_PARALLEL.min(MAX_ROWS);
        let ram = |heap: &HeapCap, later| {
            let on = (&options, Some(heap), later);
            let (rooms, tokens) = ((&rooms[..], &parts[..]), (TRIAL_CONTEXT, 1));
            kv_ram(
                on,
                &gguf,
                (None, &ModelCopies::default()),
                &placement,
                rooms,
                tokens,
                1 << 20,
                rows,
            )
            .unwrap()
        };
        let free = |later| ram(&heap, later).free;
        assert!(free(0) <= planned.cap);
        // The tier of experts has no RAM past a pool; past a heap of the card's own it has what
        // `--ram` still allows (#568).
        assert_eq!(ram(&heap, 0).ordinary, 0);
        let own = HeapCap { pool: None, ..heap };
        assert_eq!(ram(&own, 0).ordinary, (1 << 40) - own.cap);
        assert_eq!(free(0) - free(GIB), GIB);
        let part = Options { max_slots: rows, cells: TRIAL_CONTEXT, ..Options::default() };
        let growing = |asked, taps| step_growth(&config, &part, MAX_ROWS, asked, taps).unwrap();
        let growth = |asked| growing(asked, 0);
        assert_eq!(growth(MAX_ROWS), 0);
        assert!(0 < growth(DEFAULT_BATCH / 2) && growth(DEFAULT_BATCH / 2) < growth(DEFAULT_BATCH));
        // A device that gives two taps to a drafter on another holds the rows of both.
        let held = 2 * u64::from(DEFAULT_BATCH - MAX_ROWS) * config.n_embd as u64 * 4;
        assert_eq!(growing(DEFAULT_BATCH, 2) - growth(DEFAULT_BATCH), held);
        std::fs::remove_file(&path).ok();
    }

    /// Experts with a slot in VRAM are not booked for the RAM tier, so a context planned in RAM
    /// leaves the tier no more than its floor (#207).
    #[test]
    fn experts_with_a_slot_are_not_booked_for_the_ram() {
        let (path, gguf, _config, placement, parts, trial_pages) = roomy_mixture("slot-room");
        let pages = parts.iter().map(|(kv, keys)| kv + keys);
        let rooms = rooms_of(&placement, pages, u64::from(trial_pages));
        let parallel = DEFAULT_PARALLEL.min(MAX_ROWS);
        let per_page = parts.iter().map(|(kv, _)| kv).sum();
        let options =
            LoadOptions { ram: Some(1 << 30), ..LoadOptions::new(path.to_str().unwrap()) };
        let ram = kv_ram(
            (&options, None, 0),
            &gguf,
            (None, &ModelCopies::default()),
            &placement,
            (&rooms, &parts),
            (1 << 20, 1),
            per_page,
            parallel,
        )
        .unwrap();
        assert_eq!(ram.tier, ram.tier_floor, "the tier keeps only its floor");
        std::fs::remove_file(&path).ok();
    }
    fn mixture_planning<'a>(
        options: &'a LoadOptions,
        asked: &'a Asked,
        site: &'a Site,
        held: &'a [Held],
        devices: &'a [ares_cuda::Device],
        model_context: u32,
        longest_request: u32,
    ) -> Planning<'a, ares_gpu::Cuda> {
        Planning {
            options,
            block: None,
            lora: None,
            site,
            asked,
            held,
            devices,
            bounds: None,
            own_rows: 1,
            prompt_rows: 1,
            model_context,
            longest_request,
            heap: None,
        }
    }

    fn mixture_asked(options: &LoadOptions) -> Asked {
        Asked {
            copies: ModelCopies::default(),
            experts_file: (PathBuf::new(), 0),
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            parallel: options.parallel.unwrap_or(DEFAULT_PARALLEL).min(MAX_ROWS),
            window: 1,
            mtp: None,
            dflash: None,
            dflash_tap: None,
            dflash_bytes: 0,
            vocabulary: None,
            prune: None,
            projector: None,
        }
    }

    fn mixture_35b_shape() -> (TempDir, std::path::PathBuf, Gguf, Shape) {
        use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};
        let dir = TempDir::new("mixture-default-plan");
        let made = Synthetic {
            shape: Made { n_ctx: 1_048_576, ..Made::small_kernels() },
            ..Synthetic::small_kernels(1)
        };
        let path = dir.file("model.gguf", &made.bytes());
        let gguf = Gguf::open(&path).unwrap();
        let config = planned(&gguf).unwrap();
        (dir, path, gguf, config)
    }

    /// `Planning::context`'s wish and pages take the model's default (262144
    /// for the 35B), grown only with a named `--parallel`: 8 gives 524288;
    /// `--context` alone is exact and keeps the asked keys' share.
    #[test]
    fn a_mixtures_planning_context_uses_the_default_wish() {
        let (_dir, _path, _gguf, config) = mixture_35b_shape();
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let held: &[Held] = &[];
        let devices: &[ares_cuda::Device] = &[];
        let options = LoadOptions::new("m.gguf");
        let asked = mixture_asked(&options);
        let plan = mixture_planning(
            &options,
            &asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let (named, wish, pages, share) = plan.wanted_context(&config);
        assert_eq!(named, None);
        assert_eq!((wish.tokens, wish.cause), (262_144, plan::WishCause::Default));
        assert_eq!(pages, plan::pool_pages(262_144, asked.parallel));
        assert_eq!(share, plan::KEYS_SHARE);

        let eight_options = LoadOptions { parallel: Some(8), ..options.clone() };
        let eight_asked = mixture_asked(&eight_options);
        let eight_plan = mixture_planning(
            &eight_options,
            &eight_asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let (named, wish, pages, share) = eight_plan.wanted_context(&config);
        assert_eq!(named, None);
        assert_eq!((wish.tokens, wish.cause), (524_288, plan::WishCause::Grown(8)));
        assert_eq!(pages, plan::pool_pages(524_288, eight_asked.parallel));
        assert_eq!(share, plan::KEYS_SHARE);

        let named_options = LoadOptions { context: Some(131_072), ..options.clone() };
        let named_asked = mixture_asked(&named_options);
        let named_plan = mixture_planning(
            &named_options,
            &named_asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let (context, wish, pages, share) = named_plan.wanted_context(&config);
        assert_eq!(context, Some(131_072));
        assert_eq!(wish.tokens, 262_144);
        assert_eq!(pages, plan::pool_pages(131_072, named_asked.parallel));
        assert_eq!(share, 1);
    }

    /// The near-page weighing's longest sequence takes the default wish
    /// (262144 for the 35B), not the model's own 1048576; a named context or
    /// `--parallel 8` is its own.
    #[test]
    fn a_mixtures_near_weighs_the_default_longest() {
        let (_dir, _path, _gguf, config) = mixture_35b_shape();
        let site =
            Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None };
        let held: &[Held] = &[];
        let devices: &[ares_cuda::Device] = &[];
        let options = LoadOptions::new("m.gguf");
        let asked = mixture_asked(&options);
        let plan = mixture_planning(
            &options,
            &asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, options.parallel);
        assert_eq!(plan.near_longest(wish), 262_144);

        let eight_options = LoadOptions { parallel: Some(8), ..options.clone() };
        let eight_asked = mixture_asked(&eight_options);
        let eight_plan = mixture_planning(
            &eight_options,
            &eight_asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, eight_options.parallel);
        assert_eq!(eight_plan.near_longest(wish), 524_288);

        let named_options = LoadOptions { context: Some(131_072), ..options.clone() };
        let named_asked = mixture_asked(&named_options);
        let named_plan = mixture_planning(
            &named_options,
            &named_asked,
            &site,
            held,
            devices,
            config.n_ctx as u32,
            config.n_ctx as u32,
        );
        let wish =
            plan::default_wish(config.n_ctx as u32, config.default_context, named_options.parallel);
        assert_eq!(named_plan.near_longest(wish), 131_072);
    }

    /// #626 round 2: a mixture's split file as 0.1.0 wrote it (the devices' names alone, no
    /// UUIDs) is still read, both for devices on every layer and for a split by layers.
    #[test]
    fn a_mixture_split_file_of_0_1_0_is_read() {
        let dir = TempDir::new("mixture-split-old");
        let model = dir.file("model.gguf", b"the name of the file is all the split file goes by");
        let devices = "RTX 4070, RTX 3060";
        let file = split::file(dir.path(), &model);
        std::fs::write(
            &file,
            format!(
                "devices {devices}\nmixer 0\ncore_share 0.5\nshared_on_mixer false\n\
                 worker_shares 0.25,0.25\n"
            ),
        )
        .unwrap();
        let kept = split::Kept::read(&file).expect("the file of 0.1.0");
        let saved = SavedSpread::parse(&kept, 2, devices).expect("a tensor split of 0.1.0 is read");
        let choice = saved.choice.expect("a tensor split");
        assert_eq!(choice.mixer, 0);
        assert_eq!(choice.core_share, 0.5);
        assert!(!choice.shared_on_mixer);
        assert_eq!(choice.worker_shares, vec![0.25, 0.25]);
        std::fs::write(&file, format!("devices {devices}\nsplit layers\n")).unwrap();
        let kept = split::Kept::read(&file).expect("the file of 0.1.0");
        let saved =
            SavedSpread::parse(&kept, 2, devices).expect("a split by layers of 0.1.0 is read");
        assert!(saved.choice.is_none());
    }

    /// A model whose experts are narrower than its width cannot put every device on every layer:
    /// `--split tensor` is refused by name before a device is opened or a file is fetched.
    #[test]
    fn a_tensor_split_is_refused_for_a_model_no_tensor_split_runs() {
        use ares_model::nemochonk::synthetic::{Holds, Synthetic};
        let dir = TempDir::new("nano-tensor-split");
        let path = dir.file("nano.gguf", &Synthetic::tiny(1).bytes(Holds::Model));
        let gguf = Gguf::open(&path).unwrap();
        let options = LoadOptions {
            split: Some(SplitKind::Tensor),
            ..LoadOptions::new(path.to_str().unwrap())
        };
        let why = "every device on every layer is not built for experts narrower than the model: \
                   split the model by layers";
        let refused = check(&gguf, &options, false).unwrap_err().to_string();
        assert_eq!(refused, why);
    }
}
