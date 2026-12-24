//! Loading a `deepseek41` model (DeepSeek-V4.1-Flash): a mixture of experts
//! over several residual streams, with compressed K/V attention, an indexer
//! and an Engram n-gram embedding on some layers.
//!
//! A file of the architecture is a mixture of experts: its configuration reads
//! its routed experts, its one shared expert and its hyper-connections. A
//! quant split in several GGUF parts is opened as one model by `Gguf::open`;
//! the parts are found beside the part named.
//!
//! The phases are the skeleton's ([`super::phases`]): the plan, before a
//! device is touched; the one CUDA device, where the context and the pages are
//! planned and the model built; the budget, the start (`super::start`) and the
//! log. The minimal runtime plans its routed experts in VRAM, a RAM tier and
//! SSD reads, keeps every page in VRAM, and saves and restores sequence
//! checkpoints through the prompt cache.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ares_core::units::{Bytes, MIB};
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_gpu::{Cuda, GpuDevice};
use ares_model::deepseek41::runtime::placement::{self, profile_key, store_vram_control_bytes};
use ares_model::deepseek41::runtime::{
    DeepSeek41, DeepSeek41Options, LayoutPlan, PREFILL_CHUNK_ROWS, dspark_device_bytes,
    plan_layout, runtime_buffers_bytes_with_logits,
};
use ares_model::deepseek41::{Config, Weights};
use ares_model::mixture::PruneSetup;
use ares_model::qwen4exp::device::Qwen4Gpu;
use ares_runtime::expert_store::{ExpertNeighbours, ExpertProfile, ProfileKey};
use ares_runtime::{Runtime, executor_device_bytes};
use ares_tokenizer::Tokenizer;

use super::devices::{self, Held};
use super::files::{MtpFiles, chat_options, drafter_files};
use super::host_heap::Booking;
use super::phases::{self, Built, Pipeline, Placed};
use super::ram::{Budget, Rest};
use super::start::Engine;
use super::{
    LoadError, Loaded, VRAM_HEADROOM, log_all_in_vram, log_context, model_error, profile_dir,
    refuse,
};
use crate::models::Site;
use crate::plan::{
    self, AttentionShares, Backend, DEFAULT_PARALLEL, LoadOptions, ProjectorWeights, Room,
    SplitKind,
};

/// The most rows of a step: the layer-major prefill chunk (1024 rows by default), which the
/// many-row expert kernels and the batched dense and attention path take.
const MAX_ROWS: u32 = PREFILL_CHUNK_ROWS;

/// VRAM kept out of the expert-slot budget for the CUDA context and the kernels'
/// modules, which are loaded after the plan is made and take memory from what the
/// driver reports free.
const CUDA_MODULES_MARGIN: u64 = 128 * MIB;

/// The cap on the Engram row cache when the operator names no `--row-cache`: enough to hold the
/// distinct rows of a long context with margin, and still a fraction of `--ram` once the
/// executor, K/V, prompt cache and expert tier's floor are reserved.
const DEFAULT_ROW_CACHE: usize = 1 << 30;

/// The configuration of a `deepseek41` file: always a mixture of experts, with one shared expert
/// and the Engram block where the file names it. A key this build does not know is refused.
fn mixture_config(gguf: &Gguf) -> Result<Config, LoadError> {
    Config::from_gguf(gguf).map_err(model_error)
}

/// What the operator asked for, read and checked before a device is touched.
struct Asked {
    /// The storage formats of K and V.
    kv: (CacheFormat, CacheFormat),
    /// Sequences that run at once.
    parallel: u32,
    /// The tokens of sequence state for all sequences together, as asked.
    context: Option<u32>,
    /// The most rows the model's buffers hold (`--ubatch-size`, else the runtime's most).
    max_rows: u32,
    /// The most rows of a step: `--batch-size`, 0 for the model's own maximum.
    step_rows: u32,
    /// The DSpark drafter file, when one is named.
    dspark: Option<Arc<ares_model::dspark::File>>,
    /// The window of a draft round (the block rows plus the anchor), 1 without one.
    draft_window: u32,
}

impl Asked {
    /// Reads and checks what `options` ask of the `deepseek41` model of `gguf`. The options that
    /// name a drafter, drafting, a projector or LoRA are refused by name: the model runs without
    /// them in this build. The batches, the sequences that run at once and the pruning rank must
    /// fit the model.
    fn read(
        _gguf: &Gguf,
        config: &Config,
        options: &LoadOptions,
        _promised: bool,
    ) -> Result<Self, LoadError> {
        if options.drafters.iter().flatten().any(|d| *d == plan::Drafter::Mtp) {
            return Err(refuse(
                "--drafters mtp: a deepseek41 model has no MTP block; its drafter is DSpark, \
                 named by its file path",
            ));
        }
        if options.drafters.iter().flatten().any(|d| *d == plan::Drafter::Dflash) {
            return Err(refuse(
                "--drafters dflash: Ares knows no official DSpark drafter of a deepseek41 model; \
                 a DSpark file is named by its path",
            ));
        }
        let files = drafter_files(
            options,
            &MtpFiles { is_block: |_| false, described: "a deepseek41 model has no MTP block" },
        )?;
        if let Some(file) = &files.dflash {
            return Err(refuse(format!(
                "--drafters {}: a deepseek41 model drafts with DSpark, not a DFlash2 drafter",
                file.gguf.path(0).display()
            )));
        }
        if let Some((path, _)) = &files.mtp {
            return Err(refuse(format!(
                "--drafters {}: a deepseek41 model has no MTP block",
                path.display()
            )));
        }
        let dspark = files.dspark;
        if let Some(file) = &dspark {
            let named =
                |e: String| refuse(format!("--drafters {}: {e}", file.gguf.path(0).display()));
            file.config
                .fits(config.n_embd, config.n_layer, config.n_vocab)
                .map_err(|e| named(e.to_string()))?;
            if let Some(meta) = &config.dspark {
                if meta.noise_token != file.config.noise_token {
                    return Err(named(format!(
                        "the model's DSpark noise token is {}, the drafter's {}",
                        meta.noise_token, file.config.noise_token
                    )));
                }
                let taps: Vec<u32> = meta.target_layers.iter().map(|&l| l as u32).collect();
                if taps != file.config.target_layers {
                    return Err(named(format!(
                        "the model's DSpark target layers are {taps:?}, the drafter's {:?}",
                        file.config.target_layers
                    )));
                }
            }
        }
        if options.ngram_table.is_some() {
            return Err(refuse(
                "--ngram-table: a deepseek41 model has no n-gram table to replace (its Engram \
                 table is part of the model)",
            ));
        }
        if options.window.is_some() {
            return Err(refuse(
                "--window: a deepseek41 model's draft window is the rows of its DSpark block \
                 plus the anchor; it is not an option",
            ));
        }
        if options.draft_vocabulary.is_some() {
            return Err(refuse(
                "--draft-vocab: a deepseek41 model drafts greedily with DSpark, without a draft \
                 vocabulary",
            ));
        }
        if options.draft_device.is_some() {
            return Err(refuse(
                "--draft-device: a deepseek41 model's DSpark drafter runs on the model's one \
                 CUDA device; it has no device of its own",
            ));
        }
        if options.mtp_window {
            return Err(refuse(
                "--mtp-window: a deepseek41 model has no MTP block (its drafter is DSpark)",
            ));
        }
        if options.mmproj.is_some()
            || options.mmproj_weights != ProjectorWeights::Ram
            || options.image_max_tokens.is_some()
        {
            return Err(refuse(
                "--mmproj: a deepseek41 model has no image projector in this build \
                 (--mmproj-weights and --image-max-tokens are for a projector)",
            ));
        }
        if !options.loras.is_empty() || options.lora_init_without_apply {
            return Err(refuse("--lora: a deepseek41 model has no LoRA adapters in this build"));
        }
        if options.backend == Some(Backend::Vulkan)
            || options.device_backend == Some(Backend::Vulkan)
        {
            let named = match options.backend {
                Some(Backend::Vulkan) => "--backend vulkan",
                _ => "--devices",
            };
            return Err(refuse(format!(
                "{named}: a deepseek41 model runs on CUDA only in this build, and its Vulkan \
                 runtime is not built yet"
            )));
        }
        if let Some(kind) = options.split.filter(|kind| *kind != SplitKind::Single) {
            return Err(refuse(format!(
                "--split {}: a deepseek41 model is loaded on one device in this build \
                 (multi-device is not built yet)",
                kind.name()
            )));
        }
        if let Some(devices) = &options.devices
            && devices.len() != 1
        {
            return Err(refuse(format!(
                "--devices: a deepseek41 model is loaded on one device in this build, and {} \
                 devices were named",
                devices.len()
            )));
        }
        if options.shares.is_some() {
            return Err(refuse("--shares: a deepseek41 load on one device has no split to share"));
        }
        if options.attention != AttentionShares::ByContext {
            return Err(refuse(
                "shares of the attention heads do nothing for a deepseek41 model on one device",
            ));
        }
        let kv = options.kv.unwrap_or((CacheFormat::F16, CacheFormat::F16));
        if kv != (CacheFormat::F16, CacheFormat::F16) {
            return Err(refuse(format!(
                "--kv {},{}: a deepseek41 model keeps K in f16 and V in f16 in this build (its \
                 rounded rows are exact in f16)",
                plan::format_name(kv.0),
                plan::format_name(kv.1),
            )));
        }
        if let Some(rows) = options.batch.filter(|rows| *rows > MAX_ROWS) {
            return Err(refuse(format!(
                "--batch-size {rows}: a deepseek41 step takes at most {MAX_ROWS} rows in this \
                 build (the layer-major prefill chunk)"
            )));
        }
        if let Some(rows) = options.ubatch.filter(|rows| *rows > MAX_ROWS) {
            return Err(refuse(format!(
                "--ubatch-size {rows}: a deepseek41 step in the memory it keeps takes at most \
                 {MAX_ROWS} rows in this build (the layer-major prefill chunk)"
            )));
        }
        if options.batch == Some(0) {
            return Err(refuse("--batch-size must be at least 1"));
        }
        if options.ubatch == Some(0) {
            return Err(refuse("--ubatch-size must be at least 1"));
        }
        // A prompt step can be as wide as either the physical batch or the logical
        // one: `--batch-size` above `--ubatch-size` asks for the wider chunk, whose
        // dense and attention work the layer-major path splits into sub-batches.
        let max_rows = options.ubatch.unwrap_or(MAX_ROWS).max(options.batch.unwrap_or(0));
        let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
        if parallel == 0 {
            return Err(refuse("--parallel must be at least 1"));
        }
        if parallel > MAX_ROWS {
            return Err(refuse(format!(
                "--parallel {parallel}: a step has {MAX_ROWS} rows at most, one for each sequence"
            )));
        }
        if parallel > max_rows {
            return Err(refuse(format!(
                "--parallel {parallel}: a step has {max_rows} rows at most, one for each \
                 sequence (--ubatch-size {max_rows})"
            )));
        }
        if options.context == Some(0) {
            return Err(refuse("--context must be at least 1"));
        }
        if options.row_cache.is_some() && config.engram.is_none() {
            return Err(refuse(
                "--row-cache: a deepseek41 model without an Engram block has no row table to cache",
            ));
        }
        if let Some(prune) = options.expert_prune
            && (prune.from_rank == 0 || prune.from_rank > config.experts.used as u32)
        {
            return Err(refuse(format!(
                "--expert-prune: rank {} of the {} picks of a row",
                prune.from_rank, config.experts.used
            )));
        }
        let draft_window = dspark.as_ref().map_or(1, |file| file.config.drafts() + 1);
        let needed_rows = parallel.saturating_mul(draft_window);
        if dspark.is_some() && max_rows < needed_rows {
            return Err(refuse(format!(
                "--parallel {parallel}: a deepseek41 step with DSpark needs {needed_rows} rows \
                 for the verify windows ({parallel} sequences of {draft_window} rows), and the \
                 step holds {max_rows} rows (--ubatch-size)"
            )));
        }
        let step_rows = options.batch.unwrap_or(0);
        Ok(Self {
            kv,
            parallel,
            context: options.context,
            max_rows,
            step_rows,
            dspark,
            draft_window,
        })
    }
}

impl Asked {
    fn logit_rows(&self) -> u32 {
        self.parallel.saturating_mul(self.draft_window).max(self.parallel).min(self.max_rows).max(1)
    }
}

/// What `--expert-prune` asks of the routers, with the table of similar
/// experts for `similar`, which is kept beside the usage profile.
fn expert_prune(
    options: &LoadOptions,
    gguf: &Gguf,
    config: &Config,
    layout: &LayoutPlan,
) -> Result<Option<PruneSetup>, LoadError> {
    let Some(asked) = options.expert_prune else { return Ok(None) };
    if asked.from_rank == 0 || asked.from_rank > config.experts.used as u32 {
        return Err(refuse(format!(
            "--expert-prune: rank {} of the {} picks of a row",
            asked.from_rank, config.experts.used
        )));
    }
    let prune = ares_cuda::Prune::new(asked.rule, asked.from_rank - 1);
    let near = if asked.rule == ares_cuda::PruneRule::Similar {
        let dir = profile_dir(options).ok_or_else(|| {
            refuse("--expert-prune similar: no directory for the table of similar experts")
        })?;
        let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
        let key = profile_key(gguf, config, &shapes);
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
    let setup = PruneSetup { prune, near };
    ares_model::deepseek41::prune::validate_setup(config, &setup)
        .map_err(|e| refuse(format!("--expert-prune: {e}")))?;
    tracing::info!(
        "expert pruning: {:?} from the {}. pick of a row on, for experts only the SSD holds; \
         this changes the output",
        asked.rule,
        asked.from_rank
    );
    Ok(Some(setup))
}

/// Refuses what `options` ask of the `deepseek41` model of `gguf` that no load would do, before a
/// device is touched and before the weights are read; `promised` is unused: no drafter is built
/// for the model.
pub(super) fn check(gguf: &Gguf, options: &LoadOptions, promised: bool) -> Result<(), LoadError> {
    let config = mixture_config(gguf)?;
    // A table of similar experts is kept for a model file by its own data,
    // which the check before a load may not have yet.
    let prune = options.expert_prune.filter(|prune| prune.rule != ares_cuda::PruneRule::Similar);
    let options = LoadOptions { expert_prune: prune, ..options.clone() };
    Asked::read(gguf, &config, &options, promised).map(drop)
}

/// Loads the `deepseek41` model of `options`, whose file `gguf` is open, at `site`, and starts the
/// runtime over it; `begun` is when the load began. The options are checked before a device is
/// touched; there are no expert tiers to fill, so `_stop` has nothing to cut short.
pub(super) fn load(
    gguf: Gguf,
    options: &LoadOptions,
    site: &Site,
    _stop: &Arc<AtomicBool>,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    let load = DeepSeekLoad { gguf, options, site };
    phases::run(load, options, site, begun)
}

/// The load as the skeleton's phases ([`Pipeline`]).
struct DeepSeekLoad<'a> {
    gguf: Gguf,
    options: &'a LoadOptions,
    site: &'a Site,
}

/// What the plan of the load read.
struct DeepSeekPlan {
    config: Config,
    asked: Asked,
    layout: LayoutPlan,
    prune: Option<PruneSetup>,
    profile: Option<ExpertProfile>,
}

/// Reads the expert usage profile of `key` from the user's cache directory
/// (`profile_dir`). A profile that is there and not taken (another model file,
/// damaged or older format) is named in the log and ignored; no profile is not
/// an error.
fn load_profile(options: &LoadOptions, key: &ProfileKey) -> Option<ExpertProfile> {
    let Some(dir) = profile_dir(options) else {
        tracing::info!(
            "expert profile: no directory for one (--cache, $XDG_CACHE_HOME or $HOME); the \
             routed experts start empty"
        );
        return None;
    };
    let path = key.path(&dir);
    match ExpertProfile::read(&dir, key) {
        Ok(Some(profile)) => {
            tracing::info!(
                "expert profile {}: found ({} experts with heat); the VRAM and RAM slots follow \
                 the profile",
                path.display(),
                profile.known()
            );
            Some(profile)
        }
        Ok(None) => {
            tracing::info!(
                "expert profile {}: none for this model file; the routed experts start empty",
                path.display()
            );
            None
        }
        Err(why) => {
            tracing::warn!("expert profile {}: ignored: {why}", path.display());
            None
        }
    }
}

impl Pipeline for DeepSeekLoad<'_> {
    type Plan = DeepSeekPlan;

    fn plan(&mut self) -> Result<DeepSeekPlan, LoadError> {
        let config = mixture_config(&self.gguf)?;
        tracing::info!(
            "model: {} layers of width {} in {} streams, {} experts per layer of which {} are \
             used, {} tokens, trained for a context of {}{}",
            config.n_layer,
            config.n_embd,
            config.hyper_connection.count,
            config.experts.count,
            config.experts.used,
            config.n_vocab,
            config.n_ctx,
            if config.engram.is_some() { ", with an Engram n-gram table" } else { "" },
        );
        let asked = Asked::read(&self.gguf, &config, self.options, false)?;
        let weights = Weights::load(&self.gguf, &config).map_err(model_error)?;
        let layout = plan_layout(&config, &weights).map_err(model_error)?;
        drop(weights);
        tracing::info!(
            "plan: {} of dense weights, {} of routed expert slots (VRAM, RAM and SSD tiers), \
             {} per page of compressed K/V and indexer keys ({} source layers); every page stays \
             in VRAM",
            Bytes(layout.dense_bytes),
            Bytes(layout.expert_bytes),
            Bytes(layout.page_bytes),
            layout.sources,
        );
        let prune = expert_prune(self.options, &self.gguf, &config, &layout)?;
        let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
        let profile_key = placement::profile_key(&self.gguf, &config, &shapes);
        let profile = load_profile(self.options, &profile_key);
        Ok(DeepSeekPlan { config, asked, layout, prune, profile })
    }

    fn hold_devices(&mut self, _plan: &DeepSeekPlan) -> Result<Vec<Held>, LoadError> {
        let backend = devices::backend(self.options)?;
        if backend != Backend::Cuda {
            return Err(refuse(
                "a deepseek41 model runs on CUDA only in this build, and its Vulkan runtime is \
                 not built yet",
            ));
        }
        let (_, held) = devices::hold_devices_on(self.options, backend)?;
        match held.len() {
            1 => Ok(held),
            0 => Err(refuse(
                "a deepseek41 model runs on one CUDA device in this build, and no CUDA device \
                 was found",
            )),
            n => Err(refuse(format!(
                "a deepseek41 model is loaded on one CUDA device in this build, and {n} were \
                 found; name one with --devices"
            ))),
        }
    }

    fn place<D: GpuDevice>(
        self,
        plan: DeepSeekPlan,
        held: Vec<Held>,
        devices: Vec<D>,
    ) -> Result<Built<impl Placed, D>, LoadError>
    where
        D::Gpu: Qwen4Gpu + ares_runtime::Backend,
    {
        let DeepSeekLoad { gguf, options, site } = self;
        let DeepSeekPlan { config, asked, layout, prune, profile } = plan;
        let one = held
            .first()
            .filter(|_| held.len() == 1)
            .ok_or_else(|| refuse("a deepseek41 model runs on one CUDA device in this build"))?;
        if one.device.cuda().is_none() {
            return Err(refuse(
                "a deepseek41 model runs on CUDA only in this build, and its Vulkan runtime is \
                 not built yet",
            ));
        }
        let parallel = asked.parallel;
        let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
        let expert_floor = placement::Placement::vram_floor_bytes(&shapes, config.experts.used)
            .ok_or_else(|| refuse("the DeepSeek-V4.1 expert slot floor overflows"))?;
        let plan_room = one.room.saturating_sub(CUDA_MODULES_MARGIN);
        let dspark_bytes = match &asked.dspark {
            Some(file) => dspark_device_bytes(
                &config,
                &layout,
                &file.config,
                file.bytes,
                asked.max_rows,
                parallel,
            )
            .map_err(model_error)?,
            None => 0,
        };
        let (context, longest, pages, why) = plan_context(
            &config,
            &layout,
            &asked,
            plan_room,
            one.device.largest_buffer(),
            expert_floor,
            dspark_bytes,
        )?;
        let usable = plan_room.saturating_sub(VRAM_HEADROOM);
        let table_stride = longest.div_ceil(plan::CELLS_PER_PAGE).max(1);
        let logit_rows = asked.logit_rows();
        let buffers = runtime_buffers_bytes_with_logits(
            &config,
            &layout,
            longest,
            asked.max_rows,
            parallel,
            logit_rows,
        )
        .map_err(model_error)?
        .saturating_add(executor_device_bytes::<Cuda>(
            asked.max_rows,
            parallel,
            table_stride,
            logit_rows,
            config.n_vocab as u32,
            0,
        ))
        .saturating_add(store_vram_control_bytes(config.n_layer, config.experts.count))
        .saturating_add(dspark_bytes);
        let page_bytes = u64::from(pages).saturating_mul(layout.page_bytes);
        let committed = layout.dense_bytes.saturating_add(buffers).saturating_add(page_bytes);
        let vram_available = usable.saturating_sub(committed);
        if vram_available < expert_floor {
            return Err(refuse(format!(
                "the device has not enough VRAM for the {expert_floor} bytes of expert slots in \
                 every layer beside the dense weights and {pages} pages ({} bytes{})",
                layout.dense_bytes.saturating_add(page_bytes),
                if dspark_bytes > 0 {
                    format!(", {} of DSpark drafter", Bytes(dspark_bytes))
                } else {
                    String::new()
                }
            )));
        }
        let vram_bytes = vram_available.min(layout.expert_bytes.max(expert_floor));
        log_plan(one.device.ordinal(), &held, pages, parallel, vram_bytes);
        log_formats(asked.kv);
        if let Some(file) = &asked.dspark {
            tracing::info!(
                event = "load_plan",
                dspark_bytes,
                dspark_host_bytes = file.host_bytes,
                dspark_blocks = file.config.n_layer,
                dspark_block = file.config.block,
                dspark_window = file.config.window,
                "plan: DSpark drafter {} ({} layers, block of {}, window {}), {} of weights \
                 and scratch in VRAM and {} of Markov embeddings in host RAM",
                file.gguf.path(0).display(),
                file.config.n_layer,
                file.config.block,
                file.config.window,
                Bytes(dspark_bytes),
                Bytes(file.host_bytes),
            );
        }
        tracing::info!(
            "plan: {} of expert slots in VRAM, {} dense, {} for buffers, {pages} pages of \
             sequence state for {parallel} sequence(s){}",
            Bytes(vram_bytes),
            Bytes(layout.dense_bytes),
            Bytes(buffers),
            if asked.dspark.is_some() {
                format!(", and {} for the DSpark drafter in VRAM", Bytes(dspark_bytes))
            } else {
                String::new()
            },
        );
        let estimate = Estimate {
            weights: layout.dense_bytes,
            state: page_bytes,
            kv_per_1000: layout.page_bytes.saturating_mul(1000) / u64::from(plan::CELLS_PER_PAGE),
            step: buffers,
            slots: vram_bytes,
            experts: layout.expert_bytes,
            room: usable,
        };
        log_estimate(one.device.ordinal(), &estimate);
        log_context(options, context, &why, pages, longest, parallel);
        let BuiltDeepSeek { model, name, template } =
            build_model(gguf, options, &asked, longest, prune, profile, Some(vram_bytes))?;
        debug_assert_eq!(devices.len(), 1, "one CUDA device");
        Ok(Built {
            load: DeepSeek41Placed {
                options,
                site,
                name,
                parallel,
                context,
                pages,
                step_rows: asked.step_rows,
                window: asked.draft_window,
                held,
                start_began: None,
                upload: None,
            },
            model,
            template,
            devices,
        })
    }
}

/// The plan's line of the split: one CUDA device holds everything.
fn log_plan(device: u32, held: &[Held], pages: u32, parallel: u32, vram_bytes: u64) {
    tracing::info!(
        event = "load_plan",
        split = "single",
        devices = %devices::ordinals(held),
        device,
        pages,
        parallel,
        vram_bytes,
        "plan: everything on device {device} (one CUDA device)",
    );
}

/// The plan's line of the formats of K and V.
fn log_formats(kv: (CacheFormat, CacheFormat)) {
    tracing::info!(
        event = "load_formats",
        k_format = plan::format_name(kv.0),
        v_format = plan::format_name(kv.1),
        indexer_key_format = plan::key_format_name(plan::SERVED_KEYS),
        "plan: K in {}, V in {}; K, V and the indexer's keys of every page lie in VRAM",
        plan::format_name(kv.0),
        plan::format_name(kv.1),
    );
}

/// What one device takes in the plan's estimate, and the room a plan may use
/// there, for the `load_estimate` line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Estimate {
    weights: u64,
    state: u64,
    kv_per_1000: u64,
    step: u64,
    slots: u64,
    experts: u64,
    room: u64,
}

impl Estimate {
    fn slot_share(&self) -> f64 {
        if self.experts == 0 { 0.0 } else { 100.0 * self.slots as f64 / self.experts as f64 }
    }
}

fn log_estimate(device: u32, estimate: &Estimate) {
    tracing::info!(
        event = "load_estimate",
        device,
        weight_bytes = estimate.weights,
        state_bytes = estimate.state,
        kv_bytes_per_1000_tokens = estimate.kv_per_1000,
        step_bytes = estimate.step,
        expert_slot_bytes = estimate.slots,
        expert_bytes = estimate.experts,
        room_bytes = estimate.room,
        "estimate, device {device}: dense weights {}, sequence state {}, compressed K/V and \
         indexer keys {} per 1000 tokens, step buffers {}; room for expert slots {}, {:.1} % of \
         the {} of experts; of the {} a plan may take",
        Bytes(estimate.weights),
        Bytes(estimate.state),
        Bytes(estimate.kv_per_1000),
        Bytes(estimate.step),
        Bytes(estimate.slots),
        estimate.slot_share(),
        Bytes(estimate.experts),
        Bytes(estimate.room),
    );
}

/// The line of what device `device` took: its dense weights, the routed
/// expert slots and the sequence state in VRAM, the RAM tier and the Engram
/// row cache.
#[allow(clippy::too_many_arguments)]
fn log_device_loaded(
    device: u32,
    name: &str,
    layout: &LayoutPlan,
    placement: &placement::Placement,
    context: u32,
    pages: u32,
    taken: Option<u64>,
    free: Option<u64>,
    upload_ms: Option<u64>,
) {
    tracing::info!(
        event = "device_loaded",
        device,
        weight_bytes = layout.dense_bytes,
        upload_ms = upload_ms.unwrap_or(0),
        expert_slot_bytes = placement.vram_bytes,
        expert_bytes = layout.expert_bytes,
        ram_tier_bytes = placement.ram_tier_bytes,
        row_cache_bytes = placement.row_cache as u64,
        state_bytes = layout.page_bytes.saturating_mul(u64::from(pages)),
        kv_bytes_per_1000_tokens =
            layout.page_bytes.saturating_mul(1000) / u64::from(plan::CELLS_PER_PAGE),
        taken_bytes = taken.unwrap_or(0),
        free_bytes = free.unwrap_or(0),
        "device {device} ({name}): dense weights {}, routed expert slots {} in VRAM with a {} \
         RAM tier and a {} Engram row cache, {} per page of compressed K/V and indexer keys; {} \
         tokens of context in {} pages{}",
        Bytes(layout.dense_bytes),
        Bytes(placement.vram_bytes),
        Bytes(placement.ram_tier_bytes),
        Bytes(placement.row_cache as u64),
        Bytes(layout.page_bytes),
        context,
        pages,
        match (taken, free) {
            (Some(taken), Some(free)) => {
                format!("; {} taken, {} free", Bytes(taken), Bytes(free))
            }
            _ => String::new(),
        },
    );
}

/// What a synthetic or real file's plan needs to place the sequence state in VRAM: the tokens of
/// context for all sequences together, the longest one request, the pages of the pool and why.
fn plan_context(
    config: &Config,
    layout: &LayoutPlan,
    asked: &Asked,
    room: u64,
    largest_buffer: u64,
    expert_vram: u64,
    dspark_bytes: u64,
) -> Result<(u32, u32, u32, String), LoadError> {
    let model_context = u32::try_from(config.n_ctx).unwrap_or(u32::MAX);
    let context_guess = asked.context.map_or(model_context, |c| c.min(model_context)).max(1);
    let table_stride = context_guess.div_ceil(plan::CELLS_PER_PAGE).max(1);
    let logit_rows = asked.logit_rows();
    let buffers = runtime_buffers_bytes_with_logits(
        config,
        layout,
        context_guess,
        asked.max_rows,
        asked.parallel,
        logit_rows,
    )
    .map_err(model_error)?
    .saturating_add(executor_device_bytes::<Cuda>(
        asked.max_rows,
        asked.parallel,
        table_stride,
        logit_rows,
        config.n_vocab as u32,
        0,
    ))
    .saturating_add(store_vram_control_bytes(config.n_layer, config.experts.count))
    .saturating_add(dspark_bytes);
    let fixed = layout.dense_bytes.saturating_add(expert_vram).saturating_add(buffers);
    let room = Room {
        usable: room.saturating_sub(VRAM_HEADROOM),
        fixed,
        per_sequence: 0,
        per_page: layout.page_bytes,
        largest_buffer,
    };
    let fit = plan::pages_that_fit(std::slice::from_ref(&room), asked.parallel);
    let plan = plan::ContextPlan::new(asked.context, model_context, fit, asked.parallel, None);
    if let Some(context) = asked.context {
        let wanted = plan::pool_pages(context, asked.parallel);
        if fit < wanted {
            let held_tokens = plan::pool_tokens(fit, asked.parallel);
            return Err(refuse(format!(
                "--context {context}: the device holds about {held_tokens} tokens of context for \
                 {} sequence{} beside the model ({} of weights and buffers, {} per page); name a \
                 smaller context or fewer sequences with --parallel",
                asked.parallel,
                if asked.parallel == 1 { "" } else { "s" },
                Bytes(fixed),
                Bytes(layout.page_bytes),
            )));
        }
    }
    let context = plan.context();
    if context == 0 {
        return Err(refuse(format!(
            "the device has no room for sequence state next to the model ({} of weights and \
             buffers); name fewer sequences with --parallel or a smaller context with --context",
            Bytes(fixed),
        )));
    }
    let longest = context.min(model_context);
    let pages = plan::pool_pages(context, asked.parallel);
    Ok((context, longest, pages, plan.why()))
}

/// The model built for its load, with the name it is served under and its chat template.
struct BuiltDeepSeek {
    model: Arc<DeepSeek41<Cuda>>,
    name: String,
    template: Option<String>,
}

/// Reads the tokenizer and chat template and builds the model for `asked` with `context` tokens.
#[allow(clippy::too_many_arguments)]
fn build_model(
    gguf: Gguf,
    options: &LoadOptions,
    asked: &Asked,
    context: u32,
    prune: Option<PruneSetup>,
    profile: Option<ExpertProfile>,
    vram_bytes: Option<u64>,
) -> Result<BuiltDeepSeek, LoadError> {
    let name = options.name.clone().unwrap_or_else(|| crate::preset::id_of_file(&options.model));
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(model_error)?;
    let (chat, template) = chat_options(options, &tokenizer)?;
    let opts = DeepSeek41Options {
        max_rows: asked.max_rows,
        max_slots: asked.parallel,
        logit_rows: asked.logit_rows(),
        expert_prune: prune,
        profile,
        row_cache: options.row_cache.unwrap_or(DEFAULT_ROW_CACHE),
        vram_bytes,
        ram_bytes: options.ram,
        cache_on_ssd: options.cache.is_some(),
        dspark: asked.dspark.clone(),
        ..DeepSeek41Options::default()
    };
    let mut model = DeepSeek41::<Cuda>::new(gguf, tokenizer, name.clone(), opts, context)
        .map_err(model_error)?;
    if let Some(dir) = profile_dir(options) {
        model = model.with_usage_profile(&dir, Arc::new(|line| tracing::warn!("{line}")));
    }
    let model = model.with_chat_options(chat);
    Ok(BuiltDeepSeek { model: Arc::new(model), name, template })
}

/// A `deepseek41` load once its model is built: the phases from the budget on.
struct DeepSeek41Placed<'a> {
    options: &'a LoadOptions,
    site: &'a Site,
    name: String,
    parallel: u32,
    context: u32,
    pages: u32,
    step_rows: u32,
    window: u32,
    held: Vec<Held>,
    start_began: Option<Instant>,
    upload: Option<std::time::Duration>,
}

impl Placed for DeepSeek41Placed<'_> {
    type Model = DeepSeek41<Cuda>;

    fn budget(&mut self, model: &Arc<DeepSeek41<Cuda>>) -> Result<(Budget, Engine), LoadError> {
        let (options, parallel) = (self.options, self.parallel);
        log_row_cache_plan(model, options);
        let budget = Budget::of(&**model, options, self.site, parallel, (0, 0), Rest::Cache, None)?;
        let engine = Engine {
            pages: self.pages,
            parallel,
            window: self.window.max(1),
            max_rows: self.step_rows,
            context: self.context,
            prices_later: false,
        };
        self.start_began = Some(Instant::now());
        Ok((budget, engine))
    }

    fn started(&mut self, _model: &Arc<DeepSeek41<Cuda>>) {
        self.upload = self.start_began.take().map(|began| began.elapsed());
        super::devices::log_pipelines(&self.held);
    }

    fn log(
        self,
        runtime: Runtime,
        model: &Arc<DeepSeek41<Cuda>>,
        budget: &Budget,
    ) -> Result<Loaded, LoadError> {
        let layout = model.layout();
        let one = &self.held[0];
        let device = one.device.ordinal();
        let name = one.name();
        let (taken, free) = match one.device.mem_info() {
            Ok(memory) => {
                let taken = one.free.saturating_sub(memory.free);
                crate::progress::took(device, taken);
                (Some(taken), Some(memory.free))
            }
            Err(_) => (None, None),
        };
        let placement = model.placement();
        log_device_loaded(
            device,
            &name,
            layout,
            placement,
            self.context,
            self.pages,
            taken,
            free,
            self.upload.map(|time| u64::try_from(time.as_millis()).unwrap_or(u64::MAX)),
        );
        log_row_cache_opened(model);
        log_all_in_vram(self.context);
        let booking = Booking::of(&self.held, budget.lockable());
        Ok(Loaded::new(runtime, self.name, self.held, budget.takes(self.site)).booking(booking))
    }
}

/// Logs the Engram row cache's chosen size and why it was cut, before a
/// device part asks the host for that memory.
fn log_row_cache_plan(model: &Arc<DeepSeek41<Cuda>>, options: &LoadOptions) {
    let placement = model.placement();
    if model.config().engram.is_none() && placement.row_cache_requested == 0 {
        return;
    }
    let requested = placement.row_cache_requested;
    let chosen = placement.row_cache;
    let cap = if options.row_cache.is_some() {
        format!("the --row-cache cap of {} bytes", requested)
    } else {
        format!("the default row-cache cap of {} bytes", requested)
    };
    let limit = match (placement.ram_limit, placement.row_cache_room) {
        (Some(limit), Some(room)) => format!(
            "--ram {limit} leaves {room} bytes for it after {} fixed pinned bytes, {} executor \
             bytes, {} K/V in RAM, {} prompt-cache floor, {} SSD transit and the expert RAM \
             tier's {} bytes ({} reserved with layout rounding)",
            placement.fixed_pinned,
            placement.reserved.executor,
            placement.reserved.sequence,
            placement.reserved.prompt_cache,
            placement.reserved.prompt_cache_transit,
            placement.ram_tier_bytes,
            placement.ram_reserved_bytes,
        ),
        (None, _) => "no --ram limit is named".to_owned(),
        (Some(limit), None) => format!("--ram {limit}"),
    };
    if chosen < requested {
        tracing::warn!(
            "Engram row cache: {} chosen of {requested} requested ({cap}); {limit}; the cache \
             was cut to the hole --ram leaves so the plan does not exceed the limit",
            Bytes(chosen as u64),
        );
    } else {
        tracing::info!(
            "Engram row cache: {} chosen of {requested} requested ({cap}); {limit}",
            Bytes(chosen as u64),
        );
    }
}

/// Logs any memory pressure or allocation failure the Engram feed met when
/// the device part opened its cache (the actual budget can stay below the
/// planned one only for that reason).
fn log_row_cache_opened(model: &Arc<DeepSeek41<Cuda>>) {
    let placement = model.placement();
    if model.config().engram.is_none() && placement.row_cache_requested == 0 {
        return;
    }
    let snapshot = model.row_cache_report();
    if snapshot.failures == 0 && snapshot.budget == snapshot.planned {
        return;
    }
    tracing::warn!(
        "Engram row cache opened with {} of {} planned ({} rows of {} bytes), {} shrink(s), {} \
         grow(s), {} allocation failure(s){}",
        Bytes(snapshot.budget as u64),
        Bytes(snapshot.planned as u64),
        snapshot.capacity,
        snapshot.row_bytes,
        snapshot.shrinks,
        snapshot.grows,
        snapshot.failures,
        snapshot.last_failure.as_ref().map_or(String::new(), |why| format!("; last: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ares_gguf::GgufBuilder;
    use ares_model::deepseek41::Config;
    use ares_runtime::Model as _;

    use super::*;
    use crate::plan::{DraftDevice, ExpertPrune, LoraOption};

    fn values(count: usize, seed: u64) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
                let top = ((x >> 33) as u32) % 2001;
                (top as f32 - 1000.0) / 1000.0 * 0.06
            })
            .collect()
    }

    fn matrix(b: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
        b.tensor_f32(name, &[cols as u64, rows as u64], &values(cols * rows, seed))
    }

    fn vector(b: GgufBuilder, name: &str, len: usize, value: f32) -> GgufBuilder {
        b.tensor_f32(name, &[len as u64], &vec![value; len])
    }

    fn alphabet_char(byte: u8) -> char {
        let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        if printable {
            return char::from(byte);
        }
        let moved =
            (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
        char::from_u32(0x100 + moved as u32).expect("a character")
    }

    /// A synthetic `deepseek41` file with every tensor, its tokenizer and a small vocabulary
    /// (one token per byte): enough to plan and build the model without a device.
    fn model_file(tag: &str) -> (PathBuf, Gguf) {
        let n_layer = 4usize;
        let n_embd = 64usize;
        let n_head = 4usize;
        let head_dim = 32usize;
        let rope_dim = 4usize;
        let q_lora = 4usize;
        let o_groups = 2usize;
        let o_lora = 4usize;
        let n_expert = 4usize;
        let used = 2usize;
        let ff = 8usize;
        let hc = 4usize;
        let n_vocab = 256usize;
        let ix_heads = 2usize;
        let ix_key = 32usize;
        let ratios = [0u32, 0, 2, 1];
        let kv_sources = [2u32, 3];
        let ix_sources = [2u32, 3];
        let n_mix = hc * (2 + hc);
        let wide = hc * n_embd;
        let q_dim = n_head * head_dim;
        let group_cols = q_dim / o_groups;
        let tokens: Vec<String> = (0..=255u8).map(|byte| alphabet_char(byte).to_string()).collect();
        let merges: Vec<String> = Vec::new();
        let mut b = GgufBuilder::new()
            .str("general.architecture", "deepseek41")
            .u32("deepseek41.block_count", n_layer as u32)
            .u32("deepseek41.context_length", 128)
            .u32("deepseek41.embedding_length", n_embd as u32)
            .u32("deepseek41.embedding_length_out", wide as u32)
            .u32("deepseek41.attention.head_count", n_head as u32)
            .u32("deepseek41.attention.head_count_kv", 1)
            .u32("deepseek41.attention.key_length", head_dim as u32)
            .u32("deepseek41.attention.value_length", head_dim as u32)
            .u32("deepseek41.rope.dimension_count", rope_dim as u32)
            .str("deepseek41.rope.scaling.type", "yarn")
            .f32("deepseek41.rope.scaling.factor", 16.0)
            .u32("deepseek41.rope.scaling.original_context_length", 64)
            .f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0)
            .f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0)
            .f32("deepseek41.rope.freq_base", 10_000.0)
            .f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-5)
            .u32("deepseek41.attention.sliding_window", 32)
            .u32("deepseek41.attention.q_lora_rank", q_lora as u32)
            .u32("deepseek41.attention.output_group_count", o_groups as u32)
            .u32("deepseek41.attention.output_lora_rank", o_lora as u32)
            .u32_array("deepseek41.attention.compress_ratios", &ratios)
            .f32("deepseek41.attention.compress_rope_freq_base", 160_000.0)
            .u32_array("deepseek41.attention.kv_source_layers", &kv_sources)
            .u32("deepseek41.attention.indexer.head_count", ix_heads as u32)
            .u32("deepseek41.attention.indexer.key_length", ix_key as u32)
            .u32("deepseek41.attention.indexer.top_k", 3)
            .u32_array("deepseek41.attention.indexer.source_layers", &ix_sources)
            .u32("deepseek41.attention.indexer.candidate_source_layer", 3)
            .u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2)
            .u32("deepseek41.attention.indexer.candidate_block_size", 2)
            .u32("deepseek41.expert_count", n_expert as u32)
            .u32("deepseek41.expert_used_count", used as u32)
            .u32("deepseek41.expert_feed_forward_length", ff as u32)
            .u32("deepseek41.expert_shared_count", 1)
            .f32("deepseek41.expert_weights_scale", 1.5)
            .bool("deepseek41.expert_weights_norm", true)
            .u32("deepseek41.expert_gating_func", 4)
            .f32_array("deepseek41.swiglu_clamp_exp", &vec![10.0; n_layer])
            .f32_array("deepseek41.swiglu_clamp_shexp", &vec![10.0; n_layer])
            .u32("deepseek41.hyper_connection.count", hc as u32)
            .u32("deepseek41.hyper_connection.sinkhorn_iterations", 3)
            .f32("deepseek41.hyper_connection.epsilon", 1e-6)
            .u32("deepseek41.hash_layer_count", 0)
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "joyai-llm")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .str_array("tokenizer.ggml.merges", &merges);
        b = matrix(b, "token_embd.weight", n_embd, n_vocab, 1);
        b = vector(b, "output_norm.weight", n_embd, 1.0);
        b = matrix(b, "output.weight", n_embd, n_vocab, 2);
        for (layer, &ratio) in ratios.iter().enumerate() {
            let p = format!("blk.{layer}");
            let seed = 100 * (layer as u64 + 1);
            b = vector(b, &format!("{p}.attn_norm.weight"), n_embd, 1.0);
            b = vector(b, &format!("{p}.attn_sinks.weight"), n_head, 0.0);
            b = matrix(b, &format!("{p}.attn_q_a.weight"), n_embd, q_lora, seed + 1);
            b = vector(b, &format!("{p}.attn_q_a_norm.weight"), q_lora, 1.0);
            b = matrix(b, &format!("{p}.attn_q_b.weight"), q_lora, q_dim, seed + 2);
            b = matrix(b, &format!("{p}.attn_kv.weight"), n_embd, head_dim, seed + 3);
            b = vector(b, &format!("{p}.attn_kv_a_norm.weight"), head_dim, 1.0);
            b = matrix(
                b,
                &format!("{p}.attn_output_a.weight"),
                group_cols,
                o_groups * o_lora,
                seed + 4,
            );
            b = matrix(
                b,
                &format!("{p}.attn_output_b.weight"),
                o_groups * o_lora,
                n_embd,
                seed + 5,
            );
            let is_source = kv_sources.contains(&(layer as u32));
            if is_source {
                b = matrix(
                    b,
                    &format!("{p}.attn_compressor_kv.weight"),
                    n_embd,
                    head_dim,
                    seed + 6,
                );
                b = vector(b, &format!("{p}.attn_compressor_norm.weight"), head_dim, 1.0);
                if ratio > 1 {
                    b = matrix(
                        b,
                        &format!("{p}.attn_compressor_gate.weight"),
                        n_embd,
                        head_dim,
                        seed + 7,
                    );
                }
            }
            if ix_sources.contains(&(layer as u32)) {
                b = matrix(
                    b,
                    &format!("{p}.indexer.attn_q_b.weight"),
                    q_lora,
                    ix_heads * ix_key,
                    seed + 8,
                );
                b = matrix(b, &format!("{p}.indexer.proj.weight"), n_embd, ix_heads, seed + 9);
                b = matrix(b, &format!("{p}.indexer.attn_k.weight"), head_dim, ix_key, seed + 10);
                b = vector(b, &format!("{p}.indexer.k_norm.weight"), ix_key, 1.0);
            }
            b = matrix(b, &format!("{p}.hc_attn_fn.weight"), wide, n_mix, seed + 11);
            b = vector(b, &format!("{p}.hc_attn_base.weight"), n_mix, 0.0);
            b = vector(b, &format!("{p}.hc_attn_scale.weight"), 3, 0.1);
            b = matrix(b, &format!("{p}.hc_ffn_fn.weight"), wide, n_mix, seed + 12);
            b = vector(b, &format!("{p}.hc_ffn_base.weight"), n_mix, 0.0);
            b = vector(b, &format!("{p}.hc_ffn_scale.weight"), 3, 0.1);
            b = vector(b, &format!("{p}.ffn_norm.weight"), n_embd, 1.0);
            b = matrix(b, &format!("{p}.ffn_gate_inp.weight"), n_embd, n_expert, seed + 13);
            b = vector(b, &format!("{p}.exp_probs_b.bias"), n_expert, 0.0);
            b = vector(b, &format!("{p}.exp_probs_b_vl.bias"), n_expert, 0.0);
            b = matrix(b, &format!("{p}.ffn_gate_shexp.weight"), n_embd, ff, seed + 14);
            b = matrix(b, &format!("{p}.ffn_up_shexp.weight"), n_embd, ff, seed + 15);
            b = matrix(b, &format!("{p}.ffn_down_shexp.weight"), ff, n_embd, seed + 16);
            b = b.tensor_f32(
                &format!("{p}.ffn_gate_exps.weight"),
                &[n_embd as u64, ff as u64, n_expert as u64],
                &values(n_embd * ff * n_expert, seed + 17),
            );
            b = b.tensor_f32(
                &format!("{p}.ffn_up_exps.weight"),
                &[n_embd as u64, ff as u64, n_expert as u64],
                &values(n_embd * ff * n_expert, seed + 18),
            );
            b = b.tensor_f32(
                &format!("{p}.ffn_down_exps.weight"),
                &[ff as u64, n_embd as u64, n_expert as u64],
                &values(ff * n_embd * n_expert, seed + 19),
            );
        }
        let bytes = b.build();
        let path = std::env::temp_dir()
            .join(format!("ares-server-deepseek41-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        (path, gguf)
    }

    #[test]
    fn a_deepseek41_file_passes_the_check_and_is_a_mixture() {
        let (path, gguf) = model_file("valid");
        let config = Config::from_gguf(&gguf).unwrap();
        assert_eq!(config.n_layer, 4);
        assert_eq!(config.experts.count, 4);
        assert_eq!(config.experts.used, 2);
        assert!(plan::AttentionKind::of(&gguf).kv_in_ram());
        let options = LoadOptions::new(path.clone());
        super::super::outlook::check(&gguf, &options, false).unwrap();
        // `--drafters none` names no drafter and is no option of drafting.
        let none = LoadOptions { drafters: Some(Vec::new()), ..options.clone() };
        super::super::outlook::check(&gguf, &none, false).unwrap();
        let single = LoadOptions {
            split: Some(SplitKind::Single),
            devices: Some(vec![0]),
            parallel: Some(MAX_ROWS),
            batch: Some(MAX_ROWS),
            ubatch: Some(MAX_ROWS),
            kv: Some((CacheFormat::F16, CacheFormat::F16)),
            ..options
        };
        super::super::outlook::check(&gguf, &single, false).unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_options_deepseek41_does_not_build_are_refused_by_name() {
        let (path, gguf) = model_file("options");
        let refused = |edit: &dyn Fn(&mut LoadOptions), says: &str| {
            let mut options = LoadOptions::new(path.clone());
            edit(&mut options);
            let error = super::check(&gguf, &options, false).unwrap_err().to_string();
            assert!(error.contains(says), "{error}");
        };
        refused(&|o| o.drafters = Some(vec![plan::Drafter::Mtp]), "no MTP block");
        refused(
            &|o| o.ngram_table = Some(plan::NgramTable::File("table.gguf".into())),
            "--ngram-table",
        );
        refused(&|o| o.drafters = Some(vec![plan::Drafter::Dflash]), "no official DSpark drafter");
        refused(&|o| o.window = Some(4), "--window");
        refused(&|o| o.draft_vocabulary = Some("v.txt".into()), "--draft-vocab");
        refused(&|o| o.draft_device = Some(DraftDevice::Head), "--draft-device");
        refused(&|o| o.mtp_window = true, "--mtp-window");
        refused(&|o| o.mmproj = Some("p.gguf".into()), "--mmproj");
        refused(&|o| o.mmproj_weights = ProjectorWeights::Vram, "--mmproj");
        refused(&|o| o.image_max_tokens = Some(64), "--mmproj");
        refused(&|o| o.loras.push(LoraOption { path: "a.gguf".into(), scale: 1.0 }), "--lora");
        refused(&|o| o.lora_init_without_apply = true, "--lora");
        refused(&|o| o.backend = Some(Backend::Vulkan), "runs on CUDA only");
        refused(&|o| o.device_backend = Some(Backend::Vulkan), "--devices");
        refused(&|o| o.split = Some(SplitKind::Tensor), "--split tensor");
        refused(&|o| o.split = Some(SplitKind::Layer), "--split layer");
        refused(&|o| o.devices = Some(vec![0, 1]), "--devices");
        refused(&|o| o.shares = Some(vec![0.5, 0.5]), "--shares");
        refused(&|o| o.attention = AttentionShares::Given(vec![0.5, 0.5]), "attention heads");
        refused(&|o| o.kv = Some((CacheFormat::Q8, CacheFormat::Q8)), "--kv");
        refused(&|o| o.batch = Some(MAX_ROWS + 8), "--batch-size");
        refused(&|o| o.ubatch = Some(MAX_ROWS + 8), "--ubatch-size");
        refused(&|o| o.parallel = Some(MAX_ROWS + 1), "--parallel");
        refused(
            &|o| {
                o.expert_prune =
                    Some(ExpertPrune { rule: ares_cuda::PruneRule::Skip, from_rank: 3 })
            },
            "--expert-prune",
        );
        refused(&|o| o.row_cache = Some(1 << 20), "--row-cache");
        // A similar table is allowed as far as the options know; its profile key is TODO.
        let mut prune = LoadOptions::new(path.clone());
        prune.expert_prune =
            Some(ExpertPrune { rule: ares_cuda::PruneRule::Similar, from_rank: 2 });
        super::check(&gguf, &prune, false).unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn drafters_names_refuse_a_deepseek41_model() {
        let (path, gguf) = model_file("drafters");
        for (drafter, says) in [
            (plan::Drafter::Mtp, "a deepseek41 model has no MTP block"),
            (plan::Drafter::Dflash, "no official DSpark drafter"),
        ] {
            let options =
                LoadOptions { drafters: Some(vec![drafter]), ..LoadOptions::new(path.clone()) };
            let error = super::super::drafters::check(&gguf, &options).unwrap_err().to_string();
            assert!(error.contains(says), "{error}");
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_load_refuses_vulkan_before_a_device_is_opened() {
        let (path, gguf) = model_file("load-vulkan");
        let options =
            LoadOptions { backend: Some(Backend::Vulkan), ..LoadOptions::new(path.clone()) };
        let site = Site { beside: false, ram: None, ram_is_rest: false, shared: None };
        let stop = Arc::new(AtomicBool::new(false));
        let error = super::load(gguf, &options, &site, &stop, Instant::now()).unwrap_err();
        assert!(error.to_string().contains("runs on CUDA only"), "{error}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_options_map_to_the_runtime_settings() {
        let (path, gguf) = model_file("map");
        let config = Config::from_gguf(&gguf).unwrap();
        let options = LoadOptions {
            context: Some(64),
            parallel: Some(2),
            batch: Some(4),
            ubatch: Some(4),
            kv: Some((CacheFormat::F16, CacheFormat::F16)),
            ..LoadOptions::new(path.clone())
        };
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        assert_eq!(asked.kv, (CacheFormat::F16, CacheFormat::F16));
        assert_eq!(asked.parallel, 2);
        assert_eq!(asked.context, Some(64));
        assert_eq!(asked.max_rows, 4);
        assert_eq!(asked.step_rows, 4);
        let default = Asked::read(&gguf, &config, &LoadOptions::new(path.clone()), false).unwrap();
        assert_eq!(default.kv, (CacheFormat::F16, CacheFormat::F16));
        assert_eq!(default.parallel, DEFAULT_PARALLEL);
        assert_eq!(default.context, None);
        assert_eq!(default.max_rows, MAX_ROWS);
        assert_eq!(default.step_rows, 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn similar_pruning_loads_the_profile_table_and_refuses_a_missing_one() {
        use ares_model::deepseek41::runtime::placement::profile_key;
        use ares_runtime::expert_store::ExpertNeighbours;
        let (path, gguf) = model_file("prune-table");
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let shapes: Vec<_> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let key = profile_key(&gguf, &config, &shapes);
        let dir =
            std::env::temp_dir().join(format!("ares-server-ds4-prune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut options = LoadOptions::new(path.clone());
        options.cache = Some(dir.clone());
        options.expert_prune =
            Some(ExpertPrune { rule: ares_cuda::PruneRule::Similar, from_rank: 1 });
        let error = expert_prune(&options, &gguf, &config, &layout).unwrap_err();
        assert!(error.to_string().contains("no table of similar experts"), "{error}");
        let mut table = ExpertNeighbours::new(key, 1);
        for layer in 0..config.n_layer {
            for expert in 0..config.experts.count {
                table.of_mut(layer, expert)[0] = ares_runtime::expert_store::Near {
                    expert: ((expert + 1) % config.experts.count) as u16,
                    closeness: 0.5,
                    scale: 1.0,
                };
            }
        }
        table.write(&dir).unwrap();
        let setup = expert_prune(&options, &gguf, &config, &layout).unwrap().unwrap();
        assert_eq!(setup.prune.rule, ares_cuda::PruneRule::Similar);
        assert_eq!(setup.prune.from_rank, 0);
        assert!(setup.near.is_some());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_synthetic_file_plans_and_builds_the_model_without_a_device() {
        let (path, gguf) = model_file("build");
        let config = Config::from_gguf(&gguf).unwrap();
        let asked = Asked {
            kv: (CacheFormat::F16, CacheFormat::F16),
            parallel: 2,
            context: Some(64),
            max_rows: 4,
            step_rows: 4,
            dspark: None,
            draft_window: 1,
        };
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let (context, longest, pages, why) =
            plan_context(&config, &layout, &asked, 1 << 40, u64::MAX, 0, 0).unwrap();
        assert_eq!(context, 64);
        assert_eq!(longest, 64);
        assert_eq!(pages, plan::pool_pages(64, 2));
        assert_eq!(why, "as asked");
        let error = plan_context(&config, &layout, &asked, 0, u64::MAX, 0, 0).unwrap_err();
        assert!(error.to_string().contains("--context 64"), "{error}");
        let options = LoadOptions {
            name: Some("synthetic".to_owned()),
            context: asked.context,
            parallel: Some(asked.parallel),
            batch: Some(asked.step_rows),
            ubatch: Some(asked.max_rows),
            kv: Some(asked.kv),
            ..LoadOptions::new(path.clone())
        };
        let built = build_model(gguf, &options, &asked, longest, None, None, None).unwrap();
        assert_eq!(built.name, "synthetic");
        assert_eq!(built.model.card().context_length, 64);
        assert_eq!(built.model.max_rows(), 4);
        assert_eq!(built.model.logit_rows(), 2);
        assert_eq!(built.model.layout().sources, layout.sources);
        assert!(built.model.profile().is_none());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_context_plan_counts_the_runtime_and_executor_buffers() {
        let (path, gguf) = model_file("buffers");
        let config = Config::from_gguf(&gguf).unwrap();
        let asked = Asked {
            kv: (CacheFormat::F16, CacheFormat::F16),
            parallel: 2,
            context: Some(64),
            max_rows: 8,
            step_rows: 8,
            dspark: None,
            draft_window: 1,
        };
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let table_stride = 64u32.div_ceil(plan::CELLS_PER_PAGE);
        let buffers = runtime_buffers_bytes_with_logits(
            &config,
            &layout,
            64,
            asked.max_rows,
            asked.parallel,
            asked.parallel,
        )
        .unwrap()
        .saturating_add(executor_device_bytes::<Cuda>(
            asked.max_rows,
            asked.parallel,
            table_stride,
            asked.parallel,
            config.n_vocab as u32,
            0,
        ))
        .saturating_add(store_vram_control_bytes(config.n_layer, config.experts.count));
        let fixed = layout.dense_bytes.saturating_add(buffers);
        let room = VRAM_HEADROOM.saturating_add(fixed);
        let error = plan_context(&config, &layout, &asked, room, u64::MAX, 0, 0).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("--context 64"), "{text}");
        assert!(text.contains(&Bytes(fixed).to_string()), "{text}");
        let _ = std::fs::remove_file(path);
    }

    /// A temporary directory that goes away with the test.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("ares-server-ds4-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_profile_in_the_cache_directory_seeds_the_model_and_another_models_is_ignored() {
        let (path, gguf) = model_file("profile");
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
        let key = placement::profile_key(&gguf, &config, &shapes);
        let mut profile = ExpertProfile::new(key);
        for layer in 0..config.n_layer {
            for (expert, heat) in profile.layer_mut(layer).iter_mut().enumerate() {
                *heat = (layer * 10 + expert) as f32;
            }
        }
        let dir = TempDir::new("profile");
        profile.write(&dir.0).unwrap();
        let options = LoadOptions { cache: Some(dir.0.clone()), ..LoadOptions::new(path.clone()) };
        assert_eq!(load_profile(&options, &key), Some(profile.clone()));

        let asked = Asked {
            kv: (CacheFormat::F16, CacheFormat::F16),
            parallel: 1,
            context: Some(64),
            max_rows: 1,
            step_rows: 1,
            dspark: None,
            draft_window: 1,
        };
        let built =
            build_model(gguf, &options, &asked, 64, None, Some(profile.clone()), None).unwrap();
        assert_eq!(built.model.placement().profile_key, key);
        assert_eq!(built.model.profile(), Some(&profile));
        assert_eq!(built.model.expert_profile(), profile);

        // The server's --ram is passed through without a 32 GiB cap, and the usage
        // profile's directory is kept for the updates while serving.
        let options50 = LoadOptions { ram: Some(50 << 30), ..options.clone() };
        let gguf50 = Gguf::open(&path).unwrap();
        let built50 =
            build_model(gguf50, &options50, &asked, 64, None, Some(profile.clone()), None).unwrap();
        assert_eq!(built50.model.placement().ram_limit, Some(50 << 30));
        assert_eq!(built50.model.expert_profile(), profile);
        assert_eq!(built50.model.save_profile(), None);

        // A profile of another model left under this model's file name is ignored, and a build
        // without it still starts with no profile.
        let other = ProfileKey::new(
            b"another model file",
            config.n_layer as u32,
            config.experts.count as u32,
        );
        let other_profile = ExpertProfile::new(other);
        std::fs::write(key.path(&dir.0), other_profile.to_bytes()).unwrap();
        assert_eq!(load_profile(&options, &key), None);
        let (_, gguf) = model_file("profile-ignored");
        let built = build_model(gguf, &options, &asked, 64, None, None, None).unwrap();
        assert!(built.model.profile().is_none());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_profile_of_another_model_file_is_refused_by_the_model() {
        let (path, gguf) = model_file("profile-wrong");
        let config = Config::from_gguf(&gguf).unwrap();
        let other = ProfileKey::new(
            b"another model file",
            config.n_layer as u32,
            config.experts.count as u32,
        );
        let profile = ExpertProfile::new(other);
        let asked = Asked {
            kv: (CacheFormat::F16, CacheFormat::F16),
            parallel: 1,
            context: Some(64),
            max_rows: 1,
            step_rows: 1,
            dspark: None,
            draft_window: 1,
        };
        let options = LoadOptions::new(path.clone());
        let error = match build_model(gguf, &options, &asked, 64, None, Some(profile), None) {
            Ok(_) => panic!("a profile of another model file was accepted"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("another deepseek41 model file or shape"), "{error}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_plan_estimate_and_device_lines_carry_their_figures_as_fields() {
        let (path, gguf) = model_file("json-events");
        let asked = Asked {
            kv: (CacheFormat::F16, CacheFormat::F16),
            parallel: 2,
            context: Some(64),
            max_rows: 2,
            step_rows: 2,
            dspark: None,
            draft_window: 1,
        };
        let options = LoadOptions {
            name: Some("synthetic".to_owned()),
            context: asked.context,
            parallel: Some(asked.parallel),
            batch: Some(asked.step_rows),
            ubatch: Some(asked.max_rows),
            kv: Some(asked.kv),
            ..LoadOptions::new(path.clone())
        };
        let built = build_model(gguf, &options, &asked, 64, None, None, None).unwrap();
        let estimate = Estimate {
            weights: 2 << 30,
            state: 64 << 20,
            kv_per_1000: 7 << 20,
            step: 128 << 20,
            slots: 8 << 30,
            experts: 32 << 30,
            room: 13 << 30,
        };
        let lines = crate::load::json_lines(|| {
            log_plan(0, &[], 4, 2, 8 << 30);
            log_formats(asked.kv);
            log_estimate(0, &estimate);
            log_device_loaded(
                0,
                "synthetic",
                built.model.layout(),
                built.model.placement(),
                64,
                4,
                Some(13_000 << 20),
                Some(1_200 << 20),
                Some(988),
            );
        });
        let find = |event: &str| {
            lines
                .iter()
                .map(|line| &line["fields"])
                .find(|fields| fields["event"] == event)
                .unwrap_or_else(|| panic!("no {event} in {lines:?}"))
        };
        let plan = find("load_plan");
        assert_eq!(plan["split"], "single");
        assert_eq!(plan["device"], 0);
        assert_eq!(plan["pages"], 4);
        assert_eq!(plan["parallel"], 2);
        assert_eq!(plan["vram_bytes"], 8u64 << 30);
        let formats = find("load_formats");
        assert_eq!(formats["k_format"], "f16");
        assert_eq!(formats["v_format"], "f16");
        assert_eq!(formats["indexer_key_format"], "f16");
        let estimate = find("load_estimate");
        assert_eq!(estimate["device"], 0);
        assert_eq!(estimate["weight_bytes"], 2u64 << 30);
        assert_eq!(estimate["state_bytes"], 64u64 << 20);
        assert_eq!(estimate["kv_bytes_per_1000_tokens"], 7u64 << 20);
        assert_eq!(estimate["step_bytes"], 128u64 << 20);
        assert_eq!(estimate["expert_slot_bytes"], 8u64 << 30);
        assert_eq!(estimate["expert_bytes"], 32u64 << 30);
        assert_eq!(estimate["room_bytes"], 13u64 << 30);
        let device = find("device_loaded");
        assert_eq!(device["device"], 0);
        assert_eq!(device["weight_bytes"], built.model.layout().dense_bytes);
        assert_eq!(device["upload_ms"], 988);
        assert_eq!(device["expert_slot_bytes"], built.model.placement().vram_bytes);
        assert_eq!(device["expert_bytes"], built.model.layout().expert_bytes);
        assert_eq!(device["state_bytes"], built.model.layout().page_bytes * 4);
        assert_eq!(device["taken_bytes"], 13_000u64 << 20);
        assert_eq!(device["free_bytes"], 1_200u64 << 20);
        assert!(device["message"].as_str().unwrap().contains("dense weights"), "{device:?}");
        let _ = std::fs::remove_file(path);
    }
}
