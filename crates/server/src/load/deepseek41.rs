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

use ares_core::units::Bytes;
use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_gpu::{Cuda, GpuDevice};
use ares_model::deepseek41::runtime::placement::store_vram_control_bytes;
use ares_model::deepseek41::runtime::state::DeviceCheckpointLayout;
use ares_model::deepseek41::runtime::{DeepSeek41, DeepSeek41Options, LayoutPlan, plan_layout};
use ares_model::deepseek41::{Config, Weights};
use ares_model::qwen4exp::device::Qwen4Gpu;
use ares_runtime::Runtime;
use ares_tokenizer::Tokenizer;

use super::devices::{self, Held};
use super::files::chat_options;
use super::host_heap::Booking;
use super::phases::{self, Built, Pipeline, Placed};
use super::ram::{Budget, Rest};
use super::start::Engine;
use super::{LoadError, Loaded, VRAM_HEADROOM, log_all_in_vram, log_context, model_error, refuse};
use crate::models::Site;
use crate::plan::{
    self, AttentionShares, Backend, DEFAULT_PARALLEL, LoadOptions, ProjectorWeights, Room,
    SplitKind,
};

/// The most rows of a step: one for each sequence. The model's many-row expert kernels are not
/// part of its first runtime, so every step takes at most this many rows.
const MAX_ROWS: u32 = ares_cuda::MAX_BATCH;

/// Why a `deepseek41` model cannot draft: its DSpark drafter is not built yet.
pub(super) const NO_DRAFTER: &str = "--drafters: a deepseek41 model has no drafter in this build \
                                     (DSpark is not built yet); use --drafters none or no option";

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
        if options.drafters.as_ref().is_some_and(|list| !list.is_empty()) {
            return Err(refuse(NO_DRAFTER));
        }
        if options.ngram_table.is_some() {
            return Err(refuse(
                "--ngram-table: a deepseek41 model has no n-gram table to replace (its Engram \
                 table is part of the model)",
            ));
        }
        if options.window.is_some() {
            return Err(refuse(
                "--window: a deepseek41 model has no drafter in this build, and a window is the \
                 newest token and its drafts",
            ));
        }
        if options.draft_vocabulary.is_some() {
            return Err(refuse(
                "--draft-vocab: a deepseek41 model has no drafter in this build, so it has no \
                 draft vocabulary",
            ));
        }
        if options.draft_device.is_some() {
            return Err(refuse("--draft-device: a deepseek41 model has no drafter in this build"));
        }
        if options.mtp_window {
            return Err(refuse(
                "--mtp-window: a deepseek41 model has no MTP block in this build (DSpark is not \
                 built yet)",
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
        let kv = options.kv.unwrap_or((CacheFormat::Q8, CacheFormat::Q8));
        if kv != (CacheFormat::Q8, CacheFormat::Q8) {
            return Err(refuse(format!(
                "--kv {},{}: a deepseek41 model keeps K in q8 and V in q8 in this build (its \
                 pages are q8)",
                plan::format_name(kv.0),
                plan::format_name(kv.1),
            )));
        }
        if let Some(rows) = options.batch.filter(|rows| *rows > MAX_ROWS) {
            return Err(refuse(format!(
                "--batch-size {rows}: a deepseek41 step takes at most {MAX_ROWS} rows in this \
                 build (its many-row expert kernels are not built yet)"
            )));
        }
        if let Some(rows) = options.ubatch.filter(|rows| *rows > MAX_ROWS) {
            return Err(refuse(format!(
                "--ubatch-size {rows}: a deepseek41 step in the memory it keeps takes at most \
                 {MAX_ROWS} rows in this build (its many-row expert kernels are not built yet)"
            )));
        }
        if options.batch == Some(0) {
            return Err(refuse("--batch-size must be at least 1"));
        }
        if options.ubatch == Some(0) {
            return Err(refuse("--ubatch-size must be at least 1"));
        }
        let max_rows = options.ubatch.unwrap_or(MAX_ROWS);
        if let Some(rows) = options.batch.filter(|rows| *rows > max_rows) {
            return Err(refuse(format!(
                "--batch-size {rows}: a deepseek41 step is at most its {max_rows} rows \
                 (--ubatch-size) in this build"
            )));
        }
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
        if let Some(prune) = options.expert_prune
            && prune.from_rank > config.experts.used as u32
        {
            return Err(refuse(format!(
                "--expert-prune: rank {} of the {} picks of a row",
                prune.from_rank, config.experts.used
            )));
        }
        let step_rows = options.batch.unwrap_or(0);
        Ok(Self { kv, parallel, context: options.context, max_rows, step_rows })
    }
}

/// Refuses what `options` ask of the `deepseek41` model of `gguf` that no load would do, before a
/// device is touched and before the weights are read; `promised` is unused: no drafter is built
/// for the model.
pub(super) fn check(gguf: &Gguf, options: &LoadOptions, promised: bool) -> Result<(), LoadError> {
    let config = mixture_config(gguf)?;
    Asked::read(gguf, &config, options, promised).map(drop)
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
        Ok(DeepSeekPlan { config, asked, layout })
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
        let DeepSeekPlan { config, asked, layout } = plan;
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
        let (context, longest, pages, why) =
            plan_context(&config, &layout, &asked, one.room, one.device.largest_buffer())?;
        tracing::info!(
            event = "load_plan",
            split = "single",
            devices = %devices::ordinals(&held),
            "plan: everything on device {} (one CUDA device)",
            one.device.ordinal(),
        );
        tracing::info!(
            "plan: K in {}, V in {}; K, V and the indexer's keys of every page lie in VRAM",
            plan::format_name(asked.kv.0),
            plan::format_name(asked.kv.1),
        );
        if options.expert_prune.is_some() {
            tracing::info!(
                "plan: --expert-prune does nothing: the minimal runtime's expert store reads \
                 every pick it misses without pruning"
            );
        }
        log_context(options, context, &why, pages, longest, parallel);
        let BuiltDeepSeek { model, name, template } = build_model(gguf, options, &asked, longest)?;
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
                held,
            },
            model,
            template,
            devices,
        })
    }
}

/// What a synthetic or real file's plan needs to place the sequence state in VRAM: the tokens of
/// context for all sequences together, the longest one request, the pages of the pool and why.
fn plan_context(
    config: &Config,
    layout: &LayoutPlan,
    asked: &Asked,
    room: u64,
    largest_buffer: u64,
) -> Result<(u32, u32, u32, String), LoadError> {
    let checkpoint = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
        .map_err(|e| refuse(format!("the DeepSeek-V4.1 checkpoint layout: {e}")))?;
    let state = checkpoint.extent_bytes.saturating_mul(asked.parallel as u64).max(64);
    let window_tables = (asked.parallel as u64).saturating_mul(4).max(16);
    let store_control = store_vram_control_bytes(config.n_layer, config.experts.count);
    let fixed = layout
        .dense_bytes
        .saturating_add(layout.expert_bytes)
        .saturating_add(state)
        .saturating_add(window_tables)
        .saturating_add(store_control);
    let room = Room {
        usable: room.saturating_sub(VRAM_HEADROOM),
        fixed,
        per_sequence: 0,
        per_page: layout.page_bytes,
        largest_buffer,
    };
    let fit = plan::pages_that_fit(std::slice::from_ref(&room), asked.parallel);
    let model_context = u32::try_from(config.n_ctx).unwrap_or(u32::MAX);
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
fn build_model(
    gguf: Gguf,
    options: &LoadOptions,
    asked: &Asked,
    context: u32,
) -> Result<BuiltDeepSeek, LoadError> {
    let name = options.name.clone().unwrap_or_else(|| crate::preset::id_of_file(&options.model));
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(model_error)?;
    let (chat, template) = chat_options(options, &tokenizer)?;
    let opts = DeepSeek41Options {
        max_rows: asked.max_rows,
        max_slots: asked.parallel,
        logit_rows: asked.parallel,
        ..DeepSeek41Options::default()
    };
    let model = DeepSeek41::<Cuda>::new(gguf, tokenizer, name.clone(), opts, context)
        .map_err(model_error)?
        .with_chat_options(chat);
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
    held: Vec<Held>,
}

impl Placed for DeepSeek41Placed<'_> {
    type Model = DeepSeek41<Cuda>;

    fn budget(&mut self, model: &Arc<DeepSeek41<Cuda>>) -> Result<(Budget, Engine), LoadError> {
        let (options, parallel) = (self.options, self.parallel);
        let budget = Budget::of(&**model, options, self.site, parallel, (0, 0), Rest::Cache, None)?;
        let engine = Engine {
            pages: self.pages,
            parallel,
            window: 1,
            max_rows: self.step_rows,
            context: self.context,
            prices_later: false,
        };
        Ok((budget, engine))
    }

    fn started(&mut self, _model: &Arc<DeepSeek41<Cuda>>) {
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
        tracing::info!(
            "device {device} ({name}): dense weights {}, routed expert slots {} in VRAM with a \
             {} RAM tier and a {} Engram row cache, {} per page of compressed K/V and indexer \
             keys; {} tokens of context in {} pages{}",
            Bytes(layout.dense_bytes),
            Bytes(placement.vram_bytes),
            Bytes(placement.ram_tier_bytes),
            Bytes(placement.row_cache as u64),
            Bytes(layout.page_bytes),
            self.context,
            self.pages,
            match (taken, free) {
                (Some(taken), Some(free)) => {
                    format!("; {} taken, {} free", Bytes(taken), Bytes(free))
                }
                _ => String::new(),
            },
        );
        log_all_in_vram(self.context);
        let booking = Booking::of(&self.held, budget.lockable());
        Ok(Loaded::new(runtime, self.name, self.held, budget.takes(self.site)).booking(booking))
    }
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
            kv: Some((CacheFormat::Q8, CacheFormat::Q8)),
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
        refused(&|o| o.drafters = Some(vec![plan::Drafter::Mtp]), "no drafter");
        refused(
            &|o| o.ngram_table = Some(plan::NgramTable::File("table.gguf".into())),
            "--ngram-table",
        );
        refused(&|o| o.drafters = Some(vec![plan::Drafter::Dflash]), "no drafter");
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
        refused(&|o| o.kv = Some((CacheFormat::F16, CacheFormat::F16)), "--kv");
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
        let options = LoadOptions {
            drafters: Some(vec![plan::Drafter::Mtp]),
            ..LoadOptions::new(path.clone())
        };
        let error = super::super::drafters::check(&gguf, &options).unwrap_err().to_string();
        assert!(error.contains("a deepseek41 model has no drafter"), "{error}");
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
            kv: Some((CacheFormat::Q8, CacheFormat::Q8)),
            ..LoadOptions::new(path.clone())
        };
        let asked = Asked::read(&gguf, &config, &options, false).unwrap();
        assert_eq!(asked.kv, (CacheFormat::Q8, CacheFormat::Q8));
        assert_eq!(asked.parallel, 2);
        assert_eq!(asked.context, Some(64));
        assert_eq!(asked.max_rows, 4);
        assert_eq!(asked.step_rows, 4);
        let default = Asked::read(&gguf, &config, &LoadOptions::new(path.clone()), false).unwrap();
        assert_eq!(default.kv, (CacheFormat::Q8, CacheFormat::Q8));
        assert_eq!(default.parallel, DEFAULT_PARALLEL);
        assert_eq!(default.context, None);
        assert_eq!(default.max_rows, MAX_ROWS);
        assert_eq!(default.step_rows, 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_synthetic_file_plans_and_builds_the_model_without_a_device() {
        let (path, gguf) = model_file("build");
        let config = Config::from_gguf(&gguf).unwrap();
        let asked = Asked {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            parallel: 2,
            context: Some(64),
            max_rows: 4,
            step_rows: 4,
        };
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let (context, longest, pages, why) =
            plan_context(&config, &layout, &asked, 1 << 40, u64::MAX).unwrap();
        assert_eq!(context, 64);
        assert_eq!(longest, 64);
        assert_eq!(pages, plan::pool_pages(64, 2));
        assert_eq!(why, "as asked");
        let error = plan_context(&config, &layout, &asked, 0, u64::MAX).unwrap_err();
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
        let built = build_model(gguf, &options, &asked, longest).unwrap();
        assert_eq!(built.name, "synthetic");
        assert_eq!(built.model.card().context_length, 64);
        assert_eq!(built.model.max_rows(), 4);
        assert_eq!(built.model.logit_rows(), 2);
        assert_eq!(built.model.layout().sources, layout.sources);
        let _ = std::fs::remove_file(path);
    }
}
