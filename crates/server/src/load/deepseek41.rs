//! Loading a `deepseek41` model (DeepSeek-V4.1-Flash): a mixture of experts
//! over several residual streams, with compressed K/V attention, an indexer
//! and an Engram n-gram embedding on some layers.
//!
//! A file of the architecture is a mixture of experts: its configuration reads
//! its routed experts, its one shared expert and its hyper-connections. A
//! quant split in several GGUF parts is opened as one model by `Gguf::open`;
//! the parts are found beside the part named.
//!
//! The device runtime (`ares_model::deepseek41::runtime::DeepSeek41`) is not
//! built yet. This module reads and checks the configuration and the options
//! before a device is touched (as `--check-preset` asks), logs the model, and
//! refuses the load where the runtime would be built. `TODO(deepseek41)` marks
//! the phases to fill in when the runtime lands.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ares_cuda::CacheFormat;
use ares_gguf::Gguf;
use ares_model::deepseek41::Config;

use super::{LoadError, Loaded, model_error, refuse};
use crate::models::Site;
use crate::plan::{
    self, AttentionShares, Backend, DEFAULT_PARALLEL, LoadOptions, ProjectorWeights, SplitKind,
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
        let parallel = options.parallel.unwrap_or(DEFAULT_PARALLEL);
        if parallel > MAX_ROWS {
            return Err(refuse(format!(
                "--parallel {parallel}: a step has {MAX_ROWS} rows at most, one for each sequence"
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
        let kv = options.kv.unwrap_or((CacheFormat::Q8, CacheFormat::Q8));
        Ok(Self { kv, parallel })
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
/// touched; the device runtime is not built yet, so the load ends with the reason where it would
/// be built.
pub(super) fn load(
    gguf: Gguf,
    options: &LoadOptions,
    _site: &Site,
    _stop: &Arc<AtomicBool>,
    _begun: Instant,
) -> Result<Loaded, LoadError> {
    let config = mixture_config(&gguf)?;
    tracing::info!(
        "model: {} layers of width {} in {} streams, {} experts per layer of which {} are used, \
         {} tokens, trained for a context of {}{}",
        config.n_layer,
        config.n_embd,
        config.hyper_connection.count,
        config.experts.count,
        config.experts.used,
        config.n_vocab,
        config.n_ctx,
        if config.engram.is_some() { ", with an Engram n-gram table" } else { "" },
    );
    let asked = Asked::read(&gguf, &config, options, false)?;
    tracing::info!(
        "deepseek41 plan: {} sequences at once, K in {}, V in {}, context {}; the device runtime \
         is not built yet",
        asked.parallel,
        plan::format_name(asked.kv.0),
        plan::format_name(asked.kv.1),
        options.context.unwrap_or(config.n_ctx as u32),
    );
    // TODO(deepseek41): the device runtime `ares_model::deepseek41::runtime::DeepSeek41` does not
    // exist yet. When it lands, this is where the load continues:
    // 1. resolve the backend (`devices::backend(options)`) and refuse anything but CUDA; open
    //    one device (`devices::hold_devices_on(options, backend)`) and refuse more than one
    //    (the runtime's first placement is `Split::Single` over one device);
    // 2. plan the context and pages with `plan::AttentionKind::of` (it reads
    //    `deepseek41.attention.indexer.top_k` as `Indexed`), `plan::KvRam`, `plan::ContextPlan`
    //    and the DeepSeek page parts (compressed K/V and indexer keys per page);
    // 3. read the tokenizer and chat template (`Tokenizer::from_gguf`, `chat_options`);
    // 4. build the model with
    //    `ares_model::deepseek41::runtime::DeepSeek41::new(gguf, tokenizer, name, &devices,
    //    opts, longest)`, attach the usage profile (`profile_dir`) and logs and stop flag, as
    //    `qwen4exp::MixtureLoad::place` does;
    // 5. run `phases::run`, start the runtime (`start::start`) with `Budget::of` and
    //    `Rest::Experts`, fill the expert tiers before the first request, and log the reports.
    Err(LoadError::Model(
        "the deepseek41 runtime on the devices is not built yet: the file and its options were \
         checked, and its device runtime (ares_model::deepseek41::runtime::DeepSeek41) is still \
         to be written"
            .to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ares_gguf::GgufBuilder;
    use ares_model::deepseek41::Config;

    use super::*;
    use crate::plan::{DraftDevice, ExpertPrune, LoraOption};

    /// A metadata-only `deepseek41` file with a `token_embd.weight` of 32 tokens of 64 values:
    /// enough for `Config::from_gguf` and the option checks, without weights.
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
        let n_vocab = 32usize;
        let ix_heads = 2usize;
        let ix_key = 32usize;
        let ratios = [0u32, 0, 2, 1];
        let kv_sources = [2u32, 3];
        let ix_sources = [2u32, 3];
        let bytes = GgufBuilder::new()
            .str("general.architecture", "deepseek41")
            .u32("deepseek41.block_count", n_layer as u32)
            .u32("deepseek41.context_length", 128)
            .u32("deepseek41.embedding_length", n_embd as u32)
            .u32("deepseek41.embedding_length_out", (hc * n_embd) as u32)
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
            .tensor_f32(
                "token_embd.weight",
                &[n_embd as u64, n_vocab as u64],
                &vec![0.0; n_embd * n_vocab],
            )
            .build();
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
    fn the_load_stops_where_the_runtime_would_be_built() {
        let (path, gguf) = model_file("load");
        let options = LoadOptions::new(path.clone());
        let site = Site { beside: false, ram: None, ram_is_rest: false, shared: None };
        let stop = Arc::new(AtomicBool::new(false));
        let error = super::load(gguf, &options, &site, &stop, Instant::now()).unwrap_err();
        assert!(
            error.to_string().contains("deepseek41 runtime on the devices is not built yet"),
            "{error}"
        );
        let _ = std::fs::remove_file(path);
    }
}
