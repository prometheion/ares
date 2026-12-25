//! `DeepSeek41<B>` as the runtime drives it: the model metadata, its text
//! half, the layout plan and the opening of the one CUDA device part.

use std::marker::PhantomData;
use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::{Cuda, Gpu};
use ares_runtime::expert_store::ExpertProfile;
use ares_runtime::expert_store::cpu::act_bytes as cpu_act_bytes;
use ares_runtime::{
    DeviceContext, Drafter, DrafterKind, Durable, FLOOR_PLACES, FarPages, LinkSpec, Model,
    ModelError, PrefixCache, Split, SsdConfig, executor_ram,
};
use ares_state::PageLayout;
use ares_tokenizer::{ChatOptions, Tokenizer};

use crate::blocks::rows::{HostTable, TOKEN_EMBD};
use crate::blocks::slots::Declared;
use crate::chat::ModelText;
use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::device::DeepSeek41Device;
use crate::deepseek41::runtime::engram;
use crate::deepseek41::runtime::frame::{LAYER_STAGE_BYTES, PrefillFrame};
use crate::deepseek41::runtime::load::{LayoutPlan, plan_layout};
use crate::deepseek41::runtime::part::{Part, prefetch_pinned_bytes, verify_pinned_bytes};
use crate::deepseek41::runtime::placement::{self, Placement, RamReservations};
use crate::deepseek41::runtime::select;
use crate::deepseek41::runtime::state::{self, DeviceCheckpointLayout};
use crate::deepseek41::runtime::usage::{Log, Usage};
use crate::deepseek41::weights::Weights;
use crate::mixture::PruneSetup;
use crate::pipeline::model::text_half;

/// The chunk of prompt rows a layer-major prefill step takes by default.
pub const PREFILL_CHUNK_ROWS: u32 = 1024;

/// The most rows a single step may hold (the chunk a layer-major prefill
/// receives; larger prompts are cut into chunks by the conductor).
pub const PREFILL_MAX_ROWS: u32 = 2048;

/// What the caller sets when opening a minimal `deepseek41` model.
#[derive(Clone, Debug)]
pub struct DeepSeek41Options {
    /// The most rows of a step (at most [`PREFILL_MAX_ROWS`]): a decode step
    /// of one row runs on the exact single-row path, a prompt chunk of more
    /// rows on the layer-major batched path.
    pub max_rows: u32,
    /// The most sequence slots the part reserves state for.
    pub max_slots: u32,
    /// The explicit cap on the Engram row cache, in bytes: the cache is sized
    /// to the hole `--ram` leaves after the executor, the model's pinned
    /// staging, K/V in RAM, the prompt cache's floor and the expert tier's
    /// floor, never above this cap. 0 disables the cache.
    pub row_cache: usize,
    /// Bytes of VRAM for the routed experts' slots; `None` keeps every routed
    /// expert in VRAM.
    pub vram_bytes: Option<u64>,
    /// The full `--ram` limit of the engine, when one is named. The model
    /// reserves the executor, K/V in RAM, the prompt cache's floor and SSD
    /// transit out of it before planning the row cache and expert tiers.
    pub ram_bytes: Option<u64>,
    /// K/V and sequence state of the context kept in host RAM, outside VRAM:
    /// reserved before the Engram row cache. The minimal runtime keeps every
    /// page in VRAM, so this is 0 today.
    pub sequence_ram: u64,
    /// Whether the prompt cache has a level on SSD (`--cache`): the plan
    /// reserves its floor pages and checkpoint transit buffers inside
    /// [`DeepSeek41Options::ram_bytes`].
    pub cache_on_ssd: bool,
    /// A recorded expert usage profile to seed the tiers and the plan.
    pub profile: Option<ExpertProfile>,
    /// Reserved for the page planner; the minimal runtime keeps all pages in
    /// VRAM and ignores a far split.
    pub near_pages: Option<u32>,
    /// The most wanted rows; 0 takes [`DeepSeek41Options::max_rows`].
    pub logit_rows: u32,
    /// Pruning of picks whose expert only the file holds, and for
    /// [`ares_gpu::PruneRule::Similar`] the table of similar experts.
    pub expert_prune: Option<PruneSetup>,
    /// The DSpark drafter file, when the model drafts with one.
    pub dspark: Option<Arc<crate::dspark::File>>,
}

impl Default for DeepSeek41Options {
    fn default() -> Self {
        Self {
            max_rows: PREFILL_CHUNK_ROWS,
            max_slots: 1,
            row_cache: 16 << 20,
            vram_bytes: None,
            ram_bytes: None,
            sequence_ram: 0,
            cache_on_ssd: false,
            profile: None,
            near_pages: None,
            logit_rows: 0,
            expert_prune: None,
            dspark: None,
        }
    }
}

/// Why a `deepseek41` model could not be prepared.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error(transparent)]
    File(#[from] crate::deepseek41::Error),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("{0}")]
    Choice(String),
}

/// The pinned staging bytes the DSpark drafter needs for `max_rows` rows.
fn dspark_pinned_bytes(opts: &DeepSeek41Options, max_rows: u32) -> u64 {
    opts.dspark.as_ref().map_or(0, |file| file.config.pinned_staging_bytes(max_rows))
}

/// A `deepseek41` model, before its device part is opened.
pub struct DeepSeek41<B: Gpu = Cuda> {
    gguf: Arc<Gguf>,
    config: Config,
    opts: DeepSeek41Options,
    context: u32,
    layout: LayoutPlan,
    placement: Placement,
    declared: Declared,
    text: ModelText,
    rows: Arc<HostTable>,
    pinned_ram: u64,
    row_cache_report: Arc<engram::RowCacheReport>,
    usage: Usage,
    marker: PhantomData<B>,
}

impl<B: Gpu> std::fmt::Debug for DeepSeek41<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41")
            .field("layers", &self.config.n_layer)
            .field("context", &self.context)
            .field("max_rows", &self.opts.max_rows)
            .field("max_slots", &self.opts.max_slots)
            .field("vram_bytes", &self.placement.vram_bytes)
            .field("ram_tier_bytes", &self.placement.ram_tier_bytes)
            .field("row_cache", &self.placement.row_cache)
            .finish_non_exhaustive()
    }
}

/// What this model's one device part keeps of a sequence and of a page.
fn declared_checkpoint(config: &Config, layout: &LayoutPlan) -> Result<Declared, OpenError> {
    let checkpoint = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
        .map_err(|e| OpenError::Choice(format!("checkpoint layout: {e}")))?;
    Ok(Declared {
        checkpoint: checkpoint.total_bytes,
        groups: Vec::new(),
        arrays: layout.page_bytes,
    })
}

/// What `--ram` reserves before the model's pinned staging, Engram row cache
/// and expert tier: the executor's step buffers, K/V kept in RAM, and the
/// prompt cache's floor (checkpoints, plus pages and checkpoint transit when
/// `--cache` uses the SSD level).
fn ram_reservations(
    config: &Config,
    declared: &Declared,
    opts: &DeepSeek41Options,
) -> Result<RamReservations, OpenError> {
    let logit_rows = if opts.logit_rows == 0 {
        opts.max_rows
    } else {
        opts.logit_rows.min(opts.max_rows).max(1)
    };
    let executor =
        executor_ram(1, opts.max_rows, opts.max_slots, logit_rows, config.n_vocab as u32, 0, 0);
    let checkpoints = declared
        .checkpoint
        .checked_mul(u64::from(FLOOR_PLACES))
        .ok_or_else(|| OpenError::Choice("the prompt cache's checkpoint floor overflows".into()))?;
    let durable = opts.cache_on_ssd.then(|| {
        crate::pipeline::model::durable(
            std::slice::from_ref(declared),
            ares_gpu::ENTRY_CELLS,
            Vec::new,
        )
    });
    let durable = durable.flatten();
    let (ssd_pages, transit) = match &durable {
        Some(durable) => (SsdConfig::floor_pages(durable), SsdConfig::transit_ram(durable)),
        None => (0, 0),
    };
    let prompt_cache = checkpoints
        .checked_add(ssd_pages)
        .ok_or_else(|| OpenError::Choice("the prompt cache's RAM floor overflows".into()))?;
    Ok(RamReservations {
        executor,
        sequence: opts.sequence_ram,
        prompt_cache,
        prompt_cache_transit: transit,
    })
}

impl<B: Gpu> DeepSeek41<B> {
    /// Reads `gguf`, checks the options and plans the device layout and the
    /// expert tiers. No device is touched until [`Model::open`].
    pub fn new(
        gguf: Gguf,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        mut opts: DeepSeek41Options,
        context: u32,
    ) -> Result<Self, OpenError> {
        let gguf = Arc::new(gguf);
        let config = Config::from_gguf(&gguf)?;
        if opts.max_rows == 0 || opts.max_rows > PREFILL_MAX_ROWS {
            return Err(OpenError::Choice(format!(
                "max_rows {} is outside 1..={PREFILL_MAX_ROWS} (the layer-major prefill takes at most {PREFILL_MAX_ROWS} rows in one step)",
                opts.max_rows
            )));
        }
        if opts.max_slots == 0 {
            return Err(OpenError::Choice("max_slots is 0".into()));
        }
        if let Some(file) = &opts.dspark {
            crate::deepseek41::runtime::check_target(&config, &file.config)
                .map_err(|e| OpenError::Choice(e.to_string()))?;
            let window = file.config.drafts() + 1;
            let needed = opts
                .max_slots
                .checked_mul(window)
                .ok_or_else(|| OpenError::Choice("the draft window rows overflow".into()))?;
            if opts.max_rows < needed {
                return Err(OpenError::Choice(format!(
                    "DSpark drafting needs max_rows at least {needed} ({} slots of {window} rows), \
                     got {}",
                    opts.max_slots, opts.max_rows
                )));
            }
            opts.logit_rows = if opts.logit_rows == 0 {
                opts.max_rows
            } else {
                opts.logit_rows.max(needed).min(opts.max_rows)
            };
        }
        if let Some(setup) = &opts.expert_prune {
            crate::deepseek41::prune::validate_setup(&config, setup).map_err(OpenError::Choice)?;
        }
        let longest = u32::try_from(config.n_ctx)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| OpenError::Choice("the model has no context length".into()))?;
        let context = context.clamp(1, longest);
        let weights = Weights::load(&gguf, &config)?;
        let layout = plan_layout(&config, &weights)?;
        drop(weights);
        let declared = declared_checkpoint(&config, &layout)?;
        let map = placement::expert_map(&gguf, config.n_layer)?;
        let shapes: Vec<_> = layout.layers.iter().map(|layer| layer.expert_shape).collect();
        placement::verify_expert_map(&map, &shapes)?;
        drop(map);
        let rows = Arc::new(HostTable::mapped(gguf.clone(), TOKEN_EMBD).map_err(OpenError::Model)?);
        let max_rows = opts.max_rows;
        let max_slots = opts.max_slots;
        let table_stride = context.div_ceil(ares_gpu::ENTRY_CELLS).max(1);
        let key_bytes = (max_slots as u64 * table_stride as u64 * 4).max(16);
        let engram_row_bytes = config.engram.as_ref().map_or(0u64, |e| {
            e.layers.len() as u64 * (e.cols() as u64 * engram::row_bytes(e).unwrap_or(0) as u64)
        });
        let selection = select::selection_layout(&config, context);
        let prefill_pinned = if max_rows > 1 {
            PrefillFrame::new(&config, &layout.layers[0].expert_shape, max_rows, max_slots, context)
                .map_err(OpenError::Model)?
                .pinned_bytes
        } else {
            0
        };
        let dspark_pinned = dspark_pinned_bytes(&opts, max_rows);
        let staging = max_rows as u64 * config.n_embd as u64 * 4
            + max_rows as u64 * config.n_layer as u64 * LAYER_STAGE_BYTES as u64
            + max_rows as u64 * engram_row_bytes
            + key_bytes
            + max_rows as u64 * 4 * 2
            + selection.pinned_bytes
            + prefill_pinned
            + verify_pinned_bytes(&config, max_rows)
            + prefetch_pinned_bytes(&config)
            + dspark_pinned
            + cpu_act_bytes(config.n_embd, 1).next_multiple_of(16).max(16) as u64
            + (config.experts.used as u64 * config.n_embd as u64 * 4).max(16);
        let engram_base = engram::most_bytes(config.engram.as_ref(), 0, max_rows);
        let store_control =
            placement::store_pinned_control_bytes(config.n_layer, config.experts.count);
        let fixed_pinned = staging
            .checked_add(engram_base)
            .and_then(|bytes| bytes.checked_add(store_control))
            .ok_or_else(|| {
                OpenError::Choice("the model's pinned staging overflows 64 bits".into())
            })?;
        let block = placement::file_block(&gguf);
        let reserved = ram_reservations(&config, &declared, &opts)?;
        let placement =
            Placement::new_with(&gguf, &config, &layout, &opts, block, fixed_pinned, reserved)?;
        let pinned_ram = placement.pinned_ram();
        let report = Arc::new(engram::RowCacheReport::new());
        report.prepare(placement.row_cache, placement.row_cache_requested);
        let usage =
            Usage::open(None, placement.profile_key, opts.profile.as_ref(), Arc::new(|_| {}));
        opts.row_cache = placement.row_cache;
        let text = ModelText::new(name.into(), context, tokenizer, config.n_embd as u32);
        Ok(Self {
            gguf,
            config,
            opts,
            context,
            layout,
            placement,
            declared,
            text,
            rows,
            pinned_ram,
            row_cache_report: report,
            usage,
            marker: PhantomData,
        })
    }

    /// Renders chat prompts with `options`: whether the model thinks, and the
    /// variables a server passes to the chat template.
    pub fn with_chat_options(mut self, options: ChatOptions) -> Self {
        self.text.set_chat_options(options);
        self
    }

    /// Keeps the usage profile of the model's experts in `dir`: the profile
    /// already read (or an empty one) is updated from the routers' picks while
    /// the model serves, written at most once a minute and when the model is
    /// dropped. `log` gets the lines the owner should hear of (a profile that
    /// cannot be written).
    pub fn with_usage_profile(mut self, dir: &std::path::Path, log: Log) -> Self {
        let seed = self.usage.profile();
        self.usage =
            Usage::open(Some(dir.to_owned()), self.placement.profile_key, Some(&seed), log);
        self
    }

    /// The usage profile as it is now, with the picks the model served.
    pub fn expert_profile(&self) -> ExpertProfile {
        self.usage.profile()
    }

    /// Writes the usage profile now if it has changes since the last write.
    pub fn save_profile(&self) -> Option<Result<std::path::PathBuf, String>> {
        self.usage.save_now()
    }

    /// Everything besides the tokens that changes the bytes of a page or of a
    /// checkpoint as the single device part hands them out.
    fn state_fingerprint(&self) -> Vec<u8> {
        let mut out = crate::pipeline::model::fingerprint_files("deepseek41", &self.gguf, None);
        out.extend_from_slice(&state::config_tag(&self.config));
        let settings = format!(
            "device cuda 0 page {} kv {} keys {} checkpoint {} formats f16/f16 f16-keys precision fp8/fp4 state-version 1",
            self.layout.page_bytes,
            self.layout.kv_entry_bytes,
            self.layout.key_slot_bytes,
            self.declared.checkpoint
        );
        out.extend_from_slice(settings.as_bytes());
        out
    }

    /// The planned layout (also used by tests and the server plan).
    pub fn layout(&self) -> &LayoutPlan {
        &self.layout
    }

    /// The planned expert tiers, slot layout and budgets.
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// What the Engram row cache was planned for and how much it actually
    /// holds: the explicit cap, the `--ram` room, allocation failures and
    /// pressure shrinks.
    pub fn row_cache_report(&self) -> engram::RowCacheSnapshot {
        self.row_cache_report.snapshot()
    }

    /// The configuration read from the file.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The expert usage profile the model started from, when one was given.
    pub fn profile(&self) -> Option<&ExpertProfile> {
        self.opts.profile.as_ref()
    }
}

impl Model for DeepSeek41<Cuda> {
    text_half!();

    fn vocab(&self) -> u32 {
        self.config.n_vocab as u32
    }

    fn split(&self) -> Split {
        Split::Single
    }

    fn devices(&self) -> usize {
        1
    }

    fn links(&self) -> LinkSpec {
        LinkSpec::default()
    }

    fn steps_wait_for_fetches(&self) -> bool {
        true
    }

    fn measuring(&self, on: bool) {
        self.usage.set_measuring(on);
    }

    fn max_rows(&self) -> u32 {
        self.opts.max_rows
    }

    fn own_rows(&self) -> u32 {
        let window = self.opts.dspark.as_ref().map_or(1u32, |file| file.config.drafts() + 1);
        self.opts.max_slots.max(1).saturating_mul(window)
    }

    fn prompt_rows(&self) -> u32 {
        self.opts.max_rows
    }

    fn pauses_wide_steps(&self) -> bool {
        true
    }

    fn state_exact_at_segment_end(&self, rows_to_anchor: u32) -> bool {
        super::late::LateSkip::for_config(&self.config)
            .is_none_or(|late| late.state_exact_at_end(rows_to_anchor))
    }

    fn wide_step_rows(&self, max_rows: u32, _generating: u32) -> u32 {
        // The layer-major scratch is kept in PrefillFrame, not lent from the
        // expert slots, so a prompt chunk keeps its full width beside rounds.
        max_rows
    }

    fn passes_read_the_drive(&self) -> bool {
        self.placement.vram_bytes.saturating_add(self.placement.ram_tier_bytes)
            < self.layout.expert_bytes
    }

    fn logit_rows(&self) -> u32 {
        let base = if self.opts.logit_rows == 0 {
            self.opts.max_rows
        } else {
            self.opts.logit_rows.min(self.opts.max_rows).max(1)
        };
        match &self.opts.dspark {
            Some(file) => {
                let needed = self.opts.max_slots.saturating_mul(file.config.drafts() + 1);
                base.max(needed).min(self.opts.max_rows)
            }
            None => base,
        }
    }

    fn draft_rows(&self) -> u32 {
        self.opts
            .dspark
            .as_ref()
            .map_or(0, |file| self.opts.max_slots.max(1).saturating_mul(file.config.drafts() + 1))
    }

    fn draft_window_rows(&self) -> u32 {
        self.opts.dspark.as_ref().map_or(0, |file| file.config.drafts() + 1)
    }

    fn drafters(&self) -> Vec<Drafter> {
        match &self.opts.dspark {
            Some(file) => {
                vec![Drafter { kind: DrafterKind::Dflash, drafts: file.config.drafts() }]
            }
            None => Vec::new(),
        }
    }

    fn attention_span(&self) -> u32 {
        let a = &self.config.attention;
        (a.indexer.top_k + a.sliding_window).min(u32::MAX as usize) as u32
    }

    fn attention_tree_rows(&self) -> Option<u32> {
        None
    }

    fn draft_trees(&self) -> bool {
        false
    }

    fn pinned_ram(&self) -> u64 {
        self.pinned_ram
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        Some(crate::pipeline::model::prefix_cache(std::slice::from_ref(&self.declared)))
    }

    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        crate::pipeline::model::durable(
            std::slice::from_ref(&self.declared),
            cells_per_page,
            || self.state_fingerprint(),
        )
    }

    fn far_pages(&self) -> Option<FarPages> {
        None
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        let sources = self.layout.sources as u64;
        PageLayout::new(1, cells_per_page)
            .per_page(0, "compressed K/V", sources * self.layout.kv_entry_bytes)
            .per_page(0, "indexer keys", sources * self.layout.key_slot_bytes)
    }

    fn open(
        &self,
        cx: DeviceContext<'_>,
    ) -> Result<Box<dyn ares_runtime::DeviceModel>, ModelError> {
        let mut cx = cx;
        let part = Part::<Cuda>::open(
            &self.gguf,
            &self.config,
            &self.layout,
            &self.placement,
            &self.opts,
            &self.usage,
            self.context,
            &self.rows,
            &self.row_cache_report,
            &mut cx,
        )?;
        if part.checkpoint_bytes != self.declared.checkpoint {
            return Err(ModelError::Invalid(format!(
                "a checkpoint of the device part takes {} bytes; the model declared {}",
                part.checkpoint_bytes, self.declared.checkpoint
            )));
        }
        Ok(Box::new(DeepSeek41Device::new(part, self.config.n_vocab as u32)))
    }

    fn abandon(&self, _part: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::small_gguf;

    #[test]
    fn declared_checkpoint_and_pages_match_the_state_layout() {
        let gguf = small_gguf(4, true);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let declared = declared_checkpoint(&config, &layout).unwrap();
        let state = DeviceCheckpointLayout::new(&config, layout.kv_entry_bytes).unwrap();
        assert_eq!(declared.checkpoint, state.total_bytes);
        assert_eq!(declared.arrays, layout.page_bytes);
        assert!(declared.groups.is_empty());

        let cache = crate::pipeline::model::prefix_cache(std::slice::from_ref(&declared));
        assert_eq!(cache.checkpoint_bytes, vec![state.total_bytes]);
        assert_eq!(cache.tails_per_slot, Some(crate::blocks::slots::TAILS_PER_SLOT));
        assert_eq!(cache.bytes(), state.total_bytes);

        let durable = crate::pipeline::model::durable(std::slice::from_ref(&declared), 128, || {
            b"fp".to_vec()
        })
        .unwrap();
        assert_eq!(durable.page_bytes, vec![layout.page_bytes]);
        assert_eq!(durable.state_bytes, vec![state.total_bytes]);
        assert_eq!(durable.settle_cells, 0);
        assert_eq!(durable.fingerprint, b"fp");
        assert!(
            crate::pipeline::model::durable(std::slice::from_ref(&declared), 64, Vec::new)
                .is_none()
        );
    }

    #[test]
    fn dspark_pinned_staging_is_counted_in_the_models_fixed_pinned_bytes() {
        let path = crate::dspark::test_support::write("pinned");
        let file = std::sync::Arc::new(crate::dspark::File::open(&path).unwrap());
        let config = file.config.clone();
        let max_rows = 7;
        let opts = DeepSeek41Options { dspark: Some(file), ..Default::default() };
        assert_eq!(dspark_pinned_bytes(&opts, max_rows), config.pinned_staging_bytes(max_rows));
        assert!(dspark_pinned_bytes(&opts, max_rows) > 0);
        assert_eq!(dspark_pinned_bytes(&DeepSeek41Options::default(), max_rows), 0);
        let _ = std::fs::remove_file(path);
    }
}
