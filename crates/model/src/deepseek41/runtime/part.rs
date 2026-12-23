//! The device part of one `deepseek41` model: its dense weights in VRAM, the
//! routed experts in the expert store's VRAM/RAM/SSD tiers, the per-slot
//! state (the window pools and the partial compressor inputs), the page pools
//! of the compressed K/V and indexer keys, the tables and the scratch of one
//! row.
//!
//! The minimal runtime runs one row after another on the stream of a single
//! device. Each row is one expert store step: its router record is read back
//! synchronously, the store brings the picked experts into VRAM slots (from
//! the RAM tier or the file), and the expert kernel then reads them through
//! the layer's slot table. The compressed K/V and indexer keys of the pages
//! live in the runtime's page buffer, and the sliding-window K/V lives in a
//! converted-entry slot of its own per sequence slot and layer. A checkpoint
//! copies the device slot extent (every layer's converted window entry and
//! the partial compressor inputs) and the host block (position, recent Engram
//! ids and window tokens); replay rows read cached pages and write neither
//! compressed K/V nor indexer keys, while still advancing the window, pending
//! inputs and Engram feed. Every row runs the indexer's
//! scores, candidate mask and top-k selection per source layer and reuses the
//! last selection on the layers that have no indexer source of their own; the
//! selected cells become the compressed attention ranges.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::{GgmlType, Ledger};
use ares_gpu::{
    CacheGeometry, Device as _, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, PinnedBuffer as _,
    RouteRecord, Stream as _,
};
use ares_runtime::expert_store::{
    ExpertStore, FillOrder, FillPace, HostRegion, Slots, StoreConfig, StoreError, StorePlan,
};
use ares_runtime::{
    DeviceContext, DeviceTransfer, Logits, ModelError, SequenceFault, StepContext, TransferKind,
};
use ares_weights::ExpertHeat;

use crate::blocks::PAGE_ENTRY;
use crate::blocks::rows::HostTable;
use crate::blocks::slots::{self, Checkpoint, Copies, Extent, Places};
use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::engram::{self, EngramCache, EngramFeed, RowCacheReport};
use crate::deepseek41::runtime::frame::{
    Frame, LAYER_ITEMS_OFF, LAYER_RANGES_OFF, LAYER_ROW_IDS_OFF, LAYER_ROW_OFF, LAYER_STAGE_BYTES,
};
use crate::deepseek41::runtime::late::{self, LateSkip, LayerWork};
use crate::deepseek41::runtime::load::{
    DeviceWeights, IndexerLayout, LayoutPlan, MatInfo, cache_geometry, page_bytes,
};
use crate::deepseek41::runtime::model::DeepSeek41Options;
use crate::deepseek41::runtime::placement::{self, Placement};
use crate::deepseek41::runtime::select::{
    self, ATTN_ITEM_BYTES, AttnItemFields, ITEM_CONVERTED, SelectionLayout,
};
use crate::deepseek41::runtime::state::{DeviceCheckpointLayout, SlotHostState};
use crate::deepseek41::weights::Weights;
use crate::mixture::{MixtureGpu, PruneMask, PruneSetup, PruneStats};
use ares_gpu::DeepSeek41Kernels as _;
use ares_gpu::ExpertKernels as _;
use ares_gpu::Kernels as _;

/// How long one layer waits for the store to bring a miss into a VRAM slot
/// before the step fails: a drive that does not answer must not hang the
/// engine.
const STORE_WAIT: Duration = Duration::from_secs(120);

/// How long the fill from the starting profile may stand still before the
/// rest is left for the steps (a drive that does not answer must not keep the
/// model from opening).
const FILL_STALL: Duration = Duration::from_secs(60);

fn store_error(error: StoreError) -> ModelError {
    ModelError::Invalid(format!("DeepSeek-V4.1 expert store: {error}"))
}

/// Fills the store's VRAM slots first and then its RAM tier from the heat,
/// hottest first, before the first row runs.
fn fill_from_heat<B: MixtureGpu>(
    store: &mut ExpertStore<Slots<B>>,
    n_layer: usize,
) -> Result<(), StoreError> {
    let layers: Vec<usize> = (0..n_layer).collect();
    let mut fill = store.plan_fill(&layers, FillOrder::Heat);
    let mut seen = (usize::MAX, Instant::now());
    loop {
        store.advance_fill(&mut fill, FillPace::START)?;
        if fill.is_done() && store.is_quiet() {
            break;
        }
        let left = fill.left() + usize::from(!store.is_quiet());
        if left != seen.0 {
            seen = (left, Instant::now());
        } else if seen.1.elapsed() >= FILL_STALL {
            break;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    store.take_stats();
    Ok(())
}

/// What one row of the step carries on the host while `Part::enqueue` plans
/// and launches it.
struct RowMeta {
    slot: u32,
    pos: u32,
    token: u32,
    wanted: Option<u32>,
    replay: bool,
    /// Rows after this one up to the next position whose state must be exact
    /// (a prompt-cache checkpoint or the prompt's end), or 0 when its logits
    /// are wanted.
    distance: u32,
    skip: bool,
}

/// The indexer selection of the current row: the source layer's chosen cells
/// and whether the candidate layer has already written the row's mask.
#[derive(Clone, Copy, Debug, Default)]
struct Selected {
    ready: bool,
    count: u32,
    candidate: bool,
}

/// The host-side pruning of one part: the dial and table, the mask the
/// store writes at the start of every step, and the counters.
struct PruneRuntime<B: MixtureGpu> {
    setup: PruneSetup,
    mask: Arc<PruneMask<B>>,
    mask_bytes: Vec<u8>,
    stats: PruneStats,
}

/// One device's part of a `deepseek41` model.
pub struct Part<B: MixtureGpu> {
    pub config: Config,
    late: Option<LateSkip>,
    pub context: u32,
    pub max_rows: u32,
    pub max_slots: u32,
    pub table_stride: u32,
    pub pages: u32,
    pub page_bytes: u64,
    pub layout: LayoutPlan,
    pub geo: CacheGeometry,
    pub checkpoint_bytes: u64,
    pub pinned_bytes: u64,
    checkpoint_layout: DeviceCheckpointLayout,
    checkpoint: Checkpoint,
    places: Places<B>,
    weights: DeviceWeights<B>,
    store: ExpertStore<Slots<B>>,
    prune: Option<PruneRuntime<B>>,
    frame: Frame,
    ds4: B::DeepSeek41Kernels,
    experts: B::ExpertKernels,
    rope_freq_window: B::DeviceBuffer,
    rope_freq_comp: B::DeviceBuffer,
    router_bias_host: Vec<Vec<f32>>,
    route_logits_stage: B::PinnedBuffer,
    faults: Vec<SequenceFault>,
    scratch: B::DeviceBuffer,
    state: B::DeviceBuffer,
    slot_stride: u64,
    window_offsets: Vec<u64>,
    pending_offsets: Vec<Option<u64>>,
    window_tables: B::DeviceBuffer,
    key_tables: B::DeviceBuffer,
    key_host: Vec<u32>,
    keys_stage: B::PinnedBuffer,
    row_stage: B::PinnedBuffer,
    row_stage_dev: B::DeviceBuffer,
    embed_stage: B::PinnedBuffer,
    embed_dev: B::DeviceBuffer,
    engram_stage: Option<B::PinnedBuffer>,
    engram_dev: Option<B::DeviceBuffer>,
    engram: EngramFeed,
    engram_row_bytes: u64,
    positions_stage: B::PinnedBuffer,
    positions_dev: B::DeviceBuffer,
    rot_stage: B::PinnedBuffer,
    rot_dev: B::DeviceBuffer,
    rows: Arc<HostTable>,
    slots: Vec<SlotHostState>,
    kv_offsets: Vec<u64>,
    key_offsets: Vec<u64>,
    selection: SelectionLayout,
    select_scalars_stage: B::PinnedBuffer,
    select_scalars_dev: B::DeviceBuffer,
    select_counts_stage: B::PinnedBuffer,
    select_cells_stage: B::PinnedBuffer,
    select_cells_dev: B::DeviceBuffer,
    select_item_stage: B::PinnedBuffer,
    select_item_dev: B::DeviceBuffer,
    select_ranges_stage: B::PinnedBuffer,
    select_ranges_dev: B::DeviceBuffer,
    scores_dev: B::DeviceBuffer,
    block_scores_dev: B::DeviceBuffer,
    cand_mask_dev: B::DeviceBuffer,
}

fn put_u32(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn rope_frequencies(
    dim: usize,
    original_context: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let mut freqs: Vec<f64> =
        (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_context > 0 {
        let corr = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn key_table_bytes(max_slots: u32, table_stride: u32) -> usize {
    (max_slots as usize * table_stride as usize * 4).max(16)
}

fn rope_frequency_bytes(config: &Config) -> u64 {
    ((config.attention.rope_dim / 2) * 8).max(16) as u64
}

fn runtime_buffers_of(
    config: &Config,
    max_rows: u32,
    max_slots: u32,
    table_stride: u32,
    checkpoint: &DeviceCheckpointLayout,
    frame: &Frame,
    selection: &SelectionLayout,
) -> u64 {
    let state_bytes = (checkpoint.extent_bytes * max_slots as u64).max(64);
    let window_tables_bytes = (max_slots as u64 * 4).max(16);
    let key_bytes = key_table_bytes(max_slots, table_stride) as u64;
    let row_stage_bytes =
        (max_rows as u64 * config.n_layer as u64 * LAYER_STAGE_BYTES as u64).max(64);
    let embed_bytes = (max_rows as u64 * config.n_embd as u64 * 4).max(64);
    let engram_row_bytes = config.engram.as_ref().map_or(0, |e| {
        e.layers.len() as u64 * (e.cols() as u64 * engram::row_bytes(e).unwrap_or(0) as u64)
    });
    let engram_bytes = max_rows as u64 * engram_row_bytes;
    let scalar_bytes = (max_rows as u64 * 4).max(16);
    state_bytes
        + window_tables_bytes
        + key_bytes
        + row_stage_bytes
        + embed_bytes
        + engram_bytes
        + scalar_bytes * 2
        + frame.bytes
        + selection.device_bytes
        + 2 * rope_frequency_bytes(config)
}

/// Device bytes the part reserves besides the dense weights, the state pages
/// and the expert store's slots and tables: the per-slot state, the page and
/// selection tables, the staging copies and the scratch of a row.
pub fn runtime_buffers_bytes(
    config: &Config,
    layout: &LayoutPlan,
    context: u32,
    max_rows: u32,
    max_slots: u32,
) -> Result<u64, ModelError> {
    let max_rows = max_rows.max(1);
    let max_slots = max_slots.max(1);
    let table_stride = context.div_ceil(ENTRY_CELLS).max(1);
    let checkpoint = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
        .map_err(|e| ModelError::Invalid(format!("the sequence checkpoint layout: {e}")))?;
    let frame = Frame::new(config, &layout.layers[0].expert_shape, max_rows)?;
    let selection = select::selection_layout(config, context);
    Ok(runtime_buffers_of(
        config,
        max_rows,
        max_slots,
        table_stride,
        &checkpoint,
        &frame,
        &selection,
    ))
}

impl<B: MixtureGpu> std::fmt::Debug for Part<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41Part")
            .field("layers", &self.config.n_layer)
            .field("slots", &self.max_slots)
            .field("pages", &self.pages)
            .field("page_bytes", &self.page_bytes)
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl<B: MixtureGpu> Part<B> {
    /// Opens the part of a CUDA device: loads its dense weights, opens the
    /// expert store over its VRAM slots and RAM tier, and allocates its state,
    /// pools, tables and scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        gguf: &ares_gguf::Gguf,
        config: &Config,
        layout: &LayoutPlan,
        placement: &Placement,
        opts: &DeepSeek41Options,
        context: u32,
        rows: &Arc<HostTable>,
        row_cache_report: &Arc<RowCacheReport>,
        cx: &mut DeviceContext<'_, B>,
    ) -> Result<Self, ModelError> {
        let a = &config.attention;
        let bad = |what: String| ModelError::Invalid(format!("DeepSeek-V4.1 runtime: {what}"));
        if context == 0 || context as usize > config.n_ctx {
            return Err(bad(format!("context {context} is outside 1..={}", config.n_ctx)));
        }
        if cx.cells_per_page != ENTRY_CELLS {
            return Err(bad(format!(
                "pages of {} cells; the DeepSeek-V4.1 kernels need {ENTRY_CELLS}",
                cx.cells_per_page
            )));
        }
        if cx.pages == 0 {
            return Err(bad("the page pool has no pages".into()));
        }
        if cx.max_slots == 0 || cx.max_rows == 0 {
            return Err(bad("a part needs at least one slot and one row".into()));
        }
        if a.n_head != 64 || a.head_dim != 512 || !a.head_dim.is_multiple_of(32) {
            return Err(bad(format!(
                "the attention kernels need 64 heads of 512 values, got {} of {}",
                a.n_head, a.head_dim
            )));
        }
        if a.rope_dim != 64 {
            return Err(bad(format!("the attention kernels rotate 64 values, got {}", a.rope_dim)));
        }
        if a.indexer.n_head != 32 || a.indexer.key_dim != 128 {
            return Err(bad(format!(
                "the indexer kernels need 32 heads of 128 values, got {} of {}",
                a.indexer.n_head, a.indexer.key_dim
            )));
        }
        if a.indexer.candidate_block_size == 0 {
            return Err(bad("attention.indexer.candidate_block_size is 0".into()));
        }
        if a.sliding_window == 0 || a.sliding_window > ENTRY_CELLS as usize {
            return Err(bad(format!(
                "a sliding window of {} cells does not fit a {ENTRY_CELLS}-cell entry",
                a.sliding_window
            )));
        }
        if config.hyper_connection.count > 8 {
            return Err(bad(format!(
                "the hyper-connection kernels take up to 8 streams, got {}",
                config.hyper_connection.count
            )));
        }
        if a.q_lora_rank > 2048 || !a.q_lora_rank.is_multiple_of(32) {
            return Err(bad(format!(
                "the finishing kernel needs a q_lora_rank of a multiple of 32 at most 2048, got {}",
                a.q_lora_rank
            )));
        }
        if !config.n_embd.is_multiple_of(32) {
            return Err(bad(format!("embedding width {} is not a multiple of 32", config.n_embd)));
        }
        if let Some(e) = &config.engram
            && (e.row_dim == 0 || e.row_dim % 32 != 0 || e.row_dim > 256)
        {
            return Err(bad(format!(
                "the Engram row width {} is not a multiple of 32 at most 256",
                e.row_dim
            )));
        }
        let max_rows = cx.max_rows.max(opts.max_rows).max(1);
        let max_slots = cx.max_slots.max(opts.max_slots.max(1));
        let table_stride = cx.table_stride.max(1);
        let pages = cx.pages;
        let geo = cache_geometry(config);
        let page_bytes = page_bytes(config);
        let checkpoint_layout = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
            .map_err(|e| bad(format!("the sequence checkpoint layout: {e}")))?;
        let checkpoint_bytes = checkpoint_layout.total_bytes;
        let late = LateSkip::for_config(config);
        let frame = Frame::new(config, &layout.layers[0].expert_shape, max_rows)?;
        let selection = select::selection_layout(config, context);

        for layer in &layout.layers {
            layer.expert_shape.check().map_err(|e| bad(format!("expert shape: {e}")))?;
        }
        let weights_file =
            Weights::load(gguf, config).map_err(|e| ModelError::Invalid(e.to_string()))?;
        let weights = DeviceWeights::load(cx.device, &weights_file, layout, cx.ledger)?;
        drop(weights_file);
        let router_bias_host = (0..config.n_layer)
            .map(|l| weights.read_f32(layout.layers[l].router_bias, config.experts.count))
            .collect::<Result<Vec<_>, _>>()?;

        let map = placement::expert_map(gguf, config.n_layer)
            .map_err(|e| ModelError::Invalid(e.to_string()))?;
        placement::verify_expert_map(&map, &placement.shapes)
            .map_err(|e| ModelError::Invalid(e.to_string()))?;
        let reader = ares_io::Reader::open_gguf(gguf, ares_io::Config::default())
            .map_err(|e| bad(format!("opening the expert files: {e}")))?;
        let heat = opts.profile.as_ref().map(|profile| {
            let mut heat =
                ExpertHeat::new(config.n_layer, config.experts.count, StoreConfig::HEAT_DECAY);
            for layer in 0..config.n_layer {
                heat.layer_mut(layer).copy_from_slice(profile.layer(layer));
            }
            heat
        });
        let plan = StorePlan::new(
            placement.store_config(),
            &map,
            &reader,
            &placement.layers,
            heat.as_ref(),
        )
        .map_err(|e| bad(format!("planning the expert store: {e}")))?;
        if plan.n_layers() != config.n_layer || plan.n_experts() != config.experts.count {
            return Err(bad(format!(
                "the expert store plans {} layers of {} experts, the model has {} of {}",
                plan.n_layers(),
                plan.n_experts(),
                config.n_layer,
                config.experts.count
            )));
        }
        if plan.vram_bytes(0) > placement.vram_bytes {
            return Err(bad(format!(
                "the expert store's VRAM slots need {} bytes, the plan budgeted {}",
                plan.vram_bytes(0),
                placement.vram_bytes
            )));
        }
        if plan.ram_bytes() as u64 > placement.ram_reserved_bytes {
            return Err(bad(format!(
                "the expert store's RAM tier layout needs {} bytes, the plan reserved {}",
                plan.ram_bytes(),
                placement.ram_reserved_bytes
            )));
        }
        let ram_plan_bytes = plan.ram_bytes() as u64;
        let pools = plan.device_pools(0);
        let mut pinned_control = Ledger::new("pinned host control", u64::MAX);
        let slots = Slots::<B>::new(
            cx.device,
            &[],
            cx.ledger,
            &mut pinned_control,
            &pools,
            config.n_layer,
            config.experts.count as u32,
            u64::MAX,
        )
        .map_err(store_error)?;
        let mut region_ledger = Ledger::new("pinned host tier", ram_plan_bytes.max(4096));
        let region = HostRegion::pinned(cx.device.host(), &mut region_ledger, plan.ram_bytes())
            .map_err(store_error)?;
        let mut store =
            ExpertStore::new(plan, map, reader, vec![slots], region).map_err(store_error)?;
        if let Some(profile) = &opts.profile {
            for layer in 0..config.n_layer {
                store.set_heat(layer, profile.layer(layer));
            }
            fill_from_heat(&mut store, config.n_layer).map_err(store_error)?;
        }
        let prune = match &opts.expert_prune {
            Some(setup) => {
                crate::deepseek41::prune::validate_setup(config, setup)
                    .map_err(|e| bad(format!("expert pruning: {e}")))?;
                let mask =
                    Arc::new(PruneMask::<B>::new(cx.device, config.n_layer, config.experts.count)?);
                Some(PruneRuntime {
                    setup: setup.clone(),
                    mask,
                    mask_bytes: vec![0; config.n_layer * config.experts.count],
                    stats: PruneStats::default(),
                })
            }
            None => None,
        };

        // The per-slot state: every layer's converted window entry and the
        // partial compressor inputs of the ratio-2 source layers, laid out as
        // the checkpoint extent's regions.
        let window_offsets: Vec<u64> = (0..config.n_layer)
            .map(|layer| {
                checkpoint_layout
                    .window(layer)
                    .map(|region| region.offset)
                    .ok_or_else(|| bad(format!("layer {layer} has no checkpoint window")))
            })
            .collect::<Result<_, _>>()?;
        let mut pending_offsets = vec![None; config.n_layer];
        for (layer, &ratio) in a.compress_ratios.iter().enumerate() {
            if ratio > 1 && a.is_kv_source(layer) {
                pending_offsets[layer] =
                    Some(checkpoint_layout.pending(layer).map(|region| region.offset).ok_or_else(
                        || bad(format!("layer {layer} has no checkpoint pending input")),
                    )?);
            }
        }
        let slot_stride = checkpoint_layout.extent_bytes;
        let state_bytes = (slot_stride * max_slots as u64).max(64);
        let window_slot_scale = max_slots as u64 * checkpoint_layout.slot_entries;
        if window_slot_scale >= (1 << 30) {
            return Err(bad(format!(
                "{max_slots} slots of {} window entries do not fit the 30-bit window table",
                checkpoint_layout.slot_entries
            )));
        }
        let window_tables_bytes = (max_slots as u64 * 4).max(16);
        let key_bytes = key_table_bytes(max_slots, table_stride);
        let row_stage_bytes =
            (max_rows as u64 * config.n_layer as u64 * LAYER_STAGE_BYTES as u64).max(64);
        let embed_bytes = (max_rows as u64 * config.n_embd as u64 * 4).max(64);
        let engram_row_bytes = config.engram.as_ref().map_or(0, |e| {
            e.layers.len() as u64 * (e.cols() as u64 * engram::row_bytes(e).unwrap_or(0) as u64)
        });
        let engram_bytes = max_rows as u64 * engram_row_bytes;
        let scalar_bytes = (max_rows as u64 * 4).max(16);
        let route_logits_bytes = (config.experts.count as u64 * 4).max(16);
        let total = runtime_buffers_of(
            config,
            max_rows,
            max_slots,
            table_stride,
            &checkpoint_layout,
            &frame,
            &selection,
        );
        cx.ledger.reserve("DeepSeek-V4.1 runtime buffers", total)?;

        let device = cx.device;
        let state = B::DeviceBuffer::new(device, state_bytes)?;
        // SAFETY: `state` is a new allocation on the device of `cx.stream`;
        // zeroing it before any kernel or checkpoint reads it keeps a fresh
        // slot and the padding of a checkpoint extent deterministic.
        unsafe {
            cx.stream.fill(state.ptr(), 0, state_bytes as usize)?;
        }
        let window_tables = B::DeviceBuffer::new(device, window_tables_bytes)?;
        let mut window_entries = Vec::with_capacity(max_slots as usize * 4);
        for slot in 0..max_slots {
            let entry = (slot as u64 * checkpoint_layout.slot_entries) as u32;
            window_entries.extend_from_slice(&(entry | PAGE_ENTRY).to_le_bytes());
        }
        window_tables.write(0, &window_entries)?;
        let key_tables = B::DeviceBuffer::new(device, key_bytes as u64)?;
        key_tables.write(0, &vec![0u8; key_bytes])?;
        let keys_stage = B::PinnedBuffer::new(device, key_bytes)?;
        let key_host = vec![0u32; max_slots as usize * table_stride as usize];
        let row_stage = B::PinnedBuffer::new(device, row_stage_bytes as usize)?;
        let row_stage_dev = B::DeviceBuffer::new(device, row_stage_bytes)?;
        let embed_stage = B::PinnedBuffer::new(device, embed_bytes as usize)?;
        let embed_dev = B::DeviceBuffer::new(device, embed_bytes)?;
        let (engram_stage, engram_dev) = if config.engram.is_some() && engram_bytes > 0 {
            (
                Some(B::PinnedBuffer::new(device, engram_bytes as usize)?),
                Some(B::DeviceBuffer::new(device, engram_bytes)?),
            )
        } else {
            (None, None)
        };
        let positions_stage = B::PinnedBuffer::new(device, scalar_bytes as usize)?;
        let positions_dev = B::DeviceBuffer::new(device, scalar_bytes)?;
        let rot_stage = B::PinnedBuffer::new(device, scalar_bytes as usize)?;
        let rot_dev = B::DeviceBuffer::new(device, scalar_bytes)?;
        let scratch = B::DeviceBuffer::new(device, frame.bytes)?;
        let select_scalars_stage = B::PinnedBuffer::new(device, 16)?;
        let select_scalars_dev = B::DeviceBuffer::new(device, 16)?;
        let select_counts_stage = B::PinnedBuffer::new(device, 16)?;
        let select_cells_stage = B::PinnedBuffer::new(device, selection.cells_bytes as usize)?;
        let select_cells_dev = B::DeviceBuffer::new(device, selection.cells_bytes)?;
        let select_item_stage = B::PinnedBuffer::new(device, ATTN_ITEM_BYTES)?;
        let select_item_dev = B::DeviceBuffer::new(device, ATTN_ITEM_BYTES as u64)?;
        let select_ranges_stage = B::PinnedBuffer::new(device, selection.ranges_bytes as usize)?;
        let select_ranges_dev = B::DeviceBuffer::new(device, selection.ranges_bytes)?;
        let scores_dev = B::DeviceBuffer::new(device, selection.scores_bytes)?;
        let block_scores_dev = B::DeviceBuffer::new(device, selection.block_scores_bytes)?;
        let cand_mask_dev = B::DeviceBuffer::new(device, selection.mask_bytes)?;

        let a = &config.attention;
        let s = &a.rope_scaling;
        let freq_window = rope_frequencies(
            a.rope_dim,
            0,
            f64::from(a.rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        );
        let freq_comp = rope_frequencies(
            a.rope_dim,
            s.original_context,
            f64::from(a.compress_rope_freq_base),
            f64::from(s.factor),
            f64::from(s.beta_fast),
            f64::from(s.beta_slow),
        );
        let freq_bytes = rope_frequency_bytes(config);
        let rope_freq_window = B::DeviceBuffer::new(device, freq_bytes)?;
        rope_freq_window.write(0, &f64_bytes(&freq_window))?;
        let rope_freq_comp = B::DeviceBuffer::new(device, freq_bytes)?;
        rope_freq_comp.write(0, &f64_bytes(&freq_comp))?;
        let route_logits_stage = B::PinnedBuffer::new(device, route_logits_bytes as usize)?;
        let ds4 = <B::DeepSeek41Kernels as ares_gpu::DeepSeek41Kernels<B>>::load(device)?;
        let experts = <B::ExpertKernels as ares_gpu::ExpertKernels<B>>::load(device)?;
        let cache = EngramCache {
            budget: placement.row_cache,
            limit: placement.row_cache_requested,
            report: Some(row_cache_report.clone()),
        };
        let engram = EngramFeed::open_with_cache(gguf, config, cache, max_slots, &[])
            .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;

        let mut kv_offsets = Vec::with_capacity(layout.sources);
        let mut key_offsets = Vec::with_capacity(layout.sources);
        let entry_bytes = layout.kv_entry_bytes;
        let key_slot = layout.key_slot_bytes;
        let kv_total = layout.sources as u64 * pages as u64 * entry_bytes;
        for s in 0..layout.sources {
            kv_offsets.push(s as u64 * pages as u64 * entry_bytes);
            key_offsets.push(kv_total + s as u64 * pages as u64 * key_slot);
        }
        let pinned_bytes = placement.fixed_pinned + placement.row_cache as u64 + ram_plan_bytes;
        let checkpoint = Checkpoint {
            extents: vec![Extent { base: state.ptr(), stride: slot_stride, bytes: slot_stride }],
            host: checkpoint_layout.host_bytes,
        };
        let places = Places::new(cx.device, cx.ram, checkpoint.bytes(), cx.checkpoints, false)?;
        let slots = vec![SlotHostState::new(config); max_slots as usize];
        Ok(Self {
            config: config.clone(),
            late,
            context,
            max_rows,
            max_slots,
            table_stride,
            pages,
            page_bytes,
            layout: layout.clone(),
            geo,
            checkpoint_bytes,
            pinned_bytes,
            checkpoint_layout,
            checkpoint,
            places,
            weights,
            store,
            prune,
            frame,
            ds4,
            experts,
            rope_freq_window,
            rope_freq_comp,
            router_bias_host,
            route_logits_stage,
            faults: Vec::new(),
            scratch,
            state,
            slot_stride,
            window_offsets,
            pending_offsets,
            window_tables,
            key_tables,
            key_host,
            keys_stage,
            row_stage,
            row_stage_dev,
            embed_stage,
            embed_dev,
            engram_stage,
            engram_dev,
            engram,
            engram_row_bytes,
            positions_stage,
            positions_dev,
            rot_stage,
            rot_dev,
            rows: rows.clone(),
            slots,
            kv_offsets,
            key_offsets,
            selection,
            select_scalars_stage,
            select_scalars_dev,
            select_counts_stage,
            select_cells_stage,
            select_cells_dev,
            select_item_stage,
            select_item_dev,
            select_ranges_stage,
            select_ranges_dev,
            scores_dev,
            block_scores_dev,
            cand_mask_dev,
        })
    }

    /// The layout of this part's checkpoint bytes.
    pub fn checkpoint_layout(&self) -> &DeviceCheckpointLayout {
        &self.checkpoint_layout
    }

    /// The faults found in the step enqueued last, including the checkpoint
    /// places whose memory had no room.
    pub fn take_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.places.take_refused(&mut self.faults);
        out.append(&mut self.faults);
    }

    /// Drops the faults of a failed step.
    pub fn clear_faults(&mut self) {
        self.faults.clear();
    }

    fn at(&self, offset: u64) -> DevicePtr {
        self.scratch.ptr().offset(offset)
    }

    fn dense(&self, at: u64) -> DevicePtr {
        self.weights.dense_at(at)
    }

    fn mat(&self, m: &MatInfo) -> DevicePtr {
        self.weights.mat(m)
    }

    fn pending_ptr(&self, slot: u32, layer: usize) -> Option<DevicePtr> {
        let at = self.pending_offsets[layer]?;
        Some(self.state.ptr().offset(slot as u64 * self.slot_stride + at))
    }

    fn window_pool_base(&self, layer: usize) -> DevicePtr {
        self.state.ptr().offset(self.window_offsets[layer])
    }

    fn source_index(&self, layer: usize) -> Option<usize> {
        let a = &self.config.attention;
        let source = (*a.kv_source_of.get(layer)?)?;
        a.kv_source_layers.iter().position(|&l| l == source)
    }

    fn source_pool(&self, pages: DevicePtr, layer: usize) -> Option<DevicePtr> {
        let index = self.source_index(layer)?;
        Some(pages.offset(self.kv_offsets[index]))
    }

    fn key_pool(&self, pages: DevicePtr, layer: usize) -> Option<DevicePtr> {
        let a = &self.config.attention;
        let index = a.kv_source_layers.iter().position(|&l| l == layer)?;
        Some(pages.offset(self.key_offsets[index]))
    }

    fn matvec(
        &self,
        step: &StepContext<'_, B>,
        mat: &MatInfo,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        self.matvec_raw(step, mat.ty, self.mat(mat), mat.n_in, mat.n_out, x, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_raw(
        &self,
        step: &StepContext<'_, B>,
        ty: GgmlType,
        w: DevicePtr,
        n_in: u32,
        n_out: u32,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let act = self.at(self.frame.act);
        // SAFETY: `x` is a row of `n_in` f32 values, `act` is the scratch
        // sized for the widest input, and the kernel writes the prepared form
        // before the product reads it on the same stream.
        unsafe {
            step.kernels.quantize_activations(step.stream, x, act, n_in, 1)?;
            self.ds4.matvec_precise(step.stream, ty, w, act, y, n_in, n_out, 1)?;
        }
        Ok(())
    }

    /// Builds the token rotary table into the scratch table for the layer's
    /// compression ratio class (`compressed`: the compressed frequencies).
    fn rope_table(
        &self,
        step: &StepContext<'_, B>,
        compressed: bool,
        positions: DevicePtr,
        indexer: bool,
    ) -> Result<(), ModelError> {
        let a = &self.config.attention;
        let s = &a.rope_scaling;
        let table = self.at(self.frame.rope);
        // SAFETY: `positions` holds one i32 position, `table` has room for
        // `rot/2` pairs, both on the stream's device.
        unsafe {
            if indexer {
                self.ds4.indexer_rope_table(
                    step.stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    1,
                    a.compress_rope_freq_base,
                    s.factor,
                    s.original_context as u32,
                    s.beta_fast,
                    s.beta_slow,
                )?;
            } else {
                let freqs = if compressed {
                    self.rope_freq_comp.ptr()
                } else {
                    self.rope_freq_window.ptr()
                };
                self.ds4.rope_table_f64(
                    step.stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    1,
                    freqs,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueues one step of up to `max_rows` rows on the stream.
    pub fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let record = &step.record;
        self.faults.clear();
        let rows = record.rows() as usize;
        if rows > self.max_rows as usize {
            return Err(ModelError::Invalid(format!(
                "a step of {rows} rows; this part holds {}",
                self.max_rows
            )));
        }
        if record.drafts_only()
            || (0..record.segments()).any(|i| record.tree(i) || record.model_drafts(i))
        {
            return Err(ModelError::Invalid(
                "DeepSeek-V4.1 minimal runtime: draft windows, draft trees and model drafts are not supported"
                    .into(),
            ));
        }
        let mut replay_rows = Vec::new();
        for i in 0..record.segments() {
            if record.replay(i) {
                let segment = record.segment(i);
                if !segment.direct {
                    return Err(ModelError::Invalid(format!("replay segment {i} is not direct")));
                }
                replay_rows.push(segment.row0..segment.row0 + segment.n_rows);
            }
        }
        if step.bytes_per_page != self.page_bytes {
            return Err(ModelError::Invalid(format!(
                "the page pool holds {} bytes a page, the runtime gave {}",
                self.page_bytes, step.bytes_per_page
            )));
        }
        let n = self.config.n_embd as u32;
        let n_layer = self.config.n_layer;
        let n_vocab = self.config.n_vocab as u32;

        // Apply the page-table changes to the key-table mirror. The key
        // kernels take plain slots, while the attention kernels take the
        // entry with PAGE_ENTRY set, so the mirror is masked.
        for (update, range) in record.table_updates() {
            let first = update.first as usize;
            let count = update.count as usize;
            if update.slot >= self.max_slots || first + count > self.table_stride as usize {
                return Err(ModelError::Invalid(format!(
                    "page-table update {update:?} is outside {} slots of {} entries",
                    self.max_slots, self.table_stride
                )));
            }
            for (j, at) in range.enumerate() {
                let entry = record.entry(at);
                let page = entry & !PAGE_ENTRY;
                if page >= self.pages {
                    return Err(ModelError::Invalid(format!(
                        "page-table entry {entry:#x} names page {page}, the pool has {}",
                        self.pages
                    )));
                }
                self.key_host[update.slot as usize * self.table_stride as usize + first + j] = page;
            }
        }
        let key_bytes = self.key_host.len() * 4;
        {
            let dst = &mut self.keys_stage[..key_bytes];
            for (i, &word) in self.key_host.iter().enumerate() {
                dst[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the pinned buffer holds `key_bytes` bytes and is not changed
        // until this step has run; the device table has the same size.
        unsafe {
            step.stream.copy_from_host(
                self.key_tables.ptr(),
                self.keys_stage.as_ptr(),
                key_bytes,
            )?;
        }
        // The prefix cache's copies run after the table updates and before the
        // rows: saves, page copies, restores.
        slots::enqueue_copies(self, step.stream, step.pages, record)?;
        if rows == 0 {
            return Ok(None);
        }

        // Which rows want logits, in the record's run order.
        let mut wanted = vec![None; rows];
        let mut ordinal = 0u32;
        for run in 0..record.runs() {
            let (first, count) = record.run(run);
            for off in 0..count {
                let r = (first + off) as usize;
                if r >= rows {
                    return Err(ModelError::Invalid(format!(
                        "a logit run names row {r} past {rows} rows"
                    )));
                }
                if wanted[r].is_none() {
                    wanted[r] = Some(ordinal);
                    ordinal += 1;
                }
            }
        }

        let mut row_distance = vec![0u32; rows];
        for i in 0..record.segments() {
            let segment = record.segment(i);
            let after = record.segment_rows_to_anchor(i);
            for k in 0..segment.n_rows {
                let r = segment.row0 as usize + k as usize;
                if r < rows {
                    row_distance[r] = late::distance_to_anchor(after, segment.n_rows, k);
                }
            }
        }

        let mut expected: Vec<usize> = self.slots.iter().map(SlotHostState::position).collect();
        let mut metas: Vec<RowMeta> = Vec::with_capacity(rows);
        for (r, wanted_row) in wanted.iter().copied().enumerate().take(rows) {
            let row = record.row(r as u32);
            if row.slot as usize >= self.max_slots as usize {
                return Err(ModelError::Invalid(format!(
                    "row {r} names slot {}, this part has {}",
                    row.slot, self.max_slots
                )));
            }
            if row.token >= n_vocab {
                return Err(ModelError::Invalid(format!(
                    "row {r} names token {} of a vocabulary of {n_vocab}",
                    row.token
                )));
            }
            if row.position as usize >= self.context as usize {
                return Err(ModelError::Invalid(format!(
                    "row {r} is at cell {} beyond the context of {}",
                    row.position, self.context
                )));
            }
            let mut skip = false;
            if row.position != 0 {
                let next = expected[row.slot as usize] as u32;
                if next != row.position {
                    SequenceFault::add_to(
                        &mut self.faults,
                        SequenceFault::new(
                            row.slot,
                            format!(
                                "the row starts at cell {} and the slot's sequence expects {next}",
                                row.position
                            ),
                        ),
                    );
                    skip = true;
                }
            }
            if !skip {
                expected[row.slot as usize] = row.position as usize + 1;
            }
            let replay = replay_rows.iter().any(|range| range.contains(&(r as u32)));
            metas.push(RowMeta {
                slot: row.slot,
                pos: row.position,
                token: row.token,
                wanted: wanted_row,
                replay,
                distance: row_distance[r],
                skip,
            });
        }

        // Stage the token embeddings in the host-pinned buffer.
        let embed_row = n as usize * 4;
        let mut decoded = vec![0.0f32; n as usize];
        for (r, meta) in metas.iter().enumerate() {
            self.rows
                .decode(meta.token, &mut decoded)
                .map_err(|e| ModelError::Invalid(e.to_string()))?;
            let at = r * embed_row;
            for (j, &v) in decoded.iter().enumerate() {
                self.embed_stage[at + 4 * j..at + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        // Stage the Engram rows of every non-skipped row (the feed advances as
        // the tokens are asked, in the row order of the step).
        if self.config.engram.is_some() {
            let row_bytes = self.engram_row_bytes as usize;
            for (r, meta) in metas.iter_mut().enumerate() {
                if meta.skip {
                    continue;
                }
                let slot = meta.slot;
                if let Some(fault) = self
                    .engram
                    .begin_sequence(slot, meta.pos)
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?
                {
                    SequenceFault::add_to(&mut self.faults, fault);
                    meta.skip = true;
                    continue;
                }
                self.engram
                    .ask(&[(slot, &[meta.token])])
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                while !self.engram.is_done() {
                    self.engram.poll();
                    std::thread::yield_now();
                }
                let staged = self
                    .engram
                    .rows()
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                let layers = self.config.engram.as_ref().map_or(0, |e| e.layers.len());
                let layer_bytes = (self.engram_row_bytes as usize) / layers.max(1);
                for layer_index in 0..layers {
                    let bytes = staged
                        .layer(layer_index)
                        .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                    if bytes.len() != layer_bytes {
                        return Err(ModelError::Invalid(format!(
                            "Engram layer {layer_index} staged {} bytes, expected {layer_bytes}",
                            bytes.len()
                        )));
                    }
                    let at = r * row_bytes + layer_index * layer_bytes;
                    self.engram_stage
                        .as_mut()
                        .expect("Engram staging exists when Engram is configured")
                        [at..at + layer_bytes]
                        .copy_from_slice(bytes);
                }
                self.engram
                    .advance(slot, &[meta.token])
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
            }
        }

        // Advance the host state that checkpoints carry over every row that
        // runs, replay rows included: the window tokens and the recent Engram
        // ids.
        for meta in metas.iter_mut().filter(|meta| !meta.skip) {
            let slot = meta.slot as usize;
            if meta.pos == 0 {
                self.slots[slot].reset();
            }
            if self.slots[slot].position() != meta.pos as usize {
                let expected = self.slots[slot].position();
                SequenceFault::add_to(
                    &mut self.faults,
                    SequenceFault::new(
                        meta.slot,
                        format!(
                            "the row starts at cell {} and the slot's sequence expects {expected}",
                            meta.pos
                        ),
                    ),
                );
                meta.skip = true;
                continue;
            }
            self.slots[slot]
                .push_token(&self.config, meta.token)
                .map_err(|e| ModelError::Invalid(format!("sequence host state: {e}")))?;
        }

        // Stage the static attention descriptions: the window item with its
        // range, the AttnRow and its row-id. The compressed item and the
        // selected cells' ranges are staged per row and layer when the
        // indexer selection is known (see `Part::select_cells_for_row`).
        let window_cap = self.config.attention.sliding_window;
        let top_k = self.config.attention.indexer.top_k;
        for (r, meta) in metas.iter().enumerate() {
            let pos = meta.pos;
            let slot = meta.slot;
            let window_rows = (pos as usize + 1).min(window_cap) as u32;
            let row_base = r * n_layer * LAYER_STAGE_BYTES;
            let pos_at = r * 4;
            self.positions_stage[pos_at..pos_at + 4].copy_from_slice(&pos.to_le_bytes());
            let rot = (pos / 2) * 2;
            self.rot_stage[pos_at..pos_at + 4].copy_from_slice(&rot.to_le_bytes());
            for layer in 0..n_layer {
                let base = row_base + layer * LAYER_STAGE_BYTES;
                let stage = &mut self.row_stage[base..base + LAYER_STAGE_BYTES];
                stage.fill(0);
                let ratio = self.config.attention.compress_ratios[layer];
                let cells = select::visible_cells(pos, ratio);
                let n_slots = if ratio > 0 && cells > 0 && top_k > 0 { 2 } else { 1 };
                let window_fields = AttnItemFields {
                    table: slot,
                    ranges_off: 0,
                    n_ranges: 1,
                    total: window_rows,
                    flags: ITEM_CONVERTED,
                    slot: 0,
                };
                if !select::write_attn_item(
                    &mut stage[LAYER_ITEMS_OFF..LAYER_ITEMS_OFF + ATTN_ITEM_BYTES],
                    window_fields,
                ) {
                    return Err(ModelError::Invalid(
                        "the attention item stage is too small".into(),
                    ));
                }
                // Range: window [0, window_rows).
                put_u32(stage, LAYER_RANGES_OFF, 0);
                put_u32(stage, LAYER_RANGES_OFF + 4, window_rows);
                put_u32(stage, LAYER_RANGES_OFF + 8, 0);
                // AttnRow: table, pos, slot_base, n_slots.
                put_u32(stage, LAYER_ROW_OFF, slot * self.table_stride);
                put_u32(stage, LAYER_ROW_OFF + 4, pos);
                put_u32(stage, LAYER_ROW_OFF + 8, 0);
                put_u32(stage, LAYER_ROW_OFF + 12, n_slots as u32);
                // row_ids[0] = 0
                put_u32(stage, LAYER_ROW_IDS_OFF, 0);
            }
        }

        // Upload the staged inputs once, before any row's kernels.
        let embed_bytes = (rows * n as usize * 4) as u64;
        let stage_bytes = (rows * n_layer * LAYER_STAGE_BYTES) as u64;
        let rows_bytes = (rows * 4) as u64;
        let engram_bytes =
            if self.config.engram.is_some() { (rows as u64) * self.engram_row_bytes } else { 0 };
        // SAFETY: every source is pinned memory filled above and not rewritten
        // until this step has run; every destination has the same size.
        unsafe {
            step.stream.copy_from_host(
                self.embed_dev.ptr(),
                self.embed_stage.as_ptr(),
                embed_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.row_stage_dev.ptr(),
                self.row_stage.as_ptr(),
                stage_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.positions_dev.ptr(),
                self.positions_stage.as_ptr(),
                rows_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.rot_dev.ptr(),
                self.rot_stage.as_ptr(),
                rows_bytes as usize,
            )?;
            if engram_bytes > 0 {
                step.stream.copy_from_host(
                    self.engram_dev.as_ref().expect("Engram staging").ptr(),
                    self.engram_stage.as_ref().expect("Engram staging").as_ptr(),
                    engram_bytes as usize,
                )?;
            }
        }

        // Run each row's layers in order on the stream. One row is one expert
        // store step in the minimal runtime: its route record is read and its
        // misses resolved synchronously before each layer's expert kernel.
        let mut any_wanted = false;
        for (r, meta) in metas.iter().enumerate() {
            if meta.skip {
                continue;
            }
            if meta.wanted.is_some() {
                any_wanted = true;
            }
            self.store.begin_step().map_err(store_error)?;
            self.store.device_mut(0).fence(step.stream).map_err(store_error)?;
            self.prepare_prune();
            let result = self.enqueue_row(step, r, meta, &metas);
            if result.is_ok() {
                step.stream.synchronize()?;
                self.store.end_step().map_err(store_error)?;
            } else {
                let _ = step.stream.synchronize();
                let _ = self.store.end_step();
            }
            result?;
        }
        if !any_wanted {
            return Ok(None);
        }
        Ok(Some(Logits { ptr: self.at(self.frame.logits), stride: n_vocab, first_token: 0 }))
    }

    /// Builds the pruning mask of the tiers at the start of a row's store
    /// step and keeps its bytes on the host for the host-side pruning.
    fn prepare_prune(&mut self) {
        let Self { prune, store, config, .. } = self;
        let Some(prune) = prune else { return };
        prune.mask.build_layers(store, config.n_layer, false);
        prune.mask.copy_current(&mut prune.mask_bytes);
    }

    /// What the routers pruned since the last call.
    pub fn take_prune_stats(&mut self) -> PruneStats {
        self.prune.as_mut().map(|p| std::mem::take(&mut p.stats)).unwrap_or_default()
    }

    /// The forward pass of one row through every layer.
    fn enqueue_row(
        &mut self,
        step: &StepContext<'_, B>,
        r: usize,
        meta: &RowMeta,
        _metas: &[RowMeta],
    ) -> Result<(), ModelError> {
        let n = self.config.n_embd;
        let hc = self.config.hyper_connection.count;
        let n_layer = self.config.n_layer;
        let eps = self.config.rms_eps;
        let hc_eps = self.config.hyper_connection.epsilon;
        let wide = self.config.wide();
        let sinkhorn = self.config.hyper_connection.sinkhorn_iterations as u32;
        let h = self.at(self.frame.residual);
        let h2 = self.at(self.frame.residual2);
        let pre_lag = self.at(self.frame.pre);
        let pre_a = self.at(self.frame.pre_a);
        let stream = step.stream;
        let slot = meta.slot;
        let pos = meta.pos;
        let embed_at = r as u64 * n as u64 * 4;

        // Residual streams start as the token embedding rounded to bf16.
        // SAFETY: the staged embedding row and `h` hold one row's values; the
        // row's buffers are sized by `Frame`.
        unsafe {
            self.ds4.embed_streams(
                stream,
                self.embed_dev.ptr().offset(embed_at),
                h,
                1,
                n as u32,
                hc as u32,
            )?;
            self.ds4.init_pre(stream, pre_lag, 1, hc as u32)?;
        }

        let mut selected = Selected::default();
        let late = self.late;
        let distance = if meta.wanted.is_some() { 0 } else { meta.distance };
        for layer in 0..n_layer {
            let work = match late {
                Some(late) => late.work(layer, distance, meta.replay),
                None => LayerWork::Full,
            };
            if work == LayerWork::Skip {
                break;
            }
            let lw = self.layout.layers[layer].clone();
            let ratio = self.config.attention.compress_ratios[layer];
            // Engram on the layers that apply it.
            if let Some(ef) = &lw.engram {
                let e = self.config.engram.as_ref().expect("Engram layout with configuration");
                let row_bytes = engram::row_bytes(e)
                    .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?;
                let cols = e.cols();
                let layer_at = r as u64 * self.engram_row_bytes
                    + ef.layer_index as u64 * (cols * row_bytes) as u64;
                let staged =
                    self.engram_dev.as_ref().expect("Engram staging").ptr().offset(layer_at);
                let rows_out = self.at(self.frame.engram_rows);
                let kv_out = self.at(self.frame.engram_kv);
                // SAFETY: staged holds `cols` IQ4_NL rows of the layer, the
                // outputs have the sizes the Enram kernels read and write.
                unsafe {
                    self.ds4.engram_dequant(
                        stream,
                        staged,
                        rows_out,
                        cols as u32,
                        row_bytes as u32,
                        e.row_dim as u32,
                        GgmlType::IQ4_NL,
                    )?;
                    self.matvec(step, &ef.kv, rows_out, kv_out)?;
                    self.ds4.engram_gate(
                        stream,
                        h,
                        kv_out,
                        self.dense(ef.gate),
                        hc as u32,
                        n as u32,
                        1,
                        eps,
                    )?;
                }
            }

            if work == LayerWork::SourceOnly {
                let x = self.at(self.frame.x);
                // SAFETY: `h` holds the residual streams, `pre_lag` the
                // incoming mixer gates, and `x` has room for one normed row.
                unsafe {
                    self.ds4.hc_pre_norm(
                        stream,
                        h,
                        pre_lag,
                        self.dense(lw.attn_norm),
                        n as u32,
                        hc as u32,
                        1,
                        eps,
                        x,
                    )?;
                }
                self.attention(
                    step,
                    r,
                    layer,
                    slot,
                    pos,
                    ratio,
                    meta.replay,
                    x,
                    &mut selected,
                    true,
                )?;
                break;
            }

            // Attention half: mixes -> pre-norm -> attention -> hc_post.
            let mixes = self.at(self.frame.mixes);
            let post = self.at(self.frame.post);
            let comb = self.at(self.frame.comb);
            let x = self.at(self.frame.x);
            // SAFETY: the scratch buffers are sized by `Frame`, the weights
            // live in the arena, and the kernels run in stream order.
            unsafe {
                self.ds4.hc_mix(
                    stream,
                    h,
                    self.mat(&lw.hc_attn_fn),
                    wide as u32,
                    (hc * (2 + hc)) as u32,
                    1,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_attn_scale),
                    self.dense(lw.hc_attn_base),
                    hc as u32,
                    sinkhorn,
                    hc_eps,
                    1,
                    pre_a,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h,
                    pre_lag,
                    self.dense(lw.attn_norm),
                    n as u32,
                    hc as u32,
                    1,
                    eps,
                    x,
                )?;
            }

            self.attention(step, r, layer, slot, pos, ratio, meta.replay, x, &mut selected, false)?;

            let attn_out = self.at(self.frame.attn_out);
            // SAFETY: as above: all scratch and weights are alive and sized.
            unsafe {
                self.ds4.hc_post(stream, attn_out, h, post, comb, n as u32, hc as u32, 1, h2)?;
                self.ds4.hc_mix(
                    stream,
                    h2,
                    self.mat(&lw.hc_ffn_fn),
                    wide as u32,
                    (hc * (2 + hc)) as u32,
                    1,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_ffn_scale),
                    self.dense(lw.hc_ffn_base),
                    hc as u32,
                    sinkhorn,
                    hc_eps,
                    1,
                    pre_lag,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h2,
                    pre_a,
                    self.dense(lw.ffn_norm),
                    n as u32,
                    hc as u32,
                    1,
                    eps,
                    x,
                )?;
            }

            self.moe(step, layer, x)?;

            let moe_out = self.at(self.frame.moe_out);
            // SAFETY: as above.
            unsafe {
                self.ds4.hc_post(stream, moe_out, h2, post, comb, n as u32, hc as u32, 1, h)?;
            }
        }

        if let Some(ordinal) = meta.wanted {
            // Final hyper-connection mix and output norm.
            let final_x = self.at(self.frame.x);
            // SAFETY: `pre_lag` holds the last layer's ffn pre gates;
            // `final_x` has room for one row of `n_embd` values.
            unsafe {
                self.ds4.hc_pre_norm(
                    stream,
                    h,
                    pre_lag,
                    self.dense(self.layout.output_norm),
                    n as u32,
                    hc as u32,
                    1,
                    eps,
                    final_x,
                )?;
            }
            let logits = self
                .at(self.frame.logits)
                .offset(u64::from(ordinal) * u64::from(self.config.n_vocab as u32) * 4);
            self.matvec(step, &self.layout.output, final_x, logits)?;
        }
        Ok(())
    }

    /// The attention of one layer for one row: the sliding window and the
    /// compressed cells selected by the indexer, reusing the last selection
    /// on layers that are not indexer sources.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        step: &StepContext<'_, B>,
        r: usize,
        layer: usize,
        slot: u32,
        pos: u32,
        ratio: usize,
        replay: bool,
        x: DevicePtr,
        selected: &mut Selected,
        source_only: bool,
    ) -> Result<(), ModelError> {
        let eps = self.config.rms_eps;
        let n = self.config.n_embd;
        let n_head = self.config.attention.n_head;
        let head_dim = self.config.attention.head_dim;
        let q_dim = n_head * head_dim;
        let rope_dim = self.config.attention.rope_dim;
        let q_lora_rank = self.config.attention.q_lora_rank;
        let sliding_window = self.config.attention.sliding_window;
        let output_groups = self.config.attention.output_groups;
        let output_lora_rank = self.config.attention.output_lora_rank;
        let top_k = self.config.attention.indexer.top_k;
        let indexer_heads = self.config.attention.indexer.n_head as u32;
        let indexer_key_dim = self.config.attention.indexer.key_dim as u32;
        let is_kv_source = self.config.attention.is_kv_source(layer);
        let is_indexer_source = self.config.attention.is_indexer_source(layer);
        let source_layer = self.config.attention.kv_source_of[layer].unwrap_or(layer);
        let lw = self.layout.layers[layer].clone();
        let stream = step.stream;
        let qr = self.at(self.frame.qr);
        let qr_norm = self.at(self.frame.qr_norm);
        let q = self.at(self.frame.q);
        let kv = self.at(self.frame.kv);
        let o = self.at(self.frame.o);
        let joined = self.at(self.frame.joined);
        let attn_out = self.at(self.frame.attn_out);
        let rope = self.at(self.frame.rope);
        let pos_ptr = self.positions_dev.ptr().offset(r as u64 * 4);
        let rot_ptr = if ratio > 1 { self.rot_dev.ptr().offset(r as u64 * 4) } else { pos_ptr };

        if !source_only {
            // Queries: q_a -> q_a_norm -> q_b -> RoPE.
            self.matvec(step, &lw.q_a, x, qr)?;
            // SAFETY: qr holds one row of q_lora_rank values, qr_norm/q/rope are
            // scratch sized for one row.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    qr,
                    1,
                    q_lora_rank as u32,
                    q_lora_rank as u64,
                    Some(self.dense(lw.q_a_norm)),
                    eps,
                    0,
                    1,
                    None,
                    false,
                    0,
                    Some(qr_norm),
                    q_lora_rank as u64,
                )?;
            }
            self.matvec(step, &lw.q_b, qr_norm, q)?;
            self.rope_table(step, ratio > 0, pos_ptr, false)?;
            // SAFETY: q has n_head heads of head_dim values; the rope table has
            // one row.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    q,
                    n_head as u32,
                    head_dim as u32,
                    head_dim as u64,
                    None,
                    eps,
                    rope_dim as u32,
                    n_head as u32,
                    Some(rope),
                    false,
                    0,
                    None,
                    0,
                )?;
            }

            // Shared K/V: kv -> rms norm -> RoPE -> fp8 rounding.
            self.matvec(step, &lw.kv, x, kv)?;
            // SAFETY: as above; kv has one vector of head_dim values.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    kv,
                    1,
                    head_dim as u32,
                    head_dim as u64,
                    Some(self.dense(lw.kv_a_norm)),
                    eps,
                    rope_dim as u32,
                    1,
                    Some(rope),
                    false,
                    1,
                    None,
                    0,
                )?;
            }
            let window_cap = sliding_window as u32;
            let ring = pos % window_cap;
            // Store the raw window row into the layer's per-slot converted entry.
            // SAFETY: the window pool slot and table entry exist for `slot`; the
            // geometry is the same converted f16 geometry as the pages.
            unsafe {
                self.ds4.store_entry_rows(
                    stream,
                    kv,
                    1,
                    head_dim as u32,
                    head_dim as u64,
                    None,
                    ring,
                    0,
                    self.window_tables.ptr(),
                    slot,
                    None,
                    self.window_pool_base(layer),
                    &self.geo,
                )?;
            }
        }
        // Compressor of a source layer, and the indexer keys it owns.
        if ratio > 0 && is_kv_source {
            let comp = lw.compressor.ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: source layer has no compressor"))
            })?;
            let ck = self.at(self.frame.compress_kv);
            let cg = self.at(self.frame.compress_gate);
            let latent = self.at(self.frame.latent);
            let mut new_cell: Option<u32> = None;
            if ratio == 1 {
                self.matvec(step, &comp.kv, x, ck)?;
                // SAFETY: ck holds one row of head_dim values, latent receives
                // the normalized latent row; compressor weights are in the arena.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        DevicePtr::NULL,
                        self.dense(comp.norm),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        1,
                        i64::from(pos),
                        1,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos);
            } else if pos.is_multiple_of(2) {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                // SAFETY: both buffers hold one row of n_embd f32 values.
                unsafe {
                    stream.copy(pending, x, n * 4)?;
                }
            } else {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                self.matvec(step, &comp.kv, pending, ck)?;
                self.matvec(step, &comp.kv, x, ck.offset(head_dim as u64 * 4))?;
                let gate = comp.gate.ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: ratio 2 compressor has no gate"))
                })?;
                self.matvec(step, &gate, pending, cg)?;
                self.matvec(step, &gate, x, cg.offset(head_dim as u64 * 4))?;
                let kv_state = self.at(self.frame.compress_kv_state);
                let gate_state = self.at(self.frame.compress_gate_state);
                // SAFETY: the two projected rows and state buffers hold ratio
                // (2) rows of head_dim values; latent receives one row.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        cg,
                        self.dense(comp.norm),
                        kv_state,
                        gate_state,
                        2,
                        i64::from(pos - 1),
                        2,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos / 2);
            }
            // Replay rows read the compressed cells and indexer keys that the
            // cached pages hold and write neither; the compressor still runs
            // to advance the pending input and the scratch.
            if let Some(cell) = new_cell.filter(|_| !replay) {
                if let Some(ix) = lw.indexer
                    && let (Some(k_mat), Some(k_norm)) = (ix.k, ix.k_norm)
                {
                    let k_idx = self.at(self.frame.k_idx);
                    self.matvec(step, &k_mat, latent, k_idx)?;
                    self.rope_table(step, true, rot_ptr, true)?;
                    let key_pool = self.key_pool(step.pages, source_layer).ok_or_else(|| {
                        ModelError::Invalid(format!("layer {source_layer}: no key pool"))
                    })?;
                    // SAFETY: the key kernel reads one raw key row, the norm
                    // vector and the rotary table, and writes into the key pool
                    // slot the mirrored table names.
                    unsafe {
                        self.ds4.indexer_key_finish(
                            stream,
                            k_idx,
                            self.dense(k_norm),
                            rope,
                            self.key_tables.ptr(),
                            key_pool,
                            slot * self.table_stride,
                            cell,
                            1,
                            indexer_key_dim,
                            rope_dim as u32,
                            eps,
                        )?;
                    }
                }
                self.rope_table(step, true, rot_ptr, false)?;
                // SAFETY: `latent` holds one normalized cell; the finishing
                // kernel rotates its last rope_dim values and rounds it to fp4.
                unsafe {
                    self.ds4.finish_exact(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        eps,
                        rope_dim as u32,
                        1,
                        Some(rope),
                        false,
                        2,
                        None,
                        0,
                    )?;
                }
                let pool = self.source_pool(step.pages, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
                })?;
                // SAFETY: the source's page table names a slot of the pool;
                // `cell` is a completed compressed cell of this sequence.
                unsafe {
                    self.ds4.store_entry_rows(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        cell,
                        0,
                        step.tables,
                        slot * self.table_stride,
                        None,
                        pool,
                        &self.geo,
                    )?;
                }
            }
        }
        if source_only {
            return Ok(());
        }

        let cells = select::visible_cells(pos, ratio);

        // Indexer query of an indexer source layer, then its scores,
        // candidate mask (on the candidate source layer) and top-k cells.
        if ratio > 0 && is_indexer_source {
            let ix = lw.indexer.ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: indexer source has no indexer weights"))
            })?;
            let iq = self.at(self.frame.iq);
            self.matvec(step, &ix.q_b, qr_norm, iq)?;
            self.rope_table(step, true, pos_ptr, true)?;
            // SAFETY: qi is one row of indexer heads, the rope table one row.
            unsafe {
                self.ds4.indexer_query_finish(
                    stream,
                    iq,
                    rope,
                    iq,
                    1,
                    indexer_heads,
                    indexer_key_dim,
                    rope_dim as u32,
                )?;
            }
            if cells > 0 && top_k > 0 {
                self.select_cells_for_row(step, layer, ix, source_layer, slot, cells, x, selected)?;
            } else {
                selected.ready = true;
                selected.count = 0;
            }
        }

        // Attention over the window and the selected compressed cells of the source.
        let need_comp = ratio > 0 && cells > 0 && top_k > 0;
        let n_cells = if need_comp {
            if !selected.ready || selected.count == 0 {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: compressed attention at position {pos} has no indexer selection"
                )));
            }
            selected.count
        } else {
            0
        };
        let win_rows = (pos as usize + 1).min(sliding_window) as u32;
        let win_pool = self.window_pool_base(layer).offset(u64::from(slot) * self.slot_stride);
        let comp_pool = if n_cells > 0 {
            self.source_pool(step.pages, layer).ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
            })?
        } else {
            DevicePtr::NULL
        };
        let cells_ptr = if n_cells > 0 { self.select_cells_dev.ptr() } else { DevicePtr::NULL };
        // SAFETY: the window and compressed pools hold the f16 rows the indices
        // name; q, sinks and o are the row's scratch, and the selected cells lie
        // in the step's page table.
        unsafe {
            self.ds4.attn_exact(
                stream,
                q,
                self.dense(lw.attn_sinks),
                win_pool,
                pos,
                sliding_window as u32,
                win_rows,
                comp_pool,
                step.tables,
                slot * self.table_stride,
                self.layout.kv_entry_bytes as u32,
                (head_dim as u32) * 2,
                cells_ptr,
                n_cells,
                o,
            )?;
        }
        self.rope_table(step, ratio > 0, pos_ptr, false)?;
        // SAFETY: `o` holds n_head heads of head_dim values; finish rotates
        // inversely and rounds to fp8.
        unsafe {
            self.ds4.finish_exact(
                stream,
                o,
                n_head as u32,
                head_dim as u32,
                head_dim as u64,
                None,
                eps,
                rope_dim as u32,
                n_head as u32,
                Some(rope),
                true,
                1,
                None,
                0,
            )?;
        }
        // Grouped output projection.
        let group_cols = q_dim / output_groups;
        let row_bytes = lw.output_a.row_bytes();
        for g in 0..output_groups {
            let input = o.offset(g as u64 * group_cols as u64 * 4);
            let output = joined.offset(g as u64 * output_lora_rank as u64 * 4);
            let weight =
                self.mat(&lw.output_a).offset(g as u64 * output_lora_rank as u64 * row_bytes);
            self.matvec_raw(
                step,
                lw.output_a.ty,
                weight,
                group_cols as u32,
                output_lora_rank as u32,
                input,
                output,
            )?;
        }
        self.matvec(step, &lw.output_b, joined, attn_out)?;
        Ok(())
    }

    /// Brings every picked expert of `layer` into a VRAM slot of the store,
    /// reading from the RAM tier or the file synchronously. Returns once the
    /// store has committed the upload and its table entry for every pick.
    fn resolve_experts(&mut self, layer: usize, picks: &[u32]) -> Result<(), ModelError> {
        if picks.is_empty() {
            return Ok(());
        }
        let failed = self.store.stats().failed_reads;
        self.store.routed(layer, picks).map_err(store_error)?;
        let deadline = Instant::now() + STORE_WAIT;
        loop {
            self.store.poll().map_err(store_error)?;
            if picks.iter().all(|&expert| self.store.in_vram(layer, expert)) {
                return Ok(());
            }
            if self.store.stats().failed_reads > failed {
                return Err(ModelError::Invalid(format!(
                    "DeepSeek-V4.1 expert store: reading the experts of layer {layer} failed"
                )));
            }
            if Instant::now() >= deadline {
                return Err(ModelError::Invalid(format!(
                    "DeepSeek-V4.1 expert store: timed out waiting for experts {picks:?} of \
                     layer {layer}"
                )));
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Scores the visible cells of `source_layer` with the indexer of `layer`,
    /// writes the candidate block mask on the candidate source layer, selects
    /// the top-k cells with the reference's tie order, and stages the selected
    /// cells as one compressed attention item and its contiguous cell ranges.
    #[allow(clippy::too_many_arguments)]
    fn select_cells_for_row(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        ix: IndexerLayout,
        source_layer: usize,
        slot: u32,
        cells: u32,
        x: DevicePtr,
        selected: &mut Selected,
    ) -> Result<(), ModelError> {
        let a = &self.config.attention.indexer;
        let key_dim = a.key_dim as u32;
        let n_head = a.n_head as u32;
        let top_k = a.top_k as u32;
        let candidate_source = a.candidate_source_layer;
        let candidate_top_blocks = a.candidate_top_k_blocks as u32;
        let candidate_block = a.candidate_block_size as u32;
        let score_stride = self.selection.score_stride;
        let max_blocks = self.selection.max_blocks;
        let mask_words = self.selection.mask_words;
        let cell_stride = self.selection.cell_stride;
        let key_pool = self.key_pool(step.pages, source_layer).ok_or_else(|| {
            ModelError::Invalid(format!("layer {source_layer}: no indexer key pool"))
        })?;
        let iq = self.at(self.frame.iq);
        let iw = self.at(self.frame.iw);
        let scores = self.scores_dev.ptr();
        let n_cells_ptr = self.select_scalars_dev.ptr();
        let n_blocks_ptr = self.select_scalars_dev.ptr().offset(4);
        let counts_ptr = self.select_scalars_dev.ptr().offset(8);
        let block_scores = self.block_scores_dev.ptr();
        let mask = self.cand_mask_dev.ptr();
        let cells_dev = self.select_cells_dev.ptr();
        let n_blocks = cells.div_ceil(candidate_block);
        {
            let stage = &mut self.select_scalars_stage[..16];
            put_u32(stage, 0, cells);
            put_u32(stage, 4, n_blocks);
            put_u32(stage, 8, 0);
            put_u32(stage, 12, 0);
        }
        // SAFETY: the pinned scalar stage holds 16 bytes and is not changed
        // until the selection kernels have been synchronized below.
        unsafe {
            step.stream.copy_from_host(
                self.select_scalars_dev.ptr(),
                self.select_scalars_stage.as_ptr(),
                16,
            )?;
        }
        self.matvec(step, &ix.proj, x, iw)?;
        let wscale = (f64::from(key_dim).powf(-0.5) * f64::from(n_head).powf(-0.5)) as f32;
        let mask_arg = if layer > candidate_source {
            if !selected.candidate {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: the candidate mask of layer {candidate_source} is not computed"
                )));
            }
            Some(mask)
        } else {
            None
        };
        // SAFETY: the indexer query and weights, the source's key pool and the
        // mirrored key table hold the visible cells; the score, candidate and
        // selection buffers are sized by `SelectionLayout`.
        unsafe {
            self.ds4.indexer_score(
                step.stream,
                iq,
                iw,
                wscale,
                key_pool,
                self.key_tables.ptr(),
                slot * self.table_stride,
                key_dim,
                n_head,
                n_cells_ptr,
                mask_arg,
                candidate_block,
                mask_words,
                1,
                cells,
                scores,
                score_stride,
            )?;
            if layer == candidate_source {
                self.ds4.candidate_max(
                    step.stream,
                    scores,
                    n_cells_ptr,
                    block_scores,
                    1,
                    score_stride,
                    max_blocks,
                    candidate_block,
                )?;
                self.ds4.candidate_blocks(
                    step.stream,
                    block_scores,
                    n_blocks_ptr,
                    mask,
                    1,
                    max_blocks,
                    candidate_top_blocks,
                    mask_words,
                )?;
            }
            self.ds4.select_cells(
                step.stream,
                scores,
                n_cells_ptr,
                cells_dev,
                counts_ptr,
                1,
                score_stride,
                top_k,
                cell_stride,
            )?;
        }
        if layer == candidate_source {
            selected.candidate = true;
        }
        let cell_bytes = cell_stride as usize * 4;
        // SAFETY: the selection kernels have run on this stream before the
        // copies read their outputs; the pinned buffers hold the bytes read.
        unsafe {
            step.stream.copy_to_host(self.select_counts_stage.as_mut_ptr(), counts_ptr, 4)?;
            step.stream.copy_to_host(
                self.select_cells_stage.as_mut_ptr(),
                cells_dev,
                cell_bytes,
            )?;
        }
        step.stream.synchronize()?;
        let mut count_bytes = [0u8; 4];
        count_bytes.copy_from_slice(&self.select_counts_stage[..4]);
        let count = u32::from_le_bytes(count_bytes);
        if count > top_k || count > cells {
            return Err(ModelError::Invalid(format!(
                "layer {layer}: indexer selected {count} cells of at most {top_k} top-k and {cells} visible"
            )));
        }
        let mut chosen = Vec::with_capacity(count as usize);
        for chunk in self.select_cells_stage[..count as usize * 4].as_chunks::<4>().0 {
            let cell = u32::from_le_bytes(*chunk);
            if cell >= cells {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: selected cell {cell} is beyond the {cells} visible cells"
                )));
            }
            chosen.push(cell);
        }
        let (ranges, total) = select::cell_ranges(&chosen);
        if total == 0 {
            return Err(ModelError::Invalid(format!(
                "layer {layer}: the indexer selected no cells of {cells}"
            )));
        }
        let item_fields = AttnItemFields {
            table: slot * self.table_stride,
            ranges_off: 0,
            n_ranges: ranges.len() as u32,
            total,
            flags: ITEM_CONVERTED,
            slot: 1,
        };
        if !select::write_attn_item(&mut self.select_item_stage[..ATTN_ITEM_BYTES], item_fields) {
            return Err(ModelError::Invalid("the selection item stage is too small".into()));
        }
        let ranges_bytes = {
            let out = &mut self.select_ranges_stage[..];
            select::write_ranges(&ranges, out).ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: selection ranges exceed the buffer"))
            })?
        };
        // SAFETY: the pinned item and range stages were just filled and are
        // not changed until the next selection, after this stream has run them.
        unsafe {
            step.stream.copy_from_host(
                self.select_item_dev.ptr(),
                self.select_item_stage.as_ptr(),
                ATTN_ITEM_BYTES,
            )?;
            step.stream.copy_from_host(
                self.select_ranges_dev.ptr(),
                self.select_ranges_stage.as_ptr(),
                ranges_bytes,
            )?;
        }
        selected.ready = true;
        selected.count = total;
        Ok(())
    }

    fn moe(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        x: DevicePtr,
    ) -> Result<(), ModelError> {
        let shape = self.layout.layers[layer].expert_shape;
        let n = self.config.n_embd;
        let ff = self.config.experts.ff;
        let weights_scale = self.config.experts.weights_scale;
        let clamp_exp = self.config.swiglu_clamp_exp[layer];
        let clamp_shexp = self.config.swiglu_clamp_shexp[layer];
        let router = self.layout.layers[layer].router;
        let router_bias = self.layout.layers[layer].router_bias;
        let shared_gate = self.layout.layers[layer].shared_gate;
        let shared_up = self.layout.layers[layer].shared_up;
        let shared_down = self.layout.layers[layer].shared_down;
        let stream = step.stream;
        let act = self.at(self.frame.act);
        let logits = self.at(self.frame.router_logits);
        let record = self.at(self.frame.route_record);
        let hidden = self.at(self.frame.expert_hidden);
        let out = self.at(self.frame.moe_out);
        let gate = self.at(self.frame.shared_gate);
        let up = self.at(self.frame.shared_up);
        let shared_out = self.at(self.frame.shared_out);
        let shared_act = self.at(self.frame.shared_act);
        let (device, pool_index) = self.store.place(layer);
        let (table, pool) = {
            let slots = self.store.device(device);
            (slots.table(layer), slots.pool(pool_index).0)
        };
        // Routed experts add into the output, so it starts at zero.
        // SAFETY: `out` has room for one row of `n_embd` values; the router
        // weights and bias are in the dense arena and the slot table is the
        // store's for this layer.
        unsafe {
            stream.fill(out, 0, n * 4)?;
            step.kernels.quantize_activations(stream, x, act, n as u32, 1)?;
        }
        let mut route_record_bytes = Vec::new();
        let (mut picks, ids, weights, mut n_groups) = if self.prune.is_none() {
            // SAFETY: the router matrix, prepared activations and logits buffer
            // are live device memory for this stream.
            unsafe {
                self.ds4.matvec_precise(
                    stream,
                    router.ty,
                    self.mat(&router),
                    act,
                    logits,
                    n as u32,
                    self.config.experts.count as u32,
                    1,
                )?;
            }
            let logit_bytes = self.config.experts.count * 4;
            // SAFETY: the pinned staging holds one f32 per expert and is not
            // written until this copy has been synchronized.
            unsafe {
                stream.copy_to_host(self.route_logits_stage.as_mut_ptr(), logits, logit_bytes)?;
            }
            stream.synchronize()?;
            let logits_host: Vec<f32> = self.route_logits_stage[..logit_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            let bias = &self.router_bias_host[layer];
            let softplus = |x: f64| if x > 34.0 { x } else { x.exp().ln_1p() };
            let scores: Vec<f32> =
                logits_host.iter().map(|&logit| softplus(f64::from(logit)).sqrt() as f32).collect();
            let biased: Vec<f32> = scores.iter().zip(bias).map(|(&score, &b)| score + b).collect();
            let mut order: Vec<usize> = (0..self.config.experts.count).collect();
            order.sort_by(|&i, &j| biased[j].total_cmp(&biased[i]).then(i.cmp(&j)));
            let picked = &order[..shape.top_k as usize];
            let sum: f64 = picked.iter().map(|&i| f64::from(scores[i])).sum();
            let ids: Vec<u32> = picked.iter().map(|&i| i as u32).collect();
            let weights: Vec<f32> = picked
                .iter()
                .map(|&i| (f64::from(scores[i]) / (sum + 1e-20) * f64::from(weights_scale)) as f32)
                .collect();
            (ids.clone(), ids, weights, shape.top_k)
        } else {
            let token = step.record.step().wrapping_add(1).max(1);
            // SAFETY: the caller's buffers and the dense/router pointers.
            unsafe {
                self.experts.route_sqrt_softplus(
                    stream,
                    &shape,
                    self.mat(&router),
                    act,
                    logits,
                    self.dense(router_bias),
                    table,
                    record,
                    1,
                    token,
                    weights_scale,
                )?;
            }
            stream.synchronize()?;
            route_record_bytes.resize(shape.record_bytes(1) as usize, 0);
            self.scratch.read(self.frame.route_record, &mut route_record_bytes)?;
            let record_view =
                RouteRecord::parse(&route_record_bytes, shape.top_k, 1).ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "layer {layer}: the router left a route record the host cannot read"
                    ))
                })?;
            let ids: Vec<u32> = record_view.ids(0).collect();
            let weights: Vec<f32> = record_view.weights(0).collect();
            let picks: Vec<u32> = record_view.groups().map(|group| group.expert).collect();
            (picks, ids, weights, record_view.n_groups() as u32)
        };
        let pruned = if let Some(prune) = self.prune.as_ref() {
            let n_experts = self.config.experts.count;
            if ids.len() != shape.top_k as usize || weights.len() != ids.len() {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: route record has {} ids and {} weights for top-{}",
                    ids.len(),
                    weights.len(),
                    shape.top_k
                )));
            }
            let mut logits_bytes = vec![0u8; n_experts * 4];
            self.scratch.read(self.frame.router_logits, &mut logits_bytes)?;
            let logits: Vec<f32> = logits_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            let bias = self.weights.read_f32(router_bias, n_experts)?;
            let (scores, biased) = crate::deepseek41::prune::router_scores(&logits, &bias)
                .map_err(ModelError::Invalid)?;
            let at = layer * n_experts;
            let mask = &prune.mask_bytes[at..at + n_experts];
            let row = crate::deepseek41::prune::prune_row(
                &prune.setup.prune,
                mask,
                prune.setup.near.as_deref(),
                layer,
                &ids,
                &weights,
                &scores,
                &biased,
                weights_scale,
            )
            .map_err(ModelError::Invalid)?;
            let groups = if row.touched > 0 {
                Some(crate::deepseek41::prune::groups_of_row(&row).map_err(ModelError::Invalid)?)
            } else {
                None
            };
            Some((row, groups))
        } else {
            None
        };
        if let Some((row, groups)) = pruned {
            if let Some(prune) = &mut self.prune {
                prune.stats.picks += row.picks;
                prune.stats.touched += row.touched;
                prune.stats.stood_in += row.stood_in;
            }
            if let Some(groups) = groups {
                let mut counts = vec![0u32; self.config.experts.count];
                let mut any_left = false;
                for id in &ids {
                    if !groups.iter().any(|&(expert, _)| expert == *id) {
                        counts[*id as usize] += 1;
                        any_left = true;
                    }
                }
                if any_left {
                    self.store.record_counts(layer, &counts, 1.0);
                }
                picks = groups.iter().map(|&(expert, _)| expert).collect();
                n_groups = groups.len() as u32;
                self.resolve_experts(layer, &picks)?;
                {
                    let store = &self.store;
                    crate::deepseek41::prune::rewrite_record_groups(
                        &mut route_record_bytes,
                        shape.top_k,
                        &groups,
                        |expert| store.vram_slot(layer, expert),
                    )
                    .map_err(ModelError::Invalid)?;
                }
                self.scratch.write(self.frame.route_record, &route_record_bytes)?;
            } else {
                self.resolve_experts(layer, &picks)?;
            }
        } else {
            self.resolve_experts(layer, &picks)?;
        }
        if self.prune.is_none() {
            let slot_bytes = shape.slot_bytes().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no slot"))
            })?;
            let up_offset = shape.up_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no up offset"))
            })?;
            let down_offset = shape.down_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no down offset"))
            })?;
            let gate = self.at(self.frame.shared_gate);
            let up = self.at(self.frame.shared_up);
            let down = self.at(self.frame.shared_out);
            for (&expert, &weight) in ids.iter().zip(&weights) {
                let slot = self.store.vram_slot(layer, expert).ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "layer {layer}: expert {expert} has no VRAM slot after resolving"
                    ))
                })?;
                let base = pool.offset(u64::from(slot) * slot_bytes);
                let gate_ptr = base;
                let up_ptr = base.offset(up_offset);
                let down_ptr = base.offset(down_offset);
                self.matvec_raw(step, shape.gate_ty, gate_ptr, n as u32, ff as u32, x, gate)?;
                self.matvec_raw(step, shape.gate_ty, up_ptr, n as u32, ff as u32, x, up)?;
                // SAFETY: gate and up hold `ff` f32 values and shared_act is the
                // activation layout of `ff` values; the kernel writes its f32 copy.
                unsafe {
                    self.ds4
                        .swiglu_clamp_quant(stream, gate, up, clamp_exp, shared_act, ff as u32)?;
                    self.ds4.matvec_precise(
                        stream,
                        shape.down_ty,
                        down_ptr,
                        shared_act,
                        down,
                        ff as u32,
                        n as u32,
                        1,
                    )?;
                    self.ds4.weighted_add_f32(stream, out, down, n as u32, weight)?;
                }
            }
        } else {
            // SAFETY: every picked expert is in a VRAM slot of the store and its
            // table entry is committed; the pool and table are the store's and
            // stay fixed for the step.
            unsafe {
                self.experts.experts_clamped(
                    stream,
                    &shape,
                    pool,
                    table,
                    None,
                    record,
                    act,
                    hidden,
                    out,
                    None,
                    1,
                    Some(n_groups),
                    clamp_exp,
                )?;
            }
        }
        // Shared expert with the layer's clamp, added without a scalar gate.
        self.matvec(step, &shared_gate, x, gate)?;
        self.matvec(step, &shared_up, x, up)?;
        // SAFETY: gate/up hold one row of `ff`, shared_act has the prepared
        // layout for `ff`, and shared_down reads it.
        unsafe {
            self.ds4.swiglu_clamp_quant(stream, gate, up, clamp_shexp, shared_act, ff as u32)?;
            self.ds4.matvec_precise(
                stream,
                shared_down.ty,
                self.mat(&shared_down),
                shared_act,
                shared_out,
                ff as u32,
                n as u32,
                1,
            )?;
            self.ds4.weighted_add_f32(stream, out, shared_out, n as u32, 1.0)?;
        }
        Ok(())
    }

    fn check_slot(&self, slot: u32) -> Result<(), ModelError> {
        if slot >= self.max_slots {
            return Err(ModelError::Invalid(format!("slot {slot} of {}", self.max_slots)));
        }
        Ok(())
    }

    fn save_checkpoint_place(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        place: u32,
    ) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        let host_position = self.slots[slot as usize].position();
        if self.config.engram.is_some() && self.engram.position(slot) as usize != host_position {
            return Err(ModelError::Invalid(format!(
                "the Engram feed of slot {slot} is at cell {} and its checkpoint host state at cell {host_position}",
                self.engram.position(slot)
            )));
        }
        let host = self.slots[slot as usize]
            .save_checkpoint(&self.config)
            .map_err(|e| ModelError::Invalid(format!("checkpoint host state: {e}")))?;
        let Self { places, checkpoint, .. } = self;
        places.save(stream, checkpoint, slot, place, &host)
    }

    fn restore_checkpoint_place(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        place: u32,
    ) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        let host_bytes = self.checkpoint.host as usize;
        let mut host = vec![0u8; host_bytes];
        {
            let Self { places, checkpoint, .. } = self;
            places.restore(stream, checkpoint, slot, place, &mut host)?;
        }
        if self.places.place_refused(place) {
            return Ok(());
        }
        let state = SlotHostState::restore_checkpoint(&self.config, &host)
            .map_err(|e| ModelError::Invalid(format!("checkpoint host state: {e}")))?;
        if self.config.engram.is_some() {
            let position = u32::try_from(state.position()).map_err(|_| {
                ModelError::Invalid("the sequence position does not fit a 32-bit cell".into())
            })?;
            self.engram
                .restore_state(slot, position, state.recent_tokens())
                .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
        }
        self.slots[slot as usize] = state;
        Ok(())
    }

    fn copy_page(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        if from >= self.pages || to >= self.pages || from == to {
            return Err(ModelError::Invalid(format!(
                "page copy from {from} to {to} among {} pages",
                self.pages
            )));
        }
        let entry_bytes = self.layout.kv_entry_bytes;
        let key_slot = self.layout.key_slot_bytes;
        for source in 0..self.layout.sources {
            let kv_base = pages.offset(self.kv_offsets[source]);
            let from_at = kv_base.offset(u64::from(from) * entry_bytes);
            let to_at = kv_base.offset(u64::from(to) * entry_bytes);
            // SAFETY: both pages lie in the source's pool array, which has
            // `self.pages` entries of `entry_bytes`, and they differ.
            unsafe { stream.copy(to_at, from_at, entry_bytes as usize)? };
            let key_base = pages.offset(self.key_offsets[source]);
            let from_at = key_base.offset(u64::from(from) * key_slot);
            let to_at = key_base.offset(u64::from(to) * key_slot);
            // SAFETY: as above, with the key slots of the source.
            unsafe { stream.copy(to_at, from_at, key_slot as usize)? };
        }
        Ok(())
    }

    /// Carries out this part's share of a prefix cache transfer: a page's
    /// compressed K/V entries and indexer keys, or a checkpoint place.
    pub fn transfer(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        match item.kind {
            TransferKind::StateOut | TransferKind::StateIn => self.places.transfer(item),
            TransferKind::PageOut | TransferKind::PageIn => self.transfer_page(stream, pages, item),
        }
    }

    fn transfer_page(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        if item.object >= self.pages {
            return Err(ModelError::Invalid(format!(
                "page {} of {} in a transfer",
                item.object, self.pages
            )));
        }
        let entry_bytes = self.layout.kv_entry_bytes as usize;
        let key_slot = self.layout.key_slot_bytes as usize;
        let page_bytes = self.page_bytes as usize;
        match item.kind {
            TransferKind::PageOut => {
                if item.room < page_bytes {
                    return Err(ModelError::Invalid(format!(
                        "a page in transit has room for {} bytes, the page takes {page_bytes}",
                        item.room
                    )));
                }
                (item.len, item.tag) = (0, 0);
                for source in 0..self.layout.sources {
                    let kv_at = pages
                        .offset(self.kv_offsets[source])
                        .offset(u64::from(item.object) * self.layout.kv_entry_bytes);
                    // SAFETY: the transfer's memory holds `room >= page_bytes`
                    // bytes from `item.ptr`; the source page lies in its pool.
                    unsafe {
                        stream.copy_to_host(item.ptr.add(item.len), kv_at, entry_bytes)?;
                    }
                    item.len += entry_bytes;
                    let key_at = pages
                        .offset(self.key_offsets[source])
                        .offset(u64::from(item.object) * self.layout.key_slot_bytes);
                    // SAFETY: as above, with the key slots of the source.
                    unsafe {
                        stream.copy_to_host(item.ptr.add(item.len), key_at, key_slot)?;
                    }
                    item.len += key_slot;
                }
                Ok(())
            }
            TransferKind::PageIn => {
                if item.len != page_bytes {
                    return Err(ModelError::Invalid(format!(
                        "a page in transit holds {} bytes; this model's page takes {page_bytes}",
                        item.len
                    )));
                }
                let mut at = 0usize;
                for source in 0..self.layout.sources {
                    let kv_at = pages
                        .offset(self.kv_offsets[source])
                        .offset(u64::from(item.object) * self.layout.kv_entry_bytes);
                    // SAFETY: `at` is within the `len` bytes of the transfer,
                    // which stay as they are until the caller waits; the pool
                    // has an entry for the page.
                    unsafe { stream.copy_from_host(kv_at, item.ptr.add(at), entry_bytes)? };
                    at += entry_bytes;
                    let key_at = pages
                        .offset(self.key_offsets[source])
                        .offset(u64::from(item.object) * self.layout.key_slot_bytes);
                    // SAFETY: as above, with the key slots of the source.
                    unsafe { stream.copy_from_host(key_at, item.ptr.add(at), key_slot)? };
                    at += key_slot;
                }
                if at != item.len {
                    return Err(ModelError::Invalid(format!(
                        "a page in transit holds {} bytes; its entries take {at}",
                        item.len
                    )));
                }
                Ok(())
            }
            TransferKind::StateOut | TransferKind::StateIn => {
                Err(ModelError::Invalid("a checkpoint is no page".into()))
            }
        }
    }
}

impl<B: MixtureGpu> Copies<B> for Part<B> {
    fn places(&mut self) -> &mut Places<B> {
        &mut self.places
    }

    fn save(&mut self, stream: &B::Stream, slot: u32, place: u32) -> Result<(), ModelError> {
        self.save_checkpoint_place(stream, slot, place)
    }

    fn restore(&mut self, stream: &B::Stream, slot: u32, place: u32) -> Result<(), ModelError> {
        self.restore_checkpoint_place(stream, slot, place)
    }

    fn copy(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        self.copy_page(stream, pages, from, to)
    }
}
