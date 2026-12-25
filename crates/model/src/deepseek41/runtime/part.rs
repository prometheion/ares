//! The device part of one `deepseek41` model: its dense weights in VRAM, the
//! routed experts in the expert store's VRAM/RAM/SSD tiers, the per-slot
//! state (the window pools and the partial compressor inputs), the page pools
//! of the compressed K/V and indexer keys, the tables and the scratch of one
//! row.
//!
//! The minimal runtime runs one row after another on the stream of a single
//! device. The rows of a step share one expert store step: each row's router
//! record is read back synchronously and the store brings the picked experts
//! into VRAM slots (from the RAM tier or the file); an expert several rows
//! pick stays in its slot and is a hit for the later rows. A prompt chunk read
//! layer by layer uses [`Part::moe_routed_rows`] instead: the picks of all
//! its rows are grouped once by expert for the many-row kernels, a resident
//! expert is read in place, and a cold one is read once through staging and
//! the store's VRAM transit slots while the resident rounds compute. The
//! compressed K/V and indexer keys of the pages
//! live in the runtime's page buffer, and the sliding-window K/V lives in a
//! converted-entry slot of its own per sequence slot and layer. A checkpoint
//! copies the device slot extent (every layer's converted window entry and
//! the partial compressor inputs) and the host block (position, recent Engram
//! ids and window tokens); replay rows read cached pages and write neither
//! compressed K/V nor indexer keys, while still advancing the window, pending
//! inputs and Engram feed. Every row runs the indexer's
//! scores, candidate mask and top-k selection per source layer and reuses the
//! last selection on the layers that have no indexer source of their own; the
//! selected cells become the compressed attention ranges. The Engram rows of
//! every non-skipped row of a step are asked in one batch at the start of the
//! step, deduplicated and sorted by table offset, and staged before the rows
//! run; the staging stays `max_rows * engram_row_bytes`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::{GgmlType, Ledger};
use ares_gpu::{
    CacheGeometry, Device as _, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, Event as _,
    ExpertRowKernels as _, ExpertShape, MatvecPart, MatvecTwo, PinnedBuffer as _, PrefillPath,
    Stream as _,
};
use ares_runtime::expert_store::cpu::{
    CpuPool, Placement as CpuPlacement, Topology, act_bytes as cpu_act_bytes,
};
use ares_runtime::expert_store::{
    ExpertStore, FillOrder, FillPace, HostRegion, Serve, Slots, StoreConfig, StoreError, StorePlan,
    StoreStats,
};
use ares_runtime::{
    DeviceContext, DeviceTransfer, Logits, ModelError, SequenceFault, StepContext, TransferKind,
};
use ares_weights::ExpertHeat;

use crate::blocks::PAGE_ENTRY;
use crate::blocks::rows::HostTable;
use crate::blocks::slots::{self, Checkpoint, Copies, Extent, Places};
use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::breakdown::{
    self, ATTENTION, Breakdown, DENSE, EXPERTS, HEAD, OTHER, TRACE_ADD, TRACE_ATTN_CORE,
    TRACE_ATTN_QKV, TRACE_EMBED, TRACE_EXPERTS, TRACE_HC, TRACE_HEAD_NORM, TRACE_HEAD_OUT,
    TRACE_ROUTER, TRACE_SHARED,
};
use crate::deepseek41::runtime::dspark::DsparkDevice;
use crate::deepseek41::runtime::engram::{self, EngramCache, EngramFeed, RowCacheReport};
use crate::deepseek41::runtime::experts::BatchPicks;
use crate::deepseek41::runtime::frame::{
    Frame, LAYER_ITEMS_OFF, LAYER_RANGES_OFF, LAYER_ROW_IDS_OFF, LAYER_ROW_OFF, LAYER_STAGE_BYTES,
    PREFILL_ADDRESS_TABLES, PrefillFrame,
};
use crate::deepseek41::runtime::late::{self, LateSkip, LayerWork};
use crate::deepseek41::runtime::load::{
    DeviceWeights, IndexerLayout, LayoutPlan, MatInfo, cache_geometry, page_bytes,
};
use crate::deepseek41::runtime::model::DeepSeek41Options;
use crate::deepseek41::runtime::placement::{self, Placement};
use crate::deepseek41::runtime::select::{
    self, ATTN_ITEM_BYTES, AttnItemFields, ITEM_CELLS_64, ITEM_CONVERTED, SelectionLayout,
};
use crate::deepseek41::runtime::state::{DeviceCheckpointLayout, SlotHostState};
use crate::deepseek41::runtime::usage::Usage;
use crate::deepseek41::weights::Weights;
use crate::mixture::{MixtureGpu, PruneSetup, PruneStats};
use ares_gpu::DeepSeek41Kernels as _;
use ares_gpu::ExpertKernels as _;
use ares_gpu::Kernels as _;

mod prefetch;
mod verify;

/// `ARES_DS4_EXACT=1` makes every dense and expert product use the reference's
/// double-precision kernel (one value at a time, 1/32 of the card's f32 rate on
/// Turing and Ampere gaming cards); `ARES_DS4_EXACT=2` uses the f32 exact
/// kernel, closer to the reference than the int8 decode kernel while several
/// times faster than double. Without it the products run on the engine's
/// decode kernels: integer dot products over activations quantized to 8 bits,
/// the arithmetic of llama.cpp's `mul_mat_vec_q`, at the speed of the weights'
/// bandwidth. The router and output head always keep the exact kernel.
fn exact_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("ARES_DS4_EXACT").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Product classes whose decode products can be promoted from the q8 decode
/// kernel to the f32 exact kernel with `ARES_DS4_F32_CLASSES`. This is a
/// bisect hook for Phase 1 precision work: with the variable unset every
/// product keeps its previous arithmetic. The router (`matvec_precise` f64)
/// and output head (`matvec_head`, f64 accumulation) are always exact and have
/// no q8 path;
/// the hyper-connection and Engram gate kernels read f32 weights directly.
/// `router`, `head` and `hc` are accepted names with no effect.
const F32_Q_A: u32 = 1 << 0;
const F32_Q_B: u32 = 1 << 1;
const F32_KV: u32 = 1 << 2;
const F32_OUTPUT_A: u32 = 1 << 3;
const F32_OUTPUT_B: u32 = 1 << 4;
const F32_COMPRESSOR: u32 = 1 << 5;
const F32_INDEXER: u32 = 1 << 6;
const F32_ENGRAM: u32 = 1 << 7;
const F32_SHARED: u32 = 1 << 8;
const F32_EXPERTS: u32 = 1 << 9;
const F32_ALL: u32 = F32_Q_A
    | F32_Q_B
    | F32_KV
    | F32_OUTPUT_A
    | F32_OUTPUT_B
    | F32_COMPRESSOR
    | F32_INDEXER
    | F32_ENGRAM
    | F32_SHARED
    | F32_EXPERTS;

fn parse_f32_classes(value: &str) -> Result<u32, String> {
    let mut classes = 0;
    for token in value.split([',', ' ', '\t', '\n']).filter(|token| !token.is_empty()) {
        let name = token.to_ascii_lowercase();
        let bits = match name.as_str() {
            "q_a" => F32_Q_A,
            "q_b" => F32_Q_B,
            "kv" => F32_KV,
            "output_a" => F32_OUTPUT_A,
            "output_b" => F32_OUTPUT_B,
            "compressor" => F32_COMPRESSOR,
            "indexer" => F32_INDEXER,
            "engram" => F32_ENGRAM,
            "shared" => F32_SHARED,
            "experts" => F32_EXPERTS,
            "attn_qkv" => F32_Q_A | F32_Q_B | F32_KV,
            "attn" => {
                F32_Q_A
                    | F32_Q_B
                    | F32_KV
                    | F32_OUTPUT_A
                    | F32_OUTPUT_B
                    | F32_COMPRESSOR
                    | F32_INDEXER
            }
            "attn_out" => F32_OUTPUT_A | F32_OUTPUT_B,
            "moe" => F32_SHARED | F32_EXPERTS,
            "dense" => F32_ALL & !(F32_SHARED | F32_EXPERTS),
            "all" => F32_ALL,
            "none" => 0,
            "router" | "head" | "hc" => 0,
            _ => {
                return Err(format!(
                    "unknown product class '{token}'; use q_a, q_b, kv, output_a, output_b, \
                     compressor, indexer, engram, shared, experts, attn_qkv, attn_out, attn, \
                     moe, dense, all, none, router, head or hc"
                ));
            }
        };
        classes |= bits;
    }
    Ok(classes)
}

fn f32_classes() -> u32 {
    static CLASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CLASSES.get_or_init(|| {
        let Ok(value) = std::env::var("ARES_DS4_F32_CLASSES") else {
            return 0;
        };
        parse_f32_classes(&value).unwrap_or_else(|error| panic!("ARES_DS4_F32_CLASSES: {error}"))
    })
}

fn f32_selected(class: u32) -> bool {
    class != 0 && f32_classes() & class != 0
}

/// How decode expert misses in the RAM tier are served: uploads by default;
/// `ARES_DS4_CPU=cpu` (or `always`) forces the CPU, and `ARES_DS4_CPU=measured`
/// lets the store's measured cost model choose between the CPU and the link.
/// `ARES_DS4_CPU=0` (or `off`, `false`, `no`, `stream`) also selects uploads.
fn cpu_serve() -> Option<Serve> {
    static MODE: std::sync::OnceLock<Option<Serve>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("ARES_DS4_CPU").ok().map(|value| value.to_ascii_lowercase());
        match value.as_deref() {
            Some("cpu" | "always") => Some(Serve::Cpu),
            Some("measured") => Some(Serve::Measured),
            _ => None,
        }
    })
}

/// `ARES_DS4_CPU_WORKERS=<n>` gives the expert store's CPU pool exactly `n`
/// workers instead of the count the machine's topology chooses: a positive
/// integer up to the logical CPUs this process may run on. Invalid values
/// fail the load.
fn cpu_workers() -> Result<Option<usize>, String> {
    static WORKERS: std::sync::OnceLock<Result<Option<usize>, String>> = std::sync::OnceLock::new();
    WORKERS
        .get_or_init(|| match std::env::var("ARES_DS4_CPU_WORKERS") {
            Ok(value) => parse_cpu_workers(&value).map(Some),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(error.to_string()),
        })
        .clone()
}

fn parse_cpu_workers(value: &str) -> Result<usize, String> {
    let value = value.trim();
    let workers: usize =
        value.parse().map_err(|_| format!("'{value}' is not a positive integer"))?;
    if workers == 0 {
        return Err("at least one worker is needed".into());
    }
    Ok(workers)
}

/// The decode row attention runs on `ares_ds4_attn_f32` (f32 scores, softmax
/// and V accumulation) instead of the reference f64 `attn_exact`; the same f64
/// inverse RoPE and fp8 finish (`finish_exact`) follows. `ARES_DS4_ATTN_F32=0`
/// keeps the reference kernel.
fn attn_f32_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ARES_DS4_ATTN_F32").as_deref() != Ok("0"))
}

/// `ARES_DS4_OUTPUT_A_GROUPED=1` runs the decode row's grouped attention
/// output projection as one activation quantization and one grouped kernel
/// launch instead of one quantize and one matvec per group. Off by default for
/// the first A/B; exact modes and backends without the fast matvec keep the
/// per-group path.
fn output_a_grouped_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ARES_DS4_OUTPUT_A_GROUPED").as_deref() == Ok("1"))
}

/// `ARES_DS4_ROUTER_GPU=1` runs the top-k pick of the DeepSeek-V4.1 router
/// on the device (`ares_ds4_router_pick`) after the same exact logits and
/// copies only the picked ids and weights to the host. It still synchronizes
/// once per layer (the host decides the store misses); it skips the host's
/// scoring, sort and 384-logit copy. Off by default until its picks and A/B
/// are checked; pruning and route priors keep the host path.
fn router_gpu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ARES_DS4_ROUTER_GPU").as_deref() == Ok("1"))
}

/// `ARES_DS4_HEAD_FAST=1` runs the single-row output head's Q6_K product on
/// `ares_ds4_mv_precise_q6_K_fast`, which stages each Q6_K block once and
/// decodes eight values per lane. Its arithmetic, lane partition and double
/// accumulation order are those of `matvec_precise`, so its logits are bit for
/// bit those of the exact path. Off by default for the first A/B and Gate 1
/// hash check; other head types and weights keep the generic precise kernel,
/// and batched verification keeps its batch kernel.
fn head_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_head_fast(std::env::var("ARES_DS4_HEAD_FAST").ok().as_deref()))
}

fn parse_head_fast(value: Option<&str>) -> bool {
    matches!(value, Some("1"))
}

/// `ARES_DS4_FUSED_EXPERTS=1` runs all picked routed experts of a decode row in
/// one fused `ExpertKernels::experts_clamped` pair (`gate_up` + `down`) instead
/// of one `matvec_two` + `swiglu_clamp_quant` + `matvec` + `weighted_add_f32`
/// per expert. Groups are encoded in ascending expert id order (residency
/// independent). Falls back to the per-expert loop for exact modes, CPU-served
/// picks, or shapes without `ExpertShape::check`.
fn fused_experts_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ARES_DS4_FUSED_EXPERTS").as_deref() == Ok("1"))
}

const DS4_ROUTER_MAX_EXPERTS: usize = 1024;
const DS4_ROUTER_MAX_PICKS: u32 = 64;

/// How long one layer waits for the store to bring a miss into a VRAM slot
/// before the step fails: a drive that does not answer must not hang the
/// engine.
const STORE_WAIT: Duration = Duration::from_secs(120);

/// How many address tables of a batch layer are alive at once: the round the
/// kernels run and the one the host fills next.
const BATCH_TABLES: usize = PREFILL_ADDRESS_TABLES;

/// The first and largest pause while a step waits for the store without
/// spinning: a miss that is in RAM or on the drive takes far longer than a
/// few dozen microseconds, and a short first wait keeps a fast upload quick.
const WAIT_FIRST: Duration = Duration::from_micros(50);
const WAIT_MOST: Duration = Duration::from_millis(2);

fn next_wait(wait: Duration) -> Duration {
    let doubled = wait.saturating_mul(2);
    if doubled > WAIT_MOST { WAIT_MOST } else { doubled }
}

fn sleep_for(wait: Duration) {
    if !wait.is_zero() {
        std::thread::sleep(wait);
    }
}

/// Opens a device span of the step's breakdown, if it is enabled.
fn bd_start<B: MixtureGpu>(
    breakdown: &mut Option<Breakdown<B>>,
    step: &StepContext<'_, B>,
    phase: u8,
) -> Result<(), ModelError> {
    if let Some(b) = breakdown {
        b.start(step.device, step.stream, phase)?;
    }
    Ok(())
}

/// Closes the open device span of the step's breakdown, if it is enabled.
fn bd_end<B: MixtureGpu>(
    breakdown: &mut Option<Breakdown<B>>,
    step: &StepContext<'_, B>,
    phase: u8,
) -> Result<(), ModelError> {
    if let Some(b) = breakdown {
        b.end(step.device, step.stream, phase)?;
    }
    Ok(())
}

/// Names the layer the following trace spans belong to.
fn bd_layer<B: MixtureGpu>(breakdown: &mut Option<Breakdown<B>>, layer: usize) {
    if let Some(b) = breakdown {
        b.set_trace_layer(layer);
    }
}

/// Names the subphase the following trace spans belong to.
fn bd_label<B: MixtureGpu>(breakdown: &mut Option<Breakdown<B>>, sub: u8) {
    if let Some(b) = breakdown {
        b.set_trace_sub(sub);
    }
}

/// Ends the open trace span of `phase` and opens another of the same phase
/// under `sub`. Does nothing unless the trace is enabled.
fn bd_split<B: MixtureGpu>(
    breakdown: &mut Option<Breakdown<B>>,
    step: &StepContext<'_, B>,
    phase: u8,
    sub: u8,
) -> Result<(), ModelError> {
    if let Some(b) = breakdown
        && b.is_trace()
    {
        b.end(step.device, step.stream, phase)?;
        b.set_trace_sub(sub);
        b.start(step.device, step.stream, phase)?;
    }
    Ok(())
}

/// How long the fill from the starting profile may stand still before the
/// rest is left for the steps (a drive that does not answer must not keep the
/// model from opening).
const FILL_STALL: Duration = Duration::from_secs(60);

fn store_error(error: StoreError) -> ModelError {
    ModelError::Invalid(format!("DeepSeek-V4.1 expert store: {error}"))
}

/// Waits, without spinning, until every expert of `experts` is usable in a
/// VRAM slot of `layer`, serving the store while it waits.
fn batch_wait_store<B: MixtureGpu>(
    store: &mut ExpertStore<Slots<B>>,
    layer: usize,
    experts: &[u32],
    failed: u64,
    deadline: Instant,
) -> Result<(), ModelError> {
    let mut wait = WAIT_FIRST;
    loop {
        store.poll().map_err(store_error)?;
        if experts.iter().all(|&expert| store.in_vram(layer, expert)) {
            return Ok(());
        }
        if store.stats().failed_reads > failed {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: reading the experts of layer {layer} failed"
            )));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: timed out waiting for experts {experts:?} of layer \
                 {layer}"
            )));
        }
        sleep_for(wait.min(deadline.saturating_duration_since(now)));
        wait = next_wait(wait);
    }
}

/// Retires the round of address-table slot `slot` if its kernels have ended:
/// takes its experts out of `active` and gives them back to the store (from
/// transit, or unprotected in their slots), freeing its table and transit
/// slots for the next round. Returns whether a round was retired.
fn retire_batch_slot<B: MixtureGpu>(
    store: &mut ExpertStore<Slots<B>>,
    events: &[B::Event],
    layer: usize,
    slot: usize,
    active: &mut [Option<Vec<u32>>; BATCH_TABLES],
    transit: bool,
) -> Result<bool, ModelError> {
    if active[slot].is_none() {
        return Ok(false);
    }
    if !events[slot].is_done()? {
        return Ok(false);
    }
    let experts = active[slot].take().expect("checked above");
    if !experts.is_empty() {
        if transit {
            store.transit_release(layer, &experts).map_err(store_error)?;
        } else {
            store.finished(layer, &experts);
        }
    }
    Ok(true)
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

/// One contiguous run of non-skipped rows of a slot in an Engram batch.
struct EngramRun {
    slot: u32,
    tokens: Vec<u32>,
    /// The next cell position the run expects.
    next_position: u64,
}

/// The Engram reads of one batch of rows: every non-skipped token is asked at
/// the start of the step, the rows are read deduplicated and sorted by table
/// row, and the staged bytes are copied back to each row's staging slot.
struct EngramBatch {
    requests: Vec<engram::RowRequest>,
    rows: Vec<usize>,
    runs: Vec<EngramRun>,
    total_rows: usize,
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
struct PruneRuntime {
    setup: PruneSetup,
    policy: crate::deepseek41::prune::PrunePolicy,
    mask_bytes: Vec<u8>,
    stats: PruneStats,
    logged_stats: PruneStats,
}

/// The buffers of the layer-major prefill path: one device arena laid out by
/// [`PrefillFrame`] and the page-locked staging of the batched metadata.
struct PrefillRuntime<B: MixtureGpu> {
    frame: PrefillFrame,
    scratch: B::DeviceBuffer,
    record_stage: B::PinnedBuffer,
    n_cells_stage: B::PinnedBuffer,
    n_blocks_stage: B::PinnedBuffer,
    select_counts_stage: B::PinnedBuffer,
    select_cells_stage: B::PinnedBuffer,
    addresses_stage: B::PinnedBuffer,
    items_stage: B::PinnedBuffer,
    ranges_stage: B::PinnedBuffer,
    rows_stage: B::PinnedBuffer,
    row_ids_stage: B::PinnedBuffer,
    attn_copy_event: B::Event,
}

impl<B: MixtureGpu> std::fmt::Debug for PrefillRuntime<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefillRuntime")
            .field("sub_rows", &self.frame.sub_rows)
            .field("bytes", &self.frame.bytes)
            .finish_non_exhaustive()
    }
}

/// A draft window waiting for the next step's commit: the host state before
/// the window, the tokens of its rows and the tap rows it captured.
#[derive(Clone)]
struct PendingVerify {
    pos0: u32,
    rows: u32,
    tokens: Vec<u32>,
    tap_rows: Vec<Option<u32>>,
    pre_host: SlotHostState,
}

/// One device's part of a `deepseek41` model.
pub struct Part<B: MixtureGpu> {
    pub config: Config,
    late: Option<LateSkip>,
    pub context: u32,
    pub max_rows: u32,
    pub max_slots: u32,
    logit_rows: u32,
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
    route_prior: f32,
    usage: Usage,
    prune: Option<PruneRuntime>,
    frame: Frame,
    verify: Option<verify::VerifyRuntime<B>>,
    ds4: B::DeepSeek41Kernels,
    experts: B::ExpertKernels,
    row_experts: B::ExpertRowKernels,
    prefill: Option<PrefillRuntime<B>>,
    batch_events: Vec<B::Event>,
    router_event: B::Event,
    batch_step_open: bool,
    rope_freq_window: B::DeviceBuffer,
    rope_freq_comp: B::DeviceBuffer,
    router_bias_host: Vec<Vec<f32>>,
    route_logits_stage: B::PinnedBuffer,
    cpu_act_stage: B::PinnedBuffer,
    cpu_contrib_stage: B::PinnedBuffer,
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
    select_cells_dev: B::DeviceBuffer,
    #[allow(dead_code)]
    select_item_stage: B::PinnedBuffer,
    #[allow(dead_code)]
    select_item_dev: B::DeviceBuffer,
    #[allow(dead_code)]
    select_ranges_stage: B::PinnedBuffer,
    #[allow(dead_code)]
    select_ranges_dev: B::DeviceBuffer,
    scores_dev: B::DeviceBuffer,
    block_scores_dev: B::DeviceBuffer,
    cand_mask_dev: B::DeviceBuffer,
    dspark: Option<DsparkDevice<B>>,
    pending_verify: Vec<Option<PendingVerify>>,
    draft_probs: Vec<f32>,
    draft_count: u32,
    draft_ms: f64,
    prefetch: Option<prefetch::Prefetch<B>>,
    breakdown: Option<Breakdown<B>>,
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

#[allow(clippy::too_many_arguments)]
fn runtime_buffers_of(
    config: &Config,
    max_rows: u32,
    max_slots: u32,
    table_stride: u32,
    checkpoint: &DeviceCheckpointLayout,
    frame: &Frame,
    prefill_bytes: u64,
    verify_bytes: u64,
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
        + prefill_bytes
        + verify_bytes
        + selection.device_bytes
        + 2 * rope_frequency_bytes(config)
        + prefetch::device_bytes(config)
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
    runtime_buffers_bytes_with_logits(config, layout, context, max_rows, max_slots, max_rows)
}

/// [`runtime_buffers_bytes`] with the most wanted rows (`logit_rows`) the
/// model's logits buffer is sized for.
pub fn runtime_buffers_bytes_with_logits(
    config: &Config,
    layout: &LayoutPlan,
    context: u32,
    max_rows: u32,
    max_slots: u32,
    logit_rows: u32,
) -> Result<u64, ModelError> {
    let max_rows = max_rows.max(1);
    let max_slots = max_slots.max(1);
    let logit_rows = logit_rows.max(1).min(max_rows);
    let table_stride = context.div_ceil(ENTRY_CELLS).max(1);
    let checkpoint = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
        .map_err(|e| ModelError::Invalid(format!("the sequence checkpoint layout: {e}")))?;
    let shape = &layout.layers[0].expert_shape;
    let frame = Frame::new_for(config, shape, max_rows, logit_rows)?;
    let prefill_bytes = if max_rows > 1 {
        PrefillFrame::new(config, shape, max_rows, max_slots, context)?.bytes
    } else {
        0
    };
    let verify_bytes =
        if max_rows > 1 { verify::VerifyFrame::new(config, context, max_rows).bytes } else { 0 };
    let selection = select::selection_layout(config, context);
    Ok(runtime_buffers_of(
        config,
        max_rows,
        max_slots,
        table_stride,
        &checkpoint,
        &frame,
        prefill_bytes,
        verify_bytes,
        &selection,
    ))
}

/// Pinned host bytes the batched verification path keeps for `max_rows` rows.
pub(super) fn verify_pinned_bytes(config: &Config, max_rows: u32) -> u64 {
    verify::pinned_bytes(config, max_rows)
}

/// Pinned host bytes of the opt-in predicted expert read-ahead.
pub(super) fn prefetch_pinned_bytes(config: &Config) -> u64 {
    prefetch::pinned_bytes(config)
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
        usage: &Usage,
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
        let logit_rows =
            if opts.logit_rows == 0 { max_rows } else { opts.logit_rows.min(max_rows).max(1) };
        let table_stride = cx.table_stride.max(1);
        let pages = cx.pages;
        let geo = cache_geometry(config);
        let page_bytes = page_bytes(config);
        let checkpoint_layout = DeviceCheckpointLayout::new(config, layout.kv_entry_bytes)
            .map_err(|e| bad(format!("the sequence checkpoint layout: {e}")))?;
        let checkpoint_bytes = checkpoint_layout.total_bytes;
        let late = LateSkip::for_config(config);
        let frame = Frame::new_for(config, &layout.layers[0].expert_shape, max_rows, logit_rows)?;
        let prefill_frame = (max_rows > 1).then(|| {
            PrefillFrame::new(config, &layout.layers[0].expert_shape, max_rows, max_slots, context)
        });
        let prefill_frame = match prefill_frame {
            Some(frame) => Some(frame.map_err(|e| bad(format!("prefill scratch: {e}")))?),
            None => None,
        };
        let prefill_bytes = prefill_frame.as_ref().map_or(0, |frame| frame.bytes);
        let verify_frame =
            (max_rows > 1).then(|| verify::VerifyFrame::new(config, context, max_rows));
        let verify_bytes = verify_frame.as_ref().map_or(0, |frame| frame.bytes);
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
        let cpu = match cpu_serve() {
            Some(serve) => {
                let topology = Topology::read();
                let workers =
                    cpu_workers().map_err(|e| bad(format!("ARES_DS4_CPU_WORKERS: {e}")))?;
                let cpu_placement = match workers {
                    Some(workers) => CpuPlacement::for_machine_workers(&topology, 1, workers)
                        .map_err(|e| bad(format!("ARES_DS4_CPU_WORKERS: {e}")))?,
                    None => CpuPlacement::for_machine(&topology, 1),
                };
                let pool = CpuPool::new(&cpu_placement, Duration::from_millis(20))
                    .map_err(|e| bad(format!("the CPU workers of the expert store: {e}")))?;
                tracing::info!(
                    workers = pool.workers(),
                    cpus = ?cpu_placement.cpus,
                    free = ?cpu_placement.free,
                    "expert store CPU workers"
                );
                reader
                    .run_on(pool.free_cpus())
                    .map_err(|e| bad(format!("binding the expert reader: {e}")))?;
                Some((pool, serve))
            }
            None => None,
        };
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
        if let Some((pool, serve)) = cpu {
            store.enable_cpu(pool, placement.shapes.clone(), serve).map_err(store_error)?;
            store.set_cpu_promotions(false);
        }
        if let Some(profile) = &opts.profile {
            for layer in 0..config.n_layer {
                store.set_heat(layer, profile.layer(layer));
            }
            fill_from_heat(&mut store, config.n_layer).map_err(store_error)?;
            // The profile chose what the tiers start with; from here the
            // serving text decides what stays in VRAM, so beginning from its
            // heat and letting the routes of this run warm the slots adapts
            // to the prompts actually served instead of holding the profile's
            // cold members forever.
            let zeros = vec![0.0f32; config.experts.count];
            for layer in 0..config.n_layer {
                store.set_heat(layer, &zeros);
            }
        }
        let prune = match &opts.expert_prune {
            Some(setup) => {
                crate::deepseek41::prune::validate_setup(config, setup)
                    .map_err(|e| bad(format!("expert pruning: {e}")))?;
                let policy = crate::deepseek41::prune::PrunePolicy::from_env()
                    .map_err(|e| bad(format!("expert pruning: {e}")))?;
                let prefill_enabled = crate::deepseek41::prune::prune_prefill_enabled();
                tracing::info!(
                    rule = ?setup.prune.rule,
                    from_rank = setup.prune.from_rank + 1,
                    weights_override = ?policy.weights_override,
                    below_share = ?policy.below_share,
                    max_loss = ?policy.max_loss,
                    prefill_enabled,
                    prefill_max_rows = ?policy.prefill_max_rows,
                    "expert pruning enabled"
                );
                Some(PruneRuntime {
                    setup: setup.clone(),
                    policy,
                    mask_bytes: vec![0; config.n_layer * config.experts.count],
                    stats: PruneStats::default(),
                    logged_stats: PruneStats::default(),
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
            prefill_bytes,
            verify_bytes,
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
        let cpu_act_bytes = cpu_act_bytes(config.n_embd, 1).next_multiple_of(16).max(16);
        let cpu_contrib_bytes =
            (config.experts.used as u64 * config.n_embd as u64 * 4).max(16) as usize;
        let cpu_act_stage = B::PinnedBuffer::new(device, cpu_act_bytes)?;
        let cpu_contrib_stage = B::PinnedBuffer::new(device, cpu_contrib_bytes)?;
        let ds4 = <B::DeepSeek41Kernels as ares_gpu::DeepSeek41Kernels<B>>::load(device)?;
        let experts = <B::ExpertKernels as ares_gpu::ExpertKernels<B>>::load(device)?;
        let row_experts = <B::ExpertRowKernels as ares_gpu::ExpertRowKernels<B>>::load(device)?;
        let prefill = match prefill_frame {
            Some(frame) => {
                let scratch = B::DeviceBuffer::new(device, frame.bytes)?;
                let record_stage = B::PinnedBuffer::new(device, frame.record_bytes as usize)?;
                let n_cells_stage = B::PinnedBuffer::new(device, (max_rows as usize * 4).max(16))?;
                let n_blocks_stage = B::PinnedBuffer::new(device, (max_rows as usize * 4).max(16))?;
                let select_counts_stage =
                    B::PinnedBuffer::new(device, (frame.sub_rows as usize * 4).max(16))?;
                let select_cells_stage = B::PinnedBuffer::new(
                    device,
                    (frame.sub_rows as usize * selection.cell_stride as usize * 4).max(16),
                )?;
                let addresses_stage = B::PinnedBuffer::new(
                    device,
                    (frame.addresses_stride as usize * BATCH_TABLES).max(16),
                )?;
                let items_stage =
                    B::PinnedBuffer::new(device, (frame.sub_rows as usize * 2 * 48).max(16))?;
                let ranges_stage = B::PinnedBuffer::new(
                    device,
                    (frame.sub_rows as usize
                        * (1 + selection.cell_stride as usize)
                        * select::RANGE_BYTES)
                        .max(16),
                )?;
                let rows_stage =
                    B::PinnedBuffer::new(device, (frame.sub_rows as usize * 16).max(16))?;
                let row_ids_stage =
                    B::PinnedBuffer::new(device, (frame.sub_rows as usize * 2 * 4).max(16))?;
                // The fixed window table entries: tile t of the scratch window
                // pool is `CONVERTED | tile` for the store and
                // `CONVERTED | FAR | tile` for sparse attention (far_pool is
                // the scratch pool).
                let mut table_stage =
                    B::PinnedBuffer::new(device, (2 * frame.window_tiles as usize * 4).max(16))?;
                {
                    let bytes = &mut table_stage[..];
                    for t in 0..frame.window_tiles {
                        let far = PAGE_ENTRY | ares_cuda::FAR_ENTRY | t;
                        let store = PAGE_ENTRY | t;
                        let at = t as usize * 4;
                        bytes[at..at + 4].copy_from_slice(&far.to_le_bytes());
                        let at2 = (frame.window_tiles as usize + t as usize) * 4;
                        bytes[at2..at2 + 4].copy_from_slice(&store.to_le_bytes());
                    }
                }
                let tables_at = frame.attn_tables + u64::from(frame.win_far_table_base) * 4;
                // SAFETY: the pinned table holds the fixed entries; the tables
                // scratch has the two window regions after the per-slot page
                // tables.
                unsafe {
                    cx.stream.copy_from_host(
                        scratch.ptr().offset(tables_at),
                        table_stage.as_ptr(),
                        2 * frame.window_tiles as usize * 4,
                    )?;
                    cx.stream.synchronize()?;
                }
                Some(PrefillRuntime {
                    frame,
                    scratch,
                    record_stage,
                    n_cells_stage,
                    n_blocks_stage,
                    select_counts_stage,
                    select_cells_stage,
                    addresses_stage,
                    items_stage,
                    ranges_stage,
                    rows_stage,
                    row_ids_stage,
                    attn_copy_event: B::Event::new(device)?,
                })
            }
            None => None,
        };
        let verify = match verify_frame {
            Some(frame) => Some(verify::VerifyRuntime::<B>::new(device, frame)?),
            None => None,
        };
        let batch_events =
            (0..BATCH_TABLES).map(|_| B::Event::new(device)).collect::<Result<Vec<_>, _>>()?;
        let router_event = B::Event::new(device)?;
        let prefetch = prefetch::Prefetch::<B>::open(device, config)?;
        let cache = EngramCache {
            budget: placement.row_cache,
            limit: placement.row_cache_requested,
            report: Some(row_cache_report.clone()),
        };
        let engram = EngramFeed::open_with_cache(gguf, config, cache, max_slots, &[])
            .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;

        let dspark = match &opts.dspark {
            Some(file) => Some(DsparkDevice::<B>::load(
                cx.device,
                cx.stream,
                cx.ledger,
                file,
                config,
                layout,
                max_rows,
                max_slots,
                slot_stride,
            )?),
            None => None,
        };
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
        let route_prior = std::env::var("ARES_DS4_ROUTE_PRIOR")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0f32)
            .max(0.0);
        let breakdown = breakdown::enabled().then(Breakdown::new);
        Ok(Self {
            config: config.clone(),
            late,
            context,
            max_rows,
            max_slots,
            logit_rows,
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
            route_prior,
            usage: usage.clone(),
            prune,
            frame,
            verify,
            ds4,
            experts,
            row_experts,
            prefill,
            batch_events,
            router_event,
            batch_step_open: false,
            rope_freq_window,
            rope_freq_comp,
            router_bias_host,
            route_logits_stage,
            cpu_act_stage,
            cpu_contrib_stage,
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
            select_cells_dev,
            select_item_stage,
            select_item_dev,
            select_ranges_stage,
            select_ranges_dev,
            scores_dev,
            block_scores_dev,
            cand_mask_dev,
            dspark,
            pending_verify: vec![None; max_slots as usize],
            draft_probs: Vec::new(),
            draft_count: 0,
            draft_ms: 0.0,
            prefetch,
            breakdown,
        })
    }

    /// The layout of this part's checkpoint bytes.
    pub fn checkpoint_layout(&self) -> &DeviceCheckpointLayout {
        &self.checkpoint_layout
    }

    /// The usage profile of this part's model as it is now.
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    /// Writes the usage profile if it has changes since the last write.
    pub fn save_profile(&self) -> Option<Result<std::path::PathBuf, String>> {
        self.usage.save_now()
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
        class: u32,
        mat: &MatInfo,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        self.matvec_raw(step, class, mat.ty, self.mat(mat), mat.n_in, mat.n_out, x, y)
    }

    fn matvec_head(
        &self,
        step: &StepContext<'_, B>,
        mat: &MatInfo,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let act = self.at(self.frame.act);
        // SAFETY: `x` is one row of `mat.n_in` values and `act` has room for
        // its prepared form; both kernels run on the step's stream.
        unsafe {
            step.kernels.quantize_activations(step.stream, x, act, mat.n_in, 1)?;
            if head_fast_enabled() && mat.ty == GgmlType::Q6_K && mat.n_in.is_multiple_of(256) {
                self.ds4.matvec_precise_q6_fast(
                    step.stream,
                    self.mat(mat),
                    act,
                    y,
                    mat.n_in,
                    mat.n_out,
                )?;
            } else if exact_mode() == 1 {
                self.ds4.matvec_precise(
                    step.stream,
                    mat.ty,
                    self.mat(mat),
                    act,
                    y,
                    mat.n_in,
                    mat.n_out,
                    1,
                )?;
            } else {
                step.kernels.matvec_exact(
                    step.stream,
                    mat.ty,
                    self.mat(mat),
                    act,
                    y,
                    mat.n_in,
                    mat.n_out,
                    1,
                )?;
            }
        }
        Ok(())
    }

    /// `y = W x` for activations already prepared in `act`
    /// (`quantize_activations`, or a kernel that writes that layout).
    ///
    /// # Safety
    ///
    /// As the kernels it launches: `w` addresses `n_out` rows of `n_in` values of
    /// `ty`, `act` holds the prepared row, `y` has room for `n_out` values.
    #[allow(clippy::too_many_arguments)]
    unsafe fn product_of_prepared(
        &self,
        step: &StepContext<'_, B>,
        class: u32,
        ty: GgmlType,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's guarantees; both kernels read the prepared row
        // and write `y` on the step's stream.
        unsafe {
            if exact_mode() == 1 {
                self.ds4.matvec_precise(step.stream, ty, w, act, y, n_in, n_out, 1)?;
            } else if exact_mode() == 2
                || f32_selected(class)
                || !<B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty)
            {
                step.kernels.matvec_exact(step.stream, ty, w, act, y, n_in, n_out, 1)?;
            } else {
                step.kernels.matvec(step.stream, ty, w, act, y, n_in, n_out, 1)?;
            }
        }
        Ok(())
    }

    /// Two products that read the same prepared activations: one
    /// [`MatvecTwo`] launch when the backend has it for both matrices, with
    /// the bits of the two separate launches; otherwise one
    /// [`Part::product_of_prepared`] per matrix, both reading `act_a`/`act_b`.
    #[allow(clippy::too_many_arguments)]
    fn product_two_prepared(
        &self,
        step: &StepContext<'_, B>,
        class_a: u32,
        ty_a: GgmlType,
        w_a: DevicePtr,
        y_a: DevicePtr,
        n_out_a: u32,
        n_in_a: u32,
        act_a: DevicePtr,
        class_b: u32,
        ty_b: GgmlType,
        w_b: DevicePtr,
        y_b: DevicePtr,
        n_out_b: u32,
        n_in_b: u32,
        act_b: DevicePtr,
    ) -> Result<(), ModelError> {
        let one_launch = exact_mode() == 0
            && !f32_selected(class_a)
            && !f32_selected(class_b)
            && step.kernels.has_matvec_two()
            && ty_a == ty_b
            && n_in_a == n_in_b
            && act_a == act_b
            && <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty_a);
        if one_launch {
            let two = MatvecTwo {
                ty: ty_a,
                first: MatvecPart { w: w_a, y: y_a, n_out: n_out_a },
                second: Some(MatvecPart { w: w_b, y: y_b, n_out: n_out_b }),
                side: None,
                scale: None,
            };
            // SAFETY: the caller sizes both matrices, outputs and the prepared
            // row; neither output overlaps the other or the input.
            unsafe {
                step.kernels.matvec_two(step.stream, &two, act_a, n_in_a, 1)?;
            }
            Ok(())
        } else {
            // SAFETY: as for `product_of_prepared` on each matrix.
            unsafe {
                self.product_of_prepared(step, class_a, ty_a, w_a, act_a, y_a, n_in_a, n_out_a)?;
                self.product_of_prepared(step, class_b, ty_b, w_b, act_b, y_b, n_in_b, n_out_b)?;
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_raw(
        &self,
        step: &StepContext<'_, B>,
        class: u32,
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
            self.product_of_prepared(step, class, ty, w, act, y, n_in, n_out)?;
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

    /// Applies the commit of the step before: restores the host and device
    /// state of the accepted rows of each verify window and seeds the DSpark
    /// rings from their taps.
    fn apply_commits(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        let commits: Vec<_> = (0..step.record.commits()).map(|i| step.record.commit(i)).collect();
        for commit in commits {
            if commit.slot >= self.max_slots {
                return Err(ModelError::Invalid(format!(
                    "a commit names slot {} of {}",
                    commit.slot, self.max_slots
                )));
            }
            if commit.tree {
                return Err(ModelError::Invalid(
                    "DeepSeek-V4.1 runtime: draft tree commits are not supported".into(),
                ));
            }
            let slot = commit.slot;
            let Some(pending) = self.pending_verify[slot as usize].take() else { continue };
            let accepted = commit.accepted.min(pending.rows);
            if accepted == 0 {
                self.pending_verify[slot as usize] = Some(pending);
                continue;
            }
            if pending.pos0 != commit.position {
                return Err(ModelError::Invalid(format!(
                    "the commit of slot {slot} at cell {} names a window at cell {}",
                    commit.position, pending.pos0
                )));
            }
            let accepted_n = accepted as usize;
            let mut host = pending.pre_host.clone();
            for &token in &pending.tokens[..accepted_n] {
                host.push_token(&self.config, token)
                    .map_err(|e| ModelError::Invalid(format!("sequence host state: {e}")))?;
            }
            self.slots[slot as usize] = host;
            if self.config.engram.is_some() {
                let pos = self.slots[slot as usize].position() as u32;
                let recent = self.slots[slot as usize].recent_tokens().to_vec();
                self.engram
                    .restore_state(slot, pos, &recent)
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
            }
            if self.dspark.is_some() {
                let state = self.state.ptr().offset(u64::from(slot) * self.slot_stride);
                let mut positions = Vec::new();
                let mut taps = Vec::new();
                for i in 0..accepted_n {
                    if let Some(tr) = pending.tap_rows.get(i).copied().flatten() {
                        positions.push(pending.pos0 + i as u32);
                        taps.push(tr);
                    }
                }
                if let Some(ds) = self.dspark.as_mut() {
                    ds.restore_state(step.stream, state, slot, accepted, self.slot_stride)?;
                    if !taps.is_empty() {
                        ds.seed_rows(
                            step.stream,
                            &self.ds4,
                            step.kernels,
                            slot,
                            &positions,
                            &taps,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Records the verify windows of the step for the next commit and seeds
    /// the DSpark rings of every direct row from its taps.
    fn finish_dspark_step(
        &mut self,
        step: &StepContext<'_, B>,
        metas: &[RowMeta],
        direct_row: &[bool],
        pre_hosts: &[Option<SlotHostState>],
        tap_base: u32,
    ) -> Result<(), ModelError> {
        let record = &step.record;
        for i in 0..record.segments() {
            let segment = record.segment(i);
            if segment.direct || segment.n_rows == 0 {
                continue;
            }
            let slot = segment.slot as usize;
            if slot >= self.max_slots as usize {
                return Err(ModelError::Invalid(format!(
                    "a window names slot {} of {}",
                    segment.slot, self.max_slots
                )));
            }
            if self.pending_verify[slot].is_some() {
                return Err(ModelError::Invalid(format!(
                    "slot {slot} has two draft windows waiting for a commit"
                )));
            }
            let mut tokens = Vec::with_capacity(segment.n_rows as usize);
            let mut tap_rows = Vec::with_capacity(segment.n_rows as usize);
            let cap = self.dspark.as_ref().map_or(0, |ds| ds.tap_rows());
            for k in 0..segment.n_rows {
                let r = (segment.row0 + k) as usize;
                let Some(meta) = metas.get(r) else {
                    return Err(ModelError::Invalid(format!(
                        "a window names row {r} past {} rows",
                        metas.len()
                    )));
                };
                tokens.push(meta.token);
                let tr = r as u32;
                tap_rows.push((tr >= tap_base && tr - tap_base < cap).then_some(tr - tap_base));
            }
            let Some(pre_host) = pre_hosts[slot].clone() else {
                return Err(ModelError::Invalid(format!(
                    "slot {slot}: a verify window has no host state before it"
                )));
            };
            self.pending_verify[slot] = Some(PendingVerify {
                pos0: segment.pos0 as u32,
                rows: segment.n_rows,
                tokens,
                tap_rows,
                pre_host,
            });
        }
        let cap = match self.dspark.as_ref() {
            Some(ds) => ds.tap_rows(),
            None => return Ok(()),
        };
        let mut i = 0usize;
        while i < metas.len() {
            if !direct_row.get(i).copied().unwrap_or(false)
                || metas[i].skip
                || (i as u32) < tap_base
            {
                i += 1;
                continue;
            }
            let slot = metas[i].slot;
            let mut positions = Vec::new();
            let mut taps = Vec::new();
            let mut j = i;
            while j < metas.len()
                && direct_row.get(j).copied().unwrap_or(false)
                && !metas[j].skip
                && metas[j].slot == slot
                && (j == i || metas[j].pos == metas[j - 1].pos.wrapping_add(1))
            {
                let tr = j as u32 - tap_base;
                if tr < cap {
                    positions.push(metas[j].pos);
                    taps.push(tr);
                }
                j += 1;
            }
            if !positions.is_empty() {
                let Some(ds) = self.dspark.as_mut() else { break };
                ds.seed_rows(step.stream, &self.ds4, step.kernels, slot, &positions, &taps)?;
            }
            i = j.max(i + 1);
        }
        Ok(())
    }

    /// Runs a step that only drafts: every window segment's DSpark chain,
    /// written to the drafter's list and to the record's token rows.
    fn run_drafts_only(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        let started = Instant::now();
        let record = &step.record;
        let Some(_) = self.dspark.as_ref() else {
            return Err(ModelError::Invalid(
                "DeepSeek-V4.1 runtime: a drafts-only step without a DSpark drafter".into(),
            ));
        };
        let n_vocab = self.config.n_vocab as u32;
        let output = self.layout.output;
        let output_ptr = self.mat(&output);
        let rows = self.rows.clone();
        let block = self.dspark.as_ref().expect("checked above").config().block as u32;
        let mut tokens_all: Vec<u32> = Vec::new();
        let mut probs_all: Vec<f32> = Vec::new();
        let mut writes: Vec<(DevicePtr, usize, u32)> = Vec::new();
        for i in 0..record.segments() {
            let segment = record.segment(i);
            match record.drafter(i) {
                Some(1) => {}
                None => continue,
                other => {
                    return Err(ModelError::Invalid(format!(
                        "DeepSeek-V4.1 runtime: drafter {other:?} of a drafts-only step is not \
                         the DSpark drafter"
                    )));
                }
            }
            if segment.slot >= self.max_slots {
                return Err(ModelError::Invalid(format!(
                    "a window names slot {} of {}",
                    segment.slot, self.max_slots
                )));
            }
            if segment.pos0 < 0 {
                return Err(ModelError::Invalid("a draft window has a negative cell".into()));
            }
            let count = segment.n_rows.saturating_sub(1);
            if count == 0 {
                continue;
            }
            if count > block {
                return Err(ModelError::Invalid(format!(
                    "a draft window asks for {count} drafts; the DSpark file makes {block}"
                )));
            }
            let anchor = record.row(segment.row0).token;
            if anchor >= n_vocab {
                return Err(ModelError::Invalid(format!(
                    "a draft window anchor {anchor} is outside the vocabulary of {n_vocab}"
                )));
            }
            let p0 = segment.pos0 as u32;
            let (tokens, confidence) = {
                let ds = self.dspark.as_mut().expect("checked above");
                ds.draft(
                    step.stream,
                    &self.ds4,
                    step.kernels,
                    segment.slot,
                    p0,
                    anchor,
                    count,
                    &rows,
                    &output,
                    output_ptr,
                )?
            };
            if tokens.len() < count as usize {
                return Err(ModelError::Invalid(format!(
                    "the DSpark drafter made {} drafts, the window asks for {count}",
                    tokens.len()
                )));
            }
            let start = tokens_all.len();
            tokens_all.extend_from_slice(&tokens[..count as usize]);
            probs_all.extend_from_slice(&confidence[..count as usize]);
            let dest = step
                .record_on_device
                .offset(record.tokens_offset())
                .offset(u64::from(segment.row0 + 1) * 4);
            writes.push((dest, start, count));
        }
        if !tokens_all.is_empty() {
            let ds = self.dspark.as_mut().expect("checked above");
            ds.publish_tokens(step.stream, &tokens_all, &writes)?;
        }
        step.stream.synchronize()?;
        self.draft_count = tokens_all.len() as u32;
        self.draft_probs = probs_all;
        self.draft_ms = started.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Where the step enqueued last left its own drafted tokens, and how many.
    pub fn model_drafts(&self) -> Option<(DevicePtr, u32)> {
        (self.draft_count > 0)
            .then(|| self.dspark.as_ref().map(|ds| (ds.draft_list_ptr(), self.draft_count)))
            .flatten()
    }

    /// The probabilities of the drafts of the step that ran last.
    pub fn draft_probs(&self) -> &[f32] {
        &self.draft_probs
    }

    /// Milliseconds the DSpark drafter took in the step that ran last.
    pub fn draft_ms(&self) -> f64 {
        self.draft_ms
    }

    /// Enqueues one step of up to `max_rows` rows on the stream.
    pub fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let step_started = Instant::now();
        if let Some(b) = &mut self.breakdown {
            b.begin();
        }
        // The warm-up and the steps that measure what a step costs run token 0 at every
        // position: their routes must not teach the store's heat or move the profile's
        // hottest experts out of VRAM.
        self.store.learn(!self.usage.is_measuring());
        let record = &step.record;
        self.faults.clear();
        self.draft_count = 0;
        self.draft_probs.clear();
        self.draft_ms = 0.0;
        let rows = record.rows() as usize;
        if rows > self.max_rows as usize {
            return Err(ModelError::Invalid(format!(
                "a step of {rows} rows; this part holds {}",
                self.max_rows
            )));
        }
        if (0..record.segments()).any(|i| record.tree(i)) {
            return Err(ModelError::Invalid(
                "DeepSeek-V4.1 runtime: draft trees are not supported by DSpark".into(),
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
        // The commit of the step before runs before the copies and the rows.
        if self.dspark.is_some() || record.commits() > 0 {
            self.apply_commits(step)?;
        }
        // The prefix cache's copies run after the table updates and before the
        // rows: saves, page copies, restores.
        slots::enqueue_copies(self, step.stream, step.pages, record)?;
        if rows == 0 {
            return Ok(None);
        }
        if record.drafts_only() {
            return self.run_drafts_only(step).map(|_| None);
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

        // Ask for the Engram rows of every non-skipped row of the step in one
        // batch at the start, so the reads of the whole chunk are deduplicated
        // and sorted by offset while the attention staging runs.
        let mut engram_cursor = 0usize;
        let mut engram_batch = if self.config.engram.is_some() {
            let ask_started = Instant::now();
            if let Some(b) = &mut self.breakdown {
                b.begin_engram(&self.engram);
            }
            let batch = self.start_engram_batch(&mut metas, &mut engram_cursor)?;
            if let Some(active) = &batch {
                self.engram
                    .ask_rows(&active.requests)
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
            }
            if let Some(b) = &mut self.breakdown {
                b.engram_ask(ask_started.elapsed());
            }
            batch
        } else {
            None
        };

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

        // Collect each Engram batch and advance the feed's sequence windows.
        if self.config.engram.is_some() {
            while let Some(active) = engram_batch.take() {
                let wait_started = Instant::now();
                self.finish_engram_batch(active)?;
                if let Some(b) = &mut self.breakdown {
                    b.engram_wait(wait_started.elapsed());
                }
                let ask_started = Instant::now();
                engram_batch = self.start_engram_batch(&mut metas, &mut engram_cursor)?;
                if let Some(next) = &engram_batch {
                    self.engram
                        .ask_rows(&next.requests)
                        .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                }
                if let Some(b) = &mut self.breakdown {
                    b.engram_ask(ask_started.elapsed());
                }
            }
            if let Some(b) = &mut self.breakdown {
                b.end_engram(&self.engram);
            }
        }

        // Which rows are direct (all of a verify window's rows are not) and
        // the host state before each slot's verify window.
        let mut direct_row = vec![true; rows];
        let mut pre_hosts: Vec<Option<SlotHostState>> = vec![None; self.max_slots as usize];
        for i in 0..record.segments() {
            let segment = record.segment(i);
            if segment.direct {
                continue;
            }
            if segment.slot >= self.max_slots {
                return Err(ModelError::Invalid(format!(
                    "a window names slot {} of {}",
                    segment.slot, self.max_slots
                )));
            }
            if segment.row0 as usize + segment.n_rows as usize > rows {
                return Err(ModelError::Invalid(format!(
                    "a window's rows {}..{} are past {rows} rows",
                    segment.row0,
                    segment.row0 + segment.n_rows
                )));
            }
            let Some(ds) = &self.dspark else {
                return Err(ModelError::Invalid(
                    "DeepSeek-V4.1 runtime: a draft window without a DSpark drafter".into(),
                ));
            };
            if segment.n_rows > ds.window_rows() {
                return Err(ModelError::Invalid(format!(
                    "a draft window of {} rows; the DSpark drafter holds {}",
                    segment.n_rows,
                    ds.window_rows()
                )));
            }
            for k in 0..segment.n_rows {
                direct_row[(segment.row0 + k) as usize] = false;
            }
            let slot = segment.slot as usize;
            if pre_hosts[slot].is_none() {
                pre_hosts[slot] = Some(self.slots[slot].clone());
            }
        }
        let tap_info = self.dspark.as_ref().map(|ds| {
            let keep = rows.min(ds.config().window) as u32;
            (rows as u32 - keep, keep)
        });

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

        // Upload the staged inputs once, before any row's kernels.
        let embed_bytes = (rows * n as usize * 4) as u64;
        let stage_bytes = (rows * n_layer * LAYER_STAGE_BYTES) as u64;
        let rows_bytes = (rows * 4) as u64;
        let engram_bytes =
            if self.config.engram.is_some() { (rows as u64) * self.engram_row_bytes } else { 0 };
        bd_start(&mut self.breakdown, step, OTHER)?;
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
        bd_end(&mut self.breakdown, step, OTHER)?;

        let mut any_wanted = false;
        for meta in &metas {
            if meta.wanted.is_some() {
                any_wanted = true;
            }
        }
        let batch = rows > 1
            && self.prefill.is_some()
            && replay_rows.is_empty()
            && self.route_prior == 0.0
            && direct_row.iter().all(|&direct| direct)
            && metas.iter().all(|meta| !meta.skip)
            && metas.windows(2).all(|pair| {
                pair[0].slot == pair[1].slot && pair[1].pos == pair[0].pos.wrapping_add(1)
            })
            && self.layout.layers.iter().all(|layer| layer.expert_shape.check_rows().is_ok())
            && self.prefill_work_is_suffix(&metas);
        self.begin_expert_batch(step.stream)?;
        let verify_starts = if !batch {
            let mut starts = vec![0u32; rows];
            for i in 0..record.segments() {
                let segment = record.segment(i);
                if segment.direct || segment.n_rows == 0 {
                    continue;
                }
                let n = segment.n_rows;
                let start = segment.row0 as usize;
                if start + n as usize > rows {
                    continue;
                }
                if self.verify_group_eligible(&metas, &direct_row, start, n) {
                    starts[start] = n;
                }
            }
            starts
        } else {
            Vec::new()
        };
        let verify_rows = verify_starts.iter().copied().max().unwrap_or(0);
        let single_decode_row = rows == 1
            && metas
                .first()
                .is_some_and(|meta| meta.wanted.is_some() && !meta.replay && !meta.skip);
        let prefetch_eligible = self.prefetch.is_some()
            && !batch
            && self.route_prior == 0.0
            && (single_decode_row || verify_rows > 0);
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.begin_step(prefetch_eligible);
        }
        let observing = self.prefetch.as_ref().is_some_and(prefetch::Prefetch::observing);
        let prefetch_depth = if prefetch_eligible {
            if observing {
                prefetch::MAX_AHEAD
            } else {
                let prefetch_rows = if verify_rows > 0 { verify_rows as usize } else { 1 };
                self.store.ahead_depth(prefetch_rows, prefetch::MAX_AHEAD)
            }
        } else {
            0
        };
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.set_depth(prefetch_depth);
        }
        let mut result: Result<(), ModelError> = Ok(());
        if batch {
            if let Err(error) = self.enqueue_prefill_chunk(step, &metas) {
                result = Err(error);
            }
        } else {
            // Run each row's layers in order on the stream. All rows of the
            // step share one expert store step: each row's route record is
            // read and its misses resolved before its layers' expert kernels,
            // and the stream is synchronized once before the store ends the
            // step. `moe` releases each layer's picks after launching its
            // kernels so the next row can bring other experts into the same
            // slots.
            let mut verify_at: Vec<Option<(u32, u32)>> = vec![None; rows];
            for i in 0..record.segments() {
                let segment = record.segment(i);
                if !segment.direct {
                    for k in 0..segment.n_rows {
                        if ((segment.row0 + k) as usize) < rows {
                            verify_at[(segment.row0 + k) as usize] = Some((segment.slot, k));
                        }
                    }
                }
            }
            let mut r = 0usize;
            while r < rows {
                let meta = &metas[r];
                if meta.skip {
                    r += 1;
                    continue;
                }
                let group = verify_starts[r];
                if group > 0 {
                    if let Err(error) = self.enqueue_verify_group(step, r, group, &metas) {
                        let _ = step.stream.synchronize();
                        result = Err(error);
                        break;
                    }
                    self.usage.end_rows(group as u64);
                    r += group as usize;
                    continue;
                }
                self.store.device_mut(0).fence(step.stream).map_err(store_error)?;
                if let Err(error) = self.enqueue_row(step, r, meta, &metas) {
                    let _ = step.stream.synchronize();
                    result = Err(error);
                    break;
                }
                if let Some((slot, k)) = verify_at[r]
                    && let Some(ds) = self.dspark.as_ref()
                {
                    let state = self.state.ptr().offset(u64::from(slot) * self.slot_stride);
                    if let Err(error) =
                        ds.snapshot_state(step.stream, state, slot, k, self.slot_stride)
                    {
                        result = Err(error);
                        break;
                    }
                }
                self.usage.end_row();
                r += 1;
            }
        }
        if result.is_ok()
            && self.dspark.is_some()
            && let Err(error) = self.finish_dspark_step(
                step,
                &metas,
                &direct_row,
                &pre_hosts,
                tap_info.map_or(0, |(base, _)| base),
            )
        {
            result = Err(error);
        }
        if result.is_ok() {
            let sync_started = Instant::now();
            if let Err(error) = step.stream.synchronize() {
                result = Err(error.into());
            } else if batch {
                self.usage.end_rows(rows as u64);
            }
            if let Some(b) = &mut self.breakdown {
                b.final_sync(sync_started.elapsed());
            }
        } else {
            let sync_started = Instant::now();
            let _ = step.stream.synchronize();
            if let Some(b) = &mut self.breakdown {
                b.final_sync(sync_started.elapsed());
            }
        }
        let ended = self.end_expert_batch();
        if result.is_ok() {
            result = ended;
        } else {
            let _ = ended;
        }
        self.usage.save_if_due();
        let total_ms = step_started.elapsed().as_secs_f64() * 1e3;
        if result.is_ok() {
            let stats = if self.breakdown.is_some() { Some(self.store.take_stats()) } else { None };
            if let Some(b) = &mut self.breakdown {
                let kind = if rows == 1 && !batch {
                    "decode"
                } else if batch {
                    "prompt"
                } else {
                    "wide"
                };
                let detail = if batch {
                    "batch"
                } else if rows == 1 {
                    "row"
                } else {
                    "rows"
                };
                b.log(kind, detail, rows, batch, total_ms, stats.as_ref());
                if let Some(prune) = &mut self.prune {
                    let dp = prune.stats.picks.saturating_sub(prune.logged_stats.picks);
                    let dt = prune.stats.touched.saturating_sub(prune.logged_stats.touched);
                    let ds = prune.stats.stood_in.saturating_sub(prune.logged_stats.stood_in);
                    prune.logged_stats = prune.stats;
                    if dp > 0 {
                        tracing::debug!(
                            target: "ares_ds4_breakdown",
                            event = "ds4_prune_step",
                            kind,
                            rows,
                            picks = dp,
                            touched = dt,
                            stood_in = ds,
                            "ds4 prune step kind={kind} rows={rows} picks={dp} touched={dt} stood_in={ds}"
                        );
                    }
                }
            }
            if let Some(prefetch) = self.prefetch.as_mut() {
                prefetch.log_observe_step();
            }
        } else if let Some(b) = &mut self.breakdown {
            b.begin();
        }
        result?;
        if !any_wanted {
            return Ok(None);
        }
        Ok(Some(Logits { ptr: self.at(self.frame.logits), stride: n_vocab, first_token: 0 }))
    }

    /// Refreshes the pruning tier mask of one layer right before its router
    /// decisions run so promotions and arrivals from earlier layers are seen.
    fn prepare_prune_layer(&mut self, layer: usize) {
        let Self { prune, store, config, .. } = self;
        let Some(prune) = prune else { return };
        let count = config.experts.count;
        let at = layer * count;
        if let Some(out) = prune.mask_bytes.get_mut(at..at + count) {
            out.fill(0);
            store.mark_present(layer, out);
        }
    }

    /// What the routers pruned since the last call.
    pub fn take_prune_stats(&mut self) -> PruneStats {
        self.prune
            .as_mut()
            .map(|p| {
                p.logged_stats = PruneStats::default();
                std::mem::take(&mut p.stats)
            })
            .unwrap_or_default()
    }

    /// Builds the next Engram batch starting at `cursor`: every non-skipped
    /// row of one slot that continues its run is added to the batch, a row
    /// whose sequence position disagrees faults and is skipped, and a slot
    /// whose positions are no longer contiguous closes the batch so its
    /// sequence advances before the next run starts.
    fn start_engram_batch(
        &mut self,
        metas: &mut [RowMeta],
        cursor: &mut usize,
    ) -> Result<Option<EngramBatch>, ModelError> {
        let mut requests = Vec::new();
        let mut rows = Vec::new();
        let mut runs: Vec<EngramRun> = Vec::new();
        let mut open: Vec<Option<usize>> = vec![None; self.max_slots as usize];
        while *cursor < metas.len() {
            let r = *cursor;
            if metas[r].skip {
                *cursor += 1;
                continue;
            }
            let slot = metas[r].slot;
            let pos = metas[r].pos;
            if let Some(run_index) = open[slot as usize] {
                let run = &mut runs[run_index];
                if u64::from(pos) != run.next_position {
                    break;
                }
                requests.push(engram::RowRequest { slot, position: pos, token: metas[r].token });
                rows.push(r);
                run.tokens.push(metas[r].token);
                run.next_position += 1;
                *cursor += 1;
                continue;
            }
            if let Some(fault) = self
                .engram
                .begin_sequence(slot, pos)
                .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?
            {
                SequenceFault::add_to(&mut self.faults, fault);
                metas[r].skip = true;
                *cursor += 1;
                continue;
            }
            let run_index = runs.len();
            runs.push(EngramRun {
                slot,
                tokens: vec![metas[r].token],
                next_position: u64::from(pos) + 1,
            });
            open[slot as usize] = Some(run_index);
            requests.push(engram::RowRequest { slot, position: pos, token: metas[r].token });
            rows.push(r);
            *cursor += 1;
        }
        if requests.is_empty() {
            return Ok(None);
        }
        Ok(Some(EngramBatch { requests, rows, runs, total_rows: metas.len() }))
    }

    /// Waits for the current Engram batch, copies its staged rows into the
    /// pinned staging at each row's slot, and advances the feed's sequence
    /// windows with the batch's tokens.
    fn finish_engram_batch(&mut self, batch: EngramBatch) -> Result<(), ModelError> {
        while !self.engram.is_done() {
            self.engram.poll();
            std::thread::yield_now();
        }
        let staged =
            self.engram.rows().map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
        let e = self.config.engram.as_ref().expect("Engram batch with configuration");
        let layers = e.layers.len();
        let layer_bytes = e
            .cols()
            .checked_mul(
                engram::row_bytes(e)
                    .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?,
            )
            .ok_or_else(|| ModelError::Invalid("Engram layer bytes overflow".into()))?;
        if staged.tokens() != batch.rows.len() {
            return Err(ModelError::Invalid(format!(
                "Engram staged {} tokens for a batch of {} rows",
                staged.tokens(),
                batch.rows.len()
            )));
        }
        for layer_index in 0..layers {
            let layer = staged
                .layer(layer_index)
                .map_err(|x| ModelError::Invalid(format!("Engram feed: {x}")))?;
            let expected =
                batch.rows.len().checked_mul(layer_bytes).ok_or_else(|| {
                    ModelError::Invalid("Engram staged layer bytes overflow".into())
                })?;
            if layer.len() != expected {
                return Err(ModelError::Invalid(format!(
                    "Engram layer {layer_index} staged {} bytes, expected {expected}",
                    layer.len()
                )));
            }
            for (token_index, &r) in batch.rows.iter().enumerate() {
                let source = token_index * layer_bytes;
                let at = (layer_index * batch.total_rows + r) * layer_bytes;
                self.engram_stage
                    .as_mut()
                    .expect("Engram staging exists when Engram is configured")
                    [at..at + layer_bytes]
                    .copy_from_slice(&layer[source..source + layer_bytes]);
            }
        }
        for run in batch.runs {
            self.engram
                .advance(run.slot, &run.tokens)
                .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
        }
        Ok(())
    }

    /// The forward pass of one row through every layer.
    fn enqueue_row(
        &mut self,
        step: &StepContext<'_, B>,
        r: usize,
        meta: &RowMeta,
        metas: &[RowMeta],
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
        let tap_row = self.dspark.as_ref().and_then(|ds| {
            let keep = metas.len().min(ds.config().window);
            let base = metas.len() - keep;
            (r >= base && r - base < ds.tap_rows() as usize).then_some((r - base) as u32)
        });

        bd_layer(&mut self.breakdown, 0);
        bd_label(&mut self.breakdown, TRACE_EMBED);
        bd_start(&mut self.breakdown, step, DENSE)?;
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
        bd_split(&mut self.breakdown, step, DENSE, TRACE_HC)?;

        let mut selected = Selected::default();
        let late = self.late;
        let distance = if meta.wanted.is_some() { 0 } else { meta.distance };
        for layer in 0..n_layer {
            bd_layer(&mut self.breakdown, layer);
            bd_label(&mut self.breakdown, TRACE_HC);
            if let (Some(ds), Some(tr)) = (self.dspark.as_ref(), tap_row)
                && let Some(k) = ds.tap_index(layer)
            {
                let out = ds.tap_ptr(k, tr);
                // SAFETY: `h` holds the row's `hc` streams and `out` one row
                // of `n` values.
                unsafe {
                    self.ds4.hc_mean(stream, h, out, 1, n as u32, hc as u32)?;
                }
            }
            let work = match late {
                Some(late) => late.work(layer, distance, meta.replay),
                None => LayerWork::Full,
            };
            if work == LayerWork::Skip {
                break;
            }
            if work == LayerWork::Full {
                self.take_prefetch(layer)?;
            }
            if layer > 0 {
                bd_start(&mut self.breakdown, step, DENSE)?;
            }
            let lw = self.layout.layers[layer].clone();
            let ratio = self.config.attention.compress_ratios[layer];
            // Engram on the layers that apply it.
            if let Some(ef) = &lw.engram {
                let e = self.config.engram.as_ref().expect("Engram layout with configuration");
                let row_bytes = engram::row_bytes(e)
                    .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?;
                let cols = e.cols();
                let layers = e.layers.len().max(1);
                let layer_bytes = self.engram_row_bytes / layers as u64;
                let layer_at = ef.layer_index as u64 * metas.len() as u64 * layer_bytes
                    + r as u64 * layer_bytes;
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
                    self.matvec(step, F32_ENGRAM, &ef.kv, rows_out, kv_out)?;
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
                bd_end(&mut self.breakdown, step, DENSE)?;
                bd_label(&mut self.breakdown, TRACE_ATTN_QKV);
                bd_start(&mut self.breakdown, step, ATTENTION)?;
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
                bd_end(&mut self.breakdown, step, ATTENTION)?;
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

            bd_end(&mut self.breakdown, step, DENSE)?;
            bd_label(&mut self.breakdown, TRACE_ATTN_QKV);
            bd_start(&mut self.breakdown, step, ATTENTION)?;
            self.attention(step, r, layer, slot, pos, ratio, meta.replay, x, &mut selected, false)?;
            bd_end(&mut self.breakdown, step, ATTENTION)?;
            bd_label(&mut self.breakdown, TRACE_HC);
            bd_start(&mut self.breakdown, step, DENSE)?;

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

            bd_split(&mut self.breakdown, step, DENSE, TRACE_ROUTER)?;
            self.moe(step, layer, x)?;
            bd_label(&mut self.breakdown, TRACE_HC);
            bd_start(&mut self.breakdown, step, DENSE)?;

            let moe_out = self.at(self.frame.moe_out);
            // SAFETY: as above.
            unsafe {
                self.ds4.hc_post(stream, moe_out, h2, post, comb, n as u32, hc as u32, 1, h)?;
            }
            bd_end(&mut self.breakdown, step, DENSE)?;
        }

        if let Some(ordinal) = meta.wanted {
            bd_layer(&mut self.breakdown, n_layer);
            bd_label(&mut self.breakdown, TRACE_HEAD_NORM);
            bd_start(&mut self.breakdown, step, HEAD)?;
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
            bd_split(&mut self.breakdown, step, HEAD, TRACE_HEAD_OUT)?;
            let logits = self
                .at(self.frame.logits)
                .offset(u64::from(ordinal) * u64::from(self.config.n_vocab as u32) * 4);
            self.matvec_head(step, &self.layout.output, final_x, logits)?;
            bd_end(&mut self.breakdown, step, HEAD)?;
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
        let act_x = self.at(self.frame.act_x);
        // Every projection that reads the normed `x` of this layer reuses one
        // prepared activation row: q_a, kv, the compressor and the indexer
        // projection.
        // SAFETY: `x` is one row of `n_embd` f32 values, `act_x` has room for
        // its prepared form, and every reader runs after this on the stream.
        unsafe {
            step.kernels.quantize_activations(stream, x, act_x, n as u32, 1)?;
        }

        if !source_only {
            // Queries: q_a -> q_a_norm -> q_b -> RoPE. The shared K/V product
            // reads the same prepared `x`, so both leave in one launch when
            // the backend has `matvec_two` for them.
            self.product_two_prepared(
                step,
                F32_Q_A,
                lw.q_a.ty,
                self.mat(&lw.q_a),
                qr,
                lw.q_a.n_out,
                lw.q_a.n_in,
                act_x,
                F32_KV,
                lw.kv.ty,
                self.mat(&lw.kv),
                kv,
                lw.kv.n_out,
                lw.kv.n_in,
                act_x,
            )?;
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
            self.matvec(step, F32_Q_B, &lw.q_b, qr_norm, q)?;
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
            // SAFETY: above; kv has one vector of head_dim values.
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
                    128,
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
                // SAFETY: comp.kv reads the prepared `x` in `act_x` and writes
                // one row of head_dim values into `ck`.
                unsafe {
                    self.product_of_prepared(
                        step,
                        F32_COMPRESSOR,
                        comp.kv.ty,
                        self.mat(&comp.kv),
                        act_x,
                        ck,
                        comp.kv.n_in,
                        comp.kv.n_out,
                    )?;
                }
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
                let gate = comp.gate.ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: ratio 2 compressor has no gate"))
                })?;
                let act = self.at(self.frame.act);
                // SAFETY: `pending` is one row of n_embd f32 values and `act`
                // has room for its prepared form.
                unsafe {
                    step.kernels.quantize_activations(stream, pending, act, comp.kv.n_in, 1)?;
                }
                self.product_two_prepared(
                    step,
                    F32_COMPRESSOR,
                    comp.kv.ty,
                    self.mat(&comp.kv),
                    ck,
                    comp.kv.n_out,
                    comp.kv.n_in,
                    act,
                    F32_COMPRESSOR,
                    gate.ty,
                    self.mat(&gate),
                    cg,
                    gate.n_out,
                    gate.n_in,
                    act,
                )?;
                self.product_two_prepared(
                    step,
                    F32_COMPRESSOR,
                    comp.kv.ty,
                    self.mat(&comp.kv),
                    ck.offset(head_dim as u64 * 4),
                    comp.kv.n_out,
                    comp.kv.n_in,
                    act_x,
                    F32_COMPRESSOR,
                    gate.ty,
                    self.mat(&gate),
                    cg.offset(head_dim as u64 * 4),
                    gate.n_out,
                    gate.n_in,
                    act_x,
                )?;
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
                    self.matvec(step, F32_INDEXER, &k_mat, latent, k_idx)?;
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
                            select::page_cells(ratio),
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
                        select::page_cells(ratio),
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
            self.matvec(step, F32_INDEXER, &ix.q_b, qr_norm, iq)?;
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
                self.select_cells_for_row(
                    step,
                    layer,
                    ix,
                    source_layer,
                    slot,
                    cells,
                    act_x,
                    selected,
                )?;
            } else {
                selected.ready = true;
                selected.count = 0;
            }
        }

        bd_split(&mut self.breakdown, step, ATTENTION, TRACE_ATTN_CORE)?;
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
            if attn_f32_enabled() {
                self.ds4.attn_f32(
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
                    select::page_cells(ratio),
                    self.layout.kv_entry_bytes as u32,
                    (head_dim as u32) * 2,
                    cells_ptr,
                    n_cells,
                    o,
                )?;
            } else {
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
                    select::page_cells(ratio),
                    self.layout.kv_entry_bytes as u32,
                    (head_dim as u32) * 2,
                    cells_ptr,
                    n_cells,
                    o,
                )?;
            }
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
        let grouped = output_a_grouped_enabled()
            && exact_mode() == 0
            && !f32_selected(F32_OUTPUT_A)
            && output_groups > 0
            && output_groups <= ares_gpu::MAX_BATCH as usize
            && <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(lw.output_a.ty);
        if grouped {
            let group_act = self.at(self.frame.group_act);
            // SAFETY: `o` holds `output_groups * group_cols` values, `group_act`
            // holds their prepared rows, and the grouped kernel writes
            // `output_groups * output_lora_rank` values into `joined`.
            unsafe {
                step.kernels.quantize_activations(
                    stream,
                    o,
                    group_act,
                    group_cols as u32,
                    output_groups as u32,
                )?;
                self.ds4.output_a_grouped(
                    stream,
                    lw.output_a.ty,
                    self.mat(&lw.output_a),
                    group_act,
                    joined,
                    group_cols as u32,
                    output_lora_rank as u32,
                    output_groups as u32,
                )?;
            }
        } else {
            let row_bytes = lw.output_a.row_bytes();
            for g in 0..output_groups {
                let input = o.offset(g as u64 * group_cols as u64 * 4);
                let output = joined.offset(g as u64 * output_lora_rank as u64 * 4);
                let weight =
                    self.mat(&lw.output_a).offset(g as u64 * output_lora_rank as u64 * row_bytes);
                self.matvec_raw(
                    step,
                    F32_OUTPUT_A,
                    lw.output_a.ty,
                    weight,
                    group_cols as u32,
                    output_lora_rank as u32,
                    input,
                    output,
                )?;
            }
        }
        self.matvec(step, F32_OUTPUT_B, &lw.output_b, joined, attn_out)?;
        Ok(())
    }

    /// Opens a store step for a batch of rows, once per multi-row step (or
    /// around a standalone call of [`Part::moe_routed_rows`]).
    pub fn begin_expert_batch(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        if self.batch_step_open {
            return Ok(());
        }
        self.store.begin_step().map_err(store_error)?;
        self.batch_step_open = true;
        if let Err(error) = self.store.device_mut(0).fence(stream) {
            self.batch_step_open = false;
            let _ = self.store.end_step();
            return Err(store_error(error));
        }
        Ok(())
    }

    /// Closes the store step opened by [`Part::begin_expert_batch`].
    pub fn end_expert_batch(&mut self) -> Result<(), ModelError> {
        if !self.batch_step_open {
            return Ok(());
        }
        self.batch_step_open = false;
        self.store.end_step().map_err(store_error)
    }

    /// The store's counters, including the bytes read from the file into
    /// staging for wide steps ([`StoreStats::transit_read_bytes`]) and the
    /// expert reads those count.
    pub fn expert_store_stats(&self) -> &StoreStats {
        self.store.stats()
    }

    /// Reads the rows-form route record of `layer` from the device once and
    /// returns the picks to the host. The caller has waited for the router's
    /// kernels to finish, or lets this method's copy and synchronize do it.
    pub fn read_expert_picks(
        &mut self,
        step: &StepContext<'_, B>,
        shape: &ExpertShape,
        rows: u32,
        record: DevicePtr,
    ) -> Result<BatchPicks, ModelError> {
        let bytes = 16 + 8 * rows as usize * shape.top_k as usize;
        let prefill = self.prefill.as_mut().ok_or_else(|| {
            ModelError::Invalid(
                "DeepSeek-V4.1 expert batch: no prefill scratch for a route record".into(),
            )
        })?;
        if bytes > prefill.frame.record_bytes as usize || bytes > prefill.record_stage.len() {
            return Err(ModelError::Invalid(format!(
                "a route record of {bytes} bytes for {rows} rows of {} picks; the prefill staging \
                 holds {}",
                shape.top_k,
                prefill.record_stage.len()
            )));
        }
        // SAFETY: the pinned staging holds `bytes` and is not rewritten until
        // this copy has been synchronized below; the record has at least the
        // rows-form bytes the caller's router wrote.
        unsafe {
            step.stream.copy_to_host(prefill.record_stage.as_mut_ptr(), record, bytes)?;
        }
        step.stream.synchronize()?;
        BatchPicks::from_record(
            &prefill.record_stage[..bytes],
            shape.top_k,
            rows,
            shape.n_experts as usize,
        )
        .map_err(ModelError::Invalid)
    }

    /// Prepares `rows` f32 rows at `x` in the f16 form the many-row expert
    /// kernels read, in the part's batch scratch; returns that activation
    /// pointer.
    pub fn prepare_expert_activations(
        &mut self,
        step: &StepContext<'_, B>,
        shape: &ExpertShape,
        rows: u32,
        x: DevicePtr,
    ) -> Result<DevicePtr, ModelError> {
        if rows == 0 || rows > self.max_rows {
            return Err(ModelError::Invalid(format!(
                "expert activations of {rows} rows; the part holds up to {}",
                self.max_rows
            )));
        }
        let bytes = shape.rows_activation_bytes(rows);
        let frame = self.prefill.as_ref().map(|prefill| prefill.frame).ok_or_else(|| {
            ModelError::Invalid(
                "DeepSeek-V4.1 expert batch: no prefill scratch for the expert activations".into(),
            )
        })?;
        if bytes > frame.act_prep_bytes {
            return Err(ModelError::Invalid(format!(
                "expert activations of {rows} rows take {bytes} bytes; the prefill scratch holds {}",
                frame.act_prep_bytes
            )));
        }
        let act = self.prefill_at(frame.act_prep);
        // SAFETY: `x` is `rows` f32 rows of `n_embd` values (the caller's
        // contract, as for `Kernels::prepare_prefill_activations`), the
        // scratch holds the prepared form, and both live on the stream's
        // device.
        unsafe {
            step.kernels.prepare_prefill_activations(
                step.stream,
                PrefillPath::F16,
                x,
                act,
                shape.n_embd,
                rows,
            )?;
        }
        Ok(act)
    }

    /// Starts reading the experts a layer is expected to miss into staging
    /// (as guesses), so that their reads overlap the compute before that
    /// layer's router runs. A no-op on a store without transit.
    pub fn prefetch_experts(&mut self, layer: usize, experts: &[u32]) -> Result<(), ModelError> {
        if experts.is_empty() || layer >= self.config.n_layer {
            return Ok(());
        }
        self.store.transit_guess(layer, experts, None).map_err(store_error)
    }

    /// Resolves the distinct picks of all rows of `layer` for a batch, from
    /// the host picks (`picks`): a resident expert is read in place, a cold
    /// one is read once from the file (or uploaded once from RAM) for all
    /// rows and computed by [`Part::moe_routed_rows`].
    ///
    /// This is the clear boundary a layer-major prefill driver calls; it is
    /// an alias of [`Part::moe_rows_from_x`] for callers that name the
    /// resolution step.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_experts_batch(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        x: DevicePtr,
        out: DevicePtr,
        picks: &BatchPicks,
        token: u32,
    ) -> Result<(), ModelError> {
        self.moe_rows_from_x(step, layer, rows, x, out, picks, token)
    }

    /// [`Part::moe_routed_rows`] from f32 rows at `x`: prepares their f16
    /// activations in the batch scratch and calls it with `out` receiving the
    /// routed experts' sum (the shared expert's contribution, or zero, must
    /// already be in `out`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_rows_from_x(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        x: DevicePtr,
        out: DevicePtr,
        picks: &BatchPicks,
        token: u32,
    ) -> Result<(), ModelError> {
        let shape = self.layout.layers[layer].expert_shape;
        let act = self.prepare_expert_activations(step, &shape, rows, x)?;
        self.moe_routed_rows(step, layer, rows, act, out, picks, token)
    }

    /// [`Part::moe_routed_rows`] from a route record the router left on the
    /// device. Reads the record to the host (one synchronize), then runs the
    /// same path.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_rows_from_record(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        x: DevicePtr,
        out: DevicePtr,
        record: DevicePtr,
        token: u32,
    ) -> Result<(), ModelError> {
        let shape = self.layout.layers[layer].expert_shape;
        let picks = self.read_expert_picks(step, &shape, rows, record)?;
        self.moe_rows_from_x(step, layer, rows, x, out, &picks, token)
    }

    /// Computes the routed experts of `layer` for `rows` rows as one chunk:
    /// the picks of all rows are grouped by expert (the device's `plan_rows`
    /// over one route record), an expert in a VRAM slot is read in place,
    /// and an expert the tiers do not hold is read once from the file (or
    /// uploaded once from RAM) for all rows and its contribution added to the
    /// rows' fixed-point sums. `act` is the f16 form of `prepare_expert_activations`
    /// for `shape.n_embd` values a row (the bytes of [`ExpertShape::rows_activation_bytes`]);
    /// `out` is `rows` f32 rows of `shape.n_embd` values, with the shared
    /// expert's contribution (or zero) already in it, and receives the routed
    /// experts' sum through `rows_sum_fold`.
    ///
    /// With transit slots and staging configured (the store plans them for a
    /// batch prefill model), a missing expert passes through staging into a
    /// transit slot and is computed in rounds of half the transit pool while
    /// the next experts upload, so the disk reads overlap the GPU's resident
    /// round and the previous transit round; each cold expert is read once per
    /// chunk and counted in [`StoreStats::transit_read_bytes`] and
    /// [`StoreStats::transit_reads`]. Without transit the missing experts are
    /// brought into the layer's VRAM slots in batches, each batch computed
    /// before the next evicts it. A resident expert is never evicted for a
    /// batch on the transit path.
    ///
    /// The caller normally opens one store step for the whole chunk with
    /// [`Part::begin_expert_batch`] and closes it with [`Part::end_expert_batch`].
    /// Called outside such a step, this method opens and closes one for this
    /// layer alone.
    ///
    /// Batched prefill stays exact even when `--expert-prune` is set so
    /// prompt KV cache quality and tensor-core prefill speed are preserved.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_routed_rows(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        act: DevicePtr,
        out: DevicePtr,
        picks: &BatchPicks,
        token: u32,
    ) -> Result<(), ModelError> {
        let standalone = !self.batch_step_open;
        if standalone {
            self.begin_expert_batch(step.stream)?;
        }
        let result = self.moe_routed_rows_inner(step, layer, rows, act, out, picks, token);
        if standalone {
            let end = self.end_expert_batch();
            return match result {
                Ok(()) => end,
                Err(error) => {
                    let _ = end;
                    Err(error)
                }
            };
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_routed_rows_inner(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        act: DevicePtr,
        out: DevicePtr,
        picks: &BatchPicks,
        token: u32,
    ) -> Result<(), ModelError> {
        if layer >= self.config.n_layer {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: layer {layer} of {}",
                self.config.n_layer
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_rows {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: {rows} rows; the part holds up to {}",
                self.max_rows
            )));
        }
        let shape = self.layout.layers[layer].expert_shape;
        if picks.rows() != rows || picks.top_k() != shape.top_k {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: picks of {} rows of {} picks for {rows} rows of {}",
                picks.rows(),
                picks.top_k(),
                shape.top_k
            )));
        }
        shape
            .check_rows()
            .map_err(|error| ModelError::Invalid(format!("DeepSeek-V4.1 expert batch: {error}")))?;
        let n_experts = shape.n_experts as usize;
        let tile = B::ExpertRowKernels::tile_for(&shape, rows);
        let frame = self.prefill.as_ref().map(|prefill| prefill.frame).ok_or_else(|| {
            ModelError::Invalid(
                "DeepSeek-V4.1 expert batch: no prefill scratch for the expert rows".into(),
            )
        })?;
        let needed = [
            shape.rows_activation_bytes(rows),
            shape.rows_hidden_bytes(rows),
            shape.rows_plan_bytes(rows, tile),
            shape.rows_sum_bytes(rows),
        ];
        let have = [
            frame.act_prep_bytes,
            frame.expert_hidden_bytes,
            frame.expert_plan_bytes,
            frame.expert_sum_bytes,
        ];
        if needed.iter().zip(&have).any(|(need, have)| *need > *have) {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: {rows} rows need {needed:?} bytes of scratch; the \
                 prefill scratch holds {have:?}"
            )));
        }
        let addr_stride = frame.addresses_stride;
        let addresses_bytes = addr_stride * BATCH_TABLES as u64;
        let record = picks.record_bytes(token);
        if record.len() as u64 > frame.record_bytes {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: a route record of {} bytes; the prefill scratch \
                 holds {}",
                record.len(),
                frame.record_bytes
            )));
        }
        {
            let prefill = self.prefill.as_mut().expect("prefill scratch checked above");
            if addresses_bytes > prefill.addresses_stage.len() as u64 {
                return Err(ModelError::Invalid(format!(
                    "DeepSeek-V4.1 expert batch: {addresses_bytes} bytes of address tables;                      the prefill staging holds {}",
                    prefill.addresses_stage.len()
                )));
            }
            prefill.record_stage[..record.len()].copy_from_slice(&record);
            let record_ptr = prefill.scratch.ptr().offset(frame.record);
            // SAFETY: the pinned staging holds `record.len()` bytes and is not
            // rewritten until this step's record copy has run; the device
            // record buffer holds at least as much.
            unsafe {
                step.stream.copy_from_host(
                    record_ptr,
                    prefill.record_stage.as_ptr(),
                    record.len(),
                )?;
            }
        }
        let row_kernels = self.row_experts.clone();
        let plan_ptr = self.prefill_at(frame.expert_plan);
        let hidden_ptr = self.prefill_at(frame.expert_hidden);
        let sum_ptr = self.prefill_at(frame.expert_sum);
        let record_ptr = self.prefill_at(frame.record);
        // SAFETY: the record, plan, activations and sums are this part's
        // buffers on the stream's device, sized above for `rows` rows, and
        // every launch below is enqueued on the same stream in order.
        unsafe {
            row_kernels.plan_rows(step.stream, &shape, rows, tile, record_ptr, plan_ptr, token)?;
            step.stream.fill(sum_ptr, 0, shape.rows_sum_bytes(rows) as usize)?;
        }

        let (device, pool_index) = self.store.place(layer);
        let (pool_base, pool_stride) = self.store.device(device).pool(pool_index);
        let mut resident_table = vec![0u64; n_experts];
        for expert in 0..shape.n_experts {
            if self.store.beyond_range(layer, expert).is_some() {
                continue;
            }
            if let Some(slot) = self.store.vram_slot(layer, expert) {
                resident_table[expert as usize] =
                    pool_base.as_raw() + u64::from(slot) * pool_stride;
            }
        }
        let resident: Vec<u32> = picks
            .distinct()
            .iter()
            .copied()
            .filter(|&expert| resident_table[expert as usize] != 0)
            .collect();
        let missing: Vec<u32> = picks
            .distinct()
            .iter()
            .copied()
            .filter(|&expert| resident_table[expert as usize] == 0)
            .collect();
        let transit = self.store.transit_pool(layer).is_some() && self.store.staging_slots() > 0;
        self.store.record_counts(layer, picks.counts(), 1.0);
        self.store.route(layer, picks.distinct());
        if transit && !missing.is_empty() {
            // Start the cold reads before the resident round computes:
            // the drive and the GPU then work side by side.
            self.store.transit_want(layer, &missing).map_err(store_error)?;
        }
        let clamp_exp = self.config.swiglu_clamp_exp[layer];
        let mut active: [Option<Vec<u32>>; BATCH_TABLES] = std::array::from_fn(|_| None);
        if !resident.is_empty() {
            self.enqueue_batch_round(
                step,
                layer,
                rows,
                &shape,
                tile,
                plan_ptr,
                act,
                hidden_ptr,
                sum_ptr,
                &resident_table,
                0,
                clamp_exp,
                addr_stride,
            )?;
            // The resident round finishes before any transit round can release
            // or adopt a member of this layer's tier.
            if transit && !missing.is_empty() {
                // Keep driving SSD reads and transit uploads while the GPU runs
                // the resident round.
                let mut wait = WAIT_FIRST;
                while !self.batch_events[0].is_done()? {
                    self.store.poll().map_err(store_error)?;
                    if !self.batch_events[0].is_done()? {
                        sleep_for(wait);
                        wait = next_wait(wait);
                    }
                }
            } else {
                self.batch_events[0].synchronize()?;
            }
            self.store.finished(layer, &resident);
        }
        if transit {
            let (_, transit_stride, transit_slots) =
                self.store.transit_pool(layer).ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "DeepSeek-V4.1 expert batch: layer {layer} lost its transit pool"
                    ))
                })?;
            let transit_pool = self.store.transit_pool(layer).expect("checked above").0;
            let transit_base = self.store.device(device).pool(transit_pool).0.as_raw();
            let batch = (transit_slots as usize / 2).max(1);
            let failed = self.store.stats().failed_reads;
            let deadline = Instant::now() + STORE_WAIT;
            let mut wait = WAIT_FIRST;
            let mut arrived: Vec<(u32, u32)> = Vec::new();
            let mut table = vec![0u64; n_experts];
            let mut computed = 0usize;
            while computed < missing.len() {
                let mut progressed = false;
                for slot in 0..BATCH_TABLES {
                    if retire_batch_slot(
                        &mut self.store,
                        &self.batch_events,
                        layer,
                        slot,
                        &mut active,
                        true,
                    )? {
                        progressed = true;
                    }
                }
                self.store.poll().map_err(store_error)?;
                if self.store.stats().failed_reads > failed {
                    return Err(ModelError::Invalid(format!(
                        "DeepSeek-V4.1 expert batch: reading the experts of layer {layer} failed"
                    )));
                }
                self.store.transit_take(layer, &mut arrived);
                let ready = arrived.len();
                let moving = self.store.transit_moving(layer);
                let take = if ready >= batch {
                    batch
                } else if moving == 0 {
                    ready
                } else {
                    0
                };
                if take > 0 {
                    let slot = loop {
                        let mut free = None;
                        for k in 0..BATCH_TABLES {
                            retire_batch_slot(
                                &mut self.store,
                                &self.batch_events,
                                layer,
                                k,
                                &mut active,
                                true,
                            )?;
                            if active[k].is_none() {
                                free = Some(k);
                                break;
                            }
                        }
                        if let Some(k) = free {
                            break k;
                        }
                        self.store.poll().map_err(store_error)?;
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(ModelError::Invalid(format!(
                                "DeepSeek-V4.1 expert batch: timed out freeing a transit table \
                                 for layer {layer}"
                            )));
                        }
                        sleep_for(wait.min(deadline.saturating_duration_since(now)));
                        wait = next_wait(wait);
                    };
                    table.fill(0);
                    let mut experts = Vec::with_capacity(take);
                    for &(expert, transit_slot) in &arrived[..take] {
                        table[expert as usize] =
                            transit_base + u64::from(transit_slot) * transit_stride;
                        experts.push(expert);
                    }
                    arrived.drain(..take);
                    self.enqueue_batch_round(
                        step,
                        layer,
                        rows,
                        &shape,
                        tile,
                        plan_ptr,
                        act,
                        hidden_ptr,
                        sum_ptr,
                        &table,
                        slot,
                        clamp_exp,
                        addr_stride,
                    )?;
                    active[slot] = Some(experts);
                    computed += take;
                    wait = WAIT_FIRST;
                    continue;
                }
                if moving == 0 && arrived.is_empty() && self.store.transit_pending(layer) == 0 {
                    return Err(ModelError::Invalid(format!(
                        "DeepSeek-V4.1 expert batch: transit holds no more of layer {layer}'s \
                         {} missing experts with {computed} computed",
                        missing.len()
                    )));
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(ModelError::Invalid(format!(
                        "DeepSeek-V4.1 expert batch: timed out bringing the experts of layer \
                         {layer} ({computed} of {} computed)",
                        missing.len()
                    )));
                }
                if !progressed {
                    sleep_for(wait.min(deadline.saturating_duration_since(now)));
                    wait = next_wait(wait);
                } else {
                    wait = WAIT_FIRST;
                }
            }
            for slot in 0..BATCH_TABLES {
                if let Some(experts) = active[slot].take() {
                    self.batch_events[slot].synchronize()?;
                    if !experts.is_empty() {
                        self.store.transit_release(layer, &experts).map_err(store_error)?;
                    }
                }
            }
        } else {
            if !missing.is_empty() {
                let mut ordered = missing.clone();
                ordered.sort_by_key(|&expert| (std::cmp::Reverse(picks.count_of(expert)), expert));
                let room = self.store.slots(layer).0.max(1);
                let deadline = Instant::now() + STORE_WAIT;
                let mut table = vec![0u64; n_experts];
                let mut at = 0;
                while at < ordered.len() {
                    let end = (at + room).min(ordered.len());
                    let batch = ordered[at..end].to_vec();
                    let failed = self.store.stats().failed_reads;
                    self.store.routed(layer, &batch).map_err(store_error)?;
                    batch_wait_store(&mut self.store, layer, &batch, failed, deadline)?;
                    table.fill(0);
                    for &expert in &batch {
                        let slot = self.store.vram_slot(layer, expert).ok_or_else(|| {
                            ModelError::Invalid(format!(
                                "DeepSeek-V4.1 expert batch: expert {expert} of layer {layer} \
                                 has no VRAM slot after resolving"
                            ))
                        })?;
                        table[expert as usize] = pool_base.as_raw() + u64::from(slot) * pool_stride;
                    }
                    self.enqueue_batch_round(
                        step,
                        layer,
                        rows,
                        &shape,
                        tile,
                        plan_ptr,
                        act,
                        hidden_ptr,
                        sum_ptr,
                        &table,
                        0,
                        clamp_exp,
                        addr_stride,
                    )?;
                    active[0] = Some(batch.clone());
                    self.batch_events[0].synchronize()?;
                    let done = active[0].take().expect("active just set");
                    self.store.finished(layer, &done);
                    at = end;
                }
            }
        }
        if self.store.transit_pool(layer).is_some() {
            self.store.transit_forget(layer).map_err(store_error)?;
        }
        let factors = act.offset(shape.rows_activation_scales_offset(rows));
        // SAFETY: the sum holds every round enqueued before this on the same
        // stream, and `out` and `factors` have the bytes the fold reads.
        unsafe {
            row_kernels.rows_sum_fold(step.stream, &shape, rows, factors, out, sum_ptr)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_batch_round(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        shape: &ExpertShape,
        tile: u32,
        plan: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        sum: DevicePtr,
        table: &[u64],
        slot: usize,
        lim: f32,
        addr_stride: u64,
    ) -> Result<(), ModelError> {
        if slot >= BATCH_TABLES {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: address table {slot} of {BATCH_TABLES}"
            )));
        }
        let offset = slot as u64 * addr_stride;
        let bytes = table.len() * 8;
        let frame = self.prefill.as_ref().map(|prefill| prefill.frame).ok_or_else(|| {
            ModelError::Invalid(
                "DeepSeek-V4.1 expert batch: no prefill scratch for the address tables".into(),
            )
        })?;
        let table_bytes = frame.addresses_stride * BATCH_TABLES as u64;
        if bytes as u64 > addr_stride
            || offset + addr_stride > table_bytes
            || table_bytes > self.prefill.as_ref().unwrap().addresses_stage.len() as u64
        {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 expert batch: table {slot} of layer {layer} exceeds the prefill \
                 address scratch"
            )));
        }
        {
            let prefill = self.prefill.as_mut().expect("prefill scratch checked above");
            let stage = &mut prefill.addresses_stage
                [offset as usize..offset as usize + addr_stride as usize];
            stage.fill(0);
            for (i, &address) in table.iter().enumerate() {
                stage[8 * i..8 * i + 8].copy_from_slice(&address.to_le_bytes());
            }
            let addresses = prefill.scratch.ptr().offset(frame.addresses + offset);
            // SAFETY: the pinned staging of this slot holds the table bytes and
            // is not rewritten until this round's event (recorded below) has
            // passed; the device table has the same room.
            unsafe {
                step.stream.copy_from_host(addresses, stage.as_ptr(), bytes)?;
            }
        }
        let addresses = self.prefill_at(frame.addresses).offset(offset);
        let row_kernels = self.row_experts.clone();
        // SAFETY: `addresses` holds one address per expert of `shape` (zero
        // for experts this round skips), the plan, activations, hidden values
        // and sums live in this part's batch scratch, and every launch on the
        // stream is ordered.
        unsafe {
            row_kernels.rows_experts_clamped(
                step.stream,
                shape,
                rows,
                tile,
                addresses,
                plan,
                act,
                hidden,
                sum,
                lim,
            )?;
            self.batch_events[slot].record(step.stream)?;
        }
        Ok(())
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
        x_act: DevicePtr,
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
        let source_ratio = self.config.attention.compress_ratios[source_layer];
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
        // SAFETY: `x_act` holds the prepared layer input and `iw` one row of
        // the indexer's head count.
        unsafe {
            self.product_of_prepared(
                step,
                F32_INDEXER,
                ix.proj.ty,
                self.mat(&ix.proj),
                x_act,
                iw,
                ix.proj.n_in,
                ix.proj.n_out,
            )?;
        }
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
                select::page_cells(source_ratio),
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
        // Decode attention (`attn_exact` / `attn_f32`) reads only `cells_dev`
        // and the cell count; it never reads `select_item_dev` or
        // `select_ranges_dev`. `ares_ds4_select_cells` always writes exactly
        // `min(top_k, cells)` indices (its radix threshold selects over all
        // `cells` ordinal keys), so the host neither needs to read the cells
        // back nor drain the stream here. `select_scalars_stage` stays untouched
        // until this layer's `moe()` synchronizes `router_event` on the stream.
        selected.ready = true;
        selected.count = cells.min(top_k);
        Ok(())
    }

    /// Hands the pending prediction of the previous layer to the store's
    /// read-ahead and lets the store start its reads before this layer's
    /// router runs. In `observe` mode the prediction is only recorded, with no
    /// read started.
    pub(super) fn take_prefetch(&mut self, layer: usize) -> Result<(), ModelError> {
        if self.prefetch.is_none() {
            return Ok(());
        }
        let top_k = self.prune.as_ref().map_or(self.config.experts.used, |p| {
            (p.setup.prune.from_rank as usize).clamp(1, self.config.experts.used)
        });
        let observing = self.prefetch.as_ref().is_some_and(prefetch::Prefetch::observing);
        let predictions = match self.prefetch.as_mut() {
            Some(prefetch) => prefetch.take(layer, &self.router_bias_host, top_k),
            None => return Ok(()),
        };
        if observing {
            for prediction in predictions {
                let rows = prediction.rows.max(1);
                self.store.ahead_observe(
                    prediction.target,
                    &prediction.experts,
                    prediction.distance,
                    rows,
                );
                if let Some(prefetch) = self.prefetch.as_mut() {
                    prefetch.observe_prediction(prediction);
                }
            }
            return Ok(());
        }
        let eligible = self.prefetch.as_ref().is_some_and(prefetch::Prefetch::eligible_step);
        let previous: Vec<u32> = if eligible {
            self.prefetch.as_ref().map(|p| p.previous(layer).to_vec()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut current = Vec::new();
        let mut current_rows = 1usize;
        let mut later = Vec::new();
        for prediction in predictions {
            let rows = prediction.rows.max(1);
            if prediction.target == layer {
                current_rows = rows;
                current = prediction.experts;
            } else {
                later.push((prediction.target, prediction.distance, prediction.experts, rows));
            }
        }
        for expert in previous {
            if !current.contains(&expert) {
                current.push(expert);
            }
        }
        if current.is_empty() && later.is_empty() {
            return Ok(());
        }
        if !current.is_empty() {
            self.store.ahead(layer, &current, 1, current_rows);
        }
        for (target, distance, experts, rows) in later {
            self.store.ahead(target, &experts, distance, rows);
        }
        self.store.poll().map_err(store_error)?;
        Ok(())
    }

    /// Enqueues the prediction of the next layers' routers after `layer`'s
    /// router has run, when `ARES_DS4_PREFETCH` enabled it for this step.
    pub(super) fn enqueue_prefetch_rows(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        shape: &ExpertShape,
        act: DevicePtr,
        n_rows: u32,
    ) {
        let depth = self.prefetch.as_ref().map_or(0, prefetch::Prefetch::depth);
        if depth == 0 || self.route_prior > 0.0 {
            return;
        }
        let targets = prefetch::targets(&self.config, &self.layout, layer, depth, shape);
        if targets.is_empty() {
            return;
        }
        let routers: Vec<(usize, DevicePtr)> = targets
            .into_iter()
            .map(|target| {
                let router = self.layout.layers[target].router;
                (target, self.mat(&router))
            })
            .collect();
        let Some(prefetch) = self.prefetch.as_mut() else { return };
        // SAFETY: `act` holds the `n_rows` prepared activation rows the router
        // of this layer read, and every `router` is the F32 dense matrix of
        // its next layer; both stay unchanged until the prediction's copy has
        // run on the stream, and `Prefetch` owns the logits buffer it writes.
        let enqueued = unsafe {
            prefetch.enqueue(step.stream, &self.experts, shape, layer, &routers, act, n_rows)
        };
        if let Err(error) = enqueued {
            tracing::debug!(
                target: "ares_ds4_prefetch",
                "DeepSeek-V4.1 prefetch skipped: {error}"
            );
        }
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
        let out = self.at(self.frame.moe_out);
        let shared_act = self.at(self.frame.shared_act);
        let (device, pool_index) = self.store.place(layer);
        let (table, pool) = {
            let slots = self.store.device(device);
            (slots.table(layer), slots.pool(pool_index).0)
        };
        let cpu_serves = self.store.serve() != Serve::Stream;
        let fused_ok = fused_experts_enabled()
            && exact_mode() == 0
            && !f32_selected(F32_EXPERTS)
            && shape.check().is_ok()
            && (shape.record_bytes(1) as usize) <= self.route_logits_stage.len();
        let fused_direct = fused_ok && !cpu_serves;
        // Routed experts add into `out`, which starts either at zero or with
        // the shared expert when `fused_direct` writes it straight there.
        // SAFETY: `out` has room for one row of `n_embd` values; the router
        // weights and bias are in the dense arena and the slot table is the
        // store's for this layer.
        unsafe {
            if !fused_direct {
                stream.fill(out, 0, n * 4)?;
            }
            step.kernels.quantize_activations(stream, x, act, n as u32, 1)?;
        }
        // The router uses the exact F32 kernel unless `ARES_DS4_EXACT=1` asks
        // for double accumulation (avoids Turing's 1/32 FP64 rate on the
        // 315 MB of F32 router weights).
        // SAFETY: the router matrix, prepared activations and logits buffer
        // are live device memory for this stream.
        unsafe {
            if exact_mode() == 1 {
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
            } else {
                step.kernels.matvec_exact(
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
        }
        bd_end(&mut self.breakdown, step, DENSE)?;
        let logit_bytes = self.config.experts.count * 4;
        let cpu_act_len = cpu_act_bytes(n, 1);
        let use_gpu_router = router_gpu_enabled()
            && self.prune.is_none()
            && self.route_prior <= 0.0
            && self.config.experts.count <= DS4_ROUTER_MAX_EXPERTS
            && shape.top_k > 0
            && shape.top_k <= DS4_ROUTER_MAX_PICKS
            && shape.top_k <= self.config.experts.count as u32
            && 2 * shape.top_k as usize <= self.config.experts.count;
        let gate = self.at(self.frame.shared_gate);
        let up = self.at(self.frame.shared_up);
        let shared_result = self.at(self.frame.attn_out);
        if use_gpu_router {
            let k = shape.top_k;
            let picks_dev = self.at(self.frame.route_record);
            let ids_dev = picks_dev;
            let weights_dev = picks_dev.offset(u64::from(k) * 4);
            let bytes = 4 * k as usize;
            // SAFETY: the pinned staging holds one f32 per expert, at least
            // the `2 * k` f32 values of the picks and, with a CPU half, the
            // quantized activations; the router logits and bias are live.
            unsafe {
                self.ds4.router_pick(
                    stream,
                    logits,
                    self.dense(router_bias),
                    ids_dev,
                    weights_dev,
                    self.config.experts.count as u32,
                    k,
                    weights_scale,
                )?;
                stream.copy_to_host(self.route_logits_stage.as_mut_ptr(), ids_dev, bytes)?;
                stream.copy_to_host(
                    self.route_logits_stage.as_mut_ptr().add(bytes),
                    weights_dev,
                    bytes,
                )?;
                if cpu_serves {
                    stream.copy_to_host(self.cpu_act_stage.as_mut_ptr(), act, cpu_act_len)?;
                }
            }
        } else {
            // SAFETY: the pinned staging holds one f32 per expert and, with
            // a CPU half, the quantized activations; neither is written until
            // `router_event` has been synchronized.
            unsafe {
                stream.copy_to_host(self.route_logits_stage.as_mut_ptr(), logits, logit_bytes)?;
                if cpu_serves {
                    stream.copy_to_host(self.cpu_act_stage.as_mut_ptr(), act, cpu_act_len)?;
                }
            }
        }
        // Record completion of the router and its host copies before launching
        // the shared expert, which only reads `act` and does not depend on the
        // router picks. Synchronizing on the event instead of the stream lets
        // the GPU run the shared expert while the host scores the router and
        // starts the tier transfers.
        self.router_event.record(stream)?;
        bd_label(&mut self.breakdown, TRACE_SHARED);
        bd_start(&mut self.breakdown, step, DENSE)?;
        self.product_two_prepared(
            step,
            F32_SHARED,
            shared_gate.ty,
            self.mat(&shared_gate),
            gate,
            shared_gate.n_out,
            shared_gate.n_in,
            act,
            F32_SHARED,
            shared_up.ty,
            self.mat(&shared_up),
            up,
            shared_up.n_out,
            shared_up.n_in,
            act,
        )?;
        // SAFETY: gate/up hold one row of `ff`, shared_act has the prepared
        // layout for `ff`, and shared_down reads it.
        unsafe {
            self.ds4.swiglu_clamp_quant(stream, gate, up, clamp_shexp, shared_act, ff as u32)?;
            self.product_of_prepared(
                step,
                F32_SHARED,
                shared_down.ty,
                self.mat(&shared_down),
                shared_act,
                if fused_direct { out } else { shared_result },
                ff as u32,
                n as u32,
            )?;
        }
        bd_end(&mut self.breakdown, step, DENSE)?;
        let sync_started = Instant::now();
        self.router_event.synchronize()?;
        if let Some(b) = &mut self.breakdown {
            b.router_sync(sync_started.elapsed());
        }
        let (ids, weights, scores, biased) = if use_gpu_router {
            let bytes = 4 * shape.top_k as usize;
            let stage = &self.route_logits_stage[..2 * bytes];
            let ids: Vec<u32> = stage[..bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            let weights: Vec<f32> = stage[bytes..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            (ids, weights, Vec::new(), Vec::new())
        } else {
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
            if self.route_prior > 0.0 {
                let resident: Vec<bool> = (0..self.config.experts.count)
                    .map(|expert| self.store.in_vram(layer, expert as u32))
                    .collect();
                let score = |i: usize| biased[i] + if resident[i] { self.route_prior } else { 0.0 };
                order.sort_by(|&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
            } else {
                order.sort_by(|&i, &j| biased[j].total_cmp(&biased[i]).then(i.cmp(&j)));
            }
            let picked = &order[..shape.top_k as usize];
            let sum: f64 = picked.iter().map(|&i| f64::from(scores[i])).sum();
            let ids: Vec<u32> = picked.iter().map(|&i| i as u32).collect();
            let weights: Vec<f32> = picked
                .iter()
                .map(|&i| (f64::from(scores[i]) / (sum + 1e-20) * f64::from(weights_scale)) as f32)
                .collect();
            (ids, weights, scores, biased)
        };
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.observe_actual(layer, &ids);
        }
        self.enqueue_prefetch_rows(step, layer, &shape, act, 1);
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.remember(layer, &ids);
        }
        let act_host =
            if cpu_serves { self.cpu_act_stage[..cpu_act_len].to_vec() } else { Vec::new() };
        self.usage.record_routes(layer, &ids, &weights);
        let mut prune_stats = None;
        let (ids, weights) = if self.prune.is_some() {
            self.prepare_prune_layer(layer);
            let prune = self.prune.as_ref().expect("checked above");
            let n_experts = self.config.experts.count;
            let at = layer * n_experts;
            let mask = &prune.mask_bytes[at..at + n_experts];
            let effective = prune.policy.apply(&prune.setup.prune, weights_scale);
            let row = crate::deepseek41::prune::prune_row_with_masks(
                &effective,
                mask,
                mask,
                prune.setup.near.as_deref(),
                layer,
                &ids,
                &weights,
                &scores,
                &biased,
                weights_scale,
                prune.policy.max_loss,
            )
            .map_err(ModelError::Invalid)?;
            prune_stats = Some((row.picks, row.touched, row.stood_in));
            crate::deepseek41::prune::compact_pruned_row(&row)
        } else {
            (ids, weights)
        };
        if let Some((picks, touched, stood_in)) = prune_stats
            && let Some(prune) = &mut self.prune
        {
            prune.stats.picks += picks;
            prune.stats.touched += touched;
            prune.stats.stood_in += stood_in;
        }
        let mut picks = ids.clone();
        picks.sort_unstable();
        picks.dedup();
        let failed_reads = self.store.stats().failed_reads;
        let mut routing =
            self.store.route_row(layer, &picks, &act_host, clamp_exp).map_err(store_error)?;
        let residents = std::mem::take(&mut routing.residents);
        let missing = routing.missing;
        let mut cpu = routing.cpu.take();
        let cpu_experts: Vec<u32> =
            cpu.as_ref().map(|handle| handle.experts().to_vec()).unwrap_or_default();
        let link_picks: Vec<u32> =
            picks.iter().copied().filter(|expert| !cpu_experts.contains(expert)).collect();

        let result = (|| -> Result<(), ModelError> {
            let slot_bytes = shape.slot_bytes().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no slot"))
            })?;
            let up_offset = shape.up_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no up offset"))
            })?;
            let down_offset = shape.down_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert shape has no down offset"))
            })?;
            let wait_for_link = |store: &mut ExpertStore<Slots<B>>,
                                 breakdown: &mut Option<Breakdown<B>>|
             -> Result<(), ModelError> {
                let wait_started = Instant::now();
                let deadline = Instant::now() + STORE_WAIT;
                loop {
                    store.poll().map_err(store_error)?;
                    if link_picks.iter().all(|&expert| store.in_vram(layer, expert)) {
                        break;
                    }
                    if store.stats().failed_reads > failed_reads {
                        return Err(ModelError::Invalid(format!(
                            "DeepSeek-V4.1 expert store: reading the experts of layer {layer}                              failed"
                        )));
                    }
                    if Instant::now() >= deadline {
                        return Err(ModelError::Invalid(format!(
                            "DeepSeek-V4.1 expert store: timed out waiting for the experts of                              layer {layer}"
                        )));
                    }
                    std::hint::spin_loop();
                }
                if let Some(b) = breakdown {
                    b.store_spin(wait_started.elapsed());
                }
                Ok(())
            };
            if fused_ok && cpu_experts.is_empty() && ids.len() <= shape.top_k as usize {
                if missing > 0 {
                    wait_for_link(&mut self.store, &mut self.breakdown)?;
                }
                if !fused_direct {
                    // SAFETY: `shared_result` holds one row of `n_embd` values
                    // written before this copy on the same stream.
                    unsafe {
                        stream.copy(out, shared_result, n * 4)?;
                    }
                }
                if !ids.is_empty() {
                    let top_k = shape.top_k as usize;
                    let mut groups = std::collections::BTreeMap::<u32, f32>::new();
                    for (&id, &weight) in ids.iter().zip(&weights) {
                        *groups.entry(id).or_insert(0.0) += weight;
                    }
                    let n_groups = groups.len() as u32;
                    let rec_bytes = shape.record_bytes(1) as usize;
                    {
                        let buf = &mut self.route_logits_stage[..rec_bytes];
                        buf.fill(0);
                        let put = |buf: &mut [u8], at: usize, v: u32| {
                            buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
                        };
                        put(buf, 0, 1);
                        put(buf, 4, n_groups);
                        put(buf, 8, 0);
                        put(buf, 12, top_k as u32);
                        for (j, (&id, &weight)) in ids.iter().zip(&weights).enumerate() {
                            put(buf, 16 + 4 * j, id);
                            put(buf, 16 + 4 * top_k + 4 * j, weight.to_bits());
                        }
                        for (g, (&expert, &weight)) in groups.iter().enumerate() {
                            let slot = self.store.vram_slot(layer, expert).ok_or_else(|| {
                                ModelError::Invalid(format!(
                                    "layer {layer}: expert {expert} has no VRAM slot after                                      resolving"
                                ))
                            })?;
                            let at = 16 + 8 * top_k + 48 * g;
                            put(buf, at, expert);
                            put(buf, at + 4, slot);
                            put(buf, at + 8, 1);
                            put(buf, at + 12, g as u32);
                            put(buf, at + 16, weight.to_bits());
                        }
                    }
                    let record = self.at(self.frame.route_record);
                    let hidden = self.at(self.frame.expert_hidden);
                    bd_label(&mut self.breakdown, TRACE_EXPERTS);
                    bd_start(&mut self.breakdown, step, EXPERTS)?;
                    // SAFETY: every picked expert is in a VRAM slot of the
                    // store and its table entry is committed; `route_logits_stage`
                    // holds the encoded record and stays untouched until the
                    // next layer's copy on this stream.
                    unsafe {
                        stream.copy_from_host(
                            record,
                            self.route_logits_stage.as_ptr(),
                            rec_bytes,
                        )?;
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
                    bd_end(&mut self.breakdown, step, EXPERTS)?;
                }
                self.store.finished(layer, &picks);
                return Ok(());
            }
            let contrib_base = self.at(self.frame.moe_contrib);
            for pass in 0..2 {
                if pass == 1 && missing > 0 {
                    wait_for_link(&mut self.store, &mut self.breakdown)?;
                }
                let pass_has = ids.iter().any(|&expert| {
                    !cpu_experts.contains(&expert) && residents.contains(&expert) == (pass == 0)
                });
                if pass_has {
                    bd_label(&mut self.breakdown, TRACE_EXPERTS);
                    bd_start(&mut self.breakdown, step, EXPERTS)?;
                }
                for (index, &expert) in ids.iter().enumerate() {
                    if cpu_experts.contains(&expert) {
                        continue;
                    }
                    let is_resident = residents.contains(&expert);
                    if is_resident != (pass == 0) {
                        continue;
                    }
                    let slot = self.store.vram_slot(layer, expert).ok_or_else(|| {
                        ModelError::Invalid(format!(
                            "layer {layer}: expert {expert} has no VRAM slot after resolving"
                        ))
                    })?;
                    let base = pool.offset(u64::from(slot) * slot_bytes);
                    let gate_ptr = base;
                    let up_ptr = base.offset(up_offset);
                    let down_ptr = base.offset(down_offset);
                    let contrib = contrib_base.offset(index as u64 * n as u64 * 4);
                    self.product_two_prepared(
                        step,
                        F32_EXPERTS,
                        shape.gate_ty,
                        gate_ptr,
                        gate,
                        ff as u32,
                        n as u32,
                        act,
                        F32_EXPERTS,
                        shape.gate_ty,
                        up_ptr,
                        up,
                        ff as u32,
                        n as u32,
                        act,
                    )?;
                    // SAFETY: gate and up hold `ff` f32 values and shared_act is the
                    // activation layout of `ff` values; the kernel writes its f32 copy.
                    unsafe {
                        self.ds4.swiglu_clamp_quant(
                            stream, gate, up, clamp_exp, shared_act, ff as u32,
                        )?;
                        self.product_of_prepared(
                            step,
                            F32_EXPERTS,
                            shape.down_ty,
                            down_ptr,
                            shared_act,
                            contrib,
                            ff as u32,
                            n as u32,
                        )?;
                    }
                }
                if pass_has {
                    bd_end(&mut self.breakdown, step, EXPERTS)?;
                }
            }
            if let Some(handle) = cpu.take() {
                let cpu_list = handle.experts().to_vec();
                let mut spins = 0u32;
                let wait_started = Instant::now();
                while !handle.is_done() {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins.is_multiple_of(1024) {
                        std::thread::yield_now();
                    }
                }
                if let Some(b) = &mut self.breakdown {
                    b.cpu_wait(wait_started.elapsed());
                }
                let n_usize = n;
                let mut outputs = vec![0.0f32; cpu_list.len() * n_usize];
                self.store.finish_row_cpu(handle, &mut outputs).map_err(store_error)?;
                {
                    let stage = self.cpu_contrib_stage.as_mut_ptr();
                    for (k, &expert) in cpu_list.iter().enumerate() {
                        let source = outputs[k * n_usize..(k + 1) * n_usize].as_ptr().cast::<u8>();
                        for (index, &id) in ids.iter().enumerate() {
                            if id == expert {
                                // SAFETY: `index` is below ids.len() <= top_k, the stage holds
                                // top_k rows, and `source` has one row of n_embd values.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        source,
                                        stage.add(index * n_usize * 4),
                                        n_usize * 4,
                                    );
                                }
                            }
                        }
                    }
                }
                for (index, &id) in ids.iter().enumerate() {
                    if !cpu_list.contains(&id) {
                        continue;
                    }
                    let contrib = contrib_base.offset(index as u64 * n as u64 * 4);
                    // SAFETY: the stage holds this row and is not changed until the next
                    // layer's router copy has been synchronized; the GPU contributions of
                    // this layer were enqueued before this copy on the same stream.
                    unsafe {
                        let src = self.cpu_contrib_stage.as_ptr().add(index * n_usize * 4);
                        stream.copy_from_host(contrib, src, n_usize * 4)?;
                    }
                }
            }

            // Add the routed contributions in pick order, whatever order the tiers
            // let them be computed in, so a residency change cannot change the sum.
            bd_label(&mut self.breakdown, TRACE_ADD);
            bd_start(&mut self.breakdown, step, DENSE)?;
            // SAFETY: every contribution was written before this code on the same
            // stream, and out/shared_result are live scratch rows.
            unsafe {
                for (index, &weight) in weights.iter().enumerate() {
                    let contrib = contrib_base.offset(index as u64 * n as u64 * 4);
                    self.ds4.weighted_add_f32(stream, out, contrib, n as u32, weight)?;
                }
                self.ds4.weighted_add_f32(stream, out, shared_result, n as u32, 1.0)?;
            }
            bd_end(&mut self.breakdown, step, DENSE)?;
            self.store.finished(layer, &picks);
            Ok(())
        })();
        if let Some(handle) = cpu {
            self.store.abandon_row_cpu(handle);
        }
        result
    }

    fn prefill_at(&self, offset: u64) -> DevicePtr {
        self.prefill
            .as_ref()
            .expect("the prefill scratch is open when the layer-major path runs")
            .scratch
            .ptr()
            .offset(offset)
    }

    fn prefill_frame(&self) -> PrefillFrame {
        self.prefill
            .as_ref()
            .expect("the prefill scratch is open when the layer-major path runs")
            .frame
    }

    /// Whether every layer's full-work rows of these contiguous rows form a
    /// suffix (the late-layer cone and wanted logits): the layer-major path
    /// leans on that to keep every batched row range contiguous.
    fn prefill_work_is_suffix(&self, metas: &[RowMeta]) -> bool {
        let Some(late) = self.late else { return true };
        for layer in 0..self.config.n_layer {
            let mut seen_full = false;
            for meta in metas {
                let distance = if meta.wanted.is_some() { 0 } else { meta.distance };
                let full = late.work(layer, distance, meta.replay) == LayerWork::Full;
                if full {
                    seen_full = true;
                } else if seen_full {
                    return false;
                }
            }
        }
        true
    }

    /// The layer-major batched forward of a prompt chunk: every layer processes
    /// all its rows together (dense projections in tiles, sparse attention in
    /// sub-batches, routed experts sorted into one plan per layer).
    fn enqueue_prefill_chunk(
        &mut self,
        step: &StepContext<'_, B>,
        metas: &[RowMeta],
    ) -> Result<(), ModelError> {
        let pf = self.prefill_frame();
        let n = self.config.n_embd as u32;
        let hc = self.config.hyper_connection.count as u32;
        let n_layer = self.config.n_layer;
        let rows = metas.len() as u32;
        let slot = metas[0].slot;
        let stream = step.stream;

        // The window table entries were written at open; copy the sequence's
        // page table for the slot this chunk writes.
        let table_bytes = self.table_stride as usize * 4;
        let table_at = pf.attn_tables + u64::from(slot) * u64::from(self.table_stride) * 4;
        // SAFETY: the slot's page table and the scratch copy have one table's
        // entries.
        unsafe {
            stream.copy(
                self.prefill_at(table_at),
                step.tables.offset(u64::from(slot) * u64::from(self.table_stride) * 4),
                table_bytes,
            )?;
            self.ds4.embed_streams(
                stream,
                self.embed_dev.ptr(),
                self.prefill_at(pf.h),
                rows,
                n,
                hc,
            )?;
            self.ds4.init_pre(stream, self.prefill_at(pf.pre), rows, hc)?;
        }

        let mut selected_cells: Vec<Vec<u32>> = vec![Vec::new(); rows as usize];
        let mut selected_totals: Vec<u32> = vec![0; rows as usize];

        for layer in 0..n_layer {
            let lw = self.layout.layers[layer].clone();
            let mut works = Vec::with_capacity(rows as usize);
            for meta in metas {
                let distance = if meta.wanted.is_some() { 0 } else { meta.distance };
                let work = match self.late {
                    Some(late) => late.work(layer, distance, meta.replay),
                    None => LayerWork::Full,
                };
                works.push(work);
            }
            let mut full_start = rows as usize;
            for r in (0..rows as usize).rev() {
                if works[r] == LayerWork::Full {
                    full_start = r;
                } else {
                    break;
                }
            }
            let n_full = rows as usize - full_start;
            let n_source = (0..full_start).filter(|&r| works[r] == LayerWork::SourceOnly).count();
            if n_source != 0 && n_source != full_start {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: the source-only rows are not a prefix of the chunk"
                )));
            }
            if n_full == 0 && n_source == 0 {
                continue;
            }
            let active_start = if n_source > 0 { 0 } else { full_start };
            let active_rows = rows as usize - active_start;
            self.prefill_engram_layer(
                step,
                layer,
                &lw,
                active_start as u32,
                active_rows as u32,
                rows,
            )?;
            if n_source > 0 {
                self.prefill_source_only_rows(step, layer, &lw, slot, metas, 0, n_source as u32)?;
            }
            if n_full > 0 {
                self.prefill_layer_full(
                    step,
                    layer,
                    &lw,
                    slot,
                    metas,
                    full_start,
                    n_full as u32,
                    &mut selected_cells,
                    &mut selected_totals,
                )?;
            }
        }
        self.prefill_final_logits(step, metas)?;
        Ok(())
    }

    fn prefill_rope_rows(
        &self,
        step: &StepContext<'_, B>,
        compressed: bool,
        positions: DevicePtr,
        rows: u32,
        indexer: bool,
        table: DevicePtr,
    ) -> Result<(), ModelError> {
        let a = &self.config.attention;
        let s = &a.rope_scaling;
        let stream = step.stream;
        // SAFETY: positions holds `rows` u32 values and table `rows` rope rows.
        unsafe {
            if indexer {
                self.ds4.indexer_rope_table(
                    stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    rows,
                    a.compress_rope_freq_base,
                    s.factor,
                    s.original_context as u32,
                    s.beta_fast,
                    s.beta_slow,
                )?;
            } else {
                let (base, original_context) = if compressed {
                    (a.compress_rope_freq_base, s.original_context as u32)
                } else {
                    (a.rope_freq_base, 0)
                };
                self.ds4.rope_table(
                    stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    rows,
                    base,
                    s.factor,
                    original_context,
                    s.beta_fast,
                    s.beta_slow,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_rows_raw(
        &self,
        step: &StepContext<'_, B>,
        ty: GgmlType,
        w: DevicePtr,
        n_in: u32,
        n_out: u32,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        if rows == 0 || n_in == 0 || n_out == 0 {
            return Ok(());
        }
        let stream = step.stream;
        if n_in.is_multiple_of(32) && step.kernels.has_prefill_path(ty, PrefillPath::F16) {
            let pf = self.prefill_frame();
            let act = self.prefill_at(pf.act_prep);
            // SAFETY: the rows and the prepared buffer are live device memory
            // for this stream.
            unsafe {
                step.kernels.prepare_prefill_activations(
                    stream,
                    PrefillPath::F16,
                    src,
                    act,
                    n_in,
                    rows,
                )?;
                step.kernels.matmul(
                    stream,
                    ty,
                    PrefillPath::F16,
                    w,
                    act,
                    dst,
                    n_in,
                    n_out,
                    rows,
                )?;
            }
            return Ok(());
        }
        // Narrow synthetic shapes (widths not a whole tile) use the exact
        // single-row product row after row.
        let row_bytes = u64::from(n_in) * 4;
        let out_bytes = u64::from(n_out) * 4;
        for r in 0..rows {
            let x = src.offset(u64::from(r) * row_bytes);
            let y = dst.offset(u64::from(r) * out_bytes);
            self.matvec_raw(step, 0, ty, w, n_in, n_out, x, y)?;
        }
        Ok(())
    }

    fn matmul_rows(
        &self,
        step: &StepContext<'_, B>,
        m: &MatInfo,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        self.matmul_rows_raw(step, m.ty, self.mat(m), m.n_in, m.n_out, src, dst, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_copy_strided(
        &self,
        step: &StepContext<'_, B>,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
        src_stride: u32,
        src_at: u32,
        width: u32,
        dst_stride: u32,
        dst_at: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller guarantees the column ranges live and disjoint
        // where they must be.
        unsafe {
            self.ds4.copy_strided(
                step.stream,
                src,
                dst,
                rows,
                src_stride,
                src_at,
                width,
                dst_stride,
                dst_at,
            )?;
        }
        Ok(())
    }

    fn prefill_engram_layer(
        &mut self,
        step: &StepContext<'_, B>,
        _layer: usize,
        lw: &crate::deepseek41::runtime::load::LayerLayout,
        start: u32,
        active_rows: u32,
        total_rows: u32,
    ) -> Result<(), ModelError> {
        let Some(ef) = &lw.engram else { return Ok(()) };
        if active_rows == 0 {
            return Ok(());
        }
        let e = self.config.engram.as_ref().expect("Engram layout with configuration");
        let row_bytes = engram::row_bytes(e)
            .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?;
        let cols = e.cols();
        let layer_bytes = cols * row_bytes;
        let staged = self.engram_dev.as_ref().expect("Engram staging").ptr().offset(
            (ef.layer_index as u64 * u64::from(total_rows) + u64::from(start)) * layer_bytes as u64,
        );
        let pf = self.prefill_frame();
        let stream = step.stream;
        let n = self.config.n_embd as u32;
        let hc = self.config.hyper_connection.count as u32;
        let eps = self.config.rms_eps;
        let rows_out = self.prefill_at(pf.engram_rows);
        let kv_out = self.prefill_at(pf.engram_kv);
        // SAFETY: the staged rows hold `active_rows * cols` IQ4_NL rows and the
        // outputs their dequantised values and projected keys/values.
        unsafe {
            self.ds4.engram_dequant(
                stream,
                staged,
                rows_out,
                active_rows * cols as u32,
                row_bytes as u32,
                e.row_dim as u32,
                GgmlType::IQ4_NL,
            )?;
        }
        self.matmul_rows(step, &ef.kv, rows_out, kv_out, active_rows)?;
        // SAFETY: the residual streams at `start` and the projected Engram
        // rows are contiguous and live.
        unsafe {
            self.ds4.engram_gate(
                stream,
                self.prefill_at(pf.h)
                    .offset(u64::from(start) * u64::from(self.config.wide() as u32) * 4),
                kv_out,
                self.dense(ef.gate),
                hc,
                n,
                active_rows,
                eps,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_compress_ratio1(
        &self,
        step: &StepContext<'_, B>,
        _layer: usize,
        lw: &crate::deepseek41::runtime::load::LayerLayout,
        x: DevicePtr,
        positions: DevicePtr,
        slot: u32,
        p0: u32,
        rows: u32,
    ) -> Result<(), ModelError> {
        let comp = lw.compressor.ok_or_else(|| {
            ModelError::Invalid(format!("layer {}: source layer has no compressor", _layer))
        })?;
        let a = &self.config.attention;
        let head_dim = a.head_dim as u32;
        let rope_dim = a.rope_dim as u32;
        let eps = self.config.rms_eps;
        let pf = self.prefill_frame();
        let stream = step.stream;
        let kv_proj = self.prefill_at(pf.compress_kv);
        let latent = self.prefill_at(pf.latent);
        self.matmul_rows(step, &comp.kv, x, kv_proj, rows)?;
        // SAFETY: the projected rows and the latent scratch have `rows` rows of
        // `head_dim` values.
        unsafe {
            self.ds4.compress_pool(
                stream,
                kv_proj,
                DevicePtr::NULL,
                self.dense(comp.norm),
                DevicePtr::NULL,
                DevicePtr::NULL,
                1,
                i64::from(p0),
                rows,
                head_dim,
                eps,
                latent,
            )?;
        }
        let rope = self.prefill_at(pf.rope_table);
        self.prefill_rope_rows(step, true, positions, rows, false, rope)?;
        let indexer = lw.indexer.and_then(|ix| match (ix.k, ix.k_norm) {
            (Some(k_mat), Some(k_norm)) => Some((k_mat, k_norm)),
            _ => None,
        });
        let rope_idx = self.prefill_at(pf.rope_table2);
        if let Some((k_mat, _)) = indexer {
            let k_idx = self.prefill_at(pf.k_idx);
            self.matmul_rows(step, &k_mat, latent, k_idx, rows)?;
            self.prefill_rope_rows(step, true, positions, rows, true, rope_idx)?;
        }
        // SAFETY: the latent rows and rope table are live; finish rounds them
        // to fp4. The indexer key is projected from the raw latent above.
        unsafe {
            self.ds4.finish_f32(
                stream,
                latent,
                rows,
                head_dim,
                u64::from(head_dim),
                None,
                eps,
                rope_dim,
                1,
                Some(rope),
                false,
                2,
                false,
                None,
                0,
            )?;
        }
        let source_layer = a.kv_source_of[_layer].unwrap_or(_layer);
        let pool = self.source_pool(step.pages, source_layer).ok_or_else(|| {
            ModelError::Invalid(format!("layer {source_layer}: no compressed K/V pool"))
        })?;
        if _layer == source_layer {
            // SAFETY: the cells `p0..p0+rows` lie in the slot's page table and
            // the source pool the table names.
            unsafe {
                self.ds4.store_entry_rows(
                    stream,
                    latent,
                    rows,
                    head_dim,
                    u64::from(head_dim),
                    None,
                    p0,
                    1,
                    128,
                    step.tables,
                    slot * self.table_stride,
                    None,
                    pool,
                    &self.geo,
                )?;
            }
        }
        if let Some((_, k_norm)) = indexer {
            let k_idx = self.prefill_at(pf.k_idx);
            let key_pool = self.key_pool(step.pages, source_layer).ok_or_else(|| {
                ModelError::Invalid(format!("layer {source_layer}: no indexer key pool"))
            })?;
            // SAFETY: the key rows, norm, rope table and key pool are live.
            unsafe {
                self.ds4.indexer_key_finish(
                    stream,
                    k_idx,
                    self.dense(k_norm),
                    rope_idx,
                    self.key_tables.ptr(),
                    key_pool,
                    slot * self.table_stride,
                    p0,
                    128,
                    rows,
                    a.indexer.key_dim as u32,
                    rope_dim,
                    eps,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_compress_ratio2(
        &self,
        step: &StepContext<'_, B>,
        layer: usize,
        lw: &crate::deepseek41::runtime::load::LayerLayout,
        x: DevicePtr,
        rot_positions: DevicePtr,
        metas: &[RowMeta],
        meta_at: usize,
        rows: u32,
        slot: u32,
    ) -> Result<(), ModelError> {
        let comp = lw.compressor.ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: source layer has no compressor"))
        })?;
        let gate = comp.gate.ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: ratio 2 compressor has no gate"))
        })?;
        let a = &self.config.attention;
        let n = self.config.n_embd as u32;
        let head_dim = a.head_dim as u32;
        let rope_dim = a.rope_dim as u32;
        let eps = self.config.rms_eps;
        let pf = self.prefill_frame();
        let stream = step.stream;
        let kv_proj = self.prefill_at(pf.compress_kv);
        let gate_proj = self.prefill_at(pf.compress_gate);
        self.matmul_rows(step, &comp.kv, x, kv_proj, rows)?;
        self.matmul_rows(step, &gate, x, gate_proj, rows)?;
        let rope = self.prefill_at(pf.rope_table);
        self.prefill_rope_rows(step, true, rot_positions, rows, false, rope)?;
        let rope_idx = self.prefill_at(pf.rope_table2);
        if lw.indexer.is_some() {
            self.prefill_rope_rows(step, true, rot_positions, rows, true, rope_idx)?;
        }
        let pair_kv = self.prefill_at(pf.compress_pair_kv);
        let pair_gate = self.prefill_at(pf.compress_pair_gate);
        let pair_latent = self.prefill_at(pf.compress_pair_latent);
        let kv_state = self.prefill_at(pf.compress_kv_state);
        let gate_state = self.prefill_at(pf.compress_gate_state);
        let source = a.kv_source_of[layer].unwrap_or(layer);
        let pool = if layer == source {
            Some(self.source_pool(step.pages, source).ok_or_else(|| {
                ModelError::Invalid(format!("layer {source}: no compressed K/V pool"))
            })?)
        } else {
            None
        };
        let key_pool = if lw.indexer.is_some() {
            Some(self.key_pool(step.pages, source).ok_or_else(|| {
                ModelError::Invalid(format!("layer {source}: no indexer key pool"))
            })?)
        } else {
            None
        };
        let row_bytes = head_dim as u64 * 4;
        let half_bytes = (rope_dim / 2) as u64 * 8;
        for i in 0..rows {
            let pos = metas[meta_at + i as usize].pos;
            let pending = self
                .pending_ptr(slot, layer)
                .ok_or_else(|| ModelError::Invalid(format!("layer {layer}: no pending buffer")))?;
            if pos.is_multiple_of(2) {
                // SAFETY: the pending buffer and the row of the projections
                // hold `n_embd` f32 values.
                unsafe {
                    stream.copy(
                        pending,
                        x.offset(u64::from(i) * u64::from(n) * 4),
                        n as usize * 4,
                    )?;
                }
                continue;
            }
            let previous_here = i > 0 && metas[meta_at + i as usize - 1].pos.wrapping_add(1) == pos;
            if previous_here {
                // SAFETY: the previous row's projections are in the same
                // buffers and the pair rows are disjoint.
                unsafe {
                    stream.copy(
                        pair_kv,
                        kv_proj.offset(u64::from(i - 1) * row_bytes),
                        row_bytes as usize,
                    )?;
                    stream.copy(
                        pair_gate,
                        gate_proj.offset(u64::from(i - 1) * row_bytes),
                        row_bytes as usize,
                    )?;
                }
            } else {
                self.matvec_raw(
                    step,
                    F32_COMPRESSOR,
                    comp.kv.ty,
                    self.mat(&comp.kv),
                    n,
                    head_dim,
                    pending,
                    pair_kv,
                )?;
                self.matvec_raw(
                    step,
                    F32_COMPRESSOR,
                    gate.ty,
                    self.mat(&gate),
                    n,
                    head_dim,
                    pending,
                    pair_gate,
                )?;
            }
            // SAFETY: the pair buffer's second rows are disjoint from the first.
            unsafe {
                stream.copy(
                    pair_kv.offset(row_bytes),
                    kv_proj.offset(u64::from(i) * row_bytes),
                    row_bytes as usize,
                )?;
                stream.copy(
                    pair_gate.offset(row_bytes),
                    gate_proj.offset(u64::from(i) * row_bytes),
                    row_bytes as usize,
                )?;
                self.ds4.compress_pool(
                    stream,
                    pair_kv,
                    pair_gate,
                    self.dense(comp.norm),
                    kv_state,
                    gate_state,
                    2,
                    i64::from(pos - 1),
                    2,
                    head_dim,
                    eps,
                    pair_latent,
                )?;
                if let Some(ix) = lw.indexer
                    && let Some(k_mat) = ix.k
                {
                    let k_idx = self.prefill_at(pf.k_idx);
                    self.matvec_raw(
                        step,
                        F32_INDEXER,
                        k_mat.ty,
                        self.mat(&k_mat),
                        head_dim,
                        a.indexer.key_dim as u32,
                        pair_latent,
                        k_idx,
                    )?;
                }
                self.ds4.finish_f32(
                    stream,
                    pair_latent,
                    1,
                    head_dim,
                    u64::from(head_dim),
                    None,
                    eps,
                    rope_dim,
                    1,
                    Some(rope.offset(u64::from(i) * half_bytes)),
                    false,
                    2,
                    false,
                    None,
                    0,
                )?;
            }
            let cell = pos / 2;
            if let Some(pool) = pool {
                // SAFETY: the latent row is finished and the cell lies in the
                // slot's page table.
                unsafe {
                    self.ds4.store_entry_rows(
                        stream,
                        pair_latent,
                        1,
                        head_dim,
                        u64::from(head_dim),
                        None,
                        cell,
                        0,
                        64,
                        step.tables,
                        slot * self.table_stride,
                        None,
                        pool,
                        &self.geo,
                    )?;
                }
            }
            if let Some(ix) = lw.indexer
                && let (Some(k_norm), Some(key_pool)) = (ix.k_norm, key_pool)
            {
                let k_idx = self.prefill_at(pf.k_idx);
                // SAFETY: one key row, its norm and the indexer rope row are
                // live; the cell lies in the key pool table.
                unsafe {
                    self.ds4.indexer_key_finish(
                        stream,
                        k_idx,
                        self.dense(k_norm),
                        rope_idx.offset(u64::from(i) * half_bytes),
                        self.key_tables.ptr(),
                        key_pool,
                        slot * self.table_stride,
                        cell,
                        64,
                        1,
                        a.indexer.key_dim as u32,
                        rope_dim,
                        eps,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_source_only_rows(
        &self,
        step: &StepContext<'_, B>,
        layer: usize,
        lw: &crate::deepseek41::runtime::load::LayerLayout,
        slot: u32,
        metas: &[RowMeta],
        start: usize,
        rows: u32,
    ) -> Result<(), ModelError> {
        let n = self.config.n_embd as u32;
        let hc = self.config.hyper_connection.count as u32;
        let wide = self.config.wide() as u32;
        let eps = self.config.rms_eps;
        let ratio = self.config.attention.compress_ratios[layer];
        let pf = self.prefill_frame();
        let stream = step.stream;
        let h = self.prefill_at(pf.h).offset(start as u64 * u64::from(wide) * 4);
        let pre = self.prefill_at(pf.pre).offset(start as u64 * 8 * 4);
        let x = self.prefill_at(pf.x);
        // SAFETY: the rows of the residual streams, the pre gates and the
        // normed output are contiguous.
        unsafe {
            self.ds4.hc_pre_norm(stream, h, pre, self.dense(lw.attn_norm), n, hc, rows, eps, x)?;
        }
        if ratio == 0 {
            return Ok(());
        }
        if !self.config.attention.is_kv_source(layer) {
            return Ok(());
        }
        let positions = self.positions_dev.ptr().offset(start as u64 * 4);
        let rot = self.rot_dev.ptr().offset(start as u64 * 4);
        if ratio == 1 {
            let p0 = metas[start].pos;
            self.prefill_compress_ratio1(step, layer, lw, x, positions, slot, p0, rows)?;
        } else {
            self.prefill_compress_ratio2(step, layer, lw, x, rot, metas, start, rows, slot)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_window_history(
        &self,
        step: &StepContext<'_, B>,
        layer: usize,
        slot: u32,
        group_start: u32,
        first_pos: u32,
        pf: &PrefillFrame,
    ) -> Result<(), ModelError> {
        if first_pos <= group_start {
            return Ok(());
        }
        let a = &self.config.attention;
        let w = a.sliding_window as u32;
        let hd = a.head_dim as u32;
        let geo = &self.geo;
        let rbk = geo.k.row_bytes(hd) as u64;
        let rbv = geo.v.row_bytes(hd) as u64;
        let k_rows_off = geo.k.mean_bytes(hd) as u64;
        let v_mean_off = k_rows_off + u64::from(ENTRY_CELLS) * rbk;
        let v_rows_off = v_mean_off + geo.v.mean_bytes(hd) as u64;
        let entry_c = geo.converted_entry_bytes();
        let state_base = self.window_pool_base(layer).offset(u64::from(slot) * self.slot_stride);
        let scratch_base = self.prefill_at(pf.window_pool);
        let stream = step.stream;
        for p in group_start..first_pos {
            let local = p - group_start;
            let ring = p % w;
            let tile = local / ENTRY_CELLS;
            let cell = local % ENTRY_CELLS;
            let dst_tile = scratch_base.offset(u64::from(tile) * entry_c);
            // SAFETY: each row lies inside the layer's window entry and the
            // scratch tile; source and destination do not overlap.
            unsafe {
                let src = state_base.offset(k_rows_off + u64::from(ring) * rbk);
                let dst = dst_tile.offset(k_rows_off + u64::from(cell) * rbk);
                stream.copy(dst, src, rbk as usize)?;
                let src = state_base.offset(v_rows_off + u64::from(ring) * rbv);
                let dst = dst_tile.offset(v_rows_off + u64::from(cell) * rbv);
                stream.copy(dst, src, rbv as usize)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_full(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        lw: &crate::deepseek41::runtime::load::LayerLayout,
        slot: u32,
        metas: &[RowMeta],
        full_start: usize,
        rows: u32,
        selected_cells: &mut [Vec<u32>],
        selected_totals: &mut [u32],
    ) -> Result<(), ModelError> {
        let config = self.config.clone();
        let c = &config;
        let a = &c.attention;
        let n = c.n_embd as u32;
        let hc = c.hyper_connection.count as u32;
        let wide = c.wide() as u32;
        let eps = c.rms_eps;
        let hc_eps = c.hyper_connection.epsilon;
        let sinkhorn = c.hyper_connection.sinkhorn_iterations as u32;
        let n_mix = hc * (2 + hc);
        let n_head = a.n_head as u32;
        let head_dim = a.head_dim as u32;
        let rope_dim = a.rope_dim as u32;
        let q_lora_rank = a.q_lora_rank as u32;
        let q_dim = n_head * head_dim;
        let sliding_window = a.sliding_window as u32;
        let output_groups = a.output_groups as u32;
        let output_lora_rank = a.output_lora_rank as u32;
        let group_cols = q_dim / output_groups;
        let top_k = a.indexer.top_k as u32;
        let indexer_heads = a.indexer.n_head as u32;
        let indexer_key_dim = a.indexer.key_dim as u32;
        let candidate_source = a.indexer.candidate_source_layer;
        let candidate_top_blocks = a.indexer.candidate_top_k_blocks as u32;
        let candidate_block = a.indexer.candidate_block_size as u32;
        let ratio = a.compress_ratios[layer];
        let is_kv_source = a.is_kv_source(layer);
        let is_indexer_source = a.is_indexer_source(layer);
        let source_layer = a.kv_source_of[layer].unwrap_or(layer);
        let stream = step.stream;
        let pf = self.prefill_frame();
        let h_ptr = self.prefill_at(pf.h).offset(full_start as u64 * u64::from(wide) * 4);
        let pre_ptr = self.prefill_at(pf.pre).offset(full_start as u64 * 8 * 4);
        let positions = self.positions_dev.ptr().offset(full_start as u64 * 4);
        let rot = self.rot_dev.ptr().offset(full_start as u64 * 4);
        let mixes = self.prefill_at(pf.mixes);
        let pre_a = self.prefill_at(pf.pre_a);
        let post = self.prefill_at(pf.post);
        let comb = self.prefill_at(pf.comb);
        let x_ptr = self.prefill_at(pf.x);
        let qr_ptr = self.prefill_at(pf.qr);
        let qr_norm = self.prefill_at(pf.qr_norm);
        let q_ptr = self.prefill_at(pf.q);
        let kv_ptr = self.prefill_at(pf.kv);
        let o_ptr = self.prefill_at(pf.o);
        let joined_ptr = self.prefill_at(pf.joined);
        let attn_out_ptr = self.prefill_at(pf.attn_out);
        let group_in = self.prefill_at(pf.group_in);
        let group_out = self.prefill_at(pf.group_out);
        let moe_out = self.prefill_at(pf.moe_out);
        let router_logits = self.prefill_at(pf.router_logits);
        let record = self.prefill_at(pf.record);
        let act_prep = self.prefill_at(pf.act_prep);
        let act_shared = self.prefill_at(pf.act_shared);
        let shared_gate_buf = self.prefill_at(pf.shared_gate);
        let shared_up_buf = self.prefill_at(pf.shared_up);

        if let Some(ds) = self.dspark.as_ref()
            && let Some(k) = ds.tap_index(layer)
        {
            let total = metas.len();
            let keep = total.min(ds.config().window);
            let base = total - keep;
            let start = full_start.max(base);
            let end = (full_start + rows as usize).min(total);
            if end > start {
                let src = h_ptr.offset((start - full_start) as u64 * u64::from(wide) * 4);
                let out = ds.tap_ptr(k, (start - base) as u32);
                // SAFETY: the retained rows lie in the residual scratch and
                // each tap row holds `n` values.
                unsafe {
                    self.ds4.hc_mean(stream, src, out, (end - start) as u32, n, hc)?;
                }
            }
        }
        let transit_prefetch = rows >= 32
            && self.store.transit_pool(layer).is_some()
            && self.store.staging_slots() > 0;
        if transit_prefetch {
            let guess_cap = self.store.staging_slots().min(64);
            let guesses =
                self.usage.hottest_experts(layer, guess_cap, |e| !self.store.in_vram(layer, e));
            if !guesses.is_empty() {
                self.store.transit_guess(layer, &guesses, None).map_err(store_error)?;
            }
        }
        // SAFETY: all scratch buffers are sized by `PrefillFrame` for `rows`
        // rows; weights and dense pointers are live in the arena.
        unsafe {
            self.ds4.hc_mix(
                stream,
                h_ptr,
                self.mat(&lw.hc_attn_fn),
                wide,
                n_mix,
                rows,
                eps,
                mixes,
            )?;
            self.ds4.hc_split(
                stream,
                mixes,
                self.dense(lw.hc_attn_scale),
                self.dense(lw.hc_attn_base),
                hc,
                sinkhorn,
                hc_eps,
                rows,
                pre_a,
                post,
                comb,
            )?;
            self.ds4.hc_pre_norm(
                stream,
                h_ptr,
                pre_ptr,
                self.dense(lw.attn_norm),
                n,
                hc,
                rows,
                eps,
                x_ptr,
            )?;
        }

        // Queries and shared K/V.
        self.matmul_rows(step, &lw.q_a, x_ptr, qr_ptr, rows)?;
        // SAFETY: `qr` and `qr_norm` hold one row of q_lora_rank values per row.
        unsafe {
            self.ds4.finish_f32(
                stream,
                qr_ptr,
                rows,
                q_lora_rank,
                u64::from(q_lora_rank),
                Some(self.dense(lw.q_a_norm)),
                eps,
                0,
                1,
                None,
                false,
                0,
                false,
                Some(qr_norm),
                u64::from(q_lora_rank),
            )?;
        }
        self.matmul_rows(step, &lw.q_b, qr_norm, q_ptr, rows)?;
        let rope = self.prefill_at(pf.rope_table);
        self.prefill_rope_rows(step, ratio > 0, positions, rows, false, rope)?;
        // SAFETY: q has `rows * n_head` vectors of head_dim values and the
        // rope table one row per token.
        unsafe {
            self.ds4.finish_f32(
                stream,
                q_ptr,
                rows * n_head,
                head_dim,
                u64::from(head_dim),
                None,
                eps,
                rope_dim,
                n_head,
                Some(rope),
                false,
                0,
                false,
                None,
                0,
            )?;
        }

        self.matmul_rows(step, &lw.kv, x_ptr, kv_ptr, rows)?;
        // SAFETY: kv holds one vector per row.
        unsafe {
            self.ds4.finish_f32(
                stream,
                kv_ptr,
                rows,
                head_dim,
                u64::from(head_dim),
                Some(self.dense(lw.kv_a_norm)),
                eps,
                rope_dim,
                1,
                Some(rope),
                false,
                1,
                false,
                None,
                0,
            )?;
        }

        // The scratch window pool of this layer: history from the slot's ring,
        // then every full row's raw row into the linear scratch and the ring.
        let first_pos = metas[full_start].pos;
        let group_start = first_pos.saturating_sub(sliding_window.saturating_sub(1));
        self.prefill_window_history(step, layer, slot, group_start, first_pos, &pf)?;
        let local_first = first_pos - group_start;
        // SAFETY: the scratch pool has `window_tiles` entries and the table
        // entries name them; the rows lie in the slot's page table.
        unsafe {
            self.ds4.store_entry_rows(
                stream,
                kv_ptr,
                rows,
                head_dim,
                u64::from(head_dim),
                None,
                local_first,
                1,
                128,
                self.prefill_at(pf.attn_tables),
                pf.win_store_table_base,
                None,
                self.prefill_at(pf.window_pool),
                &self.geo,
            )?;
        }
        {
            let mut done = 0u32;
            while done < rows {
                let p = first_pos + done;
                let run = (rows - done).min(sliding_window - (p % sliding_window));
                // SAFETY: the ring cells of the run are contiguous and the
                // source rows are in `kv`.
                unsafe {
                    self.ds4.store_entry_rows(
                        stream,
                        kv_ptr.offset(u64::from(done) * u64::from(head_dim) * 4),
                        run,
                        head_dim,
                        u64::from(head_dim),
                        None,
                        p % sliding_window,
                        1,
                        128,
                        self.window_tables.ptr(),
                        slot,
                        None,
                        self.window_pool_base(layer),
                        &self.geo,
                    )?;
                }
                done += run;
            }
        }

        // Compressor of a source layer.
        if ratio > 0 && is_kv_source {
            if ratio == 1 {
                self.prefill_compress_ratio1(
                    step, layer, lw, x_ptr, positions, slot, first_pos, rows,
                )?;
            } else {
                self.prefill_compress_ratio2(
                    step, layer, lw, x_ptr, rot, metas, full_start, rows, slot,
                )?;
            }
        }

        // Indexer query of an indexer source layer.
        if ratio > 0 && is_indexer_source {
            let ix = lw.indexer.ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: indexer source has no indexer weights"))
            })?;
            let iq = self.prefill_at(pf.iq);
            let iw = self.prefill_at(pf.iw);
            self.matmul_rows(step, &ix.q_b, qr_norm, iq, rows)?;
            let rope_idx = self.prefill_at(pf.rope_table2);
            self.prefill_rope_rows(step, true, positions, rows, true, rope_idx)?;
            // SAFETY: the indexer queries and the rope table have `rows` rows.
            unsafe {
                self.ds4.indexer_query_finish(
                    stream,
                    iq,
                    rope_idx,
                    iq,
                    rows,
                    indexer_heads,
                    indexer_key_dim,
                    rope_dim,
                )?;
            }
            self.matmul_rows(step, &ix.proj, x_ptr, iw, rows)?;
        }

        // Per-row visible cell counts and candidate block counts for the
        // indexer selection.
        let selection = self.selection;
        let mut cells_vec = vec![0u32; rows as usize];
        if ratio > 0 {
            for j in 0..rows as usize {
                let pos = metas[full_start + j].pos;
                cells_vec[j] = select::visible_cells(pos, ratio);
            }
            {
                let prefill = self.prefill.as_mut().unwrap();
                let bytes = &mut prefill.n_cells_stage[..rows as usize * 4];
                for (j, &cells) in cells_vec.iter().enumerate() {
                    bytes[j * 4..j * 4 + 4].copy_from_slice(&cells.to_le_bytes());
                }
                let blocks = &mut prefill.n_blocks_stage[..rows as usize * 4];
                for (j, &cells) in cells_vec.iter().enumerate() {
                    let nb = cells.div_ceil(candidate_block.max(1));
                    blocks[j * 4..j * 4 + 4].copy_from_slice(&nb.to_le_bytes());
                }
                // SAFETY: the pinned stages hold `rows` u32 values and the
                // device arrays have room for them.
                unsafe {
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.n_cells),
                        prefill.n_cells_stage.as_ptr(),
                        rows as usize * 4,
                    )?;
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.n_blocks),
                        prefill.n_blocks_stage.as_ptr(),
                        rows as usize * 4,
                    )?;
                }
            }
        }

        let cells_max_sub = |start: usize, end: usize| -> u32 {
            cells_vec[start..end].iter().copied().max().unwrap_or(0)
        };
        let sub_rows = pf.sub_rows as usize;
        let mut offset = 0usize;
        let mut attn_copy_pending = false;
        while offset < rows as usize {
            let sub = (rows as usize - offset).min(sub_rows);
            let is_sub_indexer = ratio > 0 && is_indexer_source;
            if is_sub_indexer {
                if top_k == 0 {
                    for j in 0..sub {
                        let idx = full_start + offset + j;
                        selected_cells[idx].clear();
                        selected_totals[idx] = 0;
                    }
                } else {
                    let max_cells = cells_max_sub(offset, offset + sub);
                    let mask_base = self.prefill_at(pf.cand_mask);
                    if max_cells == 0 {
                        for j in 0..sub {
                            let idx = full_start + offset + j;
                            selected_cells[idx].clear();
                            selected_totals[idx] = 0;
                        }
                        if layer == candidate_source {
                            // Candidate mask rows of zero visible cells: zero the
                            // masks so later layers see an empty mask.
                            let bytes = sub as u64 * u64::from(selection.mask_words) * 4;
                            // SAFETY: the mask buffer lies in the scratch.
                            unsafe {
                                stream.fill(
                                    mask_base.offset(
                                        (full_start + offset) as u64
                                            * u64::from(selection.mask_words)
                                            * 4,
                                    ),
                                    0,
                                    bytes as usize,
                                )?;
                            }
                        }
                    } else {
                        let cells_row = cells_vec[offset..offset + sub].to_vec();
                        let key_pool =
                            self.key_pool(step.pages, source_layer).ok_or_else(|| {
                                ModelError::Invalid(format!(
                                    "layer {source_layer}: no indexer key pool"
                                ))
                            })?;
                        let n_cells_ptr = self.prefill_at(pf.n_cells + offset as u64 * 4);
                        let n_blocks_ptr = self.prefill_at(pf.n_blocks + offset as u64 * 4);
                        let scores = self.prefill_at(pf.scores);
                        let block_scores = self.prefill_at(pf.block_scores);
                        let cells_dev = self.prefill_at(pf.select_cells);
                        let counts_dev = self.prefill_at(pf.select_counts);
                        let iq = self
                            .prefill_at(pf.iq)
                            .offset(offset as u64 * u64::from(indexer_heads * indexer_key_dim) * 4);
                        let iw = self
                            .prefill_at(pf.iw)
                            .offset(offset as u64 * u64::from(indexer_heads) * 4);
                        let mask_arg = (layer > candidate_source).then(|| {
                            mask_base.offset(
                                (full_start + offset) as u64 * u64::from(selection.mask_words) * 4,
                            )
                        });
                        let wscale = (f64::from(indexer_key_dim).powf(-0.5)
                            * f64::from(indexer_heads).powf(-0.5))
                            as f32;
                        // SAFETY: the selection scratch is sized for one sub-batch;
                        // the key pool and key table hold the visible cells.
                        unsafe {
                            self.ds4.indexer_score(
                                stream,
                                iq,
                                iw,
                                wscale,
                                key_pool,
                                self.key_tables.ptr(),
                                slot * self.table_stride,
                                select::page_cells(
                                    self.config.attention.compress_ratios[source_layer],
                                ),
                                indexer_key_dim,
                                indexer_heads,
                                n_cells_ptr,
                                mask_arg,
                                candidate_block,
                                selection.mask_words,
                                sub as u32,
                                max_cells,
                                scores,
                                selection.score_stride,
                            )?;
                            if layer == candidate_source {
                                self.ds4.candidate_max(
                                    stream,
                                    scores,
                                    n_cells_ptr,
                                    block_scores,
                                    sub as u32,
                                    selection.score_stride,
                                    selection.max_blocks,
                                    candidate_block,
                                )?;
                                self.ds4.candidate_blocks(
                                    stream,
                                    block_scores,
                                    n_blocks_ptr,
                                    mask_base.offset(
                                        (full_start + offset) as u64
                                            * u64::from(selection.mask_words)
                                            * 4,
                                    ),
                                    sub as u32,
                                    selection.max_blocks,
                                    candidate_top_blocks,
                                    selection.mask_words,
                                )?;
                            }
                            self.ds4.select_cells(
                                stream,
                                scores,
                                n_cells_ptr,
                                cells_dev,
                                counts_dev,
                                sub as u32,
                                selection.score_stride,
                                top_k,
                                selection.cell_stride,
                            )?;
                        }
                        let cell_bytes = selection.cell_stride as usize * 4;
                        let counts_bytes = sub * 4;
                        let cells_bytes = sub * cell_bytes;
                        {
                            let prefill = self.prefill.as_mut().unwrap();
                            // SAFETY: the pinned stages hold the copied counts and
                            // cells.
                            unsafe {
                                stream.copy_to_host(
                                    prefill.select_counts_stage.as_mut_ptr(),
                                    counts_dev,
                                    counts_bytes,
                                )?;
                                stream.copy_to_host(
                                    prefill.select_cells_stage.as_mut_ptr(),
                                    cells_dev,
                                    cells_bytes,
                                )?;
                            }
                        }
                        stream.synchronize()?;
                        {
                            let prefill = self.prefill.as_ref().unwrap();
                            for j in 0..sub {
                                let count = u32::from_le_bytes(
                                    prefill.select_counts_stage[j * 4..j * 4 + 4]
                                        .try_into()
                                        .unwrap(),
                                );
                                let cells_row_j = cells_row[j];
                                if count > top_k || count > cells_row_j {
                                    return Err(ModelError::Invalid(format!(
                                        "layer {layer}: indexer selected {count} cells of at most {top_k} top-k and {cells_row_j} visible"
                                    )));
                                }
                                let mut chosen = Vec::with_capacity(count as usize);
                                for c in 0..count as usize {
                                    let at = j * cell_bytes + c * 4;
                                    let cell = u32::from_le_bytes(
                                        prefill.select_cells_stage[at..at + 4].try_into().unwrap(),
                                    );
                                    if cell >= cells_row_j {
                                        return Err(ModelError::Invalid(format!(
                                            "layer {layer}: selected cell {cell} is beyond the {cells_row_j} visible cells"
                                        )));
                                    }
                                    chosen.push(cell);
                                }
                                let total: u32 = chosen.len() as u32;
                                let idx = full_start + offset + j;
                                selected_cells[idx] = chosen;
                                selected_totals[idx] = total;
                            }
                        }
                    }
                }
            }
            // Build the items, ranges, rows and row ids of this sub-batch.
            let window_cap = sliding_window;
            let attn_tables = self.prefill_at(pf.attn_tables);
            let window_pool = self.prefill_at(pf.window_pool);
            let comp_pool = if ratio > 0 && source_layer != usize::MAX {
                self.source_pool(step.pages, source_layer)
            } else {
                None
            };
            let mut items: Vec<u8> = Vec::new();
            let mut ranges_words: Vec<u32> = Vec::new();
            let mut rows_bytes: Vec<u8> = Vec::new();
            let mut row_ids: Vec<u32> = Vec::new();
            let mut push_item = |table: u32,
                                 row0: u32,
                                 ranges_off: u32,
                                 n_ranges: u32,
                                 total: u32,
                                 flags: u32,
                                 slot_piece: u32| {
                let values =
                    [table, row0, 1, 0, ranges_off, n_ranges, total, flags, slot_piece, 0, 0, 0];
                for value in values {
                    items.extend_from_slice(&value.to_le_bytes());
                }
            };
            for j in 0..sub {
                let idx = full_start + offset + j;
                let pos = metas[idx].pos;
                let win_start_pos = pos.saturating_sub(window_cap.saturating_sub(1));
                let local_start = win_start_pos - group_start;
                let win_rows = (pos + 1).min(window_cap);
                let local_end = local_start + win_rows;
                let range_off = ranges_words.len() as u32;
                ranges_words.extend([local_start, local_end, 0]);
                let item_0 = row_ids.len() as u32;
                row_ids.push(j as u32);
                push_item(pf.win_far_table_base, item_0, range_off, 1, win_rows, ITEM_CONVERTED, 0);
                let cells = if ratio > 0 { select::visible_cells(pos, ratio) } else { 0 };
                let need_comp = ratio > 0 && cells > 0 && top_k > 0;
                let n_slots = if need_comp {
                    let chosen = &selected_cells[idx];
                    if chosen.is_empty() || selected_totals[idx] == 0 {
                        return Err(ModelError::Invalid(format!(
                            "layer {layer}: compressed attention at position {pos} has no indexer selection"
                        )));
                    }
                    let (cell_ranges, total) = select::cell_ranges(chosen);
                    let range_off = ranges_words.len() as u32;
                    for range in &cell_ranges {
                        ranges_words.extend([range.start, range.end, range.before]);
                    }
                    let item_1 = row_ids.len() as u32;
                    row_ids.push(j as u32);
                    let flags =
                        if ratio > 1 { ITEM_CONVERTED | ITEM_CELLS_64 } else { ITEM_CONVERTED };
                    push_item(
                        slot * self.table_stride,
                        item_1,
                        range_off,
                        cell_ranges.len() as u32,
                        total,
                        flags,
                        1,
                    );
                    2u32
                } else {
                    1u32
                };
                rows_bytes.extend_from_slice(&(slot * self.table_stride).to_le_bytes());
                rows_bytes.extend_from_slice(&pos.to_le_bytes());
                rows_bytes.extend_from_slice(&((j as u32) * 2).to_le_bytes());
                rows_bytes.extend_from_slice(&n_slots.to_le_bytes());
            }

            let range_bytes: Vec<u8> =
                ranges_words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let row_id_bytes: Vec<u8> =
                row_ids.iter().flat_map(|word| word.to_le_bytes()).collect();
            if attn_copy_pending {
                self.prefill.as_ref().unwrap().attn_copy_event.synchronize()?;
            }
            {
                let prefill = self.prefill.as_mut().unwrap();
                prefill.items_stage[..items.len()].copy_from_slice(&items);
                prefill.ranges_stage[..range_bytes.len()].copy_from_slice(&range_bytes);
                prefill.rows_stage[..rows_bytes.len()].copy_from_slice(&rows_bytes);
                prefill.row_ids_stage[..row_id_bytes.len()].copy_from_slice(&row_id_bytes);
                // SAFETY: the pinned stages hold the bytes copied and the
                // device buffers are sized for a full sub-batch.
                unsafe {
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.items),
                        prefill.items_stage.as_ptr(),
                        items.len(),
                    )?;
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.ranges),
                        prefill.ranges_stage.as_ptr(),
                        range_bytes.len(),
                    )?;
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.attn_rows),
                        prefill.rows_stage.as_ptr(),
                        rows_bytes.len(),
                    )?;
                    stream.copy_from_host(
                        prefill.scratch.ptr().offset(pf.row_ids),
                        prefill.row_ids_stage.as_ptr(),
                        row_id_bytes.len(),
                    )?;
                }
                prefill.attn_copy_event.record(stream)?;
                attn_copy_pending = true;
            }
            let n_items = (items.len() / 48) as u32;

            let q_sub = q_ptr.offset(offset as u64 * u64::from(q_dim) * 4);
            let o_sub = o_ptr.offset(offset as u64 * u64::from(q_dim) * 4);
            let positions_sub = positions.offset(offset as u64 * 4);
            // SAFETY: the items, ranges, rows, row ids and states are sized
            // for this sub-batch; the pools and tables hold the cells.
            unsafe {
                self.ds4.sparse_attn(
                    stream,
                    &self.geo,
                    self.prefill_at(pf.items),
                    self.prefill_at(pf.ranges),
                    self.prefill_at(pf.attn_rows),
                    self.prefill_at(pf.row_ids),
                    n_items,
                    attn_tables,
                    DevicePtr::NULL,
                    comp_pool.unwrap_or(window_pool),
                    window_pool,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    q_sub,
                    self.prefill_at(pf.attn_acc),
                    self.prefill_at(pf.attn_lse),
                    1.0 / (head_dim as f32).sqrt(),
                )?;
                self.ds4.attn_merge(
                    stream,
                    self.prefill_at(pf.attn_rows),
                    self.prefill_at(pf.attn_acc),
                    self.prefill_at(pf.attn_lse),
                    self.dense(lw.attn_sinks),
                    sub as u32,
                    n_head,
                    head_dim,
                    o_sub,
                )?;
                let freqs =
                    if ratio > 0 { self.rope_freq_comp.ptr() } else { self.rope_freq_window.ptr() };
                self.ds4.attn_finish(
                    stream,
                    o_sub,
                    positions_sub,
                    freqs,
                    sub as u32,
                    n_head,
                    head_dim,
                )?;
            }

            if transit_prefetch {
                self.store.poll().map_err(store_error)?;
            }
            offset += sub;
        }
        if attn_copy_pending {
            self.prefill.as_ref().unwrap().attn_copy_event.synchronize()?;
        }

        // Grouped output projection.
        for g in 0..output_groups {
            if group_cols == q_dim {
                self.prefill_copy_strided(
                    step, o_ptr, group_in, rows, q_dim, 0, group_cols, group_cols, 0,
                )?;
            } else {
                self.prefill_copy_strided(
                    step,
                    o_ptr,
                    group_in,
                    rows,
                    q_dim,
                    g * group_cols,
                    group_cols,
                    group_cols,
                    0,
                )?;
            }
            let row_bytes = lw.output_a.row_bytes();
            let weight = self.mat(&lw.output_a).offset(u64::from(g * output_lora_rank) * row_bytes);
            self.matmul_rows_raw(
                step,
                lw.output_a.ty,
                weight,
                group_cols,
                output_lora_rank,
                group_in,
                group_out,
                rows,
            )?;
            self.prefill_copy_strided(
                step,
                group_out,
                joined_ptr,
                rows,
                output_lora_rank,
                0,
                output_lora_rank,
                output_groups * output_lora_rank,
                g * output_lora_rank,
            )?;
        }
        self.matmul_rows(step, &lw.output_b, joined_ptr, attn_out_ptr, rows)?;

        // SAFETY: attention output and residual streams are live.
        unsafe {
            self.ds4.hc_post(stream, attn_out_ptr, h_ptr, post, comb, n, hc, rows, h_ptr)?;
            self.ds4.hc_mix(
                stream,
                h_ptr,
                self.mat(&lw.hc_ffn_fn),
                wide,
                n_mix,
                rows,
                eps,
                mixes,
            )?;
            self.ds4.hc_split(
                stream,
                mixes,
                self.dense(lw.hc_ffn_scale),
                self.dense(lw.hc_ffn_base),
                hc,
                sinkhorn,
                hc_eps,
                rows,
                pre_ptr,
                post,
                comb,
            )?;
            self.ds4.hc_pre_norm(
                stream,
                h_ptr,
                pre_a,
                self.dense(lw.ffn_norm),
                n,
                hc,
                rows,
                eps,
                x_ptr,
            )?;
        }

        // Router and shared expert.
        let shape = lw.expert_shape;
        let ff = c.experts.ff as u32;
        let weights_scale = c.experts.weights_scale;
        let clamp_shexp = c.swiglu_clamp_shexp[layer];
        // SAFETY: the activations have `rows` rows of `n_embd` values.
        unsafe {
            step.kernels.prepare_prefill_activations(
                stream,
                PrefillPath::Int8,
                x_ptr,
                act_prep,
                n,
                rows,
            )?;
            self.experts.logits_rows(
                stream,
                &shape,
                self.mat(&lw.router),
                act_prep,
                router_logits,
                rows,
            )?;
            self.experts.pick_rows_into_sqrt_softplus(
                stream,
                &shape,
                router_logits,
                self.dense(lw.router_bias),
                record,
                rows,
                0,
                rows,
                weights_scale,
            )?;
        }
        let n_experts = c.experts.count;
        let rec_bytes = 16 + 8 * rows as usize * shape.top_k as usize;
        let logits_bytes = rows as usize * n_experts * 4;
        let (prefill_prune_active, need_logits, copy_all_logits) = {
            let prune_on = self.prune.is_some()
                && crate::deepseek41::prune::prune_prefill_enabled()
                && self.prefill.is_some();
            if !prune_on {
                (false, false, false)
            } else {
                let prune = self.prune.as_ref().expect("checked above");
                let effective = prune.policy.apply(&prune.setup.prune, weights_scale);
                let need_logits = effective.rule == ares_gpu::PruneRule::Router
                    || prune.policy.max_loss.is_some()
                    || (effective.rule == ares_gpu::PruneRule::Similar
                        && effective.weights == ares_gpu::PruneWeights::Renormalise);
                let stage_len =
                    self.prefill.as_ref().expect("checked above").select_cells_stage.len();
                let copy_all_logits = need_logits && logits_bytes <= stage_len;
                if need_logits && !copy_all_logits && stage_len < n_experts * 4 {
                    (false, false, false)
                } else {
                    (true, need_logits, copy_all_logits)
                }
            }
        };
        {
            let prefill = self.prefill.as_mut().ok_or_else(|| {
                ModelError::Invalid(
                    "DeepSeek-V4.1 expert batch: no prefill scratch for a route record".into(),
                )
            })?;
            if rec_bytes > prefill.frame.record_bytes as usize
                || rec_bytes > prefill.record_stage.len()
            {
                return Err(ModelError::Invalid(format!(
                    "a route record of {rec_bytes} bytes for {rows} rows of {} picks; the \
                     prefill staging holds {}",
                    shape.top_k,
                    prefill.record_stage.len()
                )));
            }
            // SAFETY: the pinned staging buffers hold the copied bytes and are
            // not read or rewritten until `router_event` is synchronized below.
            unsafe {
                stream.copy_to_host(prefill.record_stage.as_mut_ptr(), record, rec_bytes)?;
                if copy_all_logits {
                    stream.copy_to_host(
                        prefill.select_cells_stage.as_mut_ptr(),
                        router_logits,
                        logits_bytes,
                    )?;
                }
            }
        }
        // Record completion of the router and its host copies before launching
        // the shared expert, which does not depend on the router picks or touch
        // `record` or `router_logits`.
        self.router_event.record(stream)?;
        // SAFETY: the routed experts' f16 input is the same prepared form the
        // shared expert reads; the activations and matrices are live.
        unsafe {
            step.kernels.prepare_prefill_activations(
                stream,
                PrefillPath::F16,
                x_ptr,
                act_prep,
                n,
                rows,
            )?;
        }
        // Shared expert: gate and up from the prepared input, clamped SwiGLU
        // to the f16 layout, then down into the layer's output.
        // SAFETY: the prepared rows and matrices are live.
        unsafe {
            step.kernels.matmul(
                stream,
                lw.shared_gate.ty,
                PrefillPath::F16,
                self.mat(&lw.shared_gate),
                act_prep,
                shared_gate_buf,
                n,
                ff,
                rows,
            )?;
            step.kernels.matmul(
                stream,
                lw.shared_up.ty,
                PrefillPath::F16,
                self.mat(&lw.shared_up),
                act_prep,
                shared_up_buf,
                n,
                ff,
                rows,
            )?;
            self.ds4.swiglu_clamp_f16(
                stream,
                shared_gate_buf,
                shared_up_buf,
                clamp_shexp,
                act_shared,
                rows,
                ff,
            )?;
            step.kernels.matmul(
                stream,
                lw.shared_down.ty,
                PrefillPath::F16,
                self.mat(&lw.shared_down),
                act_shared,
                moe_out,
                ff,
                n,
                rows,
            )?;
        }
        self.router_event.synchronize()?;
        let raw_picks = {
            let prefill = self.prefill.as_ref().expect("prefill scratch checked above");
            BatchPicks::from_record(
                &prefill.record_stage[..rec_bytes],
                shape.top_k,
                rows,
                n_experts,
            )
            .map_err(ModelError::Invalid)?
        };
        self.usage.record_routes(layer, raw_picks.ids(), raw_picks.weights());
        let picks = if prefill_prune_active {
            self.prepare_prune_layer(layer);
            let logits_host: Option<Vec<f32>> = if need_logits {
                let mut out = Vec::with_capacity(rows as usize * n_experts);
                if copy_all_logits {
                    let stage = &self.prefill.as_ref().expect("prefill scratch").select_cells_stage
                        [..logits_bytes];
                    out.extend(
                        stage.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)),
                    );
                } else {
                    let row_bytes = n_experts * 4;
                    let stage_len =
                        self.prefill.as_ref().expect("prefill scratch").select_cells_stage.len();
                    let strip_rows = (stage_len / row_bytes).max(1);
                    let mut done = 0usize;
                    while done < rows as usize {
                        let take = (rows as usize - done).min(strip_rows);
                        let strip_bytes = take * row_bytes;
                        let src = router_logits.offset((done * row_bytes) as u64);
                        {
                            let prefill = self.prefill.as_mut().expect("prefill scratch");
                            // SAFETY: `select_cells_stage` holds at least `strip_bytes`,
                            // `router_logits` is untouched by the shared expert, and we
                            // synchronize the stream before reading the staging buffer.
                            unsafe {
                                stream.copy_to_host(
                                    prefill.select_cells_stage.as_mut_ptr(),
                                    src,
                                    strip_bytes,
                                )?;
                            }
                        }
                        stream.synchronize()?;
                        let stage =
                            &self.prefill.as_ref().expect("prefill scratch").select_cells_stage
                                [..strip_bytes];
                        out.extend(
                            stage.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)),
                        );
                        done += take;
                    }
                }
                Some(out)
            } else {
                None
            };
            let prune = self.prune.as_ref().expect("checked above");
            let at = layer * n_experts;
            let mask = &prune.mask_bytes[at..at + n_experts];
            let (pruned, stat_picks, touched, stood_in) =
                crate::deepseek41::prune::prune_prefill_picks(
                    &prune.setup.prune,
                    &prune.policy,
                    mask,
                    prune.setup.near.as_deref(),
                    layer,
                    &raw_picks,
                    logits_host.as_deref(),
                    &self.router_bias_host[layer],
                    weights_scale,
                )
                .map_err(ModelError::Invalid)?;
            if let Some(prune) = &mut self.prune {
                prune.stats.picks += stat_picks;
                prune.stats.touched += touched;
                prune.stats.stood_in += stood_in;
            }
            pruned
        } else {
            raw_picks
        };
        let token = step.record.step().wrapping_add(1).max(1);
        self.moe_routed_rows(step, layer, rows, act_prep, moe_out, &picks, token)?;
        // SAFETY: the routed experts' fixed-point sums were added into the
        // layer's output, and the residual update reads live rows.
        unsafe {
            self.ds4.hc_post(stream, moe_out, h_ptr, post, comb, n, hc, rows, h_ptr)?;
        }

        let _ = (h_ptr, q_ptr);
        Ok(())
    }

    fn prefill_final_logits(
        &self,
        step: &StepContext<'_, B>,
        metas: &[RowMeta],
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let n = c.n_embd as u32;
        let hc = c.hyper_connection.count as u32;
        let wide = c.wide() as u32;
        let eps = c.rms_eps;
        let pf = self.prefill_frame();
        let stream = step.stream;
        let mut wanted: Vec<(u32, usize)> = metas
            .iter()
            .enumerate()
            .filter_map(|(r, meta)| meta.wanted.map(|ordinal| (ordinal, r)))
            .collect();
        if wanted.is_empty() {
            return Ok(());
        }
        wanted.sort_by_key(|&(ordinal, _)| ordinal);
        let logit_rows = self.logit_rows;
        if wanted.len() > logit_rows as usize {
            return Err(ModelError::Invalid(format!(
                "{} rows want logits, the part holds {logit_rows}",
                wanted.len()
            )));
        }
        for &(ordinal, r) in &wanted {
            let h = self.prefill_at(pf.h).offset(r as u64 * u64::from(wide) * 4);
            let pre = self.prefill_at(pf.pre).offset(r as u64 * 8 * 4);
            let x = self.at(self.frame.x);
            // SAFETY: the row is in the residual streams and the single-row
            // scratch is free on the decode frame.
            unsafe {
                self.ds4.hc_pre_norm(
                    stream,
                    h,
                    pre,
                    self.dense(self.layout.output_norm),
                    n,
                    hc,
                    1,
                    eps,
                    x,
                )?;
            }
            let logits = self
                .at(self.frame.logits)
                .offset(u64::from(ordinal) * u64::from(c.n_vocab as u32) * 4);
            self.matvec_head(step, &self.layout.output, x, logits)?;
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
        // TODO: the DSpark rings are not part of a checkpoint yet. A sequence
        // restored here starts with stale ring cells; its drafts may be wrong
        // and are rejected by verification, which keeps the output exact.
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

impl<B: MixtureGpu> Drop for Part<B> {
    fn drop(&mut self) {
        self.usage.save_now();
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

#[cfg(test)]
mod precision_classes_tests {
    use super::*;

    #[test]
    fn parses_named_classes_and_groups() {
        assert_eq!(parse_f32_classes("").unwrap(), 0);
        assert_eq!(parse_f32_classes("none").unwrap(), 0);
        assert_eq!(parse_f32_classes("router, head, hc").unwrap(), 0);
        assert_eq!(parse_f32_classes("q_a, kv").unwrap(), F32_Q_A | F32_KV);
        assert_eq!(parse_f32_classes("attn_qkv").unwrap(), F32_Q_A | F32_Q_B | F32_KV);
        assert_eq!(parse_f32_classes("attn_out").unwrap(), F32_OUTPUT_A | F32_OUTPUT_B);
        assert_eq!(
            parse_f32_classes("attn").unwrap(),
            F32_Q_A | F32_Q_B | F32_KV | F32_OUTPUT_A | F32_OUTPUT_B | F32_COMPRESSOR | F32_INDEXER
        );
        assert_eq!(parse_f32_classes("moe").unwrap(), F32_SHARED | F32_EXPERTS);
        assert_eq!(parse_f32_classes("dense").unwrap(), F32_ALL & !(F32_SHARED | F32_EXPERTS));
        assert_eq!(parse_f32_classes("ALL").unwrap(), F32_ALL);
        assert!(parse_f32_classes("not-a-class").is_err());
    }

    #[test]
    fn parses_cpu_worker_counts() {
        assert_eq!(parse_cpu_workers("6").unwrap(), 6);
        assert_eq!(parse_cpu_workers(" 8 ").unwrap(), 8);
        assert!(parse_cpu_workers("0").is_err());
        assert!(parse_cpu_workers("-1").is_err());
        assert!(parse_cpu_workers("seven").is_err());
    }

    #[test]
    fn parses_head_fast_only_as_one() {
        assert!(parse_head_fast(Some("1")));
        for value in [None, Some(""), Some("0"), Some("true"), Some("on"), Some(" 1")] {
            assert!(!parse_head_fast(value), "{value:?}");
        }
    }
}
