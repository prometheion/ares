//! The host side of the routed experts' tiers on one device: the shape and
//! slot layout of every layer of the model, the `ExpertStore` budgets of
//! VRAM and host RAM, and the parts of the RAM limit that belong to the
//! Engram row cache and the step's pinned staging.
//!
//! The minimal runtime runs one row at a time and resolves each row's picks
//! synchronously. A store step is therefore one row: every layer keeps at
//! least one row's `top_k` slots in VRAM and [`RAM_SLOTS_PER_LAYER`] slots in
//! the RAM tier for experts that leave VRAM. The real model has three expert
//! layouts (`IQ1_S/IQ1_S/IQ1_S`, `IQ1_S/IQ1_S/IQ2_XXS` and
//! `IQ2_XXS/IQ2_XXS/IQ2_XXS`); the layout is built per layer from the file's
//! own tensor types and widths.
//!
//! `--ram` is one limit for the engine's memory. The plan puts what the
//! engine needs to run first (the executor's step buffers, the model's pinned
//! staging, the K/V kept in RAM and the prompt cache's floor and SSD
//! transit), then the RAM tier of experts' floor, then the Engram row cache
//! up to its explicit cap and the hole that is left, and gives the rest to
//! the RAM tier of experts, up to what its experts can use. The layout's
//! 4 KiB piece rounding is reserved in the same accounting, and the chosen
//! row cache never makes the plan exceed the limit.

use ares_gguf::Gguf;
use ares_gpu::{ExpertShape, FarExpert, MAX_BATCH};
use ares_io::ExpertMap;
use ares_runtime::expert_store::{LayerSpec, PIECE, ProfileKey, StoreConfig, ram_matrix_bytes};

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::load::LayoutPlan;
use crate::deepseek41::runtime::model::{DeepSeek41Options, OpenError};

/// Rows of one store step: the minimal runtime runs one row at a time.
pub const STEP_ROWS: u32 = 1;

/// Free VRAM slots kept per layer between rows.
pub const VRAM_RESERVE: usize = 0;

/// The fewest RAM slots a layer keeps in the tier in host memory.
pub const RAM_SLOTS_PER_LAYER: usize = 2;

/// Bytes of one piece of the RAM tier's layout (`ares_runtime::expert_store::PIECE`).
const LAYOUT_PIECE: u64 = PIECE as u64;

/// Bytes of the layout's page rounding.
const LAYOUT_PAGE: u64 = 4096;

/// The block size used for a file that cannot be probed (a synthetic test file
/// already unlinked after opening, or a path that is gone).
const FALLBACK_BLOCK: usize = 4096;

/// Host RAM the model must leave for users beside its own pinned staging,
/// the row cache and the RAM tier of experts. The executor needs its step
/// record, image stage and read-back buffers; a context kept partly in RAM
/// needs its K/V; the prompt cache keeps a floor and, with its level on SSD,
/// ordinary transit buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamReservations {
    /// Step record, image stage and read-back buffers of the executor.
    pub executor: u64,
    /// K/V and sequence state of the context kept in host RAM.
    pub sequence: u64,
    /// The prompt cache's floor in RAM (its checkpoint places and, with
    /// `--cache`, the pages state passes through).
    pub prompt_cache: u64,
    /// Ordinary memory the prompt cache's SSD level keeps for checkpoints in
    /// transit, outside the page-locked books but inside `--ram`.
    pub prompt_cache_transit: u64,
}

impl RamReservations {
    /// All reserved bytes, or `None` on overflow.
    pub fn total(&self) -> Option<u64> {
        self.executor
            .checked_add(self.sequence)?
            .checked_add(self.prompt_cache)?
            .checked_add(self.prompt_cache_transit)
    }
}

/// The inputs of the Engram row cache's share of `--ram`, before any memory
/// is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamShares {
    /// The `--ram` limit for the whole engine, or `None` when none is named.
    pub limit: Option<u64>,
    /// Pinned staging, Engram reader buffers and store tables outside the
    /// tier and the row cache.
    pub fixed_pinned: u64,
    /// What `--ram` must leave for the executor, K/V in RAM and prompt cache.
    pub reserved: RamReservations,
    /// The expert RAM tier's floor (at least [`RAM_SLOTS_PER_LAYER`] slots a
    /// layer plus its staging).
    pub tier_floor: u64,
    /// All the expert RAM tier can use when every expert could fit.
    pub tier_useful: u64,
    /// The most bytes the Engram row cache may use: the explicit cap.
    pub row_cache_requested: usize,
}

/// The split of `--ram` between the Engram row cache and the expert tier in
/// RAM, and the row cache's explicit cap and room for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamChoice {
    pub row_cache: usize,
    pub row_cache_requested: usize,
    /// Bytes `--ram` leaves for the row cache above the tier's floor and
    /// layout rounding; `None` without a limit.
    pub row_cache_room: Option<u64>,
    pub tier_bytes: u64,
    pub tier_reserved: u64,
    pub pinned: u64,
}

/// Splits a `--ram` left after the model's fixed pinned memory and the
/// reservations in `shares` between the Engram row cache and the expert RAM
/// tier. The row cache is sized with the real hole the limit leaves, never
/// above its explicit cap and never making the plan exceed the limit.
pub fn plan_ram(shares: RamShares) -> Result<RamChoice, OpenError> {
    let requested = u64::try_from(shares.row_cache_requested)
        .map_err(|_| OpenError::Choice("the Engram row cache does not fit in memory".into()))?;
    let tier_useful = shares.tier_useful.max(shares.tier_floor);
    match shares.limit {
        Some(limit) => {
            let reserved = shares
                .reserved
                .total()
                .ok_or_else(|| OpenError::Choice("the RAM reservations overflow 64 bits".into()))?;
            let committed = shares
                .fixed_pinned
                .checked_add(reserved)
                .ok_or_else(|| OpenError::Choice("the pinned RAM plan overflows 64 bits".into()))?;
            let avail = limit.checked_sub(committed).ok_or_else(|| {
                OpenError::Choice(format!(
                    "--ram {limit} bytes leaves no room for the Engram row cache and the expert \
                     tier: {committed} bytes come first ({} bytes of pinned staging and tables, \
                     {} bytes of executor buffers, {} bytes of K/V in RAM, {} bytes of \
                     prompt-cache floor and {} bytes of SSD transit)",
                    shares.fixed_pinned,
                    shares.reserved.executor,
                    shares.reserved.sequence,
                    shares.reserved.prompt_cache,
                    shares.reserved.prompt_cache_transit,
                ))
            })?;
            let max_overhead = layout_overhead_bound(avail);
            let need_min = shares
                .tier_floor
                .checked_add(max_overhead)
                .ok_or_else(|| OpenError::Choice("--ram needs overflow 64 bits".into()))?;
            if avail < need_min {
                return Err(OpenError::Choice(format!(
                    "--ram {limit} bytes leaves {avail} bytes for the Engram row cache and the \
                     expert tier after {committed} bytes committed first ({} bytes of pinned \
                     staging and tables, {} bytes of executor buffers, {} bytes of K/V in RAM, \
                     {} bytes of prompt-cache floor and {} bytes of SSD transit); the expert \
                     tier needs at least {} bytes for {RAM_SLOTS_PER_LAYER} slots a layer plus \
                     at most {max_overhead} bytes of layout rounding ({need_min} bytes), and the \
                     Engram row cache has no room",
                    shares.fixed_pinned,
                    shares.reserved.executor,
                    shares.reserved.sequence,
                    shares.reserved.prompt_cache,
                    shares.reserved.prompt_cache_transit,
                    shares.tier_floor,
                )));
            }
            let room = avail - need_min;
            let cache = requested.min(room);
            let tier_space = avail - cache;
            let overhead = layout_overhead_bound(tier_space);
            let tier = tier_space.saturating_sub(overhead).min(tier_useful);
            if tier < shares.tier_floor {
                return Err(OpenError::Choice(format!(
                    "--ram {limit} bytes leaves {tier} bytes for the RAM tier of experts after \
                     the {cache} bytes of row cache and layout rounding; {} bytes are needed for \
                     {RAM_SLOTS_PER_LAYER} slots a layer",
                    shares.tier_floor,
                )));
            }
            let tier_reserved = tier
                .checked_add(layout_overhead_bound(tier))
                .ok_or_else(|| OpenError::Choice("the RAM tier reservation overflows".into()))?;
            let pinned = shares
                .fixed_pinned
                .checked_add(cache)
                .and_then(|bytes| bytes.checked_add(tier_reserved))
                .ok_or_else(|| OpenError::Choice("the pinned RAM plan overflows 64 bits".into()))?;
            if pinned.saturating_add(reserved) > limit {
                return Err(OpenError::Choice(format!(
                    "the pinned RAM plan of {pinned} bytes plus {reserved} bytes reserved for \
                     the executor, K/V and prompt cache does not fit the --ram limit of {limit} \
                     bytes"
                )));
            }
            let cache = usize::try_from(cache).map_err(|_| {
                OpenError::Choice("the Engram row cache does not fit in memory".into())
            })?;
            Ok(RamChoice {
                row_cache: cache,
                row_cache_requested: shares.row_cache_requested,
                row_cache_room: Some(room),
                tier_bytes: tier,
                tier_reserved,
                pinned,
            })
        }
        None => {
            let tier = shares.tier_floor;
            let tier_reserved = tier
                .checked_add(layout_overhead_bound(tier))
                .ok_or_else(|| OpenError::Choice("the RAM tier reservation overflows".into()))?;
            let pinned = shares
                .fixed_pinned
                .checked_add(requested)
                .and_then(|bytes| bytes.checked_add(tier_reserved))
                .ok_or_else(|| OpenError::Choice("the pinned RAM plan overflows 64 bits".into()))?;
            Ok(RamChoice {
                row_cache: shares.row_cache_requested,
                row_cache_requested: shares.row_cache_requested,
                row_cache_room: None,
                tier_bytes: tier,
                tier_reserved,
                pinned,
            })
        }
    }
}

/// The slot layout and tier budgets of the routed experts of every layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// One spec per layer, in the order of the model's layers, all on device 0.
    pub layers: Vec<LayerSpec>,
    /// The expert shape of every layer, in the same order.
    pub shapes: Vec<ExpertShape>,
    /// The routed experts per layer.
    pub n_experts: usize,
    /// The experts a row picks (`top_k`).
    pub top_k: u32,
    /// Bytes of VRAM the expert slots may take.
    pub vram_bytes: u64,
    /// Bytes of the RAM tier the store may plan for expert slots.
    pub ram_tier_bytes: u64,
    /// An upper bound on the RAM tier's region after the layout's page rounding.
    pub ram_reserved_bytes: u64,
    /// Bytes of the Engram row cache after `--ram` is applied.
    pub row_cache: usize,
    /// The explicit cap the row cache was asked for before `--ram` clamped it.
    pub row_cache_requested: usize,
    /// Bytes `--ram` leaves for the row cache above the tier's floor and
    /// layout rounding; `None` without a limit.
    pub row_cache_room: Option<u64>,
    /// The `--ram` limit this plan was made for, if one was given.
    pub ram_limit: Option<u64>,
    /// Page-locked bytes of the step staging, Engram reader buffers and expert
    /// store tables that lie outside the RAM tier and the row cache.
    pub fixed_pinned: u64,
    /// The read block size of the model files the plan used.
    pub block: usize,
    /// What `--ram` had to leave for the executor, K/V in RAM and prompt
    /// cache before the row cache and the expert tier.
    pub reserved: RamReservations,
    /// The key of the expert usage profile for this model file and shape.
    pub profile_key: ProfileKey,
    /// Whether the model reads prompt chunks wider than one decode step
    /// ([`MAX_BATCH`] rows): the store plans VRAM transit slots and host
    /// staging slots for the many-row expert path, carved from the existing
    /// VRAM and RAM budgets. False for a decode-only model, which keeps every
    /// slot of its tiers.
    pub batch_prefill: bool,
}

/// The RAM limit the tiers plan against: an explicit `--ram` limit, or what
/// the machine has available (or its total when no live figure is known)
/// less the memory the engine leaves free for other programs.
fn resolve_ram_limit(ram: Option<u64>) -> Option<u64> {
    if ram.is_some() {
        return ram;
    }
    let machine = ares_runtime::Machine::system();
    let available = machine.available().or_else(ares_runtime::Meminfo::total);
    available.map(|available| available.saturating_sub(machine.headroom()))
}

impl Placement {
    /// Plans the tiers of `layout` with the budgets in `opts`, `fixed_pinned`
    /// bytes of pinned memory outside the tier and row cache, and the model
    /// file's read `block`.
    pub fn new(
        gguf: &Gguf,
        config: &Config,
        layout: &LayoutPlan,
        opts: &DeepSeek41Options,
        block: usize,
        fixed_pinned: u64,
    ) -> Result<Self, OpenError> {
        Self::new_with(gguf, config, layout, opts, block, fixed_pinned, RamReservations::default())
    }

    /// [`Placement::new`] with the `--ram` reservations the engine needs
    /// before the model's own fixed staging, row cache and expert tier.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with(
        gguf: &Gguf,
        config: &Config,
        layout: &LayoutPlan,
        opts: &DeepSeek41Options,
        block: usize,
        fixed_pinned: u64,
        reserved: RamReservations,
    ) -> Result<Self, OpenError> {
        let shapes: Vec<ExpertShape> =
            layout.layers.iter().map(|layer| layer.expert_shape).collect();
        let key = profile_key(gguf, config, &shapes);
        if let Some(profile) = &opts.profile
            && profile.key() != &key
        {
            return Err(OpenError::Choice(
                "the expert usage profile was made for another deepseek41 model file or shape"
                    .into(),
            ));
        }
        let row_cache = if config.engram.is_some() { opts.row_cache } else { 0 };
        Self::plan_with_batch(
            &shapes,
            config.experts.count,
            config.experts.used,
            opts.vram_bytes,
            opts.ram_bytes,
            row_cache,
            block,
            fixed_pinned,
            reserved,
            key,
            opts.max_rows > MAX_BATCH,
        )
    }

    /// Plans the tiers of `shapes` without a GGUF file, with the full `--ram`
    /// limit and no reservations outside the model.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        shapes: &[ExpertShape],
        n_experts: usize,
        used: usize,
        vram: Option<u64>,
        ram: Option<u64>,
        row_cache: u64,
        block: usize,
        fixed_pinned: u64,
        profile_key: ProfileKey,
    ) -> Result<Self, OpenError> {
        let requested = usize::try_from(row_cache)
            .map_err(|_| OpenError::Choice("the Engram row cache does not fit in memory".into()))?;
        Self::plan_with_batch(
            shapes,
            n_experts,
            used,
            vram,
            ram,
            requested,
            block,
            fixed_pinned,
            RamReservations::default(),
            profile_key,
            false,
        )
    }

    /// Plans the tiers of `shapes` with the `--ram` reservations outside the
    /// model and the explicit row-cache cap `row_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_with(
        shapes: &[ExpertShape],
        n_experts: usize,
        used: usize,
        vram: Option<u64>,
        ram: Option<u64>,
        row_cache: usize,
        block: usize,
        fixed_pinned: u64,
        reserved: RamReservations,
        profile_key: ProfileKey,
    ) -> Result<Self, OpenError> {
        Self::plan_with_batch(
            shapes,
            n_experts,
            used,
            vram,
            ram,
            row_cache,
            block,
            fixed_pinned,
            reserved,
            profile_key,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_with_batch(
        shapes: &[ExpertShape],
        n_experts: usize,
        used: usize,
        vram: Option<u64>,
        ram: Option<u64>,
        row_cache: usize,
        block: usize,
        fixed_pinned: u64,
        reserved: RamReservations,
        profile_key: ProfileKey,
        batch_prefill: bool,
    ) -> Result<Self, OpenError> {
        if shapes.is_empty() || n_experts == 0 || used == 0 || used > n_experts {
            return Err(OpenError::Choice(format!(
                "DeepSeek-V4.1 expert tiers need at least one layer of experts and 1..={n_experts} \
                 picks a row, got {} layers and {used} of {n_experts}",
                shapes.len()
            )));
        }
        let block = block.max(1);
        for (layer, shape) in shapes.iter().enumerate() {
            if shape.n_experts as usize != n_experts || shape.top_k as usize != used {
                return Err(OpenError::Choice(format!(
                    "layer {layer} has {} experts of {n_experts} and picks {} of {used}",
                    shape.n_experts, shape.top_k
                )));
            }
        }
        let mut specs = Vec::with_capacity(shapes.len());
        let mut slot_bytes = Vec::with_capacity(shapes.len());
        let mut total_slots_bytes = 0u64;
        for (layer, shape) in shapes.iter().enumerate() {
            let slot = shape.slot_bytes().ok_or_else(|| {
                OpenError::Choice(format!("layer {layer}: expert shape has no whole-block slot"))
            })?;
            let up = shape.up_offset().ok_or_else(|| {
                OpenError::Choice(format!("layer {layer}: expert shape has no up offset"))
            })?;
            let down = shape.down_offset().ok_or_else(|| {
                OpenError::Choice(format!("layer {layer}: expert shape has no down offset"))
            })?;
            specs.push(LayerSpec {
                device: 0,
                offsets: [0, up, down],
                slot_bytes: slot,
                drafter: false,
            });
            slot_bytes.push(slot);
            total_slots_bytes = total_slots_bytes
                .checked_add(slot.checked_mul(n_experts as u64).ok_or_else(|| {
                    OpenError::Choice(format!("layer {layer}: expert slot bytes overflow"))
                })?)
                .ok_or_else(|| OpenError::Choice("expert tiers overflow 64 bits".into()))?;
        }

        let sum_slot_bytes = slot_bytes.iter().try_fold(0u64, |sum, bytes| {
            sum.checked_add(*bytes)
                .ok_or_else(|| OpenError::Choice("expert slots overflow 64 bits".into()))
        })?;
        let required_vram = sum_slot_bytes
            .checked_mul(used as u64)
            .ok_or_else(|| OpenError::Choice("expert VRAM floor overflows".into()))?;
        let vram_bytes = vram.unwrap_or(total_slots_bytes);
        if vram_bytes < required_vram {
            return Err(OpenError::Choice(format!(
                "the VRAM budget of {vram_bytes} bytes does not hold the {used} expert slots each \
                 of the {} layers needs for one row ({required_vram} bytes)",
                shapes.len()
            )));
        }

        let mut min_ram = 0u64;
        let mut useful_ram = 0u64;
        for (layer, shape) in shapes.iter().enumerate() {
            let stride = ram_slot_stride(shape, block).ok_or_else(|| {
                OpenError::Choice(format!("layer {layer}: expert matrices overflow"))
            })?;
            min_ram = min_ram
                .checked_add(stride.checked_mul(RAM_SLOTS_PER_LAYER as u64).ok_or_else(|| {
                    OpenError::Choice(format!("layer {layer}: RAM slot bytes overflow"))
                })?)
                .ok_or_else(|| OpenError::Choice("RAM tier floor overflows".into()))?;
            useful_ram = useful_ram
                .checked_add(stride.checked_mul(n_experts as u64).ok_or_else(|| {
                    OpenError::Choice(format!("layer {layer}: RAM slot bytes overflow"))
                })?)
                .ok_or_else(|| OpenError::Choice("RAM tier need overflows".into()))?;
        }
        let staging = if batch_prefill { batch_staging_floor(shapes, block) } else { 0 };
        let min_ram = min_ram
            .checked_add(staging)
            .ok_or_else(|| OpenError::Choice("the RAM tier floor overflows 64 bits".into()))?;
        let useful_ram = useful_ram
            .checked_add(staging)
            .ok_or_else(|| OpenError::Choice("the RAM tier need overflows 64 bits".into()))?
            .max(min_ram);
        // Without --ram the engine's limit is what the machine has available
        // less its headroom: the RAM tier and row cache plan against that, not
        // against the tier's floor.
        let resolved_ram = resolve_ram_limit(ram);
        let choice = plan_ram(RamShares {
            limit: resolved_ram,
            fixed_pinned,
            reserved,
            tier_floor: min_ram,
            tier_useful: useful_ram,
            row_cache_requested: row_cache,
        })?;
        let ram_tier_bytes = choice.tier_bytes;
        let ram_reserved_bytes = choice.tier_reserved;
        let ram_limit = ram;
        let row_cache = choice.row_cache;
        let row_cache_requested = choice.row_cache_requested;
        let row_cache_room = choice.row_cache_room;
        let pinned = choice.pinned;
        if let Some(limit) = ram_limit
            && pinned > limit
        {
            return Err(OpenError::Choice(format!(
                "the pinned RAM plan of {pinned} bytes does not fit the --ram limit of {limit} bytes"
            )));
        }
        Ok(Self {
            layers: specs,
            shapes: shapes.to_vec(),
            n_experts,
            top_k: used as u32,
            vram_bytes,
            ram_tier_bytes,
            ram_reserved_bytes,
            row_cache,
            row_cache_requested,
            row_cache_room,
            ram_limit,
            fixed_pinned,
            block,
            reserved,
            profile_key,
            batch_prefill,
        })
    }

    /// The store's configuration for this plan: one row a step, `top_k` picks,
    /// no free VRAM slots between rows, and the planned tiers. A batch prefill
    /// model also gets a few transit slots in VRAM (twice a row's picks when
    /// the budget has room above the VRAM floor) and host staging slots
    /// (twice the reads one drive takes at once), both inside the existing
    /// budgets; a decode model gets neither and keeps every tier slot.
    pub fn store_config(&self) -> StoreConfig {
        let mut config =
            StoreConfig::new(STEP_ROWS, self.top_k, vec![self.vram_bytes], self.ram_tier_bytes);
        config.vram_reserve = VRAM_RESERVE;
        config.ram_piece = LAYOUT_PIECE;
        if self.batch_prefill {
            let max_slot = self.shapes.iter().filter_map(|shape| shape.slot_bytes()).max();
            let floor = Self::vram_floor_bytes(&self.shapes, self.top_k as usize).unwrap_or(0);
            let spare = self.vram_bytes.saturating_sub(floor);
            let wanted = (2 * self.top_k).max(2) as u64;
            let transit = match max_slot {
                Some(bytes) if bytes > 0 => (spare / bytes).min(wanted) as u32,
                _ => 0,
            };
            let stage_bytes =
                self.shapes.iter().filter_map(|shape| ram_slot_stride(shape, self.block)).max();
            let round: u64 =
                self.shapes.iter().filter_map(|shape| ram_slot_stride(shape, self.block)).sum();
            let room =
                self.ram_tier_bytes.saturating_sub(2 * round) / stage_bytes.unwrap_or(1).max(1);
            let staging = (batch_staging_slots() as u64).min(room).min(u32::MAX as u64) as u32;
            if transit >= 2 && staging >= 2 {
                config.transit_slots = vec![transit];
                config.staging_slots = staging;
            }
        }
        config
    }

    /// The pinned bytes the model reports for this plan: fixed staging and
    /// tables, the Engram row cache and the RAM tier's reserved region.
    pub fn pinned_ram(&self) -> u64 {
        self.fixed_pinned + self.row_cache as u64 + self.ram_reserved_bytes
    }

    /// Bytes of VRAM the expert slots of one row's picks need in every layer.
    pub fn vram_floor_bytes(shapes: &[ExpertShape], used: usize) -> Option<u64> {
        shapes.iter().try_fold(0u64, |sum, shape| {
            let slots = shape.slot_bytes()?.checked_mul(used as u64)?;
            sum.checked_add(slots)
        })
    }

    /// Bytes the RAM tier needs for its floors of two slots a layer at `block`.
    pub fn ram_floor_bytes(shapes: &[ExpertShape], block: usize) -> Option<u64> {
        let block = block.max(1);
        shapes.iter().try_fold(0u64, |sum, shape| {
            let stride = ram_slot_stride(shape, block)?;
            sum.checked_add(stride.checked_mul(RAM_SLOTS_PER_LAYER as u64)?)
        })
    }
}

/// Staging slots of the batch expert path: twice the reads one drive takes at
/// once ([`ares_io::Config`]'s default queue depth, three matrices an expert),
/// at least two so a read and the one behind it overlap.
fn batch_staging_slots() -> u32 {
    (2 * ares_io::Config::default().queue_depth.div_ceil(3)).max(2) as u32
}

/// Bytes of the RAM floor of the batch expert path's staging for `shapes`:
/// [`batch_staging_slots`] slots of the largest layer's RAM slot.
fn batch_staging_floor(shapes: &[ExpertShape], block: usize) -> u64 {
    let stage = shapes.iter().filter_map(|shape| ram_slot_stride(shape, block)).max().unwrap_or(0);
    (batch_staging_slots() as u64).saturating_mul(stage)
}

/// Bytes of one expert's slot in the RAM tier of `shape`, for reads in `block`
/// bytes: each matrix rounded to the blocks its read covers.
pub fn ram_slot_stride(shape: &ExpertShape, block: usize) -> Option<u64> {
    let gate = usize::try_from(shape.gate_bytes()?).ok()?;
    let down = usize::try_from(shape.down_bytes()?).ok()?;
    let block = block.max(1);
    [gate, gate, down]
        .into_iter()
        .try_fold(0u64, |sum, len| sum.checked_add(ram_matrix_bytes(len, block) as u64))
}

/// An upper bound on the alignment bytes `Layout::new` adds to a RAM tier of
/// `tier_bytes` bytes: at most one 4 KiB page per piece of the (at most
/// three) pools, plus a fixed piece for the zone's last bytes.
pub fn layout_overhead_bound(tier_bytes: u64) -> u64 {
    (4 + tier_bytes / LAYOUT_PIECE).saturating_mul(LAYOUT_PAGE)
}

/// Pinned bytes the expert store's tables take outside its tiers: the entry
/// ring and the per-layer tables of experts in RAM (`ares_cuda::FarExpert`).
pub fn store_pinned_control_bytes(n_layers: usize, n_experts: usize) -> u64 {
    let entry_ring = 4 * (1 << 16) as u64;
    let far_ring = FarExpert::BYTES * (1 << 12) as u64;
    let far_tables = n_layers as u64 * n_experts as u64 * FarExpert::BYTES;
    entry_ring + far_tables + far_ring
}

/// VRAM bytes the expert store's tables take beside its slot pools: the slot
/// tables of every layer and the per-expert records of experts in RAM.
pub fn store_vram_control_bytes(n_layers: usize, n_experts: usize) -> u64 {
    let table = 4 * n_layers as u64 * n_experts as u64;
    let far = n_layers as u64 * n_experts as u64 * FarExpert::BYTES;
    table + far
}

/// The read block size of the model's files: the largest block `Reader` will
/// use across the GGUF's parts, or `FALLBACK_BLOCK` when a part cannot be
/// probed (a synthetic test file already unlinked).
pub fn file_block(gguf: &Gguf) -> usize {
    let config = ares_io::Config::default();
    let mut block = 0u64;
    for part in 0..gguf.n_parts() {
        match ares_io::Reader::block_of(gguf.path(part as u16), &config) {
            Ok(bytes) => block = block.max(bytes),
            Err(_) => return FALLBACK_BLOCK,
        }
    }
    usize::try_from(block.max(1)).unwrap_or(FALLBACK_BLOCK)
}

/// The expert map of a `deepseek41` model: its three stacked expert tensors
/// per layer, in the order gate, up and down that [`LayerSpec::offsets`] uses.
pub fn expert_map(gguf: &Gguf, n_layer: usize) -> Result<ExpertMap, OpenError> {
    let mut layers = Vec::with_capacity(n_layer);
    for layer in 0..n_layer {
        layers.push(vec![
            format!("blk.{layer}.ffn_gate_exps.weight"),
            format!("blk.{layer}.ffn_up_exps.weight"),
            format!("blk.{layer}.ffn_down_exps.weight"),
        ]);
    }
    ExpertMap::new(gguf, &layers).map_err(|error| {
        OpenError::Choice(format!("the DeepSeek-V4.1 routed expert table: {error}"))
    })
}

/// Checks that the file's expert tensors of every layer hold the numbers of
/// experts and bytes per expert its shape says.
pub fn verify_expert_map(map: &ExpertMap, shapes: &[ExpertShape]) -> Result<(), OpenError> {
    if map.n_layers() < shapes.len() {
        return Err(OpenError::Choice(format!(
            "the expert table has {} layers for a model of {}",
            map.n_layers(),
            shapes.len()
        )));
    }
    for (layer, shape) in shapes.iter().enumerate() {
        if map.n_experts(layer) != Some(shape.n_experts as usize) {
            return Err(OpenError::Choice(format!(
                "layer {layer}: the file has {:?} experts, the configuration {}",
                map.n_experts(layer),
                shape.n_experts
            )));
        }
        let gate = shape.gate_bytes().ok_or_else(|| {
            OpenError::Choice(format!("layer {layer}: gate expert width has no whole blocks"))
        })?;
        let down = shape.down_bytes().ok_or_else(|| {
            OpenError::Choice(format!("layer {layer}: down expert width has no whole blocks"))
        })?;
        let ranges = map
            .ranges(layer, 0)
            .ok_or_else(|| OpenError::Choice(format!("layer {layer}: the file has no expert 0")))?;
        let lens: Vec<u64> = ranges.map(|range| range.len as u64).collect();
        if lens != [gate, gate, down] {
            return Err(OpenError::Choice(format!(
                "layer {layer}: expert matrices are {lens:?} bytes, the expert shape needs \
                 {gate}/{gate}/{down}"
            )));
        }
    }
    Ok(())
}

/// The key of the expert usage profile of a `deepseek41` model file: the
/// architecture tag, the expert geometry, the per-layer types and the sizes
/// and count of the file's tensors.
pub fn profile_key(gguf: &Gguf, config: &Config, shapes: &[ExpertShape]) -> ProfileKey {
    let mut identity = Vec::new();
    identity.extend_from_slice(b"deepseek41 experts 1\0");
    for word in [
        config.n_layer as u64,
        config.n_embd as u64,
        config.n_vocab as u64,
        config.n_ctx as u64,
        config.experts.count as u64,
        config.experts.used as u64,
        config.experts.ff as u64,
        gguf.n_parts() as u64,
        gguf.tensors().len() as u64,
    ] {
        identity.extend_from_slice(&word.to_le_bytes());
    }
    for shape in shapes {
        identity.extend_from_slice(
            format!(
                "{}:{}:{}:{}:{:?}:{:?};",
                shape.n_embd,
                shape.n_ff,
                shape.n_experts,
                shape.top_k,
                shape.gate_ty,
                shape.down_ty
            )
            .as_bytes(),
        );
    }
    let mut total = 0u64;
    for tensor in gguf.tensors() {
        total = total.wrapping_add(tensor.size);
    }
    identity.extend_from_slice(&total.to_le_bytes());
    ProfileKey::new(&identity, config.n_layer as u32, config.experts.count as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::load::plan_layout;
    use crate::deepseek41::runtime::test_support::small_gguf_file;
    use crate::deepseek41::weights::Weights;
    use ares_core::GgmlType;
    use ares_runtime::expert_store::{
        ExpertProfile, ExpertStore, FillOrder, FillPace, FillTier, HostRegion, StorePlan,
    };
    use ares_runtime::testing::HostSlots;
    use ares_weights::ExpertHeat;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempGguf {
        path: PathBuf,
    }

    impl TempGguf {
        fn new(n_layer: usize, with_engram: bool) -> (Gguf, Self) {
            let (gguf, path) = small_gguf_file(n_layer, with_engram);
            (gguf, Self { path })
        }
    }

    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
        ExpertShape { n_embd: 5120, n_ff: 2304, n_experts: 384, top_k: 6, gate_ty, down_ty }
    }

    fn real_shapes() -> Vec<ExpertShape> {
        let first = shape(GgmlType::IQ1_S, GgmlType::IQ1_S);
        let second = shape(GgmlType::IQ1_S, GgmlType::IQ2_XXS);
        let third = shape(GgmlType::IQ2_XXS, GgmlType::IQ2_XXS);
        let mut shapes = Vec::with_capacity(40);
        shapes.extend(std::iter::repeat_n(first, 20));
        shapes.extend(std::iter::repeat_n(second, 14));
        shapes.extend(std::iter::repeat_n(third, 6));
        shapes
    }

    fn test_key(shapes: &[ExpertShape]) -> ProfileKey {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut identity = format!("deepseek41 placement test {n}");
        for shape in shapes {
            identity.push_str(&format!(
                "{}:{}:{:?}:{:?};",
                shape.n_embd, shape.n_ff, shape.gate_ty, shape.down_ty
            ));
        }
        ProfileKey::new(identity.as_bytes(), 40, 384)
    }

    #[test]
    fn the_three_real_layer_types_have_the_expected_slot_sizes() {
        let shapes = [
            shape(GgmlType::IQ1_S, GgmlType::IQ1_S),
            shape(GgmlType::IQ1_S, GgmlType::IQ2_XXS),
            shape(GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        ];
        let want = [6_912_000u64, 7_649_280, 9_123_840];
        for (shape, want) in shapes.iter().zip(want) {
            shape.check().expect("the real layer type is supported");
            assert_eq!(shape.slot_bytes(), Some(want));
            assert_eq!(shape.expert_bytes(), Some(want));
        }
        let stride = ram_slot_stride(&shapes[0], 4096).unwrap();
        let gate = 2_304_000usize.next_multiple_of(4096) + 4096;
        assert_eq!(stride, 3 * gate as u64);
        assert!(stride > want[0]);
    }

    #[test]
    fn one_row_of_the_real_model_fits_a_small_vram_budget_and_reports_its_floor() {
        let shapes = real_shapes();
        assert_eq!(Placement::vram_floor_bytes(&shapes, 6), Some(1_800_437_760));
        let floor = Placement::ram_floor_bytes(&shapes, 4096).unwrap();
        let key = test_key(&shapes);
        let fixed = 1u64 << 30;
        let limit = fixed + floor + (1u64 << 30) + (16 << 20);
        let placement = Placement::plan(
            &shapes,
            384,
            6,
            Some(6u64 << 30),
            Some(limit),
            4u64 << 30,
            4096,
            fixed,
            key,
        )
        .unwrap();
        assert!(placement.vram_bytes >= 1_800_437_760);
        assert!(placement.row_cache < 4usize << 30, "the limit clamps the row cache");
        assert_eq!(placement.ram_limit, Some(limit));
        assert!(placement.ram_tier_bytes >= floor);
        assert!(placement.pinned_ram() <= limit, "{}", placement.pinned_ram());
        assert_eq!(
            placement.pinned_ram(),
            placement.fixed_pinned + placement.row_cache as u64 + placement.ram_reserved_bytes
        );
    }

    #[test]
    fn a_ram_limit_without_room_for_the_tier_floor_is_refused_by_name() {
        let shapes = real_shapes();
        let floor = Placement::ram_floor_bytes(&shapes, 4096).unwrap();
        let fixed = 1u64 << 30;
        let error = Placement::plan(
            &shapes,
            384,
            6,
            Some(6u64 << 30),
            Some(fixed + floor),
            1 << 20,
            4096,
            fixed,
            test_key(&shapes),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("--ram"), "{error}");
        assert!(error.contains("Engram row cache"), "{error}");
    }

    #[test]
    fn a_vram_budget_below_one_rows_picks_is_refused_by_name() {
        let shapes = real_shapes();
        let error =
            Placement::plan(&shapes, 384, 6, Some(1u64 << 30), None, 0, 4096, 0, test_key(&shapes))
                .unwrap_err()
                .to_string();
        assert!(error.contains("VRAM budget"), "{error}");
        assert!(error.contains("6 expert slots"), "{error}");
    }

    #[test]
    fn a_named_ram_limit_wins_over_the_machines_memory() {
        assert_eq!(resolve_ram_limit(Some(50 << 30)), Some(50 << 30));
        assert!(resolve_ram_limit(None).is_some());
    }

    #[test]
    fn the_default_plan_keeps_every_expert_in_vram_and_uses_the_machine_ram() {
        let shapes = real_shapes();
        let placement =
            Placement::plan(&shapes, 384, 6, None, None, 16 << 20, 4096, 0, test_key(&shapes))
                .unwrap();
        let all: u64 = shapes.iter().map(|s| s.slot_bytes().unwrap() * 384).sum();
        assert_eq!(placement.vram_bytes, all);
        assert_eq!(placement.ram_limit, None);
        assert_eq!(placement.row_cache, 16 << 20);
        assert!(
            placement.ram_tier_bytes >= Placement::ram_floor_bytes(&shapes, 4096).unwrap(),
            "the RAM tier uses the machine's memory, not only the floor"
        );
    }

    #[test]
    fn a_batch_prefill_placement_carves_transit_and_staging_from_its_budgets() {
        let (gguf, _keep) = TempGguf::new(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let shapes: Vec<ExpertShape> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let block = file_block(&gguf);
        let slot = shapes[0].slot_bytes().unwrap();
        let floor = Placement::vram_floor_bytes(&shapes, config.experts.used).unwrap();
        let opts = DeepSeek41Options {
            max_rows: MAX_BATCH + 1,
            vram_bytes: Some(floor + 6 * slot),
            ram_bytes: Some(32 << 20),
            row_cache: 0,
            ..Default::default()
        };
        let placement = Placement::new(&gguf, &config, &layout, &opts, block, 0).unwrap();
        assert!(placement.batch_prefill);
        let store = placement.store_config();
        assert_eq!(store.transit_slots.len(), 1);
        assert!(store.transit_slots[0] >= 2);
        assert!(store.staging_slots >= 2);
        let map = expert_map(&gguf, config.n_layer).unwrap();
        let reader = ares_io::Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let plan = StorePlan::new(store, &map, &reader, &placement.layers, None).unwrap();
        let (transit, staging) = plan.transit_slots(0);
        assert!(transit >= 2 && staging >= 2);
        assert!(plan.vram_bytes(0) <= placement.vram_bytes);
        assert!(plan.ram_bytes() as u64 <= placement.ram_reserved_bytes);
        assert!(placement.pinned_ram() <= opts.ram_bytes.unwrap());
    }

    #[test]
    fn the_small_model_layout_matches_its_expert_map_and_plans_a_store() {
        let (gguf, _keep) = TempGguf::new(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let shapes: Vec<ExpertShape> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let map = expert_map(&gguf, config.n_layer).unwrap();
        verify_expert_map(&map, &shapes).unwrap();
        assert_eq!(map.n_layers(), 4);
        let floor = Placement::vram_floor_bytes(&shapes, config.experts.used).unwrap();
        let opts = DeepSeek41Options {
            vram_bytes: Some(floor),
            ram_bytes: Some(16 << 20),
            row_cache: 1 << 20,
            ..Default::default()
        };
        let block = file_block(&gguf);
        let fixed = 1 << 20;
        let placement = Placement::new(&gguf, &config, &layout, &opts, block, fixed).unwrap();
        assert_eq!(placement.layers.len(), 4);
        for (spec, shape) in placement.layers.iter().zip(&shapes) {
            assert_eq!(spec.device, 0);
            assert_eq!(spec.offsets, [0, shape.up_offset().unwrap(), shape.down_offset().unwrap()]);
            assert_eq!(spec.slot_bytes, shape.slot_bytes().unwrap());
            assert!(!spec.drafter);
        }
        let reader = ares_io::Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let plan = StorePlan::new(placement.store_config(), &map, &reader, &placement.layers, None)
            .unwrap();
        assert_eq!(plan.n_layers(), 4);
        assert_eq!(plan.n_experts(), 4);
        for layer in 0..4 {
            assert_eq!(
                plan.slots(layer).0,
                config.experts.used,
                "layer {layer} keeps one row's picks in VRAM"
            );
            assert!(plan.slots(layer).1 >= RAM_SLOTS_PER_LAYER);
        }
        assert!(plan.vram_bytes(0) <= placement.vram_bytes);
        assert!(plan.ram_bytes() as u64 <= placement.ram_reserved_bytes);
        assert!(placement.pinned_ram() <= opts.ram_bytes.unwrap());
    }

    #[test]
    fn the_store_reads_picks_from_the_file_into_a_slot_and_writes_its_table() {
        let (gguf, _keep) = TempGguf::new(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let shapes: Vec<ExpertShape> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let map = expert_map(&gguf, config.n_layer).unwrap();
        let floor = Placement::vram_floor_bytes(&shapes, config.experts.used).unwrap();
        let opts = DeepSeek41Options {
            vram_bytes: Some(floor),
            ram_bytes: Some(16 << 20),
            row_cache: 0,
            ..Default::default()
        };
        let block = file_block(&gguf);
        let placement = Placement::new(&gguf, &config, &layout, &opts, block, 1 << 20).unwrap();
        let reader = ares_io::Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let plan = StorePlan::new(placement.store_config(), &map, &reader, &placement.layers, None)
            .unwrap();
        let device =
            HostSlots::new(&plan.device_pools(0), plan.n_layers(), plan.n_experts() as u32);
        let region = HostRegion::unpinned(plan.ram_bytes(), plan.block());
        let mut store = ExpertStore::new(plan, map, reader, vec![device], region).unwrap();
        store.begin_step().unwrap();
        let picks = [0u32, 3];
        store.routed(0, &picks).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            store.poll().unwrap();
            store.device_mut(0).run(usize::MAX);
            if picks.iter().all(|&expert| store.in_vram(0, expert)) {
                break;
            }
            assert!(Instant::now() < deadline, "the store did not bring the picks");
            std::thread::sleep(Duration::from_micros(100));
        }
        for &expert in &picks {
            assert!(store.device(0).entry(0, expert) >= 0, "expert {expert} has a table entry");
        }
        assert!(store.stats().demand_reads >= 1, "the picks came from the file");
        assert!(store.stats().uploads >= 2);
        store.end_step().unwrap();
    }

    #[test]
    fn a_profile_key_names_the_architecture_and_named_profile_is_accepted() {
        let (gguf, _keep) = TempGguf::new(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let shapes: Vec<ExpertShape> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let key = profile_key(&gguf, &config, &shapes);
        assert_eq!(key.layers, 4);
        assert_eq!(key.experts, 4);
        let mut profile = ExpertProfile::new(key);
        for layer in 0..4 {
            for (i, heat) in profile.layer_mut(layer).iter_mut().enumerate() {
                *heat = (layer + i) as f32;
            }
        }
        let opts = DeepSeek41Options { profile: Some(profile), ..Default::default() };
        let placement =
            Placement::new(&gguf, &config, &layout, &opts, file_block(&gguf), 0).unwrap();
        assert_eq!(placement.profile_key, key);
    }

    #[test]
    fn a_profile_steers_the_vram_and_ram_slots_and_the_fill_order() {
        let (gguf, _keep) = TempGguf::new(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        drop(weights);
        let shapes: Vec<ExpertShape> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let key = profile_key(&gguf, &config, &shapes);
        // Layer 0 routes to its two floor experts almost always; the other
        // layers route flatly.
        let mut profile = ExpertProfile::new(key);
        profile.layer_mut(0).fill(1.0);
        profile.layer_mut(0)[0] = 1000.0;
        profile.layer_mut(0)[1] = 1000.0;
        for layer in 1..4 {
            profile.layer_mut(layer).fill(1.0);
        }

        let slot = shapes[0].slot_bytes().unwrap();
        let floor = Placement::vram_floor_bytes(&shapes, config.experts.used).unwrap();
        let vram = floor + 4 * slot;
        let block = file_block(&gguf);
        let stride = ram_slot_stride(&shapes[0], block).unwrap();
        let ram_limit = 11 * stride + (16 << 10);
        let placement = Placement::plan(
            &shapes,
            4,
            config.experts.used,
            Some(vram),
            Some(ram_limit),
            0,
            block,
            0,
            key,
        )
        .unwrap();
        assert!(placement.ram_tier_bytes >= 8 * stride, "{}", placement.ram_tier_bytes);
        let map = expert_map(&gguf, config.n_layer).unwrap();
        let reader = ares_io::Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let plan_with = |selected: Option<&ExpertProfile>| {
            let heat = selected.map(|profile| {
                let mut heat = ExpertHeat::new(4, 4, StoreConfig::HEAT_DECAY);
                for layer in 0..4 {
                    heat.layer_mut(layer).copy_from_slice(profile.layer(layer));
                }
                heat
            });
            StorePlan::new(
                placement.store_config(),
                &map,
                &reader,
                &placement.layers,
                heat.as_ref(),
            )
            .unwrap()
        };
        let profiled = plan_with(Some(&profile));
        let flat = plan_with(None);
        let vram_slots = |plan: &StorePlan| (0..4).map(|l| plan.slots(l).0).collect::<Vec<_>>();
        let ram_slots = |plan: &StorePlan| (0..4).map(|l| plan.slots(l).1).collect::<Vec<_>>();
        assert_eq!(vram_slots(&profiled).iter().sum::<usize>(), 12);
        assert_eq!(vram_slots(&flat), [3, 3, 3, 3]);
        assert_ne!(vram_slots(&profiled), vram_slots(&flat));
        assert!(
            profiled.slots(0).0 < flat.slots(0).0,
            "the peaked layer gives up VRAM slots: {:?}",
            vram_slots(&profiled)
        );
        assert!(
            ram_slots(&profiled).iter().all(|&slots| slots >= RAM_SLOTS_PER_LAYER),
            "every layer keeps its RAM floor: {:?}",
            ram_slots(&profiled)
        );
        assert_eq!(
            ram_slots(&profiled).iter().sum::<usize>(),
            ram_slots(&flat).iter().sum::<usize>()
        );

        let pools = profiled.device_pools(0);
        let device = HostSlots::new(&pools, profiled.n_layers(), profiled.n_experts() as u32);
        let region = HostRegion::unpinned(profiled.ram_bytes(), profiled.block());
        let mut store = ExpertStore::new(profiled, map, reader, vec![device], region).unwrap();
        for layer in 0..4 {
            store.set_heat(layer, profile.layer(layer));
        }
        assert_eq!(store.heat().layer(0)[0], 1000.0);
        let mut fill = store.plan_fill(&[0, 1, 2, 3], FillOrder::Heat);
        let todo = fill.todo();
        assert!(
            todo.iter().any(|(layer, expert, tier)| {
                *layer == 0 && *expert == 0 && *tier == FillTier::Vram
            }),
            "the hot expert comes into VRAM"
        );
        assert!(
            todo.iter().any(|(layer, expert, tier)| {
                *layer == 0 && *expert == 1 && *tier == FillTier::Vram
            }),
            "both hot experts come into VRAM"
        );
        assert!(
            todo.iter().any(|(layer, _expert, tier)| *layer == 0 && *tier == FillTier::Ram),
            "the next experts of the layer go to the RAM tier"
        );
        let mut seen_ram = false;
        for (_, _, tier) in &todo {
            if *tier == FillTier::Ram {
                seen_ram = true;
            } else {
                assert!(!seen_ram, "VRAM slots are filled before the RAM tier");
            }
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            store.advance_fill(&mut fill, FillPace::START).unwrap();
            store.device_mut(0).run(usize::MAX);
            store.poll().unwrap();
            if fill.is_done() && store.is_quiet() {
                break;
            }
            assert!(Instant::now() < deadline, "the fill did not finish");
            std::thread::sleep(Duration::from_micros(100));
        }
        assert!(store.in_vram(0, 0) && store.in_vram(0, 1));
        assert!(store.in_ram(0, 2) && store.in_ram(0, 3));
        assert_eq!(store.held(0), (2, 2));
    }

    #[test]
    fn row_cache_is_sized_from_the_ram_hole_after_reserved_memory() {
        let limit = 50u64 << 30;
        let fixed = 200u64 << 20;
        let reserved = RamReservations {
            executor: 64 << 20,
            sequence: 170 << 20,
            prompt_cache: 12 << 20,
            prompt_cache_transit: 4 << 20,
        };
        let tier_floor = 600u64 << 20;
        let tier_useful = 80u64 << 30;
        let requested = 2usize << 30;
        let choice = plan_ram(RamShares {
            limit: Some(limit),
            fixed_pinned: fixed,
            reserved,
            tier_floor,
            tier_useful,
            row_cache_requested: requested,
        })
        .unwrap();
        let reserved_total = reserved.total().unwrap();
        let avail = limit - fixed - reserved_total;
        let room = avail - tier_floor - layout_overhead_bound(avail);
        let tier_space = avail - requested as u64;
        let tier = tier_space.saturating_sub(layout_overhead_bound(tier_space)).min(tier_useful);
        assert_eq!(choice.row_cache, requested);
        assert_eq!(choice.row_cache_requested, requested);
        assert_eq!(choice.row_cache_room, Some(room));
        assert_eq!(choice.tier_bytes, tier);
        assert_eq!(choice.tier_reserved, tier + layout_overhead_bound(tier));
        assert_eq!(choice.pinned, fixed + requested as u64 + choice.tier_reserved);
        assert!(choice.pinned + reserved_total <= limit);
        assert!(choice.tier_bytes >= tier_floor);
    }

    #[test]
    fn row_cache_is_cut_to_the_hole_and_never_exceeds_ram() {
        let limit = 2u64 << 30;
        let fixed = 128u64 << 20;
        let reserved = RamReservations {
            executor: 32 << 20,
            sequence: 170 << 20,
            prompt_cache: 10 << 20,
            prompt_cache_transit: 2 << 20,
        };
        let tier_floor = 500u64 << 20;
        let choice = plan_ram(RamShares {
            limit: Some(limit),
            fixed_pinned: fixed,
            reserved,
            tier_floor,
            tier_useful: 10u64 << 30,
            row_cache_requested: 2 << 30,
        })
        .unwrap();
        let reserved_total = reserved.total().unwrap();
        let avail = limit - fixed - reserved_total;
        let room = avail - tier_floor - layout_overhead_bound(avail);
        assert!(room < 2u64 << 30);
        assert_eq!(choice.row_cache, room as usize);
        assert_eq!(choice.row_cache_room, Some(room));
        assert!(choice.row_cache < choice.row_cache_requested);
        let tier_space = avail - choice.row_cache as u64;
        assert_eq!(
            choice.tier_bytes,
            tier_space.saturating_sub(layout_overhead_bound(tier_space)).min(10 << 30)
        );
        assert!(choice.pinned + reserved_total <= limit);
        assert!(choice.tier_bytes >= tier_floor);
    }

    #[test]
    fn zero_row_cache_request_keeps_room_for_the_tier() {
        let fixed = 128u64 << 20;
        let reserved = RamReservations { executor: 32 << 20, ..Default::default() };
        let tier_floor = 500u64 << 20;
        let tier_useful = 4u64 << 30;
        let limit = fixed + reserved.total().unwrap() + tier_floor + (2u64 << 30);
        let choice = plan_ram(RamShares {
            limit: Some(limit),
            fixed_pinned: fixed,
            reserved,
            tier_floor,
            tier_useful,
            row_cache_requested: 0,
        })
        .unwrap();
        assert_eq!(choice.row_cache, 0);
        assert_eq!(
            choice.row_cache_room,
            Some(
                limit
                    - fixed
                    - reserved.total().unwrap()
                    - tier_floor
                    - layout_overhead_bound(limit - fixed - reserved.total().unwrap())
            )
        );
        assert!(choice.tier_bytes >= tier_floor);
        assert!(choice.pinned + reserved.total().unwrap() <= limit);
    }

    #[test]
    fn without_ram_the_row_cache_keeps_its_cap_and_the_tier_its_floor() {
        let fixed = 100u64 << 20;
        let requested = 1usize << 30;
        let choice = plan_ram(RamShares {
            limit: None,
            fixed_pinned: fixed,
            reserved: RamReservations { executor: 32 << 20, ..Default::default() },
            tier_floor: 400u64 << 20,
            tier_useful: 40u64 << 30,
            row_cache_requested: requested,
        })
        .unwrap();
        assert_eq!(choice.row_cache, requested);
        assert_eq!(choice.row_cache_room, None);
        assert_eq!(choice.tier_bytes, 400u64 << 20);
        assert_eq!(choice.pinned, fixed + requested as u64 + choice.tier_reserved);
    }

    #[test]
    fn a_fifty_gib_ram_limit_keeps_the_tier_above_32_gib() {
        let shapes = real_shapes();
        let floor = Placement::ram_floor_bytes(&shapes, 4096).unwrap();
        let limit = 50u64 << 30;
        let fixed = 512u64 << 20;
        let reserved = RamReservations {
            executor: 64 << 20,
            sequence: 170 << 20,
            prompt_cache: 64 << 20,
            prompt_cache_transit: 16 << 20,
        };
        let placement = Placement::plan_with(
            &shapes,
            384,
            6,
            Some(12u64 << 30),
            Some(limit),
            1usize << 30,
            4096,
            fixed,
            reserved,
            test_key(&shapes),
        )
        .unwrap();
        assert_eq!(placement.ram_limit, Some(limit));
        assert_eq!(placement.row_cache, 1usize << 30);
        assert!(placement.ram_tier_bytes > 32u64 << 30, "{}", placement.ram_tier_bytes);
        assert!(placement.ram_tier_bytes >= floor);
        assert!(placement.pinned_ram() + reserved.total().unwrap() <= limit);
    }

    #[test]
    fn a_ram_limit_below_the_reserved_shares_is_refused_by_name() {
        let fixed = 100u64 << 20;
        let reserved = RamReservations {
            executor: 32 << 20,
            sequence: 170 << 20,
            prompt_cache: 10 << 20,
            prompt_cache_transit: 2 << 20,
        };
        let committed = fixed + reserved.total().unwrap();
        let error = plan_ram(RamShares {
            limit: Some(committed - 1),
            fixed_pinned: fixed,
            reserved,
            tier_floor: 400 << 20,
            tier_useful: 4 << 30,
            row_cache_requested: 1 << 30,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("--ram"), "{error}");
        assert!(error.contains("Engram row cache"), "{error}");
        assert!(error.contains("executor buffers"), "{error}");
        assert!(error.contains("K/V in RAM"), "{error}");
        assert!(error.contains("prompt-cache floor"), "{error}");
        assert!(error.contains("SSD transit"), "{error}");
        assert!(error.contains("pinned staging"), "{error}");
    }

    #[test]
    fn a_ram_limit_without_the_tier_floor_and_cache_room_is_refused_by_name() {
        let fixed = 100u64 << 20;
        let reserved = RamReservations { executor: 32 << 20, ..Default::default() };
        let tier_floor = 400u64 << 20;
        let limit = fixed + reserved.total().unwrap() + tier_floor;
        let error = plan_ram(RamShares {
            limit: Some(limit),
            fixed_pinned: fixed,
            reserved,
            tier_floor,
            tier_useful: 4 << 30,
            row_cache_requested: 1 << 30,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("--ram"), "{error}");
        assert!(error.contains("Engram row cache has no room"), "{error}");
        assert!(error.contains("executor buffers"), "{error}");
    }

    #[test]
    fn an_overflowing_reservation_or_cache_cap_is_refused() {
        let error = plan_ram(RamShares {
            limit: Some(u64::MAX),
            fixed_pinned: 1,
            reserved: RamReservations { executor: u64::MAX, sequence: 1, ..Default::default() },
            tier_floor: 1,
            tier_useful: 1,
            row_cache_requested: 0,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("reservations overflow"), "{error}");
        let error = plan_ram(RamShares {
            limit: None,
            fixed_pinned: 1,
            reserved: RamReservations::default(),
            tier_floor: 1,
            tier_useful: 1,
            row_cache_requested: usize::MAX,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("overflows"), "{error}");
    }
}
