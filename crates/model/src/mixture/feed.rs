//! The expert store as the parts of a model use it: how it is laid out for a
//! placement, how the slots of a device are made, and how the route records
//! the parts' routers leave are handed to it.
//!
//! The store is owned by one thread at a time. [`Session`](super::Session)
//! drives it from its own thread; the runtime's device threads of
//! [`Qwen4Exp`](super::Qwen4Exp) share it behind a lock that none of them
//! waits for in a step.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::{GgmlType, Ledger};
use ares_cuda::{
    Device, ExpertKernels, ExpertShape, InRamPrice, MAX_BATCH, PredictedList, RouteGroup,
    RouteRecord, WeightRange,
};
use ares_gguf::Gguf;
use ares_io::{ExpertMap, ExpertSpan, FileId, Reader};
use ares_runtime::expert_store::cpu::{CpuPool, Placement as CpuPlacement, Topology};
use ares_runtime::expert_store::{
    CudaSlots, ExpertStore, FillOrder, FillPace, HostRegion, LayerSpec, Serve, StoreConfig,
    StorePlan,
};
use ares_weights::{Lookahead, LookaheadRule};

use super::Error;
use super::board::Board;
use super::misses::WideStats;
use super::options::InRam;
use super::part::ExpertAt;
use super::placement::Placement;
use super::prune::{PruneMask, PruneStats};
use super::usage::START_STALL;
use crate::qwen4exp::Config;
use crate::qwen4exp::weights::{Moe, MtpWeights, Weights};

/// Where the experts' tensors are in the file, for a store with `per_layer`
/// entries for each layer of the model. With `draft`, the experts of the
/// model's MTP block are the store's layer 0, in a file of their own that
/// the reader opens behind the model's parts ([`reader`]).
pub(super) fn expert_map(
    gguf: &Gguf,
    c: &Config,
    per_layer: usize,
    mtp: Option<&MtpExperts<'_>>,
) -> Result<ExpertMap, Error> {
    let patterns = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
    let mut map = if per_layer > 1 {
        let names: Vec<Vec<String>> = (0..c.n_layer * per_layer)
            .map(|at| {
                patterns.iter().map(|p| format!("blk.{}.{p}.weight", at / per_layer)).collect()
            })
            .collect();
        ExpertMap::new(gguf, &names)?
    } else {
        ExpertMap::discover(gguf, &patterns)?
    };
    if let Some(mtp) = mtp {
        let places = mtp
            .weights
            .expert_places(mtp.gguf)
            .ok_or_else(|| Error::invalid("the mtp block's experts are not in its file"))?;
        let spans = places.map(|p| ExpertSpan {
            file: FileId(gguf.n_parts() as u16 + p.part),
            base: p.base,
            stride: p.stride,
            len: p.len,
        });
        map.insert_first(c.experts().count, &spans);
    }
    Ok(map)
}

/// The reader of the model's parts and, behind them, of the parts of the
/// file of its MTP block.
pub(super) fn reader(gguf: &Gguf, mtp: Option<&Gguf>) -> Result<Reader, Error> {
    let config = ares_io::Config::default();
    let Some(mtp) = mtp else {
        return Ok(Reader::open_gguf(gguf, config)?);
    };
    let paths: Vec<&std::path::Path> = (0..gguf.n_parts())
        .map(|part| gguf.path(part as u16))
        .chain((0..mtp.n_parts()).map(|part| mtp.path(part as u16)))
        .collect();
    Ok(Reader::open(&paths, config)?)
}

/// The MTP block of a model as the store sees it.
#[derive(Clone, Copy, Debug)]
pub(super) struct MtpExperts<'a> {
    pub gguf: &'a Gguf,
    pub weights: &'a MtpWeights<'a>,
    /// The device that runs the block: the one with the output head.
    pub device: usize,
}

/// How the experts of a model are laid out for the store: where each layer's
/// matrices are in the file and in a slot, and which device runs which layer.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// One entry per layer of the store: a layer once per device that owns
    /// experts of it.
    pub specs: Vec<LayerSpec>,
    pub shapes: Vec<ExpertShape>,
    /// Entries of the store per layer of the model: 1, or the number of
    /// devices when they share every layer.
    pub per_layer: usize,
    /// The bytes of the experts a device would hold if it held its share of
    /// them all.
    pub expert_bytes: u64,
    /// The store's layers in front of the model's: 1 with an MTP block, whose
    /// experts are layer 0 (a step routes it before any layer of the model),
    /// 0 without.
    pub base: usize,
    /// The device of the MTP block and the bytes of all its experts, a layer
    /// of the tiers there.
    pub mtp: Option<(usize, u64)>,
}

impl Layout {
    /// The layout of the experts of `placement`, and where their tensors are
    /// in the file.
    pub(super) fn new(
        gguf: &Gguf,
        c: &Config,
        w: &Weights<'_>,
        placement: &Placement,
        mtp: Option<&MtpExperts<'_>>,
    ) -> Result<(Self, ExpertMap), Error> {
        let per_layer = if placement.tensor.is_some() { placement.devices.len() } else { 1 };
        let store_layers = c.n_layer * per_layer;
        let map = expert_map(gguf, c, per_layer, mtp)?;
        let base = usize::from(mtp.is_some());
        let mut specs = Vec::with_capacity(base + store_layers);
        let mut shapes = Vec::with_capacity(base + store_layers);
        let mut expert_bytes = 0u64;
        let shape_of = |moe: &Moe<'_>| ExpertShape {
            n_embd: c.n_embd as u32,
            n_ff: c.experts().ff as u32,
            n_experts: c.experts().count as u32,
            top_k: c.experts().used as u32,
            gate_ty: moe.gate.ty(),
            down_ty: moe.down.ty(),
        };
        let spec_of = |shape: &ExpertShape, device: usize, what: &str, drafter: bool| {
            let geometry = || Error::invalid(format!("{what}: the experts do not fit a slot"));
            Ok::<_, Error>(LayerSpec {
                device,
                offsets: [
                    0,
                    shape.up_offset().ok_or_else(geometry)?,
                    shape.down_offset().ok_or_else(geometry)?,
                ],
                slot_bytes: shape.slot_bytes().ok_or_else(geometry)?,
                drafter,
            })
        };
        let mut mtp_bytes = None;
        if let Some(mtp) = mtp {
            // The MTP block's experts are a layer of the tiers like the model's, by their
            // heat; a link leaves out what VRAM does not hold (a link that waited for an
            // expert would cost what a token costs).
            let shape = shape_of(mtp.weights.layer.moe());
            let spec = spec_of(&shape, mtp.device, "the mtp block", true)?;
            mtp_bytes = Some((mtp.device, spec.slot_bytes * c.experts().count as u64));
            specs.push(spec);
            shapes.push(shape);
        }
        for at in 0..store_layers {
            let layer = at / per_layer;
            let shape = shape_of(w.layers[layer].moe());
            let device = if per_layer > 1 {
                at % per_layer
            } else {
                placement
                    .device_of(layer)
                    .ok_or_else(|| Error::invalid(format!("layer {layer} is on no device")))?
            };
            let spec = spec_of(&shape, device, &format!("layer {layer}"), false)?;
            expert_bytes += spec.slot_bytes * c.experts().count as u64 / per_layer as u64;
            specs.push(spec);
            shapes.push(shape);
        }
        Ok((Self { specs, shapes, per_layer, expert_bytes, base, mtp: mtp_bytes }, map))
    }

    /// The bytes of the MTP block's experts on `device`: all of them on the
    /// device that runs the block, none elsewhere (the most its slots can be).
    pub(super) fn mtp_bytes(&self, device: usize) -> u64 {
        self.mtp.filter(|(on, _)| *on == device).map_or(0, |(_, bytes)| bytes)
    }

    /// The bytes for slots in VRAM of each device of `placement` whose room for slots is
    /// `room`: its experts and a 64th more (the MTP block's too, on its device), or its room
    /// where that is less. What the store plans its tiers with ([`Layout::ram_wanted`]).
    pub(super) fn slot_vram(&self, placement: &Placement, room: &[u64]) -> Vec<u64> {
        (0..placement.n_devices())
            .map(|d| {
                let own = self.mtp_bytes(d)
                    + if placement.tensor.is_some() {
                        self.expert_bytes
                    } else {
                        placement.devices[d].experts
                    };
                room.get(d).copied().unwrap_or(0).min(own + (own >> 6))
            })
            .collect()
    }

    /// The most bytes a tier in host memory can use: one slot per expert that
    /// has none in VRAM is all it ever holds, and a slot is the expert and a
    /// few blocks of the file.
    pub(super) fn ram_wanted(&self, vram_bytes: u64) -> u64 {
        let all = self.expert_bytes + self.mtp.map_or(0, |(_, bytes)| bytes);
        (all + (all >> 4)).saturating_sub(vram_bytes).max(64 << 20)
    }

    /// The store layer of layer `layer` on device `part`.
    pub(super) fn store_layer(&self, part: usize, layer: usize) -> usize {
        self.base + if self.per_layer > 1 { layer * self.per_layer + part } else { layer }
    }

    /// The store's layers of the model, without the MTP block's.
    pub(super) fn model_layers(&self) -> std::ops::Range<usize> {
        self.base..self.specs.len()
    }
}

/// Gives `config` the transit slots of every device and the staging slots in host memory
/// for the experts that wide steps miss (`ares_runtime::expert_store`'s transit), from what
/// the budgets of the tiers leave outside them. `slots` sets the transit slots of every
/// device instead (0: none, and the misses go into the tier's slots).
///
/// Transit comes out of a device's budget for slots, which is cut to the bytes of the
/// experts the device owns and a 64th where it has more room. Where `room[d]` (all that
/// device `d` can give the store) is above the budget, the budget grows by the transit's
/// bytes as far as the room goes: a device with room for a slot for every expert keeps it
/// beside transit (with transit taken from such a budget, a split by layers held a slot
/// fewer than its experts in every layer).
///
/// - A device's transit holds half of the experts of a layer that the device computes and
///   that have no slot in VRAM, so that two rounds bring a layer's misses: one batch is
///   computed while the next is uploaded. At least two rows' picks, at most an eighth of
///   the device's bytes for slots.
/// - Staging holds twice the experts of a layer that are in no tier (the reads of a layer,
///   and those read ahead for the next), at least twice what the drives take at once, at
///   most an eighth of the bytes of the RAM tier.
pub(super) fn plan_transit(
    config: &mut StoreConfig,
    layout: &Layout,
    reader: &Reader,
    slots: Option<u32>,
    room: &[u64],
) {
    // The MTP block's experts are a layer of the tiers beside the model's.
    let mtp = layout.mtp.map_or(0, |(_, bytes)| bytes);
    let all = (layout.expert_bytes + mtp).max(1) as f64;
    let vram = config.vram_bytes.iter().sum::<u64>();
    let outside_vram = (1.0 - vram as f64 / all).clamp(0.0, 1.0);
    let in_no_tier = (1.0 - (vram as f64 + config.ram_bytes as f64) / all).clamp(0.0, 1.0);
    let n_experts = f64::from(layout.shapes[0].n_experts);
    // A slot of transit or staging takes an expert of a layer that can miss: the MTP block's
    // links leave out what they lack (and its experts are larger in Unsloth's Q8_0 file, 5 MiB
    // against 1.4), so they size neither.
    let stride_of = |device: Option<usize>| {
        layout
            .specs
            .iter()
            .filter(|spec| !spec.drafter && device.is_none_or(|d| spec.device == d))
            .map(|spec| spec.slot_bytes)
            .max()
            .unwrap_or(0)
    };
    let stride = stride_of(None).max(1);
    let floor = 2 * config.top_k;
    // What the tiers must keep: the slots a decode step needs in every layer, or where the
    // CPU computes what VRAM cannot take, a row's.
    let tier_floor = config.vram_floor() as u64;
    config.transit_slots = config
        .vram_bytes
        .iter()
        .enumerate()
        .map(|(device, bytes)| {
            let kept: u64 = layout
                .specs
                .iter()
                .filter(|spec| spec.device == device)
                .map(|spec| spec.slot_bytes * tier_floor)
                .sum();
            let most = (bytes / 8).min(bytes.saturating_sub(kept)) / stride_of(Some(device)).max(1);
            let most = most.min(u64::from(u32::MAX)) as u32;
            let wanted = (n_experts / layout.per_layer as f64 * outside_vram / 2.0).ceil() as u32;
            let slots = slots.unwrap_or(wanted.max(floor)).min(most);
            if slots < 2 { 0 } else { slots }
        })
        .collect();
    // A slot of staging is an expert and a few blocks of the file.
    let stage = stride + (stride >> 4);
    let kept = 2 * layout.specs.len() as u64 * stage;
    let most = (config.ram_bytes / 8).min(config.ram_bytes.saturating_sub(kept)) / stage;
    let most = most.min(u64::from(u32::MAX)) as u32;
    let at_once =
        (ares_io::Config::default().queue_depth * reader.drives().len().max(1)).div_ceil(3) as u32;
    let wanted = (2.0 * n_experts * in_no_tier).ceil() as u32;
    let staging = wanted.max(2 * at_once).min(most);
    config.staging_slots = if staging < 2 { 0 } else { staging };
    if config.staging_slots == 0 || slots == Some(0) {
        config.transit_slots.clear();
        config.staging_slots = 0;
    }
    for (device, budget) in config.vram_bytes.iter_mut().enumerate() {
        let transit = u64::from(config.transit_slots.get(device).copied().unwrap_or(0));
        let room = room.get(device).copied().unwrap_or(0);
        if transit > 0 && room > *budget {
            *budget = (*budget + transit * stride_of(Some(device))).min(room);
        }
    }
}

/// The slots of one device: its pools and tables, and the host shares that
/// let the CPU compute what a layer misses, reserved in the device's ledger
/// and in `pinned`; `devices` are the model's, which may write into the
/// pools' memory while it is lent.
#[allow(clippy::too_many_arguments)]
pub(super) fn device_slots(
    device: &Device,
    devices: &[Device],
    ledger: &mut Ledger,
    pinned: &mut Ledger,
    pools: &[(u64, u32)],
    layout: &Layout,
    serve: Serve,
    rows: u32,
) -> Result<CudaSlots, Error> {
    let mut slots = CudaSlots::new(
        device,
        devices,
        ledger,
        pinned,
        pools,
        layout.shapes.len(),
        layout.shapes[0].n_experts,
    )?;
    if serve != Serve::Stream {
        slots.add_host_shares(ledger, pinned, layout.shapes[0].host_share_bytes(rows))?;
    }
    Ok(slots)
}

/// Where the experts of the layers of `part` are on its device.
pub(super) fn places(
    store: &ExpertStore<CudaSlots>,
    layers: std::ops::Range<usize>,
    layout: &Layout,
    index: usize,
) -> Vec<ExpertAt> {
    layers
        .map(|layer| {
            let at = layout.store_layer(index, layer);
            let (device, pool) = store.place(at);
            debug_assert_eq!(device, index);
            let slots = store.device(device);
            ExpertAt {
                table: slots.table(at),
                pool: slots.pool(pool).0,
                // Only where the device reads its misses in RAM: elsewhere the kernels get no
                // table, and their waits read nothing more than before (review of #219).
                far: store.reads_in_ram(device).then(|| slots.far(at)).flatten(),
                host: slots.host_share(at),
            }
        })
        .collect()
}

/// The CPU workers of the store: all the cores the system reports but
/// `reserved`, which belong to the threads that drive the step, and on a CPU
/// without a second thread per core one more, the I/O threads'
/// ([`CpuPlacement::for_machine`]).
pub(super) fn cpu_pool(workers: Option<usize>, reserved: usize) -> Result<CpuPool, Error> {
    let placement = match workers {
        Some(workers) => CpuPlacement::unpinned(workers.max(1)),
        None => CpuPlacement::for_machine(&Topology::read(), reserved),
    };
    CpuPool::new(&placement, Duration::from_millis(20))
        .map_err(|e| Error::invalid(format!("the CPU workers of the expert store: {e}")))
}

/// What filling the tiers took.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fill {
    /// Experts uploaded to VRAM slots.
    pub uploads: u64,
    /// Bytes read from the file.
    pub read_bytes: u64,
    /// How long it took.
    pub time: Duration,
}

/// The expert store and the route records that feed it.
pub(super) struct Feed {
    pub store: ExpertStore<CudaSlots>,
    boards: Vec<Arc<Board>>,
    /// The first layer of every part.
    firsts: Vec<usize>,
    layout: Layout,
    used: u32,
    rows: u32,
    /// Per part: the layers of the running step whose route records were
    /// handed to the store.
    followed: Vec<usize>,
    /// Per part: the layers of the running step whose predictions of the picks
    /// of the layers after them were handed to the store, and the token of the
    /// last route record (a prediction of the step carries it).
    ahead_followed: Vec<usize>,
    tokens: Vec<u32>,
    /// With both devices on every layer: per layer and expert, the part that owns
    /// it (what the predictions of the mixer name goes to the owner's layer of
    /// the store).
    owners: Option<Vec<u8>>,
    /// Per layer of the store, in wide steps: whether the step before read experts of the
    /// layer from the file (where the next one is predicted), and whether the running
    /// step's record of the layer has been named to the store.
    file_missed: Vec<bool>,
    named_wide: Vec<bool>,
    groups: Vec<RouteGroup>,
    /// What the wide steps found and waited for, since the counters were read.
    wide: WideStats,
    /// Per layer of the store: the experts the wide step before found in no slot there,
    /// which is the guess for the next one, and whether the running step has made it.
    last_missing: Vec<Vec<u32>>,
    guessed: Vec<bool>,
    /// How many layers ahead the guesses are read, from the time a guessed read takes and
    /// the time of a layer.
    lookahead: Lookahead,
    /// The guessed reads the store had counted, and their time, when they were last looked
    /// at.
    ahead_seen: (u64, f64),
    /// Whether the reads of the layers ahead are started on a guess.
    read_ahead: bool,
    /// Whether the model has an MTP block, whose experts are layer 0 of the
    /// store, a drafter's layer: its chains run on the device without the
    /// host, and the store sees none of its route records, only the counts of
    /// its picks after a step that drafts.
    mtp: bool,
    /// The pruning of the routers, when the model prunes (`prune.rs`).
    prune: Option<FeedPrune>,
}

/// What the store's side of pruning keeps: the mask it writes at the start
/// of a step, which experts each part owns, and the counts.
struct FeedPrune {
    mask: Arc<PruneMask>,
    /// With two devices on every layer: the mixer's index and, per layer and
    /// expert, 1 where the other device owns the expert.
    owner: Option<(usize, Vec<u8>)>,
    n_experts: usize,
    /// Whether the steps prune nothing for now (a measurement that reads a
    /// prompt the same way for every rule).
    paused: bool,
    stats: PruneStats,
    /// Per expert of a layer: picks that were pruned, as heat.
    counts: Vec<u32>,
}

impl Feed {
    pub(super) fn new(
        store: ExpertStore<CudaSlots>,
        boards: Vec<Arc<Board>>,
        firsts: Vec<usize>,
        layout: Layout,
        used: u32,
    ) -> Self {
        Self {
            followed: vec![0; boards.len()],
            ahead_followed: vec![0; boards.len()],
            tokens: vec![0; boards.len()],
            owners: None,
            file_missed: vec![true; layout.specs.len()],
            named_wide: vec![false; layout.specs.len()],
            last_missing: vec![Vec::new(); layout.specs.len()],
            guessed: vec![false; layout.specs.len()],
            lookahead: Lookahead::default(),
            ahead_seen: (0, 0.0),
            read_ahead: false,
            store,
            boards,
            firsts,
            layout,
            used,
            rows: 0,
            groups: Vec::new(),
            wide: WideStats::default(),
            mtp: false,
            prune: None,
        }
    }

    /// The model prunes: `mask` is the one its parts copy at the start of a
    /// step, which the store writes from here on. With two devices on every
    /// layer, `owner` is the mixer's index and, per layer and expert, 1 where
    /// the other device owns the expert.
    pub(super) fn set_prune(
        &mut self,
        mask: Arc<PruneMask>,
        owner: Option<(usize, Vec<u8>)>,
        n_experts: usize,
    ) {
        self.prune = Some(FeedPrune {
            mask,
            owner,
            n_experts,
            paused: false,
            stats: PruneStats::default(),
            counts: vec![0; n_experts],
        });
    }

    /// Whether the steps from the next on prune (they do unless told not to).
    pub(super) fn set_pruning(&mut self, on: bool) {
        if let Some(prune) = &mut self.prune {
            prune.paused = !on;
        }
    }

    /// What pruning did since the last call.
    pub(super) fn take_prune(&mut self) -> PruneStats {
        self.prune.as_mut().map(|p| std::mem::take(&mut p.stats)).unwrap_or_default()
    }

    /// The model has an MTP block: its experts are layer 0 of the store.
    pub(super) fn set_mtp(&mut self) {
        self.mtp = true;
    }

    /// With both devices on every layer: the part that owns each expert of each
    /// layer, `owners[layer * n_experts + expert]`.
    pub(super) fn set_owners(&mut self, owners: Vec<u8>) {
        self.owners = Some(owners);
    }

    /// Sets whether wide steps read ahead on a guess (they do not unless told to).
    pub(super) fn set_read_ahead(&mut self, read_ahead: bool) {
        self.read_ahead = read_ahead;
    }

    /// Whether the misses of layer `at` of the store go through transit.
    pub(super) fn has_transit(&self, at: usize) -> bool {
        self.store.transit_pool(at).is_some() && self.store.staging_slots() > 0
    }

    /// How many experts of layer `at` a round from transit waits for: half of the transit
    /// slots of the layer's device, so that the other half fills while the round runs.
    pub(super) fn transit_batch(&self, at: usize) -> usize {
        self.store.transit_pool(at).map_or(1, |(_, _, slots)| (slots as usize / 2).max(1))
    }

    /// The address of transit slot `slot` of the device of layer `at`.
    pub(super) fn transit_address(&self, at: usize, slot: u32) -> u64 {
        let Some((pool, stride, _)) = self.store.transit_pool(at) else { return 0 };
        let (device, _) = self.store.place(at);
        self.store.device(device).pool(pool).0.as_raw() + u64::from(slot) * stride
    }

    /// The record of layer `at` of the store, in a wide step, named `missing`, which have
    /// no slot: they are brought into transit, and the reads of the layers ahead start on a
    /// guess.
    pub(super) fn named(&mut self, at: usize, missing: &[u32]) -> Result<(), Error> {
        self.named_wide[at] = true;
        self.want(at, missing)?;
        self.last_missing[at] = missing.to_vec();
        self.guess_ahead(at + self.layout.per_layer)
    }

    /// Brings `missing` of layer `at` of the store into transit, and notes how many of
    /// those that have to be read had been guessed and how long the guessed reads took.
    pub(super) fn want(&mut self, at: usize, missing: &[u32]) -> Result<(), Error> {
        let named = self.store.transit_want(at, missing)?;
        self.file_missed[at] = named.guessed + named.unguessed > 0;
        // The guess is the same for every distance: what is chosen is how many layers a
        // guessed read needs to arrive.
        let rule = LookaheadRule::default();
        for distance in 1..=rule.max_distance {
            self.lookahead.observe_recall(distance, named.guessed, named.guessed + named.unguessed);
        }
        let stats = self.store.stats();
        let (done, ms) = (stats.transit_ahead_done, stats.transit_ahead_ms);
        if done > self.ahead_seen.0 {
            self.lookahead
                .observe_read((ms - self.ahead_seen.1) / (done - self.ahead_seen.0) as f64);
        }
        self.ahead_seen = (done, ms);
        Ok(())
    }

    /// Starts the guessed reads of the layers from `first` of the store on, every
    /// `per_layer`-th (the layers of one part, or all when the parts hold a range of layers
    /// each), as far ahead as the lookahead says.
    fn guess_ahead(&mut self, first: usize) -> Result<(), Error> {
        if !self.read_ahead {
            return Ok(());
        }
        let step = self.layout.per_layer;
        for at in (first..self.guessed.len()).step_by(step).take(self.lookahead.distance()) {
            if !std::mem::replace(&mut self.guessed[at], true) && self.has_transit(at) {
                self.store.transit_guess(at, &self.last_missing[at], None)?;
            }
        }
        Ok(())
    }

    /// The board of part `index`.
    pub(super) fn board(&self, index: usize) -> Arc<Board> {
        self.boards[index].clone()
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The layers of every part whose route records the store has.
    pub(super) fn followed(&self) -> &[usize] {
        &self.followed
    }

    /// Brings the experts `experts_of(layer)` names for every layer into the
    /// tiers, most wanted first, as far as the slots go: from the file into
    /// VRAM, and into RAM what VRAM has no room for. `owner` says which device
    /// owns an expert when the devices share the layers. Returns when nothing
    /// moves any more; no step may run meanwhile.
    pub(super) fn fill(
        &mut self,
        n_layer: usize,
        n_experts: usize,
        owner: &dyn Fn(usize, u32) -> usize,
        experts_of: &mut dyn FnMut(usize) -> Vec<u32>,
    ) -> Result<Fill, Error> {
        let started = Instant::now();
        self.store.take_stats();
        let before = self.store.reader().stats();
        let shared = self.layout.per_layer > 1;
        let mut lists = Vec::new();
        if self.mtp {
            // The MTP block is asked as the layer behind the model's last.
            let mut order = experts_of(n_layer);
            let (vram, ram) = self.store.slots(0);
            order.truncate((vram + ram).min(n_experts));
            lists.push((0, order));
        }
        for layer in 0..n_layer {
            let wanted = experts_of(layer);
            for part in 0..self.layout.per_layer {
                let at = self.layout.store_layer(part, layer);
                let (vram, ram) = self.store.slots(at);
                let mut order: Vec<u32> = wanted
                    .iter()
                    .copied()
                    .filter(|expert| !shared || owner(layer, *expert) == part)
                    .collect();
                order.truncate((vram + ram).min(n_experts));
                lists.push((at, order));
            }
        }
        self.fill_lists(&lists)?;
        let after = self.store.reader().stats();
        let stats = self.store.take_stats();
        Ok(Fill {
            uploads: stats.uploads,
            read_bytes: after.prefetch.device_bytes + after.demand.device_bytes
                - before.prefetch.device_bytes
                - before.demand.device_bytes,
            time: started.elapsed(),
        })
    }

    /// Brings the experts `lists` names for each store layer into the tiers
    /// at the pace of a start ([`ExpertStore::plan_listed_fill`]), and lets
    /// the store work until it has brought them all and nothing is on its
    /// way. Like the fill from a usage profile at the start, it gives the rest
    /// up only when nothing has moved for [`START_STALL`]: on a busy machine
    /// one read from the file can take seconds, and a bound of two seconds
    /// left experts out that the tiers had room for.
    fn fill_lists(&mut self, lists: &[(usize, Vec<u32>)]) -> Result<(), Error> {
        let mut fill = self.store.plan_listed_fill(lists, FillOrder::File);
        let mut seen = (usize::MAX, Instant::now());
        loop {
            self.store.advance_fill(&mut fill, FillPace::START)?;
            let settled = self.store.is_settled();
            if fill.is_done() && settled {
                return Ok(());
            }
            let left = fill.left() + usize::from(!settled);
            if left != seen.0 {
                seen = (left, Instant::now());
            } else if seen.1.elapsed() > START_STALL {
                return Ok(());
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Brings the experts of the MTP block into the tiers as far as its
    /// slots go, before the first step: the block's router runs for every
    /// link of a chain, and the first chains of a server decide what the
    /// conductor takes a link to cost. No step may run meanwhile.
    pub(super) fn fill_mtp(&mut self, n_experts: usize) -> Result<(), Error> {
        if !self.mtp {
            return Ok(());
        }
        let (vram, ram) = self.store.slots(0);
        let order: Vec<u32> = (0..(vram + ram).min(n_experts) as u32).collect();
        self.fill_lists(&[(0, order)])?;
        self.store.take_stats();
        Ok(())
    }

    /// A step of `rows` rows begins: its routers have not run.
    pub(super) fn begin_step(&mut self, rows: u32) -> Result<(), Error> {
        self.rows = rows;
        self.followed.fill(0);
        self.ahead_followed.fill(0);
        self.store.begin_step()?;
        if let Some(prune) = self.prune.as_ref().filter(|_| rows <= MAX_BATCH) {
            prune.mask.build(&self.store, &self.layout, prune.paused);
        }
        self.guessed.fill(false);
        self.named_wide.fill(false);
        let most = self.boards.iter().map(|board| board.ahead()).max().unwrap_or(0);
        if rows <= MAX_BATCH && most > 0 {
            // As far ahead as a read ahead may come of it, and now and then as far as the
            // parts can, to keep the counts.
            let depth = self.store.ahead_depth(rows as usize, most);
            for board in &self.boards {
                board.set_ahead_depth(depth);
            }
        }
        if rows > MAX_BATCH {
            // The next layer's picks are predicted where the step before read from the file.
            for index in 0..self.boards.len() {
                let board = &self.boards[index];
                for i in 0..board.layers().saturating_sub(1) {
                    let layer = self.firsts[index] + i + 1;
                    let wanted = (0..self.layout.per_layer).any(|part| {
                        let part = if self.layout.per_layer > 1 { part } else { index };
                        self.file_missed[self.layout.store_layer(part, layer)]
                    });
                    board.set_wide_wanted(i, wanted);
                }
            }
            // The first layers of every part have no layer before them to start their
            // guesses.
            for index in 0..self.boards.len() {
                self.guess_ahead(self.layout.store_layer(index, self.firsts[index]))?;
            }
        }
        Ok(())
    }

    /// Hands the route records that have arrived to the store, per part in
    /// the order of its layers, of the first `enqueued[part]` layers, and lets
    /// the store work. Never waits.
    pub(super) fn pump(&mut self, enqueued: &[usize]) -> Result<(), Error> {
        if self.rows > MAX_BATCH {
            // The layers of a wide step are followed by `Misses`.
            self.follow_wide_predictions()?;
            self.store.poll()?;
            return Ok(());
        }
        for (index, board) in self.boards.iter().enumerate() {
            while self.followed[index] < enqueued[index] {
                let i = self.followed[index];
                if !board.arrived(i)? {
                    break;
                }
                let record = RouteRecord::parse(board.record(i), self.used, self.rows)
                    .ok_or_else(|| Error::invalid("a route record that is none"))?;
                let at = self.layout.store_layer(index, self.firsts[index] + i);
                self.groups.clear();
                self.groups.extend(record.groups());
                if let Some(prune) = &mut self.prune {
                    prune.follow(
                        &mut self.store,
                        at,
                        index,
                        self.firsts[index] + i,
                        &record,
                        &self.groups,
                    );
                }
                // The store uploads what the layer misses or computes it from
                // the layer's rows, by what its measured costs say.
                self.store.routed_rows(
                    at,
                    record.token(),
                    self.rows as usize,
                    &self.groups,
                    board.rows(i, self.rows as usize),
                )?;
                self.tokens[index] = record.token();
                self.followed[index] += 1;
            }
        }
        // The predictions of the picks of later layers, behind the records: of the layers
        // whose record the store has, so that what a step waits for goes first.
        for index in 0..self.boards.len() {
            self.follow_predictions(index)?;
        }
        self.store.poll()?;
        Ok(())
    }

    /// Hands the store the picks the routers' parts predicted in a wide step for the layers
    /// whose records have not been named yet: per layer of the store the experts some row
    /// will pick, the most picked first, as the guesses of the layer
    /// ([`ExpertStore::transit_guess`]: what no tier holds is read ahead into staging).
    fn follow_wide_predictions(&mut self) -> Result<(), Error> {
        let top_k = self.used as usize;
        let n_experts = self.layout.shapes[0].n_experts as usize;
        let per_layer = self.layout.per_layer;
        for index in 0..self.boards.len() {
            let board = self.boards[index].clone();
            if !board.predicts_wide() {
                continue;
            }
            for i in 0..board.layers().saturating_sub(1) {
                let Some(ids) = board.take_wide(i, top_k)? else { continue };
                let layer = self.firsts[index] + i + 1;
                let mut counts = vec![0u32; n_experts];
                for id in ids.as_chunks::<4>().0 {
                    if let Some(count) = counts.get_mut(u32::from_le_bytes(*id) as usize) {
                        *count += 1;
                    }
                }
                for part in 0..per_layer {
                    let owner = if per_layer > 1 { part } else { index };
                    let at = self.layout.store_layer(owner, layer);
                    if self.named_wide[at] || !self.has_transit(at) {
                        continue;
                    }
                    let owners = self.owners.as_ref().filter(|_| per_layer > 1);
                    let mut experts: Vec<u32> = (0..n_experts as u32)
                        .filter(|e| counts[*e as usize] > 0)
                        .filter(|e| {
                            owners.is_none_or(|o| {
                                o.get(layer * n_experts + *e as usize).copied() == Some(part as u8)
                            })
                        })
                        .collect();
                    experts.sort_by(|a, b| {
                        counts[*b as usize].cmp(&counts[*a as usize]).then(a.cmp(b))
                    });
                    let rows: Vec<u32> = experts.iter().map(|e| counts[*e as usize]).collect();
                    self.store.transit_guess(at, &experts, Some(&rows))?;
                }
            }
        }
        Ok(())
    }

    /// Hands the store what the router part `index` predicted at the layers whose records
    /// it has, for the layers after them ([`ExpertStore::ahead`]).
    fn follow_predictions(&mut self, index: usize) -> Result<(), Error> {
        let board = &self.boards[index];
        if board.ahead() == 0 {
            return Ok(());
        }
        let n_experts = self.layout.shapes[0].n_experts as usize;
        while self.ahead_followed[index] < self.followed[index] {
            let i = self.ahead_followed[index];
            if !board.ahead_arrived(i)? {
                break;
            }
            self.ahead_followed[index] += 1;
            for d in 0..board.ahead() {
                let target = i + 1 + d;
                if target >= board.layers() {
                    break;
                }
                // A list of another step: no prediction was made at this layer.
                let Some(list) = PredictedList::parse(board.ahead_list(i, d), self.tokens[index])
                else {
                    continue;
                };
                let layer = self.firsts[index] + target;
                match &self.owners {
                    Some(owners) if self.layout.per_layer > 1 => {
                        for part in 0..self.layout.per_layer {
                            let experts: Vec<u32> = list
                                .experts()
                                .filter(|e| {
                                    owners.get(layer * n_experts + *e as usize).copied()
                                        == Some(part as u8)
                                })
                                .collect();
                            if !experts.is_empty() {
                                let at = self.layout.store_layer(part, layer);
                                self.store.ahead(at, &experts, d + 1, self.rows as usize);
                            }
                        }
                    }
                    _ => {
                        let experts: Vec<u32> = list.experts().collect();
                        let at = self.layout.store_layer(index, layer);
                        self.store.ahead(at, &experts, d + 1, self.rows as usize);
                    }
                }
            }
        }
        Ok(())
    }

    /// Layers of part `index` up to `followed` have been handled by [`Misses`], which found
    /// `stats`.
    pub(super) fn layer_done(
        &mut self,
        index: usize,
        followed: usize,
        stats: &WideStats,
    ) -> Result<(), Error> {
        self.followed[index] = followed;
        self.wide.add(stats);
        let at = self.layout.store_layer(index, self.firsts[index] + followed - 1);
        if self.has_transit(at) {
            // What a layer takes when it waits for no expert is what a guessed read can
            // hide behind.
            let own = stats.layer_time.saturating_sub(stats.bring_wait);
            self.lookahead.observe_layer(own.as_secs_f64() * 1e3);
            // The guesses for this layer that its record did not name are dropped.
            self.store.transit_forget(at)?;
        }
        Ok(())
    }

    /// What wide steps found and waited for since the last call.
    pub(super) fn take_wide(&mut self) -> WideStats {
        std::mem::take(&mut self.wide)
    }

    /// The step has ended on the devices.
    pub(super) fn end_step(&mut self) -> Result<(), Error> {
        Ok(self.store.end_step()?)
    }

    /// What a step that stands still looks like, for the error that ends it.
    pub(super) fn standing_still(&self, enqueued: &[usize]) -> String {
        let stats = self.store.stats();
        format!(
            "per part {enqueued:?} layers are enqueued and {:?} have their route record handled; \
             the store waits for {} experts and is {}settled; in this step and since the \
             counters were read: {} picks, {} in a slot, {} computed on the CPU, {} uploads, {} \
             reads from the file",
            self.followed,
            self.store.waiting(),
            if self.store.is_settled() { "" } else { "not " },
            stats.picks,
            stats.hits,
            stats.cpu_experts,
            stats.uploads,
            stats.demand_reads,
        )
    }
}

/// Builds the store of a placement from the slots of its devices.
pub(super) fn build_store(
    plan: StorePlan,
    layout: &Layout,
    map: ExpertMap,
    reader: Reader,
    slots: Vec<CudaSlots>,
    region: HostRegion,
    cpu: Option<(CpuPool, Serve)>,
) -> Result<ExpertStore<CudaSlots>, Error> {
    if let Some((pool, _)) = &cpu {
        // The I/O thread runs where no worker spins.
        reader.run_on(pool.free_cpus())?;
    }
    let mut store = ExpertStore::new(plan, map, reader, slots, region)?;
    // The many-row kernels hold a float expert's weights as f16: an expert with a weight
    // beyond its range is found when it is read (#76), and a wide step refuses it by name
    // (`misses.rs`). The decode kernels and the CPU compute it as stored.
    let shapes: Vec<ExpertShape> = layout.shapes.clone();
    let floats = |ty: GgmlType| matches!(ty, GgmlType::F32 | GgmlType::BF16);
    if shapes.iter().any(|s| floats(s.gate_ty) || floats(s.down_ty)) {
        store.check_values(Box::new(move |layer: usize, bytes: [&[u8]; 3]| {
            let shape = shapes.get(layer)?;
            let types = [shape.gate_ty, shape.gate_ty, shape.down_ty];
            let largest = types
                .iter()
                .zip(bytes)
                .filter(|(ty, _)| floats(**ty))
                .filter_map(|(ty, bytes)| WeightRange::largest(*ty, bytes))
                .fold(0.0f32, |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) });
            (WeightRange::of_largest(largest) == WeightRange::Beyond).then_some(largest)
        }));
    }
    if let Some((pool, serve)) = cpu {
        store.enable_cpu(pool, layout.shapes.clone(), serve)?;
    }
    Ok(store)
}

/// The shape of the first layer of the model (not a drafter's) on device `d`.
fn first_shape(layout: &Layout, d: usize) -> Option<ExpertShape> {
    layout
        .specs
        .iter()
        .zip(&layout.shapes)
        .find(|(spec, _)| spec.device == d && !spec.drafter)
        .map(|(_, shape)| *shape)
}

/// What a miss read where it lies in RAM costs on each device (`devices[d]`), measured at load
/// ([`ExpertKernels::price_in_ram`]) where [`InRam::Measured`] and `serve` ([`Serve::Measured`])
/// ask for it: before the RAM tier is page-locked, with the probe's page-locked memory booked
/// in `ram` while it runs ("`--ram` is the one upper limit", review of #219). `None` where
/// nothing is measured; an error text where the limit had no room for the probe.
pub(super) fn price_in_ram(
    devices: &[Device],
    layout: &Layout,
    in_ram: InRam,
    serve: Serve,
    ram: Option<&ares_runtime::PinnedRam>,
) -> Result<Vec<Option<Result<InRamPrice, String>>>, Error> {
    let mut prices = Vec::new();
    for (d, device) in devices.iter().enumerate() {
        let shape = first_shape(layout, d);
        let Some(shape) = shape.filter(|_| in_ram == InRam::Measured && serve == Serve::Measured)
        else {
            prices.push(None);
            continue;
        };
        let bytes = ExpertKernels::price_in_ram_bytes(&shape);
        let booked = match ram {
            Some(ram) => match ram.book_for_a_moment(bytes, "the probe of experts read in RAM") {
                Ok(booked) => Some(booked),
                Err(e) => {
                    prices.push(Some(Err(e)));
                    continue;
                }
            },
            None => None,
        };
        let price = ExpertKernels::load(device)?.price_in_ram(&shape)?;
        drop(booked);
        prices.push(Some(Ok(price)));
    }
    Ok(prices)
}

/// Decides for every device of `store` (`devices[d]` its device) whether its decode kernels read
/// the misses the RAM tier holds where they lie, over the link (#219, `expert_store/far.rs`),
/// and has the store do so where they do. With [`InRam::Measured`] (the engine's way) a device
/// reads in place where an expert read so costs a layer of one row no more than serving it over
/// the link would (its upload once the host has seen the step get there, `prices[d]` of
/// [`price_in_ram`]), nor the CPU's job of it (the store's cost model) after the same reaction
/// of the host. Only where the store serves its misses by the measured costs
/// ([`Serve::Measured`]). Returns a line for the log per device that measured.
pub(super) fn decide_in_ram(
    store: &mut ExpertStore<CudaSlots>,
    devices: &[Device],
    layout: &Layout,
    in_ram: InRam,
    prices: &[Option<Result<InRamPrice, String>>],
) -> Result<Vec<String>, Error> {
    let mut lines = Vec::new();
    for (d, device) in devices.iter().enumerate() {
        let Some(shape) = first_shape(layout, d) else { continue };
        let on = match in_ram {
            InRam::Always => true,
            InRam::Never => false,
            InRam::Measured if store.serve() != Serve::Measured => false,
            InRam::Measured => match prices.get(d).cloned().flatten() {
                None => false,
                Some(Err(e)) => {
                    lines.push(format!(
                        "experts in RAM on CUDA{}: not measured ({e}): uploaded or computed",
                        device.ordinal()
                    ));
                    false
                }
                Some(Ok(price)) => {
                    let cpu = store
                        .cost_model()
                        .and_then(|m| m.job_time((shape.gate_ty, shape.down_ty), 1))
                        .unwrap_or(f64::INFINITY);
                    // The CPU's job comes after the same reaction of the host as an upload.
                    let react = (price.served - price.upload).max(0.0);
                    let on = price.in_place <= price.served.min(react + cpu);
                    lines.push(format!(
                        "experts in RAM on CUDA{}: one read where it lies costs a layer of one \
                         row {:.0} us, served over the link {:.0} us (its upload {:.0} us), on \
                         the CPU {:.0} us and the host's reaction ({:.2} MiB an expert): {}",
                        device.ordinal(),
                        price.in_place * 1e6,
                        price.served * 1e6,
                        price.upload * 1e6,
                        cpu * 1e6,
                        price.expert_bytes as f64 / (1 << 20) as f64,
                        if on { "read where they lie" } else { "uploaded or computed" }
                    ));
                    on
                }
            },
        };
        if on {
            store.read_in_ram(d, true)?;
        }
    }
    Ok(lines)
}

impl FeedPrune {
    /// Counts what the router of `layer` (store layer `at`, on part `index`)
    /// pruned in the record, and gives the picks it left out or stood an
    /// expert in for their heat: the router wanted them, and the tiers are to
    /// learn that, so that a text's experts come in between steps.
    fn follow(
        &mut self,
        store: &mut ExpertStore<CudaSlots>,
        at: usize,
        index: usize,
        layer: usize,
        record: &RouteRecord<'_>,
        groups: &[RouteGroup],
    ) {
        let n = self.n_experts;
        let owned = |e: u32| match &self.owner {
            None => true,
            Some((mixer, owner)) => (owner[layer * n + e as usize] != 0) == (index != *mixer),
        };
        let mut pruned = 0u64;
        let mut stood_in = 0u64;
        let mut any = false;
        for row in 0..record.rows() {
            let bit = 1u32 << row;
            let ids: Vec<u32> = record.ids(row).collect();
            for id in &ids {
                if !owned(*id) {
                    continue;
                }
                self.stats.picks += 1;
                if !groups.iter().any(|g| g.expert == *id && g.rows & bit != 0) {
                    pruned += 1;
                    self.counts[*id as usize] += 1;
                    any = true;
                }
            }
            stood_in +=
                groups.iter().filter(|g| g.rows & bit != 0 && !ids.contains(&g.expert)).count()
                    as u64;
        }
        self.stats.stood_in += stood_in;
        self.stats.touched += pruned;
        if any {
            store.record_counts(at, &self.counts, 1.0);
            self.counts.fill(0);
        }
    }
}
