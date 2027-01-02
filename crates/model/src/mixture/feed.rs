//! The expert store as the parts of a model use it: how it is laid out for a
//! placement, how the slots of a device are made, and how the route records
//! the parts' routers leave are handed to it.
//!
//! The store is owned by one thread at a time. [`Session`](super::Session)
//! drives it from its own thread; the runtime's device threads of
//! [`Mixture`](super::Mixture) share it behind a lock that none of them
//! waits for in a step.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_api::DriveReads;
use ares_core::{GgmlType, Ledger};
use ares_gguf::Gguf;
use ares_gpu::{
    ExpertShape, InRamPrice, MAX_BATCH, PredictedList, RouteGroup, RouteRecord, WeightRange,
};
use ares_io::{ExpertMap, ExpertSpan, FileId, ModelCopies, Reader};
use ares_runtime::expert_store::cpu::ExpertFactors;
use ares_runtime::expert_store::cpu::{CpuPool, Placement as CpuPlacement, Topology};
use ares_runtime::expert_store::{
    ExpertStore, FillOrder, FillPace, HostRegion, LayerSpec, Serve, Slots, StoreConfig, StorePlan,
    TierFill, TransitSizing, ram_matrix_bytes,
};
use ares_weights::{Lookahead, LookaheadRule};

use super::Error;
use super::board::Board;
use super::load::expert_shape;
use super::misses::WideStats;
use super::options::InRam;
use super::part::ExpertAt;
use super::placement::Placement;
use super::prune::{PruneMask, PruneStats};
use super::usage::{Log, START_STALL};
use crate::mixture::backend::prelude::*;
use crate::pipeline::{ExpertTensors, Shape, StreamsBlockTensors, Tensors};
use ares_gpu::Cuda;

/// Where the experts of the model of `w` are in its files, for a store with `per_layer` entries for
/// each layer that has some. With `mtp`, the experts of the model's MTP block are the store's layer
/// 0, in a file of their own that the reader opens behind the model's parts ([`reader`]).
pub(super) fn expert_map(
    gguf: &Gguf,
    w: &Tensors<'_>,
    per_layer: usize,
    mtp: Option<&MtpExperts<'_>>,
) -> ExpertMap {
    let spans = |experts: &ExpertTensors<'_>, parts_before: usize| {
        let spans = experts.places().map(|place| {
            let file = FileId(parts_before as u16 + place.part);
            ExpertSpan { file, base: place.base, stride: place.stride, len: place.len }
        });
        (experts.n_expert(), spans.to_vec())
    };
    let block = mtp.map(|mtp| spans(mtp.block.layer.ffn.experts(), gguf.n_parts()));
    let layers = w.layers.iter().filter_map(|layer| Some(spans(layer.ffn.routed()?, 0)));
    let layers = layers.flat_map(|layer| std::iter::repeat_n(layer, per_layer));
    ExpertMap::of_spans(block.into_iter().chain(layers))
}

/// One tier of experts in RAM serves every device of a model, and the pieces of it that a device
/// takes no host pages in (AMD's Vulkan drivers) are memory its driver allocated, which the
/// other devices cannot read (#438): a mixture over several devices is refused by name where any
/// of them takes no host pages, whatever its tier holds, as every mixture has one. (The load
/// takes one device by itself where it was left to choose; here it was asked for. Where the
/// devices take host pages the pieces lie in the process's own pages, and each device imports
/// them.)
pub(super) fn one_tier_reachable(hosts: &[ares_gpu::HostDevice]) -> Result<(), Error> {
    match hosts.iter().find(|host| hosts.len() > 1 && !host.imports_host_pages()) {
        Some(refusing) => Err(Error::invalid(format!(
            "a RAM tier of experts over {} devices is not built where a device takes no host \
             pages: {} takes only memory its driver allocates, which the other devices cannot \
             read (#438); run the model on one device (--split single, or --devices with one \
             device) or on devices that take host pages",
            hosts.len(),
            refusing.name()
        ))),
        None => Ok(()),
    }
}

/// The reader of the model's parts, with their `copies` on other drives, and, behind them, of
/// the parts of the file of its MTP block.
pub(super) fn reader(
    gguf: &Gguf,
    mtp: Option<&Gguf>,
    copies: &ModelCopies,
) -> Result<Reader, Error> {
    let block: Vec<&std::path::Path> = mtp
        .into_iter()
        .flat_map(|mtp| (0..mtp.n_parts()).map(|part| mtp.path(part as u16)))
        .collect();
    Ok(Reader::open_gguf_copies(gguf, copies, &block, ares_io::Config::default())?)
}

/// What each drive of `reader` gave it so far, as `reads` names what it reads.
pub(super) fn drive_reads(reader: &Reader, reads: &str) -> Vec<DriveReads> {
    let dropped = reader.dropped_copies();
    let ns = |time: std::time::Duration| u64::try_from(time.as_nanos()).unwrap_or(u64::MAX);
    let drives = reader.drives().iter().zip(reader.drive_stats()).enumerate();
    drives
        .map(|(at, (drive, stats))| DriveReads {
            drive: drive.name.clone(),
            reads: reads.to_owned(),
            bytes: stats.bytes,
            chunks: stats.chunks,
            busy_ns: ns(stats.busy),
            demand_chunks: stats.demand_chunks,
            demand_ns: ns(stats.demand_time),
            files_dropped: dropped.iter().filter(|d| usize::from(d.drive.0) == at).count() as u64,
        })
        .collect()
}

/// The block the reader of the model's parts and of its MTP block's file reads in
/// ([`Reader::block_of`]: the largest of the files'), the `copies` of the model's included, as
/// [`reader`] would open them. A file of a header alone ([`Gguf::is_hollow`]: a model weighed before it is fetched) adds none.
pub(super) fn read_block(
    gguf: &Gguf,
    mtp: Option<&Gguf>,
    copies: &ModelCopies,
) -> Result<u64, Error> {
    let config = ares_io::Config::default();
    let mut block = 1;
    for file in [Some(gguf), mtp].into_iter().flatten().filter(|file| !file.is_hollow()) {
        for part in 0..file.n_parts() {
            block = block.max(Reader::block_of(file.path(part as u16), &config)?);
        }
    }
    let own: Vec<_> = copies.own().map(|(_, own)| own.path().to_owned()).collect();
    let whole = (0..gguf.n_parts()).flat_map(|part| copies.of_part(part));
    for copy in whole.chain(&own) {
        block = block.max(Reader::block_of(copy, &config)?);
    }
    Ok(block)
}

/// The block `reader` reads its files in: the largest of theirs, as its store plans with it.
pub(super) fn reader_block(reader: &Reader) -> u64 {
    reader.files().iter().map(|file| file.block).max().unwrap_or(1).max(1)
}

/// The MTP block of a model as the store sees it.
#[derive(Clone, Copy, Debug)]
pub(super) struct MtpExperts<'a> {
    pub block: &'a StreamsBlockTensors<'a>,
    /// The device that runs the block: the one with the output head.
    pub device: usize,
}

/// How the experts of a model are laid out for the store: where each layer's
/// matrices are in the file and in a slot, and which device runs which layer. The store counts the
/// layers with experts ([`Shape::moe_layers`]): `layer` here is a layer's number among them.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// One entry per layer of the store: a layer once per device that owns
    /// experts of it.
    pub specs: Vec<LayerSpec>,
    pub shapes: Vec<ExpertShape>,
    /// The factors of the experts' matrices, for the CPU's kernels.
    pub factors: Vec<ExpertFactors>,
    /// Entries of the store per layer of the model: 1, or the number of
    /// devices when they share every layer.
    pub per_layer: usize,
    /// The bytes of all experts of the model's layers, the MTP block's left out.
    pub expert_bytes: u64,
    /// The store's layers in front of the model's: 1 with an MTP block, whose
    /// experts are layer 0 (a step routes it before any layer of the model),
    /// 0 without.
    pub base: usize,
    /// The device of the MTP block and the bytes of all its experts, a layer
    /// of the tiers there.
    pub mtp: Option<(usize, u64)>,
    /// The model's layers with experts, in the order of the model: the model layer of each
    /// of the store's model layers, without the MTP block's.
    pub model_layers: Vec<usize>,
}

impl Layout {
    /// The layout of the experts of `placement`, and where their tensors are
    /// in the file.
    pub(super) fn new(
        gguf: &Gguf,
        c: &Shape,
        w: &Tensors<'_>,
        placement: &Placement,
        mtp: Option<&MtpExperts<'_>>,
    ) -> Result<(Self, ExpertMap), Error> {
        let per_layer = if placement.tensor.is_some() { placement.devices.len() } else { 1 };
        let moes: Vec<usize> = c.moe_layers(0..c.n_layer()).collect();
        let store_layers = moes.len() * per_layer;
        w.check_feed_forward(c).and_then(|()| w.check_mixers(c)).map_err(Error::invalid)?;
        let map = expert_map(gguf, w, per_layer, mtp);
        let base = usize::from(mtp.is_some());
        let mut specs = Vec::with_capacity(base + store_layers);
        let mut shapes = Vec::with_capacity(base + store_layers);
        let mut factors: Vec<ExpertFactors> = Vec::with_capacity(base + store_layers);
        let mut expert_bytes = 0u64;
        let experts = c.experts();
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
            let shape = expert_shape(mtp.block.layer.ffn.experts(), &experts);
            let spec = spec_of(&shape, mtp.device, "the mtp block", true)?;
            mtp_bytes = Some((mtp.device, spec.slot_bytes * u64::from(shape.n_experts)));
            factors.push(mtp.block.layer.ffn.experts().factors());
            specs.push(spec);
            shapes.push(shape);
        }
        for at in 0..store_layers {
            let layer = moes[at / per_layer];
            let shape = expert_shape(w.layers[layer].ffn.experts(), &experts);
            let device = if per_layer > 1 {
                at % per_layer
            } else {
                placement
                    .device_of(layer)
                    .ok_or_else(|| Error::invalid(format!("layer {layer} is on no device")))?
            };
            let spec = spec_of(&shape, device, &format!("layer {layer}"), false)?;
            expert_bytes += spec.slot_bytes * u64::from(shape.n_experts) / per_layer as u64;
            // The devices that share a layer share its table.
            factors.push(match at % per_layer {
                0 => w.layers[layer].ffn.experts().factors(),
                _ => factors.last().cloned().flatten(),
            });
            specs.push(spec);
            shapes.push(shape);
        }
        Ok((
            Self {
                specs,
                shapes,
                factors,
                per_layer,
                expert_bytes,
                base,
                mtp: mtp_bytes,
                model_layers: moes,
            },
            map,
        ))
    }

    /// The model layer of the model's `at`-th layer with experts.
    pub(super) fn moe_layer(&self, at: usize) -> Option<usize> {
        self.model_layers.get(at).copied()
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

    /// The most bytes of experts the slots of each device of `placement` hold when device `d`
    /// has `vram[d]` bytes for them ([`Layout::slot_vram`]). A device holds only experts it
    /// owns. By layers those are its layers' experts, which its bytes are cut to already. When
    /// every device shares every layer, its bytes may reach all experts (it may own more of one
    /// layer than its share), so they are cut here to the experts it owns
    /// ([`Placement::owner`]): summed uncut, two devices whose room passes their share counted
    /// every expert twice, the tier wanted nothing and planned with less than its floor.
    pub(super) fn vram_held(&self, placement: &Placement, vram: &[u64]) -> u64 {
        if placement.tensor.is_none() {
            return vram.iter().sum();
        }
        let n_layer = self.model_layers().len() / self.per_layer.max(1);
        let n_experts = self.shapes.last().map_or(0, |shape| shape.n_experts);
        let mut owned = vec![0u64; placement.n_devices()];
        for layer in 0..n_layer {
            for expert in 0..n_experts {
                let device = placement.owner(layer, expert);
                let spec = &self.specs[self.store_layer(device, layer)];
                owned[device] += spec.slot_bytes;
            }
        }
        vram.iter()
            .zip(owned)
            .enumerate()
            .map(|(device, (bytes, owned))| {
                let own = owned + self.mtp_bytes(device);
                (*bytes).min(own + (own >> 6))
            })
            .sum()
    }

    /// The most bytes a tier in host memory can use when device `d` of `placement` has
    /// `vram[d]` bytes for slots ([`Layout::slot_vram`]) and the files are read in blocks of
    /// `block` bytes: one slot per expert that has none in VRAM is all it ever holds
    /// ([`Layout::vram_held`]), and a slot is the expert and a few blocks of the file; never
    /// less than the store plans the tier with ([`Layout::ram_floor`]). An expert of a float
    /// type the store checks ([`checked_float`]) may lie beyond the range of f16, and a wide
    /// step then gives it to the CPU's share, which reads it from this tier whether or not it
    /// has a slot in VRAM (#76, #166): every expert of such a layer has a slot here too.
    pub(super) fn ram_wanted(&self, placement: &Placement, vram: &[u64], block: u64) -> u64 {
        let all = self.expert_bytes + self.mtp.map_or(0, |(_, bytes)| bytes);
        let held = self.vram_held(placement, vram);
        let want = (all + (all >> 4)).saturating_sub(held);
        // Those are bytes of slots in VRAM; a slot in RAM rounds each matrix up to blocks of the
        // file and adds one ([`ram_matrix_bytes`]), which for small experts is several times the
        // expert: they are counted in slots in RAM, at the largest ratio of the store's layers.
        // (Until the floor was the store's own, a floor of 64 MiB hid this for small models.)
        let ratio = self
            .specs
            .iter()
            .zip(&self.shapes)
            .map(|(spec, shape)| ram_slot(shape, block) as f64 / spec.slot_bytes.max(1) as f64)
            .fold(1.0, f64::max);
        // Every store layer of such a layer: under a tensor split each device's share of the
        // layer has its own CPU share, which reads its own slots of the expert.
        let floats: u64 = self
            .specs
            .iter()
            .zip(&self.shapes)
            .filter(|(spec, shape)| {
                !spec.drafter && (checked_float(shape.gate_ty) || checked_float(shape.down_ty))
            })
            .map(|(_, shape)| shape.n_experts as u64 * ram_slot(shape, block))
            .sum();
        // Staging comes out of the tier too: beside slots for every float expert it is more
        // than the sixteenth above leaves.
        let staging = if floats > 0 { self.ram_staging(block) } else { 0 };
        ((want as f64 * ratio).ceil() as u64 + floats + staging).max(self.ram_floor(block))
    }

    /// The least a tier in host memory is planned with, the files read in blocks of `block`
    /// bytes: two slots of every layer of the store as the store lays them out in RAM
    /// ([`ram_matrix_bytes`]), a drafter's layer in as many rounds as devices share the model's
    /// layers ([`StoreConfig::drafter_rounds`]), and the staging of the reads one drive takes
    /// at once ([`StoreConfig::plan_transit`]). Where VRAM does not hold a step's picks of a
    /// layer the store keeps more of it in RAM, but then the tier wants far more than this.
    pub(super) fn ram_floor(&self, block: u64) -> u64 {
        self.ram_staging(block) + 2 * self.ram_round(block)
    }

    /// The staging of the reads one drive takes at once, which the store takes out of the tier
    /// in RAM ([`StoreConfig::plan_transit`]): two of them in slots of the largest layer that
    /// can miss, the files read in blocks of `block` bytes.
    fn ram_staging(&self, block: u64) -> u64 {
        let layers = || self.specs.iter().zip(&self.shapes);
        let stage =
            layers().filter(|(spec, _)| !spec.drafter).map(|(_, shape)| ram_slot(shape, block));
        let at_once = ares_io::Config::default().queue_depth.div_ceil(3) as u64;
        2 * at_once * stage.max().unwrap_or(0)
    }

    /// The bytes of a round of slots in RAM, the files read in blocks of `block` bytes: one
    /// slot of every layer of the store, a drafter's layer one for each device that shares the
    /// model's layers. The store's tier holds at least two rounds.
    fn ram_round(&self, block: u64) -> u64 {
        let weight = |spec: &LayerSpec| if spec.drafter { self.per_layer as u64 } else { 1 };
        self.specs.iter().zip(self.ram_slots(block)).map(|(spec, bytes)| weight(spec) * bytes).sum()
    }

    /// The bytes a slot of each layer of the store takes in its tier in RAM, the files read in
    /// blocks of `block` bytes ([`ram_matrix_bytes`]).
    pub(super) fn ram_slots(&self, block: u64) -> Vec<u64> {
        self.shapes.iter().map(|shape| ram_slot(shape, block)).collect()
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

/// Whether experts of type `ty` are checked for weights beyond the range of f16 when they are
/// read (#76): the float types wider than f16.
fn checked_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::BF16)
}

/// The bytes of a slot of an expert of `shape` in the store's tier in RAM, the files read in
/// blocks of `block` bytes ([`ram_matrix_bytes`]).
fn ram_slot(shape: &ExpertShape, block: u64) -> u64 {
    let block = block.max(1) as usize;
    let gate = shape.pair_bytes().unwrap_or(0) as usize;
    let down = shape.down_bytes().unwrap_or(0) as usize;
    (2 * ram_matrix_bytes(gate, block) + ram_matrix_bytes(down, block)) as u64
}

/// Gives `config` the transit slots of every device and the staging slots in host memory
/// for the experts that wide steps miss, from what the budgets of the tiers leave outside
/// them (the store's sizing, `StoreConfig::plan_transit`, from this layout placed as
/// `placement`, read by `reader`). `slots` sets the transit slots of every device instead (0:
/// none, and the misses go into the tier's slots); `room[d]` is all that device `d` can give
/// the store.
pub(super) fn plan_transit(
    config: &mut StoreConfig,
    layout: &Layout,
    placement: &Placement,
    reader: &Reader,
    slots: Option<u32>,
    room: &[u64],
) {
    let (block, drives) = (reader_block(reader), reader.drives().len());
    size_transit(config, layout, placement, block, drives, slots, room);
}

/// [`plan_transit`] for files read in blocks of `block` bytes from `drives` drives: what VRAM
/// holds counts each expert once ([`Layout::vram_held`]), and the slots of the tier in RAM
/// are laid out as the store lays them out ([`Layout::ram_slots`]), so that staging never
/// takes the two rounds the store plans the tier with.
fn size_transit(
    config: &mut StoreConfig,
    layout: &Layout,
    placement: &Placement,
    block: u64,
    drives: usize,
    slots: Option<u32>,
    room: &[u64],
) {
    // The MTP block's experts are a layer of the tiers beside the model's.
    let mtp = layout.mtp.map_or(0, |(_, bytes)| bytes);
    config.plan_transit(&TransitSizing {
        layers: &layout.specs,
        ram_slots: &layout.ram_slots(block),
        expert_bytes: layout.expert_bytes + mtp,
        vram_held: layout.vram_held(placement, &config.vram_bytes),
        n_experts: layout.shapes[0].n_experts,
        per_layer: layout.per_layer,
        drives,
        slots,
        room,
    });
}

/// The slots of one device: its pools and tables, and the host shares that
/// let the CPU compute what a layer misses, reserved in the device's ledger
/// and in `pinned`; `devices` are the model's, which may write into the
/// pools' memory while it is lent. Of the pools' bytes, `now` have memory behind them at
/// the start ([`Slots::new`]; `u64::MAX`: all of them).
#[allow(clippy::too_many_arguments)]
pub(super) fn device_slots<B: MixtureGpu>(
    device: &B::Device,
    devices: &[B::Device],
    ledger: &mut Ledger,
    pinned: &mut Ledger,
    pools: &[(u64, u32)],
    layout: &Layout,
    serve: Serve,
    rows: u32,
    now: u64,
) -> Result<Slots<B>, Error> {
    let mut slots = Slots::<B>::new(
        device,
        devices,
        ledger,
        pinned,
        pools,
        layout.shapes.len(),
        layout.shapes[0].n_experts,
        now,
    )?;
    if serve != Serve::Stream {
        slots.add_host_shares(ledger, pinned, layout.shapes[0].host_share_bytes(rows))?;
    }
    Ok(slots)
}

/// Where the experts of the layers of `part` are on its device.
pub(super) fn places<B: MixtureGpu>(
    store: &ExpertStore<Slots<B>>,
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

/// What a waiting fill still has to bring: the first unfinished layer and its device, the
/// open lists, the experts left in them, the fill's reads and uploads, the store's reads and
/// copies, and whether the store is settled.
fn fill_waiting_line(
    first: Option<(usize, usize)>,
    lists: (usize, usize),
    left: usize,
    fill: (usize, usize),
    store: (usize, usize),
    settled: bool,
) -> String {
    let (open, all) = lists;
    let (reads, uploads) = fill;
    let (store_reads, copies) = store;
    let at = match first {
        Some((layer, device)) => format!("at layer {layer} on device {device}"),
        None => "at no layer".to_owned(),
    };
    format!(
        "{at}: {open} of {all} lists are open with {left} experts left; on their way: {reads} \
         reads and {uploads} uploads of the fill, {store_reads} reads and {copies} copies in \
         the store; the store is {}settled",
        if settled { "" } else { "not " },
    )
}

/// How long the fill may stand still before it says what it waits for.
const FILL_WAIT_WARN: Duration = Duration::from_secs(5);
/// The first MoE layers whose experts a token remembers from its last route,
/// for reading ahead the experts of drafted tokens: router predictions reach
/// only layers after a routed layer, not the first ones.
const AHEAD_LAYERS: usize = 2;
/// The most tokens a layer's route memory keeps; the oldest are forgotten.
const AHEAD_TOKENS: usize = 2048;

/// What each token last picked in a layer (the route memory of the read ahead).
#[derive(Debug, Default)]
struct TokenRoutes {
    experts: HashMap<u32, Vec<u32>>,
    order: VecDeque<u32>,
}

impl TokenRoutes {
    fn remember(&mut self, token: u32, experts: Vec<u32>) {
        if experts.is_empty() {
            return;
        }
        if !self.experts.contains_key(&token) {
            while self.order.len() >= AHEAD_TOKENS {
                if let Some(old) = self.order.pop_front() {
                    self.experts.remove(&old);
                }
            }
            self.order.push_back(token);
        }
        self.experts.insert(token, experts);
    }

    fn lookup(&self, token: u32) -> Option<&[u32]> {
        self.experts.get(&token).map(Vec::as_slice)
    }
}

/// The experts to guess for the drafted nodes in `layer` from the online
/// route memory of the first [`AHEAD_LAYERS`], by path chance.
fn ahead_experts(
    nodes: &[(u32, u32, f32)],
    layer: usize,
    routes: Option<&TokenRoutes>,
    cap: usize,
) -> Vec<u32> {
    let _ = layer;
    let mut want: Vec<(f32, u32)> = Vec::new();
    let add = |expert: u32, chance: f32, want: &mut Vec<(f32, u32)>| match want
        .iter_mut()
        .find(|(_, e)| *e == expert)
    {
        Some((best, _)) => *best = best.max(chance),
        None => want.push((chance, expert)),
    };
    for &(_, token, chance) in nodes {
        if let Some(experts) = routes.and_then(|r| r.lookup(token)) {
            for &expert in experts {
                add(expert, chance, &mut want);
            }
        }
    }
    want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    want.into_iter().take(cap).map(|(_, expert)| expert).collect()
}

/// The expert store and the route records that feed it.
pub(super) struct Feed<B: MixtureGpu = Cuda> {
    pub store: ExpertStore<Slots<B>>,
    boards: Vec<Arc<Board<B>>>,
    /// The first layer of every part, by its number among the layers with experts.
    firsts: Vec<usize>,
    layout: Layout,
    used: u32,
    rows: u32,
    /// The sequences a wide step could not compute as asked ([`Feed::fault`]).
    faults: std::sync::Mutex<Vec<ares_runtime::SequenceFault>>,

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
    /// The tokens of the rows of the running step, for the route memory.
    row_tokens: Vec<u32>,
    /// Per store layer, the experts tokens last picked there, for the first
    /// MoE layers ([`AHEAD_LAYERS`]).
    routes: Vec<TokenRoutes>,
    /// The drafted nodes of the next round's tree, to guess their experts at
    /// the start of the step ([`Feed::queue_draft_ahead`]).
    draft_nodes: Vec<(u32, u32, f32)>,
    /// Whether the model offers draft trees; false keeps no route memory.
    trees: bool,
    /// The pruning of the routers, when the model prunes (`prune.rs`).
    prune: Option<FeedPrune<B>>,
    /// Where the lines of a fill that stands still go.
    log: Option<Log>,
}

/// What the store's side of pruning keeps: the mask it writes at the start
/// of a step, which experts each part owns, and the counts.
struct FeedPrune<B: MixtureGpu = Cuda> {
    mask: Arc<PruneMask<B>>,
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

impl<B: MixtureGpu> Feed<B> {
    /// Ends the sequence of `fault.slot` after the step, for the first fault found in it
    /// (`ares_runtime::DeviceModel::sequence_faults`): the step goes on for the others.
    pub(super) fn fault(&self, fault: ares_runtime::SequenceFault) {
        let mut faults = self.faults.lock().unwrap_or_else(|e| e.into_inner());
        ares_runtime::SequenceFault::add_to(&mut faults, fault);
    }

    /// The faults of [`Feed::fault`] since the last call.
    pub(super) fn take_faults(&self) -> Vec<ares_runtime::SequenceFault> {
        std::mem::take(&mut *self.faults.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn new(
        store: ExpertStore<Slots<B>>,
        boards: Vec<Arc<Board<B>>>,
        firsts: Vec<usize>,
        layout: Layout,
        used: u32,
        trees: bool,
    ) -> Self {
        let route_layers = if trees { layout.specs.len() } else { 0 };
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
            faults: std::sync::Mutex::new(Vec::new()),
            groups: Vec::new(),
            wide: WideStats::default(),
            mtp: false,
            row_tokens: Vec::new(),
            routes: (0..route_layers).map(|_| TokenRoutes::default()).collect(),
            draft_nodes: Vec::new(),
            trees,
            prune: None,
            log: None,
        }
    }

    /// Sets where the lines of a fill that stands still go.
    pub(super) fn set_log(&mut self, log: Option<Log>) {
        self.log = log;
    }

    /// The model prunes: `mask` is the one its parts copy at the start of a
    /// step, which the store writes from here on. With every device on every
    /// layer, `owner` is the mixer's index and, per layer and expert, the device
    /// that owns the expert ([`super::Placement::owners`]).
    pub(super) fn set_prune(
        &mut self,
        mask: Arc<PruneMask<B>>,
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

    /// The layer of the store that the `layer`-th layer with experts of part `index` is.
    pub(super) fn store_layer(&self, index: usize, layer: usize) -> usize {
        self.layout.store_layer(index, self.firsts[index] + layer)
    }

    /// The board of part `index`.
    pub(super) fn board(&self, index: usize) -> Arc<Board<B>> {
        self.boards[index].clone()
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The layers with experts that part `index` runs, when each part holds a range of
    /// layers.
    pub(super) fn part_layers(&self, index: usize) -> std::ops::Range<usize> {
        let end = self
            .firsts
            .get(index + 1)
            .copied()
            .unwrap_or(self.layout.model_layers().len() / self.layout.per_layer.max(1));
        self.firsts[index]..end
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
    /// left experts out that the tiers had room for. After 5 s without movement
    /// it logs what is still missing, once a standstill, and once more when [`START_STALL`] is
    /// over and it gives up.
    fn fill_lists(&mut self, lists: &[(usize, Vec<u32>)]) -> Result<(), Error> {
        let mut fill = self.store.plan_listed_fill(lists, FillOrder::File);
        let mut seen = (usize::MAX, Instant::now());
        let mut warned = false;
        loop {
            self.store.advance_fill(&mut fill, FillPace::START)?;
            let settled = self.store.is_settled();
            if fill.is_done() && settled {
                return Ok(());
            }
            let left = fill.left() + usize::from(!settled);
            if left != seen.0 {
                seen = (left, Instant::now());
                warned = false;
            } else {
                let waited = seen.1.elapsed();
                if !warned && waited >= FILL_WAIT_WARN {
                    if let Some(log) = &self.log {
                        log(&format!(
                            "the expert fill has waited {} s {}",
                            FILL_WAIT_WARN.as_secs(),
                            self.fill_waiting(lists, &fill)
                        ));
                    }
                    warned = true;
                }
                if waited > START_STALL {
                    if let Some(log) = &self.log {
                        log(&format!(
                            "the expert fill is given up after {} s without movement, and what it \
                             left out is read when a step picks it: {}",
                            START_STALL.as_secs(),
                            self.fill_waiting(lists, &fill)
                        ));
                    }
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// What the fill `fill` of `lists` still waits for.
    fn fill_waiting(&self, lists: &[(usize, Vec<u32>)], fill: &TierFill) -> String {
        let waiting = fill.waiting();
        let (read_layers, copy_layers, copies) = self.store.on_its_way();
        let first_layer = waiting
            .first()
            .map(|(layer, ..)| *layer)
            .or_else(|| read_layers.first().copied())
            .or_else(|| copy_layers.first().copied());
        let first = first_layer.map(|layer| (layer, self.store.place(layer).0));
        let left: usize = waiting.iter().map(|(_, lists, _, _)| *lists).sum();
        let reads: usize = waiting.iter().map(|(_, _, reads, _)| *reads).sum();
        let uploads: usize = waiting.iter().map(|(_, _, _, uploads)| *uploads).sum();
        fill_waiting_line(
            first,
            (waiting.len(), lists.len()),
            left,
            (reads, uploads),
            (read_layers.len(), copies.iter().sum()),
            self.store.is_settled(),
        )
    }

    /// Brings the experts of the MTP block into the tiers as far as its
    /// slots go, before the first step: the block's router runs for every
    /// link of a chain, and the first chains of a server decide what the
    /// conductor takes a link to cost. No step may run meanwhile.
    pub(super) fn fill_mtp(&mut self) -> Result<(), Error> {
        if !self.mtp {
            return Ok(());
        }
        let n_experts = self.layout.shapes[0].n_experts as usize;
        let (vram, ram) = self.store.slots(0);
        let order: Vec<u32> = (0..(vram + ram).min(n_experts) as u32).collect();
        self.fill_lists(&[(0, order)])?;
        self.store.take_stats();
        Ok(())
    }

    /// The route memory of the read ahead: the first MoE layers remember, per
    /// token, the experts its row picked, from the route records the parts
    /// left.
    fn remember_routes(&mut self, at: usize) {
        if !self.trees {
            return;
        }
        let base = self.layout.base;
        if self.rows > MAX_BATCH || at < base {
            return;
        }
        let per = self.layout.per_layer;
        if (at - base) / per >= AHEAD_LAYERS {
            return;
        }
        let mut by_token: HashMap<u32, Vec<u32>> = HashMap::new();
        for group in &self.groups {
            let mut rows = group.rows;
            while rows != 0 {
                let row = rows.trailing_zeros() as usize;
                rows &= rows - 1;
                if let Some(&token) = self.row_tokens.get(row) {
                    by_token.entry(token).or_default().push(group.expert);
                }
            }
        }
        for (token, mut experts) in by_token {
            experts.sort_unstable();
            experts.dedup();
            self.routes[at].remember(token, experts);
        }
    }

    /// Queues the experts the route memory says the drafted nodes of the next
    /// round's tree pick in the first MoE layers, likeliest path first, as
    /// guesses of the store, and starts the reads that can start now.
    fn queue_draft_ahead(&mut self) -> Result<(), Error> {
        let nodes = std::mem::take(&mut self.draft_nodes);
        if !self.trees || nodes.is_empty() {
            return Ok(());
        }
        let model_layers =
            self.layout.specs.len().saturating_sub(self.layout.base) / self.layout.per_layer.max(1);
        let layers = AHEAD_LAYERS.min(model_layers);
        let cap = (self.used as usize).saturating_mul(2).max(1);
        for layer in 0..layers {
            for part in 0..self.layout.per_layer {
                let at = self.layout.store_layer(part, layer);
                let experts = ahead_experts(&nodes, layer, Some(&self.routes[at]), cap);
                if !experts.is_empty() {
                    self.store.guess_experts(at, &experts);
                }
            }
        }
        self.store.poll().map_err(|e| Error::invalid(e.to_string()))?;
        Ok(())
    }

    /// The next round verifies these drafted tree nodes (previous token, token,
    /// path chance): remembered until its step begins.
    pub(super) fn draft_ahead(&mut self, nodes: &[(u32, u32, f32)]) {
        self.draft_nodes.clear();
        if self.trees {
            self.draft_nodes.extend_from_slice(nodes);
        }
    }

    /// A step of `rows` rows begins: its routers have not run.
    pub(super) fn begin_step(&mut self, rows: u32, tokens: &[u32]) -> Result<(), Error> {
        self.rows = rows;
        self.row_tokens.clear();
        if self.trees {
            self.row_tokens.extend_from_slice(tokens);
        }
        self.followed.fill(0);
        self.ahead_followed.fill(0);
        self.store.begin_step()?;
        self.queue_draft_ahead()?;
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

    /// A number that changes when a [`Feed::pump`] had something to do: a route record or a
    /// layer's predictions followed, an expert read, uploaded, published where it lies, moved out,
    /// or computed and its sums sent.
    pub(super) fn moved(&self) -> u64 {
        let stats = self.store.stats();
        let layers: usize = self.followed.iter().chain(&self.ahead_followed).sum();
        layers as u64
            + stats.uploads
            + stats.demand_reads
            + stats.guess_reads
            + stats.far_published
            + stats.demotions
            + stats.cpu_jobs
            + stats.cpu_ms.len() as u64
            + stats.transit_uploads
            + stats.transit_reads
            + stats.transit_ahead_reads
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
        for index in 0..self.boards.len() {
            let board = self.boards[index].clone();
            while self.followed[index] < enqueued[index] {
                let i = self.followed[index];
                if !board.arrived(i)? {
                    break;
                }
                let record = RouteRecord::parse(board.record(i), self.used, self.rows)
                    .ok_or_else(|| Error::invalid("a route record that is none"))?;
                let at = self.store_layer(index, i);
                self.groups.clear();
                self.groups.extend(record.groups());
                self.remember_routes(at);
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

    /// Whether the store has handed over every expert the record of layer `i` of part `index`
    /// misses ([`ExpertStore::misses_handed`]); when it has, work enqueued on `stream` from now
    /// on waits for those copies ([`Slots::hand_over`]). The record must have been followed.
    pub(super) fn hand_over(
        &mut self,
        index: usize,
        i: usize,
        stream: &B::Stream,
    ) -> Result<bool, Error> {
        let at = self.store_layer(index, i);
        if !self.store.misses_handed(at) {
            return Ok(false);
        }
        let (device, _) = self.store.place(at);
        self.store.device_mut(device).hand_over(stream)?;
        Ok(true)
    }

    /// Which of the `layers` layers of part `index` need nothing of the host in the step just
    /// begun and are enqueued ahead of it ([`ExpertStore::run_ahead`]); where any is, work enqueued on `stream` from now
    /// on waits for what the store has enqueued so far, which such a layer rests on.
    pub(super) fn layers_ahead(
        &mut self,
        index: usize,
        layers: usize,
        stream: &B::Stream,
    ) -> Result<Vec<bool>, Error> {
        let at: Vec<usize> = (0..layers).map(|i| self.store_layer(index, i)).collect();
        let ahead: Vec<bool> = at.iter().map(|layer| self.store.run_ahead(*layer)).collect();
        if let Some(i) = ahead.iter().position(|ahead| *ahead) {
            let (device, _) = self.store.place(at[i]);
            self.store.device_mut(device).hand_over(stream)?;
        }
        Ok(ahead)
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
        let at = self.store_layer(index, followed - 1);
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

    /// What wide steps found and waited for since the last [`Feed::take_wide`], left in place.
    pub(super) fn wide(&self) -> &WideStats {
        &self.wide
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
pub(super) fn build_store<B: MixtureGpu>(
    plan: StorePlan,
    layout: &Layout,
    map: ExpertMap,
    reader: Reader,
    slots: Vec<Slots<B>>,
    region: HostRegion,
    cpu: Option<(CpuPool, Serve)>,
) -> Result<ExpertStore<Slots<B>>, Error> {
    if let Some((pool, _)) = &cpu {
        // The I/O thread runs where no worker spins.
        reader.run_on(pool.free_cpus())?;
    }
    let mut store = ExpertStore::new(plan, map, reader, slots, region)?;
    // The many-row kernels hold a float expert's weights as f16: an expert with a weight
    // beyond its range is found when it is read (#76), and a wide step refuses it by name
    // (`misses.rs`). The decode kernels and the CPU compute it as stored.
    let shapes: Vec<ExpertShape> = layout.shapes.clone();
    let floats = checked_float;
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
        store.enable_cpu(pool, layout.shapes.clone(), layout.factors.clone(), serve)?;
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
pub(super) fn price_in_ram<B: MixtureGpu>(
    devices: &[B::Device],
    layout: &Layout,
    in_ram: InRam,
    serve: Serve,
    ram: Option<&ares_runtime::PinnedRam>,
) -> Result<Vec<Option<Result<InRamPrice, String>>>, Error> {
    let in_ram = in_ram.insisted(B::READS_IN_RAM);
    let mut prices = Vec::new();
    for (d, device) in devices.iter().enumerate() {
        let shape = first_shape(layout, d);
        let Some(shape) = shape.filter(|_| in_ram == InRam::Measured && serve == Serve::Measured)
        else {
            prices.push(None);
            continue;
        };
        if !B::READS_IN_RAM {
            prices.push(Some(Err(format!("{} reads no experts where they lie in RAM", B::NAME))));
            continue;
        }
        let bytes = B::ExpertKernels::price_in_ram_bytes(&shape);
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
        let price = B::ExpertKernels::load(device)?.price_in_ram(&shape)?;
        drop(booked);
        prices.push(Some(Ok(price)));
    }
    Ok(prices)
}

/// Whether an expert read where it lies in RAM costs a layer no more than serving it over the
/// link or on the CPU (`cpu` seconds) would ([`decide_in_ram`]). The CPU's job comes after the
/// same reaction of the host as an upload.
fn in_place_pays(price: &InRamPrice, cpu: f64) -> bool {
    let react = (price.served - price.upload).max(0.0);
    price.in_place <= price.served.min(react + cpu)
}

/// Decides for every device of `store` (`devices[d]` its device) whether its decode kernels read
/// the misses the RAM tier holds where they lie, over the link (#219, `expert_store/far.rs`),
/// and has the store do so where they do. With [`InRam::Measured`] (the engine's way) a device
/// reads in place where an expert read so costs a layer of one row no more than serving it over
/// the link would (its upload once the host has seen the step get there, `prices[d]` of
/// [`price_in_ram`]), nor the CPU's job of it (the store's cost model) after the same reaction
/// of the host. Only where the store serves its misses by the measured costs
/// ([`Serve::Measured`]). Returns a line for the log per device that measured, or that a test
/// switch decided for ([`InRam::insisted`]).
pub(super) fn decide_in_ram<B: MixtureGpu>(
    store: &mut ExpertStore<Slots<B>>,
    devices: &[B::Device],
    layout: &Layout,
    in_ram: InRam,
    prices: &[Option<Result<InRamPrice, String>>],
) -> Result<Vec<String>, Error> {
    let asked = in_ram;
    let in_ram = asked.insisted(B::READS_IN_RAM);
    let mut lines = Vec::new();
    for (d, device) in devices.iter().enumerate() {
        let Some(shape) = first_shape(layout, d) else { continue };
        let on = match in_ram {
            InRam::Always if !B::READS_IN_RAM => {
                return Err(Error::invalid(format!(
                    "{}{}: the experts cannot be read where they lie in RAM on {} (#214)",
                    device.backend_name(),
                    device.ordinal(),
                    device.backend_name()
                )));
            }
            InRam::Always => true,
            InRam::Never => false,
            InRam::Measured if store.serve() != Serve::Measured => false,
            InRam::Measured => match prices.get(d).cloned().flatten() {
                None => false,
                Some(Err(e)) => {
                    lines.push(format!(
                        "experts in RAM on {}{}: not measured ({e}): uploaded or computed",
                        device.backend_name(),
                        device.ordinal()
                    ));
                    false
                }
                Some(Ok(price)) => {
                    let cpu = store
                        .cost_model()
                        .and_then(|m| m.job_time((shape.gate_ty, shape.down_ty), 1))
                        .unwrap_or(f64::INFINITY);
                    let on = in_place_pays(&price, cpu);
                    lines.push(format!(
                        "experts in RAM on {}{}: one read where it lies costs a layer of one \
                         row {:.0} us, served over the link {:.0} us (its upload {:.0} us), on \
                         the CPU {:.0} us and the host's reaction ({:.2} MiB an expert): {}",
                        device.backend_name(),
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
        if in_ram != asked {
            lines.push(format!(
                "experts in RAM on {}{}: not measured, a test switch says: {}",
                device.backend_name(),
                device.ordinal(),
                if on { "read where they lie" } else { "uploaded or computed" }
            ));
        }
        if on {
            store.read_in_ram(d, true)?;
            if device.expert_handoff() != ares_gpu::ExpertHandoff::Device {
                store.watch_complete_layers(ares_gpu::split_steps_run_ahead());
            }
        }
    }
    Ok(lines)
}

impl<B: MixtureGpu> FeedPrune<B> {
    /// Counts what the router of `layer` (store layer `at`, on part `index`)
    /// pruned in the record, and gives the picks it left out or stood an
    /// expert in for their heat: the router wanted them, and the tiers are to
    /// learn that, so that a text's experts come in between steps.
    fn follow(
        &mut self,
        store: &mut ExpertStore<Slots<B>>,
        at: usize,
        index: usize,
        layer: usize,
        record: &RouteRecord<'_>,
        groups: &[RouteGroup],
    ) {
        let n = self.n_experts;
        let owned = |e: u32| match &self.owner {
            None => true,
            Some((_, owner)) => usize::from(owner[layer * n + e as usize]) == index,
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

#[cfg(test)]
mod tests {
    use ares_core::GgmlType;
    use ares_gpu::Route;

    use super::super::part::Options;
    use super::super::placement::{DeviceMemory, DevicePlan, TensorChoice, TensorPlan};
    use super::*;
    use crate::mixture::describe;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// Two devices that share every layer, each owning half of every layer's experts.
    fn two_devices_on_every_layer(n_layer: usize) -> Placement {
        let device = |head| DevicePlan {
            layers: 0..n_layer,
            head,
            weights: 0,
            state: 0,
            pools: 0,
            step: 0,
            slots: 0,
            room: 0,
            experts: 0,
        };
        let choice = TensorChoice {
            mixer: 0,
            core_share: 0.5,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        Placement {
            devices: vec![device(true), device(false)],
            tensor: Some(TensorPlan {
                mixer: 0,
                shares: vec![Vec::new(), Vec::new()],
                expert_share: vec![0.5, 0.5],
                owners: None,
                choice,
                route: Route::Peer,
                routes: vec![Route::Peer; 2],
                reads: Vec::new(),
            }),
            trial: None,
            layers: None,
        }
    }

    /// The layout of Qwen4-35B-A3B in IQ3_XXS on two devices that share every layer: 40
    /// layers of 256 experts, each layer once per device, and the MTP block's layer of Q8_0
    /// experts on device 0.
    fn layout_35b_on_two_devices() -> Layout {
        let shape = |ty| ExpertShape {
            n_embd: 2048,
            n_ff: 512,
            n_experts: 256,
            top_k: 8,
            gate_ty: ty,
            down_ty: ty,
            form: ares_cuda::ExpertForm::PLAIN,
        };
        let spec = |device, shape: &ExpertShape, drafter| LayerSpec {
            device,
            offsets: [0, shape.up_offset().unwrap(), shape.down_offset().unwrap()],
            slot_bytes: shape.slot_bytes().unwrap(),
            drafter,
        };
        let (model, mtp) = (shape(GgmlType::IQ3_XXS), shape(GgmlType::Q8_0));
        let mut specs = vec![spec(0, &mtp, true)];
        let mut shapes = vec![mtp];
        for at in 0..80 {
            specs.push(spec(at % 2, &model, false));
            shapes.push(model);
        }
        let slot = model.slot_bytes().unwrap();
        Layout {
            specs,
            factors: vec![None; shapes.len()],
            shapes,
            per_layer: 2,
            expert_bytes: 40 * 256 * slot,
            base: 1,
            mtp: Some((0, 256 * mtp.slot_bytes().unwrap())),
            model_layers: (0..40).collect(),
        }
    }

    /// The model layer of a pass's layer with experts maps through the layers with experts,
    /// with a gap where the model has none.
    #[test]
    fn a_layer_with_experts_maps_to_its_model_layer() {
        let layout = Layout { model_layers: vec![1, 2, 4], ..layout_35b_on_two_devices() };
        assert_eq!(
            (layout.moe_layer(0), layout.moe_layer(2), layout.moe_layer(3)),
            (Some(1), Some(4), None)
        );
    }

    /// A tester's two RTX 3060 under a tensor split of the 35B could not load (2026-12-09):
    /// each device's room passed its share of the experts, the slots each device's room holds
    /// were summed as if each could hold every expert, so the tier wanted nothing, and its
    /// floor of 64 MiB was below the store's two slots of each of the 81 layers (181 MiB).
    /// What the slots hold counts each expert once, on its owner; the tier wants the margin
    /// of the experts that VRAM holds whole, and never less than the store's floor.
    #[test]
    fn a_tensor_split_counts_every_expert_once_and_the_tier_keeps_the_stores_floor() {
        let layout = layout_35b_on_two_devices();
        let placement = two_devices_on_every_layer(40);
        let all = layout.expert_bytes + layout.mtp.unwrap().1;
        let block = 4096;

        // Room for 7 GiB of slots on each device: more than its half of 11.7 GiB.
        let vram = layout.slot_vram(&placement, &[7 * GIB, 7 * GIB]);
        assert_eq!(vram, [7 * GIB, 7 * GIB], "a device may hold more of a layer than its share");
        let held = layout.vram_held(&placement, &vram);
        assert!(held <= all + (all >> 6), "{held} of {all}: every expert counted once");
        assert!(held >= all - all / 50, "{held} of {all}: VRAM holds nearly every expert");
        let want = layout.ram_wanted(&placement, &vram, block);
        let floor = layout.ram_floor(block);
        // Two slots of every layer as the store lays them out, the MTP block's in both rounds.
        let stride = |ty: GgmlType| {
            let len = ty.bytes_for(2048 * 512).unwrap() as usize;
            ram_matrix_bytes(len, block as usize) as u64
        };
        let (model_slot, mtp_slot) = (3 * stride(GgmlType::IQ3_XXS), 3 * stride(GgmlType::Q8_0));
        let stores_floor = 2 * (80 * model_slot + 2 * mtp_slot);
        assert!(stores_floor > 181 * MIB, "{} MiB", stores_floor / MIB);
        assert!(floor >= stores_floor, "{} MiB of {} MiB", floor / MIB, stores_floor / MIB);
        assert!(want >= floor, "{} MiB, floor {} MiB", want / MIB, floor / MIB);
        // The margin of the experts held whole: a sixteenth of them less a sixty-fourth.
        assert!(want >= all * 3 / 64 - MIB, "{} MiB", want / MIB);

        // Room for less than each share: the slots hold what the rooms hold.
        let vram = layout.slot_vram(&placement, &[4 * GIB, 3 * GIB]);
        assert_eq!(layout.vram_held(&placement, &vram), 7 * GIB);
        // The rest of the experts with their margin, in slots in RAM: blocks of 4 KiB add a
        // few per cent to experts of these sizes.
        let want = layout.ram_wanted(&placement, &vram, block);
        let bytes = all + (all >> 4) - 7 * GIB;
        assert!(want >= bytes && want <= bytes + bytes / 20, "{want} for {bytes}");
    }

    /// Float experts the store checks for weights beyond f16 (BF16 here) have a slot in RAM
    /// each, also where VRAM holds every one: a wide step gives such an expert to the CPU's
    /// share, which reads it from RAM. Since the floor became the store's own the tier of a
    /// small BF16 model held a few of them, and a wide step refused the rest (#76, #166).
    #[test]
    fn float_experts_have_a_slot_in_ram_wherever_vram_holds_them() {
        let dir = std::env::temp_dir().join(format!("tierfloat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("float.gguf");
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (64, 64);
        std::fs::write(&path, synthetic.bytes_with_experts(GgmlType::BF16, GgmlType::BF16))
            .unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let reader = Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let block = read_block(&gguf, None, &ModelCopies::default()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let (architecture, c) = describe(&gguf).unwrap();
        let w = (architecture.tensors)(&gguf).unwrap();
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let choice = TensorChoice {
            mixer: 0,
            core_share: 0.5,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        let memory = [GIB, GIB].map(|budget| DeviceMemory::cuda(budget, 46));
        let placement =
            Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
        let (layout, map) = Layout::new(&gguf, &c, &w, &placement, None).unwrap();
        let vram = layout.slot_vram(&placement, &[GIB, GIB]);
        assert!(layout.vram_held(&placement, &vram) >= layout.expert_bytes, "VRAM holds all");
        let slot = layout.ram_slots(block)[layout.base];
        let experts = (c.n_moe() * c.experts().count) as u64;
        let want = layout.ram_wanted(&placement, &vram, block);
        let staging = layout.ram_staging(block);
        assert!(want >= experts * slot + staging, "{want} for {experts} slots of {slot}");
        // The store plans a tier of that want with a RAM slot for every expert of each layer,
        // staging taken out.
        let mut config = StoreConfig::new(1, c.experts().used as u32, vram.clone(), want);
        config.cpu_serves = true;
        config.drafter_rounds = layout.per_layer;
        size_transit(&mut config, &layout, &placement, block, 1, None, &[GIB, GIB]);
        let plan = StorePlan::new(config, &map, &reader, &layout.specs, None).unwrap();
        // Under the tensor split each device's share of a layer has its own CPU share, which
        // reads its own slots: each has a slot for every expert.
        for layer in 0..c.n_layer() {
            for d in 0..layout.per_layer {
                let ram = plan.slots(layout.store_layer(d, layer)).1;
                assert!(ram >= c.experts().count, "layer {layer} device {d}: {ram} slots in RAM");
            }
        }
    }

    /// The floor of the tier is the store's: a tensor split of a small model, read from its
    /// file, plans its store with a tier of two rounds of slots in RAM and refuses one of a
    /// byte less; the tier wants at least that whatever VRAM holds. Wide steps take their
    /// staging out of the tier, but never what the store needs: it plans a tier of its floor
    /// read from one drive or two, and one of two rounds and two slots of staging.
    #[test]
    fn the_tiers_floor_is_what_the_store_plans_with() {
        let dir = std::env::temp_dir().join(format!("tierfloor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("small.gguf");
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (64, 64);
        std::fs::write(&path, synthetic.bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let reader = Reader::open_gguf(&gguf, ares_io::Config::default()).unwrap();
        let block = read_block(&gguf, None, &ModelCopies::default()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(block, reader_block(&reader));

        let (architecture, c) = describe(&gguf).unwrap();
        let w = (architecture.tensors)(&gguf).unwrap();
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let choice = TensorChoice {
            mixer: 0,
            core_share: 0.5,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        let memory = [GIB, GIB].map(|budget| DeviceMemory::cuda(budget, 46));
        let placement =
            Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
        let (layout, map) = Layout::new(&gguf, &c, &w, &placement, None).unwrap();
        let vram = layout.slot_vram(&placement, &[GIB, GIB]);
        let config = |ram| {
            let mut config = StoreConfig::new(1, c.experts().used as u32, vram.clone(), ram);
            config.cpu_serves = true;
            config.drafter_rounds = layout.per_layer;
            config
        };
        let plan = |config| StorePlan::new(config, &map, &reader, &layout.specs, None);
        let round = layout.ram_round(block);
        assert!(plan(config(2 * round)).is_ok());
        assert!(plan(config(2 * round - 1)).is_err());
        assert!(layout.ram_floor(block) >= 2 * round);
        assert!(layout.ram_wanted(&placement, &vram, block) >= layout.ram_floor(block));
        // Without slots in VRAM the tier wants a slot in RAM for every expert, whose blocks
        // make it more than an expert of this small model: with 4 KiB blocks far more than the
        // expert and its sixteenth it once wanted (and the tests that read every miss from RAM
        // read some from disk). How much more depends on the drive's block, which is 512 bytes
        // on CI's drive and a byte on a tmpfs.
        let none = layout.slot_vram(&placement, &[0, 0]);
        let experts = layout.expert_bytes / layout.specs[layout.base].slot_bytes;
        let slot = layout.ram_slots(block)[layout.base];
        let bytes = layout.specs[layout.base].slot_bytes;
        assert!(slot > bytes, "{slot} for {bytes}");
        let want = layout.ram_wanted(&placement, &none, block);
        assert!(want >= experts * slot, "{want} for {experts} slots of {slot}");

        // A slot of staging is as large as a RAM slot, larger than the slot in VRAM that staging
        // was once counted in (with a tier of the two rounds the store needs counted in those).
        let stage = layout.ram_slots(block).into_iter().max().unwrap();
        assert!(stage > layout.specs[0].slot_bytes, "{stage} {:?}", layout.specs[0]);
        for (ram, drives) in [(layout.ram_floor(block), 1), (layout.ram_floor(block), 2)]
            .into_iter()
            .chain([(2 * round + 2 * stage, 1)])
        {
            let mut wide = config(ram);
            size_transit(&mut wide, &layout, &placement, block, drives, None, &[GIB, GIB]);
            let staging = wide.staging_slots;
            assert!(staging >= 2, "{ram} bytes, {drives} drives: {staging} slots of staging");
            let refused = plan(wide).err().map(|e| e.to_string());
            assert!(
                refused.is_none(),
                "{ram} bytes, {drives} drives, {staging} slots: {refused:?}"
            );
        }
    }
}

#[cfg(test)]
mod waiting_tests {
    use super::*;

    #[test]
    fn a_fill_that_stands_still_names_the_layer_the_device_the_lists_and_the_reads() {
        let line = fill_waiting_line(Some((7, 1)), (3, 5), 42, (4, 2), (6, 1), false);
        assert!(line.contains("layer 7 on device 1"), "{line}");
        assert!(line.contains("3 of 5 lists are open with 42 experts left"), "{line}");
        assert!(line.contains("4 reads and 2 uploads of the fill"), "{line}");
        assert!(line.contains("6 reads and 1 copies in the store"), "{line}");
        assert!(line.contains("the store is not settled"), "{line}");
        let line = fill_waiting_line(None, (0, 0), 0, (0, 0), (0, 0), true);
        assert!(line.contains("at no layer"), "{line}");
        assert!(line.contains("the store is settled"), "{line}");
    }
}

#[cfg(test)]
mod in_ram_tests {
    use super::*;

    /// An expert in place against one served, of the measured prices in microseconds.
    fn pays(in_place: f64, upload: f64, served: f64, cpu: f64) -> bool {
        let price = InRamPrice {
            in_place: in_place * 1e-6,
            upload: upload * 1e-6,
            served: served * 1e-6,
            expert_bytes: 2 << 20,
        };
        in_place_pays(&price, cpu * 1e-6)
    }

    #[test]
    fn an_expert_is_read_in_place_where_serving_it_costs_more() {
        assert!(pays(50.0, 79.0, 95.0, 77.0));
        assert!(!pays(108.0, 81.0, 100.0, 150.0), "the upload costs less");
        assert!(!pays(108.0, 81.0, 120.0, 60.0), "the CPU costs less");
        // Kernels that wait overlap the upload with the experts that are there.
        assert!(!pays(50.0, 79.0, 45.0, 77.0));
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;

    #[test]
    fn a_token_keeps_its_last_experts_until_forgotten() {
        let mut routes = TokenRoutes::default();
        routes.remember(7, vec![2, 5]);
        assert_eq!(routes.lookup(7), Some(&[2u32, 5][..]));
        assert_eq!(routes.lookup(8), None);
        routes.remember(7, vec![3]);
        assert_eq!(routes.lookup(7), Some(&[3u32][..]));
        routes.remember(9, Vec::new());
        assert_eq!(routes.lookup(9), None);
        // The oldest tokens leave when the memory is full.
        let mut routes = TokenRoutes::default();
        for token in 0..AHEAD_TOKENS as u32 {
            routes.remember(token, vec![1]);
        }
        assert!(routes.lookup(0).is_some());
        routes.remember(AHEAD_TOKENS as u32, vec![1]);
        assert_eq!(routes.lookup(0), None);
        assert!(routes.lookup(1).is_some());
        assert_eq!(routes.order.len(), AHEAD_TOKENS);
    }
}
