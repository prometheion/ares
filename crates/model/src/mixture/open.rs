//! The stages every way of opening the model's parts goes through: the
//! runtime's device threads, each opening its own part and meeting the others
//! between the stages (`runtime/parts.rs`), the hand-driven [`Session`], which
//! opens every part on one thread, and the trial of the second device's role
//! (`roles.rs`), which opens the parts without a store.
//!
//! In order: a part with its token rows ([`open_part`]); what its device has
//! left for expert slots ([`slot_room`]); the plan of the store
//! ([`store_config`]); the slots and the store (`feed.rs`); the feed with its
//! pruning mask and owners ([`open_feed`]); where the experts are; and, for two
//! devices on every layer, each part's peer ([`connect`]).
//!
//! [`Session`]: super::Session

use std::sync::Arc;
use std::time::Duration;

use ares_core::Ledger;
use ares_gpu::{DevicePtr, ENTRY_CELLS, MAX_BATCH, Route};
use ares_io::Reader;
use ares_runtime::ModelError;
use ares_runtime::expert_store::{ExpertStore, Serve, Slots, StoreConfig};

use super::board::Board;
use super::feed::{Feed, Layout, plan_transit};
use super::invalid;
use super::load::Role;
use super::options::ModelOptions;
use super::part::regions::worker_regions;
use super::part::{Options, Part, PartSetup, PeerLink, Ports};
use super::placement::{MARGIN, PartPlan, Placement};
use super::prune::{self, PruneMask};
use crate::blocks::rows::HostTable;
use crate::mixture::backend::prelude::*;
use crate::pipeline::{Shape, Tensors};

/// Opens the part of device `index` (`device`, booked in `ledger`) as
/// `placement` places it, with the token rows it stages a step's rows from.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_part<B: MixtureGpu>(
    name: &str,
    c: &Shape,
    w: &Tensors<'_>,
    opts: &Options,
    placement: &Placement,
    index: usize,
    device: &B::Device,
    ledger: &mut Ledger,
    rows: &Arc<HostTable>,
) -> Result<Part<B>, ModelError> {
    let PartPlan { role, first, shares, head, peers } = placement.part(c, index);
    let setup = PartSetup { name, index, role, first, shares, head, peers, device, ledger };
    let mut part = Part::open(c, w, opts, setup)?;
    part.set_token_rows(rows.clone());
    Ok(part)
}

/// What a device whose ledger has `free` bytes left has for expert slots: that,
/// less what the store keeps besides its slots (its tables and the host
/// shares the CPU computes through) and the margin the placement counts, and
/// at most `opts.slot_bytes`.
pub(super) fn slot_room(free: u64, layout: &Layout, c: &Shape, opts: &ModelOptions) -> u64 {
    let layers = layout.specs.len() as u64;
    let tables = 4 * layers * c.experts().count as u64;
    let shares = match opts.serve {
        Serve::Stream => 0,
        _ => {
            let rows = opts.part.max_rows.min(MAX_BATCH);
            layers * layout.shapes[0].host_share_bytes(rows).next_multiple_of(16)
        }
    };
    free.saturating_sub(MARGIN + tables + shares).min(opts.slot_bytes.unwrap_or(u64::MAX))
}

/// The plan of the store of `layout`, placed as `placement`, for `vram` bytes
/// of slots on each device and `ram` bytes of the tier in host memory (and the most of them the
/// devices reach): the rows of a decode step, the experts a
/// row picks, the free slots kept per layer, whether the CPU computes what no
/// slot holds, and, for parts that run wide steps, the transit slots and the
/// staging that `room` (each device's [`slot_room`]) has space for; `largest` is the most bytes
/// of one buffer of each device (`ares_gpu::Device::max_buffer_bytes`), which no pool of slots
/// passes (#322).
#[allow(clippy::too_many_arguments)]
pub(super) fn store_config(
    c: &Shape,
    opts: &ModelOptions,
    layout: &Layout,
    placement: &Placement,
    reader: &Reader,
    vram: Vec<u64>,
    (ram, ram_visible): (u64, u64),
    room: &[u64],
    largest: Vec<u64>,
) -> StoreConfig {
    let rows = opts.part.max_rows.min(MAX_BATCH);
    let mut config = StoreConfig::new(rows, c.experts().used as u32, vram, ram);
    config.largest_buffer = largest;
    config.ram_visible = ram_visible;
    if let Some(reserve) = opts.reserve {
        config.vram_reserve = reserve;
    }
    config.cpu_serves = opts.serve != Serve::Stream;
    // The MTP block's layer holds all its experts on one device, where each of the model's
    // layers is shared by `per_layer` devices.
    config.drafter_rounds = layout.per_layer;
    if opts.part.max_rows > MAX_BATCH {
        plan_transit(&mut config, layout, placement, reader, opts.transit, room);
    }
    config
}

/// The feed of `store` for the parts whose route records are on `boards`:
/// reading ahead as `opts` asks, with the routers' pruning mask (made on
/// `device`, which the parts read it from) when the parts prune, and, for two
/// devices on every layer, which of them owns each expert.
/// The feed of the parts and the pruning mask they share, if they prune.
type FeedAndMask<B> = (Feed<B>, Option<Arc<PruneMask<B>>>);

#[allow(clippy::too_many_arguments)]
pub(super) fn open_feed<B: MixtureGpu>(
    store: ExpertStore<Slots<B>>,
    boards: Vec<Arc<Board<B>>>,
    placement: &Placement,
    layout: &Layout,
    c: &Shape,
    opts: &ModelOptions,
    device: &B::Device,
) -> Result<FeedAndMask<B>, ModelError> {
    let firsts = (0..placement.n_devices())
        .map(|d| c.moe_range(0..placement.part(c, d).first).end)
        .collect();
    let mut feed =
        Feed::new(store, boards, firsts, layout.clone(), c.experts().used as u32, opts.part.trees);
    feed.set_read_ahead(opts.read_ahead);
    let mask = match opts.part.prune {
        Some(_) => {
            let mask = Arc::new(PruneMask::new(device, c.n_moe(), c.experts().count)?);
            feed.set_prune(mask.clone(), prune::owners(placement, c), c.experts().count);
            Some(mask)
        }
        None => None,
    };
    if placement.tensor.is_some() {
        feed.set_owners(placement.owners(c));
    }
    Ok((feed, mask))
}

/// What a part of those that share every layer tells the others: where a peer writes to it
/// (its ports, and its mailbox for the peers on the host route), which of its layers it
/// computes the recurrent or attention half of, and where it takes the input of a half block
/// in a step on VRAM the expert slots lend.
#[derive(Clone, Debug, Default)]
pub(super) struct Peer {
    pub(super) ports: Option<Ports>,
    pub(super) mailbox: Option<Ports>,
    pub(super) cores: Vec<bool>,
    pub(super) lent: Option<DevicePtr>,
}

impl Peer {
    /// What `part` tells its peers, before any loan: where they write to it, after it took its
    /// route ([`Part::take_route`]).
    pub(super) fn of<B: MixtureGpu>(part: &Part<B>) -> Self {
        Self {
            ports: part.ports(),
            mailbox: part.mailbox_ports(),
            cores: (0..part.n_layers()).map(|i| part.has_core(i)).collect(),
            lent: None,
        }
    }
}

/// Part `index` of `placement` learns its peers, when devices share every layer
/// (`peers[d]` is what device `d`'s part tells the others): a mixer its workers, where it
/// writes to each on the route of their pair and what each computes, and which experts are
/// whose ([`Placement::peer_owners`]); a worker its mixer and its regions of the mixer's
/// exchange buffer, which are the workers' in their order (of those that compute a share of a
/// layer's first half for that half's output).
pub(super) fn connect<B: MixtureGpu>(
    part: &mut Part<B>,
    placement: &Placement,
    c: &Shape,
    index: usize,
    peers: &[Peer],
) -> Result<(), ModelError> {
    let Some(tensor) = &placement.tensor else { return Ok(()) };
    let workers = placement.workers();
    // The pair of this part and part `d` takes the route of the worker of the two.
    let link = |d: usize| {
        let peer = peers.get(d).ok_or_else(|| invalid(format!("no part {d} to exchange with")))?;
        let route = tensor.route_of(if d == tensor.mixer { index } else { d });
        let ports = match route {
            Route::Peer => peer.ports,
            Route::Host => peer.mailbox,
        };
        let ports = ports.ok_or_else(|| invalid("a part that shares layers has no ports"))?;
        Ok::<_, ModelError>(PeerLink {
            ports,
            core: peer.cores.clone(),
            lent_raw: peer.lent,
            route,
        })
    };
    if index == tensor.mixer {
        let links = workers.iter().map(|w| link(*w)).collect::<Result<Vec<_>, _>>()?;
        part.set_peers(links, None)?;
        return part.set_owner(&placement.peer_owners(c));
    }
    let k = workers
        .iter()
        .position(|w| *w == index)
        .ok_or_else(|| invalid(format!("part {index} is neither the mixer nor a worker")))?;
    let core = |j: usize, i: usize| peers[workers[j]].cores.get(i).copied().unwrap_or(false);
    let regions = worker_regions(workers.len(), k, part.n_layers(), core);
    part.set_peers(vec![link(tensor.mixer)?], Some(regions))
}

/// [`connect`] for the parts of every device, opened on one thread.
pub(super) fn connect_all<B: MixtureGpu>(
    parts: &mut [Part<B>],
    placement: &Placement,
    c: &Shape,
) -> Result<(), ModelError> {
    let Some(tensor) = &placement.tensor else { return Ok(()) };
    for (index, part) in parts.iter_mut().enumerate() {
        part.take_route(tensor.route_of(index))?;
    }
    let peers: Vec<Peer> = parts.iter().map(Peer::of).collect();
    for (index, part) in parts.iter_mut().enumerate() {
        connect(part, placement, c, index, &peers)?;
    }
    Ok(())
}

/// The memory of one part, for reports.
#[derive(Clone, Debug)]
pub struct PartReport {
    /// The part's index in the placement.
    pub index: usize,
    /// The device's name.
    pub device: String,
    /// What the part is to the residual streams.
    pub role: Role,
    /// The layers on it.
    pub layers: std::ops::Range<usize>,
    /// Bytes of dense weights.
    pub weights: u64,
    /// Bytes of expert slots, and how many slots that is.
    pub slots: u64,
    pub n_slots: usize,
    /// The VRAM slots the expert store planned for each of the part's layers, from the first:
    /// the split the load log names.
    pub layer_slots: Vec<usize>,
    /// Bytes of recurrent state per sequence.
    pub state_per_slot: u64,
    /// Bytes of K, V and pooled keys per 1000 cells, and of the keys alone.
    pub kv_per_1000: u64,
    pub keys_per_1000: u64,
    /// Bytes of scratch, route records and step inputs.
    pub scratch: u64,
    /// Everything reserved for the model on the device.
    pub reserved: u64,
    /// How long the upload of the dense weights took.
    pub upload: Duration,
    /// Whether the device's tensor cores add f16 products into f32 as fast as
    /// into f16.
    pub full_rate: bool,
    /// The path of the tile kernels each quantized dense type takes in wide
    /// steps, measured on the device.
    pub paths: Vec<ares_gpu::PrefillChoice>,
    /// Which decode kernels the experts of each shape of the part's layers take, measured on
    /// the device.
    pub experts: Vec<(ares_gpu::ExpertShape, ares_gpu::ExpertChoice)>,
    /// Per shape of its layers' experts, which many-row kernels compute them, where it was measured.
    pub expert_rows: Vec<(ares_gpu::ExpertShape, Vec<ares_gpu::RowsChoice>)>,
    /// How the fused reads of the part's stream mixers run on the device, per shape: on the
    /// tensor cores, or in one launch or two, as measured.
    pub mixer_reads: Vec<(ares_gpu::MixerReadShape, ares_gpu::ReadChoice)>,
    /// What the DFlash drafter's load measured for the device layout, on the part that drives
    /// the drafter: on the drafter's own device when it has one ([`super::AwayReport`]).
    pub dflash: Option<crate::dflash::LayoutLoad>,
    /// What the device's ledger holds when the part is open, by name: what the
    /// plan's estimate is checked against.
    pub ledger: Vec<(String, u64)>,
    /// What the attention of the image tower runs on, on the part that runs
    /// the tower (`None` on the others and without a projector): for the log.
    pub tower_attention: Option<String>,
}

impl PartReport {
    /// The report of `part`, the `index`-th, with expert slots of `slots` bytes, `layer_slots`
    /// of them for each of its layers, and what `ledger` has booked on its device.
    pub(super) fn of<B: MixtureGpu>(
        part: &Part<B>,
        index: usize,
        slots: u64,
        layer_slots: Vec<usize>,
        ledger: &Ledger,
    ) -> Self {
        let per_1000 = |bytes: u64| bytes * 1000 / u64::from(ENTRY_CELLS);
        Self {
            index,
            device: part.device().name().to_owned(),
            role: part.role(),
            layers: part.layer_range(),
            weights: part.weight_bytes(),
            slots,
            n_slots: layer_slots.iter().sum(),
            layer_slots,
            state_per_slot: part.state_bytes_per_slot(),
            kv_per_1000: per_1000(part.page_bytes()),
            keys_per_1000: per_1000(part.key_page_bytes()),
            scratch: part.scratch_bytes(),
            reserved: ledger.reserved(),
            upload: part.upload_time(),
            full_rate: part.tensor_cores_full_rate(),
            paths: part.prefill_paths(),
            experts: part.expert_choices(),
            expert_rows: part.expert_rows_choices(),
            mixer_reads: part.mixer_read_choices(),
            dflash: part.dflash().map(|d| d.layouts().clone()),
            ledger: ledger.entries().map(|(name, bytes)| (name.to_owned(), bytes)).collect(),
            tower_attention: None,
        }
    }
}
