//! A model on its devices, driven one step at a time from one host thread:
//! how the tests and the tools step it by hand and look at every layer.
//!
//! The parts open through the stages every opening goes through (`open.rs`)
//! and a step drives them through the runtime's own [`Flow`]: the lead over
//! the route records, the rows of the n-gram table, the rounds of a wide
//! step's missed experts and the waits all serve the expert store as the
//! runtime's device threads do. What the session does itself is what a hand
//! needs: one host thread for every part (by layers one part after the other,
//! the residual handed over in its own lanes; on two devices that share every
//! layer each layer on both, the mixer first), every sequence owning its pages
//! from the start, the tier in RAM locked whole, the experts of two devices
//! divided by a recorded routing when asked ([`SessionOptions::routing`]), a
//! hook that sees every layer ([`Probe`]) and the logits on the host.
//!
//! It is not a face over the runtime's executor, as the 27B's session is: the
//! probe stops both devices at every layer and reads both parts, which the
//! runtime's device threads could only do with a barrier between them inside
//! the production step, and the tests compare the logits, which the runtime
//! samples on the device.
//!
//! The rows of the n-gram table that a token needs depend on the token and
//! the two before it, so they are asked for the moment a step has picked its
//! token ([`Session::expect`] for a caller that knows better), not when the
//! next step reaches the layer that reads them.

use std::ops::Deref;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::Ledger;
use ares_gguf::Gguf;
use ares_gpu::{DevicePtr, IndexerShape, KeyFormat, MAX_BATCH, RouteRecord, Segment, StepRecord};
use ares_runtime::PinnedRam;
use ares_runtime::expert_store::{
    ExpertProfile, ExpertStore, FillStats, HostRegion, Slots, StorePlan, StoreStats,
};

use super::Error;
use super::architecture_name;
use super::feed::{
    Fill, Layout, build_store, cpu_pool, decide_in_ram, device_slots, one_tier_reachable, places,
    price_in_ram, reader_block,
};
use super::flow::{FeedGuard, Flow, Routing, Turn, wide_layer};
use super::misses::WideStats;
use super::ngram::NgramFeed;
use super::open::{self, PartReport};
use super::options::ModelOptions;
use super::part::{Part, StepEnv};
use super::placement::{Chosen, Placement, choose, ram_tier_bytes};
use super::prune::{PruneMask, PruneStats};
use super::usage;
use crate::blocks::far::FarPool;
use crate::blocks::rows::{HostTable, TOKEN_EMBD};
use crate::mixture::backend::prelude::*;
use crate::pipeline::{Shape, Tensors};
use ares_gpu::Cuda;
use ares_gpu::GpuDevice;

/// The choices of a session: the model's, and how the session itself sets
/// up the tier in RAM and divides the experts of two devices, which the
/// runtime decides by its own rules.
#[derive(Clone, Debug, Default)]
pub struct SessionOptions {
    /// The choices of the model.
    pub model: ModelOptions,
    /// Bytes of page-locked RAM for the experts' tier in host memory, locked
    /// whole; `None` takes half of what the system reports available.
    pub ram_tier: Option<u64>,
    /// How often every expert of every layer was picked in a recorded routing
    /// (`routing[layer][expert]`: a profile that ships with a model, or the
    /// heat of an earlier run). Two devices that share the layers divide the
    /// experts by it ([`Placement::assign`]); without it by a fixed rule
    /// that gives each device the share of the experts its slots are of all.
    ///
    /// A real choice, not an improvement: with a routing the slower device
    /// computes fewer experts and never misses one, but its slots hold what
    /// the recording used, whatever the text at hand uses. Measured on
    /// Flash-Next with a recording that included the text: a step that
    /// misses nothing 15.9 instead of 16.7 ms, and 10.7 instead of 6.5
    /// experts outside their slots per step.
    pub routing: Option<Vec<Vec<u32>>>,
    /// The share of the picks that the worker's experts are to get when the
    /// experts are divided by a routing; `None` takes the worker's share of
    /// both devices' speed, from the read times measured at load.
    pub worker_picks: Option<f64>,
    /// A DFlash drafter to read the steps' taps. The session injects them and
    /// makes no drafts.
    pub dflash: Option<Arc<crate::dflash::File>>,
}

/// The rows of one sequence in a step: they follow the sequence's cells.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    /// The sequence's slot.
    pub slot: u32,
    /// The tokens of the rows.
    pub tokens: &'a [u32],
    /// Whether every row is certain to be accepted; otherwise the rows are a
    /// draft window, and [`Session::accept`] says how many count.
    pub direct: bool,
    /// Whose logits are wanted.
    pub wanted: Wanted,
}

/// Which rows of a sequence's rows get their logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    /// None.
    None,
    /// The last row.
    Last,
    /// Every row.
    All,
}

/// What a step took on the host's clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTime {
    /// From the start of the step to its logits.
    pub wall: Duration,
    /// Building the record, decoding the embeddings and hashing.
    pub prepare: Duration,
    /// Waiting for the rows of the n-gram table.
    pub rows: Duration,
    /// Enqueuing the kernels (the device runs meanwhile), of which:
    pub enqueue: Duration,
    /// the step's beginning on the store and on every part, up to the first layer;
    pub begin: Duration,
    /// the layers' launches;
    pub launch: Duration,
    /// held back by the lead over the route records the store has handled.
    pub lead: Duration,
    /// Waiting for the device with the head after everything was enqueued.
    pub wait: Duration,
    /// The step's end on the host once the head's logits are in: the picks, the
    /// n-gram rows asked for, the other parts, the store's end of the step;
    pub end: Duration,
    /// of which the store's end of the step (`ExpertStore::end_step` and what goes with it).
    pub end_store: Duration,
    /// The store's work on the route records, reads and copies, wherever the step
    /// served it (inside the lead, the waits and the end).
    pub store: Duration,
}

/// What one layer left on its device, for [`Probe::after`].
#[derive(Debug)]
pub struct LayerOut<'a> {
    /// The residual after the layer, `rows * D` values.
    pub residual: &'a [f32],
    /// The output of the recurrent or attention part, `rows * N` values.
    pub core: &'a [f32],
    /// The output of the mixture of experts, `rows * N` values.
    pub ffn: &'a [f32],
    /// Per row the experts the router picked, in rank order.
    pub picks: Vec<Vec<u32>>,
    /// An attention layer's indexer, when the probe asks for it ([`Probe::indexer_slot`]); on
    /// two devices that share every layer, the mixer's.
    pub indexer: Option<IndexerOut>,
}

/// What the indexer of an attention layer holds once the layer has run, for a probe that asks
/// for it ([`Probe::indexer_slot`]).
#[derive(Debug)]
pub struct IndexerOut {
    /// The step's rows' queries as the block scores read them, normed and rotated:
    /// `rows * n_head * key_dim` values.
    pub queries: Vec<f32>,
    /// The pooled keys of the sequence's complete blocks in order, `key_dim` values each,
    /// widened to f32 from the format the pool keeps (`format`).
    pub keys: Vec<f32>,
    pub shape: IndexerShape,
    pub format: KeyFormat,
}

/// A hook that sees every layer of a step: the tests compare each layer
/// with the reference through it. A probed step waits for the device after
/// every layer.
pub trait Probe {
    /// Called before `layer` is enqueued. The residual the layer reads is
    /// replaced by what is returned, when something is.
    fn before(&mut self, layer: usize) -> Option<Vec<f32>>;
    /// Called when `layer` has run.
    fn after(&mut self, layer: usize, out: LayerOut<'_>);
    /// The sequence slot whose indexer an attention layer's [`LayerOut::indexer`] shows: the
    /// step's queries and the slot's pooled keys, read for every attention layer (the keys of
    /// a long sequence are tens of MiB a layer). `None`, the default, reads nothing.
    fn indexer_slot(&self) -> Option<u32> {
        None
    }
}

/// What every part sees of a step.
struct Step<'a> {
    record: &'a StepRecord,
    segments: &'a [Segment],
    tokens: &'a [u32],
    token: u32,
    xbase: u32,
}

/// The step as the part of `$device` sees it. Built where it is used: between
/// the uses the session follows the route records.
macro_rules! step_env {
    ($self:ident, $step:expr, $device:expr, $fetched:expr, $inbound:expr) => {
        StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &$self.streams[$device],
            record: $step.record,
            segments: $step.segments,
            token: $step.token,
            tokens: $step.tokens,
            ngram: $fetched.as_deref(),
            inbound: $inbound,
            xbase: $step.xbase,
            pools: $self.pools[$device].ptr(),
            replay: &[],
        }
    };
}

/// The complete blocks of `block` cells of the sequence in `slot` once `step` has run: those
/// before its segment's last row (none when the step has no rows of it).
fn step_blocks(step: &Step<'_>, slot: u32, block: u32) -> u32 {
    let end = step.segments.iter().find(|s| s.slot == slot).map_or(0, |s| s.pos0 as u32 + s.n_rows);
    end / block.max(1)
}

/// The experts each of `rows` rows picked, from a route record: that of the decode kernels
/// for up to [`MAX_BATCH`] rows, else the ids behind the header.
fn picks_of(record: &[u8], used: usize, rows: u32) -> Result<Vec<Vec<u32>>, Error> {
    if rows > MAX_BATCH {
        let ids = record
            .get(16..16 + 4 * used * rows as usize)
            .ok_or_else(|| Error::invalid("a route record that is none"))?;
        return Ok(ids
            .as_chunks::<4>()
            .0
            .chunks(used)
            .map(|row| row.iter().map(|id| u32::from_le_bytes(*id)).collect())
            .collect());
    }
    let route = RouteRecord::parse(record, used as u32, rows)
        .ok_or_else(|| Error::invalid("a route record that is none"))?;
    Ok((0..rows as usize).map(|row| route.ids(row).collect()).collect())
}

/// How long the upload of `bytes` bytes from page-locked memory to `device`
/// takes: what an expert that is in host memory costs when a step misses it.
fn upload_time<B: MixtureGpu>(device: &B::Device, bytes: u64) -> Result<Duration, Error> {
    let len = bytes.max(4096) as usize;
    let host = B::PinnedBuffer::new(device, len)?;
    let target = B::DeviceBuffer::new(device, len as u64)?;
    let stream = B::Stream::new(device)?;
    let run = |count: u32| -> Result<(), Error> {
        for _ in 0..count {
            // SAFETY: both buffers hold `len` bytes and outlive the copies,
            // which have run when `synchronize` returns.
            unsafe { stream.copy_from_host(target.ptr(), host.as_ptr(), len)? };
        }
        stream.synchronize()?;
        Ok(())
    };
    run(2)?;
    let started = Instant::now();
    run(8)?;
    Ok(started.elapsed() / 8)
}

/// The expert store of a session, held while it is looked at: no step runs
/// meanwhile.
pub struct StoreRef<'a, B: MixtureGpu = Cuda>(FeedGuard<'a, B>);

impl<B: MixtureGpu> std::fmt::Debug for StoreRef<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreRef").finish_non_exhaustive()
    }
}

impl<B: MixtureGpu> Deref for StoreRef<'_, B> {
    type Target = ExpertStore<Slots<B>>;

    fn deref(&self) -> &Self::Target {
        &self.0.store
    }
}

/// A model on its devices, stepped by hand.
pub struct Session<'g, B: MixtureGpu = Cuda> {
    c: Shape,
    /// The weights the session was opened from, which it does not outlive.
    _weights: &'g Tensors<'g>,
    opts: SessionOptions,
    placement: Placement,
    devices: Vec<B::Device>,
    streams: Vec<B::Stream>,
    done: Vec<B::Event>,
    probe_done: Vec<B::Event>,
    parts: Vec<Part<B>>,
    /// Per part: who routes for it and which experts it computes.
    routing: Vec<Routing>,
    /// The pools of K/V and keys of every part, and the K and V of the pages
    /// beyond VRAM.
    pools: Vec<B::DeviceBuffer>,
    _far: Vec<FarPool>,
    ledgers: Vec<Ledger>,
    flow: Flow<B>,
    lanes: Vec<B::Lane>,
    _mesh: Option<B::Mesh>,
    step: u32,
    picks: Vec<u32>,
    n_out: usize,
    last: StepTime,
    /// The parts' beginnings of the running step on the host's clock.
    begin_time: Duration,
    /// What each device measured and decided about reading the misses in RAM.
    in_ram: Vec<String>,
    /// The LoRA scales the session's steps use (the adapters' initial scales).
    lora_scales: Vec<f32>,
    /// Per device, the mapped pinned buffer that carries the step's per-row LoRA scales and
    /// the device address of it.
    lora_scales_at: Vec<(B::PinnedBuffer, DevicePtr)>,
}

impl<B: MixtureGpu> std::fmt::Debug for Session<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").field("placement", &self.placement).finish_non_exhaustive()
    }
}

impl<'g, B: MixtureGpu> Session<'g, B> {
    /// Opens the model of `gguf` on `devices`: places the layers, uploads
    /// the dense weights, and builds the expert store with empty tiers
    /// ([`Session::fill`] fills them). A dense model is refused by name
    /// ([`Shape::check_mixture`]).
    pub fn open<D: GpuDevice<Gpu = B>>(
        gguf: &'g Gguf,
        c: &Shape,
        w: &'g Tensors<'g>,
        devices: Vec<D>,
        opts: SessionOptions,
    ) -> Result<Self, Error> {
        let devices: Vec<B::Device> =
            devices.iter().map(|d| ares_gpu::device_of(d).clone()).collect();
        c.check_mixture().map_err(|e| Error::invalid(e.to_string()))?;
        if devices.is_empty() {
            return Err(Error::invalid("a session needs a device"));
        }
        let name = architecture_name(gguf)?;
        let model = &opts.model;
        let Chosen { mut placement, speeds, memory } = choose::<B>(gguf, c, w, &devices, model)?;
        let mut ledgers: Vec<Ledger> = devices
            .iter()
            .zip(&memory)
            .map(|(device, m)| {
                Ledger::new(format!("{}{}", device.backend_name(), device.ordinal()), m.budget)
            })
            .collect();
        // The embedding table where the file is mapped: the part that embeds
        // stages a step's rows from it.
        let mapped = gguf.reopen().map_err(|e| Error::invalid(e.to_string()))?;
        let table = Arc::new(HostTable::mapped(Arc::new(mapped), TOKEN_EMBD)?);
        let mut parts = Vec::with_capacity(devices.len());
        for (index, device) in devices.iter().enumerate() {
            let ledger = &mut ledgers[index];
            parts.push(open::open_part::<B>(
                name,
                c,
                w,
                &model.part,
                &placement,
                index,
                device,
                ledger,
                &table,
            )?);
        }

        // The pools of K/V and keys, whose pages every sequence slot owns, and
        // the K and V of the pages beyond VRAM, locked whole: a session has no
        // RAM limit to keep.
        let mut pools = Vec::with_capacity(parts.len());
        let mut far = Vec::new();
        let ram = PinnedRam::new(u64::MAX / 4);
        for (index, part) in parts.iter_mut().enumerate() {
            ledgers[index].reserve(format!("{name} K/V and key pools"), part.pool_bytes())?;
            pools.push(B::DeviceBuffer::new(&devices[index], part.pool_bytes())?);
            if let Some(mut pool) = part.open_far(&ram)? {
                pool.lock_all().map_err(|short| match short {
                    Ok(short) => {
                        Error::invalid(format!("{} bytes of K and V beyond VRAM", short.0))
                    }
                    Err(error) => Error::invalid(error.to_string()),
                })?;
                far.push(pool);
            }
            part.own_pages()?;
        }

        // The expert store: slots from what the placement left, a tier in
        // page-locked RAM, reads from the file. When the devices share the
        // layers, the store sees every layer once per device: the experts of
        // the layer that the device owns.
        let (layout, map) = Layout::new(gguf, c, w, &placement, None)?;
        let reader = super::feed::reader(gguf, None, &model.copies)?;
        let vram: Vec<u64> = placement
            .devices
            .iter()
            .map(|d| d.slots.min(model.slot_bytes.unwrap_or(u64::MAX)))
            .collect();
        let wanted = layout.ram_wanted(&placement, &vram, reader_block(&reader));
        let ram_bytes = ram_tier_bytes(opts.ram_tier, wanted);
        let room: Vec<u64> =
            ledgers.iter().map(|l| open::slot_room(l.free(), &layout, c, model)).collect();
        let largest = devices.iter().map(ares_gpu::Device::max_buffer_bytes).collect();
        let tier = (ram_bytes, u64::MAX);
        let config =
            open::store_config(c, model, &layout, &placement, &reader, vram, tier, &room, largest);
        let reserve = config.vram_reserve;
        let plan = StorePlan::new(config, &map, &reader, &layout.specs, None)?;
        if let Some((times, mixer)) = speeds
            && let Some(routing) = opts.routing.as_ref().filter(|r| r.len() == c.n_layer())
        {
            // With a recorded routing the experts are divided by it: each
            // device gets the share of the picks that its speed is of both,
            // and what a step can miss is owned where an upload is faster.
            let slots: Vec<Vec<usize>> = (0..layout.per_layer)
                .map(|device| {
                    (0..c.n_layer())
                        .map(|layer| {
                            plan.slots(layout.store_layer(device, layer)).0.saturating_sub(reserve)
                        })
                        .collect()
                })
                .collect();
            // The workers' share of the picks is their speed's share of all devices' (or as
            // asked), each worker's its speed's share of the workers'.
            let speed: Vec<f64> = times.iter().map(|t| 1.0 / t.max(1e-12)).collect();
            let all: f64 = speed.iter().sum();
            let workers = all - speed[mixer];
            let default = if times.len() == 2 {
                times[mixer] / (times[0] + times[1]).max(1e-9)
            } else {
                workers / all.max(1e-12)
            };
            let worker_picks = opts.worker_picks.unwrap_or(default).clamp(0.0, 1.0);
            let picks: Vec<f64> = (0..times.len())
                .map(|d| match d {
                    d if d == mixer => 1.0 - worker_picks,
                    _ if times.len() == 2 => worker_picks,
                    d => worker_picks * speed[d] / workers.max(1e-12),
                })
                .collect();
            let expert = layout.shapes[0].slot_bytes().unwrap_or(1 << 20);
            let uploads = devices
                .iter()
                .map(|d| upload_time::<B>(d, expert))
                .collect::<Result<Vec<_>, _>>()?;
            // What a step misses is owned where an upload is fastest (the first of equals).
            let tail =
                (0..uploads.len()).fold(0, |b, d| if uploads[d] < uploads[b] { d } else { b });
            placement.assign(routing, &slots, &picks, tail);
        }
        open::connect_all(&mut parts, &placement, c)?;
        if let Some(file) = &opts.dflash {
            let head = parts
                .iter()
                .position(Part::has_head)
                .ok_or_else(|| Error::invalid("a DFlash drafter needs the part with the head"))?;
            let mut mask = vec![0f32; c.n_embd];
            if file.config.mask_token as usize >= w.embedding.rows() {
                return Err(Error::invalid(format!(
                    "the mask token {} is past the embedding table",
                    file.config.mask_token
                )));
            }
            w.embedding.decode_row(file.config.mask_token as usize, &mut mask);
            let tap = file.config.tap_for(c).map_err(|e| Error::invalid(e.to_string()))?.tap;
            parts[head].open_dflash(
                file,
                &devices[head],
                &mut ledgers[head],
                model.part.max_slots,
                c.n_layer(),
                c.n_vocab,
                c.n_vocab as u32,
                mask,
                tap,
                None,
            )?;
        }
        let mut pinned = Ledger::new("pinned RAM", ram_bytes + (1 << 30));
        let mut slots = Vec::with_capacity(devices.len());
        for (index, device) in devices.iter().enumerate() {
            slots.push(device_slots::<B>(
                device,
                &devices,
                &mut ledgers[index],
                &mut pinned,
                &plan.device_pools(index),
                &layout,
                model.serve,
                model.part.max_rows.min(MAX_BATCH),
                u64::MAX,
            )?);
        }
        // The tools' sessions keep no limit of page-locked memory beyond their ledger's
        // headroom, which holds the probe.
        let prices = price_in_ram::<B>(&devices, &layout, model.in_ram, model.serve, None)?;
        let hosts: Vec<_> = devices.iter().map(|d| d.host()).collect();
        one_tier_reachable(&hosts)?;
        let region = HostRegion::pinned(devices[0].host(), &mut pinned, plan.ram_bytes())?;
        // One core stays with the thread that drives the step.
        let cpu = (model.serve != ares_runtime::expert_store::Serve::Stream)
            .then(|| cpu_pool(model.cpu_workers, 1).map(|pool| (pool, model.serve)))
            .transpose()?;
        let mut store = build_store(plan, &layout, map, reader, slots, region, cpu)?;
        let in_ram = decide_in_ram(&mut store, &devices, &layout, model.in_ram, &prices)?;
        for (index, part) in parts.iter_mut().enumerate() {
            let layers = c.moe_range(part.layer_range());
            part.set_experts(places(&store, layers, &layout, index))?;
        }
        if model.part.prune.is_some() {
            pinned.reserve(
                format!("{name} pruning mask"),
                PruneMask::<B>::bytes(c.n_moe(), c.experts().count),
            )?;
        }
        let boards = parts.iter().map(Part::board).collect();
        let (feed, mask) =
            open::open_feed(store, boards, &placement, &layout, c, model, &devices[0])?;
        if let Some(mask) = mask {
            for part in &mut parts {
                part.set_prune_mask(mask.clone());
            }
        }
        let io_cpus = feed.store.io_cpus().to_vec();
        let (widest, slots) = (model.part.max_rows, model.part.max_slots);
        let ngram =
            NgramFeed::open((gguf, &model.copies), c, model.row_cache, widest, slots, &io_cpus)?;
        let used = c.experts().used as u32;
        let own = model.part.own_rows();
        let flow = Flow::new(feed, ngram, parts.len(), model.stall, own, used, ram);
        let per_step = 8 * (c.n_layer() as u32 + 1);
        for (index, part) in parts.iter().enumerate() {
            // SAFETY: the session closes the exit before its parts go (`Session::wind_down`);
            // where this function fails, `flow` is dropped before `parts`, and nothing ran yet.
            unsafe { flow.open_exit(index, part, &devices[index], per_step)? };
        }

        let wide = c.wide() as u32;
        let (mesh, lanes) = if devices.len() > 1 && placement.tensor.is_none() {
            let values = model.part.max_rows * wide;
            let mesh = B::Mesh::new(&devices, values)?;
            let lanes = (1..devices.len())
                .map(|to| B::Lane::new(&mesh, to - 1, to, 2, values))
                .collect::<Result<_, _>>()?;
            (Some(mesh), lanes)
        } else {
            (None, Vec::new())
        };
        let events = || -> Result<Vec<B::Event>, Error> {
            devices.iter().map(|d| B::Event::new(d).map_err(Error::from)).collect()
        };
        let routing = (0..parts.len()).map(|index| Routing::of(&placement, c, index)).collect();
        let lora_scales = model.part.lora.as_ref().map_or_else(Vec::new, |l| l.initial_scales());
        let lora_scales_at = if lora_scales.is_empty() {
            Vec::new()
        } else {
            let bytes = model.part.max_rows.max(1) as usize * lora_scales.len() * 4;
            devices.iter().map(|d| B::mapped_pinned(d, bytes)).collect::<Result<Vec<_>, _>>()?
        };
        Ok(Self {
            c: c.clone(),
            _weights: w,
            streams: devices.iter().map(|d| B::Stream::new(d)).collect::<Result<_, _>>()?,
            done: events()?,
            probe_done: events()?,
            opts,
            placement,
            devices,
            parts,
            routing,
            pools,
            _far: far,
            ledgers,
            flow,
            lanes,
            _mesh: mesh,
            step: 0,
            picks: Vec::new(),
            n_out: 0,
            last: StepTime::default(),
            begin_time: Duration::ZERO,
            in_ram,
            lora_scales,
            lora_scales_at,
        })
    }

    /// Layers of steps split at the experts that were enqueued without waiting for the host
    /// (`ares_gpu::run_split_steps_ahead`), so far.
    pub fn layers_ahead(&self) -> u64 {
        self.flow.layers_ahead.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Layers of steps that ran in a recorded CUDA graph so far.
    pub fn layers_recorded(&self) -> u64 {
        self.flow.layers_recorded.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// What each device measured at load and decided about reading the misses where they lie
    /// in RAM (#219), a line per device that measured.
    pub fn in_ram(&self) -> &[String] {
        &self.in_ram
    }

    /// The placement of the model.
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// Sets the LoRA scales applied to every row of the steps that follow, in the adapters'
    /// order (their initial scales by default).
    pub fn set_lora_scales(&mut self, scales: &[f32]) {
        assert_eq!(scales.len(), self.lora_scales.len(), "one scale per adapter");
        self.lora_scales = scales.to_vec();
    }

    /// The parts, in the order of the layers.
    pub fn parts(&self) -> &[Part<B>] {
        &self.parts
    }

    /// The expert store. No step runs while it is held.
    pub fn store(&self) -> StoreRef<'_, B> {
        StoreRef(self.flow.lock_feed())
    }

    /// What wide steps found missing and waited for since the last call.
    pub fn take_wide_stats(&mut self) -> WideStats {
        self.flow.lock_feed().take_wide()
    }

    /// Whether decode steps run their layers as CUDA graphs (`part/graphs.rs`): on unless a
    /// test or a measurement compares them with the launches.
    pub fn set_graphs(&mut self, on: bool) {
        for part in &mut self.parts {
            part.set_graphs(on);
        }
    }

    /// How each part ran pieces of its steps as CUDA graphs so far.
    pub fn graph_counts(&self) -> Vec<ares_runtime::GraphCounts> {
        self.parts.iter().map(Part::graph_counts).collect()
    }

    /// What the store counted since the last call.
    pub fn take_store_stats(&mut self) -> StoreStats {
        self.flow.lock_feed().store.take_stats()
    }

    /// What the routers pruned since the last call (the `prune` of the
    /// parts' options).
    pub fn take_prune_stats(&mut self) -> PruneStats {
        self.flow.lock_feed().take_prune()
    }

    /// Whether the steps from the next on prune, for a session opened with
    /// pruning (they do until told not to): a measurement reads the prompt the
    /// same way for every rule.
    pub fn set_pruning(&mut self, on: bool) {
        self.flow.lock_feed().set_pruning(on);
    }

    /// The memory of every part.
    pub fn report(&self) -> Vec<PartReport> {
        let feed = self.flow.lock_feed();
        let layout = feed.layout();
        self.parts
            .iter()
            .enumerate()
            .map(|(index, part)| {
                let layer_slots = self
                    .c
                    .moe_range(part.layer_range())
                    .map(|l| feed.store.slots(layout.store_layer(index, l)).0)
                    .collect();
                let slots = self.placement.devices[index].slots;
                PartReport::of(part, index, slots, layer_slots, &self.ledgers[index])
            })
            .collect()
    }

    /// The slots of the experts' tier in host memory, over all layers.
    pub fn ram_slots(&self) -> usize {
        let per_layer = if self.placement.tensor.is_some() { self.parts.len() } else { 1 };
        let feed = self.flow.lock_feed();
        (0..self.c.n_moe() * per_layer).map(|at| feed.store.slots(at).1).sum()
    }

    /// The cell the next row of the sequence in `slot` takes.
    pub fn position(&self, slot: u32) -> u32 {
        self.flow.lock_ngram().position(slot)
    }

    /// Starts the sequence in `slot` over: its next row is cell 0.
    pub fn restart(&mut self, slot: u32) -> Result<(), Error> {
        self.flow.lock_ngram().restart(slot)
    }

    /// Seeds the store's heat with a usage `profile` of the model and fills
    /// the tiers from it in one sweep through the file, as the runtime does
    /// when it begins to serve: VRAM with the hottest experts of every layer,
    /// the RAM tier with the next. Returns what was brought and how long it
    /// took.
    pub fn fill_from_profile(
        &mut self,
        profile: &ExpertProfile,
    ) -> Result<(FillStats, Duration), Error> {
        let mut feed = self.flow.lock_feed();
        let layout = feed.layout().clone();
        Ok(usage::seed_and_fill(&mut feed.store, &layout, &self.placement, profile)?)
    }

    /// Brings the experts `experts_of(layer)` names for every layer with experts (by its number
    /// among them) into the tiers, most wanted first, as far as the slots go: from the file into
    /// VRAM, and into RAM what VRAM has no room for. Returns when nothing
    /// moves any more.
    pub fn fill(&mut self, experts_of: &mut dyn FnMut(usize) -> Vec<u32>) -> Result<Fill, Error> {
        let placement = &self.placement;
        self.flow.lock_feed().fill(
            self.c.n_moe(),
            self.c.experts().count,
            &|layer, expert| placement.owner(layer, expert),
            experts_of,
        )
    }

    /// Runs one step with the rows of `rows` and returns the most likely
    /// token of every wanted row, in order. The draft windows of the step
    /// before must have been settled with [`Session::accept`].
    pub fn step(&mut self, rows: &[Rows<'_>]) -> Result<&[u32], Error> {
        self.run(rows, None)?;
        Ok(&self.picks)
    }

    /// [`Session::step`] with a hook that sees every layer. Slow: the host
    /// waits for the device after every layer.
    pub fn step_probed(
        &mut self,
        rows: &[Rows<'_>],
        probe: &mut dyn Probe,
    ) -> Result<&[u32], Error> {
        self.run(rows, Some(probe))?;
        Ok(&self.picks)
    }

    fn run(&mut self, rows: &[Rows<'_>], probe: Option<&mut dyn Probe>) -> Result<(), Error> {
        if self.flow.lock_ngram().has_windows() {
            return Err(Error::invalid("the draft windows of the last step were not settled"));
        }
        let started = Instant::now();
        // The record and the rows of the n-gram table; the part that embeds
        // stages the rows of the embedding table itself.
        let mut segments = Vec::with_capacity(rows.len());
        let mut tokens = Vec::new();
        let mut out_rows = Vec::new();
        for part in rows {
            if part.slot >= self.opts.model.part.max_slots {
                return Err(Error::invalid(format!("slot {} of the session", part.slot)));
            }
            if part.tokens.is_empty() {
                return Err(Error::invalid("a sequence without rows in a step"));
            }
            if segments.iter().any(|s: &Segment| s.slot == part.slot) {
                return Err(Error::invalid(format!("slot {} twice in a step", part.slot)));
            }
            let row0 = tokens.len() as u32;
            let count = part.tokens.len() as u32;
            segments.push(Segment {
                row0,
                n_rows: count,
                slot: part.slot,
                pos0: self.position(part.slot) as i32,
                direct: part.direct,
            });
            match part.wanted {
                Wanted::None => {}
                Wanted::Last => out_rows.push(row0 + count - 1),
                Wanted::All => out_rows.extend(row0..row0 + count),
            }
            tokens.extend_from_slice(part.tokens);
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= self.c.n_vocab) {
            return Err(Error::invalid(format!(
                "token {token} of a vocabulary of {}",
                self.c.n_vocab
            )));
        }
        let record = StepRecord::new(&segments, &tokens, None, &out_rows)?;
        let dims = record.dims();
        if !self.lora_scales.is_empty() {
            let count = self.lora_scales.len();
            let rows = tokens.len();
            let mut bytes = Vec::with_capacity(rows * count * 4);
            for _ in 0..rows {
                for scale in &self.lora_scales {
                    bytes.extend_from_slice(&scale.to_le_bytes());
                }
            }
            let active: Vec<bool> = self.lora_scales.iter().map(|s| *s != 0.0).collect();
            for ((buffer, at), part) in self.lora_scales_at.iter_mut().zip(&mut self.parts) {
                if bytes.len() > buffer.len() {
                    return Err(Error::invalid(format!(
                        "{rows} rows of LoRA scales exceed the session's {} bytes",
                        buffer.len()
                    )));
                }
                buffer[..bytes.len()].copy_from_slice(&bytes);
                part.set_lora_step(Some((*at, count as u32)), active.clone());
            }
        }
        // The rows of the table: those asked for when the tokens were first
        // known, when these are the tokens; otherwise they are read now.
        let asked: Vec<(u32, &[u32])> = rows.iter().map(|p| (p.slot, p.tokens)).collect();
        self.flow.lock_ngram().ask(&asked)?;
        let prepared = Instant::now();
        let mut waited_rows = Duration::ZERO;

        // The tier of experts takes a piece more when it may hold more, before
        // the step, as the runtime's conductor does: page-locked memory does
        // not change inside a step, which runs from here to the end of this
        // call (`ares_gpu::gate`).
        self.flow.lock_feed().store.grow_ram(1).map_err(|e| Error::invalid(e.to_string()))?;
        let _steps = ares_gpu::gate::Steps::begin();
        self.flow.host.take();

        // The step begins for the store, as the runtime's does: its windows
        // verify drafts (no row is worth less than its expert here).
        self.step += 1;
        let windows: Vec<(u32, u32)> =
            segments.iter().filter(|s| !s.direct).map(|s| (s.row0, s.n_rows)).collect();
        for (index, stream) in self.streams.iter().enumerate() {
            let windows = Some((windows.as_slice(), None));
            self.flow.begin(
                u64::from(self.step),
                dims.n_rows,
                &tokens,
                windows,
                index,
                stream,
                None,
            )?;
            self.flow.look_ahead(&mut self.parts[index], index, dims.n_rows, stream)?;
        }
        self.begin_time = prepared.elapsed();
        // The exchanges between a mixer and its worker are numbered through
        // the steps: eight per layer.
        let per_step = 8 * (self.c.n_layer() as u32 + 1);
        let step = Step {
            record: &record,
            segments: &segments,
            tokens: &tokens,
            token: self.step,
            xbase: self.step.wrapping_mul(per_step).wrapping_add(1),
        };
        let n_out = match self.placement.tensor.as_ref().map(|tensor| tensor.mixer) {
            Some(mixer) => self.enqueue_shared(&step, mixer, probe, &mut waited_rows)?,
            None => self.enqueue_by_layers(&step, probe, &mut waited_rows)?,
        };
        let enqueued = Instant::now();
        // The device with the head ends the step with the logits.
        let head = self.parts.iter().position(|part| part.has_head());
        if let Some(head) = head {
            self.flow.wait_for(&self.done[head], "a device ran the step")?;
        }
        let logits_in = Instant::now();

        // The picks, and where the sequences are now.
        self.n_out = n_out as usize;
        self.picks.clear();
        if let Some(head) = head {
            let n_vocab = self.c.n_vocab;
            for row in self.parts[head].logits(self.n_out).chunks_exact(n_vocab) {
                let best = row.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, v)| {
                    if *v > b.1 { (i, *v) } else { b }
                });
                self.picks.push(best.0 as u32);
            }
        }
        {
            let mut ngram = self.flow.lock_ngram();
            for part in rows {
                if part.direct {
                    ngram.advance(part.slot, part.tokens);
                } else {
                    ngram.hold(part.slot, part.tokens);
                }
            }
        }
        // Every sequence most likely goes on with the token it just picked:
        // the rows of the table for that step are asked for now, before the
        // step's own bookkeeping.
        if rows.len() == self.picks.len()
            && rows.iter().all(|part| part.direct && part.wanted == Wanted::Last)
        {
            let next: Vec<(u32, [u32; 1])> =
                rows.iter().zip(&self.picks).map(|(part, pick)| (part.slot, [*pick])).collect();
            let next: Vec<(u32, &[u32])> =
                next.iter().map(|(slot, token)| (*slot, token.as_slice())).collect();
            self.expect(&next)?;
        }

        for (index, done) in self.done.iter().enumerate() {
            self.flow.wait_for(done, "a device ran the step")?;
            self.flow.follow(index)?;
        }
        for part in &mut self.parts {
            self.flow.finish(true)?;
            part.flush_profile()?;
        }
        let ended = Instant::now();
        let [launch, store, lead, end_store, _] = self.flow.host.take();
        self.last = StepTime {
            wall: ended - started,
            prepare: prepared - started,
            rows: waited_rows,
            enqueue: (enqueued - prepared).saturating_sub(waited_rows),
            begin: self.begin_time,
            launch,
            lead,
            wait: logits_in - enqueued,
            end: ended - logits_in,
            end_store,
            store,
        };
        // A sequence the step could not compute as asked ends with its error here: the session
        // has no conductor to end it alone.
        if let Some(fault) = self.flow.lock_feed().take_faults().into_iter().next() {
            return Err(Error::invalid(fault.message));
        }
        Ok(())
    }

    /// Waits for the rows of the n-gram table of the step the first time a
    /// layer needs them, and for how long into `waited`.
    fn fetch_rows(
        flow: &Flow<B>,
        fetched: &mut Option<Vec<u8>>,
        waited: &mut Duration,
    ) -> Result<(), Error> {
        if fetched.is_none() {
            let waiting = Instant::now();
            *fetched = Some(flow.await_rows()?);
            *waited = waiting.elapsed();
        }
        Ok(())
    }

    /// The step by layers: one part after the other, the residual handed
    /// from device to device.
    fn enqueue_by_layers(
        &mut self,
        step: &Step<'_>,
        mut probe: Option<&mut dyn Probe>,
        waited_rows: &mut Duration,
    ) -> Result<u32, Error> {
        let dims = step.record.dims();
        let mut fetched: Option<Vec<u8>> = None;
        let mut inbound: Option<DevicePtr> = None;
        let mut parcel: Option<B::Parcel> = None;
        let mut n_out = 0;
        for device in 0..self.parts.len() {
            if let Some(parcel) = &parcel {
                // SAFETY: the parcel is read on this stream between here and
                // its release below, by the copy `Part::begin` enqueues.
                inbound =
                    Some(unsafe { self.lanes[device - 1].receive(&self.streams[device], parcel)? });
            }
            let began = Instant::now();
            self.parts[device].begin(&step_env!(self, step, device, fetched, inbound))?;
            self.parts[device].dflash_begin(&step_env!(self, step, device, fetched, inbound))?;
            self.begin_time += began.elapsed();
            if let Some(parcel) = parcel.take() {
                self.lanes[device - 1].release(&self.streams[device], parcel)?;
            }
            inbound = None;
            let first_layer = self.parts[device].layer_range().start;
            // A step of few rows without a probe: its layers in pieces recorded as CUDA graphs
            // (#219).
            let recorded = probe.is_none()
                && self.parts[device].records_layers(&self.streams[device], dims.n_rows);
            if recorded {
                let ngram_at = self.parts[device].ngram_layer();
                for piece in self.parts[device].layer_pieces() {
                    if ngram_at.is_some_and(|at| piece.contains(&at)) {
                        Self::fetch_rows(&self.flow, &mut fetched, waited_rows)?;
                    }
                    let env = step_env!(self, step, device, fetched, inbound);
                    self.flow.enqueue_piece(&mut self.parts[device], device, &env, piece)?;
                    self.flow.pump()?;
                }
            }
            for i in (0..self.parts[device].n_layers()).filter(|_| !recorded) {
                if self.parts[device].ngram_layer() == Some(i) {
                    Self::fetch_rows(&self.flow, &mut fetched, waited_rows)?;
                }
                if let Some(probe) = probe.as_deref_mut() {
                    self.settle(step, &fetched, &[device])?;
                    if let Some(r) = probe.before(first_layer + i) {
                        self.parts[device].write_residual(&r)?;
                    }
                }
                let env = step_env!(self, step, device, fetched, inbound);
                let part = &mut self.parts[device];
                self.flow.enqueue_layer(part, device, &env, i)?;
                if dims.n_rows > MAX_BATCH {
                    let routing = &self.routing[device];
                    let turn = Turn { part, index: device, env: &env, routing, pass: false };
                    wide_layer(&self.flow, i, &mut [turn])?;
                }
                self.flow.pump()?;
                if let Some(probe) = probe.as_deref_mut() {
                    self.settle(step, &fetched, &[device])?;
                    self.flow.follow(device)?;
                    let part = &self.parts[device];
                    let rows = dims.n_rows as usize;
                    let indexer = match probe.indexer_slot() {
                        Some(slot) => {
                            let blocks = step_blocks(step, slot, part.indexer_block());
                            let pools = self.pools[device].ptr();
                            part.read_indexer(pools, i, rows, slot, blocks)?
                        }
                        None => None,
                    };
                    let out = LayerOut {
                        residual: &part.read_residual(rows)?,
                        core: &part.read_core_out(rows)?,
                        ffn: &part.read_ffn_out(rows)?,
                        picks: match part.moe_of(i) {
                            Some(k) => {
                                let used = self.c.experts().used;
                                picks_of(part.route_record(k), used, dims.n_rows)?
                            }
                            None => Vec::new(),
                        },
                        indexer,
                    };
                    probe.after(first_layer + i, out);
                }
            }
            n_out = self.parts[device].end(&step_env!(self, step, device, fetched, inbound))?;
            self.parts[device].dflash_inject(&self.streams[device])?;
            if device + 1 < self.parts.len() {
                let values = dims.n_rows * self.c.wide() as u32;
                // SAFETY: the residual of the part holds the step's rows and
                // is not written again before the next step.
                parcel = Some(unsafe {
                    self.lanes[device].send_f32(
                        &self.streams[device],
                        self.parts[device].residual(),
                        values,
                    )?
                });
            }
            self.done[device].record(&self.streams[device])?;
        }
        Ok(n_out)
    }

    /// Brings the parts of `devices` to rest for a probe: each enqueues what
    /// it has deferred (a worker sends what it has, a mixer writes it to the
    /// streams), and the host waits until every one has run it.
    fn settle(
        &mut self,
        step: &Step<'_>,
        fetched: &Option<Vec<u8>>,
        devices: &[usize],
    ) -> Result<(), Error> {
        for &device in devices {
            self.parts[device].flush(&step_env!(self, step, device, fetched, None))?;
            self.probe_done[device].record(&self.streams[device])?;
        }
        for &device in devices {
            self.flow.wait_for(&self.probe_done[device], "a device ran a probed layer")?;
        }
        Ok(())
    }

    /// The step of devices that share every layer: each layer is enqueued on
    /// the mixer and then on its workers in the order of the devices, which
    /// exchange what they need with the mixer.
    fn enqueue_shared(
        &mut self,
        step: &Step<'_>,
        mixer: usize,
        mut probe: Option<&mut dyn Probe>,
        waited_rows: &mut Duration,
    ) -> Result<u32, Error> {
        let workers = self.placement.workers();
        if workers.is_empty() || workers.iter().chain([&mixer]).any(|d| *d >= self.parts.len()) {
            return Err(Error::invalid("a mixer without its workers, or of other devices"));
        }
        // The mixer first, then its workers; in front of and behind a probed
        // layer every device comes to rest, the workers first.
        let order: Vec<usize> = std::iter::once(mixer).chain(workers.iter().copied()).collect();
        let rest: Vec<usize> = workers.iter().copied().chain([mixer]).collect();
        let dims = step.record.dims();
        let rows = dims.n_rows as usize;
        let mut fetched: Option<Vec<u8>> = None;
        for &device in &order {
            let began = Instant::now();
            self.parts[device].begin(&step_env!(self, step, device, fetched, None))?;
            self.parts[device].dflash_begin(&step_env!(self, step, device, fetched, None))?;
            self.begin_time += began.elapsed();
        }
        for i in 0..self.c.n_layer() {
            if self.parts[mixer].ngram_layer() == Some(i) {
                Self::fetch_rows(&self.flow, &mut fetched, waited_rows)?;
            }
            if let Some(probe) = probe.as_deref_mut() {
                self.settle(step, &fetched, &rest)?;
                if let Some(r) = probe.before(i) {
                    self.parts[mixer].write_residual(&r)?;
                }
            }
            let envs: Vec<StepEnv<'_, B>> =
                order.iter().map(|&device| step_env!(self, step, device, fetched, None)).collect();
            // Every part once, in the order of `order`.
            let mut parts: Vec<Option<&mut Part<B>>> = self.parts.iter_mut().map(Some).collect();
            let mut parts: Vec<&mut Part<B>> = order
                .iter()
                .map(|&device| parts[device].take().expect("every device once"))
                .collect();
            for ((part, &device), env) in parts.iter_mut().zip(&order).zip(&envs) {
                self.flow.enqueue_layer(part, device, env, i)?;
            }
            if dims.n_rows > MAX_BATCH {
                let mut turns: Vec<Turn<'_, '_, B>> = parts
                    .into_iter()
                    .zip(&order)
                    .zip(&envs)
                    .map(|((part, &index), env)| Turn {
                        part,
                        index,
                        env,
                        routing: &self.routing[index],
                        pass: false,
                    })
                    .collect();
                wide_layer(&self.flow, i, &mut turns)?;
            }
            self.flow.pump()?;
            if let Some(probe) = probe.as_deref_mut() {
                self.settle(step, &fetched, &rest)?;
                for &device in &order {
                    self.flow.follow(device)?;
                }
                let sum = |mut a: Vec<f32>, b: Vec<f32>| {
                    a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
                    a
                };
                // Each half is the sum of the devices' shares; a worker's
                // share of the experts is what it sent last, into its region
                // of the mixer's exchange buffer.
                let mut core = vec![0.0f32; rows * self.c.n_embd];
                for &device in &order {
                    if self.parts[device].has_core(i) {
                        core = sum(core, self.parts[device].read_core_out(rows)?);
                    }
                }
                let m = &self.parts[mixer];
                let mut ffn = m.read_ffn_out(rows)?;
                for region in 0..workers.len() {
                    ffn = sum(ffn, m.read_peer_partial(rows, region)?);
                }
                // Every record keeps every row's picks.
                let indexer = match probe.indexer_slot() {
                    Some(slot) => {
                        let blocks = step_blocks(step, slot, m.indexer_block());
                        m.read_indexer(self.pools[mixer].ptr(), i, rows, slot, blocks)?
                    }
                    None => None,
                };
                let out = LayerOut {
                    residual: &m.read_residual(rows)?,
                    core: &core,
                    ffn: &ffn,
                    picks: picks_of(m.route_record(i), self.c.experts().used, dims.n_rows)?,
                    indexer,
                };
                probe.after(i, out);
            }
        }
        for &device in &workers {
            self.parts[device].end(&step_env!(self, step, device, fetched, None))?;
            self.parts[device].dflash_inject(&self.streams[device])?;
        }
        let n_out = self.parts[mixer].end(&step_env!(self, step, mixer, fetched, None))?;
        self.parts[mixer].dflash_inject(&self.streams[mixer])?;
        for &device in &order {
            self.done[device].record(&self.streams[device])?;
        }
        Ok(n_out)
    }

    /// Says what the next step will most likely be: for each sequence its
    /// slot and its next tokens, in the order the step will have them. The
    /// rows of the n-gram table those tokens need are read now, so the step
    /// finds them there; a step with other tokens reads its own. A step
    /// whose every sequence asks for the pick of its one row does this itself
    /// with the picks; a caller that samples otherwise, or drafts, says so
    /// here once it knows.
    pub fn expect(&mut self, next: &[(u32, &[u32])]) -> Result<(), Error> {
        self.flow.lock_ngram().expect(next)
    }

    /// Settles the draft windows of the last step: `accepted[i]` rows of the
    /// `i`-th of them count. The commit is enqueued at once and runs before
    /// the next step.
    pub fn accept(&mut self, accepted: &[u32]) -> Result<(), Error> {
        let windows = {
            let mut ngram = self.flow.lock_ngram();
            let windows = ngram.has_windows();
            ngram.settle(accepted)?;
            windows
        };
        if windows {
            for (part, stream) in self.parts.iter_mut().zip(&self.streams) {
                part.enqueue_commit(stream, accepted, &[], ares_gpu::DevicePtr::NULL)?;
            }
        }
        Ok(())
    }

    /// The logits of the `i`-th wanted row of the last step.
    pub fn logits(&self, i: usize) -> Option<&[f32]> {
        let n_vocab = self.c.n_vocab;
        let all = self.parts.iter().find(|part| part.has_head())?.logits(self.n_out);
        all.get(i * n_vocab..(i + 1) * n_vocab)
    }

    /// What the last step took.
    pub fn last_time(&self) -> StepTime {
        self.last
    }

    /// The devices of the session, in the order of the layers.
    pub fn devices(&self) -> &[B::Device] {
        &self.devices
    }

    /// The choices the session was opened with.
    pub fn options(&self) -> &SessionOptions {
        &self.opts
    }
}

impl<B: MixtureGpu> Session<'_, B> {
    /// Lets everything that still runs end, so that the parts can go: nothing of the session may
    /// be freed under a running kernel. A second call finds nothing to do.
    fn wind_down(&mut self) {
        // Nothing may synchronise with a device while a kernel there waits for the host or for
        // the other part: the store goes on serving what a broken step left waiting, and the
        // exits let the parts' kernels go, until every stream is idle or its device has failed.
        // A kernel that neither of them reaches ends by the limit of its own polls.
        let idle = || self.streams.iter().all(|s| s.is_idle().unwrap_or(true));
        while !idle() {
            self.flow.drain(idle);
        }
        for stream in &self.streams {
            let _ = stream.synchronize();
        }
        // The flags go with the parts: nothing writes them from here on.
        for index in 0..self.parts.len() {
            self.flow.close_exit(index);
        }
    }
}

impl<B: MixtureGpu> Drop for Session<'_, B> {
    fn drop(&mut self) {
        self.wind_down();
    }
}

#[cfg(test)]
mod tests {
    use ares_cuda::{CacheFormat, Device, Wait, device_count};
    use ares_gguf::Gguf;
    use ares_gpu::{Segment, StepRecord};

    use super::*;
    use crate::mixture::{ModelOptions, Options, Spread, StepEnv};
    use crate::qwen4exp::synthetic::Synthetic;

    /// A worker that fails before it writes the flag the mixer waits for leaves a kernel of the
    /// mixer waiting on the peer's exchange flag; the session's end must let it go before the
    /// parts are freed.
    #[test]
    fn a_hand_driven_session_lets_a_waiting_kernel_go_before_its_parts_drop() {
        if std::env::var_os("ARES_TEST_CUDA").is_none() {
            eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
            return;
        }
        if device_count().expect("the CUDA driver") < 2 {
            eprintln!("skipped: two devices that share layers");
            return;
        }
        let synthetic = Synthetic::small_kernels(11);
        let dir = ares_testing::temp::TempDir::new("session-drop");
        let path = dir.file("model.gguf", &synthetic.bytes());
        let gguf = Gguf::open(&path).expect("the writer makes a valid file");
        let (architecture, shape) = crate::mixture::describe(&gguf).expect("the mixture's shape");
        let tensors = (architecture.tensors)(&gguf).expect("the mixture's tensors");
        let devices =
            vec![Device::open(0, Wait::Block).unwrap(), Device::open(1, Wait::Block).unwrap()];
        let options = SessionOptions {
            model: ModelOptions {
                part: Options {
                    kv: (CacheFormat::Q8, CacheFormat::Q8),
                    logit_rows: 8,
                    window_rows: 8,
                    cells: 512,
                    ..Options::default()
                },
                headroom: 512 << 20,
                spread: Spread::Tensor {
                    mixer: Some(0),
                    core_share: Some(0.5),
                    shared_on_mixer: Some(false),
                    worker_shares: None,
                },
                reserve: Some(0),
                cpu_workers: Some(2),
                ..ModelOptions::default()
            },
            ram_tier: Some(64 << 20),
            ..SessionOptions::default()
        };
        let mut session = Session::open(&gguf, &shape, &tensors, devices, options)
            .expect("the model opens on two cards that share layers");
        let count = shape.experts().count as u32;
        session.fill(&mut |_| (0..count).collect()).expect("the tiers fill");

        // Both parts wait for the other's flags, so both have an exit open, as the runtime's
        // devices have. Device 0 is the mixer, as asked.
        assert_eq!(session.placement().tensor.as_ref().map(|t| t.mixer), Some(0));
        let open = |session: &Session<'_>| {
            session.flow.exits.iter().filter(|exit| exit.lock().unwrap().is_some()).count()
        };
        assert_eq!(open(&session), 2, "an exit of a part is not open");

        // A step in which the worker fails before it writes the flag the mixer waits for: the
        // mixer's first layer is enqueued and the worker's is not.
        let tokens: Vec<u32> = (0..4).map(|i| (i * 7 + 1) % shape.n_vocab as u32).collect();
        let segments =
            vec![Segment { row0: 0, n_rows: tokens.len() as u32, slot: 0, pos0: 0, direct: true }];
        let out_rows = [tokens.len() as u32 - 1];
        let record = StepRecord::new(&segments, &tokens, None, &out_rows).unwrap();
        let asked: Vec<(u32, &[u32])> = vec![(0, tokens.as_slice())];
        session.flow.lock_ngram().ask(&asked).unwrap();
        session.flow.lock_feed().store.grow_ram(1).unwrap();
        session.step += 1;
        let dims = record.dims();
        let windows: Vec<(u32, u32)> = Vec::new();
        for (index, stream) in session.streams.iter().enumerate() {
            let windows = Some((windows.as_slice(), None));
            session
                .flow
                .begin(u64::from(session.step), dims.n_rows, &tokens, windows, index, stream, None)
                .unwrap();
            session.flow.look_ahead(&mut session.parts[index], index, dims.n_rows, stream).unwrap();
        }
        let per_step = 8 * (shape.n_layer() as u32 + 1);
        let xbase = session.step.wrapping_mul(per_step).wrapping_add(1);
        for device in 0..session.parts.len() {
            let env = StepEnv {
                trees: &[],
                tree_parents: &[],
                stream: &session.streams[device],
                record: &record,
                segments: &segments,
                token: session.step,
                tokens: &tokens,
                ngram: None,
                inbound: None,
                xbase,
                pools: session.pools[device].ptr(),
                replay: &[],
            };
            session.parts[device].begin(&env).unwrap();
        }
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &session.streams[0],
            record: &record,
            segments: &segments,
            token: session.step,
            tokens: &tokens,
            ngram: None,
            inbound: None,
            xbase,
            pools: session.pools[0].ptr(),
            replay: &[],
        };
        session.flow.enqueue_layer(&mut session.parts[0], 0, &env, 0).unwrap();
        // Long after a layer of this small model would have ended.
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !session.streams[0].is_idle().unwrap(),
            "the mixer's kernel waits for the worker's flag"
        );
        let started = Instant::now();
        session.wind_down();
        let took = started.elapsed();
        assert!(session.streams.iter().all(|s| s.is_idle().unwrap()), "a kernel still runs");
        assert_eq!(open(&session), 0, "an exit is open while the parts go");
        // The exits let it go, not the limit of its polls.
        assert!(took < Duration::from_secs(2), "the session's end took {took:?}");
    }
}
