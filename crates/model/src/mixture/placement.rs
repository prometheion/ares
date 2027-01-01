//! Which device holds what of which layer, and what is left for expert
//! slots.
//!
//! **By layers** ([`Placement::plan`], [`Placement::at`]): a device holds a
//! contiguous range of layers with everything they need (dense weights,
//! recurrent state, K/V and key pools, scratch), and the experts of a layer
//! live on the layer's device. What a device has left after that is its
//! budget for expert slots. One sequence then uses one device at a time.
//!
//! **Every device on every layer** ([`Placement::tensor`]): one device, the
//! mixer, holds the residual streams, every stream mixer, the router and the
//! attention layers; the others, the workers, get the mixed input of every
//! half block and return their shares of the output. They share the key heads
//! of the recurrent layers (the mixer by a share that is a parameter, the
//! workers the rest by their read speeds), one of them computes the shared
//! expert, and every routed expert has an owner ([`Placement::owner`]): the
//! device that computes it and holds it in a slot when it is in VRAM. No
//! weight is on two devices. Each worker exchanges with the mixer on the route
//! of their pair ([`TensorPlan::routes`]).
//!
//! Who owns an expert follows the memory first: each device's slots are to
//! be full of experts it owns, because an expert outside its slot costs more
//! than an unbalanced half block. Without a recorded routing a fixed rule
//! gives each device the share of every layer's experts that its slot bytes
//! are of all slot bytes. With one ([`Placement::assign`]) the hot experts
//! are dealt out by the devices' speed, and what a step can miss goes to the
//! device that an upload reaches faster.
//!
//! The ranges of a split by layers are chosen so that the smallest share of
//! its experts that any device can hold in slots is as large as possible: a
//! layer whose experts are mostly outside VRAM makes every token wait for
//! reads, wherever the other layers are. The rule reads only what the devices
//! report (free memory, multiprocessors) and the model's sizes.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_gpu::{MixerMatrix, Route};
use ares_runtime::ModelError;

use super::Error;
use super::load::{
    LayerShare, Role, head_bytes, head_mixer_of, key_head_unit, layer_bytes, streams_of,
};
use super::options::{ModelOptions, Spread};
use super::part::{Frame, Options, PartShape};
use super::roles::{self, RoleTrial};
use crate::blocks::invalid;
use crate::lora::LoraSet;
use crate::mixture::backend::prelude::*;
use crate::pipeline::shape::StreamMix;
use crate::pipeline::{ExpertTensors, MixerTensors, Shape, Tensors};

/// What a device offers, with `C` its backend's planner configuration (CUDA's by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory<C = ares_cuda::PlanConfig> {
    /// Bytes the model may take: what the device reports free, less what is
    /// to stay free.
    pub budget: u64,
    /// The device's multiprocessors (0 on Vulkan), of which CUDA's planner configuration is
    /// made.
    pub multiprocessors: u32,
    /// How the device's attention planner cuts a step (`MixtureGpu::frame_plan`): it bounds
    /// the partial states, and with them the scratch, of a part's frame there.
    pub plan: C,
    /// What the experts' owners of devices that share every layer are divided by in place of
    /// `budget`: the budget the device would give if nothing else held any of its memory
    /// (`ares_gpu::Device::room_of_whole`, less the same headroom), which does not move
    /// between two loads as the free memory does (#167). `None`: the budget.
    pub share_basis: Option<u64>,
}

impl DeviceMemory {
    /// A CUDA device of `multiprocessors` multiprocessors on which the model may take
    /// `budget` bytes.
    pub fn cuda(budget: u64, multiprocessors: u32) -> Self {
        let plan = super::part::frame_plan_config(multiprocessors);
        Self { budget, multiprocessors, plan, share_basis: None }
    }
}

impl<C> DeviceMemory<C> {
    /// The memory with `basis` as what the experts' owners are divided by
    /// ([`DeviceMemory::share_basis`]).
    pub fn with_share_basis(mut self, basis: u64) -> Self {
        self.share_basis = Some(basis);
        self
    }
}

/// The steps an expert share of two devices on every layer is taken in: a 64th, about 190 MiB
/// of a card of 12 GiB, far more than the free VRAM moves between two loads, and far less than
/// what would unbalance the devices. The workers' shares of the recurrent heads by their read
/// speeds are taken in the same steps, far more than a read's time moves between two loads.
const SHARE_STEPS: f64 = 64.0;

/// One device's share of the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePlan {
    /// The layers the device holds, or holds a share of.
    pub layers: Range<usize>,
    /// Whether it holds the final mixer and the output head.
    pub head: bool,
    /// Bytes of dense weights.
    pub weights: u64,
    /// Bytes of recurrent state, for all sequence slots.
    pub state: u64,
    /// Bytes of the K/V pools and key pools of its attention layers.
    pub pools: u64,
    /// Bytes of scratch, kept window inputs, route records, step inputs and
    /// tables, and on a device after the first of a split by layers the inbox
    /// of the residual (`inbox_bytes`).
    pub step: u64,
    /// Bytes left for expert slots.
    pub slots: u64,
    /// Bytes the budget leaves beside everything but expert slots: `slots`, before it is cut to
    /// what the experts can fill.
    pub room: u64,
    /// Bytes of all experts the device owns: those of its layers, or its
    /// share of every layer's.
    pub experts: u64,
}

impl DevicePlan {
    /// The share of its layers' experts the device can hold in slots.
    pub fn slot_share(&self) -> f64 {
        if self.experts == 0 { 1.0 } else { (self.slots as f64 / self.experts as f64).min(1.0) }
    }
}

/// How devices share every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorPlan {
    /// The device that holds the residual streams and runs the mixers.
    pub mixer: usize,
    /// Per device and layer, what the device holds of the layer.
    pub shares: Vec<Vec<LayerShare>>,
    /// Per device, the share of every layer's experts it owns.
    pub expert_share: Vec<f64>,
    /// Per layer and expert the device that owns it, when the owners were
    /// assigned from a recorded routing ([`Placement::assign`]); otherwise
    /// an expert's owner follows from `expert_share` alone.
    pub owners: Option<Vec<Vec<u8>>>,
    /// The choices the placement was made from (measured at load unless they
    /// were given): another placement of the same choices on the same devices
    /// lays the state out the same way.
    pub choice: TensorChoice,
    /// How all the devices reach each other ([`Route::between`]): into each other's memory
    /// when every pair has peer access, otherwise through page-locked host memory.
    pub route: Route,
    /// Per device, the route of its exchange with the mixer ([`Route::pair`]): a worker's
    /// with the mixer; the mixer's own is the host's when any worker reaches it through host
    /// memory (it then opens a mailbox for those), else the peer route. Three cards of which
    /// two reach each other directly use that link for their pair.
    pub routes: Vec<Route>,
    /// Per device, the time of a read of a stream mixer measured at load ([`read_time`]), which
    /// named the mixer (the fastest, unless the mixer was given) and the shares of the recurrent
    /// heads; empty where nothing was measured (a plan by numbers).
    pub reads: Vec<Duration>,
}

impl TensorPlan {
    /// The route of device `device`'s exchange with the mixer ([`TensorPlan::routes`]).
    pub fn route_of(&self, device: usize) -> Route {
        self.routes.get(device).copied().unwrap_or(self.route)
    }
}

/// The choices of a placement in which devices work on every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorChoice {
    /// The device that holds the residual streams and runs every mixer: the
    /// one whose reads are faster.
    pub mixer: usize,
    /// The mixer device's share of the key heads of the recurrent layers;
    /// the workers compute the rest.
    pub core_share: f64,
    /// Whether the mixer device computes the shared expert; otherwise the
    /// first worker does, while the mixer routes.
    pub shared_on_mixer: bool,
    /// The workers' shares of the key heads the mixer leaves, in the order of the workers
    /// ([`Placement::workers`]), summing to 1: by default their read speeds' shares of all the
    /// workers' (`choose`). Empty: even shares.
    pub worker_shares: Vec<f64>,
}

/// What one device's part is built as.
#[derive(Clone, Debug)]
pub struct PartPlan {
    /// What the part is to the residual streams.
    pub role: Role,
    /// The first layer it holds or shares.
    pub first: usize,
    /// What it holds of each layer from `first` on.
    pub shares: Vec<LayerShare>,
    /// Whether it holds the final mixer and the output head.
    pub head: bool,
    /// How many devices it exchanges with on every layer: the mixer's workers, a worker's
    /// mixer (one), none for whole layers.
    pub peers: usize,
}

/// The split of a model over devices.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// Per device, in the order of the layers.
    pub devices: Vec<DevicePlan>,
    /// How the devices share the layers when all work on every one.
    pub tensor: Option<TensorPlan>,
    /// What the trial at load measured of the devices' roles, when it chose this placement
    /// (`roles.rs`): the workers' roles, and under [`Spread::Trial`] the split by layers
    /// against every device on every layer; `None` when nothing was timed.
    pub trial: Option<RoleTrial>,
    /// What the trial at load measured of the bounds of a split by layers, when it chose
    /// them (`roles.rs`); `None` when the bounds were given or follow the devices' memory.
    pub layers: Option<roles::LayerTrial>,
}

/// The bounds of a split by layers that gives each device its `shares` of the `layers` layers:
/// the first layer of every device and the number of layers, every device with at least one
/// layer. `None` when the shares are not one positive number per device, or leave a device no
/// layer.
pub fn layer_bounds(layers: usize, devices: usize, shares: &[f64]) -> Option<Vec<usize>> {
    if shares.len() != devices || devices == 0 || layers < devices {
        return None;
    }
    if shares.iter().any(|share| !share.is_finite() || *share <= 0.0) {
        return None;
    }
    let total: f64 = shares.iter().sum();
    let mut bounds = Vec::with_capacity(devices + 1);
    bounds.push(0);
    let mut at = 0.0;
    for (d, share) in shares.iter().enumerate() {
        at += share;
        let last = d + 1 == devices;
        // The devices after this one keep a layer each.
        let most = layers - (devices - 1 - d);
        let end = if last { layers } else { (at / total * layers as f64).round() as usize };
        bounds.push(end.clamp(d + 1, most).max(bounds[d] + 1));
    }
    Some(bounds)
}

/// What the drafters of a model opened with `opts` take on the device of `memory`, which has the
/// head.
fn drafters<C: ares_gpu::PlanConfig>(
    opts: &Options,
    memory: &DeviceMemory<C>,
) -> Result<u64, ModelError> {
    let block = opts.mtp_block.as_ref();
    let block = block.map(|block| block.bytes(opts, (memory.multiprocessors, memory.plan)));
    Ok(opts.drafter_bytes + block.transpose()?.map_or(0, |block| block.total()))
}

/// Device memory that is set aside next to what the model counts: the
/// driver rounds every allocation up, and the expert store has tables and
/// staging of its own.
pub(super) const MARGIN: u64 = 32 << 20;

/// The parcels a split by layers hands the residual over in (`Model::links`).
pub(super) const PARCELS: usize = 2;

/// Bytes of the inbox of a device that receives the residual from the one before it in a
/// split by layers: [`PARCELS`] parcels of a step's rows (`opts.max_rows`, the widest step a
/// prompt read alone takes when the slots lend for it), each row `n_stream * n_embd` floats.
/// The runtime takes it on the receiving device before the model opens (`ares_runtime`'s
/// links), so it is no room for slots there: 640 MiB for Flash-Next's steps of 8192 rows.
pub(super) fn inbox_bytes(c: &Shape, opts: &Options) -> u64 {
    PARCELS as u64 * u64::from(opts.max_rows) * c.wide() as u64 * 4
}

/// Bytes of the dense weights of every layer held whole.
fn whole_layers(
    c: &Shape,
    w: &Tensors<'_>,
    lora: Option<&Arc<LoraSet>>,
) -> Result<Vec<u64>, ModelError> {
    (0..c.n_layer())
        .map(|l| layer_bytes(c, w, lora, l, Role::Whole, &LayerShare::whole(c, l)))
        .collect()
}

/// Bytes of one routed expert of `layer` in the file; 0 for a layer without experts.
fn expert_bytes(w: &Tensors<'_>, layer: usize) -> u64 {
    w.layers[layer].ffn.routed().map_or(0, ExpertTensors::expert_bytes)
}

impl Placement {
    /// The split of the model over `devices` that leaves the most room for
    /// expert slots where it is scarcest.
    ///
    /// # Errors
    ///
    /// When the dense parts do not fit: the model needs more devices or a
    /// smaller context.
    pub fn plan<C: ares_gpu::PlanConfig>(
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        devices: &[DeviceMemory<C>],
    ) -> Result<Self, ModelError> {
        let (n_layer, n_dev) = (c.n_layer(), devices.len());
        if n_dev == 0 || n_dev > n_layer {
            return Err(invalid(format!("{n_dev} devices for {n_layer} layers")));
        }
        let weights = whole_layers(c, w, opts.lora.as_ref())?;
        let head = head_bytes(w, opts.lora.as_ref());
        // best[d][b]: the best worst share when devices 0..=d hold the layers
        // 0..b, and the first layer of device d in that split.
        let mut best = vec![vec![(f64::NEG_INFINITY, 0usize); n_layer + 1]; n_dev];
        let mut plans = vec![vec![None; n_layer + 1]; n_dev];
        for d in 0..n_dev {
            // The devices after this one need a layer each.
            for b in d + 1..=n_layer - (n_dev - 1 - d) {
                let last = d == n_dev - 1;
                if last && b != n_layer {
                    continue;
                }
                let starts = if d == 0 { 0..1 } else { d..b };
                for a in starts {
                    let before = if d == 0 { f64::INFINITY } else { best[d - 1][a].0 };
                    if before == f64::NEG_INFINITY {
                        continue;
                    }
                    let Some(plan) = Self::device(c, w, opts, &devices[d], &weights, head, a..b)?
                    else {
                        continue;
                    };
                    let worst = before.min(plan.slot_share());
                    if worst > best[d][b].0 {
                        best[d][b] = (worst, a);
                        plans[d][b] = Some(plan);
                    }
                }
            }
        }
        if best[n_dev - 1][n_layer].0 == f64::NEG_INFINITY {
            return Err(ModelError::NoRoom(format!(
                "the dense parts of the model ({} MiB of weights, and state, K/V for {} cells and \
                 scratch) do not fit on {n_dev} device(s) with {} MiB to give",
                (weights.iter().sum::<u64>() + head) >> 20,
                opts.cells,
                devices.iter().map(|d| d.budget).sum::<u64>() >> 20,
            )));
        }
        let mut chosen = Vec::with_capacity(n_dev);
        let mut end = n_layer;
        for d in (0..n_dev).rev() {
            let plan = plans[d][end].take().ok_or_else(|| invalid("no placement was kept"))?;
            end = plan.layers.start;
            chosen.push(plan);
        }
        chosen.reverse();
        Ok(Self { devices: chosen, tensor: None, trial: None, layers: None })
    }

    /// A split at given layers: device `d` holds `bounds[d]..bounds[d + 1]`
    /// (`bounds` starts at 0 and ends at the number of layers).
    ///
    /// # Errors
    ///
    /// Bounds that are not such a list, or a device whose share does not fit.
    pub fn at<C: ares_gpu::PlanConfig>(
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        devices: &[DeviceMemory<C>],
        bounds: &[usize],
    ) -> Result<Self, ModelError> {
        let ordered = bounds.windows(2).all(|p| p[0] < p[1]);
        if bounds.len() != devices.len() + 1
            || bounds.first() != Some(&0)
            || bounds.last() != Some(&c.n_layer())
            || !ordered
        {
            return Err(invalid(format!(
                "layer bounds {bounds:?} for {} devices and {} layers",
                devices.len(),
                c.n_layer()
            )));
        }
        let weights = whole_layers(c, w, opts.lora.as_ref())?;
        let head = head_bytes(w, opts.lora.as_ref());
        let devices = devices
            .iter()
            .zip(bounds.windows(2))
            .map(|(memory, pair)| {
                let layers = pair[0]..pair[1];
                if c.moe_range(layers.clone()).is_empty() {
                    return Err(invalid(format!(
                        "the layers {layers:?} have no experts: every device takes a layer with some"
                    )));
                }
                Self::device(c, w, opts, memory, &weights, head, layers.clone())?.ok_or_else(|| {
                    ModelError::NoRoom(format!(
                        "the layers {layers:?} do not fit in {} MiB",
                        memory.budget >> 20
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { devices, tensor: None, trial: None, layers: None })
    }

    /// Every device on every layer, as `choice` says: the mixer and the others, its workers,
    /// each exchanging with the mixer on the route of their pair (`routes`, per device: see
    /// [`TensorPlan::routes`]; empty: `route` for all).
    ///
    /// # Errors
    ///
    /// Fewer than two devices, a mixer that is none of them, a share outside 0 to 1, workers'
    /// shares that are not one per worker summing to 1, or a device whose share does not fit.
    pub fn tensor<C: ares_gpu::PlanConfig>(
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        devices: &[DeviceMemory<C>],
        choice: &TensorChoice,
        route: Route,
        routes: &[Route],
    ) -> Result<Self, ModelError> {
        let n = devices.len();
        let workers_fit = choice.worker_shares.is_empty()
            || (choice.worker_shares.len() == n.saturating_sub(1)
                && choice.worker_shares.iter().all(|s| (0.0..=1.0).contains(s))
                && (choice.worker_shares.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        if n < 2
            || choice.mixer >= n
            || !(0.0..=1.0).contains(&choice.core_share)
            || !workers_fit
            || !(routes.is_empty() || routes.len() == n)
        {
            return Err(invalid(format!(
                "{n} devices and {choice:?}: two or more devices share the layers, one of them \
                 the mixer, the workers' shares one per worker summing to 1"
            )));
        }
        refuse_unshared(c).map_err(ModelError::from)?;
        let shares = core_shares(c, w, choice, n);
        let head = head_bytes(w, opts.lora.as_ref());
        let all_experts: u64 =
            (0..c.n_layer()).map(|l| expert_bytes(w, l) * c.experts().count as u64).sum();
        let mut plans = Vec::with_capacity(n);
        // Per device the room its share of the experts is figured from.
        let mut share_room = Vec::with_capacity(n);
        for (device, memory) in devices.iter().enumerate() {
            let role = if device == choice.mixer { Role::Mixer } else { Role::Worker };
            let shape = PartShape {
                role,
                first: 0,
                shares: shares[device].clone(),
                head: role == Role::Mixer,
                peers: if role == Role::Mixer { n - 1 } else { 1 },
            };
            let frame = Frame::new_for(c, opts, &shape, memory.multiprocessors, &[], memory.plan)?;
            let mut dense = if shape.head { head } else { 0 };
            for (layer, share) in shape.shares.iter().enumerate() {
                dense += layer_bytes(c, w, opts.lora.as_ref(), layer, role, share)?;
            }
            let state = frame.state_bytes_per_slot() * u64::from(opts.max_slots);
            let step = frame.step_bytes(opts);
            let drafters = if shape.head { drafters(opts, memory)? } else { 0 };
            let fixed = dense + drafters + state + frame.pool_bytes() + step + MARGIN;
            let left = memory.budget.checked_sub(fixed).ok_or_else(|| {
                ModelError::NoRoom(format!(
                    "the {role:?}'s share ({} MiB of weights, and state, K/V for {} cells and \
                     scratch) does not fit in {} MiB",
                    dense >> 20,
                    opts.cells,
                    memory.budget >> 20
                ))
            })?;
            plans.push(DevicePlan {
                layers: 0..c.n_layer(),
                head: shape.head,
                weights: dense,
                state,
                pools: frame.pool_bytes(),
                step,
                slots: left,
                room: left,
                experts: 0,
            });
            share_room.push(memory.share_basis.map_or(left, |basis| basis.saturating_sub(fixed)));
        }
        // A device owns the share of the experts that its slots are of all
        // slots; with more room than experts, every expert has a slot. The
        // slots follow the free VRAM at load, which moves by megabytes between
        // two loads, and an expert whose point lay at the edge of the shares
        // changed owner and was summed into the other partial (GitHub issue
        // #167). So the share is figured from the room the device would have
        // if nothing else held its memory (`share_basis`, where the caller
        // gives it), and taken in steps of `SHARE_STEPS`.
        let room: u64 = share_room.iter().sum();
        let mut expert_share = Vec::with_capacity(n);
        let mut given = 0.0;
        for (device, plan) in plans.iter_mut().enumerate() {
            // Every device but the last its room's share in steps, the last what is left.
            let share = if device + 1 == n {
                1.0 - given
            } else {
                let share = if room == 0 {
                    1.0 / n as f64
                } else {
                    share_room[device] as f64 / room as f64
                };
                ((share * SHARE_STEPS).round() / SHARE_STEPS).min(1.0 - given)
            };
            given += share;
            plan.experts = (share * all_experts as f64) as u64;
            // A layer's owners are not cut exactly by the share, so a device
            // with room may hold more of a layer than its share of it.
            plan.slots = plan.slots.min(all_experts + (all_experts >> 6));
            expert_share.push(share);
        }
        Ok(Self {
            devices: plans,
            tensor: Some(TensorPlan {
                mixer: choice.mixer,
                shares,
                expert_share,
                owners: None,
                choice: choice.clone(),
                route,
                routes: if routes.is_empty() { vec![route; n] } else { routes.to_vec() },
                reads: Vec::new(),
            }),
            trial: None,
            layers: None,
        })
    }

    /// The share of one device, or `None` when it does not fit there.
    fn device<C: ares_gpu::PlanConfig>(
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        memory: &DeviceMemory<C>,
        weights: &[u64],
        head_bytes: u64,
        layers: Range<usize>,
    ) -> Result<Option<DevicePlan>, ModelError> {
        let head = layers.end == c.n_layer();
        // A device without experts has no tier to give its room to, and no route record to send.
        if c.moe_range(layers.clone()).is_empty() {
            return Ok(None);
        }
        let shape = PartShape::whole(c, layers.clone(), head);
        let frame = Frame::new_for(c, opts, &shape, memory.multiprocessors, &[], memory.plan)?;
        let dense = weights[layers.clone()].iter().sum::<u64>() + if head { head_bytes } else { 0 };
        // The drafters' bytes are the head's device's, beside its share of the model; a
        // device after the first receives the residual in an inbox of its own.
        let drafters = if head { drafters(opts, memory)? } else { 0 };
        let inbox = if layers.start > 0 { inbox_bytes(c, opts) } else { 0 };
        let state = frame.state_bytes_per_slot() * u64::from(opts.max_slots);
        // A device before the one with the head holds the taps of its own layers for the
        // drafter there.
        let taps =
            if head { 0 } else { opts.dflash_layers.iter().filter(|l| layers.contains(l)).count() };
        let held = crate::pipeline::handover::held_tap_bytes(taps, opts.max_rows, c.n_embd as u32);
        let step = frame.step_bytes(opts) + held;
        let fixed = dense + drafters + inbox + state + frame.pool_bytes() + step + MARGIN;
        let experts: u64 =
            layers.clone().map(|l| expert_bytes(w, l) * c.experts().count as u64).sum();
        // The fewest slots a step can need of every layer must fit as well;
        // the store checks that when it is planned.
        Ok(memory.budget.checked_sub(fixed).map(|left| DevicePlan {
            layers,
            head,
            weights: dense,
            state,
            pools: frame.pool_bytes(),
            step: step + inbox,
            slots: left.min(experts + (experts >> 6)),
            room: left,
            experts,
        }))
    }

    /// Gives every expert its owner from a recorded routing, for devices that share the
    /// layers: `counts[layer][expert]` says how often the expert was picked,
    /// `slots[device][layer]` how many experts of the layer the device can hold,
    /// `picks[device]` is the share of the picks the device's experts are to get (its speed's
    /// share of all), and `tail` is the device on which an expert outside its slot costs
    /// least.
    ///
    /// The experts that fit the devices' slots, the most used, are dealt out hottest first,
    /// each to the device that is furthest behind its share of the picks among those that
    /// have slots left (on a tie the earlier device, the tail last). So the faster devices
    /// get more of the hot experts and all fill their slots. Everything else, which is what a
    /// step can miss, is the `tail` device's: the others own no more than they hold and never
    /// wait for an expert.
    ///
    /// The owners are fixed from then on. A routing that drifts away from
    /// the recorded one leaves the devices without the tail with experts that
    /// are no longer the hot ones; owners that follow the heat are not built.
    pub fn assign(
        &mut self,
        counts: &[Vec<u32>],
        slots: &[Vec<usize>],
        picks: &[f64],
        tail: usize,
    ) {
        let Some(tensor) = &mut self.tensor else { return };
        let n = picks.len().max(1);
        let tail = tail.min(n - 1);
        // The devices in the order a tie goes: the tail last.
        let order_of_ties: Vec<usize> = (0..n).filter(|d| *d != tail).chain([tail]).collect();
        let mut owners = Vec::with_capacity(counts.len());
        for (layer, counts) in counts.iter().enumerate() {
            let mut order: Vec<usize> = (0..counts.len()).collect();
            order.sort_by_key(|e| (std::cmp::Reverse(counts[*e]), *e));
            let room: Vec<usize> = (0..n)
                .map(|device| slots.get(device).and_then(|s| s.get(layer)).copied().unwrap_or(0))
                .collect();
            let mut owner = vec![tail as u8; counts.len()];
            let mut heat = vec![0.0f64; n];
            let mut held = vec![0usize; n];
            for expert in order.into_iter().take(room.iter().sum()) {
                // Furthest behind its share: the least heat for its share of the picks,
                // compared crosswise (`heat[d] / picks[d]` without dividing by a zero).
                let mut best: Option<usize> = None;
                for &d in order_of_ties.iter().filter(|d| held[**d] < room[**d]) {
                    best = match best {
                        Some(b) if heat[d] * picks[b] >= heat[b] * picks[d] => Some(b),
                        _ => Some(d),
                    };
                }
                let Some(d) = best else { break };
                owner[expert] = d as u8;
                heat[d] += f64::from(counts[expert]);
                held[d] += 1;
            }
            owners.push(owner);
        }
        tensor.owners = Some(owners);
    }

    /// What device `index` is built as: its role, the layers it holds or
    /// shares and what it holds of each.
    pub fn part(&self, c: &Shape, index: usize) -> PartPlan {
        let plan = &self.devices[index];
        match &self.tensor {
            Some(tensor) => PartPlan {
                role: if index == tensor.mixer { Role::Mixer } else { Role::Worker },
                first: plan.layers.start,
                shares: tensor.shares[index].clone(),
                head: plan.head,
                peers: if index == tensor.mixer { self.devices.len() - 1 } else { 1 },
            },
            None => PartPlan {
                role: Role::Whole,
                first: plan.layers.start,
                shares: plan.layers.clone().map(|layer| LayerShare::whole(c, layer)).collect(),
                head: plan.head,
                peers: 0,
            },
        }
    }

    /// The number of devices.
    pub fn n_devices(&self) -> usize {
        self.devices.len()
    }

    /// The device that holds `layer` when the model is split by layers.
    pub fn device_of(&self, layer: usize) -> Option<usize> {
        self.devices.iter().position(|d| d.layers.contains(&layer))
    }

    /// Of the taps of a DFlash drafter, which reads the model's layers `layers` (in their
    /// order), those each device before the drafter's gives under a layer split: the numbers of
    /// the taps, per device. Empty where the drafter's device holds every layer or every device
    /// has a share of each.
    pub fn taps_before(&self, layers: &[usize]) -> Vec<Vec<usize>> {
        let Some(head) = self.devices.iter().position(|d| d.head) else { return Vec::new() };
        if self.tensor.is_some() {
            return Vec::new();
        }
        crate::pipeline::handover::taps_before(layers, head, |device, layer| {
            self.devices[device].layers.contains(&layer)
        })
    }

    /// The device that owns expert `expert` of `layer`: it computes the
    /// expert, and holds it in a slot when the expert is in VRAM.
    pub fn owner(&self, layer: usize, expert: u32) -> usize {
        let Some(tensor) = &self.tensor else {
            return self.device_of(layer).unwrap_or(0);
        };
        if let Some(owner) =
            tensor.owners.as_ref().and_then(|o| o.get(layer)?.get(expert as usize).copied())
        {
            return usize::from(owner);
        }
        // A point per expert: the multiples of the golden ratio spread
        // evenly over [0, 1) whatever the numbers of the experts a text
        // uses, shifted from layer to layer.
        let x = (u64::from(expert) + 1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((layer as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let point = (x >> 11) as f64 / (1u64 << 53) as f64;
        let mut edge = 0.0;
        for (device, share) in tensor.expert_share.iter().enumerate() {
            edge += share;
            if point < edge {
                return device;
            }
        }
        tensor.expert_share.len() - 1
    }

    /// The device that owns each expert of each layer,
    /// `owners[layer * n_experts + expert]` ([`Placement::owner`]).
    pub fn owners(&self, c: &Shape) -> Vec<u8> {
        (0..c.n_layer())
            .flat_map(|layer| {
                (0..c.experts().count as u32).map(move |expert| self.owner(layer, expert) as u8)
            })
            .collect()
    }

    /// The workers of devices that share every layer, in the order of the devices: every
    /// device but the mixer (none without a tensor split).
    pub fn workers(&self) -> Vec<usize> {
        let Some(tensor) = &self.tensor else { return Vec::new() };
        (0..self.devices.len()).filter(|d| *d != tensor.mixer).collect()
    }

    /// Per layer and expert, which device the mixer leaves the expert to: 0 for its own,
    /// `k + 1` for its worker `k` ([`Placement::workers`]), as the mixer's route split reads
    /// it.
    pub fn peer_owners(&self, c: &Shape) -> Vec<u8> {
        let workers = self.workers();
        self.owners(c)
            .into_iter()
            .map(|owner| {
                let owner = usize::from(owner);
                workers.iter().position(|w| *w == owner).map_or(0, |k| k as u8 + 1)
            })
            .collect()
    }
}

/// What each of `n` devices that share every layer computes of each layer, as `choice`
/// says. The mixer takes the first key heads of a recurrent layer, in units that keep the
/// columns of the output projection whole blocks, and the workers the rest by their shares
/// (`TensorChoice::worker_shares`, even where none are given), in the order of the devices;
/// what the rounding of one layer leaves of a device's share is carried into the next. An
/// attention layer is the mixer's. The shared expert is the mixer's, or else the first
/// worker's.
fn core_shares(
    c: &Shape,
    w: &Tensors<'_>,
    choice: &TensorChoice,
    n: usize,
) -> Vec<Vec<LayerShare>> {
    let workers: Vec<usize> = (0..n).filter(|d| *d != choice.mixer).collect();
    let mut shares = vec![Vec::with_capacity(c.n_layer()); n];
    let mut carry = 0.0;
    let mut carry_workers = vec![0.0; workers.len()];
    for weights in &w.layers {
        let (all, unit, cut) = match &weights.mixer {
            MixerTensors::Attention(_) => {
                let all = c.attention.n_head_kv as u32;
                (all, 1, all)
            }
            MixerTensors::Recurrent(r) => {
                let unit = key_head_unit(c, r) as u32;
                let units = c.recurrent.n_k_heads as u32 / unit;
                let ideal = choice.core_share * f64::from(units);
                let cut = ((ideal + carry).round().max(0.0) as u32).min(units);
                carry += ideal - f64::from(cut);
                (c.recurrent.n_k_heads as u32, unit, cut * unit)
            }
        };
        shares[choice.mixer].push(LayerShare { heads: 0..cut, shared: choice.shared_on_mixer });
        // The workers' units, cut by their shares; the last takes what is left.
        let left = (all - cut) / unit;
        let mut at = cut;
        for (j, &device) in workers.iter().enumerate() {
            let end = if j + 1 == workers.len() {
                all
            } else {
                let ideal = match choice.worker_shares.get(j) {
                    Some(share) => f64::from(left) * share,
                    None => f64::from(left) / workers.len() as f64,
                };
                let room = (all - at) / unit;
                let take = ((ideal + carry_workers[j]).round().max(0.0) as u32).min(room);
                carry_workers[j] += ideal - f64::from(take);
                at + take * unit
            };
            let shared = j == 0 && !choice.shared_on_mixer;
            shares[device].push(LayerShare { heads: at..end, shared });
            at = end;
        }
    }
    shares
}

/// The rounds of 64 reads [`read_time`] times on a device. The fastest counts: what else runs on
/// the host or the device (a launch that waits for a core, a clock that still rises) makes a
/// round slower, never faster. One round made the RTX 3060 the mixer of two cards beside an
/// RTX 4070, whose reads are some 1.5 times as fast, at one of four loads under a load average
/// of 24 (#363, 2026-12-22), and the plan and its bits went with it.
pub const READ_ROUNDS: u32 = 9;

/// The fastest of `rounds` times `round` measured.
fn fastest_round(
    rounds: u32,
    mut round: impl FnMut() -> Result<Duration, Error>,
) -> Result<Duration, Error> {
    let mut fastest = Duration::MAX;
    for _ in 0..rounds {
        fastest = fastest.min(round()?);
    }
    Ok(fastest)
}

/// How long a read of a stream mixer of the model's sizes takes on `device`:
/// the two fused launches over weights of the first layer's types, which are
/// bound by the device's memory as the model's dense products are; the fastest
/// of nine rounds (`READ_ROUNDS`).
pub fn read_time<B: MixtureGpu>(
    device: &B::Device,
    c: &Shape,
    w: &Tensors<'_>,
) -> Result<Duration, Error> {
    let (hc, n, rank) = (c.n_stream as u32, c.n_embd as u32, c.stream_mix.rank() as u32);
    let mixer = streams_of(&w.layers[0]).mixer.low_rank();
    let mixer = mixer.ok_or_else(|| Error::invalid("streams mixed by constants have no mixer"))?;
    let wide = u64::from(hc) * u64::from(n);
    // The bytes of a matrix of `values` values of the type it has in the file (whole blocks).
    let bytes = |ty: GgmlType, values: u64| ty.bytes_for(values).unwrap_or(4 * values);
    let zeroed = |bytes: u64| -> Result<B::DeviceBuffer, Error> {
        let buffer = B::DeviceBuffer::new(device, bytes.max(64))?;
        buffer.write(0, &vec![0u8; bytes.max(64) as usize])?;
        Ok(buffer)
    };
    let kernels = B::q4(device)?.mixer;
    let stream = B::Stream::new(device)?;
    let (r, norm, xn) = (zeroed(wide * 4)?, zeroed(wide * 4)?, zeroed(wide * 4)?);
    let down = zeroed(bytes(mixer.down.ty(), u64::from(rank) * wide))?;
    let up = zeroed(bytes(mixer.up.ty(), wide * u64::from(rank)))?;
    let partials = zeroed(B::MixerKernels::read_partials(1, hc, rank) * 4)?;
    let act = zeroed(B::Kernels::quantized_activation_bytes(n, 1))?;
    let run = |count: u32| -> Result<(), Error> {
        for _ in 0..count {
            // SAFETY: every buffer is of this device and of the sizes the
            // two launches read and write for one row.
            unsafe {
                kernels.read_down(
                    &stream,
                    r.ptr(),
                    r.ptr(),
                    None,
                    Some((
                        norm.ptr(),
                        xn.ptr(),
                        MixerMatrix { ptr: down.ptr(), ty: mixer.down.ty() },
                        None,
                    )),
                    partials.ptr(),
                    1,
                    hc,
                    n,
                    rank,
                    c.rms_eps,
                )?;
                kernels.read_up(
                    &stream,
                    xn.ptr(),
                    partials.ptr(),
                    MixerMatrix { ptr: up.ptr(), ty: mixer.up.ty() },
                    act.ptr(),
                    None,
                    None,
                    1,
                    hc,
                    n,
                    rank,
                )?;
            }
        }
        stream.synchronize()?;
        Ok(())
    };
    run(8)?;
    fastest_round(READ_ROUNDS, || {
        let started = Instant::now();
        run(64)?;
        Ok(started.elapsed() / 64)
    })
}

/// Whether the stream mixers of the model run as fused reads, which two devices that share every
/// layer need.
pub(super) fn reads_fused(c: &Shape, w: &Tensors<'_>, lora: Option<&Arc<LoraSet>>) -> bool {
    // An adapter on a mixer matrix runs the mixers as separate launches (`Part::open`).
    if lora.is_some_and(|set| targets_mixer(w, set)) {
        return false;
    }
    let Some(mixer) = streams_of(&w.layers[0]).mixer.low_rank() else { return false };
    // The rule of CUDA's kernels, which alone have the exchange between devices.
    ares_cuda::Q4Kernels::reads_fused(
        c.n_stream as u32,
        c.n_embd as u32,
        c.stream_mix.rank() as u32,
        &[mixer.down.ty(), mixer.up.ty()],
    )
}

/// What of a model's feed-forward parts keeps devices from sharing every layer, by its name. The
/// exchange carries the experts' part of a row with the shared expert's, in every layer: a norm of
/// the experts' sum would have to wait for every device's.
pub(super) fn unshared(c: &Shape) -> Option<&'static str> {
    if c.experts().width != c.n_embd {
        Some("experts narrower than the model")
    } else if c.stream_mix == StreamMix::Fixed {
        Some("streams mixed by constants")
    } else {
        (c.n_moe() < c.n_layer()).then_some("layers without experts")
    }
}

/// The refusal of a split that puts every device on every layer, where the model's feed-forward
/// parts keep devices from sharing them (`unshared`).
pub fn refuse_unshared(c: &Shape) -> Result<(), Error> {
    match unshared(c) {
        Some(what) => Err(Error::Invalid(format!(
            "every device on every layer is not built for {what}: split the model by layers"
        ))),
        None => Ok(()),
    }
}

/// Whether an adapter of `set` has a pair on a matrix of a stream mixer of `w`.
fn targets_mixer(w: &Tensors<'_>, set: &LoraSet) -> bool {
    let streams =
        w.layers.iter().map(streams_of).flat_map(|s| [Some(&s.mixer), s.ffn.as_ref()]).flatten();
    let names: HashSet<&str> = streams
        .chain([head_mixer_of(w)])
        .filter_map(|mixer| mixer.low_rank())
        .flat_map(|mixer| [Some(&mixer.down), Some(&mixer.up), mixer.inject.as_ref()])
        .flatten()
        .filter_map(|matrix| matrix.name())
        .map(|(name, _)| name)
        .collect();
    set.pair_bytes().any(|(name, _)| names.contains(name))
}

/// What [`choose`] decided and measured.
pub(super) struct Chosen<C> {
    pub placement: Placement,
    /// For devices that share every layer: the time of a read of a stream mixer on each, and
    /// the mixer among them.
    pub speeds: Option<(Vec<f64>, usize)>,
    /// What each device had to give the model when it was looked at.
    pub memory: Vec<DeviceMemory<C>>,
}

/// Where the layers of the model go on `devices`: a range each, or every device on every
/// layer when two can write each other's memory and the mixers run as fused reads, when asked
/// ([`Spread::Tensor`]), or when a trial asked for ([`Spread::Trial`]) finds it faster.
/// Measures a read of a stream mixer on each device that shares the layers, and, unless
/// `spread` gives the workers' role, times the roles on them (`roles.rs`, a few seconds), and
/// under [`Spread::Trial`] the split by layers beside them.
pub(super) fn choose<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Shape,
    w: &Tensors<'_>,
    devices: &[B::Device],
    opts: &ModelOptions,
) -> Result<Chosen<B::PlanConfig>, Error> {
    let (part, bounds) = (&opts.part, opts.bounds.as_deref());
    if matches!(opts.spread, Spread::Tensor { .. }) && devices.len() >= 2 {
        refuse_unshared(c)?;
    }
    let mut memory = Vec::with_capacity(devices.len());
    for device in devices {
        // What the engine may take of the device (`ares_cuda::vram`).
        let free = device.room()?;
        memory.push(DeviceMemory {
            budget: free.saturating_sub(opts.headroom),
            multiprocessors: B::multiprocessors(device),
            plan: B::frame_plan(device)?,
            share_basis: Some(device.room_of_whole()?.saturating_sub(opts.headroom)),
        });
    }
    // A part that shares layers reads the stream mixers fused, which an adapter on a mixer
    // matrix rules out (`Part::open`): such an adapter keeps the devices on layers of their own
    // and refuses a split every layer by name, before anything is allocated.
    let lora_mixers = part.lora.as_ref().is_some_and(|set| targets_mixer(w, set));
    if lora_mixers && matches!(opts.spread, Spread::Tensor { .. }) && devices.len() >= 2 {
        return Err(Error::Invalid(
            "--spread tensor shares every layer between devices, which runs the stream mixers              as fused reads, and a LoRA adapter has a pair on a mixer matrix (hc_*): use the              split by layers"
                .to_owned(),
        ));
    }
    let fused = || unshared(c).is_none() && reads_fused(c, w, part.lora.as_ref());
    let route = || B::route_between(devices).map_err(Error::from);
    let shared = sharing(&opts.spread, B::EXCHANGE, bounds.is_some(), devices.len(), fused, route)?;
    // What is measured of devices that share the layers: the time of a read of a stream
    // mixer on each, and the mixer among them.
    let mut speeds: Option<(Vec<f64>, usize)> = None;
    let placement = match (shared, bounds) {
        (Some(shared), _) => {
            let pairs = pair_routes::<B>(devices)?;
            for (a, device) in devices.iter().enumerate() {
                for (b, peer) in devices.iter().enumerate() {
                    // A device is its own peer: two parts on one device need no access.
                    if a != b && pairs[a][b] == Route::Peer && device.ordinal() != peer.ordinal() {
                        B::enable_peer_access(device, peer)?;
                    }
                }
            }
            let times = devices
                .iter()
                .map(|d| Ok(read_time::<B>(d, c, w)?.as_secs_f64()))
                .collect::<Result<Vec<f64>, Error>>()?;
            // The device whose reads are fastest mixes (the first of equals).
            let fastest = (0..times.len()).fold(0, |b, d| if times[d] < times[b] { d } else { b });
            let mixer = shared.mixer.unwrap_or(fastest).min(devices.len() - 1);
            speeds = Some((times.clone(), mixer));
            let routes = routes_with(&pairs, mixer);
            let share = TensorChoice {
                mixer,
                core_share: shared.core_share.unwrap_or_else(|| mixer_share(&times, mixer)),
                shared_on_mixer: shared.shared_on_mixer.unwrap_or(false),
                worker_shares: shared
                    .worker_shares
                    .clone()
                    .unwrap_or_else(|| worker_shares(&times, mixer)),
            };
            let trial = match (shared.core_share, shared.shared_on_mixer) {
                // The trial of the roles times the devices' steps with the workers computing
                // their shares, and with the workers holding experts only; when asked
                // (`Spread::Trial`), the split by layers beside them.
                (None, None) => {
                    let alone =
                        TensorChoice { core_share: 1.0, shared_on_mixer: true, ..share.clone() };
                    let candidates = [Some(share.clone()), Some(alone)]
                        .into_iter()
                        .chain(shared.by_layers.then_some(None))
                        .collect::<Vec<_>>();
                    Some(roles::remembered_or_trial::<B>(
                        gguf,
                        c,
                        w,
                        devices,
                        part,
                        &memory,
                        &candidates,
                        (shared.route, &routes),
                        opts.roles_dir.as_deref(),
                    )?)
                }
                _ => None,
            };
            let kept = trial.as_ref().map_or(Some(share), |t| t.kept.clone());
            let mut placement = match kept {
                Some(_) if let Some(card) = card_named_twice::<B>(devices) => {
                    return Err(Error::Invalid(format!("{} {SHARE_ONE_CARD}", named_twice(card))));
                }
                Some(choice) => {
                    let mut placement =
                        Placement::tensor(c, w, part, &memory, &choice, shared.route, &routes)?;
                    if let Some(tensor) = placement.tensor.as_mut() {
                        tensor.reads = times.iter().map(|t| Duration::from_secs_f64(*t)).collect();
                    }
                    placement
                }
                None => {
                    speeds = None;
                    Placement::plan(c, w, part, &memory)?
                }
            };
            placement.trial = trial;
            placement
        }
        (None, Some(bounds)) => Placement::at(c, w, part, &memory, bounds)?,
        (None, None) => {
            // The split by layers: on two or more devices the bounds that read a prompt
            // fastest are measured at load (`roles::remembered_layer_bounds`), as the roles
            // of devices that share every layer are. A load pins what this placement kept
            // (`ModelOptions::bounds`) for its later placements.
            let mut placement = Placement::plan(c, w, part, &memory)?;
            if let Some(trial) = roles::remembered_layer_bounds::<B>(
                gguf,
                c,
                w,
                devices,
                part,
                &memory,
                opts.roles_dir.as_deref(),
            )? && let Ok(at) = Placement::at(c, w, part, &memory, &trial.bounds)
            {
                placement = at;
                placement.layers = Some(trial);
            }
            placement
        }
    };
    Ok(Chosen { placement, speeds, memory })
}

/// Why devices that name one card twice do not share every layer: the mixer's read holds the
/// card while it waits for the flags of the other part on it, whose kernels wait behind it.
pub(super) const SHARE_ONE_CARD: &str = "twice: two parts of one card cannot share every layer, \
     each would wait for the other's kernels (split by layers)";

/// The first card that `devices` name twice (a load names each once; the tests run three
/// devices on two cards so).
pub(super) fn card_named_twice<B: MixtureGpu>(devices: &[B::Device]) -> Option<u32> {
    let ordinals: Vec<u32> = devices.iter().map(|d| d.ordinal()).collect();
    first_named_twice(&ordinals)
}

/// The first of `ordinals` that an earlier one repeats.
fn first_named_twice(ordinals: &[u32]) -> Option<u32> {
    ordinals.iter().enumerate().find(|(i, o)| ordinals[..*i].contains(o)).map(|(_, o)| *o)
}

/// The words that name card `card` for [`SHARE_ONE_CARD`].
pub(super) fn named_twice(card: u32) -> String {
    format!("the devices name card {card}")
}

/// The mixer's share of the recurrent heads by default: its read speed's share of all devices'
/// (for two written as it always was, so that their placements stay the same to the bit).
fn mixer_share(times: &[f64], mixer: usize) -> f64 {
    let speed = |t: f64| 1.0 / t.max(1e-12);
    match times {
        [a, b] => {
            let (fast, slow) = if mixer == 0 { (*a, *b) } else { (*b, *a) };
            slow / (fast + slow).max(1e-9)
        }
        _ => speed(times[mixer]) / times.iter().map(|t| speed(*t)).sum::<f64>(),
    }
}

/// The workers' shares of the recurrent heads the mixer leaves by default: each worker's read
/// speed's share of all the workers' (`times`: every device's read time), in steps of
/// [`SHARE_STEPS`], the last worker what the others leave. One worker takes all.
pub(super) fn worker_shares(times: &[f64], mixer: usize) -> Vec<f64> {
    let speeds: Vec<f64> =
        (0..times.len()).filter(|d| *d != mixer).map(|d| 1.0 / times[d].max(1e-12)).collect();
    let all: f64 = speeds.iter().sum();
    let mut given = 0.0;
    let mut shares = Vec::with_capacity(speeds.len());
    for (j, speed) in speeds.iter().enumerate() {
        let share = if j + 1 == speeds.len() {
            1.0 - given
        } else {
            ((speed / all * SHARE_STEPS).round() / SHARE_STEPS).min(1.0 - given)
        };
        given += share;
        shares.push(share);
    }
    shares
}

/// The route between every two of `devices` ([`MixtureGpu::route_pair`]), `[a][b]`.
fn pair_routes<B: MixtureGpu>(devices: &[B::Device]) -> Result<Vec<Vec<Route>>, Error> {
    devices
        .iter()
        .map(|a| devices.iter().map(|b| B::route_pair(a, b).map_err(Error::from)).collect())
        .collect()
}

/// Per device the route of its exchange with `mixer` ([`TensorPlan::routes`]), from the routes
/// of every pair: a worker's that of its pair with the mixer, the mixer's the host's when any
/// worker's is.
pub(super) fn routes_with(pairs: &[Vec<Route>], mixer: usize) -> Vec<Route> {
    let workers = |d: usize| pairs[mixer][d];
    let mixers = match (0..pairs.len()).filter(|d| *d != mixer).any(|d| workers(d) == Route::Host) {
        true => Route::Host,
        false => Route::Peer,
    };
    (0..pairs.len()).map(|d| if d == mixer { mixers } else { workers(d) }).collect()
}

/// What `Spread` asks of devices that share every layer: their route, the choices of
/// `Spread::Tensor` (none for `Spread::Auto` and `Spread::Trial`), and whether the split by
/// layers is timed beside them (`Spread::Trial`).
#[derive(Clone, Debug, PartialEq)]
struct Shared {
    route: Route,
    mixer: Option<usize>,
    core_share: Option<f64>,
    shared_on_mixer: Option<bool>,
    worker_shares: Option<Vec<f64>>,
    by_layers: bool,
}

/// Whether `n` devices share every layer under `spread` (`bounds` says the layers were given
/// to them by range), and if so their route and the choices of `Spread::Tensor` (none for
/// `Spread::Auto` and `Spread::Trial`). Two devices on every layer by default when each can
/// write the other's memory and the mixers run as fused reads (`fused`); asked for, also
/// through page-locked host memory, which is slower (docs/dev/experiments/pipelines.md). More
/// than two only when asked: as a tensor split, or as a trial at load that times the split by
/// layers beside them (`Spread::Trial`, on any route). The `route` between the devices is asked
/// for only where they may share every layer: on a backend without the exchange (`exchange`,
/// [`MixtureGpu::EXCHANGE`]: Vulkan) they split by layers, and a tensor split is refused by
/// name by the route ([`MixtureGpu::route_between`]).
fn sharing(
    spread: &Spread,
    exchange: bool,
    bounds: bool,
    n: usize,
    fused: impl FnOnce() -> bool,
    route: impl FnOnce() -> Result<Route, Error>,
) -> Result<Option<Shared>, Error> {
    let every = |route, by_layers| Shared {
        route,
        mixer: None,
        core_share: None,
        shared_on_mixer: None,
        worker_shares: None,
        by_layers,
    };
    // More than two devices share every layer only when asked: the trial that times them
    // against the split by layers favours every layer (its step there runs 40 % below a
    // session's on two cards, by layers 12 %), and three cards on every layer have not run.
    let unasked = *spread == Spread::Auto && n > 2;
    let may_share = matches!(spread, Spread::Auto | Spread::Trial)
        && exchange
        && !bounds
        && n >= 2
        && !unasked
        && fused();
    Ok(match spread {
        Spread::Layers => None,
        Spread::Auto | Spread::Trial if !may_share => None,
        Spread::Auto => match route()? {
            Route::Peer => Some(every(Route::Peer, false)),
            Route::Host => None,
        },
        Spread::Trial => Some(every(route()?, true)),
        Spread::Tensor { .. } if n < 2 => {
            return Err(Error::Invalid(format!(
                "{n} device(s) cannot share every layer: two or more do"
            )));
        }
        Spread::Tensor { mixer, core_share, shared_on_mixer, worker_shares } => Some(Shared {
            route: route()?,
            mixer: *mixer,
            core_share: *core_share,
            shared_on_mixer: *shared_on_mixer,
            worker_shares: worker_shares.clone(),
            by_layers: false,
        }),
    })
}

/// The bytes of page-locked RAM for the experts' tier in host memory: `want`
/// when given, otherwise half of what the system reports available (a tool's
/// guess: the engine follows the machine instead), and never more than
/// `wanted`, what the experts that VRAM has no slot for take.
pub fn ram_tier_bytes(want: Option<u64>, wanted: u64) -> u64 {
    use ares_runtime::MemorySource;
    let available = || ares_runtime::Meminfo.available();
    want.unwrap_or_else(|| available().map_or(1 << 30, |bytes| bytes / 2)).min(wanted)
}

#[cfg(test)]
mod bounds_tests {
    use super::layer_bounds;

    #[test]
    fn shares_give_every_device_its_layers() {
        assert_eq!(layer_bounds(40, 2, &[0.5, 0.5]), Some(vec![0, 20, 40]));
        assert_eq!(layer_bounds(40, 2, &[0.8, 0.2]), Some(vec![0, 32, 40]));
        assert_eq!(layer_bounds(40, 2, &[0.2, 0.8]), Some(vec![0, 8, 40]));
        // Not one a layer: the shares are rounded, then every device keeps one.
        assert_eq!(layer_bounds(4, 3, &[0.9, 0.05, 0.05]), Some(vec![0, 2, 3, 4]));
        assert_eq!(layer_bounds(4, 3, &[0.5, 0.49, 0.01]), Some(vec![0, 2, 3, 4]));
        assert_eq!(layer_bounds(40, 3, &[1.0, 1.0, 1.0]), Some(vec![0, 13, 27, 40]));
        // Not one share per device, a share that is not positive, fewer layers than devices.
        assert_eq!(layer_bounds(40, 2, &[0.5]), None);
        assert_eq!(layer_bounds(40, 2, &[0.5, 0.5, 0.5]), None);
        assert_eq!(layer_bounds(40, 2, &[0.5, 0.0]), None);
        assert_eq!(layer_bounds(40, 2, &[0.5, -0.5]), None);
        assert_eq!(layer_bounds(1, 2, &[0.5, 0.5]), None);
        // Whatever the shares, the bounds are a split of the layers.
        for layers in 2..40 {
            for a in 1..20 {
                let bounds = layer_bounds(layers, 2, &[a as f64, 1.0]).unwrap();
                assert_eq!(bounds.first(), Some(&0));
                assert_eq!(bounds.last(), Some(&layers));
                assert!(bounds.windows(2).all(|p| p[0] < p[1]), "{bounds:?}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixture::describe;

    fn tensors(gguf: &Gguf) -> Tensors<'_> {
        (describe(gguf).unwrap().0.tensors)(gguf).unwrap()
    }

    /// A split that puts every device on every layer is refused by name for a model whose
    /// feed-forward parts keep devices from sharing the layers (Mistral 5 Nano's narrow experts),
    /// and is not refused for the 35B.
    #[test]
    fn a_tensor_split_is_refused_for_a_model_that_does_not_share_every_layer() {
        let describe_bytes = |name: &str, bytes: Vec<u8>| {
            let path = std::env::temp_dir().join(format!("{name}-{}.gguf", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            let gguf = Gguf::open(&path).unwrap();
            let (_, shape) = describe(&gguf).unwrap();
            let _ = std::fs::remove_file(&path);
            shape
        };
        let nano = describe_bytes(
            "unshared-nano",
            crate::nemochonk::synthetic::Synthetic::tiny(1)
                .bytes(crate::nemochonk::synthetic::Holds::Model),
        );
        let refused = refuse_unshared(&nano).unwrap_err().to_string();
        assert_eq!(
            refused,
            "every device on every layer is not built for experts narrower than the model: split \
             the model by layers"
        );
        let qwen = describe_bytes(
            "unshared-35b",
            crate::qwen4exp::synthetic::Synthetic::small_kernels(1).bytes(),
        );
        assert!(refuse_unshared(&qwen).is_ok(), "the 35B shares every layer");
    }

    /// A read's time is the fastest of its rounds: one slow round, as a launch that waited for
    /// a core makes it, does not make the device the slower one (#363).
    #[test]
    fn a_reads_time_is_the_fastest_of_its_rounds() {
        let us = Duration::from_micros;
        let mut rounds = [us(31), us(90), us(19), us(24)].into_iter();
        let mut timed = 0;
        let fastest = fastest_round(4, || {
            timed += 1;
            Ok(rounds.next().unwrap())
        });
        assert_eq!(fastest.unwrap(), us(19));
        assert_eq!(timed, 4);
        // A round that fails fails the measurement.
        let failed = fastest_round(3, || Err(Error::Invalid("no device".to_owned())));
        assert!(failed.is_err());
    }

    /// Two loads whose devices report free VRAM a few megabytes apart give both devices the
    /// same share of the experts, and every expert the same owner (#167): the share followed
    /// the free VRAM to its seventh digit, and an expert at the edge changed owner.
    #[test]
    fn two_loads_with_other_free_vram_give_the_experts_the_same_owners() {
        let path = std::env::temp_dir().join(format!("owners-{}.gguf", std::process::id()));
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        // Experts as wide as the expert kernels take them.
        (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (64, 64);
        std::fs::write(&path, synthetic.bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (architecture, c) = describe(&gguf).unwrap();
        let w = (architecture.tensors)(&gguf).unwrap();
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let choice = TensorChoice {
            mixer: 0,
            core_share: 0.5,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        let place = |budgets: [u64; 2]| {
            let memory = budgets.map(|budget| DeviceMemory::cuda(budget, 46));
            Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap()
        };
        let mib = 1u64 << 20;
        let a = place([11_000 * mib, 9_000 * mib]);
        for budgets in [[11_003 * mib, 9_000 * mib], [11_000 * mib, 8_995 * mib + 12_345]] {
            let b = place(budgets);
            let (sa, sb) = (a.tensor.as_ref().unwrap(), b.tensor.as_ref().unwrap());
            assert_eq!(sa.expert_share, sb.expert_share, "{budgets:?}");
            assert_eq!(a.owners(&c), b.owners(&c), "{budgets:?}");
        }
        let share = &a.tensor.as_ref().unwrap().expert_share;
        assert!((share[0] + share[1] - 1.0).abs() < 1e-12, "{share:?}");
        assert!(share[0] > 0.5, "the device with more room owns more: {share:?}");

        // Steps alone do not hold at the edge of a step: a megabyte more free moves the share
        // by a step there. Divided by what the devices would give with nothing else on them
        // (the same at every load), the shares and owners are those of the same basis.
        let shares = |budgets: [u64; 2], basis: Option<[u64; 2]>| {
            let memory: Vec<DeviceMemory> = (0..2)
                .map(|d| {
                    let memory = DeviceMemory::cuda(budgets[d], 46);
                    match basis {
                        Some(basis) => memory.with_share_basis(basis[d]),
                        None => memory,
                    }
                })
                .collect();
            let placement =
                Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
            let owners = placement.owners(&c);
            (placement.tensor.unwrap().expert_share, owners)
        };
        let edge = (9_000..10_000)
            .map(|free| [11_000 * mib, free * mib])
            .collect::<Vec<_>>()
            .windows(2)
            .find(|pair| shares(pair[0], None) != shares(pair[1], None))
            .map(|pair| (pair[0], pair[1]))
            .expect("a megabyte that moves the share by a step");
        let basis = Some([12_000 * mib, 12_000 * mib]);
        let (before, after) = (shares(edge.0, basis), shares(edge.1, basis));
        assert_eq!(before, after, "{edge:?}");
        assert_eq!(before, shares([6_000 * mib, 7_000 * mib], basis));
    }

    fn small(name: &str) -> (Gguf, Shape) {
        let path = std::env::temp_dir().join(format!("{name}-{}.gguf", std::process::id()));
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (64, 64);
        std::fs::write(&path, synthetic.bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (_, c) = describe(&gguf).unwrap();
        (gguf, c)
    }

    /// Three devices share every layer: the mixer (here the second) takes the first key heads
    /// of a recurrent layer and every head of an attention layer, the workers the rest in
    /// even shares in their order; one device computes the shared expert; the experts' shares
    /// sum to one and every device owns some; the mixer's table names each worker's experts
    /// by the worker's place among the workers; the mixer exchanges with both, each worker
    /// with the mixer, and the mixer's exchange buffer has a region per worker.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn three_devices_share_every_layer_one_of_them_the_mixer() {
        let (gguf, c) = small("three-devices");
        let w = tensors(&gguf);
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let gib = 1u64 << 30;
        let memory = [12 * gib, 10 * gib, 8 * gib].map(|budget| DeviceMemory::cuda(budget, 46));
        let choice = TensorChoice {
            mixer: 1,
            core_share: 0.25,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        let placement =
            Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Host, &[]).unwrap();
        let tensor = placement.tensor.as_ref().unwrap();
        assert_eq!(placement.workers(), vec![0, 2]);
        let mut worker_heads = [0u32; 3];
        for layer in 0..c.n_layer() {
            let shares: Vec<&LayerShare> = (0..3).map(|d| &tensor.shares[d][layer]).collect();
            // The mixer's heads first, then the workers' in their order, together all.
            let all = LayerShare::whole(&c, layer).heads.end;
            assert_eq!(shares[1].heads.start, 0, "layer {layer}: {shares:?}");
            assert_eq!(shares[0].heads.start, shares[1].heads.end, "layer {layer}: {shares:?}");
            assert_eq!(shares[2].heads.start, shares[0].heads.end, "layer {layer}: {shares:?}");
            assert_eq!(shares[2].heads.end, all, "layer {layer}: {shares:?}");
            if c.is_attention(layer) {
                assert_eq!(shares[1].heads, 0..all, "an attention layer is the mixer's");
            }
            for d in [0, 2] {
                worker_heads[d] += shares[d].heads.len() as u32;
            }
            let shared: Vec<bool> = shares.iter().map(|s| s.shared).collect();
            assert_eq!(shared, [true, false, false], "the first worker's shared expert");
        }
        assert!(worker_heads[0].abs_diff(worker_heads[2]) <= 2, "even shares: {worker_heads:?}");
        assert!(worker_heads[0] > 0 && worker_heads[2] > 0, "{worker_heads:?}");
        let share = &tensor.expert_share;
        assert_eq!(share.len(), 3);
        assert!((share.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{share:?}");
        let owners = placement.owners(&c);
        let peer_owners = placement.peer_owners(&c);
        for d in 0..3u8 {
            assert!(owners.contains(&d), "device {d} owns no expert");
        }
        for (owner, by_peer) in owners.iter().zip(&peer_owners) {
            assert_eq!(*by_peer, [1, 0, 2][usize::from(*owner)]);
        }
        let plans: Vec<PartPlan> = (0..3).map(|d| placement.part(&c, d)).collect();
        let roles: Vec<Role> = plans.iter().map(|p| p.role).collect();
        assert_eq!(roles, [Role::Worker, Role::Mixer, Role::Worker]);
        let peers: Vec<usize> = plans.iter().map(|p| p.peers).collect();
        assert_eq!(peers, [1, 2, 1]);
        let frames: Vec<Frame> = plans
            .iter()
            .map(|p| {
                let PartPlan { role, first, shares, head, peers } = p.clone();
                let shape = PartShape { role, first, shares, head, peers };
                Frame::new(&c, &opts, &shape, 46).unwrap()
            })
            .collect();
        assert_eq!(frames[1].x_bytes, 2 * frames[1].x_region);
        assert_eq!(frames[0].x_bytes, frames[0].x_region);
        assert_eq!(frames[0].x_region, frames[1].x_region, "regions alike on every part");
        assert!(frames[1].departure_bytes > 0 && frames[0].departure_bytes == 0);
    }

    /// Three devices share every layer, and on some recurrent layer the first worker computes
    /// no share of the first half while the second does: on every layer each of the mixer's lists
    /// of departures goes to its workers in their order (the first half's input to those that
    /// compute a share of it), and every worker writes back into the region of the mixer's
    /// exchange buffer at its place in the list, so the regions the mixer waits for (as many
    /// as the list has entries) are the ones its workers write. The table fits the mixer's
    /// frame.
    #[test]
    fn the_mixer_waits_for_the_regions_its_workers_write() {
        use super::super::part::Ports;
        use super::super::part::regions::{self, LIST_CORE, LIST_MOE, LIST_RECORD};
        use ares_gpu::DevicePtr;
        let (gguf, c) = small("regions");
        let w = tensors(&gguf);
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let gib = 1u64 << 30;
        let memory = [12 * gib, 10 * gib, 8 * gib].map(|budget| DeviceMemory::cuda(budget, 46));
        let mut lacking = 0;
        for (mixer, core_share) in [(1, 0.25), (0, 0.6), (2, 0.8), (1, 0.9)] {
            let choice = TensorChoice {
                mixer,
                core_share,
                shared_on_mixer: true,
                worker_shares: Vec::new(),
            };
            let placement =
                Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Host, &[]).unwrap();
            let tensor = placement.tensor.as_ref().unwrap();
            let workers = placement.workers();
            let n = workers.len();
            // A part computes a share of a layer's first half where it holds heads of it.
            let core = |k: usize, i: usize| !tensor.shares[workers[k]][i].heads.is_empty();
            // Every worker's ports apart from the others'.
            let ports: Vec<Ports> = (0..n as u64)
                .map(|k| {
                    let at = |field: u64| DevicePtr::NULL.offset(((k + 1) << 32) | (field << 24));
                    Ports {
                        flags: at(1),
                        record_flag: at(2),
                        partial: at(3),
                        m: at(4),
                        raw: at(5),
                        acts: at(6),
                        act_stride: 4096,
                        records: at(7),
                        record_stride: 64,
                    }
                })
                .collect();
            let len = regions::departure_at(c.n_layer(), 0, n, 0);
            let PartPlan { role, first, shares, head, peers } = placement.part(&c, mixer);
            let shape = PartShape { role, first, shares, head, peers };
            assert_eq!(Frame::new(&c, &opts, &shape, 46).unwrap().departure_bytes, len);
            let table = regions::departure_table(&ports, c.n_layer(), len as usize, core);
            let written: Vec<(Vec<u32>, u32)> =
                (0..n).map(|k| regions::worker_regions(n, k, c.n_layer(), core)).collect();
            for i in 0..c.n_layer() {
                let cores: Vec<bool> = (0..n).map(|k| core(k, i)).collect();
                // A worker that computes a share behind one that computes none: its place in
                // the first half's list is not its place among all workers.
                lacking += usize::from((1..n).any(|k| cores[k] && cores[..k].contains(&false)));
                for list in [LIST_CORE, LIST_MOE, LIST_RECORD] {
                    let to: Vec<usize> = regions::receivers(n, list, |k| cores[k]).collect();
                    let all: Vec<usize> =
                        (0..n).filter(|k| list != LIST_CORE || cores[*k]).collect();
                    assert_eq!(to, all, "mixer {mixer}, layer {i}, list {list}");
                    for (at, &k) in to.iter().enumerate() {
                        let p = &ports[k];
                        let (data, flags) = match list {
                            LIST_CORE => (p.m, p.flags),
                            LIST_MOE => (p.acts.offset(i as u64 * 4096), p.flags),
                            _ => (p.records.offset(i as u64 * 64), p.record_flag),
                        };
                        let from = regions::departure_at(i, list, n, at) as usize;
                        let entry = &table[from..from + 16];
                        assert_eq!(entry[..8], data.as_raw().to_le_bytes(), "layer {i}");
                        assert_eq!(entry[8..], flags.as_raw().to_le_bytes(), "layer {i}");
                        let region = match list {
                            LIST_CORE => written[k].0[i],
                            LIST_MOE => written[k].1,
                            _ => continue,
                        };
                        assert_eq!(region as usize, at, "mixer {mixer}, layer {i}, worker {k}");
                    }
                }
            }
        }
        assert!(lacking > 0, "no layer where a worker's two places differ");
    }

    /// The workers' shares of the recurrent heads follow their read speeds over three and four
    /// devices: by default each worker's speed's share of the workers' in 64ths (one worker
    /// takes all, as before), and over all layers a worker computes its share of what the
    /// mixer leaves within a unit a layer; the mixer's share is its speed's share of all.
    #[test]
    fn the_workers_shares_follow_their_read_speeds() {
        let (gguf, c) = small("worker-speeds");
        let w = tensors(&gguf);
        assert_eq!(worker_shares(&[1.0, 2.0], 0), vec![1.0]);
        assert_eq!(worker_shares(&[2.0, 1.0], 1), vec![1.0]);
        // Read times 1, 2 and 4: the workers' speeds 1/2 and 1/4, two thirds and one third.
        let three = worker_shares(&[1.0, 2.0, 4.0], 0);
        assert_eq!(three, vec![43.0 / 64.0, 21.0 / 64.0]);
        assert!((mixer_share(&[1.0, 2.0, 4.0], 0) - 4.0 / 7.0).abs() < 1e-12);
        let four = worker_shares(&[3.0, 1.0, 3.0, 1.5], 1);
        assert_eq!(four.len(), 3);
        assert!((four.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{four:?}");
        assert!(four[2] > four[0] && four[0] == four[1], "{four:?}");
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let gib = 1u64 << 30;
        let units = |layer: usize, heads: u32| {
            let MixerTensors::Recurrent(r) = &w.layers[layer].mixer else { return 0.0 };
            f64::from(heads) / key_head_unit(&c, r) as f64
        };
        for (n, mixer, core_share, workers) in [
            (3, 0, 0.25, vec![0.75, 0.25]),
            (3, 2, 0.5, vec![0.5, 0.5]),
            (4, 1, 0.2, vec![0.5, 0.125, 0.375]),
            (4, 3, 0.0, vec![0.25, 0.25, 0.5]),
        ] {
            let memory = vec![DeviceMemory::cuda(10 * gib, 46); n];
            let choice =
                TensorChoice { mixer, core_share, shared_on_mixer: false, worker_shares: workers };
            let placement =
                Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
            let tensor = placement.tensor.as_ref().unwrap();
            let order = placement.workers();
            // Per worker its units over all recurrent layers, against its share of what the
            // mixer left of them.
            let (mut got, mut left) = (vec![0.0; order.len()], 0.0);
            for layer in (0..c.n_layer()).filter(|l| !c.is_attention(*l)) {
                let all = units(layer, LayerShare::whole(&c, layer).heads.len() as u32);
                left += all - units(layer, tensor.shares[mixer][layer].heads.len() as u32);
                for (j, &d) in order.iter().enumerate() {
                    got[j] += units(layer, tensor.shares[d][layer].heads.len() as u32);
                }
            }
            for (j, share) in choice.worker_shares.iter().enumerate() {
                let want = share * left;
                assert!((got[j] - want).abs() <= 1.0, "{n} devices, worker {j}: {got:?} {want}");
            }
            assert_eq!(got.iter().sum::<f64>(), left);
        }
        // Shares that are not one per worker summing to one are refused.
        let memory = vec![DeviceMemory::cuda(10 * gib, 46); 3];
        for workers in [vec![1.0], vec![0.5, 0.25], vec![0.5, 0.25, 0.25], vec![1.5, -0.5]] {
            let choice = TensorChoice {
                mixer: 0,
                core_share: 0.5,
                shared_on_mixer: true,
                worker_shares: workers,
            };
            assert!(Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).is_err());
        }
    }

    /// Each worker exchanges with the mixer on the route of their pair: three cards of which
    /// two reach each other directly use that link for their pair, and the mixer opens a
    /// mailbox (takes the host route) when any worker is on the host route. The mixer relays
    /// from its mailbox exactly the regions its workers on the host route write: those of their
    /// places in each list (the first half's list leaves out the workers that compute no
    /// share of it).
    #[test]
    fn each_pair_takes_its_own_route_and_the_mixer_relays_its_host_workers_alone() {
        use super::super::part::regions::{self, LIST_CORE, LIST_MOE};
        let (peer, host) = (Route::Peer, Route::Host);
        // Cards 0 and 2 reach each other directly, card 1 neither.
        let pairs = vec![vec![peer, host, peer], vec![host, peer, host], vec![peer, host, peer]];
        assert_eq!(routes_with(&pairs, 0), vec![host, host, peer]);
        assert_eq!(routes_with(&pairs, 2), vec![peer, host, host]);
        assert_eq!(routes_with(&pairs, 1), vec![host, host, host]);
        let all_peer = vec![vec![peer; 4]; 4];
        assert_eq!(routes_with(&all_peer, 3), vec![peer; 4]);
        let (gguf, c) = small("pair-routes");
        let w = tensors(&gguf);
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let memory = vec![DeviceMemory::cuda(10 << 30, 46); 4];
        let mut lacking = 0;
        for (mixer, core_share, routes) in [
            (0, 0.25, vec![host, host, peer, host]),
            (1, 0.5, vec![peer, host, host, peer]),
            (2, 0.75, vec![host, peer, host, host]),
            (3, 0.9, vec![peer, peer, peer, host]),
        ] {
            let choice = TensorChoice {
                mixer,
                core_share,
                shared_on_mixer: true,
                worker_shares: Vec::new(),
            };
            let placement =
                Placement::tensor(&c, &w, &opts, &memory, &choice, host, &routes).unwrap();
            let tensor = placement.tensor.as_ref().unwrap();
            assert_eq!(tensor.routes, routes);
            let workers = placement.workers();
            let n = workers.len();
            let core = |k: usize, i: usize| !tensor.shares[workers[k]][i].heads.is_empty();
            let on_host = |k: usize| tensor.route_of(workers[k]) == host;
            let written: Vec<(Vec<u32>, u32)> =
                (0..n).map(|k| regions::worker_regions(n, k, c.n_layer(), core)).collect();
            for i in 0..c.n_layer() {
                let cores: Vec<bool> = (0..n).map(|k| core(k, i)).collect();
                lacking += usize::from(cores.contains(&false) && (0..n).any(on_host));
                let bits = regions::relayed(n, LIST_CORE, |k| cores[k], on_host);
                let want = (0..n)
                    .filter(|k| cores[*k] && on_host(*k))
                    .fold(0u64, |b, k| b | 1 << written[k].0[i]);
                assert_eq!(bits, want, "mixer {mixer}, layer {i}: the first half's regions");
                let bits = regions::relayed(n, LIST_MOE, |k| cores[k], on_host);
                let want = (0..n).filter(|k| on_host(*k)).fold(0u64, |b, k| b | 1 << written[k].1);
                assert_eq!(bits, want, "mixer {mixer}, layer {i}: the experts' regions");
            }
        }
        assert!(lacking > 0, "no layer where a host worker's two places differ");
    }

    /// The share of the heads as two devices had it before more could share the layers: the
    /// mixer the first, with what the rounding leaves carried, the worker the rest.
    #[test]
    fn two_devices_share_the_heads_as_before() {
        let (gguf, c) = small("two-devices");
        let w = tensors(&gguf);
        for (mixer, core_share, shared_on_mixer) in
            [(0, 0.5, false), (1, 0.37, true), (0, 0.0, false), (1, 1.0, true)]
        {
            let choice =
                TensorChoice { mixer, core_share, shared_on_mixer, worker_shares: Vec::new() };
            let shares = core_shares(&c, &w, &choice, 2);
            let mut carry = 0.0;
            for (layer, weights) in w.layers.iter().enumerate() {
                let (all, cut) = match &weights.mixer {
                    MixerTensors::Attention(_) => {
                        (c.attention.n_head_kv as u32, c.attention.n_head_kv as u32)
                    }
                    MixerTensors::Recurrent(r) => {
                        let unit = key_head_unit(&c, r) as u32;
                        let units = c.recurrent.n_k_heads as u32 / unit;
                        let ideal = core_share * f64::from(units);
                        let cut = ((ideal + carry).round().max(0.0) as u32).min(units);
                        carry += ideal - f64::from(cut);
                        (c.recurrent.n_k_heads as u32, cut * unit)
                    }
                };
                let mixer_share = LayerShare { heads: 0..cut, shared: shared_on_mixer };
                let worker_share = LayerShare { heads: cut..all, shared: !shared_on_mixer };
                assert_eq!(shares[mixer][layer], mixer_share, "{choice:?} layer {layer}");
                assert_eq!(shares[1 - mixer][layer], worker_share, "{choice:?} layer {layer}");
            }
        }
    }

    /// The experts of a recorded routing are dealt out over three devices: the hottest to
    /// the device furthest behind its share of the picks while it has slots, everything past
    /// the slots to the tail; over two devices as the rule of two devices dealt them.
    #[test]
    fn a_recorded_routing_is_dealt_out_over_any_number_of_devices() {
        let (gguf, c) = small("dealt-out");
        let w = tensors(&gguf);
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let gib = 1u64 << 30;
        let n_experts = c.experts().count;
        let counts: Vec<Vec<u32>> = (0..c.n_layer())
            .map(|l| (0..n_experts).map(|e| ((e * 7 + l * 3) % 11) as u32 * 10 + 1).collect())
            .collect();
        // Two devices: the rule as it was.
        let memory = [12 * gib, 10 * gib].map(|budget| DeviceMemory::cuda(budget, 46));
        let choice = TensorChoice {
            mixer: 0,
            core_share: 0.5,
            shared_on_mixer: false,
            worker_shares: Vec::new(),
        };
        let mut two = Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
        let slots: Vec<Vec<usize>> = vec![vec![3; c.n_layer()], vec![2; c.n_layer()]];
        for (picks, tail) in [([0.6, 0.4], 1), ([0.3, 0.7], 0), ([0.5, 0.5], 1)] {
            two.assign(&counts, &slots, &picks, tail);
            let owners = two.tensor.as_ref().unwrap().owners.clone().unwrap();
            for (layer, counts) in counts.iter().enumerate() {
                let held = 1 - tail;
                let mut order: Vec<usize> = (0..counts.len()).collect();
                order.sort_by_key(|e| (std::cmp::Reverse(counts[*e]), *e));
                let (room_held, room_tail) = (slots[held][layer], slots[tail][layer]);
                let mut owner = vec![tail as u8; counts.len()];
                let (mut heat_held, mut heat_tail) = (0.0f64, 0.0f64);
                let (mut n_held, mut n_tail) = (0usize, 0usize);
                for expert in order.into_iter().take(room_held + room_tail) {
                    let heat = f64::from(counts[expert]);
                    let behind = heat_held * picks[tail] <= heat_tail * picks[held];
                    if n_held < room_held && (n_tail >= room_tail || behind) {
                        owner[expert] = held as u8;
                        heat_held += heat;
                        n_held += 1;
                    } else {
                        heat_tail += heat;
                        n_tail += 1;
                    }
                }
                assert_eq!(owners[layer], owner, "{picks:?} tail {tail} layer {layer}");
            }
        }
        // Three devices: each holds no more than its slots but the tail, which owns the rest.
        let memory = [12 * gib, 10 * gib, 8 * gib].map(|budget| DeviceMemory::cuda(budget, 46));
        let mut three =
            Placement::tensor(&c, &w, &opts, &memory, &choice, Route::Peer, &[]).unwrap();
        let slots: Vec<Vec<usize>> =
            vec![vec![2; c.n_layer()], vec![1; c.n_layer()], vec![2; c.n_layer()]];
        three.assign(&counts, &slots, &[0.5, 0.2, 0.3], 2);
        let owners = three.tensor.as_ref().unwrap().owners.clone().unwrap();
        for (layer, counts) in counts.iter().enumerate() {
            let held = |d: u8| owners[layer].iter().filter(|o| **o == d).count();
            assert_eq!(held(0), 2.min(n_experts), "layer {layer}: {:?}", owners[layer]);
            assert_eq!(held(1), 1.min(n_experts), "layer {layer}: {:?}", owners[layer]);
            assert_eq!(held(0) + held(1) + held(2), n_experts);
            // The hottest expert goes to the device furthest behind: the first, of equals.
            let hottest =
                (0..n_experts).max_by_key(|e| (counts[*e], std::cmp::Reverse(*e))).unwrap();
            assert_eq!(owners[layer][hottest], 0, "layer {layer}");
        }
    }

    /// A backend without the exchange (Vulkan) splits two devices by layers, asked for or by
    /// default, and refuses a tensor split by its route's reason: the route was asked for
    /// before the spread, so every placement of two Vulkan devices was refused. With the
    /// exchange, more than two devices go through the trial only when it is asked for: by
    /// default (before the review of 2026-12-16) they did, on any route, and the trial favours
    /// every layer.
    #[test]
    fn a_backend_without_the_exchange_splits_by_layers_and_refuses_a_tensor_split() {
        let no_route = || -> Result<Route, Error> { Err(Error::Invalid("no route".into())) };
        let unasked = || -> Result<Route, Error> { panic!("the route is not asked for") };
        let tensor = Spread::Tensor {
            mixer: None,
            core_share: None,
            shared_on_mixer: None,
            worker_shares: None,
        };
        for bounds in [false, true] {
            assert!(
                sharing(&Spread::Layers, false, bounds, 2, || true, unasked).unwrap().is_none()
            );
            assert!(sharing(&Spread::Auto, false, bounds, 2, || true, unasked).unwrap().is_none());
            let refused = sharing(&tensor, false, bounds, 2, || true, no_route).unwrap_err();
            assert!(refused.to_string().contains("no route"), "{refused}");
        }
        // With the exchange: two devices on every layer by default where each writes the
        // other's memory, by layers through host memory or by bounds; three or more by layers
        // unless asked. A trial asked for times every layer on any route, with the split by
        // layers beside it.
        let peer = || Ok(Route::Peer);
        let host = || Ok(Route::Host);
        let shared = |spread: &Spread, bounds, n, route: fn() -> Result<Route, Error>| {
            sharing(spread, true, bounds, n, || true, route)
                .unwrap()
                .map(|s| (s.route, s.by_layers))
        };
        let (auto, trial) = (&Spread::Auto, &Spread::Trial);
        assert_eq!(shared(auto, false, 2, peer), Some((Route::Peer, false)));
        assert_eq!(shared(auto, false, 2, host), None);
        assert_eq!(shared(auto, true, 2, unasked), None);
        assert_eq!(shared(auto, false, 3, unasked), None);
        assert_eq!(shared(auto, false, 4, unasked), None);
        assert_eq!(shared(auto, false, 1, unasked), None);
        assert_eq!(shared(trial, false, 2, host), Some((Route::Host, true)));
        assert_eq!(shared(trial, false, 3, peer), Some((Route::Peer, true)));
        assert_eq!(shared(trial, false, 4, host), Some((Route::Host, true)));
        assert_eq!(shared(trial, true, 3, unasked), None);
        assert_eq!(shared(trial, false, 1, unasked), None);
        for spread in [auto, trial] {
            for n in [2, 3] {
                assert!(sharing(spread, true, false, n, || false, unasked).unwrap().is_none());
            }
            assert!(sharing(spread, false, false, 3, || true, unasked).unwrap().is_none());
        }
        let asked = sharing(&tensor, true, false, 3, || false, host).unwrap().unwrap();
        assert_eq!((asked.route, asked.by_layers), (Route::Host, false));
        assert!(sharing(&tensor, true, false, 1, || true, unasked).is_err());
    }

    /// Devices that name a card twice (three devices on two cards in the GPU tests) do not share
    /// every layer: two parts of one card on every layer waited for each other, and the load or
    /// the trial of the roles hung. The first card an earlier device repeats is named.
    #[test]
    fn the_card_devices_name_twice_is_found() {
        assert_eq!(first_named_twice(&[0, 1, 0]), Some(0));
        assert_eq!(first_named_twice(&[1, 0, 2, 0, 1]), Some(0));
        assert_eq!(first_named_twice(&[0, 1, 2, 3]), None);
        assert_eq!(first_named_twice(&[]), None);
        let why = format!("{} {SHARE_ONE_CARD}", named_twice(0));
        assert!(why.starts_with("the devices name card 0 twice: "), "{why}");
    }

    /// The placement sizes a part's frame by its device's planner (`DeviceMemory::plan`), as
    /// the part does: a Vulkan device's partial states were sized by CUDA's configuration of
    /// its 0 multiprocessors (a budget of one piece a head), so the part took more than the
    /// placement counted.
    #[test]
    fn the_placement_sizes_a_frame_by_the_devices_planner() {
        let (gguf, c) = small("planner");
        let w = tensors(&gguf);
        let opts = Options { max_slots: 2, max_rows: 8, cells: 4096, ..Options::default() };
        let budget = 8u64 << 30;
        let vulkan = ares_vulkan::PlanConfig::new(3 * 184, 16);
        let memory = [DeviceMemory { budget, multiprocessors: 0, plan: vulkan, share_basis: None }];
        let placement = Placement::plan(&c, &w, &opts, &memory).unwrap();
        let shape = PartShape::whole(&c, 0..c.n_layer(), true);
        let part = Frame::new_for(&c, &opts, &shape, 0, &[], vulkan).unwrap();
        assert_eq!(placement.devices[0].step, part.step_bytes(&opts));
        let cuda = Frame::new(&c, &opts, &shape, 0).unwrap();
        assert!(part.step_bytes(&opts) > cuda.step_bytes(&opts), "the planners differ here");
        // On CUDA the same frame as before.
        let memory = [DeviceMemory::cuda(budget, 46)];
        let placement = Placement::plan(&c, &w, &opts, &memory).unwrap();
        let part = Frame::new(&c, &opts, &shape, 46).unwrap();
        assert_eq!(placement.devices[0].step, part.step_bytes(&opts));
    }

    /// A layer split's plan counts the rows of the DFlash drafter's taps on the device that
    /// gives them, not on the device that holds the head; the taps lie on the devices whose
    /// layers the drafter reads.
    #[test]
    fn a_layer_split_counts_the_rows_of_a_drafters_taps_where_it_gives_them() {
        let (gguf, c) = small("tap-plan");
        let w = tensors(&gguf);
        let base = Options { max_slots: 2, max_rows: 8, cells: 4096, ..Options::default() };
        let memory = [DeviceMemory::cuda(8 << 29, 46), DeviceMemory::cuda(8 << 29, 46)];
        let at = |layers: &[usize]| {
            let opts = Options { dflash_layers: layers.to_vec(), ..base.clone() };
            Placement::at(&c, &w, &opts, &memory, &[0, 4, 8]).unwrap()
        };
        let held = |taps: u64| taps * u64::from(base.max_rows) * c.n_embd as u64 * 4;
        let none = at(&[]);
        let first = at(&[1, 3]);
        let both = at(&[1, 5]);
        assert_eq!(first.devices[0].step, none.devices[0].step + held(2));
        assert_eq!(first.devices[1].step, none.devices[1].step);
        assert_eq!(both.devices[0].step, none.devices[0].step + held(1));
        assert_eq!(both.devices[1].step, none.devices[1].step);
        assert_eq!(first.taps_before(&[1, 3]), vec![vec![0, 1]]);
        assert_eq!(both.taps_before(&[1, 5]), vec![vec![0]]);
    }
}
