//! Serving a miss on the CPU or over the link, and promoting experts into
//! VRAM without a step waiting for it.
//!
//! An expert that a step needs and that is in no slot can be brought to the
//! device (the kernels wait for its slot) or computed on the CPU from its
//! bytes in the RAM tier (the kernels wait for the host's sums). Which is
//! sooner depends on what else the layer misses, on how many rows use the
//! expert, on the cores that are free and on what the link is busy with, so
//! it is decided per layer and step from two measured numbers
//! ([`CostModel`]): the time of a CPU job by its size, and the time of one
//! upload on each device. The CPU's part of a layer is one job for all its
//! experts; the uploads follow each other on the link; the layer goes on
//! when the later of the two is done, so the split is the one whose later
//! half ends first.
//!
//! Serving a miss and deciding what VRAM holds are separate. An expert the
//! CPU served stays where it was. A miss the link would serve sooner becomes
//! a member of VRAM only where it takes a free slot or beats a member by the
//! rule of a swap ([`ares_weights::SwapRule`]); the others go up on loan, into the
//! slot of a member on loan or of the coldest member
//! ([`ares_weights::SlotSet::lend`]); one for which the layer has no slot
//! left to lend goes to the CPU instead. Otherwise every miss a step uploads
//! would evict a member that later steps need: a step of a few rows misses
//! tens of experts, and VRAM followed the last few tokens instead of the
//! text.
//!
//! What moves into VRAM is decided between steps, from the heat
//! ([`ExpertStore::promote_hot`]): the bytes are uploaded into the victim's
//! slot while the next steps run, and the table entry is written only when
//! the bytes are there and no step is at the layer. Until then the expert is
//! simply not on the device, and a step that needs it gets it from the CPU: a
//! promotion never makes a step wait. How many may be on the link at once
//! is what the link has time for beside the uploads steps wait for: the
//! measured time of a step and of an upload say it.

use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::GgmlType;
use ares_cuda::{ExpertShape, RouteGroup};
use ares_weights::{SPARE_WORTH, Start, Swap, SwapRule, Want};

use super::cpu::{
    CpuExpert, CpuPool, ExpertFactors, LayerJob, MAX_ROWS, RowsJob, WideExpert, act_bytes,
};
use super::mean::Mean;
use super::{
    DeviceOp, ExpertStore, Phase, READ_MS_GUESS, SlotDevice, Source, StoreError, WAITED_CPU,
    WAITED_FILE, Wanted, classify_miss, guess_outside,
};

mod wide;

pub use wide::{WideCpu, WidePick, WideSums};

/// How the store serves an expert a step needs that is in no slot.
///
/// The engine runs [`Serve::Measured`]. The other two exist to measure it
/// against: each is what the measured choice degenerates to when one side
/// is never the faster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Serve {
    /// Every miss is uploaded and the device waits for it.
    Stream,
    /// Every miss is computed on the CPU. What is beyond the experts of one
    /// step that the layer's RAM slots can keep at once is uploaded where
    /// VRAM has a slot the step did not pick, and otherwise computed too, as
    /// the slots of the experts computed before it come free.
    Cpu,
    /// Per layer and step, whichever the cost model says is sooner.
    Measured,
}

/// Jobs are timed by size class: 1, 2, 3 to 4, 5 to 8, 9 to 16, more pairs.
/// A job has a fixed part (handing it to the workers, the last task's tail)
/// that a class per size holds without a model of it.
const SIZES: usize = 6;

fn size_class(pairs: usize) -> usize {
    pow2_class(pairs, SIZES)
}

/// The class of a count `n` among `classes` classes by its power of two: 1,
/// 2, 3 to 4, 5 to 8 and so on, the last class for everything beyond.
pub(super) fn pow2_class(n: usize, classes: usize) -> usize {
    (n.max(1).next_power_of_two().trailing_zeros() as usize).min(classes - 1)
}

/// The types of a layer's experts, of gate and up and of down: what a CPU job of the layer
/// is timed by. Each pair of types a model has is timed by itself, because the time of a job
/// depends on both and differs widely between them: the types with a kernel written for them
/// (IQ2_S, IQ2_XXS and IQ1_M for gate and up, Q2_0 for down) multiply the file's bytes, every
/// other type is decoded row by row first (`cpu/kernels.rs`).
pub type ExpertTypes = (GgmlType, GgmlType);

/// One expert a layer misses, as the split sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    /// Rows of the step that use the expert.
    pub pairs: u32,
    /// The expert's heat: of two that could be uploaded, the hotter one is
    /// the better guest of a slot.
    pub heat: f32,
    /// The expert cannot be uploaded now: its bytes are already on their way
    /// into a slot whose entry will not be written during this step.
    pub cpu_only: bool,
    /// The expert lies in RAM the device does not reach (#568): its upload costs the host's copy
    /// into staging too.
    pub staged: bool,
}

/// The time of the CPU's part of layers of wide steps as so much for an expert (its bytes come from
/// memory once) and so much for each of its pairs: the least squares of the relative errors of what was measured,
/// the newer the heavier.
#[derive(Clone, Copy, Debug, Default)]
struct WideFit {
    /// Sums of the products of experts, pairs and one, each over the time measured.
    experts2: f64,
    both: f64,
    pairs2: f64,
    experts1: f64,
    pairs1: f64,
}

impl WideFit {
    /// What a sample weighs when the next one comes.
    const KEEP: f64 = 0.95;

    fn add(&mut self, experts: f64, pairs: f64, time: f64) {
        if time <= 0.0 {
            return;
        }
        let (e, p) = (experts / time, pairs / time);
        for (sum, new) in [
            (&mut self.experts2, e * e),
            (&mut self.both, e * p),
            (&mut self.pairs2, p * p),
            (&mut self.experts1, e),
            (&mut self.pairs1, p),
        ] {
            *sum = *sum * Self::KEEP + new;
        }
    }

    /// The time of an expert and of a pair, neither below zero; `None` before anything was
    /// measured.
    fn price(&self) -> Option<(f64, f64)> {
        if self.pairs2 <= 0.0 {
            return None;
        }
        let of_pairs = (0.0, self.pairs1 / self.pairs2);
        let whole = self.experts2 * self.pairs2;
        let apart = whole - self.both * self.both;
        if apart <= 1e-6 * whole {
            // Every sample had as many pairs an expert: they say one price.
            return Some(of_pairs);
        }
        let expert = (self.experts1 * self.pairs2 - self.pairs1 * self.both) / apart;
        let pair = (self.pairs1 * self.experts2 - self.experts1 * self.both) / apart;
        Some(match (expert > 0.0, pair > 0.0) {
            (true, true) => (expert, pair),
            (false, _) => of_pairs,
            (true, false) => (self.experts1 / self.experts2, 0.0),
        })
    }
}

/// What the split between CPU and link is decided from: measured times only.
#[derive(Clone, Debug)]
pub struct CostModel {
    /// Seconds per (expert, row) pair of a CPU job, by the types of the
    /// layer's experts and by size class, from the creation of the job to its
    /// last task. An entry per pair of types that was timed.
    cpu: Vec<(ExpertTypes, [Mean; SIZES])>,
    /// What the CPU's part of a layer of a wide step takes, by the types of
    /// the layer's experts: from the creation of its first job to the end of
    /// its last (`hybrid/wide.rs`).
    wide: Vec<(ExpertTypes, WideFit)>,
    /// Seconds a byte of an expert takes on a device's upload stream, by the device's clock
    /// ([`SlotDevice::uploaded`]). By the byte, because the experts of a model's layers differ
    /// in size (0.7 to 1.8 MB in the 35B's IQ3_XXS).
    upload: Vec<Mean>,
    /// Seconds a byte of an expert takes from ordinary memory into staging, by the host.
    copy: Mean,
}

impl CostModel {
    pub(super) fn new(devices: usize) -> Self {
        Self {
            cpu: Vec::new(),
            wide: Vec::new(),
            upload: vec![Mean::default(); devices],
            copy: Mean::default(),
        }
    }

    /// The CPU's part of a layer of a wide step, `experts` experts with `pairs` pairs of a layer
    /// whose experts have the types `types`, took `time`.
    pub fn record_wide(
        &mut self,
        types: ExpertTypes,
        experts: usize,
        pairs: usize,
        time: Duration,
    ) {
        if pairs == 0 {
            return;
        }
        let at = self.wide.iter().position(|(t, _)| *t == types).unwrap_or_else(|| {
            self.wide.push((types, WideFit::default()));
            self.wide.len() - 1
        });
        self.wide[at].1.add(experts as f64, pairs as f64, time.as_secs_f64());
    }

    /// The expected time of the CPU's part of a layer of a wide step of `experts` experts with
    /// `pairs` pairs. Before one was timed: as long as that many jobs of one
    /// pair each, the dearest pairs the CPU has; `None` before those were.
    pub fn wide_time(&self, types: ExpertTypes, experts: usize, pairs: usize) -> Option<f64> {
        match self.wide.iter().find_map(|(t, fit)| (*t == types).then(|| fit.price())?) {
            Some((expert, pair)) => Some(expert * experts as f64 + pair * pairs as f64),
            None => Some(self.job_time(types, 1)? * pairs as f64),
        }
    }

    /// A CPU job of `pairs` pairs of a layer whose experts have the types
    /// `types` took `time`.
    pub fn record_job(&mut self, types: ExpertTypes, pairs: usize, time: Duration) {
        if pairs == 0 {
            return;
        }
        let at = self.cpu.iter().position(|(t, _)| *t == types).unwrap_or_else(|| {
            self.cpu.push((types, [Mean::default(); SIZES]));
            self.cpu.len() - 1
        });
        self.cpu[at].1[size_class(pairs)].add(time.as_secs_f64() / pairs as f64);
    }

    /// `bytes` bytes of experts took `time` on the upload stream of `device`.
    pub fn record_upload(&mut self, device: usize, bytes: u64, time: Duration) {
        if bytes > 0 {
            self.upload[device].add(time.as_secs_f64() / bytes as f64);
        }
    }

    /// The host copied `bytes` bytes of an expert from ordinary memory into staging in `time`.
    pub fn record_copy(&mut self, bytes: u64, time: Duration) {
        if bytes > 0 {
            self.copy.add(time.as_secs_f64() / bytes as f64);
        }
    }

    /// The expected time of a CPU job of `pairs` pairs; `None` before any
    /// job of a layer of those types was timed. A size that was never seen
    /// takes the time per pair of the nearest size that was.
    pub fn job_time(&self, types: ExpertTypes, pairs: usize) -> Option<f64> {
        if pairs == 0 {
            return Some(0.0);
        }
        let (_, classes) = self.cpu.iter().find(|(t, _)| *t == types)?;
        let class = size_class(pairs);
        let per_pair = (0..SIZES)
            .filter(|c| classes[*c].get().is_some())
            .min_by_key(|c| c.abs_diff(class))
            .and_then(|c| classes[c].get())?;
        Some(per_pair * pairs as f64)
    }

    /// The expected time of an upload of `bytes` bytes on `device`; `None` before any was timed.
    pub fn upload_time(&self, device: usize, bytes: u64) -> Option<f64> {
        self.upload[device].get().map(|each| each * bytes as f64)
    }

    /// The pairs of types whose jobs were timed, in the order they were first
    /// timed.
    pub fn timed_types(&self) -> Vec<ExpertTypes> {
        self.cpu.iter().map(|(types, _)| *types).collect()
    }

    /// Divides the experts a layer misses between the CPU (`true`) and the
    /// link (`false`): the split for which the later of the CPU's job and
    /// the last upload ends soonest. `link` is the device and the bytes of
    /// one of the experts; `queued` uploads are ahead on the link.
    ///
    /// Uploads go to the experts with the most rows first (an upload costs
    /// the same however many rows use the expert, a CPU job costs per row),
    /// then to the hottest. With equal ends the CPU takes more: its work
    /// leaves the tiers and the link as they are. A side that was never
    /// timed is tried, one expert at a time, so that it gets timed.
    pub fn split(
        &self,
        types: ExpertTypes,
        link: (usize, u64),
        misses: &[Miss],
        queued: usize,
    ) -> Vec<bool> {
        self.split_by(|_, pairs| self.job_time(types, pairs), link, misses, queued)
    }

    /// [`CostModel::split`] with the CPU's time for a number of experts and of their pairs
    /// given by `cpu_time` (`None`: never timed).
    pub fn split_by(
        &self,
        cpu_time: impl Fn(usize, usize) -> Option<f64>,
        (device, bytes): (usize, u64),
        misses: &[Miss],
        queued: usize,
    ) -> Vec<bool> {
        let mut on_cpu = vec![true; misses.len()];
        let mut order: Vec<usize> = (0..misses.len()).filter(|i| !misses[*i].cpu_only).collect();
        order.sort_by(|a, b| {
            let (a, b) = (&misses[*a], &misses[*b]);
            b.pairs.cmp(&a.pairs).then(b.heat.total_cmp(&a.heat))
        });
        let Some(upload) = self.upload_time(device, bytes) else {
            // Never timed: one upload tells.
            if let Some(first) = order.first() {
                on_cpu[*first] = false;
            }
            return on_cpu;
        };
        if cpu_time(1, 1).is_none() {
            // The CPU was never timed for these types: it gets one expert, the
            // one that costs it least, and the link the rest.
            let cheapest = order.last().copied();
            for i in &order {
                on_cpu[*i] = Some(*i) == cheapest;
            }
            return on_cpu;
        }
        // The host's copies into staging come before their uploads (nothing before one was timed).
        let copy = self.copy.or(0.0) * bytes as f64;
        // What the CPU has left, and the copies, as one expert after the other goes up.
        let (mut experts, mut copies) = (misses.len(), 0);
        let mut pairs: usize = misses.iter().map(|m| m.pairs as usize).sum();
        let end = |experts: usize, pairs: usize, uploads: usize, copies: usize| -> f64 {
            let cpu = if experts == 0 { 0.0 } else { cpu_time(experts, pairs).unwrap_or(0.0) };
            let link = if uploads == 0 { 0.0 } else { (queued + uploads) as f64 * upload };
            cpu.max(link + copies as f64 * copy)
        };
        let mut best = (end(experts, pairs, 0, 0), 0);
        for (n, i) in order.iter().enumerate() {
            experts -= 1;
            pairs -= misses[*i].pairs as usize;
            copies += usize::from(misses[*i].staged);
            let t = end(experts, pairs, n + 1, copies);
            if t < best.0 {
                best = (t, n + 1);
            }
        }
        for i in &order[..best.1] {
            on_cpu[*i] = false;
        }
        on_cpu
    }
}

/// What the picks of a layer came to ([`ExpertStore::routed_rows`]).
#[derive(Default)]
struct Routed {
    /// The picks in no slot.
    missing: usize,
    /// The misses the link or the CPU serves, by group, with where their
    /// bytes are.
    candidates: Vec<(usize, Miss, Source)>,
    /// The groups whose rows are left without their expert: claimed, they
    /// add nothing.
    left: Vec<usize>,
}

/// An expert the CPU will compute for an open layer once its bytes are in RAM.
#[derive(Clone, Copy, Debug)]
struct Late {
    expert: u32,
    rows: u32,
    weight: [f32; MAX_ROWS],
}

/// The CPU's part of a layer of the running step.
#[derive(Debug)]
struct Claims {
    layer: usize,
    token: u32,
    n_rows: usize,
    act: Vec<u8>,
    /// Claimed experts whose bytes are still being read, and whether there were any when the
    /// layer was claimed.
    late: Vec<Late>,
    read: bool,
    jobs: Vec<Arc<LayerJob>>,
    /// The experts each job reads, held in their RAM slots until it has run.
    held: Vec<Vec<u32>>,
    since: Instant,
}

/// The CPU half of a store.
#[derive(Debug)]
pub(super) struct Hybrid {
    pool: CpuPool,
    shapes: Vec<ExpertShape>,
    /// The factors of each layer's experts.
    factors: Vec<ExpertFactors>,
    serve: Serve,
    rule: SwapRule,
    pub(super) model: CostModel,
    /// The layers of the running step that wait for the host's sums.
    open: Vec<Claims>,
    /// Promotions whose bytes are on their way or there, and whose table
    /// entry is not written yet.
    promoting: HashSet<(usize, u32)>,
    /// Promotions whose bytes have arrived: (layer, swap).
    landed: Vec<(usize, Swap)>,
    /// The experts the running step has claimed, by layer.
    claimed: HashSet<(usize, u32)>,
    /// Per device: promotions on the upload stream.
    in_flight: Vec<usize>,
    /// Per device: how many experts its upload stream has not finished.
    pub(super) queued_uploads: Vec<usize>,
    /// Per device: the bytes of an expert, the mean of its layers.
    expert_bytes: Vec<u64>,
    step_time: Mean,
    step_uploads: Vec<u32>,
    demand_uploads: Vec<Mean>,
    /// Sums of the open layer being delivered, kept to reuse the memory.
    sums: Vec<f32>,
}

impl<D: SlotDevice> ExpertStore<D> {
    /// Gives the store its CPU half: `pool` computes, `shapes[layer]` is the
    /// shape of each layer's experts, `factors[layer]` the factors of their
    /// matrices, and misses are served as `serve` says.
    /// The devices must have host shares for the layers they run
    /// ([`super::CudaSlots::add_host_shares`]).
    ///
    /// The cost model starts from a measurement, not from a guess: a few
    /// jobs of each gate type and size are run here, on bytes of the RAM
    /// tier's own memory, before any step.
    pub fn enable_cpu(
        &mut self,
        pool: CpuPool,
        shapes: Vec<ExpertShape>,
        factors: Vec<ExpertFactors>,
        serve: Serve,
    ) -> Result<(), StoreError> {
        if shapes.len() != self.layers.len() || factors.len() != shapes.len() {
            return Err(StoreError::Plan(format!(
                "{} expert shapes and {} tables of factors for {} layers",
                shapes.len(),
                factors.len(),
                self.layers.len()
            )));
        }
        let expert_bytes = (0..self.devices.len())
            .map(|device| {
                let layers = self.layers.iter().filter(|g| g.device == device);
                let (sum, n) = layers.fold((0, 0), |(sum, n), g| (sum + g.expert_bytes(), n + 1));
                sum / n.max(1)
            })
            .collect();
        let mut model = CostModel::new(self.devices.len());
        calibrate(&pool, &shapes, &mut model)?;
        self.hybrid = Some(Hybrid {
            pool,
            shapes,
            factors,
            serve,
            rule: SwapRule::default(),
            model,
            open: Vec::new(),
            promoting: HashSet::new(),
            landed: Vec::new(),
            claimed: HashSet::new(),
            in_flight: vec![0; self.devices.len()],
            queued_uploads: vec![0; self.devices.len()],
            expert_bytes,
            step_time: Mean::default(),
            step_uploads: vec![0; self.devices.len()],
            demand_uploads: vec![Mean::default(); self.devices.len()],
            sums: Vec::new(),
        });
        Ok(())
    }

    /// The logical CPUs the CPU half's workers leave to the I/O threads
    /// ([`CpuPool::free_cpus`]): none without a CPU half, or where the
    /// workers are left to the scheduler.
    pub fn io_cpus(&self) -> &[usize] {
        self.hybrid.as_ref().map_or(&[], |h| h.pool.free_cpus())
    }

    /// How misses are served: [`Serve::Stream`] without a CPU half.
    pub fn serve(&self) -> Serve {
        self.hybrid.as_ref().map_or(Serve::Stream, |h| h.serve)
    }

    /// Changes how misses are served, between steps: for measurements that
    /// compare the ways on one store.
    pub fn set_serve(&mut self, serve: Serve) {
        debug_assert!(!self.in_step, "between steps only");
        if let Some(hybrid) = self.hybrid.as_mut() {
            hybrid.serve = serve;
        }
    }

    /// The measured costs the split is decided from.
    pub fn cost_model(&self) -> Option<&CostModel> {
        self.hybrid.as_ref().map(|h| &h.model)
    }

    /// The expected time of the upload of an expert to `device` (of the mean size of its
    /// layers' experts); `None` before one was timed or without a CPU half.
    pub fn upload_time(&self, device: usize) -> Option<f64> {
        self.hybrid.as_ref().and_then(|h| h.upload_time(device))
    }

    /// The costs the split is decided from, to add measurements to: for tests
    /// that need one side much sooner than the other.
    pub fn cost_model_mut(&mut self) -> Option<&mut CostModel> {
        self.hybrid.as_mut().map(|h| &mut h.model)
    }

    /// The route record of `layer` of the running step has arrived, with
    /// the rows' activations: `groups` are the record's groups in its order,
    /// `token` its token, and `act` the first
    /// [`act_bytes`] bytes of what
    /// `ares_quantize_act` wrote for the layer's `n_rows` input rows.
    ///
    /// Returns how many of the experts are in no slot. Each of those is now
    /// on its way to the device, where the kernels wait for its slot, or
    /// claimed for the CPU, where they wait for the sums that
    /// [`ExpertStore::poll`] delivers.
    pub fn routed_rows(
        &mut self,
        layer: usize,
        token: u32,
        n_rows: usize,
        groups: &[RouteGroup],
        act: &[u8],
    ) -> Result<usize, StoreError> {
        let picks: Vec<u32> = groups.iter().map(|g| g.expert).collect();
        if self.far_layer(layer) {
            return self.routed_far(layer, &picks);
        }
        let shape = match &self.hybrid {
            Some(hybrid) if hybrid.serve != Serve::Stream => hybrid.shapes[layer],
            _ => return self.routed(layer, &picks),
        };
        if n_rows == 0 || n_rows > MAX_ROWS || act.len() < act_bytes(shape.n_embd as usize, n_rows)
        {
            return Err(StoreError::Plan(format!(
                "layer {layer}: {n_rows} rows with {} bytes of activations",
                act.len()
            )));
        }
        self.open_layer(layer, &picks);
        let now = Instant::now();
        let routed = self.classify_rows(layer, groups, now);
        if routed.candidates.is_empty() && routed.left.is_empty() {
            if routed.missing > 0 {
                self.poll()?;
            }
            return Ok(routed.missing);
        }
        let (on_cpu, joins) = self.split_misses(layer, &routed.candidates);
        self.claim_misses(layer, token, n_rows, groups, act, &routed, on_cpu, &joins, now)?;
        self.poll()?;
        Ok(routed.missing)
    }

    /// Where each pick of `layer` is: a hit, a miss whose upload runs
    /// already (wanted, with nothing more to decide), a row left without its
    /// expert (`windows.rs`), or a candidate for the link or the CPU with
    /// where its bytes are.
    fn classify_rows(&mut self, layer: usize, groups: &[RouteGroup], now: Instant) -> Routed {
        let hybrid = self.hybrid.as_ref().expect("only with a CPU half");
        let mut routed = Routed::default();
        // Whether the layer waits for the file anyway: a read that a row which
        // must run needs. A read for draft rows next to it costs nothing more.
        let mut layer_waits = groups.iter().any(|group| {
            let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
            !vram.contains(group.expert)
                && !vram.is_loading(group.expert)
                && !ram.contains(group.expert)
                && !self.windows.may_leave(group.rows)
        });
        for (g, group) in groups.iter().enumerate() {
            let expert = group.expert;
            self.stats.picks += 1;
            if self.vram.sets[layer].contains(expert) {
                self.stats.hits += 1;
                continue;
            }
            routed.missing += 1;
            let promoting = hybrid.promoting.contains(&(layer, expert));
            let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
            let Some(source) = classify_miss(vram, ram, &mut self.stats, expert, promoting) else {
                // An upload with its entry behind it: the kernels get a slot.
                if !self.wants.iter().any(|w| w.layer == layer && w.expert == expert) {
                    self.wants.push(Wanted {
                        layer,
                        expert,
                        since: now,
                        source: Source::OnItsWay,
                        cpu: false,
                        loan: false,
                        far: false,
                    });
                }
                continue;
            };
            // A row that verifies a draft waits for the file only while it is
            // worth the wait (`windows.rs`), and a row left already needs
            // nothing.
            let from_file = source == Source::Disk || source == Source::OnItsWay;
            let mut leave = self.windows.all_left(group.rows);
            if !leave && from_file && self.windows.may_leave(group.rows) {
                let cost = if layer_waits { 0.0 } else { self.read_ms.or(READ_MS_GUESS) as f32 };
                if self.windows.stake(group.rows) > cost {
                    self.windows.charge(group.rows, cost);
                    layer_waits = true;
                } else {
                    leave = true;
                }
            }
            if leave {
                // The token of a left row is likely the next step's first,
                // which will route here again.
                if from_file && self.config.read_left {
                    guess_outside(
                        &mut self.guesses,
                        &self.vram.sets,
                        &mut self.ram.sets,
                        layer,
                        &[expert],
                        self.step + 1,
                    );
                }
                self.windows.leave(group.rows);
                routed.left.push(g);
                continue;
            }
            let miss = Miss {
                pairs: group.rows.count_ones(),
                heat: self.heat.layer(layer)[expert as usize],
                cpu_only: promoting,
                staged: self.is_staged(layer, expert),
            };
            routed.candidates.push((g, miss, source));
        }
        routed
    }

    /// Which of the candidates the CPU computes, and which of the others
    /// join the layer's members rather than coming on loan.
    ///
    /// What the link would serve sooner becomes a member only where it takes
    /// a free slot or beats the coldest member the step did not pick as a
    /// promotion would, the hottest misses first. The others are uploaded on
    /// loan: into the slot of a member on loan, or of the coldest member,
    /// which leaves the members for the slots on loan. So the link serves
    /// misses beside the CPU as the costs say, and the members change by
    /// heat, not with every miss.
    fn split_misses(
        &self,
        layer: usize,
        candidates: &[(usize, Miss, Source)],
    ) -> (Vec<bool>, Vec<bool>) {
        let hybrid = self.hybrid.as_ref().expect("only with a CPU half");
        let shape = hybrid.shapes[layer];
        let device = self.layers[layer].device;
        let misses: Vec<Miss> = candidates.iter().map(|c| c.1).collect();
        let mut on_cpu = match hybrid.serve {
            Serve::Measured => {
                let types = (shape.gate_ty, shape.down_ty);
                let link = (device, self.layers[layer].expert_bytes());
                hybrid.model.split(types, link, &misses, hybrid.queued_uploads[device])
            }
            _ => vec![true; misses.len()],
        };
        let rule = hybrid.rule;
        let set = &self.vram.sets[layer];
        let mut free = set.n_free();
        let worths = set.room_worths(self.step, self.heat.layer(layer));
        let mut room = worths.len();
        let mut colder = worths.iter().filter(|w| **w > SPARE_WORTH).peekable();
        let mut joins = vec![false; misses.len()];
        let mut by_heat: Vec<usize> = (0..misses.len()).filter(|i| !on_cpu[*i]).collect();
        by_heat.sort_by(|a, b| misses[*b].heat.total_cmp(&misses[*a].heat));
        for i in by_heat {
            if free > 0 {
                free -= 1;
                joins[i] = true;
            } else if room == 0 {
                on_cpu[i] = true;
            } else {
                room -= 1;
                if colder.peek().is_some_and(|c| rule.beats(misses[i].heat, **c)) {
                    colder.next();
                    joins[i] = true;
                }
            }
        }
        (on_cpu, joins)
    }

    /// Wants the uploads of the candidates the link serves and claims those
    /// the CPU computes, with the rows left without their expert, from the
    /// device: the CPU's jobs start for what RAM holds, the others when
    /// their reads land.
    #[allow(clippy::too_many_arguments)]
    fn claim_misses(
        &mut self,
        layer: usize,
        token: u32,
        n_rows: usize,
        groups: &[RouteGroup],
        act: &[u8],
        routed: &Routed,
        on_cpu: Vec<bool>,
        joins: &[bool],
        now: Instant,
    ) -> Result<(), StoreError> {
        let hybrid = self.hybrid.as_ref().expect("only with a CPU half");
        let shape = hybrid.shapes[layer];
        let device = self.layers[layer].device;
        let candidates = &routed.candidates;
        // What the CPU claims stays in its RAM slot until its job has run.
        // The experts that are yet to be read take the slots of those whose
        // jobs have run (`poll_cpu`), so the CPU computes the misses of a
        // layer one RAM slot after the other if it has to. Where the link can
        // take them, the experts beyond the layer's RAM slots (beside the
        // claimed experts that are in RAM and the promotions on their way)
        // are uploaded instead, like a miss the cost model gives to the link.
        let in_ram = |c: &(usize, Miss, Source)| c.2 == Source::Ram;
        let kept = candidates.iter().zip(&on_cpu).filter(|(c, cpu)| **cpu && in_ram(c)).count()
            + hybrid.promoting.iter().filter(|(l, _)| *l == layer).count();
        let mut room = self.ram.sets[layer].n_slots().saturating_sub(kept);
        // An upload takes a slot whose expert the step did not pick (the VRAM tier never
        // evicts a pick: its kernels are about to read it). A layer with fewer slots than its
        // step picks has room for only some of the misses, and the CPU takes all the others,
        // whatever RAM holds: a loan of VRAM leaves a layer a row's picks
        // (`ExpertStore::scratch_floor`), below the floor its RAM slots were planned beside
        // (`Floors`), and an upload with no slot to go to would wait for ever (#71).
        let mut vram_room = self.vram.sets[layer].room(self.step);

        let mut claimed: Vec<u32> = Vec::new();
        let mut claimed_experts: Vec<u32> = Vec::new();
        let mut ready: Vec<CpuExpert> = Vec::new();
        let mut held: Vec<u32> = Vec::new();
        let mut late: Vec<Late> = Vec::new();
        for (((g, _, source), cpu), joins) in candidates.iter().zip(&on_cpu).zip(joins) {
            let group = &groups[*g];
            self.wants.retain(|w| w.layer != layer || w.expert != group.expert);
            let cpu = vram_room == 0 || (*cpu && (*source == Source::Ram || room > 0));
            if cpu && *source != Source::Ram {
                room = room.saturating_sub(1);
            }
            if !cpu {
                vram_room = vram_room.saturating_sub(1);
                self.wants.push(Wanted {
                    layer,
                    expert: group.expert,
                    since: now,
                    source: *source,
                    cpu: false,
                    loan: !joins,
                    far: false,
                });
                continue;
            }
            claimed.push(*g as u32);
            claimed_experts.push(group.expert);
            self.stats.cpu_experts += 1;
            self.stats.cpu_pairs += u64::from(group.rows.count_ones());
            if *source == Source::Ram {
                ready.push(self.cpu_expert(layer, group.expert, group.rows, group.weight)?);
                self.ram.sets[layer].hold(group.expert);
                held.push(group.expert);
            } else {
                late.push(Late { expert: group.expert, rows: group.rows, weight: group.weight });
                self.wants.push(Wanted {
                    layer,
                    expert: group.expert,
                    since: now,
                    source: *source,
                    cpu: true,
                    loan: false,
                    far: false,
                });
            }
        }
        for g in &routed.left {
            claimed.push(*g as u32);
            claimed_experts.push(groups[*g].expert);
        }
        let last = if !late.is_empty() {
            WAITED_FILE
        } else if !ready.is_empty() {
            WAITED_CPU
        } else {
            self.wants.last().filter(|w| w.layer == layer).map_or(WAITED_CPU, |w| w.source.waited())
        };
        self.waits.push((layer, now, last));
        if !claimed.is_empty() {
            self.devices[device].claim(layer, token, &claimed)?;
            let mut claims = Claims {
                layer,
                token,
                n_rows,
                act: act[..act_bytes(shape.n_embd as usize, n_rows)].to_vec(),
                read: !late.is_empty(),
                late,
                jobs: Vec::new(),
                held: Vec::new(),
                since: now,
            };
            if let Some(hybrid) = self.hybrid.as_mut() {
                hybrid.claimed.extend(claimed_experts.into_iter().map(|e| (layer, e)));
                if !ready.is_empty() {
                    claims.jobs.push(start_job(hybrid, &claims, &ready)?);
                    claims.held.push(held);
                }
                hybrid.open.push(claims);
            }
        }
        Ok(())
    }

    /// Where the matrices of `expert` of `layer` are in the RAM tier.
    fn cpu_expert(
        &self,
        layer: usize,
        expert: u32,
        rows: u32,
        weight: [f32; MAX_ROWS],
    ) -> Result<CpuExpert, StoreError> {
        let Some(slot) = self.ram.sets[layer].slot(expert) else {
            return Err(StoreError::Plan(format!(
                "expert {expert} of layer {layer} is not in RAM"
            )));
        };
        let skips = self.ram_skip[self.ram.pool_of[layer]][self.ram.slot(layer, slot) as usize];
        // SAFETY: each matrix starts `skip` bytes into its part of the
        // slot, inside the region.
        let part = |part: usize| unsafe {
            self.ram_part(layer, slot, part).add(skips[part] as usize).cast_const()
        };
        let factors = self.hybrid.as_ref().and_then(|h| h.factors[layer].as_ref());
        let factors = factors.map_or([1.0; 3], |t| {
            let [gate, up, down, _] = t[expert as usize];
            [gate, up, down]
        });
        Ok(CpuExpert { gate: part(0), up: part(1), down: part(2), rows, weight, factors })
    }

    /// A claimed expert whose read has landed: its job starts. Returns
    /// whether the expert was one the CPU waits for.
    pub(super) fn late_job(&mut self, layer: usize, expert: u32) -> Result<bool, StoreError> {
        let Some(at) = self.hybrid.as_ref().and_then(|h| {
            h.open
                .iter()
                .position(|c| c.layer == layer && c.late.iter().any(|l| l.expert == expert))
        }) else {
            return Ok(false);
        };
        let Some(late) = self.hybrid.as_mut().and_then(|h| {
            let claims = &mut h.open[at];
            let which = claims.late.iter().position(|l| l.expert == expert)?;
            Some(claims.late.swap_remove(which))
        }) else {
            return Ok(false);
        };
        let ready = self.cpu_expert(layer, expert, late.rows, late.weight)?;
        self.ram.sets[layer].hold(expert);
        if let Some(hybrid) = self.hybrid.as_mut() {
            let job = start_job(hybrid, &hybrid.open[at], &[ready])?;
            let claims = &mut hybrid.open[at];
            claims.held.push(vec![expert]);
            claims.jobs.push(job);
        }
        Ok(true)
    }

    /// Delivers the sums of every open layer whose jobs have all run, and
    /// writes the entries of promotions that have arrived.
    pub(super) fn poll_cpu(&mut self) -> Result<(), StoreError> {
        let Some(hybrid) = self.hybrid.as_mut() else { return Ok(()) };
        // A job that has run reads its experts no more: their RAM slots may
        // take the reads of the layer's other claimed experts.
        for claims in &mut hybrid.open {
            for (job, held) in claims.jobs.iter().zip(&mut claims.held) {
                if job.is_done() {
                    for expert in held.drain(..) {
                        self.ram.sets[claims.layer].release(expert);
                    }
                }
            }
        }
        let mut at = 0;
        while at < hybrid.open.len() {
            let claims = &hybrid.open[at];
            if !claims.late.is_empty() || !claims.jobs.iter().all(|job| job.is_done()) {
                at += 1;
                continue;
            }
            let claims = hybrid.open.swap_remove(at);
            let shape = hybrid.shapes[claims.layer];
            let mut sums = std::mem::take(&mut hybrid.sums);
            sums.clear();
            sums.resize(claims.n_rows * shape.n_embd as usize, 0.0);
            let done = claims.jobs.iter().filter_map(|job| job.ended()).max();
            if let Some(done) = done {
                let ms = done.saturating_duration_since(claims.since).as_secs_f32() * 1e3;
                self.stats.cpu_done_ms.push(ms);
            }
            if let Some(first) = claims.jobs.iter().map(|job| job.created()).min() {
                let ms = first.saturating_duration_since(claims.since).as_secs_f32() * 1e3;
                self.stats.cpu_start_ms.push(ms);
            }
            for job in &claims.jobs {
                if let Some(part) = job.sums() {
                    sums.iter_mut().zip(part).for_each(|(s, p)| *s += p);
                }
                if let Some(time) = job.elapsed() {
                    hybrid.model.record_job((shape.gate_ty, shape.down_ty), job.pairs(), time);
                }
                self.stats.cpu_jobs += 1;
                self.stats.cpu_busy_ms += job.busy().as_secs_f64() * 1e3;
            }
            let device = self.layers[claims.layer].device;
            self.devices[device].deliver(claims.layer, claims.token, &sums)?;
            if let Some(wait) = self.waits.iter_mut().find(|w| w.0 == claims.layer) {
                wait.2 = if claims.read { WAITED_FILE } else { WAITED_CPU };
            }
            hybrid.sums = sums;
            for expert in claims.held.iter().flatten() {
                self.ram.sets[claims.layer].release(*expert);
            }
            self.stats.cpu_ms.push(claims.since.elapsed().as_secs_f32() * 1e3);
        }

        // Promotions whose bytes are on the device: the entry is written
        // at once, unless the running step has claimed the expert and is
        // still at the layer. A claimed expert must not appear in a slot
        // before the layer's kernels have all run, also after its sums were
        // delivered: the down kernel looks at the table once more. A layer
        // enqueued ahead of the host (`far.rs`) keeps the tables it began with
        // until it has passed: its kernels may be running, and read the expert
        // in RAM.
        let mut at = 0;
        while at < hybrid.landed.len() {
            let (layer, swap) = hybrid.landed[at];
            let claimed =
                self.phase[layer] == Phase::Open && hybrid.claimed.contains(&(layer, swap.load));
            let ahead = self.far.is_ahead(layer) && self.phase[layer] != Phase::Passed;
            if self.in_step && (claimed || ahead) {
                at += 1;
                continue;
            }
            hybrid.landed.swap_remove(at);
            hybrid.promoting.remove(&(layer, swap.load));
            let g = self.layers[layer];
            self.vram.sets[layer].commit(&swap);
            self.devices[g.device].set_entry(
                layer,
                swap.load,
                self.vram.slot(layer, swap.slot) as i32,
            )?;
            self.ram.sets[layer].release(swap.load);
            self.ram.sets[layer].unprotect(swap.load);
            self.worth_stale[layer] = true;
        }
        Ok(())
    }

    /// An upload has left the upload stream of `device`. `promotion` says what
    /// to do with a promotion's swap.
    pub(super) fn upload_done(&mut self, device: usize, promotion: Option<(usize, Swap)>) {
        let Some(hybrid) = self.hybrid.as_mut() else { return };
        hybrid.queued_uploads[device] = hybrid.queued_uploads[device].saturating_sub(1);
        if let Some(landed) = promotion {
            hybrid.in_flight[device] = hybrid.in_flight[device].saturating_sub(1);
            hybrid.landed.push(landed);
        }
    }

    /// An upload was enqueued on `device`.
    pub(super) fn upload_queued(&mut self, device: usize) {
        if let Some(hybrid) = self.hybrid.as_mut() {
            hybrid.queued_uploads[device] += 1;
        }
    }

    /// Between steps: lets the hottest experts take VRAM slots from members
    /// that are colder by the rule ([`SwapRule`]). A member on loan that
    /// beats the coldest member becomes a member and that one goes on loan in
    /// its place, without a copy. An expert that RAM holds is uploaded into a
    /// free slot or the slot that leaves, while the next steps run; the entry
    /// follows when the bytes are there ([`ExpertStore::poll`]). Until then a
    /// step that needs the expert gets it from the CPU. As many uploads may be
    /// on the link as it has time for beside the uploads steps wait for.
    pub(super) fn promote_hot(&mut self) -> Result<(), StoreError> {
        let Some(hybrid) = self.hybrid.as_ref() else { return Ok(()) };
        let rule = hybrid.rule;
        let room: Vec<usize> = (0..self.devices.len()).map(|d| hybrid.promotion_room(d)).collect();
        // Per layer, the hottest candidates (members on loan and experts in
        // RAM) against the coldest members, as long as the rule holds.
        // Uploads: (gain, layer, expert, the member that leaves).
        let mut wanted: Vec<(f32, usize, u32, Option<u32>)> = Vec::new();
        let mut keeps: Vec<(usize, u32, u32)> = Vec::new();
        let mut pairs = Pairs::default();
        for layer in 0..self.layers.len() {
            let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
            let heat = self.heat.layer(layer);
            // The slots of both tiers, not every expert of the layer: members
            // and members on loan from VRAM, outsiders from RAM.
            pairs.clear();
            for (expert, loaned) in vram.holdings() {
                match loaned {
                    true => pairs.candidate(heat[expert as usize], expert, true),
                    false => pairs.seen(heat[expert as usize], expert),
                }
            }
            for (expert, _) in ram.holdings() {
                let h = heat[expert as usize];
                if h > 0.0 && !vram.contains(expert) && !vram.is_loading(expert) {
                    pairs.candidate(h, expert, false);
                }
            }
            let free = vram.n_free();
            if pairs.idle(&rule, free) {
                continue;
            }
            for (expert, loaned) in vram.holdings() {
                if !loaned {
                    pairs.member(heat[expert as usize], expert);
                }
            }
            pairs.pair(&rule, free, |h, expert, loaned, leaves| match (loaned, leaves) {
                (true, Some((member, _))) => keeps.push((layer, expert, member)),
                (false, Some((member, cold))) => {
                    wanted.push((h - cold, layer, expert, Some(member)))
                }
                (false, None) => wanted.push((h, layer, expert, None)),
                (true, None) => {}
            });
        }
        for (layer, expert, member) in keeps {
            self.vram.sets[layer].keep_loan(expert, member);
            self.worth_stale[layer] = true;
        }
        wanted.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, layer, expert, leaves) in wanted {
            let device = self.layers[layer].device;
            let in_flight = self.hybrid.as_ref().map_or(usize::MAX, |h| h.in_flight[device]);
            // A free slot costs nothing to fill: only swaps wait for the link to have room
            // beside the steps. A loan of VRAM gives its slots back empty by the thousand, and
            // filled a step's room at a time they left decode with a part of its experts for a
            // reply's length (13.4 against 36 tokens/s after a prompt of 7227 tokens on the
            // local cards); filled at once, the split of the steps' misses sees the queue of
            // the link and gives the CPU what would wait behind it.
            if (leaves.is_some() && in_flight >= room[device])
                || !self.ram.sets[layer].contains(expert)
                || !self.stages_free(layer, Some(expert), leaves.is_some())
            {
                continue;
            }
            // The member that leaves goes on loan first: the upload takes the
            // slot of a member on loan, this one or another.
            if let Some(member) = leaves
                && self.vram.sets[layer].contains(member)
                && !self.vram.sets[layer].is_loaned(member)
            {
                self.vram.sets[layer].lend(member);
            }
            if self.upload(layer, expert, Want::Demand, false)? {
                self.stats.promotions += 1;
                if let Some(hybrid) = self.hybrid.as_mut() {
                    hybrid.in_flight[device] += 1;
                    hybrid.promoting.insert((layer, expert));
                }
            }
        }
        Ok(())
    }

    /// Whether a promotion of `expert` of `layer` is on its way: its table entry is written
    /// only once its bytes have landed.
    pub(super) fn promotion_on_its_way(&self, layer: usize, expert: u32) -> bool {
        self.hybrid.as_ref().is_some_and(|h| h.promoting.contains(&(layer, expert)))
    }

    /// Whether the running step claimed `expert` of `layer` for the CPU and is still at the
    /// layer: then no slot and no record in RAM may name it (`kernels/expert_layout.cuh`).
    pub(super) fn claimed_in_step(&self, layer: usize, expert: u32) -> bool {
        self.phase[layer] == Phase::Open
            && self.hybrid.as_ref().is_some_and(|h| h.claimed.contains(&(layer, expert)))
    }

    /// A step begins: nothing is claimed.
    pub(super) fn cpu_begin_step(&mut self) {
        if let Some(hybrid) = self.hybrid.as_mut() {
            hybrid.claimed.clear();
            hybrid.step_uploads.fill(0);
        }
    }

    /// The running step has ended after `step_ms`: its time and the uploads
    /// it waited for go into the means the room for promotions is taken from.
    pub(super) fn cpu_end_step(&mut self, step_ms: Option<f64>) {
        if let Some(hybrid) = self.hybrid.as_mut()
            && let Some(ms) = step_ms
        {
            hybrid.step_time.add(ms / 1e3);
            for (mean, uploads) in hybrid.demand_uploads.iter_mut().zip(&hybrid.step_uploads) {
                mean.add(f64::from(*uploads));
            }
        }
    }

    /// Whether `layer` of the running step waits for the host's sums.
    pub(super) fn cpu_is_open(&self, layer: usize) -> bool {
        self.hybrid.as_ref().is_some_and(|h| h.open.iter().any(|c| c.layer == layer))
    }

    /// Experts of the running step whose sums the CPU is computing.
    pub(super) fn cpu_waiting(&self) -> usize {
        self.hybrid.as_ref().map_or(0, |h| h.open.iter().flat_map(|c| &c.held).map(Vec::len).sum())
    }

    /// The CPU's open jobs and promotions, when it has any ([`ExpertStore::ram_held_by`]).
    pub(super) fn cpu_busy(&self) -> Option<(usize, usize)> {
        let h = self.hybrid.as_ref()?;
        (!h.open.is_empty() || !h.promoting.is_empty()).then_some((h.open.len(), h.promoting.len()))
    }

    /// Whether the CPU half has nothing open.
    pub(super) fn cpu_is_settled(&self) -> bool {
        self.hybrid.as_ref().is_none_or(|h| h.open.is_empty() && h.promoting.is_empty())
    }

    /// Starts the upload of an expert into a VRAM slot, if RAM holds it and
    /// a slot can be had now; returns whether it did. With `entry` the table
    /// entry follows the bytes at once (an upload a step waits for);
    /// without, it is written later, by [`ExpertStore::poll`] (a promotion).
    pub(super) fn upload(
        &mut self,
        layer: usize,
        expert: u32,
        want: Want,
        entry: bool,
    ) -> Result<bool, StoreError> {
        // Asked here and not by the caller alone: of several promotions that
        // were chosen together, the first may have copied its victim down
        // into the RAM slot of the second.
        if !self.ram.sets[layer].contains(expert) {
            return Ok(false);
        }
        let evicts = self.vram.sets[layer].n_free() == 0;
        if evicts && !self.can_evict(layer) || !self.stages_free(layer, Some(expert), evicts) {
            return Ok(false);
        }
        let Start::Slot(swap) =
            self.vram.sets[layer].start_read(expert, want, self.step, self.heat.layer(layer))
        else {
            return Ok(false);
        };
        let g = self.layers[layer];
        let slot = self.vram.slot(layer, swap.slot);
        // The RAM copy stays where it is until the device has read it.
        self.ram.sets[layer].hold(expert);
        if let Some(evicted) = swap.evict {
            self.evict_vram(layer, evicted, slot)?;
        }
        let Some(ram_slot) = self.ram.sets[layer].slot(expert) else {
            return Err(StoreError::Plan("a held expert left the RAM tier".into()));
        };
        self.send(layer, ram_slot, (g.device_pool, slot))?;
        self.stats.upload_bytes += g.expert_bytes();
        if entry {
            self.devices[g.device].set_entry(layer, expert, slot as i32)?;
        }
        let mark = self.devices[g.device].mark(false)?;
        let op = if entry {
            if self.in_step
                && let Some(hybrid) = self.hybrid.as_mut()
            {
                hybrid.step_uploads[g.device] += 1;
            }
            DeviceOp::Upload { layer, swap }
        } else {
            DeviceOp::Promotion { layer, swap }
        };
        self.device_ops[g.device][0].push_back((mark, op));
        self.upload_queued(g.device);
        self.stats.uploads += 1;
        Ok(true)
    }
}

/// One layer's candidates for VRAM and its members, paired as
/// [`ExpertStore::promote_hot`] pairs them: the hottest candidate first (the lower expert
/// at equal heat) against the coldest member left (the higher expert at equal heat).
///
/// Sorting both lists of every layer took half a millisecond a step over Flash-Next's 96
/// layers of two devices (14 000 members), between two steps, while both devices waited,
/// and most layers of most steps change nothing. The members are first only looked at for
/// the coldest of them ([`Pairs::seen`]); a layer where no outsider can take a free slot
/// and no candidate beats that member is passed over ([`Pairs::idle`]); the others collect
/// their members and take the pairs from heaps, only as far as the pairing goes.
#[derive(Debug, Default)]
struct Pairs {
    /// (heat order, the expert's complement, on loan): the greatest is the hottest.
    candidates: Vec<(u32, u32, bool)>,
    /// (the heat order's complement, expert): the greatest is the coldest.
    members: Vec<(u32, u32)>,
    /// The coldest member seen, as in `members`.
    coldest: Option<(u32, u32)>,
}

impl Pairs {
    fn clear(&mut self) {
        self.candidates.clear();
        self.members.clear();
        self.coldest = None;
    }

    /// A member on loan (`loaned`) or an expert outside VRAM that may take a slot.
    fn candidate(&mut self, heat: f32, expert: u32, loaned: bool) {
        self.candidates.push((heat_order(heat), !expert, loaned));
    }

    /// A member that may give its slot up, looked at for the coldest only.
    fn seen(&mut self, heat: f32, expert: u32) {
        self.coldest = self.coldest.max(Some((!heat_order(heat), expert)));
    }

    /// A member that may give its slot up, for [`Pairs::pair`].
    fn member(&mut self, heat: f32, expert: u32) {
        self.members.push((!heat_order(heat), expert));
    }

    /// Whether the pairing would take nothing with `free` empty slots: no outsider can
    /// take one, and no candidate beats the coldest member [`Pairs::seen`] by `rule`.
    /// Every candidate in turn is then passed over or ends it.
    fn idle(&self, rule: &SwapRule, free: usize) -> bool {
        let outsider = free > 0 && self.candidates.iter().any(|c| !c.2);
        let swaps = self.coldest.is_some_and(|(not_order, _)| {
            let cold = heat_of(!not_order);
            self.candidates.iter().any(|c| rule.beats(heat_of(c.0), cold))
        });
        !outsider && !swaps
    }

    /// Takes the pairs: `take(heat, expert, on loan, the member that leaves and its heat)`
    /// for an outsider that takes one of the `free` slots (no member leaves) and for a
    /// candidate that beats the coldest member left by `rule`. The first candidate that
    /// does neither ends it, unless free slots are left for an outsider after it.
    fn pair(
        &mut self,
        rule: &SwapRule,
        mut free: usize,
        mut take: impl FnMut(f32, u32, bool, Option<(u32, f32)>),
    ) {
        let mut candidates = BinaryHeap::from(std::mem::take(&mut self.candidates));
        let mut members = BinaryHeap::from(std::mem::take(&mut self.members));
        while let Some((order, not_expert, loaned)) = candidates.pop() {
            let (h, expert) = (heat_of(order), !not_expert);
            if !loaned && free > 0 {
                // Free slots go to the hottest outsiders as they are.
                free -= 1;
                take(h, expert, false, None);
                continue;
            }
            match members.peek() {
                Some(&(not_order, member)) if rule.beats(h, heat_of(!not_order)) => {
                    members.pop();
                    take(h, expert, loaned, Some((member, heat_of(!not_order))));
                }
                // Colder candidates beat nobody either; outsiders may still
                // have free slots.
                _ if free > 0 => continue,
                _ => break,
            }
        }
        // The buffers serve the next layer.
        (self.candidates, self.members) = (candidates.into_vec(), members.into_vec());
    }
}

/// A heat as an integer in the order of [`f32::total_cmp`].
fn heat_order(heat: f32) -> u32 {
    let bits = heat.to_bits() as i32;
    ((bits ^ (((bits >> 31) as u32) >> 1) as i32) as u32) ^ 0x8000_0000
}

/// The heat of [`heat_order`]'s integer.
fn heat_of(order: u32) -> f32 {
    let bits = (order ^ 0x8000_0000) as i32;
    f32::from_bits((bits ^ (((bits >> 31) as u32) >> 1) as i32) as u32)
}

impl Hybrid {
    /// [`ExpertStore::upload_time`].
    fn upload_time(&self, device: usize) -> Option<f64> {
        self.model.upload_time(device, self.expert_bytes[device])
    }

    /// The promotions that may be on the link of `device` at once: as many
    /// uploads as the link does in the time of a step beside the uploads a
    /// step waits for, by the measured times of a step and of an upload, and
    /// at least one. One while either was never measured.
    fn promotion_room(&self, device: usize) -> usize {
        let (Some(upload), Some(step)) = (self.upload_time(device), self.step_time.get()) else {
            return 1;
        };
        let demand = self.demand_uploads[device].get().unwrap_or(0.0);
        let idle = step - demand * upload;
        if upload <= 0.0 || idle <= upload {
            return 1;
        }
        (idle / upload) as usize
    }
}

/// Makes the job of `experts` for an open layer and hands it to the pool.
fn start_job(
    hybrid: &Hybrid,
    claims: &Claims,
    experts: &[CpuExpert],
) -> Result<Arc<LayerJob>, StoreError> {
    let shape = &hybrid.shapes[claims.layer];
    // SAFETY: the matrices are whole experts of the layer's shape in the RAM
    // tier (the store read or copied them there), and the store holds each
    // of them in its slot until the job has run (`poll_cpu`).
    let job = unsafe {
        LayerJob::new(hybrid.pool.features(), shape, claims.n_rows, &claims.act, experts)
    }
    .map_err(|e| StoreError::Plan(e.to_string()))?;
    let job = Arc::new(job);
    hybrid.pool.submit(Arc::clone(&job));
    Ok(job)
}

/// Bytes of a matrix of `ty` for a job that is only timed: they vary, so that
/// the codebook lookups do, and every byte is below 0x40, which keeps every
/// scale (an f16 wherever it lies) small and finite. The bytes that hold the
/// exponent of a float, or of a block of MXFP4, are set so that no weight is
/// subnormal or near it: the products with such weights are subnormal, which
/// a CPU computes many times slower, and no real weight is.
pub(super) fn timing_bytes(ty: GgmlType, len: usize, seed: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> =
        (0..len).map(|i| ((i * 31 + seed * 17) ^ (i >> 7)) as u8 & 0x3f).collect();
    // The width of a value or block, and where in it the exponent is: 0x38 to
    // 0x3f there is 2^-15 to 2^0 for the float types, 0x78 to 0x7b a block
    // scale of 2^-7 to 2^-4 for MXFP4.
    let (width, at, exponent, mask) = match ty {
        GgmlType::F32 => (4, 3, 0x38, 0x07),
        GgmlType::F16 | GgmlType::BF16 => (2, 1, 0x38, 0x07),
        GgmlType::MXFP4 => (ty.block_bytes() as usize, 0, 0x78, 0x03),
        _ => return bytes,
    };
    for value in bytes.chunks_exact_mut(width) {
        value[at] = exponent | (value[at] & mask);
    }
    bytes
}

/// Times jobs of every pair of types the model's experts have, of 1, 2, 4
/// and 8 pairs, on the pool: the cost model's first numbers. The bytes are
/// arbitrary (the time of a kernel does not depend on them) with finite
/// scales.
fn calibrate(
    pool: &CpuPool,
    shapes: &[ExpertShape],
    model: &mut CostModel,
) -> Result<(), StoreError> {
    let mut seen: Vec<ExpertTypes> = Vec::new();
    for shape in shapes {
        let types = (shape.gate_ty, shape.down_ty);
        if seen.contains(&types) {
            continue;
        }
        seen.push(types);
        let plan = |what: &str| StoreError::Plan(format!("calibration: {what}"));
        let gate_bytes = shape.pair_bytes().ok_or_else(|| plan("gate size"))? as usize;
        let down_bytes = shape.down_bytes().ok_or_else(|| plan("down size"))? as usize;
        // Several experts, so that a job reads memory the last one did not
        // leave in the cache: 8 experts are 9 to 12 MB in the types of the
        // model the kernels were written for.
        let experts: Vec<[Vec<u8>; 3]> = (0..8)
            .map(|e| {
                [
                    timing_bytes(shape.gate_ty, gate_bytes, e),
                    timing_bytes(shape.gate_ty, gate_bytes, e + 8),
                    timing_bytes(shape.down_ty, down_bytes, e + 16),
                ]
            })
            .collect();
        let n_in = shape.n_embd as usize;
        for rows in [1usize, 2, 4, 8] {
            let x: Vec<f32> =
                (0..rows * n_in).map(|i| ((i * 37 % 255) as f32 - 127.0) / 64.0).collect();
            let act = super::cpu::quantize_activations(&x, n_in);
            for round in 0..6 {
                let m = &experts[(round + rows) % experts.len()];
                let expert = CpuExpert {
                    gate: m[0].as_ptr(),
                    up: m[1].as_ptr(),
                    down: m[2].as_ptr(),
                    rows: (1u32 << rows) - 1,
                    weight: [0.1; MAX_ROWS],
                    factors: [1.0; 3],
                };
                // SAFETY: the matrices have the sizes of the shape and
                // outlive the job, which is waited for below.
                let job = unsafe { LayerJob::new(pool.features(), shape, rows, &act, &[expert]) }
                    .map_err(|e| StoreError::Plan(e.to_string()))?;
                let job = Arc::new(job);
                pool.submit(Arc::clone(&job));
                let start = Instant::now();
                while !job.is_done() {
                    if start.elapsed() > Duration::from_secs(30) {
                        return Err(plan("the workers do not finish a job"));
                    }
                    std::hint::spin_loop();
                }
                // The first rounds wake the workers and warm the tables.
                if let (true, Some(time)) = (round >= 2, job.elapsed()) {
                    model.record_job(types, rows, time);
                }
            }
        }
        if RowsJob::takes(pool.features(), shape) {
            calibrate_wide(pool, shape, &experts, model)?;
        }
    }
    Ok(())
}

/// Times jobs of many rows ([`RowsJob`]) of experts with few rows and with many, from which
/// the cost model has a price for an expert and one for a pair.
fn calibrate_wide(
    pool: &CpuPool,
    shape: &ExpertShape,
    experts: &[[Vec<u8>; 3]],
    model: &mut CostModel,
) -> Result<(), StoreError> {
    let plan = |what: String| StoreError::Plan(format!("calibration: {what}"));
    let n_in = shape.n_embd as usize;
    let n_rows = 64;
    let x: Vec<f32> = (0..n_rows * n_in).map(|i| ((i * 37 % 255) as f32 - 127.0) / 64.0).collect();
    let act = super::cpu::quantize_activations(&x, n_in);
    // The matrices take turns, so that each is read from memory again.
    let tasks = 4 * pool.workers().max(1);
    for rows in [1u32, 32] {
        let rows: Vec<(u32, f32)> = (0..rows).map(|row| (row, 0.1)).collect();
        let list: Vec<WideExpert<'_>> = (0..tasks)
            .map(|i| &experts[i % experts.len()])
            .map(|m| WideExpert {
                gate: m[0].as_ptr(),
                up: m[1].as_ptr(),
                down: m[2].as_ptr(),
                rows: &rows,
                factors: [1.0; 3],
            })
            .collect();
        for round in 0..3 {
            // SAFETY: the matrices have the sizes of the shape; they and the activations outlive
            // the job, which is waited for below.
            let job = unsafe {
                RowsJob::new(pool.features(), shape, n_rows, &act, &list, pool.workers())
            };
            let job = Arc::new(job.map_err(|e| plan(e.to_string()))?);
            pool.submit_rows(Arc::clone(&job));
            let ended = loop {
                if let Some(ended) = job.ended() {
                    break ended;
                }
                if job.created().elapsed() > Duration::from_secs(30) {
                    return Err(plan("the workers do not finish a job".into()));
                }
                std::hint::spin_loop();
            };
            if round > 0 {
                let types = (shape.gate_ty, shape.down_ty);
                let time = ended.saturating_duration_since(job.created());
                model.record_wide(types, tasks, tasks * rows.len(), time);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The types of a layer whose jobs the test models are timed for.
    const FAST: ExpertTypes = (GgmlType::IQ2_S, GgmlType::Q2_0);
    /// Their device and the bytes of an expert.
    const LINK: (usize, u64) = (0, 1 << 20);

    fn model(cpu_per_pair: f64, upload: f64) -> CostModel {
        let mut model = CostModel::new(1);
        for pairs in [1, 2, 4, 8, 16, 32] {
            model.record_job(FAST, pairs, Duration::from_secs_f64(cpu_per_pair * pairs as f64));
        }
        model.record_upload(0, LINK.1, Duration::from_secs_f64(upload));
        model
    }

    fn miss(pairs: u32, heat: f32) -> Miss {
        Miss { pairs, heat, cpu_only: false, staged: false }
    }

    #[test]
    fn the_split_ends_soonest() {
        // 100 us per pair on the CPU, 150 us per upload.
        let m = model(100e-6, 150e-6);
        // One expert, one row: the CPU is sooner.
        assert_eq!(m.split(FAST, LINK, &[miss(1, 1.0)], 0), vec![true]);
        // One expert that eight rows use: one upload beats 800 us of CPU.
        assert_eq!(m.split(FAST, LINK, &[miss(8, 1.0)], 0), vec![false]);
        // Six experts of one row: all on the CPU end at 600 us; with the
        // two hottest uploaded the link ends at 300 and the CPU at 400; a
        // third upload would end at 450.
        let six: Vec<Miss> = (0..6).map(|i| miss(1, i as f32)).collect();
        assert_eq!(m.split(FAST, LINK, &six, 0), vec![true, true, true, true, false, false]);
        // With four uploads queued on the link, the CPU takes them all.
        assert_eq!(m.split(FAST, LINK, &six, 4), vec![true; 6]);
        // The expert with the most rows goes up first.
        let mixed = [miss(1, 9.0), miss(4, 1.0), miss(1, 1.0)];
        assert_eq!(m.split(FAST, LINK, &mixed, 0), vec![true, false, true]);
    }

    /// The CPU's part of a wide step costs so much for an expert and so much for a row of it: two
    /// jobs of other shares tell both, and the split then gives it the experts few rows picked
    /// though all rows together would keep it longer.
    #[test]
    fn a_wide_step_is_priced_by_its_experts_and_their_rows() {
        let mut m = model(100e-6, 500e-6);
        // Before any was timed: as many jobs of one pair.
        assert_eq!(m.wide_time(FAST, 10, 200), Some(200.0 * 100e-6));
        let time =
            |experts: f64, pairs: f64| Duration::from_secs_f64(50e-6 * experts + 4e-6 * pairs);
        m.record_wide(FAST, 100, 100, time(100.0, 100.0));
        // One share of pairs says one price for them.
        assert!((m.wide_time(FAST, 7, 100).unwrap() - 5.4e-3).abs() < 1e-6);
        m.record_wide(FAST, 100, 3200, time(100.0, 3200.0));
        m.record_wide(FAST, 40, 3000, time(40.0, 3000.0));
        for (experts, pairs) in [(1, 1), (300, 9000), (10, 5000)] {
            let want = time(experts as f64, pairs as f64).as_secs_f64();
            assert!((m.wide_time(FAST, experts, pairs).unwrap() / want - 1.0).abs() < 1e-3);
        }
        // Ten experts of 1000 rows (4050 us each) and ninety of ten (90 us each): the wide ones go up in
        // 5 ms, and the CPU has the others in 8.1; one more upload would end sooner still.
        let misses: Vec<Miss> =
            (0..100).map(|i| miss(if i < 10 { 1000 } else { 10 }, 1.0)).collect();
        let split = m.split_by(|n, pairs| m.wide_time(FAST, n, pairs), LINK, &misses, 0);
        assert!(split[..10].iter().all(|cpu| !cpu));
        let uploads = split.iter().filter(|cpu| !**cpu).count();
        assert_eq!(uploads, 15, "500 us each against 90 us less for the CPU");
        // No sample may make a price fall below zero.
        let mut fit = WideFit::default();
        fit.add(1.0, 100.0, 1.0);
        fit.add(50.0, 100.0, 0.5);
        let (expert, pair) = fit.price().unwrap();
        assert!(expert >= 0.0 && pair > 0.0);
    }

    #[test]
    fn an_upload_is_priced_by_the_bytes_of_its_experts() {
        // 150 us for an expert of 1 MiB: one of a layer of half that size takes 75.
        let mut m = model(100e-6, 150e-6);
        let near = |t: Option<f64>, want: f64| t.is_some_and(|t| (t - want).abs() < 1e-9);
        assert!(near(m.upload_time(0, 1 << 20), 150e-6));
        assert!(near(m.upload_time(0, 1 << 19), 75e-6));
        assert_eq!(m.split(FAST, (0, 1 << 20), &[miss(1, 1.0)], 0), vec![true]);
        assert_eq!(m.split(FAST, (0, 1 << 19), &[miss(1, 1.0)], 0), vec![false]);
        // Uploads of either size teach the same price.
        m.record_upload(0, 1 << 19, Duration::from_micros(75));
        assert!(near(m.upload_time(0, 1 << 20), 150e-6));
        // An upload of nothing teaches nothing.
        m.record_upload(0, 0, Duration::from_secs(1));
        assert!(near(m.upload_time(0, 1 << 20), 150e-6));
    }

    /// #568: an expert in ordinary memory costs the host's copy into staging before its upload.
    #[test]
    fn an_upload_from_ordinary_memory_costs_the_copy_into_staging_too() {
        // 100 us per pair on the CPU, 150 us per upload: two rows are sooner uploaded.
        let mut m = model(100e-6, 150e-6);
        let staged = Miss { staged: true, ..miss(2, 1.0) };
        assert_eq!(m.split(FAST, LINK, &[staged], 0), vec![false], "no copy was timed");
        m.record_copy(LINK.1, Duration::from_micros(100));
        assert_eq!(m.split(FAST, LINK, &[staged], 0), vec![true]);
        // Four rows are worth both, and one the device reaches is as before.
        assert_eq!(m.split(FAST, LINK, &[Miss { pairs: 4, ..staged }], 0), vec![false]);
        assert_eq!(m.split(FAST, LINK, &[miss(2, 1.0)], 0), vec![false]);
    }

    #[test]
    fn an_expert_on_its_way_stays_with_the_cpu() {
        let m = model(100e-6, 10e-6);
        let mut misses = vec![miss(4, 1.0), miss(4, 1.0)];
        misses[0].cpu_only = true;
        assert_eq!(m.split(FAST, LINK, &misses, 0), vec![true, false]);
    }

    #[test]
    fn a_side_that_was_never_timed_is_tried() {
        let mut m = CostModel::new(1);
        m.record_job(FAST, 1, Duration::from_micros(100));
        // No upload was timed: one expert goes up.
        assert_eq!(m.split(FAST, LINK, &[miss(1, 1.0), miss(1, 2.0)], 0), vec![true, false]);
        // No job of this type was timed: the CPU gets one expert.
        m.record_upload(0, LINK.1, Duration::from_micros(200));
        assert_eq!(
            m.split((GgmlType::IQ1_M, GgmlType::Q2_0), LINK, &[miss(2, 1.0), miss(1, 1.0)], 0),
            vec![false, true]
        );
    }

    #[test]
    fn every_pair_of_types_is_timed_by_itself() {
        // A layer whose jobs take 100 us a pair, and layers that differ from it in the
        // type of gate and up or in the type of down, whose jobs take 50 times that.
        let mut m = model(100e-6, 150e-6);
        let slow_gate = (GgmlType::Q4_K, GgmlType::Q2_0);
        let slow_down = (GgmlType::IQ2_S, GgmlType::Q6_K);
        for types in [slow_gate, slow_down] {
            // Never timed: the CPU gets one expert, which times it.
            assert_eq!(m.job_time(types, 1), None);
            assert_eq!(m.split(types, LINK, &[miss(1, 1.0), miss(1, 2.0)], 0), vec![true, false]);
            for pairs in [1, 2, 4, 8] {
                m.record_job(types, pairs, Duration::from_secs_f64(5e-3 * pairs as f64));
            }
        }
        // What the first layer's jobs take is what it was.
        assert_eq!(m.split(FAST, LINK, &[miss(1, 1.0)], 0), vec![true]);
        let near = |t: Option<f64>, want: f64| t.is_some_and(|t| (t - want).abs() < 1e-9);
        assert!(near(m.job_time(FAST, 1), 100e-6));
        for types in [slow_gate, slow_down] {
            assert!(near(m.job_time(types, 2), 10e-3));
            // An upload of 150 us is sooner than 5 ms of CPU, for one expert and for
            // six, also behind 20 uploads that are queued.
            assert_eq!(m.split(types, LINK, &[miss(1, 1.0)], 0), vec![false]);
            assert_eq!(m.split(types, LINK, &[miss(1, 1.0); 6], 20), vec![false; 6]);
        }
        // An expert that cannot be uploaded now is the CPU's whatever it costs.
        let held = Miss { pairs: 1, heat: 1.0, cpu_only: true, staged: false };
        assert_eq!(m.split(slow_gate, LINK, &[held, miss(1, 1.0)], 0), vec![true, false]);
    }

    #[test]
    fn job_times_come_from_the_nearest_size() {
        let mut m = CostModel::new(1);
        assert_eq!(m.job_time(FAST, 3), None);
        m.record_job(FAST, 1, Duration::from_micros(200));
        m.record_job(FAST, 8, Duration::from_micros(800));
        let near = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-9);
        assert!(near(m.job_time(FAST, 1), 200e-6));
        assert!(near(m.job_time(FAST, 2), 400e-6));
        assert!(near(m.job_time(FAST, 6), 600e-6));
        assert!(near(m.job_time(FAST, 40), 4000e-6));
        assert_eq!(m.job_time(FAST, 0), Some(0.0));
    }

    /// What the pairing took: heat, expert, on loan, the member that leaves and its heat.
    type Taken = (f32, u32, bool, Option<(u32, f32)>);

    /// The pairing of `promote_hot` before the heaps: both lists sorted whole.
    fn pair_sorted(
        rule: &SwapRule,
        mut free: usize,
        mut candidates: Vec<(f32, u32, bool)>,
        mut members: Vec<(f32, u32)>,
    ) -> Vec<Taken> {
        let mut taken = Vec::new();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        members.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
        let mut colder = members.iter();
        for (h, expert, loaned) in candidates {
            if !loaned && free > 0 {
                free -= 1;
                taken.push((h, expert, false, None));
                continue;
            }
            match colder.as_slice().first() {
                Some(&(cold, member)) if rule.beats(h, cold) => {
                    colder.next();
                    taken.push((h, expert, loaned, Some((member, cold))));
                }
                _ if free > 0 => continue,
                _ => break,
            }
        }
        taken
    }

    #[test]
    fn the_heaps_pair_as_sorting_both_lists_did() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for &h in &[0.0f32, -0.0, 1.0, 1.5, 2.25, 1e-30, 3.0e7, -2.0, f32::INFINITY] {
            assert_eq!(heat_of(heat_order(h)).to_bits(), h.to_bits());
        }
        let rule = SwapRule::default();
        let mut pairs = Pairs::default();
        let mut passed_over = 0;
        for round in 0..2000 {
            // Few distinct heats, so that ties decide by the expert.
            let heats = [0.0f32, 0.5, 1.0, 2.0, 2.5, 4.0, 9.0, 30.0];
            let mut experts: Vec<u32> = (0..64).collect();
            let mut candidates = Vec::new();
            let mut members = Vec::new();
            for _ in 0..next(40) {
                let expert = experts.swap_remove(next(experts.len() as u64) as usize);
                candidates.push((heats[next(8) as usize], expert, next(3) == 0));
            }
            for _ in 0..next(20) {
                let expert = experts.swap_remove(next(experts.len() as u64) as usize);
                members.push((heats[next(8) as usize], expert));
            }
            let free = next(4) as usize;
            pairs.clear();
            for &(h, expert, loaned) in &candidates {
                pairs.candidate(h, expert, loaned);
            }
            for &(h, expert) in &members {
                pairs.seen(h, expert);
            }
            // A layer the pairing passes over takes nothing either way.
            let mut taken = Vec::new();
            passed_over += usize::from(pairs.idle(&rule, free));
            if !pairs.idle(&rule, free) {
                for &(h, expert) in &members {
                    pairs.member(h, expert);
                }
                pairs.pair(&rule, free, |h, expert, loaned, leaves| {
                    taken.push((h, expert, loaned, leaves));
                });
            }
            assert_eq!(taken, pair_sorted(&rule, free, candidates, members), "round {round}");
        }
        // Both ways were taken often.
        assert!((50..1950).contains(&passed_over), "{passed_over} of 2000 passed over");
    }
}
