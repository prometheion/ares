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

use super::cpu::{CpuExpert, CpuPool, LayerJob, MAX_ROWS, act_bytes};
use super::mean::Mean;
use super::{
    DeviceOp, ExpertStore, Phase, READ_MS_GUESS, SlotDevice, Source, StoreError, WAITED_CPU,
    WAITED_FILE, Wait, Wanted, classify_miss,
};

mod decode;
mod wide;

pub use decode::{RowCpu, RowRouting};
pub use wide::{WideCpu, WidePick};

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
}

/// What the split between CPU and link is decided from: measured times only.
#[derive(Clone, Debug)]
pub struct CostModel {
    /// Seconds per (expert, row) pair of a CPU job, by the types of the
    /// layer's experts and by size class, from the creation of the job to its
    /// last task. An entry per pair of types that was timed.
    cpu: Vec<(ExpertTypes, [Mean; SIZES])>,
    /// Seconds per pair of the CPU's part of a layer of a wide step, by the
    /// types of the layer's experts: from the creation of its first job to
    /// the end of its last (`hybrid/wide.rs`).
    wide: Vec<(ExpertTypes, Mean)>,
    /// Seconds one expert takes on a device's upload stream.
    upload: Vec<Mean>,
}

impl CostModel {
    pub(super) fn new(devices: usize) -> Self {
        Self { cpu: Vec::new(), wide: Vec::new(), upload: vec![Mean::default(); devices] }
    }

    /// The CPU's part of a layer of a wide step, `pairs` pairs of a layer
    /// whose experts have the types `types`, took `time`.
    pub fn record_wide(&mut self, types: ExpertTypes, pairs: usize, time: Duration) {
        if pairs == 0 {
            return;
        }
        let at = self.wide.iter().position(|(t, _)| *t == types).unwrap_or_else(|| {
            self.wide.push((types, Mean::default()));
            self.wide.len() - 1
        });
        self.wide[at].1.add(time.as_secs_f64() / pairs as f64);
    }

    /// The expected time of the CPU's part of a layer of a wide step of
    /// `pairs` pairs. Before one was timed: as long as that many jobs of one
    /// pair each, the dearest pairs the CPU has; `None` before those were.
    pub fn wide_time(&self, types: ExpertTypes, pairs: usize) -> Option<f64> {
        let per_pair = match self.wide.iter().find(|(t, _)| *t == types) {
            Some((_, mean)) => mean.get(),
            None => None,
        };
        match per_pair {
            Some(per_pair) => Some(per_pair * pairs as f64),
            None => Some(self.job_time(types, 1)? * pairs as f64),
        }
    }

    /// A CPU job of `pairs` pairs of a layer whose experts have the types
    /// `types` took `time`.
    pub fn record_job(&mut self, types: ExpertTypes, pairs: usize, time: Duration) {
        self.record_job_at(types, size_class(pairs), pairs, time);
    }

    fn record_job_at(&mut self, types: ExpertTypes, class: usize, pairs: usize, time: Duration) {
        if pairs == 0 {
            return;
        }
        let at = self.cpu.iter().position(|(t, _)| *t == types).unwrap_or_else(|| {
            self.cpu.push((types, [Mean::default(); SIZES]));
            self.cpu.len() - 1
        });
        self.cpu[at].1[class].add(time.as_secs_f64() / pairs as f64);
    }

    /// A CPU job of a decode row's `experts` experts, each with one pair,
    /// took `time`: theirs is the time of one pair of one expert per expert,
    /// because experts share no decoded weights, unlike rows of one expert.
    pub fn record_decode_job(&mut self, types: ExpertTypes, experts: usize, time: Duration) {
        self.record_job_at(types, 0, experts, time);
    }

    /// One expert took `time` on the upload stream of `device`.
    pub fn record_upload(&mut self, device: usize, time: Duration) {
        self.upload[device].add(time.as_secs_f64());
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

    /// The expected time of a decode row's CPU job over `experts` experts,
    /// each with one pair: each expert pays the one-pair time (`job_time` of
    /// one pair) because its weights are decoded for itself.
    pub fn row_job_time(&self, types: ExpertTypes, experts: usize) -> Option<f64> {
        if experts == 0 {
            return Some(0.0);
        }
        Some(self.job_time(types, 1)? * experts as f64)
    }

    /// The expected time of one upload on `device`; `None` before any was timed.
    pub fn upload_time(&self, device: usize) -> Option<f64> {
        self.upload[device].get()
    }

    /// The expected time of `uploads` uploads on `device`; `None` before any
    /// upload was timed.
    pub fn link_time(&self, device: usize, uploads: usize) -> Option<f64> {
        if uploads == 0 {
            return Some(0.0);
        }
        Some(self.upload_time(device)? * uploads as f64)
    }

    /// The pairs of types whose jobs were timed, in the order they were first
    /// timed.
    pub fn timed_types(&self) -> Vec<ExpertTypes> {
        self.cpu.iter().map(|(types, _)| *types).collect()
    }

    /// Divides the experts a layer misses between the CPU (`true`) and the
    /// link (`false`): the split for which the later of the CPU's job and
    /// the last upload ends soonest. `queued` uploads are ahead on the link.
    ///
    /// Uploads go to the experts with the most rows first (an upload costs
    /// the same however many rows use the expert, a CPU job costs per row),
    /// then to the hottest. With equal ends the CPU takes more: its work
    /// leaves the tiers and the link as they are. A side that was never
    /// timed is tried, one expert at a time, so that it gets timed.
    pub fn split(
        &self,
        types: ExpertTypes,
        device: usize,
        misses: &[Miss],
        queued: usize,
    ) -> Vec<bool> {
        self.split_by(|pairs| self.job_time(types, pairs), device, misses, queued)
    }

    /// [`CostModel::split`] for a decode row's misses, where every miss is one
    /// pair of a different expert: the CPU's time is one one-pair time per
    /// expert ([`CostModel::row_job_time`]).
    pub fn split_row(
        &self,
        types: ExpertTypes,
        device: usize,
        misses: &[Miss],
        queued: usize,
    ) -> Vec<bool> {
        self.split_by(|pairs| self.row_job_time(types, pairs), device, misses, queued)
    }

    /// [`CostModel::split`] with the CPU's time for a number of pairs given
    /// by `cpu_time` (`None`: never timed).
    pub fn split_by(
        &self,
        cpu_time: impl Fn(usize) -> Option<f64>,
        device: usize,
        misses: &[Miss],
        queued: usize,
    ) -> Vec<bool> {
        let mut on_cpu = vec![true; misses.len()];
        let mut order: Vec<usize> = (0..misses.len()).filter(|i| !misses[*i].cpu_only).collect();
        order.sort_by(|a, b| {
            let (a, b) = (&misses[*a], &misses[*b]);
            b.pairs.cmp(&a.pairs).then(b.heat.total_cmp(&a.heat))
        });
        let pairs = |on_cpu: &[bool]| -> usize {
            misses.iter().zip(on_cpu).filter(|(_, c)| **c).map(|(m, _)| m.pairs as usize).sum()
        };
        let Some(upload) = self.upload_time(device) else {
            // Never timed: one upload tells.
            if let Some(first) = order.first() {
                on_cpu[*first] = false;
            }
            return on_cpu;
        };
        if cpu_time(1).is_none() {
            // The CPU was never timed for these types: it gets one expert, the
            // one that costs it least, and the link the rest.
            let cheapest = order.last().copied();
            for i in &order {
                on_cpu[*i] = Some(*i) == cheapest;
            }
            return on_cpu;
        }
        let end = |on_cpu: &[bool], uploads: usize| -> f64 {
            let cpu = cpu_time(pairs(on_cpu)).unwrap_or(0.0);
            let link = (queued + uploads) as f64 * upload;
            cpu.max(link)
        };
        let mut best = (end(&on_cpu, 0), 0);
        let mut trial = on_cpu.clone();
        for (n, i) in order.iter().enumerate() {
            trial[*i] = false;
            let t = end(&trial, n + 1);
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
    serve: Serve,
    /// Whether hot experts of the RAM tier move into VRAM between steps
    /// ([`ExpertStore::promote_hot`]).
    pub(super) promote: bool,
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
    /// Per device: when its upload stream last finished an expert, and how
    /// many it has not finished.
    last_upload: Vec<Instant>,
    pub(super) queued_uploads: Vec<usize>,
    step_time: Mean,
    step_uploads: Vec<u32>,
    demand_uploads: Vec<Mean>,
    /// Sums of the open layer being delivered, kept to reuse the memory.
    sums: Vec<f32>,
    /// Decode-row splits waiting for their CPU or link side: the watch slots
    /// and those free to use again.
    split_watches: Vec<Option<SplitWatch>>,
    split_free: Vec<usize>,
}

/// What a decode row's split still waits to measure: its link half's time
/// from the record's arrival, and whether a CPU job will report its half.
#[derive(Debug)]
struct SplitWatch {
    link_ms: Option<f64>,
    cpu_expected: bool,
}

impl<D: SlotDevice> ExpertStore<D> {
    /// Gives the store its CPU half: `pool` computes, `shapes[layer]` is the
    /// shape of each layer's experts, and misses are served as `serve` says.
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
        serve: Serve,
    ) -> Result<(), StoreError> {
        if shapes.len() != self.layers.len() {
            return Err(StoreError::Plan(format!(
                "{} expert shapes for {} layers",
                shapes.len(),
                self.layers.len()
            )));
        }
        let mut model = CostModel::new(self.devices.len());
        calibrate(&pool, &shapes, &mut model)?;
        self.hybrid = Some(Hybrid {
            pool,
            shapes,
            serve,
            promote: true,
            rule: SwapRule::default(),
            model,
            open: Vec::new(),
            promoting: HashSet::new(),
            landed: Vec::new(),
            claimed: HashSet::new(),
            in_flight: vec![0; self.devices.len()],
            last_upload: vec![Instant::now(); self.devices.len()],
            queued_uploads: vec![0; self.devices.len()],
            step_time: Mean::default(),
            step_uploads: vec![0; self.devices.len()],
            demand_uploads: vec![Mean::default(); self.devices.len()],
            sums: Vec::new(),
            split_watches: Vec::new(),
            split_free: Vec::new(),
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

    /// Whether the CPU half moves hot experts of the RAM tier into VRAM
    /// between steps ([`ExpertStore::promote_hot`]).
    pub fn set_cpu_promotions(&mut self, on: bool) {
        debug_assert!(!self.in_step, "between steps only");
        if let Some(hybrid) = self.hybrid.as_mut() {
            hybrid.promote = on;
        }
    }

    /// The measured costs the split is decided from.
    pub fn cost_model(&self) -> Option<&CostModel> {
        self.hybrid.as_ref().map(|h| &h.model)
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
                    self.guesses.guess(&mut self.ram.sets, layer, &[expert], self.step + 1);
                }
                self.windows.leave(group.rows);
                routed.left.push(g);
                continue;
            }
            let miss = Miss {
                pairs: group.rows.count_ones(),
                heat: self.heat.layer(layer)[expert as usize],
                cpu_only: promoting,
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
                hybrid.model.split(types, device, &misses, hybrid.queued_uploads[device])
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
        self.waits.push(Wait { layer, since: now, last, split: None });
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
        Ok(CpuExpert { gate: part(0), up: part(1), down: part(2), rows, weight })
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
            if let Some(wait) = self.waits.iter_mut().find(|w| w.layer == claims.layer) {
                wait.last = if claims.read { WAITED_FILE } else { WAITED_CPU };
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
        // delivered: the down kernel looks at the table once more.
        let mut at = 0;
        while at < hybrid.landed.len() {
            let (layer, swap) = hybrid.landed[at];
            if self.in_step
                && self.phase[layer] == Phase::Open
                && hybrid.claimed.contains(&(layer, swap.load))
            {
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

    /// An upload has left the upload stream of `device`: its time goes into
    /// the cost model. `promotion` says what to do with a promotion's swap.
    pub(super) fn upload_done(
        &mut self,
        device: usize,
        enqueued: Instant,
        promotion: Option<(usize, Swap)>,
    ) {
        let Some(hybrid) = self.hybrid.as_mut() else { return };
        let now = Instant::now();
        // The stream was busy with this expert since the later of its
        // enqueue and the end of the one before it.
        let start = enqueued.max(hybrid.last_upload[device]);
        hybrid.model.record_upload(device, now.duration_since(start));
        hybrid.last_upload[device] = now;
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
        let Some(hybrid) = self.hybrid.as_ref().filter(|hybrid| hybrid.promote) else {
            return Ok(());
        };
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
        if self.vram.sets[layer].n_free() == 0 && !self.can_evict(layer) {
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
        let skips = self.ram_skip[self.ram.pool_of[layer]][self.ram.slot(layer, ram_slot) as usize];
        for (part, skip) in skips.iter().enumerate() {
            // SAFETY: the source is the expert's bytes in its RAM slot,
            // which the hold keeps in place until the mark below is passed.
            unsafe {
                let src = self.ram_part(layer, ram_slot, part).add(*skip as usize);
                self.devices[g.device].upload(
                    g.device_pool,
                    slot,
                    g.offsets[part],
                    src,
                    g.lens[part],
                )?;
            }
            self.stats.upload_bytes += g.lens[part] as u64;
        }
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
            DeviceOp::Upload { layer, swap, since: Instant::now() }
        } else {
            DeviceOp::Promotion { layer, swap, since: Instant::now() }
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

impl<D: SlotDevice> ExpertStore<D> {
    /// A decode-row split's watch: `cpu_expected` says a CPU job will report
    /// its half, otherwise the link half completes the watch.
    pub(super) fn begin_split_watch(&mut self, cpu_expected: bool) -> Option<usize> {
        let hybrid = self.hybrid.as_mut()?;
        let watch = SplitWatch { link_ms: None, cpu_expected };
        if let Some(at) = hybrid.split_free.pop() {
            hybrid.split_watches[at] = Some(watch);
            Some(at)
        } else {
            hybrid.split_watches.push(Some(watch));
            Some(hybrid.split_watches.len() - 1)
        }
    }

    /// The link half of a decode-row split, in milliseconds from the record's
    /// arrival to its last link miss being usable in VRAM.
    pub(super) fn split_link_done(&mut self, watch: usize, link_ms: f64) {
        let Some(hybrid) = self.hybrid.as_mut() else { return };
        let Some(slot) = hybrid.split_watches.get_mut(watch) else { return };
        let Some(entry) = slot.as_mut() else { return };
        entry.link_ms = Some(link_ms);
        if entry.cpu_expected {
            return;
        }
        hybrid.split_watches[watch] = None;
        hybrid.split_free.push(watch);
        self.stats.split_link_queue_ms += link_ms;
        self.stats.split_max_ms += link_ms;
    }

    /// The CPU half of a decode-row split, in milliseconds from the record's
    /// arrival to the end of its last CPU job, completes the watch.
    pub(super) fn split_cpu_done(&mut self, watch: usize, cpu_ms: f64) {
        let Some(hybrid) = self.hybrid.as_mut() else { return };
        let Some(slot) = hybrid.split_watches.get_mut(watch) else { return };
        let Some(entry) = slot.take() else { return };
        hybrid.split_free.push(watch);
        let link_ms = entry.link_ms.unwrap_or(0.0);
        self.stats.split_cpu_queue_ms += cpu_ms;
        self.stats.split_link_queue_ms += link_ms;
        self.stats.split_max_ms += cpu_ms.max(link_ms);
    }

    /// Drops a decode-row split's watch without recording a half (the row
    /// failed before it finished).
    pub(super) fn discard_split_watch(&mut self, watch: usize) {
        let Some(hybrid) = self.hybrid.as_mut() else { return };
        let Some(slot) = hybrid.split_watches.get_mut(watch) else { return };
        if slot.take().is_some() {
            hybrid.split_free.push(watch);
        }
    }
}

impl Hybrid {
    /// The promotions that may be on the link of `device` at once: as many
    /// uploads as the link does in the time of a step beside the uploads a
    /// step waits for, by the measured times of a step and of an upload, and
    /// at least one. One while either was never measured.
    fn promotion_room(&self, device: usize) -> usize {
        let (Some(upload), Some(step)) = (self.model.upload_time(device), self.step_time.get())
        else {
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
/// the codebook lookups do, and their scales are normal f16 values or the
/// moderate float and block scales of the types that have none, so no weight
/// is subnormal or near it: the products with such weights are subnormal,
/// which a CPU computes many times slower, and no real weight is.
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
        _ => (0, 0, 0, 0),
    };
    if width != 0 {
        for value in bytes.chunks_exact_mut(width) {
            value[at] = exponent | (value[at] & mask);
        }
        return bytes;
    }
    // The f16 scale of the quantized types: 0x2c00 is 2^-4, a normal value.
    const NORMAL: [u8; 2] = 0x2c00u16.to_le_bytes();
    let block = ty.block_bytes() as usize;
    if block == 0 {
        return bytes;
    }
    match ty {
        GgmlType::NVFP4 => {
            for blk in bytes.chunks_exact_mut(block) {
                blk[..4].fill(0x18);
            }
        }
        GgmlType::IQ1_M => {
            for blk in bytes.chunks_exact_mut(block) {
                for (nibble, at) in [0u8, 0, 0xC, 0x2].into_iter().enumerate() {
                    let byte = 49 + 2 * nibble;
                    blk[byte] = (blk[byte] & 0x0f) | (at << 4);
                }
            }
        }
        _ => {
            let offsets: &[usize] = match ty {
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
                GgmlType::Q2_K => &[80, 82],
                GgmlType::Q6_K => &[208],
                GgmlType::Q3_K => &[108],
                GgmlType::TQ1_0 => &[52],
                GgmlType::TQ2_0 => &[64],
                _ => &[0],
            };
            for blk in bytes.chunks_exact_mut(block) {
                for &at in offsets {
                    if at + 2 <= blk.len() {
                        blk[at..at + 2].copy_from_slice(&NORMAL);
                    }
                }
            }
        }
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
        let gate_bytes = shape.gate_bytes().ok_or_else(|| plan("gate size"))? as usize;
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
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The types of a layer whose jobs the test models are timed for.
    const FAST: ExpertTypes = (GgmlType::IQ2_S, GgmlType::Q2_0);

    fn model(cpu_per_pair: f64, upload: f64) -> CostModel {
        let mut model = CostModel::new(1);
        for pairs in [1, 2, 4, 8, 16, 32] {
            model.record_job(FAST, pairs, Duration::from_secs_f64(cpu_per_pair * pairs as f64));
        }
        model.record_upload(0, Duration::from_secs_f64(upload));
        model
    }

    fn miss(pairs: u32, heat: f32) -> Miss {
        Miss { pairs, heat, cpu_only: false }
    }

    #[test]
    fn the_split_ends_soonest() {
        // 100 us per pair on the CPU, 150 us per upload.
        let m = model(100e-6, 150e-6);
        // One expert, one row: the CPU is sooner.
        assert_eq!(m.split(FAST, 0, &[miss(1, 1.0)], 0), vec![true]);
        // One expert that eight rows use: one upload beats 800 us of CPU.
        assert_eq!(m.split(FAST, 0, &[miss(8, 1.0)], 0), vec![false]);
        // Six experts of one row: all on the CPU end at 600 us; with the
        // two hottest uploaded the link ends at 300 and the CPU at 400; a
        // third upload would end at 450.
        let six: Vec<Miss> = (0..6).map(|i| miss(1, i as f32)).collect();
        assert_eq!(m.split(FAST, 0, &six, 0), vec![true, true, true, true, false, false]);
        // With four uploads queued on the link, the CPU takes them all.
        assert_eq!(m.split(FAST, 0, &six, 4), vec![true; 6]);
        // The expert with the most rows goes up first.
        let mixed = [miss(1, 9.0), miss(4, 1.0), miss(1, 1.0)];
        assert_eq!(m.split(FAST, 0, &mixed, 0), vec![true, false, true]);
    }

    #[test]
    fn the_split_leaves_on_ties_and_fills_the_later_half() {
        // Equal times: keeping the expert on the CPU ends at the same time
        // and leaves the link free.
        let m = model(100e-6, 100e-6);
        assert_eq!(m.split(FAST, 0, &[miss(1, 1.0)], 0), vec![true]);
        assert_eq!(m.split_row(FAST, 0, &[miss(1, 1.0)], 0), vec![true]);
        // The objective is the worst of the two queues, not one expert's
        // comparison: with 150 us uploads and 100 us CPU per pair, six
        // experts all on the CPU end at 600 us, all on the link at 900 us,
        // and the split of four CPU and two link at 400 us.
        let m = model(100e-6, 150e-6);
        let six = [miss(1, 1.0); 6];
        let take = m.split_row(FAST, 0, &six, 0);
        assert_eq!(take.iter().filter(|c| **c).count(), 4);
        assert_eq!(take.iter().filter(|c| !**c).count(), 2);
    }

    #[test]
    fn forced_cpu_misses_count_against_the_link_split() {
        let m = model(100e-6, 150e-6);
        let forced = [Miss { pairs: 3, heat: 0.0, cpu_only: true }, miss(1, 2.0), miss(1, 1.0)];
        // The forced three pairs cost 300 us on the CPU whatever the split.
        // A fourth pair on the CPU is 400 us; sending both normal misses to
        // the link ends its two uploads at 300 us, so both go up.
        let take = m.split(FAST, 0, &forced, 0);
        assert_eq!(take, vec![true, false, false]);
        // Two uploads ahead delay the link to 450 us with one of the two on
        // it, against 500 us for all on the CPU and 600 us for both up.
        let take = m.split(FAST, 0, &forced, 2);
        assert_eq!(take, vec![true, false, true]);
    }

    #[test]
    fn a_split_never_goes_negative_or_panics_on_empty_misses() {
        let m = model(100e-6, 150e-6);
        assert!(m.split(FAST, 0, &[], 0).is_empty());
        assert!(m.split_row(FAST, 0, &[], 4).is_empty());
        let only_forced = [Miss { pairs: 1, heat: 1.0, cpu_only: true }];
        assert_eq!(m.split_row(FAST, 0, &only_forced, 3), vec![true]);
        assert_eq!(m.row_job_time(FAST, 0), Some(0.0));
        assert_eq!(m.link_time(0, 0), Some(0.0));
    }

    #[test]
    fn an_expert_on_its_way_stays_with_the_cpu() {
        let m = model(100e-6, 10e-6);
        let mut misses = vec![miss(4, 1.0), miss(4, 1.0)];
        misses[0].cpu_only = true;
        assert_eq!(m.split(FAST, 0, &misses, 0), vec![true, false]);
    }

    #[test]
    fn a_side_that_was_never_timed_is_tried() {
        let mut m = CostModel::new(1);
        m.record_job(FAST, 1, Duration::from_micros(100));
        // No upload was timed: one expert goes up.
        assert_eq!(m.split(FAST, 0, &[miss(1, 1.0), miss(1, 2.0)], 0), vec![true, false]);
        // No job of this type was timed: the CPU gets one expert.
        m.record_upload(0, Duration::from_micros(200));
        assert_eq!(
            m.split((GgmlType::IQ1_M, GgmlType::Q2_0), 0, &[miss(2, 1.0), miss(1, 1.0)], 0),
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
            assert_eq!(m.split(types, 0, &[miss(1, 1.0), miss(1, 2.0)], 0), vec![true, false]);
            for pairs in [1, 2, 4, 8] {
                m.record_job(types, pairs, Duration::from_secs_f64(5e-3 * pairs as f64));
            }
        }
        // What the first layer's jobs take is what it was.
        assert_eq!(m.split(FAST, 0, &[miss(1, 1.0)], 0), vec![true]);
        let near = |t: Option<f64>, want: f64| t.is_some_and(|t| (t - want).abs() < 1e-9);
        assert!(near(m.job_time(FAST, 1), 100e-6));
        for types in [slow_gate, slow_down] {
            assert!(near(m.job_time(types, 2), 10e-3));
            // An upload of 150 us is sooner than 5 ms of CPU, for one expert and for
            // six, also behind 20 uploads that are queued.
            assert_eq!(m.split(types, 0, &[miss(1, 1.0)], 0), vec![false]);
            assert_eq!(m.split(types, 0, &[miss(1, 1.0); 6], 20), vec![false; 6]);
        }
        // An expert that cannot be uploaded now is the CPU's whatever it costs.
        let held = Miss { pairs: 1, heat: 1.0, cpu_only: true };
        assert_eq!(m.split(slow_gate, 0, &[held, miss(1, 1.0)], 0), vec![true, false]);
    }

    #[test]
    fn calibration_bytes_decode_to_normal_weights() {
        for ty in [
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q4_K,
            GgmlType::Q2_0,
            GgmlType::F16,
        ] {
            let block = ty.block_bytes() as usize;
            let blocks = 2;
            let bytes = timing_bytes(ty, block * blocks, 1);
            let mut out = vec![0.0f32; ty.block_values() as usize * blocks];
            ares_quant::dequantize(ty, &bytes, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{ty}: not finite");
            let largest = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(largest > 1e-3 && largest < 1e3, "{ty}: largest weight {largest}");
            assert!(
                out.iter().all(|v| *v == 0.0 || v.abs() > 1e-6),
                "{ty}: a subnormal or near-subnormal weight"
            );
        }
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

    #[test]
    fn a_decode_row_charges_every_expert_its_one_row_time() {
        let mut m = CostModel::new(1);
        // One expert: 100 us for one row; 160 us for eight rows (20 us a pair
        // amortized over the rows of one expert).
        m.record_job(FAST, 1, Duration::from_micros(100));
        m.record_job(FAST, 8, Duration::from_micros(160));
        m.record_upload(0, Duration::from_micros(150));
        let near = |t: Option<f64>, want: f64| t.is_some_and(|t| (t - want).abs() < 1e-9);
        assert!(near(m.job_time(FAST, 8), 160e-6));
        assert!(near(m.row_job_time(FAST, 1), 100e-6));
        assert!(near(m.row_job_time(FAST, 6), 600e-6));
        let misses = [miss(1, 1.0); 6];
        // Six misses of one pair each: the old size-class model took the
        // eight-row class and chose all six on the CPU; the row time is six
        // single-expert times, so four experts on the CPU and two uploads end
        // at 400 us (at 450 us with three uploads).
        assert_eq!(m.split(FAST, 0, &misses, 0).iter().filter(|c| **c).count(), 6);
        assert_eq!(m.split_row(FAST, 0, &misses, 0).iter().filter(|c| **c).count(), 4);
    }

    #[test]
    fn a_decode_job_updates_the_one_pair_class() {
        let mut m = CostModel::new(1);
        m.record_job(FAST, 1, Duration::from_micros(100));
        m.record_job(FAST, 8, Duration::from_micros(160));
        // Four experts with one row each took 800 us: 200 us per expert,
        // averaged with the 100 us one-pair time.
        m.record_decode_job(FAST, 4, Duration::from_micros(800));
        let near = |t: Option<f64>, want: f64| t.is_some_and(|t| (t - want).abs() < 1e-9);
        assert!(near(m.job_time(FAST, 1), 150e-6));
        assert!(near(m.row_job_time(FAST, 4), 600e-6));
        assert!(near(m.job_time(FAST, 8), 160e-6));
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
