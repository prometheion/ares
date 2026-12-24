//! The CPU's part of a one-row decode step.
//!
//! A row of a decode step picks a few experts. Those in the RAM tier can be
//! computed on the CPU's workers instead of being uploaded to VRAM: the
//! store decides with the measured cost model whether the CPU or the link
//! ends sooner ([`CostModel::split`]), holds the experts' RAM slots while
//! the job runs, and returns the raw output of each expert so that the part
//! writes it into the pick's contribution in `moe_contrib` and the final
//! weighted sum still runs in pick order.
//!
//! [`CostModel::split`]: super::CostModel::split

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use ares_core::GgmlType;
use ares_cuda::ExpertShape;

use super::super::cpu::{LayerJob, MAX_ROWS, act_bytes};
use super::super::{
    ExpertStore, SlotDevice, Source, StoreError, WAITED_ON_ITS_WAY, Wait, Wanted, classify_miss,
};
use super::{CostModel, Miss, Serve};

/// The experts of one row that the CPU computes.
#[derive(Debug)]
pub struct RowCpu {
    layer: usize,
    /// Each job computes up to [`MAX_ROWS`] picks as separate rows of
    /// duplicated input, one expert on each with weight one; its sums are the
    /// raw output of each pick. `Range` is the experts' place in `experts`.
    jobs: Vec<(Arc<LayerJob>, Range<usize>)>,
    experts: Vec<u32>,
    held: Vec<u32>,
    since: Instant,
    /// The split measurement this CPU side completes.
    watch: Option<usize>,
}

impl RowCpu {
    /// Whether every job has run.
    pub fn is_done(&self) -> bool {
        self.jobs.iter().all(|(job, _)| job.is_done())
    }

    /// The experts whose raw outputs the CPU computes, in output order.
    pub fn experts(&self) -> &[u32] {
        &self.experts
    }
}

/// What routing a row's picks decided.
#[derive(Debug)]
pub struct RowRouting {
    /// Picks that had a VRAM slot when the record arrived.
    pub residents: Vec<u32>,
    /// Picks that must come from the link (uploads or reads), not the CPU.
    pub missing: usize,
    /// The CPU's part, when it took any picks.
    pub cpu: Option<RowCpu>,
}

/// The bytes of `rows` copies of one row's quantized activations, as
/// [`LayerJob`] reads a step of `rows` rows (`act` is the first
/// [`act_bytes`] of one row).
fn repeated_row_act(act: &[u8], n_in: usize, rows: usize) -> Vec<u8> {
    let ds_at = n_in.next_multiple_of(16);
    let ds_bytes = n_in / 32 * 8;
    let out_ds_at = (rows * n_in).next_multiple_of(16);
    let mut out = vec![0u8; act_bytes(n_in, rows)];
    for row in 0..rows {
        out[row * n_in..(row + 1) * n_in].copy_from_slice(&act[..n_in]);
        out[out_ds_at + row * ds_bytes..out_ds_at + (row + 1) * ds_bytes]
            .copy_from_slice(&act[ds_at..ds_at + ds_bytes]);
    }
    out
}

/// Which of `misses` the CPU computes under `serve`, from the measured model
/// when the store chooses ([`Serve::Measured`]).
fn cpu_split(
    serve: Serve,
    model: &CostModel,
    types: (GgmlType, GgmlType),
    device: usize,
    misses: &[Miss],
    queued: usize,
) -> Vec<bool> {
    match serve {
        Serve::Cpu => vec![true; misses.len()],
        Serve::Measured => model.split_row(types, device, misses, queued),
        Serve::Stream => vec![false; misses.len()],
    }
}

/// The split of a decode row's misses and the ends the model predicts for
/// the CPU job and for the link's uploads (with `queued` uploads ahead).
struct RowSplit {
    take: Vec<bool>,
    cpu_experts: usize,
    link_experts: usize,
    predicted_cpu: f64,
    predicted_link: f64,
    predicted_max: f64,
}

fn row_split(
    serve: Serve,
    model: &CostModel,
    types: (GgmlType, GgmlType),
    device: usize,
    misses: &[Miss],
    queued: usize,
) -> RowSplit {
    let take = cpu_split(serve, model, types, device, misses, queued);
    let cpu_experts = take.iter().filter(|on_cpu| **on_cpu).count();
    let link_experts = take.len() - cpu_experts;
    let predicted_cpu = model.row_job_time(types, cpu_experts).unwrap_or(0.0);
    let predicted_link = model.link_time(device, queued + link_experts).unwrap_or(0.0);
    RowSplit {
        take,
        cpu_experts,
        link_experts,
        predicted_cpu,
        predicted_link,
        predicted_max: predicted_cpu.max(predicted_link),
    }
}

impl<D: SlotDevice> ExpertStore<D> {
    /// Routes the distinct `picks` of one row of `layer`: records them for
    /// heat and tier protection, serves what VRAM lacks from the link or the
    /// CPU, and returns what the GPU still computes and waits for.
    ///
    /// The CPU takes picks in the RAM tier when its measured time ends sooner
    /// than their upload ([`Serve::Measured`]), all of them with
    /// [`Serve::Cpu`], and none without a CPU half or with [`Serve::Stream`].
    /// `act` is the row's quantized activations ([`act_bytes`] of one row) and
    /// `clamp` the layer's SwiGLU clamp. Without a CPU half this is
    /// [`ExpertStore::routed`], with the residents reported as the picks in a
    /// VRAM slot after it.
    pub fn route_row(
        &mut self,
        layer: usize,
        picks: &[u32],
        act: &[u8],
        clamp: f32,
    ) -> Result<RowRouting, StoreError> {
        if picks.is_empty() {
            return Ok(RowRouting { residents: Vec::new(), missing: 0, cpu: None });
        }
        let cpu_serves = self.hybrid.as_ref().is_some_and(|h| h.serve != Serve::Stream);
        if !cpu_serves {
            let missing = self.routed(layer, picks)?;
            if missing == 0 {
                self.poll()?;
            }
            let residents = picks.iter().copied().filter(|e| self.in_vram(layer, *e)).collect();
            return Ok(RowRouting { residents, missing, cpu: None });
        }
        self.route_row_cpu(layer, picks, act, clamp)
    }

    fn route_row_cpu(
        &mut self,
        layer: usize,
        picks: &[u32],
        act: &[u8],
        clamp: f32,
    ) -> Result<RowRouting, StoreError> {
        self.open_layer(layer, picks);
        let now = Instant::now();
        let shape = self.hybrid.as_ref().expect("a CPU half").shapes[layer];
        let n = shape.n_embd as usize;
        let mut residents = Vec::new();
        let mut candidates: Vec<(u32, Miss)> = Vec::new();
        let mut link: Vec<Wanted> = Vec::new();
        // Link misses that will add an upload of their own to the queue: one
        // already loading in VRAM is already counted in `queued_uploads`.
        let mut link_uploads = 0usize;
        for &expert in picks {
            self.stats.picks += 1;
            if self.vram.sets[layer].contains(expert) {
                self.stats.hits += 1;
                residents.push(expert);
                continue;
            }
            let uploading = self.vram.sets[layer].is_loading(expert);
            let source = {
                let (vram, ram) = (&self.vram.sets[layer], &self.ram.sets[layer]);
                classify_miss(vram, ram, &mut self.stats, expert, false).unwrap_or(Source::OnItsWay)
            };
            if source == Source::Ram {
                let heat = self.heat.layer(layer)[expert as usize];
                candidates.push((expert, Miss { pairs: 1, heat, cpu_only: false }));
            } else {
                if !uploading {
                    link_uploads += 1;
                }
                link.push(Wanted {
                    layer,
                    expert,
                    since: now,
                    source,
                    cpu: false,
                    loan: false,
                    far: false,
                });
            }
        }
        let mut take = vec![false; candidates.len()];
        if !candidates.is_empty() {
            let misses: Vec<Miss> = candidates.iter().map(|(_, miss)| *miss).collect();
            let device = self.layers[layer].device;
            let h = self.hybrid.as_ref().expect("a CPU half");
            let queued = h.queued_uploads[device] + link_uploads;
            let types = (shape.gate_ty, shape.down_ty);
            let split = row_split(h.serve, &h.model, types, device, &misses, queued);
            take = split.take;
            self.stats.split_layers += 1;
            self.stats.split_cpu_experts += split.cpu_experts as u64;
            self.stats.split_link_experts += split.link_experts as u64;
            self.stats.split_pred_cpu_ms += split.predicted_cpu * 1e3;
            self.stats.split_pred_link_ms += split.predicted_link * 1e3;
            self.stats.split_pred_max_ms += split.predicted_max * 1e3;
        }
        let cpu_experts: Vec<u32> = candidates
            .iter()
            .zip(&take)
            .filter(|(_, on_cpu)| **on_cpu)
            .map(|((expert, _), _)| *expert)
            .collect();
        let mut cpu = None;
        if !cpu_experts.is_empty() {
            let mut jobs: Vec<(Arc<LayerJob>, Range<usize>)> = Vec::new();
            let mut built = act.len() >= act_bytes(n, 1);
            if built {
                let features = self.hybrid.as_ref().expect("a CPU half").pool.features();
                let mut at = 0usize;
                while at < cpu_experts.len() && built {
                    let rows = (cpu_experts.len() - at).min(MAX_ROWS);
                    let chunk = &cpu_experts[at..at + rows];
                    let repeated = repeated_row_act(act, n, rows);
                    let mut experts = Vec::with_capacity(rows);
                    for (row, &expert) in chunk.iter().enumerate() {
                        let mut weight = [0.0f32; MAX_ROWS];
                        weight[row] = 1.0;
                        match self.cpu_expert(layer, expert, 1 << row as u32, weight) {
                            Ok(expert) => experts.push(expert),
                            Err(_) => {
                                built = false;
                                break;
                            }
                        }
                    }
                    if !built {
                        break;
                    }
                    // SAFETY: the experts' matrices are whole in the RAM tier and held below
                    // before the jobs run; `repeated` holds the rows the jobs read.
                    let job = unsafe {
                        LayerJob::new_clamped(features, &shape, rows, &repeated, &experts, clamp)
                    };
                    match job {
                        Ok(job) => {
                            jobs.push((Arc::new(job), at..at + rows));
                            at += rows;
                        }
                        Err(_) => built = false,
                    }
                }
            }
            if built {
                for &expert in &cpu_experts {
                    self.ram.sets[layer].hold(expert);
                }
                if let Some(h) = self.hybrid.as_ref() {
                    for (job, _) in &jobs {
                        h.pool.submit(Arc::clone(job));
                    }
                }
                self.stats.cpu_experts += cpu_experts.len() as u64;
                self.stats.cpu_pairs += cpu_experts.len() as u64;
                cpu = Some(RowCpu {
                    layer,
                    jobs,
                    held: cpu_experts.clone(),
                    experts: cpu_experts,
                    since: now,
                    watch: None,
                });
            }
        }
        if cpu.is_none() {
            for (expert, _) in &candidates {
                link.push(Wanted {
                    layer,
                    expert: *expert,
                    since: now,
                    source: Source::Ram,
                    cpu: false,
                    loan: false,
                    far: false,
                });
            }
        } else {
            for ((expert, _), &on_cpu) in candidates.iter().zip(&take) {
                if !on_cpu {
                    link.push(Wanted {
                        layer,
                        expert: *expert,
                        since: now,
                        source: Source::Ram,
                        cpu: false,
                        loan: false,
                        far: false,
                    });
                }
            }
        }
        let split_watch = if candidates.is_empty() {
            None
        } else {
            let watch = self.begin_split_watch(cpu.is_some());
            if let Some(cpu) = cpu.as_mut() {
                cpu.watch = watch;
            }
            watch
        };
        let missing = link.len();
        if !link.is_empty() {
            let last = link.last().map_or(WAITED_ON_ITS_WAY, |w| w.source.waited());
            self.wants.extend(link);
            self.waits.push(Wait { layer, since: now, last, split: split_watch });
        }
        if let Err(error) = self.poll() {
            if let Some(cpu) = cpu {
                self.abandon_row_cpu(cpu);
            } else if let Some(watch) = split_watch {
                self.discard_split_watch(watch);
            }
            return Err(error);
        }
        Ok(RowRouting { residents, missing, cpu })
    }

    /// Takes the CPU's raw outputs for the picks of a row whose jobs have all
    /// run: `out` gets `n_embd` values per expert of [`RowCpu::experts`], in
    /// that order. Releases the RAM slots the jobs held and records their
    /// time in the cost model and the store's counters.
    pub fn finish_row_cpu(&mut self, mut cpu: RowCpu, out: &mut [f32]) -> Result<(), StoreError> {
        let result = self.finish_row_cpu_inner(&cpu, out);
        for expert in cpu.held.drain(..) {
            self.ram.sets[cpu.layer].release(expert);
        }
        if result.is_err()
            && let Some(watch) = cpu.watch.take()
        {
            self.discard_split_watch(watch);
        }
        result
    }

    fn finish_row_cpu_inner(&mut self, cpu: &RowCpu, out: &mut [f32]) -> Result<(), StoreError> {
        let shape: ExpertShape =
            self.hybrid.as_ref().ok_or_else(|| StoreError::Plan("no CPU half".into()))?.shapes
                [cpu.layer];
        let n = shape.n_embd as usize;
        if !cpu.is_done() {
            return Err(StoreError::Plan("the CPU's jobs of a row have not run".into()));
        }
        if out.len() != cpu.experts.len() * n {
            return Err(StoreError::Plan(format!(
                "{} outputs for {} experts of {n}",
                out.len(),
                cpu.experts.len()
            )));
        }
        for (job, range) in &cpu.jobs {
            let sums = job.sums().expect("the job has run");
            for (row, at) in (range.start..range.end).enumerate() {
                out[at * n..(at + 1) * n].copy_from_slice(&sums[row * n..(row + 1) * n]);
            }
        }
        let types = (shape.gate_ty, shape.down_ty);
        let begun = cpu.jobs.iter().map(|(job, _)| job.created()).min();
        let ended = cpu.jobs.iter().filter_map(|(job, _)| job.ended()).max();
        if let Some(begun) = begun {
            let ms = begun.saturating_duration_since(cpu.since).as_secs_f32() * 1e3;
            self.stats.cpu_start_ms.push(ms);
        }
        let cpu_side_ms = ended
            .map(|ended| ended.saturating_duration_since(cpu.since).as_secs_f64() * 1e3)
            .unwrap_or(0.0);
        if let Some(ended) = ended {
            let ms = ended.saturating_duration_since(cpu.since).as_secs_f32() * 1e3;
            self.stats.cpu_done_ms.push(ms);
        }
        let mut measured_ms = 0.0f64;
        for (job, _) in &cpu.jobs {
            if let Some(time) = job.elapsed() {
                measured_ms += time.as_secs_f64() * 1e3;
                if let Some(h) = self.hybrid.as_mut() {
                    h.model.record_decode_job(types, job.pairs(), time);
                }
            }
            self.stats.cpu_jobs += 1;
            self.stats.cpu_busy_ms += job.busy().as_secs_f64() * 1e3;
        }
        self.stats.split_cpu_ms += measured_ms;
        if let Some(watch) = cpu.watch {
            self.split_cpu_done(watch, cpu_side_ms);
        }
        self.stats.cpu_ms.push(cpu.since.elapsed().as_secs_f32() * 1e3);
        Ok(())
    }

    /// Lets go of the CPU's part of a row whose computation failed before it
    /// finished: waits for its jobs to end (they read the held RAM slots)
    /// and releases the slots.
    pub fn abandon_row_cpu(&mut self, mut cpu: RowCpu) {
        let mut spins = 0u32;
        while !cpu.is_done() {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) {
                std::thread::yield_now();
            }
        }
        for expert in cpu.held.drain(..) {
            self.ram.sets[cpu.layer].release(expert);
        }
        if let Some(watch) = cpu.watch.take() {
            self.discard_split_watch(watch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn repeated_rows_carry_the_codes_and_scales_of_the_one_row() {
        let n = 64;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let act = crate::expert_store::cpu::quantize_activations(&x, n);
        let repeated = repeated_row_act(&act, n, 3);
        assert_eq!(repeated.len(), act_bytes(n, 3));
        for row in 0..3 {
            let codes = &repeated[row * n..(row + 1) * n];
            assert_eq!(codes, &act[..n]);
            let ds_at = (3 * n).next_multiple_of(16) + row * (n / 32 * 8);
            assert_eq!(&repeated[ds_at..ds_at + n / 32 * 8], &act[n..n + n / 32 * 8]);
        }
    }

    #[test]
    fn the_split_gives_the_cpu_the_misses_the_link_would_wait_for() {
        let types = (GgmlType::IQ2_S, GgmlType::Q2_0);
        let mut model = CostModel::new(1);
        for pairs in [1, 2, 4, 8] {
            model.record_job(types, pairs, Duration::from_micros(100 * pairs as u64));
        }
        model.record_upload(0, Duration::from_micros(150));
        let misses = [Miss { pairs: 1, heat: 1.0, cpu_only: false }; 6];
        let take = cpu_split(Serve::Measured, &model, types, 0, &misses, 0);
        // 100 us per pair on the CPU, 150 us an upload: two uploads and four
        // CPU experts end at 400 us, three uploads at 450 us.
        assert_eq!(take.iter().filter(|on_cpu| **on_cpu).count(), 4);
        assert_eq!(
            cpu_split(Serve::Measured, &model, types, 0, &misses, 4),
            vec![true; 6],
            "with four uploads queued the CPU ends all six sooner"
        );
        assert_eq!(cpu_split(Serve::Stream, &model, types, 0, &misses, 0), vec![false; 6]);
        assert_eq!(cpu_split(Serve::Cpu, &model, types, 0, &misses, 0), vec![true; 6]);
    }

    #[test]
    fn the_row_split_predicts_the_later_half_and_the_link_queue() {
        let types = (GgmlType::IQ1_S, GgmlType::IQ1_S);
        let mut model = CostModel::new(1);
        for pairs in [1, 2, 4, 8] {
            model.record_job(types, pairs, Duration::from_micros(100 * pairs as u64));
        }
        model.record_upload(0, Duration::from_micros(150));
        let misses = [Miss { pairs: 1, heat: 1.0, cpu_only: false }; 6];
        let split = row_split(Serve::Measured, &model, types, 0, &misses, 0);
        assert_eq!((split.cpu_experts, split.link_experts), (4, 2));
        assert!((split.predicted_cpu - 400e-6).abs() < 1e-9);
        assert!((split.predicted_link - 300e-6).abs() < 1e-9);
        assert!((split.predicted_max - 400e-6).abs() < 1e-9);
        // Four uploads already queued: the CPU takes all six and the model
        // still counts the 600 us link queue beside its 600 us CPU job.
        let split = row_split(Serve::Measured, &model, types, 0, &misses, 4);
        assert_eq!((split.cpu_experts, split.link_experts), (6, 0));
        assert!((split.predicted_cpu - 600e-6).abs() < 1e-9);
        assert!((split.predicted_link - 600e-6).abs() < 1e-9);
        assert!((split.predicted_max - 600e-6).abs() < 1e-9);
        // One expert with two uploads ahead: the link queue ends at 450 us
        // if it goes up and 300 us if it stays on the CPU (100 us).
        let one = [Miss { pairs: 1, heat: 1.0, cpu_only: false }];
        let split = row_split(Serve::Measured, &model, types, 0, &one, 2);
        assert_eq!((split.cpu_experts, split.link_experts), (1, 0));
        assert!((split.predicted_cpu - 100e-6).abs() < 1e-9);
        assert!((split.predicted_link - 300e-6).abs() < 1e-9);
        assert!((split.predicted_max - 300e-6).abs() < 1e-9);
        // The forced modes keep their assignments and predictions.
        let split = row_split(Serve::Cpu, &model, types, 0, &misses, 0);
        assert_eq!((split.cpu_experts, split.link_experts), (6, 0));
        assert!((split.predicted_link - 0.0).abs() < 1e-9);
        let split = row_split(Serve::Stream, &model, types, 0, &misses, 0);
        assert_eq!((split.cpu_experts, split.link_experts), (0, 6));
        assert!((split.predicted_cpu - 0.0).abs() < 1e-9);
        assert!((split.predicted_link - 900e-6).abs() < 1e-9);
    }
}
