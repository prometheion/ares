//! The CPU's part of a wide step: misses of a layer that few rows picked.
//!
//! A wide step (a slice of a prompt) brings what a layer misses through transit
//! (`transit.rs`): one upload per expert, whatever number of rows picked it. In a step of a
//! few rows (a turn whose prompt the cache holds but for its last rows, the end of a
//! prompt) a layer misses hundreds of experts picked by one or two rows each, and their
//! uploads take seconds on a link of a few GB/s, where the CPU computes a row of an expert
//! in tens of microseconds. So the CPU takes the misses of a wide step that are in the RAM
//! tier and that the cost model gives it, as in a decode step: the split whose later half
//! ends first, uploads for the experts with the most rows ([`CostModel::split_by`], with the
//! time per pair of this work, which is measured apart from the decode steps' jobs: its jobs
//! are packed differently). Transit brings the others; the layer ends when both have.
//!
//! The CPU's part of a layer is one job over the rows that picked one of its experts. Where the types
//! have kernels for many rows it is a [`RowsJob`], which reads an expert once whatever number of
//! rows picked it, so its price is one for the expert and one for each of its rows, and the CPU takes
//! part in steps of any width. Of the other types it is a [`LayerJob::with_rows`], whose
//! tasks are small (32 hidden values of an expert, 64 values of its down product): a kernel there reads at
//! most [`MAX_ROWS`] rows of an expert at a time, so an expert that more rows picked is given to the
//! job in pieces of that many, and read once for each; in a step of a few rows that is rare, and
//! the cost model learns what it costs.
//!
//! The arithmetic is the decode steps' CPU half: the int8 codes of the rows' mixed input
//! and the device's sums per block of 32 (`cpu/mod.rs`).
//!
//! [`CostModel::split_by`]: super::CostModel::split_by

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use super::super::cpu::{LayerJob, MAX_ROWS, RowsExpert, RowsJob, WideExpert, act_bytes};
use super::super::{ExpertStore, SlotDevice, StoreError};
use super::{Miss, Serve};

/// An expert of a layer of a wide step that the CPU computes: the rows of the step that
/// picked it, ascending, with their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct WidePick {
    pub expert: u32,
    pub rows: Vec<(u32, f32)>,
}

/// The job of the CPU's part of a layer.
#[derive(Debug)]
enum Job {
    /// Its rows are those of the step.
    Rows(Arc<RowsJob>),
    /// The job, with the rows of the step that its rows are.
    Layer(Arc<LayerJob>, Vec<u32>),
}

impl Job {
    fn is_done(&self) -> bool {
        match self {
            Job::Rows(job) => job.is_done(),
            Job::Layer(job, _) => job.is_done(),
        }
    }

    /// When it was made and when it ended, and what its threads spent in it.
    fn times(&self) -> (Instant, Option<Instant>, std::time::Duration) {
        match self {
            Job::Rows(job) => (job.created(), job.ended(), job.busy()),
            Job::Layer(job, _) => (job.created(), job.ended(), job.busy()),
        }
    }
}

/// The CPU's job for a layer of a wide step ([`ExpertStore::wide_cpu`]). The experts stay
/// in their RAM slots until [`ExpertStore::wide_cpu_end`]; dropped without that, they stay
/// there for good, and the drop waits until the job has run, which reads them and the step's
/// activations.
#[derive(Debug)]
pub struct WideCpu {
    layer: usize,
    job: Option<Job>,
    held: Vec<u32>,
    pairs: usize,
    rows: Range<u32>,
    since: Instant,
}

impl WideCpu {
    /// Whether the job has run.
    pub fn is_done(&self) -> bool {
        self.job.as_ref().is_none_or(Job::is_done)
    }

    /// The rows of the step whose sums the job computes: from the first that picked one of
    /// the experts to the last.
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// The experts and the (expert, row) pairs.
    pub fn experts(&self) -> usize {
        self.held.len()
    }

    pub fn pairs(&self) -> usize {
        self.pairs
    }
}

impl Drop for WideCpu {
    fn drop(&mut self) {
        while !self.is_done() {
            std::thread::yield_now();
        }
    }
}

/// What the CPU computed of a layer of a wide step: `n_embd` values for each of
/// [`WideSums::rows`].
#[derive(Debug)]
pub struct WideSums {
    rows: Range<u32>,
    sums: Sums,
}

#[derive(Debug)]
enum Sums {
    /// The job that holds them, and where the rows' begin and end.
    Job(Arc<RowsJob>, Range<usize>),
    Own(Vec<f32>),
}

impl WideSums {
    /// The rows of the step the sums are for.
    pub fn rows(&self) -> Range<u32> {
        self.rows.clone()
    }

    /// Their values.
    pub fn values(&self) -> &[f32] {
        match &self.sums {
            Sums::Job(job, range) => &job.sums().unwrap_or(&[])[range.clone()],
            Sums::Own(values) => values,
        }
    }
}

/// The activations of `rows` of a step of `n_rows` rows of `n` values (`act`, as
/// [`act_bytes`] lays them out) as the activations of a step of just those rows.
fn gather(act: &[u8], n: usize, n_rows: usize, rows: &[u32]) -> Vec<u8> {
    let scales = n / 32 * 8;
    let from = (n_rows * n).next_multiple_of(16);
    let to = (rows.len() * n).next_multiple_of(16);
    let mut out = vec![0u8; act_bytes(n, rows.len())];
    for (j, row) in rows.iter().enumerate() {
        let r = *row as usize;
        out[j * n..(j + 1) * n].copy_from_slice(&act[r * n..(r + 1) * n]);
        out[to + j * scales..to + (j + 1) * scales]
            .copy_from_slice(&act[from + r * scales..from + (r + 1) * scales]);
    }
    out
}

impl<D: SlotDevice> ExpertStore<D> {
    /// Which of the misses of `layer` in a wide step the CPU computes: `misses` are the
    /// experts with no slot and the number of rows that picked each. Only experts in the RAM
    /// tier can go to the CPU; the cost model splits those between the CPU and the link,
    /// behind the uploads of the others (which transit brings from the file, or a guess has begun),
    /// and keeps an
    /// expert beyond the range of f16 ([`ExpertStore::beyond_range`]) on the CPU, which computes
    /// it as stored. None without a CPU half or when every miss is streamed
    /// ([`Serve::Stream`]); every one it can take with [`Serve::Cpu`].
    pub fn wide_split(&self, layer: usize, misses: &[(u32, u32)]) -> Vec<bool> {
        let mut on_cpu = vec![false; misses.len()];
        let Some(hybrid) = self.hybrid.as_ref() else { return on_cpu };
        if hybrid.serve == Serve::Stream || misses.is_empty() {
            return on_cpu;
        }
        let ram = &self.ram.sets[layer];
        // What a guess has brought stays with the device; one still on its way is ahead of the
        // others on the link.
        let guessed: Vec<Option<bool>> =
            misses.iter().map(|(expert, _)| self.transit_has(layer, *expert)).collect();
        let able: Vec<usize> = (0..misses.len())
            .filter(|i| guessed[*i].is_none() && ram.contains(misses[*i].0))
            .collect();
        if hybrid.serve == Serve::Cpu {
            able.iter().for_each(|i| on_cpu[*i] = true);
            return on_cpu;
        }
        let heat = self.heat.layer(layer);
        let candidates: Vec<Miss> = able
            .iter()
            .map(|i| Miss {
                pairs: misses[*i].1,
                heat: heat[misses[*i].0 as usize],
                // An expert with a weight beyond f16, which the device's many-row kernels hold
                // as f16, is the CPU's (#166).
                cpu_only: self.beyond_range(layer, misses[*i].0).is_some(),
                staged: self.is_staged(layer, misses[*i].0),
            })
            .collect();
        let shape = hybrid.shapes[layer];
        let types = (shape.gate_ty, shape.down_ty);
        let device = self.layers[layer].device;
        let arrived = guessed.iter().filter(|there| **there == Some(true)).count();
        let others = misses.len() - able.len() - arrived;
        let model = &hybrid.model;
        let link = (device, self.layers[layer].expert_bytes());
        let split =
            model.split_by(|n, pairs| model.wide_time(types, n, pairs), link, &candidates, others);
        for (i, cpu) in able.iter().zip(split) {
            on_cpu[*i] = cpu;
        }
        on_cpu
    }

    /// Starts the CPU's job for `picks` of `layer` of a wide step of `n_rows` rows whose
    /// mixed input is `act` (the first [`act_bytes`] bytes of the step's int8 activations).
    /// Every pick must be in the RAM tier ([`ExpertStore::wide_split`] says which are); it is
    /// held in its slot until [`ExpertStore::wide_cpu_end`].
    ///
    /// # Safety
    ///
    /// `act` must stay valid and unchanged until [`WideCpu::is_done`] or until the job is dropped.
    pub unsafe fn wide_cpu(
        &mut self,
        layer: usize,
        n_rows: usize,
        act: &[u8],
        picks: &[WidePick],
    ) -> Result<WideCpu, StoreError> {
        let since = Instant::now();
        let hybrid = self.hybrid.as_ref().ok_or_else(|| StoreError::Plan("no CPU half".into()))?;
        let shape = hybrid.shapes[layer];
        let n = shape.n_embd as usize;
        if act.len() < act_bytes(n, n_rows) {
            return Err(StoreError::Plan(format!(
                "layer {layer}: {} bytes of activations for {n_rows} rows",
                act.len()
            )));
        }
        let bad = |pick: &WidePick| {
            pick.rows.is_empty()
                || pick.rows.iter().any(|(row, _)| *row as usize >= n_rows)
                || pick.rows.windows(2).any(|w| w[0].0 >= w[1].0)
                || !self.ram.sets[layer].contains(pick.expert)
        };
        if let Some(pick) = picks.iter().find(|pick| bad(pick)) {
            return Err(StoreError::Plan(format!(
                "layer {layer}: expert {} with rows {:?} is not one the CPU can take",
                pick.expert, pick.rows
            )));
        }
        let at: Vec<_> = picks
            .iter()
            .map(|pick| self.cpu_expert(layer, pick.expert, 0, [0.0; MAX_ROWS]))
            .collect::<Result<_, _>>()?;
        let failed = |e: super::super::cpu::CpuError| StoreError::Plan(e.to_string());
        let job = if RowsJob::takes(hybrid.pool.features(), &shape) {
            let experts: Vec<WideExpert<'_>> = picks
                .iter()
                .zip(&at)
                .map(|(pick, at)| WideExpert {
                    gate: at.gate,
                    up: at.up,
                    down: at.down,
                    rows: &pick.rows,
                    factors: at.factors,
                })
                .collect();
            let (features, workers) = (hybrid.pool.features(), hybrid.pool.workers());
            // SAFETY: the matrices are whole experts of the layer's shape in their RAM slots,
            // which are held until `wide_cpu_end`, after the job has run; the activations are the
            // caller's guarantee.
            let job = unsafe { RowsJob::new(features, &shape, n_rows, act, &experts, workers) };
            Job::Rows(Arc::new(job.map_err(failed)?))
        } else {
            // The rows that picked one of the experts, and each expert's in pieces a kernel
            // takes, by their places among those rows.
            let mut rows: Vec<u32> =
                picks.iter().flat_map(|p| p.rows.iter().map(|(r, _)| *r)).collect();
            rows.sort_unstable();
            rows.dedup();
            let job_act = gather(act, n, n_rows, &rows);
            let mut experts = Vec::with_capacity(picks.len());
            for (pick, at) in picks.iter().zip(&at) {
                for piece in pick.rows.chunks(MAX_ROWS) {
                    experts.push(RowsExpert {
                        gate: at.gate,
                        up: at.up,
                        down: at.down,
                        factors: at.factors,
                        rows: piece
                            .iter()
                            .map(|(row, w)| (rows.binary_search(row).expect("a row") as u32, *w))
                            .collect(),
                    });
                }
            }
            // SAFETY: as above; the job copies its activations.
            let job = unsafe {
                LayerJob::with_rows(hybrid.pool.features(), &shape, rows.len(), &job_act, &experts)
            };
            Job::Layer(Arc::new(job.map_err(failed)?), rows)
        };
        for pick in picks {
            self.ram.sets[layer].hold(pick.expert);
        }
        let held: Vec<u32> = picks.iter().map(|pick| pick.expert).collect();
        let hybrid = self.hybrid.as_ref().ok_or_else(|| StoreError::Plan("no CPU half".into()))?;
        match &job {
            Job::Rows(job) => hybrid.pool.submit_rows(Arc::clone(job)),
            Job::Layer(job, _) => hybrid.pool.submit(Arc::clone(job)),
        }
        let pairs = picks.iter().map(|pick| pick.rows.len()).sum();
        let rows = match (
            picks.iter().filter_map(|pick| pick.rows.first()).map(|(row, _)| *row).min(),
            picks.iter().filter_map(|pick| pick.rows.last()).map(|(row, _)| *row).max(),
        ) {
            (Some(first), Some(last)) => first..last + 1,
            _ => 0..0,
        };
        self.stats.cpu_experts += picks.len() as u64;
        self.stats.cpu_pairs += pairs as u64;
        Ok(WideCpu { layer, job: Some(job), held, pairs, rows, since })
    }

    /// Ends the CPU's part `cpu` of a layer of a wide step, whose job has run: gives its sums, lets
    /// the experts go from their RAM slots and times the work for the cost model.
    pub fn wide_cpu_end(&mut self, mut cpu: WideCpu) -> Result<WideSums, StoreError> {
        let Some(hybrid) = self.hybrid.as_mut() else {
            return Err(StoreError::Plan("no CPU half".into()));
        };
        let job = match cpu.job.take() {
            Some(job) if job.is_done() => job,
            job => {
                cpu.job = job;
                return Err(StoreError::Plan("the CPU's job of a wide step has not run".into()));
            }
        };
        let shape = hybrid.shapes[cpu.layer];
        let n = shape.n_embd as usize;
        let (begun, ended, busy) = job.times();
        self.stats.cpu_jobs += 1;
        self.stats.cpu_busy_ms += busy.as_secs_f64() * 1e3;
        if let Some(ended) = ended {
            let types = (shape.gate_ty, shape.down_ty);
            let time = ended.saturating_duration_since(begun);
            hybrid.model.record_wide(types, cpu.held.len(), cpu.pairs, time);
            let ms = |at: Instant| at.saturating_duration_since(cpu.since).as_secs_f32() * 1e3;
            self.stats.cpu_start_ms.push(ms(begun));
            self.stats.cpu_done_ms.push(ms(ended));
        }
        for expert in &cpu.held {
            self.ram.sets[cpu.layer].release(*expert);
        }
        self.stats.cpu_ms.push(cpu.since.elapsed().as_secs_f32() * 1e3);
        let (first, last) = (cpu.rows.start as usize, cpu.rows.end as usize);
        let sums = match job {
            Job::Rows(job) => Sums::Job(job, first * n..last * n),
            Job::Layer(job, rows) => {
                let part = job.sums().expect("the job has run");
                let mut sums = vec![0.0f32; (last - first) * n];
                for (j, row) in rows.iter().enumerate() {
                    let to = (*row as usize - first) * n;
                    sums[to..to + n].copy_from_slice(&part[j * n..(j + 1) * n]);
                }
                Sums::Own(sums)
            }
        };
        Ok(WideSums { rows: cpu.rows.clone(), sums })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_of_a_job_are_gathered_with_their_scales() {
        let n = 64;
        let n_rows = 3;
        let x: Vec<f32> = (0..n * n_rows).map(|i| (i as f32 * 0.37).sin()).collect();
        let act = crate::expert_store::cpu::quantize_activations(&x, n);
        let rows = [2u32, 0];
        let mut picked = Vec::new();
        for row in rows {
            picked.extend_from_slice(&x[row as usize * n..(row as usize + 1) * n]);
        }
        assert_eq!(
            gather(&act, n, n_rows, &rows),
            crate::expert_store::cpu::quantize_activations(&picked, n)
        );
    }
}
