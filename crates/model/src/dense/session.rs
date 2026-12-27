//! A model on the runtime's executor, driven one step at a time without the
//! conductor: the device threads, the links and the step record are the real
//! ones, the bookkeeping is the least that a few sequences need (every
//! sequence owns its pages from the start). Tests and measurements use it to
//! see the picks and the timing of every step, on one device or several.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_gpu::{ENTRY_CELLS, GpuDevice};
use ares_runtime::{
    Backend, Commit, Executor, FREED_PER_RECORD, GpuConfig, GpuExecutor, GraphCounts, Model, Pick,
    RecordWriter, Row, RuntimeError, StepMeta, StepOutput, TableUpdate,
};

use ares_sampler::{LogprobOut, Logprobs, SampleParams};

use super::runtime::Dense;
use crate::dense::DenseArchitecture;

/// The rows of one sequence in a step.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    /// The sequence's slot.
    pub slot: u32,
    /// The position of the first row.
    pub position: u32,
    pub tokens: &'a [u32],
    /// Whether every row is certain to be accepted; otherwise the rows are a
    /// draft window, and [`Session::accept`] says how many count.
    pub direct: bool,
    /// Whose logits are wanted.
    pub wanted: Wanted,
}

/// Which rows of a sequence's rows get their logits picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    None,
    Last,
    All,
}

/// What a step reports besides the picks ([`Session::step_scored`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Scoring<'a> {
    /// The most probable tokens every wanted row reports with their
    /// log-probabilities (up to [`ares_sampler::LOGPROBS_MAX`]), from the
    /// model's own distribution; 0 for none.
    pub top: u8,
    /// The logits to hand back: `(wanted row, token)`, the wanted row by its
    /// place among the step's wanted rows.
    pub scores: &'a [(u32, u32)],
}

/// The picks of a step with what [`Scoring`] asked for.
#[derive(Clone, Copy, Debug)]
pub struct Scored<'a> {
    pub picks: &'a [Pick],
    /// One record per pick when [`Scoring::top`] asked for any.
    pub logprobs: &'a [LogprobOut],
    /// The logits [`Scoring::scores`] named, in order, as the model computed
    /// them.
    pub scores: &'a [f32],
}

/// What a step took.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTime {
    /// From handing the step to the devices to having their results.
    pub wall: Duration,
    /// Device time of the slowest device, from the upload of the record to the
    /// end of its last kernel.
    pub device: Duration,
}

/// A model on its devices, stepped by hand.
pub struct Session<A: DenseArchitecture> {
    model: Arc<Dense<A>>,
    /// The executor on the devices' backend.
    exec: Box<dyn Executor>,
    out: StepOutput,
    step: u64,
    table_stride: u32,
    /// Per slot: the table entries the devices have.
    entries_sent: Vec<u32>,
    /// The outcome of the last step's draft windows, for the next record.
    commits: Vec<Commit>,
    /// The draft windows of the last step: first row, rows, slot, first cell.
    windows: Vec<(u32, u32, u32, u32)>,
    last: StepTime,
    /// The LoRA scales the session's steps use (the adapters' initial scales).
    lora_scales: Vec<f32>,
    /// Per-row scales for the next step, `rows * adapters` in row-major order, when set.
    lora_row_scales: Option<Vec<f32>>,
}

impl<A: DenseArchitecture> std::fmt::Debug for Session<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").field("model", &self.model).finish_non_exhaustive()
    }
}

impl<A: DenseArchitecture> Session<A> {
    /// Opens `model` on `devices` for `slots` sequences of up to `cells`
    /// positions each, leaving `headroom` bytes of each device unreserved.
    pub fn start<D: GpuDevice>(
        model: Arc<Dense<A>>,
        devices: Vec<D>,
        slots: u32,
        cells: u32,
        headroom: u64,
    ) -> Result<Self, RuntimeError>
    where
        D::Gpu: Backend,
    {
        let table_stride = cells.div_ceil(ENTRY_CELLS).max(1);
        let pages = slots * table_stride;
        let layout = model.page_layout(ENTRY_CELLS);
        let config = GpuConfig {
            max_slots: slots,
            table_stride,
            spin: Duration::from_millis(2),
            vram_headroom: headroom,
            ram_limit: 1 << 30,
            ram_shared: false,
            ram_visible: None,
            pages,
            page_bytes: (0..model.devices())
                .map(|d| layout.bytes_per_page(d) * u64::from(pages))
                .collect(),
            cells_per_page: ENTRY_CELLS,
            // A session steps by hand, without a conductor that takes
            // checkpoints.
            checkpoints: 0,
            profile: None,
        };
        let lora_scales = model
            .lora()
            .map_or_else(Vec::new, |l| l.files.iter().map(|f| f.initial_scale).collect());
        let exec = Box::new(GpuExecutor::<D::Gpu>::start(model.clone(), devices, config)?);
        Ok(Self {
            model,
            exec,
            out: StepOutput::default(),
            step: 0,
            table_stride,
            entries_sent: vec![0; slots as usize],
            commits: Vec::new(),
            windows: Vec::new(),
            last: StepTime::default(),
            lora_scales,
            lora_row_scales: None,
        })
    }

    /// The model.
    pub fn model(&self) -> &Arc<Dense<A>> {
        &self.model
    }

    /// Sets the LoRA scales applied to every row of the steps that follow, in the adapters'
    /// order (their initial scales by default).
    pub fn set_lora_scales(&mut self, scales: &[f32]) {
        self.lora_scales = scales.to_vec();
    }

    /// Sets the per-row LoRA scales of the next step only, `rows * adapters` in row-major
    /// order (one row's adapters after another); `None` returns to [`Session::set_lora_scales`].
    pub fn set_lora_row_scales(&mut self, scales: Option<Vec<f32>>) {
        self.lora_row_scales = scales;
    }

    /// Runs one step with the rows of `parts` and returns the picks of the
    /// wanted rows, in order. The draft windows of the step before must have
    /// been settled with [`Session::accept`].
    pub fn step(&mut self, parts: &[Rows<'_>]) -> Result<&[Pick], RuntimeError> {
        Ok(self.step_scored(parts, Scoring::default())?.picks)
    }

    /// [`Session::step`], with the most probable tokens of every wanted row
    /// and the logits `scoring` names: what the measurements of quality need
    /// (log-probabilities, perplexity, divergence from another build).
    pub fn step_scored(
        &mut self,
        parts: &[Rows<'_>],
        scoring: Scoring<'_>,
    ) -> Result<Scored<'_>, RuntimeError> {
        let config = |m: String| RuntimeError::Config(m);
        if !self.windows.is_empty() {
            return Err(config("the draft windows of the last step were not settled".into()));
        }
        let n_rows: usize = parts.iter().map(|p| p.tokens.len()).sum();
        let full = |e: ares_runtime::RecordFull| RuntimeError::Config(e.to_string());
        let used = {
            let mut writer = RecordWriter::new(
                self.exec.record(),
                self.step + 1,
                parts.len() as u32,
                n_rows as u32,
            )
            .map_err(full)?;
            let mut runs = Vec::new();
            let mut updates = Vec::new();
            let mut freed = Vec::new();
            let mut row0 = 0u32;
            for part in parts {
                let n = part.tokens.len() as u32;
                let slot = part.slot as usize;
                if slot >= self.entries_sent.len() {
                    return Err(config(format!(
                        "slot {} of {}",
                        part.slot,
                        self.entries_sent.len()
                    )));
                }
                writer.segment(part.slot, part.position, n, part.direct).map_err(full)?;
                for (i, token) in part.tokens.iter().enumerate() {
                    let position = part.position + i as u32;
                    writer
                        .row(Row { slot: part.slot, position, token: *token, context: 0 })
                        .map_err(full)?;
                }
                match part.wanted {
                    Wanted::None => {}
                    Wanted::Last => runs.push((row0 + n - 1, 1)),
                    Wanted::All => runs.push((row0, n)),
                }
                // The pages the rows reach that the devices do not know yet.
                let need = (part.position + n).div_ceil(ENTRY_CELLS);
                if need > self.table_stride {
                    return Err(config(format!(
                        "position {} is past the {} cells of a sequence",
                        part.position + n,
                        self.table_stride * ENTRY_CELLS
                    )));
                }
                // A sequence that starts again in a slot leaves its pages.
                if part.position == 0 {
                    freed.extend(
                        (0..self.entries_sent[slot])
                            .map(|entry| part.slot * self.table_stride + entry),
                    );
                    self.entries_sent[slot] = 0;
                    freed.truncate(FREED_PER_RECORD);
                }
                let sent = self.entries_sent[slot];
                if need > sent {
                    updates.push(TableUpdate { slot: part.slot, first: sent, count: need - sent });
                    self.entries_sent[slot] = need;
                }
                if !part.direct {
                    self.windows.push((row0, n, part.slot, part.position));
                }
                row0 += n;
            }
            writer.runs(&runs).map_err(full)?;
            if scoring.top > 0 {
                let picked: u32 = runs.iter().map(|r| r.1).sum();
                let params = SampleParams {
                    logprobs: Logprobs { top: scoring.top, chosen: true, after_chain: false },
                    ..SampleParams::GREEDY
                };
                writer.samplers((0..picked).map(|_| params.row(0))).map_err(full)?;
            }
            if !scoring.scores.is_empty() {
                writer.scores(scoring.scores).map_err(full)?;
            }
            writer.commits(&self.commits).map_err(full)?;
            let (model, stride) = (&self.model, self.table_stride);
            writer
                .updates(
                    updates.iter().copied(),
                    updates.iter().flat_map(|u| {
                        (u.first..u.first + u.count)
                            .map(move |entry| model.page_entry(u.slot * stride + entry))
                    }),
                )
                .map_err(full)?;
            writer.freed(&freed).map_err(full)?;
            let lora = self.model.lora_count();
            if lora > 0 {
                let scales = match self.lora_row_scales.take() {
                    Some(scales) => scales,
                    None => {
                        let mut scales = Vec::with_capacity(n_rows * lora as usize);
                        for _ in 0..n_rows {
                            scales.extend_from_slice(&self.lora_scales);
                        }
                        scales
                    }
                };
                writer.lora_scales(lora, &scales).map_err(full)?;
            }
            writer.finish().map_err(full)?
        };
        self.commits.clear();
        self.step += 1;
        let begun = Instant::now();
        let device = |e: ares_runtime::ExecError| RuntimeError::Config(e.to_string());
        self.exec
            .dispatch(&StepMeta {
                step: self.step,
                record_bytes: used,
                after_idle: false,
                conductor_ns: 0,
            })
            .map_err(device)?;
        self.exec.collect(Duration::from_millis(100), &mut self.out).map_err(device)?;
        self.last = StepTime {
            wall: begun.elapsed(),
            device: Duration::from_nanos(
                self.out.devices.iter().map(|d| d.device_ns).max().unwrap_or(0),
            ),
        };
        Ok(Scored {
            picks: &self.out.picks,
            logprobs: &self.out.logprobs,
            scores: &self.out.scores,
        })
    }

    /// Settles the draft windows of the last step: `accepted[i]` rows of the
    /// `i`-th of them count. The devices commit them with the next step.
    pub fn accept(&mut self, accepted: &[u32]) -> Result<(), RuntimeError> {
        if accepted.len() != self.windows.len() {
            return Err(RuntimeError::Config(format!(
                "{} outcomes for {} draft windows",
                accepted.len(),
                self.windows.len()
            )));
        }
        for ((row0, rows, slot, position), accepted) in self.windows.drain(..).zip(accepted) {
            self.commits.push(Commit {
                row0,
                rows,
                slot,
                accepted: *accepted,
                position,
                tree: false,
                path: Vec::new(),
            });
        }
        Ok(())
    }

    /// What the last step took.
    pub fn last_time(&self) -> StepTime {
        self.last
    }

    /// How far the last step said it had got as the devices' waits went through it, from 0
    /// to 1 (`dense/part/progress.rs`); `None` for a step that said nothing (one of few rows
    /// or of decode).
    pub fn last_share(&self) -> Option<f64> {
        self.exec.step_share()
    }

    /// How each device has run pieces of its steps as CUDA graphs so far, as of the last
    /// step.
    pub fn graph_counts(&self) -> Vec<GraphCounts> {
        self.out.devices.iter().map(|d| d.graphs).collect()
    }
}

impl<A: DenseArchitecture> Drop for Session<A> {
    fn drop(&mut self) {
        self.exec.shutdown();
    }
}
