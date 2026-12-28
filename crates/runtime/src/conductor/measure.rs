//! The warm-up and the measurement: what a step costs by its rows and cells,
//! and what a chain of a model's drafter takes, measured before the first
//! request.

use ares_core::timing::in_passes;

use super::*;

/// Two times of a step agree when they are this close.
const AGREE_WITHIN: f64 = 0.05;
/// The most passes over the short steps; two do where nothing disturbs them.
const MOST_PASSES: usize = 5;
/// Whether a step of `rows` rows that took `ms` at best in `runs` runs is worth another. The steps
/// of few rows are what the policy chooses between, and their first run may hold seconds of
/// compilation: they always run twice. One that takes seconds without it is left at that, for the
/// load's sake.
fn short(rows: u32, ms: f64, runs: usize) -> bool {
    ms <= 120.0 || rows <= 24 && (runs < 2 || ms <= 3000.0)
}

/// The rows the search for the bound begins with, and the least it bounds steps to.
const FEWEST_BOUND: u32 = 16;

/// The most rows up to `top` whose step stays within `longest_ms`, by `probe`, which runs a step
/// of so many rows and says what it took. From few rows up: a step is only run where the one of half
/// its rows stayed within the bound, so none takes more than twice as long, and as soon as one says
/// that `top` rows stay within it even at its price per row, which falls with the rows, `top` is it.
/// A fast device is done after one short step.
fn rows_in_reach<E>(
    top: u32,
    longest_ms: f64,
    mut probe: impl FnMut(u32) -> Result<f64, E>,
) -> Result<u32, E> {
    let (mut rows, mut reach) = (FEWEST_BOUND, FEWEST_BOUND);
    while rows < top {
        let mut ms = probe(rows)?;
        let all = |ms: f64| ms * f64::from(top) / f64::from(rows) <= longest_ms;
        if rows == FEWEST_BOUND && !all(ms) {
            // The first step holds the compilation of the kernels.
            ms = ms.min(probe(rows)?);
        }
        if all(ms) {
            return Ok(top);
        }
        if ms > longest_ms {
            return Ok(reach);
        }
        reach = rows;
        rows *= 2;
    }
    // Between the last size and `top` none is left to run but `top` itself.
    Ok(if reach < top && probe(top)? <= longest_ms { top } else { reach.min(top) })
}

impl Conductor {
    /// Runs steps before the first request: a few of one row, so lazily
    /// loaded kernels and first-use costs are paid, and then, unless the owner
    /// measures later ([`RuntimeConfig::warm_up_prices`]), the steps that
    /// measure what a step costs ([`Conductor::measure`]).
    pub(crate) fn warm_up(&mut self) -> Result<(), ExecError> {
        let Some(pages) = self.probe_pages(1) else { return Ok(()) };
        // These read token 0 at every position too, so the model learns from none of them: it
        // hears once that the made-up text begins and once that it is over.
        self.model.measuring(true);
        let first = (0..3).try_for_each(|_| self.probe(1, Probe::Prompt, &pages).map(|_| ()));
        pages.release(&mut self.pool);
        let warmed = match first {
            Ok(()) if self.config.warm_up_prices => self.measure_steps(),
            first => first,
        };
        self.model.measuring(false);
        warmed?;
        if !self.config.warm_up_prices {
            self.stats.reset();
        }
        Ok(())
    }

    /// Runs steps of every row count a window can have and of the sizes a
    /// prompt's piece comes in, which measure what a step costs on these
    /// devices (and, for a model with an MTP block, what each length of its
    /// chain costs). The measurements are the tables that drafts and pieces are
    /// decided from, in place of what they held: that of the rounds and that of
    /// the steps for prompts start as the same, and every step that runs
    /// corrects its own afterwards. The steps work in slot 0 on pages they take from the
    /// pool and give back, and the model learns nothing from them
    /// ([`Model::measuring`]). Call it while no request runs.
    pub(crate) fn measure(&mut self) -> Result<(), ExecError> {
        self.model.measuring(true);
        let measured = self.measure_steps();
        self.model.measuring(false);
        measured
    }

    /// [`Conductor::measure`] when the owner asks
    /// ([`crate::Runtime::measure_prices`]): refused while a request runs or
    /// waits, and a device that fails in it fails the engine, as in any step.
    pub(super) fn measure_now(&mut self) -> Result<(), crate::RuntimeError> {
        if let Some(why) = &self.failed {
            return Err(crate::RuntimeError::Thread(why.clone()));
        }
        if self.active > 0 || !self.waiting.is_empty() {
            return Err(crate::RuntimeError::Config(
                "requests run or wait: the price of a step is measured while none does".into(),
            ));
        }
        match self.measure() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.fail(error.to_string());
                Err(match error {
                    ExecError::Device { device, message } => {
                        crate::RuntimeError::Device { device, message }
                    }
                    other => crate::RuntimeError::Thread(other.to_string()),
                })
            }
        }
    }

    fn measure_steps(&mut self) -> Result<(), ExecError> {
        let (begun, first_step) = (Instant::now(), self.step_no);
        let window = if self.drafters.iter().any(|d| d.drafts > 0) {
            self.model.draft_rows().min(self.max_rows)
        } else {
            0
        };
        // The rows of the windows and of the rounds without drafts that the
        // sequences make up together, then the doublings up to a piece of
        // prompt. Prompts are read a piece at a time, so nothing above is run.
        let piece = self.model.prompt_rows().min(self.max_rows);
        let free = self.pool.free_pages().saturating_mul(self.config.cells_per_page);
        let top = piece.min(free).min(self.context_length);
        if top == 0 {
            return Ok(());
        }
        let Some(pages) = self.probe_pages(top) else { return Ok(()) };
        // Where a step may take only so long ([`RuntimeConfig::longest_step`]), prompts are read in
        // steps of as many rows as stay below it from here on.
        let reach = match self.config.longest_step {
            None => Ok(top),
            // Fewer rows than the search begins with are run as they are.
            Some(_) if top <= FEWEST_BOUND => Ok(top),
            Some(longest) => rows_in_reach(top, longest.as_secs_f64() * 1e3, |rows| {
                self.probe(rows, Probe::Prompt, &pages)
            }),
        };
        let bounded = match reach {
            Ok(reach) if reach < top => {
                self.max_rows = self.max_rows.min(reach);
                Some(reach)
            }
            Ok(_) => None,
            Err(error) => {
                pages.release(&mut self.pool);
                return Err(error);
            }
        };
        let top = bounded.unwrap_or(top);
        let mut sizes: Vec<u32> = (1..=window.max(self.config.max_slots.min(8)).min(top)).collect();
        let mut rows = 16;
        while rows < top {
            if rows > *sizes.last().expect("one row at least") {
                sizes.push(rows);
            }
            rows *= 2;
        }
        if top > *sizes.last().expect("one row at least") {
            sizes.push(top);
        }
        let steps = self.measure_sizes(&sizes, window, top, &pages);
        pages.release(&mut self.pool);
        let held = steps?;
        self.calibration = Some(Calibration {
            steps: (self.step_no - first_step) as u32,
            seconds: begun.elapsed().as_secs_f64(),
            step_ms: self.step_prices(),
            held,
            bounded,
            chain_ms: self.drafting.chains.iter().map(|c| c.points().collect()).collect(),
        });
        self.stats.reset();
        Ok(())
    }

    /// Measures a step of each of `sizes` rows (`window` of them a window
    /// that verifies drafts, at most `top`) and the chains of each drafter on
    /// `pages`, and sets the tables to them. Returns the sizes whose price was
    /// held to that of a size of more rows, with what they measured.
    fn measure_sizes(
        &mut self,
        sizes: &[u32],
        window: u32,
        top: u32,
        pages: &Sequence,
    ) -> Result<Vec<(u32, f64)>, ExecError> {
        // The steps of the sizes, the longest first: the devices come from a pause (the weights'
        // way from the drive), in which a card's clocks fall to a tenth, and need a second of
        // work to come up again. Then the steps that only draft: each drafter of the model, for
        // windows of 2 rows to the longest one sequence has, whose first row is the newest token
        // and the others the drafts the drafter makes.
        let mut steps: Vec<(u32, Probe)> = Vec::with_capacity(sizes.len());
        for &rows in sizes.iter().rev() {
            steps.push((rows, if rows <= window { Probe::Window } else { Probe::Prompt }));
        }
        for d in 0..self.drafters.len() {
            let longest =
                self.config.window_rows.min(window).min(top).min(self.drafters[d].drafts + 1);
            steps.extend((2..=longest).rev().map(|rows| (rows, Probe::Chain(d))));
        }
        // The short steps, which the policy chooses between, are measured in passes until two
        // times agree: a kernel that ran for the first time was compiled in that step, and a
        // driver may first give it code that it still improves. The long ones are measured
        // once. What other work on the machine adds is not the price of a step, and the steps
        // that run correct the table anyway.
        let mut times = in_passes(
            steps.len(),
            MOST_PASSES,
            AGREE_WITHIN,
            |step, ms, runs| short(steps[step].0, ms, runs),
            |step| {
                let (rows, shape) = steps[step];
                self.probe(rows, shape, pages)
            },
        )?;
        // The longest step is the one that found the clocks down and compiled the kernels. Where
        // its rows then cost more than those of the next, prompts would be read in smaller steps
        // from here on and never correct it: once more, also where it took seconds.
        if sizes.len() > 1 && times[0] / f64::from(steps[0].0) > times[1] / f64::from(steps[1].0) {
            times[0] = times[0].min(self.probe(steps[0].0, steps[0].1, pages)?);
        }
        let mut measured: Vec<(u32, f64)> = Vec::with_capacity(sizes.len());
        for (&(rows, shape), &ms) in steps.iter().zip(&times) {
            match shape {
                Probe::Chain(d) => self.drafting.chains[d].set(rows - 1, ms),
                _ => measured.push((rows, ms)),
            }
        }
        measured.reverse();
        let held = held_to_more_rows(&mut measured);
        for (rows, ms) in measured {
            self.prices.measured(rows, ms);
            self.prompt_prices.measured(rows, ms);
        }
        // The last probe left a window that nothing has committed.
        self.probe(1, Probe::Prompt, pages)?;
        Ok(held)
    }

    /// Pages of the pool for the steps that measure, `rows` cells of them;
    /// `None` when the pool has none free.
    fn probe_pages(&mut self, rows: u32) -> Option<Sequence> {
        let mut pages = Sequence::new();
        pages.append(&mut self.pool, u64::from(rows.max(1))).ok()?;
        Some(pages)
    }

    /// One step of `rows` rows of the sequence in slot 0, from position 0, on
    /// `pages`, shaped as `shape` says (a chain is a step that only drafts,
    /// for a window of `rows` rows). Returns the time of the step in
    /// milliseconds.
    pub(super) fn probe(
        &mut self,
        rows: u32,
        shape: Probe,
        pages: &Sequence,
    ) -> Result<f64, ExecError> {
        let mut ms = 0.0;
        let mut first = true;
        loop {
            // What was asked while the steps before ran is part of this step: a step
            // that pauses for a request goes on once its piece is done, and writing
            // the count it sees keeps a request that arrived meanwhile from pausing
            // every piece to the end.
            if let Some(asks) = &self.asks {
                self.asked = asks.load(std::sync::atomic::Ordering::Acquire) as u32;
            }
            let (piece, paused) = self.probe_piece(rows, shape, pages, first)?;
            ms += piece;
            // The steps that measure run made-up sequences of the engine's own: a check
            // that finds one wrong is the engine's failure.
            if let Some(fault) = self.output.faults.first() {
                return Err(ExecError::Device {
                    device: 0,
                    message: format!("a step that measures found a sequence wrong: {fault}"),
                });
            }
            if !paused {
                // A window leaves its rows for the next record to commit; a step that
                // only drafts leaves none.
                if shape == Probe::Window && rows > 1 {
                    self.pending_probe = Some(Commit {
                        row0: 0,
                        rows,
                        slot: 0,
                        accepted: 1,
                        position: 0,
                        tree: false,
                        path: Vec::new(),
                    });
                }
                return Ok(ms);
            }
            first = false;
        }
    }

    /// One piece of a step of the warm-up: writes its record and runs it on the
    /// devices. `first` is the probe's first piece: it carries the commit of the
    /// step before, and gives up a paused pass left in slot 0. A later piece
    /// resumes the pass this probe paused. Returns the piece's time in
    /// milliseconds and whether the model paused it.
    fn probe_piece(
        &mut self,
        rows: u32,
        shape: Probe,
        pages: &Sequence,
        first: bool,
    ) -> Result<(f64, bool), ExecError> {
        let cells = self.config.cells_per_page;
        let mut buffer = std::mem::take(&mut self.record);
        let used = {
            let count = rows.div_ceil(cells);
            let entries: Vec<u32> = pages.pages()[..count as usize]
                .iter()
                .map(|page| self.model.page_entry(page.0))
                .collect();
            let mut writer = RecordWriter::new(&mut buffer, self.step_no + 1, 1, rows)
                .expect("room for the rows");
            writer.asked(self.asked);
            if first {
                // This record says it for a request that ended paused: the next does not.
                self.give_up = false;
                writer.give_up_paused();
            }
            // A window of one row is certain, as it is in a round.
            let deferred = shape != Probe::Prompt && rows > 1;
            writer.segment(0, 0, rows, !deferred).expect("room for a segment");
            if let (Probe::Chain(drafter), true) = (shape, deferred) {
                writer.drafts_only();
                writer.model_drafts(drafter as u32 + 1).expect("room for the flag");
            }
            // Token 0 at every position, with the context such a text has.
            let zeros = vec![0; rows as usize];
            let mut state = self.spec.start();
            for position in 0..rows {
                state = self.spec.advance(state, &zeros[..=position as usize]);
                let context = self.spec.reduce(state, position);
                writer.row(Row { slot: 0, position, token: 0, context }).expect("room for a row");
            }
            if deferred {
                writer.runs(&[(0, rows)]).expect("room for a run");
                writer
                    .samplers((0..rows).map(|position| SampleParams::GREEDY.row(position)))
                    .expect("room for samplers");
            } else {
                writer.runs(&[(rows - 1, 1)]).expect("room for a run");
                writer.samplers([SampleParams::GREEDY.row(rows - 1)]).expect("room for a sampler");
            }
            // The window of the step before is committed by this one: a probe's, or the
            // windows the last request's step left (a request that ended with drafts in
            // its last step leaves them for the next record, which is the first probe when
            // the owner measures after it, #231).
            let previous: Vec<Commit> = if first {
                let mut previous = std::mem::take(&mut self.commits);
                previous.extend(self.pending_probe.take());
                previous
            } else {
                Vec::new()
            };
            writer.commits(&previous).expect("room for a commit");
            writer
                .updates(
                    [TableUpdate { slot: 0, first: 0, count }].into_iter(),
                    entries.into_iter(),
                )
                .expect("room for the page-table entries");
            // The adapters a request without `lora` starts with, on every row: the prices are
            // those of the model as it serves, deltas included.
            let scales = self.probe_lora_scales(rows);
            writer.lora_scales(self.lora_count(), &scales).expect("room for the LoRA scales");
            writer.finish().expect("room for the header")
        };
        self.hand_over(buffer, used);
        // The devices waited for the warm-up and not for the host between its steps.
        self.after_idle = true;
        let ms = self.run_on_devices(used)?;
        Ok((ms, self.output.paused))
    }
}

impl Conductor {
    /// The scales of a probe's `rows` rows: the adapters' starting scales, row after row.
    fn probe_lora_scales(&self, rows: u32) -> Vec<f32> {
        let Some(lora) = &self.lora else { return Vec::new() };
        (0..rows).flat_map(|_| lora.files.iter().map(|file| file.initial_scale)).collect()
    }
}

/// Holds the price of each size in `measured` (rows and milliseconds, the
/// rows rising) to the price of any size of more rows that measured less, and
/// returns the sizes held, with what they measured. A step of more rows does
/// the work of one of fewer and more: where it measured less, the step of
/// fewer rows waited for something that was not its own work (an expert read
/// from the drive that the larger step found in a tier), and the price of a
/// step is what it costs when it does not.
pub(super) fn held_to_more_rows(measured: &mut [(u32, f64)]) -> Vec<(u32, f64)> {
    let mut held = Vec::new();
    let mut least = f64::INFINITY;
    for (rows, ms) in measured.iter_mut().rev() {
        if *ms > least {
            held.push((*rows, *ms));
            *ms = least;
        }
        least = least.min(*ms);
    }
    held.reverse();
    held
}

#[cfg(test)]
mod tests {
    use super::{held_to_more_rows, rows_in_reach};

    const LONGEST_STEP_MS: f64 = 5_000.0;

    /// The rows found on a device whose step takes `ms` of its rows, and the sizes it ran.
    fn reach(top: u32, ms: impl Fn(u32) -> f64) -> (u32, Vec<u32>) {
        let mut ran = Vec::new();
        let rows = rows_in_reach::<()>(top, LONGEST_STEP_MS, |rows| {
            ran.push(rows);
            Ok(ms(rows))
        });
        (rows.unwrap(), ran)
    }

    #[test]
    fn a_slow_device_reads_prompts_in_steps_of_a_few_seconds() {
        // A card: one short step says that the usual size is quick.
        assert_eq!(reach(512, |rows| 12.0 + 0.4 * f64::from(rows)), (512, vec![16]));
        // An integrated GPU with a 27B: 0.3 s and 25 ms a row. 512 rows would take 13 s.
        let igpu = |rows: u32| 300.0 + 25.0 * f64::from(rows);
        let (rows, ran) = reach(512, igpu);
        assert_eq!((rows, ran.last()), (128, Some(&256)));
        assert!(igpu(rows) <= LONGEST_STEP_MS);
        assert!(ran.iter().all(|r| igpu(*r) <= 2.0 * LONGEST_STEP_MS));
        // One so slow that the fewest rows take longer: those.
        assert_eq!(reach(512, |rows| 600.0 * f64::from(rows)).0, 16);
        // A size between two doublings.
        assert_eq!(reach(100, |rows| 40.0 * f64::from(rows)), (100, vec![16]));
        assert_eq!(reach(40, |rows| 140.0 * f64::from(rows)), (32, vec![16, 16, 32, 40]));
    }

    #[test]
    fn the_compilation_in_a_first_step_is_not_its_price() {
        let mut first = true;
        let rows = rows_in_reach::<()>(512, LONGEST_STEP_MS, |rows| {
            let compiled = if std::mem::take(&mut first) { 4_000.0 } else { 0.0 };
            Ok(compiled + 10.0 + 0.5 * f64::from(rows))
        });
        assert_eq!(rows, Ok(512));
    }

    #[test]
    fn a_size_that_measured_more_than_a_larger_one_is_held_to_its_price() {
        // Flash-Next on two cards with the tiers cold, 2026-11-25.
        let mut measured =
            vec![(1, 22.9), (2, 118.7), (3, 166.4), (4, 102.5), (8, 80.9), (16, 158.4)];
        let held = held_to_more_rows(&mut measured);
        assert_eq!(held, [(2, 118.7), (3, 166.4), (4, 102.5)]);
        assert_eq!(measured, [(1, 22.9), (2, 80.9), (3, 80.9), (4, 80.9), (8, 80.9), (16, 158.4)]);
        let mut rising = vec![(1, 15.0), (2, 15.5), (8, 16.0), (16, 30.0)];
        assert!(held_to_more_rows(&mut rising).is_empty());
        assert_eq!(rising, [(1, 15.0), (2, 15.5), (8, 16.0), (16, 30.0)]);
    }
}
