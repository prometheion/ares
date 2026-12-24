//! The warm-up and the measurement: what a step costs by its rows and cells,
//! and what a chain of a model's drafter takes, measured before the first
//! request.

use super::*;

impl Conductor {
    /// Runs steps before the first request: a few of one row, so lazily
    /// loaded kernels and first-use costs are paid, and then, unless the owner
    /// measures later ([`RuntimeConfig::warm_up_prices`]), the steps that
    /// measure what a step costs ([`Conductor::measure`]).
    pub(crate) fn warm_up(&mut self) -> Result<(), ExecError> {
        let Some(pages) = self.probe_pages(1) else { return Ok(()) };
        // Every probe before the first request runs made-up text (token 0 at every position):
        // the model must not learn from it, nor let its expert store follow those picks.
        self.model.measuring(true);
        let first = (0..3).try_for_each(|_| self.probe(1, Probe::Prompt, &pages).map(|_| ()));
        pages.release(&mut self.pool);
        if let Err(error) = first {
            self.model.measuring(false);
            return Err(error);
        }
        if self.config.warm_up_prices {
            self.measure()?;
        } else {
            self.model.measuring(false);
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
        // The fastest of two for the steps the policy chooses between, which
        // are short and many; the long ones are measured once. What other work
        // on the machine adds is not the price of a step, and the steps that
        // run correct the table anyway.
        let window_shape = self.model.draft_window_rows().min(window);
        let mut measured = Vec::with_capacity(sizes.len());
        for &rows in sizes {
            let reps = if rows <= 24 { 2 } else { 1 };
            let shape = if rows <= window_shape { Probe::Window } else { Probe::Prompt };
            let mut fastest = f64::INFINITY;
            for _ in 0..reps {
                fastest = fastest.min(self.probe(rows, shape, pages)?);
            }
            measured.push((rows, fastest));
        }
        let held = held_by_shape(&mut measured, window_shape);
        for (rows, ms) in measured {
            self.prices.measured(rows, ms);
            self.prompt_prices.measured(rows, ms);
        }
        // Each drafter of the model: steps that only draft, for windows of 2
        // rows to the longest one sequence has, whose first row is the newest
        // token and the others the drafts the drafter makes.
        for d in 0..self.drafters.len() {
            let longest =
                self.config.window_rows.min(window).min(top).min(self.drafters[d].drafts + 1);
            for links in 1..longest {
                let mut fastest = f64::INFINITY;
                for _ in 0..2 {
                    fastest = fastest.min(self.probe(links + 1, Probe::Chain(d), pages)?);
                }
                self.drafting.chains[d].set(links, fastest);
            }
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

/// Holds the measurements of the two shapes of step apart, each to the price
/// of a size of more rows of its own shape: windows of at most `window` rows
/// and prompt steps of more. A prompt step reads all its rows together, where
/// a window verifies its rows one after the other (DeepSeek-V4.1's DSpark
/// window of six rows measured 439 ms where a prompt step of sixteen measured
/// 228 ms at load), so neither is the other with more rows.
pub(super) fn held_by_shape(measured: &mut [(u32, f64)], window: u32) -> Vec<(u32, f64)> {
    let split = measured.partition_point(|(rows, _)| *rows <= window);
    let mut held = held_to_more_rows(&mut measured[..split]);
    held.extend(held_to_more_rows(&mut measured[split..]));
    held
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
    use super::{held_by_shape, held_to_more_rows};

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

    #[test]
    fn a_window_step_is_not_held_to_a_cheaper_prompt_step() {
        // DeepSeek-V4.1 with DSpark on one RTX 2080 Ti at load, 2026-12-23:
        // windows of four to six rows (serial verification) beside prompt
        // steps of sixteen rows read together.
        let mut measured = vec![
            (1, 73.3),
            (2, 145.9),
            (3, 217.9),
            (4, 291.5),
            (5, 363.9),
            (6, 439.4),
            (16, 228.2),
            (32, 303.3),
        ];
        let held = held_by_shape(&mut measured, 6);
        assert!(held.is_empty(), "{held:?}");
        assert_eq!(measured[3..6], [(4, 291.5), (5, 363.9), (6, 439.4)]);
        // Each shape still holds a size that measured more than a larger one
        // of its own shape.
        let mut measured = vec![(4, 300.0), (5, 200.0), (16, 300.0), (32, 180.0)];
        let held = held_by_shape(&mut measured, 6);
        assert_eq!(held, [(4, 300.0), (16, 300.0)]);
        assert_eq!(measured, [(4, 200.0), (5, 200.0), (16, 180.0), (32, 180.0)]);
    }
}
