//! The step record: written for the parts of a step, run on the devices, and
//! the paused step that goes on.

use super::*;
use crate::cache::Incoming;

impl Conductor {
    /// Hands the record of `used` bytes to the devices and waits for them to
    /// run it: the one round trip of every step (a step of rows, the step that
    /// only drafts, a step of the warm-up), which the watchdog sees
    /// ([`Heartbeat`]). Returns what the step took in milliseconds: the
    /// executor's own time when it knows it, else the host's from the dispatch
    /// to the end of the wait.
    pub(super) fn run_on_devices(&mut self, used: usize) -> Result<f64, ExecError> {
        let t_dispatch = Instant::now();
        self.step_no += 1;
        let mut meta = StepMeta {
            step: self.step_no,
            record_bytes: used,
            after_idle: self.after_idle,
            conductor_ns: 0,
        };
        if let (false, Some(done)) = (self.after_idle, self.last_done_ns) {
            meta.conductor_ns = self.clock.now_ns().saturating_sub(done);
            self.stats.record(Phase::Turnaround, meta.conductor_ns);
        }
        self.after_idle = false;
        // An executor that knows nothing of faults leaves none behind from a step before.
        self.output.faults.clear();
        self.heartbeat.begin();
        let dispatched = self.exec.dispatch(&meta);
        // A test holds the step as a device that does not come back would.
        while self.hold.as_ref().is_some_and(|file| file.exists()) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let t_wait = Instant::now();
        // A step of one prompt that runs long: its request hears how far the
        // step has got while it runs, from a model that says so. A model may say
        // nothing for the first seconds of a step (its first piece waits for the
        // drive), so the conductor looks as long as the step runs.
        let reporting = self.reporting_step();
        // A step may run long (a prompt, a mixture that streams its experts from the drive, a
        // device that is stuck): the statistics are kept for a monitor that asks meanwhile, as
        // they were when the step began and then every second (#311).
        if dispatched.is_ok() {
            self.publish_due();
            while !self.exec.wait_for_step(self.config.conductor_spin, progress::LOOK) {
                if let Some((slot, rows)) = reporting {
                    self.report_step_share(slot, rows);
                }
                self.publish_due();
            }
        }
        let collected = dispatched
            .and_then(|()| self.exec.collect(self.config.conductor_spin, &mut self.output));
        self.heartbeat.end();
        let woke = collected?;
        let t_back = Instant::now();
        self.stats.record(Phase::Dispatch, (t_wait - t_dispatch).as_nanos() as u64);
        self.stats.record(Phase::Wait, (t_back - t_wait).as_nanos() as u64);
        self.stats.counters.conductor_wakes.record(woke);
        self.last_done_ns = self.output.devices.iter().map(|d| d.finished_at_ns).max();
        let step_ms = (t_back - t_dispatch).as_secs_f64() * 1e3;
        Ok(self.output.step_ms.take().unwrap_or(step_ms))
    }

    /// Takes places for the checkpoints due inside the rows of the planned parts.
    /// The anchor first, then the others a conversation goes on from
    /// ([`Incoming`]), the latest first: when the memory holds fewer places than are
    /// due, the checkpoints nearest the step's end are the ones a following turn
    /// resumes from (after steps cut at each, a later save would push an earlier out).
    pub(super) fn reserve_inner(&mut self) {
        self.inner.clear();
        let Some(cache) = &mut self.cache else { return };
        cache.plan_saves();
        // Those a conversation goes on from come before the others.
        let mut due: Vec<_> = (self.inner_due.iter().rev())
            .filter(|(slot, _)| self.parts.iter().any(|p| p.slot == *slot))
            .filter_map(|&(slot, at)| {
                let a = self.slots[slot as usize].as_ref()?;
                Some((slot, at, a.owner, cache.incoming(a.owner, a.prompt_len, &a.boundaries, at)))
            })
            .collect();
        due.sort_by_key(|(.., incoming)| match incoming {
            Incoming::Anchor => 0,
            Incoming::Before | Incoming::Root => 1,
            _ => 2,
        });
        // Of those before a prompt's last message the last one is where another message parts. The
        // step takes all its places before it runs, and as such the others would push out what the
        // steps before it left, which lies spread over the prompt (#483). That is only for taking
        // places: the commit asks again what each is ([`Cache::incoming`]).
        let mut last = Vec::new();
        for (.., owner, incoming) in due.iter_mut().filter(|d| d.3 == Incoming::Before) {
            match last.contains(owner) {
                true => *incoming = Incoming::Plain,
                false => last.push(*owner),
            }
        }
        for (slot, position, owner, incoming) in due {
            let (place, dropped) = cache.reserve(incoming, owner, position);
            self.stats.counters.checkpoints_dropped += u64::from(dropped);
            if let Some(place) = place {
                self.inner.push(crate::InnerSave { slot, place, position: position as u32 });
            }
        }
        self.inner.sort_unstable_by_key(|save| (save.slot, save.position));
    }

    /// Gives back the places taken for checkpoints inside a step that will not run.
    pub(super) fn release_inner(&mut self, saves: Vec<crate::InnerSave>) {
        if let Some(cache) = &mut self.cache {
            for save in saves {
                cache.unreserve(save.place);
            }
        }
    }

    /// Tells the model the drafted nodes of a tree window of this round, before
    /// the step that verifies them is handed to the devices.
    fn draft_ahead(&self) {
        if !self.model.draft_trees() {
            return;
        }
        let mut nodes = Vec::new();
        for part in &self.parts {
            if !matches!(part.kind, PartKind::Window) {
                continue;
            }
            let Some(a) = self.slots[part.slot as usize].as_ref() else { continue };
            if a.tree_layout.is_none() && a.draft.is_empty() {
                continue;
            }
            let Some(&newest) = a.tokens.last() else { continue };
            if a.tree_layout.is_some() {
                for node in &a.tree_nodes {
                    let before = if node.parent >= 0 {
                        a.tree_nodes.get(node.parent as usize).map_or(newest, |p| p.token)
                    } else {
                        newest
                    };
                    let chance = if node.chance.is_nan() { 0.0 } else { node.chance };
                    nodes.push((before, node.token, chance.clamp(0.0, 1.0)));
                }
            } else {
                // A chain of a model drafter or the n-gram drafter: its path's
                // tokens and cumulative chances.
                let cond: &[f64] =
                    if a.model_drafter.is_some() { &a.model_chances } else { &a.ngram_chances };
                let mut before = newest;
                let mut reach = 1.0f32;
                for (i, &token) in a.draft.iter().enumerate() {
                    let chance = cond.get(i).copied().unwrap_or(1.0);
                    let chance = if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) } as f32;
                    reach *= chance;
                    nodes.push((before, token, reach));
                    before = token;
                }
            }
        }
        if !nodes.is_empty() {
            self.model.draft_ahead(&nodes);
        }
    }

    /// Runs the step whose record (`used` bytes) is written, for `turn`, with
    /// `generating` sequences generating and `chain_ms` milliseconds of the
    /// drafters' step before it; `observe` lets its time teach the prices. A
    /// step the model paused keeps its part for later and commits nothing.
    pub(super) fn run_record(
        &mut self,
        began: Instant,
        used: usize,
        turn: Turn,
        generating: u32,
        chain_ms: f64,
        observe: bool,
    ) {
        // What the step carries: every row and the cells it reads.
        let load = self.parts.iter().fold(Load::default(), |load, part| {
            load.plus(match part.kind {
                PartKind::Prefill { .. } => load_of(self.span, part.from, part.rows),
                PartKind::Window => {
                    let a = self.slots[part.slot as usize].as_ref();
                    window_load(self.span, part, a.is_some_and(|a| a.tree_layout.is_some()))
                }
            })
        });
        self.draft_ahead();
        // The expert counts before the step, or before its drafters' step.
        let experts_before = self.experts_before.take().or_else(|| self.model.expert_counts());
        // The devices.
        let step_ms = match self.run_on_devices(used) {
            Ok(ms) => ms,
            Err(error) => return self.fail(error.to_string()),
        };
        // The sequences a check found wrong in the step: their requests end after the step's
        // bookkeeping, the others go on.
        let faulted = self.faulted();
        // The first round behind a prompt fetches the experts the prompt's step took the
        // slots of, however few rows it has: what it takes is no price of its size.
        let prompt = self.parts.iter().any(|p| matches!(p.kind, PartKind::Prefill { .. }));
        let behind_prompt = std::mem::replace(&mut self.prompt_ran, prompt) && !prompt;
        let refills = behind_prompt && self.model.steps_wait_for_fetches();
        // A step the model paused, or one that went on where it was paused, did
        // part of its rows' work.
        if observe && !self.output.paused && !refills {
            let prices = if prompt { &mut self.prompt_prices } else { &mut self.prices };
            prices.observe(load, step_ms);
        }
        self.tally_prompt_pace(step_ms);
        // The round took its chains and its rows.
        let step_ms = step_ms + chain_ms;
        let waiting = self.prompt_rows.iter().any(|rows| *rows > 0);
        if let Turn::Piece { .. } = turn {
            // The generating sequences that rode along got a token each.
            let riders = self.parts.iter().filter(|p| matches!(p.kind, PartKind::Window)).count();
            let riding = if generating > 0 { riders as f64 / f64::from(generating) } else { 0.0 };
            // A request in line waits for a place that a generating one gives back.
            let crowded = !self.waiting.is_empty();
            let standing = self.standing();
            self.share.prompts_ran(step_ms, riding, generating, crowded, standing);
            // While a pass is paused the step is another prompt's: one that goes on is taken out.
            self.pass_lead_ms += if self.paused.is_some() { -step_ms } else { step_ms };
        }
        let last_done = self.last_done_ns.unwrap_or(0);
        for (device, times) in self.output.devices.iter().enumerate() {
            let notice = if times.finished_at_ns == last_done {
                self.clock.now_ns().saturating_sub(last_done)
            } else {
                0
            };
            self.stats.record_device(device, times, notice);
        }
        self.count_experts(experts_before);
        if self.output.paused {
            // The model stopped between two pieces of the step: its rows run again
            // later, alone, and go on there. What the record carried for the step
            // before (its windows' commits) has been done.
            if self.parts.len() != 1 {
                return self.fail("the model paused a step of several sequences".into());
            }
            let part = self.parts[0];
            // What the pass has done so far is the request's progress.
            if self.reporting_step().is_some() {
                self.report_step_share(part.slot, part.rows);
            }
            self.paused = Some(part);
            self.hold_images(part);
            self.paused_inner = std::mem::take(&mut self.inner);
            self.paused_due = self.inner_due.iter().filter(|d| d.0 == part.slot).copied().collect();
            self.commits.clear();
            // A paused step whose sequence is wrong is given up with its request.
            self.end_faulted(&faulted);
            self.stats.counters.steps_paused += 1;
            self.stats.record(Phase::Step, began.elapsed().as_nanos() as u64);
            self.stats.counters.steps += 1;
            return;
        }

        // The paused step has run to its end (or another step ran while it waits).
        if self.paused.is_none() {
            self.paused_images.clear();
        }
        let t_commit = Instant::now();
        self.commit(&faulted);
        self.end_faulted(&faulted);
        self.stats.record(Phase::Commit, t_commit.elapsed().as_nanos() as u64);
        if turn == Turn::Round {
            // What the round gave each generating sequence teaches the share
            // the rate of rounds.
            let windows = self.parts.iter().filter(|p| matches!(p.kind, PartKind::Window)).count();
            let tokens = f64::from(self.round_tokens) / windows.max(1) as f64;
            self.share.round_ran(step_ms, tokens, generating, waiting);
        }

        let t_events = Instant::now();
        self.deliver();
        self.stats.record(Phase::Events, t_events.elapsed().as_nanos() as u64);
        self.stats.record(Phase::Step, began.elapsed().as_nanos() as u64);
        self.stats.counters.steps += 1;
    }

    /// Runs the step the model paused again, alone, for at most `budget_ms`
    /// milliseconds before the model may pause it again (0: as long as it takes):
    /// the same rows, whose cells are claimed already; the model goes on where it
    /// stopped.
    pub(super) fn resume(&mut self, began: Instant, budget_ms: u32) {
        let Some(part) = self.paused.take() else { return };
        if !part.replay {
            self.last_pass = Some(part);
        }
        if !self.slots[part.slot as usize].as_ref().is_some_and(|a| a.seq == part.seq) {
            self.paused_images.clear();
            self.give_up = true;
            let saves = std::mem::take(&mut self.paused_inner);
            self.release_inner(saves);
            return;
        }
        // The checkpoints inside its rows were named when it began; the model keeps them.
        self.inner = std::mem::take(&mut self.paused_inner);
        self.inner_due.extend(std::mem::take(&mut self.paused_due));
        let t_write = Instant::now();
        self.parts.clear();
        self.parts.push(part);
        if let Some(cache) = &mut self.cache {
            cache.settle_leaving(&mut self.pool, &mut *self.exec);
        }
        if let Err(message) = self.make_room() {
            return self.fail(message);
        }
        if self.parts.is_empty() {
            return;
        }
        let used = match self.write_record(RecordKind::Resume { pause_ms: budget_ms }) {
            Ok(used) => used,
            Err(message) => return self.fail(message),
        };
        self.stats.record(Phase::Write, t_write.elapsed().as_nanos() as u64);
        let generating = self.generating_besides(Some(part.slot as usize));
        let turn = Turn::Piece { rows: part.rows };
        self.run_record(began, used, turn, generating, 0.0, false);
    }

    /// Runs a record without rows when the cache has saves that wait for the
    /// next record, as the engine ends: the request's end state is saved with
    /// the record after its last step (after the commit of that step's
    /// windows, which the record carries too), and when the engine ends that
    /// record never came, so the drain left the state out and the next turn of
    /// the last conversation resumed at its prompt's anchor after a restart
    /// (#81). The record carries the commit of the step before and the copies;
    /// a device part runs nothing of the model for it. It costs one round trip
    /// and the copies, a few milliseconds before the drain, and runs only with
    /// a level on SSD: without one the drain writes nothing and the places go
    /// with the engine, so every unload would pay for a copy thrown away.
    pub(super) fn copies_alone(&mut self) {
        if self.cache.as_ref().is_some_and(Cache::has_saves_for_the_drive) {
            self.record_alone();
        }
    }

    /// Runs a record without rows: the start of a step alone, with the commit of the step
    /// before, what the model's drafter follows of it, and the copies that wait for a record.
    /// As before any record, what leaves the devices has left, and a save whose place finds no
    /// room in the RAM limit is given up.
    pub(super) fn record_alone(&mut self) {
        self.parts.clear();
        self.inner.clear();
        if let Some(cache) = &mut self.cache {
            cache.settle_leaving(&mut self.pool, &mut *self.exec);
        }
        if let Err(message) = self.make_room() {
            return self.fail(message);
        }
        let used = match self.write_record(RecordKind::Round { pause_ms: 0 }) {
            Ok(used) => used,
            Err(message) => return self.fail(message),
        };
        match self.run_on_devices(used) {
            // The windows of the last step are committed now.
            Ok(_) => self.commits.clear(),
            Err(error) => self.fail(error.to_string()),
        }
    }

    /// Writes the step record for the parts in `self.parts`, of the `kind`
    /// it is (see [`RecordKind`]), and hands it to the executor. Returns its
    /// length in bytes. The commit of the step before goes with whichever
    /// comes first.
    ///
    /// The record is written into the conductor's own buffer
    /// ([`Conductor::record`]), so that its parts below borrow the conductor
    /// beside the writer, and copied into the executor's once it is whole.
    pub(super) fn write_record(&mut self, kind: RecordKind) -> Result<usize, String> {
        let mut buffer = std::mem::take(&mut self.record);
        let written = self.write_record_into(&mut buffer, kind);
        match written {
            Ok(used) => self.hand_over(buffer, used),
            Err(_) => self.record = buffer,
        }
        let used = written?;
        self.fill_stage();
        Ok(used)
    }

    /// Copies the record written into `buffer` (the conductor's own, taken out of
    /// [`Conductor::record`] for the write), its first `used` bytes, into the executor's, and
    /// puts the buffer back.
    pub(super) fn hand_over(&mut self, buffer: Vec<u8>, used: usize) {
        self.exec.record()[..used].copy_from_slice(&buffer[..used]);
        self.record = buffer;
    }

    /// [`Conductor::write_record`] into `buffer`.
    fn write_record_into(&mut self, buffer: &mut [u8], kind: RecordKind) -> Result<usize, String> {
        self.prune_retired_parts();
        let drafts_only = kind == RecordKind::DraftsOnly;
        let (mut segments, mut rows) = (0u32, 0u32);
        for part in self.parts.iter().filter(|p| !drafts_only || self.takes_model_drafts(p)) {
            segments += 1;
            rows += if drafts_only {
                self.slots[part.slot as usize]
                    .as_ref()
                    .and_then(|a| a.draft_links)
                    .map_or(part.rows, |links| links + 1)
            } else {
                part.rows
            };
        }
        let has_tree = !drafts_only
            && self.parts.iter().any(|part| {
                matches!(part.kind, PartKind::Window)
                    && self.slots[part.slot as usize]
                        .as_ref()
                        .is_some_and(|a| a.tree_layout.is_some())
            });
        let mut writer =
            RecordWriter::new_with_trees(buffer, self.step_no + 1, segments, rows, has_tree)
                .map_err(full)?;
        self.write_head(&mut writer, kind)?;
        let mut written = Written::default();
        let mut tree_slot_base = 0u32;
        for i in 0..self.parts.len() {
            let part = self.parts[i];
            let own = if drafts_only {
                self.slots[part.slot as usize].as_ref().and_then(|a| part.model_drafter(a))
            } else {
                None
            };
            if drafts_only && own.is_none() {
                continue;
            }
            match part.kind {
                PartKind::Prefill { completes } => {
                    let resuming = matches!(kind, RecordKind::Resume { .. });
                    self.write_prompt(&mut writer, part, completes, resuming, &mut written)?;
                }
                PartKind::Window => {
                    self.write_window(
                        &mut writer,
                        part,
                        own,
                        drafts_only,
                        &mut written,
                        &mut tree_slot_base,
                    )?;
                }
            }
            written.rows += if drafts_only {
                self.slots[part.slot as usize]
                    .as_ref()
                    .and_then(|a| a.draft_links)
                    .map_or(part.rows, |links| links + 1)
            } else {
                part.rows
            };
        }
        let counters = &mut self.stats.counters;
        if !drafts_only {
            counters.rows += u64::from(written.rows);
        }
        if written.prompt && written.generation {
            counters.mixed_steps += 1;
        }
        self.write_picks(&mut writer)?;
        self.write_pages(&mut writer, drafts_only)?;
        self.write_row_notes(&mut writer, &written)?;
        writer.lora_scales(self.lora_count(), &self.lora_rows).map_err(full)?;
        if let Some(cache) = &mut self.cache {
            // The checks of a sequence run in a step with rows of it, not in one that only
            // drafts (#291).
            let parts = &self.parts;
            let has_rows_of = |slot: u32| !drafts_only && parts.iter().any(|p| p.slot == slot);
            let resuming = matches!(kind, RecordKind::Resume { .. });
            let checks = if resuming { Checks::Resumed } else { Checks::Step(&has_rows_of) };
            cache.write_copies(&mut writer, checks).map_err(full)?;
        }
        writer.finish().map_err(full)
    }

    /// The head of the record: what it is for, whether the paused step is given up, what the
    /// engine has been asked, and the checkpoints inside the step's rows; and the lists of the
    /// step's rows emptied for the parts.
    fn write_head(
        &mut self,
        writer: &mut RecordWriter<'_>,
        kind: RecordKind,
    ) -> Result<(), String> {
        match kind {
            RecordKind::DraftsOnly => writer.drafts_only(),
            RecordKind::Round { pause_ms } | RecordKind::Resume { pause_ms } => {
                writer.pause_after(pause_ms)
            }
        }
        if std::mem::take(&mut self.give_up) {
            writer.give_up_paused();
        }
        writer.asked(self.asked);
        if matches!(kind, RecordKind::Round { .. }) {
            writer.inner_saves(&self.inner).map_err(full)?;
        }
        self.runs.clear();
        self.lora_rows.clear();
        self.samplers.clear();
        self.score_pairs.clear();
        self.step_rows.clear();
        self.updates.clear();
        self.bars.clear();
        self.worth.clear();
        self.image_runs.clear();
        self.staged.clear();
        Ok(())
    }

    /// The rows of `part`, a piece of a prompt (`resuming` the paused step), with the rows of
    /// the images among them and, when the piece `completes` the prompt, the sampler of its
    /// last row.
    fn write_prompt(
        &mut self,
        writer: &mut RecordWriter<'_>,
        part: StepPart,
        completes: bool,
        resuming: bool,
        written: &mut Written,
    ) -> Result<(), String> {
        written.prompt = true;
        let counters = &mut self.stats.counters;
        if resuming {
            // Counted when the step was first written.
        } else if part.replay {
            counters.replay_rows += u64::from(part.rows);
        } else {
            counters.prefill_rows += u64::from(part.rows);
        }
        let a = self.slots[part.slot as usize].as_mut().expect("running");
        // The position of the first row.
        let first_cell = part.from as u32;
        // The rows of a prompt are certain: recurrent state advances with them.
        writer.segment(part.slot, first_cell, part.rows, true).map_err(full)?;
        if part.replay {
            writer.replay().map_err(full)?;
        }
        for k in 0..part.rows {
            let position = first_cell + k;
            let row = Row {
                slot: part.slot,
                position,
                token: a.tokens[position as usize],
                context: self.spec.reduce(a.states[position as usize], position),
            };
            writer.row_at(row, a.spans.rotary(position)).map_err(full)?;
            self.lora_rows.extend_from_slice(&a.lora);
        }
        // The rows of the images among them come from the store, through the stage.
        if let Some(first) = a.spans.from(first_cell) {
            let end = first_cell + part.rows;
            for span in a.spans.spans()[first..].iter() {
                if span.first >= end {
                    break;
                }
                let (lo, hi) = (span.first.max(first_cell), span.end().min(end));
                // A paused step's own rows first: the store may have let them go meanwhile.
                let held = self.paused_images.iter().find(|(n, _)| *n == span.image.name);
                let rows = match held {
                    Some((_, rows)) => Some(rows.clone()),
                    None => self.images.get(&span.image.name),
                };
                let Some(rows) = rows else {
                    return Err(format!(
                        "the rows of an image of request {} are not in the store",
                        a.id
                    ));
                };
                self.image_runs.push(ImageRun {
                    row: written.rows + (lo - first_cell),
                    rows: hi - lo,
                    stage: written.staged,
                });
                self.staged.push((rows, lo - span.first, hi - lo));
                written.staged += hi - lo;
            }
        }
        if completes {
            self.runs.push((written.rows + part.rows - 1, 1));
            let row = a.sampler.row(
                first_cell + part.rows - 1,
                &a.tokens,
                a.prompt_len as usize,
                &[],
                0,
                &mut self.step_rows,
            );
            self.samplers.push(row);
            // A fork of a decision reads its labels' logits there.
            if let Role::Fork { labels, .. } = &a.role {
                let wanted = self.samplers.len() as u32 - 1;
                self.score_pairs.extend(labels.iter().map(|t| (wanted, *t)));
            }
        }
        Ok(())
    }

    /// The rows of `part`, a sequence's window: its newest token and its drafts, which the
    /// model's drafter `own` makes where there is one (a step that only drafts), each row
    /// picked, and what each draft row is worth.
    fn write_window(
        &mut self,
        writer: &mut RecordWriter<'_>,
        part: StepPart,
        own: Option<usize>,
        drafts_only: bool,
        written: &mut Written,
        tree_slot_base: &mut u32,
    ) -> Result<(), String> {
        let rows = if drafts_only {
            self.slots[part.slot as usize]
                .as_ref()
                .and_then(|a| a.draft_links)
                .map_or(part.rows, |links| links + 1)
        } else {
            part.rows
        };
        written.generation = !drafts_only;
        if !drafts_only {
            self.stats.counters.window_rows += 1;
            self.stats.counters.draft_rows += u64::from(rows - 1);
        }
        let tree = if drafts_only {
            None
        } else {
            self.slots[part.slot as usize].as_ref().and_then(|a| a.tree_layout.clone())
        };
        if let Some(layout) = tree {
            let seg_row0 = written.rows;
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let first_cell = part.from as u32;
            let newest = a.tokens.len() - 1;
            let nodes = a.tree_nodes.clone();
            let n = nodes.len();
            // The states and path tokens of the newest token's row and of every
            // node, in best-first order (parents before children).
            let mut states = vec![a.states[newest]; n];
            let mut depths = vec![0u32; n];
            let mut paths: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (i, node) in nodes.iter().enumerate() {
                let (parent_state, mut path) = if node.parent >= 0 {
                    let p = node.parent as usize;
                    (states[p], paths[p].clone())
                } else {
                    (a.states[newest], Vec::new())
                };
                path.push(node.token);
                depths[i] = if node.parent >= 0 { depths[node.parent as usize] + 1 } else { 1 };
                let window = self.spec.window.max(1) as usize;
                let mut ctx: Vec<u32> = a.tokens[a.tokens.len().saturating_sub(window)..].to_vec();
                ctx.extend_from_slice(&path);
                states[i] = self.spec.advance(parent_state, &ctx);
                paths[i] = path;
            }
            let base = *tree_slot_base;
            let capacity = self.model.tree_branch_slots();
            if base.saturating_add(layout.slots) > capacity {
                return Err(format!(
                    "a step's draft trees need {} branch slots, the model has {capacity}",
                    base + layout.slots
                ));
            }
            *tree_slot_base = base + layout.slots;
            writer.segment(part.slot, first_cell, layout.total_rows, false).map_err(full)?;
            writer.tree().map_err(full)?;
            let mut steps = layout.steps.clone();
            if base > 0 {
                for word in &mut steps {
                    let word_value = *word;
                    let restore = (word_value >> 16) & 0xff;
                    let save = (word_value >> 24) & 0xff;
                    let restore = if restore > 0 { restore + base } else { 0 };
                    let save = if save > 0 { save + base } else { 0 };
                    *word = (word_value & 0xffff) | (restore << 16) | (save << 24);
                }
            }
            writer.tree_rows(seg_row0, &layout.parents, &steps).map_err(full)?;
            let root = Row {
                slot: part.slot,
                position: first_cell,
                token: a.tokens[newest],
                context: self.spec.reduce(a.states[newest], first_cell),
            };
            writer.row_at(root, a.spans.rotary(first_cell)).map_err(full)?;
            self.lora_rows.extend_from_slice(&a.lora);
            let sampler = a.sampler.row(
                first_cell,
                &a.tokens,
                a.prompt_len as usize,
                &[],
                0,
                &mut self.step_rows,
            );
            self.samplers.push(sampler);
            for (i, node) in nodes.iter().enumerate() {
                let position = first_cell + depths[i];
                let cell = first_cell + i as u32 + 1;
                let row = Row {
                    slot: part.slot,
                    position: cell,
                    token: node.token,
                    context: self.spec.reduce(states[i], position),
                };
                writer.row_at(row, a.spans.rotary(position)).map_err(full)?;
                self.lora_rows.extend_from_slice(&a.lora);
                let sampler = a.sampler.row(
                    position,
                    &a.tokens,
                    a.prompt_len as usize,
                    &paths[i],
                    paths[i].len(),
                    &mut self.step_rows,
                );
                self.samplers.push(sampler);
            }
            let row_index = written.rows;
            match self.runs.last_mut() {
                Some((first, count)) if *first + *count == row_index => *count += rows,
                _ => self.runs.push((row_index, rows)),
            }
            if rows > 1 && self.drafting.token_ms > 0.0 {
                self.worth.resize(row_index as usize + 1, 0.0);
                for node in &layout.row_node[1..] {
                    let worth = match node {
                        Some(id) => {
                            let chance = f64::from(nodes[*id].chance);
                            let chance = if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) };
                            (chance * self.drafting.token_ms) as f32
                        }
                        None => 0.0,
                    };
                    self.worth.push(worth);
                }
            }
            return Ok(());
        }
        let a = self.slots[part.slot as usize].as_mut().expect("running");
        let first_cell = part.from as u32;
        let newest = a.tokens.len() - 1;
        // A window with drafts leaves recurrent state alone until the next step commits the
        // rows that were accepted.
        writer.segment(part.slot, first_cell, rows, rows == 1).map_err(full)?;
        if let Some(d) = own {
            // The draft rows' tokens below are placeholders: the model's drafter makes them.
            writer.model_drafts(d as u32 + 1).map_err(full)?;
            let links = rows as usize - 1;
            let by_bars = self.drafters[d].kind.ends_chains_by_bars();
            let needs: &[f32] = if by_bars { &a.model_needs } else { &[] };
            self.bars.extend(needs.iter().take(links));
            self.bars.resize(self.bars.len() + links - links.min(needs.len()), 0.0);
            if by_bars {
                written.bars_of.get_or_insert(d);
            }
        }
        // A link of the chain picks with the sampler row of the row that verifies it, made as
        // the first of the window: without a mask for the drafts before it, which are not
        // known yet. The round verifies them with their masks.
        let known: &[u32] = if own.is_some() { &[] } else { &a.draft };
        for k in 0..rows as usize {
            let row = a.sampler.row(
                first_cell + k as u32,
                &a.tokens,
                a.prompt_len as usize,
                known,
                k.min(known.len()),
                &mut self.step_rows,
            );
            self.samplers.push(row);
        }
        let row = Row {
            slot: part.slot,
            position: first_cell,
            token: a.tokens[newest],
            context: self.spec.reduce(a.states[newest], first_cell),
        };
        writer.row_at(row, a.spans.rotary(first_cell)).map_err(full)?;
        self.lora_rows.extend_from_slice(&a.lora);
        // The contexts of the drafts follow from the drafts themselves, as they will once they
        // are accepted.
        let window = self.spec.window.max(1) as usize;
        self.scratch_tokens.clear();
        self.scratch_tokens.extend_from_slice(&a.tokens[a.tokens.len().saturating_sub(window)..]);
        let mut state = a.states[newest];
        for (k, &draft) in a.draft.iter().enumerate() {
            self.scratch_tokens.push(draft);
            state = self.spec.advance(state, &self.scratch_tokens);
            let position = first_cell + 1 + k as u32;
            let row = Row {
                slot: part.slot,
                position,
                token: draft,
                context: self.spec.reduce(state, position),
            };
            writer.row_at(row, a.spans.rotary(position)).map_err(full)?;
            self.lora_rows.extend_from_slice(&a.lora);
        }
        // Every row of a window is picked, in one run with the windows before it.
        let row_index = written.rows;
        match self.runs.last_mut() {
            Some((first, count)) if *first + *count == row_index => *count += rows,
            _ => self.runs.push((row_index, rows)),
        }
        // What each draft row is worth: the chance that the drafts up to its own are right,
        // times what a token costs. Before the step has a price nothing is known of it.
        if !drafts_only && rows > 1 && self.drafting.token_ms > 0.0 {
            let chances =
                if a.model_drafter.is_some() { &a.model_chances } else { &a.ngram_chances };
            self.worth.resize(row_index as usize + 1, 0.0);
            let mut reach = 1.0;
            for k in 0..rows as usize - 1 {
                reach *= chances.get(k).copied().unwrap_or(0.0);
                self.worth.push((reach * self.drafting.token_ms) as f32);
            }
        }
        Ok(())
    }

    /// How the wanted rows are picked: their runs, the corrections and masks their samplers
    /// name, the samplers, and the logits a decision reads.
    fn write_picks(&mut self, writer: &mut RecordWriter<'_>) -> Result<(), String> {
        writer.runs(&self.runs).map_err(full)?;
        writer.corrections(&self.step_rows.entries).map_err(full)?;
        writer.masks(&self.step_rows.masks, self.mask_words).map_err(full)?;
        writer.samplers(self.samplers.iter().copied()).map_err(full)?;
        if !self.score_pairs.is_empty() {
            writer.scores(&self.score_pairs).map_err(full)?;
        }
        Ok(())
    }

    /// The commit of the step before's windows, the page-table changes since the devices last
    /// saw the tables, and the pages the pool freed.
    fn write_pages(
        &mut self,
        writer: &mut RecordWriter<'_>,
        drafts_only: bool,
    ) -> Result<(), String> {
        writer.commits(&self.commits).map_err(full)?;
        if drafts_only {
            // The devices commit these with this record: the round's must not carry them
            // again.
            self.commits.clear();
        }
        // Page-table changes since the devices last saw the tables.
        for part in &self.parts {
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let dirty = a.cells.take_dirty();
            if !dirty.is_empty() {
                self.updates.push((part.slot, dirty));
            }
        }
        let (slots, model) = (&self.slots, &self.model);
        writer
            .updates(
                self.updates.iter().map(|(slot, range)| TableUpdate {
                    slot: *slot,
                    first: range.start as u32,
                    count: range.len() as u32,
                }),
                self.updates.iter().flat_map(|(slot, range)| {
                    let a = slots[*slot as usize].as_ref().expect("running");
                    a.cells.pages()[range.clone()].iter().map(|page| model.page_entry(page.0))
                }),
            )
            .map_err(full)?;
        self.freed.clear();
        self.pool.take_freed(record::FREED_PER_RECORD, &mut self.freed);
        writer.freed(&self.freed).map_err(full)
    }

    /// What the rows carry besides their tokens: the draft bars of the windows whose drafts
    /// the model's drafter makes, what each row is worth, and where the rows of images lie in
    /// the stage.
    fn write_row_notes(
        &mut self,
        writer: &mut RecordWriter<'_>,
        written: &Written,
    ) -> Result<(), String> {
        if let Some(d) = written.bars_of {
            writer.draft_bars(&self.drafting.confidences[d].chances(), &self.bars).map_err(full)?;
        }
        if !self.worth.is_empty() {
            self.worth.resize(written.rows as usize, 0.0);
            writer.row_worth(&self.worth).map_err(full)?;
        }
        if !self.image_runs.is_empty() {
            writer.images(&self.image_runs).map_err(full)?;
        }
        Ok(())
    }
}

/// Where the write of a step record has got ([`Conductor::write_record`]).
#[derive(Default)]
struct Written {
    /// The rows written so far: the index of the next.
    rows: u32,
    /// The rows of the image stage taken so far.
    staged: u32,
    /// Whether the step reads a prompt, and whether it generates.
    prompt: bool,
    generation: bool,
    /// The drafter whose table of chances the bars are read with: the first that ends chains
    /// by them (a model has one MTP block at most).
    bars_of: Option<usize>,
}

/// The error of a record that does not fit its buffer.
fn full(e: record::RecordFull) -> String {
    format!("{e}")
}
