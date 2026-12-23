//! The cache's side of the level on SSD: the pump's rounds that bring runs
//! back from the drive and write what leaves RAM, and the drain at the end.

use super::*;
use ares_core::units::Bytes;

impl Cache {
    /// Whether anything waits to move or is moving: the conductor comes back
    /// to [`Cache::pump`] soon while it does.
    pub(crate) fn busy(&self) -> bool {
        !self.leaving.is_empty()
            || !self.states_out.is_empty()
            || self.ssd.as_ref().is_some_and(Ssd::busy)
            || self.far_writes_waiting
    }

    /// What the level on SSD has done, when there is one.
    pub(crate) fn ssd_counters(&mut self) -> SsdCounters {
        self.collect();
        self.ssd.as_mut().map_or_else(SsdCounters::default, Ssd::counters)
    }

    /// Whether a prompt waits or is computed (`hold`): the writer holds the
    /// checkpoints it gets back until none does, and writes pages only. On
    /// the RTX 3060 alone (the model and `--cache` on one QLC drive) the two
    /// checkpoints that the second turn of an agent's conversation gives up
    /// and writes ahead, 236 MB, were written inside its prompt, which took
    /// 0.7 to 1.0 s longer than main's in 3 of 5 sessions; on the test
    /// machine 0.1 to 0.7 s (review 2 of #90). They go to the drive while
    /// the reply is computed, as the anchor written ahead must
    /// ([`Cache::save_end`]). The conductor says it before every pump; the
    /// drain writes everything.
    pub(crate) fn hold_writes(&mut self, hold: bool) {
        if let Some(ssd) = &self.ssd {
            ssd.hold(hold && !self.draining);
        }
    }

    /// A buffer for the checkpoint `out` on its way out of its place, which is
    /// added to `batch`: when the batch so far holds every one, it is carried
    /// out first.
    ///
    /// When the writer holds every one, the drive decides. While it keeps up
    /// the loop waits for it, within the budget over all its waits
    /// ([`pace`]); until #482 it waited up to twice a quarter of a second for
    /// each checkpoint, so that four agents on a drive that wrote 60 to 100
    /// MB/s left both cards idle half of the time. Once the budget is spent
    /// the drive is behind: a checkpoint it is spared ([`Cache::spared`]) is not
    /// written, and any other takes the buffer of such a one that the writer has
    /// not begun ([`Cache::displace_state`]). One that stays in its place
    /// waits for nothing: a later pump tries it again. When reads hold the
    /// buffers and not the writer, waiting for it gives none back and says
    /// nothing about the drive: the checkpoint is not written, as before.
    ///
    /// The writer holds checkpoints back while a prompt waits
    /// ([`Cache::hold_writes`]): when it has every buffer, it writes them now,
    /// as before, so that a busy engine whose prompts never stop writes what
    /// main wrote. Nothing waits while the cache gives way to running requests
    /// ([`Cache::give_way`]), which wait for the memory.
    pub(in crate::cache) fn state_room(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
        out: &StateOut,
    ) -> Option<Vec<TransitPart>> {
        if !self.draining && self.ssd.as_mut()?.behind() && self.spares(out) {
            return None;
        }
        loop {
            if let Some(parts) = self.ssd.as_mut()?.state_buffer() {
                return Some(parts);
            }
            if notes.iter().any(|note| matches!(note, Note::StateOut(_) | Note::StateIn { .. })) {
                self.carry_out(pool, exec, std::mem::take(batch), std::mem::take(notes));
                continue;
            }
            if out.keep && !self.draining {
                return None;
            }
            // The writer gives buffers back only when it writes: the
            // checkpoints it holds back go now, and one that no prompt took.
            if self.ssd.as_ref()?.parked().is_some_and(|parked| parked.due) {
                self.write_parked();
            }
            let ssd = self.ssd.as_mut()?;
            if ssd.holding() {
                ssd.hold(false);
            }
            let wait = !self.yielding && (self.draining || !ssd.behind());
            if wait {
                match self.wait_for_writer(Some(Kind::State)) {
                    Wait::Done => continue,
                    Wait::Idle => return None,
                    Wait::Late if self.draining => return None,
                    Wait::Late => self.ssd.as_mut()?.short(),
                }
            }
            if self.spares(out) {
                return None;
            }
            if let Some(parts) = self.displace_state(false) {
                return Some(parts);
            }
            if self.yielding {
                return None;
            }
            match self.wait_for_writer(Some(Kind::State)) {
                Wait::Done => {}
                Wait::Idle => return None,
                Wait::Late => {
                    self.ssd.as_mut()?.short();
                    return None;
                }
            }
        }
    }

    /// Whether a drive that does not keep up is spared the checkpoint `out`: as
    /// [`Cache::spared`] says, or because another place holds the same one, which
    /// is due when that leaves it.
    fn spares(&mut self, out: &StateOut) -> bool {
        !out.keep && self.holds_checkpoint(out.hash) || self.spared(out.hash)
    }

    /// The buffer of a checkpoint with the writer that it has not begun, which is
    /// not written then: first of one that still has its place and is written
    /// ahead only, which loses nothing, then of one the drive is spared
    /// ([`Cache::spared`]), or else with `any` the oldest.
    pub(in crate::cache) fn displace_state(&mut self, any: bool) -> Option<Vec<TransitPart>> {
        let waiting = self.ssd.as_ref()?.shared.queue.states();
        let mut ranked = Vec::with_capacity(waiting.len());
        for hash in waiting {
            let rank = match self.holds_checkpoint(hash) {
                true => 0,
                false if self.spared(hash) => 1,
                false => 2,
            };
            ranked.push((rank, hash));
        }
        ranked.sort_by_key(|(rank, _)| *rank);
        for (_, hash) in ranked.into_iter().filter(|(rank, _)| any || *rank < 2) {
            let ssd = self.ssd.as_mut()?;
            // The writer may have begun it meanwhile.
            let Some(job) = ssd.shared.queue.take_back(Kind::State, hash) else { continue };
            let parts = ssd.taken_back(job).parts;
            self.state_lost(hash, true);
            return Some(parts);
        }
        None
    }

    /// The checkpoint `hash` was due on the drive and is not on its way there any
    /// more: one that still has its place is due again when it leaves that.
    /// Returns whether it has.
    pub(in crate::cache) fn not_on_its_way(&mut self, hash: ChainHash) -> bool {
        if let Some(ssd) = &mut self.ssd {
            ssd.unqueue(Kind::State, hash);
        }
        if let Some(ram) = &mut self.in_ram {
            ram.update(hash, |entry| {
                if let Some(held) = &mut entry.checkpoint {
                    held.stored = false;
                }
            });
        }
        self.holds_checkpoint(hash)
    }

    /// [`Cache::not_on_its_way`], counted when that loses it; `behind` when it is
    /// because the drive does not keep up.
    fn state_lost(&mut self, hash: ChainHash, behind: bool) {
        // Nothing is tried again once the engine ends.
        let stays = self.not_on_its_way(hash) && !self.draining;
        if let Some(ssd) = &mut self.ssd
            && !stays
        {
            ssd.counters.states_skipped += 1;
            ssd.counters.states_behind += u64::from(behind);
        }
    }

    /// A checkpoint that was due on the drive found no buffer: it is not
    /// written, and it is no longer marked as stored so that a later turn
    /// tries it again.
    pub(in crate::cache) fn state_not_written(&mut self, out: StateOut) {
        let behind = self.ssd.as_mut().is_some_and(Ssd::behind);
        self.state_lost(out.hash, behind);
    }

    /// Waits for the writer to finish a record, which gives its buffer back:
    /// within what the budget of the step loop has left ([`pace`]) while the
    /// engine runs, as long as the drive takes when it ends. Not when the writer
    /// has none of the `kind` that is wanted. This is the one place where the
    /// step loop waits for the drive.
    pub(in crate::cache) fn wait_for_writer(&mut self, kind: Option<Kind>) -> Wait {
        let draining = self.draining;
        let Some(ssd) = &mut self.ssd else { return Wait::Idle };
        if ssd.with_writer(kind) == 0 {
            return Wait::Idle;
        }
        let done = ssd.from_writer.try_recv().ok().or_else(|| {
            let begun = Instant::now();
            let most = if draining { DRAIN_LIMIT } else { ssd.pace.left(begun) };
            if most.is_zero() {
                return None;
            }
            let done = ssd.from_writer.recv_timeout(most).ok();
            if !draining {
                let spent = begun.elapsed();
                ssd.pace.waited(spent);
                ssd.counters.waited_ns += spent.as_nanos() as u64;
            }
            done
        });
        match done {
            Some(done) => {
                self.written(done);
                Wait::Done
            }
            None => Wait::Late,
        }
    }

    /// A page that must leave the devices finds every buffer of RAM with the
    /// writer, which does not keep up: a page worth less gives its buffer up
    /// unwritten. That is one with the writer, not begun, that lies deeper in
    /// its text than `depth` (a text is found on the drive from its first
    /// page on, and the devices give it up from its end), or else the coldest
    /// of what RAM holds. `false` when there is neither.
    pub(in crate::cache) fn displace_page(&mut self, depth: u32) -> bool {
        if self.take_back_page(depth) {
            return true;
        }
        let coldest = self.in_ram.as_ref().and_then(RamLevel::first_dirty_page);
        let Some(hash) = coldest else { return false };
        self.ram_give_up(Item::Page, hash);
        self.count_page_behind();
        true
    }

    /// Takes the deepest page beyond `depth` back that the writer has and has
    /// not begun; its buffer holds nothing then, and a page of RAM is given up,
    /// with its checkpoint, which the drive is spared: nothing finds it without
    /// the page. Whether there was one.
    fn take_back_page(&mut self, depth: u32) -> bool {
        let taken = self.take_page_back(depth);
        if let Some(Some(_)) = taken {
            self.count_page_behind();
        }
        taken.is_some()
    }

    /// [`Cache::take_back_page`] without counting it: `None` when there was no
    /// page, else the checkpoints that went with it when it is lost, `None` when
    /// a page of the devices stays where it is.
    pub(in crate::cache) fn take_page_back(&mut self, depth: u32) -> Option<Option<u32>> {
        let ssd = self.ssd.as_mut()?;
        let job = ssd.shared.queue.take_back_page(depth)?;
        let WriteJob { hash, parts, .. } = ssd.taken_back(job);
        let ram = self.in_ram.as_mut()?;
        if ram.get(hash).is_some_and(|entry| entry.parts.is_none()) {
            ram.give(hash, parts);
            return Some(Some(self.ram_give_up(Item::Page, hash)));
        }
        // A page of the devices that was written ahead: it stays where it is
        // and is due as before, also where it came into RAM meanwhile.
        ram.recycle(parts);
        ram.update(hash, |entry| entry.stored = false);
        Some(None)
    }

    /// A page is given up unwritten: because the drive is behind, when it is.
    pub(in crate::cache) fn count_page_behind(&mut self) {
        if let Some(ssd) = &mut self.ssd {
            ssd.counters.pages_behind += u64::from(ssd.behind());
        }
    }

    /// The pages of `names` (from the first on) that RAM handed the writer come
    /// back from it: those it has not begun at once, and for the one it is
    /// writing the loop waits within its budget. Such a page is found neither
    /// in RAM, whose bytes are with the writer, nor on the drive, which has not
    /// stored it yet: a prompt that came in that moment would compute it and
    /// every page after it. One taken back is written when it leaves RAM
    /// again.
    pub(in crate::cache) fn await_transit(&mut self, names: &[ChainHash]) {
        loop {
            self.collect();
            let (Some(ram), Some(ssd)) = (&mut self.in_ram, &mut self.ssd) else { return };
            let away = names
                .iter()
                .map_while(|hash| ram.get(*hash).map(|entry| (*hash, entry)))
                .find(|(hash, entry)| {
                    entry.parts.is_none() && ssd.queued.contains(&(Kind::Page, *hash))
                });
            let Some((hash, _)) = away else { return };
            if let Some(job) = ssd.shared.queue.take_back(Kind::Page, hash) {
                ram.give(hash, ssd.taken_back(job).parts);
            } else if self.wait_for_writer(Some(Kind::Page)) != Wait::Done {
                return;
            }
        }
    }

    /// The first checkpoint of `hashes` (the deepest first) that the drive has,
    /// or is on its way there, can be brought back afterwards: a checkpoint
    /// that left its place for the drive as a request ended is with the writer
    /// while the next turn of the conversation comes in, which parts inside
    /// the reply and wants it back ([`Cache::want_state`]). One the writer has
    /// not begun waits in its buffer from then on ([`Ssd::park`]) and goes to it
    /// again afterwards ([`Cache::let_go`]), and for the
    /// one it is writing the loop waits within its budget. Until 2026-11-29
    /// that turn found it neither in the index nor on the drive and replayed
    /// every row from the root (the chat suite of review 1 of #90: 6272 to
    /// 6406 rows, 26 to 30 s to the first token on the RTX 3060).
    pub(in crate::cache) fn await_states(&mut self, hashes: &[ChainHash]) {
        loop {
            self.collect();
            let Some(ssd) = &mut self.ssd else { return };
            let first = hashes.iter().copied().find(|hash| {
                ssd.at_hand(*hash)
                    || ssd.queued.contains(&(Kind::State, *hash))
                    || ssd.stored(Kind::State, *hash)
            });
            let Some(hash) = first else { return };
            if !ssd.queued.contains(&(Kind::State, hash)) {
                return;
            }
            if let Some(job) = ssd.shared.queue.take_back(Kind::State, hash) {
                let WriteJob { parent, depth, parts, .. } = ssd.taken_back(job);
                ssd.park(Parked { hash, parent, depth, parts, due: true });
                self.not_on_its_way(hash);
                return;
            }
            if self.wait_for_writer(Some(Kind::State)) != Wait::Done {
                return;
            }
        }
    }

    /// The writer has finished a record: a page's buffers go back to its
    /// entry in RAM, which the drive has now too, and a checkpoint's buffer
    /// to the others. The buffer of the checkpoint written last keeps it
    /// until a buffer is wanted ([`Ssd::state_buffer`]): a prompt that wants
    /// it back takes it from there, without a read. That is a chat's next
    /// question, which parts inside the reply and resumes from the anchor
    /// written ahead while the reply was computed ([`Cache::save_end`]): it
    /// waited for the read, 41 to 55 ms on the RTX 3060's drive, and in line
    /// behind it (review 2 of #90).
    pub(super) fn written(&mut self, done: WriteDone) {
        let Some(ssd) = &mut self.ssd else { return };
        ssd.not_with_writer(done.kind, done.hash);
        ssd.counters.write_ns += done.ns;
        match (done.bytes, done.kind) {
            (None, _) if done.over_budget => ssd.counters.writes_over_budget += 1,
            (None, _) => ssd.counters.write_errors += 1,
            (Some(0), _) => {}
            (Some(bytes), Kind::Page) => {
                ssd.counters.pages_written += 1;
                ssd.counters.bytes_written += bytes;
            }
            (Some(bytes), Kind::State) => {
                ssd.counters.states_written += 1;
                ssd.counters.bytes_written += bytes;
            }
        }
        if let Some(bytes) = done.bytes {
            ssd.day.add(bytes, super::day::now());
        }
        match done.kind {
            Kind::State if done.bytes.is_some() => {
                let old = ssd.kept.replace((done.hash, done.parts));
                ssd.free_states.extend(old.map(|(_, parts)| parts));
            }
            Kind::State => ssd.free_states.push(done.parts),
            Kind::Page => {
                let Some(ram) = &mut self.in_ram else { return };
                let ok = done.bytes.is_some();
                let away = ram.get(done.hash).is_some_and(|entry| entry.parts.is_none());
                if !away {
                    // A page of the devices written ahead ([`Cache::write_far_ahead`]): one that
                    // cannot be written goes for nothing and is not tried again. One the budget
                    // kept from the drive is not due while it is spent.
                    if !ok && !done.over_budget {
                        self.far_unwritable.insert(done.hash);
                    }
                    ram.recycle(done.parts);
                    return;
                }
                ram.give(done.hash, done.parts);
                // A page that cannot be written is not tried again.
                ram.update(done.hash, |entry| match ok {
                    true => entry.stored = true,
                    false => entry.worth = false,
                });
            }
        }
    }

    /// Takes what the writer and the readers have finished.
    pub(in crate::cache) fn collect(&mut self) {
        loop {
            let Some(ssd) = &mut self.ssd else { return };
            let Ok(done) = ssd.from_writer.try_recv() else { break };
            self.written(done);
        }
        loop {
            let Some(ssd) = &mut self.ssd else { return };
            let Ok(done) = ssd.from_readers.try_recv() else { break };
            ssd.counters.read_ns += done.ns;
            let Some(job) = ssd.jobs.iter_mut().find(|job| job.id == done.job) else {
                self.recycle(done.parts, done.index == STATE);
                continue;
            };
            job.outstanding -= 1;
            let state = done.index == STATE;
            if done.ok && !job.failed {
                ssd.counters.bytes_read += done.bytes;
                if state {
                    ssd.counters.states_read += 1;
                    job.state_parts = Some(done.parts);
                } else {
                    ssd.counters.pages_read += 1;
                    job.ready.insert(done.index, done.parts);
                }
                continue;
            }
            // A record that is damaged or gone: the store forgets it, and the
            // run ends before it.
            if !done.ok {
                let (kind, at) = if state {
                    (Kind::State, job.state.unwrap_or(0))
                } else {
                    (Kind::Page, done.index)
                };
                ssd.shared.store().forget(kind, job.pages[at].0);
            }
            job.failed = true;
            self.recycle(done.parts, state);
        }
    }

    /// A buffer that came back from a read nobody needs.
    pub(in crate::cache) fn recycle(&mut self, parts: Vec<TransitPart>, state: bool) {
        match (state, &mut self.ssd, &mut self.in_ram) {
            (true, Some(ssd), _) => ssd.free_states.push(parts),
            (false, _, Some(ram)) => ram.recycle(parts),
            _ => {}
        }
    }

    /// A buffer for a checkpoint that a prompt waits for: with a drive that is
    /// behind the prompt does not wait for the writer to give one back, and one
    /// that waits for the writer gives its own up.
    fn buffer_for_a_prompt(&mut self) -> Option<Vec<TransitPart>> {
        let ssd = self.ssd.as_mut()?;
        if let Some(parts) = ssd.state_buffer() {
            return Some(parts);
        }
        if !ssd.behind() {
            return None;
        }
        self.displace_state(true)
    }

    /// An import is done with the buffer `parts` of its checkpoint, which `landed`
    /// in the index or did not. One that the prompt took back from the writer
    /// (`unwritten`) goes there again: without the prompt it would be on the
    /// drive by now. While the drive is behind, one that landed is written when
    /// the index gives it up.
    pub(in crate::cache) fn let_go(
        &mut self,
        unwritten: Option<Unwritten>,
        parts: Vec<TransitPart>,
        landed: bool,
    ) {
        let Some(ssd) = &mut self.ssd else { return };
        match unwritten {
            Some((hash, parent, depth))
                if !ssd.has_or_queued(Kind::State, hash) && !(landed && ssd.behind()) =>
            {
                ssd.write(Kind::State, hash, parent, depth, parts);
            }
            _ => ssd.free_states.push(parts),
        }
    }

    /// Hands the readers what the runs need next, as far as buffers go and
    /// up to [`READ_AHEAD`] pages in all.
    pub(in crate::cache) fn ask(&mut self) {
        let Some(readers) = self.ssd.as_ref().and_then(|ssd| ssd.to_readers.clone()) else {
            return;
        };
        let reading = |ssd: &Ssd| -> usize {
            ssd.jobs.iter().map(|job| job.outstanding + job.ready.len()).sum()
        };
        let jobs = self.ssd.as_ref().map_or(0, |ssd| ssd.jobs.len());
        for at in 0..jobs {
            let ssd = self.ssd.as_mut().expect("checked above");
            let job = &ssd.jobs[at];
            if job.failed {
                continue;
            }
            if let (Some(state), false) = (job.state, job.state_asked) {
                let hash = job.pages[state].0;
                // The checkpoint written last may still be in its buffer.
                if let Some((parts, _)) = ssd.take_kept(hash) {
                    let job = &mut ssd.jobs[at];
                    job.state_asked = true;
                    job.state_parts = Some(parts);
                } else {
                    let located = ssd.shared.store().locate(Kind::State, hash);
                    let Some(located) = located else {
                        // The limit took the checkpoint since the run was planned.
                        ssd.jobs[at].failed = true;
                        continue;
                    };
                    // Without a buffer now the pages wait for the checkpoint.
                    if let Some(parts) = self.buffer_for_a_prompt() {
                        let ssd = self.ssd.as_mut().expect("checked above");
                        let job = &mut ssd.jobs[at];
                        job.state_asked = true;
                        job.outstanding += 1;
                        let _ = readers.send(ReadJob { job: job.id, index: STATE, located, parts });
                    }
                }
            }
            loop {
                let ssd = self.ssd.as_mut().expect("checked above");
                let job = &ssd.jobs[at];
                if job.asked >= job.pages.len() || job.failed {
                    break;
                }
                if reading(ssd) >= READ_AHEAD {
                    return;
                }
                let (index, hash) = (job.asked, job.pages[job.asked].0);
                let mut parts = self.ram_buffer();
                while parts.is_none()
                    && self.ssd.as_mut().is_some_and(Ssd::behind)
                    && self.take_back_page(0)
                {
                    parts = self.ram_buffer();
                }
                let Some(parts) = parts else { return };
                let ssd = self.ssd.as_mut().expect("checked above");
                let located = ssd.shared.store().locate(Kind::Page, hash);
                let Some(located) = located else {
                    // The limit took the page since the run was planned.
                    ssd.jobs[at].failed = true;
                    if let Some(ram) = &mut self.in_ram {
                        ram.recycle(parts);
                    }
                    break;
                };
                let job = &mut ssd.jobs[at];
                job.asked += 1;
                job.outstanding += 1;
                let _ = readers.send(ReadJob { job: job.id, index, located, parts });
            }
        }
    }

    /// Moves what is due between the devices, the host and the drive:
    /// what left the devices into RAM, checkpoints that leave RAM to the
    /// drive, and the pages and the checkpoint of the runs that come back
    /// from the drive, which enter the index here. Then RAM writes what only
    /// it holds when it is too full. Called between steps.
    pub(crate) fn pump(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        self.collect();
        if let Some(ssd) = &mut self.ssd {
            let now = super::day::now();
            // The file is the writer's work: a busy drive can take seconds for
            // it.
            while let Ok(done) = ssd.from_day.try_recv() {
                ssd.day.looked(done);
            }
            if let Some(work) = ssd.day.due(now) {
                ssd.shared.queue.push_day(work);
            }
            let spent = ssd.spent();
            if spent != ssd.over_budget {
                ssd.over_budget = spent;
                tell_budget(ssd);
            }
            if let Some((bytes, hours, day)) = ssd.day.ended(now) {
                ssd.tell(false, written_line(bytes, hours, day, ssd.counters.bytes_written));
            }
        }
        match self.ssd.is_some() {
            true => self.round(pool, exec),
            false => self.settle_leaving(pool, exec),
        }
        self.clean_ahead();
        self.settle_leaving(pool, exec);
        self.write_far_ahead(pool, exec);
    }

    /// One round of [`Cache::pump`] with a level on SSD: what the readers
    /// need next, one batch of transfers, and what it came to.
    pub(in crate::cache) fn round(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        self.ask();
        self.write_parked();
        self.write_anchor_ahead();
        let per_page = u64::from(self.cells_per_page);
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        // What left the devices and what leaves RAM, first: the pages of the
        // pool and the places they leave may be taken by what comes back.
        self.push_leaving(pool, exec, &mut batch, &mut notes);
        let settle = u64::from(self.durable.as_ref().map_or(0, |durable| durable.settle_cells));
        let jobs = self.ssd.as_ref().map_or(0, |ssd| ssd.jobs.len());
        for at in 0..jobs {
            if self.ssd.as_ref().is_some_and(|ssd| ssd.jobs[at].alone) {
                self.land_alone(at, pool, exec, &mut batch, &mut notes);
                continue;
            }
            loop {
                let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                let job = &mut ssd.jobs[at];
                let in_batch =
                    |note: &&Note| matches!(note, Note::PageIn { job: id, .. } if *id == job.id);
                let next = job.done + notes.iter().filter(in_batch).count();
                if job.failed || !job.ready.contains_key(&next) {
                    break;
                }
                let with_state = job.state == Some(next);
                if with_state && job.state_parts.is_none() {
                    break;
                }
                let mut held = std::mem::take(&mut job.held);
                let grown = self.take_page(pool, exec, &mut held, per_page, &mut batch, &mut notes);
                let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                let job = &mut ssd.jobs[at];
                job.held = held;
                if !grown {
                    job.failed = true;
                    break;
                }
                let page = *job.held.pages().last().expect("a page was appended");
                let id = job.id;
                if with_state {
                    let parts = job.state_parts.take().expect("checked above");
                    match self.import_place().0 {
                        Some(place) => {
                            // The checkpoint that had the place leaves it
                            // for the drive before this one comes in.
                            self.push_leaving(pool, exec, &mut batch, &mut notes);
                            batch.push(Transfer {
                                kind: TransferKind::StateIn,
                                object: place,
                                keep_form: false,
                                tail: false,
                                parts,
                                ok: false,
                            });
                            notes.push(Note::StateIn { job: id });
                        }
                        // No place for it: the run ends before this page.
                        None => {
                            let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                            ssd.free_states.push(parts);
                            ssd.jobs[at].failed = true;
                            break;
                        }
                    }
                }
                let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                let job = &mut ssd.jobs[at];
                let parts = job.ready.remove(&next).expect("checked above");
                let depth = job.pages[next].2;
                let behind = (job.pages.len() - 1 - next) as u64 * per_page;
                // A tail keeps the form it has, as the newest cells of a run do,
                // and the devices take it for a partly used page, as one from RAM.
                let tail = job.tail.is_some() && next + 1 == job.pages.len();
                let keep_form = tail || keeps_form(depth, behind, settle, per_page);
                batch.push(Transfer {
                    kind: TransferKind::PageIn,
                    object: page.0,
                    keep_form,
                    tail,
                    parts,
                    ok: false,
                });
                notes.push(Note::PageIn { job: id, index: next });
            }
        }
        self.carry_out(pool, exec, batch, notes);

        // Runs that are whole, or cut: the index learns that nobody computes
        // the rest, and the pages are the index's alone.
        let mut at = 0;
        loop {
            let Some(ssd) = &mut self.ssd else { return };
            let Some(job) = ssd.jobs.get(at) else { break };
            if !job.over() || job.outstanding > 0 {
                at += 1;
                continue;
            }
            let mut job = ssd.jobs.remove(at).expect("it is there");
            if job.done < job.pages.len() {
                ssd.counters.imports_cut += 1;
                ssd.cut(job.pages.last().map(|page| page.0));
            }
            self.index.withdraw(job.owner);
            ssd.landed.push(std::mem::take(&mut job.held));
            for parts in std::mem::take(&mut job.ready).into_values() {
                self.recycle(parts, false);
            }
            if let Some(parts) = job.state_parts.take() {
                self.let_go(job.unwritten(), parts, false);
            }
        }
    }

    /// The checkpoint of the import `at`, which brings it back alone, goes
    /// into a place once the readers have it: a transfer of `batch`. Without
    /// a place the import ends.
    fn land_alone(
        &mut self,
        at: usize,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
    ) {
        let Some(ssd) = &mut self.ssd else { return };
        let job = &mut ssd.jobs[at];
        if job.failed || job.done > 0 {
            return;
        }
        let Some(parts) = job.state_parts.take() else { return };
        let (id, unwritten) = (job.id, job.unwritten());
        match self.import_place().0 {
            Some(place) => {
                // The checkpoint that had the place leaves it for the drive
                // before this one comes in.
                self.push_leaving(pool, exec, batch, notes);
                batch.push(Transfer {
                    kind: TransferKind::StateIn,
                    object: place,
                    keep_form: false,
                    tail: false,
                    parts,
                    ok: false,
                });
                notes.push(Note::StateAlone { job: id, unwritten });
            }
            None => {
                self.let_go(unwritten, parts, false);
                let ssd = self.ssd.as_mut().expect("checked above");
                if let Some(job) = ssd.jobs.iter_mut().find(|job| job.id == id) {
                    job.failed = true;
                }
            }
        }
    }

    /// The checkpoint that the import `id` brought back alone came into
    /// `place` (`ok`): it hangs on its page or tail of the index, unless the
    /// index gave that up meanwhile. Whether it does.
    pub(in crate::cache) fn state_alone(&mut self, id: u64, place: u32, ok: bool) -> bool {
        let Some(ssd) = &mut self.ssd else { return false };
        let Some(job) = ssd.jobs.iter_mut().find(|job| job.id == id) else {
            self.free(place);
            return false;
        };
        let (hash, owner) = (job.pages[0].0, job.owner);
        let came = ok && !job.failed;
        // One that did not come is cut, when the round is over.
        job.done = usize::from(came);
        job.failed = !came;
        if !(came && self.hang(hash, place, owner, false)) {
            self.free(place);
            return false;
        }
        // Until a prompt finds it in the index, it is not asked for again:
        // a trim that took it before would make the prompt read it again and
        // again ([`Cache::want_state`]).
        self.ssd.as_mut().expect("checked above").cut(Some(hash));
        true
    }

    /// Lets go of the pages of the runs that ended in the last pump: the
    /// index alone holds them now. The trim after that pump calls it when it
    /// is done, so that it never takes a run from the prompt that waited for
    /// it before that prompt has looked again (the step after the trim).
    /// Until 2026-11-28 the run was let go of as it ended: with far pages
    /// beyond the floor's and a cache over its allowance, the trim took the
    /// run's far pages first when no other chain ended in a far page, the
    /// prompt found them on the drive again, and it waited for the same run
    /// for ever while the drive read it 300 to 400 times a second (#104).
    pub(in crate::cache) fn release_landed(&mut self, pool: &mut PagePool) {
        let Some(ssd) = &mut self.ssd else { return };
        for run in ssd.landed.drain(..) {
            run.release(pool);
        }
    }

    /// A page of a run from the drive came into pool page `object` (`ok`),
    /// with the checkpoint of the run when `state` says one came with it: it
    /// enters the index, and its buffer stays in RAM as a copy.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cache) fn page_in(
        &mut self,
        pool: &mut PagePool,
        id: u64,
        index: usize,
        object: u32,
        parts: Vec<TransitPart>,
        ok: bool,
        state: Option<(u64, u32, bool)>,
    ) {
        let Some(ssd) = &mut self.ssd else { return };
        let Some(job) = ssd.jobs.iter_mut().find(|job| job.id == id) else {
            self.recycle(parts, false);
            return;
        };
        let (hash, parent, depth) = job.pages[index];
        let with_state = job.state == Some(index);
        // The page before it can have left the index since the run was started (only the run's
        // own pages are held): a page whose parent the index does not know would hang on that
        // missing parent until it enters (`PrefixIndex::adopt`, #260). The run ends there
        // instead, and what follows hangs on nothing.
        let follows =
            parent == self.root || parent == job.root || self.index.page(parent).is_some();
        let came = ok && !job.failed && follows;
        if !follows {
            job.failed = true;
        }
        // The run's last entry may be a tail: its cells and the state at its
        // end, which the index holds as a tail under the page before it.
        let tail = job.tail.clone().filter(|_| index + 1 == job.pages.len());
        let mut gone = None;
        if came {
            match &tail {
                Some(tokens) => {
                    let page = PageId(object);
                    gone = self.index.insert_tail(pool, parent, tokens, page, Priority::NORMAL);
                }
                None => {
                    self.index.insert(pool, parent, hash, PageId(object));
                }
            }
            job.done += 1;
        } else {
            job.failed = true;
        }
        let owner = job.owner;
        if let Some(evicted) = gone {
            self.forget(evicted);
        }
        if let (true, Some((_, place, state_ok))) = (with_state, state)
            && !(came && state_ok && self.hang(hash, place, owner, false))
        {
            self.free(place);
        }
        match (came, &mut self.in_ram) {
            (true, Some(ram)) if ram.get(hash).is_none() => {
                let mut entry = Entry::new(parent, depth, tail);
                entry.on_cards = true;
                entry.stored = true;
                entry.worth = true;
                ram.insert(hash, entry, parts);
            }
            _ => self.recycle(parts, false),
        }
    }

    /// Writes everything worth writing that the drive does not have, when
    /// the engine ends: the checkpoints first (a few large records, which
    /// pass through a few buffers), then the pages, what only RAM holds the
    /// coldest first, then the pages of the devices. Waits for the writer,
    /// at most for [`DRAIN_LIMIT`], and stops the threads.
    pub(crate) fn drain(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        self.release_landed(pool);
        self.settle_leaving(pool, exec);
        let Some(ssd) = &mut self.ssd else { return };
        // Runs that come back are for requests that are gone. A checkpoint one of
        // them took back from the writer goes there again.
        let mut taken_back = Vec::new();
        for job in &mut ssd.jobs {
            job.failed = true;
            taken_back.extend(job.state_parts.take().map(|parts| (job.unwritten(), parts)));
        }
        self.draining = true;
        ssd.hold(false);
        for (unwritten, parts) in taken_back {
            self.let_go(unwritten, parts, false);
        }
        if self.ssd.as_ref().and_then(Ssd::parked).is_some_and(|parked| parked.due) {
            self.write_parked();
        }
        let begun = Instant::now();
        let order = self.in_ram.as_ref().map_or_else(Vec::new, |ram| ram.in_order());
        let cards = self.index.cached_pages();
        let left_behind = self.left_behind();
        // Checkpoints: of RAM, and of the devices' pages, as far as they are
        // due at the stop ([`Cache::stop_out`]). One whose save waits for a
        // record is not in its place yet and is not written; the conductor
        // runs the saves that wait (a request's end state) in a record of
        // their own before the drain (#81), so none waits here. A drive that
        // did not keep up lately is spared those whose conversation resumes
        // from a deeper one ([`Cache::spared`]): the stop would wait for
        // gigabytes of them, and the pages, which come after them, would miss
        // [`DRAIN_LIMIT`] (#482).
        let tails = self.index.cached_tails();
        let mut spared = HashSet::new();
        if self.ssd.as_mut().is_some_and(Ssd::slow) {
            let on_cards = cards.iter().filter(|page| page.checkpoint.is_some());
            let on_cards = on_cards.map(|page| page.hash).chain(tails.iter().map(|tail| tail.hash));
            for hash in order.iter().copied().chain(on_cards) {
                if self.holds_checkpoint(hash) && self.spared(hash) {
                    spared.insert(hash);
                }
            }
        }
        let saved = |cache: &Self, place: u32| !cache.saves.iter().any(|copy| copy.place == place);
        for hash in &order {
            let entry = self.in_ram.as_ref().and_then(|ram| ram.get(*hash));
            // Also one whose page is with the writer, as many are on a slow drive.
            let held = entry.and_then(|entry| entry.checkpoint);
            let due = held.filter(|h| h.at_stop && !h.stored && saved(self, h.place));
            if due.is_some() && spared.contains(hash) {
                self.state_lost(*hash, true);
            } else if due.is_some() {
                self.clean(Item::Checkpoint, *hash);
                self.settle_leaving(pool, exec);
            }
        }
        for page in &cards {
            if let Some(id) = page.checkpoint
                && !left_behind.contains(&page.hash)
                && saved(self, id.0 as u32)
                && let Some(mut out) =
                    self.stop_out(id.0 as u32, page.hash, page.parent, page.depth)
            {
                if spared.contains(&page.hash) {
                    self.state_lost(page.hash, true);
                    continue;
                }
                out.keep = true;
                self.ssd.as_mut().expect("checked above").queue(Kind::State, page.hash);
                self.states_out.push(out);
                self.settle_leaving(pool, exec);
            }
        }
        // And the states at the ends of the devices' tails (an anchor at the
        // end of a message, a request's end), one deeper than their pages.
        let min_cells = self.ssd.as_ref().map_or(0, |ssd| ssd.min_cells());
        for tail in &tails {
            // A tail of a text shorter than the level's least, counted by its
            // cells and not by its page's number (a request's end state, which
            // reaches the drive since #81, of a short conversation).
            let cells = u64::from(tail.depth) * u64::from(self.cells_per_page);
            if cells + tail.tokens.len() as u64 <= min_cells.saturating_sub(1) {
                continue;
            }
            let place = tail.checkpoint.0 as u32;
            if !saved(self, place) {
                if let Some(ssd) = &mut self.ssd {
                    ssd.counters.states_skipped += 1;
                }
                continue;
            }
            if let Some(mut out) = self.stop_out(place, tail.hash, tail.prior, tail.depth + 1) {
                if spared.contains(&tail.hash) {
                    self.state_lost(tail.hash, true);
                    continue;
                }
                out.keep = true;
                self.ssd.as_mut().expect("checked above").queue(Kind::State, tail.hash);
                self.states_out.push(out);
                self.settle_leaving(pool, exec);
            }
        }
        // Pages: what only RAM holds, from its buffers.
        for hash in &order {
            let due = self.in_ram.as_ref().and_then(|ram| ram.get(*hash)).is_some_and(|entry| {
                entry.worth && !entry.stored && entry.writes_whole() && entry.parts.is_some()
            });
            if due {
                self.clean(Item::Page, *hash);
            }
        }
        // And the devices' pages, through buffers of RAM, a batch at a time.
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        for page in &cards {
            let worth = self.worth.contains(&page.hash) || self.deep(page.depth);
            let ssd = self.ssd.as_ref().expect("checked above");
            let in_ram = self.in_ram.as_ref().is_some_and(|ram| ram.get(page.hash).is_some());
            if !worth || in_ram || ssd.has_or_queued(Kind::Page, page.hash) {
                continue;
            }
            let room = self.page_room(pool, exec, &mut batch, &mut notes, Some(0));
            let Some(parts) = room else { break };
            self.ssd.as_mut().expect("checked above").queue(Kind::Page, page.hash);
            batch.push(Transfer {
                kind: TransferKind::PageOut,
                object: page.page.0,
                keep_form: false,
                tail: false,
                parts,
                ok: false,
            });
            notes.push(Note::CardsOut { hash: page.hash, parent: page.parent, depth: page.depth });
            if batch.len() as u64 >= RESERVE {
                self.carry_out(pool, exec, std::mem::take(&mut batch), std::mem::take(&mut notes));
            }
            if begun.elapsed() > DRAIN_LIMIT {
                break;
            }
        }
        // And the devices' tails whose states went to the drive.
        for tail in &tails {
            let ssd = self.ssd.as_ref().expect("checked above");
            let in_ram = self.in_ram.as_ref().is_some_and(|ram| ram.get(tail.hash).is_some());
            let stated = ssd.has_or_queued(Kind::State, tail.hash);
            if !stated || in_ram || ssd.has_or_queued(Kind::Page, tail.hash) {
                continue;
            }
            let room = self.page_room(pool, exec, &mut batch, &mut notes, Some(0));
            let Some(parts) = room else { break };
            self.ssd.as_mut().expect("checked above").queue(Kind::Page, tail.hash);
            batch.push(Transfer {
                kind: TransferKind::PageOut,
                object: tail.page.0,
                keep_form: false,
                tail: false,
                parts,
                ok: false,
            });
            let depth = tail.depth + 1;
            notes.push(Note::CardsOut { hash: tail.hash, parent: tail.prior, depth });
            if batch.len() as u64 >= RESERVE {
                self.carry_out(pool, exec, std::mem::take(&mut batch), std::mem::take(&mut notes));
            }
            if begun.elapsed() > DRAIN_LIMIT {
                break;
            }
        }
        self.carry_out(pool, exec, batch, notes);
        // The writer finishes what it has.
        while self.ssd.as_ref().is_some_and(|ssd| ssd.writing > 0) && begun.elapsed() < DRAIN_LIMIT
        {
            self.wait_for_writer(None);
        }
        let Some(ssd) = &mut self.ssd else { return };
        for job in &mut ssd.jobs {
            std::mem::take(&mut job.held).release(pool);
        }
        ssd.jobs.clear();
        ssd.close();
    }
}

/// The log's line of what the level wrote in the `hours` that ended since its last line (one,
/// unless the engine did not look for longer), in the last day by every model on the directory,
/// and since the engine started.
pub(super) fn written_line(bytes: u64, hours: u64, day: u64, total: u64) -> String {
    let span = match hours {
        1 => "the last hour".to_string(),
        hours => format!("the last {hours} hours"),
    };
    format!(
        "the prompt cache wrote {} to SSD in {span}, {} in the last day, {} since the start",
        Bytes(bytes),
        Bytes(day),
        Bytes(total)
    )
}

/// The log's line when the day's write budget is spent, and when it is not any longer.
fn tell_budget(ssd: &Ssd) {
    let budget = Bytes(ssd.budget().unwrap_or(0));
    let line = if ssd.over_budget {
        format!(
            "the prompt cache wrote its budget of {budget} to SSD in the last day: it keeps only \
             what RAM holds until the oldest of that is a day old, and reads what the drive has"
        )
    } else {
        format!(
            "the prompt cache writes to SSD again: less than its budget of {budget} in the last day"
        )
    };
    ssd.tell(ssd.over_budget, line);
}
