//! The stop as it was up to 0.1.1, when the devices were held until the drive had everything or its
//! time was over, for the test that compares what the two leave on the drive
//! (`what_a_stop_stored_before_it_still_stores`).

use super::*;

impl Cache {
    /// [`Cache::drain`] and all that follows, with the plan it went by.
    pub(crate) fn drain_told(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
    ) -> Vec<(Kind, ChainHash)> {
        let limit = self.ssd.as_ref().expect("a level on SSD").stop_limit;
        let late = self.drain(pool, exec, Instant::now() + limit).expect("a level on SSD");
        let plan = late.plan.clone();
        self.ssd = Some(late.write(|ends| ends));
        plan
    }

    pub(crate) fn drain_before(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
    ) -> Vec<(Kind, ChainHash)> {
        self.release_landed(pool);
        self.settle_leaving(pool, exec);
        let ssd = self.ssd.as_mut().expect("a level on SSD");
        // Runs that come back are for requests that are gone. A checkpoint one of
        // them took back from the writer goes there again.
        let mut taken_back = Vec::new();
        for job in &mut ssd.jobs {
            job.failed = true;
            taken_back.extend(job.state_parts.take().map(|parts| (job.unwritten(), parts)));
        }
        self.draining = Some(Instant::now() + ssd.stop_limit);
        ssd.hold(false);
        for (unwritten, parts) in taken_back {
            self.let_go(unwritten, parts, false);
        }
        if self.ssd.as_ref().and_then(Ssd::parked).is_some_and(|parked| parked.due) {
            self.write_parked();
        }

        let left_behind = self.left_behind();
        let states = self.states_at_stop(&left_behind);
        let replaced = states.partition_point(|(rank, _)| *rank < Rank::Replaced);
        let plan = self.plan_stop(&states, replaced, &left_behind);
        self.used_in_order(&plan);
        let mut run = Vec::new();
        for record in &plan {
            match *record {
                (Kind::Page, hash) => run.push(hash),
                (Kind::State, hash) => {
                    self.stop_pages(pool, exec, &std::mem::take(&mut run));
                    if !self.stop_is_over() {
                        self.stop_state_before(pool, exec, hash, &left_behind);
                    }
                }
            }
        }
        self.stop_pages(pool, exec, &run);
        self.stop_writer_before(&states[..replaced]);

        let ssd = self.ssd.as_mut().expect("a level on SSD");
        for job in &mut ssd.jobs {
            std::mem::take(&mut job.held).release(pool);
        }
        ssd.jobs.clear();
        ssd.close();
        // What was written first is what the next engine gives up last.
        self.used_in_order(&plan);
        plan
    }

    fn stop_writer_before(&mut self, wanted: &[(Rank, ChainHash)]) {
        while self.wait_for_writer(None) == Wait::Done {}
        if !self.stop_is_over() {
            return;
        }
        let ssd = self.ssd.as_mut().expect("a level on SSD");
        for job in ssd.shared.queue.take_all() {
            let job = ssd.taken_back(job);
            match (job.kind, &mut self.in_ram) {
                (Kind::State, _) => ssd.counters.states_skipped += 1,
                (Kind::Page, Some(ram)) => ram.counters.pages_dropped += 1,
                (Kind::Page, None) => {}
            }
        }
        let mut known = HashMap::new();
        let found = wanted.iter().filter(|(_, hash)| {
            self.ssd.as_ref().is_some_and(|ssd| ssd.stored(Kind::State, *hash))
                && is_whole(*hash, &mut known, |at| self.follows_on_drive(at))
        });
        let found = found.count();
        let ssd = self.ssd.as_ref().expect("checked above");
        let (all, missing) = match wanted.len() {
            all if found == all => (all, "only what later turns replaced is not written"),
            all => (all, "the others are computed again"),
        };
        ssd.tell(
            found < all,
            format!(
                "the prompt cache's drive did not take everything in the {} s a stop gives it: \
                 {found} of the {all} checkpoints that conversations go on from are there with \
                 their pages, the newest first; {missing}",
                ssd.stop_limit.as_secs(),
            ),
        );
    }

    fn stop_state_before(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        hash: ChainHash,
        left_behind: &HashSet<ChainHash>,
    ) {
        if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::State, hash))
            || !self.due_at_stop(hash, left_behind)
        {
            return;
        }
        let entry = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        let out = match entry.and_then(|entry| entry.checkpoint) {
            Some(_) => None,
            None => self.stop_states.remove(&hash).or_else(|| self.index_stop_out(hash)),
        };
        let place = out.as_ref().map(|out| out.place);
        if let Some(ssd) = &mut self.ssd
            && self.saves.iter().any(|copy| Some(copy.place) == place)
        {
            ssd.counters.states_skipped += 1;
            return;
        }
        match out {
            // Also one whose page is with the writer.
            None => self.clean(Item::Checkpoint, hash),
            Some(mut out) => {
                out.keep = true;
                self.ssd.as_mut().expect("checked above").queue(Kind::State, hash);
                self.states_out.push(out);
            }
        }
        self.settle_leaving(pool, exec);
    }
}
