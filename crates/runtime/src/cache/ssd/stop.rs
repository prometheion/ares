//! What an engine that ends still writes to the drive, and in which order.
//!
//! The drive has [`SsdConfig::stop_limit`] for it, and a slow one does not take
//! everything in that time. So the stop writes first what the next start needs
//! to find each conversation, the newest first, and a conversation whole before
//! the next one is begun: the pages up to a checkpoint and the checkpoint. Until
//! then it wrote every checkpoint before the first page. A drive at 70 MB/s
//! spent the limit on fifty of them, nearly all replaced by later turns, and the
//! next start found nothing (#482).

use std::cmp::Reverse;

use super::*;

/// How soon a checkpoint goes to the drive at the stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Rank {
    /// The last anchor of a request, or the state at its end, that no later
    /// turn replaced: the next turn of a conversation resumes from one of the two.
    Resumes,
    /// Another that no later turn replaced: a root, or one inside a prompt.
    Kept,
    /// The drive can be spared it ([`Cache::spared`]), or a page before it is
    /// lost and nothing finds it.
    Replaced,
}

/// Where a page or tail lies in its text: the page it follows and its number
/// on the drive ([`Entry::stored_depth`]).
type Follows = (ChainHash, u32);

impl Cache {
    /// Writes what is worth writing and the drive does not have, when the engine
    /// ends, in this order:
    ///
    /// 1. for each request, the newest first, the last anchor and then the state
    ///    at its end, as far as no later turn replaced them, each after the pages
    ///    before it (the anchor serves a next turn that parts inside the reply as
    ///    well);
    /// 2. the other checkpoints that no later turn replaced, with their pages;
    /// 3. the other pages, those used last first;
    /// 4. the checkpoints that a later turn replaced.
    ///
    /// The order is the same whether or not the drive kept up before. After
    /// [`SsdConfig::stop_limit`] nothing more goes to the writer, and what it has
    /// not begun is dropped. Then the threads stop.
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
        let mut done = HashSet::new();
        for (_, hash) in &states[..replaced] {
            self.stop_text(pool, exec, *hash, &left_behind, &mut done);
        }
        // The pages no checkpoint leads to: RAM's left the devices before theirs.
        let ram = self.in_ram.as_ref().map_or_else(Vec::new, RamLevel::in_order);
        let ram = ram.into_iter().filter(|hash| {
            let entry = self.in_ram.as_ref().and_then(|ram| ram.get(*hash));
            entry.is_some_and(|entry| entry.worth && entry.tail.is_none())
        });
        let cards = self.index.cached_pages().into_iter();
        let cards = cards.filter(|page| self.worth.contains(&page.hash) || self.deep(page.depth));
        let pages: Vec<ChainHash> = ram.chain(cards.map(|page| page.hash)).collect();
        for hash in pages.into_iter().rev() {
            self.stop_pages(pool, exec, hash, &mut done);
        }
        for (_, hash) in &states[replaced..] {
            self.stop_text(pool, exec, *hash, &left_behind, &mut done);
        }
        self.stop_writer(&states[..replaced]);

        let Some(ssd) = &mut self.ssd else { return };
        for job in &mut ssd.jobs {
            std::mem::take(&mut job.held).release(pool);
        }
        ssd.jobs.clear();
        ssd.close();
    }

    /// Waits until the writer has written what it was given, or the stop's time
    /// is over: then it drops what it has not begun, and the log says how much of
    /// `wanted` a next start finds.
    fn stop_writer(&mut self, wanted: &[(Rank, ChainHash)]) {
        while self.wait_for_writer(None) == Wait::Done {}
        if !self.stop_is_over() {
            return;
        }
        let Some(ssd) = &mut self.ssd else { return };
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
                && self.is_whole(*hash, &mut known, Self::follows_on_drive)
        });
        let found = found.count();
        let ssd = self.ssd.as_ref().expect("checked above");
        ssd.tell(
            true,
            format!(
                "the prompt cache's drive did not take everything in the {} s a stop gives it: \
                 {found} of the {} checkpoints it still had to write for conversations that go on \
                 are there with their pages, the newest first; the others are computed again",
                ssd.stop_limit.as_secs(),
                wanted.len()
            ),
        );
    }

    /// Whether the time the stop has for the drive is over.
    fn stop_is_over(&self) -> bool {
        self.draining.is_some_and(|end| Instant::now() >= end)
    }

    /// The checkpoints a next start may resume from, in the order in which they
    /// and their pages go to the drive ([`Cache::drain`]): those due at the stop,
    /// and those the drive has or is getting, whose pages may only be here.
    fn states_at_stop(&mut self, left_behind: &HashSet<ChainHash>) -> Vec<(Rank, ChainHash)> {
        let in_ram = self.in_ram.iter().flat_map(RamLevel::checkpoints_in_order);
        let mut names: HashSet<ChainHash> = in_ram.map(|(_, hash)| hash).collect();
        names.extend(self.index.each_page().filter(|p| p.checkpoint.is_some()).map(|p| p.hash));
        names.extend(self.index.cached_tails().into_iter().map(|tail| tail.hash));
        names.extend(self.taken_by.names());
        let mut there = HashMap::new();
        names.retain(|hash| {
            let queued = |ssd: &Ssd| ssd.has_or_queued(Kind::State, *hash);
            match self.ssd.as_ref().is_some_and(queued) {
                // With every page there is nothing left to write.
                true => !self.is_whole(*hash, &mut there, Self::follows_on_drive),
                false => self.due_at_stop(*hash, left_behind),
            }
        });

        // For each request, how deep its last anchor lies.
        let mut anchors: HashMap<Owner, u64> = HashMap::new();
        let mut states = Vec::with_capacity(names.len());
        let mut known = HashMap::new();
        for hash in names {
            let replaced = !self.is_whole(hash, &mut known, Self::follows_at_stop)
                || left_behind.contains(&hash)
                || self.spared(hash);
            let by = self.taken_by.request(hash);
            let cells = self.cells_at_stop(hash);
            if let (Some((owner, false)), false) = (by, replaced) {
                let deepest = anchors.entry(owner).or_default();
                *deepest = cells.max(*deepest);
            }
            states.push((hash, replaced, by, cells));
        }
        let mut ranked: Vec<_> = (states.into_iter())
            .map(|(hash, replaced, by, cells)| {
                let rank = match by {
                    _ if replaced => Rank::Replaced,
                    Some((owner, end)) if end || anchors.get(&owner) == Some(&cells) => {
                        Rank::Resumes
                    }
                    _ => Rank::Kept,
                };
                // An anchor before the end of its request: it is less deep.
                (rank, Reverse(by.map(|(owner, _)| owner.0)), cells, hash.to_bytes(), hash)
            })
            .collect();
        ranked.sort_unstable_by_key(|(rank, by, cells, bytes, _)| (*rank, *by, *cells, *bytes));
        ranked.into_iter().map(|(rank, .., hash)| (rank, hash)).collect()
    }

    /// The cells of the text up to the end of the page or tail `hash`.
    fn cells_at_stop(&self, hash: ChainHash) -> u64 {
        let per_page = u64::from(self.cells_per_page);
        let pages = self.follows_at_stop(hash).map_or(0, |(_, depth)| u64::from(depth));
        match self.tail_text(hash) {
            Some((_, tokens, _)) => pages.saturating_sub(1) * per_page + tokens.len() as u64,
            None => pages * per_page,
        }
    }

    /// Where the page or tail `hash` lies in its text, as far as a level knows it.
    fn follows_at_stop(&self, hash: ChainHash) -> Option<Follows> {
        let index = &self.index;
        (index.page(hash).map(|(_, parent, depth)| (parent, depth)))
            .or_else(|| index.tail(hash).map(|(prior, depth, _)| (prior, depth + 1)))
            .or_else(|| {
                let entry = self.in_ram.as_ref()?.get(hash)?;
                Some((entry.parent, entry.stored_depth()))
            })
            .or_else(|| self.follows_on_drive(hash))
    }

    /// Where the page or tail `hash` lies in its text, when the drive has it.
    fn follows_on_drive(&self, hash: ChainHash) -> Option<Follows> {
        self.ssd.as_ref()?.shared.store().follows(hash)
    }

    /// Whether every page of the text up to `hash` is where `follows` looks. `known` keeps the
    /// answers.
    fn is_whole(
        &self,
        hash: ChainHash,
        known: &mut HashMap<ChainHash, bool>,
        follows: impl Fn(&Self, ChainHash) -> Option<Follows>,
    ) -> bool {
        let (mut way, mut at) = (Vec::new(), hash);
        let whole = loop {
            if let Some(whole) = known.get(&at) {
                break *whole;
            }
            way.push(at);
            match follows(self, at) {
                Some((_, 0 | 1)) => break true,
                Some((before, _)) => at = before,
                None => break false,
            }
        };
        known.extend(way.into_iter().map(|hash| (hash, whole)));
        whole
    }

    /// Whether the checkpoint `hash`, which the drive lacks, is written at the
    /// stop: as [`Cache::stop_out`] says of one in the index, unless it is among
    /// `left_behind`, and as was decided when it left the devices of one in RAM.
    fn due_at_stop(&self, hash: ChainHash, left_behind: &HashSet<ChainHash>) -> bool {
        let entry = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        match entry.and_then(|entry| entry.checkpoint) {
            Some(held) => held.at_stop && !held.stored,
            None => !left_behind.contains(&hash) && self.index_stop_out(hash).is_some(),
        }
    }

    /// [`Cache::stop_out`] for the checkpoint that hangs on the index's page or
    /// tail `hash`. A tail of a text shorter than the level's least, counted by
    /// its cells and not by its page's number (a request's end state, which
    /// reaches the drive since #81, of a short conversation), is not written.
    fn index_stop_out(&self, hash: ChainHash) -> Option<StateOut> {
        let place = self.index.checkpoint(hash)?.0 as u32;
        if let Some((_, parent, depth)) = self.index.page(hash) {
            return self.stop_out(place, hash, parent, depth);
        }
        let (prior, depth, tokens) = self.index.tail(hash)?;
        let cells = u64::from(depth) * u64::from(self.cells_per_page) + tokens as u64;
        let least = self.ssd.as_ref().map_or(0, |ssd| ssd.min_cells());
        if cells < least {
            return None;
        }
        self.stop_out(place, hash, prior, depth + 1)
    }

    /// The pages of the text up to the checkpoint `hash` go to the drive, then
    /// the checkpoint, and then its page when that is a tail, which is worth
    /// nothing there without it.
    fn stop_text(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        hash: ChainHash,
        left_behind: &HashSet<ChainHash>,
        done: &mut HashSet<ChainHash>,
    ) {
        let tail = self.is_tail(hash);
        let to = match tail {
            true => self.follows_at_stop(hash).filter(|(_, depth)| *depth > 1).map(|at| at.0),
            false => Some(hash),
        };
        if let Some(to) = to {
            self.stop_pages(pool, exec, to, done);
        }
        if self.stop_is_over() {
            return;
        }
        self.stop_state(pool, exec, hash, left_behind);
        let stated = |ssd: &Ssd| ssd.has_or_queued(Kind::State, hash);
        if tail && self.ssd.as_ref().is_some_and(stated) && done.insert(hash) {
            self.stop_write(pool, exec, &[hash]);
        }
    }

    /// Whether `hash` names a tail, as far as the levels in memory know it.
    fn is_tail(&self, hash: ChainHash) -> bool {
        let in_ram = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        self.index.tail(hash).is_some() || in_ram.is_some_and(|entry| entry.tail.is_some())
    }

    /// The checkpoint `hash` goes to the drive, when it is due there at the stop.
    /// One whose save waits for a record is not in its place yet and is not
    /// written; the conductor runs the saves that wait (a request's end state) in
    /// a record of their own before the drain (#81), so none waits here.
    fn stop_state(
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
            None => self.index_stop_out(hash),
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

    /// The pages of the text up to the page `hash` that are not among `done` go
    /// to the drive, the first one first: a text is found there from its start.
    fn stop_pages(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        hash: ChainHash,
        done: &mut HashSet<ChainHash>,
    ) {
        if self.stop_is_over() {
            return;
        }
        let (mut way, mut at) = (Vec::new(), hash);
        while done.insert(at) {
            way.push(at);
            match self.follows_at_stop(at) {
                Some((before, depth)) if depth > 1 => at = before,
                _ => break,
            }
        }
        way.reverse();
        self.stop_write(pool, exec, &way);
    }

    /// The pages and tails `names` go to the drive in this order, unless it has
    /// them: from their buffers in RAM, or from the devices through buffers of
    /// RAM, a batch at a time.
    fn stop_write(&mut self, pool: &mut PagePool, exec: &mut dyn Executor, names: &[ChainHash]) {
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        for hash in names.iter().copied() {
            if self.stop_is_over() {
                break;
            }
            if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::Page, hash)) {
                continue;
            }
            if let Some(ram) = self.in_ram.as_ref().filter(|ram| ram.get(hash).is_some()) {
                if ram.ready(hash) {
                    self.carry_out(
                        pool,
                        exec,
                        std::mem::take(&mut batch),
                        std::mem::take(&mut notes),
                    );
                    self.clean(Item::Page, hash);
                }
                continue;
            }
            let index = &self.index;
            let page = index.page(hash).map(|(page, ..)| page).or_else(|| index.tail_page(hash));
            let (Some(page), Some((parent, depth))) = (page, self.follows_at_stop(hash)) else {
                continue;
            };
            let Some(parts) = self.page_room(pool, exec, &mut batch, &mut notes, Some(0)) else {
                if let Some(ram) = &mut self.in_ram {
                    ram.counters.pages_dropped += 1;
                }
                continue;
            };
            self.ssd.as_mut().expect("checked above").queue(Kind::Page, hash);
            batch.push(Transfer {
                kind: TransferKind::PageOut,
                object: page.0,
                keep_form: false,
                tail: false,
                parts,
                ok: false,
            });
            notes.push(Note::CardsOut { hash, parent, depth });
            if batch.len() as u64 >= RESERVE {
                self.carry_out(pool, exec, std::mem::take(&mut batch), std::mem::take(&mut notes));
            }
        }
        self.carry_out(pool, exec, batch, notes);
    }
}
