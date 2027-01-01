//! What an engine that ends still writes to the drive, and in which order.
//!
//! The drive has [`SsdConfig::stop_limit`] for it, and a slow one does not take
//! everything in that time. So the stop writes first what the next start needs
//! to find each conversation, the newest first, and a conversation whole before
//! the next one is begun: the pages up to a checkpoint and the checkpoint. Until
//! then it wrote every checkpoint before the first page. A drive at 70 MB/s
//! spent the limit on fifty of them, nearly all replaced by later turns, and the
//! next start found nothing (#482).
//!
//! A directory that is full gives up what was used longest ago. The stop writes
//! the newest first, so it plans no more than the directory holds, and tells the
//! store afterwards what matters most ([`PageStore::used_in_order`]).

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

/// The most bytes a page's and a checkpoint's record take on the drive.
struct Sizes {
    page: u64,
    state: u64,
}

/// What the drive is to hold after the stop ([`Cache::plan_stop`]).
struct Plan {
    sizes: Sizes,
    /// The bytes the directory still has room for.
    left: u64,
    records: Vec<(Kind, ChainHash)>,
    planned: HashSet<(Kind, ChainHash)>,
    /// The segments that hold records of the plan already, which are counted.
    segments: HashSet<u32>,
}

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
    /// The collect of a stop: the plan as today, every record of it that lies only on a device
    /// copied into a host buffer within the engine's limit. When none is left it waits for the
    /// writer as today, but [`COLLECT_LIMIT`] in all; what does not fit is dropped from the end of
    /// the plan and counted. The queue, the buffers and the store then go to a [`LateWriter`],
    /// which writes the rest after the devices are released. The order is the same whether or
    /// not the drive kept up before; of what the directory cannot hold, the end of this order is
    /// not written ([`Cache::plan_stop`]).
    ///
    /// [`LateWriter`]: super::late::LateWriter
    pub(crate) fn collect(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
    ) -> Option<Arc<late::LateWriter>> {
        let started = Instant::now();
        let stop_limit = self.ssd.as_ref().map(|ssd| ssd.stop_limit);
        if let Some(limit) = stop_limit {
            self.draining = Some(started + limit.min(COLLECT_LIMIT));
        }
        self.release_landed(pool);
        self.settle_leaving(pool, exec);
        let stop_limit = stop_limit?;
        let Some(ssd) = &mut self.ssd else { return None };
        // Runs that come back are for requests that are gone. A checkpoint one of
        // them took back from the writer goes there again.
        let mut taken_back = Vec::new();
        for job in &mut ssd.jobs {
            job.failed = true;
            taken_back.extend(job.state_parts.take().map(|parts| (job.unwritten(), parts)));
        }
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
        // Checkpoints copied out of their places need plain transit buffers: make room for as
        // many as the plan names, within what the machine has free and the collect's time.
        let planned_states = plan
            .iter()
            .filter(|(kind, hash)| {
                *kind == Kind::State
                    && !self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::State, *hash))
            })
            .count();
        let available =
            self.books.as_ref().and_then(crate::ram::PinnedRam::available_after_headroom);
        let ram_left = self.books.as_ref().map(|books| books.limit().saturating_sub(books.used()));
        if let Some(ssd) = &mut self.ssd {
            match available {
                Some(available) => {
                    let room = ram_left.map_or(available, |left| available.min(left));
                    ssd.state_buffers =
                        ssd.state_buffers.max(ssd.made_states.saturating_add(planned_states));
                    ssd.state_bytes_left = Some(room);
                }
                None => {
                    // With no reading of the machine only the base buffers the budget holds.
                    ssd.state_buffers = STATE_BUFFERS.max(ssd.made_states);
                    ssd.state_bytes_left = None;
                }
            }
        }
        let mut run = Vec::new();
        for &(kind, hash) in &plan {
            if self.stop_is_over() {
                break;
            }
            match kind {
                Kind::Page => run.push(hash),
                Kind::State => {
                    if !self.stop_pages(pool, exec, &std::mem::take(&mut run)) {
                        break;
                    }
                    if !self.stop_state(pool, exec, hash, &left_behind) {
                        break;
                    }
                }
            }
        }
        if !run.is_empty() {
            let _ = self.stop_pages(pool, exec, &run);
        }
        // The collect's time is over: go on through the plan for what lies in host RAM already
        // and needs no new buffer and no transfer of a device, keeping every conversation whole
        // from its start. Only a page that lies on a device alone and finds no buffer is
        // dropped.
        if self.stop_is_over() {
            if let Some(ssd) = &mut self.ssd {
                ssd.state_bytes_left = Some(0);
            }
            for &(kind, hash) in &plan {
                if self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(kind, hash)) {
                    continue;
                }
                match kind {
                    Kind::Page => {
                        let ready = self.in_ram.as_ref().is_some_and(|ram| ram.ready(hash));
                        let stated = self
                            .ssd
                            .as_ref()
                            .is_some_and(|ssd| ssd.has_or_queued(Kind::State, hash));
                        if self.is_tail(hash) && !stated {
                            continue;
                        }
                        if !ready {
                            let in_ram =
                                self.in_ram.as_ref().is_some_and(|ram| ram.get(hash).is_some());
                            let on_device = self.index.page(hash).is_some()
                                || self.index.tail_page(hash).is_some();
                            if !in_ram
                                && on_device
                                && let Some(ram) = &mut self.in_ram
                            {
                                ram.counters.pages_dropped += 1;
                            }
                            continue;
                        }
                        if !self.earlier_pages_on_drive(hash) {
                            continue;
                        }
                        self.clean(Item::Page, hash);
                    }
                    Kind::State => {
                        if !self.due_at_stop(hash, &left_behind) || !self.state_pages_on_drive(hash)
                        {
                            continue;
                        }
                        let _ = self.stop_state(pool, exec, hash, &left_behind);
                    }
                }
            }
        }
        let dropped = plan
            .iter()
            .filter(|(kind, hash)| {
                !self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(*kind, *hash))
            })
            .count();

        let Some(ssd) = &mut self.ssd else { return None };
        for job in &mut ssd.jobs {
            std::mem::take(&mut job.held).release(pool);
        }
        ssd.jobs.clear();
        ssd.shared.queue.close();
        ssd.stop_readers();
        let work =
            ssd.writing > 0 || plan.iter().any(|&(kind, hash)| !ssd.has_or_queued(kind, hash));
        if !work {
            // Nothing to write: the threads end with the engine's cache, with no late writer.
            return None;
        }
        // The queue, the writer, the buffers and the store go to the late writer.
        let store_dir = ssd.shared.root.join(ssd.shared.fingerprint.hex());
        let (_, dummy_writer) = mpsc::channel();
        let from_writer = std::mem::replace(&mut ssd.from_writer, dummy_writer);
        let (_, dummy_day) = mpsc::channel();
        let from_day = std::mem::replace(&mut ssd.from_day, dummy_day);
        let writer = ssd.writer.take().expect("the writer thread is running");
        ssd.back.take();
        let day = std::mem::replace(&mut ssd.day, WrittenDay::new(None, day::now()));
        let stats = Arc::new(Mutex::new(late::LateStats {
            counters: std::mem::take(&mut ssd.counters),
            writing: ssd.writing,
            day,
        }));
        ssd.late = Some(stats.clone());
        ssd.handed_off = true;
        let late = late::LateTask::spawn(
            store_dir,
            ssd.shared.root.clone(),
            late::LateTask {
                shared: ssd.shared.clone(),
                from_writer,
                from_day,
                writer: Some(writer),
                log: ssd.log.clone(),
                deadline: started + stop_limit,
                stop_limit,
                plan: plan.clone(),
                wanted: states[..replaced].iter().map(|(_, hash)| *hash).collect(),
                collect_dropped: dropped,
                stats,
            },
        );
        if let Some(books) = &self.books {
            books.retire();
        }
        Some(late)
    }

    /// Waits for the late writer after the collect, for tests of the stop that read the store
    /// when it has ended.
    #[cfg(test)]
    pub(crate) fn drain(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        if let Some(late) = self.collect(pool, exec) {
            late.wait();
        }
    }

    /// The store counts the records of `plan` as used last, the first of them most.
    fn used_in_order(&self, plan: &[(Kind, ChainHash)]) {
        if let Some(ssd) = &self.ssd {
            ssd.shared.store().used_in_order(plan.iter().copied());
        }
    }

    /// The records the drive is to hold after the stop, what matters most first
    /// ([`Cache::collect`]): of `states`, the first `replaced` of which no later turn
    /// replaced, with the pages before them, and of the other pages. A tail comes
    /// after its state. Those the drive has already are among them.
    ///
    /// Only as much as the store can hold ([`PageStore::capacity`]): beyond that the store gives up what
    /// was used longest ago, and that would be what the stop wrote first. What the segments hold that
    /// the stop writes on in counts too: without it a plan that just fitted lost the first pages of the
    /// newest conversation, and the next start found nothing of it.
    fn plan_stop(
        &self,
        states: &[(Rank, ChainHash)],
        replaced: usize,
        left_behind: &HashSet<ChainHash>,
    ) -> Vec<(Kind, ChainHash)> {
        let Some(ssd) = &self.ssd else { return Vec::new() };
        let record = |room: u64| room + ares_store::BLOCK as u64;
        let sizes = Sizes {
            page: record(ssd.durable.page_room()),
            state: record(ssd.durable.state_room()),
        };
        let waiting = ssd.with_writer(Some(Kind::Page)) as u64 * sizes.page
            + ssd.with_writer(Some(Kind::State)) as u64 * sizes.state;
        let (capacity, open): (u64, Vec<_>) = {
            let store = ssd.shared.store();
            (store.capacity(), store.open_segments().collect())
        };
        let written = open.iter().map(|(_, bytes)| bytes).sum::<u64>();
        let mut plan = Plan {
            sizes,
            left: capacity.saturating_sub(waiting + written),
            records: Vec::new(),
            planned: HashSet::new(),
            segments: open.into_iter().map(|(id, _)| id).collect(),
        };
        for (_, hash) in &states[..replaced] {
            self.plan_text(&mut plan, *hash, left_behind);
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
            let way = self.way_to(&plan, hash);
            if !self.plan_records(&mut plan, way) {
                break;
            }
        }
        for (_, hash) in &states[replaced..] {
            self.plan_text(&mut plan, *hash, left_behind);
        }
        plan.records
    }

    /// Plans the checkpoint `hash` with the pages of the text up to it: all of
    /// them, or nothing when they do not fit.
    fn plan_text(&self, plan: &mut Plan, hash: ChainHash, left_behind: &HashSet<ChainHash>) {
        let on_drive = |ssd: &Ssd| ssd.has_or_queued(Kind::State, hash);
        if !self.ssd.as_ref().is_some_and(on_drive) && !self.due_at_stop(hash, left_behind) {
            return;
        }
        let mut records = self.way_to(plan, hash);
        // A tail is worth nothing on the drive without its state.
        let tail = self.is_tail(hash) && records.last() == Some(&(Kind::Page, hash));
        let tail = tail.then(|| records.pop()).flatten();
        records.push((Kind::State, hash));
        records.extend(tail);
        self.plan_records(plan, records);
    }

    /// The pages of the text up to the page or tail `hash` that `plan` lacks, the
    /// first one first: a text is found on the drive from its start.
    fn way_to(&self, plan: &Plan, hash: ChainHash) -> Vec<(Kind, ChainHash)> {
        let (mut way, mut at) = (Vec::new(), hash);
        while !plan.planned.contains(&(Kind::Page, at)) {
            way.push((Kind::Page, at));
            match self.follows_at_stop(at) {
                Some((before, depth)) if depth > 1 => at = before,
                _ => break,
            }
        }
        way.reverse();
        way
    }

    /// Adds `records` to `plan` when all of them fit. A segment that holds one of
    /// them already stays as a whole.
    fn plan_records(&self, plan: &mut Plan, records: Vec<(Kind, ChainHash)>) -> bool {
        let Some(ssd) = &self.ssd else { return false };
        let store = ssd.shared.store();
        let (mut bytes, mut segments) = (0, Vec::new());
        for (kind, hash) in &records {
            bytes += match store.segment_of(*kind, *hash) {
                Some((id, _)) if plan.segments.contains(&id) || segments.contains(&id) => 0,
                Some((id, len)) => {
                    segments.push(id);
                    len
                }
                None if *kind == Kind::Page => plan.sizes.page,
                None => plan.sizes.state,
            };
        }
        if bytes > plan.left {
            return false;
        }
        plan.left -= bytes;
        plan.segments.extend(segments);
        plan.planned.extend(records.iter().copied());
        plan.records.extend(records);
        true
    }

    /// Whether the time the collect has for the drive is over.
    fn stop_is_over(&self) -> bool {
        self.draining.is_some_and(|end| Instant::now() >= end)
    }

    /// The checkpoints a next start may resume from, in the order in which they
    /// and their pages go to the drive ([`Cache::collect`]): those due at the stop,
    /// and those the drive has or is getting, whose pages may only be here.
    fn states_at_stop(&mut self, left_behind: &HashSet<ChainHash>) -> Vec<(Rank, ChainHash)> {
        let in_ram = self.in_ram.iter().flat_map(RamLevel::checkpoints_in_order);
        let mut names: HashSet<ChainHash> = in_ram.map(|(_, hash)| hash).collect();
        names.extend(self.index.each_page().filter(|p| p.checkpoint.is_some()).map(|p| p.hash));
        names.extend(self.index.cached_tails().into_iter().map(|tail| tail.hash));
        names.extend(self.taken_by.names());
        let on_drive =
            |hash| self.ssd.as_ref().is_some_and(|ssd: &Ssd| ssd.has_or_queued(Kind::State, hash));
        names.retain(|hash| on_drive(*hash) || self.due_at_stop(*hash, left_behind));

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
            None if self.stop_states.contains_key(&hash) => true,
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
    ) -> bool {
        if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::State, hash))
            || !self.due_at_stop(hash, left_behind)
        {
            return true;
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
            return true;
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
        self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::State, hash))
    }

    /// Whether every page before `hash` is stored or queued: the earlier pages of a text stay
    /// whole from its start.
    fn earlier_pages_on_drive(&self, hash: ChainHash) -> bool {
        let Some((mut before, mut depth)) = self.follows_at_stop(hash) else { return false };
        while depth > 1 {
            let stored = self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::Page, before));
            if !stored {
                return false;
            }
            let Some((parent, parent_depth)) = self.follows_at_stop(before) else { return false };
            before = parent;
            depth = parent_depth;
        }
        true
    }

    /// Whether the pages before the checkpoint `hash` are stored or queued: for a tail the pages
    /// before it, for a page it and the pages before it.
    fn state_pages_on_drive(&self, hash: ChainHash) -> bool {
        if self.is_tail(hash) {
            self.earlier_pages_on_drive(hash)
        } else {
            let page = self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::Page, hash));
            page && self.earlier_pages_on_drive(hash)
        }
    }

    /// The pages and tails `names` go to the drive in this order, unless it has
    /// them: from their buffers in RAM, or from the devices through buffers of
    /// RAM, a batch at a time.
    fn stop_pages(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        names: &[ChainHash],
    ) -> bool {
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        let mut ok = true;
        for hash in names.iter().copied() {
            if self.stop_is_over() {
                ok = false;
                break;
            }
            if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::Page, hash)) {
                continue;
            }
            // The state of a tail may have found no buffer.
            let stated = |ssd: &Ssd| ssd.has_or_queued(Kind::State, hash);
            if self.is_tail(hash) && !self.ssd.as_ref().is_some_and(stated) {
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
                if !self.stop_is_over()
                    && let Some(ram) = &mut self.in_ram
                {
                    ram.counters.pages_dropped += 1;
                }
                ok = false;
                break;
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
        ok
    }
}
