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

#[cfg(test)]
mod before;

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

/// How much faster than it was so far the drive may get in the rest of the stop's time and still
/// not reach what the stop gives up ([`Stop::look`]).
const FASTER: f64 = 2.0;
/// The part of the stop's time that is one [`Watched`] stretch: 5 s of two minutes.
const STRETCH: u32 = 24;
/// The stretches before anything is given up: a drive that stood still in one was not slow.
const STRETCHES: u32 = 2;
/// How long the stop waits for the writer before it looks again at what the drive will reach.
const MOMENT: Duration = Duration::from_millis(100);

/// How fast the writer wrote since the stop began, by stretches of the time it was writing.
#[derive(Default)]
pub(super) struct Watched {
    stretch: Duration,
    bytes: u64,
    took: Duration,
    stretches: u32,
    /// The most bytes a second in one of the stretches.
    fastest: f64,
}

impl Watched {
    fn new(stretch: Duration) -> Self {
        Self { stretch, ..Self::default() }
    }

    /// A record of `bytes` took the writer `took`.
    pub(super) fn wrote(&mut self, bytes: u64, took: Duration) {
        (self.bytes, self.took) = (self.bytes + bytes, self.took + took);
        if self.took >= self.stretch && !self.took.is_zero() {
            self.fastest = self.fastest.max(self.bytes as f64 / self.took.as_secs_f64());
            self.stretches += 1;
            (self.bytes, self.took) = (0, Duration::ZERO);
        }
    }

    fn rate(&self) -> Option<f64> {
        (self.stretches >= STRETCHES).then_some(self.fastest)
    }
}

/// A stop on its way through its plan, while the devices are still held ([`Cache::drain`]).
struct Stop {
    plan: Vec<(Kind, ChainHash)>,
    /// The record of the plan that goes now.
    at: usize,
    /// The drive does not reach what the plan has from here on.
    reach: usize,
    /// From here on no page of the plan has a buffer left to take.
    taken: usize,
    /// Pages and tails that are not written: nothing finds what follows them in their texts.
    lost: HashSet<ChainHash>,
    ends: Instant,
    looked: Option<Instant>,
    /// The memory the machine can spare for more buffers of checkpoints.
    spare: u64,
}

impl Stop {
    /// What the drive cannot reach any more, were it [`FASTER`] than in its fastest stretch so far:
    /// the stop need not hold the devices for that, and its buffers are free for what comes before
    /// it. A drive that has shown no rate yet may reach everything.
    fn look(&mut self, ssd: &Ssd) {
        let Some(rate) = ssd.watched.rate() else { return };
        if self.looked.is_some_and(|looked| looked.elapsed() < MOMENT) {
            return;
        }
        self.looked = Some(Instant::now());
        let left = self.ends.saturating_duration_since(Instant::now()).as_secs_f64();
        let reaches = (FASTER * rate * left) as u64;
        let goes = |(kind, hash): &(Kind, ChainHash)| {
            !self.lost.contains(hash) && !ssd.has_or_queued(*kind, *hash)
        };
        let rest = &self.plan[self.at..];
        let sizes: Vec<u64> = rest
            .iter()
            .map(|record| if goes(record) { ssd.room_of(record.0) } else { 0 })
            .collect();
        // The bytes before each record: what the writer has comes first.
        let mut before = ssd.waiting_bytes();
        let fits = sizes.iter().take_while(|size| {
            let begins = before < reaches;
            before += **size;
            begins
        });
        self.reach = self.at + fits.count();
    }

    /// Whether the drive does not reach the record that goes now.
    fn beyond(&self) -> bool {
        self.at >= self.reach
    }
}

/// Whether every page of the text up to `hash` is where `follows` looks. `known` keeps the
/// answers.
pub(super) fn is_whole(
    hash: ChainHash,
    known: &mut HashMap<ChainHash, bool>,
    follows: impl Fn(ChainHash) -> Option<Follows>,
) -> bool {
    let (mut way, mut at) = (Vec::new(), hash);
    let whole = loop {
        if let Some(whole) = known.get(&at) {
            break *whole;
        }
        way.push(at);
        match follows(at) {
            Some((_, 0 | 1)) => break true,
            Some((before, _)) => at = before,
            None => break false,
        }
    };
    known.extend(way.into_iter().map(|hash| (hash, whole)));
    whole
}

impl Cache {
    /// Puts what is worth writing and the drive does not have into host memory and into the
    /// writer's queue, when the engine ends, in this order:
    ///
    /// 1. for each request, the newest first, the last anchor and then the state
    ///    at its end, as far as no later turn replaced them, each after the pages
    ///    before it (the anchor serves a next turn that parts inside the reply as
    ///    well);
    /// 2. the other checkpoints that no later turn replaced, with their pages;
    /// 3. the other pages, those used last first;
    /// 4. the checkpoints that a later turn replaced.
    ///
    /// The order is the same whether or not the drive kept up before. Of what the directory
    /// cannot hold, the end of this order is not written ([`Cache::plan_stop`]).
    ///
    /// The devices can go when this returns: [`Late`] writes the queue without them, until
    /// [`SsdConfig::stop_limit`] after now. So what lies in RAM costs no wait, and what lies on the
    /// devices alone waits only for a buffer. It gets one that holds nothing, one of a page the
    /// drive has, or a new one; one of a page at the end of the plan which the drive will not
    /// reach ([`Stop::look`]); and otherwise the next the writer gives back. What the drive can
    /// take in its time is never given up for an earlier end.
    ///
    /// [`Late`]: late::Late
    pub(crate) fn drain(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
    ) -> Option<late::Late> {
        self.release_landed(pool);
        self.settle_leaving(pool, exec);
        let ssd = self.ssd.as_mut()?;
        // Runs that come back are for requests that are gone. A checkpoint one of
        // them took back from the writer goes there again.
        let mut taken_back = Vec::new();
        for job in &mut ssd.jobs {
            job.failed = true;
            taken_back.extend(job.state_parts.take().map(|parts| (job.unwritten(), parts)));
        }
        let ends = Instant::now() + ssd.stop_limit;
        ssd.watched = Watched::new(ssd.stop_limit / STRETCH);
        self.draining = Some(ends);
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
        self.keep_planned(&plan);
        let mut stop = Stop {
            at: 0,
            reach: plan.len(),
            taken: plan.len(),
            lost: HashSet::new(),
            ends,
            looked: None,
            spare: self
                .books
                .as_ref()
                .and_then(crate::ram::PinnedRam::spare_of_the_machine)
                .unwrap_or(0),
            plan,
        };
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        while stop.at < stop.plan.len() && !self.stop_is_over() {
            let (kind, hash) = stop.plan[stop.at];
            let before = self.follows_at_stop(hash).map(|(before, _)| before);
            if before.is_some_and(|before| stop.lost.contains(&before)) {
                stop.lost.insert(hash);
            }
            if !stop.lost.contains(&hash) {
                match kind {
                    Kind::Page => {
                        self.stop_page(pool, exec, hash, &mut stop, &mut batch, &mut notes);
                    }
                    Kind::State => {
                        self.carry_out(
                            pool,
                            exec,
                            std::mem::take(&mut batch),
                            std::mem::take(&mut notes),
                        );
                        self.stop_state(pool, exec, hash, &left_behind, &mut stop);
                    }
                }
            }
            stop.at += 1;
        }
        self.carry_out(pool, exec, batch, notes);

        let mut ssd = self.ssd.take()?;
        for job in &mut ssd.jobs {
            std::mem::take(&mut job.held).release(pool);
        }
        ssd.jobs.clear();
        let Stop { plan, .. } = stop;
        let dropped = plan.iter().filter(|(kind, hash)| !ssd.has_or_queued(*kind, *hash)).count();
        let wanted = states[..replaced].iter().map(|(_, hash)| *hash).collect();
        Some(late::Late { ssd, plan, wanted, dropped, ends })
    }

    /// [`Cache::drain`] and all that follows, for a test that looks at the level afterwards.
    #[cfg(test)]
    pub(crate) fn drain_all(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        self.ssd = self.drain(pool, exec).map(|late| late.write(|| false));
    }

    /// Of the pages in RAM those of `plan` are kept until they are written, also where the devices,
    /// which go now, hold them too. The others go for nothing.
    fn keep_planned(&mut self, plan: &[(Kind, ChainHash)]) {
        let Some(ram) = &mut self.in_ram else { return };
        let pages: HashSet<ChainHash> =
            plan.iter().filter(|(kind, _)| *kind == Kind::Page).map(|(_, hash)| *hash).collect();
        for hash in ram.in_order() {
            ram.update(hash, |entry| {
                entry.worth = pages.contains(&hash);
                entry.on_cards = false;
            });
        }
    }

    /// The store counts the records of `plan` as used last, the first of them most.
    fn used_in_order(&self, plan: &[(Kind, ChainHash)]) {
        if let Some(ssd) = &self.ssd {
            ssd.shared.store().used_in_order(plan.iter().copied());
        }
    }

    /// The records the drive is to hold after the stop, what matters most first
    /// ([`Cache::drain`]): of `states`, the first `replaced` of which no later turn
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
        let on_drive =
            |hash| self.ssd.as_ref().is_some_and(|ssd: &Ssd| ssd.has_or_queued(Kind::State, hash));
        names.retain(|hash| on_drive(*hash) || self.due_at_stop(*hash, left_behind));

        // For each request, how deep its last anchor lies.
        let mut anchors: HashMap<Owner, u64> = HashMap::new();
        let mut states = Vec::with_capacity(names.len());
        let mut known = HashMap::new();
        for hash in names {
            let replaced = !is_whole(hash, &mut known, |at| self.follows_at_stop(at))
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
        stop: &mut Stop,
    ) {
        if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::State, hash))
            || !self.due_at_stop(hash, left_behind)
            || !self.stop_state_room(stop)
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

    /// Waits until a buffer for a checkpoint is there ([`Cache::state_room`] takes it). Past the
    /// buffers the plan of the RAM counts ([`SsdConfig::transit_ram`]) more are made, as far as
    /// the engine's limit and the machine have room. `false` when none is to be had, or the
    /// drive does not reach the checkpoint.
    fn stop_state_room(&mut self, stop: &mut Stop) -> bool {
        loop {
            let Some(ssd) = &mut self.ssd else { return false };
            if ssd.spare_state_buffers() > 0 {
                return true;
            }
            let (more, one) = (ssd.more_state_bytes(), ssd.room_of(Kind::State));
            if let Some(books) = &self.books
                && books.unbooked() >= more + one
                && stop.spare >= more + one
                && books.spare_of_the_machine().is_some_and(|spare| spare >= one)
            {
                ssd.state_buffers += 1;
                return true;
            }
            stop.look(ssd);
            if stop.beyond() || self.stop_is_over() {
                return false;
            }
            if self.wait_for_writer_at_most(Some(Kind::State), MOMENT) == Wait::Idle {
                return false;
            }
        }
    }

    /// The page or tail `hash` goes to the drive, unless it has it: from its buffer in RAM, or
    /// from the devices through one, a batch at a time.
    fn stop_page(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        hash: ChainHash,
        stop: &mut Stop,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
    ) {
        if self.ssd.as_ref().is_none_or(|ssd| ssd.has_or_queued(Kind::Page, hash)) {
            return;
        }
        // The state of a tail may have found no buffer.
        let stated = |ssd: &Ssd| ssd.has_or_queued(Kind::State, hash);
        if self.is_tail(hash) && !self.ssd.as_ref().is_some_and(stated) {
            return;
        }
        if let Some(ram) = self.in_ram.as_ref().filter(|ram| ram.get(hash).is_some()) {
            if ram.ready(hash) {
                self.carry_out(pool, exec, std::mem::take(batch), std::mem::take(notes));
                self.clean(Item::Page, hash);
            }
            return;
        }
        let index = &self.index;
        let page = index.page(hash).map(|(page, ..)| page).or_else(|| index.tail_page(hash));
        let (Some(page), Some((parent, depth))) = (page, self.follows_at_stop(hash)) else {
            return;
        };
        let Some(parts) = self.stop_page_room(pool, exec, stop, batch, notes) else {
            if let Some(ram) = &mut self.in_ram {
                ram.counters.pages_dropped += 1;
            }
            stop.lost.insert(hash);
            return;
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
            self.carry_out(pool, exec, std::mem::take(batch), std::mem::take(notes));
        }
    }

    /// A buffer for the page of the devices that goes now ([`Cache::drain`]).
    fn stop_page_room(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        stop: &mut Stop,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
    ) -> Option<Vec<TransitPart>> {
        loop {
            if let Some(parts) = self.ram_buffer() {
                return Some(parts);
            }
            if !batch.is_empty() {
                self.carry_out(pool, exec, std::mem::take(batch), std::mem::take(notes));
                continue;
            }
            stop.look(self.ssd.as_ref()?);
            if stop.beyond() || self.stop_is_over() {
                return None;
            }
            if self.take_unreached(stop) {
                continue;
            }
            if self.wait_for_writer_at_most(Some(Kind::Page), MOMENT) == Wait::Idle {
                // The writer has no page: it gets the next one of the plan that lies in RAM.
                let ram = self.in_ram.as_ref()?;
                let next = stop.plan[stop.at..]
                    .iter()
                    .find(|(kind, hash)| *kind == Kind::Page && ram.ready(*hash))?;
                self.clean(Item::Page, next.1);
            }
        }
    }

    /// Gives up the last page of the plan that lies in RAM and that the drive does not reach.
    fn take_unreached(&mut self, stop: &mut Stop) -> bool {
        let Some(ram) = &self.in_ram else { return false };
        while stop.taken > stop.reach {
            stop.taken -= 1;
            let (kind, hash) = stop.plan[stop.taken];
            if kind == Kind::Page && ram.ready(hash) {
                self.ram_give_up(Item::Page, hash);
                stop.lost.insert(hash);
                return true;
            }
        }
        false
    }
}
