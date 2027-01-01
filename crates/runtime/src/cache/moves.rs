//! What moves between the devices, RAM and the drive: pages that leave the
//! devices, the room RAM keeps, the trim to the allowance, a run that comes
//! back from RAM, and the batches of transfers with what they came to.

use super::ssd::{Parked, Ssd, Wait};
use super::*;

impl Cache {
    /// A page or tail that the index gave up outside of [`Cache::evict`]
    /// (one tail too many) leaves the devices. Returns whether a checkpoint
    /// went with it, which happens only without RAM below the devices.
    pub(crate) fn forget(&mut self, evicted: Evicted) -> bool {
        self.leave_cards(evicted, &HashSet::new())
    }

    /// Gives up `pages` cached pages from the ends of chains. They go to
    /// RAM, with their checkpoints, before the next record.
    pub(crate) fn evict(&mut self, pool: &mut PagePool, pages: u32) -> Evictions {
        let left_behind = self.left_behind();
        let mut given = Evictions::default();
        for _ in 0..pages {
            let Some(evicted) = self.index.evict(pool) else { break };
            given.pages += 1;
            given.checkpoints += u32::from(self.leave_cards(evicted, &left_behind));
        }
        if given.pages > 0 {
            self.evictions += 1;
        }
        given
    }

    /// What the index gave up leaves the devices: into RAM, where a copy of
    /// it may lie already. Returns whether a checkpoint went with it, which
    /// happens only without RAM below the devices. Of `left_behind` (taken
    /// before the index gave it up) a checkpoint is not written at the stop.
    pub(super) fn leave_cards(
        &mut self,
        evicted: Evicted,
        left_behind: &HashSet<ChainHash>,
    ) -> bool {
        let Evicted { page, checkpoint, root, hash, parent, depth, tail, extended_by, .. } =
            evicted;
        if let Some(tokens) = &tail {
            self.tail_left(hash, parent, tokens, extended_by);
        }
        // A tail is kept on the drive with the state at its end (where a later
        // prompt resumes), and only so; its number there is one more than the
        // page it hangs under.
        let kept = tail.is_none() || checkpoint.is_some();
        let worth = kept && self.text_worth(hash, parent, depth + u32::from(tail.is_some()));
        self.worth.remove(&hash);
        let stored = self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::State, hash));
        let at_stop =
            worth && self.deep(depth + u32::from(tail.is_some())) && !left_behind.contains(&hash);
        let held = checkpoint.map(|id| {
            let place = id.0 as u32;
            Held { place, worth, at_stop, stored, root }
        });
        let Some(ram) = &mut self.in_ram else {
            // Nothing below the devices: the checkpoint goes with its page.
            if let Some(held) = held {
                self.give_up(held.place, None);
                return true;
            }
            return false;
        };
        match ram.get(hash) {
            // RAM has the page already: nothing to copy.
            Some(entry) => {
                let spare = held.filter(|_| entry.checkpoint.is_some());
                ram.left_the_cards(hash, |entry| {
                    entry.worth |= worth;
                    if entry.checkpoint.is_none() {
                        entry.checkpoint = held;
                    }
                });
                if let Some(held) = spare {
                    self.give_up(held.place, None);
                }
            }
            None => {
                let leaving = Leaving { page, hash, parent, depth, tail, checkpoint: held, worth };
                self.leaving.push(leaving);
            }
        }
        false
    }

    /// Tells the cache that the sequence of `owner` holds `settled` cells
    /// whose full pages are published under the names of `chain`, and with
    /// `last` that it ends here. Once it is long enough for the drive, all
    /// its pages are worth writing when they leave RAM.
    pub(crate) fn note(&mut self, owner: Owner, chain: &Chain, settled: u64, last: bool) {
        let Some(ssd) = &self.ssd else { return };
        if settled < ssd.min_cells() {
            if last {
                self.cursors.remove(&owner);
            }
            return;
        }
        let full = ((settled / u64::from(self.cells_per_page)) as usize).min(chain.hashes().len());
        let from = self.cursors.get(&owner).copied().unwrap_or(0).min(full);
        for hash in &chain.hashes()[from..full] {
            match &mut self.in_ram {
                Some(ram) if ram.get(*hash).is_some() => {
                    ram.update(*hash, |entry| entry.worth = true);
                }
                _ => {
                    self.worth.insert(*hash);
                }
            }
        }
        match last {
            true => self.cursors.remove(&owner),
            false => self.cursors.insert(owner, full),
        };
    }

    /// Moves what has left the devices into RAM, and checkpoints that leave
    /// RAM out of their places for the drive: before anything writes the
    /// pool or the places again. Call it before every record.
    pub(crate) fn settle_leaving(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        if self.leaving.is_empty() && self.states_out.is_empty() {
            return;
        }
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        self.push_leaving(pool, exec, &mut batch, &mut notes);
        self.carry_out(pool, exec, batch, notes);
    }

    /// Adds the copies of what is leaving to `batch`, in front of anything
    /// that is added after them. When what it needs is held by transfers of
    /// the batch, the batch so far is carried out first: the order of the
    /// transfers stays what it was.
    pub(super) fn push_leaving(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
    ) {
        for leaving in std::mem::take(&mut self.leaving) {
            // A page whose K and V lie in host memory ranks as prompt cache, the
            // lowest user of the RAM: it goes into RAM when there is room for it
            // and is dropped otherwise. Nothing waits for the drive to make room
            // for it (hundreds of them leave at once after a long request, a
            // wait for the writer each, while the next request waits).
            let precious = leaving.worth
                && !self.is_far(leaving.page)
                && self
                    .ssd
                    .as_ref()
                    .is_some_and(|ssd| !ssd.has_or_queued(Kind::Page, leaving.hash));
            let depth = precious.then_some(leaving.depth);
            match self.page_room(pool, exec, batch, notes, depth) {
                Some(parts) => {
                    batch.push(Transfer {
                        kind: TransferKind::PageOut,
                        object: leaving.page.0,
                        keep_form: false,
                        tail: false,
                        parts,
                        ok: false,
                    });
                    notes.push(Note::ToRam(leaving));
                }
                None => {
                    self.lost(leaving);
                    if precious {
                        self.count_page_behind();
                    }
                }
            }
        }
        // Checkpoints out of their places, for the drive. Making room for
        // the pages above may have added some.
        for out in std::mem::take(&mut self.states_out) {
            // One that is not due waits in a buffer that is spare now, or goes.
            let room = match out.park {
                true => self.ssd.as_mut().and_then(|ssd| ssd.park_buffer()),
                false => self.state_room(pool, exec, batch, notes, &out),
            };
            match room {
                Some(parts) => {
                    batch.push(Transfer {
                        kind: TransferKind::StateOut,
                        object: out.place,
                        keep_form: false,
                        tail: false,
                        parts,
                        ok: false,
                    });
                    notes.push(Note::StateOut(out));
                }
                None if out.park => {}
                None => self.state_not_written(out),
            }
        }
    }

    /// A page that left the devices found no room in RAM: it is gone, and so
    /// is its checkpoint, which goes to the drive when it is due there. A
    /// page the drive has, or has been given, is not dropped: it is there.
    pub(super) fn lost(&mut self, leaving: Leaving) {
        let on_drive =
            self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::Page, leaving.hash));
        if let Some(ram) = &mut self.in_ram
            && leaving.tail.is_none()
            && !on_drive
        {
            ram.counters.pages_dropped += 1;
        }
        if let Some(held) = leaving.checkpoint {
            let depth = leaving.depth + u32::from(leaving.tail.is_some());
            let out = self.state_out_of(&held, leaving.hash, leaving.parent, depth);
            self.give_up(held.place, out);
        }
    }

    /// A buffer for a page in RAM: one that holds nothing, a new one when the
    /// allowance has room, or one that something which goes for nothing gave
    /// up. Never waits.
    pub(super) fn ram_buffer(&mut self) -> Option<Vec<crate::exec::TransitPart>> {
        // Room is being made for running sequences: nothing new comes into RAM.
        if self.giving_way {
            return None;
        }
        let mut dropped = 0;
        loop {
            if let Some(parts) = self.ram_buffer_spare() {
                return Some(parts);
            }
            if !self.give_up_free(&mut dropped) {
                return None;
            }
        }
    }

    /// A buffer for a page in RAM that holds nothing, or a new one when the allowance or the
    /// floor of pages has room: [`Cache::ram_buffer`] without giving anything up.
    pub(super) fn ram_buffer_spare(&mut self) -> Option<Vec<crate::exec::TransitPart>> {
        let ram = self.in_ram.as_mut()?;
        if let Some(parts) = ram.spare() {
            return Some(parts);
        }
        // The floor of pages is the level's whatever else the allowance
        // holds; and the room in the limit that saves of the next record
        // will lock is theirs.
        let (bytes, page) = (ram.bytes(), ram.page_bytes());
        let room = self.held() + page <= self.allowance() || bytes + page <= self.page_floor;
        let unbooked = self.books.as_ref().map_or(u64::MAX, PinnedRam::unbooked);
        // The stop's buffers of checkpoints are ordinary memory within the limit.
        let more = self.ssd.as_ref().map_or(0, Ssd::more_state_bytes);
        if room && unbooked >= page + self.pending_locks() + more {
            return self.in_ram.as_mut()?.make().ok();
        }
        None
    }

    /// [`Cache::ram_buffer`] for a page that is added to `batch`. A
    /// `precious` page, given by its number in its text, would be lost
    /// otherwise: the buffers in the batch so far go into RAM first, and then
    /// the writer writes what only RAM holds, for which the loop waits within
    /// its budget ([`Cache::wait_for_writer`]). When the drive does not keep up,
    /// a page that is worth less goes unwritten instead
    /// ([`Cache::displace_page`]). Reads that hold the buffers do not make a
    /// drive one that does not keep up.
    pub(super) fn page_room(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
        precious: Option<u32>,
    ) -> Option<Vec<crate::exec::TransitPart>> {
        loop {
            if let Some(parts) = self.ram_buffer() {
                return Some(parts);
            }
            // While room is made for running sequences nothing comes into RAM.
            let depth = precious.filter(|_| self.ssd.is_some() && !self.giving_way)?;
            if !batch.is_empty() {
                self.carry_out(pool, exec, std::mem::take(batch), std::mem::take(notes));
                continue;
            }
            if self.draining.is_some() || !self.ssd.as_mut()?.behind() {
                // The stop has an order of its own ([`Cache::drain`]).
                if self.draining.is_none() {
                    self.clean_ahead();
                }
                match self.wait_for_writer(Some(Kind::Page)) {
                    Wait::Done => continue,
                    // The writer has no page: it gets the coldest one RAM can give.
                    Wait::Idle => {
                        let coldest = self.in_ram.as_ref().and_then(RamLevel::first_dirty_page);
                        self.clean(Item::Page, coldest?);
                        continue;
                    }
                    Wait::Late if self.draining.is_some() => return None,
                    Wait::Late => self.ssd.as_mut()?.short(),
                }
            }
            if !self.displace_page(depth) {
                let ssd = self.ssd.as_mut()?;
                if ssd.with_writer(Some(Kind::Page)) > 0 {
                    ssd.short();
                }
                return None;
            }
        }
    }

    /// Gives what only RAM holds to the writer, the coldest first, until it
    /// is no more than the allowance less room for [`RESERVE`] pages and one
    /// checkpoint: what comes next then finds room without waiting for the
    /// drive. Of checkpoints no more than buffers are spare, and none that a
    /// drive that is behind is spared ([`Cache::spared`]): they stay in their
    /// places, and a later pump looks again.
    pub(super) fn clean_ahead(&mut self) {
        let Some(ssd) = &mut self.ssd else { return };
        let (behind, spare) = (ssd.behind(), ssd.spare_state_buffers());
        let mut lacks = false;
        let Some(ram) = &self.in_ram else { return };
        let reserve = RESERVE * ram.page_bytes() + self.bytes;
        let room = self.allowance().saturating_sub(reserve);
        // The places as the books count them (#331: where places share a chunk, the index's
        // checkpoints counted a place each, and a RAM level full of what only it holds beside
        // the chunks of two places was taken for one with room: the far pages that left the
        // devices after it found none and were dropped unwritten).
        let places = self.places_held();
        // The coldest first; what cannot be written yet stays for a later turn.
        for (item, hash) in ram.dirty_in_order() {
            let Some(ram) = &self.in_ram else { return };
            if ram.dirty_bytes(self.bytes) + places <= room {
                break;
            }
            if item == Item::Checkpoint {
                if self.states_out.len() >= spare {
                    lacks = true;
                    continue;
                }
                if behind && self.spared(hash) {
                    continue;
                }
            }
            self.clean(item, hash);
        }
        let dirty = self.in_ram.as_ref().map_or(0, |ram| ram.dirty_bytes(self.bytes));
        let page = self.in_ram.as_ref().map_or(0, RamLevel::page_bytes);
        if let Some(ssd) = &mut self.ssd {
            let pages = ssd.with_writer(Some(Kind::Page)) as u64;
            let states = ssd.with_writer(Some(Kind::State)) as u64;
            ssd.ahead(lacks.then_some(dirty + pages * page + states * self.bytes));
        }
    }

    /// Writes the page or the checkpoint `hash` that only RAM holds, which
    /// stays in RAM: what the writer gives back is on the drive too.
    pub(super) fn clean(&mut self, item: Item, hash: ChainHash) {
        let (Some(ram), Some(ssd)) = (&mut self.in_ram, &mut self.ssd) else { return };
        let Some(entry) = ram.get(hash) else { return };
        let (parent, depth) = (entry.parent, entry.stored_depth());
        match item {
            Item::Page => {
                if ssd.has_or_queued(Kind::Page, hash) {
                    ram.update(hash, |entry| entry.stored = true);
                    return;
                }
                let Some(parts) = ram.take(hash) else { return };
                // A text on the drive is found from its first page on: what
                // comes before it is worth writing too.
                match ram.get(parent).map(|entry| entry.worth) {
                    Some(false) => ram.update(parent, |entry| entry.worth = true),
                    Some(true) => {}
                    None => {
                        if self.index.page(parent).is_some() {
                            self.worth.insert(parent);
                        }
                    }
                }
                ssd.write(Kind::Page, hash, parent, depth, parts);
            }
            Item::Checkpoint => {
                let Some(held) = entry.checkpoint else { return };
                // A save into its place that waits for the next record has not put it there
                // yet: the place holds what it held before, and a copy now would write that
                // under this name (a tail's end state reached the drive as the 192 cells of
                // the checkpoint before it in the place, and the next turn resumed from it at
                // 309).
                if self.saves.iter().any(|copy| copy.place == held.place) {
                    return;
                }
                if ssd.has_or_queued(Kind::State, hash) {
                    ram.update(hash, |entry| {
                        if let Some(held) = &mut entry.checkpoint {
                            held.stored = true;
                        }
                    });
                    return;
                }
                ssd.queue(Kind::State, hash);
                // It counts as on the drive from now on: it is copied out
                // before its place can be written again, and a write that
                // fails costs the drive this checkpoint and nothing else.
                ram.update(hash, |entry| {
                    if let Some(held) = &mut entry.checkpoint {
                        held.stored = true;
                    }
                });
                let out =
                    StateOut { place: held.place, hash, parent, depth, keep: true, park: false };
                self.states_out.push(out);
            }
        }
    }

    /// Gives up what the allowance of the books does not hold any more: what
    /// goes for nothing first, then what only RAM holds, which is written
    /// first (its memory goes when the writer is done), then the coldest
    /// checkpoints of the index. Returns the checkpoints that went. Call it
    /// between steps only, after [`Cache::pump`]: when the allowance fell,
    /// also while nothing runs. The runs that came back from the drive in that
    /// pump are not taken: they are the prompts' that wait for them, which
    /// look at the next step ([`Cache::release_landed`]).
    pub(crate) fn trim(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) -> u32 {
        let dropped = self.trim_to_allowance(pool, exec);
        self.release_landed(pool);
        dropped
    }

    fn trim_to_allowance(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) -> u32 {
        if self.books.is_none() {
            return 0;
        }
        self.settle_leaving(pool, exec);
        self.settle();
        // Far pages that only the index holds are the prompt cache's lowest: they
        // leave the devices first, and their memory goes back to the system once
        // the pages of a piece are all free. The floor keeps none of them (#200).
        self.count_far(pool);
        // What no start can resume from goes first, whatever the allowance (#198).
        if self.far_held > 0 && self.evict_dead_far(pool, exec) {
            self.count_far(pool);
        }
        let target = self.allowance();
        // Far pages that go for nothing first: one the drive lacks waits for it (below).
        if self.held() > target && self.far_held > 0 {
            let free = self.far_free(pool);
            while self.held() > target && self.far_held > 0 && self.evict_far_unkept(pool, &free) {}
        }
        // The far pages the cut left beyond the deepest checkpoint it kept lead nowhere.
        if self.far_held > 0 && self.evict_dead_far(pool, exec) {
            self.count_far(pool);
        }
        self.settle_leaving(pool, exec);
        let mut dropped = 0;
        while self.held() > target && self.give_up_free(&mut dropped) {}
        // Far pages due on the drive, as many as must still go, are written ahead and go once
        // they are there ([`Cache::write_far_ahead`]): until then they count as going, as what
        // only RAM holds does while the writer has it (#331). Not more: what may stay is
        // written when it must go, or when the engine ends.
        let over = self.held().saturating_sub(target);
        let (due, queued) = if over > 0 { self.far_waiting(pool) } else { (0, 0) };
        let waiting = over.min(due + queued);
        self.far_write_want = waiting.saturating_sub(queued);
        self.far_writes_waiting = self.far_write_want > 0;
        // What is being written goes once it is: it counts as gone.
        let mut going = self.in_ram.as_ref().map_or(0, RamLevel::away_bytes) + waiting;
        while self.held().saturating_sub(going) > target {
            let next = self.in_ram.as_ref().and_then(|ram| ram.first_from(Class::Dirty));
            match next {
                Some((_, Item::Page, hash)) => {
                    going += self.in_ram.as_ref().map_or(0, RamLevel::page_bytes);
                    self.clean(Item::Page, hash);
                }
                Some((_, Item::Checkpoint, hash)) => {
                    dropped += self.ram_give_up(Item::Checkpoint, hash);
                }
                None if self.give_up_toward_floor(self.bytes, For::Trim) => dropped += 1,
                None => break,
            }
        }
        self.release_places(pool, exec);
        self.sweep();
        dropped
    }

    /// The chunks of the places that are unused now go back to the system,
    /// where the books hold more than the allowance, the chunks that places in
    /// use will lock counted ([`PinnedRam::sweep_checkpoints`]): here, between
    /// steps, as the conductor gives places up, and not only at the next look
    /// of the machine (#78: a chunk given back waited for a look that a
    /// machine whose memory had settled never made; #101: a trim that gave up
    /// a place after the machine's last look left its chunk beside the chunk
    /// a waiting save locked).
    fn sweep(&self) {
        if let Some(books) = &self.books {
            books.sweep_checkpoints();
        }
    }

    /// The checkpoints that went are copied out of their places for the drive,
    /// and then their places are called unused, so that their memory can go.
    fn release_places(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        self.settle_leaving(pool, exec);
        // Nothing runs: a freed place that no copy of the next record uses
        // is unused already, and the others wait for that record.
        let (saves, restores) = (&self.saves, &self.restores);
        let (waiting, unused): (Vec<u32>, Vec<u32>) = std::mem::take(&mut self.settling)
            .into_iter()
            .partition(|place| saves.iter().chain(restores).any(|copy| copy.place == *place));
        for place in unused {
            if self.free_places.contains(place) {
                self.mark(place, false);
            }
        }
        self.settling = waiting;
    }

    /// Makes room in the RAM limit for the K and V beyond VRAM of running
    /// sequences, which outrank all the prompt cache holds, `short` bytes of it: the far pages
    /// only the index holds leave the devices and find no buffer in RAM (the cache's floor keeps
    /// them from the tier of experts, not from these), in the order that loses least, as many
    /// as `short` asks (#331): those that go for nothing (the drive has them, written ahead by
    /// [`Cache::write_far_ahead`]), then the others from the ends of chains, the conversation
    /// kept above the tier last; then what RAM holds for nothing. Only when that is not enough
    /// do the pages in RAM and the checkpoints go, at once and without waiting for the drive
    /// (one due there is written only when a buffer is free), down to the places of the floor
    /// ([`super::floor_places`]) and the pages the level on SSD moves state through (a
    /// running request waits for the memory). The conductor asks the model again after each
    /// call: a piece of a far pool goes back once no page in it is in use. Returns the
    /// checkpoints that went and whether anything went at all. Between steps.
    pub(crate) fn give_way(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        short: u64,
    ) -> (u32, bool) {
        if self.books.is_none() {
            return (0, false);
        }
        self.settle_leaving(pool, exec);
        self.settle();
        let mut gone = false;
        let mut dropped = 0;
        // What goes from here waits for no buffer of the drive: a checkpoint
        // that finds none is not written (review 2 of #90: the checkpoints #90
        // writes keep the writer busy more often than main's).
        self.yielding = true;
        // From now on every far page due on the drive is written ahead: the next room taken
        // finds them there ([`Cache::write_far_ahead`]).
        self.far_pressed_now |= short > 0;
        // The far pages leave first, and find no buffer in RAM: what they free is
        // what the running sequences need.
        self.giving_way = true;
        self.count_far(pool);
        let mut freed = 0;
        let page_bytes = self.far.map_or(0, |far| far.page_bytes);
        let kept = std::mem::take(&mut self.weighed.pages);
        let free = self.far_free(pool);
        // A page of the rank `from` or of a later one goes, and with `nothing` only one that goes
        // for nothing: the conversations kept above the tier go last, the one worth least first.
        let unkept = u32::MAX;
        let stages = [(unkept, true), (0, true), (unkept, false)];
        let ranks = (0..self.weighed.count).rev().map(|rank| (rank, false));
        for (from, nothing) in stages.into_iter().chain(ranks) {
            // What RAM holds for nothing goes before a far page that is lost.
            if (from, nothing) == (unkept, false) && freed < short {
                let from_ram = self.give_way_free(short - freed, &mut dropped);
                freed += from_ram;
                gone |= from_ram > 0;
            }
            let which = |page: PageId, hash: ChainHash| {
                kept.get(&page).is_none_or(|rank| *rank >= from)
                    && (!nothing || free.contains(&hash))
            };
            while freed < short && self.far_held > 0 && self.evict_far_where(pool, which) {
                freed += page_bytes;
                gone = true;
            }
        }
        // `evict_far_where` kept the books of the kept pages in what was taken.
        self.weighed.pages = kept;
        self.count_far(pool);
        self.settle_leaving(pool, exec);
        self.giving_way = false;
        if freed >= short && gone {
            self.release_places(pool, exec);
            self.yielding = false;
            return (dropped, gone);
        }
        // What is in a transfer goes when it is back, and what is with the writer after this.
        let held = |cache: &Self| cache.in_ram.as_ref().map_or(0, RamLevel::bytes);
        let before = held(self);
        let ready: Vec<ChainHash> = self.in_ram.as_ref().map_or_else(Vec::new, |ram| {
            ram.in_order().into_iter().filter(|hash| ram.ready(*hash)).collect()
        });
        for hash in ready {
            dropped += self.ram_give_up(Item::Page, hash);
            gone = true;
        }
        if let Some(ram) = &mut self.in_ram
            && ram.bytes() > self.page_floor
            && ram.free_bytes() > 0
        {
            ram.shed();
            gone = true;
        }
        let freed = freed + (before - held(self));
        gone |= self.give_way_from_writer(short.saturating_sub(freed), &mut dropped) > 0;
        // The floor: its places as the books count them (a place that shares a
        // chunk holds the chunk, #78), the newest checkpoint and the one its request
        // resumed from (#198). Two checkpoints whose places share a chunk the floor's do
        // not lie in stay for less than a page of K and V: what is more is the running
        // sequences'.
        let over = page_bytes.min(self.bytes);
        while self.places_held() > self.place_floor && self.give_up_toward_floor(over, For::Floor) {
            dropped += 1;
            gone = true;
        }
        self.release_places(pool, exec);
        // Every place that went is unlocked, not only down to the allowance: the
        // running sequences wait for that memory (#197).
        if let Some(books) = &self.books
            && books.release_unused_checkpoints() > 0
        {
            gone = true;
        }
        self.yielding = false;
        (dropped, gone)
    }

    /// Gives up what RAM holds for nothing while the cache gives way (pages and checkpoints the
    /// devices or the drive hold too, or not worth writing, and the buffers that hold nothing),
    /// until `need` bytes went, and returns the bytes of RAM that went.
    fn give_way_free(&mut self, need: u64, dropped: &mut u32) -> u64 {
        let Some(before) = self.in_ram.as_ref().map(RamLevel::bytes) else { return 0 };
        // A buffer given up goes back to the system with the others that hold nothing.
        let spare = |cache: &Self| cache.in_ram.as_ref().map_or(0, RamLevel::free_bytes);
        while spare(self) < need
            && let Some((Class::Copy | Class::Free, item, hash)) =
                self.in_ram.as_ref().and_then(RamLevel::first)
        {
            *dropped += self.ram_give_up(item, hash);
        }
        let ram = self.in_ram.as_mut().expect("checked above");
        if ram.bytes() > self.page_floor {
            ram.shed();
        }
        before.saturating_sub(ram.bytes())
    }

    /// Gives up pages that wait for the writer while the cache gives way, until `need` bytes
    /// went or RAM is at its floor, and returns the bytes that went. A drive that keeps up has
    /// written them within the budget of the step loop ([`Cache::wait_for_writer`]) and loses
    /// nothing; from any other the pages it has not begun are taken back unwritten, the ends of
    /// texts first. Until they were, a slow drive held memory that a running request ended for.
    fn give_way_from_writer(&mut self, need: u64, dropped: &mut u32) -> u64 {
        let held = |cache: &Self| cache.in_ram.as_ref().map_or(0, RamLevel::bytes);
        let before = held(self);
        while before - held(self) < need && held(self) > self.page_floor {
            match self.wait_for_writer(Some(Kind::Page)) {
                Wait::Done => {}
                Wait::Idle => break,
                Wait::Late => match self.take_page_back(0) {
                    Some(went) => *dropped += went.unwrap_or(0),
                    None => break,
                },
            }
            while let Some((_, item, hash)) = self.in_ram.as_ref().and_then(RamLevel::first) {
                *dropped += self.ram_give_up(item, hash);
            }
            if let Some(ram) = &mut self.in_ram {
                ram.shed();
            }
        }
        before - held(self)
    }

    /// Whether the model moves pages of the pool ([`TransferKind::PageMove`]): its devices carry
    /// transfers out.
    pub(crate) fn moves_pages(&self) -> bool {
        self.durable.is_some()
    }

    /// The cells behind its newest ones that a device may still hold in the form of new ones.
    pub(crate) fn settle_cells(&self) -> u64 {
        self.durable.as_ref().map_or(0, |durable| u64::from(durable.settle_cells))
    }

    /// Whether the next record copies pages, by the numbers they have now: a page it copies from
    /// may be free already, and nothing may come into it before.
    pub(crate) fn copies_pages(&self) -> bool {
        !self.page_copies.is_empty()
    }

    /// Whether only the index holds one of the full pages before `first`: asked before every
    /// step, so it counts and does not walk the index. The partly used pages at which the turns
    /// of a conversation ended do not count: they do not move ([`Cache::idle_before`]).
    pub(crate) fn has_idle_before(&self, pool: &PagePool, first: u32) -> bool {
        let idle = |page: &PageId| pool.refcount(*page) == 1 && pool.is_cached(*page);
        let pages = (0..first.min(pool.capacity())).map(PageId).filter(idle).count();
        let tails = self.index.each_tail().map(|(_, page)| page);
        pages > tails.filter(|page| page.0 < first && idle(page)).count()
    }

    /// Up to `most` of the full pages before `first` that only the index holds, in the order it gives
    /// them up ([`PrefixIndex::eviction_order`]).
    pub(crate) fn idle_before(&self, pool: &PagePool, first: u32, most: usize) -> Vec<PageId> {
        let wanted = |page: &CachedPage| page.page.0 < first;
        let order = self.index.eviction_order(pool, |_, _| true, wanted, most);
        order.into_iter().map(|page| page.page).collect()
    }

    /// Pages of the pool have moved (`moved`, from the old number to the new), in `took`.
    pub(crate) fn moved(&mut self, moved: &HashMap<PageId, PageId>, took: std::time::Duration) {
        debug_assert!(self.leaving.is_empty(), "what leaves was copied before");
        self.index.rename(moved);
        self.weighed.rename(moved);
        self.transfers.batches += 1;
        self.transfers.ns += took.as_nanos() as u64;
    }

    /// The owner a run that comes back from RAM or the drive is announced to
    /// the index under: one no sequence has.
    pub(super) fn import_owner(&mut self) -> Owner {
        self.next_import += 1;
        Owner(u64::MAX - self.next_import)
    }

    /// A page of the pool for `cells` more cells of `held`, a run that comes
    /// back: when the pool has none free, a cached page nobody holds leaves
    /// the devices, and its copy into RAM goes into `batch` before what comes
    /// in. `false` when there is none either.
    pub(super) fn take_page(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        held: &mut Sequence,
        cells: u64,
        batch: &mut Vec<Transfer>,
        notes: &mut Vec<Note>,
    ) -> bool {
        if held.append(pool, cells).is_ok() {
            return true;
        }
        self.evict(pool, 1);
        self.push_leaving(pool, exec, batch, notes);
        held.append(pool, cells).is_ok()
    }

    /// Hangs the checkpoint in `place` on the page or tail named `hash` for
    /// `owner`, kept longest with `root`; the checkpoint it replaces there is
    /// released. `false` when the index has no such entry: the place holds
    /// nothing it keeps.
    pub(super) fn hang(&mut self, hash: ChainHash, place: u32, owner: Owner, root: bool) -> bool {
        match self.index.attach_checkpoint(hash, CheckpointId(u64::from(place)), owner) {
            Ok(before) => {
                if root {
                    self.index.mark_root(hash);
                }
                self.placed.insert(place, hash);
                if let Some(before) = before {
                    self.release(before);
                }
                true
            }
            Err(_) => false,
        }
    }

    /// The tails that RAM has, or has handed the writer, where the pages end that
    /// RAM can bring back of `chain` between `have` and `total`, as far as the
    /// text `looked` goes on with them whole.
    pub(super) fn tails_in_ram(
        &self,
        chain: &Chain,
        looked: &[u64],
        have: usize,
        total: usize,
    ) -> Vec<ChainHash> {
        let Some(ram) = &self.in_ram else { return Vec::new() };
        let at = have + run_of(&self.index, &chain.hashes()[have..total], |hash| ram.ready(hash));
        let rest = &looked[at * self.cells_per_page as usize..];
        let tails = ram.each_tail_under(chain.before(at));
        tails.filter(|(_, tokens)| rest.starts_with(tokens)).map(|(hash, _)| hash).collect()
    }

    /// Copies what RAM holds after the `found` pages of the index for a
    /// prompt of `tokens` (named in `chain`) back to the devices, where it
    /// enters the index. For a model with recurrent state the run ends at
    /// the deepest checkpoint it has, unless a tail with the state at its
    /// end follows or the drive goes on to a deeper one. Returns the pages
    /// and tails that came.
    pub(super) fn import_from_ram(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        chain: &Chain,
        tokens: &[u64],
        found: &PrefixMatch,
    ) -> u32 {
        let Some(ram) = &self.in_ram else { return 0 };
        let per_page = self.cells_per_page as usize;
        let looked = &tokens[..tokens.len() - 1];
        let have = found.pages.len();
        let total = (looked.len() / per_page).min(chain.hashes().len());
        let names = &chain.hashes()[have.min(total)..total];
        let run = run_of(&self.index, names, |hash| ram.ready(hash));
        // A checkpoint RAM has, or one that comes back alone once the pages are in
        // the index ([`Cache::want_state`]): on the drive, on its way there or in a
        // buffer. Pages that a prompt took back from the writer are only here, while
        // their checkpoint went before them: neither level had both, and the
        // prompt was computed from its start (#482).
        let has_state = |hash: ChainHash| {
            ram.get(hash).is_some_and(|entry| entry.checkpoint.is_some())
                || self
                    .ssd
                    .as_ref()
                    .is_some_and(|ssd| ssd.at_hand(hash) || ssd.has_or_queued(Kind::State, hash))
        };
        // A tail where the run ends, unless the index has a better one.
        let rest = &looked[(have + run) * per_page..];
        let tail = (found.tail.is_none() || run > 0)
            .then(|| {
                let tails = ram.tails_under(chain.before(have + run)).map(|(hash, entry)| {
                    ((hash, has_state(hash)), entry.tail.as_deref().unwrap_or(&[]))
                });
                best_tail(tails, rest)
            })
            .flatten()
            .map(|((hash, checkpoint), shared, whole)| (shared, whole, checkpoint, hash));
        let (run, tail) = if self.recurrent {
            let deepest = deepest(names, run, has_state);
            // The drive goes on: pages with a state after the run, or a tail
            // with the state at its end where the run ends (an anchor whose
            // state RAM no longer has): RAM gives its pages, the drive the rest.
            let after = &rest[..rest.len().min(per_page - 1)];
            let next = chain.hashes().get(have + run).copied();
            let drive = self.ssd.as_ref().is_some_and(|ssd| {
                ssd.reaches_state(&names[run..])
                    || ssd.has_tail(chain.before(have + run), next, after)
            });
            match tail {
                Some((_, true, true, hash)) => (run, Some(hash)),
                _ if drive => (run, None),
                _ => (deepest.map_or(0, |at| at + 1), None),
            }
        } else {
            (run, tail.map(|(.., hash)| hash))
        };
        if run == 0 && tail.is_none() {
            return 0;
        }
        // What the index matched is held, so that room made for the run does
        // not take it; the run is taken out of RAM's order first, so that
        // room made for pages that leave the devices does not take it either.
        let kept = Sequence::from_shared(pool, &found.table(), found.cells(per_page as u32));
        let run = run_pages(chain, have, run);
        let tail = tail.map(|hash| {
            let entry = self.in_ram.as_ref().and_then(|ram| ram.get(hash)).expect("listed above");
            (hash, entry.parent, entry.tail.as_ref().map_or(0, Vec::len))
        });
        let mut taken: Vec<(ChainHash, ChainHash, u32, Vec<crate::exec::TransitPart>)> = Vec::new();
        let ram = self.in_ram.as_mut().expect("checked above");
        for (hash, parent, cells) in run
            .iter()
            .map(|(hash, parent, _)| (*hash, *parent, per_page as u32))
            .chain(tail.map(|(hash, parent, cells)| (hash, parent, cells as u32)))
        {
            match ram.take(hash) {
                Some(parts) => taken.push((hash, parent, cells, parts)),
                None => break,
            }
        }
        let owner = self.import_owner();
        let root = chain.root();
        let settle = u64::from(self.durable.as_ref().map_or(0, |durable| durable.settle_cells));
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        let mut held = Sequence::new();
        let mut left = Vec::new();
        let count = taken.len();
        for (i, (hash, parent, cells, parts)) in taken.into_iter().enumerate() {
            if !self.take_page(pool, exec, &mut held, u64::from(cells), &mut batch, &mut notes) {
                left.push((hash, parts));
                continue;
            }
            let page = *held.pages().last().expect("a page was appended");
            // A tail keeps the form it has, as the newest cells of a run do.
            let tail_page = tail.is_some() && i + 1 == count;
            let behind = (count - 1 - i) as u64 * per_page as u64;
            let depth = run.get(i).map_or(0, |(_, _, depth)| *depth);
            let keep_form = tail_page || keeps_form(depth, behind, settle, per_page as u64);
            batch.push(Transfer {
                kind: TransferKind::PageIn,
                object: page.0,
                keep_form,
                tail: tail_page,
                parts,
                ok: false,
            });
            notes.push(Note::FromRam { hash, parent, owner, root });
        }
        if let Some(ram) = &mut self.in_ram {
            for (hash, parts) in left {
                ram.give(hash, parts);
            }
        }
        let read = self.in_ram.as_ref().map_or(0, |ram| ram.counters.pages_read);
        self.carry_out(pool, exec, batch, notes);
        held.release(pool);
        kept.release(pool);
        (self.in_ram.as_ref().map_or(0, |ram| ram.counters.pages_read) - read) as u32
    }

    /// Carries out `batch` and what it came to.
    pub(super) fn carry_out(
        &mut self,
        pool: &mut PagePool,
        exec: &mut dyn Executor,
        mut batch: Vec<Transfer>,
        notes: Vec<Note>,
    ) {
        if batch.is_empty() {
            return;
        }
        let begun = Instant::now();
        if exec.transfer(&mut batch).is_err() {
            for transfer in &mut batch {
                transfer.ok = false;
            }
        }
        // Once for the cache, whichever level the batch is for.
        self.transfers.batches += 1;
        self.transfers.ns += begun.elapsed().as_nanos() as u64;
        self.finish(pool, batch, notes);
    }

    /// What the transfers of a batch came to, in their order.
    pub(super) fn finish(&mut self, pool: &mut PagePool, batch: Vec<Transfer>, notes: Vec<Note>) {
        let mut state_in: Option<(u64, u32, bool)> = None;
        for (transfer, note) in batch.into_iter().zip(notes) {
            let Transfer { object, parts, ok, .. } = transfer;
            match note {
                Note::ToRam(leaving) => {
                    let Some(ram) = &mut self.in_ram else { continue };
                    if !ok {
                        ram.recycle(parts);
                        self.lost(leaving);
                        continue;
                    }
                    let Leaving { hash, parent, depth, tail, checkpoint, worth, .. } = leaving;
                    let stored =
                        self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::Page, hash));
                    let mut entry = Entry::new(parent, depth, tail);
                    entry.checkpoint = checkpoint;
                    entry.worth = worth;
                    entry.stored = stored;
                    ram.counters.pages_in += 1;
                    if ram.get(hash).is_some() {
                        // A copy came in meanwhile: this one is not needed,
                        // and the checkpoint goes on the one that is there.
                        ram.recycle(parts);
                        let spare = checkpoint.filter(|_| {
                            ram.get(hash).is_some_and(|entry| entry.checkpoint.is_some())
                        });
                        ram.update(hash, |entry| {
                            if entry.checkpoint.is_none() {
                                entry.checkpoint = checkpoint;
                            }
                        });
                        if let Some(held) = spare {
                            self.give_up(held.place, None);
                        }
                        continue;
                    }
                    ram.insert(hash, entry, parts);
                }
                Note::FromRam { hash, parent, owner, root } => {
                    let Some(ram) = &mut self.in_ram else { continue };
                    ram.give(hash, parts);
                    // A run from RAM enters the index in order, and ends at
                    // a page that did not come: what follows it would hang
                    // on nothing. A first page follows the chain's root, which
                    // is the model's root or one of a LoRA configuration's.
                    let follows =
                        parent == self.root || parent == root || self.index.page(parent).is_some();
                    if !ok || !follows {
                        continue;
                    }
                    let tail = ram.get(hash).and_then(|entry| entry.tail.clone());
                    let mut held = None;
                    ram.update(hash, |entry| {
                        entry.on_cards = true;
                        held = entry.checkpoint.take();
                    });
                    ram.counters.pages_read += 1;
                    match tail {
                        None => {
                            self.index.insert(pool, parent, hash, PageId(object));
                        }
                        Some(tokens) => {
                            let page = PageId(object);
                            let dropped = self.index.insert_tail(
                                pool,
                                parent,
                                &tokens,
                                page,
                                Priority::NORMAL,
                            );
                            if let Some(evicted) = dropped {
                                self.leave_cards(evicted, &HashSet::new());
                            }
                        }
                    }
                    if let Some(held) = held
                        && !self.hang(hash, held.place, owner, held.root)
                    {
                        self.give_up(held.place, None);
                    }
                }
                Note::CardsOut { hash, parent, depth } => {
                    let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                    match ok {
                        true => ssd.write(Kind::Page, hash, parent, depth, parts),
                        false => {
                            ssd.unqueue(Kind::Page, hash);
                            self.far_unwritable.insert(hash);
                            if let Some(ram) = &mut self.in_ram {
                                ram.recycle(parts);
                            }
                        }
                    }
                }
                Note::StateOut(out) => {
                    let ssd = self.ssd.as_mut().expect("only with a level on SSD");
                    match (ok, out.park) {
                        (true, true) => {
                            let StateOut { hash, parent, depth, .. } = out;
                            ssd.park(Parked { hash, parent, depth, parts, due: false });
                        }
                        (false, true) => ssd.free_states.push(parts),
                        (true, false) => {
                            let StateOut { hash, parent, depth, .. } = out;
                            ssd.write(Kind::State, hash, parent, depth, parts)
                        }
                        (false, false) => {
                            ssd.free_states.push(parts);
                            ssd.counters.states_skipped += 1;
                            self.not_on_its_way(out.hash);
                        }
                    }
                }
                Note::StateIn { job } => {
                    state_in = Some((job, object, ok));
                    if let Some(ssd) = &mut self.ssd {
                        ssd.free_states.push(parts);
                    }
                }
                Note::StateAlone { job, unwritten } => {
                    let landed = self.state_alone(job, object, ok);
                    self.let_go(unwritten, parts, landed);
                }
                Note::PageIn { job, index } => {
                    let state = state_in.take_if(|(of, ..)| *of == job);
                    self.page_in(pool, job, index, object, parts, ok, state);
                }
            }
        }
    }
}
