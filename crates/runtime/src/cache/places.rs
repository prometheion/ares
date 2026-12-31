//! The checkpoint places: a new place with room made for it, what goes for
//! nothing first, the saves, restores and copies of the next record.

use ares_api::LostState;

use super::anchors::{Incoming, Newcomer};
use super::*;

/// How a free place ranks for a new checkpoint, the least first: whether the
/// allowance has no room for what it adds, whether its memory must be locked,
/// what it adds, and how long ago it was freed.
type Rank = (bool, bool, u64, usize);

/// With this many places the cache keeps the checkpoint the newest request resumed from beside the
/// newest one.
const RESUMABLE: usize = 2;

/// A state from the drive for whoever waits for it.
const NOBODYS: Newcomer = Newcomer { what: Incoming::Awaited, by: Owner(u64::MAX), at: 0 };

impl Cache {
    /// The place of a new checkpoint, with room made for it, and how many
    /// checkpoints that cost. What goes for nothing makes room first; then,
    /// when the checkpoints are as many as the allowance holds, those of
    /// pages that left the devices go before those of the index. `None` when
    /// all it holds spares more than `new` ([`anchors`]).
    ///
    /// [`anchors`]: super::anchors
    pub(super) fn new_place(&mut self, new: Newcomer) -> (Option<u32>, u32) {
        let mut dropped = 0;
        while self.held() + self.least_adds() > self.allowance()
            && self.give_up_for_a_place(&mut dropped)
        {}
        // The places a step's saves have been given count: what it saves would
        // otherwise lie beyond the places the allowance holds, and the next trim
        // give up more than those (#491).
        let (room, gone) = self.make_room_for_one(new, self.reserved.len());
        dropped += gone;
        if !room {
            return (None, dropped);
        }
        let place = self.free_place(&mut dropped);
        if let Some(place) = place {
            self.mark(place, true);
        }
        (place, dropped)
    }

    /// The place for the checkpoint of a run that comes back from the drive
    /// for a request that waits for it ([`Cache::new_place`]). When there is
    /// none, what RAM holds goes for it, the first to go first and without a
    /// write (pages only RAM holds among them): the request that waits
    /// outranks texts that may come again, and the prompt cache gives way by
    /// dropping, never by writing while a request waits. `None` when RAM has
    /// nothing more to give.
    pub(super) fn import_place(&mut self) -> (Option<u32>, u32) {
        let mut dropped = 0;
        loop {
            let (place, more) = self.new_place(NOBODYS);
            dropped += more;
            if place.is_some() {
                return (place, dropped);
            }
            let next = (self.in_ram.as_ref())
                .and_then(|ram| ram.in_order().into_iter().find(|hash| ram.ready(*hash)));
            let Some(hash) = next else { return (None, dropped) };
            dropped += self.ram_give_up(Item::Page, hash);
            if self.in_ram.as_ref().is_some_and(|ram| ram.get(hash).is_some()) {
                return (None, dropped);
            }
        }
    }

    /// Gives checkpoints up until the index and RAM hold one fewer than the
    /// budget allows, with `reserved` places taken for others beside them,
    /// those of pages that left the devices before those of the index; whether
    /// there is room for `new` then, and how many went.
    fn make_room_for_one(&mut self, new: Newcomer, reserved: usize) -> (bool, u32) {
        let capacity = self.policy_now().capacity() as u64;
        let in_ram = |cache: &Self| cache.in_ram.as_ref().map_or(0, |ram| ram.checkpoints());
        let mut dropped = 0;
        while self.index.checkpoints() as u64 + in_ram(self) + reserved as u64 + 1 > capacity {
            if !self.give_up_ram_checkpoint() && !self.give_up_first(For::New(new)) {
                return (false, dropped);
            }
            dropped += 1;
        }
        (true, dropped)
    }

    /// A place for a checkpoint whose memory the limit of the books holds: a
    /// free place whose memory is locked already if there is one, else one
    /// whose first use the limit has room for, made by giving up what goes
    /// for nothing. The devices lock a place when a copy of a step first uses
    /// it, and a lock beyond the limit would fail that step: pages in RAM
    /// share the limit with the places, so this is not given by the number
    /// of places alone. `None` when there is no such place. `dropped` counts
    /// the checkpoints that went to make room.
    ///
    /// Where several places share a chunk of locked memory (a device part
    /// whose place is under half a chunk), a place adds its whole chunk to
    /// what the cache holds unless a place in use lies in it already
    /// ([`Cache::held`]). The place chosen is one whose chunk the allowance
    /// has room for, if there is one (place 0, alone in its chunk, when the
    /// cache is at its floor of one place), then one whose memory is locked,
    /// then the one that adds least; among equals the one freed last (#78:
    /// the one checkpoint of the floor lay in a chunk of four, which stayed
    /// locked while the cache counted one place).
    pub(super) fn free_place(&mut self, dropped: &mut u32) -> Option<u32> {
        let Some(books) = self.books.clone() else {
            return self.free_places.pop().or_else(|| self.unused_place());
        };
        loop {
            let (chunks, count) = self.chunks_in_use();
            let held = self.held();
            let room = self.allowance().saturating_sub(held);
            let pending = self.pending_places();
            let pending_lock = books.places_lock(&pending);
            let unbooked = books.unbooked();
            let unused = (self.next_place < self.capacity).then_some(self.next_place);
            // (outside the allowance, needs a lock, what it adds, the newer
            // free place first), and where it is.
            let mut best: Option<(Rank, Option<usize>, u32)> = None;
            let candidates = (self.free_places.iter().enumerate())
                .map(|(at, place)| (Some(at), place))
                .chain(unused.map(|place| (None, place)));
            for (at, place) in candidates {
                let adds = self.adds(chunks.as_ref(), count, place);
                let lock = chunks.as_ref().map_or(0, |chunks| chunks.place_lock(place));
                // The saves' chunks and this place's, each once: the sum is
                // never less, so only a place that might not fit is counted.
                if lock > 0 && unbooked < pending_lock + lock {
                    let mut places = pending.clone();
                    places.push(place);
                    if unbooked < books.places_lock(&places) {
                        continue;
                    }
                }
                let newer = at.map_or(usize::MAX, |at| self.free_places.len() - at);
                let key = (adds > room, lock > 0, adds, newer);
                if best.as_ref().is_none_or(|(k, _, _)| key < *k) {
                    best = Some((key, at, place));
                }
            }
            match best {
                Some((_, Some(at), _)) => return Some(self.free_places.remove(at)),
                Some((_, None, _)) => return self.unused_place(),
                None => {}
            }
            if !self.give_up_for_a_place(dropped) {
                return None;
            }
        }
    }

    /// [`Cache::give_up_free`] for the place of a new checkpoint, or else a
    /// checkpoint in RAM that waits for the drive though its conversation
    /// resumes from a deeper one ([`Cache::least_in_ram`]): the state a
    /// running conversation goes on from outranks it. While the drive is behind
    /// such ones stay in their places, and a new checkpoint that found none was
    /// not taken: the next turn replayed 7562 rows, 62 s on the 27B (#482).
    fn give_up_for_a_place(&mut self, dropped: &mut u32) -> bool {
        if self.give_up_free(dropped) {
            return true;
        }
        let went = self.least_in_ram().map_or(0, |hash| self.ram_give_up(Item::Checkpoint, hash));
        *dropped += went;
        went > 0
    }

    /// With a level on SSD, the checkpoint in RAM that costs least: the one used
    /// longest ago of those that go without a write, or else of those a drive
    /// that does not keep up is spared ([`Cache::spared`]).
    fn least_in_ram(&mut self) -> Option<ChainHash> {
        self.ssd.as_ref()?;
        let held = self.in_ram.as_ref()?.checkpoints_in_order();
        held.into_iter().find(|(free, hash)| *free || self.spared(*hash)).map(|(_, hash)| hash)
    }

    /// The least a place that is free or never used adds to what the cache
    /// holds as the books count it: nothing for a place whose chunk holds a
    /// place in use already, else its chunk; a place without books.
    pub(super) fn least_adds(&self) -> u64 {
        let (chunks, count) = self.chunks_in_use();
        let unused = (self.next_place < self.capacity).then_some(self.next_place);
        let mut least = None;
        for place in self.free_places.iter().chain(unused) {
            let adds = self.adds(chunks.as_ref(), count, place);
            least = Some(least.map_or(adds, |least: u64| least.min(adds)));
            if adds == 0 {
                break;
            }
        }
        least.unwrap_or(self.bytes)
    }

    /// The places that hold a checkpoint or are taken for one, the first
    /// first.
    pub(super) fn places_in_use(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.next_place).filter(|place| !self.free_places.contains(*place))
    }

    /// The bytes the devices will lock for the saves of the next record and
    /// the saves inside a step reserved for it: the chunks of the places they
    /// use whose memory is not locked yet, each once. Nothing else may book
    /// that room of the limit before the record has run.
    pub(super) fn pending_locks(&self) -> u64 {
        let Some(books) = &self.books else { return 0 };
        books.places_lock(&self.pending_places())
    }

    /// The places of the next record's saves and of the saves inside a step
    /// reserved for it.
    pub(super) fn pending_places(&self) -> Vec<u32> {
        self.saves.iter().map(|copy| copy.place).chain(self.reserved.iter().copied()).collect()
    }

    /// Keeps the saves of the next record and the saves inside its step
    /// (`inner`, the conductor's, whose places are reserved here) within the
    /// room the limit leaves for the memory their places lock as the step is
    /// handed over. The room was free when the places were taken, and only
    /// what outranks the prompt cache takes it before the step: the K and V
    /// beyond VRAM of running sequences, locked just before the record is
    /// written. When they did, what goes for nothing goes first, then the
    /// saves whose places need memory, those inside the step first and the
    /// last of each first: their checkpoints are not taken, and no step fails
    /// for the lock of a place. Returns the checkpoints given up.
    pub(crate) fn fit_saves(&mut self, inner: &mut Vec<crate::InnerSave>) -> u32 {
        let Some(books) = self.books.clone() else { return 0 };
        let mut dropped = 0;
        while books.unbooked() < self.pending_locks() {
            if self.give_up_free(&mut dropped) {
                continue;
            }
            if let Some(at) = inner.iter().rposition(|save| books.place_lock(save.place) > 0) {
                self.unreserve(inner.remove(at).place);
                dropped += 1;
                continue;
            }
            let restores = &self.restores;
            let save = self.saves.iter().rposition(|copy| {
                books.place_lock(copy.place) > 0
                    && !restores.iter().any(|restore| restore.place == copy.place)
            });
            let Some(at) = save else { break };
            let place = self.saves[at].place;
            if let Some(hash) = self.placed.get(&place).copied()
                && self.index.checkpoint(hash) == Some(CheckpointId(u64::from(place)))
            {
                let _ = self.index.set_checkpoint(hash, None);
            }
            self.give_up(place, None);
            dropped += 1;
        }
        dropped
    }

    /// What the limit lacks of room for the places of the floor that hold nothing now, the first
    /// ones, and for those granted for checkpoints inside a prompt ([`Cache::weigh`]): none of them
    /// is taken without it ([`Cache::free_place`]). The tier of experts gives it
    /// ([`Model::make_room_for_places`]).
    ///
    /// [`Model::make_room_for_places`]: crate::Model::make_room_for_places
    pub(crate) fn floor_lacks(&self) -> u64 {
        let Some(books) = self.books.as_ref().filter(|_| self.recurrent) else { return 0 };
        // The tier would give the granted ones at the end of its next step, and a prompt is read in
        // few: the 35B took 100 000 tokens in four, and the last found the first place (#483).
        // Beside the places of the texts kept: counted against the floor's alone, those took the
        // granted ones' part, and a second long prompt found its places late again.
        let floor = self.floor_places().max(self.weighed.places).min(self.capacity);
        let used: Vec<u32> = self.places_in_use().collect();
        let free = (0..floor).filter(|place| !used.contains(place));
        let free: Vec<u32> = free.take((floor as usize).saturating_sub(used.len())).collect();
        let room = books.unbooked().saturating_sub(self.pending_locks());
        books.places_lock(&free).saturating_sub(room)
    }

    /// Locks the memory of the places the next record saves into, which [`Cache::fit_saves`] found
    /// room for. `false` when the limit has none after all: the tier of experts and the machine's
    /// watcher change the books beside the conductor.
    pub(crate) fn hold_saves(&self) -> bool {
        let books = self.books.as_ref();
        books.is_none_or(|books| books.hold_places(&self.pending_places()).is_ok())
    }

    /// What the saves of the next record still lack of the room their places lock once
    /// [`Cache::fit_saves`] has given up all it may, and the slot whose restore reads the place
    /// of such a save. Those saves stay: a follow-up turn resumes from the state its
    /// conversation's last turn saves with the same record, into a place whose memory is not
    /// locked yet. `None`: room enough. The slot is `None` only when nothing a restore reads
    /// lacks room (`fit_saves` gives up every other save that needs memory).
    pub(crate) fn places_short(&self) -> Option<(u64, Option<u32>)> {
        let books = self.books.as_ref()?;
        let short = self.pending_locks().saturating_sub(books.unbooked());
        if short == 0 {
            return None;
        }
        let slot = (self.saves.iter().rev())
            .filter(|copy| books.place_lock(copy.place) > 0)
            .find_map(|copy| self.restores.iter().find(|r| r.place == copy.place))
            .map(|restore| restore.slot);
        Some((short, slot))
    }

    /// A place never used so far, if there is one.
    pub(super) fn unused_place(&mut self) -> Option<u32> {
        (self.next_place < self.capacity).then(|| {
            self.next_place += 1;
            self.next_place - 1
        })
    }

    /// Gives one thing up that is worth little: a buffer that holds nothing,
    /// a page or checkpoint in RAM that the devices or the drive hold too or
    /// that is not worth writing, or a checkpoint of the index that later
    /// requests have left behind (written first when it is due on the drive).
    /// `false` when there is nothing of the kind. `dropped` counts the
    /// checkpoints.
    pub(super) fn give_up_free(&mut self, dropped: &mut u32) -> bool {
        if let Some(ram) = &mut self.in_ram {
            if ram.free_bytes() > 0 {
                ram.shed();
                return true;
            }
            if let Some((Class::Copy | Class::Free, item, hash)) = ram.first() {
                *dropped += self.ram_give_up(item, hash);
                return true;
            }
        }
        // The stop writes the index's in an order of its own ([`Cache::drain`]).
        if self.draining.is_none() && self.give_up_left_behind() {
            *dropped += 1;
            return true;
        }
        false
    }

    /// Gives up the page or the checkpoint `hash` in RAM, the checkpoint
    /// with its page; what is due on the drive goes there. Returns the
    /// checkpoints that went.
    pub(super) fn ram_give_up(&mut self, item: Item, hash: ChainHash) -> u32 {
        let writes = self.ssd.is_some();
        let Some(ram) = &mut self.in_ram else { return 0 };
        let (held, parent, depth) = match item {
            Item::Page => {
                let Some(entry) = ram.remove(hash) else { return 0 };
                let unwritten = !entry.on_cards && entry.worth && !entry.stored;
                if unwritten && entry.tail.is_none() && writes {
                    ram.counters.pages_dropped += 1;
                }
                let depth = entry.stored_depth();
                if let Some(parts) = entry.parts {
                    ram.recycle(parts);
                }
                (entry.checkpoint, entry.parent, depth)
            }
            Item::Checkpoint => {
                let mut held = None;
                ram.update(hash, |entry| held = entry.checkpoint.take());
                let entry = ram.get(hash).expect("the entry is there");
                (held, entry.parent, entry.stored_depth())
            }
        };
        let Some(held) = held else { return 0 };
        if self.draining.is_some() {
            // The stop writes what is due then, and in an order of its own: until its turn the
            // checkpoint keeps its place, though its page gave the buffer up for another.
            if held.at_stop && !held.stored {
                let (place, keep, park) = (held.place, true, false);
                let out = StateOut { place, hash, parent, depth, keep, park };
                self.stop_states.insert(hash, out);
                return 0;
            }
            self.give_up(held.place, None);
            return 1;
        }
        let out = self.state_out_of(&held, hash, parent, depth);
        self.give_up(held.place, out);
        1
    }

    /// Gives up the checkpoint that goes first of those that hang on pages
    /// in RAM; with a level on SSD the end of a conversation that the drive
    /// lacks goes last ([`Cache::least_in_ram`]), and those whose page is with the
    /// writer after all others: their place is as good as any. `false` when there is
    /// none.
    ///
    /// Until 2026-12-24 one whose page was with the writer stayed until that was
    /// written. Behind a slow drive two such held both places of the floor: no
    /// request could take a checkpoint nor get one back from the drive, and every
    /// turn of a conversation replayed all of its text (Flash-Next at `--ram 8G`
    /// with `--cache`, 96 000 rows a turn).
    pub(super) fn give_up_ram_checkpoint(&mut self) -> bool {
        let ready = |cache: &Self| cache.in_ram.as_ref().and_then(RamLevel::first_checkpoint);
        let away = |cache: &Self| {
            let held = cache.in_ram.as_ref()?.checkpoints_in_order();
            held.first().map(|(_, hash)| *hash)
        };
        let first = self.least_in_ram().or_else(|| ready(self)).or_else(|| away(self));
        let Some(hash) = first else { return false };
        self.ram_give_up(Item::Checkpoint, hash) > 0
    }

    /// Gives up a checkpoint of the index that later requests have left behind
    /// and no conversation goes on from. `false` when there is none.
    pub(super) fn give_up_left_behind(&mut self) -> bool {
        self.give_up_first(For::Free)
    }

    /// Gives up a checkpoint of the index as the memory goes down to the floor
    /// ([`Cache::trim`], [`Cache::give_way`]): what a conversation goes on from
    /// goes last, the anchor of the one used last after all others. The floor's
    /// places are there so that a conversation goes on from its last prompt's end
    /// and another turn of the same history from where that one began (#198), and
    /// the ranking, which keeps roots longest, would keep a long prompt's root and
    /// give up its anchor: the same prompt sent again then replayed all the cache
    /// held.
    ///
    /// The floor is as many checkpoints as it has places, wherever they lie. A
    /// cache that had room for more has them in other places than the first two,
    /// and those can hold a little more memory than the floor counts: on a card
    /// that keeps 64 bytes of a sequence's state (a worker of a mixture) many
    /// places share a chunk, which the first two do not lie in. `false` for two
    /// such checkpoints whose memory is over the floor's by less than `over`.
    /// Until #491 one of them went for 9 984 bytes, at every trim, and the end
    /// state stayed: 99 328 rows replayed on Flash-Next over two cards.
    pub(super) fn give_up_toward_floor(&mut self, over: u64, why: For) -> bool {
        let in_ram = self.in_ram.as_ref().map_or(0, RamLevel::checkpoints);
        let few = self.index.checkpoints() as u64 + in_ram <= u64::from(self.floor);
        if few && self.places_held() < self.place_floor + over {
            return false;
        }
        self.give_up_first(why)
    }

    /// Gives up the checkpoint of the index that goes first ([`super::anchors`]).
    /// It goes to the drive when it is due there ([`Cache::index_state_out`]).
    /// `false` when none may go.
    pub(super) fn give_up_first(&mut self, why: For) -> bool {
        let Some(first) = self.next_to_go(why) else { return false };
        self.lose(
            first.hash,
            match why {
                For::Floor | For::Trim => LostState::MemoryTaken,
                For::New(..) | For::Free => LostState::NewerTaken,
            },
        );
        let out = self.index_state_out(first.checkpoint.0 as u32, first.hash);
        let Ok(Some(id)) = self.index.set_checkpoint(first.hash, None) else { return false };
        self.give_up(id.0 as u32, out);
        true
    }

    /// The checkpoints of the index at page boundaries that later requests
    /// have left behind at deeper page boundaries. Only a level on SSD asks:
    /// such a checkpoint is not written when the engine stops
    /// ([`Cache::drain`]).
    pub(super) fn left_behind(&self) -> HashSet<ChainHash> {
        if self.ssd.is_none() || self.index.checkpoints() == 0 {
            return HashSet::new();
        }
        self.index.left_behind_on_pages(&self.policy).into_iter().collect()
    }

    /// A page at `depth` lies deep enough for its text to be written.
    pub(super) fn deep(&self, depth: u32) -> bool {
        self.ssd
            .as_ref()
            .is_some_and(|ssd| u64::from(depth) * u64::from(self.cells_per_page) >= ssd.min_cells())
    }

    /// The text of the page or tail `hash` at `depth` (a tail's number is one
    /// more than its page's), which goes on from `parent`, is worth writing:
    /// it lies deep enough, or a sequence that held enough cells went
    /// through it ([`Cache::note`]) or a prompt that long shares it
    /// ([`Cache::probe`]), so that the drive keeps its pages from the first
    /// on.
    pub(super) fn text_worth(&self, hash: ChainHash, parent: ChainHash, depth: u32) -> bool {
        let in_ram = |hash: ChainHash| {
            self.in_ram.as_ref().and_then(|ram| ram.get(hash)).is_some_and(|entry| entry.worth)
        };
        self.deep(depth)
            || [hash, parent].into_iter().any(|hash| self.worth.contains(&hash) || in_ram(hash))
    }

    /// The checkpoint in `place` goes to the drive unless the drive has it.
    fn unless_stored(
        &self,
        place: u32,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
    ) -> Option<StateOut> {
        let ssd = self.ssd.as_ref()?;
        let due = !ssd.has_or_queued(Kind::State, hash);
        due.then_some(StateOut { place, hash, parent, depth, keep: false, park: false })
    }

    /// The checkpoint in `place`, at the end of page or tail `hash`, is
    /// written when the engine stops ([`Cache::drain`]): it lies deep enough
    /// and the drive does not have it. The stop writes what it wrote before
    /// #90 and no more: the checkpoints the drive keeps for a turn asked
    /// again (one of a short text, one that later requests left behind) go
    /// there only while the engine serves, as the index gives them up. On a
    /// nearly full QLC drive the 27B's stop took 28 to 58 s with them, against
    /// 7 to 23 s without (review 1 of #90).
    pub(super) fn stop_out(
        &self,
        place: u32,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
    ) -> Option<StateOut> {
        self.deep(depth).then(|| self.unless_stored(place, hash, parent, depth))?
    }

    /// The checkpoint in `place` that the index gives up from its page or
    /// tail `hash` goes to the drive unless the drive has it, when its text
    /// is worth writing ([`Cache::text_worth`]): the devices still hold the
    /// pages, and while they do the checkpoint alone saves replaying every
    /// row before it ([`Cache::want_state`]). One whose text is not worth
    /// writing yet waits unwritten in a buffer that is spare (`park`): the
    /// first turn of an agent's conversation is shorter than the drive's
    /// least text, the index gives its anchor up between the turns, and the
    /// next turn's prompt, which shares it, makes the text long
    /// ([`Cache::probe`], [`Cache::write_parked`]); the first turn asked
    /// again resumes there. Until review 2 of #90 every such checkpoint was
    /// written however short its text, the one of the warm-up at load too: a
    /// write of 112.6 MiB that main did not make for every short conversation
    /// on Flash-Next. A tail's state is
    /// stored one deeper than its page, under the tail's name, as the drain
    /// writes it. When the pages leave the devices too, they go with the text's
    /// worth; the store counts a state it keeps without them as reached while
    /// this process runs (it cannot see the devices), and as reached by
    /// nothing, the first to go when it is full, once it is opened again.
    ///
    /// A request's end state is the exception: it is not written. The next
    /// turn of its conversation that keeps the reply resumes there while it
    /// is in its place, and the index gives it up for that turn's own anchor,
    /// deeper on the same text; a turn that parts inside the reply never
    /// reaches it. Until 2026-11-30 it was written all the same, one write of
    /// 112.6 MiB per request on Flash-Next, half of what the drive got
    /// (review 1 of #90). On the RTX 3060 alone (the model and `--cache` on
    /// one nearly full QLC drive) a burst of such writes put the drive into
    /// phases of 50 to 70 s in which it read the experts at a fifth to two
    /// fifths of its rate, and cold prompts late in a session took 30 to 42 s
    /// against main's 22.
    pub(super) fn index_state_out(&mut self, place: u32, hash: ChainHash) -> Option<StateOut> {
        if self.ends.remove(&hash) {
            return None;
        }
        let (parent, depth) = match self.index.page(hash) {
            Some((_, parent, depth)) => (parent, depth),
            None => self.index.tail(hash).map(|(prior, depth, _)| (prior, depth + 1))?,
        };
        let mut out = self.unless_stored(place, hash, parent, depth)?;
        out.park = !self.text_worth(hash, parent, depth);
        Some(out)
    }

    /// The checkpoint that waits in a buffer unwritten ([`ssd::Ssd::park`]) goes
    /// to the drive once its text is worth writing: a prompt long enough
    /// shares it ([`Cache::probe`]). One that was taken back from the writer and
    /// that no prompt took goes there again.
    pub(super) fn write_parked(&mut self) {
        let Some(parked) = self.ssd.as_ref().and_then(|ssd| ssd.parked()) else { return };
        let (hash, parent, depth) = (parked.hash, parked.parent, parked.depth);
        if !parked.due && !self.text_worth(hash, parent, depth) {
            return;
        }
        let ssd = self.ssd.as_mut().expect("checked above");
        let Some(parked) = ssd.parked.take() else { return };
        if ssd.has_or_queued(Kind::State, hash) {
            ssd.free_states.push(parked.parts);
            return;
        }
        ssd.write(Kind::State, hash, parent, depth, parked.parts);
    }

    pub(super) fn state_out_of(
        &self,
        held: &Held,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
    ) -> Option<StateOut> {
        (held.worth && !held.stored).then(|| self.unless_stored(held.place, hash, parent, depth))?
    }

    /// The checkpoint in `place` is given up: `out` says it goes to the
    /// drive first. The place is free once nothing reads it.
    pub(super) fn give_up(&mut self, place: u32, out: Option<StateOut>) {
        self.placed.remove(&place);
        // A save of it that still waits for its record has nothing to save,
        // and the level on SSD nothing to write from the place. Unless a
        // restore of that record reads the place: the save runs before it, so
        // the restore gets the state the checkpoint was taken of (a request's
        // end state that the next turn of its conversation starts from, given
        // up for the places of that turn's saves inside its first step).
        let unsaved = self.saves.iter().any(|copy| copy.place == place);
        let restored = self.restores.iter().any(|copy| copy.place == place);
        if !restored {
            self.saves.retain(|copy| copy.place != place);
        }
        if let (Some(ssd), Some(out)) = (&mut self.ssd, out) {
            if out.park {
                // Not due: nothing to count, nothing on its way.
                if !unsaved {
                    self.states_out.push(out);
                }
            } else if unsaved {
                ssd.counters.states_skipped += 1;
            } else {
                ssd.queue(Kind::State, out.hash);
                self.states_out.push(out);
            }
        }
        if restored {
            self.deferred.push(place);
        } else {
            self.free(place);
        }
    }

    /// Gives a checkpoint's place back once nothing reads it, writing the
    /// checkpoint to the drive first when it is due there: another one took its
    /// place on the same page.
    pub(crate) fn release(&mut self, id: CheckpointId) {
        let place = id.0 as u32;
        let out =
            self.placed.get(&place).copied().and_then(|hash| self.index_state_out(place, hash));
        self.give_up(place, out);
    }

    /// Place `place` holds no checkpoint any more and no restore waits for
    /// it: it can be taken again, and it is unused once the record that was
    /// written last has run (a copy of it may still use the memory).
    pub(super) fn free(&mut self, place: u32) {
        self.free_places.push(place);
        self.settling.push(place);
    }

    /// The places for the saves inside the next step are about to be taken ([`Cache::reserve`]).
    /// Those of a pass that is paused keep theirs, and what they are for.
    pub(crate) fn plan_saves(&mut self) {
        if self.reserved.is_empty() {
            self.due.clear();
        }
    }

    /// A place for a checkpoint that a step saves inside its rows
    /// ([`crate::InnerSave`]), before the step: what it holds is named at the
    /// commit ([`Cache::attach`]), or the place goes back ([`Cache::unreserve`]).
    /// `None` without a model that keeps recurrent state or without room.
    ///
    /// With a level on SSD and no free place it takes one whose checkpoint
    /// went and that a restore of the next record reads: the record's copies
    /// run before the step's rows, so the save inside them writes the place
    /// after it was read. With the one place of the floor (Flash-Next when the
    /// tier of experts takes the limit) a prompt that resumed from the place
    /// found none for the anchor inside its rows until 2026-11-29: the same
    /// turn of an agent asked again replayed every row from the turn before's
    /// end (#90, 6135 rows of 6833). Without a drive the place stays the end
    /// state's, as before: an anchor in the one place can keep the request's
    /// end state out ([`Cache::save_end`]) with nowhere to keep it, and the
    /// agent's next turn, which sends the reply back whole after a tool call,
    /// replays the reply from the anchor (measured once on the test machine:
    /// 234 rows, 10.2 s to the first token, against 180 rows and 5.4 s). With
    /// the floor's two places the anchor has its own.
    pub(crate) fn reserve(
        &mut self,
        incoming: Incoming,
        owner: Owner,
        at: u64,
    ) -> (Option<u32>, u32) {
        if !self.recurrent || self.capacity == 0 {
            return (None, 0);
        }
        let new = Newcomer { what: incoming, by: owner, at };
        let (mut place, dropped) = self.new_place(new);
        let read = self.ssd.is_some() || self.policy_now().capacity() >= RESUMABLE;
        let taken = self.reserved.len();
        if place.is_none() && read && self.make_room_for_one(new, taken).0 {
            place = self.deferred.pop();
            if let Some(place) = place {
                self.mark(place, true);
            }
        }
        self.reserved.extend(place);
        self.due.extend(place.map(|_| new));
        (place, dropped)
    }

    /// The checkpoint a step saved inside its rows into `place` (reserved by
    /// [`Cache::reserve`]) is of the page named `hash`: as [`Cache::save_as`],
    /// with the copy done already.
    pub(crate) fn attach(
        &mut self,
        place: u32,
        hash: ChainHash,
        owner: Owner,
        root: bool,
        incoming: Incoming,
    ) -> Saved {
        self.newest_by(owner);
        self.taken(hash, owner, root);
        self.reserved.retain(|p| *p != place);
        if self.index.checkpoint(hash).is_some() {
            self.named(hash, owner, root, incoming);
            self.free(place);
            return Saved::default();
        }
        // The places were taken before the step, when the index did not hold the saves
        // inside it before this one: room is made now, as a save at a step's end makes it,
        // so that a later save pushes an earlier one out as it would after a cut.
        let new = Newcomer { what: incoming, by: owner, at: self.position(hash) };
        let (room, dropped) = self.make_room_for_one(new, 0);
        let taken = room && self.hang(hash, place, owner, root);
        match taken {
            true => self.named(hash, owner, root, incoming),
            false => {
                self.lose(hash, LostState::NoPlace);
                self.free(place);
            }
        }
        Saved { taken, dropped }
    }

    /// The index has the checkpoint `incoming` at `hash`: it is marked as what
    /// it is, also where another text left it there.
    fn named(&mut self, hash: ChainHash, owner: Owner, root: bool, incoming: Incoming) {
        if root {
            self.index.mark_root(hash);
        }
        if incoming == Incoming::Anchor {
            self.anchored(owner, hash);
        }
    }

    /// A place reserved for a save inside a step that holds nothing after all.
    pub(crate) fn unreserve(&mut self, place: u32) {
        self.reserved.retain(|p| *p != place);
        self.free(place);
    }

    /// Takes a checkpoint of the state in `slot`, which is at the end of the
    /// page named `hash` or of the tail so named, unless the index has one
    /// there already. With `root`, it is at the end of a system prompt or a
    /// tool list, and kept longest; `incoming` says what it pushes out
    /// ([`super::anchors`]). The copy runs with the next record.
    pub(crate) fn save_as(
        &mut self,
        slot: u32,
        hash: ChainHash,
        owner: Owner,
        root: bool,
        incoming: Incoming,
    ) -> Saved {
        self.newest_by(owner);
        if !self.recurrent || self.capacity == 0 {
            return Saved::default();
        }
        self.taken(hash, owner, root);
        if self.index.checkpoint(hash).is_some() {
            // A root of this prompt that another text keeps as a plain one.
            self.named(hash, owner, root, incoming);
            return Saved::default();
        }
        let new = Newcomer { what: incoming, by: owner, at: self.position(hash) };
        let (place, dropped) = self.new_place(new);
        let Some(place) = place else {
            self.lose(hash, LostState::NoPlace);
            return Saved { taken: false, dropped };
        };
        let taken = self.hang(hash, place, owner, root);
        match taken {
            true => {
                self.named(hash, owner, root, incoming);
                self.saves.push(StateCopy { kind: StateCopyKind::Save, slot, place });
                self.save_owners.insert(place, owner);
            }
            false => self.free(place),
        }
        Saved { taken, dropped }
    }

    /// A check found the state of `owner`'s sequence in `slot` wrong in the step of the record
    /// written last (#291): the checkpoints taken of it that no step has checked since, those
    /// queued for the next record and those the records since its last step without a fault
    /// carried (a step that only drafted among them), are given up (they copied a state that
    /// is not the one their pages name), and a restore that waits for the slot goes. The places are free once nothing reads them. Nothing of
    /// those checkpoints has left the devices: the levels below move what is due between
    /// steps, after this. Returns the checkpoints given up.
    pub(crate) fn forget_slot(&mut self, slot: u32, owner: Owner) -> u32 {
        self.cancel_restore(slot);
        let queued = (self.saves.iter())
            .filter(|copy| copy.slot == slot && self.save_owners.get(&copy.place) == Some(&owner))
            .filter_map(|copy| Some((copy.place, *self.placed.get(&copy.place)?)));
        // A place given up since the record was written may hold another save by now, which
        // waits for the next record.
        let written = (self.written.iter())
            .filter(|w| {
                w.slot == slot
                    && w.owner == owner
                    && !self.saves.iter().any(|copy| copy.place == w.place)
            })
            .map(|w| (w.place, w.hash));
        let places: Vec<(u32, ChainHash)> = queued.chain(written).collect();
        self.written.retain(|w| w.slot != slot || w.owner != owner);
        let mut forgotten = 0;
        for (place, hash) in places {
            if self.placed.get(&place) != Some(&hash)
                || self.index.checkpoint(hash) != Some(CheckpointId(u64::from(place)))
            {
                continue;
            }
            if let Ok(Some(_)) = self.index.set_checkpoint(hash, None) {
                self.give_up(place, None);
                forgotten += 1;
            }
        }
        forgotten
    }

    /// Takes the checkpoint of a request's live state at its end, as
    /// [`Cache::save_as`]: in the place of the one that is likely to spare less
    /// ([`super::anchors`]). The end state lies less than a page and the
    /// reply's rows after the request's anchor, and the next turn of a
    /// conversation often parts from it inside the reply: Claude Code sends
    /// back a call of its Edit tool with an argument the model never wrote,
    /// Qwen's templates leave out the thinking of an answer once a new question
    /// follows, and a client asks the same prompt again. With the end state in
    /// the one place such a turn replays every row it shares after the roots;
    /// with the anchor, the reply's rows. So where there is one place besides
    /// the roots' the anchor keeps it, unless the reply is long beside what the
    /// anchor spares.
    ///
    /// With a level on SSD the end state takes the place all the same: the
    /// anchor was written ahead while the reply was computed
    /// ([`Cache::write_anchor_ahead`]) and comes back alone for a turn that
    /// parts inside the reply ([`Cache::want_state`]), and a turn that keeps
    /// the reply, as an agent's next turn after a tool call does, resumes at
    /// the end. Until 2026-11-29 the end state stayed out there too: once the
    /// anchor of the agent's second turn was taken (#90), the third turn
    /// replayed the 245 rows of the second's reply and its last page.
    pub(crate) fn save_end(&mut self, slot: u32, hash: ChainHash, owner: Owner) -> Saved {
        self.own_anchor(owner);
        let incoming = self.incoming_end(owner, hash);
        let saved = self.save_as(slot, hash, owner, false, incoming);
        if saved.taken {
            self.taken_at_end(hash);
            let index = &self.index;
            self.ends.retain(|end| index.checkpoint(*end).is_some());
            self.ends.insert(hash);
        }
        saved
    }

    /// The one checkpoint of the conversations when the budget holds one
    /// besides the roots and nothing is in RAM: the anchor that
    /// [`Cache::save_end`] keeps. The checkpoint the newest request resumed
    /// from counts as a root here: it keeps its place ([`super::floor_places`]),
    /// and an end state that took the anchor's would leave the same prompt
    /// asked again to replay from it.
    pub(super) fn anchor(&self) -> Option<CheckpointRank> {
        let in_ram = self.in_ram.as_ref().map_or(0, RamLevel::checkpoints);
        if in_ram > 0 || self.index.checkpoints() == 0 {
            return None;
        }
        let ranks = self.index.checkpoint_ranks(&self.policy);
        let resumed = self.floor_resumed();
        let kept = |rank: &&CheckpointRank| rank.root || Some(rank.hash) == resumed;
        let roots = ranks.iter().filter(kept).count();
        let mut others = ranks.iter().filter(|rank| !kept(rank));
        let one = self.policy_now().capacity() <= roots + 1;
        match (one, others.next(), others.next()) {
            (true, Some(only), None) => Some(*only),
            _ => None,
        }
    }

    /// With a level on SSD, the anchor of [`Cache::anchor`] at a page
    /// boundary whose text is worth writing ([`Cache::text_worth`]) goes to
    /// the drive ahead, staying in its place, once its copy has run and a
    /// buffer is spare beside the checkpoints that leave: the
    /// request's end state takes the place from it when the drive has it
    /// ([`Cache::save_end`]). A tail's state is written with its page only
    /// while the index holds both ([`Cache::leave_cards`]).
    pub(super) fn write_anchor_ahead(&mut self) {
        let Some(only) = self.anchor() else { return };
        let place = only.checkpoint.0 as u32;
        let Some(ssd) = &self.ssd else { return };
        if ssd.has_or_queued(Kind::State, only.hash)
            || ssd.spare_state_buffers() <= self.states_out.len()
            || self.saves.iter().any(|copy| copy.place == place)
        {
            return;
        }
        let Some((_, parent, depth)) = self.index.page(only.hash) else { return };
        if !self.text_worth(only.hash, parent, depth) {
            return;
        }
        let out = StateOut { place, hash: only.hash, parent, depth, keep: true, park: false };
        self.ssd.as_mut().expect("checked above").queue(Kind::State, only.hash);
        self.states_out.push(out);
    }

    /// The newest checkpoint is `owner`'s: the one another request resumed from is no longer the
    /// floor's.
    pub(super) fn newest_by(&mut self, owner: Owner) {
        if self.resumed.is_some_and(|(by, _)| by != owner) {
            self.resumed = None;
        }
    }

    /// The checkpoint the newest request resumed from, which the cache keeps beside the newest
    /// where its budget holds two places; `None` where it
    /// holds fewer (a budget of one place), which the newest checkpoint takes.
    pub(super) fn floor_resumed(&self) -> Option<ChainHash> {
        let places = self.policy_now().capacity();
        self.resumed.filter(|_| places >= RESUMABLE).map(|(_, hash)| hash)
    }

    /// Queues the restore of `id` into `slot` for the next record. The checkpoint is the one the
    /// newest request resumed from, which the floor keeps beside the newest
    /// ([`super::floor_places`]).
    pub(crate) fn restore(&mut self, slot: u32, id: CheckpointId, owner: Owner) {
        let place = id.0 as u32;
        if let Some(hash) = self.placed.get(&place).copied() {
            self.resumed = Some((owner, hash));
            self.taken_up(hash, owner);
            self.anchored_at_start(owner, hash);
        }
        self.restores.push(StateCopy { kind: StateCopyKind::Restore, slot, place });
    }

    /// Drops the restore queued for `slot`: the sequence it was for left the
    /// devices before the record that carries it was written, and the slot
    /// may be taken by another. Returns whether there was one.
    pub(crate) fn cancel_restore(&mut self, slot: u32) -> bool {
        let before = self.restores.len();
        self.restores.retain(|copy| copy.slot != slot);
        if self.restores.len() == before {
            return false;
        }
        // Places that were waiting for it are free if nothing else reads them,
        // and a save into one that was kept for the restore has nothing to save.
        let restores = &self.restores;
        let (free, waiting): (Vec<u32>, Vec<u32>) = std::mem::take(&mut self.deferred)
            .into_iter()
            .partition(|place| !restores.iter().any(|copy| copy.place == *place));
        self.saves.retain(|copy| !free.contains(&copy.place));
        self.settling.extend(&free);
        self.free_places.extend(free);
        self.deferred = waiting;
        true
    }

    /// Queues the copy of a shared page for the next record.
    pub(crate) fn copy_page(&mut self, from: PageId, to: PageId, cells: u32) {
        self.page_copies.push(PageCopy { from: from.0, to: to.0, cells });
    }
}
