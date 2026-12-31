//! Which conversations of the prompt cache rank above the tier of experts (#501, #483): those
//! whose next turn is spared more than the experts they displace.
//!
//! This is the one place where the prompt cache is weighed against the tier. A conversation is
//! the text of a request up to the last checkpoint the cache has of it, where its next turn
//! resumes; what it holds in RAM (its pages of K and V beyond VRAM, its pages in the level in
//! RAM, its checkpoints beyond the floor's places) stays or goes together. It stays where the
//! seconds it spares are more than those the experts in the same bytes would:
//!
//! - **the conversation spares** the time its next turn takes without it, times how likely that
//!   turn is. The time is that of reading the text again at the pace of the last prompts, or,
//!   where a level on SSD has the text or gets it as it goes, that of reading it back at the rate
//!   the drive gave the last ones. The turn is as likely as one of the requests since the text was
//!   used: 1 over one more than those that have started since. One that waits already is certain;
//! - **the experts it displaces cost** what their slots spare a step ([`crate::ExpertsWorth`]),
//!   for as many steps as the turn is away, which is taken to be as many again as it has been away
//!   already; and a read from the drive for each step the prompts that are read now still take,
//!   as such a step picks nearly every expert.
//!
//! So a slot stays the tier's where it is worth more a step than
//! `(spared x likely / bytes - steps of prompts x read) / steps away`, and a conversation is kept
//! where what it adds to those kept before it fits beside those slots, the ones worth most first.
//! A prompt that is read gets places the same way for checkpoints inside it, beyond the floor's
//! (#483): with `n` of them spread over its rows, a later prompt that parts from it anywhere
//! replays `rows / (2 (n + 1))` of them on average. Each is weighed for what it takes off that,
//! times how likely a prompt parts there ([`PARTS_INSIDE`]), against the experts in its bytes. The
//! floor's places alone go to the prompt's end, the reply's and the last message's start, and a
//! prompt that shared half of a long one replayed all of that half.
//!
//! All else of the prompt cache ranks below the tier. Steps are the clock: while nothing runs,
//! nothing is missed. But when the machine or the running sequences leave less room than the
//! conversations hold ([`PinnedRam::kept_is_short`]), they are weighed again at once.
//!
//! Until 2026-12-24 there were two rules. The conversation that held most for its age ranked above
//! the tier whatever it cost (#246, #332, #483); every other one ranked below, so that agents that took
//! turns read their texts again (#501). And the pages in RAM were worth what the hits of the last
//! 64 steps had spared (#211), which no far page and no checkpoint counted in.

use super::*;

/// What a waiting request or one that ended goes on from.
struct Text {
    /// The page or tail of the last checkpoint, and the cells up to its end.
    end: ChainHash,
    cells: u64,
    /// Seconds its next turn is spared, times how likely that turn is.
    spared: f64,
    /// The steps that turn is away.
    away: f64,
}

impl Text {
    /// What a slot of experts may spare a step and byte, at most, to give its room to the text,
    /// which takes `bytes`. `read`: what the prompts that are read now lose for a byte.
    fn worth(&self, bytes: u64, read: f64) -> f64 {
        (self.spared / bytes.max(1) as f64 - read) / self.away
    }
}

/// What the conductor knows of the steps, for a weighing ([`Cache::weigh`]).
pub(crate) struct Steps {
    /// The steps that have run.
    pub ran: u64,
    /// The steps the prompts that are read now still take.
    pub prompts: f64,
    /// Seconds a row of a prompt takes to read.
    pub a_row: f64,
    /// The requests that run and take part in the cache.
    pub running: Vec<Running>,
}

/// A request that runs, for a weighing.
pub(crate) struct Running {
    pub owner: Owner,
    /// Its prompt is still read, so that it can take more checkpoints inside it.
    pub reads: bool,
    /// The steps the next turn of its text is away at least: those its prompt still takes, and as
    /// many as it has taken for its reply.
    pub away: f64,
    /// The rows a step of a prompt takes at most.
    pub step_rows: f64,
}

/// How likely the next turn parts inside a prompt and not after it (an agent that cuts an old tool
/// result, another question on a part of a document). Chosen by hand, for no machine: how much a
/// place spares and what the experts in its bytes do are measured. With 1/16 a long prompt had one
/// or two places inside it, with 1/8 about three.
const PARTS_INSIDE: f64 = 1.0 / 8.0;

/// The conversations kept above the tier, as they were weighed last.
#[derive(Debug, Default)]
pub(super) struct Weighed {
    /// The pages of the pool that hold them, each with the rank of its conversation, the one worth
    /// most first.
    pub pages: HashMap<PageId, u32>,
    /// How many there are.
    pub count: u32,
    kept: crate::ram::Kept,
    /// A request started or ended, or the steps since the last weighing are many.
    due: bool,
    /// The places granted for checkpoints inside the prompts that run.
    pub inside: u32,
    /// Those with the places of the texts kept, or of the floor where these are fewer.
    pub places: u32,
    /// Neither the pace of prompts nor the drive's was known.
    unpriced: bool,
    at: u64,
}

impl Weighed {
    /// Page `page` left the pool.
    pub fn left(&mut self, page: PageId) -> bool {
        self.pages.remove(&page).is_some()
    }

    /// Pages of the pool have moved (`moved`, from the old number to the new).
    pub fn rename(&mut self, moved: &HashMap<PageId, PageId>) {
        let pages = std::mem::take(&mut self.pages).into_iter();
        self.pages =
            pages.map(|(page, rank)| (moved.get(&page).copied().unwrap_or(page), rank)).collect();
    }
}

/// Steps between two weighings while no request starts or ends.
const EVERY: u64 = 64;

impl Cache {
    /// A request started or ended: what the conversations are worth is another now.
    pub(super) fn weigh_again(&mut self) {
        self.weighed.due = true;
    }

    /// Whether the conversations are to be weighed after `ran` steps.
    pub(crate) fn weighing_is_due(&self, ran: u64) -> bool {
        self.books.as_ref().is_some_and(|books| {
            self.weighed.due || ran >= self.weighed.at + EVERY || books.kept_is_short()
        })
    }

    /// Whether the conversation that page `page` of the pool belongs to is kept above the tier.
    pub(super) fn is_kept(&self, page: PageId) -> bool {
        self.weighed.pages.contains_key(&page)
    }

    /// Weighs the conversations of the prompt cache against the experts they displace (the
    /// module's documentation), and tells the books which rank above the tier. Between steps.
    pub(crate) fn weigh(&mut self, pool: &PagePool, steps: &Steps) {
        let Some(books) = self.books.clone() else { return };
        let behind = self.ssd.as_mut().is_none_or(|ssd| ssd.behind() || ssd.over_budget);
        self.count_far(pool);
        let mut tails: HashMap<ChainHash, Vec<ChainHash>> = HashMap::new();
        for tail in self.index.cached_tails() {
            tails.entry(tail.prior).or_default().push(tail.hash);
        }
        let read = steps.prompts * books.drive_seconds().unwrap_or(0.0);
        // The one worth most for all it holds first.
        let mut texts: Vec<(f64, Text)> = (self.texts(steps, !behind).into_iter())
            .map(|text| {
                let mut held = Holding::default();
                let pages = self.pages_of(text.end, &tails, &HashSet::new());
                pages.iter().for_each(|page| held.add(self.holds_of(pool, *page)));
                (text.worth(self.bytes_of(&held), read), text)
            })
            .collect();
        texts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let room = books.room_to_weigh();
        let mut taken: HashSet<ChainHash> = HashSet::new();
        let mut now = Weighed { at: steps.ran, ..Weighed::default() };
        let (mut held, mut bytes) = (Holding::default(), 0);
        for (_, text) in texts {
            let pages = self.pages_of(text.end, &tails, &taken);
            let mut with = held.clone();
            pages.iter().for_each(|page| with.add(self.holds_of(pool, *page)));
            let with_bytes = self.kept_bytes(&with);
            // One that holds nothing the tier could have stays.
            if with_bytes > bytes {
                let worth = text.worth(with_bytes - bytes, read);
                let before = books.experts_above(worth).unwrap_or(0);
                if with_bytes + before > room {
                    continue;
                }
                now.kept.before = now.kept.before.max(before);
            }
            for hash in &pages {
                if let Some(page) = self.pool_page(*hash) {
                    now.pages.insert(page, now.count);
                }
            }
            taken.extend(pages);
            (held, bytes) = (with, with_bytes);
            now.count += 1;
            now.kept.cells += text.cells;
        }
        now.kept.conversations = now.count;
        // The slots that spare more than they do come first too: places that fitted beside all of
        // the tier are weighed again when the K and V of the prompt take that room
        // ([`PinnedRam::kept_is_short`]). On the 35B 26 of them stayed, 1.7 GB, and the next prompt
        // of 281 426 tokens took 7 % longer.
        (now.inside, now.kept.before) =
            self.places_inside(steps, &held, room.saturating_sub(bytes), read, now.kept.before);
        let texts = u32::try_from(held.places.len()).unwrap_or(u32::MAX);
        now.places = texts.max(self.floor_places()).saturating_add(now.inside);
        // The texts that ended come first: what they hold beyond the floor is taken.
        now.kept.own = self.own_bytes(&held, now.inside);
        now.unpriced = steps.a_row == 0.0 || books.drive_seconds().is_none();
        self.weighed = now;
        if let Some(ram) = &mut self.in_ram {
            ram.used_last(&taken);
        }
        self.count_far(pool);
        books.set_kept(crate::ram::Kept { far: self.far_kept, ..self.weighed.kept });
    }

    /// The places beyond the floor's for checkpoints inside the prompts of the requests that run,
    /// in `room` bytes beside the texts kept, which hold `held`: as many as each spare more than
    /// the experts they displace. And the bytes of the tier whose slots spare more than the last of
    /// them, or than a text kept (`before`).
    ///
    /// With a level on SSD the price is the same, though a checkpoint that went may come back from
    /// there: one that finds no place is not taken, and never reaches the drive. By the price of a
    /// read from it, made-up agents with a drive took 1 % longer.
    fn places_inside(
        &self,
        steps: &Steps,
        held: &Holding,
        room: u64,
        read: f64,
        before: u64,
    ) -> (u32, u64) {
        // Before the tier has measured what its slots spare there is nothing to weigh against.
        let Some(books) = self.books.as_ref().filter(|_| self.recurrent) else {
            return (0, before);
        };
        let Some(drive) = books.drive_seconds().filter(|_| steps.a_row > 0.0) else {
            return (0, before);
        };
        let texts = self.own_bytes(held, 0);
        let (mut places, mut above) = (0, before);
        for running in &steps.running {
            let Some(rows) = self.prompt_rows(running.owner) else { continue };
            // No closer than checkpoints are taken; and no more than there are once it is read.
            let mut most = (rows / u64::from(self.policy.prompt_interval.max(1))).saturating_sub(1);
            if !running.reads {
                most = most.min(self.held_inside(running.owner));
            }
            // A place outlasts the prompt, and the next one is read beside it: it pays for a whole
            // prompt of this length, however little of this one is left.
            let read = read.max(rows as f64 / running.step_rows.max(1.0) * drive);
            for n in 1..=most {
                let fewer = rows as f64 / (2 * n * (n + 1)) as f64;
                let text = Text {
                    end: self.root,
                    cells: rows,
                    spared: fewer * steps.a_row * PARTS_INSIDE,
                    away: running.away.max(1.0),
                };
                let before =
                    books.experts_above(text.worth(self.bytes, read)).unwrap_or(0).max(above);
                if self.own_bytes(held, places + 1) - texts + before > room {
                    break;
                }
                places += 1;
                above = before;
            }
        }
        (places, above)
    }

    /// Whether the last weighing did not know what a row or an expert costs, and `a_row` is known
    /// now: a long prompt takes few steps, and its first one measures both.
    pub(crate) fn unpriced(&self, a_row: f64) -> bool {
        self.weighed.unpriced
            && a_row > 0.0
            && self.books.as_ref().is_some_and(|books| books.drive_seconds().is_some())
    }

    /// Where the requests that wait and those that ended last go on from, and what each is worth.
    fn texts(&self, steps: &Steps, drive_keeps_up: bool) -> Vec<Text> {
        let waiting = self.anchors.awaited().map(|end| (end, 1.0, 1));
        let ended = self.ended.iter().filter_map(|ended| {
            let since = (self.requests_started - ended.started) as f64;
            Some((self.goes_on_at(ended)?, 1.0 / (1.0 + since), steps.ran - ended.steps))
        });
        let mut seen = HashSet::new();
        waiting
            .chain(ended)
            .filter_map(|(end, likely, away)| {
                let cells = self.position(end).max(self.position_in_ram(end));
                if cells == 0 || !seen.insert(end) {
                    return None;
                }
                let spared = self.time_without(end, cells, steps, drive_keeps_up) * likely;
                Some(Text { end, cells, spared, away: away.max(1) as f64 })
            })
            .collect()
    }

    /// The last checkpoint of the text of `ended` that a level has: its next turn resumes there. For
    /// a model without recurrent state the last page the cache holds.
    fn goes_on_at(&self, ended: &Ended) -> Option<ChainHash> {
        let resumes = |hash: ChainHash| match self.recurrent {
            true => {
                self.holds_checkpoint(hash)
                    || self.ssd.as_ref().is_some_and(|ssd| ssd.stored(Kind::State, hash))
            }
            false => true,
        };
        let holds = |hash: ChainHash| {
            self.index.holds(hash) || self.in_ram.as_ref().is_some_and(|ram| ram.ready(hash))
        };
        let held = ended.pages.partition_point(|hash| holds(*hash));
        let tail = ended.tail.filter(|tail| held == ended.pages.len() && holds(*tail));
        let texts = tail.into_iter().chain(ended.pages[..held].iter().rev().copied());
        texts.into_iter().find(|hash| resumes(*hash))
    }

    /// Seconds the next turn of the text up to `end`, of `cells` cells, takes longer when what RAM
    /// has of it is gone: what the drive has or gets as it goes comes back from there, and the rows
    /// after the last checkpoint of that are read again.
    fn time_without(&self, end: ChainHash, cells: u64, steps: &Steps, drive_keeps_up: bool) -> f64 {
        let Some(ssd) = &self.ssd else { return cells as f64 * steps.a_row };
        let page_bytes = self.in_ram.as_ref().map_or(0, RamLevel::page_bytes);
        let cell_bytes = page_bytes as f64 / f64::from(self.cells_per_page);
        let mut at = Some(end);
        while let Some(hash) = at {
            let Some((parent, depth)) = self.before(hash) else { break };
            let gets = drive_keeps_up
                && self.holds_checkpoint(hash)
                && !self.ends.contains(&hash)
                && self.text_worth(hash, parent, depth);
            if gets || ssd.has_or_queued(Kind::State, hash) {
                let there = self.position(hash).max(self.position_in_ram(hash));
                let experts = self.books.as_ref().and_then(PinnedRam::drive_seconds);
                let second = ssd.seconds_a_byte().or(experts).unwrap_or(0.0);
                let bytes = there as f64 * cell_bytes + self.bytes as f64;
                let rest = (cells - there.min(cells)) as f64 * steps.a_row;
                return (bytes * second + rest).min(cells as f64 * steps.a_row);
            }
            at = Some(parent);
        }
        cells as f64 * steps.a_row
    }

    /// The page before the page or tail `hash` of the index or of RAM, and its number in its text
    /// (a tail's one more than its page's).
    fn before(&self, hash: ChainHash) -> Option<(ChainHash, u32)> {
        if let Some((_, parent, depth)) = self.index.page(hash) {
            return Some((parent, depth));
        }
        if let Some((prior, depth, _)) = self.index.tail(hash) {
            return Some((prior, depth + 1));
        }
        self.in_ram.as_ref()?.get(hash).map(|entry| (entry.parent, entry.stored_depth()))
    }

    /// The cells before the end of the page or tail `hash` of the level in RAM.
    fn position_in_ram(&self, hash: ChainHash) -> u64 {
        let entry = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        entry.map_or(0, |entry| {
            let tail = entry.tail.as_ref().map_or(0, |tokens| tokens.len() as u64);
            u64::from(entry.depth) * u64::from(self.cells_per_page) + tail
        })
    }

    /// The page of the pool that holds the page or tail `hash` of the index.
    fn pool_page(&self, hash: ChainHash) -> Option<PageId> {
        self.index.page(hash).map(|(page, ..)| page).or_else(|| self.index.tail_page(hash))
    }

    /// The pages and tails of the text that ends at `end` that are not in `taken`, with the partly
    /// used pages at which its earlier turns ended while they carry a checkpoint (`tails`, by the
    /// page before them): a turn asked again with another last message resumes there.
    fn pages_of(
        &self,
        end: ChainHash,
        tails: &HashMap<ChainHash, Vec<ChainHash>>,
        taken: &HashSet<ChainHash>,
    ) -> Vec<ChainHash> {
        let mut pages = vec![];
        let mut at = Some(end);
        while let Some(hash) = at.filter(|hash| !taken.contains(hash)) {
            let Some((parent, _)) = self.before(hash) else { break };
            pages.push(hash);
            let beside = tails.get(&hash).into_iter().flatten();
            pages.extend(beside.filter(|tail| **tail != end && !taken.contains(tail)));
            at = Some(parent);
        }
        pages
    }

    /// What the page or tail `hash` holds of the RAM that the tier could have.
    fn holds_of(&self, pool: &PagePool, hash: ChainHash) -> Holding {
        let far = self.pool_page(hash).is_some_and(|page| {
            self.is_far(page) && pool.refcount(page) == 1 && pool.is_cached(page)
        });
        let entry = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        Holding {
            far: u64::from(far),
            pages: u64::from(entry.is_some_and(|entry| !entry.on_cards)),
            places: self.place_of(hash).into_iter().collect(),
        }
    }

    /// The place of the checkpoint of the page or tail `hash`.
    fn place_of(&self, hash: ChainHash) -> Option<u32> {
        let in_ram = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        let in_ram = in_ram.and_then(|entry| entry.checkpoint.as_ref()).map(|held| held.place);
        in_ram.or_else(|| self.index.checkpoint(hash).map(|id| id.0 as u32))
    }

    /// The bytes of `held`, whoever's they are.
    fn bytes_of(&self, held: &Holding) -> u64 {
        held.far * self.far.map_or(0, |far| far.page_bytes)
            + held.pages * self.in_ram.as_ref().map_or(0, RamLevel::page_bytes)
            + held.places.len() as u64 * self.bytes
    }

    /// The bytes of `held` that are not the prompt cache's floor's.
    fn kept_bytes(&self, held: &Holding) -> u64 {
        held.far * self.far.map_or(0, |far| far.page_bytes) + self.own_bytes(held, 0)
    }

    /// Those of them that the cache booked itself: its checkpoints, with `inside` more places for
    /// some inside a prompt, and its pages in RAM. The checkpoints count with the chunks they lie
    /// in: a trim gives chunks up whole. Counted as if they lay side by side, those of three
    /// conversations in as many chunks were kept in two, and the trim took the end of one of them,
    /// which replayed all of its text (#483).
    fn own_bytes(&self, held: &Holding, inside: u32) -> u64 {
        let pages = held.pages * self.in_ram.as_ref().map_or(0, RamLevel::page_bytes);
        let floor = u64::from(self.floor_places());
        let count = held.places.len() as u64;
        let chunks =
            self.books.as_ref().and_then(|books| books.chunk_use(held.places.iter().copied()));
        let places = (self.held_by(chunks.as_ref(), count))
            .max(self.places_bytes(count.max(floor) + u64::from(inside)));
        pages.saturating_sub(self.page_floor) + places - self.places_bytes(floor)
    }

    /// The bytes of the first `count` places as the books count them: whole chunks where places
    /// share one. Counted one by one, a conversation's places were a part of a chunk more than
    /// was kept for them, and the trim gave up one after another, which gives nothing back.
    fn places_bytes(&self, count: u64) -> u64 {
        let first = 0..u32::try_from(count).unwrap_or(u32::MAX).min(self.capacity);
        let chunks = self.books.as_ref().and_then(|books| books.chunk_use(first));
        self.held_by(chunks.as_ref(), count)
    }
}

/// How many far pages and pages in the level in RAM, and which checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Holding {
    far: u64,
    pages: u64,
    /// The places of the checkpoints.
    places: Vec<u32>,
}

impl Holding {
    fn add(&mut self, more: Self) {
        self.far += more.far;
        self.pages += more.pages;
        self.places.extend(more.places);
    }
}
