//! Which checkpoints a cache of few places holds on to (#491): the anchors of
//! the conversations used last and the checkpoint the newest request resumed
//! from, and what became of the ones it gave up.
//!
//! The ranking ([`PrefixIndex::checkpoint_ranks`]) gives up the checkpoint
//! that lies closest after another first. A prompt's anchor is just that one:
//! a long prompt's last checkpoint at the prompt's spacing may lie a few
//! hundred cells before it. With the two places the floor had then
//! ([`super::floor_places`]) a request's end state then took the anchor's
//! place and an older checkpoint of the same prompt stayed, so that the same
//! text with another question at its end replayed up to all of it: 73 344 rows
//! and 170 s on Flash-Next after a prompt of 327 408 tokens, and 99 328 rows
//! and 141 s after one of 99 432 where the trim gave up the older one too.
//!
//! So the cache knows each request's **anchor**: the checkpoint within a page
//! of its prompt's end, or until it is taken the one the request resumed from.
//! Where that one lies within a page of the prompt's end already (a short
//! message on a long history), it stays the anchor, and what is taken at the
//! prompt's end is a plain one. The cache remembers the conversations of the
//! last requests ([`CONVERSATIONS`]), each from the start of its request on.
//! When the anchor of one has gone, the checkpoint before it is where the
//! conversation goes on, and takes the anchor's part; when there is none, the
//! last one of the reply does.
//!
//! What goes for room is the checkpoint that is likely to spare the next
//! requests the fewest rows ([`Cache::next_to_go`]). Its worth is
//!
//! - the rows a prompt replays more without it: the distance to the checkpoint
//!   before it;
//! - times the length of the text up to it: a long conversation comes back, and
//!   a short text is often one question (a title, a summary) and nothing after;
//! - times how likely a request resumes there, in shares of each other (below);
//! - divided by the square of one more than the requests that have started
//!   since it was used. The newest conversation's anchor and what comes after it
//!   are not divided.
//!
//! The shares:
//!
//! - 16 for the last checkpoint after the anchor, of the reply or at its end: the
//!   next turn of an agent sends the reply back whole;
//! - 8 for the anchor: the reply comes back in other words (its thinking
//!   dropped), or the same prompt is asked again. 4 against the state at its own
//!   request's end while the checkpoint that request resumed from is there: a
//!   reply in other words then costs the rows of one turn, and a whole one, which
//!   is what most turns of an agent send, none;
//! - 1 for the last checkpoint at or before the start of the last message, of a
//!   request that resumed from nothing: the same text with another last message
//!   parts there. A message longer than the spacing of checkpoints (a document
//!   with a question at its end) more likely parts near its end, and of a plain
//!   text nothing is known: the last checkpoint that lies the distance between
//!   two messages' checkpoints before the end then, as one closer spares little
//!   that the anchor does not;
//! - 32 for a root, where every new conversation of an agent starts. The text up
//!   to it is short beside those of the conversations that start there;
//! - 4 more, never divided, for the one the newest request resumed from, wherever
//!   it lies: other requests may fork from it as this one did (#198);
//! - 1 for any other, and 1/16 for one of the newest conversation or one that
//!   later requests have passed.
//!
//! Of the plain ones of one prompt, the one goes whose loss costs least where a later
//! prompt parts anywhere from it ([`Cache::spread`]): the rows before it up to the next
//! checkpoint times those after it. So they stay spread over the prompt. By the length of the
//! text alone the last ones stayed, and a prompt that shared the first half of a long one
//! replayed all of that half (#483). How many there is room for beyond the floor is weighed
//! against the experts ([`super::weigh`]).
//!
//! A checkpoint that comes in and is likely to spare less than all there are is
//! not taken, but for an anchor: a new conversation would replay its text at each
//! turn while older ones hold the places. Of several in one step only the first is
//! taken so. The shares are chosen by hand and
//! checked with made-up histories (`tests/cache/histories.rs`): twice or half of
//! one moves rows between the kinds of history and changes their sum by a few
//! percent.
//!
//! With a level on SSD, what goes comes back in the time of about a page of
//! rows, and counts for no more than that. What the drive does not get counts in
//! full: the state at a request's end, and those of a short text
//! ([`Cache::index_state_out`]). Whatever comes in is taken then, as one that is
//! not never reaches the drive: taking it only in place of one that comes back
//! replayed twice the rows (2400 made-up histories).
//!
//! Where a waiting request is to resume, and what has just come back from the
//! drive for one, outlasts all others, whatever it spares. Two that came back in
//! one pump went in the trim after it for a remembered anchor, neither prompt
//! found its own, and both read the drive again for ever (review 1 of #491). An
//! anchor of a request that runs has no such rank: until review 2 it had, and two
//! short requests side by side between the turns of a long conversation pushed
//! that one out at every turn.

use std::collections::VecDeque;

use ares_api::LostState;

use super::*;

/// How many checkpoints given up the cache remembers the reason of.
const REMEMBERED: usize = 256;

/// What a checkpoint is that asks for a place, which says what it pushes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Incoming {
    /// The anchor of the request's prompt.
    Anchor,
    /// A state from the drive for a request that waits for it.
    Awaited,
    /// The end of a system prompt or a tool list.
    Root,
    /// Of a request that resumed from nothing, one at or before the start of
    /// its last message.
    Before,
    /// One of a reply, or the state at its end.
    Reply,
    /// Any other inside a prompt.
    Plain,
}

/// A checkpoint that asks for a place: what it is, whose, and at which cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Newcomer {
    pub what: Incoming,
    pub by: Owner,
    pub at: u64,
}

/// Why a checkpoint goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum For {
    /// This one asks for its place.
    New(Newcomer),
    /// The memory goes down to the floor.
    Floor,
    /// The same between steps: what has come back from the drive stays until the requests that
    /// wait for it have looked ([`Cache::all_looked`]).
    Trim,
    /// Room for anything: only what later requests have left behind goes.
    Free,
}

/// The conversations the cache remembers, or as many as run at once where that is more: the long
/// one between an agent's side requests is one of the last few.
const CONVERSATIONS: usize = 8;

/// How likely a request resumes from a checkpoint, in shares of each other (the module
/// documentation).
const PASSED: u64 = 1;
const OTHER: u64 = 16 * PASSED;
const END: u64 = 16 * OTHER;
const ANCHOR: u64 = 8 * OTHER;
/// The anchor against the state at its own request's end.
const ANCHOR_OR_END: u64 = 4 * OTHER;
const ROOT: u64 = 32 * OTHER;
const RESUMED: u64 = 4 * OTHER;

/// One request's conversation.
#[derive(Clone, Copy, Debug)]
struct Turn {
    owner: Owner,
    /// The page or tail its anchor's state is at the end of.
    at: Option<ChainHash>,
    /// The checkpoint it resumed from.
    from: Option<ChainHash>,
    /// The anchor lies within a page of the prompt's end: taken there, or where
    /// the request resumed.
    own: bool,
    /// That one is where the request resumed.
    near: bool,
    prompt_len: u64,
    /// Another last message parts from the prompt here at the earliest that counts.
    parts_at: u64,
    ended: bool,
}

#[derive(Default)]
pub(super) struct Anchors {
    /// The conversation used last at the end; at most `most` of them.
    turns: Vec<Turn>,
    most: usize,
    /// The index's clock as the newest requests started, the newest last.
    starts: VecDeque<u64>,
    /// Where each waiting request is to resume, and what came back from the drive
    /// since the waiting requests last looked.
    wanted: HashMap<Owner, ChainHash>,
    landed: Vec<ChainHash>,
    /// The checkpoints given up, the newest last, by the page they were at the
    /// end of (a tail's: the page before it).
    lost: VecDeque<(ChainHash, LostState)>,
}

impl Anchors {
    pub(super) fn new(slots: u32) -> Self {
        Self { most: CONVERSATIONS.max(slots as usize), ..Self::default() }
    }

    fn turn(&self, owner: Owner) -> Option<&Turn> {
        self.turns.iter().find(|turn| turn.owner == owner)
    }

    /// The conversation of `turn` is the one used last.
    fn used(&mut self, turn: Turn) {
        self.turns
            .retain(|t| t.owner != turn.owner && (!t.ended || t.at.is_none() || t.at != turn.at));
        self.turns.push(turn);
        // Those of requests that run outlast those of requests that ended.
        while self.turns.len() > self.most {
            let first = self.turns.iter().position(|t| t.ended).unwrap_or(0);
            self.turns.remove(first);
        }
    }

    pub(super) fn lose(&mut self, page: ChainHash, why: LostState) {
        if self.lost.len() == REMEMBERED {
            self.lost.pop_front();
        }
        self.lost.push_back((page, why));
    }

    /// The checkpoint at `hash` has come back from the drive for a request that waits.
    pub(super) fn landed(&mut self, hash: ChainHash) {
        self.landed.push(hash);
    }

    /// Where the requests that wait go on.
    pub(super) fn awaited(&self) -> impl Iterator<Item = ChainHash> + '_ {
        self.wanted.values().chain(&self.landed).copied()
    }

    fn wants(&self, hash: ChainHash) -> bool {
        self.landed.contains(&hash) || self.wanted.values().any(|wanted| *wanted == hash)
    }
}

impl Cache {
    /// The request `owner` waits and is to resume from the checkpoint `at`, or waits no more
    /// (`None`).
    pub(crate) fn wants(&mut self, owner: Owner, at: Option<ChainHash>) {
        match at {
            Some(at) => self.anchors.wanted.insert(owner, at),
            None => self.anchors.wanted.remove(&owner),
        };
    }

    /// The waiting requests have looked at what the cache has ([`Cache::wants`]).
    pub(crate) fn all_looked(&mut self) {
        self.anchors.landed.clear();
    }

    /// What a checkpoint at `at` of `owner`'s sequence is, whose prompt is
    /// `prompt_len` cells long with the parts that end at `boundaries`.
    pub(crate) fn incoming(
        &self,
        owner: Owner,
        prompt_len: u32,
        boundaries: &[Boundary],
        at: u64,
    ) -> Incoming {
        let prompt_len = u64::from(prompt_len);
        let turn = self.anchors.turn(owner);
        let page = self.policy.anchor(prompt_len);
        if at == page || at == self.policy.anchor_at(prompt_len, boundaries) {
            match turn {
                Some(turn) if turn.near => Incoming::Plain,
                _ => Incoming::Anchor,
            }
        } else if at > page {
            Incoming::Reply
        } else if self.at_root(boundaries, at) {
            Incoming::Root
        } else if turn.is_some_and(|turn| turn.from.is_none() && at <= turn.parts_at) {
            Incoming::Before
        } else {
            Incoming::Plain
        }
    }

    /// The request `owner` starts, with a prompt of `prompt_len` cells whose parts end at
    /// `boundaries`. It is the newest: what an older one resumed from is no longer the floor's.
    pub(crate) fn turn_starts(&mut self, owner: Owner, prompt_len: u32, boundaries: &[Boundary]) {
        self.newest_by(owner);
        if self.anchors.starts.len() == REMEMBERED {
            self.anchors.starts.pop_front();
        }
        self.anchors.starts.push_back(self.index.version().0);
        let prompt_len = u64::from(prompt_len);
        // The last two boundaries are the start and the end of the last message's text.
        let spacing = self.policy.prompt_interval;
        let near = prompt_len.saturating_sub(self.policy.boundary_interval.min(spacing).into());
        let parts_at = (boundaries.iter().rev().nth(1).map(|part| part.at))
            .filter(|start| prompt_len.saturating_sub(*start) <= u64::from(spacing))
            .unwrap_or(near);
        self.anchors.used(Turn {
            owner,
            at: None,
            from: None,
            own: false,
            near: false,
            prompt_len,
            parts_at,
            ended: false,
        });
    }

    /// The checkpoint at the end of `hash` is the anchor of `owner`'s prompt.
    pub(super) fn anchored(&mut self, owner: Owner, hash: ChainHash) {
        if let Some(turn) = self.anchors.turn(owner) {
            self.anchors.used(Turn { at: Some(hash), own: true, ..*turn });
        }
    }

    /// The request `owner` resumes from the checkpoint at the end of `hash`,
    /// which is its anchor until it takes one of its own. The conversation it
    /// goes on with is its own now.
    pub(super) fn anchored_at_start(&mut self, owner: Owner, hash: ChainHash) {
        let before = self.index.checkpoint_owner(hash);
        self.anchors.turns.retain(|turn| !turn.ended || Some(turn.owner) != before);
        let Some(turn) = self.anchors.turn(owner) else { return };
        let page = u64::from(self.cells_per_page);
        let near = self.position(hash) + page >= turn.prompt_len;
        if near {
            // It goes to the drive as an anchor does.
            self.ends.remove(&hash);
        }
        self.anchors.used(Turn { at: Some(hash), from: Some(hash), own: near, near, ..*turn });
    }

    /// The request `owner` has left the devices; with `kept`, what it computed
    /// stays in the cache, and its conversation is the one used last.
    pub(crate) fn turn_ended(&mut self, owner: Owner, kept: bool) {
        let Some(i) = self.anchors.turns.iter().position(|turn| turn.owner == owner) else {
            return;
        };
        let turn = Turn { ended: true, ..self.anchors.turns[i] };
        match (kept, turn.at) {
            (true, _) => self.anchors.used(turn),
            (false, Some(_)) => self.anchors.turns[i] = turn,
            (false, None) => drop(self.anchors.turns.remove(i)),
        }
    }

    /// What the state at the end of `owner`'s request is, at the end of `hash`: its anchor when
    /// the request ended inside its prompt, which is asked again.
    pub(super) fn incoming_end(&self, owner: Owner, hash: ChainHash) -> Incoming {
        match self.anchors.turn(owner) {
            Some(turn) if !turn.own && self.position(hash) < turn.prompt_len => Incoming::Anchor,
            _ => Incoming::Reply,
        }
    }

    /// The cells before the end of the page or tail `hash` of the index; 0 when it has none.
    pub(super) fn position(&self, hash: ChainHash) -> u64 {
        let page = u64::from(self.cells_per_page);
        match (self.index.page(hash), self.index.tail(hash)) {
            (Some((.., depth)), _) => u64::from(depth) * page,
            (None, Some((_, depth, cells))) => u64::from(depth) * page + cells as u64,
            (None, None) => 0,
        }
    }

    /// The rows of the prompt of `owner`, which runs, after where it resumed.
    pub(super) fn prompt_rows(&self, owner: Owner) -> Option<u64> {
        let turn = self.anchors.turn(owner).filter(|turn| !turn.ended)?;
        let from = turn.from.map_or(0, |from| self.position(from));
        Some(turn.prompt_len.saturating_sub(from))
    }

    /// The checkpoints inside the prompt of `owner` beside its anchor and the one before its last
    /// message, which have places of the floor.
    pub(super) fn held_inside(&self, owner: Owner) -> u64 {
        let Some(turn) = self.anchors.turn(owner) else { return 0 };
        let ranks = self.index.checkpoint_ranks(&self.policy);
        let inside = (ranks.iter())
            .filter(|rank| rank.by == Some(owner) && rank.position < turn.prompt_len)
            .count() as u64;
        inside.saturating_sub(2)
    }

    /// The requests that have started since something was used last, that at `last_used` by the
    /// index's clock.
    fn started_since(&self, last_used: u64) -> u64 {
        let later = self.anchors.starts.iter().rev().take_while(|start| **start >= last_used);
        later.count() as u64
    }

    /// The conversations as they go on from the checkpoints there are: the anchor that has gone
    /// hands its part to the one before it, or else to the last one after it. Not to one after it
    /// for the request `by` whose checkpoint comes in: that one goes on in its reply.
    fn turns_now(&self, ranks: &[CheckpointRank], by: Option<Owner>) -> Vec<Turn> {
        let there = |at: ChainHash| ranks.iter().any(|rank| rank.hash == at);
        let next = |turn: &Turn| {
            (ranks.iter())
                .filter(|rank| rank.by == Some(turn.owner))
                .filter(|rank| rank.position < turn.prompt_len || by != Some(turn.owner))
                .max_by_key(|rank| (rank.position < turn.prompt_len, rank.position))
                .map(|rank| rank.hash)
        };
        (self.anchors.turns.iter())
            .map(|turn| match turn.at.is_none_or(there) {
                true => *turn,
                false => Turn { at: next(turn), ..*turn },
            })
            .collect()
    }

    /// The checkpoint of the index that goes `why`; `None` when what comes in spares less.
    pub(super) fn next_to_go(&self, why: For) -> Option<CheckpointRank> {
        if self.index.checkpoints() == 0 {
            return None;
        }
        let ranks = self.index.checkpoint_ranks(&self.policy);
        let resumed = self.resumed.map(|(_, hash)| hash);
        let new = match why {
            For::New(new) => Some(new),
            For::Floor | For::Trim | For::Free => None,
        };
        let turns = self.turns_now(&ranks, new.map(|new| new.by));
        // The conversation it is for; for no one's, the one used last.
        let newest =
            new.and_then(|new| turns.iter().find(|turn| turn.owner == new.by)).or(turns.last());
        let is_newest = |turn: &Turn| newest.is_some_and(|newest| newest.owner == turn.owner);
        // The state at the end of the newest request comes in, or one of its reply.
        let replies = new.is_some_and(|new| new.what == Incoming::Reply);
        // The last checkpoint after a conversation's anchor, where the next turn resumes that
        // sends the reply back whole. One of the reply that comes in takes that part over.
        let last = |turn: &Turn| {
            let anchor = turn.at.map(|at| self.position(at))?;
            (ranks.iter())
                .filter(|rank| rank.by == Some(turn.owner) && rank.position > anchor)
                .max_by_key(|rank| rank.position)
                .filter(|_| !(replies && is_newest(turn)))
                .map(|rank| rank.hash)
        };
        let ends: Vec<(&Turn, ChainHash)> =
            turns.iter().filter_map(|turn| Some((turn, last(turn)?))).collect();
        // The anchor that gives way to its own request's end, as the checkpoint the request
        // resumed from is there.
        let or_end = (newest.filter(|turn| replies && turn.from != turn.at))
            .filter(|turn| ranks.iter().any(|rank| Some(rank.hash) == turn.from))
            .and_then(|turn| turn.at);
        // The checkpoint where another last message parts, of a request that resumed from
        // nothing: not one before it when a deeper one comes in.
        let before = (newest.filter(|turn| turn.from.is_none()))
            .filter(|_| new.is_none_or(|new| new.what != Incoming::Before))
            .and_then(|turn| {
                (ranks.iter())
                    .filter(|rank| rank.by == Some(turn.owner) && rank.position < turn.prompt_len)
                    .filter(|rank| Some(rank.hash) != turn.at)
                    .max_by_key(|rank| (rank.position <= turn.parts_at, rank.position))
                    .map(|rank| rank.hash)
            });
        // What a conversation goes on from.
        let special = |rank: &CheckpointRank| {
            let hash = Some(rank.hash);
            rank.root
                || hash == resumed
                || hash == before
                || turns.iter().any(|turn| turn.at == hash || turn.from == hash)
                || ends.iter().any(|(_, end)| *end == rank.hash)
        };
        let page = u64::from(self.cells_per_page);
        let worth = |rank: &CheckpointRank| {
            let hash = Some(rank.hash);
            // What comes back does in the time of about a page of rows.
            let rows = match self.comes_back(rank) {
                true => rank.rows_saved.min(page),
                false => rank.rows_saved,
            };
            let older = (1 + self.started_since(rank.last_used)).pow(2);
            let anchor = turns.iter().filter(|turn| turn.at == hash).map(is_newest).max();
            let end = ends.iter().filter(|(_, end)| *end == rank.hash);
            let end = end.map(|(turn, _)| is_newest(turn)).max();
            let mine = newest.is_some_and(|turn| rank.by == Some(turn.owner));
            let (share, by) = match (anchor, end) {
                (Some(_), _) if or_end == hash => (ANCHOR_OR_END, 1),
                (Some(newest), _) => (ANCHOR, if newest { 1 } else { older }),
                (None, Some(newest)) => (END, if newest { 1 } else { older }),
                _ if rank.root => (ROOT, older),
                _ if before == hash => (OTHER, 1),
                _ if mine || rank.aged => (PASSED, older),
                _ => (OTHER, older),
            };
            let more = if resumed == hash { RESUMED } else { 0 };
            let rows = rows * rank.position;
            rows * share / by + rows * more
        };
        let wanted = |rank: &CheckpointRank| self.anchors.wants(rank.hash);
        let anchor = |hash| turns.iter().any(|turn| turn.at == Some(hash));
        // One of the newest conversation that no turn is known to resume from. Those of one long
        // prompt count as aged for the ones after them, which says nothing here.
        let plain = |rank: &CheckpointRank| {
            newest.is_some_and(|turn| rank.by == Some(turn.owner))
                && !(special(rank) || wanted(rank))
        };
        // What goes for nothing is what later requests have left behind, not what lies inside the
        // prompt used last.
        let left = |rank: &CheckpointRank| rank.aged && !plain(rank);
        // Memory that goes back does so by the chunk: the chunk goes whose best checkpoint is worth
        // least, one after another. Those worth least of all lie anywhere, and a trim that took
        // them gave up most of what there was before a chunk was empty.
        let chunk_of =
            (self.books.as_ref()).filter(|_| new.is_none()).and_then(PinnedRam::chunk_of_place);
        let mut chunks: HashMap<usize, (bool, u64)> = HashMap::new();
        if let Some(chunk_of) = &chunk_of {
            let mut held: HashSet<u32> = self.places_in_use().collect();
            for rank in &ranks {
                let place = rank.checkpoint.0 as u32;
                held.remove(&place);
                let most = chunks.entry(chunk_of(place)).or_default();
                *most = (*most).max((wanted(rank), worth(rank)));
            }
            // One that holds something else too does not go.
            for place in held {
                chunks.insert(chunk_of(place), (true, u64::MAX));
            }
        }
        let chunk = |rank: &CheckpointRank| {
            let chunk = chunk_of.as_ref().map(|chunk_of| chunk_of(rank.checkpoint.0 as u32));
            chunk.map(|chunk| (chunks[&chunk], chunk))
        };
        // The first of the least: the ranking's order among equals.
        let ((_, least), first) = (ranks.iter())
            .filter(|rank| why != For::Trim || !self.anchors.landed.contains(&rank.hash))
            .filter(|rank| {
                why != For::Free || (left(rank) && resumed != Some(rank.hash) && !anchor(rank.hash))
            })
            .map(|rank| ((chunk(rank), (wanted(rank), worth(rank))), rank))
            .min_by_key(|(least, _)| *least)?;
        // Of the plain ones of a prompt the one goes that leaves the others spread best.
        let spread = (newest.filter(|_| why != For::Free && chunk_of.is_none() && plain(first)))
            .and_then(|turn| self.spread(turn, new, &ranks, plain));
        if let Some(spread) = spread {
            return spread;
        }
        let goes = match new {
            None => why != For::Free || !least.0,
            Some(Newcomer { what: Incoming::Awaited, .. }) => true,
            // The first of a step: the places it has been given are not among those that go, and
            // the anchors of two short prompts would leave a long conversation none.
            Some(Newcomer { what: Incoming::Anchor, .. }) if self.reserved.is_empty() => true,
            Some(_) if self.ssd.is_some() => !least.0,
            Some(new) => least <= (false, self.worth_new(new, &ranks)),
        };
        goes.then_some(*first)
    }

    /// Of the checkpoints of `turn`'s prompt that are `plain`, and `new` where it is one too, the
    /// one whose loss makes a prompt that parts anywhere from this one replay the fewest rows
    /// more: those from the checkpoint before it, times the places up to the next one, or to the
    /// prompt's end, where such a prompt may part. `Some(None)` when that is `new`; `None` when
    /// there is nothing to choose from.
    fn spread(
        &self,
        turn: &Turn,
        new: Option<Newcomer>,
        ranks: &[CheckpointRank],
        plain: impl Fn(&CheckpointRank) -> bool,
    ) -> Option<Option<CheckpointRank>> {
        let new = new.filter(|new| new.by == turn.owner && new.at < turn.prompt_len);
        let from = turn.from.map_or(0, |from| self.position(from));
        let there = (ranks.iter())
            .filter(|rank| rank.by == Some(turn.owner) || Some(rank.hash) == turn.from)
            .map(|rank| rank.position);
        // Those of the step that is planned: they have places and are not in the index yet.
        let due = (self.due.iter())
            .filter(|due| due.by == turn.owner && !self.reserved.is_empty())
            .map(|due| due.at);
        let mut all: Vec<u64> = there
            .chain(due)
            .chain(new.map(|new| new.at))
            .chain([from, turn.prompt_len])
            .filter(|at| *at <= turn.prompt_len)
            .collect();
        all.sort_unstable();
        all.dedup();
        let costs = |at: u64| {
            let i = all.partition_point(|other| *other < at);
            let before = i.checked_sub(1).map_or(0, |i| all[i]);
            let after = all.get(i + 1).copied().unwrap_or(turn.prompt_len);
            (at - before) * (after - at)
        };
        let least = (ranks.iter())
            .filter(|rank| plain(rank) && rank.position < turn.prompt_len)
            .min_by_key(|rank| costs(rank.position))?;
        // Every checkpoint that comes in is taken over a level on SSD.
        let stays = new
            .filter(|new| new.what == Incoming::Plain && self.ssd.is_none())
            .is_some_and(|new| costs(new.at) < costs(least.position));
        Some((!stays).then_some(*least))
    }

    /// Whether a checkpoint comes back once it has gone: the drive has it, or gets it then
    /// ([`Cache::index_state_out`]).
    fn comes_back(&self, rank: &CheckpointRank) -> bool {
        let (Some(ssd), hash) = (&self.ssd, rank.hash) else { return false };
        if ssd.stored(Kind::State, hash) {
            return true;
        }
        let at = match (self.index.page(hash), self.index.tail(hash)) {
            (Some((_, parent, depth)), _) => Some((parent, depth)),
            (None, Some((prior, depth, _))) => Some((prior, depth + 1)),
            (None, None) => None,
        };
        // One whose copy has not run has nothing to write yet.
        let copied = self.saves.iter().all(|save| u64::from(save.place) != rank.checkpoint.0);
        copied
            && !ssd.over_budget
            && !self.ends.contains(&hash)
            && at.is_some_and(|(parent, depth)| self.text_worth(hash, parent, depth))
    }

    /// What the checkpoint that comes in is worth, weighed as those of the index.
    fn worth_new(&self, new: Newcomer, ranks: &[CheckpointRank]) -> u64 {
        let turn = self.anchors.turn(new.by);
        let before = (ranks.iter())
            .filter(|rank| rank.position < new.at)
            .filter(|rank| {
                rank.by == Some(new.by)
                    || turn.is_some_and(|t| [t.at, t.from].contains(&Some(rank.hash)))
            })
            .map(|rank| rank.position)
            .max()
            .unwrap_or(0);
        let rows = (new.at - before) * new.at;
        match new.what {
            Incoming::Awaited => u64::MAX,
            Incoming::Anchor => rows * ANCHOR,
            Incoming::Reply => rows * END,
            Incoming::Root => rows * ROOT,
            Incoming::Before => rows * OTHER,
            // Another one lies about a spacing before it, taken or not.
            Incoming::Plain => rows.min(u64::from(self.policy.prompt_interval) * new.at) * PASSED,
        }
    }

    /// The checkpoint at the end of `hash` went, or was not taken: `why`, for
    /// the log of a prompt that has to replay for it ([`Cache::why_replayed`]).
    pub(super) fn lose(&mut self, hash: ChainHash, why: LostState) {
        let page = self.index.tail(hash).map_or(hash, |(prior, ..)| prior);
        self.anchors.lose(page, why);
    }

    /// The checkpoint due at the end of `hash` found no place, unless the index has one there.
    pub(crate) fn no_place(&mut self, hash: ChainHash) {
        if self.index.checkpoint(hash).is_none() {
            self.lose(hash, LostState::NoPlace);
        }
    }

    /// Why a prompt that shares the pages `shared` finds no checkpoint after
    /// the first `from` of them: what became of the deepest there was, and the
    /// places the cache has now.
    pub(crate) fn why_replayed(&self, shared: &[ChainHash], from: usize) -> (LostState, u32) {
        let after = shared.get(from..).unwrap_or_default();
        let why = after.iter().rev().find_map(|page| {
            self.anchors.lost.iter().rev().find(|(lost, _)| lost == page).map(|(_, why)| *why)
        });
        let places = u32::try_from(self.policy_now().capacity()).unwrap_or(u32::MAX);
        (why.unwrap_or(LostState::NeverTaken), places)
    }
}
