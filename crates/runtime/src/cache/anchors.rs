//! Which checkpoints a cache of few places holds on to (#491): the anchors of
//! the conversations used last and the checkpoint the newest request resumed
//! from, and what became of the ones it gave up.
//!
//! The ranking ([`PrefixIndex::checkpoint_ranks`]) gives up the checkpoint
//! that lies closest after another first. A prompt's anchor is just that one:
//! a long prompt's last checkpoint at the prompt's spacing may lie a few
//! hundred cells before it. With the two places of the floor
//! ([`super::FLOOR_PLACES`]) a request's end state then took the anchor's
//! place and an older checkpoint of the same prompt stayed, so that the same
//! text with another question at its end replayed up to all of it: 73 344 rows
//! and 170 s on Flash-Next after a prompt of 327 408 tokens, and 99 328 rows
//! and 141 s after one of 99 432 where the trim gave up the older one too.
//!
//! So the cache knows each request's **anchor**: the checkpoint within a page
//! of its prompt's end, or until it is taken the one the request resumed from.
//! Where that one lies within a page of the prompt's end already (a short
//! message on a long history), it stays the anchor, and what is taken at the
//! prompt's end is a plain one. The cache keeps the anchors of as many
//! conversations as run at once (the slots), the one used last first, from the
//! start of a request on: a new one drops the oldest that ended before
//! anything asks for a place. What goes for room, first to last:
//!
//! 1. what the ranking gives up, but the ones below;
//! 2. the anchors of conversations that ended before the newest request began,
//!    the one used longest ago first;
//! 3. of a request that resumed from nothing, the last checkpoint at or before
//!    the start of its last message: the same text with another last message
//!    parts there. A message longer than the spacing of checkpoints (a document
//!    with a question at its end) more likely parts near its end, and of a plain
//!    text nothing is known: the last checkpoint that lies the distance between
//!    two messages' checkpoints before the end then, as one closer spares little
//!    that the anchor does not;
//! 4. roots;
//! 5. the checkpoint the newest request resumed from (#198);
//! 6. the anchors of conversations read side by side with the newest one, but
//!    those that went on from the same checkpoint, which it stands in for;
//! 7. the anchor of the conversation used last;
//! 8. the checkpoint a waiting request is to resume from, and one that has
//!    just come back from the drive for it: two that came back in one pump went
//!    in the trim after it for a remembered anchor, neither prompt found its
//!    own, and both read the drive again for ever (review 1 of #491);
//! 9. the anchor of a request that runs.
//!
//! Only an anchor pushes out any of these. A root pushes out the first three. A
//! checkpoint at or before the start of a new prompt's last message pushes out
//! the first two. One of a reply, and the state at the end of a reply, as long
//! as the spacing of a reply's checkpoints pushes out the third and, where it is
//! no root, the fifth of its own request: the next turn of an agent, which
//! sends the reply back whole, then replays less than that spacing, and the
//! anchor stays. Any other checkpoint that finds only these is not taken: it
//! spares the rows since the anchor, the others up to all before it. With a
//! level on SSD, what goes comes back, and more goes ([`Cache::next_to_go`]).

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
    /// The state at a request's end.
    End,
    /// The end of a system prompt or a tool list.
    Root,
    /// Of a request that resumed from nothing, one at or before the start of
    /// its last message.
    Before,
    /// One of a reply at least the spacing of its checkpoints after the anchor.
    Reply,
    /// Any other inside a prompt.
    Plain,
}

/// Why a checkpoint goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum For {
    /// One of this request asks for its place.
    New(Incoming, Owner),
    /// The memory goes down to the floor.
    Floor,
    /// Room for anything: only what later requests have left behind goes.
    Free,
}

/// The order of the module documentation, first to go first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Worth {
    Ranked,
    /// An anchor the drive has: it comes back alone for a turn that parts
    /// inside the reply ([`Cache::want_state`]), so an end state may take its
    /// place.
    Stored,
    /// When the memory goes down to the floor: the checkpoint used last.
    Newest,
    /// By how long ago the conversation was used: the longest the least.
    Other(usize),
    Before,
    Root,
    Resumed,
    /// As [`Worth::Other`], of a conversation read side by side with the newest.
    Beside(usize),
    Last,
    Wanted,
    Anchor,
}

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
    /// When it began and ended, by [`Anchors::clock`]; `None` while it runs.
    began: u64,
    ended: Option<u64>,
}

impl Turn {
    /// `self` was read side by side with `other`, from another checkpoint.
    fn beside(&self, other: &Turn) -> bool {
        self.ended.is_none_or(|ended| ended > other.began)
            && (self.from.is_none() || self.from != other.from)
    }
}

#[derive(Default)]
pub(super) struct Anchors {
    /// The conversation used last at the end; at most `slots` of them.
    turns: Vec<Turn>,
    slots: usize,
    /// Counts the starts and ends of requests.
    clock: u64,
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
        Self { slots: slots.max(1) as usize, ..Self::default() }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn turn(&self, owner: Owner) -> Option<&Turn> {
        self.turns.iter().find(|turn| turn.owner == owner)
    }

    /// The conversation of `turn` is the one used last.
    fn used(&mut self, turn: Turn) {
        self.turns.retain(|t| {
            t.owner != turn.owner && (t.ended.is_none() || t.at.is_none() || t.at != turn.at)
        });
        self.turns.push(turn);
        // Those of requests that run outlast those of requests that ended.
        while self.turns.len() > self.slots {
            let first = self.turns.iter().position(|t| t.ended.is_some()).unwrap_or(0);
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
        let prompt_len = u64::from(prompt_len);
        // The last two boundaries are the start and the end of the last message's text.
        let spacing = self.policy.prompt_interval;
        let near = prompt_len.saturating_sub(self.policy.boundary_interval.min(spacing).into());
        let parts_at = (boundaries.iter().rev().nth(1).map(|part| part.at))
            .filter(|start| prompt_len.saturating_sub(*start) <= u64::from(spacing))
            .unwrap_or(near);
        let began = self.anchors.tick();
        self.anchors.used(Turn {
            owner,
            at: None,
            from: None,
            own: false,
            near: false,
            prompt_len,
            parts_at,
            began,
            ended: None,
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
        self.anchors.turns.retain(|turn| turn.ended.is_none() || Some(turn.owner) != before);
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
        let ended = Some(self.anchors.tick());
        let Some(i) = self.anchors.turns.iter().position(|turn| turn.owner == owner) else {
            return;
        };
        let turn = Turn { ended, ..self.anchors.turns[i] };
        match (kept, turn.at) {
            (true, _) => self.anchors.used(turn),
            (false, Some(_)) => self.anchors.turns[i] = turn,
            (false, None) => drop(self.anchors.turns.remove(i)),
        }
    }

    /// What the state at the end of `owner`'s request is, at the end of `hash`: its anchor when
    /// the request ended inside its prompt, which is asked again; a reply's checkpoint after a
    /// long reply; and whether the anchor lies where the request resumed, so that the one taken
    /// at the prompt's end may go for it.
    pub(super) fn incoming_end(&self, owner: Owner, hash: ChainHash) -> (Incoming, bool) {
        let Some(turn) = self.anchors.turn(owner) else { return (Incoming::End, false) };
        let at = self.position(hash);
        let anchor = turn.at.map_or(0, |anchor| self.position(anchor));
        let what = if !turn.own && at < turn.prompt_len {
            Incoming::Anchor
        } else if at >= anchor + u64::from(self.policy.generation_interval) {
            Incoming::Reply
        } else {
            Incoming::End
        };
        (what, turn.near)
    }

    /// The cells before the end of the page or tail `hash` of the index; 0 when it has none.
    fn position(&self, hash: ChainHash) -> u64 {
        let page = u64::from(self.cells_per_page);
        match (self.index.page(hash), self.index.tail(hash)) {
            (Some((.., depth)), _) => u64::from(depth) * page,
            (None, Some((_, depth, cells))) => u64::from(depth) * page + cells as u64,
            (None, None) => 0,
        }
    }

    /// The checkpoint of the index that goes `why`; `None` when nothing may.
    pub(super) fn next_to_go(&self, why: For) -> Option<CheckpointRank> {
        if self.index.checkpoints() == 0 {
            return None;
        }
        let ranks = self.index.checkpoint_ranks(&self.policy);
        let turns = &self.anchors.turns;
        let resumed = self.floor_resumed();
        let drive = self.ssd.is_some();
        let (incoming, by) = match why {
            For::New(incoming, by) => (Some(incoming), Some(by)),
            For::Floor | For::Free => (None, None),
        };
        // The conversation it is for; for no one's, the one used last.
        let mine = by.and_then(|by| self.anchors.turn(by));
        let newest = match incoming {
            Some(Incoming::Anchor) => mine,
            _ => mine.or(turns.last()),
        };
        // The checkpoint where another last message parts, of a request that resumed from
        // nothing. Not while another request comes in, which has its own from then on, nor
        // for a deeper one.
        let cold = newest
            .filter(|turn| by.is_none_or(|by| by == turn.owner) && turn.from.is_none())
            .filter(|_| incoming != Some(Incoming::Before));
        let before = cold.and_then(|turn| {
            (ranks.iter())
                .filter(|rank| rank.by == Some(turn.owner) && rank.position < turn.prompt_len)
                .filter(|rank| Some(rank.hash) != turn.at && !self.ends.contains(&rank.hash))
                .max_by_key(|rank| (rank.position <= turn.parts_at, rank.position))
                .map(|rank| rank.hash)
        });
        let last_used = ranks.iter().map(|rank| rank.last_used).max().unwrap_or(0);
        let reply = incoming == Some(Incoming::Reply);
        let passing = reply || matches!(incoming, Some(Incoming::End | Incoming::Plain));
        let passing = passing || incoming == Some(Incoming::Before);
        // An end state and a reply's checkpoint take no other conversation's anchor.
        let spares = incoming == Some(Incoming::End) || (reply && !drive);
        let stored =
            |hash| self.ssd.as_ref().is_some_and(|ssd| passing && ssd.stored(Kind::State, hash));
        let worth = |rank: &CheckpointRank| {
            let hash = Some(rank.hash);
            let own = newest.filter(|turn| turn.at == hash);
            let turn = turns.iter().position(|turn| turn.at == hash);
            if self.anchors.wants(rank.hash) {
                return Worth::Wanted;
            }
            match (own, turn) {
                (_, Some(_)) if stored(rank.hash) => Worth::Stored,
                (Some(turn), _) if incoming != Some(Incoming::Anchor) => match turn.ended {
                    None => Worth::Anchor,
                    Some(_) => Worth::Last,
                },
                _ if resumed == hash => {
                    let mine = self.resumed.is_some_and(|(owner, _)| Some(owner) == by);
                    if reply && mine && !rank.root { Worth::Before } else { Worth::Resumed }
                }
                (None, Some(i))
                    if spares || newest.is_some_and(|newest| turns[i].beside(newest)) =>
                {
                    Worth::Beside(i)
                }
                _ if rank.root => Worth::Root,
                (None, Some(i)) => Worth::Other(i),
                _ if before == hash => Worth::Before,
                _ if why == For::Floor && rank.last_used == last_used => Worth::Newest,
                _ => Worth::Ranked,
            }
        };
        // The first of the least worth: the ranking's order within it.
        let (least, first) = (ranks.iter())
            .filter(|rank| why != For::Free || rank.aged)
            .map(|rank| (worth(rank), rank))
            .min_by_key(|(worth, _)| *worth)?;
        let most = match incoming {
            Some(Incoming::Anchor | Incoming::Awaited) => Worth::Anchor,
            None if why == For::Floor => Worth::Anchor,
            None => Worth::Ranked,
            Some(Incoming::Root | Incoming::Reply) => Worth::Before,
            Some(_) if drive => Worth::Before,
            Some(Incoming::Before) => Worth::Other(usize::MAX),
            Some(Incoming::End | Incoming::Plain) => Worth::Stored,
        };
        (least <= most).then_some(*first)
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
