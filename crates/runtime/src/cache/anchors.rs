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
//! of its prompt's end, or until it is taken the one the request resumed from,
//! which is that already for a prompt that goes on for less than a page. It
//! keeps those of as many conversations as run at once (the slots), the one
//! used last first. What goes for room, first to last:
//!
//! 1. what the ranking gives up, but the five below;
//! 2. of a request that resumed from nothing, the last checkpoint before its
//!    anchor: the same text with another last message parts before the anchor;
//! 3. the anchors of the other conversations, the one used longest ago first;
//! 4. roots;
//! 5. the checkpoint the newest request resumed from (#198);
//! 6. the anchor of the conversation used last.
//!
//! Only an anchor pushes out one of the last five, and a root one of the first
//! two of them. An end state, a checkpoint inside a prompt or one of a reply
//! that finds nothing else to push out is not taken: it spares the rows since
//! the anchor, and the others up to all before it. With a level on SSD, what
//! goes comes back: a checkpoint inside a prompt or of a reply pushes out the
//! first two of the five then, and an end state the first.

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
    /// Any other: inside a prompt, or of a reply.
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
    /// The last one before the anchor of a request that resumed from nothing.
    Before,
    /// By how long ago the conversation was used: the longest the least.
    Other(usize),
    Root,
    Resumed,
    Anchor,
}

/// The anchor of one request's conversation.
#[derive(Clone, Copy, Debug)]
struct Turn {
    owner: Owner,
    /// The page or tail its state is at the end of.
    at: ChainHash,
    /// The request has not ended.
    runs: bool,
}

#[derive(Default)]
pub(super) struct Anchors {
    /// The conversation used last at the end; at most `slots` of them.
    turns: Vec<Turn>,
    slots: usize,
    /// The checkpoints given up, the newest last, by the page they were at the
    /// end of (a tail's: the page before it).
    lost: VecDeque<(ChainHash, LostState)>,
}

impl Anchors {
    pub(super) fn new(slots: u32) -> Self {
        Self { slots: slots.max(1) as usize, ..Self::default() }
    }

    fn used(&mut self, turn: Turn) {
        self.turns.retain(|t| t.owner != turn.owner && t.at != turn.at);
        self.turns.push(turn);
        // Those of requests that run outlast those of requests that ended.
        while self.turns.len() > self.slots {
            let first = self.turns.iter().position(|t| !t.runs).unwrap_or(0);
            self.turns.remove(first);
        }
    }

    pub(super) fn lose(&mut self, page: ChainHash, why: LostState) {
        if self.lost.len() == REMEMBERED {
            self.lost.pop_front();
        }
        self.lost.push_back((page, why));
    }
}

impl Cache {
    /// Whether a checkpoint at `at` is the anchor of a prompt of `prompt_len`
    /// cells whose parts end at `boundaries`.
    pub(crate) fn at_anchor(&self, prompt_len: u32, boundaries: &[Boundary], at: u64) -> bool {
        let prompt_len = u64::from(prompt_len);
        at == self.policy.anchor(prompt_len) || at == self.policy.anchor_at(prompt_len, boundaries)
    }

    /// What a checkpoint at `at` of a sequence is, whose prompt is
    /// `prompt_len` cells long with the parts that end at `boundaries`.
    pub(crate) fn incoming(&self, prompt_len: u32, boundaries: &[Boundary], at: u64) -> Incoming {
        if self.at_anchor(prompt_len, boundaries, at) {
            Incoming::Anchor
        } else if self.at_root(boundaries, at) {
            Incoming::Root
        } else {
            Incoming::Plain
        }
    }

    /// The checkpoint at the end of `hash` is the anchor of `owner`'s prompt.
    pub(super) fn anchored(&mut self, owner: Owner, hash: ChainHash) {
        self.anchors.used(Turn { owner, at: hash, runs: true });
    }

    /// The request `owner` resumes from the checkpoint at the end of `hash`,
    /// which is its anchor until it takes one of its own. The conversation it
    /// goes on with is its own now.
    pub(super) fn anchored_at_start(&mut self, owner: Owner, hash: ChainHash) {
        let before = self.index.checkpoint_owner(hash);
        self.anchors.turns.retain(|turn| turn.runs || Some(turn.owner) != before);
        self.anchors.used(Turn { owner, at: hash, runs: true });
    }

    /// The request `owner` has left the devices; with `kept`, what it computed
    /// stays in the cache, and its conversation is the one used last.
    pub(crate) fn turn_ended(&mut self, owner: Owner, kept: bool) {
        let Some(i) = self.anchors.turns.iter().position(|turn| turn.owner == owner) else {
            return;
        };
        let turn = Turn { runs: false, ..self.anchors.turns[i] };
        match kept {
            true => self.anchors.used(turn),
            false => self.anchors.turns[i] = turn,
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
        // The conversation used last: from now on the one whose anchor comes in.
        let last = match why {
            For::New(Incoming::Anchor, owner) => Some(owner),
            _ => turns.last().map(|turn| turn.owner),
        };
        // The last checkpoint before the anchor, where that request resumed from
        // nothing: of the others than the anchor the deepest the request took. Not
        // while another request comes in, which has its own from then on.
        let own = match why {
            For::New(Incoming::Anchor, _) | For::Floor | For::Free => last,
            For::New(_, owner) => last.filter(|last| *last == owner),
        };
        let anchor = turns.iter().find(|turn| Some(turn.owner) == last).map(|turn| turn.at);
        let before = (ranks.iter())
            .filter(|rank| resumed.is_none() && own.is_some() && rank.by == own)
            .filter(|rank| Some(rank.hash) != anchor && !self.ends.contains(&rank.hash))
            .max_by_key(|rank| rank.position)
            .map(|rank| rank.hash);
        let newest = ranks.iter().map(|rank| rank.last_used).max().unwrap_or(0);
        let passing = matches!(why, For::New(Incoming::End | Incoming::Plain, _));
        let worth = |rank: &CheckpointRank| {
            let turn = turns.iter().position(|turn| turn.at == rank.hash);
            match turn {
                Some(_)
                    if passing
                        && (self.ssd.as_ref())
                            .is_some_and(|ssd| ssd.stored(Kind::State, rank.hash)) =>
                {
                    Worth::Stored
                }
                Some(i) if Some(turns[i].owner) == last => Worth::Anchor,
                _ if resumed == Some(rank.hash) => Worth::Resumed,
                _ if rank.root => Worth::Root,
                Some(i) => Worth::Other(i),
                None if before == Some(rank.hash) => Worth::Before,
                None if why == For::Floor && rank.last_used == newest => Worth::Newest,
                None => Worth::Ranked,
            }
        };
        // The first of the least worth: the ranking's order within it.
        let (least, first) = (ranks.iter())
            .filter(|rank| why != For::Free || rank.aged)
            .map(|rank| (worth(rank), rank))
            .min_by_key(|(worth, _)| *worth)?;
        let others = Worth::Other(usize::MAX);
        let most = match why {
            For::Free => Worth::Ranked,
            For::New(Incoming::Plain, _) if self.ssd.is_some() => others,
            For::New(Incoming::End, _) if self.ssd.is_some() => Worth::Before,
            For::New(Incoming::End | Incoming::Plain, _) => Worth::Stored,
            For::New(Incoming::Root, _) => others,
            For::New(Incoming::Anchor | Incoming::Awaited, _) | For::Floor => Worth::Anchor,
        };
        (least <= most).then_some(*first)
    }

    /// The checkpoint at the end of `hash` went, or was not taken: `why`, for
    /// the log of a prompt that has to replay for it ([`Cache::why_replayed`]).
    pub(super) fn lose(&mut self, hash: ChainHash, why: LostState) {
        let page = self.index.tail(hash).map_or(hash, |(prior, ..)| prior);
        self.anchors.lose(page, why);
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
