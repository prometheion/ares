//! Which checkpoints a drive that does not keep up is spared (#482): those
//! that a conversation will not come back to, because it resumes from a deeper
//! one, and those that nothing finds, because their pages are lost.
//!
//! It is judged when something is about to be given up, and not once as a
//! checkpoint leaves the devices: what follows a checkpoint can be given up
//! itself afterwards, or a page before it, and then the checkpoint is the
//! deepest one its conversation has. (Judged once, a text of forty pages on a
//! drive that stood still left 25 pages there and no checkpoint, though the one
//! after its ninth page was in RAM at the stop.)
//!
//! **Only what a later request took follows a checkpoint.** A request's own
//! deeper ones do not: its prompt's anchor is as fresh as its end, since the
//! next turn often parts from it inside the reply ([`Cache::save_end`]), and
//! then the anchor is all that turn has. So the cache keeps who took each
//! checkpoint ([`Taken`]).

use super::*;

/// The checkpoints whose requests are remembered before those that no level
/// holds any more are forgotten.
const REMEMBERED: usize = 1024;

/// What the cache knows of a checkpoint it took, by the name of its page or
/// tail, for as long as a level holds it.
#[derive(Debug)]
pub(super) struct Taken {
    /// The request that took it, or a later one that asked the same prompt
    /// again and found it there ([`Cache::own_anchor`]).
    by: Owner,
    /// The request that resumed from it last.
    resumed_by: Option<Owner>,
    /// It lies at a root: every conversation of an agent starts there.
    root: bool,
    /// It is the state at a request's end.
    end: bool,
    /// The text of a tail that left the index.
    text: Option<TailText>,
}

/// The text of a tail, as [`PrefixIndex::tail_text`] had it when it left.
#[derive(Debug)]
struct TailText {
    prior: ChainHash,
    tokens: Vec<u64>,
    /// The pages that begin with its tokens.
    extended_by: Vec<ChainHash>,
}

/// Who took the checkpoints ([`Taken`]), and when to forget some.
#[derive(Debug, Default)]
pub(super) struct TakenBy {
    of: HashMap<ChainHash, Taken>,
    most: usize,
}

/// The pages and tails of the index and of RAM by what they follow, as they
/// were at `at`: made anew only when one came or went.
#[derive(Debug, Default)]
pub(super) struct Follows {
    at: Option<((u64, usize), u64)>,
    after: HashMap<ChainHash, Vec<ChainHash>>,
}

impl TakenBy {
    /// The checkpoints that are remembered, also those no level holds any more.
    pub fn names(&self) -> impl Iterator<Item = ChainHash> + '_ {
        self.of.keys().copied()
    }

    /// The request whose checkpoint `hash` is, and whether it is the state at that
    /// request's end.
    pub fn request(&self, hash: ChainHash) -> Option<(Owner, bool)> {
        self.of.get(&hash).map(|taken| (taken.by, taken.end))
    }
}

impl Cache {
    /// The request `owner` takes the checkpoint `hash`, or finds it where it
    /// would have taken one.
    pub(super) fn taken(&mut self, hash: ChainHash, owner: Owner, root: bool) {
        if self.ssd.is_none() {
            return;
        }
        if self.taken_by.of.len() >= self.taken_by.most.max(REMEMBERED) {
            let mut of = std::mem::take(&mut self.taken_by.of);
            of.retain(|hash, _| self.has_checkpoint(*hash));
            self.taken_by.most = 2 * of.len();
            self.taken_by.of = of;
        }
        let was = self.taken_by.of.remove(&hash);
        let root = root || was.as_ref().is_some_and(|was| was.root);
        let text = was.and_then(|was| was.text);
        let taken = Taken { by: owner, resumed_by: None, root, end: false, text };
        self.taken_by.of.insert(hash, taken);
    }

    /// The request `owner` resumes from the checkpoint `hash`.
    pub(super) fn taken_up(&mut self, hash: ChainHash, owner: Owner) {
        if let Some(taken) = self.taken_by.of.get_mut(&hash) {
            taken.resumed_by = Some(owner);
        }
    }

    /// The checkpoint `hash` that was just taken is the state at a request's end.
    pub(super) fn taken_at_end(&mut self, hash: ChainHash) {
        if let Some(taken) = self.taken_by.of.get_mut(&hash) {
            taken.end = true;
        }
    }

    /// The request `owner` ends. When it took no checkpoint of its own it asked
    /// a prompt again whose anchor was there: that one is its own now, and as
    /// fresh as its end.
    pub(super) fn own_anchor(&mut self, owner: Owner) {
        let of = &mut self.taken_by.of;
        if of.values().any(|taken| taken.by == owner && !taken.end) {
            return;
        }
        if let Some(taken) = of.values_mut().find(|taken| taken.resumed_by == Some(owner)) {
            taken.by = owner;
        }
    }

    /// A tail left the index: its text is kept beside its checkpoint, to tell
    /// what goes on from it ([`Cache::spared`]).
    pub(super) fn tail_left(
        &mut self,
        hash: ChainHash,
        prior: ChainHash,
        tokens: &[u64],
        extended_by: Vec<ChainHash>,
    ) {
        if let Some(taken) = self.taken_by.of.get_mut(&hash) {
            taken.text = Some(TailText { prior, tokens: tokens.to_vec(), extended_by });
        }
    }

    /// Whether the index or RAM holds the checkpoint `hash` in a place.
    pub(super) fn holds_checkpoint(&self, hash: ChainHash) -> bool {
        let in_ram = self.in_ram.as_ref().and_then(|ram| ram.get(hash));
        in_ram.is_some_and(|entry| entry.checkpoint.is_some())
            || self.index.checkpoint(hash).is_some()
    }

    /// Whether a level has the checkpoint `hash`, or it is on its way to the drive.
    fn has_checkpoint(&self, hash: ChainHash) -> bool {
        self.holds_checkpoint(hash)
            || self.ssd.as_ref().is_some_and(|ssd| ssd.has_or_queued(Kind::State, hash))
    }

    /// Whether a drive that does not keep up is spared the checkpoint `hash`:
    /// its page is lost, so that nothing finds it, or its conversation went on
    /// and resumes from a deeper one of a later request that can be reached. Not
    /// a root, nor where several texts go on: a start they share is worth as much
    /// as their ends. A request's end is passed as well when a later request
    /// went on from the page before it another way: that turn did not keep the
    /// reply, and the conversation never comes back to it.
    pub(super) fn spared(&mut self, hash: ChainHash) -> bool {
        let Some(ssd) = &self.ssd else { return false };
        let in_ram = |hash| self.in_ram.as_ref().is_some_and(|ram| ram.get(hash).is_some());
        if !in_ram(hash) && !self.index.holds(hash) && !ssd.has_or_queued(Kind::Page, hash) {
            return true;
        }
        let taken = self.taken_by.of.get(&hash);
        if taken.is_some_and(|taken| taken.root) {
            return false;
        }
        let (by, end) = taken.map_or((None, false), |taken| (Some(taken.by), taken.end));
        self.look_again();
        if self.later_after(self.goes_on(hash), by) == 1 {
            return true;
        }
        let before = |hash| {
            let in_ram = || Some(self.in_ram.as_ref()?.get(hash)?.parent);
            let known = self.index.page(hash).map(|(_, parent, _)| parent);
            known.or_else(|| Some(self.tail_text(hash)?.0)).or_else(in_ram)
        };
        end && before(hash).is_some_and(|before| self.later_after(self.after(before), by) > 0)
    }

    /// Brings [`Cache::follows`] up to date.
    fn look_again(&mut self) {
        let at = (self.index.version(), self.in_ram.as_ref().map_or(0, RamLevel::version));
        if self.follows.at == Some(at) {
            return;
        }
        let mut after = std::mem::take(&mut self.follows.after);
        after.clear();
        let in_ram = self.in_ram.iter().flat_map(RamLevel::each_name);
        for (hash, parent) in self.index.each_name().chain(in_ram) {
            let next: &mut Vec<ChainHash> = after.entry(parent).or_default();
            if !next.contains(&hash) {
                next.push(hash);
            }
        }
        self.follows = Follows { at: Some(at), after };
    }

    /// The pages and tails that a level holds after the page `hash`.
    fn after(&self, hash: ChainHash) -> Vec<ChainHash> {
        let mut after = self.follows.after.get(&hash).cloned().unwrap_or_default();
        if let Some(ssd) = &self.ssd {
            for next in ssd.stored_after(hash) {
                if !after.contains(&next) {
                    after.push(next);
                }
            }
        }
        after
    }

    /// The page before the tail `hash`, its tokens and the pages that begin
    /// with them, as far as they are known: not of a page, nor of a tail that an
    /// engine before this one wrote.
    pub(super) fn tail_text(&self, hash: ChainHash) -> Option<(ChainHash, &[u64], &[ChainHash])> {
        self.index.tail_text(hash).or_else(|| {
            let text = self.taken_by.of.get(&hash)?.text.as_ref()?;
            Some((text.prior, &text.tokens, &text.extended_by))
        })
    }

    /// Whether the text of `next` goes on from the tail `tail` of the same page.
    fn extends(&self, tail: ChainHash, next: ChainHash) -> bool {
        let Some((_, tokens, extended_by)) = self.tail_text(tail).filter(|_| tail != next) else {
            return false;
        };
        extended_by.contains(&next)
            || self.tail_text(next).is_some_and(|(_, longer, _)| longer.starts_with(tokens))
    }

    /// What goes on next from the page or tail `hash`: a page or tail that
    /// begins with a tail of the same page is after that tail, the longest.
    fn goes_on(&self, hash: ChainHash) -> Vec<ChainHash> {
        let mut next = match self.tail_text(hash) {
            Some((prior, ..)) => self.after(prior),
            None => self.after(hash),
        };
        if self.tail_text(hash).is_some() {
            next.retain(|next| self.extends(hash, *next));
        }
        let all = next.clone();
        next.retain(|next| !all.iter().any(|tail| self.extends(*tail, *next)));
        next
    }

    /// How many texts go on from `next`, the pages and tails to look at first,
    /// to a checkpoint of a later request than `by`; of any known request for a
    /// checkpoint that an engine before this one took.
    fn later_after(&self, next: Vec<ChainHash>, by: Option<Owner>) -> usize {
        let later = |hash: ChainHash| {
            self.taken_by.of.get(&hash).is_some_and(|taken| by.is_none_or(|by| taken.by.0 > by.0))
                && self.has_checkpoint(hash)
        };
        let (mut left, mut seen, mut found) = (next, HashSet::new(), 0);
        while let Some(at) = left.pop() {
            if !seen.insert(at) {
                continue;
            }
            match later(at) {
                true => found += 1,
                false => left.extend(self.goes_on(at)),
            }
        }
        found
    }
}
