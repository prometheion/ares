//! What waits for the writer of the level on SSD, in a queue the cache looks
//! into: a record the writer has not begun can be taken back, by a prompt that
//! wants it or for one that is worth more ([`super::super::Cache::state_room`]).

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use ares_state::ChainHash;
use ares_store::Kind;

use super::STATE_BUFFERS;
use super::day::DayWork;
use crate::exec::TransitPart;

/// A record on its way to the drive.
pub(super) struct WriteJob {
    pub kind: Kind,
    pub hash: ChainHash,
    pub parent: ChainHash,
    pub depth: u32,
    pub parts: Vec<TransitPart>,
    /// A checkpoint that a deeper one of the same conversation follows
    /// ([`super::super::StateOut::followed`]).
    pub followed: bool,
}

/// What the writer does next.
pub(super) enum Next {
    Write(WriteJob),
    /// The day's bytes go to their file.
    Day(DayWork),
    /// Nothing came for a while.
    Quiet,
    /// The level closes and everything is written.
    Closed,
}

#[derive(Default)]
struct Waiting {
    /// The records the writer has not begun, in the order they came.
    jobs: VecDeque<WriteJob>,
    day: Option<DayWork>,
    /// Checkpoints wait: a prompt waits or is computed
    /// ([`super::super::Cache::hold_writes`]).
    hold: bool,
    /// Checkpoints that came while they had to wait.
    held: u64,
    closed: bool,
}

impl Waiting {
    /// The record that is written next, if one may be. Checkpoints are held
    /// back while a prompt waits, and pages are not: RAM waits for their
    /// buffers to make room. When checkpoints hold every buffer, the oldest
    /// goes all the same, so that an engine whose prompts never stop writes
    /// them too.
    fn next(&self) -> Option<usize> {
        if !self.hold || self.closed {
            return (!self.jobs.is_empty()).then_some(0);
        }
        let page = self.jobs.iter().position(|job| job.kind == Kind::Page);
        page.or_else(|| (self.jobs.len() >= STATE_BUFFERS).then_some(0))
    }
}

/// See the module's documentation.
#[derive(Default)]
pub(super) struct WriteQueue {
    waiting: Mutex<Waiting>,
    changed: Condvar,
}

impl WriteQueue {
    fn waiting(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Hands `job` to the writer, or back when the writer is gone.
    pub fn push(&self, job: WriteJob) -> Result<(), WriteJob> {
        let mut waiting = self.waiting();
        if waiting.closed {
            return Err(job);
        }
        waiting.held += u64::from(waiting.hold && job.kind == Kind::State);
        waiting.jobs.push_back(job);
        drop(waiting);
        self.changed.notify_one();
        Ok(())
    }

    /// The writer brings the day's bytes to their file when it is done with
    /// the record it writes.
    pub fn push_day(&self, work: DayWork) {
        self.waiting().day = Some(work);
        self.changed.notify_one();
    }

    /// Checkpoints are held back (`true`) or written.
    pub fn hold(&self, hold: bool) {
        let before = std::mem::replace(&mut self.waiting().hold, hold);
        if before && !hold {
            self.changed.notify_one();
        }
    }

    pub fn holding(&self) -> bool {
        self.waiting().hold
    }

    /// The checkpoints that were held back so far.
    pub fn held(&self) -> u64 {
        self.waiting().held
    }

    /// Nothing more comes: the writer writes what it has and ends.
    pub fn close(&self) {
        self.waiting().closed = true;
        self.changed.notify_one();
    }

    /// For the writer: what it does next, waiting for it at most `patience`.
    pub fn next(&self, patience: Option<Duration>) -> Next {
        let mut waiting = self.waiting();
        loop {
            if let Some(day) = waiting.day.take() {
                return Next::Day(day);
            }
            if let Some(job) = waiting.next().and_then(|at| waiting.jobs.remove(at)) {
                return Next::Write(job);
            }
            if waiting.closed {
                return Next::Closed;
            }
            waiting = match patience {
                None => self.changed.wait(waiting).unwrap_or_else(|e| e.into_inner()),
                Some(patience) => {
                    let woke = self.changed.wait_timeout(waiting, patience);
                    let (waiting, timeout) = woke.unwrap_or_else(|e| e.into_inner());
                    if timeout.timed_out() && waiting.day.is_none() && waiting.next().is_none() {
                        return Next::Quiet;
                    }
                    waiting
                }
            };
        }
    }

    /// Takes the record `hash` back, unless the writer has begun it.
    pub fn take_back(&self, kind: Kind, hash: ChainHash) -> Option<WriteJob> {
        let mut waiting = self.waiting();
        let at = waiting.jobs.iter().position(|job| job.kind == kind && job.hash == hash)?;
        waiting.jobs.remove(at)
    }

    /// Takes back the oldest checkpoint that a deeper one of its conversation
    /// follows, or with `any` the oldest of all when there is none.
    pub fn take_back_state(&self, any: bool) -> Option<WriteJob> {
        let mut waiting = self.waiting();
        let states = || waiting.jobs.iter().enumerate().filter(|(_, job)| job.kind == Kind::State);
        let at = states()
            .find(|(_, job)| job.followed)
            .or_else(|| states().next().filter(|_| any))
            .map(|(at, _)| at)?;
        waiting.jobs.remove(at)
    }

    /// Takes back the page that lies deepest in its text, when that is deeper
    /// than `depth`: a text is found on the drive from its first page on.
    pub fn take_back_page(&self, depth: u32) -> Option<WriteJob> {
        let mut waiting = self.waiting();
        let pages = waiting.jobs.iter().enumerate().filter(|(_, job)| job.kind == Kind::Page);
        let (at, _) = pages.filter(|(_, job)| job.depth > depth).max_by_key(|(_, j)| j.depth)?;
        waiting.jobs.remove(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(kind: Kind, i: u8, depth: u32, followed: bool) -> WriteJob {
        let (hash, parent) = (ChainHash::root(&[i]), ChainHash::root(&[0]));
        WriteJob { kind, hash, parent, depth, parts: Vec::new(), followed }
    }

    fn next(queue: &WriteQueue) -> Option<ChainHash> {
        match queue.next(Some(Duration::ZERO)) {
            Next::Write(job) => Some(job.hash),
            _ => None,
        }
    }

    #[test]
    fn checkpoints_wait_for_the_prompts_and_pages_do_not() {
        let queue = WriteQueue::default();
        queue.hold(true);
        for (kind, i) in [(Kind::State, 1), (Kind::State, 2), (Kind::Page, 3)] {
            assert!(queue.push(job(kind, i, 1, false)).is_ok());
        }
        assert_eq!(next(&queue), Some(ChainHash::root(&[3])));
        assert_eq!(next(&queue), None, "a buffer is free: the checkpoints wait");
        assert!(queue.push(job(Kind::State, 4, 1, false)).is_ok());
        assert_eq!(next(&queue), Some(ChainHash::root(&[1])), "none is free: the oldest goes");
        assert_eq!(next(&queue), None);
        assert_eq!(queue.held(), 3);
        // The prompts are done: in the order they came.
        queue.hold(false);
        assert!(queue.push(job(Kind::Page, 5, 1, false)).is_ok());
        let rest: Vec<_> = std::iter::from_fn(|| next(&queue)).collect();
        assert_eq!(rest, [2, 4, 5].map(|i| ChainHash::root(&[i])));
        // The level closes: what is held back is written first.
        queue.hold(true);
        assert!(queue.push(job(Kind::State, 6, 1, false)).is_ok());
        queue.close();
        assert_eq!(next(&queue), Some(ChainHash::root(&[6])));
        assert!(matches!(queue.next(None), Next::Closed));
        assert!(queue.push(job(Kind::State, 7, 1, false)).is_err());
    }

    #[test]
    fn what_is_worth_least_is_taken_back_first() {
        let queue = WriteQueue::default();
        for (i, depth, followed) in [(1, 9, false), (2, 5, true), (3, 7, true)] {
            assert!(queue.push(job(Kind::State, i, depth, followed)).is_ok());
        }
        for (i, depth) in [(4, 30), (5, 40), (6, 20)] {
            assert!(queue.push(job(Kind::Page, i, depth, false)).is_ok());
        }
        let hash = |job: Option<WriteJob>| job.map(|job| job.hash);
        let named = |i: u8| Some(ChainHash::root(&[i]));
        assert_eq!(hash(queue.take_back_state(false)), named(2));
        assert_eq!(hash(queue.take_back_state(true)), named(3));
        assert_eq!(hash(queue.take_back_state(false)), None, "the end of a conversation stays");
        assert_eq!(hash(queue.take_back_state(true)), named(1));
        assert_eq!(hash(queue.take_back_page(35)), named(5));
        assert_eq!(hash(queue.take_back_page(35)), None);
        assert_eq!(hash(queue.take_back(Kind::Page, ChainHash::root(&[6]))), named(6));
        assert_eq!(hash(queue.take_back(Kind::Page, ChainHash::root(&[6]))), None);
        assert_eq!(next(&queue), named(4));
    }
}
