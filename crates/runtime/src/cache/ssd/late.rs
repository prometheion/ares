//! The writer after the engine has gone.
//!
//! A stop copies what only the devices hold into host memory ([`Cache::drain`]) and then lets
//! the devices go. What is left is the level itself, whose writer has the records in its queue: it
//! goes to a thread of its own, which waits for the writer as long as a stop gives the drive, and
//! closes the store. [`LateWriters`] knows these threads: the next load and the end of the process
//! wait for them.
//!
//! [`Cache::drain`]: super::super::Cache::drain

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_state::ChainHash;
use ares_store::Kind;

use super::{Ssd, stop};

/// How long a writer has after the stop's time for the record it is at and the last sync, for
/// whoever waits for it (a sync took 51 s on a busy QLC drive).
const LAST_SYNC: Duration = Duration::from_secs(60);
/// How often who waits looks at the time, and a load at its stop flag.
const LOOK: Duration = Duration::from_millis(100);

/// What a stop leaves to be written once the devices are gone.
pub(crate) struct Late {
    pub(super) ssd: Ssd,
    /// What the drive is to hold, what matters most first ([`Cache::plan_stop`]).
    ///
    /// [`Cache::plan_stop`]: super::super::Cache
    pub(super) plan: Vec<(Kind, ChainHash)>,
    /// The checkpoints that conversations go on from, for the log.
    pub(super) wanted: Vec<ChainHash>,
    /// The records of the plan that found no room in host memory.
    pub(super) dropped: usize,
    /// When the stop's time for the drive is over ([`LateWriters::stop_ends`]).
    pub(super) ends: Instant,
}

impl Late {
    /// Leaves the rest to a thread of its own. What is written already is only closed, here.
    pub(crate) fn leave(mut self) {
        // No checkpoint leaves a place any more: what the writer does not hold goes now.
        self.ssd.free_states.clear();
        (self.ssd.kept, self.ssd.parked) = (None, None);
        if self.ssd.with_writer(None) == 0 {
            self.write(|ends| ends);
            return;
        }
        let dir = self.ssd.store_dir();
        {
            let mut at_work = at_work();
            let others = at_work.ends.filter(|_| !at_work.stores.is_empty());
            at_work.ends = others.max(Some(self.ends));
            at_work.stores.push(dir.clone());
        }
        let done = Done(dir);
        let thread = std::thread::Builder::new().name("ares-cache-late".into());
        // Without a thread the level is dropped, which closes it once its queue is written.
        let _ = thread.spawn(move || {
            // Last, after the level: its store is free for the next load then, whatever ended this.
            let _done = done;
            // A stop that began since gives all of them more time.
            self.write(|ends| at_work().ends.map_or(ends, |shared| shared.max(ends)));
        });
    }

    /// Waits until the writer has written what it was given or the stop's time is over, which
    /// `until` says: then what it has not begun is dropped, and the log says how much a next start
    /// finds. Returns the level, closed.
    pub(super) fn write(mut self, until: impl Fn(Instant) -> Instant) -> Ssd {
        let ssd = &mut self.ssd;
        let mut dropped = self.dropped;
        while ssd.with_writer(None) > 0 {
            let left = until(self.ends).saturating_duration_since(Instant::now());
            #[cfg(test)]
            let left = if ssd.stop_over.load(std::sync::atomic::Ordering::Acquire) {
                Duration::ZERO
            } else {
                left
            };
            if left.is_zero() {
                dropped += ssd.drop_queue();
                break;
            }
            if let Ok(done) = ssd.from_writer.recv_timeout(left.min(LOOK)) {
                ssd.count(&done);
            }
        }
        if dropped > 0 {
            tell(ssd, &self.wanted, dropped);
        }
        ssd.close();
        while let Ok(done) = ssd.from_writer.try_recv() {
            ssd.count(&done);
        }
        // What was written first is what the next engine gives up last.
        ssd.shared.store().used_in_order(self.plan.iter().copied());
        self.ssd
    }
}

/// The log says how much of `wanted` a next start finds when `dropped` records are not written.
fn tell(ssd: &Ssd, wanted: &[ChainHash], dropped: usize) {
    let found = {
        let store = ssd.shared.store();
        let mut known = HashMap::new();
        let found = wanted.iter().filter(|hash| {
            store.contains(Kind::State, **hash)
                && stop::is_whole(**hash, &mut known, |at| store.follows(at))
        });
        found.count()
    };
    let all = wanted.len();
    let missing = match found == all {
        true => "only what later turns replaced is not written",
        false => "the others are computed again",
    };
    ssd.tell(
        found < all,
        format!(
            "the prompt cache's drive did not take everything in the {} s a stop gives it \
             ({dropped} records are not written): {found} of the {all} checkpoints that \
             conversations go on from are there with their pages, the newest first; {missing}",
            ssd.stop_limit.as_secs(),
        ),
    );
}

/// The writers of engines that have gone.
struct AtWork {
    /// The directories of their stores.
    stores: Vec<PathBuf>,
    /// When their time is over: one end for all of them, since they share the drive.
    ends: Option<Instant>,
}

static AT_WORK: Mutex<AtWork> = Mutex::new(AtWork { stores: Vec::new(), ends: None });
static ENDED: Condvar = Condvar::new();

fn at_work() -> MutexGuard<'static, AtWork> {
    AT_WORK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The late writer of the store in this directory has ended once this is dropped.
struct Done(PathBuf);

impl Drop for Done {
    fn drop(&mut self) {
        let mut at_work = at_work();
        if let Some(ended) = at_work.stores.iter().position(|store| *store == self.0) {
            at_work.stores.swap_remove(ended);
        }
        ENDED.notify_all();
    }
}

/// What writes the prompt caches of the engines that have gone, for the whole process.
#[derive(Debug)]
pub struct LateWriters;

impl LateWriters {
    /// When the time of a stop that begins now is over, which gives the drive `limit`. Where
    /// others are still written, it begins after theirs, and they have until then too: together
    /// the drive has the time it has when one engine stops after the other.
    pub(crate) fn stop_ends(limit: Duration) -> Instant {
        let (mut at_work, now) = (at_work(), Instant::now());
        let others = at_work.ends.filter(|_| !at_work.stores.is_empty());
        let ends = others.map_or(now, |ends| ends.max(now)) + limit;
        if others.is_some() {
            // From now on: this stop may hold its devices, and the drive with them, for long.
            at_work.ends = Some(ends);
        }
        ends
    }

    /// The store in `dir` is about to be opened: waits for the late writer that still has it. One
    /// that hangs in the drive keeps it, and the level does not open.
    pub(super) fn wait_for_store(dir: &Path) {
        Self::wait(|stores| !stores.iter().any(|store| store == dir), || false);
    }

    /// Whether any is still at work.
    pub fn busy() -> bool {
        !at_work().stores.is_empty()
    }

    /// Waits for all of them, until their time and that of a last sync are over or `stop` says so:
    /// whether they have ended. It cuts none.
    pub fn finish(stop: impl Fn() -> bool) -> bool {
        Self::wait(<[PathBuf]>::is_empty, stop)
    }

    fn wait(ended: impl Fn(&[PathBuf]) -> bool, stop: impl Fn() -> bool) -> bool {
        let mut at_work = at_work();
        loop {
            if ended(&at_work.stores) {
                return true;
            }
            let over = at_work.ends.is_none_or(|ends| Instant::now() >= ends + LAST_SYNC);
            if over || stop() {
                return false;
            }
            at_work = ENDED.wait_timeout(at_work, LOOK).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}
