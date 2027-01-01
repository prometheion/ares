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
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_state::ChainHash;
use ares_store::Kind;

use super::{Ssd, stop};

/// How long the load of another model waits for the late writers before it cuts them.
const LOAD_PATIENCE: Duration = Duration::from_secs(10);
/// How long a writer has after its stop's time for the record it is at and the last sync, for
/// whoever waits for it (a sync took 51 s on a busy QLC drive).
const LAST_SYNC: Duration = Duration::from_secs(60);
/// The same for one that was cut: who cuts it cannot wait as long.
const CUT_PATIENCE: Duration = Duration::from_secs(5);
/// How often a late writer looks whether it was cut.
const LOOK: Duration = Duration::from_millis(20);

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
    /// When the stop's time for the drive is over.
    pub(super) ends: Instant,
}

impl Late {
    /// Leaves the rest to a thread of its own. What is written already is only closed, here.
    pub(crate) fn leave(mut self) {
        // No checkpoint leaves a place any more: what the writer does not hold goes now.
        self.ssd.free_states.clear();
        (self.ssd.kept, self.ssd.parked) = (None, None);
        if self.ssd.with_writer(None) == 0 {
            self.write(|| false);
            return;
        }
        let writer = LateWriter::new(self.ssd.model.clone(), self.ssd.store_dir(), self.ends);
        registry().push(writer.clone());
        let thread = std::thread::Builder::new().name("ares-cache-late".into());
        // Without a thread the level is dropped, which closes it once its queue is written.
        let _ = thread.spawn(move || {
            // Last, after the level: its store is free for the next load then, whatever ended this.
            let _done = Done(&writer);
            self.write(|| writer.is_cut());
        });
    }

    /// Waits until the writer has written what it was given, the stop's time is over or the
    /// writer is `cut`: then what it has not begun is dropped, and the log says how much a next
    /// start finds. Returns the level, closed.
    pub(super) fn write(mut self, cut: impl Fn() -> bool) -> Ssd {
        let ssd = &mut self.ssd;
        let mut short = (self.dropped > 0)
            .then(|| "the prompt cache's drive is too slow for everything of the stop".to_owned());
        let mut dropped = self.dropped;
        while ssd.with_writer(None) > 0 {
            let over = Instant::now() >= self.ends;
            if over || cut() {
                dropped += ssd.drop_queue();
                short = Some(match over {
                    true => format!(
                        "the prompt cache's drive did not take everything in the {} s a stop \
                         gives it",
                        ssd.stop_limit.as_secs()
                    ),
                    false => "the prompt cache's drive was cut off before it had everything of \
                              the stop"
                        .to_owned(),
                });
                break;
            }
            if let Ok(done) = ssd.from_writer.recv_timeout(LOOK) {
                ssd.count(&done);
            }
        }
        if let Some(why) = short {
            tell(ssd, &self.wanted, &format!("{why} ({dropped} records are not written)"));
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

/// The log says how much of `wanted` a next start finds, after `why`.
fn tell(ssd: &Ssd, wanted: &[ChainHash], why: &str) {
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
            "{why}: {found} of the {all} checkpoints that conversations go on from are there with \
             their pages, the newest first; {missing}"
        ),
    );
}

struct State {
    cut: bool,
    done: bool,
    /// Nobody waits for it after this.
    ends: Instant,
}

/// A thread that waits for the writer of an engine that has gone.
struct LateWriter {
    /// [`SsdConfig::model`](super::SsdConfig::model), by which a reload knows its own.
    model: String,
    /// The directory of its store.
    dir: PathBuf,
    state: Mutex<State>,
    changed: Condvar,
}

struct Done<'a>(&'a LateWriter);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.state().done = true;
        self.0.changed.notify_all();
    }
}

impl LateWriter {
    fn new(model: String, dir: PathBuf, stop_ends: Instant) -> Arc<Self> {
        let state = State { cut: false, done: false, ends: stop_ends + LAST_SYNC };
        Arc::new(Self { model, dir, state: Mutex::new(state), changed: Condvar::new() })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn is_cut(&self) -> bool {
        self.state().cut
    }

    /// It drops what it has not begun. It has [`CUT_PATIENCE`] from the first cut, however many
    /// ask for it.
    fn cut(&self) {
        let mut state = self.state();
        if !state.cut {
            (state.cut, state.ends) = (true, state.ends.min(Instant::now() + CUT_PATIENCE));
            self.changed.notify_all();
        }
    }

    /// Waits for it until `limit`, and never longer than it has itself: whether it has ended.
    fn wait(&self, limit: Option<Instant>) -> bool {
        let mut state = self.state();
        while !state.done {
            let until = limit.map_or(state.ends, |limit| limit.min(state.ends));
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            state = self.changed.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

static REGISTRY: Mutex<Vec<Arc<LateWriter>>> = Mutex::new(Vec::new());

fn registry() -> MutexGuard<'static, Vec<Arc<LateWriter>>> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// The late writers that have not ended.
fn at_work() -> Vec<Arc<LateWriter>> {
    let mut registry = registry();
    registry.retain(|writer| !writer.state().done);
    registry.clone()
}

/// What writes the prompt caches of the engines that have gone, for the whole process.
#[derive(Debug)]
pub struct LateWriters;

impl LateWriters {
    /// The store at `dir` is about to be opened: waits for the late writer that still has it. One
    /// that hangs in the drive keeps it, and the level does not open.
    pub(super) fn wait_for_store(dir: &Path) {
        for writer in at_work().iter().filter(|writer| writer.dir == dir) {
            writer.wait(None);
        }
    }

    /// `model` ([`SsdConfig::model`](super::SsdConfig::model)) is about to be loaded, before
    /// anything of it is planned: the memory the late writers hold is to be free. Its own are
    /// waited for until they have written everything, as a stop did before it let the devices go.
    /// Those of other models are cut after ten seconds.
    pub fn before_load(model: &str) {
        let by = Instant::now() + LOAD_PATIENCE;
        let (own, others): (Vec<_>, Vec<_>) =
            at_work().into_iter().partition(|writer| writer.model == model);
        let late: Vec<_> = others.iter().filter(|writer| !writer.wait(Some(by))).collect();
        late.iter().for_each(|writer| writer.cut());
        late.into_iter().chain(&own).for_each(|writer| {
            writer.wait(None);
        });
    }

    /// Whether the prompt cache of `model` is still being written.
    pub fn writes(model: &str) -> bool {
        at_work().iter().any(|writer| writer.model == model)
    }

    /// Whether any is still at work.
    pub fn busy() -> bool {
        !at_work().is_empty()
    }

    /// Waits for all of them, each as long as it has: whether they have ended.
    pub fn finish() -> bool {
        let ended: Vec<bool> = at_work().iter().map(|writer| writer.wait(None)).collect();
        ended.iter().all(|ended| *ended)
    }

    /// Cuts all of them: what they have not begun is dropped. [`LateWriters::finish`] then takes
    /// five seconds at most.
    pub fn cut() {
        at_work().iter().for_each(|writer| writer.cut());
    }
}
