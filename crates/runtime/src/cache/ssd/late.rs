//! The writer after the engine has gone.
//!
//! The stop's collect leaves the plan's queue, the buffers and the store to a writer that goes on
//! without the engine, so that the devices, the tier of experts and the pool are released at once.
//! It keeps the stop's limit, counted from the unload, drops what the writer has not begun when
//! the limit is over, syncs, puts the plan's order into the store and saves the day's bytes.
//! [`LateWriters`] is the one registry of the process, keyed by each store's directory.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ares_state::ChainHash;
use ares_store::{Kind, PageStore};

use super::day::{self, DayDone, WrittenDay};
use super::queue::WriteJob;
use super::{COLLECT_LIMIT, Shared, SsdCounters, SsdLog, WriteDone};

/// How long a store's next open waits for its late writer before cutting it.
pub(super) const RELOAD_PATIENCE: Duration = Duration::from_secs(10);
/// How long another load waits for the late writers before cutting them.
const LOAD_PATIENCE: Duration = Duration::from_secs(10);
/// How long a cut waits for a writer held in a test gate before it takes the store away.
const GATE_PATIENCE: Duration = Duration::from_secs(1);
/// How long a wait after a cut gives the writer to end before its caller goes on.
const CUT_PATIENCE: Duration = Duration::from_secs(5);

/// What the late writer changes while the engine has already gone: the level's counters and the
/// day's bytes, kept where an engine that is still held (in a test) reads them.
pub(super) struct LateStats {
    pub(super) counters: SsdCounters,
    pub(super) writing: usize,
    pub(super) day: WrittenDay,
}

struct State {
    cut: bool,
    done: bool,
}

/// One late writer, as the registry and the callers that wait for it see it.
pub(crate) struct LateWriter {
    /// The store's directory, by which the registry keys it.
    dir: PathBuf,
    /// The cache directory the store lies in.
    root: PathBuf,
    state: Mutex<State>,
    changed: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// What the late writer's thread owns when the engine hands its stop over.
pub(super) struct LateTask {
    pub(super) shared: Arc<Shared>,
    pub(super) from_writer: Receiver<WriteDone>,
    pub(super) from_day: Receiver<DayDone>,
    pub(super) writer: Option<JoinHandle<()>>,
    pub(super) log: Option<SsdLog>,
    pub(super) deadline: Instant,
    pub(super) stop_limit: Duration,
    pub(super) plan: Vec<(Kind, ChainHash)>,
    pub(super) wanted: Vec<ChainHash>,
    pub(super) collect_dropped: usize,
    pub(super) stats: Arc<Mutex<LateStats>>,
}

static LATE_WRITERS: Mutex<Vec<Arc<LateWriter>>> = Mutex::new(Vec::new());

fn registry() -> MutexGuard<'static, Vec<Arc<LateWriter>>> {
    LATE_WRITERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The late writers that are still at work, finished ones removed and their threads joined.
fn active() -> Vec<Arc<LateWriter>> {
    let mut finished = Vec::new();
    let running = {
        let mut entries = registry();
        let mut active = Vec::new();
        for entry in entries.drain(..) {
            if entry.is_done() {
                if let Some(handle) = entry.thread.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    finished.push(handle);
                }
            } else {
                active.push(entry);
            }
        }
        entries.extend(active.iter().cloned());
        active
    };
    for handle in finished {
        let _ = handle.join();
    }
    running
}

impl LateTask {
    /// The late writer of `task` for the store at `dir` under `root`, in the registry of the
    /// process.
    pub(super) fn spawn(dir: PathBuf, root: PathBuf, task: LateTask) -> Arc<LateWriter> {
        let control = Arc::new(LateWriter {
            dir,
            root,
            state: Mutex::new(State { cut: false, done: false }),
            changed: Condvar::new(),
            thread: Mutex::new(None),
        });
        let running = control.clone();
        let handle = thread::Builder::new()
            .name("ares-cache-late".into())
            .spawn(move || run(task, running))
            .expect("cannot start the late writer's thread");
        *control.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        registry().push(control.clone());
        control
    }
}

impl LateWriter {
    fn is_done(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).done
    }

    fn is_cut(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).cut
    }

    fn cut(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.done {
            state.cut = true;
            self.changed.notify_all();
        }
    }

    fn finish(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.done = true;
        self.changed.notify_all();
    }

    /// Waits until the late writer has ended and let its store go.
    pub(crate) fn wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.done {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until `deadline` for the late writer to have ended: whether it did.
    fn wait_until(&self, deadline: Instant) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.done {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            state = next;
        }
        true
    }

    /// Cuts the late writer and waits until `deadline` for it to have ended: whether it did.
    fn cut_until(&self, deadline: Instant) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.done {
            state.cut = true;
            self.changed.notify_all();
        }
        while !state.done {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            state = next;
        }
        true
    }
}

/// The late writers of the process, one per store directory.
#[derive(Debug)]
pub struct LateWriters;

impl LateWriters {
    /// Waits for the late writer of the store at `dir` up to `patience`, then cuts it; the next
    /// open of the store waits for it first and never loses its level to its own writer.
    pub(super) fn wait_for_store(dir: &Path, patience: Duration) {
        let deadline = Instant::now() + patience;
        for entry in active().into_iter().filter(|entry| entry.dir == dir) {
            let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
            while !state.done {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (next, timeout) = entry
                    .changed
                    .wait_timeout(state, deadline.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
                if timeout.timed_out() && !state.done {
                    break;
                }
            }
            let done = state.done;
            drop(state);
            if !done {
                entry.cut_until(Instant::now() + CUT_PATIENCE);
            }
        }
        // Remove and join what ended, so that the store is let go before the caller opens it.
        let _ = active();
    }

    /// Waits for the late writers before another load allocates its tier or its pool, up to
    /// [`LOAD_PATIENCE`], then cuts what is left.
    pub fn before_allocating() {
        Self::before_allocating_within(LOAD_PATIENCE);
    }

    fn before_allocating_within(patience: Duration) {
        let deadline = Instant::now() + patience;
        loop {
            let entries = active();
            if entries.is_empty() {
                return;
            }
            let mut cut = false;
            for entry in &entries {
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                while !state.done {
                    let now = Instant::now();
                    if now >= deadline {
                        cut = true;
                        break;
                    }
                    let (next, timeout) = entry
                        .changed
                        .wait_timeout(state, deadline.saturating_duration_since(now))
                        .unwrap_or_else(|e| e.into_inner());
                    state = next;
                    if timeout.timed_out() && !state.done {
                        cut = true;
                        break;
                    }
                }
                if cut {
                    break;
                }
            }
            if cut {
                let after = Instant::now() + CUT_PATIENCE;
                for entry in &entries {
                    entry.cut();
                }
                for entry in &entries {
                    let _ = entry.wait_until(after);
                }
                return;
            }
        }
    }

    /// Whether a late writer still holds a store under the cache directory `cache`.
    pub fn holds(cache: &Path) -> bool {
        active().iter().any(|entry| entry.root == cache)
    }

    /// Whether a late writer is still at work in the process.
    pub fn busy() -> bool {
        !active().is_empty()
    }

    /// Waits for every late writer in the process to end: each cuts itself at its own limit.
    pub fn finish() {
        loop {
            let entries = active();
            if entries.is_empty() {
                return;
            }
            for entry in &entries {
                entry.wait();
            }
        }
    }

    /// Cuts every late writer now: what its writer has not begun is dropped, the record under
    /// way ends, its store is synced and let go. Waits after the cut are bounded.
    pub fn cut() {
        let entries = active();
        if entries.is_empty() {
            return;
        }
        let deadline = Instant::now() + CUT_PATIENCE;
        for entry in &entries {
            entry.cut();
        }
        for entry in &entries {
            let _ = entry.wait_until(deadline);
        }
        let _ = active();
    }
}

impl LateTask {
    /// One record the writer has finished: its counters and its day go on, its buffers go back.
    fn written(&mut self, done: WriteDone) {
        let WriteDone { kind, parts, bytes, ns, over_budget, .. } = done;
        {
            let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            stats.writing = stats.writing.saturating_sub(1);
            stats.counters.write_ns += ns;
            match (bytes, kind) {
                (Some(0), _) => {}
                (Some(bytes), Kind::Page) => {
                    stats.counters.pages_written += 1;
                    stats.counters.bytes_written += bytes;
                    stats.day.add(bytes, day::now());
                }
                (Some(bytes), Kind::State) => {
                    stats.counters.states_written += 1;
                    stats.counters.bytes_written += bytes;
                    stats.day.add(bytes, day::now());
                }
                (None, _) if over_budget => stats.counters.writes_over_budget += 1,
                (None, _) => stats.counters.write_errors += 1,
            }
        }
        drop(parts);
    }

    /// Whether every page of the text up to `hash` lies in `store`, as [`Cache::is_whole`] asks.
    ///
    /// [`Cache::is_whole`]: super::super::Cache::is_whole
    fn whole_in(store: &PageStore, hash: ChainHash, known: &mut HashMap<ChainHash, bool>) -> bool {
        let (mut way, mut at) = (Vec::new(), hash);
        let whole = loop {
            if let Some(whole) = known.get(&at) {
                break *whole;
            }
            way.push(at);
            match store.follows(at) {
                Some((_, 0 | 1)) => break true,
                Some((before, _)) => at = before,
                None => break false,
            }
        };
        known.extend(way.into_iter().map(|hash| (hash, whole)));
        whole
    }

    /// How many of the checkpoints conversations go on from are on the store, whole and in order.
    fn found(&self) -> usize {
        let store = self.shared.store();
        let mut known = HashMap::new();
        let found = self.wanted.iter().filter(|hash| {
            store.contains(Kind::State, **hash) && Self::whole_in(&store, **hash, &mut known)
        });
        found.count()
    }

    fn found_line(&self, found: usize) -> (bool, String) {
        let all = self.wanted.len();
        let (all, missing) = match found == all {
            true => (all, "only what later turns replaced is not written"),
            false => (all, "the others are computed again"),
        };
        (
            found < all,
            format!(
                "{found} of the {all} checkpoints that conversations go on from are there with \
                 their pages, the newest first; {missing}"
            ),
        )
    }

    /// The stop's limit is over or the writer was cut: the log says how much was not written, and
    /// what did not fit in the collect.
    fn tell_cut(&self, skipped_states: usize, skipped_pages: usize, deadline_hit: bool) {
        let Some(log) = &self.log else { return };
        let found = self.found();
        let (warn, rest) = self.found_line(found);
        let mut line = match deadline_hit {
            true => format!(
                "the prompt cache's drive did not take everything in the {} s a stop gives it: \
                 {rest}",
                self.stop_limit.as_secs()
            ),
            false => format!("the prompt cache's drive was cut for the next load: {rest}"),
        };
        if self.collect_dropped > 0 {
            line.push_str(&format!(
                "; {} records at the end of the plan did not fit in the collect's {} s",
                self.collect_dropped,
                COLLECT_LIMIT.as_secs()
            ));
        }
        if skipped_states + skipped_pages > 0 {
            line.push_str(&format!(
                "; {skipped_states} checkpoints and {skipped_pages} pages were still with the \
                 writer and were dropped"
            ));
        }
        (log.0)(warn || self.collect_dropped > 0, line);
    }

    /// The collect dropped records from the end of the plan and the drive finished in time: the
    /// log counts them.
    fn tell_collect(&self) {
        let Some(log) = &self.log else { return };
        let found = self.found();
        let (_, rest) = self.found_line(found);
        let line = format!(
            "the prompt cache's stop left {} records at the end of its plan out of the {} s a \
             collect gives it: {rest}",
            self.collect_dropped,
            COLLECT_LIMIT.as_secs()
        );
        (log.0)(true, line);
    }
}

fn run(mut task: LateTask, control: Arc<LateWriter>) {
    task.shared.queue.close();
    let mut cut_done = false;
    let mut told = false;
    let mut gate_since: Option<Instant> = None;
    loop {
        let now = Instant::now();
        if (control.is_cut() || now >= task.deadline) && !cut_done {
            cut_done = true;
            let dropped: Vec<WriteJob> = task.shared.queue.take_all().into_iter().collect();
            let states = dropped.iter().filter(|job| job.kind == Kind::State).count();
            let pages = dropped.len() - states;
            {
                let mut stats = task.stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.writing = stats.writing.saturating_sub(dropped.len());
                stats.counters.states_skipped += states as u64;
            }
            drop(dropped);
            task.tell_cut(states, pages, now >= task.deadline);
            told = true;
        }
        if cut_done {
            if task.shared.in_gate.load(Ordering::Acquire) {
                let since = *gate_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= GATE_PATIENCE {
                    // A test gate that never opens: the writer is not inside a record's bytes,
                    // so the store can be synced and let go for the next load to open it.
                    task.shared.close_store(&task.plan);
                    {
                        let mut stats = task.stats.lock().unwrap_or_else(|e| e.into_inner());
                        while let Ok(done) = task.from_day.try_recv() {
                            stats.day.looked(done);
                        }
                        stats.writing = 0;
                        stats.day.sync(day::now(), true);
                    }
                    drop(task);
                    control.finish();
                    return;
                }
            } else {
                gate_since = None;
            }
        }
        let wait = match cut_done {
            true => Duration::from_millis(20),
            false => task
                .deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(20)),
        };
        match task.from_writer.recv_timeout(wait) {
            Ok(done) => task.written(done),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if let Some(writer) = task.writer.take() {
        let _ = writer.join();
    }
    while let Ok(done) = task.from_writer.try_recv() {
        task.written(done);
    }
    if !told && task.collect_dropped > 0 {
        task.tell_collect();
    }
    {
        let mut stats = task.stats.lock().unwrap_or_else(|e| e.into_inner());
        while let Ok(done) = task.from_day.try_recv() {
            stats.day.looked(done);
        }
    }
    task.shared.store().used_in_order(task.plan.iter().copied());
    task.shared.chores();
    {
        let mut stats = task.stats.lock().unwrap_or_else(|e| e.into_inner());
        stats.day.sync(day::now(), true);
    }
    drop(task);
    control.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stalled(dir: &Path) -> Arc<LateWriter> {
        let control = Arc::new(LateWriter {
            dir: dir.to_path_buf(),
            root: dir.to_path_buf(),
            state: Mutex::new(State { cut: false, done: false }),
            changed: Condvar::new(),
            thread: Mutex::new(None),
        });
        registry().push(control.clone());
        control
    }

    /// A reload waits at most five seconds after cutting a writer whose drive hangs.
    #[test]
    fn a_wait_after_a_cut_gives_up_after_five_seconds() {
        let _late = super::super::LATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ares-late-hung-{}", std::process::id()));
        let control = stalled(&dir);
        let (done, returned) = mpsc::channel();
        let waited_for = dir.clone();
        let waiter = thread::spawn(move || {
            LateWriters::wait_for_store(&waited_for, Duration::from_millis(10));
            let _ = done.send(());
        });
        if returned.recv_timeout(Duration::from_secs(30)).is_err() {
            control.finish();
            waiter.join().unwrap();
            panic!("the reload's wait after the cut went on without a bound");
        }
        waiter.join().unwrap();
        control.finish();
        let _ = active();
    }
}
