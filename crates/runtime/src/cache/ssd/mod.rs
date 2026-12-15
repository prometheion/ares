//! The level of the prefix cache that is on SSD.
//!
//! Pages and checkpoints of recurrent state are written to an
//! [`ares_store::PageStore`] under the names the index gives them, and a
//! prompt whose start is in none of the levels above but in the store has it
//! brought back before it starts. The cache decides what moves and when; the
//! bytes move in three places, none of which is a step:
//!
//! - between the devices and host memory in [`Executor::transfer`], which the
//!   conductor calls between steps ([`Cache::pump`]);
//! - from host memory to the drive on one writer thread;
//! - from the drive to host memory on a few reader threads.
//!
//! # What is written, and when
//!
//! Only what leaves RAM (`cache/ram.rs`), and everything worth writing when
//! the engine ends ([`Cache::drain`]). Nothing is written as it is computed:
//!
//! - **A page** when it leaves RAM, straight from its buffer there, if its
//!   text was long enough ([`SsdConfig::min_cells`]); RAM writes the coldest
//!   of what only it holds a little ahead when it is full, so that what comes
//!   from the devices finds room. A page that the store has is not written
//!   again: its name says what it holds.
//! - **A checkpoint** when it leaves RAM (or the index gives it up), if its
//!   text is worth writing, the shallow ones of a text that went on long
//!   enough too: copied out of its place into a buffer of its own first. One
//!   that later requests have left behind is written as well: a turn that is
//!   asked again, edited or forked resumes there (#90).
//! - **A tail** (a partly used page) with the state at its end, a prompt's
//!   anchor at the end of its last message or a request's end, as a page and
//!   its checkpoint are: a page record under the tail's name, one deeper than
//!   the page it hangs under, and the state beside it. A tail without its
//!   state is not written, and neither is a state whose save still waits for
//!   a record when the engine ends.
//!
//! The writer syncs the drive a second after it has nothing left to write,
//! and every ten seconds while records keep coming, so what was written is
//! durable shortly after.
//!
//! # A hit
//!
//! [`Cache::probe`] asks the store for the pages after the ones the index
//! (and RAM) have, and for a tail with its state they go on into when that
//! state lies deepest. A run of them is announced in the index under an owner of
//! its own, which holds the prompt back as a page that another sequence
//! computes would. The readers bring the pages into buffers of RAM and the
//! deepest checkpoint of the run into a buffer of its own; the cache gives
//! each page a page of the pool, the devices take the bytes, and the page
//! enters the index (and stays in RAM as a copy). The checkpoint goes into a
//! checkpoint place and is attached to its page before that page is
//! published. A checkpoint the index lost on a page or tail it still holds
//! comes back alone, into a place, and hangs on that page
//! ([`Cache::want_state`]). The prompt then starts as from any cached prefix: it restores
//! the checkpoint, replays the rows after it and computes the rest.
//!
//! # Failure
//!
//! The store is a cache. A record that cannot be written is dropped, a
//! record that cannot be read or fails its checksum ends its run (the prompt
//! computes from there), a full drive gives up old segments, and a directory
//! that is gone is made again. None of it reaches a request.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ares_state::{Chain, ChainHash, Owner, PageId, PagePool, PrefixMatch, Priority, Sequence};
use ares_store::{Aligned, Fingerprint, Kind, Located, PageStore, Part};

use super::ram::{Entry, Item};
use super::{Cache, Note, RESERVE, StateOut, deepest, keeps_form, run_of, run_pages};
use crate::exec::{Executor, HostBytes, Transfer, TransferKind, TransitPart};
use crate::model::Durable;

mod pump;

/// The longest tail under `prior` with the state at its end that `rest`
/// starts with, of `store`, of those `wanted` takes: its name and its cells.
/// `next`, the full page that goes on from `prior` in the text, is no tail.
fn stored_tail(
    store: &PageStore,
    prior: ChainHash,
    next: Option<ChainHash>,
    rest: &[u64],
    wanted: impl Fn(ChainHash) -> bool,
) -> Option<(ChainHash, usize)> {
    let tails: Vec<ChainHash> = store
        .children(prior)
        .filter(|hash| Some(*hash) != next && store.contains(Kind::State, *hash) && wanted(*hash))
        .collect();
    if tails.is_empty() {
        return None;
    }
    prior
        .extensions(rest)
        .enumerate()
        .filter(|(_, hash)| tails.contains(hash))
        .last()
        .map(|(cells, hash)| (hash, cells + 1))
}

/// Checkpoints in transit at once.
const STATE_BUFFERS: usize = 3;

/// The most runs whose import was cut that the level remembers ([`Ssd::cut`]).
const CUT_RUNS: usize = 64;

/// [`SsdConfig::patience`] unless the config says another.
const PATIENCE: Duration = Duration::from_millis(250);
/// Threads that read from the drive.
const READERS: usize = 4;
/// Pages read from the drive that wait for their way to the devices, at
/// most: half the floor of pages in RAM, so that the other half is there for
/// pages that leave the devices to make room for them.
const READ_AHEAD: usize = RESERVE as usize / 2;
/// How long the level waits for a store that is locked before it serves
/// without it: the engine before this one may hold it a moment longer, and a
/// process forked from this one holds its lock until it runs its program.
const LOCKED_PATIENCE: Duration = Duration::from_secs(1);
/// How long an engine that ends waits for the writer at most.
const DRAIN_LIMIT: Duration = Duration::from_secs(120);

/// Where the level on SSD lies and how large it may get.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsdConfig {
    /// The directory. Stores of several models and settings share it; each
    /// has a directory of its own in it, named by its fingerprint.
    pub dir: PathBuf,
    /// The most bytes everything in the directory may take.
    pub max_bytes: u64,
    /// The size of a segment file, the unit in which space is reclaimed.
    pub segment_bytes: u64,
    /// The settled cells a sequence must hold before anything of it is
    /// written.
    pub min_cells: u32,
    /// How long the step loop waits for the writer to give a buffer back, for a checkpoint that
    /// must leave its place now or a page that would be lost otherwise, before it gives that up
    /// ([`SsdConfig::new`]: a quarter of a second). A drive that keeps up never makes it wait;
    /// the tests of the level, which count what was written, give it a time that a loaded
    /// machine does not exhaust.
    pub patience: Duration,
    /// The most bytes the level writes in a day (any 24 hours), `--cache-write-budget`:
    /// once they are written, it keeps only what RAM holds until the oldest of them is a day
    /// old, and reads on as before. `None`: no limit.
    pub write_budget: Option<u64>,
    /// Takes the level's lines for the log: what it wrote in each hour, and when the write
    /// budget is spent and free again. `None`: they are not told.
    pub log: Option<SsdLog>,
}

/// Where the level on SSD tells its lines ([`SsdConfig::log`]); `true` with a line that is a
/// warning.
#[derive(Clone)]
pub struct SsdLog(pub Arc<dyn Fn(bool, String) + Send + Sync>);

impl std::fmt::Debug for SsdLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SsdLog")
    }
}

impl PartialEq for SsdLog {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for SsdLog {}

impl SsdConfig {
    /// The most host memory the level on SSD takes for checkpoints in
    /// transit, for a model that is `durable`: ordinary memory, not
    /// page-locked, allocated as the buffers first come into use and kept.
    /// It is not in the books of the page-locked RAM
    /// ([`crate::PinnedRam`]); who sets the engine's RAM limit counts it
    /// next to them. Pages pass through buffers of the prompt cache in RAM,
    /// which are in those books ([`SsdConfig::floor_pages`]).
    pub fn transit_ram(durable: &Durable) -> u64 {
        STATE_BUFFERS as u64 * durable.state_room()
    }

    /// The pages of page-locked RAM the prompt cache keeps whatever the
    /// machine has when it has a level on SSD, for a model that is
    /// `durable`: what state passes through on its way to the drive and
    /// back. Beside them the cache keeps one checkpoint place.
    pub fn floor_pages(durable: &Durable) -> u64 {
        RESERVE * durable.page_room()
    }

    /// The engine's own numbers for a store in `dir` of at most `max_bytes`.
    pub fn new(dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            dir: dir.into(),
            max_bytes,
            segment_bytes: ares_store::Config::default().segment_bytes,
            min_cells: 2048,
            patience: PATIENCE,
            write_budget: None,
            log: None,
        }
    }
}

/// The bytes written in each hour of the last day, for the write budget and the log: an hour
/// is a bucket, the newest last.
#[derive(Debug)]
pub(super) struct WrittenDay {
    hours: VecDeque<u64>,
    /// When the newest hour began.
    hour: Instant,
    /// The hours the log has been told of ([`WrittenDay::ended_hour`]).
    told: Instant,
}

impl WrittenDay {
    const HOUR: Duration = Duration::from_secs(3600);

    fn new(now: Instant) -> Self {
        Self { hours: VecDeque::from([0]), hour: now, told: now }
    }

    /// The bytes of the hour that ended last and of the day up to its end, once for each hour
    /// that ended with something written: the log's line of what the drive took.
    pub(super) fn ended_hour(&mut self, now: Instant) -> Option<(u64, u64)> {
        self.roll(now);
        if self.told == self.hour {
            return None;
        }
        self.told = self.hour;
        let len = self.hours.len();
        let last = *self.hours.get(len.checked_sub(2)?)?;
        let day: u64 = self.hours.iter().take(len - 1).sum();
        (last > 0).then_some((last, day))
    }

    /// Moves on to the hour `now` lies in, forgetting what is more than a day old.
    fn roll(&mut self, now: Instant) {
        while now.duration_since(self.hour) >= Self::HOUR {
            self.hour += Self::HOUR;
            self.hours.push_back(0);
            if self.hours.len() > 24 {
                self.hours.pop_front();
            }
        }
    }

    fn add(&mut self, bytes: u64, now: Instant) {
        self.roll(now);
        *self.hours.back_mut().expect("never empty") += bytes;
    }

    /// The bytes written in the last 24 hours, and in the hour that runs.
    fn sums(&mut self, now: Instant) -> (u64, u64) {
        self.roll(now);
        (self.hours.iter().sum(), *self.hours.back().expect("never empty"))
    }
}

/// What the level on SSD has done since the engine started, and what it
/// holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SsdCounters {
    /// The level is in use.
    pub enabled: bool,
    pub pages_written: u64,
    pub states_written: u64,
    /// Bytes of records written, with their headers and padding.
    pub bytes_written: u64,
    /// Nanoseconds the writer thread spent writing and syncing.
    pub write_ns: u64,
    /// Records that could not be written.
    pub write_errors: u64,
    pub pages_read: u64,
    pub states_read: u64,
    pub bytes_read: u64,
    /// Nanoseconds the reader threads spent reading and checking, summed.
    pub read_ns: u64,
    /// Runs of pages brought back from the drive, and the ones that ended
    /// early.
    pub imports: u64,
    pub imports_cut: u64,
    /// Checkpoints that were due and were not written: none could be in
    /// transit (the writer held every buffer), or the checkpoint was given
    /// up before the record with its save had run, so that its place never
    /// held it.
    pub states_skipped: u64,
    /// What the store holds now.
    pub store_pages: u64,
    pub store_states: u64,
    pub store_bytes: u64,
    /// Checkpoints the writer held back while a prompt waited or was
    /// computed (`Cache::hold_writes`).
    pub states_held: u64,
    /// Checkpoints a prompt got back from the buffer they were written from
    /// or wait in unwritten, without a read (`Cache::written`).
    pub states_kept: u64,
    /// Host memory the buffers of checkpoints in transit take.
    pub transit_bytes: u64,
    /// Pages and checkpoints that are being written.
    pub pending: u64,
    /// Bytes written in the last 24 hours and in the hour that runs.
    pub bytes_written_day: u64,
    pub bytes_written_hour: u64,
    /// The write budget of a day ([`SsdConfig::write_budget`], 0: none), and the records not
    /// written because it was spent.
    pub write_budget: u64,
    pub writes_over_budget: u64,
}

struct Shared {
    store: Mutex<PageStore>,
    root: PathBuf,
    fingerprint: Fingerprint,
    config: ares_store::Config,
    /// Nanoseconds the writer spent in syncs.
    sync_ns: AtomicU64,
    /// Checkpoints wait with the writer: a prompt waits or is computed
    /// ([`Cache::hold_writes`]).
    ///
    /// [`Cache::hold_writes`]: super::Cache::hold_writes
    hold: AtomicBool,
    /// Checkpoints the writer held back.
    held: AtomicU64,
}

impl Shared {
    fn store(&self) -> MutexGuard<'_, PageStore> {
        self.store.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Writes one record. Returns the bytes it takes on the drive, 0 when the
    /// store had it already.
    fn write(
        &self,
        kind: Kind,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
        parts: &[TransitPart],
    ) -> ares_store::Result<u64> {
        let lens: Vec<u32> = parts.iter().map(|part| part.len as u32).collect();
        let io: Vec<Part<'_>> =
            parts.iter().map(|p| Part { buf: &p.mem, len: p.len, tag: p.tag }).collect();
        let mut attempt = 0;
        loop {
            attempt += 1;
            // The store is locked to reserve the record's place and to make
            // it known, not while its bytes are written.
            let mut store = self.store();
            let begun = store.begin(kind, hash, parent, depth, &lens);
            drop(store);
            let written = begun.and_then(|begun| {
                let Some(mut pending) = begun else { return Ok(0) };
                pending.write(&io)?;
                Ok(self.store().commit(pending).unwrap_or(0))
            });
            match written {
                Err(error) if attempt == 1 && self.recover(&error) => {}
                other => return other,
            }
        }
    }

    /// Whether something was done about `error` that makes another try worth
    /// it: room on a full drive, a new directory for one that is gone.
    fn recover(&self, error: &ares_store::Error) -> bool {
        let ares_store::Error::Io { source, .. } = error else { return false };
        match source.raw_os_error() {
            Some(libc::ENOSPC) | Some(libc::EDQUOT) => {
                self.store().make_room(self.config.segment_bytes) > 0
            }
            Some(libc::ENOENT) => self.reopen(),
            _ => false,
        }
    }

    /// Opens the store anew, in a new directory when the old one is gone.
    fn reopen(&self) -> bool {
        match PageStore::open(&self.root, self.fingerprint, self.config) {
            Ok(fresh) => {
                *self.store() = fresh;
                true
            }
            Err(_) => false,
        }
    }

    /// Lets what was written go through to the drive. A store whose
    /// directory has vanished since is opened anew: what it wrote since then
    /// is lost, and what it writes from now on is not.
    fn sync(&self) {
        let mut store = self.store();
        let flush = store.flush();
        drop(store);
        let _ = flush.sync();
        if !self.root.join(self.fingerprint.hex()).exists() {
            self.reopen();
        }
    }
}

struct WriteJob {
    kind: Kind,
    hash: ChainHash,
    parent: ChainHash,
    depth: u32,
    parts: Vec<TransitPart>,
}

struct WriteDone {
    kind: Kind,
    hash: ChainHash,
    parts: Vec<TransitPart>,
    /// The bytes written, or `None` when the record could not be.
    bytes: Option<u64>,
    ns: u64,
    /// The record was not handed to the writer: the day's write budget is spent.
    over_budget: bool,
}

/// How long the writer waits for the next record before it syncs what it
/// wrote, and the longest that a written record waits for a sync while more
/// keep coming. A sync of a segment took 0.1 to 1 s on the drive this was
/// measured on (btrfs, busy), in which the writer writes nothing; a sync
/// after every record or every half second kept it from the drive's rate.
const SYNC_IDLE: Duration = Duration::from_secs(1);
const SYNC_EVERY: Duration = Duration::from_secs(10);

/// How often the writer looks whether the checkpoints it holds back may go.
const HOLD_LOOK: Duration = Duration::from_millis(5);

fn writer(shared: Arc<Shared>, jobs: Receiver<WriteJob>, done: Sender<WriteDone>) {
    // When the oldest record that no sync has covered was written.
    let mut unsynced: Option<Instant> = None;
    // Checkpoints held back while a prompt waits or is computed, oldest
    // first. Pages are not: RAM waits for their buffers to make room.
    let mut held: VecDeque<WriteJob> = VecDeque::new();
    loop {
        if !held.is_empty() && !shared.hold.load(Ordering::Acquire) {
            let job = held.pop_front().expect("checked above");
            if !write_one(&shared, job, &mut unsynced, &done) {
                break;
            }
            continue;
        }
        // What was written goes through to the drive when nothing else comes
        // for a moment, and every few seconds while records keep coming.
        let job = match unsynced {
            _ if !held.is_empty() => jobs.recv_timeout(HOLD_LOOK),
            None => jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(since) if since.elapsed() >= SYNC_EVERY => Err(RecvTimeoutError::Timeout),
            Some(_) => jobs.recv_timeout(SYNC_IDLE),
        };
        let job = match job {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) if !held.is_empty() => continue,
            Err(RecvTimeoutError::Timeout) => {
                let begun = Instant::now();
                shared.sync();
                unsynced = None;
                shared.sync_ns.fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                // The level closes: what was held back is written now.
                for job in held.drain(..) {
                    write_one(&shared, job, &mut unsynced, &done);
                }
                break;
            }
        };
        // A checkpoint that comes as the hold ends goes behind those held back before it, which
        // the top of the loop writes first: the one that left last is written last, and the
        // buffer it was written from keeps it for a prompt that wants it back (`Cache::written`).
        // Until 2026-12-07 it was written at once, ahead of them, and such a prompt read it from
        // the drive.
        let hold = shared.hold.load(Ordering::Acquire);
        if job.kind == Kind::State && !hold && !held.is_empty() {
            held.push_back(job);
            continue;
        }
        if job.kind == Kind::State && hold {
            shared.held.fetch_add(1, Ordering::Relaxed);
            held.push_back(job);
            // When it holds every buffer, the oldest goes: a prompt that
            // gives up more checkpoints than it holds waits for the drive as
            // it waited before the hold, not for the end of the prompt.
            if held.len() < STATE_BUFFERS {
                continue;
            }
            let job = held.pop_front().expect("pushed above");
            if !write_one(&shared, job, &mut unsynced, &done) {
                break;
            }
            continue;
        }
        if !write_one(&shared, job, &mut unsynced, &done) {
            break;
        }
    }
    shared.sync();
}

/// Writes one record and hands its buffers back. `false` when nobody takes
/// them any more.
fn write_one(
    shared: &Shared,
    job: WriteJob,
    unsynced: &mut Option<Instant>,
    done: &Sender<WriteDone>,
) -> bool {
    let WriteJob { kind, hash, parent, depth, parts } = job;
    let begun = Instant::now();
    let bytes = shared.write(kind, hash, parent, depth, &parts).ok();
    *unsynced = unsynced.or(Some(begun));
    let ns = begun.elapsed().as_nanos() as u64;
    done.send(WriteDone { kind, hash, parts, bytes, ns, over_budget: false }).is_ok()
}

/// The index of a read that is a run's checkpoint and not one of its pages.
const STATE: usize = usize::MAX;

struct ReadJob {
    job: u64,
    index: usize,
    located: Located,
    parts: Vec<TransitPart>,
}

struct ReadDone {
    job: u64,
    index: usize,
    parts: Vec<TransitPart>,
    ok: bool,
    bytes: u64,
    ns: u64,
}

fn reader(jobs: Arc<Mutex<Receiver<ReadJob>>>, done: Sender<ReadDone>) {
    loop {
        let job = jobs.lock().unwrap_or_else(|e| e.into_inner()).recv();
        let Ok(ReadJob { job, index, located, mut parts }) = job else { break };
        let begun = Instant::now();
        let stored = located.parts();
        let mut ok = stored.len() == parts.len();
        let mut bytes = 0u64;
        for (i, (len, tag)) in stored.iter().enumerate().take(parts.len()) {
            let part = &mut parts[i];
            ok = ok
                && *len as usize <= part.mem.len()
                && located.read_part(i, &mut part.mem).is_ok();
            if !ok {
                break;
            }
            (part.len, part.tag) = (*len as usize, *tag);
            bytes += u64::from(*len);
        }
        if ok {
            let read: Vec<&[u8]> = parts.iter().map(|part| &part.mem[..part.len]).collect();
            ok = located.verify(&read);
        }
        let ns = begun.elapsed().as_nanos() as u64;
        if done.send(ReadDone { job, index, parts, ok, bytes, ns }).is_err() {
            break;
        }
    }
}

/// A run of pages on its way back from the drive.
struct Import {
    id: u64,
    /// Who the index says computes the pages.
    owner: Owner,
    /// Each page's name, the name it follows and its number in the chain.
    pages: Vec<(ChainHash, ChainHash, u32)>,
    /// The page at whose end the checkpoint to bring back lies.
    state: Option<usize>,
    /// The tokens of the run's last entry when it is a tail (a partly used
    /// page with the state at its end), which enters the index as one.
    tail: Option<Vec<u64>>,
    state_parts: Option<Vec<TransitPart>>,
    state_asked: bool,
    /// Pages the readers were asked for, reads that have not come back, and
    /// pages that are in the index.
    asked: usize,
    outstanding: usize,
    done: usize,
    ready: BTreeMap<usize, Vec<TransitPart>>,
    /// Holds the run's pages until it is whole, so that making room for its
    /// later pages does not take its earlier ones.
    held: Sequence,
    failed: bool,
    /// Only the checkpoint comes back: its page or tail is in the index
    /// already, which lost the checkpoint it had there ([`Cache::want_state`]).
    alone: bool,
}

impl Import {
    fn over(&self) -> bool {
        self.failed || self.done == self.pages.len()
    }
}

pub(crate) struct Ssd {
    shared: Arc<Shared>,
    durable: Durable,
    min_cells: u64,
    patience: Duration,
    /// The model resumes only from a checkpoint.
    recurrent: bool,
    pub(super) free_states: Vec<Vec<TransitPart>>,
    made_states: usize,
    /// The checkpoint written last, still in the buffer it was written
    /// from, until a buffer is wanted: a prompt that wants it back gets it
    /// without a read ([`Cache::written`]).
    ///
    /// [`Cache::written`]: super::Cache::written
    pub(super) kept: Option<(ChainHash, Vec<TransitPart>)>,
    /// A checkpoint the index gave up whose text is not worth writing yet
    /// (name, parent, number), unwritten in a buffer that was spare, until a
    /// buffer is wanted ([`Cache::write_parked`]).
    ///
    /// [`Cache::write_parked`]: super::Cache::write_parked
    parked: Option<(ChainHash, ChainHash, u32, Vec<TransitPart>)>,
    /// What is with the writer or on its way there.
    pub(super) queued: HashSet<(Kind, ChainHash)>,
    to_writer: Option<Sender<WriteJob>>,
    from_writer: Receiver<WriteDone>,
    /// The writer's way back, for a record the budget keeps from it: it comes back as one the
    /// writer could not write.
    back: Sender<WriteDone>,
    writer: Option<JoinHandle<()>>,
    pub(super) writing: usize,
    /// What was written in the last day, and the most a day may take.
    pub(super) day: WrittenDay,
    budget: Option<u64>,
    pub(super) log: Option<SsdLog>,
    /// The budget was spent when the pump last looked ([`Ssd::spent`]).
    pub(super) over_budget: bool,
    to_readers: Option<Sender<ReadJob>>,
    from_readers: Receiver<ReadDone>,
    readers: Vec<JoinHandle<()>>,
    jobs: VecDeque<Import>,
    next_job: u64,
    /// The last pages of runs whose import was cut (no place for the run's
    /// checkpoint, no page of the pool, a read that failed): the next look
    /// for such a run does not ask the drive for it again, and the prompt
    /// goes on with what the cache has ([`Ssd::want`]).
    cut: HashSet<ChainHash>,
    /// The pages of the runs that ended in this pump, held until the trim
    /// after it is done ([`Cache::release_landed`]).
    ///
    /// [`Cache::release_landed`]: super::Cache::release_landed
    landed: Vec<Sequence>,
    pub(super) counters: SsdCounters,
}

impl std::fmt::Debug for Ssd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ssd").field("root", &self.shared.root).finish_non_exhaustive()
    }
}

fn spawn<T: Send + 'static>(
    name: &str,
    body: impl FnOnce() -> T + Send + 'static,
) -> Result<JoinHandle<T>, String> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(body)
        .map_err(|e| format!("cannot start the thread {name}: {e}"))
}

impl Cache {
    /// The deepest checkpoint the drive keeps at the end of a page or of the
    /// tail of `found` that the index holds without one, when it lies at
    /// least a page deeper than where a prompt of `prompt_len` cells resumes
    /// now: it comes back alone, into a place, and hangs on its page there.
    /// The prompt waits for it as for a run (`Some`: the page or tail and who
    /// brings it), and a look while it comes waits for the same one.
    ///
    /// The index gives checkpoints up before their pages, and a conversation
    /// whose pages stayed on the devices found nothing on the drive: until
    /// 2026-11-29 a prompt asked the drive only for the pages after the
    /// index's, so the agent turns of the Strata comparison asked again
    /// replayed every cached row while the drive had their checkpoints (#90).
    pub(super) fn want_state(
        &mut self,
        found: &PrefixMatch,
        prompt_len: u64,
    ) -> Option<(ChainHash, Owner)> {
        let per_page = u64::from(self.cells_per_page);
        let resume = self.policy.resume(found, prompt_len);
        let from = if resume.restore.is_some() { resume.replay.start } else { 0 };
        // A tail the prompt shares whole, then the pages from the deepest up.
        let tail = found.tail.filter(|tail| tail.checkpoint.is_none()).and_then(|tail| {
            let (prior, depth, cells) = self.index.tail(tail.hash)?;
            (cells == tail.cells as usize).then_some((
                tail.hash,
                prior,
                depth + 1,
                resume.cached_cells,
            ))
        });
        let pages = (found.hashes.iter().zip(&found.checkpoints).enumerate().rev())
            .filter(|(_, (_, checkpoint))| checkpoint.is_none())
            .filter_map(|(i, (hash, _))| {
                let (_, parent, depth) = self.index.page(*hash)?;
                Some((*hash, parent, depth, (i as u64 + 1) * per_page))
            });
        let wanted: Vec<(ChainHash, ChainHash, u32, u64)> =
            tail.into_iter().chain(pages).take_while(|(.., at)| *at >= from + per_page).collect();
        // One that is on its way to the drive is waited for.
        let names: Vec<ChainHash> = wanted.iter().map(|(hash, ..)| *hash).collect();
        self.await_states(&names);
        let owner = self.import_owner();
        let index = &self.index;
        let ssd = self.ssd.as_mut()?;
        // What came back alone and is in the index now may come again later.
        ssd.cut.retain(|hash| index.checkpoint(*hash).is_none());
        let (hash, parent, depth, _) = {
            let store = ssd.shared.store();
            wanted
                .into_iter()
                .find(|(hash, ..)| ssd.keeps(*hash) || store.contains(Kind::State, *hash))?
        };
        ssd.want_alone(hash, parent, depth, owner)
    }
}

impl Ssd {
    /// The fingerprint of the store of a model that is `durable`, with pages
    /// of `cells_per_page` cells.
    pub(super) fn fingerprint(durable: &Durable, cells_per_page: u32) -> Fingerprint {
        let sizes: Vec<u8> = durable
            .page_bytes
            .iter()
            .chain(&durable.state_bytes)
            .flat_map(|bytes| bytes.to_le_bytes())
            .collect();
        Fingerprint::new(&[
            b"ares state 1",
            &durable.fingerprint,
            &cells_per_page.to_le_bytes(),
            &(durable.page_bytes.len() as u32).to_le_bytes(),
            &sizes,
        ])
    }

    /// Opens the store and starts the threads. `Err` says why the level is
    /// not in use; the cache works without it.
    pub(crate) fn open(
        config: &SsdConfig,
        durable: &Durable,
        cells_per_page: u32,
        recurrent: bool,
    ) -> Result<Self, String> {
        let fingerprint = Self::fingerprint(durable, cells_per_page);
        let limits =
            ares_store::Config { max_bytes: config.max_bytes, segment_bytes: config.segment_bytes };
        std::fs::create_dir_all(&config.dir)
            .map_err(|e| format!("{}: {e}", config.dir.display()))?;
        let begun = Instant::now();
        let store = loop {
            match PageStore::open(&config.dir, fingerprint, limits) {
                Err(ares_store::Error::Locked { .. }) if begun.elapsed() < LOCKED_PATIENCE => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                other => break other.map_err(|e| e.to_string())?,
            }
        };
        let shared = Arc::new(Shared {
            store: Mutex::new(store),
            root: config.dir.clone(),
            fingerprint,
            config: limits,
            sync_ns: AtomicU64::new(0),
            hold: AtomicBool::new(false),
            held: AtomicU64::new(0),
        });
        let (to_writer, writer_jobs) = mpsc::channel();
        let (writer_done, from_writer) = mpsc::channel();
        let back = writer_done.clone();
        let writer = {
            let shared = shared.clone();
            spawn("ares-cache-write", move || writer(shared, writer_jobs, writer_done))?
        };
        let (to_readers, reader_jobs) = mpsc::channel();
        let (reader_done, from_readers) = mpsc::channel();
        let reader_jobs = Arc::new(Mutex::new(reader_jobs));
        let mut readers = Vec::new();
        for i in 0..READERS {
            let (jobs, done) = (reader_jobs.clone(), reader_done.clone());
            readers.push(spawn(&format!("ares-cache-read-{i}"), move || reader(jobs, done))?);
        }
        Ok(Self {
            shared,
            durable: durable.clone(),
            min_cells: u64::from(config.min_cells),
            patience: config.patience,
            recurrent,
            free_states: Vec::new(),
            made_states: 0,
            kept: None,
            parked: None,
            queued: HashSet::new(),
            to_writer: Some(to_writer),
            from_writer,
            back,
            writer: Some(writer),
            writing: 0,
            day: WrittenDay::new(Instant::now()),
            budget: config.write_budget,
            log: config.log.clone(),
            over_budget: false,
            to_readers: Some(to_readers),
            from_readers,
            readers,
            jobs: VecDeque::new(),
            next_job: 0,
            cut: HashSet::new(),
            landed: Vec::new(),
            counters: SsdCounters { enabled: true, ..SsdCounters::default() },
        })
    }

    /// The settled cells a text must hold before anything of it is written.
    pub(super) fn min_cells(&self) -> u64 {
        self.min_cells
    }

    /// How long to wait for the writer ([`SsdConfig::patience`]).
    pub(super) fn patience(&self) -> Duration {
        self.patience
    }

    /// What the level has done and holds.
    pub(crate) fn counters(&mut self) -> SsdCounters {
        let (day, hour) = self.day.sums(Instant::now());
        let store = self.shared.store();
        SsdCounters {
            bytes_written_day: day,
            bytes_written_hour: hour,
            write_budget: self.budget.unwrap_or(0),
            store_pages: store.len() as u64,
            store_states: store.states() as u64,
            store_bytes: store.bytes(),
            write_ns: self.counters.write_ns + self.shared.sync_ns.load(Ordering::Relaxed),
            states_held: self.shared.held.load(Ordering::Relaxed),
            transit_bytes: self.made_states as u64 * self.durable.state_room(),
            pending: self.writing as u64,
            ..self.counters
        }
    }

    /// Whether anything is on its way: the conductor does not sleep for long
    /// while it is.
    fn busy(&self) -> bool {
        self.writing > 0 || !self.jobs.is_empty()
    }

    /// Whether the store has a record of `kind` under `hash`, written.
    pub(super) fn stored(&self, kind: Kind, hash: ChainHash) -> bool {
        self.shared.store().contains(kind, hash)
    }

    /// The store has the record, or it is on its way there.
    pub(super) fn has_or_queued(&self, kind: Kind, hash: ChainHash) -> bool {
        self.queued.contains(&(kind, hash)) || self.shared.store().contains(kind, hash)
    }

    /// A record is on its way to the writer.
    pub(super) fn queue(&mut self, kind: Kind, hash: ChainHash) {
        self.queued.insert((kind, hash));
    }

    /// It is not, after all.
    pub(super) fn unqueue(&mut self, kind: Kind, hash: ChainHash) {
        self.queued.remove(&(kind, hash));
    }

    /// The store has the pages `names` from the first on, and a checkpoint
    /// at the end of one of them: a run of them would be brought back.
    pub(super) fn reaches_state(&self, names: &[ChainHash]) -> bool {
        let store = self.shared.store();
        names
            .iter()
            .take_while(|hash| store.contains(Kind::Page, **hash))
            .any(|hash| store.contains(Kind::State, *hash))
    }

    /// The store has a tail with the state at its end under `prior` that
    /// `rest` goes on with (`next`, the full page of the text after `prior`,
    /// is none): a run that ends at `prior` goes on from the drive.
    pub(super) fn has_tail(&self, prior: ChainHash, next: Option<ChainHash>, rest: &[u64]) -> bool {
        stored_tail(&self.shared.store(), prior, next, rest, |_| true).is_some()
    }

    /// Hands a record whose bytes are in `parts` to the writer. Its parts
    /// come back when it is written ([`Cache::collect`]).
    pub(super) fn write(
        &mut self,
        kind: Kind,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
        parts: Vec<TransitPart>,
    ) {
        self.queued.insert((kind, hash));
        // The day's budget is spent: the record comes back as one the writer could not write,
        // so that its buffer goes where a failed write's goes and it is not tried again.
        if self.spent() {
            let done = WriteDone { kind, hash, parts, bytes: None, ns: 0, over_budget: true };
            if self.back.send(done).is_ok() {
                self.writing += 1;
            }
            return;
        }
        let job = WriteJob { kind, hash, parent, depth, parts };
        match &self.to_writer {
            Some(writer) => match writer.send(job) {
                Ok(()) => self.writing += 1,
                Err(back) => self.refused(back.0),
            },
            None => self.refused(job),
        }
    }

    /// Tells the log `line`, a warning when `warn`.
    pub(super) fn tell(&self, warn: bool, line: String) {
        if let Some(log) = &self.log {
            (log.0)(warn, line);
        }
    }

    /// The most the level writes in a day, if it has a limit.
    pub(super) fn budget(&self) -> Option<u64> {
        self.budget
    }

    /// The day's write budget is spent ([`SsdConfig::write_budget`]): nothing more is written
    /// until the oldest of what was written is a day old.
    pub(super) fn spent(&mut self) -> bool {
        let budget = self.budget;
        budget.is_some_and(|budget| self.day.sums(Instant::now()).0 >= budget)
    }

    /// The writer is gone: a record that was for it is not written.
    fn refused(&mut self, job: WriteJob) {
        self.queued.remove(&(job.kind, job.hash));
        self.counters.write_errors += 1;
        if job.kind == Kind::State {
            self.free_states.push(job.parts);
        }
    }

    /// The buffers for checkpoints in transit that are free or can still be
    /// made, without waiting for the writer.
    pub(super) fn spare_state_buffers(&self) -> usize {
        self.free_states.len()
            + STATE_BUFFERS.saturating_sub(self.made_states)
            + usize::from(self.kept.is_some())
            + usize::from(self.parked.is_some())
    }

    /// A checkpoint that is not due on the drive waits in `parts`
    /// ([`Ssd::parked`]), in place of the one that waited.
    pub(super) fn park(
        &mut self,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
        parts: Vec<TransitPart>,
    ) {
        let old = self.parked.replace((hash, parent, depth, parts));
        self.free_states.extend(old.map(|(.., parts)| parts));
    }

    /// The checkpoint that waits unwritten: its name, parent and number.
    pub(super) fn parked(&self) -> Option<(ChainHash, ChainHash, u32)> {
        self.parked.as_ref().map(|(hash, parent, depth, _)| (*hash, *parent, *depth))
    }

    /// The buffer of the checkpoint that waits unwritten.
    pub(super) fn take_parked(&mut self) -> Option<Vec<TransitPart>> {
        self.parked.take().map(|(.., parts)| parts)
    }

    /// A buffer for a checkpoint to wait in, without waiting: a free one, a
    /// new one, or the one of the checkpoint that waits now. Never the
    /// buffer of one that is with the writer or was written last.
    pub(super) fn park_buffer(&mut self) -> Option<Vec<TransitPart>> {
        if self.free_states.is_empty() && self.made_states >= STATE_BUFFERS {
            return self.take_parked();
        }
        self.state_buffer()
    }

    /// Whether the writer holds checkpoints back ([`Ssd::hold`]).
    pub(super) fn holding(&self) -> bool {
        self.shared.hold.load(Ordering::Acquire)
    }

    /// The writer holds checkpoints back (`true`) or writes them.
    pub(super) fn hold(&self, hold: bool) {
        self.shared.hold.store(hold, Ordering::Release);
    }

    /// The checkpoint `hash` from the buffer it was written from, when it is
    /// the one written last and no buffer was wanted since, or from the one
    /// it waits in unwritten.
    pub(super) fn take_kept(&mut self, hash: ChainHash) -> Option<Vec<TransitPart>> {
        let kept = self.kept.take_if(|(kept, _)| *kept == hash).map(|(_, parts)| parts);
        let parts = kept.or_else(|| {
            self.parked.take_if(|(parked, ..)| *parked == hash).map(|(.., parts)| parts)
        })?;
        self.counters.states_kept += 1;
        Some(parts)
    }

    /// Whether a buffer holds `hash`: the checkpoint written last, or the one
    /// that waits unwritten.
    pub(super) fn keeps(&self, hash: ChainHash) -> bool {
        self.kept.as_ref().is_some_and(|(kept, _)| *kept == hash)
            || self.parked.as_ref().is_some_and(|(parked, ..)| *parked == hash)
    }

    /// A buffer for a checkpoint in transit, without waiting: the one the
    /// checkpoint written last stays in goes last.
    fn state_buffer(&mut self) -> Option<Vec<TransitPart>> {
        let made = self.free_states.pop().or_else(|| {
            (self.made_states < STATE_BUFFERS).then(|| {
                self.made_states += 1;
                self.durable
                    .state_bytes
                    .iter()
                    .map(|bytes| TransitPart {
                        mem: HostBytes::Transit(Aligned::new(*bytes as usize)),
                        len: 0,
                        tag: 0,
                    })
                    .collect()
            })
        });
        made.or_else(|| self.take_parked()).or_else(|| self.kept.take().map(|(_, parts)| parts))
    }

    /// Looks for the pages of a prompt of `looked` tokens (its last one is
    /// computed) after the `have` the index has, among the `total` full pages
    /// the prompt may take from a cache, with `cells` cells a page. Starts
    /// bringing a run of them back for `owner` and returns its first page,
    /// which the index then says is being computed.
    ///
    /// For a model with recurrent state the run ends at its deepest
    /// checkpoint in the store: the pages after it would be replayed row by
    /// row, which takes as long as computing them, and without a checkpoint
    /// nothing is brought back. The deepest may be the state at the end of a
    /// tail the prompt goes on from (an anchor at the end of a message, a
    /// request's end), deeper than `beyond`, where the cache can resume
    /// already: the run is then the pages before it and the tail.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn want(
        &mut self,
        index: &mut ares_state::PrefixIndex,
        chain: &Chain,
        looked: &[u64],
        cells: u64,
        have: usize,
        total: usize,
        beyond: u64,
        owner: Owner,
    ) -> Option<(ChainHash, Owner)> {
        let names = chain.hashes().get(have..total)?;
        let (run, state, tail) = {
            let store = self.shared.store();
            let run = run_of(index, names, |hash| store.contains(Kind::Page, hash));
            let state = deepest(names, run, |hash| store.contains(Kind::State, hash));
            let floor = state.map_or(0, |state| (have + state + 1) as u64 * cells).max(beyond);
            let tail = (0..=run).rev().filter(|_| self.recurrent).find_map(|j| {
                let at = (have + j) as u64 * cells;
                if at + cells <= floor {
                    return None;
                }
                let rest = looked.get(at as usize..)?;
                let rest = &rest[..rest.len().min(cells as usize - 1)];
                let next = chain.hashes().get(have + j).copied();
                // One the index holds is the cache's already (`beyond`).
                let new = |hash: ChainHash| !index.holds(hash);
                let (hash, n) = stored_tail(&store, chain.before(have + j), next, rest, new)?;
                (at + n as u64 > floor).then_some((j, hash, n))
            });
            (run, state, tail)
        };
        // A tail a run brings back already: the prompt waits for it.
        if let Some((_, hash, _)) = tail
            && let ares_state::PageState::Computing(by) = index.state(hash)
        {
            return Some((hash, by));
        }
        let (run, state) = match (self.recurrent, tail, state) {
            (true, Some((j, ..)), _) => (j, Some(j)),
            (true, None, Some(state)) => (state + 1, Some(state)),
            (true, None, None) => return None,
            (false, ..) => (run, None),
        };
        let mut pages = run_pages(chain, have, run);
        let mut announced = names[..run].to_vec();
        let tail = tail.map(|(_, hash, n)| {
            let at = (have + run) * cells as usize;
            pages.push((hash, chain.before(have + run), (have + run) as u32));
            announced.push(hash);
            looked[at..at + n].to_vec()
        });
        let first = *announced.first()?;
        // A run whose import was cut is not asked for again by the next look
        // for it: a prompt that waited for it starts with what the cache has,
        // and does not wait for the same import again and again (#98).
        if announced.last().is_some_and(|last| self.cut.remove(last)) {
            return None;
        }
        self.jobs.push_back(Import {
            id: self.next_job,
            owner,
            pages,
            state,
            tail,
            state_parts: None,
            state_asked: false,
            asked: 0,
            outstanding: 0,
            done: 0,
            ready: BTreeMap::new(),
            held: Sequence::new(),
            failed: false,
            alone: false,
        });
        self.next_job += 1;
        self.counters.imports += 1;
        index.announce(owner, &announced);
        Some((first, owner))
    }

    /// The import of the checkpoint alone at the end of the index's page or
    /// tail `hash` (`parent` and `depth` as the store has them), for `owner`:
    /// `None` when one came back alone and the index lost it again before a
    /// prompt found it there, or when it was cut: the prompt goes on with
    /// what the cache has, and the drive does not read it again and again.
    fn want_alone(
        &mut self,
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
        owner: Owner,
    ) -> Option<(ChainHash, Owner)> {
        if let Some(job) = self.jobs.iter().find(|job| job.alone && job.pages[0].0 == hash) {
            return Some((hash, job.owner));
        }
        if self.cut.remove(&hash) {
            return None;
        }
        self.jobs.push_back(Import {
            id: self.next_job,
            owner,
            pages: vec![(hash, parent, depth)],
            state: Some(0),
            tail: None,
            state_parts: None,
            state_asked: false,
            asked: 1,
            outstanding: 0,
            done: 0,
            ready: BTreeMap::new(),
            held: Sequence::new(),
            failed: false,
            alone: true,
        });
        self.next_job += 1;
        self.counters.imports += 1;
        Some((hash, owner))
    }

    /// A run of `pages` (name, the name it follows, number in the chain) as if a prompt had asked
    /// for it, for tests that hand its pages in one by one. Returns the run's id.
    #[cfg(test)]
    pub(super) fn test_import(&mut self, pages: Vec<(ChainHash, ChainHash, u32)>) -> u64 {
        let id = self.next_job;
        self.jobs.push_back(Import {
            id,
            owner: Owner(u64::MAX - id),
            pages,
            state: None,
            tail: None,
            state_parts: None,
            state_asked: false,
            asked: 0,
            outstanding: 0,
            done: 0,
            ready: BTreeMap::new(),
            held: Sequence::new(),
            failed: false,
            alone: false,
        });
        self.next_job += 1;
        id
    }

    /// Whether the run `id` is over because a page of it did not come ([`Cache::page_in`]).
    #[cfg(test)]
    pub(super) fn test_failed(&self, id: u64) -> bool {
        self.jobs.iter().find(|job| job.id == id).is_some_and(|job| job.failed)
    }

    /// The import of the run that ends at `last` was cut ([`Ssd::want`]).
    /// Runs that nobody looks for again are forgotten as more are cut.
    pub(super) fn cut(&mut self, last: Option<ChainHash>) {
        let Some(last) = last else { return };
        if self.cut.len() >= CUT_RUNS {
            self.cut.clear();
        }
        self.cut.insert(last);
    }

    /// Stops the threads, after the writer has written what it was given.
    pub(crate) fn close(&mut self) {
        self.to_writer = None;
        self.to_readers = None;
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        for reader in self.readers.drain(..) {
            let _ = reader.join();
        }
    }
}

impl Drop for Ssd {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_day_of_writes_is_counted_by_the_hour_and_forgets_what_is_older() {
        let start = Instant::now();
        let at =
            |hours: u64, minutes: u64| start + Duration::from_secs(hours * 3600 + minutes * 60);
        let mut day = WrittenDay::new(start);
        day.add(100, at(0, 10));
        day.add(50, at(0, 59));
        assert_eq!(day.sums(at(0, 59)), (150, 150));
        assert_eq!(day.ended_hour(at(0, 59)), None, "the hour runs");
        day.add(7, at(1, 30));
        assert_eq!(day.sums(at(1, 30)), (157, 7));
        // The log hears of the hour that ended once.
        assert_eq!(day.ended_hour(at(1, 31)), Some((150, 150)));
        assert_eq!(day.ended_hour(at(1, 40)), None);
        // An hour with nothing written is not told.
        assert_eq!(day.ended_hour(at(3, 0)), None);
        // A day later the first hour is forgotten, the second not yet.
        assert_eq!(day.sums(at(24, 5)).0, 7);
        assert_eq!(day.sums(at(25, 5)).0, 0);
        // A long quiet time rolls over at most a day of hours.
        day.add(1, at(100, 0));
        assert_eq!(day.sums(at(100, 0)), (1, 1));
        assert!(day.hours.len() <= 24);
    }

    #[test]
    fn the_hourly_line_names_the_hour_the_day_and_the_whole() {
        let line = pump::written_line(3 << 30, 20 << 30, 100 << 30);
        assert!(line.contains("3.00 GiB to SSD in the last hour"), "{line}");
        assert!(line.contains("20.00 GiB in the last day"), "{line}");
        assert!(line.contains("100.00 GiB since the start"), "{line}");
    }
}
