//! The thread that makes Ares's own copies of a model ([`OwnCopy`]) while the model serves.
//!
//! It first compares the pieces a copy held before, where the record alone does not vouch for
//! them, and then copies what is missing, in the order the model uses it. Everything goes in
//! batches: read the model's file, write the copy, sync it, read it back from the drive, compare,
//! and only then may reads use it. While the model works it takes a share of its drive only
//! ([`CopierConfig::share`]), so the gain of a second drive is not paid for by the replies that are
//! written meanwhile. The copy's own drive is not bounded: without the copy it gives the model
//! nothing. But no read goes to it while it writes, as the read could wait for a slow drive's write.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ares_core::units::{GIB, KIB, MIB};

use crate::buffer::Buffer;
use crate::copies::ModelCopies;
use crate::error::{Error, Result};
use crate::expert::ExpertRange;
use crate::own::{BLOCK, Opened, OwnCopy, PIECE, Turn, sum};
use crate::reader::Activity;

/// What is written before it is synced, read back and counted. Less for the tests' small models.
const BATCH: usize = (if cfg!(test) { 4 * MIB } else { 16 * MIB }) as usize;
/// The most one read has, and how many are at a drive at once: what a read of the model that comes
/// meanwhile waits behind.
const RUN: usize = (512 * KIB) as usize;
const READS: usize = 4;
/// The most one write has: a drive takes long writes faster.
const WRITE: usize = (4 * MIB) as usize;
/// How long after its last read or step the model counts as working.
const QUIET: Duration = Duration::from_millis(250);
/// How long a write waits at most for the reads that are at the copy's drive.
const READS_LEFT: Duration = Duration::from_millis(200);
/// How often the order of what is left is asked for again, as the use of the experts moves.
const ORDER_LIFE: Duration = Duration::from_secs(20);
/// How often the record is written while pieces are added: what a crash costs at most.
const SAVE_EVERY: Duration = Duration::from_secs(5);
/// How long the end of the copying waits for the thread, from when it was asked to stop.
const LET_GO: Duration = Duration::from_millis(200);
/// How often a piece that reads back other than it was written is tried.
const TRIES: u8 = 3;

/// How the copies are made.
#[derive(Clone, Debug)]
pub struct CopierConfig {
    /// The share of the time of the model's drive that the copying may take while the model works.
    /// With Nano, which waits for its drive, half of it finished more turns than 15 % while the
    /// copy grew, and the 35B, which hardly reads, lost the same 2 to 5 % for a minute with both.
    pub share: f64,
    /// The bytes that stay free on a copy's drive; `None`: [`CopierConfig::margin_of`].
    pub margin: Option<u64>,
    #[cfg(test)]
    pub(crate) faults: Faults,
}

impl Default for CopierConfig {
    fn default() -> Self {
        Self {
            share: 0.25,
            margin: None,
            #[cfg(test)]
            faults: Faults::default(),
        }
    }
}

impl CopierConfig {
    /// The bytes that stay free on a filesystem of `size` bytes: a twentieth of it, and 10 GiB at
    /// least. Drives write slower the fuller they are, and others want room there too.
    pub fn margin_of(size: u64) -> u64 {
        (size / 20).max(10 * GIB)
    }
}

/// Faults of the drive and ends of the server, for the tests.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct Faults {
    /// Writes fail as on a full drive once this many bytes were written.
    pub full_after: Option<u64>,
    /// The thread ends as in a crash, without a further word to the record, once this many bytes
    /// were written, half of the last write among them.
    pub die_after: Option<u64>,
    /// A sync of the copy takes this long, and a write of its record.
    pub slow_sync: Option<Duration>,
    pub slow_save: Option<Duration>,
    /// The drive shows no free room until its filesystem was synced.
    pub unsettled: bool,
    /// The first byte of each such piece turns over on its way to the drive, this many times.
    pub wrong: Vec<(usize, u32)>,
}

/// What the copying has to say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyNews {
    /// It begins: what is to be copied and how much of it is there, how much of what the record
    /// has must be compared first, and the bytes that are free and that stay so.
    Begun {
        path: PathBuf,
        drive: String,
        wanted: u64,
        ready: u64,
        recorded: u64,
        free: u64,
        margin: u64,
    },
    /// What the record had was compared: the bytes that were right, and those that are copied
    /// again.
    Compared { path: PathBuf, right: u64, wrong: u64 },
    /// A tenth more is there.
    Progress { path: PathBuf, wanted: u64, ready: u64 },
    /// Everything is there, and the copying took this long in this load.
    Done { path: PathBuf, wanted: u64, took: Duration },
    /// Nothing more is copied there; what is there is used.
    Stopped { path: PathBuf, wanted: u64, ready: u64, why: String },
}

/// What the copier asks the model for.
pub struct CopyOrder {
    /// The ranges of the model's files in the order they are best copied. What it leaves out
    /// follows in the order of the files.
    pub ranges: Box<dyn FnMut() -> Vec<ExpertRange> + Send>,
    /// A number that grows while the model works, whether it reads its files or not.
    pub steps: Box<dyn Fn() -> u64 + Send>,
}

#[derive(Default)]
struct Stop {
    asked: AtomicBool,
    lock: Mutex<Option<Instant>>,
    bell: Condvar,
}

impl Stop {
    fn asked(&self) -> bool {
        self.asked.load(Ordering::Acquire)
    }

    /// Asks the copier to end; when it was first asked.
    fn ask(&self) -> Instant {
        let mut since = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.asked.store(true, Ordering::Release);
        self.bell.notify_all();
        *since.get_or_insert_with(Instant::now)
    }

    /// Sleeps for `time`, or until the copier is to end.
    fn sleep(&self, time: Duration) {
        let guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = self.bell.wait_timeout_while(guard, time, |since| since.is_none());
    }
}

impl std::fmt::Debug for CopyOrder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopyOrder").finish_non_exhaustive()
    }
}

/// The copying, which ends when this is dropped: the record is written then, and the next load
/// goes on from there. The drive may take seconds to answer, so the end waits for the thread a moment
/// only and then leaves it to itself: nothing of the model hangs on it, the copy is safe at every
/// moment, and a load of the same model takes the copy over from it.
pub struct Copier {
    /// Every copy of Ares's own that the model has, also those that are whole.
    copies: Vec<Arc<OwnCopy>>,
    stop: Arc<Stop>,
    thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for Copier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Copier").finish_non_exhaustive()
    }
}

impl Copier {
    /// Starts the thread for the own copies among `copies`, if anything is missing there; `None`
    /// where there are none.
    /// It keeps out of the way of `readers`, the readers of the model.
    pub fn start(
        copies: &ModelCopies,
        readers: Vec<Activity>,
        order: CopyOrder,
        config: CopierConfig,
        news: Box<dyn Fn(CopyNews) + Send>,
    ) -> Result<Option<Self>> {
        let all: Vec<Arc<OwnCopy>> = copies.own().map(|(_, copy)| copy).collect();
        if all.is_empty() {
            return Ok(None);
        }
        let stop = Arc::new(Stop::default());
        let own: Vec<_> = copies.own().filter(|(_, copy)| !copy.is_complete()).collect();
        if own.is_empty() {
            return Ok(Some(Self { copies: all, stop, thread: None }));
        }
        #[cfg(test)]
        for (_, copy) in &own {
            *copy.slow_save.lock().unwrap() = config.faults.slow_save.unwrap_or_default();
        }
        let work = Work {
            copies: own.into_iter().map(|(part, own)| Making::new(part, own)).collect(),
            models: HashMap::new(),
            buffer: Buffer::aligned(BATCH, BLOCK),
            back: Buffer::aligned(BATCH, BLOCK),
            pace: Pace { readers, seen: Vec::new(), busy: None, share: config.share },
            order,
            news,
            stop: Arc::clone(&stop),
            config,
            #[cfg(test)]
            written: 0,
        };
        let thread = std::thread::Builder::new()
            .name("ares-copy".into())
            .spawn(move || work.run())
            .map_err(Error::Thread)?;
        Ok(Some(Self { copies: all, stop, thread: Some(thread) }))
    }

    /// Asks the copying to end and does not wait for it: at the beginning of an unload.
    pub fn stop(&self) {
        self.stop.ask();
    }

    /// Whether the thread has ended: everything was copied, or nothing more can be.
    pub fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }
}

impl Drop for Copier {
    fn drop(&mut self) {
        let asked = self.stop.ask();
        // A copy of which a read failed since anybody looked: its record still vouches for it.
        let mut failed = std::mem::take(&mut self.copies);
        failed.retain(|copy| copy.is_to_be_noted());
        let note = move || failed.iter().for_each(|copy| drop(copy.save()));
        let noting = std::thread::Builder::new().name("ares-copy-note".into()).spawn(note);
        let noted = || noting.as_ref().map_or(true, JoinHandle::is_finished);
        while !(self.is_finished() && noted()) && asked.elapsed() < LET_GO {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Says when the model works, and what the copying may take then.
struct Pace {
    readers: Vec<Activity>,
    /// The chunks the readers had started and the steps the model had made when they were last
    /// looked at.
    seen: Vec<u64>,
    /// When the model was last seen to work.
    busy: Option<Instant>,
    share: f64,
}

impl Pace {
    fn is_busy(&mut self, steps: u64) -> bool {
        let reads = self.readers.iter().map(Activity::started);
        let now: Vec<u64> = reads.chain([steps]).collect();
        if self.readers.iter().any(Activity::is_waiting) || now != self.seen {
            // What was there at the first look is no work seen.
            if !self.seen.is_empty() {
                self.busy = Some(Instant::now());
            }
            self.seen = now;
        }
        self.busy.is_some_and(|at| at.elapsed() < QUIET)
    }
}

/// A copy that is being made.
struct Making {
    part: usize,
    own: Arc<OwnCopy>,
    stopped: bool,
    /// Whether pieces were added since the record was written, and when it was.
    unsaved: bool,
    saved: Instant,
    /// The tenths that were said to be there.
    tenths: u64,
    wrong: HashMap<usize, u8>,
}

impl Making {
    fn new(part: usize, own: Arc<OwnCopy>) -> Self {
        let (unsaved, saved, wrong) = (false, Instant::now(), HashMap::new());
        let tenths = own.ready() * 10 / own.wanted().max(1);
        Self { part, own, stopped: false, unsaved, saved, tenths, wrong }
    }

    /// Whether more is copied to it.
    fn goes_on(&self) -> bool {
        !self.stopped && !self.own.is_gone()
    }
}

/// Pieces that lie behind each other in a file, moved by one read or write.
#[derive(Clone, Copy, Debug)]
struct Run {
    part: usize,
    first: usize,
    n: usize,
    /// Where they are in the batch's buffer.
    at: usize,
}

/// The pieces of `pieces` for which `take` holds, in their order, as runs of at most `most` bytes.
fn runs_of(
    pieces: &[(usize, usize)],
    most: usize,
    take: impl Fn(usize, usize) -> bool,
) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (slot, &(part, piece)) in pieces.iter().enumerate() {
        if !take(part, piece) {
            continue;
        }
        let at = slot * PIECE as usize;
        match runs.last_mut() {
            Some(run)
                if (run.part, run.first + run.n) == (part, piece)
                    && run.at + run.n * PIECE as usize == at
                    && (run.n + 1) * PIECE as usize <= most =>
            {
                run.n += 1;
            }
            _ => runs.push(Run { part, first: piece, n: 1, at }),
        }
    }
    runs
}

/// Does `read` for each of `runs`, which lie in `buffer` in their order, with its part of the buffer,
/// [`READS`] at once; what it gave, in the order of the runs.
fn read_runs<T: Send>(
    buffer: &mut [u8],
    runs: &[Run],
    len: impl Fn(Run) -> usize,
    read: impl Fn(Run, &mut [u8]) -> T + Sync,
) -> Vec<T> {
    let (mut rest, mut from) = (buffer, 0);
    let mut work = Vec::with_capacity(runs.len());
    for (n, run) in runs.iter().enumerate() {
        let (_, tail) = rest.split_at_mut(run.at - from);
        let (mine, tail) = tail.split_at_mut(len(*run));
        from = run.at + mine.len();
        rest = tail;
        work.push((n, *run, mine));
    }
    let (work, done) = (Mutex::new(work.into_iter()), Mutex::new(Vec::with_capacity(runs.len())));
    let all = || {
        let next = || work.lock().unwrap_or_else(PoisonError::into_inner).next();
        while let Some((n, run, into)) = next() {
            let gave = read(run, into);
            done.lock().unwrap_or_else(PoisonError::into_inner).push((n, gave));
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..READS.min(runs.len()) {
            // A thread that the system does not give is one read less at once.
            let _ = std::thread::Builder::new().name("ares-copy".into()).spawn_scoped(scope, all);
        }
        all();
    });
    let mut done = done.into_inner().unwrap_or_else(PoisonError::into_inner);
    done.sort_unstable_by_key(|(n, _)| *n);
    done.into_iter().map(|(_, gave)| gave).collect()
}

/// Why the thread ends before it is done.
enum End {
    /// The model goes.
    Stopped,
    /// The test's crash.
    #[cfg(test)]
    Crashed,
}

struct Work {
    copies: Vec<Making>,
    /// The model's own files, by part.
    models: HashMap<usize, std::io::Result<Opened>>,
    buffer: Buffer,
    back: Buffer,
    pace: Pace,
    order: CopyOrder,
    news: Box<dyn Fn(CopyNews) + Send>,
    stop: Arc<Stop>,
    config: CopierConfig,
    #[cfg(test)]
    written: u64,
}

impl Work {
    fn run(mut self) {
        // The thread gives way to every other of the server.
        // SAFETY: plain integers; 0 names the calling thread on Linux. A refusal changes nothing.
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
        let Some(_turns) = self.take_turns() else { return };
        let begun = Instant::now();
        for making in &self.copies {
            let own = &making.own;
            let (free, size) = own.room().unwrap_or((0, 0));
            let recorded = (0..own.n_pieces()).filter(|piece| own.is_recorded(*piece));
            (self.news)(CopyNews::Begun {
                path: own.path().to_owned(),
                drive: own.drive().name.clone(),
                wanted: own.wanted(),
                ready: own.ready(),
                recorded: recorded.map(|piece| own.piece_len(piece) as u64).sum(),
                free,
                margin: self.margin(size),
            });
        }
        let end = self.compare().and_then(|()| self.copy(begun));
        match end {
            #[cfg(test)]
            Err(End::Crashed) => return,
            Ok(()) | Err(End::Stopped) => {}
        }
        for at in 0..self.copies.len() {
            self.save(at, true);
        }
    }

    /// Waits until no copier of a model before has one of the copies any more; `None` at a stop.
    fn take_turns(&self) -> Option<Vec<Turn>> {
        while !self.stop.asked() {
            let turns: Option<Vec<Turn>> = self.copies.iter().map(|m| m.own.take_turn()).collect();
            if turns.is_some() {
                return turns;
            }
            self.stop.sleep(Duration::from_millis(20));
        }
        None
    }

    fn margin(&self, size: u64) -> u64 {
        self.config.margin.unwrap_or_else(|| CopierConfig::margin_of(size))
    }

    /// Runs one read or write, unless the copier is to end.
    fn step<T>(&mut self, action: impl FnOnce(&mut Self) -> T) -> std::result::Result<T, End> {
        match self.stop.asked() {
            true => Err(End::Stopped),
            false => Ok(action(self)),
        }
    }

    /// Rests after a batch that began at `begun` while the model works, so long that reading it
    /// takes its share at most of the time of the model's drive: of `part`, which was asked for
    /// `bytes` of it and gave them in `took`.
    fn rest(&mut self, begun: Instant, part: usize, bytes: u64, took: Duration) {
        if !self.pace.is_busy((self.order.steps)()) {
            return;
        }
        // By the drive's own pace under load: a read waits behind those of the model there, and
        // that time is not what it costs them.
        let paces = self.pace.readers.iter().filter_map(|reader| reader.time_for_a_mib(part));
        let cost = paces.min().map_or(took, |mib| mib.mul_f64(bytes as f64 / MIB as f64).min(took));
        let whole = cost.div_f64(self.pace.share.clamp(1e-6, 1.0));
        self.stop.sleep(whole.saturating_sub(begun.elapsed()));
    }

    /// Keeps reads away from `own`, which is to be written, and waits for those that are at its
    /// drive: they would wait for the writes, and a step for them.
    fn wait_for_reads_of(&self, own: &OwnCopy) {
        own.set_writing(true);
        let begun = Instant::now();
        while begun.elapsed() < READS_LEFT
            && self.pace.readers.iter().any(|reader| reader.is_at_the_drive_of(own.path()))
        {
            self.stop.sleep(Duration::from_micros(500));
        }
    }

    /// The pieces for which `take` holds, as (part, piece), in the order of use.
    fn queue(&mut self, take: impl Fn(&OwnCopy, usize) -> bool) -> Vec<(usize, usize)> {
        let mut open: HashMap<usize, Vec<bool>> = HashMap::new();
        for making in self.copies.iter().filter(|m| m.goes_on()) {
            let n = making.own.n_pieces();
            let open = open.entry(making.part).or_insert_with(|| vec![false; n]);
            for (piece, open) in open.iter_mut().enumerate() {
                *open |= take(&making.own, piece);
            }
        }
        let mut queue = Vec::new();
        for range in (self.order.ranges)() {
            let part = usize::from(range.file.0);
            let Some(open) = open.get_mut(&part).filter(|_| range.len > 0) else { continue };
            let last = (range.offset + range.len as u64 - 1) / PIECE;
            for piece in (range.offset / PIECE) as usize..=last as usize {
                if open.get_mut(piece).is_some_and(std::mem::take) {
                    queue.push((part, piece));
                }
            }
        }
        let mut parts: Vec<_> = open.into_iter().collect();
        parts.sort_by_key(|(part, _)| *part);
        for (part, open) in parts {
            queue.extend(
                open.iter().enumerate().filter(|(_, o)| **o).map(|(piece, _)| (part, piece)),
            );
        }
        queue
    }

    /// Reads what the records have and compares it: what is right is ready.
    fn compare(&mut self) -> std::result::Result<(), End> {
        for at in 0..self.copies.len() {
            let (part, own) = (self.copies[at].part, Arc::clone(&self.copies[at].own));
            let queue =
                self.queue(|copy, piece| std::ptr::eq(copy, &*own) && copy.is_recorded(piece));
            if queue.is_empty() {
                continue;
            }
            let (mut right, mut wrong) = (0, 0);
            for batch in queue.chunks(BATCH / PIECE as usize) {
                if own.is_gone() {
                    break;
                }
                // Without a rest: only the copy's drive is asked, which gives the model nothing yet.
                let runs = runs_of(batch, RUN, |of, _| of == part);
                for (piece, found) in self.step(|work| work.read_back(&own, &runs))? {
                    let len = own.piece_len(piece) as u64;
                    match found == Some(own.sum_of(piece)) {
                        true => {
                            own.set_ready(piece, own.sum_of(piece));
                            right += len;
                        }
                        false => {
                            own.set_missing(piece);
                            wrong += len;
                        }
                    }
                }
            }
            self.copies[at].unsaved = true;
            self.save(at, true);
            let path = own.path().to_owned();
            (self.news)(CopyNews::Compared { path, right, wrong });
            self.say_progress(at);
        }
        Ok(())
    }

    /// The sums of the pieces of `runs` as the drive gives them, each with its piece; `None` where
    /// it gives none.
    fn read_back(&mut self, own: &OwnCopy, runs: &[Run]) -> Vec<(usize, Option<u64>)> {
        let of_run = |run: Run, into: &mut [u8]| -> Vec<(usize, Option<u64>)> {
            let read = own.file.read(into, run.first as u64 * PIECE).is_ok();
            let sums = into.chunks(PIECE as usize).map(|piece| read.then(|| sum(piece)));
            (run.first..).zip(sums).collect()
        };
        let len = |run| run_bytes(own, run);
        read_runs(self.back.as_mut_slice(), runs, len, of_run).into_iter().flatten().collect()
    }

    /// Copies what is missing.
    fn copy(&mut self, begun: Instant) -> std::result::Result<(), End> {
        loop {
            let queue = self.queue(OwnCopy::is_missing);
            if queue.is_empty() {
                break;
            }
            let asked = Instant::now();
            let mut left = queue.chunks(BATCH / PIECE as usize);
            while asked.elapsed() < ORDER_LIFE
                && let Some(batch) = left.next()
            {
                self.batch(batch)?;
            }
        }
        for making in self.copies.iter().filter(|m| m.own.is_complete()) {
            let (path, wanted) = (making.own.path().to_owned(), making.own.wanted());
            (self.news)(CopyNews::Done { path, wanted, took: begun.elapsed() });
        }
        Ok(())
    }

    /// Copies the pieces of `batch` to every copy that misses them.
    fn batch(&mut self, batch: &[(usize, usize)]) -> std::result::Result<(), End> {
        let mut batch = batch.to_vec();
        batch.sort_unstable();
        let mut sums = vec![0; batch.len()];
        let (begun, mut bytes) = (Instant::now(), 0);
        let wanted = |part, piece| {
            self.copies.iter().any(|m| m.goes_on() && m.part == part && m.own.is_missing(piece))
        };
        let runs = runs_of(&batch, RUN, wanted);
        for (run, read) in runs.iter().zip(self.step(|work| work.read_model(&runs))?) {
            match read {
                Ok(of_run) => {
                    let slot = run.at / PIECE as usize;
                    sums[slot..slot + of_run.len()].copy_from_slice(&of_run);
                    bytes += run.n as u64 * PIECE;
                }
                Err(why) => {
                    self.stop_part(run.part, &why);
                    return Ok(());
                }
            }
        }
        let took = begun.elapsed();
        for at in 0..self.copies.len() {
            let (part, own) = (self.copies[at].part, Arc::clone(&self.copies[at].own));
            if !self.copies[at].goes_on() {
                continue;
            }
            let missing = |of: usize, piece: usize| of == part && own.is_missing(piece);
            let runs = runs_of(&batch, WRITE, missing);
            if runs.is_empty() {
                continue;
            }
            self.wait_for_reads_of(&own);
            let written = self.write_runs(&own, &runs);
            own.set_writing(false);
            if let Err(why) = written? {
                self.stop_copy(at, why);
                continue;
            }
            let runs = runs_of(&batch, RUN, missing);
            let want: HashMap<usize, u64> = batch
                .iter()
                .zip(&sums)
                .filter(|((of, _), _)| *of == part)
                .map(|((_, piece), sum)| (*piece, *sum))
                .collect();
            for (piece, found) in self.step(|work| work.read_back(&own, &runs))? {
                if found == Some(want[&piece]) {
                    own.set_ready(piece, want[&piece]);
                    self.copies[at].unsaved = true;
                    continue;
                }
                let tries = self.copies[at].wrong.entry(piece).or_default();
                *tries += 1;
                if *tries == TRIES && !self.copies[at].stopped {
                    self.stop_copy(
                        at,
                        format!(
                            "the drive does not give back what was written to it (at {} of \
                             the file, {TRIES} times)",
                            piece as u64 * PIECE
                        ),
                    );
                }
            }
            self.save(at, false);
            self.say_progress(at);
        }
        self.rest(begun, batch[0].0, bytes, took);
        Ok(())
    }

    /// Reads `runs` of the model's files into the batch's buffer; the sums of the pieces of each, or
    /// why its part cannot be copied.
    fn read_model(&mut self, runs: &[Run]) -> Vec<std::result::Result<Vec<u64>, String>> {
        let of = |part: usize| {
            &self.copies.iter().find(|m| m.part == part).expect("a part with a copy").own
        };
        for run in runs {
            if let Entry::Vacant(place) = self.models.entry(run.part) {
                let file = Opened::new(of(run.part).source(), false);
                place.insert(file.and_then(|file| file.write_back().map(|()| file)));
            }
        }
        let read = |run: Run, into: &mut [u8]| {
            let file = match &self.models[&run.part] {
                Ok(file) => file,
                Err(e) => return Err(format!("the model's file cannot be opened: {e}")),
            };
            file.read(into, run.first as u64 * PIECE)
                .map_err(|e| format!("the model's file cannot be read: {e}"))?;
            // After the read: what came before a change is of the file the copy is of.
            match of(run.part).is_of(file) {
                true => Ok(into.chunks(PIECE as usize).map(sum).collect()),
                false => Err("the model's file changed while it was copied".into()),
            }
        };
        let len = |run: Run| run_bytes(of(run.part), run);
        read_runs(self.buffer.as_mut_slice(), runs, len, read)
    }

    /// Writes `runs` from the batch's buffer and syncs them; why nothing more can be written.
    #[allow(clippy::type_complexity)]
    fn write_runs(
        &mut self,
        own: &OwnCopy,
        runs: &[Run],
    ) -> std::result::Result<std::result::Result<(), String>, End> {
        let bytes: u64 = runs.iter().map(|run| run_bytes(own, *run) as u64).sum();
        let short = |work: &Self| {
            let (free, size) = work.room(own)?;
            let margin = work.margin(size);
            (free < margin.saturating_add(bytes)).then_some((free, margin))
        };
        if short(self).is_some() {
            // What was deleted may not be free yet.
            self.step(|work| work.settle(own))?;
            if let Some((free, margin)) = short(self) {
                return Ok(Err(format!(
                    "the drive has {} MiB left, and {} MiB of them stay free",
                    free / MIB,
                    margin / MIB
                )));
            }
        }
        let failed = |e: std::io::Error| match e.raw_os_error() {
            Some(libc::ENOSPC | libc::EDQUOT) => format!("the drive is full ({e})"),
            _ => format!("it cannot be written: {e}"),
        };
        for run in runs {
            #[cfg(test)]
            if self.dies_in(own, *run) {
                return Err(End::Crashed);
            }
            if let Err(e) = self.step(|work| work.write_run(own, *run))? {
                return Ok(Err(failed(e)));
            }
        }
        #[cfg(test)]
        std::thread::sleep(self.config.faults.slow_sync.unwrap_or_default());
        Ok(self.step(|_| own.file.sync())?.map_err(failed))
    }

    fn room(&self, own: &OwnCopy) -> Option<(u64, u64)> {
        let room = own.room();
        #[cfg(test)]
        if self.config.faults.unsettled {
            return room.map(|(_, size)| (0, size));
        }
        room
    }

    fn settle(&mut self, own: &OwnCopy) {
        own.settle();
        #[cfg(test)]
        {
            self.config.faults.unsettled = false;
        }
    }

    fn write_run(&mut self, own: &OwnCopy, run: Run) -> std::io::Result<()> {
        let bytes = &mut self.buffer.as_mut_slice()[run.at..][..run_bytes(own, run)];
        #[cfg(test)]
        {
            if self.config.faults.full_after.is_some_and(|most| self.written >= most) {
                return Err(std::io::Error::from_raw_os_error(libc::ENOSPC));
            }
            self.written += bytes.len() as u64;
            for (n, piece) in bytes.chunks_mut(PIECE as usize).enumerate() {
                let wrong = self.config.faults.wrong.iter_mut();
                let of = |(at, left): &&mut (usize, u32)| *at == run.first + n && *left > 0;
                if let Some((_, left)) = wrong.into_iter().find(of) {
                    *left -= 1;
                    piece[0] ^= 1;
                }
            }
        }
        own.file.write(bytes, run.first as u64 * PIECE)
    }

    /// The test's crash in the middle of a write.
    #[cfg(test)]
    fn dies_in(&self, own: &OwnCopy, run: Run) -> bool {
        let dies = self.config.faults.die_after.is_some_and(|most| self.written >= most);
        if dies {
            let half = run_bytes(own, run) / 2 / BLOCK * BLOCK;
            own.file
                .write(&self.buffer.as_slice()[run.at..][..half], run.first as u64 * PIECE)
                .unwrap();
        }
        dies
    }

    /// Ends the copying of part `part` everywhere.
    fn stop_part(&mut self, part: usize, why: &str) {
        for at in 0..self.copies.len() {
            if self.copies[at].part == part && !self.copies[at].stopped {
                self.stop_copy(at, why.to_owned());
            }
        }
    }

    fn stop_copy(&mut self, at: usize, why: String) {
        self.copies[at].stopped = true;
        let own = &self.copies[at].own;
        let (path, wanted, ready) = (own.path().to_owned(), own.wanted(), own.ready());
        (self.news)(CopyNews::Stopped { path, wanted, ready, why });
    }

    /// Writes the record of a copy to which pieces were added, now or when the last is old enough.
    /// Everything written to the copy is synced here: a batch is done or was never counted.
    fn save(&mut self, at: usize, now: bool) {
        let making = &mut self.copies[at];
        if !making.unsaved || (!now && making.saved.elapsed() < SAVE_EVERY) {
            return;
        }
        let saved = making.own.file.sync().and_then(|()| making.own.save());
        (making.unsaved, making.saved) = (false, Instant::now());
        if let Err(e) = saved
            && !making.stopped
        {
            self.stop_copy(at, format!("its record cannot be written: {e}"));
        }
    }

    fn say_progress(&mut self, at: usize) {
        let making = &mut self.copies[at];
        let (wanted, ready) = (making.own.wanted(), making.own.ready());
        let tenths = ready * 10 / wanted.max(1);
        if tenths > making.tenths && tenths < 10 {
            let path = making.own.path().to_owned();
            (self.news)(CopyNews::Progress { path, wanted, ready });
        }
        making.tenths = tenths;
    }
}

/// The bytes of the pieces of `run`.
fn run_bytes(own: &OwnCopy, run: Run) -> usize {
    (run.first..run.first + run.n).map(|piece| own.piece_len(piece)).sum()
}
