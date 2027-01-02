//! The queues: which chunk of which read goes to the device next.
//!
//! Everything here is plain data behind the reader's mutex; the I/O thread
//! and the callers meet at this one structure and nowhere else. It does no
//! I/O, so the order rules (demand before prefetch, FIFO within a class,
//! promotion, cancellation) are tested without a ring.
//!
//! A read is a *span* (the wanted range widened to blocks) cut into chunks as
//! it is started: `next` is how much of the span has been handed to the ring.
//! A read sits in its class's queue exactly while `next < total`, so a queue
//! entry costs one index and cutting a chunk costs no allocation.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::buffer::Buffer;
use crate::error::Error;
use crate::file::{DriveId, DroppedCopy, FileInfo};
use crate::own::OwnCopy;
use crate::request::{Cancel, Class, Completion, Key, Promote, Read, Rejected};
use crate::stats::{ClassStats, DriveStats, LatencyRing, Stats, summarize};

/// A hasher for integer keys: the keys are small counters or packed ids, for
/// which SipHash is pure overhead and a multiplicative mix is plenty.
#[derive(Default)]
pub(crate) struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(u64::from(*byte) ^ self.0);
        }
    }

    fn write_u64(&mut self, n: u64) {
        let x = (n ^ self.0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = x ^ (x >> 32);
    }
}

pub(crate) type IdMap<V> = HashMap<u64, V, BuildHasherDefault<IdHasher>>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Chunks at one drive at once, and how many of them may be prefetches.
    pub depth: usize,
    pub prefetch_depth: usize,
    pub prefetch_chunk: usize,
    pub demand_chunk: usize,
}

/// One copy of a file as the queues see it: the descriptor to read (its index
/// among all copies of all files, which is how the ring knows it) and the
/// drive it is on.
#[derive(Clone, Copy, Debug)]
struct CopyRef {
    index: u16,
    fd: u16,
    drive: u16,
    /// It stopped giving reads and is not read any more ([`Sched::read_elsewhere`]).
    dropped: bool,
}

/// `bytes` in MiB.
fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// The bytes a chunk of `len` counts as among those at a drive: at least what the drive could
/// have given in the time a small read costs it. Two reads of 4 KiB that a busy drive answers
/// late say little of its throughput.
fn counted(len: usize) -> u64 {
    len.max(32 << 10) as u64
}

/// How long a measurement of a drive counts whole. From then on the drive counts as twice as
/// fast with every further one of these: one slow moment does not keep a drive out for good and
/// a change of it is noticed, a drive a little slower than the others is tried again soon and
/// one that is far slower seldom, and drives that rested together keep their proportions.
const MEASUREMENT_LIFE: Duration = Duration::from_secs(1);

/// A chunk below this is short: alone at a drive it takes the drive's access time and the host's
/// work for a batch of reads, not its bytes' share. Such chunks are measured apart. Counted by
/// their bytes, the last piece of a prefetch or a matrix of a few KiB said of a drive that it was
/// dozens of times slower than it is, and the drive was left out.
const SHORT: usize = 256 << 10;

/// A time per MiB, in nanoseconds, averaged over the chunks that were
/// measured (each new one takes an eighth of the weight), and when the last
/// one was.
#[derive(Clone, Copy, Default)]
struct Pace {
    ns_per_mib: u64,
    at: Option<Instant>,
}

impl Pace {
    /// The pace as it was last measured, in nanoseconds per MiB, if it ever was.
    fn last(&self) -> Option<f64> {
        self.at.map(|_| self.ns_per_mib as f64)
    }

    /// The pace as it was last measured, or that of `other` where this one never was.
    fn get_or(&self, other: Pace) -> u64 {
        if self.at.is_some() { self.ns_per_mib } else { other.ns_per_mib }
    }

    /// The pace, if it was measured and the measurement still counts whole.
    fn get(&self, now: Instant) -> Option<u64> {
        let at = self.at?;
        (now.saturating_duration_since(at) <= MEASUREMENT_LIFE).then_some(self.ns_per_mib)
    }

    fn record(&mut self, ns_per_mib: u64, now: Instant) {
        self.ns_per_mib = match self.get(now) {
            Some(old) => (old / 8 * 7).saturating_add(ns_per_mib / 8),
            None => ns_per_mib,
        };
        self.at = Some(now);
    }
}

/// The pace of a drive that is kept busy: the time between the chunks that come back over their
/// bytes, newer ones weighing more. Chunks often come back in groups, or are seen so; those of a
/// group share the time before the first.
#[derive(Clone, Copy, Default)]
struct Throughput {
    ns: f64,
    bytes: f64,
    pace: Pace,
}

impl Throughput {
    /// `bytes` came back `after` the chunk before.
    fn record(&mut self, after: Duration, bytes: u64, now: Instant) {
        if self.pace.get(now).is_none() {
            (self.ns, self.bytes) = (0.0, 0.0);
        } else if !after.is_zero() {
            (self.ns, self.bytes) = (self.ns * 0.875, self.bytes * 0.875);
        }
        self.ns += after.as_nanos() as f64;
        self.bytes += bytes as f64;
        if self.ns > 0.0 {
            let ns_per_mib = (self.ns * (1u64 << 20) as f64 / self.bytes) as u64;
            self.pace = Pace { ns_per_mib, at: Some(now) };
        }
    }
}

/// A drive: what is at it, and how it has answered lately.
///
/// A drive is described by two numbers, which is what a flash drive's reads
/// look like: a chunk that is alone at the drive takes `alone` per MiB, and
/// when several are there the drive takes `shared` per MiB of all of them (it
/// is then at its throughput). The time until a chunk is there is the larger
/// of the two: its own bytes alone, or what is queued at the drive and it.
#[derive(Default)]
struct Drive {
    in_flight: usize,
    in_flight_prefetch: usize,
    peak_in_flight: usize,
    /// The bytes of the chunks at the drive, as they count ([`counted`]).
    bytes_in_flight: u64,
    chunks: u64,
    bytes: u64,
    /// Since when something is at the drive, and the time before that in which something was.
    busy_since: Option<Instant>,
    busy: Duration,
    /// When a chunk last came back or went to the idle drive: a drive that is silent for
    /// longer than its pace says is late by at least that.
    heard: Option<Instant>,
    /// Whether two chunks were at the drive at once since it was last idle.
    crowded: bool,
    /// The chunks of demand reads that came back, and the time they were at the drive, summed.
    demand_chunks: u64,
    demand_time: Duration,
    /// Measured by chunks that had the drive to themselves; the short ones count as [`SHORT`].
    alone: Pace,
    alone_short: Pace,
    /// Measured while several chunks were at the drive.
    shared: Throughput,
}

impl Drive {
    /// Whether a chunk of `class` may go to the drive now. A prefetch has the prefetch depth
    /// while no demand chunk is at the drive and half of it beside one: a chunk at the drive
    /// cannot be called back, so what a demand read that arrives shares the drive with is
    /// what bounds its wait, and a demand read that is there shares it with less.
    fn has_room(&self, class: Class, limits: &Limits) -> bool {
        let demand_here = self.in_flight > self.in_flight_prefetch;
        let prefetch =
            if demand_here { limits.prefetch_depth.div_ceil(2) } else { limits.prefetch_depth };
        self.in_flight < limits.depth
            && (class == Class::Demand || self.in_flight_prefetch < prefetch)
    }

    /// How long the drive takes for a chunk of `len` bytes that is alone there, in nanoseconds,
    /// and for each MiB while several such are there, as measured lately; less where the last
    /// measurement of any kind is old ([`MEASUREMENT_LIFE`]) and nothing is at the drive: old
    /// numbers win it one chunk, and until that is back they count whole. Otherwise the first
    /// chunk back from a fast drive would end its discount alone, and the rest of a burst would go
    /// to a slow one. `None` for a drive nobody measured.
    ///
    /// One that is missing is taken from the other: without a measurement under load nothing
    /// says that the drive serves several at once any faster. And it never serves them slower
    /// than one after the other.
    fn paces(&self, len: usize, now: Instant) -> Option<(f64, f64)> {
        let (long, short) = (self.alone.last(), self.alone_short.last());
        let (own, other) = if len < SHORT { (short, long) } else { (long, short) };
        let time = |pace: f64| pace * mib(len.max(SHORT) as u64);
        let in_turn = own.map(|pace| time(pace) / mib(counted(len)));
        let (alone, shared) = match (own.or(other).map(time), self.shared.pace.last()) {
            (Some(alone), Some(shared)) => (alone, in_turn.map_or(shared, |most| shared.min(most))),
            (Some(alone), None) => (alone, alone / mib(counted(len))),
            (None, Some(shared)) => (shared * mib(counted(len)), shared),
            (None, None) => return None,
        };
        let measured = [self.alone.at, self.alone_short.at, self.shared.pace.at];
        let age = now.saturating_duration_since(measured.into_iter().flatten().max()?);
        let old = (age.as_secs_f64() / MEASUREMENT_LIFE.as_secs_f64() - 1.0).max(0.0);
        let less = if self.in_flight > 0 { 1.0 } else { (-old).exp2() };
        Some((alone * less, shared * less))
    }

    /// The nanoseconds until a chunk of `len` bytes started now is expected to be there. A drive
    /// that was never measured is tried at once while nothing is at it, and then goes by
    /// `guess`, what the fastest drive that was takes for it alone, until its first chunk is
    /// back.
    fn expected(&self, len: usize, guess: f64, now: Instant) -> f64 {
        let (alone, shared) = match self.paces(len, now) {
            Some(paces) => paces,
            None if self.in_flight == 0 => return 0.0,
            None => (guess, guess / mib(counted(len))),
        };
        let paced = alone.max(shared * mib(self.bytes_in_flight + counted(len)));
        let silent = match self.heard {
            Some(heard) if self.in_flight > 0 => now.saturating_duration_since(heard),
            _ => Duration::ZERO,
        };
        paced.max(silent.as_nanos() as f64)
    }

    /// A chunk of `len` bytes goes to the drive.
    fn started(&mut self, class: Class, len: usize, now: Instant) {
        if self.in_flight == 0 {
            self.busy_since = Some(now);
            self.heard = Some(now);
        }
        self.crowded = self.in_flight > 0;
        self.in_flight += 1;
        self.bytes_in_flight += counted(len);
        self.peak_in_flight = self.peak_in_flight.max(self.in_flight);
        if class == Class::Prefetch {
            self.in_flight_prefetch += 1;
        }
    }

    fn came_back(&mut self, chunk: &Picked, delivered: usize, now: Instant) {
        // Whether the chunk had the drive to itself all the time (one that came first and went
        // last of many did not), whether it is the last there, and how long after the one
        // before it came back.
        let (alone, last) = (!self.crowded, self.in_flight == 1);
        let after = self.heard.map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
        self.in_flight -= 1;
        self.bytes_in_flight -= counted(chunk.len);
        if chunk.class == Class::Prefetch {
            self.in_flight_prefetch -= 1;
        }
        self.heard = Some(now);
        if self.in_flight == 0
            && let Some(since) = self.busy_since.take()
        {
            self.busy += now.saturating_duration_since(since);
        }
        let took = now.saturating_duration_since(chunk.started);
        if chunk.class == Class::Demand {
            self.demand_chunks += 1;
            self.demand_time += took;
        }
        self.chunks += 1;
        self.bytes += delivered as u64;
        if delivered == 0 {
            return;
        }
        if alone {
            let ns_per_mib = took.as_nanos() * (1 << 20) / delivered.max(SHORT) as u128;
            let alone = if chunk.len < SHORT { &mut self.alone_short } else { &mut self.alone };
            alone.record(u64::try_from(ns_per_mib).unwrap_or(u64::MAX), now);
        } else if !last || after.is_zero() {
            // The last one of a burst was there by itself at the end, which says nothing of
            // the drive under load.
            self.shared.record(after, counted(delivered), now);
        }
    }
}

#[derive(Clone, Copy)]
enum KeyState {
    /// In the slab at this index.
    Active(u32),
    /// Finished; the completion waits in `done`. `cancelled`: it was cancelled and its
    /// completion is [`Error::Cancelled`].
    Done { cancelled: bool },
}

struct Req {
    key: Key,
    file: u16,
    /// The class the read is in now.
    class: Class,
    submitted_as: Class,
    promoted: bool,
    cancelled: bool,
    /// File offset of the first byte of the buffer.
    start: u64,
    skip: usize,
    wanted: usize,
    /// Bytes of the span to read, and how many of them were handed to the ring.
    total: usize,
    next: usize,
    chunk: usize,
    /// Chunks at the device.
    in_flight: u32,
    /// Where the file ended inside the span, if a chunk came back short.
    eof_at: usize,
    error: Option<Error>,
    device_bytes: u64,
    submitted_at: Instant,
    buffer: Option<Buffer>,
}

/// A chunk to hand to the ring.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Picked {
    pub req: u32,
    /// Offset of the chunk within the span.
    pub rel: usize,
    pub len: usize,
    /// The queue it came from, which decides which depth limit it counts
    /// against until it comes back.
    pub class: Class,
    /// Which copy of the file is read: its index in the file, the descriptor
    /// (index among all copies of all files) and the drive.
    pub copy: u16,
    pub fd: u16,
    pub drive: u16,
    /// When it went to the drive: what the drive is measured by when it comes back.
    pub started: Instant,
    pub offset: u64,
    pub ptr: *mut u8,
    /// Bytes of the chunk that earlier submissions of it brought: a read that
    /// came back short is read on from here (the I/O thread's business).
    pub done: usize,
    /// The size of the file, where a short read is the end of the file, and
    /// the granule its reads start on.
    pub file_end: u64,
    pub block: usize,
}

/// A chunk that a copy did not give, to be read from another one. Its read counts it among its
/// chunks at the device until it is back.
#[derive(Clone, Copy, Debug)]
struct Again {
    req: u32,
    rel: usize,
    len: usize,
}

/// Where the next chunk comes from: a place among the chunks to read again, or in the queue of a
/// class.
#[derive(Clone, Copy)]
enum Place {
    Again(usize),
    Queue(usize),
}

/// How a chunk ended.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ChunkResult {
    Bytes(usize),
    Errno(i32),
}

pub(crate) struct Sched {
    limits: Limits,
    files: Arc<[FileInfo]>,
    /// The copies of each file.
    copies: Vec<Vec<CopyRef>>,
    /// By descriptor: the copies that Ares makes itself, which hold a part of their file only.
    own: Vec<Option<Arc<OwnCopy>>>,
    drives: Vec<Drive>,
    slab: Vec<Option<Req>>,
    free: Vec<u32>,
    keys: IdMap<KeyState>,
    demand: VecDeque<u32>,
    prefetch: VecDeque<u32>,
    /// The chunks that dropped copies did not give, and those copies.
    again: VecDeque<Again>,
    /// The bytes of each class that wait in its queue, without what was started.
    queued_bytes: [u64; 2],
    dropped: Vec<DroppedCopy>,
    pub(crate) done: VecDeque<Completion>,
    in_flight: usize,
    peak_in_flight: usize,
    started: u64,
    pub(crate) held: u32,
    pub(crate) shutdown: bool,
    failed: Option<String>,
    /// Threads blocked in `wait`, so that completions only wake when needed.
    pub(crate) waiters: usize,
    /// Set when a completion was added; the lock guard turns it into a wake.
    pub(crate) news: bool,
    order: u64,
    demand_stats: ClassStats,
    prefetch_stats: ClassStats,
    cancelled: u64,
    promoted: u64,
    demand_latency: LatencyRing,
    prefetch_latency: LatencyRing,
    trace: Option<Vec<(Key, usize)>>,
}

impl Sched {
    /// `files` name the drive of each copy; the descriptors of the copies are
    /// numbered in the order of the files and, within a file, of its copies. `own` has the
    /// copies that Ares makes itself at their descriptors' places.
    pub(crate) fn new(
        limits: Limits,
        files: Arc<[FileInfo]>,
        own: Vec<Option<Arc<OwnCopy>>>,
        trace: bool,
    ) -> Self {
        let mut fd = 0u16;
        let mut n_drives = 0;
        let copies = files
            .iter()
            .map(|file| {
                let refs = file.copies.iter().enumerate().map(|(index, copy)| {
                    let (index, drive) = (index as u16, copy.drive.0);
                    let copy = CopyRef { index, fd, drive, dropped: false };
                    fd += 1;
                    n_drives = n_drives.max(usize::from(copy.drive) + 1);
                    copy
                });
                refs.collect()
            })
            .collect();
        Self {
            limits,
            files,
            copies,
            own,
            drives: (0..n_drives).map(|_| Drive::default()).collect(),
            slab: Vec::new(),
            free: Vec::new(),
            keys: IdMap::default(),
            demand: VecDeque::new(),
            prefetch: VecDeque::new(),
            again: VecDeque::new(),
            queued_bytes: [0; 2],
            dropped: Vec::new(),
            done: VecDeque::new(),
            in_flight: 0,
            peak_in_flight: 0,
            started: 0,
            held: 0,
            shutdown: false,
            failed: None,
            waiters: 0,
            news: false,
            order: 0,
            demand_stats: ClassStats::default(),
            prefetch_stats: ClassStats::default(),
            cancelled: 0,
            promoted: 0,
            demand_latency: LatencyRing::new(),
            prefetch_latency: LatencyRing::new(),
            trace: trace.then(Vec::new),
        }
    }

    fn stats_mut(&mut self, class: Class) -> &mut ClassStats {
        match class {
            Class::Demand => &mut self.demand_stats,
            Class::Prefetch => &mut self.prefetch_stats,
        }
    }

    fn queue_mut(&mut self, class: Class) -> &mut VecDeque<u32> {
        match class {
            Class::Demand => &mut self.demand,
            Class::Prefetch => &mut self.prefetch,
        }
    }

    pub(crate) fn submit(&mut self, read: Read, now: Instant) -> Result<(), Box<Rejected>> {
        let reject = |error, read| Err(Box::new(Rejected { error, read }));
        if let Some(why) = &self.failed {
            return reject(Error::Stopped(why.clone()), read);
        }
        let span = match crate::file::span_in(&self.files, read.file, read.offset, read.len) {
            Ok(span) => span,
            Err(error) => return reject(error, read),
        };
        let block = self.files[usize::from(read.file.0)].block;
        if read.buffer.len() < span.len {
            let error = Error::BufferTooSmall {
                key: read.key,
                have: read.buffer.len(),
                need: span.len,
                block,
            };
            return reject(error, read);
        }
        if block > 1 && !read.buffer.is_aligned_to(block) {
            let error = Error::BufferMisaligned {
                key: read.key,
                address: read.buffer.as_ptr() as usize,
                align: block,
            };
            return reject(error, read);
        }
        if self.keys.contains_key(&read.key) {
            return reject(Error::DuplicateKey(read.key), read);
        }

        let base = match read.class {
            Class::Demand => self.limits.demand_chunk,
            Class::Prefetch => self.limits.prefetch_chunk,
        };
        let block = block as usize;
        let req = Req {
            key: read.key,
            file: read.file.0,
            class: read.class,
            submitted_as: read.class,
            promoted: false,
            cancelled: false,
            start: span.start,
            skip: span.skip,
            wanted: span.wanted,
            total: span.len,
            next: 0,
            chunk: base.div_ceil(block) * block,
            in_flight: 0,
            eof_at: usize::MAX,
            error: None,
            device_bytes: 0,
            submitted_at: now,
            buffer: Some(read.buffer),
        };
        self.stats_mut(read.class).requests += 1;
        let idx = match self.free.pop() {
            Some(idx) => {
                self.slab[idx as usize] = Some(req);
                idx
            }
            None => {
                self.slab.push(Some(req));
                (self.slab.len() - 1) as u32
            }
        };
        self.keys.insert(read.key, KeyState::Active(idx));
        if span.len == 0 {
            self.finish(idx, now);
        } else {
            self.queue_mut(read.class).push_back(idx);
            self.queued_bytes[read.class as usize] += span.len as u64;
        }
        Ok(())
    }

    fn active(&self, key: Key) -> Result<Option<u32>, Error> {
        match self.keys.get(&key) {
            None => Err(Error::UnknownKey(key)),
            Some(KeyState::Done { .. }) => Ok(None),
            Some(KeyState::Active(idx)) => Ok(Some(*idx)),
        }
    }

    fn req(&mut self, idx: u32) -> &mut Req {
        self.slab[idx as usize].as_mut().expect("an indexed request exists")
    }

    /// Takes the request out of its queue if it is in one.
    fn unqueue(&mut self, idx: u32) {
        let req = self.req(idx);
        let (class, left) = (req.class, req.total - req.next);
        let queue = self.queue_mut(class);
        if let Some(pos) = queue.iter().position(|i| *i == idx) {
            queue.remove(pos);
            self.queued_bytes[class as usize] -= left as u64;
        }
    }

    /// No further chunk of this request will be started.
    fn stop_issuing(&mut self, idx: u32) {
        if self.req(idx).next < self.req(idx).total {
            self.unqueue(idx);
            let req = self.req(idx);
            req.next = req.total;
        }
    }

    pub(crate) fn cancel(&mut self, key: Key, now: Instant) -> Result<Cancel, Error> {
        let Some(idx) = self.active(key)? else {
            // A read that was cancelled and has finished since completes cancelled: a second
            // cancel says the same as the first, not "too late" (#267).
            let cancelled = matches!(self.keys.get(&key), Some(KeyState::Done { cancelled: true }));
            return Ok(if cancelled { Cancel::Cancelled } else { Cancel::TooLate });
        };
        if self.req(idx).cancelled {
            return Ok(Cancel::Cancelled);
        }
        self.req(idx).cancelled = true;
        self.cancelled += 1;
        self.stop_issuing(idx);
        if self.req(idx).in_flight == 0 {
            self.finish(idx, now);
        }
        Ok(Cancel::Cancelled)
    }

    pub(crate) fn promote(&mut self, key: Key) -> Result<Promote, Error> {
        let Some(idx) = self.active(key)? else { return Ok(Promote::TooLate) };
        let req = self.req(idx);
        if req.cancelled {
            return Ok(Promote::TooLate);
        }
        if req.class == Class::Demand {
            return Ok(Promote::AlreadyDemand);
        }
        let queued = req.next < req.total;
        if queued {
            self.unqueue(idx);
        }
        let req = self.req(idx);
        req.class = Class::Demand;
        req.promoted = true;
        let left = req.total - req.next;
        if queued {
            self.demand.push_back(idx);
            self.queued_bytes[Class::Demand as usize] += left as u64;
        }
        self.promoted += 1;
        Ok(Promote::Promoted)
    }

    /// Whether `take_chunk` would return something.
    #[cfg(test)]
    pub(crate) fn startable(&self) -> bool {
        self.next_startable(Instant::now()).is_some()
    }

    /// The chunks started so far.
    pub(crate) fn started(&self) -> u64 {
        self.started
    }

    /// Whether a chunk is at a drive or waits for one.
    pub(crate) fn has_work(&self) -> bool {
        self.in_flight > 0
            || !(self.demand.is_empty() && self.prefetch.is_empty() && self.again.is_empty())
    }

    /// Whether `copy` has the `len` bytes at `offset` of its file.
    fn has(&self, copy: &CopyRef, offset: u64, len: usize) -> bool {
        match self.own.get(usize::from(copy.fd)) {
            Some(Some(own)) => own.covers(offset, len),
            _ => true,
        }
    }

    /// Whether `copy` has everything that is read of its file, now and later.
    fn is_whole(&self, copy: &CopyRef) -> bool {
        match self.own.get(usize::from(copy.fd)) {
            Some(Some(own)) => own.is_complete(),
            _ => true,
        }
    }

    /// Which copies of `file` may be read for the `len` bytes at `offset`, a bit for each: those
    /// that give reads and have the bytes. Where none is left (a copy of Ares's own took the place
    /// of a file that failed and lacks these bytes), the whole ones are asked all the same: their
    /// error is the read's.
    fn able(&self, file: u16, offset: u64, len: usize) -> u64 {
        let copies = &self.copies[usize::from(file)];
        if copies.len() == 1 {
            return 1;
        }
        let bits = |able: &dyn Fn(&CopyRef) -> bool| {
            let able = copies.iter().filter(|copy| able(copy));
            able.fold(0u64, |bits, copy| bits | 1 << copy.index.min(63))
        };
        match bits(&|copy| !copy.dropped && self.has(copy, offset, len)) {
            0 => bits(&|copy| self.is_whole(copy)),
            able => able,
        }
    }

    /// The copy of `file` to read its next chunk, of `len` bytes, from, of those in `able`
    /// ([`Sched::able`]): on the drive that is
    /// expected to deliver it soonest; of equals the one with fewer chunks, then the first.
    ///
    /// Where that drive has no room for the class, the best of those with room takes the chunk
    /// if it is done with it before all drives together are done with what is there and what
    /// waits: while much waits, every drive is kept busy to its depth, and the last reads are
    /// not left to a slow one. `None` when the chunk is to wait for a place.
    fn pick_copy(
        &self,
        (file, able): (u16, u64),
        len: usize,
        class: Class,
        now: Instant,
    ) -> Option<CopyRef> {
        let copies = &self.copies[usize::from(file)];
        let room =
            |copy: &CopyRef| self.drives[usize::from(copy.drive)].has_room(class, &self.limits);
        if let [only] = copies.as_slice() {
            return room(only).then_some(*only);
        }
        let live = || {
            let live = copies.iter().filter(|copy| able & 1 << copy.index.min(63) != 0);
            live.map(|copy| (&self.drives[usize::from(copy.drive)], copy))
        };
        let fastest = live()
            .filter_map(|(drive, _)| drive.paces(len, now))
            .map(|(alone, _)| alone)
            .min_by(f64::total_cmp)
            .unwrap_or(0.0);
        let soonest = |with_room: bool| {
            live()
                .filter(|(_, copy)| !with_room || room(copy))
                .map(|(drive, copy)| (drive.expected(len, fastest, now), drive.in_flight, copy))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        };
        let (_, _, best) = soonest(false)?;
        if room(best) {
            return Some(*best);
        }
        let (expected, _, other) = soonest(true)?;
        let (bytes, per_ns) =
            live().fold((self.queued_bytes[class as usize], 0.0), |(bytes, per_ns), (drive, _)| {
                let pace =
                    drive.paces(len, now).map_or(fastest / mib(counted(len)), |(_, shared)| shared);
                (bytes + drive.bytes_in_flight, per_ns + 1.0 / pace.max(1.0))
            });
        let all_done = mib(bytes) / per_ns;
        (expected <= all_done).then_some(*other)
    }

    /// What starts next: the oldest demand read that a drive with room can
    /// serve, else the oldest such prefetch, and of each class first the chunks that
    /// a copy did not give. Returns its place, the request, the class and the copy to read.
    ///
    /// With one drive this is the head of a queue or nothing. With several, a
    /// read whose drives are all busy does not hold up a later one that an
    /// idle drive can serve.
    fn next_startable(&self, now: Instant) -> Option<(Place, u32, Class, CopyRef)> {
        if self.held > 0 {
            return None;
        }
        let of = |idx: u32| self.slab[idx as usize].as_ref().expect("a queued request exists");
        for class in [Class::Demand, Class::Prefetch] {
            let queue = match class {
                Class::Demand => &self.demand,
                Class::Prefetch => &self.prefetch,
            };
            if (queue.is_empty() && self.again.is_empty())
                || !self.drives.iter().any(|d| d.has_room(class, &self.limits))
            {
                continue;
            }
            for (pos, again) in self.again.iter().enumerate() {
                let req = of(again.req);
                if req.class == class
                    && let able = self.able(req.file, req.start + again.rel as u64, again.len)
                    && let Some(copy) = self.pick_copy((req.file, able), again.len, class, now)
                {
                    return Some((Place::Again(pos), again.req, class, copy));
                }
            }
            // What one read was refused, the next ones like it are too: a long queue is passed
            // over without asking again.
            let mut refused = None;
            for (pos, idx) in queue.iter().enumerate() {
                let req = of(*idx);
                let len = req.chunk.min(req.total - req.next);
                let able = self.able(req.file, req.start + req.next as u64, len);
                if refused == Some((req.file, able, len)) {
                    continue;
                }
                if let Some(copy) = self.pick_copy((req.file, able), len, class, now) {
                    return Some((Place::Queue(pos), *idx, class, copy));
                }
                refused = Some((req.file, able, len));
            }
        }
        None
    }

    /// The next chunk to start, within the depth limits of the drives; see
    /// `next_startable` for which one that is.
    pub(crate) fn take_chunk(&mut self, now: Instant) -> Option<Picked> {
        let (place, idx, class, copy) = self.next_startable(now)?;
        let (rel, len) = match place {
            Place::Again(pos) => {
                let again = self.again.remove(pos).expect("a place among the chunks to read again");
                (again.rel, again.len)
            }
            Place::Queue(pos) => {
                let req = self.req(idx);
                let rel = req.next;
                let len = req.chunk.min(req.total - rel);
                req.next += len;
                req.in_flight += 1;
                if req.next == req.total {
                    self.queue_mut(class).remove(pos);
                }
                self.queued_bytes[class as usize] -= len as u64;
                (rel, len)
            }
        };
        let req = self.req(idx);
        let key = req.key;
        let file = usize::from(req.file);
        let chunk_index = rel / req.chunk;
        let offset = req.start + rel as u64;
        let buffer = req.buffer.as_mut().expect("a queued request holds its buffer");
        // SAFETY: `rel + len <= total <= buffer.len()` (checked at submit),
        // so the pointer stays inside the buffer.
        let ptr = unsafe { buffer.as_mut_ptr().add(rel) };
        self.in_flight += 1;
        self.started += 1;
        self.peak_in_flight = self.peak_in_flight.max(self.in_flight);
        self.drives[usize::from(copy.drive)].started(class, len, now);
        if let Some(trace) = &mut self.trace {
            trace.push((key, chunk_index));
        }
        let file = &self.files[file];
        Some(Picked {
            req: idx,
            rel,
            len,
            class,
            copy: copy.index,
            fd: copy.fd,
            drive: copy.drive,
            started: now,
            offset,
            ptr,
            done: 0,
            file_end: file.size,
            block: file.block as usize,
        })
    }

    /// Whether the chunk, which ended in `result`, is to be read again from another copy of its
    /// file: its own copy did not give it, and there is another that still gives reads. The copy
    /// is dropped then: a drive that fails one read fails more, and each costs a step the
    /// drive's time to give up. The last copy is never dropped; its errors are its reads'.
    fn read_elsewhere(&mut self, chunk: &Picked, result: ChunkResult) -> bool {
        let why = match result {
            // No fault of the drive: another copy would fail the same way.
            ChunkResult::Errno(libc::ENOMEM | libc::EFAULT | libc::EINVAL) => return false,
            ChunkResult::Errno(errno) => std::io::Error::from_raw_os_error(errno).to_string(),
            // Short before the end the file had when it was opened: it was cut since.
            ChunkResult::Bytes(n)
                if n < chunk.len && chunk.offset + (n as u64) < chunk.file_end =>
            {
                "it ends before its size at the load".to_owned()
            }
            ChunkResult::Bytes(_) => return false,
        };
        let req = self.slab[chunk.req as usize].as_ref().expect("an indexed request exists");
        let (file, cancelled) = (usize::from(req.file), req.cancelled || req.error.is_some());
        // A copy of Ares's own stands in for a file only when it has all of it that is read.
        let another =
            |copy: &CopyRef| copy.index != chunk.copy && !copy.dropped && self.is_whole(copy);
        if !self.copies[file].iter().any(another) {
            return false;
        }
        if let Some(Some(own)) = self.own.get(usize::from(chunk.fd)) {
            own.give_up();
        }
        let copy = &mut self.copies[file][usize::from(chunk.copy)];
        if !std::mem::replace(&mut copy.dropped, true) {
            self.dropped.push(DroppedCopy {
                path: self.files[file].copies[usize::from(chunk.copy)].path.clone(),
                drive: DriveId(chunk.drive),
                offset: chunk.offset,
                why,
            });
        }
        !cancelled
    }

    /// A drive that no copy is read from any more has no pace: what adds the drives' throughputs
    /// up leaves it out. Asked after every chunk once a copy was dropped, as chunks that were at
    /// the drive by then still come back with data.
    fn forget_unused(&mut self, drive: u16) {
        if !self.dropped.is_empty()
            && !self.copies.iter().flatten().any(|c| c.drive == drive && !c.dropped)
        {
            let drive = &mut self.drives[usize::from(drive)];
            (drive.alone, drive.alone_short) = (Pace::default(), Pace::default());
            drive.shared = Throughput::default();
        }
    }

    /// A chunk came back.
    pub(crate) fn chunk_done(&mut self, chunk: &Picked, result: ChunkResult, now: Instant) {
        self.in_flight -= 1;
        let delivered = match result {
            ChunkResult::Bytes(n) => n,
            ChunkResult::Errno(_) => 0,
        };
        self.drives[usize::from(chunk.drive)].came_back(chunk, delivered, now);
        let idx = chunk.req;
        let elsewhere = self.read_elsewhere(chunk, result);
        self.forget_unused(chunk.drive);
        if elsewhere {
            self.again.push_back(Again { req: idx, rel: chunk.rel, len: chunk.len });
            return;
        }
        // Field-wise borrows: the path is only cloned when an error needs it.
        let req = self.slab[idx as usize].as_mut().expect("an indexed request exists");
        req.in_flight -= 1;
        let stop = match result {
            ChunkResult::Errno(errno) => {
                if req.error.is_none() {
                    req.error = Some(Error::Io {
                        path: self.files[usize::from(req.file)].copies[usize::from(chunk.copy)]
                            .path
                            .clone(),
                        offset: chunk.offset,
                        len: chunk.len,
                        source: std::io::Error::from_raw_os_error(errno),
                    });
                }
                true
            }
            ChunkResult::Bytes(n) => {
                req.device_bytes += n as u64;
                if n < chunk.len {
                    // The file ends here (the I/O thread reads a chunk that came back short
                    // on to the end, or gives up on one that brings nothing): chunks after
                    // this one read nothing, and the read is short if its wanted bytes are.
                    req.eof_at = req.eof_at.min(chunk.rel + n);
                    true
                } else {
                    false
                }
            }
        };
        if stop {
            self.stop_issuing(idx);
        }
        let req = self.req(idx);
        if req.in_flight == 0 && req.next == req.total {
            self.finish(idx, now);
        }
    }

    fn finish(&mut self, idx: u32, now: Instant) {
        let mut req = self.slab[idx as usize].take().expect("finishing a live request");
        self.free.push(idx);
        let file = &self.files[usize::from(req.file)];
        let wanted_end = req.skip + req.wanted;
        let result = if req.cancelled {
            Err(Error::Cancelled)
        } else if let Some(error) = req.error.take() {
            Err(error)
        } else if req.eof_at < wanted_end {
            Err(Error::ShortRead {
                path: file.path.clone(),
                offset: req.start + req.skip as u64,
                wanted: req.wanted,
                got: req.eof_at.saturating_sub(req.skip),
                size: file.size,
            })
        } else {
            Ok(())
        };
        let latency = now.saturating_duration_since(req.submitted_at);
        let ok = result.is_ok();
        let class = req.submitted_as;
        {
            let stats = self.stats_mut(class);
            stats.completed += 1;
            stats.device_bytes += req.device_bytes;
            if ok {
                stats.bytes += req.wanted as u64;
            } else if !req.cancelled {
                stats.failed += 1;
            }
        }
        if ok {
            match class {
                Class::Demand => self.demand_latency.record(latency),
                Class::Prefetch => self.prefetch_latency.record(latency),
            }
        }
        let order = self.order;
        self.order += 1;
        self.keys.insert(req.key, KeyState::Done { cancelled: req.cancelled });
        self.done.push_back(Completion {
            key: req.key,
            class,
            promoted: req.promoted,
            result,
            buffer: req.buffer.take().expect("a request holds its buffer until it finishes"),
            skip: req.skip,
            len: if ok { req.wanted } else { 0 },
            latency,
            order,
        });
        self.news = true;
    }

    /// Cancels everything that has not started, at shutdown. Reads with
    /// chunks at the device finish when those come back.
    pub(crate) fn cancel_queued(&mut self, now: Instant) {
        let queued: Vec<u32> = self.demand.iter().chain(&self.prefetch).copied().collect();
        for idx in queued {
            let key = self.req(idx).key;
            let _ = self.cancel(key, now);
        }
        for again in std::mem::take(&mut self.again) {
            let key = self.req(again.req).key;
            let _ = self.cancel(key, now);
            let req = self.req(again.req);
            req.in_flight -= 1;
            if req.in_flight == 0 {
                self.finish(again.req, now);
            }
        }
    }

    /// The ring failed for good and its worker has been torn down, so the
    /// kernel is done with every submitted buffer. Every live read completes
    /// with the reason, and from now on nothing is accepted. A read with
    /// chunks at the device gets a zero-length placeholder in its completion
    /// instead of its original incompletely filled buffer (an owned allocation
    /// is leaked; a lent handle is dropped now that its memory is safe).
    pub(crate) fn fail(&mut self, why: String, now: Instant) {
        self.again.clear();
        for idx in 0..self.slab.len() as u32 {
            if self.slab[idx as usize].is_none() {
                continue;
            }
            self.stop_issuing(idx);
            let req = self.req(idx);
            if req.in_flight > 0 {
                if let Some(buffer) = req.buffer.take()
                    && buffer.is_owned()
                {
                    // Leak an owned allocation rather than freeing it, in case
                    // a later path left the kernel with the old pointer. A
                    // lent buffer owns nothing: dropping its handle ends the
                    // loan safely now that the ring has been torn down.
                    std::mem::forget(buffer);
                }
                req.buffer = Some(Buffer::aligned(0, 1));
            }
            req.error = Some(Error::Stopped(why.clone()));
            self.finish(idx, now);
        }
        self.in_flight = 0;
        for drive in &mut self.drives {
            drive.in_flight = 0;
            drive.in_flight_prefetch = 0;
            drive.bytes_in_flight = 0;
            drive.busy_since = None;
        }
        self.failed = Some(why);
        self.news = true;
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.in_flight
    }

    pub(crate) fn is_known(&self, key: Key) -> bool {
        self.keys.contains_key(&key)
    }

    pub(crate) fn is_done(&self, key: Key) -> bool {
        matches!(self.keys.get(&key), Some(KeyState::Done { .. }))
    }

    /// Takes the completion of `key` out of the queue of finished reads.
    pub(crate) fn take_done(&mut self, key: Key) -> Option<Completion> {
        let pos = self.done.iter().position(|c| c.key == key)?;
        self.keys.remove(&key);
        self.done.remove(pos)
    }

    pub(crate) fn take_next_done(&mut self) -> Option<Completion> {
        let completion = self.done.pop_front()?;
        self.keys.remove(&completion.key);
        Some(completion)
    }

    pub(crate) fn take_all_done(&mut self, out: &mut Vec<Completion>) -> usize {
        let n = self.done.len();
        for completion in self.done.drain(..) {
            self.keys.remove(&completion.key);
            out.push(completion);
        }
        n
    }

    pub(crate) fn trace(&self) -> Vec<(Key, usize)> {
        self.trace.clone().unwrap_or_default()
    }

    /// The copies that stopped giving reads, in the order they were dropped.
    pub(crate) fn dropped(&self) -> &[DroppedCopy] {
        &self.dropped
    }

    /// What each drive has done until `now`, in the order of the drives.
    pub(crate) fn drive_stats(&self, now: Instant) -> Vec<DriveStats> {
        let busy = |d: &Drive| {
            d.busy
                + d.busy_since.map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
        };
        let stats = |d: &Drive| DriveStats {
            busy: busy(d),
            demand_chunks: d.demand_chunks,
            demand_time: d.demand_time,
            chunks: d.chunks,
            bytes: d.bytes,
            in_flight: d.in_flight,
            peak_in_flight: d.peak_in_flight,
            alone_ns_per_mib: d.alone.get_or(d.alone_short),
            shared_ns_per_mib: d.shared.pace.ns_per_mib,
        };
        self.drives.iter().map(stats).collect()
    }

    /// Counters, and the latency windows to sort outside the lock.
    pub(crate) fn stats(&self) -> (Stats, [(u64, Vec<u64>); 2]) {
        let stats = Stats {
            demand: self.demand_stats,
            prefetch: self.prefetch_stats,
            cancelled: self.cancelled,
            promoted: self.promoted,
            queued_demand: self.demand.len(),
            queued_prefetch: self.prefetch.len(),
            in_flight: self.in_flight,
            peak_in_flight: self.peak_in_flight,
            outstanding: self.keys.len(),
            ..Stats::default()
        };
        (stats, [self.demand_latency.snapshot(), self.prefetch_latency.snapshot()])
    }
}

/// Fills in the latency percentiles of a snapshot.
pub(crate) fn finish_stats((mut stats, windows): (Stats, [(u64, Vec<u64>); 2])) -> Stats {
    let [demand, prefetch] = windows;
    stats.demand_latency = summarize(demand);
    stats.prefetch_latency = summarize(prefetch);
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::{BufferedReason, CopyInfo, DriveId, FileId, IoMode};
    use std::path::PathBuf;

    const BLOCK: u64 = 512;

    /// A file of 1 MiB with one copy on each of `drives`.
    fn file_on(name: &str, drives: &[u16]) -> FileInfo {
        let mode = IoMode::Buffered(BufferedReason::Disabled);
        let mut file =
            FileInfo::single(PathBuf::from(name), 1 << 20, mode, None, BLOCK, DriveId(drives[0]));
        for drive in &drives[1..] {
            file.copies.push(CopyInfo {
                path: PathBuf::from(format!("{name}.copy-on-{drive}")),
                mode,
                direct_align: None,
                drive: DriveId(*drive),
            });
        }
        file
    }

    fn sched_of(files: Vec<FileInfo>, depth: usize, prefetch_depth: usize) -> Sched {
        let limits = Limits { depth, prefetch_depth, prefetch_chunk: 1024, demand_chunk: 1 << 20 };
        Sched::new(limits, files.into(), Vec::new(), true)
    }

    /// One file on one drive.
    fn sched(depth: usize, prefetch_depth: usize) -> Sched {
        sched_of(vec![file_on("test.bin", &[0])], depth, prefetch_depth)
    }

    fn read(key: Key, class: Class, offset: u64, len: usize) -> Read {
        Read {
            key,
            file: FileId(0),
            offset,
            len,
            class,
            // Tests of the queues never start real reads, so the memory is
            // never written; it only has to exist and be aligned.
            buffer: Buffer::aligned(len + 2 * BLOCK as usize, BLOCK as usize),
        }
    }

    /// Starts every chunk that may start and reports them as (key, chunk).
    fn drain_starts(s: &mut Sched) -> Vec<(Key, usize)> {
        let mut started = Vec::new();
        while let Some(p) = s.take_chunk(Instant::now()) {
            let key = s.req(p.req).key;
            started.push((key, p.rel / s.req(p.req).chunk));
            s.chunk_done(&p, ChunkResult::Bytes(p.len), Instant::now());
        }
        assert_eq!(s.queued_bytes, [0, 0], "nothing waits any more");
        started
    }

    #[test]
    fn demand_reads_start_before_every_prefetch_chunk() {
        let mut s = sched(4, 4);
        s.submit(read(1, Class::Prefetch, 0, 4096), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 8192, 512), Instant::now()).unwrap();
        s.submit(read(3, Class::Demand, 9000, 512), Instant::now()).unwrap();
        let started = drain_starts(&mut s);
        let mut want = vec![(2, 0), (3, 0)];
        want.extend((0..4).map(|c| (1, c)));
        assert_eq!(started, want, "demand first (FIFO), then the prefetch chunk by chunk");
    }

    #[test]
    fn a_prefetch_is_cut_into_chunks_and_a_demand_read_is_not() {
        let mut s = sched(4, 4);
        s.submit(read(1, Class::Prefetch, 0, 4096), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 0, 4096), Instant::now()).unwrap();
        assert_eq!(drain_starts(&mut s), [(2, 0), (1, 0), (1, 1), (1, 2), (1, 3)]);
    }

    #[test]
    fn the_prefetch_limit_keeps_room_for_demand() {
        let mut s = sched(8, 2);
        s.submit(read(1, Class::Prefetch, 0, 8192), Instant::now()).unwrap();
        let a = s.take_chunk(Instant::now()).unwrap();
        let b = s.take_chunk(Instant::now()).unwrap();
        assert!(
            s.take_chunk(Instant::now()).is_none(),
            "only two prefetch chunks may be at the device"
        );
        // A demand read still starts at once, though prefetch is at its limit.
        s.submit(read(2, Class::Demand, 0, 512), Instant::now()).unwrap();
        assert!(s.startable());
        let d = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(s.req(d.req).key, 2);
        s.chunk_done(&a, ChunkResult::Bytes(a.len), Instant::now());
        assert!(!s.startable(), "beside a demand chunk a prefetch has half the depth");
        s.chunk_done(&d, ChunkResult::Bytes(d.len), Instant::now());
        assert!(s.startable(), "a finished prefetch chunk frees a prefetch slot");
        s.chunk_done(&b, ChunkResult::Bytes(b.len), Instant::now());
    }

    #[test]
    fn beside_a_demand_chunk_prefetches_have_half_the_depth() {
        let mut s = sched(16, 4);
        s.submit(read(1, Class::Prefetch, 0, 16 * 1024), Instant::now()).unwrap();
        let mut prefetches: Vec<_> =
            (0..4).map(|_| s.take_chunk(Instant::now()).unwrap()).collect();
        assert!(s.take_chunk(Instant::now()).is_none(), "four prefetch chunks while alone");
        s.submit(read(2, Class::Demand, 0, 512), Instant::now()).unwrap();
        let demand = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(s.req(demand.req).key, 2);
        // The four that were there stay; as they come back, only two follow them while the
        // demand chunk is at the drive.
        for chunk in prefetches.drain(..) {
            s.chunk_done(&chunk, ChunkResult::Bytes(chunk.len), Instant::now());
        }
        let beside: Vec<_> = std::iter::from_fn(|| s.take_chunk(Instant::now())).collect();
        assert_eq!(beside.len(), 2, "two prefetch chunks beside a demand chunk");
        s.chunk_done(&demand, ChunkResult::Bytes(demand.len), Instant::now());
        let after: Vec<_> = std::iter::from_fn(|| s.take_chunk(Instant::now())).collect();
        assert_eq!(after.len(), 2, "the whole depth again when the demand read is back");
        for chunk in beside.iter().chain(&after) {
            s.chunk_done(chunk, ChunkResult::Bytes(chunk.len), Instant::now());
        }
    }

    #[test]
    fn the_total_depth_is_a_hard_limit() {
        let mut s = sched(2, 2);
        for key in 0..5 {
            s.submit(read(key, Class::Demand, 0, 512), Instant::now()).unwrap();
        }
        assert!(s.take_chunk(Instant::now()).is_some());
        assert!(s.take_chunk(Instant::now()).is_some());
        assert!(s.take_chunk(Instant::now()).is_none());
        assert_eq!(s.in_flight(), 2);
    }

    #[test]
    fn promotion_moves_the_remaining_chunks_ahead_of_other_prefetches() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Prefetch, 0, 2048), Instant::now()).unwrap();
        s.submit(read(2, Class::Prefetch, 0, 2048), Instant::now()).unwrap();
        s.submit(read(3, Class::Demand, 0, 512), Instant::now()).unwrap();
        // One chunk of the first prefetch goes out before anything is decided.
        let first = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(s.req(first.req).key, 3, "the demand read is first");
        s.chunk_done(&first, ChunkResult::Bytes(first.len), Instant::now());
        let second = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(s.req(second.req).key, 1);
        s.chunk_done(&second, ChunkResult::Bytes(second.len), Instant::now());

        assert_eq!(s.promote(2).unwrap(), Promote::Promoted);
        assert_eq!(s.promote(2).unwrap(), Promote::AlreadyDemand);
        let rest = drain_starts(&mut s);
        assert_eq!(rest, [(2, 0), (2, 1), (1, 1)], "promoted chunks first");
        assert_eq!(s.stats().0.promoted, 1);
    }

    #[test]
    fn promoted_reads_queue_behind_waiting_demand_reads() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Prefetch, 0, 1024), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 0, 512), Instant::now()).unwrap();
        s.promote(1).unwrap();
        let started = drain_starts(&mut s);
        assert_eq!(started, [(2, 0), (1, 0)]);
    }

    #[test]
    fn cancelling_a_queued_read_completes_it_at_once_and_returns_the_buffer() {
        let mut s = sched(1, 1);
        let r = read(7, Class::Prefetch, 0, 4096);
        let ptr = r.buffer.as_ptr();
        s.submit(r, Instant::now()).unwrap();
        assert_eq!(s.cancel(7, Instant::now()).unwrap(), Cancel::Cancelled);
        let c = s.take_done(7).expect("completed without any chunk running");
        assert!(matches!(c.result, Err(Error::Cancelled)));
        assert_eq!(c.buffer.as_ptr(), ptr);
        assert!(c.data().is_empty());
        assert!(drain_starts(&mut s).is_empty());
        assert_eq!(s.stats().0.cancelled, 1);
    }

    #[test]
    fn cancelling_a_running_read_waits_for_its_chunks_and_stops_the_rest() {
        let mut s = sched(2, 2);
        s.submit(read(7, Class::Prefetch, 0, 4096), Instant::now()).unwrap();
        let a = s.take_chunk(Instant::now()).unwrap();
        let b = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(s.cancel(7, Instant::now()).unwrap(), Cancel::Cancelled);
        assert!(s.take_done(7).is_none(), "two chunks are still at the device");
        assert!(s.take_chunk(Instant::now()).is_none(), "the rest of the read is not started");
        s.chunk_done(&a, ChunkResult::Bytes(a.len), Instant::now());
        assert!(s.take_done(7).is_none());
        s.chunk_done(&b, ChunkResult::Bytes(b.len), Instant::now());
        let c = s.take_done(7).unwrap();
        assert!(matches!(c.result, Err(Error::Cancelled)));
        assert_eq!(s.trace(), [(7, 0), (7, 1)]);
    }

    /// #267: a second cancel of a read that the first cancel finished answered `TooLate`, yet
    /// the read's completion is `Cancelled`: a caller told "too late" waits for data that never
    /// comes. The answer stays the same.
    #[test]
    fn a_cancelled_read_that_has_finished_is_cancelled_when_asked_again() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Prefetch, 0, 512), Instant::now()).unwrap();
        assert_eq!(s.cancel(1, Instant::now()).unwrap(), Cancel::Cancelled);
        assert!(s.is_done(1), "nothing was at the device: it finished at once");
        assert_eq!(s.cancel(1, Instant::now()).unwrap(), Cancel::Cancelled);
        assert_eq!(s.promote(1).unwrap(), Promote::TooLate);
        assert!(matches!(s.take_done(1).unwrap().result, Err(Error::Cancelled)));
    }

    #[test]
    fn a_finished_read_cannot_be_cancelled_or_promoted() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Prefetch, 0, 512), Instant::now()).unwrap();
        drain_starts(&mut s);
        assert_eq!(s.cancel(1, Instant::now()).unwrap(), Cancel::TooLate);
        assert_eq!(s.promote(1).unwrap(), Promote::TooLate);
        assert!(matches!(s.cancel(99, Instant::now()), Err(Error::UnknownKey(99))));
        assert!(matches!(s.promote(99), Err(Error::UnknownKey(99))));
        assert!(s.take_done(1).unwrap().result.is_ok());
        assert!(matches!(s.cancel(1, Instant::now()), Err(Error::UnknownKey(1))));
    }

    #[test]
    fn a_short_chunk_ends_the_read_and_fails_it_when_the_data_is_missing() {
        let mut s = sched(4, 4);
        // 3072 bytes wanted in three chunks of 1024; the file ends after
        // 1500 bytes, inside the second chunk.
        s.submit(read(1, Class::Prefetch, 0, 3072), Instant::now()).unwrap();
        let a = s.take_chunk(Instant::now()).unwrap();
        let b = s.take_chunk(Instant::now()).unwrap();
        s.chunk_done(&a, ChunkResult::Bytes(a.len), Instant::now());
        s.chunk_done(&b, ChunkResult::Bytes(1500 - a.len), Instant::now());
        assert!(
            s.take_chunk(Instant::now()).is_none(),
            "nothing after the end of the file is read"
        );
        let c = s.take_done(1).unwrap();
        match c.result {
            Err(Error::ShortRead { wanted: 3072, got: 1500, size: 1048576, .. }) => {}
            other => panic!("unexpected {other:?}"),
        }
        assert!(c.data().is_empty());
    }

    #[test]
    fn a_short_chunk_past_the_wanted_bytes_is_fine() {
        let mut s = sched(4, 4);
        // 600 bytes wanted at offset 100: the span is [0, 1024); the file
        // ends at 800, inside the last block, after the wanted bytes.
        s.submit(read(1, Class::Demand, 100, 600), Instant::now()).unwrap();
        let p = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(p.len, 1024);
        s.chunk_done(&p, ChunkResult::Bytes(800), Instant::now());
        let c = s.take_done(1).unwrap();
        assert!(c.result.is_ok());
        assert_eq!((c.skip, c.len), (100, 600));
    }

    #[test]
    fn an_io_error_fails_only_its_read() {
        let mut s = sched(4, 4);
        s.submit(read(1, Class::Demand, 0, 512), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 512, 512), Instant::now()).unwrap();
        let a = s.take_chunk(Instant::now()).unwrap();
        let b = s.take_chunk(Instant::now()).unwrap();
        s.chunk_done(&a, ChunkResult::Errno(libc::EIO), Instant::now());
        s.chunk_done(&b, ChunkResult::Bytes(b.len), Instant::now());
        let (c1, c2) = (s.take_done(1).unwrap(), s.take_done(2).unwrap());
        assert!(matches!(c1.result, Err(Error::Io { .. })));
        assert!(c2.result.is_ok());
        let stats = s.stats().0;
        assert_eq!((stats.demand.completed, stats.demand.failed), (2, 1));
    }

    #[test]
    fn submit_checks_buffer_key_and_file() {
        let mut s = sched(1, 1);
        let mut small = read(1, Class::Demand, 100, 600);
        small.buffer = Buffer::aligned(512, 512);
        let rejected = s.submit(small, Instant::now()).unwrap_err();
        assert!(matches!(rejected.error, Error::BufferTooSmall { need: 1024, have: 512, .. }));
        assert_eq!(rejected.read.buffer.len(), 512, "the buffer comes back");

        let mut off = read(1, Class::Demand, 0, 100);
        let mut backing = vec![0u8; 2048];
        // SAFETY: one byte into `backing`, which outlives the buffer; the
        // scheduler only looks at the address in this test.
        off.buffer = unsafe { Buffer::from_raw(backing.as_mut_ptr().add(1), 1024) };
        assert!(matches!(
            s.submit(off, Instant::now()).unwrap_err().error,
            Error::BufferMisaligned { .. }
        ));

        s.submit(read(1, Class::Demand, 0, 100), Instant::now()).unwrap();
        assert!(matches!(
            s.submit(read(1, Class::Demand, 0, 100), Instant::now()).unwrap_err().error,
            Error::DuplicateKey(1)
        ));
        let mut other = read(2, Class::Demand, 0, 100);
        other.file = FileId(3);
        assert!(matches!(
            s.submit(other, Instant::now()).unwrap_err().error,
            Error::UnknownFile(FileId(3), 1)
        ));
    }

    #[test]
    fn a_key_is_free_again_once_its_completion_is_taken() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Demand, 0, 100), Instant::now()).unwrap();
        drain_starts(&mut s);
        assert!(s.submit(read(1, Class::Demand, 0, 100), Instant::now()).is_err());
        s.take_done(1).unwrap();
        s.submit(read(1, Class::Demand, 0, 100), Instant::now()).unwrap();
    }

    #[test]
    fn an_empty_read_completes_without_touching_the_device() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Demand, 4000, 0), Instant::now()).unwrap();
        let c = s.take_done(1).unwrap();
        assert!(c.result.is_ok());
        assert!(c.data().is_empty());
        assert!(s.trace().is_empty());
    }

    #[test]
    fn the_failure_of_the_ring_completes_queued_reads_and_refuses_new_ones() {
        let mut s = sched(1, 1);
        s.submit(read(1, Class::Demand, 0, 100), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 0, 100), Instant::now()).unwrap();
        let running = s.take_chunk(Instant::now()).unwrap();
        s.fail("test".into(), Instant::now());
        assert!(matches!(s.take_done(2).unwrap().result, Err(Error::Stopped(_))));
        let one = s.take_done(1).expect("an in-flight read completes on failure");
        assert!(matches!(one.result, Err(Error::Stopped(_))));
        assert_eq!(one.buffer.len(), 0, "the original buffer stays leaked, not returned");
        assert!(one.data().is_empty());
        assert!(s.take_done(1).is_none(), "the key is freed after its synthetic completion");
        assert!(s.news, "waiters are told that the failed reads completed");
        assert!(matches!(
            s.submit(read(3, Class::Demand, 0, 100), Instant::now()).unwrap_err().error,
            Error::Stopped(_)
        ));
        let _ = running;
    }

    #[test]
    fn completions_are_numbered_in_the_order_reads_finish() {
        let mut s = sched(2, 2);
        s.submit(read(1, Class::Demand, 0, 512), Instant::now()).unwrap();
        s.submit(read(2, Class::Demand, 0, 512), Instant::now()).unwrap();
        let (a, b) = (s.take_chunk(Instant::now()).unwrap(), s.take_chunk(Instant::now()).unwrap());
        // The second read comes back first.
        s.chunk_done(&b, ChunkResult::Bytes(b.len), Instant::now());
        s.chunk_done(&a, ChunkResult::Bytes(a.len), Instant::now());
        assert_eq!(s.take_done(2).unwrap().order, 0);
        assert_eq!(s.take_done(1).unwrap().order, 1);
    }

    #[test]
    fn statistics_count_per_class() {
        let mut s = sched(4, 4);
        s.submit(read(1, Class::Demand, 100, 600), Instant::now()).unwrap();
        s.submit(read(2, Class::Prefetch, 0, 2048), Instant::now()).unwrap();
        s.submit(read(3, Class::Prefetch, 0, 2048), Instant::now()).unwrap();
        s.cancel(3, Instant::now()).unwrap();
        s.promote(2).unwrap();
        drain_starts(&mut s);
        let st = s.stats().0;
        assert_eq!((st.demand.requests, st.demand.completed, st.demand.bytes), (1, 1, 600));
        assert_eq!(st.demand.device_bytes, 1024);
        assert_eq!((st.prefetch.requests, st.prefetch.completed, st.prefetch.bytes), (2, 2, 2048));
        assert_eq!((st.cancelled, st.promoted), (1, 1));
        assert_eq!((st.queued_demand, st.queued_prefetch, st.in_flight), (0, 0, 0));
        assert_eq!(st.outstanding, 3, "completions not yet taken still hold their keys");
        let latency = finish_stats(s.stats()).demand_latency;
        assert_eq!(latency.total, 1);
    }

    // ---- several drives ----

    use std::time::Duration;

    /// Starts every chunk that may start, without finishing any, and returns
    /// them.
    fn start_all(s: &mut Sched, now: Instant) -> Vec<Picked> {
        std::iter::from_fn(|| s.take_chunk(now)).collect()
    }

    fn demand(key: Key, file: u16, len: usize) -> Read {
        let mut r = read(key, Class::Demand, 0, len);
        r.file = FileId(file);
        r
    }

    #[test]
    fn every_drive_has_a_depth_of_its_own() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 2, 2);
        for key in 0..6 {
            s.submit(demand(key, 0, 512), Instant::now()).unwrap();
        }
        let started = start_all(&mut s, Instant::now());
        assert_eq!(started.len(), 4, "two chunks at each of the two drives");
        let at = |drive| started.iter().filter(|p| p.drive == drive).count();
        assert_eq!((at(0), at(1)), (2, 2));
        assert_eq!(s.in_flight(), 4);
        assert!(!s.startable());
        // A chunk that comes back frees a place at its own drive only.
        s.chunk_done(&started[0], ChunkResult::Bytes(512), Instant::now());
        let next = s.take_chunk(Instant::now()).unwrap();
        assert_eq!(next.drive, started[0].drive);
        assert!(s.take_chunk(Instant::now()).is_none());
    }

    #[test]
    fn chunks_of_a_file_with_copies_spread_over_idle_drives_from_the_first() {
        // Nothing has been measured yet: the bytes at each drive decide, so
        // the chunks alternate, starting with the first copy.
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 8, 8);
        for key in 0..6 {
            s.submit(demand(key, 0, 512), Instant::now()).unwrap();
        }
        let drives: Vec<u16> = start_all(&mut s, Instant::now()).iter().map(|p| p.drive).collect();
        assert_eq!(drives, [0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn each_copy_is_read_through_its_own_descriptor() {
        // Two files of two copies: descriptors 0 and 1 are the copies of the
        // first file, 2 and 3 those of the second, on drives 0 and 1 each.
        let files = vec![file_on("a.bin", &[0, 1]), file_on("b.bin", &[0, 1])];
        let mut s = sched_of(files, 8, 8);
        for (key, file) in [(0, 0), (1, 0), (2, 1), (3, 1)] {
            s.submit(demand(key, file, 512), Instant::now()).unwrap();
        }
        let started = start_all(&mut s, Instant::now());
        let seen: Vec<(u16, u16, u16)> = started.iter().map(|p| (p.fd, p.copy, p.drive)).collect();
        assert_eq!(seen, [(0, 0, 0), (1, 1, 1), (2, 0, 0), (3, 1, 1)]);
    }

    /// A file with a copy on each of two drives, and a file on each drive
    /// alone, with which a test puts chunks on the drive it wants: files 0
    /// (both), 1 (drive 0 only) and 2 (drive 1 only).
    fn mirrored_and_one_on_each() -> Sched {
        let files =
            vec![file_on("model.bin", &[0, 1]), file_on("on0.bin", &[0]), file_on("on1.bin", &[1])];
        sched_of(files, 64, 64)
    }

    /// Runs `n` chunks of 512 bytes at once on the drive of `file`, all of
    /// which come back `took` after `at`.
    fn measure(s: &mut Sched, file: u16, n: u64, at: Instant, took: Duration) {
        for key in 0..n {
            s.submit(demand(10_000 + key, file, 512), at).unwrap();
        }
        let started = start_all(s, at);
        assert_eq!(started.len() as u64, n);
        for p in &started {
            s.chunk_done(p, ChunkResult::Bytes(512), at + took);
        }
        for key in 0..n {
            s.take_done(10_000 + key).unwrap();
        }
    }

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn a_drive_is_measured_alone_and_under_load() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        // One chunk alone at drive 0 takes 1 ms: 4 ms per MiB, as one of 256 KiB.
        measure(&mut s, 1, 1, t0, MS);
        let stats = s.drive_stats(Instant::now());
        assert_eq!((stats[0].alone_ns_per_mib, stats[0].shared_ns_per_mib), (4_000_000, 0));
        assert_eq!((stats[1].alone_ns_per_mib, stats[1].shared_ns_per_mib), (0, 0));
        // Three at once are back after 6 ms: 2 ms for each.
        measure(&mut s, 1, 3, t0 + 10 * MS, 6 * MS);
        let stats = s.drive_stats(Instant::now());
        assert_eq!(stats[0].alone_ns_per_mib, 4_000_000, "unchanged");
        assert_eq!(stats[0].shared_ns_per_mib, 2 * 32_000_000);
        assert_eq!((stats[0].chunks, stats[0].bytes), (4, 4 * 512));
    }

    #[test]
    fn a_single_read_goes_to_the_drive_that_is_faster_alone() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, 3 * MS);
        measure(&mut s, 2, 1, t0, MS);
        for key in 0..3 {
            let at = t0 + (10 + 2 * key as u32) * MS;
            s.submit(demand(key, 0, 512), at).unwrap();
            let p = s.take_chunk(at).unwrap();
            assert_eq!(p.drive, 1, "the second drive answers a lone read in a third of the time");
            s.chunk_done(&p, ChunkResult::Bytes(512), at + MS);
        }
    }

    #[test]
    fn under_load_the_drives_share_the_chunks_by_their_throughput() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        // Three chunks at once: back after 2 ms at drive 0, after 7.5 ms at drive 1.
        measure(&mut s, 1, 3, t0, 2 * MS);
        measure(&mut s, 2, 3, t0, 15 * MS / 2);
        let stats = s.drive_stats(Instant::now());
        let slower = stats[1].shared_ns_per_mib as f64 / stats[0].shared_ns_per_mib as f64;
        assert!((slower - 3.75).abs() < 0.001, "{slower}");
        // Eight chunks of the mirrored file at once: drive 0 takes chunks
        // until a fourth there would take longer than a first at drive 1.
        let t1 = t0 + 10 * MS;
        for key in 0..8 {
            s.submit(demand(key, 0, 512), t1).unwrap();
        }
        let drives: Vec<u16> = start_all(&mut s, t1).iter().map(|p| p.drive).collect();
        assert_eq!(drives, [0, 0, 0, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn a_drive_that_has_not_been_measured_is_tried() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        // Drive 0 is known alone; drive 1 not at all, so a lone read tries it.
        measure(&mut s, 1, 1, t0, MS);
        let t1 = t0 + 5 * MS;
        s.submit(demand(0, 0, 512), t1).unwrap();
        let p = s.take_chunk(t1).unwrap();
        assert_eq!(p.drive, 1);
        // It turns out three times as slow, and the next lone read knows.
        s.chunk_done(&p, ChunkResult::Bytes(512), t1 + 3 * MS);
        let t2 = t1 + 5 * MS;
        s.submit(demand(1, 0, 512), t2).unwrap();
        let p = s.take_chunk(t2).unwrap();
        assert_eq!(p.drive, 0);
        s.chunk_done(&p, ChunkResult::Bytes(512), t2 + MS);

        // Neither drive has been measured under load, so each is taken to serve one chunk after
        // the other.
        let t3 = t2 + 5 * MS;
        for key in 10..16 {
            s.submit(demand(key, 0, 512), t3).unwrap();
        }
        let started = start_all(&mut s, t3);
        // A third chunk at drive 0 is expected in 3 ms, as a first at drive 1, which has less.
        let drives: Vec<u16> = started.iter().map(|p| p.drive).collect();
        assert_eq!(drives, [0, 0, 1, 0, 0, 0]);
        // The five at drive 0 come back together after 3 ms: it is faster under load than one
        // after the other.
        for p in &started {
            s.chunk_done(p, ChunkResult::Bytes(512), t3 + 3 * MS);
        }
        assert_eq!(s.drive_stats(t3)[0].shared_ns_per_mib, 32_000_000 * 3 / 5);
    }

    #[test]
    fn a_drive_nobody_measured_does_not_take_a_whole_burst() {
        // Three drives, of which the third is new: it is tried with one chunk, and the rest
        // of the burst counts on it only as on the fastest of the others.
        let files = vec![
            file_on("model.bin", &[0, 1, 2]),
            file_on("on0.bin", &[0]),
            file_on("on1.bin", &[1]),
        ];
        let mut s = sched_of(files, 64, 64);
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, MS);
        measure(&mut s, 2, 1, t0, 2 * MS);
        for key in 0..10 {
            s.submit(demand(key, 0, 512), t0 + 5 * MS).unwrap();
        }
        let started = start_all(&mut s, t0 + 5 * MS);
        let at = |drive| started.iter().filter(|p| p.drive == drive).count();
        assert_eq!(started[0].drive, 2, "tried at once");
        assert_eq!((at(0), at(1), at(2)), (4, 2, 4));
    }

    #[test]
    fn a_slower_drive_is_tried_again_after_a_while() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, MS);
        measure(&mut s, 2, 1, t0, 3 * MS);
        let lone = |s: &mut Sched, key: Key, at: Instant| {
            s.submit(demand(key, 0, 512), at).unwrap();
            let p = s.take_chunk(at).unwrap();
            s.chunk_done(&p, ChunkResult::Bytes(512), at + MS);
            p.drive
        };
        // The drive of 3 ms is left alone while its measurement counts, and while half of it
        // is still more than what the other takes.
        for (key, at) in [(0, 100), (1, 900), (2, 1700), (3, 2200)] {
            assert_eq!(lone(&mut s, key, t0 + at * MS), 0, "after {at} ms");
        }
        // Then it is tried, measured again (1 ms: it is as fast as the other now), and used.
        assert_eq!(lone(&mut s, 4, t0 + 2900 * MS), 1);
        let stats = s.drive_stats(t0);
        assert_eq!(stats[1].alone_ns_per_mib, 4_000_000, "replaced, not averaged in");
    }

    #[test]
    fn drives_that_rested_together_keep_their_proportions() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 3, t0, 2 * MS);
        measure(&mut s, 2, 3, t0, 15 * MS / 2);
        // A minute later the first burst is spread as it would have been at once.
        let t1 = t0 + 60_000 * MS;
        for key in 0..8 {
            s.submit(demand(key, 0, 512), t1).unwrap();
        }
        let started = start_all(&mut s, t1);
        assert_eq!(started.iter().filter(|p| p.drive == 0).count(), 7);
    }

    #[test]
    fn after_a_pause_a_slow_drive_gets_one_chunk_to_be_tried_and_no_more() {
        let mib_s = [3000.0, 180.0];
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 32, 4);
        let mut at = Instant::now();
        for _ in 0..20 {
            at += run_on(&mut s, &mib_s, 64, 1 << 19, at) + MS;
        }
        // A chunk takes the slow drive 2.8 ms and the fast one 0.17; the discount for age ends
        // for the fast drive when its first chunk is back.
        for pause in [5, 20, 60] {
            at += Duration::from_secs(pause);
            for reads in [8, 64, 8, 64] {
                let took = run_on(&mut s, &mib_s, reads, 1 << 19, at);
                let fast = Duration::from_secs_f64(reads as f64 * 0.5 / mib_s[0]);
                assert!(took < fast + 6 * MS, "{reads} reads after {pause} s: {took:?}");
                at += took + MS;
            }
        }
    }

    #[test]
    fn a_drive_that_falls_silent_gets_no_more_while_another_answers() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, MS);
        measure(&mut s, 2, 1, t0, 2 * MS);
        let t1 = t0 + 10 * MS;
        s.submit(demand(0, 0, 512), t1).unwrap();
        assert_eq!(s.take_chunk(t1).unwrap().drive, 0);
        // 50 ms later that chunk is not back: a second one would be expected in 2 ms by the
        // drive's pace, but the drive is late by far more than the other takes.
        let t2 = t1 + 50 * MS;
        s.submit(demand(1, 0, 512), t2).unwrap();
        assert_eq!(s.take_chunk(t2).unwrap().drive, 1);
    }

    #[test]
    fn a_long_chunk_at_a_drive_counts_by_its_bytes() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, MS);
        measure(&mut s, 2, 1, t0, MS);
        let t1 = t0 + 10 * MS;
        // One chunk of 1 MiB at drive 0, then four of 64 KiB: all go to drive 1, which has
        // fewer bytes though more chunks.
        s.submit(demand(0, 1, 1 << 20), t1).unwrap();
        for key in 1..5 {
            s.submit(demand(key, 0, 64 << 10), t1).unwrap();
        }
        let drives: Vec<u16> = start_all(&mut s, t1).iter().map(|p| p.drive).collect();
        assert_eq!(drives, [0, 1, 1, 1, 1]);
    }

    #[test]
    fn a_short_chunk_does_not_make_a_drive_look_slow() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        // Both give 1 MiB in 1 ms, and drive 1 was slow with a chunk of 4 KiB since.
        for (file, len, us) in [(1, 1 << 20, 1000), (2, 1 << 20, 1000), (2, 4096, 50_000)] {
            s.submit(demand(file + len as u64, file as u16, len), t0).unwrap();
            let p = s.take_chunk(t0).unwrap();
            s.chunk_done(&p, ChunkResult::Bytes(p.len), t0 + Duration::from_micros(us));
        }
        for key in 10..26 {
            s.submit(demand(key, 0, 1 << 20), t0 + MS).unwrap();
        }
        let started = start_all(&mut s, t0 + MS);
        let second = started.iter().filter(|p| p.drive == 1).count();
        assert!((6..=10).contains(&second), "drive 1 got {second} of 16");
    }

    #[test]
    fn the_first_chunk_of_a_burst_that_ends_last_was_not_alone() {
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        measure(&mut s, 1, 1, t0, MS);
        let t1 = t0 + 10 * MS;
        for key in 0..20 {
            s.submit(demand(key, 1, 512), t1).unwrap();
        }
        let started = start_all(&mut s, t1);
        for (at, p) in started.iter().skip(1).chain(&started[..1]).enumerate() {
            s.chunk_done(p, ChunkResult::Bytes(512), t1 + (at as u32 + 1) * MS);
        }
        assert_eq!(s.drive_stats(t1)[0].alone_ns_per_mib, 4_000_000, "not 20 ms");
    }

    #[test]
    fn short_chunks_and_old_numbers_do_not_hide_what_is_queued() {
        // Drive 1 has only ever had short chunks to itself, a while ago; bursts of long ones
        // keep it measured. Its queue counts at its throughput all the same.
        let mut s = mirrored_and_one_on_each();
        let t0 = Instant::now();
        for (file, len) in [(1, 1 << 20), (2, 4096)] {
            s.submit(demand(file, file as u16, len), t0).unwrap();
            let p = s.take_chunk(t0).unwrap();
            s.chunk_done(&p, ChunkResult::Bytes(p.len), t0 + MS);
        }
        let t1 = t0 + 20_000 * MS;
        for file in [1, 2] {
            for key in 0..8 {
                s.submit(demand(100 * file + key, file as u16, 1 << 20), t1).unwrap();
            }
        }
        for (at, p) in start_all(&mut s, t1).iter().enumerate() {
            s.chunk_done(p, ChunkResult::Bytes(p.len), t1 + (at as u32 / 2 + 1) * MS);
        }
        let t2 = t1 + 10 * MS;
        for key in 1000..1032 {
            s.submit(demand(key, 0, 1 << 20), t2).unwrap();
        }
        let started = start_all(&mut s, t2);
        let second = started.iter().filter(|p| p.drive == 1).count();
        assert!((10..=22).contains(&second), "drive 1 got {second} of 32");
    }

    /// Reads `n` reads of `len` bytes of file 0, all submitted at once, from made-up drives
    /// that serve one chunk after the other at `mib_s`, and returns how long it took.
    fn run_on(s: &mut Sched, mib_s: &[f64], n: u64, len: usize, at: Instant) -> Duration {
        for key in 0..n {
            s.submit(demand(key, 0, len), at).unwrap();
        }
        let mut free = vec![at; mib_s.len()];
        let mut flying: Vec<(Instant, Picked)> = Vec::new();
        let mut now = at;
        loop {
            while let Some(p) = s.take_chunk(now) {
                let drive = usize::from(p.drive);
                let took = p.len as f64 / (mib_s[drive] * (1u64 << 20) as f64);
                free[drive] = free[drive].max(now) + Duration::from_secs_f64(took);
                flying.push((free[drive], p));
            }
            let Some(next) = (0..flying.len()).min_by_key(|i| flying[*i].0) else { break };
            let (done, p) = flying.swap_remove(next);
            now = done;
            s.chunk_done(&p, ChunkResult::Bytes(p.len), now);
        }
        for key in 0..n {
            assert!(s.take_done(key).unwrap().result.is_ok());
        }
        now - at
    }

    #[test]
    fn any_number_of_unequal_drives_add_up() {
        for mib_s in [
            vec![1200.0],
            vec![1200.0, 2000.0],
            vec![500.0, 3000.0, 1200.0],
            vec![2000.0, 2000.0, 100.0, 7000.0, 1200.0],
        ] {
            let drives: Vec<u16> = (0..mib_s.len() as u16).collect();
            let mut s = sched_of(vec![file_on("model.bin", &drives)], 32, 4);
            let t0 = Instant::now();
            // The first burst measures the drives.
            let first = run_on(&mut s, &mib_s, 40, 1 << 19, t0);
            let took = run_on(&mut s, &mib_s, 400, 1 << 19, t0 + first + MS);
            let best = Duration::from_secs_f64(200.0 / mib_s.iter().sum::<f64>());
            assert!(took < best * 23 / 20, "{mib_s:?}: {took:?}, all together {best:?}");
            // Few reads at once: never later than the fastest drive has them alone.
            let t1 = t0 + first + took + 2 * MS;
            let few = run_on(&mut s, &mib_s, 3, 1 << 19, t1);
            let fastest = mib_s.iter().fold(0.0f64, |a, b| a.max(*b));
            let alone = Duration::from_secs_f64(1.5 / fastest);
            assert!(few <= alone * 11 / 10, "{mib_s:?}: {few:?}, the fastest alone {alone:?}");
        }
    }

    #[test]
    fn a_copy_that_fails_is_dropped_and_its_read_comes_from_another() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1, 2])], 1, 1);
        for key in 0..3 {
            s.submit(demand(key, 0, 512), Instant::now()).unwrap();
        }
        let started = start_all(&mut s, Instant::now());
        assert_eq!(started.len(), 3);
        // The drives 0 and 1 fail; nothing is completed with an error.
        s.chunk_done(&started[0], ChunkResult::Errno(libc::EIO), Instant::now());
        s.chunk_done(&started[1], ChunkResult::Bytes(100), Instant::now());
        assert!(s.take_next_done().is_none());
        assert!(s.take_chunk(Instant::now()).is_none(), "drive 2 is the only one and full");
        s.chunk_done(&started[2], ChunkResult::Bytes(512), Instant::now());
        for key in [0, 1] {
            let p = s.take_chunk(Instant::now()).unwrap();
            assert_eq!((s.req(p.req).key, p.drive, p.copy, p.rel), (key, 2, 2, 0));
            s.chunk_done(&p, ChunkResult::Bytes(512), Instant::now());
        }
        for key in 0..3 {
            assert!(s.take_done(key).unwrap().result.is_ok());
        }
        let dropped: Vec<_> = s.dropped().iter().map(|d| (d.path.clone(), d.drive)).collect();
        let copies = [("model.bin", 0), ("model.bin.copy-on-1", 1)];
        assert_eq!(dropped, copies.map(|(path, drive)| (PathBuf::from(path), DriveId(drive))));
        assert_eq!(s.drive_stats(Instant::now())[0].alone_ns_per_mib, 0, "counts for no rate");
        // The last copy is not dropped: its error is the read's.
        s.submit(demand(9, 0, 512), Instant::now()).unwrap();
        let p = s.take_chunk(Instant::now()).unwrap();
        s.chunk_done(&p, ChunkResult::Errno(libc::EIO), Instant::now());
        match s.take_done(9).unwrap().result {
            Err(Error::Io { path, .. }) => assert_eq!(path, PathBuf::from("model.bin.copy-on-2")),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(s.dropped().len(), 2);
    }

    #[test]
    fn a_dropped_drive_has_no_pace_though_its_other_chunks_still_come_back() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 4, 4);
        let t0 = Instant::now();
        for key in 0..6 {
            s.submit(demand(key, 0, 512), t0).unwrap();
        }
        let started = start_all(&mut s, t0);
        let mut first = started.iter().filter(|p| p.drive == 0);
        s.chunk_done(first.next().unwrap(), ChunkResult::Errno(libc::EIO), t0 + MS);
        for (n, p) in first.enumerate() {
            s.chunk_done(p, ChunkResult::Bytes(p.len), t0 + (n as u32 + 2) * MS);
        }
        let stats = s.drive_stats(t0 + 9 * MS)[0];
        assert!(stats.bytes > 0, "they brought their bytes");
        assert_eq!((stats.alone_ns_per_mib, stats.shared_ns_per_mib), (0, 0));
    }

    #[test]
    fn a_read_with_a_chunk_to_read_again_can_be_cancelled_and_shut_down() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 4, 4);
        s.submit(read(1, Class::Prefetch, 0, 2048), Instant::now()).unwrap();
        let started = start_all(&mut s, Instant::now());
        assert_eq!(started.len(), 2);
        s.chunk_done(&started[0], ChunkResult::Errno(libc::EIO), Instant::now());
        s.chunk_done(&started[1], ChunkResult::Bytes(1024), Instant::now());
        s.cancel_queued(Instant::now());
        assert!(matches!(s.take_done(1).unwrap().result, Err(Error::Cancelled)));
        assert_eq!(s.in_flight(), 0);
        assert!(s.take_chunk(Instant::now()).is_none());
        // A chunk that fails after its read was cancelled is not read again.
        s.submit(read(2, Class::Demand, 0, 512), Instant::now()).unwrap();
        let p = s.take_chunk(Instant::now()).unwrap();
        s.cancel(2, Instant::now()).unwrap();
        s.chunk_done(&p, ChunkResult::Errno(libc::EIO), Instant::now());
        assert!(matches!(s.take_done(2).unwrap().result, Err(Error::Cancelled)));
    }

    #[test]
    fn a_read_whose_drive_is_busy_does_not_hold_up_one_for_an_idle_drive() {
        // Two files without copies, each on its own drive, as the parts of a
        // split model can be.
        let files = vec![file_on("part1.bin", &[0]), file_on("part2.bin", &[1])];
        let mut s = sched_of(files, 1, 1);
        s.submit(demand(1, 0, 512), Instant::now()).unwrap();
        s.submit(demand(2, 0, 512), Instant::now()).unwrap();
        s.submit(demand(3, 1, 512), Instant::now()).unwrap();
        let a = s.take_chunk(Instant::now()).unwrap();
        assert_eq!((s.req(a.req).key, a.drive), (1, 0));
        // Read 2 is older than read 3, but its drive is busy and the other is idle.
        let b = s.take_chunk(Instant::now()).unwrap();
        assert_eq!((s.req(b.req).key, b.drive), (3, 1));
        assert!(s.take_chunk(Instant::now()).is_none());
        s.chunk_done(&a, ChunkResult::Bytes(512), Instant::now());
        let c = s.take_chunk(Instant::now()).unwrap();
        assert_eq!((s.req(c.req).key, c.drive), (2, 0));
        assert_eq!(s.trace(), [(1, 0), (3, 0), (2, 0)]);
    }

    #[test]
    fn the_prefetch_limit_holds_at_every_drive_and_demand_still_goes_first() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 4, 1);
        s.submit(read(1, Class::Prefetch, 0, 8192), Instant::now()).unwrap();
        let prefetches = start_all(&mut s, Instant::now());
        let drives: Vec<u16> = prefetches.iter().map(|p| p.drive).collect();
        assert_eq!(drives, [0, 1], "one prefetch chunk at each drive, no more");
        // Demand reads use the rest of both depths, ahead of the prefetch.
        for key in 10..20 {
            s.submit(demand(key, 0, 512), Instant::now()).unwrap();
        }
        let demands = start_all(&mut s, Instant::now());
        assert_eq!(demands.len(), 6, "three more at each drive");
        assert!(demands.iter().all(|p| p.class == Class::Demand));
        // A prefetch chunk that returns is replaced by a demand read while
        // there are any, not by the next prefetch chunk.
        s.chunk_done(&prefetches[0], ChunkResult::Bytes(1024), Instant::now());
        let next = s.take_chunk(Instant::now()).unwrap();
        assert_eq!((next.class, next.drive), (Class::Demand, 0));
    }

    #[test]
    fn drive_statistics_follow_the_chunks() {
        let mut s = sched_of(vec![file_on("model.bin", &[0, 1])], 4, 4);
        assert_eq!(s.drive_stats(Instant::now()), [DriveStats::default(); 2]);
        for key in 0..3 {
            s.submit(demand(key, 0, 2048), Instant::now()).unwrap();
        }
        let started = start_all(&mut s, Instant::now());
        let stats = s.drive_stats(Instant::now());
        assert_eq!((stats[0].in_flight, stats[1].in_flight), (2, 1));
        for p in &started {
            s.chunk_done(p, ChunkResult::Bytes(p.len), Instant::now());
        }
        let stats = s.drive_stats(Instant::now());
        assert_eq!((stats[0].chunks, stats[0].bytes, stats[0].peak_in_flight), (2, 4096, 2));
        assert_eq!((stats[1].chunks, stats[1].bytes, stats[1].peak_in_flight), (1, 2048, 1));
        assert_eq!((stats[0].in_flight, stats[1].in_flight), (0, 0));
        assert_eq!((stats[0].demand_chunks, stats[1].demand_chunks), (2, 1));
        // The time something was at a drive counts once, however many chunks were there; the
        // waits of the chunks each count.
        let t = Instant::now();
        for key in 10..14 {
            s.submit(demand(key, 0, 512), t).unwrap();
        }
        let before = s.drive_stats(t);
        for p in start_all(&mut s, t) {
            s.chunk_done(&p, ChunkResult::Bytes(512), t + 5 * MS);
        }
        let after = s.drive_stats(t + 9 * MS);
        for (before, after) in before.iter().zip(&after) {
            let chunks = (after.demand_chunks - before.demand_chunks) as u32;
            assert_eq!(after.busy - before.busy, if chunks > 0 { 5 * MS } else { Duration::ZERO });
            assert_eq!(after.demand_time - before.demand_time, chunks * 5 * MS);
        }
    }
}
