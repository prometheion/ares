//! The reader: the handle the engine's step loop holds.

use std::ops::{Deref, DerefMut};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ares_core::units::{KIB, MIB};
use ares_gguf::Gguf;

use crate::copies::ModelCopies;
use crate::error::{Error, Result};
use crate::file::{
    self, CopyInfo, DiskKey, DriveId, DriveInfo, DroppedCopy, FileId, FileInfo, IoMode, Span,
};
use crate::own::OwnCopy;
use crate::request::{Cancel, Completion, Key, Promote, Read, Rejected};
use crate::sched::{Limits, Sched, finish_stats};
use crate::stats::{DriveStats, Stats};
use crate::worker;

/// How the reader is set up. The defaults are what the engine uses.
#[derive(Clone, Debug)]
pub struct Config {
    /// The most chunks at one drive at once, both classes together. On the
    /// development machine's NVMe drive, random 512 KiB reads reach their
    /// throughput at 32, 64 gains nothing and 16 gives about 60 % (the block
    /// layer splits each read into two requests); more only lengthens the
    /// wait of a demand read that arrives behind them. Every drive the files
    /// are on has this depth of its own.
    pub queue_depth: usize,
    /// Of those, the most that may come from prefetches, again per drive,
    /// and half of it (rounded up) while a demand chunk is at the drive.
    /// This is what bounds the wait of a demand read behind guesses to
    /// `prefetch_depth * prefetch_chunk` bytes of device time, and what a
    /// demand read that is at the drive shares it with to half of that
    /// (Run My AI's rule: four chunks of 512 KiB, two beside a demand read).
    pub prefetch_depth: usize,
    /// Size of the pieces a prefetch is cut into (rounded up to the file's
    /// block size).
    pub prefetch_chunk: usize,
    /// Demand reads are cut only when they are longer than this.
    pub demand_chunk: usize,
    /// Read with `O_DIRECT` where the filesystem allows it. `false` reads
    /// every file through the page cache; it is for measuring the difference
    /// and for tests.
    pub direct: bool,
    /// Keep a list of the order in which chunks were handed to the ring,
    /// readable with [`Reader::started`]. It grows without bound, so it is
    /// for tests and diagnosis, not for a running engine.
    pub record_starts: bool,
    /// Memory registered with the ring at start. Reads into a [`Buffer`](crate::Buffer)
    /// that lies inside one of the regions skip the kernel's per-read pinning
    /// of the pages. The pinned pages count against the limit of locked
    /// memory (`ulimit -l`; 8 MiB by default), so this suits a few staging
    /// buffers, not a large pool, unless the limit is raised.
    pub fixed_regions: Vec<FixedRegion>,
    /// Faults the I/O thread makes up: for the tests of this crate.
    #[cfg(test)]
    pub(crate) faults: worker::Faults,
}

/// A range of memory to register with the ring, see [`Config::fixed_regions`].
#[derive(Clone, Copy, Debug)]
pub struct FixedRegion {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

// SAFETY: a region is an address range; `FixedRegion::new` makes its owner
// responsible for the memory behind it, wherever that is used.
unsafe impl Send for FixedRegion {}
// SAFETY: as above; the type has no interior mutability.
unsafe impl Sync for FixedRegion {}

impl FixedRegion {
    /// # Safety
    ///
    /// The memory must stay allocated, and mapped at the same address, until
    /// the [`Reader`] the region is given to has been dropped.
    pub unsafe fn new(ptr: *mut u8, len: usize) -> Self {
        Self { ptr, len }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            queue_depth: 32,
            prefetch_depth: 4,
            prefetch_chunk: (512 * KIB) as usize,
            demand_chunk: (4 * MIB) as usize,
            direct: true,
            record_starts: false,
            fixed_regions: Vec::new(),
            #[cfg(test)]
            faults: worker::Faults::default(),
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        const MAX_CHUNK: usize = 1 << 30;
        if self.queue_depth == 0 || self.queue_depth > 4096 {
            return Err(Error::Config("queue_depth must be between 1 and 4096"));
        }
        if self.prefetch_depth == 0 || self.prefetch_depth > self.queue_depth {
            return Err(Error::Config("prefetch_depth must be between 1 and queue_depth"));
        }
        if !(1..=MAX_CHUNK).contains(&self.prefetch_chunk)
            || !(1..=MAX_CHUNK).contains(&self.demand_chunk)
        {
            return Err(Error::Config("chunk sizes must be between 1 byte and 1 GiB"));
        }
        Ok(())
    }
}

pub(crate) struct Shared {
    sched: Mutex<Sched>,
    done: Condvar,
    /// Completions waiting to be taken. `poll` reads this and returns without
    /// a lock or a system call when it is zero.
    done_count: AtomicUsize,
    /// The chunks started so far, and whether any is at a drive or waits ([`Activity`]).
    started: AtomicU64,
    waiting: AtomicBool,
    /// Set while the I/O thread is (about to be) blocked in the kernel; a
    /// caller that queued work then writes the eventfd to wake it.
    pub(crate) sleeping: AtomicBool,
    /// Chunks the I/O thread began to read through a buffer of its own (`Stats::bounced`).
    pub(crate) bounced: AtomicU64,
    pub(crate) wake: OwnedFd,
    /// Every copy of every file, open: the copies of file 0 in their order,
    /// then those of file 1, and so on, which is how the queues number them.
    pub(crate) fds: Vec<std::fs::File>,
    pub(crate) infos: Arc<[FileInfo]>,
    pub(crate) drives: Vec<DriveInfo>,
}

/// The scheduler locked. When it is released the number of finished reads is
/// published for `poll`, and waiters are woken if there is news.
pub(crate) struct Locked<'a> {
    guard: MutexGuard<'a, Sched>,
    shared: &'a Shared,
}

impl Deref for Locked<'_> {
    type Target = Sched;
    fn deref(&self) -> &Sched {
        &self.guard
    }
}

impl DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut Sched {
        &mut self.guard
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        self.shared.publish(&mut self.guard);
    }
}

impl Shared {
    pub(crate) fn lock(&self) -> Locked<'_> {
        Locked { guard: self.sched.lock().unwrap_or_else(PoisonError::into_inner), shared: self }
    }

    fn publish(&self, sched: &mut Sched) {
        self.done_count.store(sched.done.len(), Ordering::Release);
        self.started.store(sched.started(), Ordering::Relaxed);
        self.waiting.store(sched.has_work(), Ordering::Relaxed);
        if std::mem::take(&mut sched.news) && sched.waiters > 0 {
            self.done.notify_all();
        }
    }

    /// Wakes the I/O thread if it is asleep. Called after queueing work.
    ///
    /// The thread announces that it is going to sleep (`sleeping`), then looks
    /// at the queues one last time; the caller queues, then looks at
    /// `sleeping`. With a full fence on both sides one of the two must see the
    /// other, so work is never left waiting for a thread that sleeps.
    pub(crate) fn wake_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) {
            self.wake();
        }
    }

    pub(crate) fn wake(&self) {
        let one = 1u64.to_ne_bytes();
        // SAFETY: `wake` is a valid eventfd and `one` is 8 readable bytes. A
        // failed write (the counter is full) means a wake-up is pending
        // already, so the result is ignored.
        let _ = unsafe { libc::write(self.wake.as_raw_fd(), one.as_ptr().cast(), one.len()) };
    }
}

/// Whether a [`Reader`] is at work, for what keeps out of its way ([`Reader::activity`]). It takes
/// no lock.
#[derive(Clone, Debug)]
pub struct Activity(Arc<Shared>);

impl Activity {
    /// The chunks the reader has started so far.
    pub fn started(&self) -> u64 {
        self.0.started.load(Ordering::Relaxed)
    }

    /// Whether a chunk is at a drive or waits for one.
    pub fn is_waiting(&self) -> bool {
        self.0.waiting.load(Ordering::Relaxed)
    }

    /// How long the drive of the first copy of `file`, the model's own, lately took for a MiB while
    /// it was busy; `None` until that was measured. This one takes the lock of the queues.
    pub(crate) fn time_for_a_mib(&self, file: usize) -> Option<Duration> {
        let drive = usize::from(self.0.infos.get(file)?.copies.first()?.drive.0);
        let ns = self.0.lock().drive_stats(Instant::now()).get(drive)?.shared_ns_per_mib;
        (ns > 0).then(|| Duration::from_nanos(ns))
    }

    /// Whether a chunk is at the drive of the copy `path`. This one takes the lock of the queues.
    pub(crate) fn is_at_the_drive_of(&self, path: &Path) -> bool {
        let copies = self.0.infos.iter().flat_map(|file| &file.copies);
        let Some(copy) = copies.into_iter().find(|copy| copy.path == path) else { return false };
        let drives = self.0.lock().drive_stats(Instant::now());
        drives.get(usize::from(copy.drive.0)).is_some_and(|drive| drive.in_flight > 0)
    }
}

/// The SSD reader: queues reads, runs them on one I/O thread through
/// `io_uring` in priority order, and hands the finished ones back.
///
/// It is meant to be used from the engine's step thread, but every method
/// takes `&self` and may be called from any thread.
///
/// # Ordering
///
/// Demand reads start before prefetches, always, and each class is served in
/// submission order. A prefetch is cut into chunks (see
/// [`Config::prefetch_chunk`]); a demand read that arrives while a long
/// prefetch runs goes next, whatever is left of the prefetch. At most
/// [`Config::queue_depth`] chunks are at a drive, at most
/// [`Config::prefetch_depth`] of them from prefetches.
///
/// # Several drives
///
/// The files may be on different drives, and a file may have copies with the
/// same bytes on several ([`Reader::open_copies`],
/// [`Reader::open_gguf_copies`]). Every drive has its own depth, so two
/// drives carry twice the chunks of one. A chunk of a file with copies goes
/// to the drive that is expected to deliver it soonest: the bytes at the drive
/// already and its own, at the pace the drive has shown lately, so a faster drive
/// gets more and a slow one does not hold up what a faster one has sooner. It
/// makes no difference how many drives there are. A read whose drives are all busy does
/// not hold up a later one that an idle drive can serve; within what a drive
/// can serve, the order above holds.
///
/// A copy that Ares makes itself ([`ModelCopies::make_own`]) is asked only for what is ready in it.
///
/// A copy that fails a read, while another copy of the file still gives reads, is
/// dropped ([`Reader::dropped_copies`]) and the read is made from the other. Only
/// the last copy's errors reach the completions.
///
/// # Completion
///
/// Finished reads are taken with [`poll`](Reader::poll),
/// [`wait`](Reader::wait) or [`wait_any`](Reader::wait_any). A key stays
/// reserved until its completion is taken.
///
/// Dropping the reader cancels what has not started, waits for the chunks at
/// the device (the kernel is writing into the buffers until they return),
/// and joins the I/O thread.
#[derive(Debug)]
pub struct Reader {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    /// Bytes of prefetches one drive takes at once.
    prefetch_bytes: usize,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared").field("files", &self.infos.len()).finish_non_exhaustive()
    }
}

/// The paths of one file: the copies that are whole, and those Ares makes itself.
struct Copies<'a> {
    whole: Vec<&'a Path>,
    own: &'a [Arc<OwnCopy>],
}

impl Reader {
    /// Opens `paths` and starts the I/O thread. The files are numbered in
    /// order ([`FileId`]).
    pub fn open<P: AsRef<Path>>(paths: &[P], config: Config) -> Result<Self> {
        let files: Vec<[&Path; 1]> = paths.iter().map(|path| [path.as_ref()]).collect();
        Self::open_copies(&files, config)
    }

    /// Opens files of which each may have several copies, and starts the I/O
    /// thread. `files[n]` lists the paths of file `n` ([`FileId`]): one or more
    /// files with the same bytes, usually on different drives. Reads of a file
    /// are spread over the drives of its copies (see "Several drives" above),
    /// so a model that is mirrored on a second SSD is read at the speed of
    /// both.
    ///
    /// The copies of a file must be identical. Their sizes are compared and
    /// their contents sampled at open ([`Error::CopySize`],
    /// [`Error::CopyDiffers`]); that catches a wrong or damaged copy, it is not
    /// a proof.
    pub fn open_copies<F, P>(files: &[F], config: Config) -> Result<Self>
    where
        F: AsRef<[P]>,
        P: AsRef<Path>,
    {
        let mut all = Vec::with_capacity(files.len());
        for paths in files {
            let whole = paths.as_ref().iter().map(AsRef::as_ref).collect();
            all.push(Copies { whole, own: &[] });
        }
        Self::open_all(&all, config)
    }

    /// As [`Reader::open_copies`], with the copies that Ares makes itself.
    fn open_all(files: &[Copies<'_>], config: Config) -> Result<Self> {
        config.validate()?;
        let mut disks: Vec<DiskKey> = Vec::new();
        let mut fds = Vec::new();
        let mut infos = Vec::with_capacity(files.len());
        let mut own = Vec::new();
        for (index, Copies { whole: paths, own: made }) in files.iter().enumerate() {
            if paths.is_empty() {
                return Err(Error::NoCopies(index));
            }
            let mut opened = paths
                .iter()
                .map(|path| file::open(path, config.direct))
                .collect::<Result<Vec<_>>>()?;
            file::check_copies(&opened)?;
            own.resize(fds.len() + opened.len(), None);
            for copy in *made {
                opened.push(file::open_as_it_is(copy.path(), config.direct)?);
                own.push(Some(Arc::clone(copy)));
            }
            file::check_sizes(&opened)?;
            let copies = opened
                .iter()
                .map(|copy| {
                    let drive = disks.iter().position(|d| *d == copy.disk).unwrap_or_else(|| {
                        disks.push(copy.disk);
                        disks.len() - 1
                    });
                    CopyInfo {
                        path: copy.path.clone(),
                        mode: copy.mode,
                        direct_align: copy.direct_align,
                        drive: DriveId(drive as u16),
                    }
                })
                .collect();
            let first = &opened[0];
            infos.push(FileInfo {
                path: first.path.clone(),
                size: first.size,
                mode: opened
                    .iter()
                    .map(|copy| copy.mode)
                    .find(|mode| *mode != IoMode::Direct)
                    .unwrap_or(IoMode::Direct),
                direct_align: first.direct_align,
                block: opened.iter().map(|copy| copy.block).max().unwrap_or(1),
                copies,
            });
            fds.extend(opened.into_iter().map(|copy| copy.file));
        }
        if infos.len() > usize::from(u16::MAX) || fds.len() > usize::from(u16::MAX) {
            return Err(Error::Config("at most 65535 files, copies included"));
        }
        let infos: Arc<[FileInfo]> = infos.into();
        let drives: Vec<DriveInfo> = disks.iter().map(|disk| disk.info()).collect();

        // SAFETY: eventfd takes plain integers and returns a new descriptor
        // or -1.
        let raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        if raw < 0 {
            return Err(Error::Ring(std::io::Error::last_os_error()));
        }
        // SAFETY: `raw` is a fresh descriptor that nothing else owns.
        let wake = unsafe { OwnedFd::from_raw_fd(raw) };

        let limits = Limits {
            depth: config.queue_depth,
            prefetch_depth: config.prefetch_depth,
            prefetch_chunk: config.prefetch_chunk,
            demand_chunk: config.demand_chunk,
        };
        // Every drive has the depth of its own, and the ring room for all.
        let depth = config.queue_depth * drives.len().max(1);
        let shared = Arc::new(Shared {
            sched: Mutex::new(Sched::new(limits, Arc::clone(&infos), own, config.record_starts)),
            done: Condvar::new(),
            done_count: AtomicUsize::new(0),
            started: AtomicU64::new(0),
            waiting: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            bounced: AtomicU64::new(0),
            wake,
            fds,
            infos,
            drives,
        });

        let (ready_tx, ready_rx) = mpsc::channel();
        let worker_shared = Arc::clone(&shared);
        let regions = config.fixed_regions.clone();
        #[cfg(test)]
        let faults = config.faults;
        #[cfg(not(test))]
        let faults = worker::Faults::default();
        let thread = std::thread::Builder::new()
            .name("ares-io".into())
            .spawn(move || worker::run(worker_shared, depth, regions, faults, ready_tx))
            .map_err(Error::Thread)?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                shared,
                thread: Some(thread),
                prefetch_bytes: config.prefetch_depth * config.prefetch_chunk,
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(error)
            }
            Err(_) => {
                let _ = thread.join();
                Err(Error::Stopped("the I/O thread ended before it was ready".into()))
            }
        }
    }

    /// The block a reader opened with `config` reads `path` in ([`FileInfo::block`]: 1 where
    /// it reads through the page cache), found without a reader, so that memory laid out by
    /// it can be planned before one is opened.
    pub fn block_of(path: &Path, config: &Config) -> Result<u64> {
        Ok(file::open_as_it_is(path, config.direct)?.block)
    }

    /// Opens every part of a GGUF model. [`FileId`] `n` is part `n`, which is
    /// what `TensorInfo::part` holds, so tensors can be read without a lookup.
    pub fn open_gguf(gguf: &Gguf, config: Config) -> Result<Self> {
        Self::open_gguf_copies(gguf, &ModelCopies::default(), &[], config)
    }

    /// Opens every part of a GGUF model together with its copies on other drives, which the
    /// reads are spread over, and behind them the files `more`, which have none. [`FileId`] `n`
    /// is part `n`, as for [`Reader::open_gguf`], and then those of `more` in their order.
    pub fn open_gguf_copies(
        gguf: &Gguf,
        copies: &ModelCopies,
        more: &[&Path],
        config: Config,
    ) -> Result<Self> {
        let parts = (0..gguf.n_parts()).map(|part| {
            let others = copies.of_part(part).iter().map(PathBuf::as_path);
            let whole = std::iter::once(gguf.path(part as u16)).chain(others).collect();
            Copies { whole, own: copies.own_of_part(part) }
        });
        let more = more.iter().map(|path| Copies { whole: vec![*path], own: &[] });
        Self::open_all(&parts.chain(more).collect::<Vec<_>>(), config)
    }

    /// The drives the files are on, in the order they were met at open;
    /// [`CopyInfo::drive`] indexes this list. Two partitions or filesystems of
    /// one disk are one drive.
    pub fn drives(&self) -> &[DriveInfo] {
        &self.shared.drives
    }

    /// Whether the reader is at work, now and later.
    pub fn activity(&self) -> Activity {
        Activity(Arc::clone(&self.shared))
    }

    /// Bytes of prefetches the drives take at once, over all drives: what a reader of
    /// guesses can have at the drives without holding up demand reads more than
    /// [`Config::prefetch_depth`] says.
    pub fn prefetch_room(&self) -> usize {
        self.prefetch_bytes * self.shared.drives.len().max(1)
    }

    /// What each drive has delivered and is doing, in the order of
    /// [`Reader::drives`].
    pub fn drive_stats(&self) -> Vec<DriveStats> {
        self.shared.lock().drive_stats(Instant::now())
    }

    /// The copies of files that stopped giving reads, in the order they were dropped: a read
    /// they did not give came from another copy of the file, and no further one is asked of
    /// them. The caller says so; the reader goes on.
    pub fn dropped_copies(&self) -> Vec<DroppedCopy> {
        self.shared.lock().dropped().to_vec()
    }

    /// The files and how each is read. A file that could not be read with
    /// direct I/O says so in [`FileInfo::mode`]; this is the only place the
    /// fallback is reported.
    pub fn files(&self) -> &[FileInfo] {
        &self.shared.infos
    }

    /// Whether every file is read with direct I/O.
    pub fn all_direct(&self) -> bool {
        self.shared.infos.iter().all(|f| f.mode == crate::IoMode::Direct)
    }

    /// The alignment a buffer needs to serve a read of any file of this
    /// reader (the largest block size; 1 if everything is read buffered).
    pub fn buffer_alignment(&self) -> usize {
        self.shared.infos.iter().map(|f| f.block).max().unwrap_or(1) as usize
    }

    /// How a read of `len` bytes at `offset` of `file` is widened: the buffer
    /// must hold [`Span::len`] bytes, and the wanted data will be at
    /// [`Span::skip`] in it.
    pub fn span(&self, file: FileId, offset: u64, len: usize) -> Result<Span> {
        file::span_in(&self.shared.infos, file, offset, len)
    }

    /// Queues a read. It returns at once; the finished read is taken with
    /// [`poll`](Reader::poll) or [`wait`](Reader::wait). A read that is
    /// refused (wrong buffer, key in use, reader stopped) comes back whole in
    /// the error.
    ///
    /// A range that runs past the end of the file is not refused here: the
    /// read fails alone, on its own completion, like any other I/O error.
    pub fn submit(&self, read: Read) -> std::result::Result<(), Box<Rejected>> {
        let now = Instant::now();
        self.shared.lock().submit(read, now)?;
        self.shared.wake_if_sleeping();
        Ok(())
    }

    /// Stops a read that has not finished. Chunks not yet started are never
    /// started; the completion comes when the chunks already at the device
    /// are back, with [`Error::Cancelled`] and the buffer.
    pub fn cancel(&self, key: Key) -> Result<Cancel> {
        self.shared.lock().cancel(key, Instant::now())
    }

    /// Turns a prefetch into a demand read: its remaining chunks leave the
    /// prefetch queue and go in the demand queue, behind demand reads that
    /// were already waiting and ahead of every prefetch.
    pub fn promote(&self, key: Key) -> Result<Promote> {
        let outcome = self.shared.lock().promote(key)?;
        self.shared.wake_if_sleeping();
        Ok(outcome)
    }

    /// Appends all finished reads to `out` and returns how many there were.
    ///
    /// When nothing has finished this is one atomic load: no lock and no
    /// system call, so the step loop can call it between kernels.
    pub fn poll(&self, out: &mut Vec<Completion>) -> usize {
        if self.shared.done_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        self.shared.lock().take_all_done(out)
    }

    /// Waits up to `timeout` for the read `key` and takes its completion.
    /// `Ok(None)` means it did not finish in time; it is still queued.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownKey`] when no read with this key is outstanding.
    pub fn wait(&self, key: Key, timeout: Duration) -> Result<Option<Completion>> {
        let deadline = Instant::now().checked_add(timeout);
        let mut guard = self.shared.sched.lock().unwrap_or_else(PoisonError::into_inner);
        let result = loop {
            if !guard.is_known(key) {
                break Err(Error::UnknownKey(key));
            }
            if guard.is_done(key) {
                break Ok(guard.take_done(key));
            }
            let remaining = match deadline {
                Some(deadline) => deadline.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(3600),
            };
            if remaining.is_zero() {
                break Ok(None);
            }
            guard.waiters += 1;
            guard = self
                .shared
                .done
                .wait_timeout(guard, remaining)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            guard.waiters -= 1;
        };
        self.shared.publish(&mut guard);
        result
    }

    /// Waits up to `timeout` for any read to finish and takes its completion.
    pub fn wait_any(&self, timeout: Duration) -> Option<Completion> {
        let deadline = Instant::now().checked_add(timeout);
        let mut guard = self.shared.sched.lock().unwrap_or_else(PoisonError::into_inner);
        let result = loop {
            if let Some(completion) = guard.take_next_done() {
                break Some(completion);
            }
            let remaining = match deadline {
                Some(deadline) => deadline.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(3600),
            };
            if remaining.is_zero() {
                break None;
            }
            guard.waiters += 1;
            guard = self
                .shared
                .done
                .wait_timeout(guard, remaining)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            guard.waiters -= 1;
        };
        self.shared.publish(&mut guard);
        result
    }

    /// The counters, at this moment.
    pub fn stats(&self) -> Stats {
        let snapshot = self.shared.lock().stats();
        Stats { bounced: self.bounced(), ..finish_stats(snapshot) }
    }

    /// Chunks the kernel would not read into directly (`EFAULT`: memory a GPU driver allocated
    /// and the host maps, #438), read through the reader's buffer instead: [`Stats::bounced`]
    /// alone, which takes no lock and sorts nothing, for a caller that asks every step.
    pub fn bounced(&self) -> u64 {
        self.shared.bounced.load(Ordering::Relaxed)
    }

    /// Stops the I/O thread from starting new chunks while the returned guard
    /// lives. Chunks at the device finish and everything else waits, so the
    /// queues can be filled to a known state and then released. It exists for
    /// tests of the order rules and for measurements.
    pub fn hold(&self) -> Hold<'_> {
        self.shared.lock().held += 1;
        Hold { reader: self }
    }

    /// The chunks handed to the ring so far, in order, as (key, index of the
    /// chunk within its read). Empty unless [`Config::record_starts`] is on.
    pub fn started(&self) -> Vec<(Key, usize)> {
        self.shared.lock().trace()
    }

    /// Binds the I/O thread to the logical CPUs `cpus`; none leaves it where
    /// the scheduler puts it. The I/O thread wakes for every completion and
    /// works for microseconds: the engine keeps it on the cores its CPU
    /// workers leave free, so that it does not wait for a core behind a
    /// worker that spins.
    pub fn run_on(&self, cpus: &[usize]) -> Result<()> {
        use std::os::unix::thread::JoinHandleExt;
        let Some(thread) = self.thread.as_ref().filter(|_| !cpus.is_empty()) else {
            return Ok(());
        };
        // SAFETY: an all-zero set is a valid `cpu_set_t`; only CPUs below its
        // size are set, and the call reads the set only. The thread is alive:
        // it is joined only when the reader is dropped.
        let result = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &cpu in cpus.iter().filter(|cpu| **cpu < libc::CPU_SETSIZE as usize) {
                libc::CPU_SET(cpu, &mut set);
            }
            libc::pthread_setaffinity_np(thread.as_pthread_t(), size_of::<libc::cpu_set_t>(), &set)
        };
        match result {
            0 => Ok(()),
            error => Err(Error::Affinity(std::io::Error::from_raw_os_error(error))),
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// While it lives, no new chunk is started. See [`Reader::hold`].
#[derive(Debug)]
pub struct Hold<'a> {
    reader: &'a Reader,
}

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.reader.shared.lock().held -= 1;
        self.reader.shared.wake_if_sleeping();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Buffer, Class};

    /// A scratch directory that goes away even when the test fails.
    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn polling_with_nothing_finished_takes_no_lock_and_makes_no_call() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-poll-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        std::fs::write(&path, [7u8; 4096]).unwrap();
        let reader = Reader::open(&[&path], Config::default()).unwrap();

        // With the scheduler locked by this thread, a poll that tried to take
        // the lock would never return. One atomic load does. (The lock is
        // released after the wait either way, so a poll that does lock makes
        // the test fail instead of hanging it.)
        let guard = reader.shared.sched.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        let polled = std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut out = Vec::new();
                tx.send(reader.poll(&mut out)).unwrap();
            });
            let polled = rx.recv_timeout(Duration::from_secs(3));
            drop(guard);
            polled
        });
        assert_eq!(polled, Ok(0), "poll must not wait for the scheduler lock");

        // Once something has finished, the same call delivers it.
        let read = Read {
            key: 1,
            file: FileId(0),
            offset: 0,
            len: 100,
            class: Class::Demand,
            buffer: Buffer::aligned(
                reader.span(FileId(0), 0, 100).unwrap().len,
                reader.buffer_alignment(),
            ),
        };
        reader.submit(read).unwrap();
        let mut out = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while out.is_empty() && Instant::now() < deadline {
            reader.poll(&mut out);
            std::thread::yield_now();
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data(), &[7u8; 100][..]);
    }

    #[test]
    fn waiters_wake_when_the_ring_fails_while_a_read_is_at_the_device() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-fail-wake-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        std::fs::write(&path, [7u8; 4096]).unwrap();
        for any in [false, true] {
            let reader = Reader::open(&[&path], Config::default()).unwrap();
            let span = reader.span(FileId(0), 0, 100).unwrap();
            let read = Read {
                key: 1,
                file: FileId(0),
                offset: 0,
                len: 100,
                class: Class::Demand,
                buffer: Buffer::aligned(span.len, reader.buffer_alignment()),
            };
            // Put a request into the in-flight state without handing its chunk
            // to the real ring, so the failure path can be tested alone.
            {
                let mut sched = reader.shared.lock();
                sched.submit(read, Instant::now()).unwrap();
                let _chunk = sched.take_chunk(Instant::now()).expect("one chunk started");
            }
            let (tx, rx) = mpsc::channel();
            let waiter_reader = &reader;
            std::thread::scope(|scope| {
                let tx = tx.clone();
                scope.spawn(move || {
                    let completion = if any {
                        waiter_reader.wait_any(Duration::from_secs(10))
                    } else {
                        waiter_reader.wait(1, Duration::from_secs(10)).expect("known key")
                    };
                    tx.send(completion).unwrap();
                });
                let deadline = Instant::now() + Duration::from_secs(5);
                while reader.shared.lock().waiters == 0 {
                    assert!(Instant::now() < deadline, "the waiter did not park");
                    std::thread::sleep(Duration::from_micros(200));
                }
                reader.shared.lock().fail("the ring failed in the test".into(), Instant::now());
                let completion =
                    rx.recv_timeout(Duration::from_secs(5)).expect("woken by fail").expect("done");
                assert_eq!(completion.key, 1);
                assert!(matches!(completion.result, Err(Error::Stopped(_))));
                assert_eq!(completion.buffer.len(), 0, "the in-flight buffer was not returned");
                assert!(completion.data().is_empty());
            });
        }
    }

    /// Bytes that differ at every offset of a block.
    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 + i / 4093) as u8).collect()
    }

    fn read_of(reader: &Reader, key: u64, offset: u64, len: usize, class: Class) -> Read {
        let span = reader.span(FileId(0), offset, len).unwrap();
        let buffer = Buffer::aligned(span.len, reader.buffer_alignment());
        Read { key, file: FileId(0), offset, len, class, buffer }
    }

    /// A read may come back short before the end of the file: nothing promises a whole one.
    /// What is missing is read on, from the last whole block that came, until the chunk is
    /// whole; only the end of the file ends one short.
    #[test]
    fn a_chunk_that_comes_back_short_before_the_end_of_the_file_is_read_on() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-short-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        // The last block of the file is partial.
        let data = pattern((3 << 20) + 1234);
        std::fs::write(&path, &data).unwrap();
        let block = Reader::open(&[&path], Config::default()).unwrap().files()[0].block as usize;
        // Completions of a block and a few bytes more, and of less than a block, where the
        // file is read in blocks: then the same block is read again and again.
        for most in [block + 1000, 3 * block + 17, 1000] {
            let mut config = Config { prefetch_chunk: 64 << 10, ..Config::default() };
            config.faults.most = most;
            let reader = Reader::open(&[&path], config).unwrap();
            let ranges = [(0u64, 100_000usize), (5000, 1 << 20), (2 << 20, 700_000), (12_345, 1)];
            for (key, (offset, len)) in ranges.iter().enumerate() {
                let class = if key % 2 == 0 { Class::Demand } else { Class::Prefetch };
                reader.submit(read_of(&reader, key as u64, *offset, *len, class)).unwrap();
            }
            // The last range runs to the end of the file, which ends the last chunk short.
            let tail = (data.len() - 5000) as u64;
            reader.submit(read_of(&reader, 9, tail, 5000, Class::Demand)).unwrap();
            for (key, (offset, len)) in ranges.iter().chain(&[(tail, 5000)]).enumerate() {
                let key = if key == ranges.len() { 9 } else { key as u64 };
                let done = reader.wait(key, Duration::from_secs(30)).unwrap().expect("in time");
                let at = *offset as usize;
                match (&done.result, block > 1 && most < block) {
                    (Ok(()), _) => assert!(
                        done.data() == &data[at..at + len],
                        "completions of {most} bytes: read {key} has other bytes"
                    ),
                    // Direct reads start on a block: where less comes, a read gets no further
                    // than its first completion, and fails unless that held its bytes.
                    (Err(Error::ShortRead { .. }), true) => {}
                    (result, _) => panic!("completions of {most} bytes: read {key}: {result:?}"),
                }
            }
        }
    }

    /// #438: memory that a GPU driver allocated and the host maps (amdgpu's, `VM_PFNMAP`) cannot
    /// be read into directly: the kernel answers `EFAULT`. The chunk is then read through the
    /// slot's own buffer, in parts, and the bytes must be the file's, also where the reads come
    /// back short. With every direct read made to fail, the destination can only have come
    /// through the buffer.
    #[test]
    fn a_read_into_memory_the_kernel_cannot_read_into_directly_goes_through_a_buffer() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-efault-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        // Not a whole number of blocks, and more than three parts of a buffer.
        let data = pattern((7 << 19) + 1000);
        std::fs::write(&path, &data).unwrap();
        let block = Reader::open(&[&path], Config::default()).unwrap().files()[0].block as usize;
        // Whole completions; cut ones within a part (a block and a few bytes more, and a
        // number that is no multiple of a block, 300 KiB); and a count less than a block.
        for most in [usize::MAX, 300 << 10, block + 1000, 1000] {
            let mut config = Config { prefetch_chunk: 64 << 10, ..Config::default() };
            config.faults.efault_direct = true;
            config.faults.most = most;
            let reader = Reader::open(&[&path], config).unwrap();
            let len = data.len();
            // One demand read of the whole file (one chunk of several parts), a prefetch of a
            // piece in the middle, and the last bytes, which end the file.
            let ranges = [(0u64, len, Class::Demand), (5000, 1 << 20, Class::Prefetch)];
            let tail = (len - 5000) as u64;
            for (key, (offset, len, class)) in ranges.iter().enumerate() {
                reader.submit(read_of(&reader, key as u64, *offset, *len, *class)).unwrap();
            }
            reader.submit(read_of(&reader, 9, tail, 5000, Class::Demand)).unwrap();
            for (key, (offset, len)) in ranges
                .iter()
                .map(|(offset, len, _)| (*offset, *len))
                .chain([(tail, 5000)])
                .enumerate()
            {
                let key = if key == ranges.len() { 9 } else { key as u64 };
                let done = reader.wait(key, Duration::from_secs(60)).unwrap().expect("in time");
                let at = offset as usize;
                match (&done.result, block > 1 && most < block) {
                    (Ok(()), _) => assert!(
                        done.data() == &data[at..at + len],
                        "completions of {most} bytes: read {key} has other bytes"
                    ),
                    // As in the test of short reads: where less than a block comes, a read
                    // gets no further than its first completion.
                    (Err(Error::ShortRead { .. }), true) => {}
                    (result, _) => panic!("completions of {most} bytes: read {key}: {result:?}"),
                }
            }
            assert!(reader.stats().bounced >= 1, "completions of {most} bytes: nothing bounced");
        }
    }

    /// Without the fault nothing goes through a buffer: reads into ordinary memory are direct.
    #[test]
    fn a_read_into_ordinary_memory_is_direct() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-direct-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        let data = pattern((3 << 20) + 1000);
        std::fs::write(&path, &data).unwrap();
        let reader = Reader::open(&[&path], Config::default()).unwrap();
        reader.submit(read_of(&reader, 1, 0, data.len(), Class::Demand)).unwrap();
        let done = reader.wait(1, Duration::from_secs(30)).unwrap().expect("in time");
        done.result.as_ref().unwrap();
        assert!(done.data() == &data[..]);
        assert_eq!(reader.stats().bounced, 0);
    }

    /// A chunk whose reads bring nothing before the end of the file ends the read with an
    /// error, after a few tries, and the reader goes on.
    #[test]
    fn a_read_that_brings_nothing_before_the_end_of_the_file_fails() {
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-stall-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        std::fs::write(&path, pattern(1 << 20)).unwrap();
        let mut config = Config::default();
        config.faults.most = 0;
        let reader = Reader::open(&[&path], config).unwrap();
        for key in 0..3 {
            reader.submit(read_of(&reader, key, key * 4096 + 10, 50_000, Class::Demand)).unwrap();
        }
        for key in 0..3 {
            let done = reader.wait(key, Duration::from_secs(30)).unwrap().expect("in time");
            match done.result {
                Err(Error::ShortRead { got: 0, size, .. }) => assert_eq!(size, 1 << 20),
                other => panic!("read {key}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_io_thread_runs_on_the_cpus_it_is_given() {
        use std::os::unix::thread::JoinHandleExt;
        let dir =
            Scratch(std::env::temp_dir().join(format!("ares-io-cpus-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("data.bin");
        std::fs::write(&path, [7u8; 4096]).unwrap();
        let reader = Reader::open(&[&path], Config::default()).unwrap();
        let allowed = |reader: &Reader| -> Vec<usize> {
            let thread = reader.thread.as_ref().unwrap().as_pthread_t();
            // SAFETY: an all-zero set is valid and the call writes at most its size.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                assert_eq!(
                    libc::pthread_getaffinity_np(thread, size_of::<libc::cpu_set_t>(), &mut set),
                    0
                );
                (0..libc::CPU_SETSIZE as usize).filter(|cpu| libc::CPU_ISSET(*cpu, &set)).collect()
            }
        };
        let before = allowed(&reader);
        // None leaves it as it is.
        reader.run_on(&[]).unwrap();
        assert_eq!(allowed(&reader), before);
        let last = *before.last().unwrap();
        reader.run_on(&[last]).unwrap();
        assert_eq!(allowed(&reader), vec![last]);
    }
}
