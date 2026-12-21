//! The I/O thread: the only owner of the ring.
//!
//! Its loop is: take every chunk the queues allow (under the lock, no system
//! call), push them to the submission queue, then enter the kernel once to
//! submit and sleep until at least one completion is there. New work from
//! the engine thread wakes it through an eventfd that is read by the ring
//! itself, so one `io_uring_enter` serves submission, completion and wake-up.
//!
//! A read into memory that a GPU driver allocated and the host maps (amdgpu maps it
//! `VM_PFNMAP | VM_IO`) fails with `EFAULT`: the kernel cannot pin such pages for a direct read.
//! The chunk is then read through a buffer of the worker's, one slot's own, in parts of
//! [`BOUNCE`] bytes, and copied (#438).

use std::alloc::Layout;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::sync::mpsc::Sender;
use std::time::Instant;

use io_uring::{IoUring, opcode, types};

use crate::error::Error;
use crate::reader::{FixedRegion, Shared};
use crate::sched::{ChunkResult, Picked};

/// `user_data` of the eventfd read; chunk slots are small indexes.
const WAKE: u64 = u64::MAX;
/// `user_data` of the cancel of the eventfd read at shutdown.
const CANCEL: u64 = u64::MAX - 1;
/// How often a chunk is resubmitted after `EINTR` or `EAGAIN`, or after a
/// short read that brought nothing new, before it ends as it is.
const MAX_RETRIES: u8 = 16;

/// The bytes a read through a slot's buffer brings at a time: a multiple of any block a direct
/// read starts on, so every part of a chunk that is valid for a direct read is valid as one.
const BOUNCE: usize = 1 << 20;
/// The alignment of a slot's buffer: the page, which any block of a direct read divides.
const BOUNCE_ALIGN: usize = 4096;

/// Faults the I/O thread makes up, for the tests of what it does with them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Faults {
    /// The most bytes a completion reports: the kernel's count is cut to it,
    /// as if the read had come back short.
    pub most: usize,
    /// Every direct read of a chunk fails with `EFAULT`, as a read into memory that a GPU
    /// driver allocated does (#438). The read is never made, so what lies in the destination
    /// afterwards came through the slot's buffer.
    pub efault_direct: bool,
}

impl Default for Faults {
    fn default() -> Self {
        Self { most: usize::MAX, efault_direct: false }
    }
}

/// A slot's buffer for the reads that cannot go straight into the chunk: [`BOUNCE`] bytes at
/// the alignment direct reads need.
struct Bounce(NonNull<u8>);

impl Bounce {
    const LAYOUT: Layout = match Layout::from_size_align(BOUNCE, BOUNCE_ALIGN) {
        Ok(layout) => layout,
        Err(_) => panic!("the bounce buffer's layout is valid"),
    };

    /// `None` when the system has no memory for it.
    fn new() -> Option<Self> {
        // SAFETY: the layout has a non-zero size.
        NonNull::new(unsafe { std::alloc::alloc(Self::LAYOUT) }).map(Self)
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.0.as_ptr(), Self::LAYOUT) };
    }
}

struct Worker {
    shared: Arc<Shared>,
    ring: IoUring,
    /// Why the ring failed for good, recorded until the worker and its ring
    /// have been dropped and the scheduler can complete the live reads.
    failure: Option<String>,
    /// The chunks at the device, indexed by their `user_data`.
    chunks: Vec<Option<Picked>>,
    retries: Vec<u8>,
    free_slots: Vec<u32>,
    picked: Vec<Picked>,
    cqes: Vec<(u64, i32)>,
    finished: Vec<(Picked, ChunkResult)>,
    /// Where the eventfd read lands. Owned here and freed only after the
    /// read is known to be finished.
    wake_buf: *mut u64,
    wake_armed: bool,
    regions: Vec<FixedRegion>,
    faults: Faults,
    /// Per slot: the buffer a read goes through, made on the slot's first `EFAULT` and kept.
    /// Freed with the worker, unless a read may still be at the device (see `Drop`).
    bounce: Vec<Option<Bounce>>,
    /// Per slot: whether the chunk in it is read through its buffer.
    bouncing: Vec<bool>,
}

/// Marks the reader failed if the thread dies by panic, so that nobody waits
/// for completions that cannot come.
struct PanicGuard(Arc<Shared>);

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // `worker` is declared after this guard, so unwinding drops it
            // (and its ring) before the scheduler completes live reads.
            self.0.lock().fail("the I/O thread panicked".into(), Instant::now());
        }
    }
}

pub(crate) fn run(
    shared: Arc<Shared>,
    depth: usize,
    regions: Vec<FixedRegion>,
    faults: Faults,
    ready: Sender<Result<(), Error>>,
) {
    let _guard = PanicGuard(Arc::clone(&shared));
    let mut worker = match Worker::new(shared, depth, regions, faults) {
        Ok(worker) => {
            let _ = ready.send(Ok(()));
            worker
        }
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    let failure = worker.run();
    // Drop the worker (and with it the ring) before completing reads: the
    // kernel must be done with every submitted buffer before a completion can
    // hand a lent buffer's memory back to its owner.
    drop(worker);
    if let Some(why) = failure {
        _guard.0.lock().fail(why, Instant::now());
    }
}

impl Worker {
    fn new(
        shared: Arc<Shared>,
        depth: usize,
        regions: Vec<FixedRegion>,
        faults: Faults,
    ) -> Result<Self, Error> {
        // Room for every chunk, the eventfd read and its cancel.
        let entries = (depth + 2).next_power_of_two() as u32;
        // One thread submits and reaps (SINGLE_ISSUER), and completions are
        // posted when that thread next enters the kernel instead of
        // interrupting it (COOP_TASKRUN): it enters after every batch anyway.
        let ring = IoUring::builder()
            .setup_single_issuer()
            .setup_coop_taskrun()
            .build(entries)
            .map_err(Error::Ring)?;
        let fds: Vec<_> = shared.fds.iter().map(|f| f.as_raw_fd()).collect();
        if !fds.is_empty() {
            ring.submitter().register_files(&fds).map_err(Error::Ring)?;
        }
        if !regions.is_empty() {
            let iovecs: Vec<libc::iovec> = regions
                .iter()
                .map(|r| libc::iovec { iov_base: r.ptr.cast(), iov_len: r.len })
                .collect();
            // SAFETY: `FixedRegion::new` obliges its caller to keep the memory
            // valid for the life of the reader; the worker (and with it the
            // ring) ends before the reader's drop returns.
            unsafe { ring.submitter().register_buffers(&iovecs) }.map_err(Error::Ring)?;
        }
        Ok(Self {
            shared,
            ring,
            failure: None,
            chunks: vec![None; depth],
            retries: vec![0; depth],
            free_slots: (0..depth as u32).rev().collect(),
            picked: Vec::with_capacity(depth),
            cqes: Vec::with_capacity(entries as usize * 2),
            finished: Vec::with_capacity(depth),
            wake_buf: Box::into_raw(Box::new(0u64)),
            wake_armed: false,
            regions,
            faults,
            bounce: (0..depth).map(|_| None).collect(),
            bouncing: vec![false; depth],
        })
    }

    fn run(&mut self) -> Option<String> {
        loop {
            // Announce the sleep before looking at the queues for the last
            // time (see `Shared::wake_if_sleeping`).
            self.shared.sleeping.store(true, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            if self.start_chunks() {
                break;
            }
            if self.failure.is_some() {
                break;
            }
            let entered = self.ring.submit_and_wait(1);
            self.shared.sleeping.store(false, Ordering::SeqCst);
            if let Err(error) = entered {
                match error.raw_os_error() {
                    Some(libc::EINTR | libc::EAGAIN | libc::EBUSY) => {}
                    _ => {
                        self.fatal(format!("io_uring_enter failed: {error}"));
                        break;
                    }
                }
            }
            self.reap();
            if self.failure.is_some() {
                break;
            }
        }
        // A broken ring cannot be disarmed safely; dropping the worker cancels
        // its requests, and the caller leaks `wake_buf` rather than touching it.
        if self.failure.is_none() {
            self.disarm_wake();
        }
        self.failure.take()
    }

    /// Moves what the queues allow into the submission queue. Returns true
    /// when the reader is shutting down and nothing is left at the device.
    fn start_chunks(&mut self) -> bool {
        self.picked.clear();
        {
            let mut sched = self.shared.lock();
            if sched.shutdown {
                sched.cancel_queued(Instant::now());
                if sched.in_flight() == 0 {
                    return true;
                }
            }
            let now = Instant::now();
            while self.picked.len() < self.free_slots.len() {
                let Some(chunk) = sched.take_chunk(now) else { break };
                self.picked.push(chunk);
            }
        }
        let mut full = false;
        {
            let mut sq = self.ring.submission();
            if !self.wake_armed {
                let read = opcode::Read::new(
                    types::Fd(self.shared.wake.as_raw_fd()),
                    self.wake_buf.cast(),
                    8,
                )
                .build()
                .user_data(WAKE);
                // SAFETY: `wake_buf` is 8 writable bytes owned by this worker
                // and stays allocated until the read is known to be finished
                // (`disarm_wake`); the eventfd is open as long as `shared` is.
                full |= unsafe { sq.push(&read) }.is_err();
                self.wake_armed = true;
            }
            for chunk in self.picked.drain(..) {
                let slot = self.free_slots.pop().expect("a free slot per chunk below the depth");
                self.chunks[slot as usize] = Some(chunk);
                self.retries[slot as usize] = 0;
                self.bouncing[slot as usize] = false;
                let entry = chunk_entry(&self.regions, self.faults, None, &chunk, slot);
                // SAFETY: the buffer behind `chunk.ptr` is held by the
                // scheduler until every chunk of its read has come back (a
                // read finishes only with `in_flight == 0`, and cancelling
                // only stops new chunks), and `chunk.len` bytes from `ptr`
                // lie inside it.
                full |= unsafe { sq.push(&entry) }.is_err();
            }
        }
        if full {
            self.fatal("the submission queue is full".into());
            return true;
        }
        false
    }

    /// Takes the finished chunks from the completion queue and reports them.
    fn reap(&mut self) {
        let mut cqes = std::mem::take(&mut self.cqes);
        cqes.clear();
        {
            let mut cq = self.ring.completion();
            cq.sync();
            cqes.extend(cq.map(|cqe| (cqe.user_data(), cqe.result())));
        }
        let now = Instant::now();
        let mut finished = std::mem::take(&mut self.finished);
        for &(user_data, res) in &cqes {
            match user_data {
                WAKE => self.wake_armed = false,
                CANCEL => {}
                slot => {
                    let mut chunk =
                        self.chunks[slot as usize].expect("a completion of a live chunk");
                    let bouncing = self.bouncing[slot as usize];
                    // The injected fault stands in for the kernel's answer to a direct read
                    // (`chunk_entry` made a no-op of it).
                    let res =
                        if self.faults.efault_direct && !bouncing { -libc::EFAULT } else { res };
                    let res = match usize::try_from(res) {
                        Ok(n) if n > self.faults.most => self.faults.most as i32,
                        _ => res,
                    };
                    let again = if res == -libc::EFAULT && !bouncing {
                        // The kernel will not read into this memory: read the chunk through the
                        // slot's buffer from here on. Not a retry.
                        if !self.bounce_slot(slot) {
                            self.fatal(
                                "no memory for a buffer of the reads that go through one".into(),
                            );
                            return;
                        }
                        true
                    } else if res < 0 {
                        let again = self.should_retry(-res, slot);
                        self.retries[slot as usize] += u8::from(again);
                        again
                    } else {
                        if bouncing {
                            self.copy_bounced(&chunk, res as usize, slot);
                        }
                        self.read_on(&mut chunk, res as usize, slot)
                    };
                    if again {
                        self.chunks[slot as usize] = Some(chunk);
                        let mut sq = self.ring.submission();
                        let bounce = self.bounce[slot as usize]
                            .as_ref()
                            .filter(|_| self.bouncing[slot as usize])
                            .map(|b| b.0.as_ptr());
                        let entry =
                            chunk_entry(&self.regions, self.faults, bounce, &chunk, slot as u32);
                        // SAFETY: as in `start_chunks`: the same chunk, still
                        // held by the scheduler, with what is left of it; a
                        // read through the buffer targets the slot's own, which
                        // lives until no read is at the device.
                        if unsafe { sq.push(&entry) }.is_err() {
                            drop(sq);
                            self.fatal("the submission queue is full".into());
                            return;
                        }
                        continue;
                    }
                    self.chunks[slot as usize] = None;
                    self.free_slots.push(slot as u32);
                    let result = if res < 0 {
                        ChunkResult::Errno(-res)
                    } else {
                        ChunkResult::Bytes(chunk.done + res as usize)
                    };
                    finished.push((chunk, result));
                }
            }
        }
        self.cqes = cqes;
        if !finished.is_empty() {
            let mut sched = self.shared.lock();
            for (chunk, result) in finished.drain(..) {
                sched.chunk_done(&chunk, result, now);
            }
        }
        self.finished = finished;
    }

    /// Puts the chunk in `slot` on reads through the slot's buffer, made if the slot has none
    /// yet. False when the system has no memory for the buffer.
    fn bounce_slot(&mut self, slot: u64) -> bool {
        let i = slot as usize;
        if self.bounce[i].is_none() {
            let Some(buffer) = Bounce::new() else { return false };
            self.bounce[i] = Some(buffer);
        }
        self.bouncing[i] = true;
        self.shared.bounced.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Copies what a read through the buffer of `slot` brought (`n` bytes) to where it belongs
    /// in `chunk`, after the bytes that came before.
    fn copy_bounced(&self, chunk: &Picked, n: usize, slot: u64) {
        let n = n.min(chunk.len - chunk.done);
        let buffer = self.bounce[slot as usize].as_ref().expect("a slot that bounces has a buffer");
        // SAFETY: the read wrote `n <= BOUNCE` bytes into the buffer (it asked for at most
        // `BOUNCE`), and `n` bytes from `done` lie inside the chunk, whose memory the
        // scheduler holds until every chunk of its read has come back. The two cannot overlap:
        // the buffer is the worker's.
        unsafe { std::ptr::copy_nonoverlapping(buffer.0.as_ptr(), chunk.ptr.add(chunk.done), n) };
    }

    fn should_retry(&self, errno: i32, slot: u64) -> bool {
        matches!(errno, libc::EINTR | libc::EAGAIN) && self.retries[slot as usize] < MAX_RETRIES
    }

    /// A submission of `chunk` brought `n` bytes. Whether the rest of it is to
    /// be read: a read may come back short before the end of the file (nothing
    /// promises a whole one), and then what is missing is read again, from the
    /// last whole block that came (a direct read starts on one). Only the end
    /// of the file ends a chunk short, or `MAX_RETRIES` tries of it that
    /// brought nothing new, which the scheduler then reports as the short read
    /// it is.
    fn read_on(&mut self, chunk: &mut Picked, n: usize, slot: u64) -> bool {
        let got = chunk.done + n;
        if got >= chunk.len || chunk.offset + got as u64 >= chunk.file_end {
            return false;
        }
        let restart = got / chunk.block * chunk.block;
        if restart > chunk.done {
            chunk.done = restart;
            return true;
        }
        let retries = &mut self.retries[slot as usize];
        if *retries < MAX_RETRIES {
            *retries += 1;
            return true;
        }
        false
    }

    /// At shutdown: cancels the eventfd read and waits for it to end, so that
    /// nothing writes into `wake_buf` after it is freed.
    fn disarm_wake(&mut self) {
        if self.wake_armed {
            let cancel = opcode::AsyncCancel::new(WAKE).build().user_data(CANCEL);
            // SAFETY: a cancel entry holds no pointers.
            if unsafe { self.ring.submission().push(&cancel) }.is_err() {
                return; // leak the 8 bytes rather than risk a write into freed memory
            }
            while self.wake_armed {
                if self.ring.submit_and_wait(1).is_err() {
                    return;
                }
                self.reap();
            }
        }
        // SAFETY: allocated by `Box::into_raw` in `new` and freed only here,
        // after the read that wrote into it has ended.
        drop(unsafe { Box::from_raw(self.wake_buf) });
        self.wake_buf = std::ptr::null_mut();
    }

    /// The ring cannot be used any more. The reason is handed to the
    /// scheduler after the worker (and its ring) has been torn down.
    fn fatal(&mut self, why: String) {
        self.failure.get_or_insert(why);
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // The buffers of the reads through one: freed unless a read may still be at the device
        // (after a fatal error, or a panic), when the ring's end is the only thing that stops
        // it; they are leaked then, as `wake_buf` is.
        if self.chunks.iter().any(Option::is_some) {
            for buffer in self.bounce.iter_mut().filter_map(Option::take) {
                std::mem::forget(buffer);
            }
        }
        // Free the eventfd buffer unless a read into it may still be pending
        // (after a fatal error); then 8 bytes are leaked instead.
        if !self.wake_buf.is_null() && !self.wake_armed {
            // SAFETY: allocated by `Box::into_raw` in `new`; no read targets
            // it, and `disarm_wake` nulls the pointer when it frees it.
            drop(unsafe { Box::from_raw(self.wake_buf) });
        }
    }
}

/// The read of what is left of `chunk`: from `done` bytes into it to its end, or, with `bounce`
/// (a slot's buffer), the next part of it, to the buffer. A read through the buffer is never a
/// fixed one. The rest of a chunk is a valid direct read (a whole number of blocks, or the end
/// of the file) and `BOUNCE` is a multiple of the block, so any part of it is too.
fn read_entry(
    regions: &[FixedRegion],
    chunk: &Picked,
    slot: u32,
    bounce: Option<*mut u8>,
) -> io_uring::squeue::Entry {
    let file = types::Fixed(u32::from(chunk.fd));
    let (len, offset) = (chunk.len - chunk.done, chunk.offset + chunk.done as u64);
    if let Some(buffer) = bounce {
        let len = len.min(BOUNCE);
        return opcode::Read::new(file, buffer, len as u32)
            .offset(offset)
            .build()
            .user_data(u64::from(slot));
    }
    // SAFETY: `done < len`, so the pointer stays inside the chunk.
    let ptr = unsafe { chunk.ptr.add(chunk.done) };
    let addr = ptr as usize;
    let fixed =
        regions.iter().position(|r| addr >= r.ptr as usize && addr + len <= r.ptr as usize + r.len);
    let entry = match fixed {
        Some(index) => {
            opcode::ReadFixed::new(file, ptr, len as u32, index as u16).offset(offset).build()
        }
        None => opcode::Read::new(file, ptr, len as u32).offset(offset).build(),
    };
    entry.user_data(u64::from(slot))
}

/// What goes into the submission queue for `chunk`: its read, or, under the test fault that
/// fails every direct read (`Faults::efault_direct`), a no-op that `reap` turns into `EFAULT`,
/// until the chunk reads through a buffer.
fn chunk_entry(
    regions: &[FixedRegion],
    faults: Faults,
    bounce: Option<*mut u8>,
    chunk: &Picked,
    slot: u32,
) -> io_uring::squeue::Entry {
    if faults.efault_direct && bounce.is_none() {
        return opcode::Nop::new().build().user_data(u64::from(slot));
    }
    read_entry(regions, chunk, slot, bounce)
}
