//! The memory of the RAM tier: one range of addresses, page-locked in pieces.
//!
//! The tier's slots lie at fixed offsets in one range, so that a slot's
//! address never changes. The range is address space only: a piece of it
//! takes memory when it is locked and gives it back to the system when it is
//! released (unlocked, then `MADV_DONTNEED`), which is how the tier follows
//! the memory the machine has. Page-locked memory is not reclaimed by the
//! kernel, so nothing but this gives it back.
//!
//! On a device that takes no host pages (AMD's Vulkan drivers, #438) a piece cannot be locked
//! where it lies: its locker gives it memory of its own, which the driver allocated and the host
//! maps ([`Locked::elsewhere`]). The region is then address space only, never touched
//! (`PROT_NONE`), the offsets keep their meaning, and [`HostRegion::at`] turns an offset into the
//! address in its piece's own memory.
//!
//! Where the memory a device reaches has a limit of its own (the host heap on Vulkan, #568), a
//! piece that does not fit under it takes ordinary memory instead ([`Locker::lock_ordinary`]):
//! the process's own, at the same place in the region, which the CPU computes from and the reader
//! reads into as from any piece. No device may be given an address in it: every address a device
//! gets comes from `HostRegion::for_device`, which refuses such a piece.
//!
//! A piece is locked once: a released piece keeps its lock until its
//! [`Released`] is dropped and its unlock done (where no step runs, see
//! [`ares_cuda::gate`]), and it is not locked again before. The driver
//! refuses to lock a range that a lock still covers
//! (`CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED`), and a release done after
//! a second lock would give back memory the tier uses again.

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ares_core::Ledger;

use super::StoreError;

/// The bytes of a piece, about: what is locked or released at a time (a
/// piece is whole slots). See "Host memory" in `docs/dev/architecture/host-memory.md` for the
/// times that chose it.
pub const PIECE: usize = 64 << 20;

/// The region starts on this boundary, which is that of a huge page.
const ALIGN: usize = 2 << 20;

/// A locked piece of a region: what holds it, and where its bytes lie.
pub struct Locked {
    /// Holds the piece; dropping it unlocks the piece or frees its memory, where no step runs
    /// (the region retires it with [`ares_cuda::gate::retire`]).
    pub hold: Box<dyn Any + Send>,
    /// Where the piece's bytes lie when not at their place in the region: memory of the
    /// piece's own (the driver's, #438), whole pages, aligned to a page. `None`: in place.
    pub at: Option<NonNull<u8>>,
}

impl std::fmt::Debug for Locked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Locked({})", self.at.map_or("in place".to_owned(), |at| format!("at {at:p}")))
    }
}

impl Locked {
    /// A piece locked where it lies in the region.
    pub fn here(hold: Box<dyn Any + Send>) -> Self {
        Self { hold, at: None }
    }

    /// A piece whose bytes lie at `at`, in memory of its own.
    pub fn elsewhere(hold: Box<dyn Any + Send>, at: NonNull<u8>) -> Self {
        Self { hold, at: Some(at) }
    }
}

/// Page-locks pieces of a region.
pub trait Locker: Send {
    /// Page-locks `len` bytes at `ptr`, or, where [`Locker::in_place`] is false, gives the
    /// piece memory of its own of `len` bytes ([`Locked::elsewhere`]; `ptr` is then only where
    /// the piece lies in the region's address space). What comes back unlocks or frees them
    /// when it is dropped. A range that a lock still covers is not locked again (a device's
    /// lock fails then).
    ///
    /// # Safety
    ///
    /// The range must be mapped, start on a page and be whole pages, and
    /// stay mapped until the returned value has been dropped (for a locker that is not in
    /// place: `ptr` is not read or written).
    unsafe fn lock(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError>;

    /// Gives the piece ordinary memory, which no device reaches, when [`Locker::lock`] had no room
    /// ([`StoreError::NoRoom`]). It is where `lock` would have put it: in place, or memory of its
    /// own where [`Locker::in_place`] is false. No room either for a locker that has none to give.
    ///
    /// # Safety
    ///
    /// As [`Locker::lock`].
    unsafe fn lock_ordinary(&mut self, _ptr: *mut u8, _len: usize) -> Result<Locked, StoreError> {
        Err(StoreError::NoRoom("the tier lies in memory the devices reach alone".into()))
    }

    /// Whether pieces are locked where they lie in the region. Asked once, when the region is
    /// made. False: every piece has memory of its own, and the region is address space only.
    fn in_place(&self) -> bool {
        true
    }
}

/// Locks nothing: for tests and for a store whose device is not a GPU.
struct NoLock;

impl Locker for NoLock {
    unsafe fn lock(&mut self, _: *mut u8, _: usize) -> Result<Locked, StoreError> {
        Ok(Locked::here(Box::new(())))
    }
}

/// Locks for a device, with the bytes reserved elsewhere.
struct DeviceLock(ares_gpu::HostDevice);

impl Locker for DeviceLock {
    unsafe fn lock(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError> {
        // Mapped for the devices, as the engine's tier is (`PinnedRam::expert_pieces`), or, on a
        // device that takes no host pages, memory of the piece's own (#438).
        // SAFETY: the caller's contract is that of the lock.
        let (hold, at) = unsafe { crate::ram::lock_piece(&self.0, ptr, len, "RAM tier")? };
        Ok(match at {
            Some(at) => Locked::elsewhere(Box::new(hold), at),
            None => Locked::here(Box::new(hold)),
        })
    }

    fn in_place(&self) -> bool {
        self.0.imports_host_pages()
    }
}

/// Address space of the process, unmapped when the last user of it is gone.
struct Mapping {
    base: *mut libc::c_void,
    mapped: usize,
    ptr: NonNull<u8>,
}

// SAFETY: the mapping is plain memory; who may touch which part of it is the
// business of the region and the store.
unsafe impl Send for Mapping {}
// SAFETY: as above; the mapping itself is never changed after it is made.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Address space of `len` bytes: memory the tier's slots lie in (`in_place`), or, where
    /// every piece has memory of its own, address space nothing may touch (`PROT_NONE`: a
    /// pointer into it that was not turned into its piece's address faults, where it would read
    /// zero pages).
    fn new(len: usize, in_place: bool) -> Result<Self, StoreError> {
        let mapped = len.next_multiple_of(ALIGN) + ALIGN;
        let prot = if in_place { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_NONE };
        // SAFETY: an anonymous mapping of fresh address space.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(StoreError::Plan(format!(
                "no address space for a RAM tier of {len} bytes: {}",
                std::io::Error::last_os_error()
            )));
        }
        let start = (base as usize).next_multiple_of(ALIGN);
        let ptr = NonNull::new(start as *mut u8)
            .ok_or_else(|| StoreError::Plan("a mapping without an address".into()))?;
        Ok(Self { base, mapped, ptr })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the range is the one `mmap` returned, and every lock on it
        // and every user of it is gone: they hold the mapping.
        unsafe { libc::munmap(self.base, self.mapped) };
    }
}

/// A piece that the tier has given up: dropping it unlocks the memory and
/// returns it to the system, at once where no step runs and else when the
/// step ends. That takes time, so it is dropped where nothing waits for it.
/// Until it is done the piece is not locked again.
pub struct Released {
    lock: Option<Box<dyn Any + Send>>,
    map: Arc<Mapping>,
    /// The region's mark that the piece is on its way back: cleared once it
    /// is unlocked and returned.
    releasing: Arc<AtomicBool>,
    at: usize,
    len: usize,
    /// Whether the piece lay in the region: its pages go back to the system with
    /// `MADV_DONTNEED`. A piece with memory of its own gives that back when its hold is
    /// dropped.
    in_place: bool,
}

impl Released {
    /// The bytes of the piece.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::fmt::Debug for Released {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Released({} bytes at {})", self.len, self.at)
    }
}

impl Drop for Released {
    fn drop(&mut self) {
        let back = GiveBack {
            map: self.map.clone(),
            releasing: self.releasing.clone(),
            at: self.at,
            len: self.len,
            in_place: self.in_place,
        };
        // Unlocked first (locked pages cannot be given back), then returned:
        // a tuple drops its fields in order.
        ares_cuda::gate::retire((self.lock.take(), back));
    }
}

/// Returns an unlocked piece to the system when it is dropped, and marks it
/// free to be locked again.
struct GiveBack {
    map: Arc<Mapping>,
    releasing: Arc<AtomicBool>,
    at: usize,
    len: usize,
    in_place: bool,
}

impl Drop for GiveBack {
    fn drop(&mut self) {
        if self.in_place {
            // SAFETY: the range is whole pages inside the mapping, which this
            // holds, and no slot of the tier lies in the piece any more.
            unsafe {
                libc::madvise(
                    self.map.ptr.as_ptr().add(self.at).cast(),
                    self.len,
                    libc::MADV_DONTNEED,
                );
            }
        }
        // The piece may be locked again; whoever sees this sees it unlocked.
        self.releasing.store(false, Ordering::Release);
    }
}

/// The memory of the RAM tier.
pub struct HostRegion {
    /// Per piece: what holds it locked. Dropped before the mapping.
    locks: Vec<Option<Box<dyn Any + Send>>>,
    /// Per piece: it was released and its [`Released`] is not dropped yet.
    releasing: Vec<Arc<AtomicBool>>,
    locker: Box<dyn Locker>,
    map: Arc<Mapping>,
    len: usize,
    /// Where every piece starts, and its bytes: one piece, the whole region,
    /// until the store says how its slots lie ([`HostRegion::cut`]).
    spans: Vec<(usize, usize)>,
    /// The bytes the store locks when it is built.
    start: usize,
    /// Whether pieces are locked where they lie ([`Locker::in_place`]); not: each locked piece
    /// has memory of its own, at its entry of `bases`.
    in_place: bool,
    /// Per piece, where its bytes lie while it is locked, if not in place.
    bases: Vec<Option<NonNull<u8>>>,
    /// Per piece: it lies in ordinary memory, which no device reaches.
    ordinary: Vec<bool>,
    /// The bytes of those pieces.
    ordinary_bytes: usize,
}

// SAFETY: the region is memory that only the store uses, and the store is used
// by one thread at a time.
unsafe impl Send for HostRegion {}

impl Drop for HostRegion {
    fn drop(&mut self) {
        // The locks go before the mapping, also when they are unlocked after a
        // step that runs now.
        let locks = std::mem::take(&mut self.locks);
        ares_cuda::gate::retire((locks, self.map.clone()));
    }
}

impl std::fmt::Debug for HostRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HostRegion({} bytes, {} locked)", self.len, self.locked_bytes())
    }
}

impl HostRegion {
    /// `len` bytes of address space, of which the store locks `start` bytes
    /// with `locker` when it is built, in the pieces its slots lie in, and
    /// more or fewer as its owner says later.
    pub fn elastic(len: usize, start: usize, locker: Box<dyn Locker>) -> Result<Self, StoreError> {
        let len = len.max(1).next_multiple_of(4096);
        let in_place = locker.in_place();
        let map = Arc::new(Mapping::new(len, in_place)?);
        Ok(Self {
            locks: vec![None],
            releasing: vec![Arc::default()],
            locker,
            map,
            len,
            spans: vec![(0, len)],
            start: start.min(len),
            in_place,
            bases: vec![None],
            ordinary: vec![false],
            ordinary_bytes: 0,
        })
    }

    /// `len` page-locked bytes, reserved in the ledger of pinned RAM.
    ///
    /// The memory is the process's own, locked in place for the device
    /// (`cuMemHostRegister`), not memory the driver allocates
    /// (`cuMemHostAlloc`): direct I/O cannot read into the driver's mapping,
    /// and the reads of the tier would fall back to the page cache. A device
    /// that takes no host pages (AMD's Vulkan drivers, #438) has memory of its
    /// own for each piece, which the reader's reads reach through a buffer
    /// (`ares_io`'s EFAULT bounce).
    pub fn pinned(
        device: impl Into<ares_gpu::HostDevice>,
        ledger: &mut Ledger,
        len: usize,
    ) -> Result<Self, StoreError> {
        let len = len.max(1).next_multiple_of(4096);
        ledger.reserve("expert RAM tier", len as u64)?;
        Self::elastic(len, len, Box::new(DeviceLock(device.into())))
    }

    /// `len` bytes of ordinary memory aligned to `align` (at most 2 MiB):
    /// for tests and for a store whose device is not a GPU.
    pub fn unpinned(len: usize, align: usize) -> Self {
        assert!(align <= ALIGN, "a region is aligned to 2 MiB");
        Self::elastic(len, len, Box::new(NoLock)).expect("address space for a region")
    }

    /// The same region, of which only `start` bytes are locked when the
    /// store is built: for tests of a tier that grows and shrinks.
    pub fn starting_with(mut self, start: usize) -> Self {
        self.start = start.min(self.len);
        self
    }

    /// Cuts the region into the pieces `spans` (where each starts and its
    /// bytes: whole pages that do not overlap), before anything is locked.
    pub(super) fn cut(&mut self, spans: &[(usize, usize)]) {
        debug_assert!(self.locks.iter().all(Option::is_none), "before anything is locked");
        debug_assert!(spans.iter().all(|(at, len)| at + len <= self.len));
        debug_assert!(
            spans.windows(2).all(|pair| pair[0].0 + pair[0].1 <= pair[1].0),
            "the pieces lie in ascending order ({spans:?})"
        );
        self.spans = spans.to_vec();
        self.locks = spans.iter().map(|_| None).collect();
        self.releasing = spans.iter().map(|_| Arc::default()).collect();
        self.bases = spans.iter().map(|_| None).collect();
        self.ordinary = vec![false; spans.len()];
    }

    /// Whether pieces are locked where they lie in the region ([`Locker::in_place`]). If not,
    /// every locked piece has memory of its own, the region's own pages are never touched, and
    /// an address in the tier is found with `HostRegion::at`.
    pub fn in_place(&self) -> bool {
        self.in_place
    }

    /// The address of `len` bytes at `offset` of the region: in place, that offset from the
    /// start of the region; otherwise the same bytes in their piece's own memory
    /// (`offset - piece start` from where the piece lies). A piece that is not locked has no
    /// memory: the address then lies in the region's address space, which faults when it is
    /// touched. The bytes must lie in one piece.
    pub(super) fn at(&self, offset: usize, len: usize) -> *mut u8 {
        debug_assert!(offset < self.len, "an offset {offset} in a region of {} bytes", self.len);
        if !self.in_place {
            let piece = self.piece_of(offset);
            let (start, piece_len) = self.spans[piece];
            debug_assert!(
                offset >= start && offset + len <= start + piece_len,
                "{len} bytes at {offset} are not in one piece ({start}, {piece_len} bytes)"
            );
            if let Some(base) = self.bases[piece] {
                // SAFETY: the offset is inside the piece's own memory, which is as long as
                // the piece and stays until the piece is released.
                return unsafe { base.as_ptr().add(offset - start) };
            }
        }
        // SAFETY: the offset is inside the region's address space.
        unsafe { self.map.ptr.as_ptr().add(offset) }
    }

    /// The piece that holds `offset`.
    fn piece_of(&self, offset: usize) -> usize {
        self.spans.partition_point(|(start, _)| *start <= offset).saturating_sub(1)
    }

    /// The address of `len` bytes at `offset` of the region for a copy a device makes, or for
    /// its kernels to read. This is the one place where a device gets an address in the tier: a
    /// piece of ordinary memory is refused.
    pub(super) fn for_device(&self, offset: usize, len: usize) -> Result<*mut u8, StoreError> {
        let piece = self.piece_of(offset);
        if self.ordinary[piece] {
            return Err(StoreError::Plan(format!(
                "a device was to reach piece {piece} of the RAM tier, which lies in ordinary memory"
            )));
        }
        Ok(self.at(offset, len))
    }

    /// Whether the piece that holds `offset` lies in ordinary memory, which no device reaches.
    pub(super) fn is_ordinary_at(&self, offset: usize) -> bool {
        self.ordinary[self.piece_of(offset)]
    }

    /// Whether piece `index` lies in ordinary memory.
    pub fn is_ordinary(&self, index: usize) -> bool {
        self.ordinary[index]
    }

    /// The bytes of the held pieces that lie in ordinary memory.
    pub fn ordinary_bytes(&self) -> usize {
        self.ordinary_bytes
    }

    pub(super) fn ptr(&self) -> NonNull<u8> {
        self.map.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn n_pieces(&self) -> usize {
        self.spans.len()
    }

    pub(super) fn start(&self) -> usize {
        self.start
    }

    /// Where piece `index` starts in the region, and its bytes.
    pub fn span(&self, index: usize) -> (usize, usize) {
        self.spans[index]
    }

    pub fn is_locked(&self, index: usize) -> bool {
        self.locks[index].is_some()
    }

    /// Whether piece `index` was released and its [`Released`] is not
    /// dropped yet: its lock still covers it, so it cannot be locked again.
    pub fn is_releasing(&self, index: usize) -> bool {
        self.releasing[index].load(Ordering::Acquire)
    }

    /// Bytes that are locked now, those of ordinary memory with them.
    pub fn locked_bytes(&self) -> usize {
        (0..self.locks.len()).filter(|i| self.is_locked(*i)).map(|i| self.span(i).1).sum()
    }

    /// The address of piece `index` and its bytes.
    pub fn piece_ptr(&self, index: usize) -> (*mut u8, usize) {
        let (at, len) = self.span(index);
        // SAFETY: the span is inside the mapping.
        (unsafe { self.map.ptr.as_ptr().add(at) }, len)
    }

    /// Locks piece `index` with the region's own locker. A piece whose
    /// release is not dropped yet is refused. With `ordinary` a piece the devices' memory has no
    /// room for takes ordinary memory, where the locker has some.
    pub(super) fn lock(&mut self, index: usize, ordinary: bool) -> Result<(), StoreError> {
        if self.is_locked(index) {
            return Ok(());
        }
        if self.is_releasing(index) {
            return Err(StoreError::Plan(format!(
                "piece {index} of the RAM tier would be locked again while its release still \
                 holds its lock"
            )));
        }
        let (ptr, len) = self.piece_ptr(index);
        // SAFETY: the piece is whole pages of the mapping, which outlives
        // the lock: the locks are dropped before the mapping, and a released
        // piece holds the mapping.
        let mut locked = unsafe { self.locker.lock(ptr, len) };
        let mut lies_ordinary = false;
        if ordinary && matches!(locked, Err(StoreError::NoRoom(_))) {
            // SAFETY: as above.
            match unsafe { self.locker.lock_ordinary(ptr, len) } {
                // Neither: the first says who holds the memory.
                Err(StoreError::NoRoom(_)) => {}
                other => (locked, lies_ordinary) = (other, true),
            }
        }
        let locked = locked?;
        match (self.in_place, locked.at) {
            (true, None) => {}
            (false, Some(at)) if (at.as_ptr() as usize).is_multiple_of(4096) => {
                self.bases[index] = Some(at);
            }
            (true, Some(_)) => {
                return Err(StoreError::Plan(format!(
                    "piece {index} of the RAM tier was locked in memory of its own, in a region \
                     that locks its pieces in place"
                )));
            }
            (false, Some(at)) => {
                return Err(StoreError::Plan(format!(
                    "piece {index} of the RAM tier lies at {at:p}, which is not on a page"
                )));
            }
            (false, None) => {
                return Err(StoreError::Plan(format!(
                    "piece {index} of the RAM tier was locked in place, in a region whose pieces \
                     have memory of their own"
                )));
            }
        }
        self.locks[index] = Some(locked.hold);
        self.ordinary[index] = lies_ordinary;
        self.ordinary_bytes += if lies_ordinary { len } else { 0 };
        Ok(())
    }

    /// Gives piece `index` up. Nothing of the tier may lie in it.
    pub(super) fn release(&mut self, index: usize) -> Option<Released> {
        let lock = self.locks[index].take()?;
        self.bases[index] = None;
        let (at, len) = self.span(index);
        if std::mem::take(&mut self.ordinary[index]) {
            self.ordinary_bytes -= len;
        }
        let releasing = self.releasing[index].clone();
        releasing.store(true, Ordering::Release);
        Some(Released {
            lock: Some(lock),
            map: self.map.clone(),
            releasing,
            at,
            len,
            in_place: self.in_place,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes of `len` bytes at `ptr` that are in memory.
    fn resident(ptr: *mut u8, len: usize) -> usize {
        let mut pages = vec![0u8; len.div_ceil(4096)];
        // SAFETY: the range is mapped and `pages` has a byte per page.
        let failed = unsafe { libc::mincore(ptr.cast(), len, pages.as_mut_ptr()) } != 0;
        assert!(!failed, "mincore: {}", std::io::Error::last_os_error());
        pages.iter().filter(|page| **page & 1 == 1).count() * 4096
    }

    /// Drops `released`, piece `index` of `region`, and waits until its memory is given back: at
    /// once, or when a job another test of this process has on the gate ends
    /// ([`ares_cuda::gate::retire`]).
    fn give_back(region: &HostRegion, index: usize, released: Released) {
        drop(released);
        let begun = std::time::Instant::now();
        while region.is_releasing(index) {
            assert!(begun.elapsed().as_secs() < 60, "piece {index} was not given back");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn a_region_takes_memory_only_for_what_is_written_and_a_released_piece_gives_it_back() {
        const MIB: usize = 1 << 20;
        let mut region = HostRegion::unpinned(64 * MIB, 4096).starting_with(16 * MIB);
        let spans: Vec<(usize, usize)> = (0..8).map(|i| (i * 8 * MIB, 8 * MIB)).collect();
        region.cut(&spans);
        assert_eq!((region.n_pieces(), region.span(1), region.start()), (8, spans[1], 16 * MIB));
        assert_eq!(region.locked_bytes(), 0);
        let whole = (region.ptr().as_ptr(), region.len());
        assert_eq!(resident(whole.0, whole.1), 0, "address space only");
        for piece in 0..2 {
            region.lock(piece, true).unwrap();
            let (ptr, len) = region.piece_ptr(piece);
            // SAFETY: the piece is the region's own memory.
            unsafe { std::ptr::write_bytes(ptr, 0xA5, len) };
        }
        assert_eq!(region.locked_bytes(), 16 * MIB);
        assert_eq!(resident(whole.0, whole.1), 16 * MIB);
        let released = region.release(1).expect("locked");
        assert_eq!((released.len(), region.locked_bytes()), (8 * MIB, 8 * MIB));
        assert_eq!(resident(whole.0, whole.1), 16 * MIB, "not before it is dropped");
        // Its lock is in the release until that is dropped: no second lock.
        assert!(region.is_releasing(1) && !region.is_locked(1));
        assert!(region.lock(1, true).is_err(), "a piece on its way back is not locked again");
        give_back(&region, 1, released);
        assert_eq!(resident(whole.0, whole.1), 8 * MIB, "the piece went back to the system");
        assert!(region.release(1).is_none(), "not locked any more");
        // The piece reads as new memory when it is taken again.
        region.lock(1, true).unwrap();
        let (ptr, _) = region.piece_ptr(1);
        // SAFETY: as above.
        assert_eq!(unsafe { *ptr }, 0);
    }

    /// #438: where pieces have memory of their own the offsets keep their meaning and `at` finds
    /// each piece's bytes in its own memory, a released piece's memory goes with its release, and
    /// the piece gets new memory when it is locked again.
    #[test]
    fn a_piece_locked_elsewhere_is_found_at_its_own_address_and_released_with_it() {
        use crate::testing::DisplacedLocker;
        const MIB: usize = 1 << 20;
        let locker = DisplacedLocker::new();
        let live = locker.clone();
        let mut region = HostRegion::elastic(24 * MIB, 24 * MIB, Box::new(locker)).unwrap();
        assert!(!region.in_place());
        let spans: Vec<(usize, usize)> = (0..3).map(|i| (i * 8 * MIB, 8 * MIB)).collect();
        region.cut(&spans);
        region.lock(0, true).unwrap();
        region.lock(2, true).unwrap();
        assert_eq!(live.bytes(), 16 * MIB);
        // A byte of piece 0 is at its own memory, not at the region's address.
        let base0 = region.bases[0].expect("piece 0 has memory").as_ptr();
        assert_eq!(region.at(5, 1), base0.wrapping_add(5));
        assert_ne!(base0, region.ptr().as_ptr());
        let base2 = region.bases[2].expect("piece 2 has memory").as_ptr();
        assert_eq!(region.at(16 * MIB + 77, 100), base2.wrapping_add(77));
        // The piece's memory is as long as the piece, and written through its address.
        // SAFETY: the piece is 8 MiB of live memory of the locker.
        unsafe { region.at(8 * MIB - 4, 4).write_bytes(7, 4) };
        // SAFETY: as above; piece 0 and piece 2 are 8 MiB each.
        unsafe {
            assert_eq!(*base0.add(8 * MIB - 1), 7, "the last byte of piece 0");
            assert_eq!(*base2, 0xA5, "the first byte of another piece");
        }
        // Piece 1 is not locked: its address lies in the region's address space.
        assert_eq!(region.at(8 * MIB + 3, 1), region.ptr().as_ptr().wrapping_add(8 * MIB + 3));
        // Released: nothing more is given back to the system by madvise, and the memory goes
        // when the release is dropped.
        let released = region.release(2).expect("locked");
        assert_eq!(region.bases[2], None);
        assert_eq!(live.bytes(), 16 * MIB, "not before it is dropped");
        assert!(region.lock(2, true).is_err(), "a piece on its way back is not locked again");
        give_back(&region, 2, released);
        assert_eq!(live.bytes(), 8 * MIB);
        assert_eq!(region.at(16 * MIB + 77, 1), region.ptr().as_ptr().wrapping_add(16 * MIB + 77));
        // Locked again, it is memory of its own once more.
        region.lock(2, true).unwrap();
        assert_eq!(live.bytes(), 16 * MIB);
        assert!(region.bases[2].is_some());
        // SAFETY: as above.
        assert_eq!(unsafe { *region.at(16 * MIB + 77, 1) }, 0xA5);
    }

    /// #568: past what the devices reach a piece takes ordinary memory, if it may, and no address
    /// in it is given for a device; the piece taken again may be one the devices reach.
    #[test]
    fn no_address_in_a_piece_of_ordinary_memory_is_given_to_a_device() {
        use crate::testing::CappedLocker;
        const MIB: usize = 1 << 20;
        for locker in [CappedLocker::new(8 * MIB), CappedLocker::displaced(8 * MIB)] {
            let seen = locker.clone();
            let mut region = HostRegion::elastic(16 * MIB, 16 * MIB, Box::new(locker)).unwrap();
            region.cut(&[(0, 8 * MIB), (8 * MIB, 8 * MIB)]);
            region.lock(0, true).unwrap();
            assert!(matches!(region.lock(1, false), Err(StoreError::NoRoom(_))), "none asked for");
            region.lock(1, true).unwrap();
            assert_eq!((region.is_ordinary(0), region.is_ordinary(1)), (false, true));
            assert_eq!((region.locked_bytes(), region.ordinary_bytes()), (16 * MIB, 8 * MIB));
            // The last byte of the one, the first of the other.
            assert_eq!(region.for_device(8 * MIB - 1, 1).unwrap(), region.at(8 * MIB - 1, 1));
            let refused = region.for_device(8 * MIB, 1).unwrap_err().to_string();
            assert!(
                refused.contains("piece 1 of the RAM tier, which lies in ordinary"),
                "{refused}"
            );
            // The host writes and reads it as any other.
            let at = region.at(8 * MIB, 4096);
            assert!(seen.is_ordinary(at, 1));
            // SAFETY: the piece is 8 MiB of the region's memory.
            unsafe { at.write_bytes(3, 4096) };
            let released = region.release(1).unwrap();
            give_back(&region, 1, released);
            assert_eq!((seen.ordinary(), region.ordinary_bytes()), (0, 0));
            seen.set_cap(16 * MIB);
            region.lock(1, true).unwrap();
            assert!(region.for_device(8 * MIB, 1).is_ok());
        }
    }

    /// A locker whose pieces are not where it said they would be is refused by name: a piece in
    /// place in a region of memory of their own, a piece with memory of its own in a region that
    /// is in place, and memory that is not on a page.
    #[test]
    fn a_piece_in_the_wrong_place_for_its_region_is_refused() {
        /// Says what `claims_in_place` says and gives `answer`'s kind of piece.
        struct Wrong {
            claims_in_place: bool,
            answer: fn(*mut u8) -> Locked,
        }
        impl Locker for Wrong {
            unsafe fn lock(&mut self, ptr: *mut u8, _: usize) -> Result<Locked, StoreError> {
                Ok((self.answer)(ptr))
            }
            fn in_place(&self) -> bool {
                self.claims_in_place
            }
        }
        let elsewhere = |ptr: *mut u8| Locked::elsewhere(Box::new(()), NonNull::new(ptr).unwrap());
        let unaligned = |ptr: *mut u8| {
            Locked::elsewhere(Box::new(()), NonNull::new(ptr.wrapping_add(8)).unwrap())
        };
        let here = |_: *mut u8| Locked::here(Box::new(()));
        type Answer = fn(*mut u8) -> Locked;
        let cases: [(bool, Answer, &str); 3] = [
            (false, here, "was locked in place"),
            (true, elsewhere, "memory of its own, in a region that locks its pieces in place"),
            (false, unaligned, "not on a page"),
        ];
        for (claims_in_place, answer, said) in cases {
            let wrong = Wrong { claims_in_place, answer };
            let mut region =
                HostRegion::elastic(8 << 20, 8 << 20, Box::new(wrong)).expect("address space");
            let error = region.lock(0, true).unwrap_err().to_string();
            assert!(error.contains("piece 0 of the RAM tier") && error.contains(said), "{error}");
            assert!(!region.is_locked(0), "nothing is held after a refusal");
        }
    }

    /// How long a device's lock on a GiB of the region takes in pieces of
    /// several sizes, and its release, with what the kernel counts as this
    /// process's resident memory before and after. Opens a GPU: skipped
    /// unless `ARES_TEST_CUDA=1`.
    #[test]
    fn a_gib_is_locked_and_released_in_pieces_and_the_kernel_counts_it() {
        if std::env::var_os("ARES_TEST_CUDA").is_none() {
            eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
            return;
        }
        const MIB: usize = 1 << 20;
        let rss = || {
            let text = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
            text.split_whitespace().nth(1).and_then(|p| p.parse::<usize>().ok()).unwrap_or(0) * 4096
        };
        let device = ares_cuda::Device::open(0, ares_cuda::Wait::Block).expect("device 0");
        for piece in [16 * MIB, 64 * MIB, 256 * MIB] {
            let locker = Box::new(DeviceLock((&device).into()));
            let mut region = HostRegion::elastic(1024 * MIB, 0, locker).unwrap();
            let pieces = 1024 * MIB / piece;
            region.cut(&(0..pieces).map(|i| (i * piece, piece)).collect::<Vec<_>>());
            for round in 0..2 {
                let before = rss();
                let mut slowest = std::time::Duration::ZERO;
                let begun = std::time::Instant::now();
                for index in 0..pieces {
                    let one = std::time::Instant::now();
                    region.lock(index, true).unwrap();
                    slowest = slowest.max(one.elapsed());
                }
                let locking = begun.elapsed();
                let locked = rss();
                assert!(
                    locked >= before + 1000 * MIB,
                    "a locked GiB is resident: {before} {locked}"
                );
                let begun = std::time::Instant::now();
                let mut slowest_release = std::time::Duration::ZERO;
                for index in 0..pieces {
                    let one = std::time::Instant::now();
                    drop(region.release(index).expect("locked"));
                    slowest_release = slowest_release.max(one.elapsed());
                }
                let releasing = begun.elapsed();
                let after = rss();
                assert!(after + 1000 * MIB <= locked, "a released GiB is gone: {locked} {after}");
                eprintln!(
                    "RES pieces of {} MiB, round {round}: 1 GiB locked in {:.1} ms (slowest piece \
                     {:.2} ms), released in {:.1} ms (slowest piece {:.2} ms); resident {} -> {} \
                     -> {} MiB",
                    piece / MIB,
                    locking.as_secs_f64() * 1e3,
                    slowest.as_secs_f64() * 1e3,
                    releasing.as_secs_f64() * 1e3,
                    slowest_release.as_secs_f64() * 1e3,
                    before / MIB,
                    locked / MIB,
                    after / MIB,
                );
            }
        }
    }
}
