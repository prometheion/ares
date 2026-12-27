//! Ordinary memory for pieces of the tier of experts: what no device reaches (#568).
//!
//! The tier takes it where the devices' host heap has no room for more
//! ([`super::PinnedRam::cap_visible`]). It is memory of the process like any other, so the kernel
//! may write it to swap, and it would take the experts of a model that rests first: an expert in
//! swap comes back a few pages at a time, slower than from the model file. So a piece is locked
//! (`mlock`), for the process alone and without the driver, where the process may. Often it may
//! not: the kernel counts such memory against `RLIMIT_MEMLOCK` (8 MiB by default), which the locks
//! of the devices' drivers are not held to. Then the piece stays unlocked, [`unlocked_bytes`]
//! counts it, and the load says so.

use std::ptr::NonNull;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Mapping;

/// The bytes of pieces of the process that could not be locked.
static UNLOCKED: AtomicU64 = AtomicU64::new(0);

/// The bytes of ordinary memory the tiers of experts hold that the kernel may write to swap: the
/// process was not allowed to lock them.
pub fn unlocked_bytes() -> u64 {
    UNLOCKED.load(Ordering::Relaxed)
}

/// A piece of ordinary memory, in memory all of it. Unlocked when it is dropped.
pub(crate) struct Ordinary {
    ptr: NonNull<u8>,
    len: usize,
    locked: bool,
    /// The memory, where it is the piece's own and not a place in the tier's region.
    _own: Option<Mapping>,
}

// SAFETY: a token for memory that its owner alone touches.
unsafe impl Send for Ordinary {}

impl Ordinary {
    /// The `len` bytes at `ptr`, or memory of the piece's own without a `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` must be whole pages mapped for reading and writing until the value is dropped, which
    /// nothing uses yet.
    pub unsafe fn take(ptr: Option<NonNull<u8>>, len: usize) -> Result<Self, String> {
        let own = ptr.is_none().then(|| Mapping::new(len, "the tier of experts")).transpose()?;
        let ptr = match (&own, ptr) {
            (Some(own), _) => {
                NonNull::new(own.base.cast()).ok_or("a mapping without an address")?
            }
            (None, Some(ptr)) => ptr,
            (None, None) => unreachable!("one or the other"),
        };
        raise_the_limit();
        // SAFETY: the caller's range, or the mapping of `own`.
        let locked = unsafe { lock(ptr, len) };
        if !locked {
            // SAFETY: as above; nothing uses the memory yet.
            unsafe { bring_in(ptr, len) };
            UNLOCKED.fetch_add(len as u64, Ordering::Relaxed);
        }
        Ok(Self { ptr, len, locked, _own: own })
    }

    /// Where the piece lies.
    pub fn at(&self) -> NonNull<u8> {
        self.ptr
    }
}

impl Drop for Ordinary {
    fn drop(&mut self) {
        if self.locked {
            // SAFETY: the range `take` locked, still mapped.
            unsafe { libc::munlock(self.ptr.as_ptr().cast(), self.len) };
        } else {
            UNLOCKED.fetch_sub(self.len as u64, Ordering::Relaxed);
        }
    }
}

/// Locks the pages in memory, which brings them in, or returns false with none of them locked.
///
/// # Safety
///
/// `len` bytes at `ptr`, whole mapped pages.
unsafe fn lock(ptr: NonNull<u8>, len: usize) -> bool {
    // SAFETY: the caller's.
    unsafe {
        if libc::mlock(ptr.as_ptr().cast(), len) == 0 {
            return true;
        }
        // Pages that could not be brought in leave the range marked as locked, and what is locked
        // does not go back to the system when the tier gives the piece up.
        libc::munlock(ptr.as_ptr().cast(), len);
    }
    false
}

/// Raises what the process may lock to the most the system lets it, once.
fn raise_the_limit() {
    static RAISED: Once = Once::new();
    RAISED.call_once(|| {
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: both calls take a limit of this process.
        unsafe {
            if libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut limit) == 0
                && limit.rlim_cur < limit.rlim_max
            {
                limit.rlim_cur = limit.rlim_max;
                libc::setrlimit(libc::RLIMIT_MEMLOCK, &raw const limit);
            }
        }
    });
}

/// Brings the pages into memory now, as a lock would: the watch over the machine's memory then
/// sees them gone at once, and no step waits for them.
///
/// # Safety
///
/// `len` bytes at `ptr`, whole pages mapped for writing, which nothing uses yet.
unsafe fn bring_in(ptr: NonNull<u8>, len: usize) {
    // SAFETY: the caller's.
    if unsafe { libc::madvise(ptr.as_ptr().cast(), len, libc::MADV_POPULATE_WRITE) } == 0 {
        return;
    }
    // A kernel before 5.14.
    for page in (0..len).step_by(4096) {
        // SAFETY: inside the range.
        unsafe { ptr.as_ptr().add(page).write_volatile(0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lock that fails because the pages cannot be brought in has marked the range: the mark has
    /// to go, or the memory would not go back to the system.
    #[test]
    fn a_lock_that_fails_leaves_nothing_locked() {
        let len = 64 << 10;
        let own = Mapping::new(len, "a test").unwrap();
        let ptr = NonNull::new(own.base.cast::<u8>()).unwrap();
        // SAFETY: a mapping of its own, which nothing reads or writes.
        unsafe {
            assert_eq!(libc::mprotect(own.base, len, libc::PROT_NONE), 0);
            assert!(!lock(ptr, len), "pages nobody may touch cannot be brought in");
        }
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let start = format!("{:x}-", own.base as usize);
        let flags = maps
            .lines()
            .skip_while(|line| !line.starts_with(&start))
            .find_map(|line| line.strip_prefix("VmFlags:"))
            .expect("the mapping");
        assert!(!flags.split_whitespace().any(|flag| flag == "lo"), "{flags}");
    }

    #[test]
    fn a_piece_is_in_memory_at_once_and_is_its_owners() {
        let len = 4 << 20;
        // SAFETY: memory of its own.
        let piece = unsafe { Ordinary::take(None, len) }.unwrap();
        let mut pages = vec![0u8; len / 4096];
        // SAFETY: the piece is mapped and `pages` has a byte per page.
        let failed =
            unsafe { libc::mincore(piece.at().as_ptr().cast(), len, pages.as_mut_ptr()) } != 0;
        assert!(!failed && pages.iter().all(|page| page & 1 == 1), "all of it is in memory");
        // SAFETY: the piece is `len` bytes for writing.
        unsafe { piece.at().as_ptr().write_bytes(7, len) };
    }
}
