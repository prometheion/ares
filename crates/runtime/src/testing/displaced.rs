//! A locker whose pieces lie in memory of their own, for the tests of the expert store's RAM
//! tier on a device that takes no host pages (#438).

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::expert_store::{Locked, Locker, StoreError};

/// What a piece is filled with when it is made, to catch a read of bytes that nothing wrote:
/// the driver's memory is not zeroed either.
const FILL: u8 = 0xA5;

/// Gives every piece memory of its own (`std::alloc`, aligned to a page), as the driver's
/// memory is on AMD's Vulkan drivers, and counts the bytes that are alive. The region the
/// pieces belong to is address space only: a read or write of the tier that does not go through
/// the piece's own address faults, or finds the fill byte `0xA5`, in a test.
#[derive(Clone, Debug, Default)]
pub struct DisplacedLocker {
    /// The bytes of the pieces made and not yet dropped.
    pub live: Arc<AtomicUsize>,
}

impl DisplacedLocker {
    pub fn new() -> Self {
        Self::default()
    }

    /// The bytes of the pieces that are alive now.
    pub fn bytes(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }
}

/// One piece's memory.
struct Piece {
    ptr: NonNull<u8>,
    layout: Layout,
    live: Arc<AtomicUsize>,
}

// SAFETY: the piece owns its memory, which only its owner touches.
unsafe impl Send for Piece {}

impl Drop for Piece {
    fn drop(&mut self) {
        // SAFETY: allocated in `lock` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        self.live.fetch_sub(self.layout.size(), Ordering::SeqCst);
    }
}

impl Locker for DisplacedLocker {
    unsafe fn lock(&mut self, _: *mut u8, len: usize) -> Result<Locked, StoreError> {
        let layout = Layout::from_size_align(len.max(1), 4096)
            .map_err(|e| StoreError::Plan(format!("a piece of {len} bytes: {e}")))?;
        // SAFETY: the layout has a non-zero size.
        let ptr = NonNull::new(unsafe { std::alloc::alloc(layout) })
            .ok_or_else(|| StoreError::NoRoom(format!("no memory for a piece of {len} bytes")))?;
        // SAFETY: the allocation is `len` bytes.
        unsafe { ptr.as_ptr().write_bytes(FILL, layout.size()) };
        self.live.fetch_add(layout.size(), Ordering::SeqCst);
        let piece = Piece { ptr, layout, live: self.live.clone() };
        Ok(Locked::elsewhere(Box::new(piece), ptr))
    }

    fn in_place(&self) -> bool {
        false
    }
}
