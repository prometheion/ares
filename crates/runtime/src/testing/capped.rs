//! A locker whose devices reach only so much memory, for the tests of a RAM tier that goes on in
//! ordinary memory (#568).

use std::sync::{Arc, Mutex, MutexGuard};

use super::DisplacedLocker;
use crate::expert_store::{Locked, Locker, StoreError};

#[derive(Debug, Default)]
struct State {
    /// The bytes the devices may reach, and those they do.
    cap: usize,
    visible: usize,
    /// The pieces of ordinary memory: where they lie, and their bytes.
    ordinary: Vec<(usize, usize)>,
}

/// Gives pieces the devices reach up to a cap, and ordinary ones past it: in place, or each in
/// memory of its own ([`CappedLocker::displaced`]). A clone sees the same pieces.
#[derive(Clone, Debug)]
pub struct CappedLocker {
    state: Arc<Mutex<State>>,
    displaced: Option<DisplacedLocker>,
}

impl CappedLocker {
    /// The devices reach at most `cap` bytes.
    pub fn new(cap: usize) -> Self {
        let state = State { cap, ..State::default() };
        Self { state: Arc::new(Mutex::new(state)), displaced: None }
    }

    /// The same with pieces in memory of their own.
    pub fn displaced(cap: usize) -> Self {
        Self { displaced: Some(DisplacedLocker::new()), ..Self::new(cap) }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_cap(&self, cap: usize) {
        self.state().cap = cap;
    }

    /// The bytes of ordinary memory the pieces hold.
    pub fn ordinary(&self) -> usize {
        self.state().ordinary.iter().map(|(_, len)| len).sum()
    }

    /// Whether any of the `len` bytes at `at` lie in ordinary memory.
    pub fn is_ordinary(&self, at: *const u8, len: usize) -> bool {
        let at = at as usize;
        self.state().ordinary.iter().any(|(start, bytes)| *start < at + len && at < start + bytes)
    }

    /// The piece at `ptr`, or in memory of its own.
    ///
    /// # Safety
    ///
    /// As [`Locker::lock`].
    unsafe fn piece(
        &mut self,
        ptr: *mut u8,
        len: usize,
        ordinary: bool,
    ) -> Result<Locked, StoreError> {
        let memory = match &mut self.displaced {
            // SAFETY: the caller's.
            Some(displaced) => Some(unsafe { displaced.lock(ptr, len)? }),
            None => None,
        };
        let at = memory.as_ref().and_then(|memory| memory.at);
        let start = at.map_or(ptr as usize, |at| at.as_ptr() as usize);
        let mut state = self.state();
        match ordinary {
            true => state.ordinary.push((start, len)),
            false => state.visible += len,
        }
        let hold = Hold { of: self.state.clone(), start, len, ordinary, _memory: memory };
        Ok(Locked { hold: Box::new(hold), at })
    }
}

struct Hold {
    of: Arc<Mutex<State>>,
    start: usize,
    len: usize,
    ordinary: bool,
    _memory: Option<Locked>,
}

// SAFETY: a token; the memory it holds is only its owner's.
unsafe impl Send for Hold {}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut state = self.of.lock().unwrap_or_else(|e| e.into_inner());
        match self.ordinary {
            true => state.ordinary.retain(|(start, _)| *start != self.start),
            false => state.visible -= self.len,
        }
    }
}

impl Locker for CappedLocker {
    unsafe fn lock(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError> {
        let full = {
            let state = self.state();
            state.visible + len > state.cap
        };
        if full {
            return Err(StoreError::NoRoom(format!("the devices reach no {len} bytes more")));
        }
        // SAFETY: the caller's.
        unsafe { self.piece(ptr, len, false) }
    }

    unsafe fn lock_ordinary(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError> {
        // SAFETY: the caller's.
        unsafe { self.piece(ptr, len, true) }
    }

    fn in_place(&self) -> bool {
        self.displaced.is_none()
    }
}
