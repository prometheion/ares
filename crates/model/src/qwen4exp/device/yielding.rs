//! A lock whose threads that only help with what it guards give way to the threads that
//! need it.
//!
//! The threads that drive a step share the expert store and the n-gram rows behind a lock
//! each (`flow.rs`). A thread whose work needs one takes it and waits for it; a thread that
//! waits for something else (the device before's rows in a pass, its own device at the end
//! of a step) serves them meanwhile, taking the lock with `try_lock` again and again
//! (`Flow::pump`). std's mutex is not fair: once it is free it goes to whoever asks first,
//! and a thread woken to take it is not on a core yet when the helper, still spinning, asks
//! again. On Flash-Next split by layers the second device's wait for a pass's rows held the
//! store nearly all the time, the first device's experts of a layer waited seconds for it at
//! every round, and the pass stood still (#122). So a helper takes the lock only while no
//! thread waits for it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

/// A mutex of which [`Yielding::try_help`] never takes what a thread in [`Yielding::lock`]
/// waits for.
pub(super) struct Yielding<T> {
    inner: Mutex<T>,
    /// Threads in [`Yielding::lock`] that have not got the lock yet.
    waiting: AtomicUsize,
}

/// A thread panicked while it held the lock.
#[derive(Debug)]
pub(super) struct Poisoned;

impl<T> Yielding<T> {
    pub(super) fn new(value: T) -> Self {
        Self { inner: Mutex::new(value), waiting: AtomicUsize::new(0) }
    }

    /// The lock, once it is free, for a thread that needs what it guards; one a panic left
    /// poisoned all the same (its users check what it guards).
    pub(super) fn lock(&self) -> MutexGuard<'_, T> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        guard
    }

    /// The lock for a thread that only helps: `None` while another thread holds it or waits
    /// for it. Never waits.
    pub(super) fn try_help(&self) -> Result<Option<MutexGuard<'_, T>>, Poisoned> {
        if self.waiting.load(Ordering::SeqCst) > 0 {
            return Ok(None);
        }
        match self.inner.try_lock() {
            Ok(guard) => Ok(Some(guard)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Poisoned(_)) => Err(Poisoned),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// Waits until a thread is in `lock` for `lock`.
    fn until_waiting<T>(lock: &Yielding<T>) {
        let started = Instant::now();
        while lock.waiting.load(Ordering::SeqCst) == 0 {
            assert!(started.elapsed() < Duration::from_secs(10), "the thread never asked");
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_helper_does_not_take_the_lock_while_a_thread_waits_for_it() {
        let lock = Arc::new(Yielding::new(0u32));
        let held = lock.lock();
        let (got, has) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let waiter = {
            let lock = Arc::clone(&lock);
            std::thread::spawn(move || {
                let mut value = lock.lock();
                *value += 1;
                got.send(()).unwrap();
                released.recv().unwrap();
            })
        };
        until_waiting(&lock);
        drop(held);
        // Whether the waiter is still on its way to the lock or has it: not the helper's.
        assert!(lock.try_help().unwrap().is_none());
        has.recv().unwrap();
        assert!(lock.try_help().unwrap().is_none());
        release.send(()).unwrap();
        waiter.join().unwrap();
        assert_eq!(*lock.try_help().unwrap().expect("nobody holds or wants it"), 1);
    }

    #[test]
    fn a_poisoned_lock_is_taken_by_who_needs_it_and_reported_to_a_helper() {
        let lock = Arc::new(Yielding::new(7u32));
        let panicked = {
            let lock = Arc::clone(&lock);
            std::thread::spawn(move || {
                let _held = lock.lock();
                panic!("a step failed");
            })
        };
        assert!(panicked.join().is_err());
        assert!(lock.try_help().is_err());
        assert_eq!(*lock.lock(), 7);
    }
}
