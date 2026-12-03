//! Knowing when a value that other threads may hold has been dropped.
//!
//! A model can hold memory that outlives the runtime's last handle for a
//! moment: a thread that watches the machine's memory upgrades a weak handle of
//! the model's tier of experts for each of its looks, and when the runtime goes
//! meanwhile, the tier is freed on that thread when its look ends. Whoever
//! gives the memory back to another model waits for that: the value holds a
//! [`DropLatch`] as its last field, which says when every other field has been
//! dropped, and the owner waits on its [`DropWatch`].

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Set when it is dropped: the last field of the value it watches.
#[derive(Debug)]
pub struct DropLatch(Arc<State>);

/// Waits for a [`DropLatch`] to be dropped. Clones watch the same latch.
#[derive(Debug, Clone)]
pub struct DropWatch(Arc<State>);

/// Where and when a latch was dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dropped {
    /// The name of the thread that dropped it (`"unnamed"` for a thread
    /// without one).
    pub thread: String,
    pub at: Instant,
}

#[derive(Debug, Default)]
struct State {
    dropped: Mutex<Option<Dropped>>,
    wake: Condvar,
}

impl State {
    fn lock(&self) -> MutexGuard<'_, Option<Dropped>> {
        self.dropped.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl DropLatch {
    pub fn new() -> Self {
        Self(Arc::default())
    }

    /// A watch of this latch.
    pub fn watch(&self) -> DropWatch {
        DropWatch(self.0.clone())
    }
}

impl Default for DropLatch {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DropLatch {
    fn drop(&mut self) {
        let thread = std::thread::current().name().unwrap_or("unnamed").to_owned();
        *self.0.lock() = Some(Dropped { thread, at: Instant::now() });
        self.0.wake.notify_all();
    }
}

impl DropWatch {
    /// Where and when the latch was dropped, once it has been.
    pub fn dropped(&self) -> Option<Dropped> {
        self.0.lock().clone()
    }

    /// Waits up to `patience` for the latch to be dropped: where and when it
    /// was, or `None` when it is still held.
    pub fn wait(&self, patience: Duration) -> Option<Dropped> {
        let until = Instant::now() + patience;
        let mut dropped = self.0.lock();
        loop {
            if let Some(dropped) = &*dropped {
                return Some(dropped.clone());
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            dropped = self.0.wake.wait_timeout(dropped, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// A value with memory of its own, freed before the latch says so.
    struct Held {
        memory: Vec<u8>,
        freed: Arc<Mutex<bool>>,
        latch: DropLatch,
    }

    impl Drop for Held {
        fn drop(&mut self) {
            thread::sleep(Duration::from_millis(30));
            *self.freed.lock().unwrap() = true;
        }
    }

    #[test]
    fn a_watch_sees_the_drop_on_another_thread_after_the_value_is_gone() {
        let freed = Arc::new(Mutex::new(false));
        let held =
            Arc::new(Held { memory: vec![1; 16], freed: freed.clone(), latch: DropLatch::new() });
        assert_eq!(held.memory.len(), 16);
        let watch = held.latch.watch();
        assert_eq!(watch.dropped(), None);
        // Another thread holds the value a moment longer than its owner.
        let other = held.clone();
        let holder = thread::Builder::new()
            .name("holder".into())
            .spawn(move || {
                thread::sleep(Duration::from_millis(50));
                drop(other);
            })
            .unwrap();
        drop(held);
        assert_eq!(watch.wait(Duration::ZERO), None, "the other thread still holds it");
        let dropped = watch.wait(Duration::from_secs(10)).expect("dropped");
        assert_eq!(dropped.thread, "holder");
        assert!(*freed.lock().unwrap(), "the latch is set after the value's own drop");
        holder.join().unwrap();
        assert_eq!(watch.dropped(), Some(dropped));
    }

    #[test]
    fn a_watch_of_a_value_that_stays_gives_up_after_its_patience() {
        let latch = DropLatch::new();
        let begun = Instant::now();
        assert_eq!(latch.watch().wait(Duration::from_millis(20)), None);
        assert!(begun.elapsed() >= Duration::from_millis(20));
    }
}
