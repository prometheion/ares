//! The rendezvous of the parts of a model that open at the same time, one thread per device, for
//! both pipelines: [`Meeting`], where each adds to a shared value and the last to arrive makes
//! something of it (the mixture's plan of the expert store needs every device's room, its store
//! every device's slots, a part where its peer receives), and [`Tally`] on it, where each tells
//! a value once and gets everyone's (the dense pipeline's devices of a tensor split tell each
//! other what their weight products cost, `dense/choose.rs`'s `Balance`).

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_runtime::ModelError;

use crate::blocks::invalid;

/// How long a part waits for the others to arrive while they open: the
/// longest thing between two meetings is the upload of a device's weights
/// from a cold drive.
const MEET_LIMIT: Duration = Duration::from_secs(1800);

/// Threads that build their parts at the same time and wait for each other at a few points.
#[derive(Debug)]
pub(crate) struct Meeting<T> {
    state: Mutex<MeetState<T>>,
    changed: Condvar,
}

#[derive(Debug)]
pub(crate) struct MeetState<T> {
    pub(crate) value: T,
    arrived: usize,
    generation: u64,
    failed: Option<String>,
}

impl<T> Meeting<T> {
    pub(crate) fn new(value: T) -> Self {
        Self {
            state: Mutex::new(MeetState { value, arrived: 0, generation: 0, failed: None }),
            changed: Condvar::new(),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, MeetState<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lets every thread that waits give up: one of the parts failed.
    pub(crate) fn fail(&self, message: String) {
        let mut state = self.lock();
        state.failed.get_or_insert(message);
        self.changed.notify_all();
    }

    /// `add` runs on the shared value for each of `n` threads as it arrives;
    /// the last of them also runs `last`. Returns when all have arrived and
    /// `last` has run, or with an error when any of them failed.
    pub(crate) fn meet(
        &self,
        n: usize,
        add: impl FnOnce(&mut T) -> Result<(), ModelError>,
        last: impl FnOnce(&mut T) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        self.meet_within(n, MEET_LIMIT, add, last)
    }

    /// [`Meeting::meet`], waiting at most `limit` for the others.
    pub(crate) fn meet_within(
        &self,
        n: usize,
        limit: Duration,
        add: impl FnOnce(&mut T) -> Result<(), ModelError>,
        last: impl FnOnce(&mut T) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let gone = |state: &MeetState<T>| {
            state.failed.as_ref().map(|why| invalid(format!("another part failed: {why}")))
        };
        let mut state = self.lock();
        if let Some(error) = gone(&state) {
            return Err(error);
        }
        let mut outcome = add(&mut state.value);
        if outcome.is_ok() {
            state.arrived += 1;
            if state.arrived == n {
                outcome = last(&mut state.value);
                state.arrived = 0;
                state.generation += 1;
            }
        }
        if let Err(error) = outcome {
            state.failed.get_or_insert(error.to_string());
            self.changed.notify_all();
            return Err(error);
        }
        if state.arrived == 0 {
            self.changed.notify_all();
            return Ok(());
        }
        let generation = state.generation;
        let started = Instant::now();
        while state.generation == generation {
            if let Some(error) = gone(&state) {
                return Err(error);
            }
            let left = limit.saturating_sub(started.elapsed());
            if left.is_zero() {
                return Err(invalid("the other parts of the model did not arrive"));
            }
            state = self.changed.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        // The last to arrive may have failed in what it made of the others'.
        gone(&state).map_or(Ok(()), Err)
    }

    /// Arrives without waiting for the others, where `add` says the thread counts (it may find
    /// it has arrived already): the last of `n` also runs `last`.
    pub(crate) fn arrive_if(
        &self,
        n: usize,
        add: impl FnOnce(&mut T) -> bool,
        last: impl FnOnce(&mut T),
    ) {
        let mut state = self.lock();
        if state.failed.is_some() || !add(&mut state.value) {
            return;
        }
        state.arrived += 1;
        if state.arrived == n {
            last(&mut state.value);
            state.arrived = 0;
            state.generation += 1;
            self.changed.notify_all();
        }
    }
}

/// Each of a model's devices tells a value once a round and gets what every device told, once
/// all have; a device that fails before it can tell gives up, which tells the default for it so
/// that the others go on at once, and one that does not tell in time leaves the others to go on
/// alone. A round that all have told starts the next anew.
#[derive(Debug)]
pub(crate) struct Tally<T> {
    meeting: Meeting<Round<T>>,
    devices: usize,
    patience: Duration,
}

#[derive(Debug)]
struct Round<T> {
    told: Vec<Option<T>>,
    /// What every device told in the round that was complete last.
    all: Vec<T>,
}

impl<T: Clone + Default> Round<T> {
    fn close(&mut self) {
        self.all = self.told.iter_mut().map(|told| told.take().unwrap_or_default()).collect();
    }
}

impl<T: Clone + Default> Tally<T> {
    /// For `devices` devices that wait at most `patience` for each other.
    pub(crate) fn new(devices: usize, patience: Duration) -> Self {
        let round = Round { told: vec![None; devices], all: Vec::new() };
        Self { meeting: Meeting::new(round), devices, patience }
    }

    /// Tells the others what device `index` has, and returns what every device told, once all
    /// have; `None` when one does not tell in time.
    pub(crate) fn tell(&self, index: usize, told: T) -> Option<Vec<T>> {
        if index >= self.devices {
            return None;
        }
        let add = |round: &mut Round<T>| {
            round.told[index] = Some(told);
            Ok(())
        };
        let close = |round: &mut Round<T>| {
            round.close();
            Ok(())
        };
        self.meeting.meet_within(self.devices, self.patience, add, close).ok()?;
        Some(self.meeting.lock().value.all.clone())
    }

    /// Tells the others that device `index` will tell nothing in this round, because it failed
    /// before it could: they go on with the default for it at once. Does not wait, and does
    /// nothing for a device that has told.
    pub(crate) fn give_up(&self, index: usize) {
        let add = |round: &mut Round<T>| match round.told.get_mut(index) {
            Some(slot @ None) => {
                *slot = Some(T::default());
                true
            }
            _ => false,
        };
        self.meeting.arrive_if(self.devices, add, Round::close);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn parts_that_meet_see_what_the_last_to_arrive_made_of_what_they_added() {
        let meeting = Meeting::new(Vec::<usize>::new());
        let made = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for part in 0..3 {
                let (meeting, made) = (&meeting, &made);
                scope.spawn(move || {
                    meeting
                        .meet(
                            3,
                            |added| {
                                added.push(part);
                                Ok(())
                            },
                            |added| {
                                // Once, and with every part's contribution.
                                made.fetch_add(1, Ordering::SeqCst);
                                added.sort_unstable();
                                assert_eq!(added, &[0, 1, 2]);
                                Ok(())
                            },
                        )
                        .unwrap();
                    // Returned: the last has run.
                    assert_eq!(made.load(Ordering::SeqCst), 1);
                });
            }
        });
        // A second meeting of the same parts works as well.
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| meeting.meet(3, |_| Ok(()), |_| Ok(())).unwrap());
            }
        });
    }

    #[test]
    fn a_part_that_fails_lets_the_others_give_up_instead_of_waiting() {
        let meeting = Meeting::new(());
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| meeting.meet(2, |_| Ok(()), |_| Ok(())));
            // The other part fails before it arrives.
            meeting.fail("no memory for the weights".into());
            let error = waiting.join().unwrap().unwrap_err().to_string();
            assert!(error.contains("no memory for the weights"), "{error}");
        });
        // And a part that arrives later does not wait either.
        assert!(meeting.meet(2, |_| Ok(()), |_| Ok(())).is_err());
    }

    #[test]
    fn a_tally_lets_a_device_go_on_alone_when_another_does_not_tell_in_time() {
        let tally = Tally::<u32>::new(2, Duration::from_millis(50));
        assert_eq!(tally.tell(0, 7), None);
    }

    #[test]
    fn a_device_that_has_told_keeps_its_value_when_it_gives_up_after() {
        let tally = std::sync::Arc::new(Tally::<u32>::new(2, Duration::from_secs(60)));
        let other = tally.clone();
        let told = std::thread::spawn(move || other.tell(1, 5));
        std::thread::sleep(Duration::from_millis(50));
        tally.give_up(1);
        assert_eq!(tally.tell(0, 3), Some(vec![3, 5]));
        assert_eq!(told.join().unwrap(), Some(vec![3, 5]));
        // The next round starts anew: one that gives up tells the default.
        tally.give_up(0);
        assert_eq!(tally.tell(1, 9), Some(vec![0, 9]));
    }

    #[test]
    fn a_failure_in_what_the_last_makes_reaches_everyone() {
        let meeting = Meeting::new(());
        let errors: Vec<bool> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        meeting
                            .meet(2, |_| Ok(()), |_| Err(invalid("the store does not fit")))
                            .is_err()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(errors, [true, true]);
    }
}
