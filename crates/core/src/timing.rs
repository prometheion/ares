//! The timing loop of the measurements a backend or a pipeline makes at load: the
//! kernels of a device (`ares-cuda`'s `kernels/timing.rs`, which every measurement of
//! that crate goes through, and `ares-vulkan`'s layout measurement), the expert kernels'
//! shapes, and the layouts and preparations a dense model's chooser measures.
//!
//! Every candidate is timed in turn with the others, round after round, and its fastest
//! run counts: single runs with the host in between measure a card whose clocks have
//! dropped, and whatever else ran then. The first rounds may warm the clocks and the
//! caches up without counting. Keeping this one loop for every backend keeps their picks
//! comparable: a change to the warm rounds or the rounds is a change here, for all.
//!
//! The loop knows no device. How one run is timed (events around a burst of launches) is
//! the caller's `time`.

/// The fastest time of each of `candidates` candidates, over `rounds` rounds that count
/// after `warm` that do not. A round calls `time(candidate)` once for every candidate,
/// in order; a candidate's result is the least of its counted times. With `rounds == 0`
/// every result is infinite.
pub fn fastest<E>(
    candidates: usize,
    warm: usize,
    rounds: usize,
    mut time: impl FnMut(usize) -> Result<f32, E>,
) -> Result<Vec<f32>, E> {
    let mut best = vec![f32::INFINITY; candidates];
    for round in 0..warm + rounds {
        for (candidate, best) in best.iter_mut().enumerate() {
            let t = time(candidate)?;
            if round >= warm {
                *best = best.min(t);
            }
        }
    }
    Ok(best)
}

/// The two least times of one thing measured again and again, some time apart. The fastest run
/// of one measurement does not help where the device was slow for all of it (another program's
/// work, a clock, a driver that watches a kernel): two measurements at different moments that
/// agree say that neither was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Least {
    first: f64,
    second: f64,
}

impl Default for Least {
    fn default() -> Self {
        Self { first: f64::INFINITY, second: f64::INFINITY }
    }
}

impl Least {
    /// Adds the time of one more measurement.
    pub fn add(&mut self, time: f64) {
        if time < self.first {
            (self.first, self.second) = (time, self.first);
        } else if time < self.second {
            self.second = time;
        }
    }

    /// The least time, infinite while there is none.
    pub fn time(self) -> f64 {
        self.first
    }

    /// Whether the two least times are within the fraction `within` of each other. A thing that
    /// cannot run (every time infinite) agrees too: measuring again changes nothing.
    pub fn agrees(self, within: f64) -> bool {
        self.first == self.second || self.second <= self.first * (1.0 + within)
    }
}

/// The fastest time of each of `items` things, measured in passes over all of them, `passes` at
/// most: after the first pass, those whose two least times do not agree within `within`
/// ([`Least::agrees`]) are measured again, as far as `repeats` says of the thing, its time so far
/// and the passes done that it is worth it. So nothing is measured twice in a row, where both
/// times would fall into one slow moment (a driver that is still compiling the kernels a first
/// run asked for).
pub fn in_passes<E>(
    items: usize,
    passes: usize,
    within: f64,
    repeats: impl Fn(usize, f64, usize) -> bool,
    mut time: impl FnMut(usize) -> Result<f64, E>,
) -> Result<Vec<f64>, E> {
    let mut least = vec![Least::default(); items];
    for pass in 0..passes {
        let mut again = false;
        for (item, least) in least.iter_mut().enumerate() {
            if pass == 0 || !least.agrees(within) && repeats(item, least.time(), pass) {
                least.add(time(item)?);
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    Ok(least.into_iter().map(Least::time).collect())
}

#[cfg(test)]
mod tests {
    use super::{Least, fastest, in_passes};

    #[test]
    fn passes_go_on_for_what_does_not_agree() {
        // Item 0 is long and measured once. Item 1 is steady: two passes. Item 2 compiles in its
        // first run and runs in slow code in the second: it goes on until two agree.
        let times = [vec![500.0], vec![20.0, 20.4], vec![210.0, 47.0, 24.0, 24.2, 24.0]];
        let mut calls = Vec::new();
        let mut run = |passes| {
            calls.clear();
            let found = in_passes::<()>(
                3,
                passes,
                0.05,
                |_, ms, _| ms < 300.0,
                |item| {
                    let round = calls.iter().filter(|i| **i == item).count();
                    calls.push(item);
                    Ok(times[item][round])
                },
            );
            (found.unwrap(), calls.clone())
        };
        assert_eq!(run(6), (vec![500.0, 20.0, 24.0], vec![0, 1, 2, 1, 2, 2, 2]));
        // The most passes hold.
        assert_eq!(run(2), (vec![500.0, 20.0, 47.0], vec![0, 1, 2, 1, 2]));
        assert_eq!(run(0).0, [f64::INFINITY; 3]);
    }

    #[test]
    fn a_slow_moment_is_measured_again_until_two_times_agree() {
        let mut least = Least::default();
        assert!(least.agrees(0.03) && least.time().is_infinite());
        // One time proves nothing; the second, taken in a slow moment, neither.
        least.add(7.6);
        assert!(!least.agrees(0.03));
        least.add(1.76);
        assert!(!least.agrees(0.03));
        least.add(1.78);
        assert!(least.agrees(0.03));
        assert_eq!(least.time(), 1.76);
        // A slow time after them changes nothing, a faster one does.
        least.add(5.0);
        assert!(least.agrees(0.03));
        least.add(1.5);
        assert!(!least.agrees(0.03));
        assert_eq!(least.time(), 1.5);
    }

    #[test]
    fn candidates_take_turns_and_warm_rounds_do_not_count() {
        let mut calls = Vec::new();
        // Round 0 is the fastest of all for every candidate, and must not count.
        let times = [[0.1, 0.1, 0.1], [5.0, 3.0, 4.0], [2.0, 6.0, 1.0]];
        let best = fastest::<()>(3, 1, 2, |c| {
            let round = calls.len() / 3;
            calls.push(c);
            Ok(times[round][c])
        })
        .unwrap();
        assert_eq!(calls, [0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(best, [2.0, 3.0, 1.0]);
    }

    #[test]
    fn no_counted_round_leaves_infinity() {
        let best = fastest::<()>(2, 1, 0, |_| Ok(1.0)).unwrap();
        assert!(best.iter().all(|t| t.is_infinite()));
    }

    #[test]
    fn an_error_stops_the_loop() {
        let mut calls = 0;
        let r = fastest(2, 1, 4, |c| {
            calls += 1;
            if calls == 4 { Err(c) } else { Ok(1.0) }
        });
        assert_eq!(r, Err(1));
        assert_eq!(calls, 4);
    }
}
