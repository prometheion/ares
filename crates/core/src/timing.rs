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

#[cfg(test)]
mod tests {
    use super::fastest;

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
