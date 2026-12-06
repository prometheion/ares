//! The timing loop of the measurements a device makes when its kernels are loaded and
//! when a model's matrices get their kernels: whether the tensor cores run f32
//! accumulation at full rate (`probe_full_rate`), the kernels of a device layout
//! (`layout.rs`, `measure` and `Kernels::measure_few`) and the prefill paths of a type
//! (`paths.rs`, `Kernels::probe_paths`).
//!
//! Every candidate is timed in turn with the others, round after round, and its fastest
//! run counts: single runs with the host in between measure a card whose clocks have
//! dropped, and whatever else ran then. The first rounds may warm the clocks and the
//! caches up without counting.

use crate::error::Result;
use crate::stream::{Event, Stream};

/// The fastest time of each of `candidates` candidates in milliseconds, over `rounds`
/// rounds that count after `warm` that do not. A round runs every candidate once, in
/// order: `run(candidate)` enqueues its work on `stream`, between `start` and `end`,
/// which this records and waits for. A candidate's time is that of one run (a caller
/// that runs a burst of launches divides by its length).
pub(crate) fn time_best(
    stream: &Stream,
    (start, end): (&Event, &Event),
    candidates: usize,
    warm: usize,
    rounds: usize,
    mut run: impl FnMut(usize) -> Result<()>,
) -> Result<Vec<f32>> {
    let mut best = vec![f32::INFINITY; candidates];
    for round in 0..warm + rounds {
        for (candidate, best) in best.iter_mut().enumerate() {
            start.record(stream)?;
            run(candidate)?;
            end.record(stream)?;
            end.synchronize()?;
            if round >= warm {
                *best = best.min(end.elapsed_ms_since(start)?);
            }
        }
    }
    Ok(best)
}
