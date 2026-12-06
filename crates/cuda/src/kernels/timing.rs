//! The timing of the measurements a device makes when its kernels are loaded and when a
//! model's matrices get their kernels: whether the tensor cores run f32 accumulation at
//! full rate (`probe_full_rate`), the kernels of a device layout (`layout.rs`, `measure`
//! and `Kernels::measure_few`) and the prefill paths of a type (`paths.rs`,
//! `Kernels::probe_paths`).
//!
//! The loop itself (the rounds, the warm rounds, the fastest run of each candidate) is
//! `ares_core::timing::fastest`, which the expert measurement, the Vulkan backend and the
//! dense chooser use as well; this adds CUDA's events around each run.

use crate::error::Result;
use crate::stream::{Event, Stream};

/// The fastest time of each of `candidates` candidates in milliseconds, over `rounds`
/// rounds that count after `warm` that do not (`ares_core::timing::fastest`). A round
/// runs every candidate once, in order: `run(candidate)` enqueues its work on `stream`,
/// between `start` and `end`, which this records and waits for. A candidate's time is
/// that of one run (a caller that runs a burst of launches divides by its length).
pub(crate) fn time_best(
    stream: &Stream,
    (start, end): (&Event, &Event),
    candidates: usize,
    warm: usize,
    rounds: usize,
    mut run: impl FnMut(usize) -> Result<()>,
) -> Result<Vec<f32>> {
    ares_core::timing::fastest(candidates, warm, rounds, |candidate| {
        start.record(stream)?;
        run(candidate)?;
        end.record(stream)?;
        end.synchronize()?;
        end.elapsed_ms_since(start)
    })
}
