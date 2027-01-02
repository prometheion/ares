//! Threads that log, while the model is served, what its MTP block did and
//! what the reads of experts from the model file took. Each ends with the
//! model.

use std::sync::Weak;
use std::time::Duration;

use ares_core::units::Bytes;
use ares_model::mixture::{Mixture, MixtureGpu};

use crate::load::join;

/// How often the log says what the MTP block did, while it does something.
const DRAFT_WATCH: Duration = Duration::from_secs(20);

/// Logs what the model's MTP block did since the engine started, whenever
/// that has changed: the links it made and what one cost, how the drafts of
/// each link fared with the rows that verified them, and what following the
/// model's rows took. Ends with the model.
pub(super) fn watch_drafts<B: MixtureGpu>(model: Weak<Mixture<B>>) {
    let watch = move || {
        let (mut links, mut key_rows) = (0, 0);
        loop {
            std::thread::sleep(DRAFT_WATCH);
            let Some(model) = model.upgrade() else { return };
            let times = model.mtp_times();
            if (times.links, times.key_rows) == (links, key_rows) {
                continue;
            }
            (links, key_rows) = (times.links, times.key_rows);
            let longest = times.offered.iter().rposition(|n| *n > 0).map_or(0, |i| i + 1);
            let rates = join(
                times.offered[..longest]
                    .iter()
                    .zip(&times.accepted)
                    .map(|(offered, accepted)| format!("{accepted} of {offered}")),
                ", ",
            );
            tracing::info!(
                "MTP block: {} links in {} steps, {:.2} ms a link ({:.2} ms a step that \
                 drafts); accepted per link, of the drafts that were verified: {rates}; {} rows \
                 only wrote keys, following the model took {:.1} ms in {} launches",
                times.links,
                times.steps,
                times.chain_ms / times.links.max(1) as f64,
                times.chain_ms / times.steps.max(1) as f64,
                times.key_rows,
                times.follow_ms,
                times.follow_launches,
            );
        }
    };
    // Without the thread the engine runs all the same.
    let _ = std::thread::Builder::new().name("ares-draft-watch".into()).spawn(watch);
}

/// The bytes of the server in swap from which the log says so: less is what any process has there.
const SWAPPED: u64 = 256 << 20;

/// Logs, whenever it has changed, what the reads of experts from the model file took since
/// the engine started (the reader's counters, the latencies of the newest reads) and what the
/// layers of wide steps waited for. Ends with the model.
pub(super) fn watch_reads<B: MixtureGpu>(model: Weak<Mixture<B>>) {
    let watch = move || {
        let (mut requests, mut layers, mut bounced) = (0, 0, false);
        let mut swapped = SWAPPED;
        let mut dropped = Vec::new();
        loop {
            std::thread::sleep(DRAFT_WATCH);
            let Some(model) = model.upgrade() else { return };
            // What the tier holds in ordinary RAM it may not lock is the kernel's to swap (#568):
            // said when it happens, and again each time it has doubled.
            if ares_runtime::unlocked_bytes() > 0
                && let Some(bytes) = ares_runtime::Meminfo::swapped().filter(|b| *b >= swapped)
            {
                swapped = 2 * bytes;
                tracing::warn!(
                    "the system has written {} of the server's memory to swap, experts among it: \
                     steps that need them wait for the drive",
                    Bytes(bytes)
                );
            }
            let mut failed = Vec::new();
            for (path, why) in model.dropped_copies() {
                if !dropped.contains(&path) {
                    if let Some(own) = model.own_copy(&path) {
                        tracing::warn!(
                            "{} gives no reads any more ({why}) and is left out until the next \
                             load, which compares it with its record and writes again what \
                             cannot be read",
                            path.display()
                        );
                        dropped.push(path);
                        failed.push(own);
                        continue;
                    }
                    tracing::warn!(
                        "{} gives no reads any more ({why}) and is left out: the model goes on \
                         from its other copies. The next load refuses a place it cannot read: \
                         take it out of --model-copy before",
                        path.display()
                    );
                    dropped.push(path);
                }
            }
            let mut read = false;
            if let Some(stats) = model.read_stats() {
                if stats.bounced > 0 && !bounced {
                    bounced = true;
                    tracing::info!(
                        "reads into the tier go through a buffer: the driver's memory takes no \
                         direct reads ({} chunks so far, #438)",
                        stats.bounced
                    );
                }
                let now = stats.demand.requests + stats.prefetch.requests;
                read = now != requests;
                if read {
                    requests = now;
                    let ms = |d: Duration| d.as_secs_f64() * 1e3;
                    let (d, p) = (&stats.demand_latency, &stats.prefetch_latency);
                    tracing::info!(
                        "reads of the model file: demand {} reads, {}; prefetch {} reads, {}, \
                         {} cancelled, {} promoted; demand latency median {:.2} ms, p95 {:.2}, \
                         p99 {:.2}; prefetch median {:.2} ms, p99 {:.2}; at most {} chunks at \
                         the drive",
                        stats.demand.requests,
                        Bytes(stats.demand.device_bytes),
                        stats.prefetch.requests,
                        Bytes(stats.prefetch.device_bytes),
                        stats.cancelled,
                        stats.promoted,
                        ms(d.p50),
                        ms(d.p95),
                        ms(d.p99),
                        ms(p.p50),
                        ms(p.p99),
                        stats.peak_in_flight,
                    );
                }
            }
            if let Some(odds) = model.ahead_odds().filter(|_| read) {
                let rate = |(n, p): (f32, f32)| {
                    if n < 1.0 { "-".to_owned() } else { format!("{:.0}%", 100.0 * p / n) }
                };
                let kinds =
                    ["one row, 1 ahead", "one row, 2 ahead", "rows, 1 ahead", "rows, 2 ahead"];
                let lines = kinds.iter().zip(&odds).filter(|(_, places)| places[0].0 >= 1.0);
                for (kind, places) in lines {
                    tracing::info!(
                        "predictions of experts in no tier then picked, {kind}, by place: {}",
                        join(places.iter().map(|o| rate(*o)), " "),
                    );
                }
            }
            if let Some(wide) = model.wide_stats()
                && wide.layers != layers
            {
                layers = wide.layers;
                let s = |d: Duration| d.as_secs_f64();
                tracing::info!(
                    "wide steps: {} layers, {} experts picked, {} without a slot, {} rounds \
                     after the first; waited {:.1} s for route records, {:.1} s for first \
                     rounds, {:.1} s for misses to arrive, {:.1} s for later rounds; the layers \
                     took {:.1} s",
                    wide.layers,
                    wide.picked,
                    wide.missing,
                    wide.extra_rounds,
                    s(wide.record_wait),
                    s(wide.compute_wait),
                    s(wide.bring_wait),
                    s(wide.round_wait),
                    s(wide.layer_time),
                );
                if let Some(odds) = model.guess_odds() {
                    let named = |(n, p): (f32, f32)| format!("{:.0} of {:.0}", p, n);
                    tracing::info!(
                        "guesses of wide steps named by their layer's record, newer counts \
                         weighing more: the step before's misses {}; predicted for 1, 2, 3-4, \
                         5-8, 9-16, 17-32, 33-64, more rows: {}",
                        named(odds[0]),
                        join(odds[1..].iter().map(|o| named(*o)), ", "),
                    );
                }
            }
            // The records say it, so that the next load compares those copies. Their drive may take
            // as long as it likes: nothing of the model is held meanwhile.
            drop(model);
            for own in failed {
                // A drive that takes no record either is found out by the next load.
                let _ = own.save();
            }
        }
    };
    // Without the thread the engine runs all the same.
    let _ = std::thread::Builder::new().name("ares-read-watch".into()).spawn(watch);
}
