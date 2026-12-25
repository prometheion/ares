//! The per-step decode breakdown of the `deepseek41` runtime: device time by
//! phase from events between kernel stretches, host synchronizations, store
//! waits and the expert store and Engram counters of one step.
//!
//! Off unless `ARES_DS4_BREAKDOWN` is `1` (or `true`): without it the part
//! records no events and keeps no counters. When it is on, the part logs one
//! `debug` line per step to the target `ares_ds4_breakdown` (set
//! `RUST_LOG=ares_ds4_breakdown=debug` or `RUST_LOG=debug`).
//!
//! **What the device numbers mean.** A span is the device stream's elapsed
//! time between a start and an end event placed around a stretch of kernels.
//! The stretches are the dense work (`Dense`: embeddings, hyper-connections,
//! norms, shared expert, router product), attention (`Attention`: q/kv,
//! compressor, indexer, selection kernels, attention and output projection),
//! routed experts (`Experts`) and the output head (`Head`). A host hand-off
//! inside a phase (the selection synchronize in attention, the router
//! synchronize in MoE, the store wait before missed experts) splits the span
//! so that host time is not counted in the device number. Launch gaps inside
//! one stretch are part of its elapsed time. `gpu_ms` is the sum of the spans;
//! `unmarked_ms` is the step's wall time outside them (host work, waits,
//! synchronizations, staging and the store's own CPU time).
//!
//! **Store waits.** `store_spin_ms` is the wall time the host loop in
//! `moe` spent spinning while the picks of a layer were not yet in VRAM.
//! `store_wait_ms` and `store_wait_last_*` come from [`StoreStats`]: the time
//! from a layer's demand record to its last miss being usable, summed over
//! layers and classed by what the layer waited for last (CPU sums, an upload
//! from RAM, a file read, or an expert on its way). That span overlaps the
//! GPU work of the layer (shared and resident experts), so it is not added to
//! `gpu_ms` or `store_spin_ms`. The miss timings in `*_miss_*` come from
//! [`StoreStats::miss_ms`], [`StoreStats::ram_miss_ms`] and
//! [`StoreStats::disk_miss_ms`] and include queueing before a read or upload
//! starts. `cpu_wait_ms` is the wall time in `moe` waiting for the CPU
//! workers' jobs of the layer, summed over the layers that used them; the
//! store's own CPU timings are `cpu_rec_ms_sum` (`cpu_ms`) and
//! `cpu_done_ms_sum` (`cpu_done_ms`). The decode row's split predictions of
//! the CPU, the link and their later end are `split_pred_cpu_ms`,
//! `split_pred_link_ms` and `split_pred_max_ms`, beside `split_cpu_ms` (the
//! measured CPU job time), the measured times from the record's arrival to
//! the CPU's last job and to the layer's last link miss (`split_cpu_queue_ms`
//! and `split_link_queue_ms`) and the later of those two per layer
//! (`split_max_ms`), with `split_cpu_experts`, `split_link_experts` and
//! `split_layers`.
//!
//! **Engram.** `engram_wait_ms` is the wall time in `finish_engram_batch`
//! (waiting for the row reads and copying them into staging); `engram_read_*`
//! are the deltas of the Engram reader's demand and prefetch counters and
//! `engram_cache_*` the row cache's counters. `engram_bytes` is the bytes the
//! reader asked the drive for (widened to blocks), not the wanted row bytes.

use std::time::Duration;

use ares_gpu::Event as _;
use ares_runtime::ModelError;
use ares_runtime::expert_store::StoreStats;

use crate::mixture::MixtureGpu;

use super::engram::EngramFeed;

pub(super) const DENSE: u8 = 0;
pub(super) const ATTENTION: u8 = 1;
pub(super) const EXPERTS: u8 = 2;
pub(super) const HEAD: u8 = 3;
pub(super) const OTHER: u8 = 4;
const PHASES: usize = 5;
const START: u8 = 0xFF;

pub(super) const TRACE_NONE: u8 = 0;
pub(super) const TRACE_EMBED: u8 = 1;
pub(super) const TRACE_HC: u8 = 2;
pub(super) const TRACE_ROUTER: u8 = 3;
pub(super) const TRACE_SHARED: u8 = 4;
pub(super) const TRACE_ADD: u8 = 5;
pub(super) const TRACE_ATTN_QKV: u8 = 6;
pub(super) const TRACE_ATTN_CORE: u8 = 7;
pub(super) const TRACE_EXPERTS: u8 = 8;
pub(super) const TRACE_HEAD_NORM: u8 = 9;
pub(super) const TRACE_HEAD_OUT: u8 = 10;
const TRACE_SUBS: usize = 11;

/// Whether the breakdown is enabled for this process.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ARES_DS4_BREAKDOWN").as_deref(),
            Ok("1") | Ok("true") | Ok("yes") | Ok("on")
        )
    })
}

/// Whether the per-layer/per-phase trace of decode steps is enabled.
pub(super) fn trace_enabled() -> bool {
    matches!(
        std::env::var("ARES_DS4_TRACE").as_deref(),
        Ok("1") | Ok("true") | Ok("yes") | Ok("on")
    )
}

/// One closed device span of a traced step, in the order the spans closed.
#[derive(Clone, Copy)]
struct TraceSpan {
    layer: u16,
    sub: u8,
    phase: u8,
    start: usize,
    end: usize,
}

/// The per-step breakdown of one device part.
pub(super) struct Breakdown<B: MixtureGpu> {
    events: Vec<B::Event>,
    marks: Vec<u8>,
    used: usize,
    open: bool,
    pending: u8,
    step: u64,
    router_syncs: u64,
    router_sync_ms: f64,
    select_syncs: u64,
    select_sync_ms: f64,
    final_sync_ms: f64,
    store_spin_layers: u64,
    store_spin_ms: f64,
    cpu_wait_layers: u64,
    cpu_wait_ms: f64,
    engram_ask_ms: f64,
    engram_wait_ms: f64,
    engram_stats0: Option<EngramSnapshot>,
    engram_read_reqs: u64,
    engram_read_done: u64,
    engram_bytes: u64,
    engram_cache_hits: u64,
    engram_cache_misses: u64,
    trace: bool,
    trace_layer: u16,
    trace_sub: u8,
    trace_span_layer: u16,
    trace_span_sub: u8,
    trace_span_start: usize,
    trace_spans: Vec<TraceSpan>,
}

#[derive(Clone, Copy, Default)]
struct EngramSnapshot {
    requests: u64,
    completed: u64,
    device_bytes: u64,
    hits: u64,
    misses: u64,
}

impl EngramSnapshot {
    fn of(feed: &EngramFeed) -> Self {
        let stats = feed.reader_stats();
        let cache = feed.cache_stats();
        Self {
            requests: stats.demand.requests + stats.prefetch.requests,
            completed: stats.demand.completed + stats.prefetch.completed,
            device_bytes: stats.demand.device_bytes + stats.prefetch.device_bytes,
            hits: cache.hits,
            misses: cache.misses,
        }
    }
}

fn sum_f32(values: &[f32]) -> f64 {
    values.iter().fold(0.0f64, |sum, &value| sum + f64::from(value))
}

impl<B: MixtureGpu> Breakdown<B> {
    /// Opens the breakdown's event storage; events are allocated lazily.
    pub(super) fn new() -> Self {
        Self {
            events: Vec::new(),
            marks: Vec::new(),
            used: 0,
            open: false,
            pending: 0,
            step: 0,
            router_syncs: 0,
            router_sync_ms: 0.0,
            select_syncs: 0,
            select_sync_ms: 0.0,
            final_sync_ms: 0.0,
            store_spin_layers: 0,
            store_spin_ms: 0.0,
            cpu_wait_layers: 0,
            cpu_wait_ms: 0.0,
            engram_ask_ms: 0.0,
            engram_wait_ms: 0.0,
            engram_stats0: None,
            engram_read_reqs: 0,
            engram_read_done: 0,
            engram_bytes: 0,
            engram_cache_hits: 0,
            engram_cache_misses: 0,
            trace: trace_enabled(),
            trace_layer: 0,
            trace_sub: TRACE_NONE,
            trace_span_layer: 0,
            trace_span_sub: TRACE_NONE,
            trace_span_start: 0,
            trace_spans: Vec::new(),
        }
    }

    /// Starts a step: forgets the last step's events and counters.
    pub(super) fn begin(&mut self) {
        self.used = 0;
        self.marks.clear();
        self.open = false;
        self.pending = 0;
        self.router_syncs = 0;
        self.router_sync_ms = 0.0;
        self.select_syncs = 0;
        self.select_sync_ms = 0.0;
        self.final_sync_ms = 0.0;
        self.store_spin_layers = 0;
        self.store_spin_ms = 0.0;
        self.cpu_wait_layers = 0;
        self.cpu_wait_ms = 0.0;
        self.engram_ask_ms = 0.0;
        self.engram_wait_ms = 0.0;
        self.engram_stats0 = None;
        self.engram_read_reqs = 0;
        self.engram_read_done = 0;
        self.engram_bytes = 0;
        self.engram_cache_hits = 0;
        self.engram_cache_misses = 0;
        self.trace_layer = 0;
        self.trace_sub = TRACE_NONE;
        self.trace_span_layer = 0;
        self.trace_span_sub = TRACE_NONE;
        self.trace_span_start = 0;
        self.trace_spans.clear();
    }

    /// Whether this breakdown is tracing spans by layer.
    pub(super) fn is_trace(&self) -> bool {
        self.trace
    }

    /// Sets the layer the following spans belong to for the trace.
    pub(super) fn set_trace_layer(&mut self, layer: usize) {
        if self.trace {
            self.trace_layer = layer as u16;
        }
    }

    /// Sets the subphase the following spans belong to for the trace.
    pub(super) fn set_trace_sub(&mut self, sub: u8) {
        if self.trace {
            self.trace_sub = sub;
        }
    }

    fn mark(&mut self, device: &B::Device, stream: &B::Stream, role: u8) -> Result<(), ModelError> {
        let i = self.used;
        if self.events.len() <= i {
            self.events.push(B::Event::timed(device)?);
        }
        self.events[i].record(stream)?;
        self.marks.push(role);
        self.used += 1;
        Ok(())
    }

    /// Opens a device span of `phase`.
    pub(super) fn start(
        &mut self,
        device: &B::Device,
        stream: &B::Stream,
        phase: u8,
    ) -> Result<(), ModelError> {
        if self.open {
            let pending = self.pending;
            self.end(device, stream, pending)?;
        }
        self.mark(device, stream, START)?;
        if self.trace {
            self.trace_span_start = self.used - 1;
            self.trace_span_layer = self.trace_layer;
            self.trace_span_sub = self.trace_sub;
        }
        self.pending = phase;
        self.open = true;
        Ok(())
    }

    /// Closes the open device span with `phase`.
    pub(super) fn end(
        &mut self,
        device: &B::Device,
        stream: &B::Stream,
        phase: u8,
    ) -> Result<(), ModelError> {
        if !self.open {
            return Ok(());
        }
        let end = self.used;
        self.mark(device, stream, phase)?;
        if self.trace {
            self.trace_spans.push(TraceSpan {
                layer: self.trace_span_layer,
                sub: self.trace_span_sub,
                phase,
                start: self.trace_span_start,
                end,
            });
        }
        self.open = false;
        Ok(())
    }

    pub(super) fn router_sync(&mut self, elapsed: Duration) {
        self.router_syncs += 1;
        self.router_sync_ms += elapsed.as_secs_f64() * 1e3;
    }

    #[cfg(test)]
    pub(super) fn select_sync(&mut self, elapsed: Duration) {
        self.select_syncs += 1;
        self.select_sync_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn final_sync(&mut self, elapsed: Duration) {
        self.final_sync_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn store_spin(&mut self, elapsed: Duration) {
        self.store_spin_layers += 1;
        self.store_spin_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn cpu_wait(&mut self, elapsed: Duration) {
        self.cpu_wait_layers += 1;
        self.cpu_wait_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn engram_ask(&mut self, elapsed: Duration) {
        self.engram_ask_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn engram_wait(&mut self, elapsed: Duration) {
        self.engram_wait_ms += elapsed.as_secs_f64() * 1e3;
    }

    pub(super) fn begin_engram(&mut self, feed: &EngramFeed) {
        self.engram_stats0 = Some(EngramSnapshot::of(feed));
    }

    pub(super) fn end_engram(&mut self, feed: &EngramFeed) {
        let Some(before) = self.engram_stats0.take() else { return };
        let now = EngramSnapshot::of(feed);
        self.engram_read_reqs = now.requests.saturating_sub(before.requests);
        self.engram_read_done = now.completed.saturating_sub(before.completed);
        self.engram_bytes = now.device_bytes.saturating_sub(before.device_bytes);
        self.engram_cache_hits = now.hits.saturating_sub(before.hits);
        self.engram_cache_misses = now.misses.saturating_sub(before.misses);
    }

    /// The device milliseconds by phase over the step's spans.
    fn phases(&mut self) -> [f64; PHASES] {
        let mut ms = [0.0f64; PHASES];
        let mut i = 1;
        while i < self.used {
            let end = self.marks[i];
            if end != START
                && self.marks[i - 1] == START
                && let Ok(v) = self.events[i].elapsed_ms_since(&self.events[i - 1])
                && (end as usize) < PHASES
            {
                ms[end as usize] += f64::from(v);
            }
            i += 1;
        }
        ms
    }

    /// Logs the per-layer/per-phase trace of one decode step.
    fn log_trace(&self, step: u64, total_ms: f64, gpu_ms: f64) {
        let mut layers = 0usize;
        for span in &self.trace_spans {
            if span.phase != HEAD {
                layers = layers.max(span.layer as usize + 1);
            }
        }
        let mut dense = vec![0.0f64; layers];
        let mut attn = vec![0.0f64; layers];
        let mut experts = vec![0.0f64; layers];
        let mut dense_hc = vec![0.0f64; layers];
        let mut dense_router = vec![0.0f64; layers];
        let mut dense_shared = vec![0.0f64; layers];
        let mut dense_add = vec![0.0f64; layers];
        let mut attn_qkv = vec![0.0f64; layers];
        let mut attn_core = vec![0.0f64; layers];
        let mut gaps = vec![0.0f64; layers];
        let mut gap_sub = [0.0f64; TRACE_SUBS];
        let mut gap_phase = [0.0f64; PHASES];
        let mut embed_ms = 0.0f64;
        let mut head_norm_ms = 0.0f64;
        let mut head_out_ms = 0.0f64;
        let mut gaps_total = 0.0f64;
        let mut previous: Option<(usize, u8, u8, u16)> = None;
        for span in &self.trace_spans {
            let Ok(ms) = self.events[span.end].elapsed_ms_since(&self.events[span.start]) else {
                continue;
            };
            let ms = f64::from(ms);
            if let Some((end_index, prev_phase, prev_sub, prev_layer)) = previous
                && span.start > end_index
                && let Ok(gap) = self.events[span.start].elapsed_ms_since(&self.events[end_index])
            {
                let gap = f64::from(gap);
                gaps_total += gap;
                if (prev_phase as usize) < PHASES {
                    gap_phase[prev_phase as usize] += gap;
                }
                if (prev_sub as usize) < TRACE_SUBS {
                    gap_sub[prev_sub as usize] += gap;
                }
                if prev_phase != HEAD && (prev_layer as usize) < layers {
                    gaps[prev_layer as usize] += gap;
                }
            }
            match span.phase {
                DENSE => {
                    if span.sub == TRACE_EMBED {
                        embed_ms += ms;
                    } else if (span.layer as usize) < layers {
                        dense[span.layer as usize] += ms;
                        match span.sub {
                            TRACE_HC => dense_hc[span.layer as usize] += ms,
                            TRACE_ROUTER => dense_router[span.layer as usize] += ms,
                            TRACE_SHARED => dense_shared[span.layer as usize] += ms,
                            TRACE_ADD => dense_add[span.layer as usize] += ms,
                            _ => {}
                        }
                    }
                }
                ATTENTION => {
                    if (span.layer as usize) < layers {
                        attn[span.layer as usize] += ms;
                        match span.sub {
                            TRACE_ATTN_QKV => attn_qkv[span.layer as usize] += ms,
                            TRACE_ATTN_CORE => attn_core[span.layer as usize] += ms,
                            _ => {}
                        }
                    }
                }
                EXPERTS => {
                    if (span.layer as usize) < layers {
                        experts[span.layer as usize] += ms;
                    }
                }
                HEAD => match span.sub {
                    TRACE_HEAD_NORM => head_norm_ms += ms,
                    _ => head_out_ms += ms,
                },
                _ => {}
            }
            previous = Some((span.end, span.phase, span.sub, span.layer));
        }
        fn list(values: &[f64]) -> String {
            values.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")
        }
        tracing::debug!(
            target: "ares_ds4_trace",
            "ds4 trace step={} total_ms={:.2} gpu_ms={:.2} layers={} embed_ms={:.3} \
             head_norm_ms={:.3} head_out_ms={:.3} dense_ms=[{}] attn_ms=[{}] \
             experts_ms=[{}] dense_hc_ms=[{}] dense_router_ms=[{}] dense_shared_ms=[{}] \
             dense_add_ms=[{}] attn_qkv_ms=[{}] attn_core_ms=[{}] gap_ms={:.2} \
             gap_dense_ms={:.2} gap_attn_ms={:.2} gap_experts_ms={:.2} gap_head_ms={:.2} \
             gap_other_ms={:.2} gap_embed_ms={:.2} gap_hc_ms={:.2} gap_router_ms={:.2} \
             gap_shared_ms={:.2} gap_add_ms={:.2} gap_qkv_ms={:.2} gap_core_ms={:.2} \
             gap_experts_sub_ms={:.2} gap_head_norm_ms={:.2} gap_head_out_ms={:.2} \
             gap_layer_ms=[{}]",
            step,
            total_ms,
            gpu_ms,
            layers,
            embed_ms,
            head_norm_ms,
            head_out_ms,
            list(&dense),
            list(&attn),
            list(&experts),
            list(&dense_hc),
            list(&dense_router),
            list(&dense_shared),
            list(&dense_add),
            list(&attn_qkv),
            list(&attn_core),
            gaps_total,
            gap_phase[DENSE as usize],
            gap_phase[ATTENTION as usize],
            gap_phase[EXPERTS as usize],
            gap_phase[HEAD as usize],
            gap_phase[OTHER as usize],
            gap_sub[TRACE_EMBED as usize],
            gap_sub[TRACE_HC as usize],
            gap_sub[TRACE_ROUTER as usize],
            gap_sub[TRACE_SHARED as usize],
            gap_sub[TRACE_ADD as usize],
            gap_sub[TRACE_ATTN_QKV as usize],
            gap_sub[TRACE_ATTN_CORE as usize],
            gap_sub[TRACE_EXPERTS as usize],
            gap_sub[TRACE_HEAD_NORM as usize],
            gap_sub[TRACE_HEAD_OUT as usize],
            list(&gaps),
        );
    }

    /// Logs the step's line at `debug` and clears its state. `stats` is the
    /// store's delta for the step.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn log(
        &mut self,
        kind: &str,
        detail: &str,
        rows: usize,
        batch: bool,
        total_ms: f64,
        stats: Option<&StoreStats>,
    ) {
        self.step += 1;
        let ms = self.phases();
        if self.open {
            // A step that ended without closing a span leaves that span
            // unmeasured rather than pairing it with the next step's event.
            self.open = false;
        }
        let gpu: f64 = ms.iter().sum();
        let unmarked = (total_ms - gpu).max(0.0);
        let default = StoreStats::default();
        let s = stats.unwrap_or(&default);
        let miss_ms_sum = sum_f32(&s.miss_ms);
        let ram_miss_sum = sum_f32(&s.ram_miss_ms);
        let disk_miss_sum = sum_f32(&s.disk_miss_ms);
        let cpu_ms_sum = sum_f32(&s.cpu_ms);
        let cpu_done_ms_sum = sum_f32(&s.cpu_done_ms);
        let ahead_miss_sum = sum_f32(&s.ahead_miss_ms);
        tracing::debug!(
            target: "ares_ds4_breakdown",
            "ds4 breakdown step={} kind={} detail={} rows={} batch={} total_ms={:.2} \
             dense_ms={:.2} attn_ms={:.2} experts_ms={:.2} head_ms={:.2} other_ms={:.2} \
             gpu_ms={:.2} unmarked_ms={:.2} router_sync_n={} router_sync_ms={:.2} \
             select_sync_n={} select_sync_ms={:.2} final_sync_ms={:.2} store_spin_layers={} \
             store_spin_ms={:.2} picks={} hits={} miss_ram={} miss_disk={} miss_way={} \
             uploads={} upload_bytes={} demand_reads={} demand_read_bytes={} \
             demand_read_ms={:.2} guess_reads={} guess_read_bytes={} \
             ram_miss_n={} ram_miss_sum_ms={:.2} disk_miss_n={} disk_miss_sum_ms={:.2} \
             miss_n={} miss_sum_ms={:.2} transit_reads={} transit_read_bytes={} \
             transit_ahead_reads={} transit_uploads={} transit_upload_bytes={} \
             cpu_experts={} cpu_jobs={} cpu_busy_ms={:.2} cpu_wait_layers={} \
             cpu_wait_ms={:.2} cpu_rec_n={} cpu_rec_ms_sum={:.2} cpu_done_n={} \
             cpu_done_ms_sum={:.2} split_layers={} split_cpu_experts={} \
             split_link_experts={} split_pred_cpu_ms={:.2} split_pred_link_ms={:.2} \
             split_pred_max_ms={:.2} split_cpu_ms={:.2} split_cpu_queue_ms={:.2} \
             split_link_queue_ms={:.2} split_max_ms={:.2} failed_reads={} promotions={} \
             loans={} evictions={} demotions={} moved_slots={} predicted={} predicted_picked={} \
             predicted_in_file={} predicted_in_file_picked={} ahead_reads={} \
             ahead_read_bytes={} ahead_used={} ahead_wasted={} ahead_left={} \
             ahead_miss_n={} ahead_miss_sum_ms={:.2} wait_ms={:.2} wait_cpu_ms={:.2} \
             wait_ram_ms={:.2} wait_file_ms={:.2} wait_way_ms={:.2} waits_cpu={} \
             waits_ram={} waits_file={} waits_way={} engram_ask_ms={:.2} \
             engram_wait_ms={:.2} engram_reqs={} engram_done={} engram_bytes={} \
             engram_cache_hits={} engram_cache_misses={}",
            self.step,
            kind,
            detail,
            rows,
            batch,
            total_ms,
            ms[DENSE as usize],
            ms[ATTENTION as usize],
            ms[EXPERTS as usize],
            ms[HEAD as usize],
            ms[OTHER as usize],
            gpu,
            unmarked,
            self.router_syncs,
            self.router_sync_ms,
            self.select_syncs,
            self.select_sync_ms,
            self.final_sync_ms,
            self.store_spin_layers,
            self.store_spin_ms,
            s.picks,
            s.hits,
            s.miss_from_ram,
            s.miss_from_disk,
            s.miss_on_its_way,
            s.uploads,
            s.upload_bytes,
            s.demand_reads,
            s.demand_read_bytes,
            s.demand_read_ms,
            s.guess_reads,
            s.guess_read_bytes,
            s.ram_miss_ms.len(),
            ram_miss_sum,
            s.disk_miss_ms.len(),
            disk_miss_sum,
            s.miss_ms.len(),
            miss_ms_sum,
            s.transit_reads,
            s.transit_read_bytes,
            s.transit_ahead_reads,
            s.transit_uploads,
            s.transit_upload_bytes,
            s.cpu_experts,
            s.cpu_jobs,
            s.cpu_busy_ms,
            self.cpu_wait_layers,
            self.cpu_wait_ms,
            s.cpu_ms.len(),
            cpu_ms_sum,
            s.cpu_done_ms.len(),
            cpu_done_ms_sum,
            s.split_layers,
            s.split_cpu_experts,
            s.split_link_experts,
            s.split_pred_cpu_ms,
            s.split_pred_link_ms,
            s.split_pred_max_ms,
            s.split_cpu_ms,
            s.split_cpu_queue_ms,
            s.split_link_queue_ms,
            s.split_max_ms,
            s.failed_reads,
            s.promotions,
            s.loans,
            s.evictions,
            s.demotions,
            s.moved_slots,
            s.predicted,
            s.predicted_picked,
            s.predicted_in_file,
            s.predicted_in_file_picked,
            s.ahead_reads,
            s.ahead_read_bytes,
            s.ahead_used,
            s.ahead_wasted,
            s.ahead_left,
            s.ahead_miss_ms.len(),
            ahead_miss_sum,
            s.wait_ms,
            s.wait_last_ms[0],
            s.wait_last_ms[1],
            s.wait_last_ms[2],
            s.wait_last_ms[3],
            s.waits_last[0],
            s.waits_last[1],
            s.waits_last[2],
            s.waits_last[3],
            self.engram_ask_ms,
            self.engram_wait_ms,
            self.engram_read_reqs,
            self.engram_read_done,
            self.engram_bytes,
            self.engram_cache_hits,
            self.engram_cache_misses,
        );
        if self.trace && kind == "decode" && rows == 1 && !batch {
            self.log_trace(self.step, total_ms, gpu);
        }
    }
}

impl<B: MixtureGpu> std::fmt::Debug for Breakdown<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Breakdown")
            .field("events", &self.events.len())
            .field("open", &self.open)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestBackend = ares_gpu::Cuda;

    #[test]
    fn the_counters_reset_between_steps_and_a_spanless_step_logs() {
        let mut breakdown = Breakdown::<TestBackend>::new();
        breakdown.begin();
        breakdown.router_sync(Duration::from_micros(1500));
        breakdown.select_sync(Duration::from_micros(500));
        breakdown.store_spin(Duration::from_micros(2500));
        breakdown.engram_ask(Duration::from_micros(300));
        breakdown.engram_wait(Duration::from_micros(400));
        assert_eq!(breakdown.router_syncs, 1);
        assert_eq!(breakdown.select_syncs, 1);
        assert_eq!(breakdown.store_spin_layers, 1);
        assert!((breakdown.router_sync_ms - 1.5).abs() < 1e-9);
        assert!((breakdown.select_sync_ms - 0.5).abs() < 1e-9);
        assert!((breakdown.store_spin_ms - 2.5).abs() < 1e-9);
        assert!((breakdown.engram_ask_ms - 0.3).abs() < 1e-9);
        assert!((breakdown.engram_wait_ms - 0.4).abs() < 1e-9);
        breakdown.begin();
        assert_eq!(
            (
                breakdown.router_syncs,
                breakdown.select_syncs,
                breakdown.store_spin_layers,
                breakdown.used,
                breakdown.open
            ),
            (0, 0, 0, 0, false)
        );
        assert_eq!(breakdown.router_sync_ms, 0.0);
        let stats = StoreStats {
            picks: 10,
            hits: 7,
            miss_from_ram: 3,
            upload_bytes: 100,
            predicted: 12,
            predicted_picked: 5,
            predicted_in_file: 4,
            predicted_in_file_picked: 2,
            ahead_reads: 3,
            ahead_read_bytes: 300,
            ahead_used: 2,
            ahead_wasted: 1,
            ahead_left: 1,
            ahead_miss_ms: vec![0.5],
            ..Default::default()
        };
        breakdown.log("decode", "row", 1, false, 10.0, Some(&stats));
        assert_eq!(breakdown.step, 1);
        breakdown.log("decode", "row", 1, false, 10.0, None);
        assert_eq!(breakdown.step, 2);
    }
}
