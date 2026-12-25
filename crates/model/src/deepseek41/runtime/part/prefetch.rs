//! Predicted picks of the next layers' routers for decode and multi-row verify
//! windows.
//!
//! Opt-in with `ARES_DS4_PREFETCH=1`; `ARES_DS4_PREFETCH=observe` runs the
//! same prediction and logs its precision and recall against the actual
//! router picks without reading anything into a tier. After a layer's router
//! has run, the routers of the next one or two layers are applied on the
//! device to the same prepared activation rows (`ExpertKernels::logits_rows`,
//! F32 like the routers). Their logits are copied to the host with one event;
//! the host ranks each row with the DeepSeek-V4.1 `sqrt(softplus(logit)) + bias`
//! rule, merges the deduplicated picks across rows, and hands them to
//! `ExpertStore::ahead`, which reads only experts no tier holds into room
//! nobody uses in the RAM tier. The prediction never takes a slot from a member
//! the RAM tier needs and never changes what the model computes.
//!
//! The exact host router is f64 (`matvec_precise`); the prediction uses the
//! F32 logits kernel, as the mixture pipeline's predictions do, so a near tie
//! can predict a different pick. Both backends have `logits_rows`; picks that
//! name experts outside the model are dropped before they reach the store.
//! Cutting reads to the file ahead of a layer's record is the store's
//! decision from its measured hit rate and bounds (`expert_store/ahead.rs`).

use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_gpu::{
    DeviceBuffer as _, DevicePtr, Event as _, ExpertKernels as _, ExpertShape, PinnedBuffer as _,
    Stream as _,
};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::load::LayoutPlan;
use crate::mixture::MixtureGpu;

/// The most layers ahead a step predicts.
pub(super) const MAX_AHEAD: usize = 2;

/// The most rows a prediction step covers (decode is 1; verify windows up to 8).
pub(super) const MAX_PREFETCH_ROWS: u32 = ares_gpu::MAX_BATCH;

/// Router margin buckets for the observation log: below 0.01, below 0.05,
/// below 0.2 and 0.2 or more (including an exhaustive list).
pub(super) const MARGIN_BUCKETS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Observe,
    Prefetch,
}

fn parse_mode(value: Option<&str>) -> Mode {
    let Some(value) = value.map(str::trim) else { return Mode::Off };
    if value.eq_ignore_ascii_case("observe") {
        return Mode::Observe;
    }
    if ["1", "true", "yes", "on"].iter().any(|flag| value.eq_ignore_ascii_case(flag)) {
        Mode::Prefetch
    } else {
        Mode::Off
    }
}

/// The prediction mode of this process.
pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("ARES_DS4_PREFETCH").ok().as_deref()))
}

/// Whether the prediction buffers are needed for this process.
pub(super) fn enabled() -> bool {
    mode() != Mode::Off
}

fn margin_bucket(margin: f32) -> usize {
    if margin >= 0.2 {
        MARGIN_BUCKETS - 1
    } else if margin >= 0.05 {
        2
    } else if margin >= 0.01 {
        1
    } else {
        0
    }
}

/// One prediction of a target layer, with the minimum router margin across
/// its rows.
pub(super) struct Prediction {
    pub(super) target: usize,
    pub(super) distance: usize,
    pub(super) experts: Vec<u32>,
    pub(super) margin: f32,
    pub(super) rows: usize,
}

/// Counts of one distance and margin bucket of observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ObserveTally {
    pub(super) predictions: u64,
    pub(super) named: u64,
    pub(super) picked: u64,
    pub(super) actual: u64,
}

impl ObserveTally {
    fn add(&mut self, other: Self) {
        self.predictions += other.predictions;
        self.named += other.named;
        self.picked += other.picked;
        self.actual += other.actual;
    }
}

/// Predictions compared against the actual router picks of their target layer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ObserveStats {
    pub(super) by_distance: [[ObserveTally; MARGIN_BUCKETS]; MAX_AHEAD],
}

impl ObserveStats {
    pub(super) fn record(
        &mut self,
        distance: usize,
        margin: f32,
        predicted: &[u32],
        actual: &[u32],
    ) {
        let distance = distance.clamp(1, MAX_AHEAD) - 1;
        let bucket = margin_bucket(margin);
        let picked = predicted.iter().filter(|expert| actual.contains(expert)).count() as u64;
        let tally = &mut self.by_distance[distance][bucket];
        tally.predictions += 1;
        tally.named += predicted.len() as u64;
        tally.picked += picked;
        tally.actual += actual.len() as u64;
    }

    pub(super) fn distance(&self, distance: usize) -> ObserveTally {
        self.by_distance[distance.clamp(1, MAX_AHEAD) - 1].iter().fold(
            ObserveTally::default(),
            |mut total, tally| {
                total.add(*tally);
                total
            },
        )
    }

    pub(super) fn total(&self) -> ObserveTally {
        let mut total = self.distance(1);
        total.add(self.distance(2));
        total
    }
}

/// The bytes of one layer's router logits on the device and in the staging
/// copy, sized for up to [`MAX_PREFETCH_ROWS`] rows.
fn logits_max(config: &Config) -> u64 {
    (MAX_PREFETCH_ROWS as u64 * config.experts.count as u64 * 4).max(16)
}

/// Device bytes the prediction buffers take when enabled.
pub(super) fn device_bytes(config: &Config) -> u64 {
    if enabled() { MAX_AHEAD as u64 * logits_max(config) } else { 0 }
}

/// Page-locked host bytes the prediction staging takes when enabled.
pub(super) fn pinned_bytes(config: &Config) -> u64 {
    if enabled() { MAX_AHEAD as u64 * logits_max(config) } else { 0 }
}

/// The next layers whose router can be predicted from `shape`'s prepared
/// activations: their router is F32 of the same shape and the same number of
/// picks, and they lie within `depth` layers of `source`.
pub(super) fn targets(
    config: &Config,
    layout: &LayoutPlan,
    source: usize,
    depth: usize,
    shape: &ExpertShape,
) -> Vec<usize> {
    if source + 1 >= config.n_layer || depth == 0 {
        return Vec::new();
    }
    let last = (source + depth.min(MAX_AHEAD)).min(config.n_layer - 1);
    (source + 1..=last)
        .filter(|&layer| {
            layout.layers.get(layer).is_some_and(|l| {
                let router = l.router;
                l.expert_shape.top_k == shape.top_k
                    && shape.top_k > 0
                    && shape.top_k <= shape.n_experts
                    && router.ty == GgmlType::F32
                    && router.n_in == shape.n_embd
                    && router.n_out == shape.n_experts
            })
        })
        .collect()
}

/// The best `top_k` experts of one router row from its logits and bias, in
/// the order of the host router of `Part::moe`: `sqrt(softplus(logit)) +
/// bias` in f64 -> f32, largest first, lower index on ties. Also returns the
/// router margin: the biased score of the last pick minus that of the next
/// candidate (`+inf` when every expert is picked).
pub(super) fn router_picks_with_margin(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
) -> Result<(Vec<u32>, f32), String> {
    if logits.len() != bias.len() {
        return Err(format!(
            "router logits have {} values and the bias {}",
            logits.len(),
            bias.len()
        ));
    }
    if top_k == 0 || top_k > logits.len() {
        return Err(format!("{top_k} picks of {} experts", logits.len()));
    }
    let softplus = |x: f64| if x > 34.0 { x } else { x.exp().ln_1p() };
    let mut order: Vec<(u32, f32)> = logits
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(i, (&logit, &bias))| {
            let score = softplus(f64::from(logit)).sqrt() as f32;
            (i as u32, score + bias)
        })
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let margin =
        if top_k < order.len() { order[top_k - 1].1 - order[top_k].1 } else { f32::INFINITY };
    let experts = order[..top_k].iter().map(|&(expert, _)| expert).collect();
    Ok((experts, margin))
}

/// Ranks each of `rows` contiguous router-logit rows against `bias`, merges
/// their `top_k` picks preserving first-seen order (duplicates removed), and
/// returns the minimum margin across rows.
fn merge_row_predictions(
    bytes: &[u8],
    bias: &[f32],
    top_k: usize,
    rows: usize,
    row_logit_bytes: usize,
) -> Option<(Vec<u32>, f32)> {
    let mut experts = Vec::with_capacity(top_k.saturating_mul(rows));
    let mut min_margin = f32::INFINITY;
    let mut any = false;
    for r in 0..rows {
        let row_start = r * row_logit_bytes;
        let row_bytes = bytes.get(row_start..row_start + row_logit_bytes)?;
        let logits: Vec<f32> =
            row_bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect();
        let Ok((row_experts, margin)) = router_picks_with_margin(&logits, bias, top_k) else {
            continue;
        };
        if row_experts.is_empty() {
            continue;
        }
        any = true;
        min_margin = min_margin.min(margin);
        for expert in row_experts {
            if !experts.contains(&expert) {
                experts.push(expert);
            }
        }
    }
    any.then_some((experts, min_margin))
}

struct Pending {
    source: usize,
    targets: Vec<usize>,
    rows: u32,
    row_logit_bytes: u64,
}

/// The buffers and the one pending prediction of a decode part.
pub(super) struct Prefetch<B: MixtureGpu> {
    logits: B::DeviceBuffer,
    stage: B::PinnedBuffer,
    done: B::Event,
    logit_bytes: u64,
    depth: usize,
    pending: Option<Pending>,
    mode: Mode,
    /// The router picks of each layer of the previous decode token, kept as
    /// a prediction for this token's same layer.
    previous: Vec<Vec<u32>>,
    /// Whether this step is a one-row decode step that may predict.
    eligible: bool,
    /// Predictions waiting for their target layer's actual router picks.
    observed: Vec<Prediction>,
    /// Observation tallies of the running step.
    step_observations: ObserveStats,
    /// Observation lines logged so far.
    observed_steps: u64,
}

impl<B: MixtureGpu> Prefetch<B> {
    /// Allocates the prediction buffers when `ARES_DS4_PREFETCH` enables it.
    pub(super) fn open(device: &B::Device, config: &Config) -> Result<Option<Self>, ModelError> {
        let mode = mode();
        if mode == Mode::Off {
            return Ok(None);
        }
        let logit_bytes = logits_max(config);
        let len = MAX_AHEAD as u64 * logit_bytes;
        let logits = B::DeviceBuffer::new(device, len)?;
        let stage = B::PinnedBuffer::new(device, len as usize)?;
        let done = B::Event::new(device)?;
        if mode == Mode::Observe {
            tracing::info!(
                "DeepSeek-V4.1 expert prefetch observe: predicting the next {} layer(s) without \
                 moving data; {} VRAM bytes and {} pinned bytes",
                MAX_AHEAD,
                len,
                len
            );
        } else {
            tracing::info!(
                "DeepSeek-V4.1 expert prefetch: predicting the next {} layer(s) into free RAM-tier \
                 room; {} VRAM bytes and {} pinned bytes",
                MAX_AHEAD,
                len,
                len
            );
        }
        Ok(Some(Self {
            logits,
            stage,
            done,
            logit_bytes,
            depth: 0,
            pending: None,
            mode,
            previous: if mode == Mode::Prefetch {
                vec![Vec::new(); config.n_layer]
            } else {
                Vec::new()
            },
            eligible: false,
            observed: Vec::new(),
            step_observations: ObserveStats::default(),
            observed_steps: 0,
        }))
    }

    /// Begins a step: clears the pending prediction and, outside one-row
    /// decode steps, the previous token's picks. `eligible` tells whether this
    /// step is a one-row decode step that may predict and read ahead.
    pub(super) fn begin_step(&mut self, eligible: bool) {
        self.pending = None;
        self.depth = 0;
        self.eligible = eligible;
        self.observed.clear();
        self.step_observations = ObserveStats::default();
        if !eligible {
            for picks in &mut self.previous {
                picks.clear();
            }
        }
    }

    pub(super) fn eligible_step(&self) -> bool {
        self.eligible
    }

    pub(super) fn observing(&self) -> bool {
        self.mode == Mode::Observe
    }

    /// Keeps the router's picks of `layer` as the next token's prediction.
    pub(super) fn remember(&mut self, layer: usize, ids: &[u32]) {
        if self.mode == Mode::Prefetch
            && self.eligible
            && let Some(slot) = self.previous.get_mut(layer)
        {
            slot.clear();
            slot.extend_from_slice(ids);
        }
    }

    /// The previous token's router picks for `layer`.
    pub(super) fn previous(&self, layer: usize) -> &[u32] {
        self.previous.get(layer).map_or(&[], Vec::as_slice)
    }

    pub(super) fn depth(&self) -> usize {
        self.depth
    }

    pub(super) fn set_depth(&mut self, depth: usize) {
        self.depth = depth.min(MAX_AHEAD);
    }

    /// Enqueues on `stream` the logits of the `routers` (target layer and
    /// router matrix address) for the `n_rows` prepared rows at `act`, copies
    /// them to the pinned stage and records `done`.
    ///
    /// # Safety
    ///
    /// `act` must hold `n_rows` rows prepared for `shape`'s width
    /// (`quantize_activations`) on the stream's device and stay unchanged until
    /// the copy has run; each router must address a F32 matrix of `shape`'s
    /// width and experts and stay alive; `shape` and `n_rows` must fit the
    /// buffers allocated for `config`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn enqueue(
        &mut self,
        stream: &B::Stream,
        experts: &B::ExpertKernels,
        shape: &ExpertShape,
        source: usize,
        routers: &[(usize, DevicePtr)],
        act: DevicePtr,
        n_rows: u32,
    ) -> Result<(), ModelError> {
        self.pending = None;
        if routers.is_empty() || self.depth == 0 || n_rows == 0 || n_rows > MAX_PREFETCH_ROWS {
            return Ok(());
        }
        if routers.len() > MAX_AHEAD {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 prefetch: {} predicted routers",
                routers.len()
            )));
        }
        let row_logit_bytes = shape.logits_bytes(1);
        let copy_bytes = u64::from(n_rows) * row_logit_bytes;
        let required_end = (routers.len() - 1) as u64 * self.logit_bytes + copy_bytes;
        if row_logit_bytes == 0
            || copy_bytes == 0
            || copy_bytes > self.logit_bytes
            || required_end > self.logits.len()
            || required_end > self.stage.len() as u64
        {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 prefetch: {copy_bytes} bytes per router ({n_rows} rows) for {} \
                 routers, buffers hold {} and {}",
                routers.len(),
                self.logits.len(),
                self.stage.len()
            )));
        }
        let mut targets = Vec::with_capacity(routers.len());
        for (slot, &(target, router)) in routers.iter().enumerate() {
            let slot_offset = slot as u64 * self.logit_bytes;
            let dst = self.logits.ptr().offset(slot_offset);
            // SAFETY: the caller gives the prepared rows and F32 router
            // matrices of this shape; `dst` lies inside the prediction buffer.
            unsafe { experts.logits_rows(stream, shape, router, act, dst, n_rows)? };
            // SAFETY: `stage` holds `MAX_AHEAD * self.logit_bytes` bytes and
            // `dst` holds the `n_rows` logit rows written on this stream; the
            // host reads `stage` only after `done` has synchronized.
            unsafe {
                let host_dst = self.stage.as_mut_ptr().add(slot_offset as usize);
                stream.copy_to_host(host_dst, dst, copy_bytes as usize)?;
            }
            targets.push(target);
        }
        self.done.record(stream)?;
        self.pending = Some(Pending { source, targets, rows: n_rows, row_logit_bytes });
        Ok(())
    }

    /// Waits for the pending prediction's copy and returns its picked experts
    /// for layers at or after `current_layer`, each with its distance and
    /// minimum router margin across rows. The prediction is optional: a failed
    /// wait drops it and gives no reads.
    pub(super) fn take(
        &mut self,
        current_layer: usize,
        biases: &[Vec<f32>],
        top_k: usize,
    ) -> Vec<Prediction> {
        let Some(pending) = self.pending.take() else { return Vec::new() };
        if self.done.synchronize().is_err() {
            return Vec::new();
        }
        let row_logit_bytes = pending.row_logit_bytes as usize;
        let rows = pending.rows as usize;
        if row_logit_bytes == 0 || !row_logit_bytes.is_multiple_of(4) || rows == 0 {
            return Vec::new();
        }
        let n = row_logit_bytes / 4;
        let target_logit_bytes = row_logit_bytes.saturating_mul(rows);
        let slot_stride = self.logit_bytes as usize;
        let mut out = Vec::with_capacity(pending.targets.len());
        for (i, &target) in pending.targets.iter().enumerate() {
            if target < current_layer {
                continue;
            }
            let Some(bias) = biases.get(target) else { continue };
            if bias.len() != n {
                continue;
            }
            let start = i * slot_stride;
            let Some(end) = start.checked_add(target_logit_bytes) else { continue };
            let Some(bytes) = self.stage.get(start..end) else { continue };
            let Some((experts, margin)) =
                merge_row_predictions(bytes, bias, top_k, rows, row_logit_bytes)
            else {
                continue;
            };
            let distance = target.saturating_sub(pending.source).clamp(1, MAX_AHEAD);
            out.push(Prediction { target, distance, experts, margin, rows });
        }
        out
    }

    /// Keeps a prediction until its target layer's router picks are known.
    pub(super) fn observe_prediction(&mut self, prediction: Prediction) {
        self.observed.push(prediction);
    }

    /// Compares the observations of `layer` against its actual router picks and
    /// tallies their precision and recall by distance and margin.
    pub(super) fn observe_actual(&mut self, layer: usize, actual: &[u32]) {
        if self.mode != Mode::Observe {
            return;
        }
        let mut i = 0;
        while i < self.observed.len() {
            let target = self.observed[i].target;
            if target > layer {
                i += 1;
                continue;
            }
            let prediction = self.observed.swap_remove(i);
            if target == layer {
                self.step_observations.record(
                    prediction.distance,
                    prediction.margin,
                    &prediction.experts,
                    actual,
                );
            }
        }
    }

    /// Logs the observation tallies of the finished step.
    pub(super) fn log_observe_step(&mut self) {
        let stats = std::mem::take(&mut self.step_observations);
        if self.mode != Mode::Observe || !self.eligible {
            return;
        }
        self.observed_steps += 1;
        let total = stats.total();
        let d1 = stats.distance(1);
        let d2 = stats.distance(2);
        let d1b = stats.by_distance[0];
        let d2b = stats.by_distance[1];
        tracing::debug!(
            target: "ares_ds4_breakdown",
            "ds4 prefetch observe step={} predictions={} named={} picked={} actual={} \
             d1_predictions={} d1_named={} d1_picked={} d1_actual={} \
             d2_predictions={} d2_named={} d2_picked={} d2_actual={} \
             d1_m_lt_0_01_named={} d1_m_lt_0_01_picked={} d1_m_lt_0_01_actual={} \
             d1_m_lt_0_05_named={} d1_m_lt_0_05_picked={} d1_m_lt_0_05_actual={} \
             d1_m_lt_0_2_named={} d1_m_lt_0_2_picked={} d1_m_lt_0_2_actual={} \
             d1_m_ge_0_2_named={} d1_m_ge_0_2_picked={} d1_m_ge_0_2_actual={} \
             d2_m_lt_0_01_named={} d2_m_lt_0_01_picked={} d2_m_lt_0_01_actual={} \
             d2_m_lt_0_05_named={} d2_m_lt_0_05_picked={} d2_m_lt_0_05_actual={} \
             d2_m_lt_0_2_named={} d2_m_lt_0_2_picked={} d2_m_lt_0_2_actual={} \
             d2_m_ge_0_2_named={} d2_m_ge_0_2_picked={} d2_m_ge_0_2_actual={}",
            self.observed_steps,
            total.predictions,
            total.named,
            total.picked,
            total.actual,
            d1.predictions,
            d1.named,
            d1.picked,
            d1.actual,
            d2.predictions,
            d2.named,
            d2.picked,
            d2.actual,
            d1b[0].named,
            d1b[0].picked,
            d1b[0].actual,
            d1b[1].named,
            d1b[1].picked,
            d1b[1].actual,
            d1b[2].named,
            d1b[2].picked,
            d1b[2].actual,
            d1b[3].named,
            d1b[3].picked,
            d1b[3].actual,
            d2b[0].named,
            d2b[0].picked,
            d2b[0].actual,
            d2b[1].named,
            d2b[1].picked,
            d2b[1].actual,
            d2b[2].named,
            d2b[2].picked,
            d2b[2].actual,
            d2b[3].named,
            d2b[3].picked,
            d2b[3].actual,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::load::plan_layout;
    use crate::deepseek41::runtime::test_support::small_gguf;
    use crate::deepseek41::weights::Weights;

    #[test]
    fn the_prefetch_flag_is_opt_in() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::Prefetch);
        assert_eq!(parse_mode(Some("true")), Mode::Prefetch);
        assert_eq!(parse_mode(Some("observe")), Mode::Observe);
        assert_eq!(parse_mode(Some(" OBSERVE ")), Mode::Observe);
    }

    #[test]
    fn router_picks_follow_sqrt_softplus_plus_bias_and_lower_index_ties() {
        let picks = |logits: &[f32], bias: &[f32], top_k: usize| {
            router_picks_with_margin(logits, bias, top_k).map(|(picks, _)| picks)
        };
        let logits = [0.0f32, 0.0, 5.0, 1.0];
        let bias = [10.0f32, 9.0, -10.0, 0.0];
        assert_eq!(picks(&logits, &bias, 2).unwrap(), vec![0, 1]);
        assert_eq!(picks(&[0.0, 0.0, 0.0], &[0.0; 3], 2).unwrap(), vec![0, 1]);
        assert!(picks(&logits, &bias, 0).is_err());
        assert!(picks(&logits, &bias, 5).is_err());
        assert!(picks(&logits, &bias[..2], 1).is_err());
    }

    #[test]
    fn router_margin_is_the_gap_between_the_last_pick_and_the_next() {
        let logits = [0.0f32, 0.0, 0.0];
        let bias = [0.5f32, 0.2, 0.1];
        let (picks, margin) = router_picks_with_margin(&logits, &bias, 2).unwrap();
        assert_eq!(picks, vec![0, 1]);
        assert!((margin - 0.1).abs() < 1e-6);
        let (picks, margin) = router_picks_with_margin(&logits, &bias, 3).unwrap();
        assert_eq!(picks, vec![0, 1, 2]);
        assert!(margin.is_infinite());
        assert_eq!(margin_bucket(0.0), 0);
        assert_eq!(margin_bucket(0.01), 1);
        assert_eq!(margin_bucket(0.05), 2);
        assert_eq!(margin_bucket(0.2), 3);
        assert_eq!(margin_bucket(f32::INFINITY), 3);
    }

    #[test]
    fn observations_tally_precision_and_recall_by_distance_and_margin() {
        let mut stats = ObserveStats::default();
        stats.record(1, 0.3, &[1, 2], &[1, 3]);
        stats.record(1, 0.0, &[4, 5], &[5]);
        stats.record(2, 0.08, &[6], &[6, 7]);
        let d1 = stats.distance(1);
        assert_eq!(d1, ObserveTally { predictions: 2, named: 4, picked: 2, actual: 3 });
        let d2 = stats.distance(2);
        assert_eq!(d2, ObserveTally { predictions: 1, named: 1, picked: 1, actual: 2 });
        assert_eq!(stats.total(), ObserveTally { predictions: 3, named: 5, picked: 3, actual: 5 });
        assert_eq!(
            stats.by_distance[0][3],
            ObserveTally { predictions: 1, named: 2, picked: 1, actual: 2 }
        );
        assert_eq!(
            stats.by_distance[0][0],
            ObserveTally { predictions: 1, named: 2, picked: 1, actual: 1 }
        );
        assert_eq!(
            stats.by_distance[1][2],
            ObserveTally { predictions: 1, named: 1, picked: 1, actual: 2 }
        );
    }

    #[test]
    fn predicted_targets_are_the_next_layers_with_matching_f32_routers() {
        let gguf = small_gguf(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let layout = plan_layout(&config, &weights).unwrap();
        let shape = layout.layers[0].expert_shape;
        assert_eq!(targets(&config, &layout, 0, 2, &shape), vec![1, 2]);
        assert_eq!(targets(&config, &layout, 2, 2, &shape), vec![3]);
        assert!(targets(&config, &layout, 3, 2, &shape).is_empty());
        let mut quantized = layout.clone();
        quantized.layers[1].router.ty = GgmlType::Q8_0;
        assert_eq!(targets(&config, &quantized, 0, 2, &shape), vec![2]);
        assert!(targets(&config, &layout, 0, 0, &shape).is_empty());
    }

    #[test]
    fn multi_row_sizing_scales_with_max_prefetch_rows() {
        assert_eq!(MAX_PREFETCH_ROWS, ares_gpu::MAX_BATCH);
        assert_eq!(MAX_PREFETCH_ROWS, 8);
        let gguf = small_gguf(4, false);
        let mut config = Config::from_gguf(&gguf).unwrap();
        let expected_small = (MAX_PREFETCH_ROWS as u64 * config.experts.count as u64 * 4).max(16);
        assert_eq!(logits_max(&config), expected_small);
        let expected_buf = if enabled() { MAX_AHEAD as u64 * expected_small } else { 0 };
        assert_eq!(device_bytes(&config), expected_buf);
        assert_eq!(pinned_bytes(&config), expected_buf);

        config.experts.count = 384;
        assert_eq!(MAX_AHEAD as u64 * logits_max(&config), 24 * 1024);
        let expected_384 = if enabled() { 24 * 1024 } else { 0 };
        assert_eq!(device_bytes(&config), expected_384);
        assert_eq!(pinned_bytes(&config), expected_384);
    }

    #[test]
    fn merge_row_predictions_deduplicates_in_first_seen_order_and_tracks_min_margin() {
        let bias = [0.0f32; 5];
        // Row 0 picks [3, 1], row 1 picks [1, 4], row 2 picks [2, 3].
        // Scores are monotonic in logits, so gaps between 2nd and 3rd set margins.
        let rows_logits: [[f32; 5]; 3] =
            [[0.0, 4.0, 1.0, 9.0, 0.0], [0.0, 9.0, 0.0, 0.0, 4.0], [0.0, 0.0, 9.0, 4.0, 2.0]];
        let mut bytes = Vec::with_capacity(3 * 5 * 4);
        for row in &rows_logits {
            for &value in row {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let row_bytes = 5 * 4;
        let (row0, m0) = router_picks_with_margin(&rows_logits[0], &bias, 2).unwrap();
        let (_, m1) = router_picks_with_margin(&rows_logits[1], &bias, 2).unwrap();
        let (_, m2) = router_picks_with_margin(&rows_logits[2], &bias, 2).unwrap();
        let expected_min = m0.min(m1).min(m2);

        let (single, single_margin) =
            merge_row_predictions(&bytes[..row_bytes], &bias, 2, 1, row_bytes).unwrap();
        assert_eq!(single, row0);
        assert_eq!(single_margin, m0);

        let (merged, merged_margin) =
            merge_row_predictions(&bytes, &bias, 2, 3, row_bytes).unwrap();
        assert_eq!(merged, vec![3, 1, 4, 2]);
        assert!((merged_margin - expected_min).abs() < 1e-6);

        assert!(merge_row_predictions(&bytes, &bias, 2, 0, row_bytes).is_none());
        assert!(merge_row_predictions(&bytes[..row_bytes - 4], &bias, 2, 1, row_bytes).is_none());
    }
}
