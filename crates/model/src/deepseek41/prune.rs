//! Expert pruning and the table of similar experts for `deepseek41`.
//!
//! A pick whose expert lies in no tier is left out or stood in for on the
//! host, right after the DeepSeek-V4.1 router has written the row's route
//! record and before the store resolves the experts. The router is not
//! changed: the record keeps its router picks and weights, and the groups
//! (which the expert kernels and the store read) become what is computed.
//! A row without a touched pick keeps the router's record bit for bit.
//!
//! `--expert-prune` loads a [`PruneSetup`] with the dial and, for
//! [`ares_gpu::PruneRule::Similar`], the [`ExpertNeighbours`] table. The
//! table is made by the `ds4_prune` example from a calibration of the
//! model's own activations and router picks: [`CalibrationWriter`] writes
//! that file, [`Calibration::read`] reads it, and [`compute_near`] measures
//! the experts on the CPU with the reference arithmetic (`sqrt(softplus)`
//! scores, the layer's SwiGLU clamps).

use std::io::{BufWriter, Read as _, Seek as _, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ares_gpu::{Prune, PruneRule, PruneWeights};
use ares_runtime::expert_store::{ExpertNeighbours, Near, ProfileKey};

use crate::deepseek41::config::Config;
use crate::deepseek41::reference::LayerCapture;
use crate::deepseek41::weights::Weights;
use crate::mixture::PruneSetup;
use crate::reference::{matmul, silu, softplus};

/// Magic at the start of a calibration file.
pub const CALIBRATION_MAGIC: &[u8; 8] = b"ARESDS4C";
/// Version of the calibration file format.
pub const CALIBRATION_FORMAT: u32 = 1;
/// Bytes of the calibration header.
pub const CALIBRATION_HEADER: usize = 32;

/// Entries kept per expert in a table of similar experts unless overridden.
pub const DEFAULT_COUNT: usize = 16;
/// Candidate experts measured per expert unless overridden.
pub const DEFAULT_CANDIDATES: usize = 48;
/// Rows of an expert measured from the calibration unless overridden.
pub const DEFAULT_ROWS: usize = 16;

/// Checks a pruning setup against the model's geometry and the table of
/// similar experts. Nothing is allocated or opened.
pub fn validate_setup(config: &Config, setup: &PruneSetup) -> Result<(), String> {
    let n_experts = config.experts.count;
    let used = config.experts.used;
    if n_experts == 0 || used == 0 || used > n_experts {
        return Err(format!(
            "the model has {n_experts} experts and uses {used} of them; pruning needs 1..=count"
        ));
    }
    if n_experts > u16::MAX as usize + 1 {
        return Err(format!(
            "the model has {n_experts} experts; the table of similar experts names them with u16"
        ));
    }
    let prune = &setup.prune;
    if prune.from_rank as usize >= used {
        return Err(format!(
            "--expert-prune: rank {} of the {used} picks of a row",
            prune.from_rank + 1
        ));
    }
    if !prune.min_closeness.is_finite() || !(0.0..=1.0).contains(&prune.min_closeness) {
        return Err(format!(
            "--expert-prune: min_closeness {} is not between 0 and 1",
            prune.min_closeness
        ));
    }
    if prune.below_weight.is_nan() {
        return Err("--expert-prune: below_weight is NaN".into());
    }
    if prune.rule == PruneRule::Similar && setup.near.is_none() {
        return Err("--expert-prune similar: the rule needs the table of similar experts".into());
    }
    if let Some(table) = &setup.near {
        validate_near(config, table)?;
    }
    Ok(())
}

/// Checks the shape and every entry of a table of similar experts.
fn validate_near(config: &Config, table: &ExpertNeighbours) -> Result<(), String> {
    let key = table.key();
    if key.layers as usize != config.n_layer || key.experts as usize != config.experts.count {
        return Err(format!(
            "the table of similar experts is for {} layers of {} experts, the model has {} of {}",
            key.layers, key.experts, config.n_layer, config.experts.count
        ));
    }
    let count = table.count();
    if count == 0 {
        return Err("the table of similar experts has no entries per expert".into());
    }
    for layer in 0..config.n_layer {
        for expert in 0..config.experts.count {
            for near in table.of(layer, expert) {
                if near.expert as usize >= config.experts.count {
                    return Err(format!(
                        "layer {layer} expert {expert}: the table names expert {} of {}",
                        near.expert, config.experts.count
                    ));
                }
                if !near.closeness.is_finite() || !(0.0..=1.0).contains(&near.closeness) {
                    return Err(format!(
                        "layer {layer} expert {expert}: closeness {} is not between 0 and 1",
                        near.closeness
                    ));
                }
                if !near.scale.is_finite() {
                    return Err(format!(
                        "layer {layer} expert {expert}: scale {} is not finite",
                        near.scale
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The DeepSeek-V4.1 router's `sqrt(softplus(logit))` scores and the values
/// `score + bias` that rank them.
pub fn router_scores(logits: &[f32], bias: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
    if logits.len() != bias.len() {
        return Err(format!(
            "router logits have {} values and the bias {}",
            logits.len(),
            bias.len()
        ));
    }
    let mut scores = Vec::with_capacity(logits.len());
    let mut biased = Vec::with_capacity(logits.len());
    for (&logit, &bias) in logits.iter().zip(bias) {
        let score = softplus(f64::from(logit)).sqrt() as f32;
        scores.push(score);
        biased.push(score + bias);
    }
    Ok((scores, biased))
}

/// One row's pruning result, in the router's pick order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PrunedRow {
    /// Per pick: the expert computed in its place and its weight for the
    /// expert kernel, or `None` when the pick was left out.
    pub computed: Vec<Option<(u32, f32)>>,
    pub picks: u64,
    pub touched: u64,
    pub stood_in: u64,
}

fn closeness_code(closeness: f32) -> u16 {
    (closeness.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Runtime refinements for `--expert-prune` on DeepSeek-V4.1, read from
/// `ARES_DS4_PRUNE_WEIGHTS` (`keep` or `renorm`), `ARES_DS4_PRUNE_BELOW`
/// (normalized share of `route_scale` in `0..=1`),
/// `ARES_DS4_PRUNE_MAX_LOSS` (HotRod-style `share * max(gap, 0) <= max_loss`,
/// after Strata-HotRod `native_router.cu` and `verify.cpp` at commit
/// `fc1e6d53`, MIT),
/// and `ARES_DS4_PRUNE_PREFILL_MAX_ROWS` (optional rare-tail prefill pruning:
/// try to eliminate SSD-only experts occurring at most this many times in a
/// prefill chunk of at least 32 rows, only among picks the configured rule
/// may touch; a pick protected by `from_rank` or `max_loss` stays exact; `0`
/// or unset keeps strict zero-regret).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PrunePolicy {
    pub weights_override: Option<PruneWeights>,
    pub below_share: Option<f32>,
    pub max_loss: Option<f32>,
    pub prefill_max_rows: Option<u32>,
}

impl PrunePolicy {
    /// Parses the optional `ARES_DS4_PRUNE_*` environment variables.
    pub(crate) fn from_env() -> Result<Self, String> {
        let weights = std::env::var("ARES_DS4_PRUNE_WEIGHTS").ok();
        let below = std::env::var("ARES_DS4_PRUNE_BELOW").ok();
        let max_loss = std::env::var("ARES_DS4_PRUNE_MAX_LOSS").ok();
        let prefill_max_rows = std::env::var("ARES_DS4_PRUNE_PREFILL_MAX_ROWS").ok();
        Self::parse_full(
            weights.as_deref(),
            below.as_deref(),
            max_loss.as_deref(),
            prefill_max_rows.as_deref(),
        )
    }

    /// Parses explicit string values (separated out for unit tests).
    #[cfg(test)]
    pub(crate) fn parse(
        weights: Option<&str>,
        below: Option<&str>,
        max_loss: Option<&str>,
    ) -> Result<Self, String> {
        Self::parse_full(weights, below, max_loss, None)
    }

    /// Parses explicit string values including `ARES_DS4_PRUNE_PREFILL_MAX_ROWS`.
    pub(crate) fn parse_full(
        weights: Option<&str>,
        below: Option<&str>,
        max_loss: Option<&str>,
        prefill_max_rows: Option<&str>,
    ) -> Result<Self, String> {
        let weights_override = match weights.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "keep" => Some(PruneWeights::Keep),
                "renorm" | "renormalise" | "renormalize" => Some(PruneWeights::Renormalise),
                "scaled" => Some(PruneWeights::Scaled),
                _ => {
                    return Err(format!(
                        "ARES_DS4_PRUNE_WEIGHTS: unknown value '{v}'; use keep, renorm or scaled"
                    ));
                }
            },
        };
        let below_share = match below.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(v) => {
                let value: f32 = v
                    .parse()
                    .map_err(|_| format!("ARES_DS4_PRUNE_BELOW: '{v}' is not a number"))?;
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(format!("ARES_DS4_PRUNE_BELOW: {value} is not between 0 and 1"));
                }
                Some(value)
            }
        };
        let max_loss = match max_loss.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(v) => {
                let value: f32 = v
                    .parse()
                    .map_err(|_| format!("ARES_DS4_PRUNE_MAX_LOSS: '{v}' is not a number"))?;
                if !value.is_finite() || value < 0.0 {
                    return Err(format!(
                        "ARES_DS4_PRUNE_MAX_LOSS: {value} is not a non-negative number"
                    ));
                }
                Some(value)
            }
        };
        let prefill_max_rows = match prefill_max_rows.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(v) => {
                let value: u32 = v.parse().map_err(|_| {
                    format!("ARES_DS4_PRUNE_PREFILL_MAX_ROWS: '{v}' is not a non-negative integer")
                })?;
                (value > 0).then_some(value)
            }
        };
        Ok(Self { weights_override, below_share, max_loss, prefill_max_rows })
    }

    /// Returns `base` with this policy's weight mode and share threshold applied.
    pub(crate) fn apply(&self, base: &Prune, route_scale: f32) -> Prune {
        let mut out = *base;
        if let Some(weights) = self.weights_override {
            out.weights = weights;
        }
        if let Some(share) = self.below_share {
            let scale =
                if route_scale.is_finite() && route_scale > 0.0 { route_scale } else { 1.0 };
            out.below_weight = share * scale;
        }
        out
    }
}

/// Applies the pruning rules of `ares_cuda::Prune` to one routed row with
/// the DeepSeek-V4.1 router's scores, weights and bias.
///
/// `ids` and `weights` are the router's top-k picks; `scores` are
/// `sqrt(softplus(logit))` and `biased` their values plus the router bias;
/// `mask` has one byte per expert (1 in a tier). The computation mirrors
/// `kernels/expert_router.cuh` (`ares_expert_pick_row_pruned`), with the
/// router's normalized scores in place of softmax probabilities.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_row(
    prune: &Prune,
    mask: &[u8],
    near: Option<&ExpertNeighbours>,
    layer: usize,
    ids: &[u32],
    weights: &[f32],
    scores: &[f32],
    biased: &[f32],
    route_scale: f32,
) -> Result<PrunedRow, String> {
    prune_row_with_masks(
        prune,
        mask,
        mask,
        near,
        layer,
        ids,
        weights,
        scores,
        biased,
        route_scale,
        None,
    )
}

/// Applies [`prune_row`] with separate `keep_mask` (experts that must not be
/// dropped or replaced, e.g. resident experts plus SSD experts already kept by
/// another row of the same verify chunk) and `candidate_mask` (resident
/// experts eligible to stand in), plus an optional HotRod-style `max_loss`
/// ceiling (`share * max(gap, 0) <= max_loss`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_row_with_masks(
    prune: &Prune,
    keep_mask: &[u8],
    candidate_mask: &[u8],
    near: Option<&ExpertNeighbours>,
    layer: usize,
    ids: &[u32],
    weights: &[f32],
    scores: &[f32],
    biased: &[f32],
    route_scale: f32,
    max_loss: Option<f32>,
) -> Result<PrunedRow, String> {
    let k = ids.len();
    let n = keep_mask.len();
    if candidate_mask.len() != n {
        return Err(format!(
            "keep mask has {n} experts and candidate mask has {}",
            candidate_mask.len()
        ));
    }
    if k == 0 || weights.len() != k {
        return Err(format!("a row has {} picks and {} weights", k, weights.len()));
    }
    if scores.len() != n || biased.len() != n {
        return Err(format!(
            "the row has {} scores and {} biased values for {n} experts",
            scores.len(),
            biased.len()
        ));
    }
    let mut seen = vec![false; n];
    for (j, &id) in ids.iter().enumerate() {
        let id = id as usize;
        if id >= n {
            return Err(format!("pick {j} names expert {id} of {n}"));
        }
        if seen[id] {
            return Err(format!("pick {j} repeats expert {id}"));
        }
        seen[id] = true;
        if !weights[j].is_finite() {
            return Err(format!("pick {j} has a non-finite weight {}", weights[j]));
        }
    }
    let mut touched: Vec<bool> = (0..k)
        .map(|j| {
            let id = ids[j] as usize;
            keep_mask[id] == 0 && j >= prune.from_rank as usize && weights[j] < prune.below_weight
        })
        .collect();
    let picks = k as u64;
    if !touched.iter().any(|&t| t) {
        return Ok(PrunedRow {
            computed: ids.iter().copied().zip(weights.iter().copied()).map(Some).collect(),
            picks,
            touched: 0,
            stood_in: 0,
        });
    }
    let share_of = |w: f32| -> f32 {
        if route_scale.is_finite() && route_scale > 0.0 { w / route_scale } else { w }
    };

    let mut stand: Vec<Option<(u32, f32)>> = vec![None; k];
    match prune.rule {
        PruneRule::Skip => {
            if let Some(limit) = max_loss {
                for j in 0..k {
                    if touched[j] && share_of(weights[j]) > limit {
                        touched[j] = false;
                    }
                }
            }
        }
        PruneRule::Router => {
            let mut candidates: Vec<u32> = (0..n as u32)
                .filter(|&expert| candidate_mask[expert as usize] != 0 && !ids.contains(&expert))
                .collect();
            candidates.sort_by(|&a, &b| {
                biased[b as usize].total_cmp(&biased[a as usize]).then(a.cmp(&b))
            });
            let mut rank = 0usize;
            for j in 0..k {
                if !touched[j] {
                    continue;
                }
                let Some(&expert) = candidates.get(rank) else {
                    // No present unpicked stand-in exists; keep the exact pick
                    // instead of silently dropping it.
                    touched[j] = false;
                    continue;
                };
                if let Some(limit) = max_loss {
                    let gap = (biased[ids[j] as usize] - biased[expert as usize]).max(0.0);
                    let loss = share_of(weights[j]) * gap;
                    if loss > limit {
                        // Keep both the exact pick and the candidate free for a
                        // weaker eligible pick later in the row.
                        touched[j] = false;
                        continue;
                    }
                }
                stand[j] = Some((expert, 1.0));
                rank += 1;
            }
        }
        PruneRule::Similar => {
            let table = near
                .ok_or_else(|| "expert pruning similar: no table of similar experts".to_owned())?;
            if layer >= table.key().layers as usize {
                return Err(format!(
                    "layer {layer} is beyond the table's {} layers",
                    table.key().layers
                ));
            }
            for j in 0..k {
                if !touched[j] {
                    continue;
                }
                let list = table.of(layer, ids[j] as usize);
                let mut found = None;
                for entry in list {
                    if closeness_code(entry.closeness) < closeness_code(prune.min_closeness) {
                        break;
                    }
                    if let Some(limit) = max_loss {
                        let loss = share_of(weights[j]) * (1.0 - entry.closeness).max(0.0);
                        if loss > limit {
                            break;
                        }
                    }
                    let expert = u32::from(entry.expert);
                    if expert as usize >= n || candidate_mask[expert as usize] == 0 {
                        continue;
                    }
                    let taken = (0..k).any(|other| {
                        ids[other] == expert
                            || stand[other].is_some_and(|(stand_in, _)| stand_in == expert)
                    });
                    if !taken {
                        found = Some((expert, entry.scale));
                        break;
                    }
                }
                match found {
                    Some(found) => stand[j] = Some(found),
                    None => touched[j] = false,
                }
            }
        }
    }

    let touched_count = touched.iter().filter(|&&t| t).count() as u64;
    if touched_count == 0 {
        // Every eligible pick was kept (no stand-in existed or every loss
        // exceeded `max_loss`): return the row bit-for-bit unchanged.
        return Ok(PrunedRow {
            computed: ids.iter().copied().zip(weights.iter().copied()).map(Some).collect(),
            picks,
            touched: 0,
            stood_in: 0,
        });
    }

    let mut computed: Vec<Option<(u32, f32)>> = vec![None; k];
    let mut score_of = vec![0.0f64; k];
    let mut sum_scores = 0.0f64;
    for (j, slot) in computed.iter_mut().enumerate() {
        if !touched[j] {
            let id = ids[j];
            *slot = Some((id, weights[j]));
            score_of[j] = f64::from(scores[id as usize]);
            sum_scores += score_of[j];
        } else if let Some((expert, scale)) = stand[j] {
            let weight = match prune.weights {
                PruneWeights::Keep => weights[j],
                PruneWeights::Scaled => weights[j] * scale,
                PruneWeights::Renormalise => 0.0,
            };
            *slot = Some((expert, weight));
            score_of[j] = f64::from(scores[expert as usize]);
            sum_scores += score_of[j];
        }
    }
    if prune.weights == PruneWeights::Renormalise {
        let denominator = sum_scores + 1e-20;
        for (j, slot) in computed.iter_mut().enumerate() {
            if let Some((_, weight)) = slot {
                *weight = (score_of[j] / denominator * f64::from(route_scale)) as f32;
            }
        }
    }
    let stood_in = (0..k).filter(|&j| touched[j] && stand[j].is_some()).count() as u64;
    Ok(PrunedRow { computed, picks, touched: touched_count, stood_in })
}

/// Compacts a [`PrunedRow`] into parallel `(ids, weights)` lists, summing any
/// duplicate computed expert while keeping first-seen order.
pub(crate) fn compact_pruned_row(row: &PrunedRow) -> (Vec<u32>, Vec<f32>) {
    let mut out_ids: Vec<u32> = Vec::with_capacity(row.computed.len());
    let mut out_weights: Vec<f32> = Vec::with_capacity(row.computed.len());
    for (expert, weight) in row.computed.iter().copied().flatten() {
        if let Some(index) = out_ids.iter().position(|&e| e == expert) {
            out_weights[index] += weight;
        } else {
            out_ids.push(expert);
            out_weights.push(weight);
        }
    }
    (out_ids, out_weights)
}

/// One verify row's raw router selection: `(ids, weights, scores, biased_scores)`.
pub(crate) type RawVerifyRow = (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Prunes a verify window's rows together with zero-regret preservation: any
/// SSD-only expert kept untouched by at least one row in the window (for
/// example because it ranked above `from_rank` or exceeded the loss/share
/// limit) is marked kept for every row in the window, avoiding wasted accuracy
/// on experts the chunk must already fetch from the SSD.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_verify_rows(
    prune: &Prune,
    policy: &PrunePolicy,
    mask: &[u8],
    near: Option<&ExpertNeighbours>,
    layer: usize,
    raw_rows: &[RawVerifyRow],
    route_scale: f32,
) -> Result<(Vec<PrunedRow>, u64, u64, u64), String> {
    let effective = policy.apply(prune, route_scale);
    let mut keep_mask = mask.to_vec();
    let mut pass1 = Vec::with_capacity(raw_rows.len());
    let mut any_forced = false;
    for (ids, weights, scores, biased) in raw_rows {
        let row = prune_row_with_masks(
            &effective,
            mask,
            mask,
            near,
            layer,
            ids,
            weights,
            scores,
            biased,
            route_scale,
            policy.max_loss,
        )?;
        for (j, slot) in row.computed.iter().enumerate() {
            if let Some((expert, _)) = *slot
                && expert == ids[j]
                && mask[expert as usize] == 0
                && keep_mask[expert as usize] == 0
            {
                keep_mask[expert as usize] = 1;
                any_forced = true;
            }
        }
        pass1.push(row);
    }
    let rows = if any_forced {
        let mut pass2 = Vec::with_capacity(raw_rows.len());
        for (ids, weights, scores, biased) in raw_rows {
            pass2.push(prune_row_with_masks(
                &effective,
                &keep_mask,
                mask,
                near,
                layer,
                ids,
                weights,
                scores,
                biased,
                route_scale,
                policy.max_loss,
            )?);
        }
        pass2
    } else {
        pass1
    };
    let mut picks = 0u64;
    let mut touched = 0u64;
    let mut stood_in = 0u64;
    for row in &rows {
        picks += row.picks;
        touched += row.touched;
        stood_in += row.stood_in;
    }
    Ok((rows, picks, touched, stood_in))
}

/// Whether batched prefill applies expert pruning when `--expert-prune` is set.
/// Enabled by default; set `ARES_DS4_PRUNE_PREFILL=0` to keep prefill exact.
pub(crate) fn prune_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ARES_DS4_PRUNE_PREFILL").as_deref() != Ok("0"))
}

/// Applies zero-regret expert pruning to a batched prefill chunk's [`BatchPicks`]
/// using the optional layer `router_logits` (`rows * n_experts`), `router_bias`
/// (`n_experts`), residency `mask`, and optional `near` table.
///
/// `router_logits` may be `None` when the effective rule is [`PruneRule::Skip`]
/// (including with [`PruneWeights::Renormalise`], since the router's weights
/// are already proportional to `sqrt(softplus(logit))`) or [`PruneRule::Similar`]
/// without `max_loss` or [`PruneWeights::Renormalise`].
///
/// Dropped picks are encoded as [`SKIPPED_EXPERT`] with weight `0.0`, which
/// `expertrows_plan.cuh` ignores and `BatchPicks::distinct` excludes from SSD
/// reads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_prefill_picks(
    prune: &Prune,
    policy: &PrunePolicy,
    mask: &[u8],
    near: Option<&ExpertNeighbours>,
    layer: usize,
    picks: &crate::deepseek41::runtime::experts::BatchPicks,
    router_logits: Option<&[f32]>,
    router_bias: &[f32],
    route_scale: f32,
) -> Result<(crate::deepseek41::runtime::experts::BatchPicks, u64, u64, u64), String> {
    let rows = picks.rows() as usize;
    let top_k = picks.top_k() as usize;
    let n_experts = mask.len();
    let effective = policy.apply(prune, route_scale);
    if router_logits.is_none()
        && (effective.rule == PruneRule::Router
            || policy.max_loss.is_some()
            || (effective.rule == PruneRule::Similar
                && effective.weights == PruneWeights::Renormalise))
    {
        return Err(
            "prefill prune: router logits are required for this pruning rule and policy".into()
        );
    }
    if let Some(logits) = router_logits
        && logits.len() != rows * n_experts
    {
        return Err(format!(
            "prefill prune: {} router logits for {rows} rows of {n_experts} experts",
            logits.len()
        ));
    }
    let mut raw_rows = Vec::with_capacity(rows);
    for r in 0..rows {
        let ids = picks.ids()[r * top_k..(r + 1) * top_k].to_vec();
        let weights = picks.weights()[r * top_k..(r + 1) * top_k].to_vec();
        let (scores, biased) = match router_logits {
            Some(logits) => {
                router_scores(&logits[r * n_experts..(r + 1) * n_experts], router_bias)?
            }
            None => {
                let mut scores = vec![0.0f32; n_experts];
                for (&id, &w) in ids.iter().zip(&weights) {
                    if (id as usize) < n_experts {
                        scores[id as usize] = w;
                    }
                }
                let biased = scores.clone();
                (scores, biased)
            }
        };
        raw_rows.push((ids, weights, scores, biased));
    }
    let (mut pruned_rows, mut stat_picks, mut touched, mut stood_in) =
        prune_verify_rows(prune, policy, mask, near, layer, &raw_rows, route_scale)?;
    if let Some(max_forced) = policy.prefill_max_rows
        && max_forced >= 1
        && rows >= 32
    {
        let mut ssd_rows: Vec<Vec<usize>> = vec![Vec::new(); n_experts];
        let mut keep_mask = mask.to_vec();
        for (r, row) in pruned_rows.iter().enumerate() {
            for (expert, _) in row.computed.iter().copied().flatten() {
                let e = expert as usize;
                if e < n_experts && mask[e] == 0 {
                    ssd_rows[e].push(r);
                    keep_mask[e] = 1;
                }
            }
        }
        let max_forced = max_forced as usize;
        let mut rare: Vec<(usize, usize)> = ssd_rows
            .iter()
            .enumerate()
            .filter_map(|(e, list)| {
                let count = list.len();
                (mask[e] == 0 && (1..=max_forced).contains(&count)).then_some((count, e))
            })
            .collect();
        rare.sort_unstable();
        if !rare.is_empty() {
            let mut any_committed = false;
            for (_, target) in rare {
                keep_mask[target] = 0;
                let mut replacements: Vec<(usize, PrunedRow)> =
                    Vec::with_capacity(ssd_rows[target].len());
                let mut all_ok = true;
                for &r in &ssd_rows[target] {
                    let (ids, weights, scores, biased) = &raw_rows[r];
                    let new_row = prune_row_with_masks(
                        &effective,
                        &keep_mask,
                        mask,
                        near,
                        layer,
                        ids,
                        weights,
                        scores,
                        biased,
                        route_scale,
                        policy.max_loss,
                    )?;
                    let ok = new_row
                        .computed
                        .iter()
                        .copied()
                        .flatten()
                        .all(|(expert, _)| keep_mask[expert as usize] != 0);
                    if !ok {
                        all_ok = false;
                        break;
                    }
                    replacements.push((r, new_row));
                }
                if all_ok {
                    for (r, new_row) in replacements {
                        pruned_rows[r] = new_row;
                    }
                    any_committed = true;
                } else {
                    keep_mask[target] = 1;
                }
            }
            if any_committed {
                stat_picks = 0;
                touched = 0;
                stood_in = 0;
                for row in &pruned_rows {
                    stat_picks += row.picks;
                    touched += row.touched;
                    stood_in += row.stood_in;
                }
            }
        }
    }
    let mut out_ids = vec![crate::deepseek41::runtime::experts::SKIPPED_EXPERT; rows * top_k];
    let mut out_weights = vec![0.0f32; rows * top_k];
    for (r, row) in pruned_rows.iter().enumerate() {
        let (ids, weights) = compact_pruned_row(row);
        for (j, (&id, &w)) in ids.iter().zip(&weights).enumerate().take(top_k) {
            out_ids[r * top_k + j] = id;
            out_weights[r * top_k + j] = w;
        }
    }
    let pruned = crate::deepseek41::runtime::experts::BatchPicks::from_pruned(
        picks.rows(),
        picks.top_k(),
        n_experts,
        out_ids,
        out_weights,
    )?;
    Ok((pruned, stat_picks, touched, stood_in))
}

#[cfg(test)]
fn put_u32(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
fn put_f32(buf: &mut [u8], at: usize, value: f32) {
    buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn word(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(buf[at..at + 4].try_into().expect("four bytes"))
}

/// Rewrites the groups and the header counts of a one-row route record,
/// keeping the router's `ids` and `weights` arrays untouched. `groups` must
/// be sorted by expert, without repeats, and no longer than `top_k`.
#[cfg(test)]
pub(crate) fn rewrite_record_groups(
    record: &mut [u8],
    top_k: u32,
    groups: &[(u32, f32)],
    slots: impl Fn(u32) -> Option<u32>,
) -> Result<(), String> {
    let cap = top_k as usize;
    let need = 16 + 8 * cap + 48 * cap;
    if record.len() < need {
        return Err(format!(
            "a route record of {} bytes is too small for {cap} picks ({need} bytes)",
            record.len()
        ));
    }
    if groups.len() > cap {
        return Err(format!("{} computed experts for {cap} picks", groups.len()));
    }
    for pair in groups.windows(2) {
        if pair[0].0 >= pair[1].0 {
            return Err(format!(
                "route groups are not strictly ascending: {} then {}",
                pair[0].0, pair[1].0
            ));
        }
    }
    for &(expert, weight) in groups {
        if !weight.is_finite() {
            return Err(format!("group {expert} has a non-finite weight {weight}"));
        }
    }
    let base = 16 + 8 * cap;
    let mut missing = 0u32;
    for g in 0..cap {
        let at = base + g * 48;
        record[at..at + 48].fill(0);
        if let Some(&(expert, weight)) = groups.get(g) {
            let slot = slots(expert).and_then(|s| i32::try_from(s).ok()).unwrap_or(-1);
            if slot < 0 {
                missing += 1;
            }
            put_u32(record, at, expert);
            put_u32(record, at + 4, slot as u32);
            put_u32(record, at + 8, 1);
            put_u32(record, at + 12, g as u32);
            put_f32(record, at + 16, weight);
        }
    }
    put_u32(record, 4, groups.len() as u32);
    put_u32(record, 8, missing);
    Ok(())
}

/// The groups of computed experts of one row, sorted by expert, from the
/// per-rank results of [`prune_row`]. Duplicate computed experts are
/// rejected.
#[cfg(test)]
pub(crate) fn groups_of_row(row: &PrunedRow) -> Result<Vec<(u32, f32)>, String> {
    let mut groups: Vec<(u32, f32)> = row.computed.iter().flatten().copied().collect();
    groups.sort_by_key(|&(expert, _)| expert);
    for pair in groups.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(format!("computed expert {} appears twice", pair[0].0));
        }
    }
    Ok(groups)
}

fn write_f32s(out: &mut impl Write, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    out.write_all(&bytes).map_err(|e| format!("writing calibration: {e}"))
}

fn write_u32s(out: &mut impl Write, values: &[u32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    out.write_all(&bytes).map_err(|e| format!("writing calibration: {e}"))
}

/// Writes a calibration file: the model's activations in front of every
/// layer's experts and the router's picks and weights, one row at a time.
///
/// Layout, little endian:
/// ```text
/// "ARESDS4C"  format u32  layers u32  n_embd u32  experts u32  top_k u32  rows u32
/// per row, per layer: input f32[n_embd], ids u32[top_k], weights f32[top_k]
/// ```
pub struct CalibrationWriter {
    out: BufWriter<std::fs::File>,
    path: PathBuf,
    n_layer: usize,
    n_embd: usize,
    n_experts: usize,
    top_k: usize,
    rows: u32,
}

impl std::fmt::Debug for CalibrationWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CalibrationWriter")
            .field("path", &self.path)
            .field("layers", &self.n_layer)
            .field("rows", &self.rows)
            .finish()
    }
}

impl CalibrationWriter {
    /// Creates the calibration file for `config`.
    pub fn create(path: &Path, config: &Config) -> Result<Self, String> {
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut out = BufWriter::new(file);
        out.write_all(CALIBRATION_MAGIC).map_err(|e| e.to_string())?;
        for word in [
            CALIBRATION_FORMAT,
            config.n_layer as u32,
            config.n_embd as u32,
            config.experts.count as u32,
            config.experts.used as u32,
            0u32,
        ] {
            out.write_all(&word.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(Self {
            out,
            path: path.to_owned(),
            n_layer: config.n_layer,
            n_embd: config.n_embd,
            n_experts: config.experts.count,
            top_k: config.experts.used,
            rows: 0,
        })
    }

    /// Rows written so far.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Writes one row's per-layer captures, in layer order.
    pub fn write_row(&mut self, captures: &[LayerCapture]) -> Result<(), String> {
        if captures.len() != self.n_layer {
            return Err(format!(
                "a row has {} captured layers, the model has {}",
                captures.len(),
                self.n_layer
            ));
        }
        for (layer, capture) in captures.iter().enumerate() {
            if capture.layer != layer {
                return Err(format!(
                    "captured layer {} is at position {layer} of the row",
                    capture.layer
                ));
            }
            if capture.input.len() != self.n_embd {
                return Err(format!(
                    "layer {layer}: capture input has {} values, expected {}",
                    capture.input.len(),
                    self.n_embd
                ));
            }
            if capture.ids.len() != self.top_k || capture.weights.len() != self.top_k {
                return Err(format!(
                    "layer {layer}: capture has {} ids and {} weights for {} picks",
                    capture.ids.len(),
                    capture.weights.len(),
                    self.top_k
                ));
            }
            if let Some(&id) = capture.ids.iter().find(|&&id| id as usize >= self.n_experts) {
                return Err(format!(
                    "layer {layer}: a pick names expert {id} of {}",
                    self.n_experts
                ));
            }
            if capture.weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
                return Err(format!("layer {layer}: a router weight is negative or not finite"));
            }
            write_f32s(&mut self.out, &capture.input)?;
            write_u32s(&mut self.out, &capture.ids)?;
            write_f32s(&mut self.out, &capture.weights)?;
        }
        self.rows = self
            .rows
            .checked_add(1)
            .ok_or_else(|| "calibration row count overflows u32".to_owned())?;
        Ok(())
    }

    /// Flushes the file and writes the final row count into its header.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        self.out.flush().map_err(|e| format!("writing calibration: {e}"))?;
        drop(self.out);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&self.path)
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        file.seek(std::io::SeekFrom::Start(28)).map_err(|e| e.to_string())?;
        file.write_all(&self.rows.to_le_bytes()).map_err(|e| e.to_string())?;
        Ok(self.path)
    }
}

/// A calibration read back for the layers needed by [`compute_near`].
#[derive(Clone, Debug)]
pub struct Calibration {
    /// Layers of the model.
    pub n_layer: usize,
    /// Width of an activation row.
    pub n_embd: usize,
    /// Experts of a layer.
    pub n_experts: usize,
    /// Picks of a row.
    pub top_k: usize,
    /// Calibrated rows.
    pub rows: usize,
    /// Per layer: `rows * n_embd` activation values.
    inputs: Vec<Vec<f32>>,
    /// Per layer: `rows * top_k` picked experts.
    ids: Vec<Vec<u32>>,
    /// Per layer: `rows * top_k` router weights.
    weights: Vec<Vec<f32>>,
    /// Layers actually loaded.
    loaded: Vec<bool>,
}

impl Calibration {
    /// Reads `path` and keeps the layers in `layers`; the header must match
    /// `config` and the file must have exactly the length its header names.
    pub fn read(path: &Path, config: &Config, layers: Range<usize>) -> Result<Self, String> {
        if layers.start >= layers.end || layers.end > config.n_layer {
            return Err(format!(
                "calibration layers {}..{} do not fit the model's {} layers",
                layers.start, layers.end, config.n_layer
            ));
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .read_to_end(&mut bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() < CALIBRATION_HEADER || &bytes[..8] != CALIBRATION_MAGIC {
            return Err(format!("{} is no deepseek41 calibration", path.display()));
        }
        let u32_at = |at: usize| word(&bytes, at) as usize;
        let format = u32_at(8);
        if format != CALIBRATION_FORMAT as usize {
            return Err(format!(
                "{} is calibration format {format}, this build reads {CALIBRATION_FORMAT}",
                path.display()
            ));
        }
        let (n_layer, n_embd, n_experts, top_k, rows) =
            (u32_at(12), u32_at(16), u32_at(20), u32_at(24), u32_at(28));
        if (n_layer, n_embd, n_experts, top_k)
            != (config.n_layer, config.n_embd, config.experts.count, config.experts.used)
        {
            return Err(format!(
                "{} is a calibration of {n_layer} layers, width {n_embd}, {n_experts} experts, \
                 top-{top_k}; expected {} layers, width {}, {} experts, top-{}",
                path.display(),
                config.n_layer,
                config.n_embd,
                config.experts.count,
                config.experts.used
            ));
        }
        if rows == 0 {
            return Err(format!("{} has no calibrated rows", path.display()));
        }
        let record = (n_embd + 2 * top_k) * 4;
        let expected = CALIBRATION_HEADER
            .checked_add(
                rows.checked_mul(n_layer)
                    .and_then(|v| v.checked_mul(record))
                    .ok_or_else(|| format!("{}: calibration size overflows", path.display()))?,
            )
            .ok_or_else(|| format!("{}: calibration size overflows", path.display()))?;
        if bytes.len() != expected {
            return Err(format!(
                "{} has {} bytes, its header names {expected}",
                path.display(),
                bytes.len()
            ));
        }
        let mut inputs = vec![Vec::new(); n_layer];
        let mut ids = vec![Vec::new(); n_layer];
        let mut weights = vec![Vec::new(); n_layer];
        let mut loaded = vec![false; n_layer];
        for layer in layers.clone() {
            inputs[layer].reserve(rows * n_embd);
            ids[layer].reserve(rows * top_k);
            weights[layer].reserve(rows * top_k);
            loaded[layer] = true;
        }
        let read_f32 = |at: usize, n: usize, out: &mut Vec<f32>| {
            for i in 0..n {
                out.push(f32::from_le_bytes(
                    bytes[at + 4 * i..at + 4 * i + 4].try_into().expect("four bytes"),
                ));
            }
        };
        for row in 0..rows {
            for layer in layers.clone() {
                let at = CALIBRATION_HEADER + (row * n_layer + layer) * record;
                let input_at = at;
                read_f32(input_at, n_embd, &mut inputs[layer]);
                let ids_at = input_at + n_embd * 4;
                for j in 0..top_k {
                    let id = word(&bytes, ids_at + 4 * j);
                    if id >= n_experts as u32 {
                        return Err(format!(
                            "{}: row {row} layer {layer}: pick {j} names expert {id} of \
                             {n_experts}",
                            path.display()
                        ));
                    }
                    ids[layer].push(id);
                }
                let weights_at = ids_at + top_k * 4;
                read_f32(weights_at, top_k, &mut weights[layer]);
                if weights[layer][weights[layer].len() - top_k..]
                    .iter()
                    .any(|&w| !w.is_finite() || w < 0.0)
                {
                    return Err(format!(
                        "{}: row {row} layer {layer}: a router weight is negative or not finite",
                        path.display()
                    ));
                }
            }
        }
        Ok(Self { n_layer, n_embd, n_experts, top_k, rows, inputs, ids, weights, loaded })
    }

    /// The activation of `row` into `layer`'s experts.
    pub fn input(&self, layer: usize, row: usize) -> &[f32] {
        let at = row * self.n_embd;
        &self.inputs[layer][at..at + self.n_embd]
    }

    /// The router's picks of `row` at `layer`.
    pub fn ids(&self, layer: usize, row: usize) -> &[u32] {
        let at = row * self.top_k;
        &self.ids[layer][at..at + self.top_k]
    }

    /// The router's weights of `row` at `layer`.
    pub fn weights(&self, layer: usize, row: usize) -> &[f32] {
        let at = row * self.top_k;
        &self.weights[layer][at..at + self.top_k]
    }

    fn is_loaded(&self, layer: usize) -> bool {
        self.loaded.get(layer).copied().unwrap_or(false)
    }
}

/// What [`compute_near`] measures: entries kept per expert, candidate experts,
/// rows per expert and the layers to fill.
#[derive(Clone, Debug)]
pub struct NearOptions {
    pub count: usize,
    pub candidates: usize,
    pub rows: usize,
    pub threads: usize,
    pub layers: Range<usize>,
}

impl Default for NearOptions {
    fn default() -> Self {
        Self {
            count: DEFAULT_COUNT,
            candidates: DEFAULT_CANDIDATES,
            rows: DEFAULT_ROWS,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            layers: 0..0,
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (ab, aa, bb) = (dot(a, b), dot(a, a), dot(b, b));
    if aa <= 0.0 || bb <= 0.0 { 0.0 } else { ab / (aa * bb).sqrt() }
}

/// The squared cosine of two experts' outputs on the pick's rows, weighted
/// by the pick's weight squared, and the least-squares scale.
fn closeness(fx: &[f32], fy: &[f32], w2: &[f64], n: usize) -> (f64, f64) {
    let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
    for (b, weight) in w2.iter().enumerate() {
        let x = &fx[b * n..(b + 1) * n];
        let y = &fy[b * n..(b + 1) * n];
        xy += weight * dot(x, y);
        xx += weight * dot(x, x);
        yy += weight * dot(y, y);
    }
    if xx <= 0.0 || yy <= 0.0 || xy <= 0.0 {
        return (0.0, 1.0);
    }
    (xy * xy / (xx * yy), xy / yy)
}

/// Runs `f(i)` for `i` in `0..n` on `threads` threads, results in order.
fn parallel<T: Send>(
    n: usize,
    threads: usize,
    f: impl Fn(usize) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<T, String>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let r = f(i);
                    *results[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
                }
            });
        }
    });
    results
        .into_iter()
        .map(|m| match m.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(v) => v,
            None => Err("a task did not run".into()),
        })
        .collect()
}

fn top(scores: &[f64], n: usize, skip: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| i != skip).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(n);
    order
}

/// The output rows of `expert` on the activation rows `xs` (row-major,
/// `n_rows * n_embd`) with the layer's SwiGLU clamps, as the reference
/// computes them.
fn expert_output(
    threads: usize,
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    expert: usize,
    xs: &[f32],
    n_rows: usize,
) -> Result<Vec<f32>, String> {
    let n = config.n_embd;
    let ff = config.experts.ff;
    if xs.len() != n_rows * n {
        return Err(format!(
            "expert {expert} of layer {layer}: {} activation values for {n_rows} rows of {n}",
            xs.len()
        ));
    }
    let lw = &weights.layers[layer];
    let limit = config.swiglu_clamp_exp[layer];
    let mut gate = matmul(threads, &lw.gate_exps.expert(expert), xs, n_rows);
    for value in &mut gate {
        if *value > limit {
            *value = limit;
        }
    }
    let mut up = matmul(threads, &lw.up_exps.expert(expert), xs, n_rows);
    for value in &mut up {
        if *value > limit {
            *value = limit;
        } else if *value < -limit {
            *value = -limit;
        }
    }
    let mut hidden = vec![0.0f32; n_rows * ff];
    for i in 0..hidden.len() {
        hidden[i] = (silu(f64::from(gate[i])) as f32) * up[i];
    }
    Ok(matmul(threads, &lw.down_exps.expert(expert), &hidden, n_rows))
}

fn gather_rows(cal: &Calibration, layer: usize, rows: &[usize]) -> Vec<f32> {
    let n = cal.n_embd;
    let mut out = Vec::with_capacity(rows.len() * n);
    for &row in rows {
        out.extend_from_slice(cal.input(layer, row));
    }
    out
}

/// For every expert of `layer` the rows it is measured on (those the router
/// picked it for, largest weight first, then rows with its largest biased
/// score) and the squared weight of each.
fn own_rows(
    cal: &Calibration,
    layer: usize,
    biased: &[Vec<f32>],
    scores: &[Vec<f32>],
    cap: usize,
) -> Vec<(Vec<usize>, Vec<f64>)> {
    let n_experts = cal.n_experts;
    let k = cal.top_k;
    let mut picked: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    for row in 0..cal.rows {
        for j in 0..k {
            let ids = cal.ids(layer, row);
            let weights = cal.weights(layer, row);
            picked[ids[j] as usize].push((row, weights[j]));
        }
    }
    (0..n_experts)
        .map(|expert| {
            let mut rows = picked[expert].clone();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            rows.truncate(cap);
            let least = cap.clamp(1, 4);
            if rows.len() < least {
                let mut by_score: Vec<usize> = (0..cal.rows).collect();
                by_score.sort_by(|&a, &b| {
                    biased[b][expert].total_cmp(&biased[a][expert]).then(a.cmp(&b))
                });
                for row in by_score {
                    if rows.len() >= least {
                        break;
                    }
                    if rows.iter().all(|r| r.0 != row) {
                        let total: f64 = scores[row].iter().map(|&v| f64::from(v)).sum();
                        let weight = (f64::from(scores[row][expert]) / total.max(1e-20)) as f32;
                        rows.push((row, weight));
                    }
                }
            }
            let w2 = rows.iter().map(|r| f64::from(r.1) * f64::from(r.1)).collect();
            (rows.into_iter().map(|r| r.0).collect(), w2)
        })
        .collect()
}

/// Measures the table of similar experts for `config`/`weights` from
/// `calibration` and writes it under `out` with `key`, layer by layer. An
/// existing table of the same shape in `out` is resumed.
pub fn compute_near(
    config: &Config,
    weights: &Weights<'_>,
    calibration: &Calibration,
    key: ProfileKey,
    out: &Path,
    options: &NearOptions,
    mut log: impl FnMut(&str),
) -> Result<ExpertNeighbours, String> {
    let n_experts = config.experts.count;
    let n = config.n_embd;
    if options.count == 0 || options.count > n_experts {
        return Err(format!("--count {} is outside 1..={n_experts}", options.count));
    }
    if options.candidates == 0 {
        return Err("--candidates must be at least 1".into());
    }
    if options.rows == 0 {
        return Err("--rows must be at least 1".into());
    }
    if options.layers.start >= options.layers.end || options.layers.end > config.n_layer {
        return Err(format!(
            "--layers {}..{} do not fit the model's {} layers",
            options.layers.start, options.layers.end, config.n_layer
        ));
    }
    if calibration.n_layer != config.n_layer
        || calibration.n_embd != config.n_embd
        || calibration.n_experts != config.experts.count
        || calibration.top_k != config.experts.used
    {
        return Err("the calibration does not match the model's geometry".into());
    }
    for layer in options.layers.clone() {
        if !calibration.is_loaded(layer) {
            return Err(format!("the calibration was not read for layer {layer}"));
        }
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut table = match ExpertNeighbours::read(out, &key) {
        Ok(Some(table)) if table.count() == options.count => table,
        _ => ExpertNeighbours::new(key, options.count),
    };
    let threads = options.threads.max(1);
    log(&format!(
        "{} rows of calibration, layers {}..{}, {} candidates and {} rows per expert, {} threads",
        calibration.rows,
        options.layers.start,
        options.layers.end,
        options.candidates,
        options.rows,
        threads
    ));
    for layer in options.layers.clone() {
        let begun = Instant::now();
        let lw = &weights.layers[layer];
        let rows = calibration.rows;
        let mut xs = Vec::with_capacity(rows * n);
        for row in 0..rows {
            xs.extend_from_slice(calibration.input(layer, row));
        }
        let logits = matmul(threads, &lw.router, &xs, rows);
        if logits.len() != rows * n_experts {
            return Err(format!(
                "layer {layer}: router produced {} logits for {rows} rows of {n_experts}",
                logits.len()
            ));
        }
        let mut scores: Vec<Vec<f32>> = Vec::with_capacity(rows);
        let mut biased: Vec<Vec<f32>> = Vec::with_capacity(rows);
        for row in 0..rows {
            let (s, b) =
                router_scores(&logits[row * n_experts..(row + 1) * n_experts], &lw.router_bias)?;
            scores.push(s);
            biased.push(b);
        }
        let own = own_rows(calibration, layer, &biased, &scores, options.rows);

        let probe_count = 16usize.min(rows);
        let probe: Vec<usize> = (0..probe_count).map(|i| i * rows / probe_count).collect();
        let probe_xs = gather_rows(calibration, layer, &probe);
        let probe_out = parallel(n_experts, threads, |expert| {
            expert_output(1, config, weights, layer, expert, &probe_xs, probe.len())
        })?;
        let probe_cos = |x: usize, y: usize| cosine(&probe_out[x], &probe_out[y]);
        let mut router_rows = vec![Vec::new(); n_experts];
        for (expert, row) in router_rows.iter_mut().enumerate() {
            row.resize(n, 0.0);
            lw.router.decode_row(expert, row);
        }
        let router_cos = |x: usize, y: usize| cosine(&router_rows[x], &router_rows[y]);

        let lists = parallel(n_experts, threads, |x| {
            let by_probe: Vec<f64> = (0..n_experts).map(|y| probe_cos(x, y)).collect();
            let by_router: Vec<f64> = (0..n_experts).map(|y| router_cos(x, y)).collect();
            let mut candidates = top(&by_probe, options.candidates, x);
            for y in top(&by_router, options.candidates / 3, x) {
                if !candidates.contains(&y) {
                    candidates.push(y);
                }
            }
            let (rows, w2) = &own[x];
            let xs = gather_rows(calibration, layer, rows);
            let fx = expert_output(1, config, weights, layer, x, &xs, rows.len())?;
            let mut scored = Vec::with_capacity(candidates.len());
            for y in candidates {
                let fy = expert_output(1, config, weights, layer, y, &xs, rows.len())?;
                let (close, scale) = closeness(&fx, &fy, w2, n);
                scored.push((y, close, scale));
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            Ok(scored)
        })?;
        let mut nearest = Vec::with_capacity(n_experts);
        for (x, scored) in lists.iter().enumerate() {
            for (slot, (y, close, scale)) in table.of_mut(layer, x).iter_mut().zip(scored) {
                *slot = Near { expert: *y as u16, closeness: *close as f32, scale: *scale as f32 };
            }
            nearest.push(scored.first().map_or(0.0, |s| s.1));
        }
        table.write(out).map_err(|e| format!("{}: {e}", out.display()))?;
        nearest.sort_by(f64::total_cmp);
        let at = |p: f64| nearest[((nearest.len() - 1) as f64 * p) as usize];
        log(&format!(
            "layer {layer}: {:.1} s; closeness of the nearest: median {:.3}, 10 % {:.3}, \
             90 % {:.3}, max {:.3}",
            begun.elapsed().as_secs_f64(),
            at(0.5),
            at(0.1),
            at(0.9),
            at(1.0)
        ));
    }
    Ok(table)
}

/// Builds a table of similar experts from the cosine similarity of each
/// layer's router weight rows alone (no calibration file needed; processes one
/// layer at a time with minimal RAM). Writes the table atomically under `out`
/// with `key`.
pub fn compute_near_from_router(
    config: &Config,
    weights: &Weights<'_>,
    key: ProfileKey,
    out: &Path,
    count: usize,
    threads: usize,
) -> Result<ExpertNeighbours, String> {
    let n_experts = config.experts.count;
    let n = config.n_embd;
    if count == 0 || count >= n_experts {
        return Err(format!("near count {count} is outside 1..{n_experts}"));
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut table = ExpertNeighbours::new(key, count);
    let threads = threads.max(1);
    for (layer, lw) in weights.layers.iter().enumerate().take(config.n_layer) {
        let mut router_rows = vec![vec![0.0f32; n]; n_experts];
        let mut norms = vec![0.0f64; n_experts];
        for (expert, row) in router_rows.iter_mut().enumerate() {
            lw.router.decode_row(expert, row);
            norms[expert] = dot(row, row).sqrt();
        }
        let lists = parallel(n_experts, threads, |x| {
            let nx = norms[x];
            let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n_experts - 1);
            for y in 0..n_experts {
                if y == x {
                    continue;
                }
                let ny = norms[y];
                let c = if nx > 0.0 && ny > 0.0 {
                    dot(&router_rows[x], &router_rows[y]) / (nx * ny)
                } else {
                    0.0
                };
                scored.push((y, c));
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(count);
            Ok(scored
                .into_iter()
                .map(|(y, c)| Near {
                    expert: y as u16,
                    closeness: c.clamp(0.0, 1.0) as f32,
                    scale: 1.0,
                })
                .collect::<Vec<_>>())
        })?;
        for (expert, list) in lists.into_iter().enumerate() {
            table.of_mut(layer, expert).copy_from_slice(&list);
        }
    }
    table.write(out).map_err(|e| format!("writing near table: {e}"))?;
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::small_config;
    use std::sync::Arc;

    fn setup(_config: &Config, prune: Prune, near: Option<ExpertNeighbours>) -> PruneSetup {
        PruneSetup { prune, near: near.map(Arc::new) }
    }

    fn key(config: &Config) -> ProfileKey {
        ProfileKey::new(
            b"deepseek41 prune test",
            config.n_layer as u32,
            config.experts.count as u32,
        )
    }

    fn sample_table(config: &Config, count: usize) -> ExpertNeighbours {
        let mut table = ExpertNeighbours::new(key(config), count);
        for layer in 0..config.n_layer {
            for expert in 0..config.experts.count {
                for (i, near) in table.of_mut(layer, expert).iter_mut().enumerate() {
                    let other = (expert + i + 1) % config.experts.count;
                    *near = Near {
                        expert: other as u16,
                        closeness: 0.9 - 0.1 * i as f32,
                        scale: 1.0 + 0.05 * i as f32,
                    };
                }
            }
        }
        table
    }

    #[test]
    fn setup_validation_checks_rank_table_shape_and_entries() {
        let config = small_config(4, false);
        let used = config.experts.used;
        let skip = Prune::new(PruneRule::Skip, 0);
        validate_setup(&config, &setup(&config, skip, None)).unwrap();
        let bad_rank = Prune::new(PruneRule::Skip, used as u32);
        let error = validate_setup(&config, &setup(&config, bad_rank, None)).unwrap_err();
        assert!(error.contains("rank"), "{error}");
        let similar = Prune::new(PruneRule::Similar, 0);
        let error = validate_setup(&config, &setup(&config, similar, None)).unwrap_err();
        assert!(error.contains("needs the table"), "{error}");
        validate_setup(&config, &setup(&config, similar, Some(sample_table(&config, 2)))).unwrap();
        let other = ExpertNeighbours::new(
            ProfileKey::new(b"other", config.n_layer as u32 + 1, config.experts.count as u32),
            2,
        );
        let error = validate_setup(&config, &setup(&config, similar, Some(other))).unwrap_err();
        assert!(error.contains("layers"), "{error}");
        let empty = ExpertNeighbours::new(key(&config), 0);
        let error = validate_setup(&config, &setup(&config, similar, Some(empty))).unwrap_err();
        assert!(error.contains("no entries"), "{error}");
        let mut table = sample_table(&config, 2);
        table.of_mut(0, 0)[0].expert = 99;
        let error = validate_setup(&config, &setup(&config, similar, Some(table))).unwrap_err();
        assert!(error.contains("names expert 99"), "{error}");
        let mut table = sample_table(&config, 2);
        table.of_mut(0, 0)[0].closeness = 1.5;
        let error = validate_setup(&config, &setup(&config, similar, Some(table))).unwrap_err();
        assert!(error.contains("closeness"), "{error}");
        let mut table = sample_table(&config, 2);
        table.of_mut(0, 0)[0].scale = f32::NAN;
        let error = validate_setup(&config, &setup(&config, similar, Some(table))).unwrap_err();
        assert!(error.contains("scale"), "{error}");
        let mut bad = skip;
        bad.min_closeness = f32::NAN;
        let error = validate_setup(&config, &setup(&config, bad, None)).unwrap_err();
        assert!(error.contains("min_closeness"), "{error}");
    }

    #[test]
    fn router_scores_follow_sqrt_softplus_and_bias() {
        let (scores, biased) = router_scores(&[0.0, 10.0], &[0.0, -1.0]).unwrap();
        assert!((scores[0] - softplus(0.0).sqrt() as f32).abs() < 1e-6);
        assert!((biased[1] - (scores[1] - 1.0)).abs() < 1e-6);
        assert!(router_scores(&[0.0], &[]).is_err());
    }

    #[test]
    fn skip_leaves_out_only_the_touched_picks() {
        let prune = Prune::new(PruneRule::Skip, 1);
        let mask = [1u8, 1, 0, 0];
        let row = prune_row(
            &prune,
            &mask,
            None,
            0,
            &[0, 2],
            &[0.6, 0.4],
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 2.0, 3.0, 4.0],
            1.5,
        )
        .unwrap();
        assert_eq!(row.computed, vec![Some((0, 0.6)), None]);
        assert_eq!((row.picks, row.touched, row.stood_in), (2, 1, 0));
    }

    #[test]
    fn a_row_without_touched_picks_is_returned_unchanged() {
        let prune = Prune::new(PruneRule::Skip, 0);
        let mask = [1u8; 4];
        let row = prune_row(
            &prune,
            &mask,
            None,
            0,
            &[0, 2],
            &[0.6, 0.4],
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 2.0, 3.0, 4.0],
            1.5,
        )
        .unwrap();
        assert_eq!(row.computed, vec![Some((0, 0.6)), Some((2, 0.4))]);
        assert_eq!(row.touched, 0);
    }

    #[test]
    fn router_rule_stands_in_the_best_present_unpicked_expert() {
        let mut prune = Prune::new(PruneRule::Router, 0);
        prune.weights = PruneWeights::Keep;
        let mask = [0u8, 1, 1, 0];
        let ids = [0u32, 2];
        let weights = [0.6f32, 0.4];
        let scores = [1.0f32, 2.0, 3.0, 4.0];
        let biased = [1.0f32, 2.0, 10.0, 4.0];
        let row = prune_row(&prune, &mask, None, 0, &ids, &weights, &scores, &biased, 1.5).unwrap();
        assert_eq!(row.computed, vec![Some((1, 0.6)), Some((2, 0.4))]);
        assert_eq!((row.touched, row.stood_in), (1, 1));
        // Renormalise uses the computed experts' normalized scores times the scale.
        let mut renorm = Prune::new(PruneRule::Router, 0);
        renorm.weights = PruneWeights::Renormalise;
        let row =
            prune_row(&renorm, &mask, None, 0, &ids, &weights, &scores, &biased, 1.5).unwrap();
        let sum = 2.0 + 3.0;
        let ids: Vec<_> = row.computed.iter().map(|pick| pick.map(|(id, _)| id)).collect();
        assert_eq!(ids, vec![Some(1), Some(2)]);
        let weights: Vec<_> = row.computed.iter().map(|pick| pick.unwrap().1).collect();
        assert!((weights[0] - 2.0 / sum * 1.5).abs() < 1e-6);
        assert!((weights[1] - 3.0 / sum * 1.5).abs() < 1e-6);
    }

    #[test]
    fn similar_rule_uses_closeness_taken_picks_and_threshold() {
        let config = small_config(4, false);
        let table = sample_table(&config, 3);
        let prune = Prune::new(PruneRule::Similar, 0);
        let mask = [0u8, 1, 1, 0];
        let ids = [0u32, 2];
        let weights = [0.6f32, 0.4];
        let scores = [1.0f32, 2.0, 3.0, 4.0];
        let biased = [1.0f32, 2.0, 3.0, 4.0];
        let row = prune_row(&prune, &mask, Some(&table), 0, &ids, &weights, &scores, &biased, 1.5)
            .unwrap();
        // Expert 0's nearest is 1 (closeness 0.9, present and not picked).
        assert_eq!(row.computed, vec![Some((1, 0.6)), Some((2, 0.4))]);
        assert_eq!((row.touched, row.stood_in), (1, 1));
        // Below min_closeness the pick stays.
        let mut strict = Prune::new(PruneRule::Similar, 0);
        strict.min_closeness = 0.95;
        let row = prune_row(&strict, &mask, Some(&table), 0, &ids, &weights, &scores, &biased, 1.5)
            .unwrap();
        assert_eq!(row.computed, vec![Some((0, 0.6)), Some((2, 0.4))]);
        assert_eq!(row.touched, 0);
        // A stand-in already taken by an earlier pick is skipped for the next one.
        let mut two = Prune::new(PruneRule::Similar, 0);
        two.min_closeness = 0.0;
        let mask2 = [0u8, 0, 1, 1];
        let row =
            prune_row(&two, &mask2, Some(&table), 0, &[0, 1], &[0.6, 0.4], &scores, &biased, 1.5)
                .unwrap();
        // Expert 0's list is 1 (picked), 2 (present, free): stands in 2.
        assert_eq!(row.computed[0], Some((2, 0.6)));
        // Expert 1's list is 2 (taken as a pick or stand-in), 3 (present, free).
        assert_eq!(row.computed[1], Some((3, 0.4)));
    }

    #[test]
    fn rewrite_record_keeps_router_picks_and_writes_sorted_groups() {
        let top_k = 2u32;
        let cap = top_k as usize;
        let mut record = vec![0u8; 16 + 8 * cap + 48 * cap];
        put_u32(&mut record, 0, 7);
        put_u32(&mut record, 12, cap as u32);
        put_u32(&mut record, 16, 0);
        put_u32(&mut record, 20, 2);
        put_f32(&mut record, 24, 0.6);
        put_f32(&mut record, 28, 0.4);
        rewrite_record_groups(&mut record, top_k, &[(1, 0.6), (3, 0.4)], |e| (e == 1).then_some(5))
            .unwrap();
        let view = ares_gpu::RouteRecord::parse(&record, top_k, 1).unwrap();
        assert_eq!(view.token(), 7);
        assert_eq!(view.ids(0).collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(view.weights(0).collect::<Vec<_>>(), vec![0.6, 0.4]);
        assert_eq!(view.n_groups(), 2);
        assert_eq!(view.n_missing(), 1);
        let groups: Vec<_> = view.groups().collect();
        assert_eq!(groups[0].expert, 1);
        assert_eq!(groups[0].slot, Some(5));
        assert_eq!(groups[0].rows, 1);
        assert_eq!(groups[0].weight[0], 0.6);
        assert_eq!(groups[1].expert, 3);
        assert_eq!(groups[1].slot, None);
        assert_eq!(groups[1].weight[0], 0.4);
        let mut bad = record.clone();
        assert!(rewrite_record_groups(&mut bad, top_k, &[(3, 0.4), (1, 0.6)], |_| None).is_err());
        let row = PrunedRow {
            computed: vec![Some((3, 0.4)), Some((1, 0.6))],
            picks: 2,
            touched: 0,
            stood_in: 0,
        };
        assert_eq!(groups_of_row(&row).unwrap(), vec![(1, 0.6), (3, 0.4)]);
    }

    #[test]
    fn calibration_roundtrips_and_validates_its_header() {
        let config = small_config(4, false);
        let dir = std::env::temp_dir().join(format!("ares-ds4-cal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cal.bin");
        let mut writer = CalibrationWriter::create(&path, &config).unwrap();
        for row in 0..2 {
            let captures: Vec<LayerCapture> = (0..config.n_layer)
                .map(|layer| LayerCapture {
                    layer,
                    input: vec![layer as f32 + row as f32; config.n_embd],
                    ids: vec![0, 1],
                    weights: vec![0.6, 0.4],
                })
                .collect();
            writer.write_row(&captures).unwrap();
        }
        assert_eq!(writer.rows(), 2);
        writer.finish().unwrap();
        let cal = Calibration::read(&path, &config, 1..3).unwrap();
        assert_eq!((cal.n_layer, cal.n_embd, cal.rows), (4, config.n_embd, 2));
        assert_eq!(cal.input(1, 1)[0], 2.0);
        assert_eq!(cal.ids(2, 0), &[0, 1]);
        assert_eq!(cal.weights(2, 1), &[0.6, 0.4]);
        // A truncated file is refused with its path.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.pop();
        let cut = dir.join("cut.bin");
        std::fs::write(&cut, bytes).unwrap();
        let error = Calibration::read(&cut, &config, 0..4).unwrap_err();
        assert!(error.contains("has"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reference_capture_returns_layer_inputs_and_router_picks() {
        use crate::deepseek41::{Reference, SequenceState};
        let gguf = crate::deepseek41::runtime::test_support::small_gguf(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let reference = Reference::new(&config, &weights).threads(1);
        let mut state = SequenceState::new(&config);
        let captures = reference.capture(&mut state, &[0, 1]).unwrap();
        assert_eq!(state.position(), 2);
        assert_eq!(captures.len(), 2);
        for row in &captures {
            assert_eq!(row.len(), config.n_layer);
            for (layer, capture) in row.iter().enumerate() {
                assert_eq!(capture.layer, layer);
                assert_eq!(capture.input.len(), config.n_embd);
                assert_eq!(capture.ids.len(), config.experts.used);
                assert_eq!(capture.weights.len(), config.experts.used);
                assert!(capture.ids.iter().all(|&id| (id as usize) < config.experts.count));
                assert!(capture.weights.iter().all(|&w| w.is_finite() && w >= 0.0));
            }
        }
        // An empty window and an out-of-range token are refused like forward.
        assert!(reference.capture(&mut state, &[]).is_err());
        assert!(reference.capture(&mut state, &[config.n_vocab as u32]).is_err());
    }

    #[test]
    fn router_rule_keeps_pick_when_no_stand_in_exists() {
        let prune = Prune::new(PruneRule::Router, 0);
        let mask = [1u8, 1, 0, 0];
        let ids = [0u32, 1, 2];
        let weights = [0.5f32, 0.3, 0.2];
        let scores = [3.0f32, 2.0, 1.0, 0.5];
        let biased = scores;
        let row = prune_row(&prune, &mask, None, 0, &ids, &weights, &scores, &biased, 1.0).unwrap();
        assert_eq!(row.computed, vec![Some((0, 0.5)), Some((1, 0.3)), Some((2, 0.2))]);
        assert_eq!((row.touched, row.stood_in), (0, 0));
    }

    #[test]
    fn prune_policy_parses_gates_and_applies_max_loss() {
        let policy = PrunePolicy::parse(Some("renorm"), Some("0.25"), Some("0.10")).unwrap();
        assert_eq!(policy.weights_override, Some(PruneWeights::Renormalise));
        assert_eq!(policy.below_share, Some(0.25));
        assert_eq!(policy.max_loss, Some(0.10));
        assert!(PrunePolicy::parse(Some("bogus"), None, None).is_err());
        assert!(PrunePolicy::parse(None, Some("1.5"), None).is_err());
        assert!(PrunePolicy::parse(None, None, Some("-0.1")).is_err());

        // Pick 2 (rank 1) has share 0.2 / 1.0 = 0.2 and gap 0.8 - 0.1 = 0.7 ->
        // loss 0.14 > 0.10, so it stays exact and candidate 1 remains free for
        // pick 3 (share 0.1, gap 0.2 -> loss 0.02 <= 0.10).
        let base = Prune::new(PruneRule::Router, 1);
        let effective = policy.apply(&base, 2.0);
        let mask = [1u8, 1, 0, 0];
        let ids = [0u32, 2, 3];
        let weights = [1.4f32, 0.4, 0.2];
        let scores = [1.4f32, 0.1, 0.8, 0.3];
        let biased = scores;
        let row = prune_row_with_masks(
            &effective,
            &mask,
            &mask,
            None,
            0,
            &ids,
            &weights,
            &scores,
            &biased,
            2.0,
            policy.max_loss,
        )
        .unwrap();
        let kept_ids: Vec<_> = row.computed.iter().map(|p| p.unwrap().0).collect();
        assert_eq!(kept_ids, vec![0, 2, 1]);
        assert_eq!((row.touched, row.stood_in), (1, 1));
    }

    #[test]
    fn verify_rows_keep_ssd_experts_forced_by_another_row_in_the_window() {
        let prune = Prune::new(PruneRule::Skip, 1);
        let policy = PrunePolicy::default();
        let mask = [1u8, 1, 0, 0];
        let scores = [3.0f32, 2.0, 1.5, 0.5];
        let raw_rows = vec![
            // Row 0 keeps SSD expert 2 at rank 0 (forced into the chunk fetch).
            (vec![2, 3], vec![0.8, 0.2], scores.to_vec(), scores.to_vec()),
            // Row 1 picks SSD expert 2 at rank 1 (would normally skip, but must
            // stay exact because row 0 already fetches expert 2).
            (vec![0, 2], vec![0.7, 0.3], scores.to_vec(), scores.to_vec()),
        ];
        let (rows, picks, touched, stood_in) =
            prune_verify_rows(&prune, &policy, &mask, None, 0, &raw_rows, 1.0).unwrap();
        assert_eq!(rows[0].computed, vec![Some((2, 0.8)), None]);
        assert_eq!(rows[1].computed, vec![Some((0, 0.7)), Some((2, 0.3))]);
        assert_eq!((picks, touched, stood_in), (4, 1, 0));
    }

    #[test]
    fn skip_with_renorm_rescales_kept_picks() {
        let base = Prune::new(PruneRule::Skip, 1);
        let policy = PrunePolicy::parse(Some("renorm"), None, None).unwrap();
        let effective = policy.apply(&base, 2.0);
        let mask = [1u8, 0, 0, 0];
        let row = prune_row_with_masks(
            &effective,
            &mask,
            &mask,
            None,
            0,
            &[0, 1],
            &[1.2, 0.8],
            &[3.0, 2.0, 0.0, 0.0],
            &[3.0, 2.0, 0.0, 0.0],
            2.0,
            None,
        )
        .unwrap();
        assert_eq!(row.computed, vec![Some((0, 2.0)), None]);
    }

    #[test]
    fn verify_prune_env_default_is_inert() {
        let p = PrunePolicy::parse(None, None, None).unwrap();
        assert_eq!(p, PrunePolicy::default());
    }

    #[test]
    fn compact_pruned_row_skips_none_and_sums_duplicates() {
        let row = PrunedRow {
            computed: vec![Some((3, 0.4)), None, Some((1, 0.5)), Some((3, 0.1))],
            picks: 4,
            touched: 1,
            stood_in: 0,
        };
        assert_eq!(compact_pruned_row(&row), (vec![3, 1], vec![0.5, 0.5]));
    }

    #[test]
    fn prune_verify_rows_does_not_steal_forced_expert_as_standin() {
        // Row 0 keeps SSD expert 2 at rank 0 (forced fetch). Row 1 has SSD
        // expert 3 at rank 1 under Router rule with only resident expert 1 as
        // a stand-in candidate: expert 2 must NOT become a stand-in candidate
        // for Row 1 (candidate_mask stays the original VRAM/RAM mask).
        let base = Prune::new(PruneRule::Router, 1);
        let policy = PrunePolicy::default();
        let mask = [1u8, 1, 0, 0];
        let scores = [2.0f32, 0.5, 1.5, 0.2];
        let biased = [2.0f32, 0.5, 1.5, 0.2];
        let raw_rows = vec![
            (vec![2, 0], vec![0.6, 0.4], scores.to_vec(), biased.to_vec()),
            (vec![0, 3], vec![0.8, 0.2], scores.to_vec(), biased.to_vec()),
        ];
        let (rows, _, touched, stood_in) =
            prune_verify_rows(&base, &policy, &mask, None, 0, &raw_rows, 1.0).unwrap();
        assert_eq!(rows[0].computed.iter().map(|p| p.unwrap().0).collect::<Vec<_>>(), vec![2, 0]);
        assert_eq!(rows[1].computed.iter().map(|p| p.unwrap().0).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!((touched, stood_in), (1, 1));
    }

    #[test]
    fn compute_near_writes_a_resumable_table_for_a_tiny_model() {
        let gguf = crate::deepseek41::runtime::test_support::small_gguf(4, false);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let dir = std::env::temp_dir().join(format!("ares-ds4-near-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cal_path = dir.join("cal.bin");
        let mut writer = CalibrationWriter::create(&cal_path, &config).unwrap();
        for row in 0..2usize {
            let captures: Vec<LayerCapture> = (0..config.n_layer)
                .map(|layer| LayerCapture {
                    layer,
                    input: (0..config.n_embd)
                        .map(|i| ((i + row + layer) as f32) * 0.01 - 0.3)
                        .collect(),
                    ids: vec![0, 1],
                    weights: vec![0.6, 0.4],
                })
                .collect();
            writer.write_row(&captures).unwrap();
        }
        writer.finish().unwrap();
        let cal = Calibration::read(&cal_path, &config, 0..config.n_layer).unwrap();
        let key = key(&config);
        let options =
            NearOptions { count: 2, candidates: 4, rows: 2, threads: 1, layers: 0..config.n_layer };
        let table = compute_near(&config, &weights, &cal, key, &dir, &options, |_| {}).unwrap();
        assert_eq!(table.count(), 2);
        let path = ExpertNeighbours::path(&key, &dir);
        assert!(path.exists());
        let read = ExpertNeighbours::read(&dir, &key).unwrap().expect("the table is there");
        assert_eq!(read, table);
        let setup = setup(&config, Prune::new(PruneRule::Similar, 0), Some(read));
        validate_setup(&config, &setup).unwrap();
        for layer in 0..config.n_layer {
            for expert in 0..config.experts.count {
                for near in table.of(layer, expert) {
                    assert!((near.expert as usize) < config.experts.count);
                    assert!((0.0..=1.0).contains(&near.closeness));
                    assert!(near.scale.is_finite());
                }
            }
        }
        // Resuming the finished table gives the same entries.
        let again = compute_near(&config, &weights, &cal, key, &dir, &options, |_| {}).unwrap();
        assert_eq!(again, table);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefill_pruning_drops_unforced_ssd_experts_and_preserves_forced_ones() {
        use crate::deepseek41::runtime::experts::{BatchPicks, SKIPPED_EXPERT};

        let mask = vec![1u8, 1, 1, 0, 0];
        let bias = vec![0.0f32; 5];
        // Row 0 picks [3 (SSD, rank 0 -> forced), 4 (SSD, rank 1 -> unforced)]
        // Row 1 picks [0 (RAM, rank 0), 3 (SSD, rank 1 -> preserved by row 0)]
        // Row 2 picks [1 (RAM, rank 0), 4 (SSD, rank 1 -> dropped)]
        let picks =
            BatchPicks::new(3, 2, 5, vec![3, 4, 0, 3, 1, 4], vec![0.7, 0.3, 0.6, 0.4, 0.8, 0.2])
                .unwrap();
        let logits = vec![
            0.1, 0.2, 0.3, 4.0, 1.0, // row 0
            3.0, 0.1, 0.2, 1.5, 0.0, // row 1
            0.2, 3.5, 0.5, 0.1, 1.0, // row 2
        ];
        let prune = Prune::new(PruneRule::Skip, 1);
        let policy = PrunePolicy::default();
        let (out, stat_picks, touched, stood_in) =
            prune_prefill_picks(&prune, &policy, &mask, None, 0, &picks, Some(&logits), &bias, 1.0)
                .unwrap();
        assert_eq!(stat_picks, 6);
        assert_eq!(touched, 2);
        assert_eq!(stood_in, 0);
        assert!(!out.distinct().contains(&4));
        assert!(out.distinct().contains(&3));
        assert_eq!(&out.ids()[0..2], &[3, SKIPPED_EXPERT]);
        assert_eq!(&out.ids()[2..4], &[0, 3]);
        assert_eq!(&out.ids()[4..6], &[1, SKIPPED_EXPERT]);
    }

    #[test]
    fn prefill_pruning_supports_none_logits_for_skip_and_similar_and_requires_them_otherwise() {
        use crate::deepseek41::runtime::experts::{BatchPicks, SKIPPED_EXPERT};

        let mask = vec![1u8, 1, 1, 0, 0];
        let bias = vec![0.0f32; 5];
        let picks =
            BatchPicks::new(3, 2, 5, vec![3, 4, 0, 3, 1, 4], vec![0.7, 0.3, 0.6, 0.4, 0.8, 0.2])
                .unwrap();
        let logits = vec![
            0.1, 0.2, 0.3, 4.0, 1.0, // row 0
            3.0, 0.1, 0.2, 1.5, 0.0, // row 1
            0.2, 3.5, 0.5, 0.1, 1.0, // row 2
        ];

        // Skip without logits matches the result with logits.
        let skip = Prune::new(PruneRule::Skip, 1);
        let policy = PrunePolicy::default();
        let (out, stat_picks, touched, stood_in) =
            prune_prefill_picks(&skip, &policy, &mask, None, 0, &picks, None, &bias, 1.0).unwrap();
        assert_eq!((stat_picks, touched, stood_in), (6, 2, 0));
        assert_eq!(&out.ids()[0..2], &[3, SKIPPED_EXPERT]);
        assert_eq!(&out.ids()[2..4], &[0, 3]);
        assert_eq!(&out.ids()[4..6], &[1, SKIPPED_EXPERT]);

        // Skip with Renormalise without logits preserves the exact weight ratio.
        let renorm = PrunePolicy::parse(Some("renorm"), None, None).unwrap();
        let (out_renorm, _, _, _) =
            prune_prefill_picks(&skip, &renorm, &mask, None, 0, &picks, None, &bias, 2.0).unwrap();
        assert!((out_renorm.weights()[0] - 2.0).abs() < 1e-6);
        assert_eq!(out_renorm.weights()[1], 0.0);
        assert!((out_renorm.weights()[2] - 0.6).abs() < 1e-6);
        assert!((out_renorm.weights()[3] - 0.4).abs() < 1e-6);
        assert!((out_renorm.weights()[4] - 2.0).abs() < 1e-6);

        // Similar without max_loss or Renormalise works with None logits.
        let mut table = ExpertNeighbours::new(ProfileKey::new(b"test", 1, 5), 1);
        table.of_mut(0, 4)[0] = Near { expert: 2, closeness: 0.9, scale: 1.0 };
        let similar = Prune::new(PruneRule::Similar, 1);
        let (out_sim, _, touched_sim, stood_sim) = prune_prefill_picks(
            &similar,
            &policy,
            &mask,
            Some(&table),
            0,
            &picks,
            None,
            &bias,
            1.0,
        )
        .unwrap();
        assert_eq!((touched_sim, stood_sim), (2, 2));
        assert_eq!(&out_sim.ids()[0..2], &[3, 2]);
        assert_eq!(&out_sim.ids()[4..6], &[1, 2]);

        // Similar with Renormalise, Router, and max_loss require logits.
        assert!(
            prune_prefill_picks(
                &similar,
                &renorm,
                &mask,
                Some(&table),
                0,
                &picks,
                None,
                &bias,
                1.0
            )
            .is_err()
        );
        let router = Prune::new(PruneRule::Router, 1);
        assert!(
            prune_prefill_picks(&router, &policy, &mask, None, 0, &picks, None, &bias, 1.0)
                .is_err()
        );
        let max_loss = PrunePolicy::parse(None, None, Some("0.5")).unwrap();
        assert!(
            prune_prefill_picks(&skip, &max_loss, &mask, None, 0, &picks, None, &bias, 1.0)
                .is_err()
        );

        // Router with Some(logits) succeeds and picks present unpicked expert 2.
        let (out_router, _, touched_r, stood_r) = prune_prefill_picks(
            &router,
            &policy,
            &mask,
            None,
            0,
            &picks,
            Some(&logits),
            &bias,
            1.0,
        )
        .unwrap();
        assert_eq!((touched_r, stood_r), (2, 2));
        assert_eq!(&out_router.ids()[0..2], &[3, 2]);
        assert_eq!(&out_router.ids()[4..6], &[1, 2]);
    }

    #[test]
    fn prune_policy_parses_prefill_max_rows() {
        assert_eq!(PrunePolicy::parse_full(None, None, None, None).unwrap().prefill_max_rows, None);
        assert_eq!(
            PrunePolicy::parse_full(None, None, None, Some("")).unwrap().prefill_max_rows,
            None
        );
        assert_eq!(
            PrunePolicy::parse_full(None, None, None, Some("0")).unwrap().prefill_max_rows,
            None
        );
        assert_eq!(
            PrunePolicy::parse_full(None, None, None, Some(" 2 ")).unwrap().prefill_max_rows,
            Some(2)
        );
        assert!(PrunePolicy::parse_full(None, None, None, Some("-1")).is_err());
        assert!(PrunePolicy::parse_full(None, None, None, Some("abc")).is_err());
    }

    #[test]
    fn prefill_rare_tail_prunes_low_frequency_ssd_experts_all_or_nothing() {
        use crate::deepseek41::runtime::experts::BatchPicks;

        let rows = 32usize;
        let top_k = 2usize;
        let n_experts = 6usize;
        let mask = vec![1u8, 1, 1, 0, 0, 0];
        let bias = vec![0.0f32; n_experts];

        let mut ids = Vec::with_capacity(rows * top_k);
        let mut weights = Vec::with_capacity(rows * top_k);
        let mut logits = Vec::with_capacity(rows * n_experts);

        let push_row = |ids: &mut Vec<u32>,
                        weights: &mut Vec<f32>,
                        logits: &mut Vec<f32>,
                        row_ids: [u32; 2],
                        row_w: [f32; 2],
                        row_logits: [f32; 6]| {
            ids.extend_from_slice(&row_ids);
            weights.extend_from_slice(&row_w);
            logits.extend_from_slice(&row_logits);
        };

        // Row 0: rare SSD expert 3 (count=1) at rank 1, small loss -> substituted by 1.
        push_row(
            &mut ids,
            &mut weights,
            &mut logits,
            [0, 3],
            [0.8, 0.2],
            [2.0, 0.8, 0.7, 1.0, -2.0, -2.0],
        );
        // Rows 1..=3: SSD expert 4 at rank 1 -> eligible for the ordinary rule, so
        // it is replaced; `max_forced` does not exempt an eligible pick.
        for _ in 0..3 {
            push_row(
                &mut ids,
                &mut weights,
                &mut logits,
                [0, 4],
                [0.8, 0.2],
                [2.0, 0.8, 0.7, -2.0, 1.0, -2.0],
            );
        }
        // Row 4: rare SSD expert 5 (count=2) at rank 1, small loss (would pass alone).
        push_row(
            &mut ids,
            &mut weights,
            &mut logits,
            [0, 5],
            [0.8, 0.2],
            [2.0, 0.8, 0.7, -2.0, -2.0, 1.0],
        );
        // Row 5: rare SSD expert 5 (count=2) at rank 1, large loss > max_loss -> refuses,
        // so expert 5 must stay exact on both row 4 and row 5 (all-or-nothing).
        push_row(
            &mut ids,
            &mut weights,
            &mut logits,
            [0, 5],
            [0.8, 0.2],
            [2.0, 0.8, 0.7, -2.0, -2.0, 20.0],
        );
        // Remaining 26 rows: resident picks [0, 1].
        for _ in 6..rows {
            push_row(
                &mut ids,
                &mut weights,
                &mut logits,
                [0, 1],
                [0.6, 0.4],
                [2.0, 1.0, 0.0, -2.0, -2.0, -2.0],
            );
        }

        let picks = BatchPicks::new(rows as u32, top_k as u32, n_experts, ids, weights).unwrap();
        let prune = Prune::new(PruneRule::Router, 1);
        let policy = PrunePolicy::parse_full(None, None, Some("0.10"), Some("2")).unwrap();

        let (out, stat_picks, touched, stood_in) =
            prune_prefill_picks(&prune, &policy, &mask, None, 0, &picks, Some(&logits), &bias, 1.0)
                .unwrap();

        assert_eq!(stat_picks, (rows * top_k) as u64);
        assert_eq!((touched, stood_in), (4, 4));
        assert!(!out.distinct().contains(&3));
        assert!(!out.distinct().contains(&4));
        assert!(out.distinct().contains(&5));
        assert_eq!(&out.ids()[0..2], &[0, 1]);
        for r in 1..=3 {
            assert_eq!(&out.ids()[r * 2..(r + 1) * 2], &[0, 1]);
        }
        assert_eq!(&out.ids()[8..10], &[0, 5]);
        assert_eq!(&out.ids()[10..12], &[0, 5]);
    }

    #[test]
    fn prefill_rare_tail_never_replaces_a_rows_strongest_expert() {
        use crate::deepseek41::runtime::experts::BatchPicks;

        let rows = 32usize;
        let top_k = 2usize;
        let n_experts = 4usize;
        let mask = vec![1u8, 1, 1, 0];
        let bias = vec![0.0f32; n_experts];
        let mut ids = Vec::with_capacity(rows * top_k);
        let mut weights = Vec::with_capacity(rows * top_k);
        let mut logits = Vec::with_capacity(rows * n_experts);
        // Row 0: rare SSD expert 3 at rank 0 (the row's strongest pick).
        ids.extend([3, 0]);
        weights.extend([0.2, 0.8]);
        logits.extend([2.0, 0.8, 0.7, 1.0]);
        for _ in 1..rows {
            ids.extend([0, 1]);
            weights.extend([0.6, 0.4]);
            logits.extend([2.0, 1.0, 0.0, -2.0]);
        }
        let picks = BatchPicks::new(rows as u32, top_k as u32, n_experts, ids, weights).unwrap();
        let prune = Prune::new(PruneRule::Router, 1);
        let policy = PrunePolicy::parse_full(None, None, Some("0.10"), Some("2")).unwrap();

        let (out, _, touched, _) =
            prune_prefill_picks(&prune, &policy, &mask, None, 0, &picks, Some(&logits), &bias, 1.0)
                .unwrap();
        assert_eq!(touched, 0);
        assert_eq!(&out.ids()[0..2], &[3, 0]);
    }

    #[test]
    fn build_near_table_from_router_when_env_set() {
        let (Ok(model_path), Ok(out_dir)) =
            (std::env::var("ARES_BUILD_NEAR_MODEL"), std::env::var("ARES_BUILD_NEAR_OUT"))
        else {
            return;
        };
        let gguf =
            ares_gguf::Gguf::open(std::path::Path::new(&model_path)).expect("open DeepSeek GGUF");
        let config = Config::from_gguf(&gguf).expect("parse DeepSeek config");
        let weights = Weights::load(&gguf, &config).expect("load weights");
        let layout =
            crate::deepseek41::runtime::plan_layout(&config, &weights).expect("plan layout");
        let shapes: Vec<_> = layout.layers.iter().map(|l| l.expert_shape).collect();
        let key = crate::deepseek41::runtime::placement::profile_key(&gguf, &config, &shapes);
        let table = compute_near_from_router(
            &config,
            &weights,
            key,
            std::path::Path::new(&out_dir),
            DEFAULT_COUNT,
            4,
        )
        .expect("compute router near table");
        let path = ExpertNeighbours::path(&key, std::path::Path::new(&out_dir));
        let round = ExpertNeighbours::read(std::path::Path::new(&out_dir), &key)
            .expect("read near table")
            .expect("near table present");
        assert_eq!(round, table);
        eprintln!(
            "wrote near table: {} ({} layers, {} experts, {} neighbours/expert)",
            path.display(),
            config.n_layer,
            config.experts.count,
            table.count()
        );
    }
}
