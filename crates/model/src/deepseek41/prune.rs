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

/// Applies the pruning rules of `ares_cuda::Prune` to one routed row with
/// the DeepSeek-V4.1 router's scores, weights and bias.
///
/// `ids` and `weights` are the router's top-k picks; `scores` are
/// `sqrt(softplus(logit))` and `biased` their values plus the router bias;
/// `mask` has one byte per expert (1 in a tier). The computation mirrors
/// `kernels/expert_router.cuh` (`ares_expert_pick_row_pruned`), with the
/// router's normalized scores in place of softmax probabilities.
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
    let k = ids.len();
    let n = mask.len();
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
            mask[id] == 0 && j >= prune.from_rank as usize && weights[j] < prune.below_weight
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

    let mut stand: Vec<Option<(u32, f32)>> = vec![None; k];
    match prune.rule {
        PruneRule::Skip => {}
        PruneRule::Router => {
            let mut candidates: Vec<u32> = (0..n as u32)
                .filter(|&expert| mask[expert as usize] != 0 && !ids.contains(&expert))
                .collect();
            candidates.sort_by(|&a, &b| {
                biased[b as usize].total_cmp(&biased[a as usize]).then(a.cmp(&b))
            });
            let mut rank = 0usize;
            for j in 0..k {
                if touched[j] {
                    if let Some(&expert) = candidates.get(rank) {
                        stand[j] = Some((expert, 1.0));
                    }
                    rank += 1;
                }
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
                    let expert = u32::from(entry.expert);
                    if expert as usize >= n || mask[expert as usize] == 0 {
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
    let touched_count = touched.iter().filter(|&&t| t).count() as u64;
    let stood_in = (0..k).filter(|&j| touched[j] && stand[j].is_some()).count() as u64;
    Ok(PrunedRow { computed, picks, touched: touched_count, stood_in })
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
}
