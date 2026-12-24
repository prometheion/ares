//! Predicted picks of the next layers' routers for the decode row.
//!
//! Opt-in with `ARES_DS4_PREFETCH=1`. After a layer's router has run, the
//! routers of the next one or two layers are applied on the device to the
//! same prepared activation row (`ExpertKernels::logits_rows`, F32 like the
//! routers). Their logits are copied to the host with one event; the host
//! ranks them with the DeepSeek-V4.1 `sqrt(softplus(logit)) + bias` rule and
//! hands the picks to `ExpertStore::ahead`, which reads only experts no tier
//! holds into room nobody uses in the RAM tier. The prediction never takes a
//! slot from a member the RAM tier needs and never changes what the model
//! computes.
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
    DeviceBuffer as _, Event as _, ExpertKernels as _, ExpertShape, PinnedBuffer as _, Stream as _,
};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::load::LayoutPlan;
use crate::mixture::MixtureGpu;

/// The most layers ahead a decode row predicts.
pub(super) const MAX_AHEAD: usize = 2;

fn parse_flag(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "true" | "yes" | "on"))
}

/// Whether the predicted read-ahead is enabled for this process.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_flag(std::env::var("ARES_DS4_PREFETCH").ok().as_deref()))
}

/// The bytes of one layer's router logits on the device and of the staging
/// copy of up to [`MAX_AHEAD`] layers' logits.
fn logits_max(config: &Config) -> u64 {
    (config.experts.count as u64 * 4).max(16)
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
/// bias` in f64 -> f32, largest first, lower index on ties.
pub(super) fn router_picks(logits: &[f32], bias: &[f32], top_k: usize) -> Result<Vec<u32>, String> {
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
    Ok(order.into_iter().take(top_k).map(|(expert, _)| expert).collect())
}

struct Pending {
    source: usize,
    targets: Vec<usize>,
    logit_bytes: u64,
}

/// The buffers and the one pending prediction of a decode part.
pub(super) struct Prefetch<B: MixtureGpu> {
    logits: B::DeviceBuffer,
    stage: B::PinnedBuffer,
    done: B::Event,
    logit_bytes: u64,
    depth: usize,
    pending: Option<Pending>,
    /// The router picks of each layer of the previous decode token, kept as
    /// a prediction for this token's same layer.
    previous: Vec<Vec<u32>>,
    /// Whether this step is a one-row decode step that may read ahead.
    observe: bool,
}

impl<B: MixtureGpu> Prefetch<B> {
    /// Allocates the prediction buffers when `ARES_DS4_PREFETCH` enables it.
    pub(super) fn open(device: &B::Device, config: &Config) -> Result<Option<Self>, ModelError> {
        if !enabled() {
            return Ok(None);
        }
        let logit_bytes = logits_max(config);
        let len = MAX_AHEAD as u64 * logit_bytes;
        let logits = B::DeviceBuffer::new(device, len)?;
        let stage = B::PinnedBuffer::new(device, len as usize)?;
        let done = B::Event::new(device)?;
        tracing::info!(
            "DeepSeek-V4.1 expert prefetch: predicting the next {} layer(s) into free RAM-tier \
             room; {} VRAM bytes and {} pinned bytes",
            MAX_AHEAD,
            len,
            len
        );
        Ok(Some(Self {
            logits,
            stage,
            done,
            logit_bytes,
            depth: 0,
            pending: None,
            previous: vec![Vec::new(); config.n_layer],
            observe: false,
        }))
    }

    /// Begins a step: clears the pending prediction and, outside one-row
    /// decode steps, the previous token's picks. `observe` tells whether this
    /// step is a one-row decode step that may read ahead and keep its picks
    /// for the next token.
    pub(super) fn begin_step(&mut self, observe: bool) {
        self.pending = None;
        self.depth = 0;
        self.observe = observe;
        if !observe {
            for picks in &mut self.previous {
                picks.clear();
            }
        }
    }

    pub(super) fn observe_step(&self) -> bool {
        self.observe
    }

    /// Keeps the router's picks of `layer` as the next token's prediction.
    pub(super) fn remember(&mut self, layer: usize, ids: &[u32]) {
        if self.observe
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
    /// router matrix address) for the prepared row `act`, copies them to the
    /// pinned stage and records `done`.
    ///
    /// # Safety
    ///
    /// `act` must hold one row prepared for `shape`'s width (`quantize_activations`)
    /// on the stream's device and stay unchanged until the copy has run; each
    /// router must address a F32 matrix of `shape`'s width and experts and stay
    /// alive; `shape` must fit the buffers allocated for `config`.
    pub(super) unsafe fn enqueue(
        &mut self,
        stream: &B::Stream,
        kernels: &B::ExpertKernels,
        shape: &ExpertShape,
        source: usize,
        routers: &[(usize, ares_gpu::DevicePtr)],
        act: ares_gpu::DevicePtr,
    ) -> Result<(), ModelError> {
        self.pending = None;
        if routers.is_empty() || self.depth == 0 {
            return Ok(());
        }
        if routers.len() > MAX_AHEAD {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 prefetch: {} predicted routers",
                routers.len()
            )));
        }
        let logit_bytes = shape.logits_bytes(1);
        let copy_bytes = routers.len() as u64 * logit_bytes;
        if logit_bytes == 0
            || logit_bytes > self.logit_bytes
            || copy_bytes > self.logits.len()
            || copy_bytes > self.stage.len() as u64
        {
            return Err(ModelError::Invalid(format!(
                "DeepSeek-V4.1 prefetch: {logit_bytes} bytes per router for {} routers, buffers \
                 hold {} and {}",
                routers.len(),
                self.logits.len(),
                self.stage.len()
            )));
        }
        let mut targets = Vec::with_capacity(routers.len());
        for (i, &(target, router)) in routers.iter().enumerate() {
            let out = self.logits.ptr().offset(i as u64 * logit_bytes);
            // SAFETY: the caller gives the prepared row and F32 router
            // matrices of this shape; `out` lies inside the prediction buffer.
            unsafe { kernels.logits_rows(stream, shape, router, act, out, 1)? };
            targets.push(target);
        }
        // SAFETY: `stage` is `copy_bytes` long and `logits` holds the rows
        // the kernels above wrote on this stream; the host reads `stage` only
        // after `done` has synchronized.
        unsafe {
            stream.copy_to_host(self.stage.as_mut_ptr(), self.logits.ptr(), copy_bytes as usize)?;
        }
        self.done.record(stream)?;
        self.pending = Some(Pending { source, targets, logit_bytes });
        Ok(())
    }

    /// Waits for the pending prediction's copy and returns its picked experts
    /// for layers at or after `current_layer`, each as (target layer, distance,
    /// experts most likely first). The prediction is optional: a failed wait
    /// drops it and gives no reads.
    pub(super) fn take(
        &mut self,
        current_layer: usize,
        biases: &[Vec<f32>],
        top_k: usize,
    ) -> Vec<(usize, usize, Vec<u32>)> {
        let Some(pending) = self.pending.take() else { return Vec::new() };
        if self.done.synchronize().is_err() {
            return Vec::new();
        }
        let logit_bytes = pending.logit_bytes as usize;
        if logit_bytes == 0 || !logit_bytes.is_multiple_of(4) {
            return Vec::new();
        }
        let n = logit_bytes / 4;
        let mut out = Vec::with_capacity(pending.targets.len());
        for (i, &target) in pending.targets.iter().enumerate() {
            if target < current_layer {
                continue;
            }
            let Some(bias) = biases.get(target) else { continue };
            if bias.len() != n {
                continue;
            }
            let start = i * logit_bytes;
            let Some(bytes) = self.stage.get(start..start + logit_bytes) else { continue };
            let logits: Vec<f32> =
                bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect();
            let Ok(experts) = router_picks(&logits, bias, top_k) else { continue };
            if experts.is_empty() {
                continue;
            }
            let distance = target.saturating_sub(pending.source).clamp(1, MAX_AHEAD);
            out.push((target, distance, experts));
        }
        out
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
        assert!(!parse_flag(None));
        assert!(!parse_flag(Some("0")));
        assert!(!parse_flag(Some("off")));
        assert!(parse_flag(Some("1")));
        assert!(parse_flag(Some("true")));
    }

    #[test]
    fn router_picks_follow_sqrt_softplus_plus_bias_and_lower_index_ties() {
        let logits = [0.0f32, 0.0, 5.0, 1.0];
        let bias = [10.0f32, 9.0, -10.0, 0.0];
        assert_eq!(router_picks(&logits, &bias, 2).unwrap(), vec![0, 1]);
        assert_eq!(router_picks(&[0.0, 0.0, 0.0], &[0.0; 3], 2).unwrap(), vec![0, 1]);
        assert!(router_picks(&logits, &bias, 0).is_err());
        assert!(router_picks(&logits, &bias, 5).is_err());
        assert!(router_picks(&logits, &bias[..2], 1).is_err());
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
}
