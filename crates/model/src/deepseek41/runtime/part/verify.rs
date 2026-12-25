//! Decode-exact batched verification windows of the `deepseek41` runtime.
//!
//! A verify window of 2 to 8 non-direct, non-replay rows of one slot uses the
//! decode kernels over all rows of a layer together: dense projections,
//! router, shared expert and hyper-connection kernels take `n_batch = rows`
//! and give every row the bits it gets alone. The attention, compressor,
//! indexer selection, window writes and routed experts stay row-ordered inside
//! each layer, so state, taps and rollback snapshots are the ones of the
//! serial row path. The per-row rollback snapshots of DSpark are filled from
//! the state deltas of the rows after the layers have run.

use std::time::{Duration, Instant};

use ares_core::GgmlType;
use ares_gpu::{
    DeepSeek41Kernels as _, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, Event as _,
    ExpertKernels as _, Kernels as _, MAX_BATCH, MatvecPart, MatvecTwo, PinnedBuffer as _,
    Stream as _,
};
use ares_runtime::{ModelError, StepContext};

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::late::LayerWork;
use crate::deepseek41::runtime::load::{EngramLayout, IndexerLayout, LayerLayout, cache_geometry};
use crate::deepseek41::runtime::select;
use crate::mixture::MixtureGpu;

use super::{
    F32_COMPRESSOR, F32_ENGRAM, F32_EXPERTS, F32_INDEXER, F32_KV, F32_OUTPUT_A, F32_OUTPUT_B,
    F32_Q_A, F32_Q_B, F32_SHARED, Part, RowMeta, STORE_WAIT, Selected, attn_f32_enabled,
    exact_mode, f32_selected, fused_experts_enabled, put_u32, store_error,
};

const ALIGN: u64 = 256;

/// The most rows of one class of a batched verification window.
pub(super) const VERIFY_MAX_ROWS: u32 = 8;

const VERIFY_SPIN_ITERS: u32 = 64;
const VERIFY_YIELD_ITERS: u32 = 128;
const VERIFY_SLEEP_FIRST: Duration = Duration::from_micros(25);
const VERIFY_SLEEP_MOST: Duration = Duration::from_micros(200);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WaitAction {
    Spin,
    Yield,
    Sleep(Duration),
}

fn verify_wait_action(spins: &mut u32, remaining: Duration) -> WaitAction {
    let current = *spins;
    *spins = spins.saturating_add(1);
    if current < VERIFY_SPIN_ITERS {
        WaitAction::Spin
    } else if current < VERIFY_YIELD_ITERS {
        WaitAction::Yield
    } else {
        let shift = (current - VERIFY_YIELD_ITERS).min(3);
        let pause =
            VERIFY_SLEEP_FIRST.saturating_mul(1u32 << shift).min(VERIFY_SLEEP_MOST).min(remaining);
        WaitAction::Sleep(pause)
    }
}

fn verify_wait_backoff(spins: &mut u32, deadline: Instant) {
    match verify_wait_action(spins, deadline.saturating_duration_since(Instant::now())) {
        WaitAction::Spin => std::hint::spin_loop(),
        WaitAction::Yield => std::thread::yield_now(),
        WaitAction::Sleep(pause) => {
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }
        }
    }
}

fn align_up(cursor: &mut u64, bytes: u64) -> u64 {
    let at = cursor.next_multiple_of(ALIGN);
    *cursor = at + bytes.max(1);
    at
}

/// The scratch of a batched verification window of up to `rows` rows, as
/// offsets in one device buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct VerifyFrame {
    pub(super) rows: u32,
    pub(super) h: u64,
    pub(super) h2: u64,
    pub(super) mixes: u64,
    pub(super) pre_lag: u64,
    pub(super) pre_a: u64,
    pub(super) post: u64,
    pub(super) comb: u64,
    pub(super) x: u64,
    pub(super) qr: u64,
    pub(super) qr_norm: u64,
    pub(super) q: u64,
    pub(super) kv: u64,
    pub(super) o: u64,
    pub(super) joined: u64,
    pub(super) attn_out: u64,
    pub(super) moe_out: u64,
    pub(super) moe_contrib: u64,
    pub(super) pack_out: u64,
    pub(super) shared_out: u64,
    pub(super) router_logits: u64,
    pub(super) gate: u64,
    pub(super) up: u64,
    pub(super) shared_act: u64,
    pub(super) act: u64,
    pub(super) gather: u64,
    pub(super) part: u64,
    pub(super) iq: u64,
    pub(super) rope_win: u64,
    pub(super) rope_comp: u64,
    pub(super) rope_ix: u64,
    pub(super) cells: u64,
    pub(super) masks: u64,
    pub(super) select_scalars: u64,
    pub(super) delta_old: u64,
    pub(super) delta_new: u64,
    pub(super) pending_old: u64,
    pub(super) pending_new: u64,
    pub(super) cell_bytes: u64,
    pub(super) window_deltas: u64,
    pub(super) pending_row_bytes: u64,
    pub(super) pending_deltas: u64,
    pub(super) pending_sources: u32,
    pub(super) router_stage_bytes: u64,
    pub(super) select_scalars_stage_bytes: u64,
    pub(super) bytes: u64,
}

impl VerifyFrame {
    /// Sizes the scratch of up to `max_rows` verification rows (capped at
    /// [`VERIFY_MAX_ROWS`]) for `config` and `context`.
    pub(super) fn new(config: &Config, context: u32, max_rows: u32) -> Self {
        let rows = max_rows.clamp(1, VERIFY_MAX_ROWS) as u64;
        let n = config.n_embd as u64;
        let a = &config.attention;
        let hc = config.hyper_connection.count as u64;
        let wide = n * hc;
        let head_dim = a.head_dim as u64;
        let rope_dim = a.rope_dim as u64;
        let q_lora = a.q_lora_rank as u64;
        let q_dim = (a.n_head * a.head_dim) as u64;
        let group_cols = q_dim / a.output_groups.max(1) as u64;
        let o_lora = (a.output_groups * a.output_lora_rank) as u64;
        let o_rank = a.output_lora_rank as u64;
        let ff = config.experts.ff as u64;
        let n_experts = config.experts.count as u64;
        let ix_dim = (a.indexer.n_head * a.indexer.key_dim) as u64;
        let rope_row = (rope_dim / 2) * 16;
        let selection = select::selection_layout(config, context);
        let geo = cache_geometry(config);
        let rbk = u64::from(geo.k.row_bytes(geo.head_dim));
        let rbv = u64::from(geo.v.row_bytes(geo.head_dim));
        let cell_bytes = rbk + rbv;
        let window_deltas = rows * config.n_layer as u64 * cell_bytes;
        let pending_row_bytes = n * 4;
        let pending_sources = a
            .kv_source_layers
            .iter()
            .filter(|&&layer| a.compress_ratios.get(layer).copied().unwrap_or(0) > 1)
            .count();
        let pending_deltas = rows * pending_sources as u64 * pending_row_bytes;
        let max_input = n
            .max(q_lora)
            .max(group_cols)
            .max(o_lora)
            .max(ff)
            .max(head_dim)
            .max(a.output_lora_rank as u64);
        let mut c = 0u64;
        let h = align_up(&mut c, rows * wide * 4);
        let h2 = align_up(&mut c, rows * wide * 4);
        let mixes = align_up(&mut c, rows * 32 * 4);
        let pre_lag = align_up(&mut c, rows * 8 * 4);
        let pre_a = align_up(&mut c, rows * 8 * 4);
        let post = align_up(&mut c, rows * 8 * 4);
        let comb = align_up(&mut c, rows * 64 * 4);
        let x = align_up(&mut c, rows * n * 4);
        let qr = align_up(&mut c, rows * q_lora * 4);
        let qr_norm = align_up(&mut c, rows * q_lora * 4);
        let q = align_up(&mut c, rows * q_dim * 4);
        let kv = align_up(&mut c, rows * head_dim * 4);
        let o = align_up(&mut c, rows * q_dim * 4);
        let joined = align_up(&mut c, rows * o_lora * 4);
        let attn_out = align_up(&mut c, rows * n * 4);
        let moe_out = align_up(&mut c, rows * n * 4);
        let moe_contrib = align_up(&mut c, rows * config.experts.used as u64 * n * 4);
        let pack_out = align_up(&mut c, rows * n * 4);
        let shared_out = align_up(&mut c, rows * n * 4);
        let router_logits = align_up(&mut c, rows * n_experts * 4);
        let gate = align_up(&mut c, rows * ff * 4);
        let up = align_up(&mut c, rows * ff * 4);
        let shared_act = align_up(&mut c, ares_quant::act::Layout::of(ff * rows).bytes);
        let act = align_up(&mut c, ares_quant::act::Layout::of(max_input * rows).bytes);
        let gather = align_up(&mut c, rows * group_cols.max(1) * 4);
        let part = align_up(&mut c, rows * o_rank.max(1) * 4);
        let iq = align_up(&mut c, rows * ix_dim * 4);
        let rope_win = align_up(&mut c, rows * rope_row);
        let rope_comp = align_up(&mut c, rows * rope_row);
        let rope_ix = align_up(&mut c, rows * rope_row);
        let cells = align_up(&mut c, rows * selection.cells_bytes);
        let masks = align_up(&mut c, rows * selection.mask_bytes);
        let select_scalars = align_up(&mut c, rows * 16);
        let delta_old = align_up(&mut c, window_deltas);
        let delta_new = align_up(&mut c, window_deltas);
        let pending_old = align_up(&mut c, pending_deltas);
        let pending_new = align_up(&mut c, pending_deltas);
        let bytes = c.next_multiple_of(ALIGN).max(ALIGN);
        let router_stage_bytes = (rows * n_experts * 4).max(16);
        let select_scalars_stage_bytes = (rows * 16).max(16);
        Self {
            rows: rows as u32,
            h,
            h2,
            mixes,
            pre_lag,
            pre_a,
            post,
            comb,
            x,
            qr,
            qr_norm,
            q,
            kv,
            o,
            joined,
            attn_out,
            moe_out,
            moe_contrib,
            pack_out,
            shared_out,
            router_logits,
            gate,
            up,
            shared_act,
            act,
            gather,
            part,
            iq,
            rope_win,
            rope_comp,
            rope_ix,
            cells,
            masks,
            select_scalars,
            delta_old,
            delta_new,
            pending_old,
            pending_new,
            cell_bytes,
            window_deltas,
            pending_row_bytes,
            pending_deltas,
            pending_sources: pending_sources as u32,
            router_stage_bytes,
            select_scalars_stage_bytes,
            bytes,
        }
    }
}

/// The device scratch and pinned router staging of the batched verification
/// path.
pub(super) struct VerifyRuntime<B: MixtureGpu> {
    pub(super) frame: VerifyFrame,
    pub(super) scratch: B::DeviceBuffer,
    pub(super) router_stage: B::PinnedBuffer,
    pub(super) select_scalars_stage: B::PinnedBuffer,
}

impl<B: MixtureGpu> VerifyRuntime<B> {
    pub(super) fn new(device: &B::Device, frame: VerifyFrame) -> Result<Self, ModelError> {
        let scratch = B::DeviceBuffer::new(device, frame.bytes)?;
        let router_stage = B::PinnedBuffer::new(device, frame.router_stage_bytes as usize)?;
        let select_scalars_stage =
            B::PinnedBuffer::new(device, frame.select_scalars_stage_bytes as usize)?;
        Ok(Self { frame, scratch, router_stage, select_scalars_stage })
    }

    pub(super) fn at(&self, offset: u64) -> DevicePtr {
        self.scratch.ptr().offset(offset)
    }
}

/// Pinned host bytes of the batched verification path for `max_rows` rows
/// (zero when no window of two rows fits).
pub(super) fn pinned_bytes(config: &Config, max_rows: u32) -> u64 {
    if max_rows < 2 {
        return 0;
    }
    let rows = max_rows.min(VERIFY_MAX_ROWS) as u64;
    (rows * config.experts.count as u64 * 4).max(16) + (rows * 16).max(16)
}

/// Encodes a multi-row `RouteRecord` (1..=8 rows) into `buf` in the exact
/// binary layout of `expert_layout.cuh` (`AresRouteHeader` + `ids[cap]` +
/// `weights[cap]` + `AresExpertGroup[n_groups]`), supporting pruned rows with
/// fewer than `top_k` picks. Returns the number of distinct expert groups.
fn encode_verify_route_record(
    buf: &mut [u8],
    top_k: usize,
    routes: &[(Vec<u32>, Vec<f32>)],
    mut slot_of: impl FnMut(u32) -> Result<u32, ModelError>,
) -> Result<u32, ModelError> {
    let n_rows = routes.len();
    debug_assert!((1..=MAX_BATCH as usize).contains(&n_rows));
    let cap = n_rows * top_k;
    let mut groups: std::collections::BTreeMap<u32, (u32, [f32; MAX_BATCH as usize])> =
        std::collections::BTreeMap::new();
    buf.fill(0);
    for (b, (ids, weights)) in routes.iter().enumerate() {
        for (j, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
            if j < top_k {
                put_u32(buf, 16 + 4 * (b * top_k + j), id);
                put_u32(buf, 16 + 4 * cap + 4 * (b * top_k + j), weight.to_bits());
            }
            let entry = groups.entry(id).or_insert((0, [0.0; MAX_BATCH as usize]));
            entry.0 |= 1u32 << b;
            entry.1[b] += weight;
        }
    }
    let n_groups = groups.len() as u32;
    put_u32(buf, 0, 1);
    put_u32(buf, 4, n_groups);
    put_u32(buf, 8, 0);
    put_u32(buf, 12, cap as u32);
    let mut first_pair = 0u32;
    for (g, (&expert, &(mask, weights))) in groups.iter().enumerate() {
        let slot = slot_of(expert)?;
        let at = 16 + 8 * cap + 48 * g;
        put_u32(buf, at, expert);
        put_u32(buf, at + 4, slot);
        put_u32(buf, at + 8, mask);
        put_u32(buf, at + 12, first_pair);
        for (b, &w) in weights.iter().enumerate() {
            put_u32(buf, at + 16 + 4 * b, w.to_bits());
        }
        first_pair += mask.count_ones();
    }
    Ok(n_groups)
}

impl<B: MixtureGpu> Part<B> {
    fn verify_at(&self, offset: u64) -> DevicePtr {
        self.verify.as_ref().expect("verification scratch").at(offset)
    }

    /// Whether the rows `r0..r0+rows` of `metas` form one eligible verify
    /// window: same slot, contiguous positions, 2 to 8 non-direct, non-replay
    /// rows with wanted logits, no prune or route prior, a sliding window wide
    /// enough for the group and every layer Full. Such a window takes the
    /// decode-exact batched dense, router, shared-expert and
    /// hyper-connection path; anything else keeps the serial row path.
    pub(super) fn verify_group_eligible(
        &self,
        metas: &[RowMeta],
        direct_row: &[bool],
        r0: usize,
        rows: u32,
    ) -> bool {
        // The batched path is opt-in until its per-row output is proven
        // bit-identical to the serial row path on the real model.
        if self.verify.is_none()
            || self.dspark.is_none()
            || std::env::var("ARES_DS4_VERIFY_BATCH").as_deref() != Ok("1")
        {
            return false;
        }
        if self.route_prior != 0.0 {
            return false;
        }
        if !(2..=VERIFY_MAX_ROWS).contains(&rows) {
            return false;
        }
        let Some(slice) = metas.get(r0..r0 + rows as usize) else {
            return false;
        };
        if direct_row.get(r0..r0 + rows as usize).is_none_or(|slice| slice.iter().any(|&d| d)) {
            return false;
        }
        let a = &self.config.attention;
        if a.sliding_window < rows as usize {
            return false;
        }
        let n = self.config.n_embd;
        let ff = self.config.experts.ff;
        let q_dim = a.n_head * a.head_dim;
        if n == 0
            || ff == 0
            || a.head_dim == 0
            || a.output_groups == 0
            || !q_dim.is_multiple_of(a.output_groups)
        {
            return false;
        }
        let group_cols = q_dim / a.output_groups;
        let o_lora = a.output_groups * a.output_lora_rank;
        let widths = [n, ff, a.q_lora_rank, a.head_dim, group_cols, a.output_lora_rank, o_lora];
        if widths.iter().any(|&w| w == 0 || !w.is_multiple_of(32)) {
            return false;
        }
        if self.config.experts.shared != 1 {
            return false;
        }
        if self.layout.output.n_in as usize != n
            || self.layout.output.n_out as usize != self.config.n_vocab
        {
            return false;
        }
        let indexer_dim = a.indexer.n_head * a.indexer.key_dim;
        for layer in &self.layout.layers {
            if layer.q_a.n_in as usize != n
                || layer.q_a.n_out as usize != a.q_lora_rank
                || layer.q_b.n_in as usize != a.q_lora_rank
                || layer.q_b.n_out as usize != q_dim
                || layer.kv.n_in as usize != n
                || layer.kv.n_out as usize != a.head_dim
                || layer.router.n_in as usize != n
                || layer.router.n_out as usize != self.config.experts.count
                || layer.shared_gate.n_in as usize != n
                || layer.shared_gate.n_out as usize != ff
                || layer.shared_up.n_in as usize != n
                || layer.shared_up.n_out as usize != ff
                || layer.shared_down.n_in as usize != ff
                || layer.shared_down.n_out as usize != n
                || layer.output_a.n_in as usize != group_cols
                || layer.output_a.n_out as usize != o_lora
                || layer.output_b.n_in as usize != o_lora
                || layer.output_b.n_out as usize != n
                || layer.expert_shape.top_k as usize != self.config.experts.used
            {
                return false;
            }
            if let Some(comp) = layer.compressor {
                if comp.kv.n_in as usize != n || comp.kv.n_out as usize != a.head_dim {
                    return false;
                }
                if let Some(gate) = comp.gate
                    && (gate.n_in as usize != n || gate.n_out as usize != a.head_dim)
                {
                    return false;
                }
            }
            if let Some(ix) = layer.indexer {
                if ix.q_b.n_in as usize != a.q_lora_rank
                    || ix.q_b.n_out as usize != indexer_dim
                    || ix.proj.n_in as usize != n
                    || ix.proj.n_out as usize != a.indexer.n_head
                {
                    return false;
                }
                if let Some(k) = ix.k
                    && (k.n_in as usize != a.head_dim || k.n_out as usize != a.indexer.key_dim)
                {
                    return false;
                }
            }
        }
        if let Some(late) = self.late
            && (0..self.config.n_layer).any(|layer| late.work(layer, 0, false) != LayerWork::Full)
        {
            return false;
        }
        let base = &slice[0];
        if base.slot >= self.max_slots || base.replay || base.skip || base.wanted.is_none() {
            return false;
        }
        slice.iter().enumerate().all(|(j, meta)| {
            meta.slot == base.slot
                && !meta.replay
                && !meta.skip
                && meta.wanted.is_some()
                && base.pos.checked_add(j as u32) == Some(meta.pos)
        })
    }

    fn verify_pending_index(&self, layer: usize) -> Option<usize> {
        self.pending_offsets.get(layer).copied().flatten()?;
        let a = &self.config.attention;
        let mut index = 0usize;
        for &source in &a.kv_source_layers {
            if a.compress_ratios.get(source).copied().unwrap_or(0) > 1 {
                if source == layer {
                    return Some(index);
                }
                index += 1;
            }
        }
        None
    }

    fn verify_window_slices(
        &self,
        slot: u32,
        layer: usize,
        pos: u32,
    ) -> (DevicePtr, DevicePtr, usize, usize) {
        let head_dim = self.config.attention.head_dim as u32;
        let geo = &self.geo;
        let rbk = u64::from(geo.k.row_bytes(head_dim));
        let rbv = u64::from(geo.v.row_bytes(head_dim));
        let kmean = u64::from(geo.k.mean_bytes(head_dim));
        let vmean = u64::from(geo.v.mean_bytes(head_dim));
        let window = self.config.attention.sliding_window as u32;
        let ring = (pos % window) as u64;
        let base = self
            .state
            .ptr()
            .offset(u64::from(slot) * self.slot_stride + self.window_offsets[layer]);
        let k = base.offset(kmean + ring * rbk);
        let v = base.offset(kmean + ENTRY_CELLS as u64 * rbk + vmean + ring * rbv);
        (k, v, rbk as usize, rbv as usize)
    }

    fn verify_copy_window_to_delta(
        &self,
        stream: &B::Stream,
        slot: u32,
        layer: usize,
        pos: u32,
        delta: DevicePtr,
        offset: u64,
    ) -> Result<(), ModelError> {
        let (k, v, kb, vb) = self.verify_window_slices(slot, layer, pos);
        // SAFETY: both extents lie in the state and delta buffers and are sized
        // by the layer window layout.
        unsafe {
            stream.copy(delta.offset(offset), k, kb)?;
            stream.copy(delta.offset(offset + kb as u64), v, vb)?;
        }
        Ok(())
    }

    fn verify_copy_window_from_delta(
        &self,
        stream: &B::Stream,
        slot: u32,
        layer: usize,
        pos: u32,
        delta: DevicePtr,
        offset: u64,
    ) -> Result<(), ModelError> {
        let (k, v, kb, vb) = self.verify_window_slices(slot, layer, pos);
        // SAFETY: both extents lie in the state and delta buffers and are sized
        // by the layer window layout.
        unsafe {
            stream.copy(k, delta.offset(offset), kb)?;
            stream.copy(v, delta.offset(offset + kb as u64), vb)?;
        }
        Ok(())
    }

    fn verify_pending_ptr(&self, slot: u32, layer: usize) -> DevicePtr {
        self.state.ptr().offset(
            u64::from(slot) * self.slot_stride
                + self.pending_offsets[layer].expect("ratio-2 source pending input"),
        )
    }

    fn verify_copy_pending_to_delta(
        &self,
        stream: &B::Stream,
        slot: u32,
        layer: usize,
        delta: DevicePtr,
        offset: u64,
    ) -> Result<(), ModelError> {
        let bytes = self.config.n_embd * 4;
        let pending = self.verify_pending_ptr(slot, layer);
        // SAFETY: both extents hold one pending row of `n_embd` f32 values.
        unsafe { stream.copy(delta.offset(offset), pending, bytes)? };
        Ok(())
    }

    fn verify_copy_pending_from_delta(
        &self,
        stream: &B::Stream,
        slot: u32,
        layer: usize,
        delta: DevicePtr,
        offset: u64,
    ) -> Result<(), ModelError> {
        let bytes = self.config.n_embd * 4;
        let pending = self.verify_pending_ptr(slot, layer);
        // SAFETY: both extents hold one pending row of `n_embd` f32 values.
        unsafe { stream.copy(pending, delta.offset(offset), bytes)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_product_of_prepared(
        &self,
        step: &StepContext<'_, B>,
        class: u32,
        ty: GgmlType,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller sizes `act`, `w` and `y` for `n_batch` rows; the
        // kernel choice is the one of `product_of_prepared`.
        unsafe {
            if exact_mode() == 1 {
                self.ds4.matvec_precise(step.stream, ty, w, act, y, n_in, n_out, n_batch)?;
            } else if exact_mode() == 2
                || f32_selected(class)
                || !<B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty)
            {
                step.kernels.matvec_exact(step.stream, ty, w, act, y, n_in, n_out, n_batch)?;
            } else {
                step.kernels.matvec(step.stream, ty, w, act, y, n_in, n_out, n_batch)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_product_two_prepared(
        &self,
        step: &StepContext<'_, B>,
        class_a: u32,
        ty_a: GgmlType,
        w_a: DevicePtr,
        y_a: DevicePtr,
        n_out_a: u32,
        class_b: u32,
        ty_b: GgmlType,
        w_b: DevicePtr,
        y_b: DevicePtr,
        n_out_b: u32,
        act: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<(), ModelError> {
        let one_launch = exact_mode() == 0
            && !f32_selected(class_a)
            && !f32_selected(class_b)
            && step.kernels.has_matvec_two()
            && ty_a == ty_b
            && <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty_a);
        if one_launch {
            let two = MatvecTwo {
                ty: ty_a,
                first: MatvecPart { w: w_a, y: y_a, n_out: n_out_a },
                second: Some(MatvecPart { w: w_b, y: y_b, n_out: n_out_b }),
                side: None,
                scale: None,
            };
            // SAFETY: the caller sizes both matrices, their non-overlapping
            // outputs, and `act` for `n_batch` rows.
            unsafe {
                step.kernels.matvec_two(step.stream, &two, act, n_in, n_batch)?;
            }
            Ok(())
        } else {
            self.verify_product_of_prepared(
                step, class_a, ty_a, w_a, act, y_a, n_in, n_out_a, n_batch,
            )?;
            self.verify_product_of_prepared(
                step, class_b, ty_b, w_b, act, y_b, n_in, n_out_b, n_batch,
            )
        }
    }

    fn verify_engram_row(
        &mut self,
        step: &StepContext<'_, B>,
        ef: EngramLayout,
        r: usize,
        metas_len: usize,
        h_row: DevicePtr,
    ) -> Result<(), ModelError> {
        let e = self.config.engram.as_ref().expect("Engram layout with configuration");
        let row_bytes = super::engram::row_bytes(e)
            .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?;
        let cols = e.cols();
        let layers = e.layers.len().max(1);
        let layer_bytes = self.engram_row_bytes / layers as u64;
        let layer_at =
            ef.layer_index as u64 * metas_len as u64 * layer_bytes + r as u64 * layer_bytes;
        let staged = self.engram_dev.as_ref().expect("Engram staging").ptr().offset(layer_at);
        let rows_out = self.at(self.frame.engram_rows);
        let kv_out = self.at(self.frame.engram_kv);
        let row_dim = e.row_dim as u32;
        let n = self.config.n_embd as u32;
        let hc = self.config.hyper_connection.count as u32;
        let eps = self.config.rms_eps;
        // SAFETY: staged holds `cols` IQ4_NL rows of the layer, the outputs have
        // the sizes the Engram kernels read and write, and `h_row` is the row's
        // `hc` streams.
        unsafe {
            self.ds4.engram_dequant(
                step.stream,
                staged,
                rows_out,
                cols as u32,
                row_bytes as u32,
                row_dim,
                GgmlType::IQ4_NL,
            )?;
            self.matvec(step, F32_ENGRAM, &ef.kv, rows_out, kv_out)?;
            self.ds4.engram_gate(step.stream, h_row, kv_out, self.dense(ef.gate), hc, n, 1, eps)?;
        }
        Ok(())
    }

    /// Scores and selects one row's compressed cells with the layout of
    /// [`Part::select_cells_for_row`], using the row's precomputed indexer
    /// query and its own cells and candidate-mask buffers so the selections of
    /// the rows of a layer do not overwrite one another.
    #[allow(clippy::too_many_arguments)]
    fn verify_select_cells_row(
        &mut self,
        step: &StepContext<'_, B>,
        row_in_group: usize,
        layer: usize,
        ix: IndexerLayout,
        source_layer: usize,
        slot: u32,
        cells: u32,
        x: DevicePtr,
        iq: DevicePtr,
        cells_out: DevicePtr,
        mask_out: DevicePtr,
        selected: &mut Selected,
    ) -> Result<(), ModelError> {
        let a = self.config.attention.indexer.clone();
        let key_dim = a.key_dim as u32;
        let n_head = a.n_head as u32;
        let top_k = a.top_k as u32;
        let candidate_source = a.candidate_source_layer;
        let candidate_top_blocks = a.candidate_top_k_blocks as u32;
        let candidate_block = a.candidate_block_size as u32;
        let score_stride = self.selection.score_stride;
        let max_blocks = self.selection.max_blocks;
        let mask_words = self.selection.mask_words;
        let cell_stride = self.selection.cell_stride;
        let key_pool = self.key_pool(step.pages, source_layer).ok_or_else(|| {
            ModelError::Invalid(format!("layer {source_layer}: no indexer key pool"))
        })?;
        let source_ratio = self.config.attention.compress_ratios[source_layer];
        let iw = self.at(self.frame.iw);
        let scores = self.scores_dev.ptr();
        let scalars_off = row_in_group * 16;
        let scalars_dev = self
            .verify_at(self.verify.as_ref().expect("verify scratch").frame.select_scalars)
            .offset(scalars_off as u64);
        let n_cells_ptr = scalars_dev;
        let n_blocks_ptr = scalars_dev.offset(4);
        let counts_ptr = scalars_dev.offset(8);
        let block_scores = self.block_scores_dev.ptr();
        let n_blocks = cells.div_ceil(candidate_block);
        let stage_ptr = {
            let v = self.verify.as_mut().expect("verify scratch");
            let stage = &mut v.select_scalars_stage[scalars_off..scalars_off + 16];
            put_u32(stage, 0, cells);
            put_u32(stage, 4, n_blocks);
            put_u32(stage, 8, 0);
            put_u32(stage, 12, 0);
            // SAFETY: `scalars_off + 16` lies inside the pinned stage buffer.
            unsafe { v.select_scalars_stage.as_ptr().add(scalars_off) }
        };
        // SAFETY: each row of the verify group owns its own 16-byte slice of
        // `select_scalars_stage` and `select_scalars`; the layer's router sync
        // completes before the next layer reuses them.
        unsafe {
            step.stream.copy_from_host(scalars_dev, stage_ptr, 16)?;
        }
        self.matvec(step, F32_INDEXER, &ix.proj, x, iw)?;
        let wscale = (f64::from(key_dim).powf(-0.5) * f64::from(n_head).powf(-0.5)) as f32;
        let mask_arg = if layer > candidate_source {
            if !selected.candidate {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: the candidate mask of layer {candidate_source} is not computed"
                )));
            }
            Some(mask_out)
        } else {
            None
        };
        // SAFETY: the query, weights, key pool and mirrored key table hold the
        // visible cells; the row's buffers are sized by `SelectionLayout`.
        unsafe {
            self.ds4.indexer_score(
                step.stream,
                iq,
                iw,
                wscale,
                key_pool,
                self.key_tables.ptr(),
                slot * self.table_stride,
                select::page_cells(source_ratio),
                key_dim,
                n_head,
                n_cells_ptr,
                mask_arg,
                candidate_block,
                mask_words,
                1,
                cells,
                scores,
                score_stride,
            )?;
            if layer == candidate_source {
                self.ds4.candidate_max(
                    step.stream,
                    scores,
                    n_cells_ptr,
                    block_scores,
                    1,
                    score_stride,
                    max_blocks,
                    candidate_block,
                )?;
                self.ds4.candidate_blocks(
                    step.stream,
                    block_scores,
                    n_blocks_ptr,
                    mask_out,
                    1,
                    max_blocks,
                    candidate_top_blocks,
                    mask_words,
                )?;
            }
            self.ds4.select_cells(
                step.stream,
                scores,
                n_cells_ptr,
                cells_out,
                counts_ptr,
                1,
                score_stride,
                top_k,
                cell_stride,
            )?;
        }
        if layer == candidate_source {
            selected.candidate = true;
        }
        // As `Part::select_cells_for_row`: decode attention reads only
        // `cells_out` and the cell count, and `ares_ds4_select_cells` writes
        // `min(top_k, cells)` indices without needing a host readback or sync.
        selected.ready = true;
        selected.count = cells.min(top_k);
        Ok(())
    }

    /// The stateful attention half of one row of a batched verify layer: the
    /// window store, compressor, indexer selection and exact attention, in
    /// the order of [`Part::attention`], with the queries, shared K/V and
    /// indexer query already computed for all rows of the layer.
    #[allow(clippy::too_many_arguments)]
    fn verify_attention_row(
        &mut self,
        step: &StepContext<'_, B>,
        r: usize,
        row_in_group: usize,
        layer: usize,
        lw: &LayerLayout,
        ratio: usize,
        slot: u32,
        pos: u32,
        replay: bool,
        x: DevicePtr,
        q: DevicePtr,
        kv: DevicePtr,
        iq: Option<DevicePtr>,
        o: DevicePtr,
        cells_out: DevicePtr,
        mask_out: DevicePtr,
        selected: &mut Selected,
    ) -> Result<(), ModelError> {
        let eps = self.config.rms_eps;
        let n = self.config.n_embd;
        let head_dim = self.config.attention.head_dim;
        let rope_dim = self.config.attention.rope_dim;
        let sliding_window = self.config.attention.sliding_window;
        let top_k = self.config.attention.indexer.top_k;
        let is_kv_source = self.config.attention.is_kv_source(layer);
        let is_indexer_source = self.config.attention.is_indexer_source(layer);
        let source_layer = self.config.attention.kv_source_of[layer].unwrap_or(layer);
        let stream = step.stream;
        let rope = self.at(self.frame.rope);
        let pos_ptr = self.positions_dev.ptr().offset(r as u64 * 4);
        let rot_ptr = if ratio > 1 { self.rot_dev.ptr().offset(r as u64 * 4) } else { pos_ptr };

        let window_cap = sliding_window as u32;
        let ring = pos % window_cap;
        // SAFETY: the window pool slot and table entry exist for `slot`; the
        // geometry is the same converted f16 geometry as the pages.
        unsafe {
            self.ds4.store_entry_rows(
                stream,
                kv,
                1,
                head_dim as u32,
                head_dim as u64,
                None,
                ring,
                0,
                128,
                self.window_tables.ptr(),
                slot,
                None,
                self.window_pool_base(layer),
                &self.geo,
            )?;
        }

        if ratio > 0 && is_kv_source {
            let comp = lw.compressor.ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: source layer has no compressor"))
            })?;
            let ck = self.at(self.frame.compress_kv);
            let cg = self.at(self.frame.compress_gate);
            let latent = self.at(self.frame.latent);
            let mut new_cell: Option<u32> = None;
            if ratio == 1 {
                self.matvec(step, F32_COMPRESSOR, &comp.kv, x, ck)?;
                // SAFETY: ck holds one row of head_dim values, latent receives
                // the normalized latent row; compressor weights are in the arena.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        DevicePtr::NULL,
                        self.dense(comp.norm),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        1,
                        i64::from(pos),
                        1,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos);
            } else if pos.is_multiple_of(2) {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                // SAFETY: both buffers hold one row of n_embd f32 values.
                unsafe {
                    stream.copy(pending, x, n * 4)?;
                }
            } else {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                self.matvec(step, F32_COMPRESSOR, &comp.kv, pending, ck)?;
                self.matvec(step, F32_COMPRESSOR, &comp.kv, x, ck.offset(head_dim as u64 * 4))?;
                let gate = comp.gate.ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: ratio 2 compressor has no gate"))
                })?;
                self.matvec(step, F32_COMPRESSOR, &gate, pending, cg)?;
                self.matvec(step, F32_COMPRESSOR, &gate, x, cg.offset(head_dim as u64 * 4))?;
                let kv_state = self.at(self.frame.compress_kv_state);
                let gate_state = self.at(self.frame.compress_gate_state);
                // SAFETY: the two projected rows and state buffers hold ratio
                // (2) rows of head_dim values; latent receives one row.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        cg,
                        self.dense(comp.norm),
                        kv_state,
                        gate_state,
                        2,
                        i64::from(pos - 1),
                        2,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos / 2);
            }
            // Replay rows read the compressed cells and indexer keys that the
            // cached pages hold and write neither; the compressor still runs
            // to advance the pending input and the scratch.
            if let Some(cell) = new_cell.filter(|_| !replay) {
                if let Some(ix) = lw.indexer
                    && let (Some(k_mat), Some(k_norm)) = (ix.k, ix.k_norm)
                {
                    let k_idx = self.at(self.frame.k_idx);
                    self.matvec(step, F32_INDEXER, &k_mat, latent, k_idx)?;
                    self.rope_table(step, true, rot_ptr, true)?;
                    let key_pool = self.key_pool(step.pages, source_layer).ok_or_else(|| {
                        ModelError::Invalid(format!("layer {source_layer}: no key pool"))
                    })?;
                    // SAFETY: the key kernel reads one raw key row, the norm
                    // vector and the rotary table, and writes into the key pool
                    // slot the mirrored table names.
                    unsafe {
                        self.ds4.indexer_key_finish(
                            stream,
                            k_idx,
                            self.dense(k_norm),
                            rope,
                            self.key_tables.ptr(),
                            key_pool,
                            slot * self.table_stride,
                            cell,
                            select::page_cells(ratio),
                            1,
                            self.config.attention.indexer.key_dim as u32,
                            rope_dim as u32,
                            eps,
                        )?;
                    }
                }
                self.rope_table(step, true, rot_ptr, false)?;
                // SAFETY: `latent` holds one normalized cell; the finishing
                // kernel rotates its last rope_dim values and rounds it to fp4.
                unsafe {
                    self.ds4.finish_exact(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        eps,
                        rope_dim as u32,
                        1,
                        Some(rope),
                        false,
                        2,
                        None,
                        0,
                    )?;
                }
                let pool = self.source_pool(step.pages, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
                })?;
                // SAFETY: the source's page table names a slot of the pool;
                // `cell` is a completed compressed cell of this sequence.
                unsafe {
                    self.ds4.store_entry_rows(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        cell,
                        0,
                        select::page_cells(ratio),
                        step.tables,
                        slot * self.table_stride,
                        None,
                        pool,
                        &self.geo,
                    )?;
                }
            }
        }

        let cells = select::visible_cells(pos, ratio);
        if ratio > 0 && is_indexer_source {
            let ix = lw.indexer.ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: indexer source has no indexer weights"))
            })?;
            if cells > 0 && top_k > 0 {
                let iq = iq.ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: indexer query not prepared"))
                })?;
                self.verify_select_cells_row(
                    step,
                    row_in_group,
                    layer,
                    ix,
                    source_layer,
                    slot,
                    cells,
                    x,
                    iq,
                    cells_out,
                    mask_out,
                    selected,
                )?;
            } else {
                selected.ready = true;
                selected.count = 0;
            }
        }

        let need_comp = ratio > 0 && cells > 0 && top_k > 0;
        let n_cells = if need_comp {
            if !selected.ready || selected.count == 0 {
                return Err(ModelError::Invalid(format!(
                    "layer {layer}: compressed attention at position {pos} has no indexer selection"
                )));
            }
            selected.count
        } else {
            0
        };
        let win_rows = (pos as usize + 1).min(sliding_window) as u32;
        let win_pool = self.window_pool_base(layer).offset(u64::from(slot) * self.slot_stride);
        let comp_pool = if n_cells > 0 {
            self.source_pool(step.pages, layer).ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
            })?
        } else {
            DevicePtr::NULL
        };
        let cells_ptr = if n_cells > 0 { cells_out } else { DevicePtr::NULL };
        // SAFETY: the window and compressed pools hold the f16 rows the indices
        // name; q, sinks and o are the row's scratch, and the selected cells lie
        // in the step's page table.
        unsafe {
            if attn_f32_enabled() {
                self.ds4.attn_f32(
                    stream,
                    q,
                    self.dense(lw.attn_sinks),
                    win_pool,
                    pos,
                    sliding_window as u32,
                    win_rows,
                    comp_pool,
                    step.tables,
                    slot * self.table_stride,
                    select::page_cells(ratio),
                    self.layout.kv_entry_bytes as u32,
                    (head_dim as u32) * 2,
                    cells_ptr,
                    n_cells,
                    o,
                )?;
            } else {
                self.ds4.attn_exact(
                    stream,
                    q,
                    self.dense(lw.attn_sinks),
                    win_pool,
                    pos,
                    sliding_window as u32,
                    win_rows,
                    comp_pool,
                    step.tables,
                    slot * self.table_stride,
                    select::page_cells(ratio),
                    self.layout.kv_entry_bytes as u32,
                    (head_dim as u32) * 2,
                    cells_ptr,
                    n_cells,
                    o,
                )?;
            }
        }
        Ok(())
    }

    /// Resolves and computes the routed experts of rows `c0..c1` of a verify
    /// layer together: issues one `store.routed()` for the union of unique
    /// experts in the chunk so RAM/SSD transfers overlap, computes the chunk's
    /// experts with multi-row fused `experts_clamped` (2 launches total when
    /// `fused_ok` is true) or per-expert batched fallback, and synchronizes the
    /// stream before releasing VRAM slot protections if another chunk follows
    /// in the same layer (preventing eviction races on the store upload stream).
    #[allow(clippy::too_many_arguments)]
    fn verify_moe_routed_chunk(
        &mut self,
        step: &StepContext<'_, B>,
        layer: usize,
        rows: u32,
        fused_ok: bool,
        sync_before_finish: bool,
        x_base: DevicePtr,
        moe_out_base: DevicePtr,
        shared_out_base: DevicePtr,
        pack_x: DevicePtr,
        pack_out: DevicePtr,
        moe_contrib: DevicePtr,
        gate: DevicePtr,
        up: DevicePtr,
        shared_act: DevicePtr,
        act: DevicePtr,
        routes: &[(Vec<u32>, Vec<f32>)],
        c0: usize,
        c1: usize,
    ) -> Result<(), ModelError> {
        let shape = self.layout.layers[layer].expert_shape;
        let n = self.config.n_embd;
        let ff = self.config.experts.ff;
        let top_k = self.config.experts.used;
        let clamp_exp = self.config.swiglu_clamp_exp[layer];
        let stream = step.stream;
        let (device, pool_index) = self.store.place(layer);
        let (table, pool) = {
            let slots = self.store.device(device);
            (slots.table(layer), slots.pool(pool_index).0)
        };
        let count = c1 - c0;
        let (groups, picks) = if fused_ok {
            let mut picks: Vec<u32> = Vec::with_capacity(count * top_k);
            for (ids, weights) in &routes[c0..c1] {
                for (&expert, _) in ids.iter().zip(weights) {
                    picks.push(expert);
                }
            }
            picks.sort_unstable();
            picks.dedup();
            (std::collections::BTreeMap::new(), picks)
        } else {
            let mut groups: std::collections::BTreeMap<u32, Vec<(usize, usize, f32)>> =
                std::collections::BTreeMap::new();
            for (j, (ids, weights)) in routes[c0..c1].iter().enumerate() {
                for (index, (&expert, &weight)) in ids.iter().zip(weights).enumerate() {
                    groups.entry(expert).or_default().push((j, index, weight));
                }
            }
            let picks: Vec<u32> = groups.keys().copied().collect();
            (groups, picks)
        };
        let failed_reads = self.store.stats().failed_reads;
        let missing = if picks.is_empty() {
            0
        } else {
            let missing = self.store.routed(layer, &picks).map_err(store_error)?;
            if missing == 0 {
                self.store.poll().map_err(store_error)?;
            }
            missing
        };
        if fused_ok {
            if !picks.is_empty() {
                if missing > 0 {
                    let wait_started = Instant::now();
                    let deadline = wait_started + STORE_WAIT;
                    let mut spins = 0u32;
                    loop {
                        self.store.poll().map_err(store_error)?;
                        if picks.iter().all(|&expert| self.store.in_vram(layer, expert)) {
                            break;
                        }
                        if self.store.stats().failed_reads > failed_reads {
                            return Err(ModelError::Invalid(format!(
                                "DeepSeek-V4.1 expert store: reading the experts of layer {layer} \
                                 failed"
                            )));
                        }
                        if Instant::now() >= deadline {
                            return Err(ModelError::Invalid(format!(
                                "DeepSeek-V4.1 expert store: timed out waiting for the experts \
                                 of layer {layer}"
                            )));
                        }
                        verify_wait_backoff(&mut spins, deadline);
                    }
                    if let Some(b) = &mut self.breakdown {
                        b.store_spin(wait_started.elapsed());
                    }
                }
                let rec_bytes = shape.record_bytes(count as u32) as usize;
                let n_groups = {
                    let store = &self.store;
                    let stage = &mut self.verify.as_mut().expect("verify scratch").router_stage;
                    encode_verify_route_record(
                        &mut stage[..rec_bytes],
                        top_k,
                        &routes[c0..c1],
                        |e| {
                            store.vram_slot(layer, e).ok_or_else(|| {
                                ModelError::Invalid(format!(
                                    "layer {layer}: expert {e} has no VRAM slot after resolving"
                                ))
                            })
                        },
                    )?
                };
                if n_groups > 0 {
                    // For a full single-chunk window (`c0 == 0 && count == rows`),
                    // `act` still holds `quantize_activations(x_base, act, n, rows)`
                    // from the router step. For a sub-chunk, re-quantize `count`
                    // rows so `ares_act_ds_offset(count * n)` matches.
                    let need_quant = c0 > 0 || count != rows as usize;
                    let stage_ptr =
                        self.verify.as_ref().expect("verify scratch").router_stage.as_ptr();
                    let out_chunk = moe_out_base.offset((c0 * n * 4) as u64);
                    // SAFETY: `pack_out` fits `rec_bytes`, `moe_contrib` fits
                    // `shape.hidden_bytes(count)`, `out_chunk` holds `count` rows
                    // initialized with `shared_down`, and every picked expert is
                    // committed in `table`.
                    unsafe {
                        if need_quant {
                            step.kernels.quantize_activations(
                                stream,
                                x_base.offset((c0 * n * 4) as u64),
                                act,
                                n as u32,
                                count as u32,
                            )?;
                        }
                        stream.copy_from_host(pack_out, stage_ptr, rec_bytes)?;
                        self.experts.experts_clamped(
                            stream,
                            &shape,
                            pool,
                            table,
                            None,
                            pack_out,
                            act,
                            moe_contrib,
                            out_chunk,
                            None,
                            count as u32,
                            Some(n_groups),
                            clamp_exp,
                        )?;
                    }
                }
            }
            if !picks.is_empty() {
                if sync_before_finish {
                    stream.synchronize()?;
                }
                self.store.finished(layer, &picks);
            }
            return Ok(());
        }
        // SAFETY: `moe_out_base` has room for all rows of the verify group.
        unsafe {
            stream.fill(moe_out_base.offset((c0 * n * 4) as u64), 0, count * n * 4)?;
        }
        let resident: std::collections::BTreeSet<u32> =
            picks.iter().copied().filter(|&expert| self.store.in_vram(layer, expert)).collect();
        let slot_bytes = shape.slot_bytes().ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: expert shape has no slot"))
        })?;
        let up_offset = shape.up_offset().ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: expert shape has no up offset"))
        })?;
        let down_offset = shape.down_offset().ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: expert shape has no down offset"))
        })?;
        let contrib_slot = |local_row: usize, pick_idx: usize| -> DevicePtr {
            moe_contrib.offset(((local_row * top_k + pick_idx) * n * 4) as u64)
        };
        for pass in 0..2 {
            if pass == 1 && missing > 0 {
                let wait_started = Instant::now();
                let deadline = wait_started + STORE_WAIT;
                let mut spins = 0u32;
                loop {
                    self.store.poll().map_err(store_error)?;
                    if picks.iter().all(|&expert| self.store.in_vram(layer, expert)) {
                        break;
                    }
                    if self.store.stats().failed_reads > failed_reads {
                        return Err(ModelError::Invalid(format!(
                            "DeepSeek-V4.1 expert store: reading the experts of layer {layer} failed"
                        )));
                    }
                    if Instant::now() >= deadline {
                        return Err(ModelError::Invalid(format!(
                            "DeepSeek-V4.1 expert store: timed out waiting for the experts of layer {layer}"
                        )));
                    }
                    verify_wait_backoff(&mut spins, deadline);
                }
                if let Some(b) = &mut self.breakdown {
                    b.store_spin(wait_started.elapsed());
                }
            }
            for (&expert, entries) in &groups {
                let is_resident = resident.contains(&expert);
                if is_resident != (pass == 0) {
                    continue;
                }
                let slot = self.store.vram_slot(layer, expert).ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "layer {layer}: expert {expert} has no VRAM slot after resolving"
                    ))
                })?;
                let base = pool.offset(u64::from(slot) * slot_bytes);
                let gate_ptr = base;
                let up_ptr = base.offset(up_offset);
                let down_ptr = base.offset(down_offset);
                let k = entries.len() as u32;
                let x_in = if k == 1 {
                    let local_row = entries[0].0;
                    x_base.offset(((c0 + local_row) * n * 4) as u64)
                } else {
                    for (m, &(local_row, _, _)) in entries.iter().enumerate() {
                        let src = x_base.offset(((c0 + local_row) * n * 4) as u64);
                        let dst = pack_x.offset((m * n * 4) as u64);
                        // SAFETY: `pack_x` holds `rows` rows of `n` f32 values.
                        unsafe {
                            stream.copy(dst, src, n * 4)?;
                        }
                    }
                    pack_x
                };
                let y_out =
                    if k == 1 { contrib_slot(entries[0].0, entries[0].1) } else { pack_out };
                // SAFETY: `x_in`, `act`, `gate`, `up`, `shared_act` and `y_out`
                // are sized for `rows >= k` rows of this layer's widths.
                unsafe {
                    step.kernels.quantize_activations(stream, x_in, act, n as u32, k)?;
                }
                self.verify_product_two_prepared(
                    step,
                    F32_EXPERTS,
                    shape.gate_ty,
                    gate_ptr,
                    gate,
                    ff as u32,
                    F32_EXPERTS,
                    shape.gate_ty,
                    up_ptr,
                    up,
                    ff as u32,
                    act,
                    n as u32,
                    k,
                )?;
                // SAFETY: `gate`/`up` hold `k * ff` f32 values and `shared_act`
                // holds the prepared layout for `k * ff`.
                unsafe {
                    self.ds4.swiglu_clamp_quant(
                        stream,
                        gate,
                        up,
                        clamp_exp,
                        shared_act,
                        ff as u32 * k,
                    )?;
                }
                self.verify_product_of_prepared(
                    step,
                    F32_EXPERTS,
                    shape.down_ty,
                    down_ptr,
                    shared_act,
                    y_out,
                    ff as u32,
                    n as u32,
                    k,
                )?;
                if k > 1 {
                    for (m, &(local_row, pick_idx, _)) in entries.iter().enumerate() {
                        let src = pack_out.offset((m * n * 4) as u64);
                        let dst = contrib_slot(local_row, pick_idx);
                        // SAFETY: both extents hold one row of `n` f32 values.
                        unsafe {
                            stream.copy(dst, src, n * 4)?;
                        }
                    }
                }
            }
        }
        // Add each row's routed contributions in pick order so residency never
        // alters summation order, then add the shared expert with weight 1.
        // SAFETY: every contribution was written on this stream above.
        unsafe {
            for (local_row, (_, weights)) in routes[c0..c1].iter().enumerate() {
                let out_row = moe_out_base.offset(((c0 + local_row) * n * 4) as u64);
                let shared_row = shared_out_base.offset(((c0 + local_row) * n * 4) as u64);
                for (pick_idx, &weight) in weights.iter().enumerate() {
                    self.ds4.weighted_add_f32(
                        stream,
                        out_row,
                        contrib_slot(local_row, pick_idx),
                        n as u32,
                        weight,
                    )?;
                }
                self.ds4.weighted_add_f32(stream, out_row, shared_row, n as u32, 1.0)?;
            }
        }
        if !picks.is_empty() {
            if sync_before_finish {
                stream.synchronize()?;
            }
            self.store.finished(layer, &picks);
        }
        Ok(())
    }

    /// Runs one eligible verify window of `rows` rows starting at step row
    /// `r0` with the decode-exact batched path. All rows become exact in the
    /// same order as the serial row loop; fallbacks never enter here.
    pub(super) fn enqueue_verify_group(
        &mut self,
        step: &StepContext<'_, B>,
        r0: usize,
        rows: u32,
        metas: &[RowMeta],
    ) -> Result<(), ModelError> {
        let frame = self.verify.as_ref().expect("verify scratch").frame;
        debug_assert!(rows <= frame.rows);
        debug_assert!(
            frame.window_deltas >= rows as u64 * self.config.n_layer as u64 * frame.cell_bytes
        );
        debug_assert!(
            frame.pending_deltas
                >= rows as u64 * frame.pending_sources as u64 * frame.pending_row_bytes
        );
        let stream = step.stream;
        let n = self.config.n_embd;
        let hc = self.config.hyper_connection.count;
        let n_layer = self.config.n_layer;
        let eps = self.config.rms_eps;
        let hc_eps = self.config.hyper_connection.epsilon;
        let wide = self.config.wide();
        let sinkhorn = self.config.hyper_connection.sinkhorn_iterations as u32;
        let n_mix = hc * (2 + hc);
        let n_head = self.config.attention.n_head;
        let head_dim = self.config.attention.head_dim;
        let rope_dim = self.config.attention.rope_dim;
        let q_lora = self.config.attention.q_lora_rank;
        let output_groups = self.config.attention.output_groups;
        let output_lora_rank = self.config.attention.output_lora_rank;
        let o_lora = output_groups * output_lora_rank;
        let group_cols = n_head * head_dim / output_groups;
        let q_dim = n_head * head_dim;
        let indexer_heads = self.config.attention.indexer.n_head as u32;
        let indexer_key_dim = self.config.attention.indexer.key_dim as u32;
        let ix_dim = (indexer_heads * indexer_key_dim) as u64;
        let ff = self.config.experts.ff;
        let n_experts = self.config.experts.count;
        let weights_scale = self.config.experts.weights_scale;
        let output_norm = self.layout.output_norm;
        let output = self.layout.output;
        let slot = metas[r0].slot;

        let h = self.verify_at(frame.h);
        let h2 = self.verify_at(frame.h2);
        let mixes = self.verify_at(frame.mixes);
        let pre_lag = self.verify_at(frame.pre_lag);
        let pre_a = self.verify_at(frame.pre_a);
        let post = self.verify_at(frame.post);
        let comb = self.verify_at(frame.comb);
        let x = self.verify_at(frame.x);
        let qr = self.verify_at(frame.qr);
        let qr_norm = self.verify_at(frame.qr_norm);
        let q = self.verify_at(frame.q);
        let kv = self.verify_at(frame.kv);
        let o = self.verify_at(frame.o);
        let joined = self.verify_at(frame.joined);
        let attn_out = self.verify_at(frame.attn_out);
        let moe_out = self.verify_at(frame.moe_out);
        let moe_contrib = self.verify_at(frame.moe_contrib);
        let pack_out = self.verify_at(frame.pack_out);
        let shared_out = self.verify_at(frame.shared_out);
        let router_logits = self.verify_at(frame.router_logits);
        let gate = self.verify_at(frame.gate);
        let up = self.verify_at(frame.up);
        let shared_act = self.verify_at(frame.shared_act);
        let act = self.verify_at(frame.act);
        let gather = self.verify_at(frame.gather);
        let part = self.verify_at(frame.part);
        let iq_buf = self.verify_at(frame.iq);
        let rope_win = self.verify_at(frame.rope_win);
        let rope_comp = self.verify_at(frame.rope_comp);
        let rope_ix = self.verify_at(frame.rope_ix);
        let cells_base = self.verify_at(frame.cells);
        let masks_base = self.verify_at(frame.masks);
        let delta_old = self.verify_at(frame.delta_old);
        let delta_new = self.verify_at(frame.delta_new);
        let pending_old = self.verify_at(frame.pending_old);
        let pending_new = self.verify_at(frame.pending_new);
        let cell_bytes = frame.cell_bytes;
        let pending_row_bytes = frame.pending_row_bytes;
        let pending_sources = frame.pending_sources as usize;
        let selection_cells_bytes = self.selection.cells_bytes;
        let selection_mask_bytes = self.selection.mask_bytes;

        // Embeddings and initial pre gates for every row of the window.
        let embed_at = r0 as u64 * n as u64 * 4;
        // SAFETY: the staged embedding rows and `h` hold `rows` rows; `pre_lag`
        // has `rows * 8` values.
        unsafe {
            self.ds4.embed_streams(
                stream,
                self.embed_dev.ptr().offset(embed_at),
                h,
                rows,
                n as u32,
                hc as u32,
            )?;
            self.ds4.init_pre(stream, pre_lag, rows, hc as u32)?;
        }

        // Rotary tables for the window's positions, one row per position.
        let pos_ptr = self.positions_dev.ptr().offset(r0 as u64 * 4);
        let scaling = self.config.attention.rope_scaling.clone();
        let compress_base = self.config.attention.compress_rope_freq_base;
        let rope = self.config.attention.rope_dim as u32;
        // SAFETY: the three tables hold `rows` rows of `rope_dim / 2` pairs,
        // the positions hold `rows` i32 values, and the frequency buffers hold
        // `rope_dim / 2` doubles.
        unsafe {
            self.ds4.rope_table_f64(
                stream,
                pos_ptr,
                rope_win,
                rope,
                rows,
                self.rope_freq_window.ptr(),
            )?;
            self.ds4.rope_table_f64(
                stream,
                pos_ptr,
                rope_comp,
                rope,
                rows,
                self.rope_freq_comp.ptr(),
            )?;
            self.ds4.indexer_rope_table(
                stream,
                pos_ptr,
                rope_ix,
                rope,
                rows,
                compress_base,
                scaling.factor,
                scaling.original_context as u32,
                scaling.beta_fast,
                scaling.beta_slow,
            )?;
        }

        let mut selected = vec![Selected::default(); rows as usize];
        let tap_rows: Vec<Option<u32>> =
            (0..rows as usize).map(|j| self.verify_tap_row(r0 + j, metas.len())).collect();

        for layer in 0..n_layer {
            self.take_prefetch(layer)?;
            let lw = self.layout.layers[layer].clone();
            let ratio = self.config.attention.compress_ratios[layer];
            let is_indexer_source = self.config.attention.is_indexer_source(layer);
            let clamp_shexp = self.config.swiglu_clamp_shexp[layer];

            // DSpark taps capture the mean of the residual streams before the
            // layer's work, as the serial row path does.
            if let Some(ds) = self.dspark.as_ref()
                && let Some(tap) = ds.tap_index(layer)
            {
                for (j, tr) in tap_rows.iter().enumerate() {
                    let Some(tr) = *tr else { continue };
                    let out = ds.tap_ptr(tap, tr);
                    let h_row = h.offset(j as u64 * wide as u64 * 4);
                    // SAFETY: `h_row` holds the row's `hc` streams and `out`
                    // one row of `n` values.
                    unsafe {
                        self.ds4.hc_mean(stream, h_row, out, 1, n as u32, hc as u32)?;
                    }
                }
            }

            // Engram rows update their residual streams in row order.
            if let Some(ef) = lw.engram {
                for j in 0..rows as usize {
                    let h_row = h.offset(j as u64 * wide as u64 * 4);
                    self.verify_engram_row(step, ef, r0 + j, metas.len(), h_row)?;
                }
            }

            // Attention hyper-connection half and input norm for all rows.
            // SAFETY: the buffers are sized for `rows` rows by `VerifyFrame`.
            unsafe {
                self.ds4.hc_mix(
                    stream,
                    h,
                    self.mat(&lw.hc_attn_fn),
                    wide as u32,
                    n_mix as u32,
                    rows,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_attn_scale),
                    self.dense(lw.hc_attn_base),
                    hc as u32,
                    sinkhorn,
                    hc_eps,
                    rows,
                    pre_a,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h,
                    pre_lag,
                    self.dense(lw.attn_norm),
                    n as u32,
                    hc as u32,
                    rows,
                    eps,
                    x,
                )?;
            }

            // Dense attention projections over all rows with the decode
            // kernels (`n_batch = rows`, bit-identical per row).
            // SAFETY: x, qr, qr_norm, q, kv and act are sized for `rows` rows
            // and the widths of the matrices.
            unsafe {
                step.kernels.quantize_activations(stream, x, act, n as u32, rows)?;
            }
            self.verify_product_two_prepared(
                step,
                F32_Q_A,
                lw.q_a.ty,
                self.mat(&lw.q_a),
                qr,
                lw.q_a.n_out,
                F32_KV,
                lw.kv.ty,
                self.mat(&lw.kv),
                kv,
                lw.kv.n_out,
                act,
                lw.q_a.n_in,
                rows,
            )?;
            // SAFETY: qr, qr_norm, q and kv hold `rows` rows of their vectors.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    qr,
                    rows,
                    q_lora as u32,
                    q_lora as u64,
                    Some(self.dense(lw.q_a_norm)),
                    eps,
                    0,
                    1,
                    None,
                    false,
                    0,
                    Some(qr_norm),
                    q_lora as u64,
                )?;
                step.kernels.quantize_activations(stream, qr_norm, act, q_lora as u32, rows)?;
            }
            self.verify_product_of_prepared(
                step,
                F32_Q_B,
                lw.q_b.ty,
                self.mat(&lw.q_b),
                act,
                q,
                lw.q_b.n_in,
                lw.q_b.n_out,
                rows,
            )?;
            let rope_q = if ratio > 0 { rope_comp } else { rope_win };
            // SAFETY: q holds `rows * n_head` vectors of `head_dim` values and
            // kv `rows` vectors; the rope table has `rows` rows.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    q,
                    rows * n_head as u32,
                    head_dim as u32,
                    head_dim as u64,
                    None,
                    eps,
                    rope_dim as u32,
                    n_head as u32,
                    Some(rope_q),
                    false,
                    0,
                    None,
                    0,
                )?;
                self.ds4.finish_exact(
                    stream,
                    kv,
                    rows,
                    head_dim as u32,
                    head_dim as u64,
                    Some(self.dense(lw.kv_a_norm)),
                    eps,
                    rope_dim as u32,
                    1,
                    Some(rope_q),
                    false,
                    1,
                    None,
                    0,
                )?;
            }
            let iq = if ratio > 0 && is_indexer_source {
                let ix = lw.indexer.ok_or_else(|| {
                    ModelError::Invalid(format!(
                        "layer {layer}: indexer source has no indexer weights"
                    ))
                })?;
                self.verify_product_of_prepared(
                    step,
                    F32_INDEXER,
                    ix.q_b.ty,
                    self.mat(&ix.q_b),
                    act,
                    iq_buf,
                    ix.q_b.n_in,
                    ix.q_b.n_out,
                    rows,
                )?;
                // SAFETY: iq_buf holds `rows * n_head * key_dim` values and
                // rope_ix has `rows` rows of rotary pairs.
                unsafe {
                    self.ds4.indexer_query_finish(
                        stream,
                        iq_buf,
                        rope_ix,
                        iq_buf,
                        rows,
                        indexer_heads,
                        indexer_key_dim,
                        rope_dim as u32,
                    )?;
                }
                Some(iq_buf)
            } else {
                None
            };

            // Stateful attention, compressor, selection and window writes in
            // row order inside the layer.
            for (j, selected_row) in selected.iter_mut().enumerate().take(rows as usize) {
                let r = r0 + j;
                let meta = &metas[r];
                let x_row = x.offset(j as u64 * n as u64 * 4);
                let q_row = q.offset(j as u64 * q_dim as u64 * 4);
                let kv_row = kv.offset(j as u64 * head_dim as u64 * 4);
                let o_row = o.offset(j as u64 * q_dim as u64 * 4);
                let iq_row = iq.map(|base| base.offset(j as u64 * ix_dim * 4));
                let cells_out = cells_base.offset(j as u64 * selection_cells_bytes);
                let mask_out = masks_base.offset(j as u64 * selection_mask_bytes);
                let window_off = ((j * n_layer + layer) as u64) * cell_bytes;
                self.verify_copy_window_to_delta(
                    stream, slot, layer, meta.pos, delta_old, window_off,
                )?;
                let pending_index = self.verify_pending_index(layer);
                let save_pending =
                    pending_index.is_some() && ratio > 1 && meta.pos.is_multiple_of(2);
                let pending_off = pending_index
                    .map(|index| ((j * pending_sources + index) as u64) * pending_row_bytes)
                    .unwrap_or(0);
                if save_pending {
                    self.verify_copy_pending_to_delta(
                        stream,
                        slot,
                        layer,
                        pending_old,
                        pending_off,
                    )?;
                }
                self.verify_attention_row(
                    step,
                    r,
                    j,
                    layer,
                    &lw,
                    ratio,
                    slot,
                    meta.pos,
                    meta.replay,
                    x_row,
                    q_row,
                    kv_row,
                    iq_row,
                    o_row,
                    cells_out,
                    mask_out,
                    selected_row,
                )?;
                self.verify_copy_window_to_delta(
                    stream, slot, layer, meta.pos, delta_new, window_off,
                )?;
                if save_pending {
                    self.verify_copy_pending_to_delta(
                        stream,
                        slot,
                        layer,
                        pending_new,
                        pending_off,
                    )?;
                }
            }

            // Exact output finish of every row's attention vector.
            // SAFETY: o holds `rows * n_head` vectors of `head_dim` values.
            unsafe {
                self.ds4.finish_exact(
                    stream,
                    o,
                    rows * n_head as u32,
                    head_dim as u32,
                    head_dim as u64,
                    None,
                    eps,
                    rope_dim as u32,
                    n_head as u32,
                    Some(rope_q),
                    true,
                    1,
                    None,
                    0,
                )?;
            }
            // Grouped output projection over all rows.
            let output_row_bytes = lw.output_a.row_bytes();
            for g in 0..output_groups {
                let weight = self
                    .mat(&lw.output_a)
                    .offset(g as u64 * output_lora_rank as u64 * output_row_bytes);
                // SAFETY: gather and part hold `rows` rows of the group's input
                // and output; act holds their prepared form.
                unsafe {
                    self.ds4.copy_strided(
                        stream,
                        o,
                        gather,
                        rows,
                        q_dim as u32,
                        (g * group_cols) as u32,
                        group_cols as u32,
                        group_cols as u32,
                        0,
                    )?;
                    step.kernels.quantize_activations(
                        stream,
                        gather,
                        act,
                        group_cols as u32,
                        rows,
                    )?;
                }
                self.verify_product_of_prepared(
                    step,
                    F32_OUTPUT_A,
                    lw.output_a.ty,
                    weight,
                    act,
                    part,
                    group_cols as u32,
                    output_lora_rank as u32,
                    rows,
                )?;
                // SAFETY: part holds `rows` rows of `output_lora_rank` values;
                // joined has room for `rows * o_lora` values.
                unsafe {
                    self.ds4.copy_strided(
                        stream,
                        part,
                        joined,
                        rows,
                        output_lora_rank as u32,
                        0,
                        output_lora_rank as u32,
                        o_lora as u32,
                        (g * output_lora_rank) as u32,
                    )?;
                }
            }
            // SAFETY: joined holds `rows * o_lora` values and attn_out
            // `rows * n`; both have `rows` rows.
            unsafe {
                step.kernels.quantize_activations(stream, joined, act, o_lora as u32, rows)?;
            }
            self.verify_product_of_prepared(
                step,
                F32_OUTPUT_B,
                lw.output_b.ty,
                self.mat(&lw.output_b),
                act,
                attn_out,
                o_lora as u32,
                n as u32,
                rows,
            )?;

            // Hyper-connection post, FFN mix and FFN input norm for all rows.
            // SAFETY: all buffers are sized for `rows` rows by `VerifyFrame`.
            unsafe {
                self.ds4.hc_post(stream, attn_out, h, post, comb, n as u32, hc as u32, rows, h2)?;
                self.ds4.hc_mix(
                    stream,
                    h2,
                    self.mat(&lw.hc_ffn_fn),
                    wide as u32,
                    n_mix as u32,
                    rows,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_ffn_scale),
                    self.dense(lw.hc_ffn_base),
                    hc as u32,
                    sinkhorn,
                    hc_eps,
                    rows,
                    pre_lag,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h2,
                    pre_a,
                    self.dense(lw.ffn_norm),
                    n as u32,
                    hc as u32,
                    rows,
                    eps,
                    x,
                )?;
            }

            // Router: f32 exact by default (avoiding Turing's 1/32 FP64 rate),
            // f64 only when `ARES_DS4_EXACT=1`.
            // SAFETY: x, act and router_logits are sized for `rows` rows.
            unsafe {
                step.kernels.quantize_activations(stream, x, act, n as u32, rows)?;
                if exact_mode() == 1 {
                    self.ds4.matvec_precise(
                        stream,
                        lw.router.ty,
                        self.mat(&lw.router),
                        act,
                        router_logits,
                        lw.router.n_in,
                        lw.router.n_out,
                        rows,
                    )?;
                } else {
                    step.kernels.matvec_exact(
                        stream,
                        lw.router.ty,
                        self.mat(&lw.router),
                        act,
                        router_logits,
                        lw.router.n_in,
                        lw.router.n_out,
                        rows,
                    )?;
                }
            }
            let router_bytes = rows as usize * n_experts * 4;
            let (stage_ptr, stage_len) = {
                let stage = &mut self.verify.as_mut().expect("verify scratch").router_stage;
                (stage.as_mut_ptr(), stage.len())
            };
            // SAFETY: the pinned router stage holds `router_bytes` and is not
            // rewritten until the host reads it after `router_event` completes.
            unsafe {
                stream.copy_to_host(stage_ptr, router_logits, router_bytes)?;
            }
            // Record completion of the router readback before launching the
            // shared expert so the GPU computes `shared_*` while the host
            // sorts the router picks, runs pruning and starts tier reads.
            self.router_event.record(stream)?;
            let shape = lw.expert_shape;
            let moe_contrib_bytes =
                u64::from(frame.rows) * self.config.experts.used as u64 * n as u64 * 4;
            let pack_out_bytes = u64::from(frame.rows) * n as u64 * 4;
            let fused_ok = fused_experts_enabled()
                && exact_mode() == 0
                && !f32_selected(F32_EXPERTS)
                && shape.check().is_ok()
                && shape.hidden_bytes(rows) <= moe_contrib_bytes
                && shape.record_bytes(rows) <= pack_out_bytes
                && (shape.record_bytes(rows) as usize) <= stage_len;
            // Shared expert over all rows: writes directly into `moe_out` when
            // `fused_ok` is true so `experts_clamped` adds routed experts in
            // place without a zero-fill or extra addition pass.
            self.verify_product_two_prepared(
                step,
                F32_SHARED,
                lw.shared_gate.ty,
                self.mat(&lw.shared_gate),
                gate,
                lw.shared_gate.n_out,
                F32_SHARED,
                lw.shared_up.ty,
                self.mat(&lw.shared_up),
                up,
                lw.shared_up.n_out,
                act,
                lw.shared_gate.n_in,
                rows,
            )?;
            // SAFETY: gate and up hold `rows * ff` values and shared_act the
            // activation layout of that many values.
            unsafe {
                self.ds4.swiglu_clamp_quant(
                    stream,
                    gate,
                    up,
                    clamp_shexp,
                    shared_act,
                    ff as u32 * rows,
                )?;
            }
            self.verify_product_of_prepared(
                step,
                F32_SHARED,
                lw.shared_down.ty,
                self.mat(&lw.shared_down),
                shared_act,
                if fused_ok { moe_out } else { shared_out },
                ff as u32,
                n as u32,
                rows,
            )?;
            self.enqueue_prefetch_rows(step, layer, &shape, act, rows);
            let sync_started = Instant::now();
            self.router_event.synchronize()?;
            if let Some(b) = &mut self.breakdown {
                b.router_sync(sync_started.elapsed());
            }
            let top_k_route = shape.top_k as usize;
            let has_prune = self.prune.is_some();
            let mut routes: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(rows as usize);
            let mut raw_routes: Vec<crate::deepseek41::prune::RawVerifyRow> =
                if has_prune { Vec::with_capacity(rows as usize) } else { Vec::new() };
            let mut scores_scratch: Vec<f32> = Vec::with_capacity(n_experts);
            let mut biased_scratch: Vec<f32> = Vec::with_capacity(n_experts);
            let mut order: Vec<usize> = Vec::with_capacity(n_experts);
            let softplus = |x: f64| if x > 34.0 { x } else { x.exp().ln_1p() };
            {
                let stage = &self.verify.as_ref().expect("verify scratch").router_stage;
                let bias = &self.router_bias_host[layer];
                for r in 0..rows as usize {
                    let at = r * n_experts * 4;
                    scores_scratch.clear();
                    for i in 0..n_experts {
                        let q = at + i * 4;
                        let v = f32::from_le_bytes([
                            stage[q],
                            stage[q + 1],
                            stage[q + 2],
                            stage[q + 3],
                        ]);
                        scores_scratch.push(softplus(f64::from(v)).sqrt() as f32);
                    }
                    biased_scratch.clear();
                    biased_scratch
                        .extend(scores_scratch.iter().zip(bias).map(|(&score, &b)| score + b));
                    order.clear();
                    order.extend(0..n_experts);
                    order.sort_by(|&i, &j| {
                        biased_scratch[j].total_cmp(&biased_scratch[i]).then(i.cmp(&j))
                    });
                    let picked = &order[..top_k_route];
                    let sum: f64 = picked.iter().map(|&i| f64::from(scores_scratch[i])).sum();
                    let ids: Vec<u32> = picked.iter().map(|&i| i as u32).collect();
                    let weights: Vec<f32> = picked
                        .iter()
                        .map(|&i| {
                            (f64::from(scores_scratch[i]) / (sum + 1e-20)
                                * f64::from(weights_scale)) as f32
                        })
                        .collect();
                    self.usage.record_routes(layer, &ids, &weights);
                    if has_prune {
                        raw_routes.push((
                            ids,
                            weights,
                            scores_scratch.clone(),
                            biased_scratch.clone(),
                        ));
                    } else {
                        routes.push((ids, weights));
                    }
                }
            }
            if self.prune.is_some() {
                self.prepare_prune_layer(layer);
                let prune = self.prune.as_ref().expect("checked above");
                let at = layer * n_experts;
                let mask = &prune.mask_bytes[at..at + n_experts];
                let (pruned_rows, picks, touched, stood_in) =
                    crate::deepseek41::prune::prune_verify_rows(
                        &prune.setup.prune,
                        &prune.policy,
                        mask,
                        prune.setup.near.as_deref(),
                        layer,
                        &raw_routes,
                        weights_scale,
                    )
                    .map_err(ModelError::Invalid)?;
                for row in &pruned_rows {
                    routes.push(crate::deepseek41::prune::compact_pruned_row(row));
                }
                if let Some(prune) = &mut self.prune {
                    prune.stats.picks += picks;
                    prune.stats.touched += touched;
                    prune.stats.stood_in += stood_in;
                }
            }
            if let Some(prefetch) = self.prefetch.as_mut() {
                let mut actual: Vec<u32> = Vec::with_capacity(routes.len() * top_k_route);
                for (ids, _) in &routes {
                    actual.extend_from_slice(ids);
                }
                actual.sort_unstable();
                actual.dedup();
                prefetch.observe_actual(layer, &actual);
                prefetch.remember(layer, &actual);
            }

            // Routed experts are chunked into maximal row ranges whose union of
            // unique experts fits in the layer's VRAM slots, so RAM/SSD reads
            // overlap across the verify window and shared experts are computed
            // once while keeping per-row outputs exact.
            let room = self.store.slots(layer).0.max(1);
            let mut c0 = 0usize;
            while c0 < rows as usize {
                let mut union: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                let mut c1 = c0;
                while c1 < rows as usize {
                    let row_ids = &routes[c1].0;
                    let mut extra = 0usize;
                    for (i, &e) in row_ids.iter().enumerate() {
                        if !union.contains(&e) && !row_ids[..i].contains(&e) {
                            extra += 1;
                        }
                    }
                    if c1 > c0 && union.len() + extra > room {
                        break;
                    }
                    for &e in row_ids {
                        union.insert(e);
                    }
                    c1 += 1;
                }
                self.store.device_mut(0).fence(stream).map_err(store_error)?;
                let has_more_chunks = c1 < rows as usize;
                self.verify_moe_routed_chunk(
                    step,
                    layer,
                    rows,
                    fused_ok,
                    has_more_chunks,
                    x,
                    moe_out,
                    shared_out,
                    attn_out,
                    pack_out,
                    moe_contrib,
                    gate,
                    up,
                    shared_act,
                    act,
                    &routes,
                    c0,
                    c1,
                )?;
                c0 = c1;
            }
            // SAFETY: moe_out and h2 are both `rows * hc * n` / `rows * n`.
            unsafe {
                self.ds4.hc_post(stream, moe_out, h2, post, comb, n as u32, hc as u32, rows, h)?;
            }
        }

        // Final norm and output head. The head's exact precise kernel takes
        // the window's rows in one batch when their logit ordinals are
        // contiguous; otherwise each row is one exact launch.
        // SAFETY: h and pre_lag hold `rows` rows; x receives `rows * n` values.
        unsafe {
            self.ds4.hc_pre_norm(
                stream,
                h,
                pre_lag,
                self.dense(output_norm),
                n as u32,
                hc as u32,
                rows,
                eps,
                x,
            )?;
        }
        let ordinals: Vec<u32> = metas[r0..r0 + rows as usize]
            .iter()
            .map(|meta| meta.wanted.expect("eligible window rows want logits"))
            .collect();
        let contiguous = ordinals
            .iter()
            .enumerate()
            .all(|(j, &ordinal)| Some(ordinal) == ordinals[0].checked_add(j as u32));
        let logits_base = self.at(self.frame.logits);
        let n_vocab = self.config.n_vocab as u32;
        if contiguous {
            // SAFETY: x, act and the logits rows are sized for the window.
            unsafe {
                step.kernels.quantize_activations(stream, x, act, output.n_in, rows)?;
                let dst = logits_base.offset(ordinals[0] as u64 * n_vocab as u64 * 4);
                if exact_mode() == 1 {
                    self.ds4.matvec_precise(
                        stream,
                        output.ty,
                        self.mat(&output),
                        act,
                        dst,
                        output.n_in,
                        output.n_out,
                        rows,
                    )?;
                } else {
                    step.kernels.matvec_exact(
                        stream,
                        output.ty,
                        self.mat(&output),
                        act,
                        dst,
                        output.n_in,
                        output.n_out,
                        rows,
                    )?;
                }
            }
        } else {
            for (j, &ordinal) in ordinals.iter().enumerate() {
                let x_row = x.offset(j as u64 * n as u64 * 4);
                // SAFETY: one row of x and its logits slot.
                unsafe {
                    step.kernels.quantize_activations(stream, x_row, act, output.n_in, 1)?;
                    let dst = logits_base.offset(ordinal as u64 * n_vocab as u64 * 4);
                    if exact_mode() == 1 {
                        self.ds4.matvec_precise(
                            stream,
                            output.ty,
                            self.mat(&output),
                            act,
                            dst,
                            output.n_in,
                            output.n_out,
                            1,
                        )?;
                    } else {
                        step.kernels.matvec_exact(
                            stream,
                            output.ty,
                            self.mat(&output),
                            act,
                            dst,
                            output.n_in,
                            output.n_out,
                            1,
                        )?;
                    }
                }
            }
        }

        // Fill DSpark's per-row rollback snapshots from the state deltas. The
        // canonical state holds every row; walk the rows backwards, snapshot
        // and undo each row's writes to the window cells and pending inputs,
        // then reapply the new values so the canonical state stays final.
        if let Some(ds) = self.dspark.as_ref() {
            let slot_state = self.state.ptr().offset(u64::from(slot) * self.slot_stride);
            for j in (0..rows as usize).rev() {
                ds.snapshot_state(stream, slot_state, slot, j as u32, self.slot_stride)?;
                let meta = &metas[r0 + j];
                for layer in 0..n_layer {
                    let window_off = ((j * n_layer + layer) as u64) * cell_bytes;
                    self.verify_copy_window_from_delta(
                        stream, slot, layer, meta.pos, delta_old, window_off,
                    )?;
                }
                for layer in 0..n_layer {
                    let Some(index) = self.verify_pending_index(layer) else { continue };
                    let ratio = self.config.attention.compress_ratios[layer];
                    if ratio > 1 && meta.pos.is_multiple_of(2) {
                        let off = ((j * pending_sources + index) as u64) * pending_row_bytes;
                        self.verify_copy_pending_from_delta(stream, slot, layer, pending_old, off)?;
                    }
                }
            }
            for j in 0..rows as usize {
                let meta = &metas[r0 + j];
                for layer in 0..n_layer {
                    let window_off = ((j * n_layer + layer) as u64) * cell_bytes;
                    self.verify_copy_window_from_delta(
                        stream, slot, layer, meta.pos, delta_new, window_off,
                    )?;
                }
                for layer in 0..n_layer {
                    let Some(index) = self.verify_pending_index(layer) else { continue };
                    let ratio = self.config.attention.compress_ratios[layer];
                    if ratio > 1 && meta.pos.is_multiple_of(2) {
                        let off = ((j * pending_sources + index) as u64) * pending_row_bytes;
                        self.verify_copy_pending_from_delta(stream, slot, layer, pending_new, off)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn verify_tap_row(&self, r: usize, metas_len: usize) -> Option<u32> {
        let ds = self.dspark.as_ref()?;
        let keep = metas_len.min(ds.config().window);
        let base = metas_len - keep;
        (r >= base && r - base < ds.tap_rows() as usize).then_some((r - base) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::small_config;

    #[test]
    fn the_verify_frame_is_aligned_and_sized_for_every_row() {
        let config = small_config(4, false);
        let frame = VerifyFrame::new(&config, 128, 8);
        assert_eq!(frame.rows, 8);
        assert!(frame.bytes > 0);
        assert_eq!(frame.bytes % ALIGN, 0);
        assert!(frame.delta_old + frame.window_deltas <= frame.delta_new);
        assert!(frame.delta_new + frame.window_deltas <= frame.pending_old);
        assert!(frame.pending_old + frame.pending_deltas <= frame.pending_new);
        assert!(frame.pending_new + frame.pending_deltas <= frame.bytes);
        let small = VerifyFrame::new(&config, 128, 2);
        assert_eq!(small.rows, 2);
        assert!(small.bytes < frame.bytes);
        let capped = VerifyFrame::new(&config, 128, 64);
        assert_eq!(capped.rows, VERIFY_MAX_ROWS);
        assert_eq!(pinned_bytes(&config, 1), 0);
        assert!(pinned_bytes(&config, 8) >= 16);
    }

    #[test]
    fn multi_row_route_record_encodes_shared_and_pruned_picks() {
        let top_k = 3usize;
        let routes = vec![
            (vec![7, 2, 7], vec![0.4f32, 0.3, 0.1]), // duplicate expert merged
            (vec![], vec![]),                        // fully pruned row
            (vec![2, 9], vec![0.6f32, 0.4]),         // partially pruned row
        ];
        let cap = routes.len() * top_k;
        let mut buf = vec![0xAAu8; 16 + 8 * cap + 48 * cap];
        let n_groups = encode_verify_route_record(&mut buf, top_k, &routes, |e| Ok(e + 100))
            .expect("encode route record");
        assert_eq!(n_groups, 3);
        let u32_at = |at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
        let f32_at = |at: usize| f32::from_bits(u32_at(at));
        assert_eq!(u32_at(0), 1);
        assert_eq!(u32_at(4), 3);
        assert_eq!(u32_at(8), 0);
        assert_eq!(u32_at(12), cap as u32);
        // Groups are sorted ascending: expert 2 (rows 0, 2), expert 7 (row 0), expert 9 (row 2).
        let g0 = 16 + 8 * cap;
        assert_eq!(u32_at(g0), 2);
        assert_eq!(u32_at(g0 + 4), 102);
        assert_eq!(u32_at(g0 + 8), 0b101);
        assert_eq!(u32_at(g0 + 12), 0);
        assert!((f32_at(g0 + 16) - 0.3).abs() < 1e-6);
        assert_eq!(f32_at(g0 + 20), 0.0);
        assert!((f32_at(g0 + 24) - 0.6).abs() < 1e-6);

        let g1 = g0 + 48;
        assert_eq!(u32_at(g1), 7);
        assert_eq!(u32_at(g1 + 4), 107);
        assert_eq!(u32_at(g1 + 8), 0b001);
        assert_eq!(u32_at(g1 + 12), 2);
        assert!((f32_at(g1 + 16) - 0.5).abs() < 1e-6);

        let g2 = g0 + 96;
        assert_eq!(u32_at(g2), 9);
        assert_eq!(u32_at(g2 + 4), 109);
        assert_eq!(u32_at(g2 + 8), 0b100);
        assert_eq!(u32_at(g2 + 12), 3);
        assert!((f32_at(g2 + 24) - 0.4).abs() < 1e-6);
    }

    #[test]
    fn verify_wait_action_progresses_from_spin_to_yield_to_capped_sleep() {
        let mut spins = 0u32;
        let long = Duration::from_secs(1);
        for _ in 0..VERIFY_SPIN_ITERS {
            assert_eq!(verify_wait_action(&mut spins, long), WaitAction::Spin);
        }
        for _ in VERIFY_SPIN_ITERS..VERIFY_YIELD_ITERS {
            assert_eq!(verify_wait_action(&mut spins, long), WaitAction::Yield);
        }
        assert_eq!(
            verify_wait_action(&mut spins, long),
            WaitAction::Sleep(Duration::from_micros(25))
        );
        assert_eq!(
            verify_wait_action(&mut spins, long),
            WaitAction::Sleep(Duration::from_micros(50))
        );
        assert_eq!(
            verify_wait_action(&mut spins, long),
            WaitAction::Sleep(Duration::from_micros(100))
        );
        assert_eq!(
            verify_wait_action(&mut spins, long),
            WaitAction::Sleep(Duration::from_micros(200))
        );
        assert_eq!(
            verify_wait_action(&mut spins, long),
            WaitAction::Sleep(Duration::from_micros(200))
        );
        assert_eq!(
            verify_wait_action(&mut spins, Duration::from_micros(40)),
            WaitAction::Sleep(Duration::from_micros(40))
        );
        assert_eq!(
            verify_wait_action(&mut spins, Duration::ZERO),
            WaitAction::Sleep(Duration::ZERO)
        );
        let mut saturated = u32::MAX;
        assert_eq!(
            verify_wait_action(&mut saturated, long),
            WaitAction::Sleep(Duration::from_micros(200))
        );
        assert_eq!(saturated, u32::MAX);
        let mut smoke = VERIFY_YIELD_ITERS;
        verify_wait_backoff(&mut smoke, Instant::now());
        assert_eq!(smoke, VERIFY_YIELD_ITERS + 1);
    }
}
