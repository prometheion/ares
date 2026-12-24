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

use std::time::Instant;

use ares_gpu::{
    DeepSeek41Kernels as _, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, Kernels as _,
    PinnedBuffer as _, Stream as _,
};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::load::cache_geometry;
use crate::deepseek41::runtime::select;

const ALIGN: u64 = 256;

/// The most rows of one class of a batched verification window.
pub(super) const VERIFY_MAX_ROWS: u32 = 8;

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
        let delta_old = align_up(&mut c, window_deltas);
        let delta_new = align_up(&mut c, window_deltas);
        let pending_old = align_up(&mut c, pending_deltas);
        let pending_new = align_up(&mut c, pending_deltas);
        let bytes = c.next_multiple_of(ALIGN).max(ALIGN);
        let router_stage_bytes = (rows * n_experts * 4).max(16);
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
            bytes,
        }
    }
}

/// The device scratch and pinned router staging of the batched verification
/// path.
pub(super) struct VerifyRuntime<B: crate::mixture::MixtureGpu> {
    pub(super) frame: VerifyFrame,
    pub(super) scratch: B::DeviceBuffer,
    pub(super) router_stage: B::PinnedBuffer,
}

impl<B: crate::mixture::MixtureGpu> VerifyRuntime<B> {
    pub(super) fn new(device: &B::Device, frame: VerifyFrame) -> Result<Self, ModelError> {
        let scratch = B::DeviceBuffer::new(device, frame.bytes)?;
        let router_stage = B::PinnedBuffer::new(device, frame.router_stage_bytes as usize)?;
        Ok(Self { frame, scratch, router_stage })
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
    (rows * config.experts.count as u64 * 4).max(16)
}

// Keep the time import used while the path is built in the next commit.
#[allow(dead_code)]
fn _wait_const() -> std::time::Duration {
    super::STORE_WAIT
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
}
