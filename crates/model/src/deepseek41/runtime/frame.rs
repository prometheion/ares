//! The scratch of one row of a `deepseek41` step on a device, as offsets in
//! one buffer.
//!
//! The minimal runtime runs the rows of a step one after the other on its
//! single stream, so the scratch of a row does not depend on the step's row
//! count. The per-row staging of tokens, Engram rows and attention items is
//! separate ([`Part`](super::part::Part)).

use ares_gpu::{DevicePtr, ExpertShape};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;

/// The bytes of one row's and one layer's static attention description in the
/// host staging buffer: the window [`AttnItem`](ares_gpu::AttnRow), its range,
/// the row and its row-id. The compressed item and its selected-cell ranges
/// live in the selection buffers; an item always covers one row (`n_rows = 1`)
/// and the row names one or two pieces (`n_slots >= 1`).
pub const LAYER_STAGE_BYTES: usize = 192;
pub const LAYER_ITEMS_OFF: usize = 0;
pub const LAYER_RANGES_OFF: usize = 96;
pub const LAYER_ROW_OFF: usize = 128;
pub const LAYER_ROW_IDS_OFF: usize = 144;

/// The alignment of every scratch buffer.
const ALIGN: u64 = 64;

/// The scratch offsets of one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub residual: u64,
    pub residual2: u64,
    pub pre: u64,
    pub pre_a: u64,
    pub mixes: u64,
    pub post: u64,
    pub comb: u64,
    pub x: u64,
    pub qr: u64,
    pub qr_norm: u64,
    pub q: u64,
    pub kv: u64,
    pub latent: u64,
    pub compress_kv: u64,
    pub compress_gate: u64,
    pub compress_kv_state: u64,
    pub compress_gate_state: u64,
    pub k_idx: u64,
    pub iq: u64,
    pub iw: u64,
    pub o: u64,
    pub joined: u64,
    pub attn_out: u64,
    pub router_logits: u64,
    pub route_record: u64,
    pub expert_hidden: u64,
    pub moe_out: u64,
    pub shared_out: u64,
    pub shared_gate: u64,
    pub shared_up: u64,
    pub shared_act: u64,
    pub engram_rows: u64,
    pub engram_kv: u64,
    pub act: u64,
    pub rope: u64,
    pub attn_acc: u64,
    pub attn_lse: u64,
    pub logits: u64,
    pub bytes: u64,
}

impl Frame {
    /// The scratch of one row of `config` with experts of `shape`, for a step
    /// of up to `max_rows` rows.
    pub fn new(config: &Config, shape: &ExpertShape, max_rows: u32) -> Result<Self, ModelError> {
        let c = config;
        let a = &c.attention;
        let n = c.n_embd;
        let hc = c.hyper_connection.count;
        let wide = c.wide();
        let q_dim = a.n_head * a.head_dim;
        let group_cols = q_dim / a.output_groups;
        let o_lora = a.output_groups * a.output_lora_rank;
        let n_mix = hc * (2 + hc);
        let e = c.engram.as_ref();
        let (engram_rows_len, engram_kv_len) = match e {
            Some(e) => (e.cols() * e.row_dim, (hc + 1) * n),
            None => (32, 32),
        };
        let max_input =
            [n, a.q_lora_rank, group_cols, o_lora, c.experts.ff, a.head_dim, engram_rows_len]
                .into_iter()
                .max()
                .unwrap_or(1);
        let mut cursor = 0u64;
        let mut take = |bytes: u64| {
            let at = cursor.next_multiple_of(ALIGN);
            cursor = at + bytes.max(1);
            at
        };
        let residual = take(wide as u64 * 4);
        let residual2 = take(wide as u64 * 4);
        let pre = take(8 * 4);
        let pre_a = take(8 * 4);
        let mixes = take(32 * 4);
        let post = take(8 * 4);
        let comb = take(64 * 4);
        let x = take(n as u64 * 4);
        let qr = take(a.q_lora_rank as u64 * 4);
        let qr_norm = take(a.q_lora_rank as u64 * 4);
        let q = take(q_dim as u64 * 4);
        let kv = take(a.head_dim as u64 * 4);
        let latent = take(a.head_dim as u64 * 4);
        let compress_kv = take(2 * a.head_dim as u64 * 4);
        let compress_gate = take(2 * a.head_dim as u64 * 4);
        let compress_kv_state = take(2 * a.head_dim as u64 * 4);
        let compress_gate_state = take(2 * a.head_dim as u64 * 4);
        let k_idx = take(a.indexer.key_dim as u64 * 4);
        let iq = take((a.indexer.n_head * a.indexer.key_dim) as u64 * 4);
        let iw = take(a.indexer.n_head as u64 * 4);
        let o = take(q_dim as u64 * 4);
        let joined = take(o_lora as u64 * 4);
        let attn_out = take(n as u64 * 4);
        let router_logits = take(c.experts.count as u64 * 4);
        let route_record = take(shape.record_bytes(1));
        let expert_hidden = take(shape.hidden_bytes(1));
        let moe_out = take(n as u64 * 4);
        let shared_out = take(n as u64 * 4);
        let shared_gate = take(c.experts.ff as u64 * 4);
        let shared_up = take(c.experts.ff as u64 * 4);
        let shared_act = take(ares_quant::act::Layout::of(c.experts.ff as u64).bytes);
        let engram_rows = take(engram_rows_len as u64 * 4);
        let engram_kv = take(engram_kv_len as u64 * 4);
        let act = take(ares_quant::act::Layout::of(max_input as u64).bytes);
        let rope = take(a.rope_dim as u64 * 8);
        let attn_acc = take(2 * a.n_head as u64 * a.head_dim as u64 * 4);
        let attn_lse = take(2 * a.n_head as u64 * 4);
        let logits = take(max_rows as u64 * c.n_vocab as u64 * 4);
        let bytes = cursor.next_multiple_of(ALIGN).max(ALIGN);
        let _ = n_mix;
        Ok(Self {
            residual,
            residual2,
            pre,
            pre_a,
            mixes,
            post,
            comb,
            x,
            qr,
            qr_norm,
            q,
            kv,
            latent,
            compress_kv,
            compress_gate,
            compress_kv_state,
            compress_gate_state,
            k_idx,
            iq,
            iw,
            o,
            joined,
            attn_out,
            router_logits,
            route_record,
            expert_hidden,
            moe_out,
            shared_out,
            shared_gate,
            shared_up,
            shared_act,
            engram_rows,
            engram_kv,
            act,
            rope,
            attn_acc,
            attn_lse,
            logits,
            bytes,
        })
    }

    /// Address of `offset` in a scratch buffer at `base`.
    pub fn at(base: DevicePtr, offset: u64) -> DevicePtr {
        base.offset(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::{small_config, small_shape};

    #[test]
    fn offsets_are_aligned_and_ordered_within_the_buffer() {
        let config = small_config(4, true);
        let shape = small_shape(&config);
        let frame = Frame::new(&config, &shape, 8).unwrap();
        assert_eq!(frame.bytes % ALIGN, 0);
        let offsets = [
            frame.residual,
            frame.residual2,
            frame.pre,
            frame.pre_a,
            frame.mixes,
            frame.post,
            frame.comb,
            frame.x,
            frame.qr,
            frame.qr_norm,
            frame.q,
            frame.kv,
            frame.latent,
            frame.compress_kv,
            frame.compress_gate,
            frame.compress_kv_state,
            frame.compress_gate_state,
            frame.k_idx,
            frame.iq,
            frame.iw,
            frame.o,
            frame.joined,
            frame.attn_out,
            frame.router_logits,
            frame.route_record,
            frame.expert_hidden,
            frame.moe_out,
            frame.shared_out,
            frame.shared_gate,
            frame.shared_up,
            frame.shared_act,
            frame.engram_rows,
            frame.engram_kv,
            frame.act,
            frame.rope,
            frame.attn_acc,
            frame.attn_lse,
            frame.logits,
        ];
        assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        assert!(offsets.iter().all(|o| o % ALIGN == 0));
        assert!(*offsets.last().unwrap() < frame.bytes);
        assert!(frame.logits + 8 * config.n_vocab as u64 * 4 <= frame.bytes);
    }

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn row_and_layer_staging_offsets_fit_the_alignment() {
        assert!(LAYER_RANGES_OFF >= LAYER_ITEMS_OFF + 2 * 48);
        assert!(LAYER_ROW_OFF >= LAYER_RANGES_OFF + 2 * 12);
        assert!(LAYER_ROW_IDS_OFF >= LAYER_ROW_OFF + 16);
        assert!(LAYER_STAGE_BYTES >= LAYER_ROW_IDS_OFF + 4);
        assert_eq!(LAYER_STAGE_BYTES % 64, 0);
    }
}
