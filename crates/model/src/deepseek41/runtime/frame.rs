//! The scratch of one row of a `deepseek41` step on a device, as offsets in
//! one buffer.
//!
//! The minimal runtime runs the rows of a step one after the other on its
//! single stream, so the scratch of a row does not depend on the step's row
//! count. The per-row staging of tokens, Engram rows and attention items is
//! separate ([`Part`](super::part::Part)).

use ares_gpu::{CacheGeometry, DevicePtr, ExpertShape};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::load::cache_geometry;
use crate::deepseek41::runtime::select;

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
    pub moe_contrib: u64,
    pub shared_out: u64,
    pub shared_gate: u64,
    pub shared_up: u64,
    pub shared_act: u64,
    pub engram_rows: u64,
    pub engram_kv: u64,
    pub act: u64,
    pub act_x: u64,
    pub group_act: u64,
    pub rope: u64,
    pub attn_acc: u64,
    pub attn_lse: u64,
    pub logits: u64,
    pub bytes: u64,
}

impl Frame {
    /// The scratch of one row of `config` with experts of `shape`, for a step
    /// of up to `max_rows` rows and `logit_rows` wanted rows.
    pub fn new_for(
        config: &Config,
        shape: &ExpertShape,
        _max_rows: u32,
        logit_rows: u32,
    ) -> Result<Self, ModelError> {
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
        let moe_contrib = take(c.experts.used as u64 * n as u64 * 4);
        let shared_out = take(n as u64 * 4);
        let shared_gate = take(c.experts.ff as u64 * 4);
        let shared_up = take(c.experts.ff as u64 * 4);
        let shared_act = take(ares_quant::act::Layout::of(c.experts.ff as u64).bytes);
        let engram_rows = take(engram_rows_len as u64 * 4);
        let engram_kv = take(engram_kv_len as u64 * 4);
        let act = take(ares_quant::act::Layout::of(max_input as u64).bytes);
        let act_x = take(ares_quant::act::Layout::of(max_input as u64).bytes);
        let group_rows = a.output_groups as u64 * group_cols as u64;
        let group_act = take(ares_quant::act::Layout::of(group_rows.max(1)).bytes);
        let rope = take(a.rope_dim as u64 * 8);
        let attn_acc = take(2 * a.n_head as u64 * a.head_dim as u64 * 4);
        let attn_lse = take(2 * a.n_head as u64 * 4);
        let logits = take(logit_rows.max(1) as u64 * c.n_vocab as u64 * 4);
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
            moe_contrib,
            shared_out,
            shared_gate,
            shared_up,
            shared_act,
            engram_rows,
            engram_kv,
            act,
            act_x,
            group_act,
            rope,
            attn_acc,
            attn_lse,
            logits,
            bytes,
        })
    }

    /// The scratch of one row of `config` with experts of `shape`, for a step
    /// of up to `max_rows` rows, with logits for every row.
    pub fn new(config: &Config, shape: &ExpertShape, max_rows: u32) -> Result<Self, ModelError> {
        Self::new_for(config, shape, max_rows, max_rows)
    }

    /// Address of `offset` in a scratch buffer at `base`.
    pub fn at(base: DevicePtr, offset: u64) -> DevicePtr {
        base.offset(offset)
    }
}

/// The most rows of an attention selection sub-batch of the layer-major
/// prefill: the indexer scores and attention partial states are sized for one
/// sub-batch while the residual streams, the dense projections and the routed
/// expert plans cover the whole chunk.
pub const PREFILL_SUB_ROWS: u32 = 128;

/// Bytes of the rows of `n_in` values in the f16 prefill activation layout
/// (`Kernels::prefill_activation_bytes(PrefillPath::F16, n_in, rows)`).
pub fn f16_activation_bytes(n_in: u32, rows: u32) -> u64 {
    if n_in == 0 || rows == 0 {
        return 0;
    }
    let lines = (u64::from(n_in) * 2).div_ceil(128) + 1;
    let pitch = lines | 1;
    (pitch * 128 * u64::from(rows)).next_multiple_of(16) + 4 * u64::from(rows)
}

/// The sub-batch width of the attention and indexer selection of a chunk: at
/// most [`PREFILL_SUB_ROWS`], and small enough that one row's scores and the
/// attention partial states stay in about 32 MiB.
pub fn prefill_sub_rows(score_stride: u32, max_rows: u32) -> u32 {
    let row_bytes = u64::from(score_stride.max(1)) * 4;
    let by_scores = ((32u64 << 20) / row_bytes.max(1)).max(1);
    let by_scores = u32::try_from(by_scores).unwrap_or(u32::MAX);
    max_rows.min(PREFILL_SUB_ROWS).min(by_scores).max(1)
}

/// The number of packride address tables the many-row prefill keeps: the
/// round the kernels run and the one the host fills next.
pub const PREFILL_ADDRESS_TABLES: usize = 2;

/// The scratch of a layer-major prefill chunk of up to `max_rows` rows on one
/// device, as offsets in one buffer. The residual streams of all rows live
/// here between layers; the rows of one layer's attention, its indexer
/// selection and its routed experts are processed batched, with the attention
/// and selection in sub-batches of [`PrefillFrame::sub_rows`] rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillFrame {
    pub sub_rows: u32,
    pub window_tiles: u32,
    pub total_tables: u32,
    pub win_far_table_base: u32,
    pub win_store_table_base: u32,
    pub h: u64,
    pub pre: u64,
    pub mixes: u64,
    pub pre_a: u64,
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
    pub compress_pair_kv: u64,
    pub compress_pair_gate: u64,
    pub compress_pair_latent: u64,
    pub compress_kv_state: u64,
    pub compress_gate_state: u64,
    pub k_idx: u64,
    pub iq: u64,
    pub iw: u64,
    pub o: u64,
    pub joined: u64,
    pub attn_out: u64,
    pub group_in: u64,
    pub group_out: u64,
    pub router_logits: u64,
    pub record: u64,
    pub engram_rows: u64,
    pub engram_kv: u64,
    pub shared_gate: u64,
    pub shared_up: u64,
    pub moe_out: u64,
    pub expert_sum: u64,
    pub expert_hidden: u64,
    pub expert_plan: u64,
    pub addresses: u64,
    pub act_prep: u64,
    pub act_shared: u64,
    pub window_pool: u64,
    pub attn_tables: u64,
    pub rope_table: u64,
    pub rope_table2: u64,
    pub scores: u64,
    pub block_scores: u64,
    pub cand_mask: u64,
    pub n_cells: u64,
    pub n_blocks: u64,
    pub select_cells: u64,
    pub select_counts: u64,
    pub items: u64,
    pub ranges: u64,
    pub attn_rows: u64,
    pub row_ids: u64,
    pub attn_acc: u64,
    pub attn_lse: u64,
    pub bytes: u64,
    pub pinned_bytes: u64,
    pub record_bytes: u64,
    pub addresses_stride: u64,
    pub expert_sum_bytes: u64,
    pub expert_hidden_bytes: u64,
    pub expert_plan_bytes: u64,
    pub act_prep_bytes: u64,
}

impl PrefillFrame {
    /// The layout of `config` with experts of `shape`, for chunks of up to
    /// `max_rows` rows, `max_slots` sequence slots and `context` cells.
    pub fn new(
        config: &Config,
        shape: &ExpertShape,
        max_rows: u32,
        max_slots: u32,
        context: u32,
    ) -> Result<Self, ModelError> {
        let geo = cache_geometry(config);
        Ok(Self::with_geometry(config, shape, max_rows, max_slots, context, &geo))
    }

    /// [`PrefillFrame::new`] with the cache geometry `geo`.
    pub fn with_geometry(
        config: &Config,
        shape: &ExpertShape,
        max_rows: u32,
        max_slots: u32,
        context: u32,
        geo: &CacheGeometry,
    ) -> Self {
        let c = config;
        let a = &c.attention;
        let n = c.n_embd as u64;
        let hc = c.hyper_connection.count as u64;
        let rows = u64::from(max_rows.max(1));
        let wide = c.wide() as u64;
        let q_dim = (a.n_head * a.head_dim) as u64;
        let q_lora = a.q_lora_rank as u64;
        let head_dim = a.head_dim as u64;
        let key_dim = a.indexer.key_dim as u64;
        let ix_heads = a.indexer.n_head as u64;
        let o_groups = a.output_groups as u64;
        let o_lora = a.output_lora_rank as u64;
        let group_cols = q_dim / o_groups.max(1);
        let ff = c.experts.ff as u64;
        let n_experts = c.experts.count as u64;
        let top_k = c.experts.used as u64;
        let selection = select::selection_layout(c, context);
        let sub_rows = prefill_sub_rows(selection.score_stride, max_rows.max(1)) as u64;
        let table_stride = u64::from(context.div_ceil(ares_gpu::ENTRY_CELLS).max(1));
        let slots = u64::from(max_slots.max(1));
        let window = a.sliding_window as u64;
        let window_tiles =
            ((rows + window.saturating_sub(1)).div_ceil(ares_gpu::ENTRY_CELLS as u64)).max(1);
        let total_tables = slots * table_stride + 2 * window_tiles;
        let win_far_table_base = slots * table_stride;
        let win_store_table_base = win_far_table_base + window_tiles;
        let (engram_cols, engram_row_dim) = match &c.engram {
            Some(e) => (e.cols() as u64, e.row_dim as u64),
            None => (1, 1),
        };
        let max_input = [n, q_lora, group_cols, o_lora, ff, head_dim, engram_cols * engram_row_dim]
            .into_iter()
            .max()
            .unwrap_or(1);
        let act_prep_bytes = f16_activation_bytes(max_input as u32, max_rows.max(1))
            .max(ares_quant::act::Layout::of(n * rows).bytes);
        let act_shared_bytes = f16_activation_bytes(ff as u32, max_rows.max(1));
        let sum_bytes = shape.rows_sum_bytes(max_rows.max(1));
        let hidden_bytes = shape.rows_hidden_bytes(max_rows.max(1));
        let plan_bytes = shape.rows_plan_bytes(max_rows.max(1), ares_gpu::ROWS_TILES[0]);
        let record_bytes = 16 + 8 * rows * top_k;
        let addresses_stride = (n_experts * 8).next_multiple_of(16).max(16);
        let addresses_bytes = addresses_stride * PREFILL_ADDRESS_TABLES as u64;
        let entry_c = geo.converted_entry_bytes();
        let mut cursor = 0u64;
        let mut take = |bytes: u64| {
            let at = cursor.next_multiple_of(ALIGN);
            cursor = at + bytes.max(1);
            at
        };
        let h = take(rows * wide * 4);
        let pre = take(rows * 8 * 4);
        let mixes = take(rows * 32 * 4);
        let pre_a = take(rows * 8 * 4);
        let post = take(rows * 8 * 4);
        let comb = take(rows * 64 * 4);
        let x = take(rows * n * 4);
        let qr = take(rows * q_lora * 4);
        let qr_norm = take(rows * q_lora * 4);
        let q = take(rows * q_dim * 4);
        let kv = take(rows * head_dim * 4);
        let latent = take(rows * head_dim * 4);
        let compress_kv = take(rows * head_dim * 4);
        let compress_gate = take(rows * head_dim * 4);
        let compress_pair_kv = take(2 * head_dim * 4);
        let compress_pair_gate = take(2 * head_dim * 4);
        let compress_pair_latent = take(head_dim * 4);
        let compress_kv_state = take(2 * head_dim * 4);
        let compress_gate_state = take(2 * head_dim * 4);
        let k_idx = take(rows * key_dim * 4);
        let iq = take(rows * ix_heads * key_dim * 4);
        let iw = take(rows * ix_heads * 4);
        let o = take(rows * q_dim * 4);
        let joined = take(rows * o_groups * o_lora * 4);
        let attn_out = take(rows * n * 4);
        let group_in = take(rows * group_cols * 4);
        let group_out = take(rows * o_lora * 4);
        let router_logits = take(rows * n_experts * 4);
        let record = take(record_bytes);
        let engram_rows = take((rows * engram_cols * engram_row_dim * 4).max(1));
        let engram_kv = take((rows * (hc + 1) * n * 4).max(1));
        let shared_gate = take(rows * ff * 4);
        let shared_up = take(rows * ff * 4);
        let moe_out = take(rows * n * 4);
        let expert_sum = take(sum_bytes.max(1));
        let expert_hidden = take(hidden_bytes.max(1));
        let expert_plan = take(plan_bytes.max(1));
        let addresses = take(addresses_bytes);
        let act_prep = take(act_prep_bytes);
        let act_shared = take(act_shared_bytes);
        let window_pool = take(window_tiles * entry_c);
        let attn_tables = take(total_tables * 4);
        let rope_bytes = (rows * (a.rope_dim as u64 / 2) * 8).max(1);
        let rope_table = take(rope_bytes);
        let rope_table2 = take(rope_bytes);
        let scores = take(sub_rows * u64::from(selection.score_stride) * 4);
        let block_scores = take(sub_rows * u64::from(selection.max_blocks) * 4);
        let cand_mask = take(rows * u64::from(selection.mask_words) * 4);
        let n_cells = take(rows * 4);
        let n_blocks = take(rows * 4);
        let select_cells = take(sub_rows * u64::from(selection.cell_stride) * 4);
        let select_counts = take(sub_rows * 4);
        let max_items = sub_rows * 2;
        let items = take(max_items * 48);
        let ranges = take(sub_rows * (1 + u64::from(selection.cell_stride)) * 12);
        let attn_rows = take(sub_rows * 16);
        let row_ids = take(max_items * 4);
        let attn_acc = take(sub_rows * 2 * 64 * 512 * 4);
        let attn_lse = take(sub_rows * 2 * 64 * 4);
        let bytes = cursor.next_multiple_of(ALIGN).max(ALIGN);
        let record_stage = record_bytes;
        let select_cells_stage = sub_rows * u64::from(selection.cell_stride) * 4;
        let addresses_stage = addresses_bytes;
        let table_stage = 2 * window_tiles * 4;
        let items_stage = max_items * 48;
        let ranges_stage = sub_rows * (1 + u64::from(selection.cell_stride)) * 12;
        let rows_stage = sub_rows * 16;
        let row_ids_stage = max_items * 4;
        let pinned_bytes = record_stage
            + rows * 4 * 2
            + sub_rows * 4
            + select_cells_stage
            + addresses_stage
            + table_stage
            + items_stage
            + ranges_stage
            + rows_stage
            + row_ids_stage;
        Self {
            sub_rows: sub_rows as u32,
            window_tiles: window_tiles as u32,
            total_tables: total_tables as u32,
            win_far_table_base: win_far_table_base as u32,
            win_store_table_base: win_store_table_base as u32,
            h,
            pre,
            mixes,
            pre_a,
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
            compress_pair_kv,
            compress_pair_gate,
            compress_pair_latent,
            compress_kv_state,
            compress_gate_state,
            k_idx,
            iq,
            iw,
            o,
            joined,
            attn_out,
            group_in,
            group_out,
            router_logits,
            record,
            engram_rows,
            engram_kv,
            shared_gate,
            shared_up,
            moe_out,
            expert_sum,
            expert_hidden,
            expert_plan,
            addresses,
            act_prep,
            act_shared,
            window_pool,
            attn_tables,
            rope_table,
            rope_table2,
            scores,
            block_scores,
            cand_mask,
            n_cells,
            n_blocks,
            select_cells,
            select_counts,
            items,
            ranges,
            attn_rows,
            row_ids,
            attn_acc,
            attn_lse,
            bytes,
            pinned_bytes,
            record_bytes,
            addresses_stride,
            expert_sum_bytes: sum_bytes,
            expert_hidden_bytes: hidden_bytes,
            expert_plan_bytes: plan_bytes,
            act_prep_bytes,
        }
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
            frame.moe_contrib,
            frame.shared_out,
            frame.shared_gate,
            frame.shared_up,
            frame.shared_act,
            frame.engram_rows,
            frame.engram_kv,
            frame.act,
            frame.act_x,
            frame.group_act,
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
