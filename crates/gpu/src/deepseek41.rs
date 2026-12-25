//! The DeepSeek-V4.1 kernels (`ares_cuda::DeepSeek41Kernels`): the embedding streams, the
//! hyper-connections, the rotary tables, the finishing of rows, the attention pools and sparse
//! attention, the compressor pool, the indexer, the clamped SwiGLU of the shared expert and the
//! Engram row dequantisation and gate update.
//!
//! They are CUDA-only: a Vulkan device refuses them by name at `load`.

use ares_core::GgmlType;

use crate::{CacheGeometry, DevicePtr, Gpu, Result};

/// The DeepSeek-V4.1 kernels on a device, with `ares_cuda::DeepSeek41Kernels`'s methods.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait DeepSeek41Kernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    /// As `ares_cuda::DeepSeek41Kernels::embed_streams`.
    unsafe fn embed_streams(
        &self,
        stream: &B::Stream,
        row: DevicePtr,
        h: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::init_pre`.
    unsafe fn init_pre(&self, stream: &B::Stream, pre: DevicePtr, rows: u32, hc: u32)
    -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::hc_mix`.
    unsafe fn hc_mix(
        &self,
        stream: &B::Stream,
        h: DevicePtr,
        fn_ptr: DevicePtr,
        hcdim: u32,
        n_mix: u32,
        rows: u32,
        eps: f32,
        mixes: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::hc_split`.
    unsafe fn hc_split(
        &self,
        stream: &B::Stream,
        mixes: DevicePtr,
        scale: DevicePtr,
        base: DevicePtr,
        hc: u32,
        iters: u32,
        eps: f32,
        rows: u32,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::hc_pre_norm`.
    unsafe fn hc_pre_norm(
        &self,
        stream: &B::Stream,
        h: DevicePtr,
        mix: DevicePtr,
        weight: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        eps: f32,
        x: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::hc_post`.
    unsafe fn hc_post(
        &self,
        stream: &B::Stream,
        y: DevicePtr,
        res: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::swiglu_clamp_quant`.
    unsafe fn swiglu_clamp_quant(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::swiglu_clamp_f16`.
    unsafe fn swiglu_clamp_f16(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::engram_dequant`.
    unsafe fn engram_dequant(
        &self,
        stream: &B::Stream,
        staged: DevicePtr,
        out: DevicePtr,
        rows: u32,
        row_bytes: u32,
        row_dim: u32,
        ty: GgmlType,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::engram_gate`.
    unsafe fn engram_gate(
        &self,
        stream: &B::Stream,
        h: DevicePtr,
        kv: DevicePtr,
        w: DevicePtr,
        hc: u32,
        dim: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::rope_table`.
    unsafe fn rope_table(
        &self,
        stream: &B::Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::finish_f32`.
    unsafe fn finish_f32(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n_vec: u32,
        len: u32,
        stride: u64,
        weight: Option<DevicePtr>,
        eps: f32,
        rope_dim: u32,
        vectors_per_position: u32,
        rope: Option<DevicePtr>,
        inverse: bool,
        quant: u32,
        dst_f16: bool,
        dst: Option<DevicePtr>,
        dst_stride: u64,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::store_entry_rows`.
    unsafe fn store_entry_rows(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        n_vec: u32,
        len: u32,
        src_stride: u64,
        cells: Option<DevicePtr>,
        cell0: u32,
        cell_step: u32,
        cells_per_page: u32,
        attn_table: DevicePtr,
        table_base: u32,
        exact_pool: Option<DevicePtr>,
        conv_pool: DevicePtr,
        geo: &CacheGeometry,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::store_index_keys`.
    unsafe fn store_index_keys(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        n_vec: u32,
        key_dim: u32,
        src_stride: u64,
        cells_per_page: u32,
        cells: Option<DevicePtr>,
        key_table: DevicePtr,
        table_base: u32,
        key_pool: DevicePtr,
        slot_bytes: u64,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::compress_pool`.
    unsafe fn compress_pool(
        &self,
        stream: &B::Stream,
        kv_proj: DevicePtr,
        gate_proj: DevicePtr,
        weight: DevicePtr,
        kv_state: DevicePtr,
        score_state: DevicePtr,
        ratio: u32,
        p0: i64,
        rows: u32,
        dim: u32,
        eps: f32,
        latent: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::indexer_rope_table`.
    unsafe fn indexer_rope_table(
        &self,
        stream: &B::Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::indexer_query_finish`.
    unsafe fn indexer_query_finish(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        rope: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n_head: u32,
        key_dim: u32,
        rope_dim: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::indexer_key_finish`.
    unsafe fn indexer_key_finish(
        &self,
        stream: &B::Stream,
        k: DevicePtr,
        k_norm: DevicePtr,
        rope: DevicePtr,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        table_base: u32,
        cell0: u32,
        cells_per_page: u32,
        rows: u32,
        key_dim: u32,
        rope_dim: u32,
        eps: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::indexer_score`.
    unsafe fn indexer_score(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        w: DevicePtr,
        wscale: f32,
        key_pool: DevicePtr,
        key_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        key_dim: u32,
        n_head: u32,
        n_cells: DevicePtr,
        cand_mask: Option<DevicePtr>,
        cand_block: u32,
        mask_stride_words: u32,
        rows: u32,
        max_cells: u32,
        scores: DevicePtr,
        score_stride: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::candidate_max`.
    unsafe fn candidate_max(
        &self,
        stream: &B::Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        block_scores: DevicePtr,
        rows: u32,
        score_stride: u32,
        block_stride: u32,
        block: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::candidate_blocks`.
    unsafe fn candidate_blocks(
        &self,
        stream: &B::Stream,
        block_scores: DevicePtr,
        n_blocks: DevicePtr,
        mask_words: DevicePtr,
        rows: u32,
        block_stride: u32,
        topk_blocks: u32,
        mask_stride_words: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::select_cells`.
    unsafe fn select_cells(
        &self,
        stream: &B::Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        cells: DevicePtr,
        counts: DevicePtr,
        rows: u32,
        score_stride: u32,
        top_k: u32,
        cell_stride: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::sparse_attn`.
    unsafe fn sparse_attn(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        items: DevicePtr,
        ranges: DevicePtr,
        rows: DevicePtr,
        row_ids: DevicePtr,
        n_items: u32,
        tables: DevicePtr,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        far_blocks: DevicePtr,
        q: DevicePtr,
        st_acc: DevicePtr,
        st_lse: DevicePtr,
        scale: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::attn_merge`.
    unsafe fn attn_merge(
        &self,
        stream: &B::Stream,
        rows: DevicePtr,
        st_acc: DevicePtr,
        st_lse: DevicePtr,
        sinks: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::attn_finish`.
    unsafe fn attn_finish(
        &self,
        stream: &B::Stream,
        out: DevicePtr,
        positions: DevicePtr,
        freqs: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::matvec_precise`: `y[b * n_out + row]` is
    /// `W[row] . x[b]` for `1..=MAX_PRECISE_BATCH` activation rows in the prepared
    /// layout of `quantize_activations` (`n_batch * n_in` codes, the `(d, s)`
    /// pairs, then the f32 copy `x` at `ares_act_x_offset(n_batch * n_in)`, row `b`
    /// at `x + b * n_in`), accumulated in f64 and written as f32. Row `b` of a
    /// batch is bit for bit a one-row launch on that row; `n_batch == 1` keeps
    /// the one-row kernel.
    unsafe fn matvec_precise(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::matvec_precise_q6_fast`: the one-row
    /// Q6_K product with the same bits as [`Self::matvec_precise`], staging each
    /// Q6_K block once and decoding eight values per lane. Opt-in through
    /// `ARES_DS4_HEAD_FAST=1`.
    unsafe fn matvec_precise_q6_fast(
        &self,
        stream: &B::Stream,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::rope_table_f64`.
    unsafe fn rope_table_f64(
        &self,
        stream: &B::Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freqs: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::finish_exact`.
    unsafe fn finish_exact(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n_vec: u32,
        len: u32,
        stride: u64,
        weight: Option<DevicePtr>,
        eps: f32,
        rope_dim: u32,
        vectors_per_position: u32,
        rope: Option<DevicePtr>,
        inverse: bool,
        quant: u32,
        dst: Option<DevicePtr>,
        dst_stride: u64,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::attn_exact`.
    unsafe fn attn_exact(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        win_pool: DevicePtr,
        pos: u32,
        win_cap: u32,
        win_rows: u32,
        comp_pool: DevicePtr,
        page_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        entry_bytes: u32,
        row_bytes: u32,
        cells: DevicePtr,
        n_cells: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::attn_f32`: the f32 attention of
    /// [`Self::attn_exact`] before the same f64 finish.
    unsafe fn attn_f32(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        win_pool: DevicePtr,
        pos: u32,
        win_cap: u32,
        win_rows: u32,
        comp_pool: DevicePtr,
        page_table: DevicePtr,
        table_base: u32,
        cells_per_page: u32,
        entry_bytes: u32,
        row_bytes: u32,
        cells: DevicePtr,
        n_cells: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::router_pick`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn router_pick(
        &self,
        stream: &B::Stream,
        logits: DevicePtr,
        bias: DevicePtr,
        ids: DevicePtr,
        weights: DevicePtr,
        n_experts: u32,
        top_k: u32,
        route_scale: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::output_a_grouped`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn output_a_grouped(
        &self,
        stream: &B::Stream,
        ty: GgmlType,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        groups: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::weighted_add_f32`.
    unsafe fn weighted_add_f32(
        &self,
        stream: &B::Stream,
        out: DevicePtr,
        x: DevicePtr,
        n: u32,
        weight: f32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::copy_strided`.
    unsafe fn copy_strided(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
        src_stride: u32,
        src_at: u32,
        width: u32,
        dst_stride: u32,
        dst_at: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::hc_mean`.
    unsafe fn hc_mean(
        &self,
        stream: &B::Stream,
        h: DevicePtr,
        out: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::dspark_attn`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dspark_attn(
        &self,
        stream: &B::Stream,
        q: DevicePtr,
        sinks: DevicePtr,
        ring: DevicePtr,
        window: u32,
        ring_len: u32,
        ring_head: u32,
        block_kv: DevicePtr,
        n_block: u32,
        n_head: u32,
        scale: f32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::dspark_conf_h`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dspark_conf_h(
        &self,
        stream: &B::Stream,
        h: DevicePtr,
        pre: DevicePtr,
        conf_proj: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()>;
    /// As `ares_cuda::DeepSeek41Kernels::markov_argmax_bf16`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn markov_argmax_bf16(
        &self,
        stream: &B::Stream,
        w2: DevicePtr,
        e: DevicePtr,
        logits: DevicePtr,
        n_vocab: u32,
        rank: u32,
        scratch: DevicePtr,
        out_token: DevicePtr,
    ) -> Result<()>;
}
