//! The DeepSeek-V4.1 kernels of `kernels/ds4.cu`: the embedding streams, the
//! initial hyper-connection state, the mix and split of the hyper-connections,
//! their pre-norm and their post step, the rotary table, the finishing of rows
//! (norm, RoPE, reference roundings) and the storage of q8/f16 rows and indexer
//! keys in the attention pools, the sparse attention, its merge and finish, the
//! compressor pool, the indexer queries, keys, scores, candidate blocks and
//! cell selection, the clamped SwiGLU of the shared expert, and the Engram row
//! dequantisation and gate update.

use crate::device::Device;
use crate::error::{Result, check_align, invalid};
use crate::kernels::types;
use crate::memory::DevicePtr;
use crate::module::{Args, Function, Module};
use crate::stream::Stream;

/// The module `build.rs` compiled from `kernels/ds4.cu`.
static IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ds4.fatbin"));

const THREADS: u32 = 256;
const HC_PRE_THREADS: u32 = 1024;
/// float4 chunks a thread of `ares_ds4_swiglu_clamp_f16` keeps in registers
/// (`ARES_SWIGLU_F16_RESIDENT` in `kernels/layer_act_f16_layout.cuh`).
const SWIGLU_F16_RESIDENT: u32 = 6;

/// The most activation rows [`DeepSeek41Kernels::matvec_precise`] takes in one
/// launch. The prepared activations hold `n_in * n_batch` values in a u32.
pub const MAX_PRECISE_BATCH: u32 = 1024;

/// The DeepSeek-V4.1 kernels on one device.
#[derive(Clone, Debug)]
pub struct DeepSeek41Kernels {
    embed_streams: Function,
    init_pre: Function,
    hc_mix: Function,
    hc_split: Function,
    hc_pre_norm: Function,
    hc_post: Function,
    hc_mean: Function,
    dspark_attn: Function,
    dspark_conf_h: Function,
    markov_argmax_bf16: Function,
    argmax_pairs: Function,
    rope_table: Function,
    finish_f32: Function,
    store_entry_rows: Function,
    store_index_keys: Function,
    compress_pool: Function,
    indexer_rope_table: Function,
    indexer_query_finish: Function,
    indexer_key_finish: Function,
    indexer_score: Function,
    candidate_max: Function,
    candidate_blocks: Function,
    select_cells: Function,
    sparse_attn: Function,
    attn_merge: Function,
    attn_finish: Function,
    swiglu_clamp_quant: Function,
    swiglu_clamp_f16: Function,
    engram_dequant: Function,
    engram_gate: Function,
    mv_precise: Vec<Option<Function>>,
    mv_precise_q6_fast: Function,
    mv_precise_batch: Vec<Option<Function>>,
    mv_precise_batch_shared: u32,
    rope_table_f64: Function,
    finish_exact: Function,
    attn_exact: Function,
    attn_f32: Function,
    router_pick: Function,
    output_a_grouped: Vec<Option<Function>>,
    output_a_grouped_walks: Vec<bool>,
    multiprocessors: u32,
    weighted_add: Function,
    copy_strided: Function,
}

impl DeepSeek41Kernels {
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::load(device, IMAGE)?;
        let max_shared = device.info().max_shared_per_block_optin;
        let mut mv_precise_batch_shared = u32::MAX;
        let mut mv_precise_batch = Vec::with_capacity(types::TYPES.len());
        for t in types::TYPES.iter() {
            let function =
                module.function(&format!("ares_ds4_mv_precise_batch_{}", t.ty.name()))?;
            let limit = max_shared.saturating_sub(function.resources()?.1);
            function.allow_dynamic_shared(limit)?;
            mv_precise_batch_shared = mv_precise_batch_shared.min(limit);
            mv_precise_batch.push(Some(function));
        }
        let mv_precise = types::TYPES
            .iter()
            .map(|t| module.function(&format!("ares_ds4_mv_precise_{}", t.ty.name())).map(Some))
            .collect::<Result<Vec<_>>>()?;
        let mut output_a_grouped = Vec::with_capacity(types::TYPES.len());
        let mut output_a_grouped_walks = Vec::with_capacity(types::TYPES.len());
        for t in types::TYPES.iter() {
            let function =
                module.function(&format!("ares_ds4_output_a_grouped_{}", t.ty.name()))?;
            let (_, shared) = function.resources()?;
            output_a_grouped_walks.push(shared >= crate::kernels::DECODE_WALK_TABLE_BYTES);
            output_a_grouped.push(Some(function));
        }
        let multiprocessors = device.info().multiprocessors;
        Ok(Self {
            embed_streams: module.function("ares_ds4_embed_streams")?,
            init_pre: module.function("ares_ds4_init_pre")?,
            hc_mix: module.function("ares_ds4_hc_mix")?,
            hc_split: module.function("ares_ds4_hc_split")?,
            hc_pre_norm: module.function("ares_ds4_hc_pre_norm")?,
            hc_post: module.function("ares_ds4_hc_post")?,
            hc_mean: module.function("ares_ds4_hc_mean")?,
            dspark_attn: module.function("ares_ds4_dspark_attn")?,
            dspark_conf_h: module.function("ares_ds4_dspark_conf_h")?,
            markov_argmax_bf16: module.function("ares_ds4_markov_argmax_bf16")?,
            argmax_pairs: module.function("ares_ds4_argmax_pairs")?,
            rope_table: module.function("ares_ds4_rope_table")?,
            finish_f32: module.function("ares_ds4_finish_f32")?,
            store_entry_rows: module.function("ares_ds4_store_entry_rows")?,
            store_index_keys: module.function("ares_ds4_store_index_keys")?,
            compress_pool: module.function("ares_ds4_compress_pool")?,
            indexer_rope_table: module.function("ares_ds4_indexer_rope_table")?,
            indexer_query_finish: module.function("ares_ds4_indexer_query_finish")?,
            indexer_key_finish: module.function("ares_ds4_indexer_key_finish")?,
            indexer_score: module.function("ares_ds4_indexer_score")?,
            candidate_max: module.function("ares_ds4_candidate_max")?,
            candidate_blocks: module.function("ares_ds4_candidate_blocks")?,
            select_cells: module.function("ares_ds4_select_cells")?,
            sparse_attn: module.function("ares_ds4_sparse_attn")?,
            attn_merge: module.function("ares_ds4_attn_merge")?,
            attn_finish: module.function("ares_ds4_attn_finish")?,
            swiglu_clamp_quant: module.function("ares_ds4_swiglu_clamp_quant")?,
            swiglu_clamp_f16: module.function("ares_ds4_swiglu_clamp_f16")?,
            engram_dequant: module.function("ares_ds4_engram_dequant")?,
            engram_gate: module.function("ares_ds4_engram_gate")?,
            mv_precise,
            mv_precise_q6_fast: module.function("ares_ds4_mv_precise_q6_K_fast")?,
            mv_precise_batch,
            mv_precise_batch_shared,
            rope_table_f64: module.function("ares_ds4_rope_table_f64")?,
            finish_exact: module.function("ares_ds4_finish_exact")?,
            attn_exact: module.function("ares_ds4_attn_exact")?,
            attn_f32: module.function("ares_ds4_attn_f32")?,
            router_pick: module.function("ares_ds4_router_pick")?,
            output_a_grouped,
            output_a_grouped_walks,
            multiprocessors,
            weighted_add: module.function("ares_ds4_weighted_add_f32")?,
            copy_strided: module.function("ares_ds4_copy_strided")?,
        })
    }

    /// Mean of the `hc` hyper-connection streams of each row.
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hc * dim` f32 values and `out` `rows * dim` f32.
    pub unsafe fn hc_mean(
        &self,
        stream: &Stream,
        h: DevicePtr,
        out: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(h).ptr(out).u32(rows).u32(dim).u32(hc);
        let n =
            rows.checked_mul(dim).ok_or_else(|| invalid("hc mean", "size overflows u32".into()))?;
        // SAFETY: the caller guarantees the buffers hold the rows and values.
        unsafe {
            self.hc_mean.launch(stream, [n.div_ceil(THREADS), 1, 1], [THREADS, 1, 1], 0, args)
        }
    }

    /// DSpark block attention over the ring and the block.
    ///
    /// # Safety
    ///
    /// `q` and `out` hold `n_block * n_head * 512` f32, `sinks` `n_head` f32,
    /// `ring` `window * 512` f32 with `ring_len` valid cells from `ring_head`,
    /// and `block_kv` `n_block * 512` f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_attn(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        if n_block == 0 || n_head == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(q)
            .ptr(sinks)
            .ptr(ring)
            .u32(window)
            .u32(ring_len)
            .u32(ring_head)
            .ptr(block_kv)
            .u32(n_block)
            .u32(n_head)
            .u32(512)
            .f32(scale)
            .ptr(out);
        let warps = n_block
            .checked_mul(n_head)
            .ok_or_else(|| invalid("dspark attention", "size overflows u32".into()))?;
        let threads = 128u32;
        // SAFETY: the caller guarantees the buffers hold the rows and values.
        unsafe { self.dspark_attn.launch(stream, [warps, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Writes each embedding row rounded to bf16 into `hc` equal streams.
    ///
    /// # Safety
    ///
    /// `row` holds `rows * dim` f32 values and `h` holds `rows * hc * dim`
    /// f32 values on the stream's device.
    pub unsafe fn embed_streams(
        &self,
        stream: &Stream,
        row: DevicePtr,
        h: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(row).ptr(h).u32(rows).u32(dim).u32(hc);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.embed_streams.launch(stream, [rows, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Initialises the first hyper-connection `pre` of each row to stream 0.
    ///
    /// # Safety
    ///
    /// `pre` holds `rows * 8` f32 values on the stream's device.
    pub unsafe fn init_pre(
        &self,
        stream: &Stream,
        pre: DevicePtr,
        rows: u32,
        hc: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(pre).u32(rows).u32(hc);
        // SAFETY: the arguments match the kernel; the range is the caller's.
        unsafe { self.init_pre.launch(stream, [rows, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Computes the `n_mix` hyper-connection mixes of each row:
    /// `mixes[row * 32 + m] = (h · fn[m]) / rms(h)`.
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hcdim` f32 values, `fn` `n_mix * hcdim`, `mixes`
    /// `rows * 32`; `n_mix` is at most 32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix(
        &self,
        stream: &Stream,
        h: DevicePtr,
        fn_ptr: DevicePtr,
        hcdim: u32,
        n_mix: u32,
        rows: u32,
        eps: f32,
        mixes: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || n_mix == 0 || hcdim == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(h).ptr(fn_ptr).u32(hcdim).u32(n_mix).u32(rows).f32(eps).ptr(mixes);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_mix.launch(stream, [n_mix, rows, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Splits the mixes of each row into `pre` (stride 8), `post` (stride 8)
    /// and `comb` (stride 64) with the reference sinkhorn normalisation.
    ///
    /// # Safety
    ///
    /// `mixes` holds `rows * 32` f32 values, `scale` 3 and `base` 32 f32
    /// values, `pre`/`post` `rows * 8`, and `comb` `rows * 64`; `hc` is in
    /// `1..=8`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_split(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(mixes)
            .ptr(scale)
            .ptr(base)
            .u32(hc)
            .u32(iters)
            .f32(eps)
            .u32(rows)
            .ptr(pre)
            .ptr(post)
            .ptr(comb);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_split.launch(stream, [rows, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Mixes the `hc` streams of each row with `mix` and applies the RMS norm
    /// with `weight`, or a plain RMS norm when `weight` is null.
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hc * dim` f32 values, `mix` `rows * 8`, `weight`
    /// `dim` or null, and `x` `rows * dim`; `dim` is at most `8 * 1024`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_pre_norm(
        &self,
        stream: &Stream,
        h: DevicePtr,
        mix: DevicePtr,
        weight: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        eps: f32,
        x: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(h).ptr(mix).ptr(weight).u32(dim).u32(hc).u32(rows).f32(eps).ptr(x);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_pre_norm.launch(stream, [rows, 1, 1], [HC_PRE_THREADS, 1, 1], 0, args) }
    }

    /// Applies the hyper-connection post step of each row, in place when
    /// `out` equals `res`.
    ///
    /// # Safety
    ///
    /// `y` holds `rows * dim` f32 values, `res` `rows * hc * dim`, `post`
    /// `rows * 8`, `comb` `rows * 64`, and `out` `rows * hc * dim`; overlap is
    /// allowed only between `out` and `res`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post(
        &self,
        stream: &Stream,
        y: DevicePtr,
        res: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(y).ptr(res).ptr(post).ptr(comb).u32(dim).u32(hc).u32(rows).ptr(out);
        let grid = [dim.div_ceil(THREADS), rows, 1];
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_post.launch(stream, grid, [THREADS, 1, 1], 0, args) }
    }

    /// `silu(min(gate, lim)) * clamp(up, -lim, lim)` quantized for the shared
    /// expert's down projection, over `n_values` values (a multiple of 32):
    /// `act` gets the layout of `Kernels::quantize_activations`. A `lim` of 0
    /// or less applies no clamp.
    ///
    /// # Safety
    ///
    /// `gate` and `up` must address `n_values` f32 values (16-byte aligned),
    /// `act` the bytes [`ares_quant::act::Layout`] gives for them, on the
    /// stream's device, alive until the launch has run.
    pub unsafe fn swiglu_clamp_quant(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_values: u32,
    ) -> Result<()> {
        if n_values == 0 || !n_values.is_multiple_of(32) {
            return Err(invalid("swiglu clamp", format!("{n_values} values (a multiple of 32)")));
        }
        for p in [gate, up, act] {
            check_align("swiglu clamp", p, 16)?;
        }
        let args = Args::new().ptr(gate).ptr(up).f32(lim).ptr(act).u32(n_values);
        let threads = n_values / 4;
        // SAFETY: the argument list matches ares_ds4_swiglu_clamp_quant.
        unsafe {
            self.swiglu_clamp_quant.launch(
                stream,
                [threads.div_ceil(256), 1, 1],
                [THREADS, 1, 1],
                0,
                args,
            )
        }
    }

    /// `silu(min(gate, lim)) * clamp(up, -lim, lim)` as f16 activations for the
    /// shared expert's down projection: `n_rows` rows of `n_in` values (a
    /// multiple of 32), in the layout of `LayerKernels::swiglu_f16`. A `lim` of
    /// 0 or less applies no clamp.
    ///
    /// # Safety
    ///
    /// `gate` and `up` must address `n_rows * n_in` f32 values and `act` the
    /// f16 activations of `n_rows` rows of `n_in` values, all 16-byte aligned,
    /// on the stream's device, alive until the launch has run.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn swiglu_clamp_f16(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        lim: f32,
        act: DevicePtr,
        n_rows: u32,
        n_in: u32,
    ) -> Result<()> {
        let max_width = 4 * SWIGLU_F16_RESIDENT * 1024;
        if n_in == 0 || !n_in.is_multiple_of(32) || n_in > max_width {
            return Err(invalid(
                "swiglu clamp",
                format!("rows of {n_in} values (a multiple of 32 up to {max_width})"),
            ));
        }
        for p in [gate, up, act] {
            check_align("swiglu clamp", p, 16)?;
        }
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(gate).ptr(up).f32(lim).ptr(act).u32(n_rows).u32(n_in);
        let threads = (n_in / 4).next_multiple_of(32).min(1024);
        // SAFETY: the argument list matches ares_ds4_swiglu_clamp_f16.
        unsafe { self.swiglu_clamp_f16.launch(stream, [n_rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Decodes `rows` IQ4_NL Engram table rows to f32 with every value rounded
    /// to bf16 (`bf16_round`), writing `out[row * row_dim + value]`.
    ///
    /// The table is `per_layer_token_embd.weight`, IQ4_NL rows of `row_dim = 256`
    /// values in `row_bytes = 144` bytes (`row_dim / 32` blocks of 18 bytes).
    /// The host stages the rows it fetched in `staged`, one row after another:
    /// `rows = tokens * cols`, where
    /// `cols = (ngram_size - 1) * heads_per_ngram` (24 for the model), and row
    /// `token * cols + column` is column `column` of the token's input to
    /// `engram_kv`, in the order `engram_hash_rows` returns the hashes. The
    /// output is therefore `[token][column][value]` = `[token][cols * row_dim]`.
    ///
    /// The absolute table row of a column is found on the host:
    ///
    /// ```text
    /// rolling = current_mapped * multiplier[0]
    /// for order in 1..ngram_size:
    ///     rolling ^= window_token[order] * multiplier[order]      (u64 wrapping)
    ///     for head in 0..heads_per_ngram:
    ///         column = (order - 1) * heads_per_ngram + head
    ///         row = offset[layer, column] + rolling % prime[layer, column]
    /// ```
    ///
    /// where `window_token[order]` is the mapped token `order` places back
    /// (`pad_token` before the start of the sequence) and `offset`/`prime` are
    /// the layer's rebased `ple.head_offsets`/`ple.head_vocab_sizes`. The row
    /// is relative to that layer's slice of the table; add the sum of the
    /// preceding layers' `rows_per_layer` for the global table row. The kernel
    /// never hashes: the host hashes and reads the rows from the SSD table.
    ///
    /// `ty` must be `IQ4_NL`; `row_dim` a multiple of 32 of at most 256 values,
    /// with `row_bytes == row_dim / 32 * 18` (the shared row buffer holds 144
    /// bytes).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `staged` must
    /// address `rows * row_bytes` bytes, aligned to 2 bytes; `out` must address
    /// `rows * row_dim` f32 values, aligned to 4 bytes, and must not overlap
    /// `staged`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn engram_dequant(
        &self,
        stream: &Stream,
        staged: DevicePtr,
        out: DevicePtr,
        rows: u32,
        row_bytes: u32,
        row_dim: u32,
        ty: ares_core::GgmlType,
    ) -> Result<()> {
        if ty != ares_core::GgmlType::IQ4_NL {
            return Err(crate::error::invalid(
                "Engram dequant",
                format!("{ty} rows; the Engram table is IQ4_NL"),
            ));
        }
        if row_dim == 0 {
            return Err(crate::error::invalid("Engram dequant", "row_dim is zero".to_owned()));
        }
        if !row_dim.is_multiple_of(32) {
            return Err(crate::error::invalid(
                "Engram dequant",
                format!("{row_dim} values per row is not a whole number of IQ4_NL blocks of 32"),
            ));
        }
        let expected = u64::from(row_dim / 32) * 18;
        if u64::from(row_bytes) != expected {
            return Err(crate::error::invalid(
                "Engram dequant",
                format!("{row_bytes} bytes per row for {row_dim} values, expected {expected}"),
            ));
        }
        if row_bytes > 144 {
            return Err(crate::error::invalid(
                "Engram dequant",
                format!("{row_bytes} bytes per row; the shared row buffer holds 144 (row_dim 256)"),
            ));
        }
        crate::error::check_align("Engram staged rows", staged, 2)?;
        crate::error::check_align("Engram gathered rows", out, 4)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > 65535 {
            return Err(crate::error::invalid(
                "Engram dequant",
                format!("{rows} rows exceed the grid limit"),
            ));
        }
        let args =
            Args::new().ptr(staged).u32(rows).u32(row_bytes).u32(row_dim).u32(ty.id()).ptr(out);
        // SAFETY: the argument list matches ares_ds4_engram_dequant; the ranges are the
        // caller's guarantee.
        unsafe { self.engram_dequant.launch(stream, [rows, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Applies the Engram gate and value update in place, for each token and
    /// each residual stream.
    ///
    /// `h` is `[rows][hc][dim]` f32 (the residual streams, stream-major), `kv`
    /// is `[rows][hc + 1][dim]` f32 (the `engram_kv @ gathered` product of each
    /// token: keys in streams `0..hc` and the shared value in stream `hc`), and
    /// `w` is `[hc][dim]` f32 (`engram_gate.weight`, stream-major). For each row
    /// `t` and stream `s`:
    ///
    /// ```text
    /// dot  = sum_d h[t][s][d] * w[s][d] * kv[t][s][d]
    /// dot *= rms_scale(h[t][s]) * rms_scale(kv[t][s]) * dim^-0.5
    /// gate = sigmoid(copysign(sqrt(max(abs(dot), 1e-6)), dot))
    /// h[t][s][d] += gate * kv[t][hc][d]
    /// ```
    ///
    /// with the sums in f64 and the gate rounded to f32 before the update, as
    /// in the `apply_engram` reference. The `kv` product is computed before
    /// this call with `Kernels::product` (or `matvec`/`matmul`) over
    /// `gathered` from [`DeepSeek41Kernels::engram_dequant`], `n_in = cols *
    /// row_dim = 6144` and `n_out = (hc + 1) * dim = 25600`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `h` must
    /// address `rows * hc * dim` f32 values, `kv` `rows * (hc + 1) * dim`, and
    /// `w` `hc * dim`, all aligned to 4 bytes. `h` is updated in place; `kv`
    /// and `w` are read only and must not overlap `h` or each other.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn engram_gate(
        &self,
        stream: &Stream,
        h: DevicePtr,
        kv: DevicePtr,
        w: DevicePtr,
        hc: u32,
        dim: u32,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || hc == 0 || dim == 0 {
            return Ok(());
        }
        crate::error::check_align("Engram residual", h, 4)?;
        crate::error::check_align("Engram projection", kv, 4)?;
        crate::error::check_align("Engram gate weights", w, 4)?;
        let args = Args::new().ptr(h).ptr(kv).ptr(w).u32(hc).u32(dim).u32(rows).f32(eps);
        // SAFETY: the argument list matches ares_ds4_engram_gate; the ranges are the
        // caller's guarantee.
        unsafe { self.engram_gate.launch(stream, [hc, rows, 1], [THREADS, 1, 1], 0, args) }
    }
}

impl DeepSeek41Kernels {
    /// Builds the rotary table of `rows` positions: for each row and each pair
    /// `p < rot / 2`, `table[row * (rot / 2) + p] = (cos, sin)` of
    /// `positions[row] * freq[p]`, where `freq[p] = base^(-2p/rot)`, with the
    /// yarn correction of the reference when `original_context > 0`.
    ///
    /// The angle and the trigonometric functions are in f64; the `float2`
    /// table holds f32 values. `rot` is a positive even number (64 for
    /// DeepSeek-V4.1).
    ///
    /// # Safety
    ///
    /// `positions` holds `rows` `int32_t` values (4-byte aligned) and `table`
    /// holds `rows * (rot / 2)` `float2` values (8-byte aligned) on the
    /// stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_table(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()> {
        let invalid = |detail: String| crate::error::Error::Invalid {
            what: "DeepSeek-V4.1 rotary table",
            detail,
        };
        if rot == 0 || !rot.is_multiple_of(2) {
            return Err(invalid(format!(
                "a rotation width of {rot} is not a positive even number"
            )));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(invalid(format!("the rotary base {freq_base} is not positive and finite")));
        }
        if original_context > 0 {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(invalid(format!(
                    "the yarn factor {factor} is not positive and finite"
                )));
            }
            if !beta_fast.is_finite()
                || !beta_slow.is_finite()
                || beta_fast <= 0.0
                || beta_slow <= 0.0
            {
                return Err(invalid(format!(
                    "the yarn boundaries beta_fast {beta_fast} and beta_slow {beta_slow} must \
                     be positive and finite"
                )));
            }
        }
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(positions)
            .ptr(table)
            .u32(rot)
            .u32(rows)
            .f32(freq_base)
            .f32(factor)
            .u32(original_context)
            .f32(beta_fast)
            .f32(beta_slow);
        // SAFETY: the argument list matches ares_ds4_rope_table.
        unsafe { self.rope_table.launch(stream, [rows, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Finishes `n_vec` rows of `len` f32 values each: an optional RMS norm
    /// with `weight` and `eps`, an optional adjacent-pair RoPE of the last
    /// `rope_dim` values, an optional reference rounding, and an f32 or f16
    /// output. The result is written to `dst` when that is present, otherwise
    /// back to `x` in place.
    ///
    /// - `x`: `n_vec` rows, `stride` f32 values apart (`stride >= len`).
    /// - `weight`: null for no norm, or `len` f32 values shared by the rows.
    /// - `rope_dim`: 0, or a multiple of 32 at most `len` (64 for this model).
    ///   The pairs are the last `rope_dim` values of the row.
    /// - `vectors_per_position`: rows per pose (1 for K/V rows, cells and index
    ///   keys; 64 for queries and the attention output; 32 for indexer
    ///   queries). The table row of vector `v` is `v / vectors_per_position`.
    /// - `rope`: the `float2` table of [`DeepSeek41Kernels::rope_table`] for
    ///   the logical rows, required when `rope_dim > 0`. `inverse` conjugates
    ///   the rotation (the attention output uses it).
    /// - `quant`: 0 none, 1 `fp8_round(32)`, 2 `fp4_round(16, E4M3)`, 3
    ///   `fp4_round(32, power of two)`.
    /// - `dst_f16`: with `dst`, write `__half` values instead of f32.
    /// - `dst`: null for the in-place f32 output, or a separate buffer of
    ///   `dst_stride` values per row (`>= len`): f32 values when `dst_f16` is
    ///   false, halves when it is true. When `dst` equals `x` it must be f32
    ///   with `dst_stride == stride`.
    ///
    /// `len` is a multiple of 32 and at most 2048.
    ///
    /// # Safety
    ///
    /// The pointers address live memory on the stream's device of the sizes
    /// above; f32 pointers are 4-byte aligned and the rope table is 8-byte
    /// aligned. `dst` may overlap `x` only as the exact f32 in-place case.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn finish_f32(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        const THREADS: u32 = 256;
        const MAX_LEN: u32 = 8 * THREADS;
        let invalid = |detail: String| crate::error::Error::Invalid {
            what: "DeepSeek-V4.1 finishing",
            detail,
        };
        if len == 0 || !len.is_multiple_of(32) || len > MAX_LEN {
            return Err(invalid(format!(
                "a row of {len} values is not a multiple of 32 at most {MAX_LEN}"
            )));
        }
        if stride < u64::from(len) {
            return Err(invalid(format!("the row stride {stride} is less than {len} values")));
        }
        if vectors_per_position == 0 {
            return Err(invalid("vectors_per_position is 0".into()));
        }
        if rope_dim != 0 {
            if !rope_dim.is_multiple_of(32) || rope_dim > len {
                return Err(invalid(format!(
                    "a rotated width of {rope_dim} is not a multiple of 32 at most {len}"
                )));
            }
            if rope.is_none() {
                return Err(invalid(format!("a rotated width of {rope_dim} needs a rope table")));
            }
        }
        if quant > 3 {
            return Err(invalid(format!("quant {quant} is not in 0..=3")));
        }
        if dst_f16 && dst.is_none() {
            return Err(invalid("an f16 destination needs a destination buffer".into()));
        }
        if let Some(d) = dst {
            if dst_stride < u64::from(len) {
                return Err(invalid(format!(
                    "the destination stride {dst_stride} is less than {len} values"
                )));
            }
            if d == x && (dst_f16 || dst_stride != stride) {
                return Err(invalid("in-place output requires f32 and the source stride".into()));
            }
        }
        if n_vec == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .u32(n_vec)
            .u32(len)
            .u64(stride)
            .ptr(weight.unwrap_or(DevicePtr::NULL))
            .f32(eps)
            .u32(rope_dim)
            .u32(vectors_per_position)
            .ptr(rope.unwrap_or(DevicePtr::NULL))
            .u32(u32::from(inverse))
            .u32(quant)
            .u32(u32::from(dst_f16))
            .ptr(dst.unwrap_or(DevicePtr::NULL))
            .u64(dst_stride);
        // SAFETY: the argument list matches ares_ds4_finish_f32.
        unsafe { self.finish_f32.launch(stream, [n_vec, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Stores `n_vec` rows of `len` f32 values into the K and V rows of the
    /// attention cache cells as q8 rows of Ares (converted entries), as f16
    /// rows of converted entries when `geo` is f16/f16, or as saturating f16
    /// rows of exact entries.
    ///
    /// Cell `v` is `cells[v]` when `cells` is present, else
    /// `cell0 + v * cell_step`. A page holds `cells_per_page` cells (128 for
    /// ratio 1 and the window, 64 for ratio 2): its entry is
    /// `attn_table[table_base + cell / cells_per_page]`, at
    /// `cell % cells_per_page` in that entry. A converted entry (bit 31 set)
    /// is written into `conv_pool`: with q8 geometry the q8 row (`544` bytes
    /// for 512 values, encoded like `ares_quant::encode_row(Q8)`) goes to the
    /// cell's K row and the same bytes to its V row; with f16 geometry each
    /// row is the cell's K and V f16 values. An exact entry (bit 31 clear) is
    /// written into `exact_pool` as the cell's K and V f16 rows in the exact
    /// layout.
    /// `src` rows are `src_stride` f32 values apart (`>= len`).
    ///
    /// `geo` is the converted-pool geometry. Phase 3 stores one shared KV head:
    /// `k = Q8`, `v = Q8`, `head_dim = len`, `kv_heads = 1`, `kv_total = 1`,
    /// `first_kv_head = 0` (`q_per_kv = 64` for the model; unused here). `len`
    /// is a multiple of 32 at most 4095 (the geometry's 12-bit head size).
    ///
    /// # Safety
    ///
    /// The buffers address live memory on the stream's device. Every cell the
    /// launch writes lies in an entry of `attn_table` at or after `table_base`:
    /// a converted entry in `conv_pool` (bit 30 clear; far entries are not
    /// supported), or an exact entry in `exact_pool`, which must be present
    /// when any such entry is written. `cells` holds `n_vec` cells when present.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn store_entry_rows(
        &self,
        stream: &Stream,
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
        geo: &crate::attention::CacheGeometry,
    ) -> Result<()> {
        use crate::attention::CacheFormat;
        let invalid = |detail: String| crate::error::Error::Invalid {
            what: "DeepSeek-V4.1 entry store",
            detail,
        };
        if len == 0 || !len.is_multiple_of(32) || len > 4095 {
            return Err(invalid(format!(
                "a row of {len} values is not a multiple of 32 at most 4095"
            )));
        }
        let pair = (geo.k, geo.v);
        if pair != (CacheFormat::Q8, CacheFormat::Q8)
            && pair != (CacheFormat::F16, CacheFormat::F16)
        {
            return Err(invalid(format!(
                "the store writes q8 or f16 rows, got K {:?} and V {:?}",
                geo.k, geo.v
            )));
        }
        if geo.head_dim != len {
            return Err(invalid(format!(
                "the geometry head size {} is not the {len} values of a row",
                geo.head_dim
            )));
        }
        if geo.kv_heads != 1 || geo.kv_total != 1 || geo.first_kv_head != 0 {
            return Err(invalid(format!(
                "the store writes one shared KV head at head 0; got kv_heads {}, kv_total {}, \
                 first_kv_head {}",
                geo.kv_heads, geo.kv_total, geo.first_kv_head
            )));
        }
        if src_stride < u64::from(len) {
            return Err(invalid(format!("the row stride {src_stride} is less than {len} values")));
        }
        if cells_per_page != 64 && cells_per_page != 128 {
            return Err(invalid(format!("cells per page {cells_per_page} is not 64 or 128")));
        }
        if n_vec == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(src)
            .u32(n_vec)
            .u32(len)
            .u64(src_stride)
            .ptr(cells.unwrap_or(DevicePtr::NULL))
            .u32(cell0)
            .u32(cell_step)
            .u32(cells_per_page)
            .ptr(attn_table)
            .u32(table_base)
            .ptr(exact_pool.unwrap_or(DevicePtr::NULL))
            .ptr(conv_pool)
            .u64(geo.config());
        // SAFETY: the argument list matches ares_ds4_store_entry_rows.
        unsafe { self.store_entry_rows.launch(stream, [n_vec, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Copies `n_vec` f16 indexer keys of `key_dim` values into the indexer key
    /// pool. Cell `v` is `cells[v]` when `cells` is present, else `v`. Its slot
    /// is `key_table[table_base + cell / cells_per_page]`, and the key is
    /// copied to `key_pool + slot * slot_bytes +
    /// (cell % cells_per_page) * key_dim * 2`, `key_dim * 2` bytes (the layout
    /// of a 128-cell slot of the indexer pool; cells_per_page 128 for ratio 1
    /// and 64 for ratio 2).
    ///
    /// `src` rows are `src_stride` halves apart (`>= key_dim`). `slot_bytes` is
    /// the size of one slot in bytes (`>= 128 * key_dim * 2`; `32768` for 128
    /// values).
    ///
    /// # Safety
    ///
    /// `src` holds `n_vec * src_stride` halves, `key_table` the entries the
    /// cells lie in after `table_base`, and `key_pool` the slots those entries
    /// name, all live on the stream's device. `src` is 2-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn store_index_keys(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        let invalid = |detail: String| crate::error::Error::Invalid {
            what: "DeepSeek-V4.1 index key store",
            detail,
        };
        if key_dim == 0 {
            return Err(invalid("key_dim is 0".into()));
        }
        let row_bytes = u64::from(key_dim) * 2;
        let min_slot_bytes = row_bytes * 128;
        if slot_bytes < min_slot_bytes {
            return Err(invalid(format!(
                "a slot of {slot_bytes} bytes cannot hold 128 keys of {key_dim} halves \
                 ({min_slot_bytes} bytes)"
            )));
        }
        if src_stride < u64::from(key_dim) {
            return Err(invalid(format!(
                "the row stride {src_stride} is less than {key_dim} halves"
            )));
        }
        if cells_per_page != 64 && cells_per_page != 128 {
            return Err(invalid(format!("cells per page {cells_per_page} is not 64 or 128")));
        }
        if n_vec == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(src)
            .u32(n_vec)
            .u32(key_dim)
            .u64(src_stride)
            .u32(cells_per_page)
            .ptr(cells.unwrap_or(DevicePtr::NULL))
            .ptr(key_table)
            .u32(table_base)
            .ptr(key_pool)
            .u64(slot_bytes);
        // SAFETY: the argument list matches ares_ds4_store_index_keys.
        unsafe { self.store_index_keys.launch(stream, [n_vec, 1, 1], [128, 1, 1], 0, args) }
    }
}

/// Indexer query heads of DeepSeek-V4.1 (`attention.indexer.head_count`).
const DS4_INDEX_HEADS: u32 = 32;
/// Width of an indexer key and query head (`attention.indexer.key_length`).
const DS4_INDEX_KEY_DIM: u32 = 128;
/// The rotated pairs of an indexer head (`rope.dimension_count`).
const DS4_INDEX_ROPE_DIM: u32 = 64;
/// Cells one thread block of `ares_ds4_indexer_score` scores.
const DS4_INDEX_SCORE_TILE: u32 = 64;
/// Threads of the selection and candidate-mask blocks.
const DS4_SELECT_THREADS: u32 = 512;

impl DeepSeek41Kernels {
    /// Compresses projected rows into compressed K/V latents with the block
    /// state of the reference compressor.
    ///
    /// `ratio == 1`: `latent[t] = rms_norm(kv_proj[t], weight)` for every row
    /// (one block per row; `gate_proj`, `kv_state` and `score_state` are not
    /// read).
    ///
    /// `ratio == 2` (or any `ratio > 1` supported by the kernel): rows are
    /// consumed one at a time; row `p0 + t` is stored in slot
    /// `(p0 + t) % ratio` of the two `[ratio][dim]` state arrays. When
    /// `(p0 + t + 1) % ratio == 0` the slots are mixed per dimension with a
    /// softmax of `score_state` and an RMS norm with `weight`, and the next
    /// row of `latent` is written. The `g`-th output row is global cell
    /// `floor(p0 / ratio) + g`; the number of output rows is
    /// `floor((p0 + rows) / ratio) - floor(p0 / ratio)`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `kv_proj`
    /// and (when `ratio > 1`) `gate_proj` hold `rows * dim` f32 values,
    /// `weight` `dim` f32 values, `latent` the output rows (at least
    /// `rows.div_ceil(ratio) * dim`, written from row 0), and for `ratio > 1`
    /// `kv_state` and `score_state` each `ratio * dim` f32 values. `p0` is
    /// non-negative. `ratio` is 1 or 2; `dim` is the latent width (512 in the
    /// model; the block is 512 threads up to that width and 1024 above it).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compress_pool(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        if ratio != 1 && ratio != 2 {
            return Err(crate::error::invalid(
                "compressor",
                format!("ratio {ratio} is not 1 or 2"),
            ));
        }
        if p0 < 0 {
            return Err(crate::error::invalid("compressor", format!("p0 {p0} is negative")));
        }
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(crate::error::invalid("compressor", "dim is 0".into()));
        }
        crate::error::check_align("compressor", kv_proj, 4)?;
        crate::error::check_align("compressor", weight, 4)?;
        crate::error::check_align("compressor", latent, 4)?;
        if ratio > 1 {
            crate::error::check_align("compressor", gate_proj, 4)?;
            crate::error::check_align("compressor", kv_state, 4)?;
            crate::error::check_align("compressor", score_state, 4)?;
        }
        let args = Args::new()
            .ptr(kv_proj)
            .ptr(gate_proj)
            .ptr(weight)
            .ptr(kv_state)
            .ptr(score_state)
            .u32(ratio)
            .u64(p0 as u64)
            .u32(rows)
            .u32(dim)
            .f32(eps)
            .ptr(latent);
        let threads = if dim <= 512 { 512 } else { 1024 };
        let grid = if ratio == 1 { [rows, 1, 1] } else { [1, 1, 1] };
        // SAFETY: the argument list matches ares_ds4_compress_pool; every
        // pointer and size is the caller's guarantee.
        unsafe { self.compress_pool.launch(stream, grid, [threads, 1, 1], 0, args) }
    }

    /// Builds the yarn rotary table of `rows` positions for the compressed
    /// (and indexer) frequencies:
    /// `table[row][p] = (cos, sin)(positions[row] * freq[p])`, `p < rot / 2`.
    ///
    /// The frequencies and angles are computed in f64 with the formula of the
    /// reference; when `original_context > 0` the yarn ramp with `factor`,
    /// `beta_fast` and `beta_slow` is applied.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `positions`
    /// holds `rows` i32 values and `table` `rows * (rot / 2)` `float2` pairs
    /// (8-byte aligned). `rot` is even and in `2..=2048`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_rope_table(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freq_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<()> {
        if rot == 0 || rot > 2048 || !rot.is_multiple_of(2) {
            return Err(crate::error::invalid(
                "indexer rope table",
                format!("rot {rot} is not an even value in 2..=2048"),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        crate::error::check_align("indexer rope table", positions, 4)?;
        crate::error::check_align("indexer rope table", table, 8)?;
        let args = Args::new()
            .ptr(positions)
            .ptr(table)
            .u32(rows)
            .u32(rot)
            .f32(freq_base)
            .f32(factor)
            .u32(original_context)
            .f32(beta_fast)
            .f32(beta_slow);
        let threads = (rot / 2).next_multiple_of(32);
        // SAFETY: the argument list matches ares_ds4_indexer_rope_table.
        unsafe { self.indexer_rope_table.launch(stream, [rows, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Finishes the indexer queries of `rows` rows after the existing
    /// `indexer.attn_q_b @ qr` product: for every head of 128 values, rotates
    /// the last 64 values with the compressed-frequency table and applies
    /// `fp4_round(block 32, power-of-two scale)` in place or into `out`.
    ///
    /// `rope` is the table of [`DeepSeek41Kernels::indexer_rope_table`] for
    /// the token positions (`rows` rows of 32 `float2` pairs, one per token;
    /// every head of the token uses the same row).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `q` and
    /// `out` hold `rows * n_head * key_dim` f32 values (`[row][head][value]`),
    /// `rope` `rows * (rope_dim / 2)` `float2` pairs (8-byte aligned), and
    /// `out` may alias `q`. `n_head == 32`, `key_dim == 128`, `rope_dim == 64`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_query_finish(
        &self,
        stream: &Stream,
        q: DevicePtr,
        rope: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n_head: u32,
        key_dim: u32,
        rope_dim: u32,
    ) -> Result<()> {
        if n_head != DS4_INDEX_HEADS
            || key_dim != DS4_INDEX_KEY_DIM
            || rope_dim != DS4_INDEX_ROPE_DIM
        {
            return Err(crate::error::invalid(
                "indexer queries",
                format!(
                    "geometry {n_head} heads x {key_dim} values with rope {rope_dim} is not \
                     {DS4_INDEX_HEADS} x {DS4_INDEX_KEY_DIM} with rope {DS4_INDEX_ROPE_DIM}"
                ),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let items = rows.checked_mul(n_head).ok_or_else(|| {
            crate::error::invalid("indexer queries", "rows times heads overflows u32".into())
        })?;
        crate::error::check_align("indexer queries", q, 4)?;
        crate::error::check_align("indexer queries", out, 4)?;
        crate::error::check_align("indexer queries", rope, 8)?;
        let args =
            Args::new().ptr(q).ptr(rope).ptr(out).u32(rows).u32(n_head).u32(key_dim).u32(rope_dim);
        // SAFETY: the argument list matches ares_ds4_indexer_query_finish.
        unsafe { self.indexer_query_finish.launch(stream, [items, 1, 1], [128, 1, 1], 0, args) }
    }

    /// Finishes the indexer keys of compressed cells and writes them as f16
    /// into the QSA key pool: per row, `rms_norm(k, k_norm)`, RoPE on the last
    /// 64 values with `rope` (built for positions `cell * ratio`), then
    /// `fp4_round(block 32, power-of-two scale)`. Cell `cell0 + r` goes to
    /// slot `key_table[table_base + (cell0 + r) / cells_per_page]`, cell offset
    /// `(cell0 + r) % cells_per_page`, 128 f16 values (256 bytes) at that
    /// offset (`cells_per_page` 128 for ratio 1 and 64 for ratio 2).
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `k` holds
    /// `rows * key_dim` f32 values, `k_norm` `key_dim` f32 values, `rope`
    /// `rows * (rope_dim / 2)` `float2` pairs (8-byte aligned), `key_table`
    /// `table_base + ceil((cell0 + rows) / 128)` u32 entries (4-byte aligned),
    /// and `key_pool` the named slots, 32768 bytes each (2-byte aligned).
    /// `key_dim == 128`, `rope_dim == 64`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_key_finish(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        if key_dim != DS4_INDEX_KEY_DIM || rope_dim != DS4_INDEX_ROPE_DIM {
            return Err(crate::error::invalid(
                "indexer keys",
                format!(
                    "geometry {key_dim} values with rope {rope_dim} is not \
                     {DS4_INDEX_KEY_DIM} with rope {DS4_INDEX_ROPE_DIM}"
                ),
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        cell0.checked_add(rows).ok_or_else(|| {
            crate::error::invalid("indexer keys", "cell0 plus rows overflows u32".into())
        })?;
        if cells_per_page != 64 && cells_per_page != 128 {
            return Err(crate::error::invalid(
                "indexer keys",
                format!("cells per page {cells_per_page} is not 64 or 128"),
            ));
        }
        crate::error::check_align("indexer keys", k, 4)?;
        crate::error::check_align("indexer keys", k_norm, 4)?;
        crate::error::check_align("indexer keys", rope, 8)?;
        crate::error::check_align("indexer keys", key_table, 4)?;
        crate::error::check_align("indexer keys", key_pool, 2)?;
        let args = Args::new()
            .ptr(k)
            .ptr(k_norm)
            .ptr(rope)
            .ptr(key_table)
            .ptr(key_pool)
            .u32(table_base)
            .u32(cell0)
            .u32(cells_per_page)
            .u32(rows)
            .u32(key_dim)
            .u32(rope_dim)
            .f32(eps);
        // SAFETY: the argument list matches ares_ds4_indexer_key_finish.
        unsafe { self.indexer_key_finish.launch(stream, [rows, 1, 1], [128, 1, 1], 0, args) }
    }

    /// Scores every visible cell of every row of the indexer:
    /// `scores[row][cell] = sum_h max(q[row][h] . key[cell], 0) * w[row][h] * wscale`.
    ///
    /// `q` is `[rows][32][128]` f32 (the output of
    /// [`DeepSeek41Kernels::indexer_query_finish`]), `w` is `[rows][32]` f32
    /// (`indexer.proj @ x`, scaled here by `wscale = 1 / sqrt(128) / sqrt(32) =
    /// 1 / 64`), and the keys are f16 in the QSA pool: cell `j` lies in
    /// `key_pool` slot `key_table[table_base + j / 128]` at offset
    /// `(j % 128) * 128 * 2` bytes. Cells `cell < n_cells[row]` are written at
    /// `scores[row * score_stride + cell]`; cells past `n_cells[row]` are not
    /// written. When `cand_mask` is `Some`, a cell whose candidate block bit
    /// (`block = cell / cand_block`, bit `block % 32` of
    /// `cand_mask[row * mask_stride_words + block / 32]`) is zero is written
    /// as `-INFINITY`; layers above the candidate source pass the mask of
    /// layer 20, layer 20 itself passes `None`.
    ///
    /// Grid `(ceil(max_cells / 64), rows)`, block 256, no dynamic shared
    /// memory (24704 bytes static). The launch requires `n_head == 32`,
    /// `key_dim == 128`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `q`
    /// `rows * 32 * 128` f32 values, `w` `rows * 32` f32 values, `n_cells`
    /// `rows` u32 values each at most `max_cells` and at most `score_stride`,
    /// `scores` `rows * score_stride` f32 values, `key_table` and `key_pool`
    /// covering every cell of the rows (32768 bytes per slot), and `cand_mask`
    /// (when present) `rows * mask_stride_words` u32 words. All f32/u32
    /// pointers are 4-byte aligned, `key_pool` 2-byte aligned; `cand_block` is
    /// positive when a mask is given.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_score(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        if n_head != DS4_INDEX_HEADS || key_dim != DS4_INDEX_KEY_DIM {
            return Err(crate::error::invalid(
                "indexer scores",
                format!(
                    "{n_head} heads of {key_dim} values is not \
                     {DS4_INDEX_HEADS} heads of {DS4_INDEX_KEY_DIM} values"
                ),
            ));
        }
        if rows == 0 || max_cells == 0 {
            return Ok(());
        }
        if score_stride < max_cells {
            return Err(crate::error::invalid(
                "indexer scores",
                format!("score stride {score_stride} is less than max cells {max_cells}"),
            ));
        }
        if cand_mask.is_some() && (cand_block == 0 || mask_stride_words == 0) {
            return Err(crate::error::invalid(
                "indexer scores",
                "a candidate mask needs a positive block size and mask stride".into(),
            ));
        }
        if cells_per_page != 64 && cells_per_page != 128 {
            return Err(crate::error::invalid(
                "indexer scores",
                format!("cells per page {cells_per_page} is not 64 or 128"),
            ));
        }
        crate::error::check_align("indexer scores", q, 4)?;
        crate::error::check_align("indexer scores", w, 4)?;
        crate::error::check_align("indexer scores", key_pool, 2)?;
        crate::error::check_align("indexer scores", key_table, 4)?;
        crate::error::check_align("indexer scores", n_cells, 4)?;
        crate::error::check_align("indexer scores", scores, 4)?;
        if let Some(mask) = cand_mask {
            crate::error::check_align("indexer scores", mask, 4)?;
        }
        let args = Args::new()
            .ptr(q)
            .ptr(w)
            .f32(wscale)
            .ptr(key_pool)
            .ptr(key_table)
            .u32(table_base)
            .u32(cells_per_page)
            .u32(key_dim)
            .u32(n_head)
            .ptr(n_cells)
            .ptr(cand_mask.unwrap_or(DevicePtr::NULL))
            .u32(cand_block)
            .u32(mask_stride_words)
            .u32(rows)
            .u32(max_cells)
            .ptr(scores)
            .u32(score_stride);
        let grid = [max_cells.div_ceil(DS4_INDEX_SCORE_TILE), rows, 1];
        // SAFETY: the argument list matches ares_ds4_indexer_score.
        unsafe { self.indexer_score.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// Computes the maximum score of each candidate block of `block` cells:
    /// `block_scores[row][b] = max(scores[row][b*block .. min((b+1)*block, n)])`.
    /// The last block of each row (`(n - 1) / block`) is pinned to `+INFINITY`.
    ///
    /// Grid `(ceil(ceil(score_stride / block) / 256), rows)`, block 256, no
    /// shared memory.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `scores`
    /// `rows * score_stride` f32 values, `n_cells` `rows` u32 values,
    /// `block_scores` `rows * block_stride` f32 values with `block_stride >=
    /// ceil(score_stride / block)`. `block > 0`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn candidate_max(
        &self,
        stream: &Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        block_scores: DevicePtr,
        rows: u32,
        score_stride: u32,
        block_stride: u32,
        block: u32,
    ) -> Result<()> {
        if rows == 0 || score_stride == 0 {
            return Ok(());
        }
        if block == 0 {
            return Err(crate::error::invalid(
                "candidate max",
                "the candidate block size is 0".into(),
            ));
        }
        let max_blocks = score_stride.div_ceil(block);
        if block_stride < max_blocks {
            return Err(crate::error::invalid(
                "candidate max",
                format!("block stride {block_stride} is less than {max_blocks} blocks"),
            ));
        }
        crate::error::check_align("candidate max", scores, 4)?;
        crate::error::check_align("candidate max", n_cells, 4)?;
        crate::error::check_align("candidate max", block_scores, 4)?;
        let args = Args::new()
            .ptr(scores)
            .ptr(n_cells)
            .ptr(block_scores)
            .u32(rows)
            .u32(score_stride)
            .u32(block_stride)
            .u32(block);
        let grid = [max_blocks.div_ceil(256), rows, 1];
        // SAFETY: the argument list matches ares_ds4_candidate_max.
        unsafe { self.candidate_max.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// Selects the candidate blocks of the candidate source layer (layer 20 in
    /// the model): among `n_blocks[row]` blocks, marks in `mask_words` the
    /// bits of the `min(topk_blocks, n_blocks[row])` largest block scores
    /// (ties by lower block index) whose score is greater than `-INFINITY`.
    /// Bit `b` of a row is `1 << (b % 32)` in word `b / 32`; the row's words
    /// are zeroed first.
    ///
    /// Grid `(rows, 1, 1)`, block 512, no dynamic shared memory.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run:
    /// `block_scores` `rows * block_stride` f32 values, `n_blocks` `rows` u32
    /// values each at most `block_stride`, `mask_words` `rows *
    /// mask_stride_words` u32 words with `mask_stride_words >=
    /// ceil(max(n_blocks) / 32)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn candidate_blocks(
        &self,
        stream: &Stream,
        block_scores: DevicePtr,
        n_blocks: DevicePtr,
        mask_words: DevicePtr,
        rows: u32,
        block_stride: u32,
        topk_blocks: u32,
        mask_stride_words: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if mask_stride_words == 0 || block_stride == 0 {
            return Err(crate::error::invalid(
                "candidate blocks",
                "a zero stride leaves no mask or scores".into(),
            ));
        }
        crate::error::check_align("candidate blocks", block_scores, 4)?;
        crate::error::check_align("candidate blocks", n_blocks, 4)?;
        crate::error::check_align("candidate blocks", mask_words, 4)?;
        let args = Args::new()
            .ptr(block_scores)
            .ptr(n_blocks)
            .ptr(mask_words)
            .u32(rows)
            .u32(block_stride)
            .u32(topk_blocks)
            .u32(mask_stride_words);
        // SAFETY: the argument list matches ares_ds4_candidate_blocks.
        unsafe {
            self.candidate_blocks.launch(stream, [rows, 1, 1], [DS4_SELECT_THREADS, 1, 1], 0, args)
        }
    }

    /// Selects the top-k cells of every row and returns their indices in
    /// ascending order. Per row: `count = min(top_k, n_cells[row])` cells with
    /// the largest score (ties by lower cell index) are chosen, then written
    /// sorted by index into `cells[row * cell_stride + 0 .. count]`;
    /// `counts[row]` gets `count`. Rows with `n <= top_k` return all cells
    /// `0..n`. Cells equal to `-INFINITY` are ordered below every finite
    /// score (and below `+INFINITY`), as the reference's `total_cmp` does.
    ///
    /// Grid `(rows, 1, 1)`, block 512, no dynamic shared memory.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `scores`
    /// `rows * score_stride` f32 values, `n_cells` `rows` u32 values at most
    /// `score_stride`, `counts` `rows` u32 values, and `cells` `rows *
    /// cell_stride` u32 values with `cell_stride >= min(top_k,
    /// max(n_cells))`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select_cells(
        &self,
        stream: &Stream,
        scores: DevicePtr,
        n_cells: DevicePtr,
        cells: DevicePtr,
        counts: DevicePtr,
        rows: u32,
        score_stride: u32,
        top_k: u32,
        cell_stride: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if top_k == 0 {
            return Err(crate::error::invalid("cell selection", "top_k is 0".into()));
        }
        if cell_stride == 0 || score_stride == 0 {
            return Err(crate::error::invalid(
                "cell selection",
                "a zero stride leaves no room for scores or cells".into(),
            ));
        }
        crate::error::check_align("cell selection", scores, 4)?;
        crate::error::check_align("cell selection", n_cells, 4)?;
        crate::error::check_align("cell selection", cells, 4)?;
        crate::error::check_align("cell selection", counts, 4)?;
        let args = Args::new()
            .ptr(scores)
            .ptr(n_cells)
            .ptr(cells)
            .ptr(counts)
            .u32(rows)
            .u32(score_stride)
            .u32(top_k)
            .u32(cell_stride);
        // SAFETY: the argument list matches ares_ds4_select_cells.
        unsafe {
            self.select_cells.launch(stream, [rows, 1, 1], [DS4_SELECT_THREADS, 1, 1], 0, args)
        }
    }
}

fn ds4_attention_valid(geo: &crate::attention::CacheGeometry) -> Result<()> {
    use crate::attention::CacheFormat;
    let invalid = |detail: String| {
        Err(crate::error::Error::Invalid { what: "DeepSeek-V4.1 attention geometry", detail })
    };
    if geo.head_dim != 512
        || geo.kv_heads != 1
        || geo.kv_total != 1
        || geo.first_kv_head != 0
        || geo.q_per_kv != 64
    {
        return invalid(format!(
            "expected head_dim 512, 64 query heads, one KV head at head 0 and no split; got {geo:?}"
        ));
    }
    if geo.k != geo.v || !matches!(geo.k, CacheFormat::F16 | CacheFormat::Q8) {
        return invalid(format!(
            "expected equal K and V formats of f16 or q8 (a cell is one vector read from K); \
             got k {:?}, v {:?}",
            geo.k, geo.v
        ));
    }
    Ok(())
}

impl DeepSeek41Kernels {
    /// Attention of DeepSeek-V4.1 over the sparse window and compressed cells:
    /// `n_items` [`crate::AttnItem`] rows, each one row of
    /// 64 query heads (one KV head), reading converted q8/f16 or exact f16
    /// entries from the pools of `geo` and writing one normalized partial state
    /// per item slot.
    ///
    /// `items` holds `n_items` Ares `AttnItem`s (48 bytes each; `n_rows` must be
    /// 1, `kv_head` 0, `slot` the piece index); `ranges` holds all
    /// `(start, end, before)` triples; `rows` the `AttnRow`s; `row_ids` maps
    /// each item's `row0` to its row in `q`, `rows`, and the state buffers.
    /// `tables` is the sequence's page table, `exact_pool`/`converted_pool` the
    /// layer's pools (each slot laid out by `CacheGeometry`; every cell's K and
    /// V rows hold the same vector), and `far_pool`/`far_map`/`far_blocks` the
    /// converted pool's far slots and copies (null when none is far).
    ///
    /// `q` is `[rows][kv_total * 64][512]` f32 after the model's forward RoPE
    /// (the kernel applies the q8 WHT itself when the rows are rotated and
    /// un-rotates the output before writing the state). `st_acc` is
    /// `[slots][64][512]` f32 and `st_lse` `[slots][64]` f32; `scale` is
    /// `1 / sqrt(512)` (the kernel multiplies it by log2(e) for base-2
    /// softmax). The sink and the merge of pieces are in [`Self::attn_merge`];
    /// rows with no cells write zero output and `-inf` lse.
    ///
    /// # Safety
    ///
    /// All pointers address live memory on `stream`'s device for the launch:
    /// `items` `n_items * 48` bytes, `ranges` the triples the items name,
    /// `rows` the `AttnRow`s named by `row_ids` (`n_items` u32s), `tables` all entries the
    /// items index, the pools the slots their entries name (`q` and state
    /// buffers as described). Every item has `n_rows == 1`, and every range's
    /// cell is valid in its table and pool; each cell's K and V rows are the
    /// same bytes. `geo` passes the fixed geometry validation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sparse_attn(
        &self,
        stream: &Stream,
        geo: &crate::attention::CacheGeometry,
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
    ) -> Result<()> {
        ds4_attention_valid(geo)?;
        if n_items == 0 {
            return Ok(());
        }
        let blocks_per_item = geo.q_per_kv / 8;
        let grid_x =
            n_items.checked_mul(blocks_per_item).ok_or_else(|| crate::error::Error::Invalid {
                what: "DeepSeek-V4.1 attention",
                detail: format!("{n_items} items of {} blocks overflow the grid", blocks_per_item),
            })?;
        let args = Args::new()
            .ptr(items)
            .ptr(ranges)
            .ptr(rows)
            .ptr(row_ids)
            .ptr(tables)
            .ptr(exact_pool)
            .ptr(converted_pool)
            .ptr(far_pool)
            .ptr(far_map)
            .ptr(far_blocks)
            .ptr(q)
            .ptr(st_acc)
            .ptr(st_lse)
            .u64(geo.config())
            .f32(scale * std::f32::consts::LOG2_E);
        // SAFETY: the caller's contract; the grid covers `n_items * 8` blocks
        // of 8 heads each, and the kernel uses no dynamic shared memory.
        unsafe { self.sparse_attn.launch(stream, [grid_x, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Merges the partial states of each row and adds the learned attention
    /// sink, writing the normalized output in the original (un-rotated)
    /// domain.
    ///
    /// `rows` has `n_rows` Ares `AttnRow`s; row `r` owns slots
    /// `slot_base .. slot_base + n_slots`. `st_acc` is
    /// `[slots][n_head][dim]` f32, `st_lse` `[slots][n_head]` f32 (base 2),
    /// `sinks` `[n_head]` f32 in natural-log score units, and `out`
    /// `[n_rows][n_head][dim]` f32. A row with zero slots is left untouched.
    /// Rows with slots must run [`Self::attn_finish`] afterwards (inverse RoPE of
    /// the last 64 values per head and `fp8_round(32)`).
    ///
    /// # Safety
    ///
    /// `n_head == 64` and `dim == 512`; all pointers address live memory on
    /// `stream`'s device; every row's slots lie within the state buffers and
    /// `out` does not overlap `st_acc`/`st_lse`/`rows`/`sinks`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_merge(
        &self,
        stream: &Stream,
        rows: DevicePtr,
        st_acc: DevicePtr,
        st_lse: DevicePtr,
        sinks: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
        out: DevicePtr,
    ) -> Result<()> {
        if n_head != 64 || dim != 512 {
            return Err(crate::error::Error::Invalid {
                what: "DeepSeek-V4.1 attention merge",
                detail: format!("expected 64 heads of 512 values, got {n_head} heads of {dim}"),
            });
        }
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(rows)
            .ptr(st_acc)
            .ptr(st_lse)
            .ptr(sinks)
            .u32(n_rows)
            .u32(n_head)
            .u32(dim)
            .ptr(out);
        // SAFETY: the caller's contract; one block per (row, head), 256
        // threads, no shared memory.
        unsafe { self.attn_merge.launch(stream, [n_rows, n_head, 1], [256, 1, 1], 0, args) }
    }

    /// Finishes the merged attention output of each row: inverse RoPE of the
    /// last 64 values of each head at `positions[row]` and `fp8_round(32)` of
    /// the output.
    ///
    /// `out` is `[n_rows][n_head][512]` f32 in place; `positions` holds
    /// `n_rows` u32 token positions; `freqs` holds 32 f64 frequencies (the
    /// layer's `rope_dim / 2` window or compressed Yarn table) on the device.
    /// The reference finish is also implemented by the shared `finish_f32`
    /// kernel (`quant=1`, `inverse=1`, `vpp=64`); this method is the
    /// self-contained variant used by the attention tests.
    ///
    /// # Safety
    ///
    /// `n_head == 64` and `dim == 512`; all pointers address live memory on
    /// `stream`'s device of the sizes above.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_finish(
        &self,
        stream: &Stream,
        out: DevicePtr,
        positions: DevicePtr,
        freqs: DevicePtr,
        n_rows: u32,
        n_head: u32,
        dim: u32,
    ) -> Result<()> {
        if n_head != 64 || dim != 512 {
            return Err(crate::error::Error::Invalid {
                what: "DeepSeek-V4.1 attention finish",
                detail: format!("expected 64 heads of 512 values, got {n_head} heads of {dim}"),
            });
        }
        if n_rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(out).ptr(positions).ptr(freqs).u32(n_rows).u32(n_head).u32(dim);
        // SAFETY: the caller's contract; one block per (row, head), 256
        // threads, no shared memory.
        unsafe { self.attn_finish.launch(stream, [n_rows, n_head, 1], [256, 1, 1], 0, args) }
    }
}

impl DeepSeek41Kernels {
    /// `y[b * n_out + row] = W[row] . x[b]` for `n_batch` activation rows, with
    /// the products accumulated in f64 from the weights and activations as f32
    /// and written as f32.
    ///
    /// `w` is the matrix as GGUF stores it: `n_out` rows of `n_in` values in
    /// whole blocks of `ty`. `q` is the prepared activations of `n_batch` rows
    /// of `n_in` values in the layout of
    /// [`Kernels::quantize_activations`](crate::Kernels::quantize_activations):
    /// `n_batch * n_in` int8 codes, then the `(d, s)` pairs, then from
    /// `ares_act_x_offset(n_batch * n_in)` the f32 copy `x`, row `b` at
    /// `x + b * n_in`. `y` holds `n_batch` rows of `n_out` f32 values, row `b`
    /// at `y + b * n_out`.
    ///
    /// `n_batch` is 1 to [`MAX_PRECISE_BATCH`], and `n_in * n_batch` must fit
    /// in 32 bits (the prepared layout's value count). `n_batch == 1` keeps the
    /// one-row kernel (one warp per output row, eight rows per block). A larger
    /// batch runs the batch kernel: one block per output row, the row's weights
    /// decoded once into `n_in * 4` bytes of shared memory and reused for every
    /// batch row. Each row's lane sum and warp tree are those of the one-row
    /// kernel, so `y[b * n_out + row]` is bit for bit what a one-row launch
    /// writes for row `b`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` holds the
    /// matrix as GGUF stores it, `q` holds the prepared activations above
    /// (16-byte aligned), and `y` holds `n_batch * n_out` f32 values (4-byte
    /// aligned); the ranges do not overlap.
    ///
    /// The batch kernel needs `n_in * 4` bytes of shared memory within the
    /// device's opt-in limit; a width that does not fit is refused with an
    /// error.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matvec_precise(
        &self,
        stream: &Stream,
        ty: ares_core::GgmlType,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        let Some(index) = types::index(ty) else {
            return Err(invalid("precise matvec", format!("{ty} is not a weight type")));
        };
        if n_batch == 0 || n_batch > MAX_PRECISE_BATCH {
            return Err(invalid(
                "precise matvec",
                format!(
                    "{n_batch} activation rows; the precise kernel takes 1 to {MAX_PRECISE_BATCH}"
                ),
            ));
        }
        let block_values = ty.block_values();
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(invalid(
                "precise matvec",
                format!("{n_in} columns are not a whole number of {ty} blocks of {block_values}"),
            ));
        }
        if n_in.checked_mul(n_batch).is_none() {
            return Err(invalid(
                "precise matvec",
                format!("{n_in} columns times {n_batch} rows overflow 32 bits"),
            ));
        }
        let align = match ty {
            ares_core::GgmlType::F32 => 4,
            ares_core::GgmlType::F16 | ares_core::GgmlType::BF16 => 2,
            _ => types::TYPES[index].exact_align.unwrap_or(2),
        };
        check_align("precise matvec", w, align)?;
        check_align("precise matvec", q, 16)?;
        check_align("precise matvec", y, 4)?;
        if n_out == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(w).ptr(q).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
        if n_batch == 1 {
            let function = self.mv_precise[index]
                .as_ref()
                .ok_or_else(|| invalid("precise matvec", format!("no kernel for {ty}")))?;
            let grid = [n_out.div_ceil(8), 1, 1];
            // SAFETY: the caller's guarantees and the argument list of the kernel.
            return unsafe { function.launch(stream, grid, [256, 1, 1], 0, args) };
        }
        let shared = u64::from(n_in) * 4;
        if shared > u64::from(self.mv_precise_batch_shared) {
            return Err(invalid(
                "precise matvec",
                format!(
                    "{n_in} columns need {shared} bytes of shared memory for the batch kernel, \
                     and the device allows {}",
                    self.mv_precise_batch_shared
                ),
            ));
        }
        let function = self.mv_precise_batch[index]
            .as_ref()
            .ok_or_else(|| invalid("precise matvec", format!("no batch kernel for {ty}")))?;
        let grid = [n_out, 1, 1];
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { function.launch(stream, grid, [256, 1, 1], shared as u32, args) }
    }

    /// `y[row] = W[row] . x` for one prepared activation row and a Q6_K
    /// matrix, with the arithmetic and order of
    /// [`Self::matvec_precise`] (`n_batch == 1`) and bit-for-bit the same
    /// output: one warp per output row, each lane summing `e = lane, lane + 32,
    /// ...` in double and the same warp reduction. The kernel stages each Q6_K
    /// block once into shared memory with 16-byte weight loads and decodes its
    /// eight values per lane from the staged bytes, instead of the generic
    /// per-value decoder. Opt-in for the output head (`ARES_DS4_HEAD_FAST=1`).
    ///
    /// # Safety
    ///
    /// As [`Self::matvec_precise`] for `ty == Q6_K`, `n_batch == 1` and
    /// `n_in` a non-zero multiple of 256: on the stream's device and alive
    /// until the launch has run, `w` addresses `n_out` rows of `n_in` values
    /// (2-byte aligned), `q` holds the prepared activation row at the layout
    /// of `quantize_activations` (16-byte aligned), and `y` holds `n_out` f32
    /// values (4-byte aligned); the ranges do not overlap.
    pub unsafe fn matvec_precise_q6_fast(
        &self,
        stream: &Stream,
        w: DevicePtr,
        q: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        if n_in == 0 || !n_in.is_multiple_of(256) {
            return Err(invalid(
                "precise Q6_K fast matvec",
                format!("{n_in} columns are not a non-zero multiple of 256"),
            ));
        }
        check_align("precise Q6_K fast matvec", w, 2)?;
        check_align("precise Q6_K fast matvec", q, 16)?;
        check_align("precise Q6_K fast matvec", y, 4)?;
        if n_out == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(w).ptr(q).ptr(y).u32(n_in).u32(n_out);
        let grid = [n_out.div_ceil(8), 1, 1];
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.mv_precise_q6_fast.launch(stream, grid, [256, 1, 1], 0, args) }
    }

    /// Builds the rotary table of `rows` positions as `double2` pairs from the
    /// device frequency table `freqs` of `rot / 2` doubles.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `positions`
    /// holds `rows` i32 values, `table` `rows * (rot / 2)` `double2` pairs, and
    /// `freqs` `rot / 2` f64 values, all aligned to their element sizes.
    pub unsafe fn rope_table_f64(
        &self,
        stream: &Stream,
        positions: DevicePtr,
        table: DevicePtr,
        rot: u32,
        rows: u32,
        freqs: DevicePtr,
    ) -> Result<()> {
        if rot == 0 || !rot.is_multiple_of(2) || rot > 2048 {
            return Err(invalid(
                "rope table f64",
                format!("rot {rot} is not an even value in 2..=2048"),
            ));
        }
        check_align("rope table f64", positions, 4)?;
        check_align("rope table f64", table, 8)?;
        check_align("rope table f64", freqs, 8)?;
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(positions).ptr(table).u32(rot).u32(rows).ptr(freqs);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe {
            self.rope_table_f64.launch(
                stream,
                [rows, 1, 1],
                [(rot / 2).next_multiple_of(32), 1, 1],
                0,
                args,
            )
        }
    }

    /// Finishes rows with the reference arithmetic in double: optional RMS norm,
    /// optional RoPE with a `double2` table, an optional reference rounding and an
    /// f32 output.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` holds
    /// `n_vec` rows of `len` f32 values at `stride`, `weight` (when present)
    /// `len` f32 values, `rope` (when present) `n_vec / vectors_per_position`
    /// rows of `rope_dim / 2` `double2` pairs, and `dst` (when present) `n_vec`
    /// rows of `len` f32 values at `dst_stride`. Pointers are aligned to their
    /// element sizes; `dst` may equal `x` only with the same stride.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn finish_exact(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        let invalid = |detail: String| crate::error::Error::Invalid {
            what: "DeepSeek-V4.1 finishing",
            detail,
        };
        if len == 0 || !len.is_multiple_of(32) || len > 2048 {
            return Err(invalid(format!(
                "a row of {len} values is not a multiple of 32 at most 2048"
            )));
        }
        if stride < u64::from(len) {
            return Err(invalid(format!("the row stride {stride} is less than {len} values")));
        }
        if vectors_per_position == 0 {
            return Err(invalid("vectors_per_position is 0".into()));
        }
        if rope_dim != 0 {
            if !rope_dim.is_multiple_of(32) || rope_dim > len {
                return Err(invalid(format!(
                    "a rotated width of {rope_dim} is not a multiple of 32 at most {len}"
                )));
            }
            if rope.is_none() {
                return Err(invalid(format!("a rotated width of {rope_dim} needs a rope table")));
            }
        }
        if quant > 3 {
            return Err(invalid(format!("quant {quant} is not in 0..=3")));
        }
        check_align("finish exact", x, 4)?;
        if let Some(w) = weight {
            check_align("finish exact", w, 4)?;
        }
        if let Some(r) = rope {
            check_align("finish exact", r, 8)?;
        }
        if let Some(d) = dst {
            check_align("finish exact", d, 4)?;
            if dst_stride < u64::from(len) {
                return Err(invalid(format!(
                    "the destination stride {dst_stride} is less than {len} values"
                )));
            }
            if d == x && dst_stride != stride {
                return Err(invalid("in-place output requires the source stride".into()));
            }
        }
        if n_vec == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(x)
            .u32(n_vec)
            .u32(len)
            .u64(stride)
            .ptr(weight.unwrap_or(DevicePtr::NULL))
            .f32(eps)
            .u32(rope_dim)
            .u32(vectors_per_position)
            .ptr(rope.unwrap_or(DevicePtr::NULL))
            .u32(u32::from(inverse))
            .u32(quant)
            .ptr(dst.unwrap_or(DevicePtr::NULL))
            .u64(dst_stride);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.finish_exact.launch(stream, [n_vec, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Computes one row's attention in double over the sliding window and selected
    /// compressed cells of the f16 converted cache.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `q` `64 * 512`
    /// f32 values, `sinks` 64 f32 values, `win_pool` the layer's converted f16
    /// window entry, `comp_pool` the source layer's converted f16 page pool,
    /// `page_table` the sequence's page table entries from `table_base`, `cells`
    /// `n_cells` u32 indices, and `out` `64 * 512` f32 values. `win_cap` is the
    /// sliding window and `entry_bytes`/`row_bytes` describe the pools.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_exact(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        check_align("attn exact", q, 4)?;
        check_align("attn exact", sinks, 4)?;
        check_align("attn exact", win_pool, 2)?;
        check_align("attn exact", comp_pool, 2)?;
        check_align("attn exact", page_table, 4)?;
        check_align("attn exact", cells, 4)?;
        check_align("attn exact", out, 4)?;
        if win_cap == 0
            || row_bytes < 2 * 512
            || entry_bytes < row_bytes * 128
            || (cells_per_page != 64 && cells_per_page != 128)
        {
            return Err(invalid("attn exact", "bad cache geometry".into()));
        }
        let total = win_rows as usize + n_cells as usize;
        let shared = total * 8;
        let args = Args::new()
            .ptr(q)
            .ptr(sinks)
            .ptr(win_pool)
            .u32(pos)
            .u32(win_cap)
            .u32(win_rows)
            .ptr(comp_pool)
            .ptr(page_table)
            .u32(table_base)
            .u32(cells_per_page)
            .u32(entry_bytes)
            .u32(row_bytes)
            .ptr(cells)
            .u32(n_cells)
            .ptr(out);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.attn_exact.launch(stream, [64, 1, 1], [128, 1, 1], shared as u32, args) }
    }

    /// Computes one row's attention in f32 over the sliding window and selected
    /// compressed cells of the f16 converted cache, adding the learned sink.
    ///
    /// Same operands, indexing and sink contract as [`Self::attn_exact`], with
    /// f32 scores, softmax and value accumulation. The caller keeps the same
    /// [`Self::finish_exact`] call afterwards for inverse RoPE and `fp8_round`.
    ///
    /// # Safety
    ///
    /// As [`Self::attn_exact`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_f32(
        &self,
        stream: &Stream,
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
    ) -> Result<()> {
        check_align("attn f32", q, 4)?;
        check_align("attn f32", sinks, 4)?;
        check_align("attn f32", win_pool, 2)?;
        check_align("attn f32", comp_pool, 2)?;
        check_align("attn f32", page_table, 4)?;
        check_align("attn f32", cells, 4)?;
        check_align("attn f32", out, 4)?;
        if win_cap == 0
            || row_bytes < 2 * 512
            || entry_bytes < row_bytes * 128
            || (cells_per_page != 64 && cells_per_page != 128)
        {
            return Err(invalid("attn f32", "bad cache geometry".into()));
        }
        let total = win_rows as usize + n_cells as usize;
        let shared = total
            .checked_mul(4)
            .ok_or_else(|| invalid("attn f32", "score size overflows".into()))?;
        let shared = u32::try_from(shared)
            .map_err(|_| invalid("attn f32", "score size overflows".into()))?;
        let args = Args::new()
            .ptr(q)
            .ptr(sinks)
            .ptr(win_pool)
            .u32(pos)
            .u32(win_cap)
            .u32(win_rows)
            .ptr(comp_pool)
            .ptr(page_table)
            .u32(table_base)
            .u32(cells_per_page)
            .u32(entry_bytes)
            .u32(row_bytes)
            .ptr(cells)
            .u32(n_cells)
            .ptr(out);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.attn_f32.launch(stream, [64, 1, 1], [256, 1, 1], shared, args) }
    }

    /// Copies columns between two row-major f32 arrays:
    /// `dst[r * dst_stride + dst_at + c] = src[r * src_stride + src_at + c]`
    /// for `r < rows` and `c < width`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `src` and
    /// `dst` address `rows * src_stride` and `rows * dst_stride` f32 values,
    /// the selected columns lie in their rows, and `dst` overlaps `src` only
    /// at the same row and column (a plain in-place copy).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_strided(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        rows: u32,
        src_stride: u32,
        src_at: u32,
        width: u32,
        dst_stride: u32,
        dst_at: u32,
    ) -> Result<()> {
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let total = u64::from(rows) * u64::from(width);
        let blocks = u32::try_from(total.div_ceil(256))
            .map_err(|_| crate::error::invalid("copy strided", "grid overflows".into()))?;
        let args = Args::new()
            .ptr(src)
            .ptr(dst)
            .u32(rows)
            .u32(src_stride)
            .u32(src_at)
            .u32(width)
            .u32(dst_stride)
            .u32(dst_at);
        // SAFETY: the argument list matches ares_ds4_copy_strided.
        unsafe { self.copy_strided.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    /// Picks the DeepSeek-V4.1 router's top-k experts on the device, writing
    /// the `top_k` ids and weights in rank order (largest biased score first,
    /// ties to the lower index). The score and weight arithmetic follows the
    /// host router in `Part::moe`: `sqrt(softplus(logit))` and the weight sum
    /// in f64, the biased ranking value and the final weights in f32.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `logits` and
    /// `bias` hold `n_experts` f32 values, `ids` `top_k` u32 values and
    /// `weights` `top_k` f32 values; `1 <= top_k <= n_experts <= 1024` and
    /// `top_k <= 64`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_pick(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        bias: DevicePtr,
        ids: DevicePtr,
        weights: DevicePtr,
        n_experts: u32,
        top_k: u32,
        route_scale: f32,
    ) -> Result<()> {
        check_align("router logits", logits, 4)?;
        check_align("router bias", bias, 4)?;
        check_align("router ids", ids, 4)?;
        check_align("router weights", weights, 4)?;
        if n_experts == 0 || n_experts > 1024 {
            return Err(invalid(
                "router pick",
                format!("{n_experts} experts; the kernel holds 1 to 1024"),
            ));
        }
        if top_k == 0 || top_k > 64 || top_k > n_experts {
            return Err(invalid(
                "router pick",
                format!("{top_k} picks of {n_experts} experts; the kernel holds 1 to 64"),
            ));
        }
        let threads = n_experts.next_multiple_of(32);
        let args = Args::new()
            .ptr(logits)
            .ptr(bias)
            .ptr(ids)
            .ptr(weights)
            .u32(n_experts)
            .u32(top_k)
            .f32(route_scale);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.router_pick.launch(stream, [1, 1, 1], [threads, 1, 1], 0, args) }
    }

    /// Grouped attention output projection: `groups` products
    /// `y[g * n_out + r] = W_g[r] . x_g` of `n_in` values from one prepared
    /// activation batch (`quantize_activations` with `n_batch = groups` over
    /// the contiguous group inputs). Each output is bit for bit the separate
    /// per-group `Kernels::matvec` launch.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` holds
    /// `groups * n_out` rows of `n_in` values of `ty`, `act` the prepared
    /// batch of `groups` rows of `n_in` values, and `y` `groups * n_out` f32
    /// values; the ranges do not overlap.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn output_a_grouped(
        &self,
        stream: &Stream,
        ty: ares_core::GgmlType,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        groups: u32,
    ) -> Result<()> {
        let Some(index) = types::index(ty) else {
            return Err(invalid("output a grouped", format!("{ty} is not a weight type")));
        };
        let Some(function) = self.output_a_grouped[index].as_ref() else {
            return Err(invalid(
                "output a grouped",
                format!("{ty} has no grouped projection kernel"),
            ));
        };
        let block_values = ty.block_values();
        if n_in == 0 || !n_in.is_multiple_of(block_values) {
            return Err(invalid(
                "output a grouped",
                format!(
                    "{n_in} columns are not a whole number of {ty} blocks of {block_values} values"
                ),
            ));
        }
        if n_out == 0 || groups == 0 {
            return Ok(());
        }
        check_align("weight matrix", w, types::TYPES[index].decode_align)?;
        check_align("quantized activations", act, 16)?;
        check_align("output", y, 4)?;
        let tiles_per_group = n_out.div_ceil(crate::kernels::MMVQ_ROWS_PER_BLOCK);
        let tiles = groups
            .checked_mul(tiles_per_group)
            .ok_or_else(|| invalid("output a grouped", "tile count overflows".into()))?;
        let blocks = if self.output_a_grouped_walks[index] {
            tiles.min(crate::kernels::DECODE_WALK_BLOCKS_PER_SM * self.multiprocessors)
        } else {
            tiles
        };
        let args = Args::new().ptr(w).ptr(act).ptr(y).u32(n_in).u32(n_out).u32(groups);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe {
            function.launch(stream, [blocks, 1, 1], [crate::kernels::MMVQ_THREADS, 1, 1], 0, args)
        }
    }

    /// `out[i] = (float)((double)out[i] + (double)weight * (double)x[i])`.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `out` and `x`
    /// each hold `n` f32 values, 4-byte aligned.
    pub unsafe fn weighted_add_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        x: DevicePtr,
        n: u32,
        weight: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(out).ptr(x).u32(n).f32(weight);
        // SAFETY: the caller's guarantees and the argument list of the kernel.
        unsafe { self.weighted_add.launch(stream, [n.div_ceil(256), 1, 1], [256, 1, 1], 0, args) }
    }

    /// Computes the hidden-state half of DSpark's confidence logit for `rows`
    /// rows into `out` (`rows` f64 values).
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hc * dim` f32 values, `pre` `rows * 8` f32 values,
    /// `conf_proj` `dim` f32 values, and `out` `rows` f64 values (8-byte
    /// aligned).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_conf_h(
        &self,
        stream: &Stream,
        h: DevicePtr,
        pre: DevicePtr,
        conf_proj: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        check_align("dspark conf out", out, 8)?;
        let args = Args::new().ptr(h).ptr(pre).ptr(conf_proj).u32(dim).u32(hc).u32(rows).ptr(out);
        // SAFETY: the caller guarantees the buffer extents and lifetimes.
        unsafe { self.dspark_conf_h.launch(stream, [rows, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Fused DSpark Markov head (`w2_bf16 * e + logits`) and argmax over
    /// `n_vocab` entries, writing the winning `u32` token to `out_token`.
    /// `scratch` must hold at least 2048 bytes (16-byte aligned) for block
    /// partials.
    ///
    /// # Safety
    ///
    /// `w2` holds `n_vocab * rank` BF16 values (16-byte aligned), `e` `rank`
    /// f32 values, `logits` `n_vocab` f32 values, `scratch` at least 2048
    /// bytes, and `out_token` one `u32` (4-byte aligned). `rank` must be a
    /// positive multiple of 8 and at most 1024.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn markov_argmax_bf16(
        &self,
        stream: &Stream,
        w2: DevicePtr,
        e: DevicePtr,
        logits: DevicePtr,
        n_vocab: u32,
        rank: u32,
        scratch: DevicePtr,
        out_token: DevicePtr,
    ) -> Result<()> {
        if n_vocab == 0 {
            return Ok(());
        }
        if rank == 0 || !rank.is_multiple_of(8) || rank > 1024 {
            return Err(invalid(
                "markov argmax",
                format!("rank {rank} must be a positive multiple of 8 at most 1024"),
            ));
        }
        check_align("markov w2", w2, 16)?;
        check_align("markov scratch", scratch, 16)?;
        check_align("markov out token", out_token, 4)?;
        let blocks = n_vocab.div_ceil(4).clamp(1, 256);
        let partial_val = scratch;
        let partial_idx = scratch.offset(256 * 4);
        let args = Args::new()
            .ptr(w2)
            .ptr(e)
            .ptr(logits)
            .u32(n_vocab)
            .u32(rank)
            .ptr(partial_val)
            .ptr(partial_idx);
        let red_args = Args::new().ptr(partial_val).ptr(partial_idx).u32(blocks).ptr(out_token);
        // SAFETY: the caller guarantees all buffer extents and lifetimes.
        unsafe {
            self.markov_argmax_bf16.launch(stream, [blocks, 1, 1], [128, 1, 1], 0, args)?;
            self.argmax_pairs.launch(stream, [1, 1, 1], [256, 1, 1], 0, red_args)
        }
    }
}
