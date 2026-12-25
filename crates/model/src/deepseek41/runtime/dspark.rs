//! The DSpark drafter on one device: its weights in one VRAM arena, the
//! per-slot window rings, the tap buffer of the current step and the scratch
//! of one draft pass. The block forward reuses the DeepSeek-V4.1 kernels for
//! hyper-connections, finishing, block attention, SwiGLU and weighted sums,
//! with dense and expert products batched over the block's rows through the
//! exact f32 weight kernel. The Markov bias runs on the device over the base
//! logits of the target model's output head, token by token; the token choice
//! and the confidence head run on the host.

use std::time::Instant;

use ares_core::{GgmlType, Ledger};
use ares_gpu::{
    DeepSeek41Kernels as _, DeviceBuffer as _, DevicePtr, Event as _, Kernels as _, MAX_BATCH,
    MatvecPart, MatvecTwo, PinnedBuffer as _, Stream as _,
};
use ares_runtime::ModelError;

use crate::blocks::rows::HostTable;
use crate::deepseek41::config::Config as TrunkConfig;
use crate::deepseek41::runtime::load::{LayoutPlan, MatInfo};
use crate::deepseek41::runtime::state::DeviceCheckpointLayout;
use crate::dspark::{self, Config as DConfig};
use crate::files::Matrix as FileMatrix;
use crate::mixture::MixtureGpu;

const ALIGN: u64 = 256;

/// `ARES_DSPARK_EXACT=1` keeps the draft pass on the unquantized f32/f64 exact
/// weight kernels instead of the fast `dp4a` q8 / f32 vector kernels.
fn dspark_exact() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| std::env::var("ARES_DSPARK_EXACT").as_deref() == Ok("1"))
}

#[allow(clippy::too_many_arguments)]
unsafe fn dspark_matvec<B: MixtureGpu>(
    stream: &B::Stream,
    kernels: &B::Kernels,
    ty: GgmlType,
    w: DevicePtr,
    act: DevicePtr,
    y: DevicePtr,
    n_in: u32,
    n_out: u32,
    n_batch: u32,
) -> Result<(), ModelError> {
    // SAFETY: the caller sizes `w`, `act` and `y` for `n_batch` rows.
    unsafe {
        if dspark_exact() || !<B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty) {
            kernels.matvec_exact(stream, ty, w, act, y, n_in, n_out, n_batch)?;
        } else {
            kernels.matvec(stream, ty, w, act, y, n_in, n_out, n_batch)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn dspark_matvec_two<B: MixtureGpu>(
    stream: &B::Stream,
    kernels: &B::Kernels,
    ty_a: GgmlType,
    w_a: DevicePtr,
    y_a: DevicePtr,
    n_out_a: u32,
    ty_b: GgmlType,
    w_b: DevicePtr,
    y_b: DevicePtr,
    n_out_b: u32,
    act: DevicePtr,
    n_in: u32,
    n_batch: u32,
) -> Result<(), ModelError> {
    let one_launch = !dspark_exact()
        && kernels.has_matvec_two()
        && ty_a == ty_b
        && <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(ty_a);
    // SAFETY: the caller sizes both matrices, their non-overlapping outputs,
    // and `act` for `n_batch` rows.
    unsafe {
        if one_launch {
            let two = MatvecTwo {
                ty: ty_a,
                first: MatvecPart { w: w_a, y: y_a, n_out: n_out_a },
                second: Some(MatvecPart { w: w_b, y: y_b, n_out: n_out_b }),
                side: None,
                scale: None,
            };
            kernels.matvec_two(stream, &two, act, n_in, n_batch)?;
        } else {
            dspark_matvec::<B>(stream, kernels, ty_a, w_a, act, y_a, n_in, n_out_a, n_batch)?;
            dspark_matvec::<B>(stream, kernels, ty_b, w_b, act, y_b, n_in, n_out_b, n_batch)?;
        }
    }
    Ok(())
}

/// A matrix in the DSpark weight arena.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct Mat {
    ty: GgmlType,
    n_in: u32,
    n_out: u32,
    at: u64,
    row_bytes: u64,
}

/// A tensor of routed experts in the DSpark weight arena.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct Exps {
    ty: GgmlType,
    n_in: u32,
    n_out: u32,
    at: u64,
    stride: u64,
}

/// One DSpark block's device weights.
#[derive(Clone, Copy, Debug)]
struct DevLayer {
    attn_norm: u64,
    attn_sinks: u64,
    q_a: Mat,
    q_a_norm: u64,
    q_b: Mat,
    kv: Mat,
    kv_a_norm: u64,
    output_a: Mat,
    output_b: Mat,
    hc_attn_fn: Mat,
    hc_attn_base: u64,
    hc_attn_scale: u64,
    hc_ffn_fn: Mat,
    hc_ffn_base: u64,
    hc_ffn_scale: u64,
    ffn_norm: u64,
    router: Mat,
    router_bias: u64,
    shared_gate: Mat,
    shared_up: Mat,
    shared_down: Mat,
    gate_exps: Exps,
    up_exps: Exps,
    down_exps: Exps,
}

/// Offsets into the DSpark scratch buffer.
#[derive(Clone, Copy, Debug)]
struct Scratch {
    rings: u64,
    taps: u64,
    rollback: u64,
    rope_table: u64,
    positions: u64,
    list: u64,
    freqs: u64,
    h: u64,
    h2: u64,
    mixes: u64,
    pre_lag: u64,
    pre_a: u64,
    post: u64,
    comb: u64,
    x: u64,
    qr: u64,
    q: u64,
    kv_block: u64,
    o: u64,
    attn_out: u64,
    joined: u64,
    moe_out: u64,
    router_logits: u64,
    gate: u64,
    up: u64,
    contrib: u64,
    shared_row: u64,
    act: u64,
    act_x: u64,
    act_down: u64,
    gather: u64,
    part: u64,
    tap_in: u64,
    z: u64,
    main_x: u64,
    kv_seed: u64,
    head_in: u64,
    logits: u64,
    bytes: u64,
}

fn align_up(cursor: &mut u64, bytes: u64) -> u64 {
    let at = cursor.next_multiple_of(ALIGN);
    *cursor = at + bytes.max(1);
    at
}

fn mat_from_file(m: &FileMatrix<'_>, at: u64) -> Result<Mat, ModelError> {
    let n_in = u32::try_from(m.cols()).map_err(|_| invalid("a DSpark matrix is too wide"))?;
    let n_out = u32::try_from(m.rows()).map_err(|_| invalid("a DSpark matrix is too tall"))?;
    let bytes = m.bytes().len() as u64;
    let row_bytes = bytes / u64::from(n_out.max(1));
    Ok(Mat { ty: m.ty(), n_in, n_out, at, row_bytes })
}

fn hc_mat_from_file(m: &FileMatrix<'_>, at: u64) -> Result<Mat, ModelError> {
    if m.ty() == GgmlType::F32 {
        return mat_from_file(m, at);
    }
    let n_in = u32::try_from(m.cols()).map_err(|_| invalid("a DSpark matrix is too wide"))?;
    let n_out = u32::try_from(m.rows()).map_err(|_| invalid("a DSpark matrix is too tall"))?;
    Ok(Mat { ty: GgmlType::F32, n_in, n_out, at, row_bytes: u64::from(n_in) * 4 })
}

fn invalid(what: impl Into<String>) -> ModelError {
    ModelError::Invalid(format!("DSpark: {}", what.into()))
}

fn map_err(e: impl std::fmt::Display) -> ModelError {
    ModelError::Invalid(format!("DSpark: {e}"))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Bytes of every buffer the DSpark device part keeps in its scratch arena.
fn plan_scratch(
    d: &DConfig,
    max_rows: u32,
    max_slots: u32,
    slot_stride: u64,
) -> Result<Scratch, ModelError> {
    let n = u64::try_from(d.n_embd).map_err(|_| invalid("width overflows"))?;
    let hc = d.hc.count as u64;
    let wide = n * hc;
    let t = d.block as u64;
    let window = d.window as u64;
    let hd = d.head_dim as u64;
    let q_dim = (d.n_head * d.head_dim) as u64;
    let q_lora = d.q_lora_rank as u64;
    let ff = d.experts.ff as u64;
    let n_experts = d.experts.count as u64;
    let target_count = d.target_layers.len() as u64;
    let tap_rows = u64::from(max_rows.min(d.window as u32).max(1));
    let window_rows = t + 1;
    let rope_half = (d.rope_dim / 2) as u64;
    let o_rank = d.output_lora_rank as u64;
    let o_lora = (d.output_groups * d.output_lora_rank) as u64;
    let group_cols = (d.n_head * d.head_dim / d.output_groups) as u64;
    let chunk = t.clamp(1, u64::from(MAX_BATCH));
    let wide_chunk = n.max(q_lora).max(o_lora).max(group_cols) * chunk;
    let act_bytes = [
        ares_quant::act::Layout::of(3 * n).bytes,
        ares_quant::act::Layout::of(wide_chunk).bytes,
        ares_quant::act::Layout::of(ff).bytes,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let act_row_bytes = ares_quant::act::Layout::of(n).bytes;
    let act_down_bytes = ares_quant::act::Layout::of(chunk * ff).bytes;

    let mut c = 0u64;
    let rings = align_up(&mut c, u64::from(max_slots) * d.n_layer as u64 * window * hd * 4);
    let taps = align_up(&mut c, target_count * tap_rows * n * 4);
    let rollback = align_up(&mut c, u64::from(max_slots) * window_rows * slot_stride);
    let rope_rows = tap_rows.max(t);
    let rope_table = align_up(&mut c, rope_rows * rope_half * 16);
    let positions = align_up(&mut c, rope_rows * 4);
    let list = align_up(&mut c, u64::from(max_rows.max(1)) * 4);
    let freqs = align_up(&mut c, rope_half * 8);
    let h = align_up(&mut c, t * wide * 4);
    let h2 = align_up(&mut c, t * wide * 4);
    let mixes = align_up(&mut c, t * 32 * 4);
    let pre_lag = align_up(&mut c, t * 8 * 4);
    let pre_a = align_up(&mut c, t * 8 * 4);
    let post = align_up(&mut c, t * 8 * 4);
    let comb = align_up(&mut c, t * 64 * 4);
    let x = align_up(&mut c, t * n * 4);
    let qr = align_up(&mut c, t * q_lora * 4);
    let q = align_up(&mut c, t * q_dim * 4);
    let kv_block = align_up(&mut c, t * hd * 4);
    let o = align_up(&mut c, t * q_dim * 4);
    let attn_out = align_up(&mut c, t * n * 4);
    let joined = align_up(&mut c, t * o_lora * 4);
    let moe_out = align_up(&mut c, t * n * 4);
    let router_logits = align_up(&mut c, t * n_experts * 4);
    let gate = align_up(&mut c, chunk * ff * 4);
    let up = align_up(&mut c, chunk * ff * 4);
    let contrib = align_up(&mut c, chunk * n * 4);
    let shared_row = align_up(&mut c, chunk * n * 4);
    let act = align_up(&mut c, act_bytes);
    let act_x = align_up(&mut c, chunk * act_row_bytes);
    let act_down = align_up(&mut c, act_down_bytes);
    let gather = align_up(&mut c, chunk * group_cols * 4);
    let part = align_up(&mut c, chunk * o_rank * 4);
    let tap_in = align_up(&mut c, target_count * n * 4);
    let z = align_up(&mut c, n * 4);
    let main_x = align_up(&mut c, n * 4);
    let kv_seed = align_up(&mut c, hd * 4);
    let head_in = align_up(&mut c, t * n * 4);
    let logits = align_up(&mut c, t * u64::try_from(d.n_vocab).map_err(|_| invalid("vocab"))? * 4);
    Ok(Scratch {
        rings,
        taps,
        rollback,
        rope_table,
        positions,
        list,
        freqs,
        h,
        h2,
        mixes,
        pre_lag,
        pre_a,
        post,
        comb,
        x,
        qr,
        q,
        kv_block,
        o,
        attn_out,
        joined,
        moe_out,
        router_logits,
        gate,
        up,
        contrib,
        shared_row,
        act,
        act_x,
        act_down,
        gather,
        part,
        tap_in,
        z,
        main_x,
        kv_seed,
        head_in,
        logits,
        bytes: c,
    })
}

/// Bytes the DSpark drafter takes on the device: its weight arena and every
/// scratch, ring and rollback buffer, for the plan before the device opens.
pub fn dspark_device_bytes(
    trunk: &TrunkConfig,
    layout: &LayoutPlan,
    dspark: &DConfig,
    weight_bytes: u64,
    max_rows: u32,
    max_slots: u32,
) -> Result<u64, ModelError> {
    let checkpoint = DeviceCheckpointLayout::new(trunk, layout.kv_entry_bytes)
        .map_err(|e| invalid(format!("checkpoint layout: {e}")))?;
    let scratch = plan_scratch(dspark, max_rows, max_slots, checkpoint.extent_bytes)?;
    Ok(weight_bytes + scratch.bytes)
}

/// Whether a canonical `trunk` configuration knows the DSpark taps of `dspark`.
pub fn check_target(trunk: &TrunkConfig, dspark: &DConfig) -> Result<(), ModelError> {
    dspark.fits(trunk.n_embd, trunk.n_layer, trunk.n_vocab).map_err(|e| invalid(e.to_string()))?;
    if let Some(meta) = &trunk.dspark {
        if meta.noise_token != dspark.noise_token {
            return Err(invalid(format!(
                "the model's DSpark noise token is {}, the drafter's {}",
                meta.noise_token, dspark.noise_token
            )));
        }
        let taps: Vec<u32> = meta.target_layers.iter().map(|&l| l as u32).collect();
        if taps != dspark.target_layers {
            return Err(invalid(format!(
                "the model's DSpark target layers are {taps:?}, the drafter's {:?}",
                dspark.target_layers
            )));
        }
    }
    Ok(())
}

/// The DSpark drafter of one device part.
pub(crate) struct DsparkDevice<B: MixtureGpu> {
    config: DConfig,
    _weights: B::DeviceBuffer,
    weights_base: DevicePtr,
    scratch: B::DeviceBuffer,
    base: DevicePtr,
    off: Scratch,
    fc: Mat,
    fc_out_norm: u64,
    output_norm: u64,
    layers: Vec<DevLayer>,
    markov_w2: u64,
    markov_w2_ty: GgmlType,
    conf_proj: u64,
    conf_proj_host: Vec<f32>,
    markov_w1_raw: Vec<u8>,
    markov_w1_ty: GgmlType,
    markov_w1_row_bytes: usize,
    router_bias_host: Vec<Vec<f32>>,
    max_rows: u32,
    max_slots: u32,
    tap_rows: u32,
    window_rows: u32,
    router_event: B::Event,
    noise_cached: bool,
    pos_cursor: usize,
    embed_stage: B::PinnedBuffer,
    head_stage: B::PinnedBuffer,
    h_stage: B::PinnedBuffer,
    pre_stage: B::PinnedBuffer,
    router_stage: B::PinnedBuffer,
    logits_stage: B::PinnedBuffer,
    bias_stage: B::PinnedBuffer,
    token_stage: B::PinnedBuffer,
}

impl<B: MixtureGpu> std::fmt::Debug for DsparkDevice<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DsparkDevice")
            .field("layers", &self.config.n_layer)
            .field("window", &self.config.window)
            .field("block", &self.config.block)
            .finish_non_exhaustive()
    }
}

impl<B: MixtureGpu> DsparkDevice<B> {
    /// Loads the drafter of `file` into one VRAM arena and allocates its
    /// scratch, rings, rollback snapshots and host staging.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: &B::Device,
        stream: &B::Stream,
        ledger: &mut Ledger,
        file: &dspark::File,
        trunk: &TrunkConfig,
        layout: &LayoutPlan,
        max_rows: u32,
        max_slots: u32,
        slot_stride: u64,
    ) -> Result<Self, ModelError> {
        let config = file.config.clone();
        check_target(trunk, &config)?;
        if config.head_dim != 512 {
            return Err(invalid(format!(
                "the DSpark block attention kernel takes heads of 512 values, got {}",
                config.head_dim
            )));
        }
        if config.window + config.block > 256 {
            return Err(invalid(format!(
                "a window of {} and a block of {} exceed the 256 keys of the DSpark attention \
                 kernel",
                config.window, config.block
            )));
        }
        if !config.rope_dim.is_multiple_of(32) {
            return Err(invalid(format!(
                "a rotary width of {} is not a multiple of 32",
                config.rope_dim
            )));
        }
        for (what, values) in [
            ("q_lora_rank", config.q_lora_rank),
            ("experts.feed_forward_length", config.experts.ff),
            ("output_group_columns", config.n_head * config.head_dim / config.output_groups),
            ("output_lora", config.output_groups * config.output_lora_rank),
        ] {
            if values == 0 || !values.is_multiple_of(32) {
                return Err(invalid(format!(
                    "{what} of {values} is not a positive multiple of 32"
                )));
            }
        }
        if config.q_lora_rank > 2048 {
            return Err(invalid(format!(
                "a query LoRA rank of {} is above 2048",
                config.q_lora_rank
            )));
        }
        let weights = file.weights().map_err(map_err)?;
        let mut cursor = 0u64;
        let mut take = |bytes: u64| -> u64 {
            let at = cursor.next_multiple_of(ALIGN);
            cursor = at + bytes.max(1);
            at
        };

        let fc_at = take(weights.fc.bytes().len() as u64);
        let fc = mat_from_file(&weights.fc, fc_at)?;
        let fc_out_norm = take((weights.fc_out_norm.len() * 4) as u64);
        let output_norm = take((weights.output_norm.len() * 4) as u64);
        let markov_w2 = take(weights.markov_w2_raw().len() as u64);
        let conf_proj = take((weights.conf_proj.len() * 4) as u64);
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            let q_a_at = take(l.q_a.bytes().len() as u64);
            let q_a = mat_from_file(&l.q_a, q_a_at)?;
            let q_b_at = take(l.q_b.bytes().len() as u64);
            let q_b = mat_from_file(&l.q_b, q_b_at)?;
            let kv_at = take(l.kv.bytes().len() as u64);
            let kv = mat_from_file(&l.kv, kv_at)?;
            let output_a_at = take(l.output_a.bytes().len() as u64);
            let output_a = mat_from_file(&l.output_a, output_a_at)?;
            let output_b_at = take(l.output_b.bytes().len() as u64);
            let output_b = mat_from_file(&l.output_b, output_b_at)?;
            let hc_attn_fn_at = take(dspark::weights::hc_device_bytes(&l.hc_attn_fn));
            let hc_attn_fn = hc_mat_from_file(&l.hc_attn_fn, hc_attn_fn_at)?;
            let hc_ffn_fn_at = take(dspark::weights::hc_device_bytes(&l.hc_ffn_fn));
            let hc_ffn_fn = hc_mat_from_file(&l.hc_ffn_fn, hc_ffn_fn_at)?;
            let router_at = take(l.router.bytes().len() as u64);
            let router = mat_from_file(&l.router, router_at)?;
            let shared_gate_at = take(l.shared_gate.bytes().len() as u64);
            let shared_gate = mat_from_file(&l.shared_gate, shared_gate_at)?;
            let shared_up_at = take(l.shared_up.bytes().len() as u64);
            let shared_up = mat_from_file(&l.shared_up, shared_up_at)?;
            let shared_down_at = take(l.shared_down.bytes().len() as u64);
            let shared_down = mat_from_file(&l.shared_down, shared_down_at)?;
            let attn_norm = take((l.attn_norm.len() * 4) as u64);
            let attn_sinks = take((l.attn_sinks.len() * 4) as u64);
            let q_a_norm = take((l.q_a_norm.len() * 4) as u64);
            let kv_a_norm = take((l.kv_a_norm.len() * 4) as u64);
            let hc_attn_base = take((l.hc_attn_base.len() * 4) as u64);
            let hc_attn_scale = take((l.hc_attn_scale.len() * 4) as u64);
            let hc_ffn_base = take((l.hc_ffn_base.len() * 4) as u64);
            let hc_ffn_scale = take((l.hc_ffn_scale.len() * 4) as u64);
            let ffn_norm = take((l.ffn_norm.len() * 4) as u64);
            let router_bias = take((l.router_bias.len() * 4) as u64);
            let mut experts =
                |stack: &crate::dspark::ExpertStack<'_>, n_in: usize, n_out: usize| -> Exps {
                    let stride = stack.expert_bytes() as u64;
                    let count = stack.n_expert() as u64;
                    Exps {
                        ty: stack.ty(),
                        n_in: n_in as u32,
                        n_out: n_out as u32,
                        at: take(stride * count),
                        stride,
                    }
                };
            let gate_exps = experts(&l.gate_exps, config.n_embd, config.experts.ff);
            let up_exps = experts(&l.up_exps, config.n_embd, config.experts.ff);
            let down_exps = experts(&l.down_exps, config.experts.ff, config.n_embd);
            layers.push(DevLayer {
                attn_norm,
                attn_sinks,
                q_a,
                q_a_norm,
                q_b,
                kv,
                kv_a_norm,
                output_a,
                output_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                router,
                router_bias,
                shared_gate,
                shared_up,
                shared_down,
                gate_exps,
                up_exps,
                down_exps,
            });
        }
        let weights_bytes = cursor;
        if weights_bytes != file.bytes {
            return Err(invalid(format!(
                "the DSpark arena is {weights_bytes} bytes, the file declared {}",
                file.bytes
            )));
        }
        let _ = layout;
        let off = plan_scratch(&config, max_rows, max_slots, slot_stride)?;
        ledger.reserve("DSpark drafter weights", weights_bytes)?;
        ledger.reserve("DSpark runtime buffers", off.bytes)?;
        let weights_buf = B::DeviceBuffer::new(device, weights_bytes)?;
        let weights_base = weights_buf.ptr();
        // Upload every tensor.
        weights_buf.write(fc.at, weights.fc.bytes())?;
        weights_buf.write(fc_out_norm, &f32_bytes(&weights.fc_out_norm))?;
        weights_buf.write(output_norm, &f32_bytes(&weights.output_norm))?;
        weights_buf.write(markov_w2, weights.markov_w2_raw())?;
        weights_buf.write(conf_proj, &f32_bytes(&weights.conf_proj))?;
        for (lw, dev) in weights.layers.iter().zip(&layers) {
            weights_buf.write(dev.q_a.at, lw.q_a.bytes())?;
            weights_buf.write(dev.q_b.at, lw.q_b.bytes())?;
            weights_buf.write(dev.kv.at, lw.kv.bytes())?;
            weights_buf.write(dev.output_a.at, lw.output_a.bytes())?;
            weights_buf.write(dev.output_b.at, lw.output_b.bytes())?;
            if lw.hc_attn_fn.ty() == GgmlType::F32 {
                weights_buf.write(dev.hc_attn_fn.at, lw.hc_attn_fn.bytes())?;
            } else {
                weights_buf.write(dev.hc_attn_fn.at, &f32_bytes(&lw.hc_attn_fn.decode()))?;
            }
            if lw.hc_ffn_fn.ty() == GgmlType::F32 {
                weights_buf.write(dev.hc_ffn_fn.at, lw.hc_ffn_fn.bytes())?;
            } else {
                weights_buf.write(dev.hc_ffn_fn.at, &f32_bytes(&lw.hc_ffn_fn.decode()))?;
            }
            weights_buf.write(dev.router.at, lw.router.bytes())?;
            weights_buf.write(dev.shared_gate.at, lw.shared_gate.bytes())?;
            weights_buf.write(dev.shared_up.at, lw.shared_up.bytes())?;
            weights_buf.write(dev.shared_down.at, lw.shared_down.bytes())?;
            weights_buf.write(dev.attn_norm, &f32_bytes(&lw.attn_norm))?;
            weights_buf.write(dev.attn_sinks, &f32_bytes(&lw.attn_sinks))?;
            weights_buf.write(dev.q_a_norm, &f32_bytes(&lw.q_a_norm))?;
            weights_buf.write(dev.kv_a_norm, &f32_bytes(&lw.kv_a_norm))?;
            weights_buf.write(dev.hc_attn_base, &f32_bytes(&lw.hc_attn_base))?;
            weights_buf.write(dev.hc_attn_scale, &f32_bytes(&lw.hc_attn_scale))?;
            weights_buf.write(dev.hc_ffn_base, &f32_bytes(&lw.hc_ffn_base))?;
            weights_buf.write(dev.hc_ffn_scale, &f32_bytes(&lw.hc_ffn_scale))?;
            weights_buf.write(dev.ffn_norm, &f32_bytes(&lw.ffn_norm))?;
            weights_buf.write(dev.router_bias, &f32_bytes(&lw.router_bias))?;
            let n_expert = lw.gate_exps.n_expert();
            for e in 0..n_expert {
                weights_buf.write(
                    dev.gate_exps.at + e as u64 * dev.gate_exps.stride,
                    lw.gate_exps.expert(e).bytes(),
                )?;
                weights_buf.write(
                    dev.up_exps.at + e as u64 * dev.up_exps.stride,
                    lw.up_exps.expert(e).bytes(),
                )?;
                weights_buf.write(
                    dev.down_exps.at + e as u64 * dev.down_exps.stride,
                    lw.down_exps.expert(e).bytes(),
                )?;
            }
        }
        let conf_proj_host = weights.conf_proj.clone();
        let markov_w1_raw = weights.markov_w1_raw().to_vec();
        let markov_w1_ty = weights.markov_w1.ty();
        let markov_w1_row_bytes = markov_w1_raw.len().checked_div(config.n_vocab).unwrap_or(0);
        if markov_w1_row_bytes == 0 {
            return Err(invalid("the Markov embedding table has no whole rows"));
        }
        let markov_w2_ty = weights.markov_w2.ty();
        let router_bias_host =
            weights.layers.iter().map(|l| l.router_bias.clone()).collect::<Vec<_>>();
        drop(weights);

        let scratch = B::DeviceBuffer::new(device, off.bytes)?;
        let base = scratch.ptr();
        let window_rows = config.block as u32 + 1;
        let tap_rows = max_rows.min(config.window as u32).max(1);
        let n = config.n_embd;
        let freqs = crate::deepseek41::reference::ops::rope_frequencies(
            config.rope_dim,
            0,
            f64::from(config.rope_base),
            1.0,
            0.0,
            0.0,
        );
        scratch.write(off.freqs, &f64_bytes(&freqs))?;
        let ring_bytes = max_slots as u64
            * config.n_layer as u64
            * config.window as u64
            * config.head_dim as u64
            * 4;
        // SAFETY: the rings lie in the scratch buffer and are zeroed before
        // any seed or draft launch on this stream.
        unsafe {
            stream.fill(base.offset(off.rings), 0, ring_bytes as usize)?;
        }
        let embed_stage = B::PinnedBuffer::new(device, config.block * n * 4)?;
        let head_stage = B::PinnedBuffer::new(device, config.block * n * 4)?;
        let h_stage = B::PinnedBuffer::new(device, config.block * config.hc.count * n * 4)?;
        let pre_stage = B::PinnedBuffer::new(device, config.block * 8 * 4)?;
        let router_stage = B::PinnedBuffer::new(device, config.block * config.experts.count * 4)?;
        let logits_stage = B::PinnedBuffer::new(device, config.block * config.n_vocab * 4)?;
        let bias_stage = B::PinnedBuffer::new(device, config.n_vocab * 4)?;
        let token_stage = B::PinnedBuffer::new(device, max_rows.max(1) as usize * 4)?;
        let router_event = B::Event::new(device)?;
        Ok(Self {
            config,
            _weights: weights_buf,
            weights_base,
            scratch,
            base,
            off,
            fc,
            fc_out_norm,
            output_norm,
            layers,
            markov_w2,
            markov_w2_ty,
            conf_proj,
            conf_proj_host,
            markov_w1_raw,
            markov_w1_ty,
            markov_w1_row_bytes,
            router_bias_host,
            max_rows,
            max_slots,
            tap_rows,
            window_rows,
            router_event,
            noise_cached: false,
            pos_cursor: 0,
            embed_stage,
            head_stage,
            h_stage,
            pre_stage,
            router_stage,
            logits_stage,
            bias_stage,
            token_stage,
        })
    }

    pub fn config(&self) -> &DConfig {
        &self.config
    }

    pub fn tap_index(&self, trunk_layer: usize) -> Option<usize> {
        self.config.target_layers.iter().position(|&l| l as usize == trunk_layer)
    }

    pub fn tap_rows(&self) -> u32 {
        self.tap_rows
    }

    pub fn window_rows(&self) -> u32 {
        self.window_rows
    }

    fn w(&self, at: u64) -> DevicePtr {
        self.weights_base.offset(at)
    }

    fn s(&self, at: u64) -> DevicePtr {
        self.base.offset(at)
    }

    /// Stages `positions` asynchronously into `off.positions` through the
    /// pinned `head_stage` ring buffer (avoiding synchronous `cuMemcpyHtoD`
    /// stalls), falling back to a direct write only if a caller exceeds the
    /// pinned buffer size.
    fn stage_positions(&mut self, stream: &B::Stream, positions: &[u32]) -> Result<(), ModelError> {
        let bytes = positions.len() * 4;
        if bytes == 0 {
            return Ok(());
        }
        if bytes <= self.head_stage.len() {
            if self.pos_cursor + bytes > self.head_stage.len() {
                stream.synchronize()?;
                self.pos_cursor = 0;
            }
            let at = self.pos_cursor;
            for (i, &p) in positions.iter().enumerate() {
                self.head_stage[at + i * 4..at + i * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
            // SAFETY: `head_stage[at..at + bytes]` stays untouched until the
            // ring wraps and synchronizes `stream`; `off.positions` holds at
            // least `rope_rows` u32 values.
            unsafe {
                stream.copy_from_host(
                    self.s(self.off.positions),
                    self.head_stage.as_ptr().add(at),
                    bytes,
                )?;
            }
            self.pos_cursor = at + bytes;
            Ok(())
        } else {
            let mut pos_bytes = Vec::with_capacity(bytes);
            for &p in positions {
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            self.scratch.write(self.off.positions, &pos_bytes)?;
            Ok(())
        }
    }

    /// The device address of the tap row `row` of target layer `tap`.
    pub fn tap_ptr(&self, tap: usize, row: u32) -> DevicePtr {
        let n = self.config.n_embd as u64;
        self.s(self.off.taps).offset(((tap as u64 * self.tap_rows as u64 + row as u64) * n) * 4)
    }

    /// The device address of the drafter's own list of drafted tokens.
    pub fn draft_list_ptr(&self) -> DevicePtr {
        self.s(self.off.list)
    }

    /// The address of the rollback snapshot after `row` (0-based) rows of a
    /// verify window for `slot`.
    fn rollback_ptr(&self, slot: u32, row: u32, slot_stride: u64) -> DevicePtr {
        self.s(self.off.rollback)
            .offset((slot as u64 * self.window_rows as u64 + row as u64) * slot_stride)
    }

    /// Enqueues a copy of the slot's trunk state extent into the rollback
    /// snapshot for `row` of the window.
    pub fn snapshot_state(
        &self,
        stream: &B::Stream,
        state: DevicePtr,
        slot: u32,
        row: u32,
        slot_stride: u64,
    ) -> Result<(), ModelError> {
        let dst = self.rollback_ptr(slot, row, slot_stride);
        // SAFETY: both extents lie in the state and rollback buffers and are
        // `slot_stride` bytes long.
        unsafe { stream.copy(dst, state, slot_stride as usize)? };
        Ok(())
    }

    /// Enqueues a copy of the rollback snapshot after `accepted` rows into
    /// the slot's trunk state extent.
    pub fn restore_state(
        &self,
        stream: &B::Stream,
        state: DevicePtr,
        slot: u32,
        accepted: u32,
        slot_stride: u64,
    ) -> Result<(), ModelError> {
        if accepted == 0 || accepted > self.window_rows {
            return Err(invalid(format!("restore of {accepted} draft rows")));
        }
        let src = self.rollback_ptr(slot, accepted - 1, slot_stride);
        // SAFETY: both extents lie in the state and rollback buffers.
        unsafe { stream.copy(state, src, slot_stride as usize)? };
        Ok(())
    }

    /// Seeds the DSpark rings of `slot` from the taps kept at the step's tap
    /// rows `tap_rows` at `positions`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_rows(
        &mut self,
        stream: &B::Stream,
        ds4: &B::DeepSeek41Kernels,
        kernels: &B::Kernels,
        slot: u32,
        positions: &[u32],
        tap_rows: &[u32],
    ) -> Result<(), ModelError> {
        if positions.is_empty() {
            return Ok(());
        }
        if slot >= self.max_slots {
            return Err(invalid(format!("slot {slot} of {}", self.max_slots)));
        }
        let count = positions.len().min(tap_rows.len());
        if count == 0 {
            return Ok(());
        }
        let c = self.config.clone();
        let n = c.n_embd as u32;
        let hd = c.head_dim as u32;
        let rope_dim = c.rope_dim as u32;
        let eps = c.eps;
        let taps = c.target_layers.len() as u32;
        let table_row_bytes = (c.rope_dim / 2) * 16;
        let valid: Vec<(u32, u32)> = (0..count)
            .filter_map(|i| {
                let tap_row = tap_rows[i];
                (tap_row < self.tap_rows).then_some((positions[i], tap_row))
            })
            .collect();
        if valid.is_empty() {
            return Ok(());
        }
        let valid_pos: Vec<u32> = valid.iter().map(|&(p, _)| p).collect();
        self.stage_positions(stream, &valid_pos)?;
        // SAFETY: positions holds `valid.len()` u32 positions, rope_table has
        // room for `max(tap_rows, block)` rows, and freqs holds `rope_dim / 2`
        // doubles.
        unsafe {
            ds4.rope_table_f64(
                stream,
                self.s(self.off.positions),
                self.s(self.off.rope_table),
                rope_dim,
                valid.len() as u32,
                self.s(self.off.freqs),
            )?;
        }
        let act = self.s(self.off.act);
        let tap_in = self.s(self.off.tap_in);
        let z = self.s(self.off.z);
        let main_x = self.s(self.off.main_x);
        let kv_seed = self.s(self.off.kv_seed);
        let fc_ptr = self.w(self.fc.at);
        let fc_out_norm = self.w(self.fc_out_norm);
        // Batch accepted tokens through `fc` and each block's `kv` using the
        // idle `logits` buffer when it fits (always true on the real model).
        let chunk_max = (c.block as u32).clamp(1, MAX_BATCH);
        let logits_bytes = (c.block as u64) * (c.n_vocab as u64) * 4;
        let seed_layout = |rows: u32| -> Option<(u64, u64, u64, u64, u64, u64)> {
            let mut cur = 0u64;
            let tap_off = align_up(&mut cur, u64::from(rows) * u64::from(taps * n) * 4);
            let act_fc_off =
                align_up(&mut cur, ares_quant::act::Layout::of(u64::from(rows * taps * n)).bytes);
            let z_off = align_up(&mut cur, u64::from(rows) * u64::from(n) * 4);
            let mx_off = align_up(&mut cur, u64::from(rows) * u64::from(n) * 4);
            let act_n_off =
                align_up(&mut cur, ares_quant::act::Layout::of(u64::from(rows * n)).bytes);
            let kv_off = align_up(&mut cur, u64::from(rows) * u64::from(hd) * 4);
            (cur <= logits_bytes).then_some((tap_off, act_fc_off, z_off, mx_off, act_n_off, kv_off))
        };
        let mut at = 0usize;
        while at < valid.len() {
            let want = ((valid.len() - at) as u32).min(chunk_max);
            if want > 1
                && let Some((tap_off, act_fc_off, z_off, mx_off, act_n_off, kv_off)) =
                    seed_layout(want)
            {
                let scratch_base = self.s(self.off.logits);
                let b_tap_in = scratch_base.offset(tap_off);
                let b_act_fc = scratch_base.offset(act_fc_off);
                let b_z = scratch_base.offset(z_off);
                let b_mx = scratch_base.offset(mx_off);
                let b_act_n = scratch_base.offset(act_n_off);
                let b_kv = scratch_base.offset(kv_off);
                for j in 0..want as usize {
                    let (_, tap_row) = valid[at + j];
                    let row_dst = b_tap_in.offset(j as u64 * u64::from(taps * n) * 4);
                    for k in 0..taps {
                        let src = self.tap_ptr(k as usize, tap_row);
                        // SAFETY: each tap row has `n` f32 values and `b_tap_in`
                        // holds `want` rows of `taps * n` values.
                        unsafe {
                            stream.copy(
                                row_dst.offset(u64::from(k) * u64::from(n) * 4),
                                src,
                                n as usize * 4,
                            )?;
                        }
                    }
                }
                // SAFETY: all temporary slices lie inside `logits` and do not
                // overlap; `fc` and `kv` weights live in the drafter arena.
                unsafe {
                    kernels.quantize_activations(stream, b_tap_in, b_act_fc, taps * n, want)?;
                    dspark_matvec::<B>(
                        stream,
                        kernels,
                        self.fc.ty,
                        fc_ptr,
                        b_act_fc,
                        b_z,
                        taps * n,
                        n,
                        want,
                    )?;
                    kernels.rms_norm_f32(stream, b_z, fc_out_norm, b_mx, n, want, eps)?;
                    kernels.quantize_activations(stream, b_mx, b_act_n, n, want)?;
                }
                for b in 0..c.n_layer {
                    let layer = &self.layers[b];
                    let kv_ptr = self.w(layer.kv.at);
                    let kv_norm = self.w(layer.kv_a_norm);
                    // SAFETY: `b_act_n` holds `want` prepared rows and `b_kv`
                    // has room for `want` vectors of `hd` values.
                    unsafe {
                        dspark_matvec::<B>(
                            stream,
                            kernels,
                            layer.kv.ty,
                            kv_ptr,
                            b_act_n,
                            b_kv,
                            n,
                            hd,
                            want,
                        )?;
                    }
                    for j in 0..want as usize {
                        let (pos, _) = valid[at + j];
                        let ring = self.s(self.off.rings).offset(
                            (((slot as u64 * c.n_layer as u64 + b as u64) * c.window as u64
                                + (pos as u64 % c.window as u64))
                                * u64::from(hd))
                                * 4,
                        );
                        let rope = self
                            .s(self.off.rope_table)
                            .offset((at + j) as u64 * table_row_bytes as u64);
                        // SAFETY: row `j` holds one vector of `hd` values and
                        // the ring slot holds one 512-value vector.
                        unsafe {
                            ds4.finish_exact(
                                stream,
                                b_kv.offset(j as u64 * u64::from(hd) * 4),
                                1,
                                hd,
                                u64::from(hd),
                                Some(kv_norm),
                                eps,
                                rope_dim,
                                1,
                                Some(rope),
                                false,
                                1,
                                Some(ring),
                                u64::from(hd),
                            )?;
                        }
                    }
                }
                at += want as usize;
                continue;
            }
            let (pos, tap_row) = valid[at];
            for k in 0..taps {
                let src = self.tap_ptr(k as usize, tap_row);
                // SAFETY: the tap row has `n` f32 values and tap_in holds one
                // row of `taps * n` values.
                unsafe {
                    stream.copy(
                        tap_in.offset(u64::from(k) * u64::from(n) * 4),
                        src,
                        n as usize * 4,
                    )?;
                }
            }
            // SAFETY: the buffers hold the rows the kernels read and write.
            unsafe {
                kernels.quantize_activations(stream, tap_in, act, taps * n, 1)?;
                dspark_matvec::<B>(stream, kernels, self.fc.ty, fc_ptr, act, z, taps * n, n, 1)?;
                kernels.rms_norm_f32(stream, z, fc_out_norm, main_x, n, 1, eps)?;
                kernels.quantize_activations(stream, main_x, act, n, 1)?;
            }
            for b in 0..c.n_layer {
                let layer = &self.layers[b];
                let kv_ptr = self.w(layer.kv.at);
                let kv_norm = self.w(layer.kv_a_norm);
                let ring = self.s(self.off.rings).offset(
                    (((slot as u64 * c.n_layer as u64 + b as u64) * c.window as u64
                        + (pos as u64 % c.window as u64))
                        * u64::from(hd))
                        * 4,
                );
                let rope = self.s(self.off.rope_table).offset(at as u64 * table_row_bytes as u64);
                // SAFETY: the matrices and rows are live in the arena and
                // scratch; the ring cell receives one 512-value vector.
                unsafe {
                    dspark_matvec::<B>(
                        stream,
                        kernels,
                        layer.kv.ty,
                        kv_ptr,
                        act,
                        kv_seed,
                        n,
                        hd,
                        1,
                    )?;
                    ds4.finish_exact(
                        stream,
                        kv_seed,
                        1,
                        hd,
                        u64::from(hd),
                        Some(kv_norm),
                        eps,
                        rope_dim,
                        1,
                        Some(rope),
                        false,
                        1,
                        Some(ring),
                        u64::from(hd),
                    )?;
                }
            }
            at += 1;
        }
        Ok(())
    }

    fn decode_row(ty: GgmlType, row: &[u8], out: &mut [f32]) -> Result<(), ModelError> {
        ares_quant::dequantize(ty, row, out).map_err(map_err)
    }

    /// Runs one draft pass of a token window at `p0` for `slot`. Returns the
    /// `count` drafted tokens and their confidences.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &B::Stream,
        ds4: &B::DeepSeek41Kernels,
        kernels: &B::Kernels,
        slot: u32,
        p0: u32,
        anchor: u32,
        count: u32,
        rows: &HostTable,
        trunk_output: &MatInfo,
        trunk_output_ptr: DevicePtr,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        if slot >= self.max_slots {
            return Err(invalid(format!("slot {slot} of {}", self.max_slots)));
        }
        let c = self.config.clone();
        let t = c.block as u32;
        let want = count.min(t);
        let n = c.n_embd as u32;
        let hc = c.hc.count as u32;
        let wide = n * hc;
        let hd = c.head_dim as u32;
        let n_head = c.n_head as u32;
        let q_lora = c.q_lora_rank as u32;
        let rope_dim = c.rope_dim as u32;
        let eps = c.eps;
        let hc_eps = c.hc.epsilon;
        let sinkhorn = c.hc.sinkhorn_iterations as u32;
        let ff = c.experts.ff as u32;
        let n_experts = c.experts.count as u32;
        let n_mix = hc * (2 + hc);
        let q_dim = n_head * hd;
        let o_lora_rank = c.output_lora_rank as u32;
        let o_lora_total = (c.output_groups * c.output_lora_rank) as u32;
        let group_cols = q_dim / c.output_groups as u32;
        let chunk_max = t.min(MAX_BATCH);
        let act_x_stride = ares_quant::act::Layout::of(u64::from(n)).bytes;
        if trunk_output.n_in != n || trunk_output.n_out as usize != c.n_vocab {
            return Err(invalid(format!(
                "the trunk output head is {} by {}, the drafter fits {n} by {}",
                trunk_output.n_in, trunk_output.n_out, c.n_vocab
            )));
        }
        if want == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let started = Instant::now();

        let off = self.off;
        let h = self.s(off.h);
        let h2 = self.s(off.h2);
        let mixes = self.s(off.mixes);
        let pre_lag = self.s(off.pre_lag);
        let pre_a = self.s(off.pre_a);
        let post = self.s(off.post);
        let comb = self.s(off.comb);
        let x = self.s(off.x);
        let qr = self.s(off.qr);
        let q = self.s(off.q);
        let kv_block = self.s(off.kv_block);
        let o = self.s(off.o);
        let attn_out = self.s(off.attn_out);
        let joined = self.s(off.joined);
        let moe_out = self.s(off.moe_out);
        let router_logits = self.s(off.router_logits);
        let gate = self.s(off.gate);
        let up = self.s(off.up);
        let contrib = self.s(off.contrib);
        let shared_row = self.s(off.shared_row);
        let act = self.s(off.act);
        let act_x = self.s(off.act_x);
        let act_down = self.s(off.act_down);
        let gather = self.s(off.gather);
        let part = self.s(off.part);
        let head_in = self.s(off.head_in);
        let logits = self.s(off.logits);

        // Token embeddings: the anchor in row 0 followed by the constant
        // mask/noise token cached once in rows `1..t`.
        let mut decoded = vec![0.0f32; n as usize];
        let row_bytes = n as usize * 4;
        if !self.noise_cached && t > 1 {
            rows.decode(c.noise_token, &mut decoded).map_err(map_err)?;
            let row1 = row_bytes;
            for (j, &v) in decoded.iter().enumerate() {
                self.embed_stage[row1 + 4 * j..row1 + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
            for r in 2..t as usize {
                self.embed_stage.copy_within(row1..row1 + row_bytes, r * row_bytes);
            }
            self.noise_cached = true;
        }
        rows.decode(anchor, &mut decoded).map_err(map_err)?;
        for (j, &v) in decoded.iter().enumerate() {
            self.embed_stage[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
        }
        // Use the head input buffer for the embedding rows first: it is free
        // before the output head runs.
        let embed_dev = head_in;
        // SAFETY: embed_stage holds `t * n` f32 values and head_in is large
        // enough for them; embed_streams writes `t * hc * n` values to h.
        unsafe {
            stream.copy_from_host(embed_dev, self.embed_stage.as_ptr(), t as usize * row_bytes)?;
            ds4.embed_streams(stream, embed_dev, h, t, n, hc)?;
            ds4.init_pre(stream, pre_lag, t, hc)?;
        }
        // Rope table for the block positions p0..p0+t, staged asynchronously.
        let block_pos: Vec<u32> = (0..t).map(|r| p0 + r).collect();
        self.stage_positions(stream, &block_pos)?;
        // SAFETY: the positions buffer holds `t` u32 values.
        unsafe {
            ds4.rope_table_f64(
                stream,
                self.s(off.positions),
                self.s(off.rope_table),
                rope_dim,
                t,
                self.s(off.freqs),
            )?;
        }
        let rope_table = self.s(off.rope_table);

        let mut unique_experts = Vec::with_capacity(c.n_layer);
        let mut unique_expert_bytes = 0u64;
        let mut expert_read_bytes = 0u64;
        let mut expert_picks = 0u64;
        let block_started = Instant::now();
        for b in 0..c.n_layer {
            let lw = self.layers[b];
            // Attention half: mixes -> pre-norm -> attention -> hc_post.
            // SAFETY: scratch and weights are sized for `t` rows.
            unsafe {
                ds4.hc_mix(stream, h, self.w(lw.hc_attn_fn.at), wide, n_mix, t, eps, mixes)?;
                ds4.hc_split(
                    stream,
                    mixes,
                    self.w(lw.hc_attn_scale),
                    self.w(lw.hc_attn_base),
                    hc,
                    sinkhorn,
                    hc_eps,
                    t,
                    pre_a,
                    post,
                    comb,
                )?;
                ds4.hc_pre_norm(stream, h, pre_lag, self.w(lw.attn_norm), n, hc, t, eps, x)?;
            }
            // Queries and shared K/V, chunked in batches of the weight kernels.
            let mut at = 0u32;
            while at < t {
                let batch = (t - at).min(chunk_max);
                let x_at = x.offset(u64::from(at * n) * 4);
                let qr_at = qr.offset(u64::from(at * q_lora) * 4);
                let q_at = q.offset(u64::from(at * q_dim) * 4);
                let kv_at = kv_block.offset(u64::from(at * hd) * 4);
                // SAFETY: the buffers hold `batch` rows of each shape.
                unsafe {
                    kernels.quantize_activations(stream, x_at, act, n, batch)?;
                    dspark_matvec_two::<B>(
                        stream,
                        kernels,
                        lw.q_a.ty,
                        self.w(lw.q_a.at),
                        qr_at,
                        q_lora,
                        lw.kv.ty,
                        self.w(lw.kv.at),
                        kv_at,
                        hd,
                        act,
                        n,
                        batch,
                    )?;
                    ds4.finish_exact(
                        stream,
                        qr_at,
                        batch,
                        q_lora,
                        u64::from(q_lora),
                        Some(self.w(lw.q_a_norm)),
                        eps,
                        0,
                        1,
                        None,
                        false,
                        0,
                        None,
                        0,
                    )?;
                    kernels.quantize_activations(stream, qr_at, act, q_lora, batch)?;
                    dspark_matvec::<B>(
                        stream,
                        kernels,
                        lw.q_b.ty,
                        self.w(lw.q_b.at),
                        act,
                        q_at,
                        q_lora,
                        q_dim,
                        batch,
                    )?;
                }
                at += batch;
            }
            // SAFETY: q has `t * n_head` vectors of `hd` values and kv_block
            // `t` vectors; the rope table has `t` rows.
            unsafe {
                ds4.finish_exact(
                    stream,
                    q,
                    t * n_head,
                    hd,
                    u64::from(hd),
                    None,
                    eps,
                    rope_dim,
                    n_head,
                    Some(rope_table),
                    false,
                    0,
                    None,
                    0,
                )?;
                ds4.finish_exact(
                    stream,
                    kv_block,
                    t,
                    hd,
                    u64::from(hd),
                    Some(self.w(lw.kv_a_norm)),
                    eps,
                    rope_dim,
                    1,
                    Some(rope_table),
                    false,
                    1,
                    None,
                    0,
                )?;
            }
            let ring = self.s(off.rings).offset(
                ((slot as u64 * c.n_layer as u64 + b as u64) * c.window as u64 * u64::from(hd)) * 4,
            );
            let ring_len = p0.min(c.window as u32);
            let ring_head = (p0 - ring_len) % c.window as u32;
            // SAFETY: q, o hold `t * n_head * hd`, sinks `n_head`, ring
            // `window * hd`, block_kv `t * hd`.
            unsafe {
                ds4.dspark_attn(
                    stream,
                    q,
                    self.w(lw.attn_sinks),
                    ring,
                    c.window as u32,
                    ring_len,
                    ring_head,
                    kv_block,
                    t,
                    n_head,
                    1.0 / (hd as f32).sqrt(),
                    o,
                )?;
                ds4.finish_exact(
                    stream,
                    o,
                    t * n_head,
                    hd,
                    u64::from(hd),
                    None,
                    eps,
                    rope_dim,
                    n_head,
                    Some(rope_table),
                    true,
                    1,
                    None,
                    0,
                )?;
            }
            // Grouped output projection, chunked over rows.
            let mut at = 0u32;
            while at < t {
                let batch = (t - at).min(chunk_max);
                let o_at = o.offset(u64::from(at * q_dim) * 4);
                let joined_at = joined.offset(u64::from(at * o_lora_total) * 4);
                let out_at = attn_out.offset(u64::from(at * n) * 4);
                for g in 0..c.output_groups as u32 {
                    let w_ptr = self
                        .w(lw.output_a.at)
                        .offset(u64::from(g * o_lora_rank) * lw.output_a.row_bytes);
                    // SAFETY: gather and part hold `batch` rows of the group
                    // input and output; act holds their prepared form.
                    unsafe {
                        ds4.copy_strided(
                            stream,
                            o_at,
                            gather,
                            batch,
                            q_dim,
                            g * group_cols,
                            group_cols,
                            group_cols,
                            0,
                        )?;
                        kernels.quantize_activations(stream, gather, act, group_cols, batch)?;
                        dspark_matvec::<B>(
                            stream,
                            kernels,
                            lw.output_a.ty,
                            w_ptr,
                            act,
                            part,
                            group_cols,
                            o_lora_rank,
                            batch,
                        )?;
                        ds4.copy_strided(
                            stream,
                            part,
                            joined_at,
                            batch,
                            o_lora_rank,
                            0,
                            o_lora_rank,
                            o_lora_total,
                            g * o_lora_rank,
                        )?;
                    }
                }
                // SAFETY: joined holds the chunk's `batch * o_lora_total`
                // values and out_at has `batch * n`.
                unsafe {
                    kernels.quantize_activations(stream, joined_at, act, o_lora_total, batch)?;
                    dspark_matvec::<B>(
                        stream,
                        kernels,
                        lw.output_b.ty,
                        self.w(lw.output_b.at),
                        act,
                        out_at,
                        o_lora_total,
                        n,
                        batch,
                    )?;
                }
                at += batch;
            }
            // SAFETY: residual buffers and attention output are live.
            unsafe {
                ds4.hc_post(stream, attn_out, h, post, comb, n, hc, t, h2)?;
                ds4.hc_mix(stream, h2, self.w(lw.hc_ffn_fn.at), wide, n_mix, t, eps, mixes)?;
                ds4.hc_split(
                    stream,
                    mixes,
                    self.w(lw.hc_ffn_scale),
                    self.w(lw.hc_ffn_base),
                    hc,
                    sinkhorn,
                    hc_eps,
                    t,
                    pre_lag,
                    post,
                    comb,
                )?;
                ds4.hc_pre_norm(stream, h2, pre_a, self.w(lw.ffn_norm), n, hc, t, eps, x)?;
            }
            // Router products, read back for the host's picks.
            let mut at = 0u32;
            while at < t {
                let batch = (t - at).min(chunk_max);
                let x_at = x.offset(u64::from(at * n) * 4);
                let lr_at = router_logits.offset(u64::from(at * n_experts) * 4);
                // SAFETY: x_at has `batch * n`, lr_at `batch * n_experts`.
                unsafe {
                    kernels.quantize_activations(stream, x_at, act, n, batch)?;
                    kernels.matvec_exact(
                        stream,
                        lw.router.ty,
                        self.w(lw.router.at),
                        act,
                        lr_at,
                        n,
                        n_experts,
                        batch,
                    )?;
                }
                at += batch;
            }
            let router_bytes = t as usize * n_experts as usize * 4;
            // SAFETY: router_logits holds `t * n_experts` f32 and the pinned
            // router buffer has the same size.
            unsafe {
                stream.copy_to_host(self.router_stage.as_mut_ptr(), router_logits, router_bytes)?;
            }
            // Record completion of the router readback before running the
            // shared expert so the GPU computes `shared_*` while the host
            // sorts the router picks. In fast mode, write `shared_down`
            // directly into `moe_out` to avoid a zero-fill and `t` additions.
            self.router_event.record(stream)?;
            let shared_direct = !dspark_exact();
            let shared_precomputed = shared_direct || t <= chunk_max;
            if shared_precomputed {
                let mut s_at = 0u32;
                while s_at < t {
                    let batch = (t - s_at).min(chunk_max);
                    let x_at = x.offset(u64::from(s_at * n) * 4);
                    let dst = if shared_direct {
                        moe_out.offset(u64::from(s_at * n) * 4)
                    } else {
                        shared_row
                    };
                    // SAFETY: when `t <= chunk_max`, `act` already holds the
                    // quantized rows from the router launch above; `gate`,
                    // `up`, `act_down` and `dst` are sized for `batch` rows.
                    unsafe {
                        if t > chunk_max {
                            kernels.quantize_activations(stream, x_at, act, n, batch)?;
                        }
                        dspark_matvec_two::<B>(
                            stream,
                            kernels,
                            lw.shared_gate.ty,
                            self.w(lw.shared_gate.at),
                            gate,
                            ff,
                            lw.shared_up.ty,
                            self.w(lw.shared_up.at),
                            up,
                            ff,
                            act,
                            n,
                            batch,
                        )?;
                        ds4.swiglu_clamp_quant(
                            stream,
                            gate,
                            up,
                            c.clamp_shexp[b],
                            act_down,
                            ff * batch,
                        )?;
                        dspark_matvec::<B>(
                            stream,
                            kernels,
                            lw.shared_down.ty,
                            self.w(lw.shared_down.at),
                            act_down,
                            dst,
                            ff,
                            n,
                            batch,
                        )?;
                    }
                    s_at += batch;
                }
            }
            self.router_event.synchronize()?;
            let mut picks_rows: Vec<Vec<(u32, f32)>> = Vec::with_capacity(t as usize);
            for r in 0..t as usize {
                let mut logits_r = vec![0.0f32; n_experts as usize];
                let at = r * n_experts as usize * 4;
                for (i, slot_v) in logits_r.iter_mut().enumerate() {
                    let q = at + i * 4;
                    *slot_v = f32::from_le_bytes([
                        self.router_stage[q],
                        self.router_stage[q + 1],
                        self.router_stage[q + 2],
                        self.router_stage[q + 3],
                    ]);
                }
                let bias = &self.router_bias_host[b];
                let softplus = |x: f64| if x > 34.0 { x } else { x.exp().ln_1p() };
                let scores: Vec<f32> =
                    logits_r.iter().map(|&v| softplus(f64::from(v)).sqrt() as f32).collect();
                let biased: Vec<f32> = scores.iter().zip(bias).map(|(&s, &b)| s + b).collect();
                let mut order: Vec<usize> = (0..n_experts as usize).collect();
                order.sort_by(|&i, &j| biased[j].total_cmp(&biased[i]).then(i.cmp(&j)));
                let used = c.experts.used.min(n_experts as usize);
                let picked = &order[..used];
                let sum: f64 = picked.iter().map(|&i| f64::from(scores[i])).sum();
                let weights: Vec<f32> = picked
                    .iter()
                    .map(|&i| {
                        (f64::from(scores[i]) / (sum + 1e-20) * f64::from(c.experts.weights_scale))
                            as f32
                    })
                    .collect();
                picks_rows.push(picked.iter().zip(weights).map(|(&e, w)| (e as u32, w)).collect());
            }
            let block_expert_bytes = lw.gate_exps.stride + lw.up_exps.stride + lw.down_exps.stride;
            let mut seen = vec![false; n_experts as usize];
            let mut unique = 0u64;
            let mut picks = 0u64;
            for picks_row in &picks_rows {
                picks += picks_row.len() as u64;
                for &(expert, _) in picks_row {
                    let expert = expert as usize;
                    if !seen[expert] {
                        seen[expert] = true;
                        unique += 1;
                    }
                }
            }
            unique_experts.push(unique);
            unique_expert_bytes += unique * block_expert_bytes;
            expert_read_bytes += picks * block_expert_bytes;
            expert_picks += picks;
            // MoE for every row, chunked: when not `shared_direct`, zero
            // `moe_out` once so routed experts sum first and `shared_row` is
            // added last in exact reference order.
            if !shared_direct {
                // SAFETY: moe_out holds `t * n` values and is zeroed once.
                unsafe {
                    stream.fill(moe_out, 0, t as usize * n as usize * 4)?;
                }
            }
            let mut at = 0u32;
            let logits_bytes = (c.block as u64) * (c.n_vocab as u64) * 4;
            while at < t {
                let batch = (t - at).min(chunk_max);
                let x_at = x.offset(u64::from(at * n) * 4);
                if !shared_precomputed {
                    // SAFETY: gate/up hold `batch * ff` values, act_down has
                    // room for `chunk * ff` values, and shared_row holds
                    // `batch * n`.
                    unsafe {
                        kernels.quantize_activations(stream, x_at, act, n, batch)?;
                        dspark_matvec_two::<B>(
                            stream,
                            kernels,
                            lw.shared_gate.ty,
                            self.w(lw.shared_gate.at),
                            gate,
                            ff,
                            lw.shared_up.ty,
                            self.w(lw.shared_up.at),
                            up,
                            ff,
                            act,
                            n,
                            batch,
                        )?;
                        ds4.swiglu_clamp_quant(
                            stream,
                            gate,
                            up,
                            c.clamp_shexp[b],
                            act_down,
                            ff * batch,
                        )?;
                        dspark_matvec::<B>(
                            stream,
                            kernels,
                            lw.shared_down.ty,
                            self.w(lw.shared_down.at),
                            act_down,
                            shared_row,
                            ff,
                            n,
                            batch,
                        )?;
                    }
                }
                // Group routed experts across the chunk's rows so each unique
                // expert is read and decoded once instead of per pick.
                let mut groups: std::collections::BTreeMap<u32, Vec<(u32, f32)>> =
                    std::collections::BTreeMap::new();
                for j in 0..batch {
                    let r = (at + j) as usize;
                    for &(expert, weight) in &picks_rows[r] {
                        groups.entry(expert).or_default().push((j, weight));
                    }
                }
                let mut row_quantized = vec![false; batch as usize];
                for (expert, entries) in groups {
                    let g_ptr =
                        self.w(lw.gate_exps.at).offset(u64::from(expert) * lw.gate_exps.stride);
                    let u_ptr = self.w(lw.up_exps.at).offset(u64::from(expert) * lw.up_exps.stride);
                    let d_ptr =
                        self.w(lw.down_exps.at).offset(u64::from(expert) * lw.down_exps.stride);
                    let k = entries.len() as u32;
                    let pack_x_bytes = u64::from(k * n) * 4;
                    let pack_act_off = pack_x_bytes.next_multiple_of(ALIGN);
                    let pack_total =
                        pack_act_off + ares_quant::act::Layout::of(u64::from(k * n)).bytes;
                    if k > 1 && pack_total <= logits_bytes {
                        let pack_x = logits;
                        let pack_act = logits.offset(pack_act_off);
                        for (m, &(j, _)) in entries.iter().enumerate() {
                            let xr = x.offset(u64::from((at + j) * n) * 4);
                            let dst = pack_x.offset(m as u64 * u64::from(n) * 4);
                            // SAFETY: `pack_x` lies in the idle `logits` buffer
                            // and holds `k` rows of `n` f32 values.
                            unsafe {
                                stream.copy(dst, xr, n as usize * 4)?;
                            }
                        }
                        // SAFETY: `pack_x`/`pack_act` fit in idle `logits`;
                        // `gate`/`up`/`act_down`/`contrib` hold `chunk` rows.
                        unsafe {
                            kernels.quantize_activations(stream, pack_x, pack_act, n, k)?;
                            dspark_matvec_two::<B>(
                                stream,
                                kernels,
                                lw.gate_exps.ty,
                                g_ptr,
                                gate,
                                ff,
                                lw.up_exps.ty,
                                u_ptr,
                                up,
                                ff,
                                pack_act,
                                n,
                                k,
                            )?;
                            ds4.swiglu_clamp_quant(
                                stream,
                                gate,
                                up,
                                c.clamp_exp[b],
                                act_down,
                                ff * k,
                            )?;
                            dspark_matvec::<B>(
                                stream,
                                kernels,
                                lw.down_exps.ty,
                                d_ptr,
                                act_down,
                                contrib,
                                ff,
                                n,
                                k,
                            )?;
                            for (m, &(j, weight)) in entries.iter().enumerate() {
                                let moe_r = moe_out.offset(u64::from((at + j) * n) * 4);
                                let c_r = contrib.offset(m as u64 * u64::from(n) * 4);
                                ds4.weighted_add_f32(stream, moe_r, c_r, n, weight)?;
                            }
                        }
                    } else {
                        for &(j, weight) in &entries {
                            let r = at + j;
                            let ax = act_x.offset(u64::from(j) * act_x_stride);
                            if !row_quantized[j as usize] {
                                let xr = x.offset(u64::from(r * n) * 4);
                                // SAFETY: `xr` holds `n` f32 values and `ax`
                                // holds one prepared row.
                                unsafe {
                                    kernels.quantize_activations(stream, xr, ax, n, 1)?;
                                }
                                row_quantized[j as usize] = true;
                            }
                            let moe_r = moe_out.offset(u64::from(r * n) * 4);
                            // SAFETY: each expert matrix has its declared shape;
                            // gate/up hold `ff`, contrib `n`, and `ax` is live.
                            unsafe {
                                dspark_matvec_two::<B>(
                                    stream,
                                    kernels,
                                    lw.gate_exps.ty,
                                    g_ptr,
                                    gate,
                                    ff,
                                    lw.up_exps.ty,
                                    u_ptr,
                                    up,
                                    ff,
                                    ax,
                                    n,
                                    1,
                                )?;
                                ds4.swiglu_clamp_quant(
                                    stream,
                                    gate,
                                    up,
                                    c.clamp_exp[b],
                                    act_down,
                                    ff,
                                )?;
                                dspark_matvec::<B>(
                                    stream,
                                    kernels,
                                    lw.down_exps.ty,
                                    d_ptr,
                                    act_down,
                                    contrib,
                                    ff,
                                    n,
                                    1,
                                )?;
                                ds4.weighted_add_f32(stream, moe_r, contrib, n, weight)?;
                            }
                        }
                    }
                }
                if !shared_direct {
                    for j in 0..batch {
                        let moe_r = moe_out.offset(u64::from((at + j) * n) * 4);
                        let sh_r = shared_row.offset(u64::from(j * n) * 4);
                        // SAFETY: shared_row holds one row of `n` values.
                        unsafe {
                            ds4.weighted_add_f32(stream, moe_r, sh_r, n, 1.0)?;
                        }
                    }
                }
                at += batch;
            }
            // SAFETY: residual buffers and moe output are live.
            unsafe {
                ds4.hc_post(stream, moe_out, h2, post, comb, n, hc, t, h)?;
            }
        }

        let block_ms = block_started.elapsed().as_secs_f64() * 1e3;
        let head_started = Instant::now();
        let out_rows = want as usize;
        // Final collapse and RMSNorm on the GPU straight into `head_in`, then
        // run the output head before a single sync that brings back logits plus
        // `h`/`pre_lag` for the confidence head (avoids a full sync, CPU norm
        // and H2D round-trip).
        let h_bytes = out_rows * wide as usize * 4;
        let pre_bytes = out_rows * 8 * 4;
        // SAFETY: h has `want * wide`, pre_lag `want * 8`, output_norm `n`,
        // and head_in `want * n` f32 values.
        unsafe {
            ds4.hc_pre_norm(
                stream,
                h,
                pre_lag,
                self.w(self.output_norm),
                n,
                hc,
                want,
                eps,
                head_in,
            )?;
        }
        let mut at = 0u32;
        while at < want {
            let batch = (want - at).min(chunk_max);
            let head_at = head_in.offset(u64::from(at * n) * 4);
            let logits_at = logits.offset(u64::from(at) * c.n_vocab as u64 * 4);
            // SAFETY: head_at has `batch * n`, logits_at `batch * n_vocab`.
            unsafe {
                kernels.quantize_activations(stream, head_at, act, n, batch)?;
                dspark_matvec::<B>(
                    stream,
                    kernels,
                    trunk_output.ty,
                    trunk_output_ptr,
                    act,
                    logits_at,
                    n,
                    trunk_output.n_out,
                    batch,
                )?;
            }
            at += batch;
        }
        let v = c.n_vocab;
        let rank = c.markov_rank;
        let w1_row = self.markov_w1_row_bytes;
        if self.markov_w1_raw.len() < v * w1_row {
            return Err(invalid("the Markov embedding table is shorter than its shape"));
        }
        let markov_w2_ptr = self.w(self.markov_w2);
        let q_bytes = u64::from(t) * u64::from(q_dim) * 4;
        let fast_head = !dspark_exact()
            && self.markov_w2_ty == GgmlType::BF16
            && rank > 0
            && rank <= 1024
            && rank.is_multiple_of(8)
            && rank <= n as usize
            && q_bytes >= 512 + 256 * 8
            && self.pre_stage.len() >= out_rows * 8
            && self.token_stage.len() >= 4;
        let mut e = vec![0.0f32; rank];
        let mut tokens = Vec::with_capacity(out_rows);
        let mut confidence = Vec::with_capacity(out_rows);
        let mut prev = anchor;
        if fast_head {
            // Fused GPU confidence collapse + fused Markov BF16 matvec & argmax:
            // eliminates ~5.6 MiB of D2H copies and 5x vocab CPU argmax loops,
            // transferring only `want * 8` bytes of confidence plus 4 bytes per
            // drafted token through idle `q` scratch.
            let conf_dev = q;
            let token_dev = q.offset(256);
            let markov_scratch = q.offset(512);
            // SAFETY: `h`, `pre_lag` and `conf_proj` are live; `conf_dev` holds
            // `want` f64 values inside idle `q` and `pre_stage` fits `want * 8`.
            unsafe {
                ds4.dspark_conf_h(
                    stream,
                    h,
                    pre_lag,
                    self.w(self.conf_proj),
                    n,
                    hc,
                    want,
                    conf_dev,
                )?;
                stream.copy_to_host(self.pre_stage.as_mut_ptr(), conf_dev, out_rows * 8)?;
            }
            for r in 0..out_rows {
                let at1 = prev as usize * w1_row;
                Self::decode_row(
                    self.markov_w1_ty,
                    &self.markov_w1_raw[at1..at1 + w1_row],
                    &mut e,
                )?;
                // Row 0 of `embed_stage` is free (rows `1..t` hold cached noise).
                for (j, &val) in e.iter().enumerate() {
                    self.embed_stage[4 * j..4 * j + 4].copy_from_slice(&val.to_le_bytes());
                }
                let e_ptr = self.s(off.z);
                let logits_r = logits.offset(r as u64 * v as u64 * 4);
                // SAFETY: `z` holds `n >= rank` floats, `logits_r` holds one row
                // of `v` floats, `markov_scratch` holds 256 (f32, u32) pairs,
                // and `token_dev` holds one u32.
                unsafe {
                    stream.copy_from_host(e_ptr, self.embed_stage.as_ptr(), rank * 4)?;
                    ds4.markov_argmax_bf16(
                        stream,
                        markov_w2_ptr,
                        e_ptr,
                        logits_r,
                        v as u32,
                        rank as u32,
                        markov_scratch,
                        token_dev,
                    )?;
                    stream.copy_to_host(self.token_stage.as_mut_ptr(), token_dev, 4)?;
                }
                stream.synchronize()?;
                self.pos_cursor = 0;
                let token = u32::from_le_bytes([
                    self.token_stage[0],
                    self.token_stage[1],
                    self.token_stage[2],
                    self.token_stage[3],
                ]);
                tokens.push(token);
                let mut conf = f64::from_le_bytes([
                    self.pre_stage[r * 8],
                    self.pre_stage[r * 8 + 1],
                    self.pre_stage[r * 8 + 2],
                    self.pre_stage[r * 8 + 3],
                    self.pre_stage[r * 8 + 4],
                    self.pre_stage[r * 8 + 5],
                    self.pre_stage[r * 8 + 6],
                    self.pre_stage[r * 8 + 7],
                ]);
                for d in 0..rank {
                    conf += f64::from(e[d]) * f64::from(self.conf_proj_host[n as usize + d]);
                }
                confidence.push(crate::reference::sigmoid(conf) as f32);
                prev = token;
            }
        } else {
            let logits_bytes = out_rows * v * 4;
            // SAFETY: logits, h, pre_lag and their pinned stages have these sizes.
            unsafe {
                stream.copy_to_host(self.logits_stage.as_mut_ptr(), logits, logits_bytes)?;
                stream.copy_to_host(self.h_stage.as_mut_ptr(), h, h_bytes)?;
                stream.copy_to_host(self.pre_stage.as_mut_ptr(), pre_lag, pre_bytes)?;
            }
            stream.synchronize()?;
            self.pos_cursor = 0;
            for r in 0..out_rows {
                let at1 = prev as usize * w1_row;
                Self::decode_row(
                    self.markov_w1_ty,
                    &self.markov_w1_raw[at1..at1 + w1_row],
                    &mut e,
                )?;
                for (j, &val) in e.iter().enumerate() {
                    self.embed_stage[4 * j..4 * j + 4].copy_from_slice(&val.to_le_bytes());
                }
                let e_ptr = self.s(off.z);
                let bias_ptr = self.bias_stage.as_mut_ptr();
                // SAFETY: the staging holds one row of `rank` f32 values; z
                // holds `n >= rank` values; act holds the prepared row; logits
                // has room for one row of `n_vocab`; bias_stage the same.
                unsafe {
                    stream.copy_from_host(e_ptr, self.embed_stage.as_ptr(), rank * 4)?;
                    kernels.quantize_activations(stream, e_ptr, act, rank as u32, 1)?;
                    ds4.matvec_precise(
                        stream,
                        self.markov_w2_ty,
                        markov_w2_ptr,
                        act,
                        logits,
                        rank as u32,
                        v as u32,
                        1,
                    )?;
                    stream.copy_to_host(bias_ptr, logits, v * 4)?;
                }
                stream.synchronize()?;
                let base_at = r * v * 4;
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for token in 0..v {
                    let q = base_at + token * 4;
                    let base = f32::from_le_bytes([
                        self.logits_stage[q],
                        self.logits_stage[q + 1],
                        self.logits_stage[q + 2],
                        self.logits_stage[q + 3],
                    ]);
                    let bq = token * 4;
                    let bias = f32::from_le_bytes([
                        self.bias_stage[bq],
                        self.bias_stage[bq + 1],
                        self.bias_stage[bq + 2],
                        self.bias_stage[bq + 3],
                    ]);
                    let value = base + bias;
                    if value > best_v {
                        best_v = value;
                        best = token;
                    }
                }
                let token = best as u32;
                tokens.push(token);
                let mut pre_r = [0.0f32; 8];
                for (s, slot_pre) in pre_r.iter_mut().enumerate().take(hc as usize) {
                    let pa = r * 32 + s * 4;
                    *slot_pre = f32::from_le_bytes([
                        self.pre_stage[pa],
                        self.pre_stage[pa + 1],
                        self.pre_stage[pa + 2],
                        self.pre_stage[pa + 3],
                    ]);
                }
                let mut conf = 0.0f64;
                for d in 0..n as usize {
                    let mut sum = 0.0f32;
                    for (s, &pre) in pre_r.iter().enumerate().take(hc as usize) {
                        let ha = ((r * hc as usize + s) * n as usize + d) * 4;
                        let hv = f32::from_le_bytes([
                            self.h_stage[ha],
                            self.h_stage[ha + 1],
                            self.h_stage[ha + 2],
                            self.h_stage[ha + 3],
                        ]);
                        sum += pre * hv;
                    }
                    conf += f64::from(sum) * f64::from(self.conf_proj_host[d]);
                }
                for d in 0..rank {
                    conf += f64::from(e[d]) * f64::from(self.conf_proj_host[n as usize + d]);
                }
                confidence.push(crate::reference::sigmoid(conf) as f32);
                prev = token;
            }
        }
        let head_ms = head_started.elapsed().as_secs_f64() * 1e3;
        let total_ms = started.elapsed().as_secs_f64() * 1e3;
        tracing::debug!(
            event = "dspark_draft",
            rows = t,
            drafts = want,
            unique_experts = ?unique_experts,
            expert_unique_bytes = unique_expert_bytes,
            expert_read_bytes = expert_read_bytes,
            expert_picks = expert_picks,
            block_ms,
            head_ms,
            total_ms,
            "DSpark draft: {want}/{t} rows, unique experts {unique_experts:?}, \
             {unique_expert_bytes} unique expert bytes, {expert_read_bytes} read bytes, \
             {expert_picks} picks; blocks {block_ms:.2} ms, head {head_ms:.2} ms, total \
             {total_ms:.2} ms"
        );
        Ok((tokens, confidence))
    }

    /// Uploads the drafted tokens of the step to the drafter's list and to the
    /// token rows of the step's windows on the device.
    pub fn publish_tokens(
        &mut self,
        stream: &B::Stream,
        tokens: &[u32],
        record_writes: &[(DevicePtr, usize, u32)],
    ) -> Result<(), ModelError> {
        if tokens.len() > self.max_rows as usize {
            return Err(invalid(format!(
                "{} drafted tokens in a step of at most {} rows",
                tokens.len(),
                self.max_rows
            )));
        }
        for (i, &t) in tokens.iter().enumerate() {
            self.token_stage[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        // SAFETY: token_stage holds `tokens.len()` u32 and the list buffer
        // has room for `max_rows` u32.
        unsafe {
            stream.copy_from_host(
                self.s(self.off.list),
                self.token_stage.as_ptr(),
                tokens.len() * 4,
            )?;
            for &(dest, start, count) in record_writes {
                stream.copy_from_host(
                    dest,
                    self.token_stage.as_ptr().add(start * 4),
                    count as usize * 4,
                )?;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::config::{
        Attention, Config as TrunkConfig, HyperConnection, Indexer, RopeScaling,
    };
    use crate::deepseek41::runtime::load::LayoutPlan;
    use ares_cuda::{
        Device as CudaDevice, DeviceBuffer as CudaBuffer, Kernels as CudaKernels,
        Stream as CudaStream, Wait,
    };
    use ares_gpu::{Cuda, HostDevice};

    fn fake_q8_row(n_embd: usize, salt: u8) -> Vec<u8> {
        let blocks = n_embd / 32;
        let mut row = vec![0u8; blocks * 34];
        for b in 0..blocks {
            let at = b * 34;
            row[at] = 0x8e;
            row[at + 1] = 0x06;
            for j in 0..32 {
                let code = ((j * 3 + b + salt as usize) % 15) as i8 - 7;
                row[at + 2 + j] = code as u8;
            }
        }
        row
    }

    fn f16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        if exponent == 0 {
            return sign;
        }
        let e = exponent - 127 + 15;
        if e <= 0 {
            return sign;
        }
        if e >= 31 {
            return sign | 0x7c00;
        }
        sign | ((e as u16) << 10) | ((bits >> 13) as u16 & 0x03ff)
    }

    fn fake_taps(n: usize, positions: u32, taps: usize) -> Vec<Vec<f32>> {
        (0..positions as usize)
            .map(|p| {
                let mut row = Vec::with_capacity(taps * n);
                for k in 0..taps {
                    for d in 0..n {
                        let x = ((p * 131 + k * 17 + d * 7) % 1009) as f32 - 504.0;
                        row.push(x * 1.0e-5);
                    }
                }
                row
            })
            .collect()
    }

    fn minimal_trunk(n_embd: usize, n_vocab: usize) -> TrunkConfig {
        TrunkConfig {
            n_layer: 40,
            n_embd,
            n_vocab,
            n_ctx: 131072,
            rms_eps: 1e-6,
            attention: Attention {
                n_head: 64,
                n_head_kv: 1,
                head_dim: 512,
                rope_dim: 64,
                q_lora_rank: 1280,
                output_groups: 8,
                output_lora_rank: 1024,
                sliding_window: 128,
                rope_freq_base: 10_000.0,
                compress_rope_freq_base: 160_000.0,
                rope_scaling: RopeScaling {
                    factor: 1.0,
                    original_context: 0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                },
                compress_ratios: vec![0; 40],
                kv_source_layers: vec![],
                kv_source_of: vec![None; 40],
                indexer: Indexer {
                    n_head: 1,
                    key_dim: 128,
                    top_k: 0,
                    candidate_source_layer: 0,
                    candidate_top_k_blocks: 0,
                    candidate_block_size: 1,
                    source_layers: vec![],
                },
            },
            hyper_connection: HyperConnection { count: 4, sinkhorn_iterations: 20, epsilon: 1e-6 },
            experts: crate::deepseek41::config::Experts {
                count: 384,
                used: 6,
                ff: 2304,
                shared: 1,
                weights_scale: 1.5,
                weights_norm: true,
            },
            swiglu_clamp_exp: vec![10.0; 40],
            swiglu_clamp_shexp: vec![10.0; 40],
            engram: None,
            dspark: None,
        }
    }

    #[test]
    fn the_device_draft_matches_the_reference_on_the_real_file() {
        let Ok(path) = std::env::var("ARES_TEST_DSPARK_FILE") else {
            eprintln!("skipped: set ARES_TEST_DSPARK_FILE to run the DSpark GPU test");
            return;
        };
        if std::env::var_os("ARES_TEST_CUDA").is_none() {
            eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1");
            return;
        }
        let ordinal: usize =
            std::env::var("ARES_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let device = CudaDevice::open(ordinal as u32, Wait::Block).unwrap();
        let stream = CudaStream::new(&device, 0).unwrap();
        let mut ledger = Ledger::new("CUDA0-dspark-test", device.mem_info().unwrap().total);
        let file = dspark::File::open(std::path::Path::new(&path)).unwrap();
        let c = file.config.clone();
        let n = c.n_embd;
        let v = c.n_vocab;
        let trunk = minimal_trunk(n, v);
        let layout = LayoutPlan {
            dense_bytes: 0,
            expert_bytes: 0,
            output_norm: 0,
            output: MatInfo {
                ty: GgmlType::Q6_K,
                n_in: n as u32,
                n_out: v as u32,
                at: 0,
                bytes: 0,
            },
            layers: Vec::new(),
            kv_entry_bytes: 128 * 512 * 2,
            key_slot_bytes: 0,
            page_bytes: 0,
            sources: 0,
        };
        let slot_stride =
            DeviceCheckpointLayout::new(&trunk, layout.kv_entry_bytes).unwrap().extent_bytes;
        let mut ds = DsparkDevice::<Cuda>::load(
            &device,
            &stream,
            &mut ledger,
            &file,
            &trunk,
            &layout,
            6,
            1,
            slot_stride,
        )
        .unwrap();
        let ds4 = <Cuda as ares_gpu::Gpu>::DeepSeek41Kernels::load(&device).unwrap();
        let kernels = CudaKernels::load(&device).unwrap();

        // A pinned token embedding table of the target's shape, with the two
        // tokens the test uses filled.
        let shape = crate::blocks::rows::TableShape {
            ty: GgmlType::Q8_0,
            n_vocab: v as u32,
            n_embd: n as u32,
        };
        let row_bytes = shape.row_bytes() as usize;
        let anchor = 0u32;
        let noise = c.noise_token;
        let anchor_bytes = fake_q8_row(n, 3);
        let noise_bytes = fake_q8_row(n, 11);
        let host = HostDevice::from(&device);
        let table = HostTable::pinned(&host, shape, |buf| {
            buf.fill(0);
            buf[anchor as usize * row_bytes..(anchor as usize + 1) * row_bytes]
                .copy_from_slice(&anchor_bytes);
            buf[noise as usize * row_bytes..(noise as usize + 1) * row_bytes]
                .copy_from_slice(&noise_bytes);
        })
        .unwrap();
        let embed_of = |token: u32, out: &mut [f32]| {
            let row = if token == anchor {
                &anchor_bytes[..]
            } else if token == noise {
                &noise_bytes[..]
            } else {
                return out.fill(0.0);
            };
            ares_quant::dequantize(GgmlType::Q8_0, row, out).unwrap();
        };

        // A deterministic non-zero output head over the first 64 hidden
        // values, so the tokens depend on the three blocks and not on the
        // Markov chain alone.
        let head_ty = GgmlType::F16;
        let head_cols = 64usize.min(n);
        let head_bytes = head_ty.bytes_for(n as u64).unwrap() * v as u64;
        let head_row_bytes = head_ty.bytes_for(n as u64).unwrap() as usize;
        let mut head_weights = Vec::with_capacity(v * head_cols);
        let mut head_host = vec![0u8; head_bytes as usize];
        for r in 0..v {
            for d in 0..head_cols {
                let value = (((r * 37 + d * 17 + 11) % 33) as f32 - 16.0) * 0.125;
                head_weights.push(value);
                let bits = f16_bits(value);
                let at = r * head_row_bytes + d * 2;
                head_host[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let head = CudaBuffer::new(&device, head_bytes).unwrap();
        head.write(0, &head_host).unwrap();
        let output =
            MatInfo { ty: head_ty, n_in: n as u32, n_out: v as u32, at: 0, bytes: head_bytes };

        let positions = 4u32;
        let taps = fake_taps(n, positions, c.target_layers.len());
        for (p, tap) in taps.iter().enumerate() {
            for k in 0..c.target_layers.len() {
                let row = p as u32;
                let src = &tap[k * n..(k + 1) * n];
                let mut bytes = Vec::with_capacity(n * 4);
                for &x in src {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                let at =
                    ds.off.taps + ((k as u64 * ds.tap_rows as u64 + row as u64) * n as u64) * 4;
                ds.scratch.write(at, &bytes).unwrap();
            }
        }
        ds.seed_rows(
            &stream,
            &ds4,
            &kernels,
            0,
            &(0..positions).collect::<Vec<_>>(),
            &(0..positions).collect::<Vec<_>>(),
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut weights = file.weights().unwrap();
        let mut test_proj = vec![0.0f32; n + c.markov_rank];
        for (d, value) in test_proj[..n].iter_mut().enumerate() {
            *value = (((d * 37 + 11) % 101) as f32 - 50.0) * 1.0e-6;
        }
        ds.conf_proj_host = test_proj.clone();
        ds._weights.write(ds.conf_proj, &f32_bytes(&test_proj)).unwrap();
        weights.conf_proj = test_proj;
        let (tokens, confidence) = ds
            .draft(
                &stream,
                &ds4,
                &kernels,
                0,
                positions,
                anchor,
                c.block as u32,
                &table,
                &output,
                head.ptr(),
            )
            .unwrap();
        let started = std::time::Instant::now();
        for _ in 0..5 {
            ds.draft(
                &stream,
                &ds4,
                &kernels,
                0,
                positions,
                anchor,
                c.block as u32,
                &table,
                &output,
                head.ptr(),
            )
            .unwrap();
        }
        let ms = started.elapsed().as_secs_f64() * 1e3 / 5.0;
        eprintln!("dspark draft pass {ms:.2} ms");

        let reference = crate::dspark::Reference::new(&c, &weights);
        let mut state = crate::dspark::State::new(&c);
        reference.seed(&mut state, 0, &taps);
        let draft = reference.draft(
            &state,
            anchor,
            positions,
            |token| {
                let mut row = vec![0.0f32; n];
                embed_of(token, &mut row);
                row
            },
            |hidden| {
                let mut logits = Vec::with_capacity(v);
                for r in 0..v {
                    let weights = &head_weights[r * head_cols..(r + 1) * head_cols];
                    let mut sum = 0.0f64;
                    for (&w, &x) in weights.iter().zip(&hidden[..head_cols]) {
                        sum += f64::from(w) * f64::from(x);
                    }
                    logits.push(sum as f32);
                }
                logits
            },
        );
        let mut worst = 0.0f32;
        for (a, b) in confidence.iter().zip(&draft.confidence) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("dspark GPU tokens {:?}", tokens);
        eprintln!("dspark reference tokens {:?}", draft.tokens);
        eprintln!("dspark GPU conf {:?}", confidence);
        eprintln!("dspark reference conf {:?}", draft.confidence);
        eprintln!(
            "dspark worst confidence difference {worst:e}, reference first hidden {:?}",
            &draft.hidden[0][..4]
        );
        assert_eq!(tokens, draft.tokens, "the drafted tokens differ from the reference");
        assert!(worst < 5e-3, "the confidences differ by {worst}");
    }
}
