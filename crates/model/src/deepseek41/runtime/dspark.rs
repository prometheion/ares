//! The DSpark drafter on one device: its weights in one VRAM arena, the
//! per-slot window rings, the tap buffer of the current step and the scratch
//! of one draft pass. The block forward reuses the DeepSeek-V4.1 kernels for
//! hyper-connections, finishing, block attention, SwiGLU and weighted sums;
//! the Markov head and the confidence head run on the host over the base
//! logits of the target model's output head.

use ares_core::{GgmlType, Ledger};
use ares_gpu::{
    DeepSeek41Kernels as _, DeviceBuffer as _, DevicePtr, Kernels as _, PinnedBuffer as _,
    Stream as _,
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
    let o_lora = (d.output_groups * d.output_lora_rank) as u64;
    let act_bytes = ares_quant::act::Layout::of(3 * n)
        .bytes
        .max(ares_quant::act::Layout::of(n).bytes)
        .max(ares_quant::act::Layout::of(ff).bytes);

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
    let gate = align_up(&mut c, ff * 4);
    let up = align_up(&mut c, ff * 4);
    let contrib = align_up(&mut c, n * 4);
    let shared_row = align_up(&mut c, n * 4);
    let act = align_up(&mut c, act_bytes);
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
    layers: Vec<DevLayer>,
    output_norm_host: Vec<f32>,
    conf_proj_host: Vec<f32>,
    markov_w1_raw: Vec<u8>,
    markov_w2_raw: Vec<u8>,
    router_bias_host: Vec<Vec<f32>>,
    max_rows: u32,
    max_slots: u32,
    tap_rows: u32,
    window_rows: u32,
    embed_stage: B::PinnedBuffer,
    head_stage: B::PinnedBuffer,
    h_stage: B::PinnedBuffer,
    pre_stage: B::PinnedBuffer,
    router_stage: B::PinnedBuffer,
    logits_stage: B::PinnedBuffer,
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
        let markov_w1 = take(weights.markov_w1_raw().len() as u64);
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
            let hc_attn_fn_at = take(l.hc_attn_fn.bytes().len() as u64);
            let hc_attn_fn = mat_from_file(&l.hc_attn_fn, hc_attn_fn_at)?;
            let hc_ffn_fn_at = take(l.hc_ffn_fn.bytes().len() as u64);
            let hc_ffn_fn = mat_from_file(&l.hc_ffn_fn, hc_ffn_fn_at)?;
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
        weights_buf.write(markov_w1, weights.markov_w1_raw())?;
        weights_buf.write(markov_w2, weights.markov_w2_raw())?;
        weights_buf.write(conf_proj, &f32_bytes(&weights.conf_proj))?;
        for (lw, dev) in weights.layers.iter().zip(&layers) {
            weights_buf.write(dev.q_a.at, lw.q_a.bytes())?;
            weights_buf.write(dev.q_b.at, lw.q_b.bytes())?;
            weights_buf.write(dev.kv.at, lw.kv.bytes())?;
            weights_buf.write(dev.output_a.at, lw.output_a.bytes())?;
            weights_buf.write(dev.output_b.at, lw.output_b.bytes())?;
            weights_buf.write(dev.hc_attn_fn.at, lw.hc_attn_fn.bytes())?;
            weights_buf.write(dev.hc_ffn_fn.at, lw.hc_ffn_fn.bytes())?;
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
        let output_norm_host = weights.output_norm.clone();
        let conf_proj_host = weights.conf_proj.clone();
        let markov_w1_raw = weights.markov_w1_raw().to_vec();
        let markov_w2_raw = weights.markov_w2_raw().to_vec();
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
        let token_stage = B::PinnedBuffer::new(device, max_rows.max(1) as usize * 4)?;
        Ok(Self {
            config,
            _weights: weights_buf,
            weights_base,
            scratch,
            base,
            off,
            fc,
            fc_out_norm,
            layers,
            output_norm_host,
            conf_proj_host,
            markov_w1_raw,
            markov_w2_raw,
            router_bias_host,
            max_rows,
            max_slots,
            tap_rows,
            window_rows,
            embed_stage,
            head_stage,
            h_stage,
            pre_stage,
            router_stage,
            logits_stage,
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
        let mut pos_bytes = Vec::with_capacity(count * 4);
        for &p in positions.iter().take(count) {
            pos_bytes.extend_from_slice(&p.to_le_bytes());
        }
        self.scratch.write(self.off.positions, &pos_bytes)?;
        let table_row_bytes = (c.rope_dim / 2) * 16;
        // SAFETY: the positions buffer holds `count` u32 positions, the table
        // has room for `max(tap_rows, block)` rows, and the frequencies buffer
        // holds `rope_dim / 2` doubles.
        unsafe {
            ds4.rope_table_f64(
                stream,
                self.s(self.off.positions),
                self.s(self.off.rope_table),
                rope_dim,
                count as u32,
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
        for i in 0..count {
            let tap_row = tap_rows[i];
            if tap_row >= self.tap_rows {
                continue;
            }
            for k in 0..taps {
                let src = self.tap_ptr(k as usize, tap_row);
                // SAFETY: the tap row has `n` f32 values and tap_in holds
                // one row of `taps * n` values.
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
                kernels.matvec_exact(stream, self.fc.ty, fc_ptr, act, z, taps * n, n, 1)?;
                kernels.rms_norm_f32(stream, z, fc_out_norm, main_x, n, 1, eps)?;
            }
            for b in 0..c.n_layer {
                let layer = &self.layers[b];
                let kv_ptr = self.w(layer.kv.at);
                let kv_norm = self.w(layer.kv_a_norm);
                let ring = self.s(self.off.rings).offset(
                    (((slot as u64 * c.n_layer as u64 + b as u64) * c.window as u64
                        + (positions[i] as u64 % c.window as u64))
                        * u64::from(hd))
                        * 4,
                );
                let rope = self.s(self.off.rope_table).offset(i as u64 * table_row_bytes as u64);
                // SAFETY: the matrices and rows are live in the arena and
                // scratch; the ring cell receives one 512-value vector.
                unsafe {
                    kernels.quantize_activations(stream, main_x, act, n, 1)?;
                    kernels.matvec_exact(stream, layer.kv.ty, kv_ptr, act, kv_seed, n, hd, 1)?;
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
        }
        Ok(())
    }

    fn decode_bf16_row(row: &[u8], out: &mut [f32]) -> Result<(), ModelError> {
        ares_quant::dequantize(GgmlType::BF16, row, out).map_err(map_err)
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
        let o_lora_total = (c.output_groups * c.output_lora_rank) as u32;
        let group_cols = (c.n_head * c.head_dim / c.output_groups) as u32;
        let o_lora_rank = c.output_lora_rank as u32;
        if trunk_output.n_in != n || trunk_output.n_out as usize != c.n_vocab {
            return Err(invalid(format!(
                "the trunk output head is {} by {}, the drafter fits {n} by {}",
                trunk_output.n_in, trunk_output.n_out, c.n_vocab
            )));
        }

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
        let head_in = self.s(off.head_in);
        let logits = self.s(off.logits);

        // Token embeddings: the anchor followed by the mask/noise token.
        let mut decoded = vec![0.0f32; n as usize];
        let ids: Vec<u32> = std::iter::once(anchor)
            .chain(std::iter::repeat_n(c.noise_token, t as usize - 1))
            .collect();
        for (r, &token) in ids.iter().enumerate() {
            rows.decode(token, &mut decoded).map_err(map_err)?;
            let at = r * n as usize * 4;
            for (j, &v) in decoded.iter().enumerate() {
                self.embed_stage[at + 4 * j..at + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        // Use the head input buffer for the embedding rows first: it is free
        // before the output head runs.
        let embed_dev = head_in;
        // SAFETY: embed_stage holds `t * n` f32 values and head_in is large
        // enough for them; embed_streams writes `t * hc * n` values to h.
        unsafe {
            stream.copy_from_host(
                embed_dev,
                self.embed_stage.as_ptr(),
                t as usize * n as usize * 4,
            )?;
            ds4.embed_streams(stream, embed_dev, h, t, n, hc)?;
            ds4.init_pre(stream, pre_lag, t, hc)?;
        }
        // Rope table for the block positions p0..p0+t.
        let mut pos_bytes = Vec::with_capacity(t as usize * 4);
        for r in 0..t {
            pos_bytes.extend_from_slice(&(p0 + r).to_le_bytes());
        }
        self.scratch.write(off.positions, &pos_bytes)?;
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
            // Queries and shared K/V for every block row.
            for r in 0..t {
                let xr = x.offset(r as u64 * n as u64 * 4);
                let qrr = qr.offset(r as u64 * q_lora as u64 * 4);
                let qr_norm = qrr;
                let q_r = q.offset(r as u64 * (n_head * hd) as u64 * 4);
                let kv_r = kv_block.offset(r as u64 * hd as u64 * 4);
                // SAFETY: xr holds one row of `n`; outputs are one row each.
                unsafe {
                    kernels.quantize_activations(stream, xr, act, n, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.q_a.ty,
                        self.w(lw.q_a.at),
                        act,
                        qrr,
                        n,
                        q_lora,
                        1,
                    )?;
                    ds4.finish_exact(
                        stream,
                        qrr,
                        1,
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
                }
                // The q_b product reads qr_norm, not the act buffer.
                // SAFETY: qr_norm holds `q_lora` values and q has `n_head * hd`.
                unsafe {
                    kernels.quantize_activations(stream, qr_norm, act, q_lora, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.q_b.ty,
                        self.w(lw.q_b.at),
                        act,
                        q_r,
                        q_lora,
                        n_head * hd,
                        1,
                    )?;
                    kernels.quantize_activations(stream, xr, act, n, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.kv.ty,
                        self.w(lw.kv.at),
                        act,
                        kv_r,
                        n,
                        hd,
                        1,
                    )?;
                }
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
            // Grouped output projection.
            for r in 0..t {
                let o_r = o.offset(r as u64 * (n_head * hd) as u64 * 4);
                let joined_r = joined.offset(r as u64 * o_lora_total as u64 * 4);
                let out_r = attn_out.offset(r as u64 * n as u64 * 4);
                for g in 0..c.output_groups as u32 {
                    let w_ptr = self
                        .w(lw.output_a.at)
                        .offset(u64::from(g * o_lora_rank) * lw.output_a.row_bytes);
                    let in_ptr = o_r.offset(u64::from(g * group_cols) * 4);
                    let out_ptr = joined_r.offset(u64::from(g * o_lora_rank) * 4);
                    // SAFETY: each group has `o_lora_rank` output rows of
                    // `group_cols` inputs; joined holds all groups.
                    unsafe {
                        kernels.quantize_activations(stream, in_ptr, act, group_cols, 1)?;
                        kernels.matvec_exact(
                            stream,
                            lw.output_a.ty,
                            w_ptr,
                            act,
                            out_ptr,
                            group_cols,
                            o_lora_rank,
                            1,
                        )?;
                    }
                }
                // SAFETY: joined holds `output_groups * output_lora_rank`
                // values and out_r has `n`.
                unsafe {
                    kernels.quantize_activations(stream, joined_r, act, o_lora_total, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.output_b.ty,
                        self.w(lw.output_b.at),
                        act,
                        out_r,
                        o_lora_total,
                        n,
                        1,
                    )?;
                }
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
            for r in 0..t {
                let xr = x.offset(r as u64 * n as u64 * 4);
                let lr = router_logits.offset(r as u64 * n_experts as u64 * 4);
                // SAFETY: xr has `n`, lr holds `n_experts`.
                unsafe {
                    kernels.quantize_activations(stream, xr, act, n, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.router.ty,
                        self.w(lw.router.at),
                        act,
                        lr,
                        n,
                        n_experts,
                        1,
                    )?;
                }
            }
            let router_bytes = t as usize * n_experts as usize * 4;
            // SAFETY: router_logits holds `t * n_experts` f32 and the pinned
            // router buffer has the same size.
            unsafe {
                stream.copy_to_host(self.router_stage.as_mut_ptr(), router_logits, router_bytes)?;
            }
            stream.synchronize()?;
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
            // MoE for every row.
            // SAFETY: moe_out holds `t * n` values and is zeroed once.
            unsafe {
                stream.fill(moe_out, 0, t as usize * n as usize * 4)?;
            }
            for r in 0..t {
                let xr = x.offset(r as u64 * n as u64 * 4);
                let moe_r = moe_out.offset(r as u64 * n as u64 * 4);
                // Shared expert.
                // SAFETY: gate/up hold `ff`, act holds the prepared form.
                unsafe {
                    kernels.quantize_activations(stream, xr, act, n, 1)?;
                    kernels.matvec_exact(
                        stream,
                        lw.shared_gate.ty,
                        self.w(lw.shared_gate.at),
                        act,
                        gate,
                        n,
                        ff,
                        1,
                    )?;
                    kernels.matvec_exact(
                        stream,
                        lw.shared_up.ty,
                        self.w(lw.shared_up.at),
                        act,
                        up,
                        n,
                        ff,
                        1,
                    )?;
                    ds4.swiglu_clamp_quant(stream, gate, up, c.clamp_shexp[b], act, ff)?;
                    kernels.matvec_exact(
                        stream,
                        lw.shared_down.ty,
                        self.w(lw.shared_down.at),
                        act,
                        shared_row,
                        ff,
                        n,
                        1,
                    )?;
                }
                for &(expert, weight) in &picks_rows[r as usize] {
                    let g_ptr =
                        self.w(lw.gate_exps.at).offset(u64::from(expert) * lw.gate_exps.stride);
                    let u_ptr = self.w(lw.up_exps.at).offset(u64::from(expert) * lw.up_exps.stride);
                    let d_ptr =
                        self.w(lw.down_exps.at).offset(u64::from(expert) * lw.down_exps.stride);
                    // SAFETY: each expert matrix has its declared shape; gate,
                    // up, contrib and the prepared act buffers hold their rows.
                    unsafe {
                        kernels.quantize_activations(stream, xr, act, n, 1)?;
                        if <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(lw.gate_exps.ty) {
                            kernels.matvec(stream, lw.gate_exps.ty, g_ptr, act, gate, n, ff, 1)?;
                            kernels.matvec(stream, lw.up_exps.ty, u_ptr, act, up, n, ff, 1)?;
                        } else {
                            kernels.matvec_exact(
                                stream,
                                lw.gate_exps.ty,
                                g_ptr,
                                act,
                                gate,
                                n,
                                ff,
                                1,
                            )?;
                            kernels.matvec_exact(
                                stream,
                                lw.up_exps.ty,
                                u_ptr,
                                act,
                                up,
                                n,
                                ff,
                                1,
                            )?;
                        }
                        ds4.swiglu_clamp_quant(stream, gate, up, c.clamp_exp[b], act, ff)?;
                        if <B::Kernels as ares_gpu::Kernels<B>>::has_fast_matvec(lw.down_exps.ty) {
                            kernels.matvec(
                                stream,
                                lw.down_exps.ty,
                                d_ptr,
                                act,
                                contrib,
                                ff,
                                n,
                                1,
                            )?;
                        } else {
                            kernels.matvec_exact(
                                stream,
                                lw.down_exps.ty,
                                d_ptr,
                                act,
                                contrib,
                                ff,
                                n,
                                1,
                            )?;
                        }
                        ds4.weighted_add_f32(stream, moe_r, contrib, n, weight)?;
                    }
                }
                // SAFETY: shared_row holds one row of `n` values.
                unsafe {
                    ds4.weighted_add_f32(stream, moe_r, shared_row, n, 1.0)?;
                }
            }
            // SAFETY: residual buffers and moe output are live.
            unsafe {
                ds4.hc_post(stream, moe_out, h2, post, comb, n, hc, t, h)?;
            }
        }

        // Final collapse with the last FFN pre, no norm.
        let h_bytes = t as usize * wide as usize * 4;
        let pre_bytes = t as usize * 8 * 4;
        // SAFETY: h has `t * wide` f32 and pre_lag `t * 8`; the pinned stages
        // have the same sizes.
        unsafe {
            stream.copy_to_host(self.h_stage.as_mut_ptr(), h, h_bytes)?;
            stream.copy_to_host(self.pre_stage.as_mut_ptr(), pre_lag, pre_bytes)?;
        }
        stream.synchronize()?;
        let mut hidden = vec![0.0f32; t as usize * n as usize];
        for r in 0..t as usize {
            for d in 0..n as usize {
                let mut sum = 0.0f32;
                for s in 0..hc as usize {
                    let pre = f32::from_le_bytes([
                        self.pre_stage[r * 32 + s * 4],
                        self.pre_stage[r * 32 + s * 4 + 1],
                        self.pre_stage[r * 32 + s * 4 + 2],
                        self.pre_stage[r * 32 + s * 4 + 3],
                    ]);
                    let at = ((r * hc as usize + s) * n as usize + d) * 4;
                    let hv = f32::from_le_bytes([
                        self.h_stage[at],
                        self.h_stage[at + 1],
                        self.h_stage[at + 2],
                        self.h_stage[at + 3],
                    ]);
                    sum += pre * hv;
                }
                hidden[r * n as usize + d] = sum;
            }
        }
        // Normalized head inputs (the reference's output norm).
        for r in 0..t as usize {
            let row = &hidden[r * n as usize..(r + 1) * n as usize];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let scale = 1.0 / (sum_sq / n as f64 + f64::from(eps)).sqrt();
            for d in 0..n as usize {
                let v = (f64::from(row[d]) * scale * f64::from(self.output_norm_host[d])) as f32;
                let at = (r * n as usize + d) * 4;
                self.head_stage[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        // SAFETY: head_stage and head_in hold `t * n` f32 values.
        unsafe {
            stream.copy_from_host(
                head_in,
                self.head_stage.as_ptr(),
                t as usize * n as usize * 4,
            )?;
        }
        for r in 0..t {
            let xr = head_in.offset(r as u64 * n as u64 * 4);
            let lr = logits.offset(r as u64 * c.n_vocab as u64 * 4);
            // SAFETY: xr has `n` values, lr has `n_vocab`.
            unsafe {
                kernels.quantize_activations(stream, xr, act, n, 1)?;
                kernels.matvec_exact(
                    stream,
                    trunk_output.ty,
                    trunk_output_ptr,
                    act,
                    lr,
                    n,
                    trunk_output.n_out,
                    1,
                )?;
            }
        }
        let logits_bytes = t as usize * c.n_vocab * 4;
        // SAFETY: logits holds `t * n_vocab` f32 and logits_stage the same.
        unsafe {
            stream.copy_to_host(self.logits_stage.as_mut_ptr(), logits, logits_bytes)?;
        }
        stream.synchronize()?;

        // Markov head and confidence head on the host, in order.
        let v = c.n_vocab;
        let rank = c.markov_rank;
        let w1_row = rank * 2;
        let w2_row = rank * 2;
        if self.markov_w1_raw.len() < v * w1_row || self.markov_w2_raw.len() < v * w2_row {
            return Err(invalid("the Markov tables are shorter than their shape"));
        }
        let mut e = vec![0.0f32; rank];
        let mut w2 = vec![0.0f32; rank];
        let mut tokens = Vec::with_capacity(want as usize);
        let mut confidence = Vec::with_capacity(want as usize);
        let mut prev = anchor;
        for r in 0..want as usize {
            let at1 = prev as usize * w1_row;
            Self::decode_bf16_row(&self.markov_w1_raw[at1..at1 + w1_row], &mut e)?;
            let base_at = r * v * 4;
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for token in 0..v {
                let at2 = token * w2_row;
                Self::decode_bf16_row(&self.markov_w2_raw[at2..at2 + w2_row], &mut w2)?;
                let mut bias = 0.0f64;
                for d in 0..rank {
                    bias += f64::from(w2[d]) * f64::from(e[d]);
                }
                let q = base_at + token * 4;
                let base = f32::from_le_bytes([
                    self.logits_stage[q],
                    self.logits_stage[q + 1],
                    self.logits_stage[q + 2],
                    self.logits_stage[q + 3],
                ]);
                let value = base + bias as f32;
                if value > best_v {
                    best_v = value;
                    best = token;
                }
            }
            let token = best as u32;
            tokens.push(token);
            let mut conf = 0.0f64;
            for d in 0..n as usize {
                conf += f64::from(hidden[r * n as usize + d]) * f64::from(self.conf_proj_host[d]);
            }
            for d in 0..rank {
                conf += f64::from(e[d]) * f64::from(self.conf_proj_host[n as usize + d]);
            }
            confidence.push(crate::reference::sigmoid(conf) as f32);
            prev = token;
        }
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
