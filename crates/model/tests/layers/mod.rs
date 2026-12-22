//! The tests of the layer kernels that `tests/layers_gpu.rs` (`ares-cuda`) and
//! `tests/layers_vulkan.rs` (`ares-vulkan`) share: the same inputs, the same
//! references and the same limits, run on the backend the including file names
//! `backend`. What a backend does its own way (opening its devices, the stream
//! and kernels of a [`Gpu`], an embedding gather, the matrix products of a
//! [`Chain`], a residual add, how its delta rule rounds an f16 state) is in the
//! including file.

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::qwen35::reference::pieces::{conv_silu, delta_step, l2_norm, sigmoid, softplus};
use ares_model::qwen35::weights::{Matrix, Mixer};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, StateStorage, Weights};
use ares_quant::act;

use super::backend::{
    CommitSet, DeviceBuffer, DevicePtr, LayerKernels, OutputGate, RecurrentShape, Segment,
    StateFormat, StepRecord,
};
use super::{
    CHUNK_LIMIT, Chain, F16_OUTPUT_LIMIT, Gpu, Mode, ROUNDED_EVERY_ROW, add_residual, chunked_from,
    delta_shapes, embed_gather, gpus,
};
use crate::common::helpers::{Rng, rel_l2, rel_max};

impl Gpu {
    pub(super) fn bytes(&self, data: &[u8]) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, data.len().max(16) as u64).unwrap();
        if !data.is_empty() {
            buffer.write(0, data).unwrap();
        }
        buffer
    }
    pub(super) fn floats(&self, data: &[f32]) -> DeviceBuffer {
        self.bytes(&data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }
    pub(super) fn empty(&self, bytes: u64) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, bytes.max(16)).unwrap();
        buffer.write(0, &vec![0xFFu8; bytes as usize]).unwrap();
        buffer
    }
    pub(super) fn read(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; n * 4];
        buffer.read(0, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
    pub(super) fn read_f16(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; n * 2];
        buffer.read(0, &mut bytes).unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| ares_quant::f16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    }
}

pub(super) fn report(name: &str, value: f64) {
    eprintln!("ERR {name} {value:.3e}");
}

// ---------------------------------------------------------------------------
// The recurrent kernels on made-up inputs.

/// One sequence on the host: the convolution window `[channel][K-1]` and the
/// matrices `[value head][value index][key index]`, as the kernels hold them.
#[derive(Clone)]
struct HostSeq {
    window: Vec<f32>,
    s: Vec<f32>,
}

struct Params {
    shape: RecurrentShape,
    taps: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
}

/// The kept inputs of a window, as the reference computes them.
struct RefWindow {
    q: Vec<f32>,
    kv: Vec<f32>, // [row][key_dim + value_dim]: k^ then v
    g: Vec<f32>,
    beta: Vec<f32>,
    out: Vec<f32>,
}

fn ref_window(
    p: &Params,
    seq: &HostSeq,
    qkv: &[f32],
    alpha: &[f32],
    beta_in: &[f32],
    n: usize,
    storage: StateStorage,
) -> RefWindow {
    let sh = &p.shape;
    let (dk, nv, nk) = (sh.head_dim as usize, sh.n_v_heads as usize, sh.n_k_heads as usize);
    let (kd, vd, cd, kk) = (
        sh.key_dim() as usize,
        sh.value_dim() as usize,
        sh.conv_dim() as usize,
        sh.conv_kernel as usize - 1,
    );
    let mixed = conv_silu(&p.taps, kk, &seq.window, qkv, cd, n);
    let mut q = vec![0.0f32; n * kd];
    let mut kv = vec![0.0f32; n * (kd + vd)];
    for t in 0..n {
        let row = &mixed[t * cd..(t + 1) * cd];
        for h in 0..nk {
            l2_norm(&row[h * dk..(h + 1) * dk], 1e-6, &mut q[t * kd + h * dk..][..dk]);
            l2_norm(
                &row[kd + h * dk..kd + (h + 1) * dk],
                1e-6,
                &mut kv[t * (kd + vd) + h * dk..][..dk],
            );
        }
        kv[t * (kd + vd) + kd..(t + 1) * (kd + vd)].copy_from_slice(&row[2 * kd..]);
    }
    let mut g = vec![0.0f32; n * nv];
    let mut beta = vec![0.0f32; n * nv];
    for t in 0..n {
        for h in 0..nv {
            g[t * nv + h] = (softplus(f64::from(alpha[t * nv + h]) + f64::from(p.dt_bias[h]))
                * f64::from(p.ssm_a[h])) as f32;
            beta[t * nv + h] = sigmoid(f64::from(beta_in[t * nv + h])) as f32;
        }
    }
    let mut out = vec![0.0f32; n * vd];
    let mut final_s = seq.s.clone(); // advanced in place by the window; only the outputs are kept
    for h in 0..nv {
        let kh = h % nk;
        let s = &mut final_s[h * dk * dk..(h + 1) * dk * dk];
        for t in 0..n {
            let mut o = vec![0.0f32; dk];
            delta_step(
                s,
                &q[t * kd + kh * dk..][..dk],
                &kv[t * (kd + vd) + kh * dk..][..dk],
                &kv[t * (kd + vd) + kd + h * dk..][..dk],
                g[t * nv + h],
                beta[t * nv + h],
                Some(&mut o),
            );
            // The matrix as the state holds it between two rows.
            if ROUNDED_EVERY_ROW {
                storage.round(s, dk, dk);
            }
            out[t * vd + h * dk..][..dk].copy_from_slice(&o);
        }
    }
    RefWindow { q, kv, g, beta, out }
}

/// The reference's commit of the first `accepted` rows of a window: the new
/// window and the matrices advanced over exactly those rows.
fn ref_commit(
    p: &Params,
    seq: &mut HostSeq,
    w: &RefWindow,
    qkv: &[f32],
    accepted: usize,
    storage: StateStorage,
) {
    let sh = &p.shape;
    let (dk, nv, nk) = (sh.head_dim as usize, sh.n_v_heads as usize, sh.n_k_heads as usize);
    let (kd, vd, cd, kk) = (
        sh.key_dim() as usize,
        sh.value_dim() as usize,
        sh.conv_dim() as usize,
        sh.conv_kernel as usize - 1,
    );
    let old = seq.window.clone();
    for c in 0..cd {
        for i in 0..kk {
            let at = accepted + i;
            seq.window[c * kk + i] =
                if at < kk { old[c * kk + at] } else { qkv[(at - kk) * cd + c] };
        }
    }
    for h in 0..nv {
        let kh = h % nk;
        let s = &mut seq.s[h * dk * dk..(h + 1) * dk * dk];
        for t in 0..accepted {
            delta_step(
                s,
                &w.q[t * kd + kh * dk..][..dk],
                &w.kv[t * (kd + vd) + kh * dk..][..dk],
                &w.kv[t * (kd + vd) + kd + h * dk..][..dk],
                w.g[t * nv + h],
                w.beta[t * nv + h],
                None,
            );
            if ROUNDED_EVERY_ROW {
                storage.round(s, dk, dk);
            }
        }
    }
    if !ROUNDED_EVERY_ROW && accepted > 0 {
        storage.round(&mut seq.s, dk, dk);
    }
}

struct StepSpec {
    /// Rows, direct, accepted rows for the commit.
    rows: usize,
    direct: bool,
    accepted: usize,
}

/// Runs steps of several sequences through the kernels and through the
/// reference, window by window, and compares everything after each step.
fn recurrent_protocol(
    format: StateFormat,
    variant: &str,
    layers: &LayerKernels,
    gpu: &Gpu,
) -> (f64, f64, f64) {
    let storage = match format {
        StateFormat::F32 => StateStorage::F32,
        StateFormat::F16 => StateStorage::F16,
    };
    let shape = RecurrentShape { n_k_heads: 2, n_v_heads: 4, head_dim: 128, conv_kernel: 4 };
    let nv = 4usize;
    let (kd, vd, cd, kk) =
        (shape.key_dim() as usize, shape.value_dim() as usize, shape.conv_dim() as usize, 3usize);
    let mut rng = Rng(0xDE17A + variant.len() as u64);
    let p = Params {
        shape,
        taps: rng.floats(cd * 4, 0.6),
        dt_bias: rng.floats(nv, 1.0),
        ssm_a: rng.floats(nv, 1.5).iter().map(|v| -v.exp()).collect(),
    };
    // Five sequences, slots permuted and strided: sequence 0 is at position 0.
    let slots = [3u32, 0, 4, 1, 2];
    let n_slots = 5usize;
    let (conv_len, delta_len) = (shape.conv_state_len() as usize, shape.delta_state_len() as usize);
    let (conv_stride, delta_stride) = (conv_len + 64, delta_len + 64);
    let round_state = |v: f32| match format {
        StateFormat::F32 => v,
        StateFormat::F16 => ares_quant::f16_to_f32(ares_quant::f32_to_f16(v)),
    };
    let mut seqs: Vec<HostSeq> = (0..5)
        .map(|i| {
            if i == 0 {
                HostSeq { window: vec![0.0; cd * kk], s: vec![0.0; delta_len] }
            } else {
                HostSeq {
                    window: rng.floats(cd * kk, 1.0),
                    s: rng.floats(delta_len, 0.3).into_iter().map(round_state).collect(),
                }
            }
        })
        .collect();

    // Device state arrays.
    let upload_state = |seqs: &[HostSeq]| -> (DeviceBuffer, DeviceBuffer) {
        let mut conv = vec![0.0f32; n_slots * conv_stride];
        let mut delta = vec![0.0f32; n_slots * delta_stride];
        for (i, s) in seqs.iter().enumerate() {
            let slot = slots[i] as usize;
            conv[slot * conv_stride..][..conv_len].copy_from_slice(&s.window);
            delta[slot * delta_stride..][..delta_len].copy_from_slice(&s.s);
        }
        let conv_b = gpu.floats(&conv);
        let delta_b = match format {
            StateFormat::F32 => gpu.floats(&delta),
            StateFormat::F16 => gpu.bytes(
                &delta
                    .iter()
                    .flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
        };
        (conv_b, delta_b)
    };
    let (conv_b, delta_b) = upload_state(&seqs);
    let (taps_b, dt_b, a_b) = (gpu.floats(&p.taps), gpu.floats(&p.dt_bias), gpu.floats(&p.ssm_a));

    // Steps: prompt slices (direct, odd and long and short and one row), then
    // windows of drafts with commits of every length, then single rows again.
    let steps: Vec<Vec<StepSpec>> = vec![
        vec![
            StepSpec { rows: 5, direct: true, accepted: 5 },
            StepSpec { rows: 1, direct: true, accepted: 1 },
            StepSpec { rows: 70, direct: true, accepted: 70 },
            StepSpec { rows: 3, direct: true, accepted: 3 },
            StepSpec { rows: 2, direct: true, accepted: 2 },
        ],
        vec![
            StepSpec { rows: 4, direct: false, accepted: 2 },
            StepSpec { rows: 8, direct: false, accepted: 8 },
            StepSpec { rows: 1, direct: false, accepted: 0 },
            StepSpec { rows: 3, direct: false, accepted: 1 },
            StepSpec { rows: 6, direct: true, accepted: 6 },
        ],
        vec![
            StepSpec { rows: 1, direct: true, accepted: 1 },
            StepSpec { rows: 2, direct: false, accepted: 1 },
            StepSpec { rows: 1, direct: true, accepted: 1 },
            StepSpec { rows: 7, direct: false, accepted: 3 },
            StepSpec { rows: 1, direct: false, accepted: 1 },
        ],
    ];
    let (mut worst_out, mut worst_conv, mut worst_state) = (0.0f64, 0.0f64, 0.0f64);
    let mut f16_off = 0usize;
    // The sequences whose state went through the delta rule's chunks (`chunked_from`).
    let chunked_from = chunked_from(gpu);
    let mut chunked = [false; 5];
    let mut f16_off_chunked = 0usize;
    for (step_no, step) in steps.iter().enumerate() {
        // Rows of the step.
        let mut segments = Vec::new();
        let mut row0 = 0u32;
        for (i, s) in step.iter().enumerate() {
            segments.push(Segment {
                row0,
                n_rows: s.rows as u32,
                slot: slots[i],
                pos0: 0,
                direct: s.direct,
            });
            row0 += s.rows as u32;
        }
        let n = row0 as usize;
        let qkv = rng.floats(n * cd, 1.5);
        let alpha = rng.floats(n * nv, 2.0);
        let beta_in = rng.floats(n * nv, 2.0);
        let mut record = StepRecord::new(&segments, &vec![0; n], None, &[]).unwrap();
        let dims = record.dims();
        let step_buf = gpu.bytes(record.as_bytes());

        // The reference's windows.
        let windows: Vec<RefWindow> = step
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let r0 = segments[i].row0 as usize;
                ref_window(
                    &p,
                    &seqs[i],
                    &qkv[r0 * cd..(r0 + s.rows) * cd],
                    &alpha[r0 * nv..(r0 + s.rows) * nv],
                    &beta_in[r0 * nv..(r0 + s.rows) * nv],
                    s.rows,
                    storage,
                )
            })
            .collect();

        // The kernels.
        let (qkv_b, alpha_b, beta_b) = (gpu.floats(&qkv), gpu.floats(&alpha), gpu.floats(&beta_in));
        let q_b = gpu.empty((n * kd * 4) as u64);
        let kv_b = gpu.empty((n * (kd + vd) * 4) as u64);
        let out_b = gpu.empty((n * vd * 4) as u64);
        unsafe {
            layers
                .conv_window(
                    &gpu.stream,
                    step_buf.ptr(),
                    dims,
                    shape,
                    Some(1e-6),
                    qkv_b.ptr(),
                    taps_b.ptr(),
                    conv_b.ptr(),
                    conv_stride as u64,
                    q_b.ptr(),
                    kv_b.ptr(),
                )
                .unwrap();
        }
        // Read before the delta rule: its chunks keep their products in place of q and k.
        let (got_q, got_kv) = (gpu.read(&q_b, n * kd), gpu.read(&kv_b, n * (kd + vd)));
        unsafe {
            layers
                .delta_window(
                    &gpu.stream,
                    step_buf.ptr(),
                    dims,
                    shape,
                    format,
                    q_b.ptr(),
                    kv_b.ptr(),
                    alpha_b.ptr(),
                    beta_b.ptr(),
                    dt_b.ptr(),
                    a_b.ptr(),
                    delta_b.ptr(),
                    delta_stride as u64,
                    out_b.ptr(),
                    DevicePtr::NULL,
                    0,
                )
                .unwrap();
            // Direct segments commit their window right away, while the inputs are there.
            layers
                .conv_commit(
                    &gpu.stream,
                    step_buf.ptr(),
                    dims,
                    shape,
                    CommitSet::Direct,
                    qkv_b.ptr(),
                    conv_b.ptr(),
                    conv_stride as u64,
                )
                .unwrap();
        }
        let got_out = gpu.read(&out_b, n * vd);
        for (i, s) in step.iter().enumerate() {
            if s.direct && s.rows as u32 >= chunked_from {
                chunked[i] = true;
            }
            let r0 = segments[i].row0 as usize;
            let w = &windows[i];
            let e_q = rel_max(&got_q[r0 * kd..(r0 + s.rows) * kd], &w.q);
            let e_kv = rel_max(&got_kv[r0 * (kd + vd)..(r0 + s.rows) * (kd + vd)], &w.kv);
            let e_out = rel_max(&got_out[r0 * vd..(r0 + s.rows) * vd], &w.out);
            assert!(
                e_q < 2e-6 && e_kv < 2e-6,
                "step {step_no} seq {i}: conv outputs q {e_q}, kv {e_kv}"
            );
            // With the state in f16 the kernel and the reference can round a value they
            // compute a few f32 steps apart to different neighbours, and the rows after it
            // go on from there ([`F16_OUTPUT_LIMIT`]).
            let limit = if format == StateFormat::F32 { 5e-5 } else { F16_OUTPUT_LIMIT };
            let limit = if chunked[i] { CHUNK_LIMIT } else { limit };
            assert!(e_out < limit, "step {step_no} seq {i}: delta output {e_out}");
            worst_out = worst_out.max(e_out);
            worst_conv = worst_conv.max(e_q.max(e_kv));
        }

        // Verification: the deferred segments accept a prefix; the commit follows.
        for (i, s) in step.iter().enumerate() {
            record.set_accepted(i, s.accepted as u32).unwrap();
        }
        let step_buf = gpu.bytes(record.as_bytes());
        unsafe {
            layers
                .commit(
                    &gpu.stream,
                    step_buf.ptr(),
                    dims,
                    shape,
                    format,
                    qkv_b.ptr(),
                    kv_b.ptr(),
                    alpha_b.ptr(),
                    beta_b.ptr(),
                    dt_b.ptr(),
                    a_b.ptr(),
                    conv_b.ptr(),
                    conv_stride as u64,
                    delta_b.ptr(),
                    delta_stride as u64,
                )
                .unwrap();
        }
        // The reference's commits (a direct segment is committed whole).
        for (i, s) in step.iter().enumerate() {
            let r0 = segments[i].row0 as usize;
            let accepted = if s.direct { s.rows } else { s.accepted };
            ref_commit(
                &p,
                &mut seqs[i],
                &windows[i],
                &qkv[r0 * cd..(r0 + s.rows) * cd],
                accepted,
                storage,
            );
        }
        // Compare all state, including the slots of sequences that were not in the step.
        let got_conv = gpu.read(&conv_b, n_slots * conv_stride);
        let got_delta: Vec<f32> = match format {
            StateFormat::F32 => gpu.read(&delta_b, n_slots * delta_stride),
            StateFormat::F16 => gpu.read_f16(&delta_b, n_slots * delta_stride),
        };
        for (i, seq) in seqs.iter().enumerate() {
            let slot = slots[i] as usize;
            let e_conv = rel_max(&got_conv[slot * conv_stride..][..conv_len], &seq.window);
            let e_state = rel_max(&got_delta[slot * delta_stride..][..delta_len], &seq.s);
            let limit = if format == StateFormat::F32 { 2e-5 } else { 2e-3 };
            let limit = if chunked[i] { CHUNK_LIMIT } else { limit };
            assert!(e_conv < 1e-6, "step {step_no} seq {i}: conv window {e_conv}");
            assert!(e_state < limit, "step {step_no} seq {i}: matrices {e_state}");
            worst_state = worst_state.max(e_state);
            // The padding between slots must stay as it was.
            let pad = &got_delta[slot * delta_stride + delta_len..][..64];
            assert!(pad.iter().all(|v| *v == 0.0), "the kernel wrote past a slot");
            if format == StateFormat::F16 {
                // How many elements the two computations rounded to different f16 values; the
                // chunks sum in another order and round once, so theirs are counted apart.
                let off = got_delta[slot * delta_stride..][..delta_len]
                    .iter()
                    .zip(&seq.s)
                    .filter(|(g, w)| g != w)
                    .count();
                if chunked[i] {
                    f16_off_chunked = f16_off_chunked.max(off);
                } else {
                    f16_off = f16_off.max(off);
                }
            }
        }
    }
    if format == StateFormat::F16 {
        eprintln!(
            "{variant}: at most {f16_off} of {delta_len} matrix elements of a sequence differ from the reference's ({f16_off_chunked} after chunks)"
        );
    }
    (worst_out, worst_conv, worst_state)
}

#[test]
fn recurrent_protocol_f32_matches_the_reference_for_every_shape() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        for (variant, layers) in delta_shapes(&gpu, StateFormat::F32) {
            let (out, conv, state) = recurrent_protocol(StateFormat::F32, variant, &layers, &gpu);
            report(&format!("{} f32 {variant} delta_out_rel_max", device.info().name), out);
            report(&format!("{} f32 {variant} conv_rel_max", device.info().name), conv);
            report(&format!("{} f32 {variant} state_rel_max", device.info().name), state);
        }
    }
}

#[test]
fn recurrent_protocol_f16_state_matches_the_reference_holding_f16() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        for (variant, layers) in delta_shapes(&gpu, StateFormat::F16) {
            let (out, conv, state) = recurrent_protocol(StateFormat::F16, variant, &layers, &gpu);
            report(&format!("{} f16 {variant} delta_out_rel_max", device.info().name), out);
            report(&format!("{} f16 {variant} state_rel_max", device.info().name), state);
            let _ = conv;
        }
    }
}

/// The commit of several layers in two launches (`commit_layers`) leaves the state of every
/// layer as each layer's own commit (`commit`) does, bit for bit: deferred segments of several
/// lengths, one that accepts nothing, a direct one (which the deferred commit skips) and one
/// draft tree (whose accepted rows are a path, not the first rows). The layers have inputs and
/// weights of their own, and lie in one arena with the slot strides all of them share, as a
/// part's do.
fn the_commit_of_all_layers_is_the_commit_of_each_layer(gpu: &Gpu, format: StateFormat) {
    let shape = RecurrentShape { n_k_heads: 2, n_v_heads: 4, head_dim: 128, conv_kernel: 4 };
    let nv = shape.n_v_heads as usize;
    let (kd, vd, cd) =
        (shape.key_dim() as usize, shape.value_dim() as usize, shape.conv_dim() as usize);
    let (conv_len, delta_len) = (shape.conv_state_len() as usize, shape.delta_state_len() as usize);
    let state_bytes = match format {
        StateFormat::F32 => 4,
        StateFormat::F16 => 2,
    };
    let n_layers = 5usize;
    let mut rng = Rng(0x1A7E55 + n_layers as u64);

    // (rows, direct, accepted, slot); the fifth is the tree and accepts the path below.
    let specs: [(u32, bool, u32, u32); 6] = [
        (5, false, 3, 2),
        (4, true, 4, 0),
        (8, false, 8, 4),
        (3, false, 0, 1),
        (6, false, 3, 5),
        (1, false, 1, 3),
    ];
    let tree_path = [0u32, 2, 5];
    let mut segments = Vec::new();
    let mut row0 = 0u32;
    for &(n_rows, direct, _, slot) in &specs {
        segments.push(Segment { row0, n_rows, slot, pos0: 0, direct });
        row0 += n_rows;
    }
    let n = row0 as usize;
    let trees: Vec<bool> = (0..specs.len()).map(|i| i == 4).collect();
    let mut record = StepRecord::new_with_trees(&segments, &vec![0; n], None, &[], &trees).unwrap();
    record.mark_tree(4).unwrap();
    for (i, &(_, direct, accepted, _)) in specs.iter().enumerate() {
        record.mark_commit(i).unwrap();
        if !direct {
            record.set_accepted(i, accepted).unwrap();
        }
    }
    record.set_commit_path(4, &tree_path).unwrap();
    let dims = record.dims();
    let step = gpu.bytes(record.as_bytes());

    // The kept inputs of the layers, one buffer for each kind with the layers one after the other.
    let kept = |count: usize, rng: &mut Rng| -> Vec<Vec<f32>> {
        (0..n_layers).map(|_| rng.floats(count, 1.0)).collect()
    };
    let (qkv, kv) = (kept(n * cd, &mut rng), kept(n * (kd + vd), &mut rng));
    let alpha: Vec<Vec<f32>> = (0..n_layers).map(|_| rng.floats(n * nv, 2.0)).collect();
    let beta_in: Vec<Vec<f32>> = (0..n_layers).map(|_| rng.floats(n * nv, 2.0)).collect();
    let dt_bias: Vec<Vec<f32>> = (0..n_layers).map(|_| rng.floats(nv, 1.0)).collect();
    let ssm_a: Vec<Vec<f32>> =
        (0..n_layers).map(|_| rng.floats(nv, 1.5).iter().map(|v| -v.exp()).collect()).collect();
    let up = |parts: &[Vec<f32>]| gpu.floats(&parts.concat());
    let (qkv_b, kv_b, alpha_b, beta_b) = (up(&qkv), up(&kv), up(&alpha), up(&beta_in));
    let (dt_b, a_b) = (up(&dt_bias), up(&ssm_a));
    let at = |b: &DeviceBuffer, index: usize, len: usize| b.ptr().offset(4 * (index * len) as u64);

    // The arena: n_slots slots, each with the layers' windows and matrices one after the other.
    let n_slots = 6usize;
    let (conv_stride, delta_stride) = (n_layers * conv_len + 64, n_layers * delta_len + 64);
    let conv0 = rng.floats(n_slots * conv_stride, 1.0);
    let delta0: Vec<f32> = rng
        .floats(n_slots * delta_stride, 0.3)
        .into_iter()
        .map(|v| match format {
            StateFormat::F32 => v,
            StateFormat::F16 => ares_quant::f16_to_f32(ares_quant::f32_to_f16(v)),
        })
        .collect();
    let delta0_bytes: Vec<u8> = match format {
        StateFormat::F32 => delta0.iter().flat_map(|v| v.to_le_bytes()).collect(),
        StateFormat::F16 => {
            delta0.iter().flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes()).collect()
        }
    };
    let arena = || (gpu.floats(&conv0), gpu.bytes(&delta0_bytes));
    let read = |b: &DeviceBuffer, bytes: usize| -> Vec<u8> {
        gpu.stream.synchronize().unwrap();
        let mut out = vec![0u8; bytes];
        b.read(0, &mut out).unwrap();
        out
    };
    let conv_at = |b: &DeviceBuffer, l: usize| b.ptr().offset(4 * (l * conv_len) as u64);
    let delta_at =
        |b: &DeviceBuffer, l: usize| b.ptr().offset((l * delta_len * state_bytes) as u64);

    // Each layer in its own launches.
    let (conv_each, delta_each) = arena();
    for l in 0..n_layers {
        unsafe {
            gpu.layers
                .commit(
                    &gpu.stream,
                    step.ptr(),
                    dims,
                    shape,
                    format,
                    at(&qkv_b, l, n * cd),
                    at(&kv_b, l, n * (kd + vd)),
                    at(&alpha_b, l, n * nv),
                    at(&beta_b, l, n * nv),
                    at(&dt_b, l, nv),
                    at(&a_b, l, nv),
                    conv_at(&conv_each, l),
                    conv_stride as u64,
                    delta_at(&delta_each, l),
                    delta_stride as u64,
                )
                .unwrap();
        }
    }
    // All of them from a table.
    let (conv_all, delta_all) = arena();
    let words: Vec<u64> = (0..n_layers)
        .flat_map(|l| {
            [
                at(&qkv_b, l, n * cd),
                at(&kv_b, l, n * (kd + vd)),
                at(&alpha_b, l, n * nv),
                at(&beta_b, l, n * nv),
                at(&dt_b, l, nv),
                at(&a_b, l, nv),
                conv_at(&conv_all, l),
                delta_at(&delta_all, l),
            ]
            .map(DevicePtr::as_raw)
        })
        .collect();
    let table = gpu.bytes(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    unsafe {
        gpu.layers
            .commit_layers(
                &gpu.stream,
                step.ptr(),
                dims,
                shape,
                format,
                table.ptr(),
                n_layers as u32,
                conv_stride as u64,
                delta_stride as u64,
            )
            .unwrap();
    }

    let (conv_bytes, delta_bytes) =
        (n_slots * conv_stride * 4, n_slots * delta_stride * state_bytes);
    let (conv_want, delta_want) = (read(&conv_each, conv_bytes), read(&delta_each, delta_bytes));
    let (conv_got, delta_got) = (read(&conv_all, conv_bytes), read(&delta_all, delta_bytes));
    // The commit did something, to the slots of the segments that accept rows, and left the
    // others alone.
    let first = read(&arena().0, conv_bytes);
    let first_delta = read(&arena().1, delta_bytes);
    let slot_bytes = |bytes: &[u8], slot: usize, stride: usize, width: usize| -> Vec<u8> {
        bytes[slot * stride * width..(slot + 1) * stride * width].to_vec()
    };
    for (i, &(_, direct, accepted, slot)) in specs.iter().enumerate() {
        let slot = slot as usize;
        let moved = slot_bytes(&conv_got, slot, conv_stride, 4)
            != slot_bytes(&first, slot, conv_stride, 4)
            && slot_bytes(&delta_got, slot, delta_stride, state_bytes)
                != slot_bytes(&first_delta, slot, delta_stride, state_bytes);
        let untouched = slot_bytes(&conv_got, slot, conv_stride, 4)
            == slot_bytes(&first, slot, conv_stride, 4)
            && slot_bytes(&delta_got, slot, delta_stride, state_bytes)
                == slot_bytes(&first_delta, slot, delta_stride, state_bytes);
        if direct || accepted == 0 {
            assert!(untouched, "segment {i} (direct or accepting nothing): its state moved");
        } else {
            assert!(moved, "segment {i}: the commit left its state as it was");
        }
    }
    assert!(conv_got == conv_want, "the convolution windows differ from each layer's own commit");
    assert!(delta_got == delta_want, "the delta-rule matrices differ from each layer's own commit");
}

#[test]
fn the_commit_of_all_layers_is_the_commit_of_each_layer_f32() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        the_commit_of_all_layers_is_the_commit_of_each_layer(&Gpu::new(device), StateFormat::F32);
    }
}

#[test]
fn the_commit_of_all_layers_is_the_commit_of_each_layer_f16() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        the_commit_of_all_layers_is_the_commit_of_each_layer(&Gpu::new(device), StateFormat::F16);
    }
}

// ---------------------------------------------------------------------------
// The synthetic qwen35 model.

fn upload_matrix(gpu: &Gpu, m: &Matrix<'_>) -> DeviceBuffer {
    let mut bytes = Vec::new();
    for r in 0..m.rows() {
        bytes.extend_from_slice(m.row_bytes(r));
    }
    gpu.bytes(&bytes)
}

#[test]
fn embedding_gather_decodes_rows_of_the_synthetic_table() {
    let Some(gpus) = gpus() else { return };
    let path = crate::common::synthetic_qwen35_path();
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let table = &w.token_embd;
    let ty = table.ty();
    for device in gpus {
        let gpu = Gpu::new(device);
        // A table of selected rows (the first, some in the middle, the last).
        let last = c.n_vocab - 1;
        let picks = [0usize, 1, 2, c.n_vocab / 2, c.n_vocab - 3, last - 1, last];
        let mut bytes = Vec::new();
        for &r in &picks {
            bytes.extend_from_slice(table.row_bytes(r));
        }
        let table_b = gpu.bytes(&bytes);
        let tokens: Vec<u32> = vec![6, 0, 3, 3, 5, 1, 2, 4];
        let segments = [Segment { row0: 0, n_rows: 8, slot: 0, pos0: 0, direct: false }];
        let record = StepRecord::new(&segments, &tokens, None, &[]).unwrap();
        let step = gpu.bytes(record.as_bytes());
        let out = gpu.empty((8 * c.n_embd * 4) as u64);
        embed_gather(&gpu, &step, record.dims(), ty, &table_b, picks.len() as u32, c.n_embd, &out);
        let got = gpu.read(&out, 8 * c.n_embd);
        let mut worst = 0.0f64;
        for (i, &t) in tokens.iter().enumerate() {
            let mut want = vec![0.0f32; c.n_embd];
            table.decode_row(picks[t as usize], &mut want);
            worst = worst.max(rel_max(&got[i * c.n_embd..(i + 1) * c.n_embd], &want));
        }
        report(&format!("{} embed {} rel_max", device.info().name, ty), worst);
        assert!(worst < 1e-6, "{worst}");
    }
}

/// A matrix of the model uploaded as the file stores it.
pub(super) struct DeviceMatrix {
    pub(super) ty: GgmlType,
    pub(super) n_in: u32,
    pub(super) n_out: u32,
    pub(super) w: DeviceBuffer,
}

fn device_matrix(gpu: &Gpu, m: &Matrix<'_>) -> DeviceMatrix {
    DeviceMatrix {
        ty: m.ty(),
        n_in: m.cols() as u32,
        n_out: m.rows() as u32,
        w: upload_matrix(gpu, m),
    }
}

struct BlockWeights {
    attn_norm: DeviceBuffer,
    post_norm: DeviceBuffer,
    gate: DeviceMatrix,
    up: DeviceMatrix,
    down: DeviceMatrix,
    qkv: DeviceMatrix,
    z: DeviceMatrix,
    beta: DeviceMatrix,
    alpha: DeviceMatrix,
    out: DeviceMatrix,
    taps: DeviceBuffer,
    dt_bias: DeviceBuffer,
    ssm_a: DeviceBuffer,
    ssm_norm: DeviceBuffer,
}

fn block_weights(gpu: &Gpu, w: &Weights<'_>, layer: usize) -> BlockWeights {
    let l = &w.layers[layer];
    let Mixer::Recurrent(r) = &l.mixer else { panic!("block {layer} is attention") };
    BlockWeights {
        attn_norm: gpu.floats(&l.block.attn_norm),
        post_norm: gpu.floats(&l.block.post_attention_norm),
        gate: device_matrix(gpu, &l.block.ffn_gate),
        up: device_matrix(gpu, &l.block.ffn_up),
        down: device_matrix(gpu, &l.block.ffn_down),
        qkv: device_matrix(gpu, &r.qkv),
        z: device_matrix(gpu, &r.gate),
        beta: device_matrix(gpu, &r.beta),
        alpha: device_matrix(gpu, &r.alpha),
        out: device_matrix(gpu, &r.out),
        taps: gpu.floats(&r.conv),
        dt_bias: gpu.floats(&r.dt_bias),
        ssm_a: gpu.floats(&r.a),
        ssm_norm: gpu.floats(&r.norm),
    }
}

/// One recurrent block of the model on the GPU for one sequence's window of `n`
/// rows. Returns the block's output and leaves the committed state in the buffers.
#[allow(clippy::too_many_arguments)]
fn run_block(
    chain: &Chain<'_>,
    c: &Config,
    bw: &BlockWeights,
    x: &DeviceBuffer,
    n: usize,
    conv_state: &DeviceBuffer,
    delta_state: &DeviceBuffer,
    format: StateFormat,
) -> DeviceBuffer {
    let gpu = chain.gpu;
    let r = &c.recurrent;
    let shape = RecurrentShape {
        n_k_heads: r.n_k_heads as u32,
        n_v_heads: r.n_v_heads as u32,
        head_dim: r.head_k_dim as u32,
        conv_kernel: r.conv_kernel as u32,
    };
    let (d, nv, vd) = (c.n_embd, r.n_v_heads, r.value_dim());
    let segments = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: false }];
    let mut record = StepRecord::new(&segments, &vec![0; n], None, &[]).unwrap();
    let dims = record.dims();
    let step = gpu.bytes(record.as_bytes());
    let stream = &gpu.stream;
    let n32 = n as u32;

    // Mixer.
    let xn = gpu.empty((n * d * 4) as u64);
    unsafe {
        gpu.kernels
            .rms_norm_f32(stream, x.ptr(), bw.attn_norm.ptr(), xn.ptr(), d as u32, n32, c.rms_eps)
            .unwrap();
    }
    let act = chain.prepare(xn.ptr(), d as u32, n32);
    let qkv = chain.product(&bw.qkv, &act);
    let z = chain.product(&bw.z, &act);
    let beta_in = chain.product(&bw.beta, &act);
    let alpha = chain.product(&bw.alpha, &act);
    let q = gpu.empty((n * r.key_dim() * 4) as u64);
    let kv = gpu.empty((n * (r.key_dim() + vd) * 4) as u64);
    let o = gpu.empty((n * vd * 4) as u64);
    let (conv_stride, delta_stride) = (shape.conv_state_len(), shape.delta_state_len());
    unsafe {
        gpu.layers
            .conv_window(
                stream,
                step.ptr(),
                dims,
                shape,
                Some(c.rms_eps),
                qkv.ptr(),
                bw.taps.ptr(),
                conv_state.ptr(),
                conv_stride,
                q.ptr(),
                kv.ptr(),
            )
            .unwrap();
        gpu.layers
            .delta_window(
                stream,
                step.ptr(),
                dims,
                shape,
                format,
                q.ptr(),
                kv.ptr(),
                alpha.ptr(),
                beta_in.ptr(),
                bw.dt_bias.ptr(),
                bw.ssm_a.ptr(),
                delta_state.ptr(),
                delta_stride,
                o.ptr(),
                DevicePtr::NULL,
                0,
            )
            .unwrap();
    }
    let fused = gpu.empty(act::Layout::of((n * vd) as u64).bytes);
    unsafe {
        gpu.layers
            .gated_norm_quant(
                stream,
                OutputGate::Silu,
                o.ptr(),
                z.ptr(),
                bw.ssm_norm.ptr(),
                fused.ptr(),
                (n * nv) as u32,
                r.head_v_dim as u32,
                c.rms_eps,
                None,
            )
            .unwrap();
    }
    let act = chain.adopt_fused(fused, vd as u32, n32);
    let mixed = chain.product(&bw.out, &act);
    let x1 = add_residual(gpu, x, mixed, (n * d) as u32);

    // Feed-forward part.
    let xn2 = gpu.empty((n * d * 4) as u64);
    unsafe {
        gpu.kernels
            .rms_norm_f32(stream, x1.ptr(), bw.post_norm.ptr(), xn2.ptr(), d as u32, n32, c.rms_eps)
            .unwrap();
    }
    let act = chain.prepare(xn2.ptr(), d as u32, n32);
    let gate = chain.product(&bw.gate, &act);
    let up = chain.product(&bw.up, &act);
    let fused = gpu.empty(act::Layout::of((n * c.n_ff) as u64).bytes);
    unsafe {
        gpu.layers
            .swiglu_quant(stream, gate.ptr(), up.ptr(), fused.ptr(), (n * c.n_ff) as u32)
            .unwrap();
    }
    let act = chain.adopt_fused(fused, c.n_ff as u32, n32);
    let down = chain.product(&bw.down, &act);
    let out = add_residual(gpu, &x1, down, (n * d) as u32);

    // The commit of all rows (deferred form), from what the window kept.
    record.set_accepted(0, n as u32).unwrap();
    let step = gpu.bytes(record.as_bytes());
    unsafe {
        gpu.layers
            .commit(
                stream,
                step.ptr(),
                dims,
                shape,
                format,
                qkv.ptr(),
                kv.ptr(),
                alpha.ptr(),
                beta_in.ptr(),
                bw.dt_bias.ptr(),
                bw.ssm_a.ptr(),
                conv_state.ptr(),
                conv_stride,
                delta_state.ptr(),
                delta_stride,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    out
}

#[test]
fn a_recurrent_block_of_the_synthetic_model_matches_the_reference() {
    let Some(gpus) = gpus() else { return };
    let path = crate::common::synthetic_qwen35_path();
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let ids: Vec<u32> = crate::common::synthetic_prompt(120, c.n_vocab, 7);
    let history = 40usize;
    let mut state = SequenceState::new(&c);
    reference.forward(&mut state, &ids[..history], LogitRows::None).unwrap();
    // Window sizes: one row (decode kernels), eight (their limit), 21 (odd, tensor-core path).
    // Vulkan's tensor-core kernels step through a row in 64 values and whole blocks, which every
    // matrix of the model allows.
    let layers: Vec<usize> = (0..c.n_layer).filter(|l| !c.is_attention(*l)).collect();
    for device in gpus {
        let gpu = Gpu::new(device);
        for &n in &[1usize, 8, 21] {
            let tokens = &ids[history..history + n];
            let window = reference.window(&state, tokens, LogitRows::None).unwrap();
            let mut committed = state.clone();
            reference.commit(&mut committed, &window, n).unwrap();
            for mode in [Mode::Fast, Mode::Exact] {
                let chain = Chain::new(&gpu, mode);
                if !chain.available() {
                    eprintln!(
                        "{}: {mode:?} skipped, the device has no tile kernels",
                        device.info().name
                    );
                    continue;
                }
                let (mut worst_out, mut worst_conv, mut worst_delta) = (0.0f64, 0.0f64, 0.0f64);
                for &layer in &layers {
                    // The block is fed with the hidden state the reference gave it.
                    let x_in: Vec<f32> = if layer == 0 {
                        (0..n)
                            .flat_map(|i| {
                                let mut row = vec![0.0f32; c.n_embd];
                                w.token_embd.decode_row(tokens[i] as usize, &mut row);
                                row
                            })
                            .collect()
                    } else {
                        window.hidden[layer - 1].clone()
                    };
                    let want = reference.block(layer, &state, &x_in);
                    let bw = block_weights(&gpu, &w, layer);
                    let (conv_b, delta_b) = (
                        gpu.floats(state.conv(layer).unwrap()),
                        gpu.floats(state.delta(layer).unwrap()),
                    );
                    let x_b = gpu.floats(&x_in);
                    let out =
                        run_block(&chain, &c, &bw, &x_b, n, &conv_b, &delta_b, StateFormat::F32);
                    let got = gpu.read(&out, n * c.n_embd);
                    let delta = |v: &[f32]| -> Vec<f32> {
                        v.iter().zip(&x_in).map(|(a, b)| a - b).collect()
                    };
                    let e_out = rel_l2(&delta(&got), &delta(&want));
                    let e_conv = rel_max(
                        &gpu.read(&conv_b, state.conv(layer).unwrap().len()),
                        committed.conv(layer).unwrap(),
                    );
                    let e_delta = rel_max(
                        &gpu.read(&delta_b, state.delta(layer).unwrap().len()),
                        committed.delta(layer).unwrap(),
                    );
                    worst_out = worst_out.max(e_out);
                    worst_conv = worst_conv.max(e_conv);
                    worst_delta = worst_delta.max(e_delta);
                    eprintln!(
                        "block {layer:2} n={n:2} {mode:?}: output {e_out:.2e}, conv window {e_conv:.1e}, matrices {e_delta:.1e}"
                    );
                }
                let name = device.info().name.clone();
                report(&format!("{name} block n={n} {mode:?} out_rel_l2_worst"), worst_out);
                report(
                    &format!("{name} block n={n} {mode:?} conv_state_rel_max_worst"),
                    worst_conv,
                );
                report(
                    &format!("{name} block n={n} {mode:?} delta_state_rel_max_worst"),
                    worst_delta,
                );
                let limit = match mode {
                    Mode::Fast => 5e-2,
                    Mode::Exact => 5e-3,
                };
                assert!(worst_out < limit, "{mode:?} n={n}: block output {worst_out}");
                // Measured on the synthetic model on the 4070 and the 3060: the worst state
                // error is 2.0e-3 (Exact, 8 rows) and 1.3e-2 (Fast, 21 rows).
                let state_limit = match mode {
                    Mode::Fast => 2e-2,
                    Mode::Exact => 5e-3,
                };
                assert!(
                    worst_conv < state_limit && worst_delta < state_limit,
                    "{mode:?} n={n}: state {worst_conv} {worst_delta}"
                );
            }
        }
    }
}
