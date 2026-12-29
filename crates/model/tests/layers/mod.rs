//! The tests of the layer kernels that `tests/layers_gpu.rs` (`ares-cuda`) and
//! `tests/layers_vulkan.rs` (`ares-vulkan`) share: the same inputs, the same
//! references and the same limits, run on the backend the including file names
//! `backend`. What a backend does its own way (opening its devices, the stream
//! and kernels of a [`Gpu`], an embedding gather, the matrix products of a
//! [`Chain`], a residual add, how its delta rule rounds an f16 state) is in the
//! including file.

use ares_core::{Activation, GgmlType};
use ares_gguf::Gguf;
use ares_model::nemochonk::reference::pieces::{
    delta_product, rms_norm, stream_read, stream_write,
};
use ares_model::qwen35::reference::pieces::{conv_silu, l2_norm, sigmoid, softplus};
use ares_model::qwen35::weights::{Matrix, Mixer};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, StateStorage, Weights};
use ares_quant::act;

use super::backend::{
    CommitSet, DeviceBuffer, DevicePtr, GatedNorm, LayerKernels, OutputGate, RecurrentShape,
    Segment, StateFormat, StepRecord, StreamRead,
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
    kv: Vec<f32>, // [row][kv_dim]: k^ of every update, then v of every update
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
    let (dk, nv) = (sh.head_dim as usize, sh.n_v_heads as usize);
    let (kd, vd, cd, kk) = (
        sh.key_dim() as usize,
        sh.value_dim() as usize,
        sh.conv_dim() as usize,
        sh.conv_kernel as usize - 1,
    );
    let (normed, kvd, nb) = (sh.norm_dim() as usize, sh.kv_dim() as usize, sh.beta_dim() as usize);
    let mixed = conv_silu(&p.taps, kk, &seq.window, qkv, cd, n);
    let mut q = vec![0.0f32; n * kd];
    let mut kv = vec![0.0f32; n * kvd];
    for t in 0..n {
        let row = &mixed[t * cd..(t + 1) * cd];
        let (q, kv) = (&mut q[t * kd..][..kd], &mut kv[t * kvd..][..kvd]);
        for (from, to) in row[..kd].chunks_exact(dk).zip(q.chunks_exact_mut(dk)) {
            l2_norm(from, 1e-6, to);
        }
        for (from, to) in row[kd..normed].chunks_exact(dk).zip(kv.chunks_exact_mut(dk)) {
            l2_norm(from, 1e-6, to);
        }
        kv[normed - kd..].copy_from_slice(&row[normed..]);
    }
    let mut g = vec![0.0f32; n * nv];
    for t in 0..n {
        for h in 0..nv {
            g[t * nv + h] = (softplus(f64::from(alpha[t * nv + h]) + f64::from(p.dt_bias[h]))
                * f64::from(p.ssm_a[h])) as f32;
        }
    }
    let beta = beta_in[..n * nb].iter().map(|v| sigmoid(f64::from(*v)) as f32).collect();
    let mut w = RefWindow { q, kv, g, beta, out: vec![0.0f32; n * vd] };
    let mut out = vec![0.0f32; n * vd];
    let mut final_s = seq.s.clone(); // advanced in place by the window; only the outputs are kept
    let dv = sh.head_v_dim as usize;
    for h in 0..nv {
        let s = &mut final_s[h * dv * dk..(h + 1) * dv * dk];
        for t in 0..n {
            ref_row(sh, &w, t, h, s, Some(&mut out[t * vd + h * dv..][..dv]));
            // The matrix as the state holds it between two rows.
            if ROUNDED_EVERY_ROW {
                storage.round(s, dv, dk);
            }
        }
    }
    w.out = out;
    w
}

/// Row `t` of a window for value head `h` on its matrix `s`, all updates of it.
fn ref_row(
    sh: &RecurrentShape,
    w: &RefWindow,
    t: usize,
    h: usize,
    s: &mut [f32],
    out: Option<&mut [f32]>,
) {
    let (dk, dv, nv, nk) = (
        sh.head_dim as usize,
        sh.head_v_dim as usize,
        sh.n_v_heads as usize,
        sh.n_k_heads as usize,
    );
    let (kd, vd, keys) =
        (sh.key_dim() as usize, sh.value_dim() as usize, (sh.norm_dim() - sh.key_dim()) as usize);
    let kv = &w.kv[t * sh.kv_dim() as usize..][..sh.kv_dim() as usize];
    let kh = h % nk;
    let updates: Vec<(&[f32], &[f32], f32)> = (0..sh.updates as usize)
        .map(|u| {
            (
                &kv[u * kd + kh * dk..][..dk],
                &kv[keys + u * vd + h * dv..][..dv],
                w.beta[t * sh.beta_dim() as usize + u * nv + h],
            )
        })
        .collect();
    delta_product(s, &w.q[t * kd + kh * dk..][..dk], &updates, w.g[t * nv + h], out);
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
    let (dk, dv) = (sh.head_dim as usize, sh.head_v_dim as usize);
    let (cd, kk) = (sh.conv_dim() as usize, sh.conv_kernel as usize - 1);
    let old = seq.window.clone();
    for c in 0..cd {
        for i in 0..kk {
            let at = accepted + i;
            seq.window[c * kk + i] =
                if at < kk { old[c * kk + at] } else { qkv[(at - kk) * cd + c] };
        }
    }
    for (h, s) in seq.s.chunks_exact_mut(dv * dk).enumerate() {
        for t in 0..accepted {
            ref_row(sh, w, t, h, s, None);
            if ROUNDED_EVERY_ROW {
                storage.round(s, dv, dk);
            }
        }
    }
    if !ROUNDED_EVERY_ROW && accepted > 0 {
        storage.round(&mut seq.s, dv, dk);
    }
}

/// The delta rule of the Qwen models, and the delta product of Mistral 5 Nano in kind: three
/// updates a row, values half as wide as keys, two value heads a key head, which it has not.
const KINDS: [(&str, RecurrentShape); 2] = [
    ("rule", RecurrentShape::delta_rule(2, 4, 128, 4)),
    (
        "product",
        RecurrentShape {
            n_k_heads: 2,
            n_v_heads: 4,
            head_dim: 128,
            head_v_dim: 64,
            updates: 3,
            conv_kernel: 4,
        },
    ),
];

/// The raw projections `qkv` of `n` rows as three products leave them, the queries, the keys and
/// the values, each with room for `rows` rows. What nothing wrote is a NaN.
fn three_products(shape: &RecurrentShape, qkv: &[f32], n: usize, rows: usize) -> Vec<f32> {
    let [kd, normed, cd] =
        [shape.key_dim(), shape.norm_dim(), shape.conv_dim()].map(|v| v as usize);
    let mut out = vec![f32::NAN; rows * cd];
    for part in [0..kd, kd..normed, normed..cd] {
        for (t, row) in qkv.chunks_exact(cd).take(n).enumerate() {
            out[part.start * rows + t * part.len()..][..part.len()]
                .copy_from_slice(&row[part.clone()]);
        }
    }
    out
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
    shape: RecurrentShape,
    variant: &str,
    layers: &LayerKernels,
    gpu: &Gpu,
) -> (f64, f64, f64) {
    let storage = match format {
        StateFormat::F32 => StateStorage::F32,
        StateFormat::F16 => StateStorage::F16,
    };
    let nv = 4usize;
    let (kd, vd, cd, kk) =
        (shape.key_dim() as usize, shape.value_dim() as usize, shape.conv_dim() as usize, 3usize);
    let (kvd, nb) = (shape.kv_dim() as usize, shape.beta_dim() as usize);
    // A delta product's queries, keys and values are three products, each into rows of its own.
    let apart = |rows: usize| (shape.updates > 1).then_some(rows as u32 + 3);
    let mut rng = Rng(0xDE17A + variant.len() as u64);
    let mut p = Params {
        shape,
        taps: rng.floats(cd * 4, 0.6),
        dt_bias: rng.floats(nv, 1.0),
        ssm_a: rng.floats(nv, 1.5).iter().map(|v| -v.exp()).collect(),
    };
    if shape.updates > 1 {
        // The largest factor of the published file: this head forgets its state at every row, by
        // an exponent in the thousands.
        p.ssm_a[nv - 1] = -2550.0;
    }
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
    let chunked_from = if shape.updates == 1 { chunked_from(gpu) } else { u32::MAX };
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
        let beta_in = rng.floats(n * nb, 2.0);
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
                    &beta_in[r0 * nb..(r0 + s.rows) * nb],
                    s.rows,
                    storage,
                )
            })
            .collect();

        // The kernels.
        let apart = apart(n);
        let raw = match apart {
            None => gpu.floats(&qkv),
            Some(rows) => gpu.floats(&three_products(&shape, &qkv, n, rows as usize)),
        };
        let (alpha_b, beta_b) = (gpu.floats(&alpha), gpu.floats(&beta_in));
        let q_b = gpu.empty((n * kd * 4) as u64);
        let kv_b = gpu.empty((n * kvd * 4) as u64);
        let out_b = gpu.empty((n * vd * 4) as u64);
        unsafe {
            layers
                .conv_window(
                    &gpu.stream,
                    step_buf.ptr(),
                    dims,
                    shape,
                    Some(1e-6),
                    (raw.ptr(), apart),
                    taps_b.ptr(),
                    conv_b.ptr(),
                    conv_stride as u64,
                    q_b.ptr(),
                    kv_b.ptr(),
                )
                .unwrap();
        }
        // Read before the delta rule: its chunks keep their products in place of q and k.
        let (got_q, got_kv) = (gpu.read(&q_b, n * kd), gpu.read(&kv_b, n * kvd));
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
                    (raw.ptr(), apart),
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
            let e_kv = rel_max(&got_kv[r0 * kvd..(r0 + s.rows) * kvd], &w.kv);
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
                    (raw.ptr(), apart),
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

/// Every kind of delta rule on every variant of its kernels ([`delta_shapes`]).
fn kinds(gpu: &Gpu, format: StateFormat) -> Vec<(String, RecurrentShape, LayerKernels)> {
    let mut all = Vec::new();
    for (kind, shape) in KINDS {
        // The kernels of the product are built in one variant.
        let variants = if shape.updates > 1 { 1 } else { usize::MAX };
        for (variant, layers) in delta_shapes(gpu, format).into_iter().take(variants) {
            all.push((format!("{kind} {variant}"), shape, layers));
        }
    }
    all
}

#[test]
fn recurrent_protocol_f32_matches_the_reference_for_every_shape() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        for (variant, shape, layers) in kinds(&gpu, StateFormat::F32) {
            let variant = variant.as_str();
            let (out, conv, state) =
                recurrent_protocol(StateFormat::F32, shape, variant, &layers, &gpu);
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
        for (variant, shape, layers) in kinds(&gpu, StateFormat::F16) {
            let variant = variant.as_str();
            let (out, conv, state) =
                recurrent_protocol(StateFormat::F16, shape, variant, &layers, &gpu);
            report(&format!("{} f16 {variant} delta_out_rel_max", device.info().name), out);
            report(&format!("{} f16 {variant} state_rel_max", device.info().name), state);
            let _ = conv;
        }
    }
}

/// The state and the outputs of a recurrent block over steps of one sequence, on the device: every
/// step a window of rows, the first of them accepted.
struct Walk<'a> {
    gpu: &'a Gpu,
    layers: &'a LayerKernels,
    shape: RecurrentShape,
    format: StateFormat,
    /// Taps, decay bias and factor.
    weights: [DeviceBuffer; 3],
    conv: DeviceBuffer,
    delta: DeviceBuffer,
}

/// The rows of a text as a recurrent block gets them: the projections, the decay's input and beta's.
struct Rows {
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

impl Walk<'_> {
    fn start<'a>(
        gpu: &'a Gpu,
        layers: &'a LayerKernels,
        shape: RecurrentShape,
        format: StateFormat,
        weights: &[Vec<f32>; 3],
    ) -> Walk<'a> {
        let zeros = |bytes: u64| gpu.bytes(&vec![0u8; bytes as usize]);
        Walk {
            gpu,
            layers,
            shape,
            format,
            weights: weights.each_ref().map(|w| gpu.floats(w)),
            conv: zeros(shape.conv_state_len() * 4),
            delta: zeros(shape.delta_state_len() * format.bytes()),
        }
    }

    /// Rows `at` of the text as one segment, the first `accepted` of them kept; `direct`: all are
    /// certain. Returns the bits of the outputs.
    fn step(
        &self,
        text: &Rows,
        at: std::ops::Range<usize>,
        direct: bool,
        accepted: usize,
    ) -> Vec<u32> {
        let (gpu, shape, n) = (self.gpu, self.shape, at.len());
        let (cd, nv, nb) =
            (shape.conv_dim() as usize, shape.n_v_heads as usize, shape.beta_dim() as usize);
        let segments = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct }];
        let mut record = StepRecord::new(&segments, &vec![0; n], None, &[]).unwrap();
        let (dims, step) = (record.dims(), gpu.bytes(record.as_bytes()));
        let qkv = &text.qkv[at.start * cd..at.end * cd];
        let apart = (shape.updates > 1).then_some(n as u32 + 1);
        let raw = match apart {
            None => gpu.floats(qkv),
            Some(rows) => gpu.floats(&three_products(&shape, qkv, n, rows as usize)),
        };
        let raw_at = (raw.ptr(), apart);
        let alpha = gpu.floats(&text.alpha[at.start * nv..at.end * nv]);
        let beta = gpu.floats(&text.beta[at.start * nb..at.end * nb]);
        let q = gpu.empty(n as u64 * u64::from(shape.key_dim()) * 4);
        let kv = gpu.empty(n as u64 * u64::from(shape.kv_dim()) * 4);
        let out = gpu.empty(n as u64 * u64::from(shape.value_dim()) * 4);
        let [taps, dt, a] = self.weights.each_ref().map(DeviceBuffer::ptr);
        let (conv, delta) = (self.conv.ptr(), self.delta.ptr());
        let strides = (shape.conv_state_len(), shape.delta_state_len());
        let stream = &gpu.stream;
        // SAFETY: the buffers hold the step's rows and one slot of state.
        unsafe {
            let (k, step) = (self.layers, step.ptr());
            k.conv_window(
                stream,
                step,
                dims,
                shape,
                Some(1e-6),
                raw_at,
                taps,
                conv,
                strides.0,
                q.ptr(),
                kv.ptr(),
            )
            .unwrap();
            k.delta_window(
                stream,
                step,
                dims,
                shape,
                self.format,
                q.ptr(),
                kv.ptr(),
                alpha.ptr(),
                beta.ptr(),
                dt,
                a,
                delta,
                strides.1,
                out.ptr(),
                DevicePtr::NULL,
                0,
            )
            .unwrap();
            k.conv_commit(stream, step, dims, shape, CommitSet::Direct, raw_at, conv, strides.0)
                .unwrap();
        }
        let outputs = gpu.read(&out, n * shape.value_dim() as usize);
        if !direct {
            record.set_accepted(0, accepted as u32).unwrap();
            let step = gpu.bytes(record.as_bytes());
            // SAFETY: as above; the window's inputs are untouched.
            unsafe {
                self.layers
                    .commit(
                        stream,
                        step.ptr(),
                        dims,
                        shape,
                        self.format,
                        raw_at,
                        kv.ptr(),
                        alpha.ptr(),
                        beta.ptr(),
                        dt,
                        a,
                        conv,
                        strides.0,
                        delta,
                        strides.1,
                    )
                    .unwrap();
            }
        }
        outputs.iter().map(|v| v.to_bits()).collect()
    }

    /// The bytes of the convolution's window and of the matrices.
    fn state(&self) -> [Vec<u32>; 2] {
        let words = |b: &DeviceBuffer, bytes: u64| {
            self.gpu.read(b, (bytes / 4) as usize).iter().map(|v| v.to_bits()).collect()
        };
        [
            words(&self.conv, self.shape.conv_state_len() * 4),
            words(&self.delta, self.shape.delta_state_len() * self.format.bytes()),
        ]
    }
}

/// The rows of a window have the bits of the rows run one by one, and so has the state behind the
/// accepted ones; a window of which nothing is accepted leaves the state as it was, and any cut of a
/// prompt gives the bits of the whole (where no chunks take it, which round in another order).
#[test]
fn any_cut_of_the_rows_of_a_recurrent_block_gives_the_same_bits() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        for format in [StateFormat::F32, StateFormat::F16] {
            for (what, shape, layers) in kinds(&gpu, format) {
                let mut rng = Rng(0xB17);
                let n = 60;
                let (cd, nv) = (shape.conv_dim() as usize, shape.n_v_heads as usize);
                let mut factors: Vec<f32> =
                    rng.floats(nv, 1.0).iter().map(|v| -v.exp() / 8.0).collect();
                factors[nv - 1] = -2550.0;
                let weights = [rng.floats(cd * 4, 0.6), rng.floats(nv, 1.0), factors];
                let text = Rows {
                    qkv: rng.floats(n * cd, 1.5),
                    alpha: rng.floats(n * nv, 2.0),
                    beta: rng.floats(n * shape.beta_dim() as usize, 2.0),
                };
                let start = || Walk::start(&gpu, &layers, shape, format, &weights);
                let vd = shape.value_dim() as usize;
                // One by one: the outputs, and the state behind every row.
                let alone = start();
                let mut states = vec![alone.state()];
                let mut outputs = Vec::new();
                for t in 0..n {
                    outputs.extend(alone.step(&text, t..t + 1, true, 1));
                    states.push(alone.state());
                }
                let cuts: [&[usize]; 4] = [&[60], &[1, 59], &[17, 3, 40], &[8, 16, 9, 27]];
                for cut in cuts {
                    let walk = start();
                    let (mut at, mut got) = (0, Vec::new());
                    for rows in cut {
                        got.extend(walk.step(&text, at..at + rows, true, *rows));
                        at += rows;
                        assert!(walk.state() == states[at], "{what} {format:?}: {cut:?} at {at}");
                    }
                    assert!(got == outputs, "{what} {format:?}: the outputs of {cut:?}");
                }
                // Windows of several rows, of which some are taken: the rows behind the last taken
                // one are drafts that were wrong, and come again.
                let walk = start();
                let mut at = 0;
                for (rows, taken) in
                    [(8, 3), (4, 0), (8, 8), (1, 1), (5, 2), (20, 19), (8, 0), (3, 3)]
                {
                    let got = walk.step(&text, at..at + rows, false, taken);
                    assert!(
                        got == outputs[at * vd..(at + rows) * vd],
                        "{what} {format:?}: a window of {rows} rows at {at}"
                    );
                    at += taken;
                    assert!(
                        walk.state() == states[at],
                        "{what} {format:?}: the state behind {taken} of {rows} rows, at {at}"
                    );
                }
            }
        }
    }
}

/// The path from the root of a tree to `node`, root first.
fn tree_path(parents: &[i32], node: usize) -> Vec<usize> {
    let mut path = vec![node];
    loop {
        let last = *path.last().unwrap();
        let parent = parents[last];
        if parent < 0 {
            break;
        }
        path.push(parent as usize);
    }
    path.reverse();
    path
}

/// A draft tree of more than eight rows with a saved and restored branch, over three matrices:
/// every node through the delta rule along its path, then a commit of a path that is not the
/// first rows. Both kinds, both state formats, and both backends include this file.
#[test]
fn a_draft_tree_matches_the_reference_on_every_path_and_commits_later_rows() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        for format in [StateFormat::F32, StateFormat::F16] {
            for (variant, shape, layers) in kinds(&gpu, format) {
                let what = format!("{} {variant} {format:?}", device.info().name);
                let storage = match format {
                    StateFormat::F32 => StateStorage::F32,
                    StateFormat::F16 => StateStorage::F16,
                };
                let (kd, vd, cd, kk) = (
                    shape.key_dim() as usize,
                    shape.value_dim() as usize,
                    shape.conv_dim() as usize,
                    shape.conv_kernel as usize - 1,
                );
                let (kvd, nb, nv) =
                    (shape.kv_dim() as usize, shape.beta_dim() as usize, shape.n_v_heads as usize);
                let mut rng = Rng(0x7EE5_0000 + variant.len() as u64 + shape.updates as u64);
                let mut p = Params {
                    shape,
                    taps: rng.floats(cd * shape.conv_kernel as usize, 0.6),
                    dt_bias: rng.floats(nv, 1.0),
                    ssm_a: rng.floats(nv, 1.5).iter().map(|v| -v.exp()).collect(),
                };
                if shape.updates > 1 {
                    p.ssm_a[nv - 1] = -2550.0;
                }
                let round_state = |v: f32| match format {
                    StateFormat::F32 => v,
                    StateFormat::F16 => ares_quant::f16_to_f32(ares_quant::f32_to_f16(v)),
                };
                let conv_len = shape.conv_state_len() as usize;
                let delta_len = shape.delta_state_len() as usize;
                let window0 = rng.floats(cd * kk, 1.0);
                let s0: Vec<f32> =
                    rng.floats(delta_len, 0.3).into_iter().map(round_state).collect();
                // One slot, with padding behind it that no kernel may write.
                let (conv_stride, delta_stride) = (conv_len + 64, delta_len + 64);
                let mut conv0 = vec![0.0f32; conv_stride];
                conv0[..conv_len].copy_from_slice(&window0);
                let mut delta0 = vec![0.0f32; delta_stride];
                delta0[..delta_len].copy_from_slice(&s0);
                let conv_b = gpu.floats(&conv0);
                let delta_b = match format {
                    StateFormat::F32 => gpu.floats(&delta0),
                    StateFormat::F16 => gpu.bytes(
                        &delta0
                            .iter()
                            .flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes())
                            .collect::<Vec<u8>>(),
                    ),
                };
                let (taps_b, dt_b, a_b) =
                    (gpu.floats(&p.taps), gpu.floats(&p.dt_bias), gpu.floats(&p.ssm_a));

                // Eleven rows: the root, its two branches A and B, two levels beneath them.
                // The traversal saves the state at branching rows and restores it at later branches.
                let parents = [-1i32, 0, 0, 1, 1, 3, 3, 4, 2, 2, 4];
                let steps = [
                    0x0100_0000u32,
                    0x0200_0001,
                    0x0300_0003,
                    0x5,
                    0x0003_0006,
                    0x0202_0004,
                    0x7,
                    0x0002_000a,
                    0x0101_0002,
                    0x8,
                    0x0001_0009,
                ];
                assert!(steps.iter().any(|w| (w >> 16) & 0xff != 0));
                assert!(steps.iter().any(|w| (w >> 24) & 0xff != 0));
                let n = parents.len();
                let tokens = vec![0u32; n];
                let segments =
                    [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: false }];
                let mut record =
                    StepRecord::new_with_trees(&segments, &tokens, None, &[], &[true]).unwrap();
                record.mark_tree(0).unwrap();
                record.set_tree_arrays(&parents, &steps);
                let dims = record.dims();
                let step = gpu.bytes(record.as_bytes());
                let qkv = rng.floats(n * cd, 1.5);
                let alpha = rng.floats(n * nv, 2.0);
                let beta_in = rng.floats(n * nb, 2.0);
                let apart_rows = n as u32 + 3;
                let apart = Some(apart_rows);
                let raw = gpu.floats(&three_products(&shape, &qkv, n, apart_rows as usize));
                let (alpha_b, beta_b) = (gpu.floats(&alpha), gpu.floats(&beta_in));
                let q_b = gpu.empty((n * kd * 4) as u64);
                let kv_b = gpu.empty((n * kvd * 4) as u64);
                let out_b = gpu.empty((n * vd * 4) as u64);
                let slots =
                    steps.iter().map(|w| ((w >> 16) & 0xff).max((w >> 24) & 0xff)).max().unwrap()
                        as usize;
                let scratch = gpu.bytes(&vec![0u8; slots * delta_len * format.bytes() as usize]);
                // SAFETY: the buffers hold the rows and the state of the tree.
                unsafe {
                    layers
                        .conv_window(
                            &gpu.stream,
                            step.ptr(),
                            dims,
                            shape,
                            Some(1e-6),
                            (raw.ptr(), apart),
                            taps_b.ptr(),
                            conv_b.ptr(),
                            conv_stride as u64,
                            q_b.ptr(),
                            kv_b.ptr(),
                        )
                        .unwrap();
                    layers
                        .delta_window(
                            &gpu.stream,
                            step.ptr(),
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
                            scratch.ptr(),
                            delta_len as u64,
                        )
                        .unwrap();
                }
                let (got_q, got_kv, got_out) =
                    (gpu.read(&q_b, n * kd), gpu.read(&kv_b, n * kvd), gpu.read(&out_b, n * vd));
                // A tree window writes no state.
                assert!(
                    gpu.read(&conv_b, conv_stride) == conv0,
                    "{what}: the tree window wrote the convolution state"
                );
                let got_delta = match format {
                    StateFormat::F32 => gpu.read(&delta_b, delta_stride),
                    StateFormat::F16 => gpu.read_f16(&delta_b, delta_stride),
                };
                assert!(got_delta == delta0, "{what}: the tree window wrote the matrices");
                let (mut worst_qkv, mut worst_out) = (0.0f64, 0.0f64);
                let limit = if format == StateFormat::F32 { 5e-5 } else { F16_OUTPUT_LIMIT };
                for node in 0..n {
                    let path = tree_path(&parents, node);
                    let path_qkv: Vec<f32> = path
                        .iter()
                        .flat_map(|&r| qkv[r * cd..(r + 1) * cd].iter().copied())
                        .collect();
                    let path_alpha: Vec<f32> = path
                        .iter()
                        .flat_map(|&r| alpha[r * nv..(r + 1) * nv].iter().copied())
                        .collect();
                    let path_beta: Vec<f32> = path
                        .iter()
                        .flat_map(|&r| beta_in[r * nb..(r + 1) * nb].iter().copied())
                        .collect();
                    let seq = HostSeq { window: window0.clone(), s: s0.clone() };
                    let w = ref_window(
                        &p,
                        &seq,
                        &path_qkv,
                        &path_alpha,
                        &path_beta,
                        path.len(),
                        storage,
                    );
                    let last = path.len() - 1;
                    let e_q = rel_max(
                        &got_q[node * kd..(node + 1) * kd],
                        &w.q[last * kd..(last + 1) * kd],
                    );
                    let e_kv = rel_max(
                        &got_kv[node * kvd..(node + 1) * kvd],
                        &w.kv[last * kvd..(last + 1) * kvd],
                    );
                    let e_out = rel_max(
                        &got_out[node * vd..(node + 1) * vd],
                        &w.out[last * vd..(last + 1) * vd],
                    );
                    assert!(
                        e_q < 2e-6 && e_kv < 2e-6,
                        "{what}: node {node} conv q {e_q} kv {e_kv}"
                    );
                    assert!(e_out < limit, "{what}: node {node} delta output {e_out}");
                    worst_qkv = worst_qkv.max(e_q.max(e_kv));
                    worst_out = worst_out.max(e_out);
                }
                // Commit a path that is not the first rows: root -> A -> A2 -> A2's child 10.
                let path = [0u32, 1, 4, 10];
                record.mark_commit(0).unwrap();
                record.set_accepted(0, path.len() as u32).unwrap();
                record.set_commit_path(0, &path).unwrap();
                let commit_step = gpu.bytes(record.as_bytes());
                // SAFETY: the kept buffers still hold the window's rows; one slot of state is there.
                unsafe {
                    layers
                        .commit(
                            &gpu.stream,
                            commit_step.ptr(),
                            dims,
                            shape,
                            format,
                            (raw.ptr(), apart),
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
                let path_qkv: Vec<f32> = path
                    .iter()
                    .flat_map(|&r| qkv[r as usize * cd..(r as usize + 1) * cd].iter().copied())
                    .collect();
                let path_alpha: Vec<f32> = path
                    .iter()
                    .flat_map(|&r| alpha[r as usize * nv..(r as usize + 1) * nv].iter().copied())
                    .collect();
                let path_beta: Vec<f32> = path
                    .iter()
                    .flat_map(|&r| beta_in[r as usize * nb..(r as usize + 1) * nb].iter().copied())
                    .collect();
                let mut after = HostSeq { window: window0, s: s0 };
                let w =
                    ref_window(&p, &after, &path_qkv, &path_alpha, &path_beta, path.len(), storage);
                ref_commit(&p, &mut after, &w, &path_qkv, path.len(), storage);
                let got_conv = gpu.read(&conv_b, conv_stride);
                let got_delta = match format {
                    StateFormat::F32 => gpu.read(&delta_b, delta_stride),
                    StateFormat::F16 => gpu.read_f16(&delta_b, delta_stride),
                };
                let e_conv = rel_max(&got_conv[..conv_len], &after.window);
                let e_state = rel_max(&got_delta[..delta_len], &after.s);
                let limit_state = if format == StateFormat::F32 { 2e-5 } else { 2e-3 };
                assert!(e_conv < 1e-6, "{what}: committed convolution window {e_conv}");
                assert!(e_state < limit_state, "{what}: committed matrices {e_state}");
                assert!(
                    got_conv[conv_len..].iter().all(|v| *v == 0.0),
                    "{what}: wrote past the slot"
                );
                assert!(
                    got_delta[delta_len..].iter().all(|v| *v == 0.0),
                    "{what}: wrote past the slot"
                );
                report(&format!("{what} tree conv_rel_max"), worst_qkv);
                report(&format!("{what} tree out_rel_max"), worst_out);
                report(&format!("{what} tree committed_state_rel_max"), e_state);
            }
        }
    }
}

/// The write of a half into streams that constants mix, and up to two reads behind it, against the
/// reference: the streams, the reads' values and their codes; and each row by itself gives the bits
/// it has beside others.
#[test]
fn a_step_of_streams_mixed_by_constants_matches_the_reference() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x57E9);
        for (hc, n, rows) in
            [(3usize, 3072usize, 1usize), (3, 256, 8), (2, 4128, 3), (4, 32, 70), (3, 8192, 1)]
        {
            let h = rng.floats(rows * hc * n, 1.0);
            let u = rng.floats(rows * n, 3.0);
            let keep: Vec<f32> = (0..hc).map(|_| 0.9 + 0.07 * rng.unit().abs()).collect();
            let write: Vec<f32> = (0..hc).map(|_| 2.0 * rng.unit().abs()).collect();
            // The second read is so small that the epsilon decides its norm.
            let read = [rng.floats(hc, 1.0), rng.floats(hc, 2e-3)];
            let norm = [rng.floats(n, 1.0), rng.floats(n, 1.0)];
            let by = gpu.floats(&[keep.as_slice(), &write].concat());
            let u_b = gpu.floats(&u);
            let (read_b, norm_b) =
                (read.each_ref().map(|r| gpu.floats(r)), norm.each_ref().map(|w| gpu.floats(w)));
            // Runs rows `at` in one launch: the streams and the values of each read.
            let run = |at: std::ops::Range<usize>, writes: bool, reads: usize| {
                let count = at.len();
                let streams = gpu.floats(&h[at.start * hc * n..at.end * hc * n]);
                let layout = act::Layout::of((count * n) as u64);
                let acts = [0; 2].map(|_| gpu.empty(layout.bytes));
                let of = |j: usize| StreamRead {
                    read: read_b[j].ptr(),
                    norm: norm_b[j].ptr(),
                    act: acts[j].ptr(),
                };
                let update = u_b.ptr().offset((at.start * n * 4) as u64);
                // SAFETY: the buffers hold the rows.
                unsafe {
                    gpu.layers
                        .stream_step(
                            &gpu.stream,
                            streams.ptr(),
                            writes.then_some((update, by.ptr())),
                            &[of(0), of(1)][..reads],
                            count as u32,
                            (hc as u32, n as u32),
                            1e-5,
                        )
                        .unwrap();
                }
                let all = (layout.bytes / 4) as usize;
                let values = (layout.values_at / 4) as usize;
                let got: Vec<(Vec<f32>, Vec<f32>)> = acts[..reads]
                    .iter()
                    .map(|act| {
                        let act = gpu.read(act, all);
                        (act[..values].to_vec(), act[values..][..count * n].to_vec())
                    })
                    .collect();
                (gpu.read(&streams, count * hc * n), got)
            };
            let what = format!("{} {hc} x {n}, {rows} rows", device.info().name);
            for (writes, reads) in [(true, 2), (true, 1), (true, 0), (false, 2)] {
                let (streams, got) = run(0..rows, writes, reads);
                let mut want = h.clone();
                if writes {
                    for (h, u) in want.chunks_exact_mut(hc * n).zip(u.chunks_exact(n)) {
                        stream_write(h, &keep, &write, u);
                    }
                }
                let off = rel_max(&streams, &want);
                assert!(off < 2e-7, "{what}: the streams are {off:.1e} off");
                for (j, (codes, values)) in got.iter().enumerate() {
                    let mut wanted = Vec::new();
                    for h in want.chunks_exact(hc * n) {
                        let (mut sum, mut y) = (vec![0.0f32; n], vec![0.0f32; n]);
                        stream_read(h, &read[j], &mut sum);
                        rms_norm(&sum, &norm[j], 1e-5, &mut y);
                        wanted.extend(y);
                    }
                    let off = rel_max(values, &wanted);
                    assert!(off < 1e-6, "{what}: read {j} of {reads} is {off:.1e} off");
                    // The codes are those of the quantizing kernel for the same values, which takes
                    // the rows of a decode step.
                    if rows > 8 {
                        continue;
                    }
                    let x = gpu.floats(values);
                    let act = gpu.empty(act::Layout::of((rows * n) as u64).bytes);
                    // SAFETY: the buffers hold the rows.
                    unsafe {
                        gpu.kernels
                            .quantize_activations(
                                &gpu.stream,
                                x.ptr(),
                                act.ptr(),
                                n as u32,
                                rows as u32,
                            )
                            .unwrap();
                    }
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
                    let plain = gpu.read(&act, codes.len());
                    assert!(bits(&plain) == bits(codes), "{what}: the codes of read {j}");
                }
            }
            let (streams, together) = run(0..rows, true, 2);
            for row in 0..rows.min(4) {
                let (alone, got) = run(row..row + 1, true, 2);
                assert!(alone == streams[row * hc * n..(row + 1) * hc * n], "{what}: row {row}");
                for (one, all) in got.iter().zip(&together) {
                    assert!(one.1 == all.1[row * n..(row + 1) * n], "{what}: a read of row {row}");
                }
            }
        }
    }
}

/// The borders of the streams' step: its refusals, and the widest row (8192 values).
#[test]
fn the_stream_step_refuses_more_than_its_kernels_hold() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let b = gpu.floats(&[0.0; 32]);
        let read = StreamRead { read: b.ptr(), norm: b.ptr(), act: b.ptr() };
        let refused = |(hc, n): (u32, u32), reads: &[StreamRead]| {
            // SAFETY: the validation refuses these before any buffer is read.
            unsafe {
                gpu.layers.stream_step(&gpu.stream, b.ptr(), None, reads, 1, (hc, n), 1e-5).is_err()
            }
        };
        let what = device.info().name.clone();
        assert!(refused((5, 32), &[read]), "{what}: 5 streams were taken");
        assert!(refused((1, 8224), &[read]), "{what}: 8224 values were taken");
        assert!(refused((1, 33), &[read]), "{what}: a width that is no multiple of 32 was taken");
        assert!(refused((1, 32), &[read, read, read]), "{what}: 3 reads were taken");
    }
}

/// A projection of three matrices must have room for every row of the step, in the convolution's
/// window and its commit. `Some(rows)` with fewer rows is refused on both backends.
#[test]
fn a_projection_apart_below_the_rows_is_refused() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let shape = RecurrentShape::delta_rule(1, 1, 128, 4);
        let (kd, cd) = (shape.key_dim() as usize, shape.conv_dim() as usize);
        let kvd = shape.kv_dim() as usize;
        let n = 2usize;
        let segments = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: false }];
        let record = StepRecord::new(&segments, &vec![0u32; n], None, &[]).unwrap();
        let dims = record.dims();
        let step = gpu.bytes(record.as_bytes());
        let raw = gpu.empty((n * cd * 4) as u64);
        let taps = gpu.empty((cd * shape.conv_kernel as usize * 4) as u64);
        let conv_state = gpu.empty(shape.conv_state_len() * 4);
        let q = gpu.empty((n * kd * 4) as u64);
        let kv = gpu.empty((n * kvd * 4) as u64);
        let what = device.info().name.clone();
        // SAFETY: the buffers hold the step's rows; the apart below them is refused before a launch.
        unsafe {
            let window = gpu.layers.conv_window(
                &gpu.stream,
                step.ptr(),
                dims,
                shape,
                Some(1e-6),
                (raw.ptr(), Some(1)),
                taps.ptr(),
                conv_state.ptr(),
                shape.conv_state_len(),
                q.ptr(),
                kv.ptr(),
            );
            assert!(window.is_err(), "{what}: conv_window took 1 row apart for 2 rows");
            let commit = gpu.layers.conv_commit(
                &gpu.stream,
                step.ptr(),
                dims,
                shape,
                CommitSet::Deferred,
                (raw.ptr(), Some(1)),
                conv_state.ptr(),
                shape.conv_state_len(),
            );
            assert!(commit.is_err(), "{what}: conv_commit took 1 row apart for 2 rows");
        }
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
    let shape = RecurrentShape::delta_rule(
        r.n_k_heads as u32,
        r.n_v_heads as u32,
        r.head_k_dim as u32,
        r.conv_kernel as u32,
    );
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
                (qkv.ptr(), None),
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
                GatedNorm::behind(OutputGate::Silu),
                o.ptr(),
                z.ptr(),
                (bw.ssm_norm.ptr(), 1),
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
            .hidden_quant(
                stream,
                Activation::PLAIN,
                Some(gate.ptr()),
                up.ptr(),
                fused.ptr(),
                (n * c.n_ff) as u32,
            )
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
                (qkv.ptr(), None),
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
