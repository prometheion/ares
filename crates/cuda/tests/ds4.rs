//! Tests of the DeepSeek-V4.1 kernels (`kernels/ds4.cu` and the MoE kernels it
//! shares) against plain f64 references, for the embedding streams, the initial
//! hyper-connection state, the mix/split of the hyper-connections, their
//! pre-norm and their post step, the rotary table, the finishing of rows and
//! the storage of q8 rows and indexer keys, the sparse attention, its merge and
//! its finish, the compressor pool, the indexer queries, keys, scores,
//! candidates and selection, the sqrt(softplus) router, the clamped routed and
//! shared experts, and the Engram row dequantisation and gate update.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test ds4 -- --test-threads=1
//! ```

#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_div_ceil,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::undocumented_unsafe_blocks
)]

use ares_core::GgmlType;
use ares_cuda::{
    DeepSeek41Kernels, Device, DeviceBuffer, DevicePtr, ExpertKernels, ExpertRowKernels,
    ExpertShape, Kernels, LayerKernels, MAX_PRECISE_BATCH, PrefillPath, RouteRecord, RowsPlan,
    Stream,
};
use ares_quant::act;
use common::blocks::{TYPES, random_blocks};
use common::{Rng, bytes_f32, f32_bytes, gpus, rel_max};

mod common;

struct Gpu {
    device: Device,
    stream: Stream,
    kernels: DeepSeek41Kernels,
}

impl Gpu {
    fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            stream: Stream::new(device, 0).unwrap(),
            kernels: DeepSeek41Kernels::load(device).unwrap(),
        }
    }

    fn floats(&self, values: &[f32]) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, (values.len() * 4).max(16) as u64).unwrap();
        if !values.is_empty() {
            buffer.write(0, &f32_bytes(values)).unwrap();
        }
        buffer
    }

    fn empty(&self, values: usize) -> DeviceBuffer {
        let bytes = (values * 4).max(16);
        let buffer = DeviceBuffer::new(&self.device, bytes as u64).unwrap();
        buffer.write(0, &vec![0xFFu8; bytes]).unwrap();
        buffer
    }

    fn read(&self, buffer: &DeviceBuffer, values: usize) -> Vec<f32> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; values * 4];
        buffer.read(0, &mut bytes).unwrap();
        bytes_f32(&bytes)
    }
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 37 + seed * 101) % 1009) as f32 / 1009.0 - 0.5;
            x * 2.5 + (i % 7) as f32 * 0.01
        })
        .collect()
}

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    f32::from_bits(rounded & 0xffff_0000)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn split_reference(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    hc: usize,
    iters: usize,
    eps: f64,
    rows: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut pre = vec![0.0f32; rows * 8];
    let mut post = vec![0.0f32; rows * 8];
    let mut comb = vec![0.0f32; rows * 64];
    for r in 0..rows {
        let mix = &mixes[r * 32..r * 32 + 32];
        for i in 0..hc {
            let raw = f64::from(mix[i]) * f64::from(scale[0]) + f64::from(base[i]);
            pre[r * 8 + i] = (sigmoid(raw) + eps) as f32;
            let raw = f64::from(mix[hc + i]) * f64::from(scale[1]) + f64::from(base[hc + i]);
            post[r * 8 + i] = (2.0 * sigmoid(raw)) as f32;
        }
        let mut c = vec![0.0f64; hc * hc];
        for j in 0..hc {
            let mut m = f64::NEG_INFINITY;
            for k in 0..hc {
                let at = 2 * hc + j * hc + k;
                let raw = f64::from(mix[at]) * f64::from(scale[2]) + f64::from(base[at]);
                c[j * hc + k] = raw;
                m = m.max(raw);
            }
            let mut sum = 0.0;
            for k in 0..hc {
                c[j * hc + k] = (c[j * hc + k] - m).exp();
                sum += c[j * hc + k];
            }
            for k in 0..hc {
                c[j * hc + k] = c[j * hc + k] / sum + eps;
            }
        }
        for k in 0..hc {
            let mut col = 0.0;
            for j in 0..hc {
                col += c[j * hc + k];
            }
            let den = col + eps;
            for j in 0..hc {
                c[j * hc + k] /= den;
            }
        }
        for _ in 1..iters {
            for j in 0..hc {
                let mut row = 0.0;
                for k in 0..hc {
                    row += c[j * hc + k];
                }
                let den = row + eps;
                for k in 0..hc {
                    c[j * hc + k] /= den;
                }
            }
            for k in 0..hc {
                let mut col = 0.0;
                for j in 0..hc {
                    col += c[j * hc + k];
                }
                let den = col + eps;
                for j in 0..hc {
                    c[j * hc + k] /= den;
                }
            }
        }
        for j in 0..hc {
            for k in 0..hc {
                comb[r * 64 + j * hc + k] = c[j * hc + k] as f32;
            }
        }
    }
    (pre, post, comb)
}

#[test]
fn embed_streams_round_bf16_and_replicate() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (rows, dim, hc) = (3u32, 1024u32, 4u32);
    let row = values((rows * dim) as usize, 1);
    let source = gpu.floats(&row);
    let out = gpu.empty((rows * hc * dim) as usize);
    unsafe {
        gpu.kernels.embed_streams(&gpu.stream, source.ptr(), out.ptr(), rows, dim, hc).unwrap();
    }
    let got = gpu.read(&out, (rows * hc * dim) as usize);
    for r in 0..rows as usize {
        for e in 0..dim as usize {
            let want = bf16_round(row[r * dim as usize + e]);
            for s in 0..hc as usize {
                assert_eq!(got[(r * hc as usize + s) * dim as usize + e].to_bits(), want.to_bits());
            }
        }
    }
}

#[test]
fn pre_init_is_identity() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (rows, hc) = (4u32, 4u32);
    let out = gpu.empty((rows * 8) as usize);
    unsafe {
        gpu.kernels.init_pre(&gpu.stream, out.ptr(), rows, hc).unwrap();
    }
    let got = gpu.read(&out, (rows * 8) as usize);
    for r in 0..rows as usize {
        for s in 0..8 {
            assert_eq!(got[r * 8 + s], if s == 0 { 1.0 } else { 0.0 });
        }
    }
}

#[test]
fn hyper_connections_match_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let dim = 5120usize;
    let rows = 3usize;
    let hc = 4usize;
    let hcdim = hc * dim;
    let n_mix = 32usize;
    let eps = 1e-6f32;
    let scale_vals = [0.17f32, -0.23, 0.31];
    let base_vals = values(32, 2);
    let h_vals = values(rows * hcdim, 3);
    let fn_vals = values(n_mix * hcdim, 4);
    let h = gpu.floats(&h_vals);
    let fn_buf = gpu.floats(&fn_vals);
    let scale = gpu.floats(&scale_vals);
    let base = gpu.floats(&base_vals);
    let mixes = gpu.empty(rows * 32);
    unsafe {
        gpu.kernels
            .hc_mix(
                &gpu.stream,
                h.ptr(),
                fn_buf.ptr(),
                hcdim as u32,
                n_mix as u32,
                rows as u32,
                eps,
                mixes.ptr(),
            )
            .unwrap();
    }
    let got_mixes = gpu.read(&mixes, rows * 32);
    let mut want_mixes = vec![0.0f32; rows * 32];
    for r in 0..rows {
        let hrow = &h_vals[r * hcdim..(r + 1) * hcdim];
        let ss: f64 = hrow.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        let inv = 1.0 / (ss / hcdim as f64 + f64::from(eps)).sqrt();
        for m in 0..n_mix {
            let f = &fn_vals[m * hcdim..(m + 1) * hcdim];
            let dot: f64 = hrow.iter().zip(f).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            want_mixes[r * 32 + m] = dot as f32 * inv as f32;
        }
    }
    assert!(
        rel_max(&got_mixes, &want_mixes.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()) <= 1e-4
    );

    let pre = gpu.empty(rows * 8);
    let post = gpu.empty(rows * 8);
    let comb = gpu.empty(rows * 64);
    unsafe {
        gpu.kernels
            .hc_split(
                &gpu.stream,
                mixes.ptr(),
                scale.ptr(),
                base.ptr(),
                hc as u32,
                20,
                eps,
                rows as u32,
                pre.ptr(),
                post.ptr(),
                comb.ptr(),
            )
            .unwrap();
    }
    let got_pre = gpu.read(&pre, rows * 8);
    let got_post = gpu.read(&post, rows * 8);
    let got_comb = gpu.read(&comb, rows * 64);
    let (want_pre, want_post, want_comb) =
        split_reference(&got_mixes, &scale_vals, &base_vals, hc, 20, f64::from(eps), rows);
    let rel = |got: &[f32], want: &[f32]| {
        rel_max(got, &want.iter().map(|v| f64::from(*v)).collect::<Vec<_>>())
    };
    assert!(rel(&got_pre, &want_pre) <= 1e-4);
    assert!(rel(&got_post, &want_post) <= 1e-4);
    assert!(rel(&got_comb, &want_comb) <= 1e-4);

    let mix_from_want = gpu.floats(&want_pre);
    let weight_vals = values(dim, 5);
    let weight = gpu.floats(&weight_vals);
    let x = gpu.empty(rows * dim);
    unsafe {
        gpu.kernels
            .hc_pre_norm(
                &gpu.stream,
                h.ptr(),
                mix_from_want.ptr(),
                weight.ptr(),
                dim as u32,
                hc as u32,
                rows as u32,
                eps,
                x.ptr(),
            )
            .unwrap();
    }
    let got_x = gpu.read(&x, rows * dim);
    let mut want_x = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let mut mixed = vec![0.0f64; dim];
        for e in 0..dim {
            let mut v = 0.0;
            for s in 0..hc {
                v += f64::from(want_pre[r * 8 + s]) * f64::from(h_vals[r * hcdim + s * dim + e]);
            }
            mixed[e] = v;
        }
        let ss: f64 = mixed.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / dim as f64 + f64::from(eps)).sqrt();
        for e in 0..dim {
            want_x[r * dim + e] = (mixed[e] * inv * f64::from(weight_vals[e])) as f32;
        }
    }
    assert!(rel(&got_x, &want_x) <= 1e-4);

    let y_vals = values(rows * dim, 6);
    let y = gpu.floats(&y_vals);
    let res_vals = values(rows * hc * dim, 7);
    let res = gpu.floats(&res_vals);
    let out = gpu.empty(rows * hc * dim);
    unsafe {
        gpu.kernels
            .hc_post(
                &gpu.stream,
                y.ptr(),
                res.ptr(),
                post.ptr(),
                comb.ptr(),
                dim as u32,
                hc as u32,
                rows as u32,
                out.ptr(),
            )
            .unwrap();
    }
    let got_out = gpu.read(&out, rows * hc * dim);
    let mut want_out = vec![0.0f32; rows * hc * dim];
    for r in 0..rows {
        for k in 0..hc {
            for e in 0..dim {
                let mut v = f64::from(want_post[r * 8 + k]) * f64::from(y_vals[r * dim + e]);
                for j in 0..hc {
                    v += f64::from(want_comb[r * 64 + j * hc + k])
                        * f64::from(res_vals[(r * hc + j) * dim + e]);
                }
                want_out[(r * hc + k) * dim + e] = v as f32;
            }
        }
    }
    assert!(rel(&got_out, &want_out) <= 1e-4);

    let in_place = gpu.floats(&res_vals);
    unsafe {
        gpu.kernels
            .hc_post(
                &gpu.stream,
                y.ptr(),
                in_place.ptr(),
                post.ptr(),
                comb.ptr(),
                dim as u32,
                hc as u32,
                rows as u32,
                in_place.ptr(),
            )
            .unwrap();
    }
    let got_in_place = gpu.read(&in_place, rows * hc * dim);
    assert!(rel(&got_in_place, &want_out) <= 1e-4);
}

// --- Rotary table, finishing and storage -----------------------------------
fn ds4_rfs_bytes(gpu: &Gpu, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(&gpu.device, (bytes.len() as u64).max(16)).unwrap();
    if !bytes.is_empty() {
        buffer.write(0, bytes).unwrap();
    }
    buffer
}

fn ds4_rfs_read_bytes(gpu: &Gpu, buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
    gpu.stream.synchronize().unwrap();
    let mut out = vec![0u8; len];
    buffer.read(0, &mut out).unwrap();
    out
}

fn ds4_rfs_sentinel(gpu: &Gpu, len: usize) -> DeviceBuffer {
    let len = len.max(16);
    let buffer = DeviceBuffer::new(&gpu.device, len as u64).unwrap();
    buffer.write(0, &vec![0xFFu8; len]).unwrap();
    buffer
}

fn ds4_rfs_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn ds4_rfs_positions(positions: &[i32]) -> Vec<u8> {
    positions.iter().flat_map(|p| p.to_le_bytes()).collect()
}

fn ds4_rfs_push32(dst: &mut Vec<f32>, block: &[f32; 32]) {
    dst.extend_from_slice(block);
}

fn ds4_rfs_push16(dst: &mut Vec<f32>, block: &[f32; 16]) {
    dst.extend_from_slice(block);
}

// --- Copies of the reference operations (reference/ops.rs) ------------------

fn ds4_rfs_e4m3_round(x: f32) -> f32 {
    let x = f64::from(x).clamp(-448.0, 448.0);
    if x == 0.0 {
        return x as f32;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a < 2f64.powi(-6) {
        let q = (a * 512.0).round_ties_even().clamp(0.0, 8.0);
        return (sign * q * 2f64.powi(-9)) as f32;
    }
    let mut exp = a.log2().floor() as i32;
    let scaled = a * 2f64.powi(3 - exp);
    let mut m = scaled.round_ties_even() as i32;
    if m == 16 {
        exp += 1;
        m = 8;
    }
    if exp > 8 {
        return (sign * 448.0) as f32;
    }
    if exp == 8 && m > 14 {
        m = 14;
    }
    let value = f64::from(m) / 8.0 * 2f64.powi(exp);
    (sign * value) as f32
}

fn ds4_rfs_e2m1_round(x: f64) -> f64 {
    const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a >= 6.0 {
        return sign * 6.0;
    }
    let mut lo = 0usize;
    while lo + 1 < GRID.len() - 1 && GRID[lo + 1] <= a {
        lo += 1;
    }
    let dlo = a - GRID[lo];
    let dhi = GRID[lo + 1] - a;
    let take_hi = if dhi < dlo {
        true
    } else if dhi > dlo {
        false
    } else {
        lo & 1 == 1
    };
    sign * if take_hi { GRID[lo + 1] } else { GRID[lo] }
}

fn ds4_rfs_fp8_round(values: &mut [f32], block: usize) {
    for group in values.chunks_exact_mut(block) {
        let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-4);
        let scale = 2f64.powf((amax / 448.0).log2().ceil());
        for v in group {
            let scaled = (f64::from(*v) / scale).clamp(-448.0, 448.0) as f32;
            *v = (f64::from(ds4_rfs_e4m3_round(scaled)) * scale) as f32;
        }
    }
}

fn ds4_rfs_fp4_round(values: &mut [f32], block: usize, e4m3_scale: bool) {
    for group in values.chunks_exact_mut(block) {
        let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        let scale = if e4m3_scale {
            let amax = amax.max(6.0 * 2f64.powi(-9));
            f64::from(ds4_rfs_e4m3_round((amax / 6.0) as f32))
        } else {
            let amax = amax.max(6.0 * 2f64.powi(-126));
            2f64.powf((amax / 6.0).log2().ceil())
        };
        for v in group {
            let q = (f64::from(*v) / scale).clamp(-6.0, 6.0);
            *v = (ds4_rfs_e2m1_round(q) * scale) as f32;
        }
    }
}

fn ds4_rfs_rope_frequencies(
    dim: usize,
    original_context: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let mut freqs: Vec<f64> =
        (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_context > 0 {
        let corr = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

fn ds4_rfs_rope(x: &mut [f32], freqs: &[f64], pos: usize, inverse: bool) {
    let sign = if inverse { -1.0 } else { 1.0 };
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos as f64 * freq * sign;
        let (sin, cos) = angle.sin_cos();
        let x0 = f64::from(x[2 * i]);
        let x1 = f64::from(x[2 * i + 1]);
        x[2 * i] = (x0 * cos - x1 * sin) as f32;
        x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn ds4_rfs_finish_row(
    row: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    freqs: &[f64],
    pos: usize,
    rope_dim: usize,
    inverse: bool,
    quant: u32,
) -> Vec<f32> {
    let mut out = match weight {
        Some(w) => {
            let sum: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let scale = 1.0 / (sum / row.len() as f64 + f64::from(eps)).sqrt();
            row.iter()
                .zip(w)
                .map(|(&v, &wt)| (f64::from(v) * scale * f64::from(wt)) as f32)
                .collect()
        }
        None => row.to_vec(),
    };
    if rope_dim > 0 {
        let len = out.len();
        ds4_rfs_rope(&mut out[len - rope_dim..], freqs, pos, inverse);
    }
    match quant {
        0 => {}
        1 => ds4_rfs_fp8_round(&mut out, 32),
        2 => ds4_rfs_fp4_round(&mut out, 16, true),
        3 => ds4_rfs_fp4_round(&mut out, 32, false),
        _ => unreachable!(),
    }
    out
}

fn ds4_rfs_rope_table_reference(positions: &[i32], freqs: &[f64]) -> Vec<f64> {
    let mut table = Vec::with_capacity(positions.len() * freqs.len() * 2);
    for &position in positions {
        for &freq in freqs {
            let (sin, cos) = (f64::from(position) * freq).sin_cos();
            table.push(cos);
            table.push(sin);
        }
    }
    table
}

fn ds4_rfs_upload_rope(gpu: &Gpu, positions: &[i32], freqs: &[f64]) -> DeviceBuffer {
    let table: Vec<f32> =
        ds4_rfs_rope_table_reference(positions, freqs).into_iter().map(|v| v as f32).collect();
    ds4_rfs_bytes(gpu, &f32_bytes(&table))
}

#[allow(clippy::too_many_arguments)]
fn ds4_rfs_run_finish(
    gpu: &Gpu,
    x: &DeviceBuffer,
    n_vec: u32,
    len: u32,
    stride: u64,
    weight: Option<&DeviceBuffer>,
    eps: f32,
    rope_dim: u32,
    vectors_per_position: u32,
    rope: Option<&DeviceBuffer>,
    inverse: bool,
    quant: u32,
    dst_f16: bool,
    dst: Option<&DeviceBuffer>,
    dst_stride: u64,
) {
    unsafe {
        gpu.kernels
            .finish_f32(
                &gpu.stream,
                x.ptr(),
                n_vec,
                len,
                stride,
                weight.map(|buffer| buffer.ptr()),
                eps,
                rope_dim,
                vectors_per_position,
                rope.map(|buffer| buffer.ptr()),
                inverse,
                quant,
                dst_f16,
                dst.map(|buffer| buffer.ptr()),
                dst_stride,
            )
            .unwrap();
    }
}

fn ds4_rfs_assert_close(got: &[f32], want: &[f32], tol: f64, what: &str) {
    let reference: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    let error = rel_max(got, &reference);
    assert!(error <= tol, "{what}: relative error {error} exceeds {tol}");
}

// --- Tests -----------------------------------------------------------------

#[test]
fn yarn_rope_table_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let positions = [0i32, 1, 1000, 65536, 131072];
    let positions_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_positions(&positions));
    let cases: [(&str, usize, f64, f64, usize, f64, f64); 3] = [
        ("window", 64, 10000.0, 16.0, 0, 32.0, 1.0),
        ("compressed", 64, 160000.0, 16.0, 65536, 32.0, 1.0),
        ("custom", 128, 10000.0, 8.0, 4096, 32.0, 4.0),
    ];
    for (name, rot, base, factor, original_context, beta_fast, beta_slow) in cases {
        let freqs =
            ds4_rfs_rope_frequencies(rot, original_context, base, factor, beta_fast, beta_slow);
        let table = ds4_rfs_sentinel(&gpu, positions.len() * (rot / 2) * 8);
        unsafe {
            gpu.kernels
                .rope_table(
                    &gpu.stream,
                    positions_buf.ptr(),
                    table.ptr(),
                    rot as u32,
                    positions.len() as u32,
                    base as f32,
                    factor as f32,
                    original_context as u32,
                    beta_fast as f32,
                    beta_slow as f32,
                )
                .unwrap();
        }
        let got = bytes_f32(&ds4_rfs_read_bytes(&gpu, &table, positions.len() * (rot / 2) * 8));
        let want = ds4_rfs_rope_table_reference(&positions, &freqs);
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let error = (f64::from(g) - w).abs();
            assert!(error <= 1e-6, "{name}: table entry {i} differs by {error}: {g} vs {w}");
        }
    }
}

#[test]
fn finish_rope_norm_round_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let window = ds4_rfs_rope_frequencies(64, 0, 10000.0, 16.0, 32.0, 1.0);
    let compressed = ds4_rfs_rope_frequencies(64, 65536, 160000.0, 16.0, 32.0, 1.0);

    // q_a norm, in place, with stride slack between rows (len 1280).
    {
        let (len, n_vec, stride) = (1280usize, 3usize, 1287usize);
        let input = values(n_vec * stride, 10);
        let weight = values(len, 11);
        let x = gpu.floats(&input);
        let w = gpu.floats(&weight);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            n_vec as u32,
            len as u32,
            stride as u64,
            Some(&w),
            1e-6,
            0,
            1,
            None,
            false,
            0,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, n_vec * stride);
        let mut want = input.clone();
        for v in 0..n_vec {
            let row = &input[v * stride..v * stride + len];
            let out = ds4_rfs_finish_row(row, Some(&weight), 1e-6, &[], 0, 0, false, 0);
            want[v * stride..v * stride + len].copy_from_slice(&out);
        }
        ds4_rfs_assert_close(&got, &want, 1e-5, "q_a norm");
    }

    // q rope, two tokens of 64 heads, separate destination with stride slack.
    {
        let (len, n_vec, vpp) = (512usize, 128usize, 64usize);
        let positions = [1234i32, 5678];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &window);
        let input = values(n_vec * len, 12);
        let x = gpu.floats(&input);
        let dst_stride = len + 8;
        let dst = ds4_rfs_sentinel(&gpu, n_vec * dst_stride * 4);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            n_vec as u32,
            len as u32,
            len as u64,
            None,
            0.0,
            64,
            vpp as u32,
            Some(&rope),
            false,
            0,
            false,
            Some(&dst),
            dst_stride as u64,
        );
        let bytes = ds4_rfs_read_bytes(&gpu, &dst, n_vec * dst_stride * 4);
        let all = bytes_f32(&bytes);
        let mut got = Vec::with_capacity(n_vec * len);
        let mut want = Vec::with_capacity(n_vec * len);
        for v in 0..n_vec {
            let at = v * dst_stride;
            got.extend_from_slice(&all[at..at + len]);
            assert!(
                bytes[(at + len) * 4..(at + dst_stride) * 4].iter().all(|&b| b == 0xFF),
                "destination padding of row {v} changed"
            );
            let row = &input[v * len..(v + 1) * len];
            want.extend_from_slice(&ds4_rfs_finish_row(
                row,
                None,
                0.0,
                &window,
                positions[v / vpp] as usize,
                64,
                false,
                0,
            ));
        }
        ds4_rfs_assert_close(&got, &want, 1e-5, "q rope");
    }

    // Attention output: inverse rope, in place (len 512, 64 heads per position).
    {
        let (len, n_vec, vpp) = (512usize, 64usize, 64usize);
        let positions = [77i32];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &window);
        let input = values(n_vec * len, 13);
        let x = gpu.floats(&input);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            n_vec as u32,
            len as u32,
            len as u64,
            None,
            0.0,
            64,
            vpp as u32,
            Some(&rope),
            true,
            0,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, n_vec * len);
        let mut want = Vec::with_capacity(n_vec * len);
        for v in 0..n_vec {
            let row = &input[v * len..(v + 1) * len];
            want.extend_from_slice(&ds4_rfs_finish_row(
                row,
                None,
                0.0,
                &window,
                positions[v / vpp] as usize,
                64,
                true,
                0,
            ));
        }
        ds4_rfs_assert_close(&got, &want, 1e-5, "output inverse rope");
    }

    // Indexer query shape: len 128, 32 heads per position.
    {
        let (len, n_vec, vpp) = (128usize, 32usize, 32usize);
        let positions = [42i32];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &window);
        let input = values(n_vec * len, 14);
        let x = gpu.floats(&input);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            n_vec as u32,
            len as u32,
            len as u64,
            None,
            0.0,
            64,
            vpp as u32,
            Some(&rope),
            false,
            0,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, n_vec * len);
        let mut want = Vec::with_capacity(n_vec * len);
        for v in 0..n_vec {
            let row = &input[v * len..(v + 1) * len];
            want.extend_from_slice(&ds4_rfs_finish_row(
                row,
                None,
                0.0,
                &window,
                positions[v / vpp] as usize,
                64,
                false,
                0,
            ));
        }
        ds4_rfs_assert_close(&got, &want, 1e-5, "indexer query");
    }

    // Norm and rope together, one row, and an explicit dst == x in place.
    {
        let len = 512usize;
        let weight = values(len, 15);
        let input = values(len, 16);
        let positions = [321i32];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &window);
        let x = gpu.floats(&input);
        let w = gpu.floats(&weight);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            1,
            len as u32,
            len as u64,
            Some(&w),
            1e-6,
            64,
            1,
            Some(&rope),
            false,
            0,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, len);
        let want = ds4_rfs_finish_row(&input, Some(&weight), 1e-6, &window, 321, 64, false, 0);
        ds4_rfs_assert_close(&got, &want, 1e-5, "norm and rope");

        let small_input = values(128, 17);
        let small_weight = values(128, 18);
        let y = gpu.floats(&small_input);
        let sw = gpu.floats(&small_weight);
        ds4_rfs_run_finish(
            &gpu,
            &y,
            1,
            128,
            128,
            Some(&sw),
            1e-6,
            0,
            1,
            None,
            false,
            0,
            false,
            Some(&y),
            128,
        );
        let got_same = gpu.read(&y, 128);
        let want_same =
            ds4_rfs_finish_row(&small_input, Some(&small_weight), 1e-6, &[], 0, 0, false, 0);
        ds4_rfs_assert_close(&got_same, &want_same, 1e-5, "explicit dst == x");
    }

    // KV window: norm, rope and fp8 block 32 (f32 result). The seeds keep every
    // pre-rounding value away from an E4M3 boundary under f32 rounding.
    {
        let len = 512usize;
        let weight = values(len, 21);
        let input = values(len, 16);
        let positions = [1234i32];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &window);
        let x = gpu.floats(&input);
        let w = gpu.floats(&weight);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            1,
            len as u32,
            len as u64,
            Some(&w),
            1e-6,
            64,
            1,
            Some(&rope),
            false,
            1,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, len);
        let want = ds4_rfs_finish_row(&input, Some(&weight), 1e-6, &window, 1234, 64, false, 1);
        ds4_rfs_assert_close(&got, &want, 1e-5, "kv window norm rope fp8");
    }

    // Indexer key: norm, yarn rope and fp4 block 32, stored as f16 halves with
    // a separate destination and stride slack.
    {
        let len = 128usize;
        let weight = values(len, 14);
        let input = values(len, 26);
        let positions = [17i32];
        let rope = ds4_rfs_upload_rope(&gpu, &positions, &compressed);
        let x = gpu.floats(&input);
        let w = gpu.floats(&weight);
        let dst_stride = 140usize;
        let dst = ds4_rfs_sentinel(&gpu, dst_stride * 2);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            1,
            len as u32,
            len as u64,
            Some(&w),
            1e-6,
            64,
            1,
            Some(&rope),
            false,
            3,
            true,
            Some(&dst),
            dst_stride as u64,
        );
        let want = ds4_rfs_finish_row(&input, Some(&weight), 1e-6, &compressed, 17, 64, false, 3);
        let mut expected = vec![0xFFu8; dst_stride * 2];
        for (i, &value) in want.iter().enumerate() {
            expected[i * 2..i * 2 + 2]
                .copy_from_slice(&ares_quant::f32_to_f16(value).to_le_bytes());
        }
        let got = ds4_rfs_read_bytes(&gpu, &dst, dst_stride * 2);
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(g, e, "indexer key half byte {i}");
        }
    }
}

#[test]
fn finish_roundings_match_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);

    // quant 1: fp8_round(32) with E4M3 values and a power-of-two scale.
    {
        let mut vals: Vec<f32> = Vec::with_capacity(512);
        // Block 0: scale 1 (amax 448), E4M3 ties, subnormals, saturation edge.
        ds4_rfs_push32(
            &mut vals,
            &[
                448.0,
                -448.0,
                1.0,
                1.125,
                1.0625,
                1.1875,
                0.0,
                -0.0,
                0.015625,
                0.001953125,
                0.0009765625,
                0.0029296875,
                0.00390625,
                0.005859375,
                0.0048828125,
                0.9375,
                240.0,
                248.0,
                224.0,
                232.0,
                256.0,
                264.0,
                280.0,
                288.0,
                448.0,
                -448.0,
                416.0,
                432.0,
                1.5,
                0.5,
                -1.5,
                -0.5,
            ],
        );
        // Block 1: scale 2^-7 (amax 3.0).
        ds4_rfs_push32(
            &mut vals,
            &[
                3.0, -3.0, 1.5, 0.75, 0.375, 1.125, -1.125, 2.5, -2.5, 2.0, -2.0, 0.25, -0.25, 0.0,
                -0.0, 3.0, -3.0, 1.75, -1.75, 0.5, -0.5, 1.0, -1.0, 2.25, -2.25, 0.125, -0.125,
                2.75, -2.75, 1.375, -1.375, 0.0625,
            ],
        );
        // Block 2: tiny values, amax 5e-5 below the 1e-4 floor.
        let mut tiny = [0.0f32; 32];
        for (i, slot) in tiny.iter_mut().enumerate() {
            *slot = (i as f32 - 16.0) * 1e-6;
        }
        tiny[0] = 5e-5;
        tiny[1] = -5e-5;
        tiny[2] = 0.0;
        tiny[3] = -0.0;
        tiny[4] = 1e-48;
        tiny[5] = -1e-48;
        ds4_rfs_push32(&mut vals, &tiny);
        // Block 3: exact power-of-two scale 4 (amax 448 * 4).
        let mut exact = [0.0f32; 32];
        exact[0] = 1792.0;
        exact[1] = -1792.0;
        exact[2] = 896.0;
        exact[3] = -896.0;
        exact[4] = 448.0;
        exact[5] = -448.0;
        for (i, slot) in exact.iter_mut().enumerate().skip(6) {
            *slot = ((i as f32) - 19.0) * 37.0;
        }
        ds4_rfs_push32(&mut vals, &exact);
        // Block 4: f32 extremes, whose E4M3 values overflow to infinity.
        let mut huge = [0.0f32; 32];
        huge[0] = f32::MAX;
        huge[1] = -f32::MAX;
        huge[2] = 1e38;
        huge[3] = -1e38;
        huge[4] = 3e38;
        huge[5] = -3e38;
        for (i, slot) in huge.iter_mut().enumerate().skip(6) {
            *slot = ((i * 17) % 23) as f32 - 11.0;
        }
        ds4_rfs_push32(&mut vals, &huge);
        // Blocks 5 to 15: deterministic varied magnitudes.
        for block_index in 5..16 {
            let mut block = [0.0f32; 32];
            let magnitude = 10f32.powi((block_index % 5) as i32 - 2);
            for (i, slot) in block.iter_mut().enumerate() {
                let shape = ((block_index * 37 + i * 53) % 2001) as f32 / 1000.0 - 1.0;
                *slot = shape * magnitude;
            }
            ds4_rfs_push32(&mut vals, &block);
        }
        assert_eq!(vals.len(), 512);
        let x = gpu.floats(&vals);
        ds4_rfs_run_finish(&gpu, &x, 1, 512, 512, None, 0.0, 0, 1, None, false, 1, false, None, 0);
        let got = gpu.read(&x, 512);
        let want = ds4_rfs_finish_row(&vals, None, 0.0, &[], 0, 0, false, 1);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "fp8 block 32 value {i}: {g} vs {w}");
        }
    }

    // quant 2: fp4_round(16, E4M3 scale).
    {
        let mut vals: Vec<f32> = Vec::with_capacity(512);
        ds4_rfs_push16(
            &mut vals,
            &[
                6.0, -6.0, 0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.5, 1.0, 1.5, 4.0,
                -3.0,
            ],
        );
        let mut zeros = [0.0f32; 16];
        for (i, slot) in zeros.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        ds4_rfs_push16(&mut vals, &zeros);
        ds4_rfs_push16(
            &mut vals,
            &[
                0.005, -0.005, 0.001, -0.001, 0.0001, 1e-30, -1e-30, 0.0, -0.0, 0.002, -0.002,
                0.003, -0.003, 0.004, -0.004, 0.011,
            ],
        );
        ds4_rfs_push16(
            &mut vals,
            &[
                1e38, -1e38, 1e20, -1e20, 1.0, -1.0, 0.5, -0.5, 0.0, -0.0, 2.0, -2.0, 3.0, -3.0,
                100.0, -100.0,
            ],
        );
        // E4M3 scale rounding: amax / 6 = 1.5 * 2^-9 rounds to 2^-8.
        ds4_rfs_push16(
            &mut vals,
            &[
                0.017578125,
                -0.017578125,
                0.00390625,
                -0.00390625,
                0.0078125,
                -0.0078125,
                0.01171875,
                -0.01171875,
                0.001953125,
                -0.001953125,
                0.0,
                -0.0,
                0.015625,
                -0.015625,
                0.009765625,
                -0.009765625,
            ],
        );
        for block_index in 5..32 {
            let mut block = [0.0f32; 16];
            let magnitude = 10f32.powi((block_index % 7) as i32 - 3);
            for (i, slot) in block.iter_mut().enumerate() {
                let shape = ((block_index * 41 + i * 17) % 1001) as f32 / 500.0 - 1.0;
                *slot = shape * magnitude;
            }
            ds4_rfs_push16(&mut vals, &block);
        }
        assert_eq!(vals.len(), 512);
        let x = gpu.floats(&vals);
        ds4_rfs_run_finish(&gpu, &x, 1, 512, 512, None, 0.0, 0, 1, None, false, 2, false, None, 0);
        let got = gpu.read(&x, 512);
        let want = ds4_rfs_finish_row(&vals, None, 0.0, &[], 0, 0, false, 2);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "fp4 block 16 value {i}: {g} vs {w}");
        }
    }

    // quant 3: fp4_round(32, power-of-two scale), len 128.
    {
        let mut vals: Vec<f32> = Vec::with_capacity(128);
        let mut block0 = [0.0f32; 32];
        let head = [
            6.0f32, -6.0, 0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.5, 1.0, 1.5, 4.0,
            -3.0,
        ];
        block0[..16].copy_from_slice(&head);
        let tail = [
            -0.5f32, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0, 0.25, -0.25, 0.75, -0.75, 1.25,
            -1.25, 1.75,
        ];
        block0[16..].copy_from_slice(&tail);
        ds4_rfs_push32(&mut vals, &block0);
        let mut zeros = [0.0f32; 32];
        for (i, slot) in zeros.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        ds4_rfs_push32(&mut vals, &zeros);
        let mut tiny = [0.0f32; 32];
        tiny[0] = 1e-40;
        tiny[1] = -1e-40;
        tiny[2] = 1e-30;
        tiny[3] = -1e-30;
        for (i, slot) in tiny.iter_mut().enumerate().skip(4) {
            *slot = (i as f32 - 18.0) * 1e-35;
        }
        ds4_rfs_push32(&mut vals, &tiny);
        let mut huge = [0.0f32; 32];
        huge[0] = f32::MAX;
        huge[1] = -f32::MAX;
        huge[2] = 1e38;
        huge[3] = -1e38;
        huge[4] = 3e38;
        huge[5] = -3e38;
        huge[6] = 1e30;
        huge[7] = -1e30;
        for (i, slot) in huge.iter_mut().enumerate().skip(8) {
            *slot = ((i * 19) % 29) as f32 - 14.0;
        }
        ds4_rfs_push32(&mut vals, &huge);
        assert_eq!(vals.len(), 128);
        let x = gpu.floats(&vals);
        ds4_rfs_run_finish(&gpu, &x, 1, 128, 128, None, 0.0, 0, 1, None, false, 3, false, None, 0);
        let got = gpu.read(&x, 128);
        let want = ds4_rfs_finish_row(&vals, None, 0.0, &[], 0, 0, false, 3);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "fp4 block 32 value {i}: {g} vs {w}");
        }
    }

    // Cell and output paths at position 0 (the table is the identity): fp4
    // block 16 and the inverse fp8 block 32 still match the reference exactly.
    {
        let compressed = ds4_rfs_rope_frequencies(64, 65536, 160000.0, 16.0, 32.0, 1.0);
        let rope = ds4_rfs_upload_rope(&gpu, &[0], &compressed);
        let mut cell_vals: Vec<f32> = Vec::with_capacity(512);
        for i in 0..512 {
            cell_vals.push(((i * 13) % 101) as f32 * 0.1 - 5.0);
        }
        let x = gpu.floats(&cell_vals);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            1,
            512,
            512,
            None,
            0.0,
            64,
            1,
            Some(&rope),
            false,
            2,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, 512);
        let want = ds4_rfs_finish_row(&cell_vals, None, 0.0, &compressed, 0, 64, false, 2);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "cell path value {i}: {g} vs {w}");
        }

        let output_vals = values(512, 19);
        let x = gpu.floats(&output_vals);
        ds4_rfs_run_finish(
            &gpu,
            &x,
            1,
            512,
            512,
            None,
            0.0,
            64,
            1,
            Some(&rope),
            true,
            1,
            false,
            None,
            0,
        );
        let got = gpu.read(&x, 512);
        let want = ds4_rfs_finish_row(&output_vals, None, 0.0, &compressed, 0, 64, true, 1);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "output path value {i}: {g} vs {w}");
        }
    }
}

fn ds4_rfs_q8_geometry() -> ares_cuda::CacheGeometry {
    ares_cuda::CacheGeometry {
        k: ares_cuda::CacheFormat::Q8,
        v: ares_cuda::CacheFormat::Q8,
        head_dim: 512,
        kv_heads: 1,
        kv_total: 1,
        first_kv_head: 0,
        q_per_kv: 64,
    }
}

#[test]
fn q8_store_matches_ares_quant_encode_row_and_kvhead() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    const CONVERTED: u32 = 0x8000_0000;
    let geo = ds4_rfs_q8_geometry();
    let len = 512usize;
    let row_bytes = ares_cuda::CacheFormat::Q8.row_bytes(len as u32) as usize;
    let entry_bytes = geo.converted_entry_bytes() as usize;
    let v_rows_off = 128 * row_bytes;
    assert_eq!(row_bytes, 544);
    assert_eq!(entry_bytes, 139_264);

    let cells = [5u32, 130, 132, 260];
    let entries = [3u32, 7, 5];
    let mut table = vec![0xDEAD_BEEFu32, 0x1234_5678];
    table.push(entries[0] | CONVERTED);
    table.push(entries[1] | CONVERTED);
    table.push(entries[2] | CONVERTED);
    let table_base = 2u32;
    let n_slots = 8usize;
    let n_vec = cells.len();
    let stride = len + 8;

    let mut rows = vec![0.0f32; n_vec * stride];
    for v in 0..n_vec {
        let row = &mut rows[v * stride..v * stride + len];
        row.copy_from_slice(&values(len, 30 + v));
    }
    // A single large value (rotation stays finite, scale saturates) and an
    // all-zero row.
    for slot in &mut rows[stride..stride + len] {
        *slot = 0.0;
    }
    rows[stride] = 1e30;
    for slot in &mut rows[2 * stride..2 * stride + len] {
        *slot = 0.0;
    }

    let src = gpu.floats(&rows);
    let cells_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&cells));
    let table_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&table));
    let conv_pool = ds4_rfs_sentinel(&gpu, n_slots * entry_bytes);
    unsafe {
        gpu.kernels
            .store_entry_rows(
                &gpu.stream,
                src.ptr(),
                n_vec as u32,
                len as u32,
                stride as u64,
                Some(cells_buf.ptr()),
                0,
                1,
                128,
                table_buf.ptr(),
                table_base,
                None,
                conv_pool.ptr(),
                &geo,
            )
            .unwrap();
    }
    let got = ds4_rfs_read_bytes(&gpu, &conv_pool, n_slots * entry_bytes);
    let mut expected = vec![0xFFu8; n_slots * entry_bytes];
    let policy = ares_quant::KvPolicy::new(ares_quant::KvFormat::Q8, ares_quant::KvFormat::Q8);
    let mut head = ares_quant::KvHead::new(policy, len).unwrap();
    for v in 0..n_vec {
        let cell = cells[v] as usize;
        let entry_index = table_base as usize + cell / 128;
        let entry = table[entry_index];
        assert_eq!(entry & CONVERTED, CONVERTED);
        let slot = (entry & !CONVERTED) as usize;
        let in_tile = cell % 128;
        let row = &rows[v * stride..v * stride + len];
        let mut want_row = vec![0u8; row_bytes];
        ares_quant::encode_row(ares_quant::KvFormat::Q8, row, &mut want_row).unwrap();
        let k_at = slot * entry_bytes + in_tile * row_bytes;
        let v_at = slot * entry_bytes + v_rows_off + in_tile * row_bytes;
        expected[k_at..k_at + row_bytes].copy_from_slice(&want_row);
        expected[v_at..v_at + row_bytes].copy_from_slice(&want_row);
        assert_eq!(&got[k_at..k_at + row_bytes], &want_row, "K row of vector {v}");
        assert_eq!(&got[v_at..v_at + row_bytes], &want_row, "V row of vector {v}");
        assert_eq!(&got[k_at..k_at + row_bytes], &got[v_at..v_at + row_bytes], "K == V");

        head.append(row, row).unwrap();
        let (unit, index) = head.unit_of(v).unwrap();
        assert_eq!(unit.k_row(index), &want_row[..], "KvHead K row of vector {v}");
        assert_eq!(unit.v_row(index), &want_row[..], "KvHead V row of vector {v}");
    }
    assert!(got == expected, "converted pool differs from the expected bytes");

    // cells = null: cells are cell0 + v * cell_step, across two pages.
    {
        let n_vec = 2usize;
        let cells_none = None;
        let cell0 = 5u32;
        let cell_step = 128u32;
        let src2 = gpu.floats(&rows[..n_vec * stride]);
        let pool = ds4_rfs_sentinel(&gpu, n_slots * entry_bytes);
        unsafe {
            gpu.kernels
                .store_entry_rows(
                    &gpu.stream,
                    src2.ptr(),
                    n_vec as u32,
                    len as u32,
                    stride as u64,
                    cells_none,
                    cell0,
                    cell_step,
                    128,
                    table_buf.ptr(),
                    table_base,
                    None,
                    pool.ptr(),
                    &geo,
                )
                .unwrap();
        }
        let got = ds4_rfs_read_bytes(&gpu, &pool, n_slots * entry_bytes);
        let mut expected = vec![0xFFu8; n_slots * entry_bytes];
        for v in 0..n_vec {
            let cell = cell0 as usize + v * cell_step as usize;
            let entry = table[table_base as usize + cell / 128];
            let slot = (entry & !CONVERTED) as usize;
            let in_tile = cell % 128;
            let row = &rows[v * stride..v * stride + len];
            let mut want_row = vec![0u8; row_bytes];
            ares_quant::encode_row(ares_quant::KvFormat::Q8, row, &mut want_row).unwrap();
            let k_at = slot * entry_bytes + in_tile * row_bytes;
            let v_at = slot * entry_bytes + v_rows_off + in_tile * row_bytes;
            expected[k_at..k_at + row_bytes].copy_from_slice(&want_row);
            expected[v_at..v_at + row_bytes].copy_from_slice(&want_row);
        }
        assert!(got == expected, "cells = null pool differs from the expected bytes");
    }
}

#[test]
fn ratio_two_source_pages_hold_cells_at_their_page_offsets() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    const CONVERTED: u32 = 0x8000_0000;
    let geo = ds4_rfs_q8_geometry();
    let len = 512usize;
    let row_bytes = ares_cuda::CacheFormat::Q8.row_bytes(len as u32) as usize;
    let entry_bytes = geo.converted_entry_bytes() as usize;
    let v_rows_off = 128 * row_bytes;
    let cells = [0u32, 63, 64, 127];
    let table = [CONVERTED | 2, CONVERTED | 5];
    let n_slots = 8usize;
    let stride = len;
    let mut rows = vec![0.0f32; cells.len() * stride];
    for v in 0..cells.len() {
        rows[v * stride..(v + 1) * stride].copy_from_slice(&values(len, 70 + v));
    }
    let src = gpu.floats(&rows);
    let cells_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&cells));
    let table_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&table));
    let pool = ds4_rfs_sentinel(&gpu, n_slots * entry_bytes);
    unsafe {
        gpu.kernels
            .store_entry_rows(
                &gpu.stream,
                src.ptr(),
                cells.len() as u32,
                len as u32,
                stride as u64,
                Some(cells_buf.ptr()),
                0,
                1,
                64,
                table_buf.ptr(),
                0,
                None,
                pool.ptr(),
                &geo,
            )
            .unwrap();
    }
    let got = ds4_rfs_read_bytes(&gpu, &pool, n_slots * entry_bytes);
    let mut expected = vec![0xFFu8; n_slots * entry_bytes];
    for (v, &cell) in cells.iter().enumerate() {
        let page = (cell / 64) as usize;
        let offset = (cell % 64) as usize;
        let slot = (table[page] & !CONVERTED) as usize;
        let row = &rows[v * stride..(v + 1) * stride];
        let mut want_row = vec![0u8; row_bytes];
        ares_quant::encode_row(ares_quant::KvFormat::Q8, row, &mut want_row).unwrap();
        let k_at = slot * entry_bytes + offset * row_bytes;
        let v_at = slot * entry_bytes + v_rows_off + offset * row_bytes;
        expected[k_at..k_at + row_bytes].copy_from_slice(&want_row);
        expected[v_at..v_at + row_bytes].copy_from_slice(&want_row);
    }
    assert_eq!(got, expected, "ratio-2 cells must stay inside their own page");
}

#[test]
fn store_entry_rows_exact_entry_writes_f16() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let geo = ds4_rfs_q8_geometry();
    let len = 512usize;
    let row_bytes = ares_cuda::CacheFormat::F16.row_bytes(len as u32) as usize;
    let entry_bytes = geo.exact_entry_bytes() as usize;
    assert_eq!(row_bytes, 1024);
    assert_eq!(entry_bytes, 262_144);
    let cells = [5u32, 130];
    let slots = [2u32, 4];
    let table = [slots[0], slots[1]];
    let n_slots = 6usize;

    let mut rows = vec![0.0f32; cells.len() * len];
    rows[..len].copy_from_slice(&values(len, 41));
    rows[len..2 * len].copy_from_slice(&values(len, 42));
    rows[0] = 1e6;
    rows[1] = -1e6;
    rows[len] = 70_000.0;
    rows[len + 1] = -70_000.0;

    let src = gpu.floats(&rows);
    let cells_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&cells));
    let table_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&table));
    let exact_pool = ds4_rfs_sentinel(&gpu, n_slots * entry_bytes);
    let conv_pool = ds4_rfs_sentinel(&gpu, 16);
    unsafe {
        gpu.kernels
            .store_entry_rows(
                &gpu.stream,
                src.ptr(),
                cells.len() as u32,
                len as u32,
                len as u64,
                Some(cells_buf.ptr()),
                0,
                1,
                128,
                table_buf.ptr(),
                0,
                Some(exact_pool.ptr()),
                conv_pool.ptr(),
                &geo,
            )
            .unwrap();
    }
    let got = ds4_rfs_read_bytes(&gpu, &exact_pool, n_slots * entry_bytes);
    let mut expected = vec![0xFFu8; n_slots * entry_bytes];
    for (v, &cell) in cells.iter().enumerate() {
        let slot = slots[v] as usize;
        let in_tile = cell as usize % 128;
        let row = &rows[v * len..(v + 1) * len];
        let mut want_row = vec![0u8; row_bytes];
        ares_quant::encode_row(ares_quant::KvFormat::F16, row, &mut want_row).unwrap();
        let k_at = slot * entry_bytes + in_tile * row_bytes;
        let v_at = slot * entry_bytes + 128 * row_bytes + in_tile * row_bytes;
        expected[k_at..k_at + row_bytes].copy_from_slice(&want_row);
        expected[v_at..v_at + row_bytes].copy_from_slice(&want_row);
        assert_eq!(&got[k_at..k_at + row_bytes], &want_row, "exact K row {v}");
        assert_eq!(&got[v_at..v_at + row_bytes], &want_row, "exact V row {v}");
    }
    assert!(got == expected, "exact pool differs from encode_row(F16)");
}

#[test]
fn index_key_store_uses_q4_key_table_layout() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let key_dim = 128usize;
    let slot_bytes = 32_768usize;
    let table_base = 1u32;
    let cells = [2u32, 130, 257];
    let slots = [4u32, 1, 3];
    let key_table = [999u32, slots[0], slots[1], slots[2]];
    let n_slots = 6usize;
    let n_vec = cells.len();
    let stride = key_dim + 12;

    let mut src_bytes = vec![0u8; n_vec * stride * 2];
    for v in 0..n_vec {
        for i in 0..key_dim {
            let pattern = ((v * 131 + i * 17 + 3) % 0x7b00) as u16;
            let at = (v * stride + i) * 2;
            src_bytes[at..at + 2].copy_from_slice(&pattern.to_le_bytes());
        }
    }
    let src = ds4_rfs_bytes(&gpu, &src_bytes);
    let cells_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&cells));
    let table_buf = ds4_rfs_bytes(&gpu, &ds4_rfs_words(&key_table));
    let key_pool = ds4_rfs_sentinel(&gpu, n_slots * slot_bytes);
    unsafe {
        gpu.kernels
            .store_index_keys(
                &gpu.stream,
                src.ptr(),
                n_vec as u32,
                key_dim as u32,
                stride as u64,
                128,
                Some(cells_buf.ptr()),
                table_buf.ptr(),
                table_base,
                key_pool.ptr(),
                slot_bytes as u64,
            )
            .unwrap();
    }
    let got = ds4_rfs_read_bytes(&gpu, &key_pool, n_slots * slot_bytes);
    let mut expected = vec![0xFFu8; n_slots * slot_bytes];
    for v in 0..n_vec {
        let cell = cells[v] as usize;
        let slot = key_table[table_base as usize + cell / 128] as usize;
        let at = slot * slot_bytes + (cell % 128) * key_dim * 2;
        let row = &src_bytes[v * stride * 2..v * stride * 2 + key_dim * 2];
        expected[at..at + key_dim * 2].copy_from_slice(row);
    }
    assert!(got == expected, "indexer key pool differs from the key_table layout");

    // cells = null: cell = v, both in the first page.
    {
        let n_vec = 2usize;
        let src2 = ds4_rfs_bytes(&gpu, &src_bytes[..n_vec * stride * 2]);
        let pool = ds4_rfs_sentinel(&gpu, n_slots * slot_bytes);
        unsafe {
            gpu.kernels
                .store_index_keys(
                    &gpu.stream,
                    src2.ptr(),
                    n_vec as u32,
                    key_dim as u32,
                    stride as u64,
                    128,
                    None,
                    table_buf.ptr(),
                    table_base,
                    pool.ptr(),
                    slot_bytes as u64,
                )
                .unwrap();
        }
        let got = ds4_rfs_read_bytes(&gpu, &pool, n_slots * slot_bytes);
        let mut expected = vec![0xFFu8; n_slots * slot_bytes];
        for v in 0..n_vec {
            let cell = v;
            let slot = key_table[table_base as usize + cell / 128] as usize;
            let at = slot * slot_bytes + (cell % 128) * key_dim * 2;
            let row = &src_bytes[v * stride * 2..v * stride * 2 + key_dim * 2];
            expected[at..at + key_dim * 2].copy_from_slice(row);
        }
        assert!(got == expected, "indexer key pool differs with cells = null");
    }
}

#[test]
fn finish_and_storage_reject_bad_arguments() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let x = gpu.empty(16);
    let rope = gpu.empty(16);
    let bad_finish = |len: u32,
                      stride: u64,
                      rope_dim: u32,
                      rope: Option<DevicePtr>,
                      quant: u32,
                      dst_f16: bool,
                      dst: Option<DevicePtr>|
     -> bool {
        unsafe {
            gpu.kernels
                .finish_f32(
                    &gpu.stream,
                    x.ptr(),
                    1,
                    len,
                    stride,
                    None,
                    0.0,
                    rope_dim,
                    1,
                    rope,
                    false,
                    quant,
                    dst_f16,
                    dst,
                    0,
                )
                .is_err()
        }
    };
    assert!(bad_finish(100, 128, 0, None, 0, false, None));
    assert!(bad_finish(2080, 2080, 0, None, 0, false, None));
    assert!(bad_finish(128, 128, 64, None, 0, false, None));
    assert!(bad_finish(128, 128, 16, Some(rope.ptr()), 0, false, None));
    assert!(bad_finish(128, 128, 0, None, 4, false, None));
    assert!(bad_finish(128, 128, 0, None, 0, true, None));
    assert!(bad_finish(128, 128, 0, None, 0, true, Some(x.ptr())));

    let mut geo = ds4_rfs_q8_geometry();
    geo.head_dim = 256;
    let src = gpu.empty(128);
    let table = gpu.empty(4);
    let pool = gpu.empty(16);
    let err = unsafe {
        gpu.kernels
            .store_entry_rows(
                &gpu.stream,
                src.ptr(),
                1,
                512,
                512,
                None,
                0,
                1,
                128,
                table.ptr(),
                0,
                None,
                pool.ptr(),
                &geo,
            )
            .is_err()
    };
    assert!(err);
    geo.head_dim = 4096;
    let err = unsafe {
        gpu.kernels
            .store_entry_rows(
                &gpu.stream,
                src.ptr(),
                1,
                4096,
                4096,
                None,
                0,
                1,
                128,
                table.ptr(),
                0,
                None,
                pool.ptr(),
                &geo,
            )
            .is_err()
    };
    assert!(err);
    let err = unsafe {
        gpu.kernels
            .store_index_keys(
                &gpu.stream,
                src.ptr(),
                1,
                128,
                128,
                128,
                None,
                table.ptr(),
                0,
                pool.ptr(),
                1024,
            )
            .is_err()
    };
    assert!(err);
}

// GPU tests of the DeepSeek-V4.1 compressor and indexer kernels (Phase 3),
// against local copies of the f64 formulas of
// `crates/model/src/deepseek41/reference/{mod,ops}.rs` (ares-cuda cannot depend
// on ares-model). Append to `crates/cuda/tests/ds4.rs`.

fn ci_upload_bytes(gpu: &Gpu, data: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(&gpu.device, data.len().max(16) as u64).unwrap();
    if !data.is_empty() {
        buffer.write(0, data).unwrap();
    }
    buffer
}

fn ci_upload_u32(gpu: &Gpu, data: &[u32]) -> DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    ci_upload_bytes(gpu, &bytes)
}

fn ci_upload_i32(gpu: &Gpu, data: &[i32]) -> DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    ci_upload_bytes(gpu, &bytes)
}

fn ci_empty_bytes(gpu: &Gpu, len: usize) -> DeviceBuffer {
    let bytes = len.max(16);
    let buffer = DeviceBuffer::new(&gpu.device, bytes as u64).unwrap();
    buffer.write(0, &vec![0xFFu8; bytes]).unwrap();
    buffer
}

fn ci_read_bytes(gpu: &Gpu, buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
    gpu.stream.synchronize().unwrap();
    let mut bytes = vec![0u8; len];
    buffer.read(0, &mut bytes).unwrap();
    bytes
}

fn ci_read_f32(gpu: &Gpu, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    bytes_f32(&ci_read_bytes(gpu, buffer, n * 4))
}

fn ci_read_u32(gpu: &Gpu, buffer: &DeviceBuffer, n: usize) -> Vec<u32> {
    let bytes = ci_read_bytes(gpu, buffer, n * 4);
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

// ---- f64 reference formulas of ops.rs / reference/mod.rs ----

fn ci_e2m1_round(x: f64) -> f64 {
    const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a >= 6.0 {
        return sign * 6.0;
    }
    let mut lo = 0usize;
    while lo + 1 < GRID.len() - 1 && GRID[lo + 1] <= a {
        lo += 1;
    }
    let dlo = a - GRID[lo];
    let dhi = GRID[lo + 1] - a;
    let take_hi = if dhi < dlo {
        true
    } else if dhi > dlo {
        false
    } else {
        lo & 1 == 1
    };
    sign * if take_hi { GRID[lo + 1] } else { GRID[lo] }
}

fn ci_fp4_pow2(values: &mut [f32]) {
    assert!(values.len().is_multiple_of(32));
    for group in values.chunks_exact_mut(32) {
        let amax =
            group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(6.0 * 2f64.powi(-126));
        let scale = 2f64.powf((amax / 6.0).log2().ceil());
        for v in group {
            let q = (f64::from(*v) / scale).clamp(-6.0, 6.0);
            *v = (ci_e2m1_round(q) * scale) as f32;
        }
    }
}

fn ci_rope_frequencies(
    dim: usize,
    original_context: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let mut freqs: Vec<f64> =
        (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
    if original_context > 0 {
        let corr = |rot: f64| -> f64 {
            dim as f64 * (original_context as f64 / (rot * std::f64::consts::TAU)).ln()
                / (2.0 * base.ln())
        };
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min((dim - 1) as f64);
        let den = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    freqs
}

fn ci_rope(x: &mut [f32], freqs: &[f64], pos: usize) {
    assert_eq!(x.len(), 2 * freqs.len());
    for (i, &freq) in freqs.iter().enumerate() {
        let angle = pos as f64 * freq;
        let (sin, cos) = angle.sin_cos();
        let x0 = f64::from(x[2 * i]);
        let x1 = f64::from(x[2 * i + 1]);
        x[2 * i] = (x0 * cos - x1 * sin) as f32;
        x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
    }
}

fn ci_rms_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sum: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let scale = 1.0 / (sum / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| (f64::from(v) * scale * f64::from(w)) as f32).collect()
}

fn ci_compress_pair(
    kv: &[f32],
    gate: &[f32],
    row0: usize,
    row1: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut l = vec![0.0f32; dim];
    for d in 0..dim {
        let s0 = f64::from(gate[row0 * dim + d]);
        let s1 = f64::from(gate[row1 * dim + d]);
        let m = s0.max(s1);
        let e0 = (s0 - m).exp();
        let e1 = (s1 - m).exp();
        let sum = e0 + e1;
        let acc =
            e0 / sum * f64::from(kv[row0 * dim + d]) + e1 / sum * f64::from(kv[row1 * dim + d]);
        l[d] = acc as f32;
    }
    ci_rms_row(&l, weight, eps)
}

fn ci_query_finish_ref(
    q: &[f32],
    rows: usize,
    n_head: usize,
    key_dim: usize,
    rope_dim: usize,
    positions: &[usize],
    freqs: &[f64],
) -> Vec<f32> {
    let mut out = vec![0.0f32; q.len()];
    for r in 0..rows {
        for h in 0..n_head {
            let base = (r * n_head + h) * key_dim;
            let mut head = q[base..base + key_dim].to_vec();
            ci_rope(&mut head[key_dim - rope_dim..], freqs, positions[r]);
            ci_fp4_pow2(&mut head);
            out[base..base + key_dim].copy_from_slice(&head);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ci_key_finish_ref(
    k: &[f32],
    k_norm: &[f32],
    rows: usize,
    key_dim: usize,
    rope_dim: usize,
    positions: &[usize],
    freqs: &[f64],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; k.len()];
    for r in 0..rows {
        let base = r * key_dim;
        let row = ci_rms_row(&k[base..base + key_dim], k_norm, eps);
        let mut row = row;
        ci_rope(&mut row[key_dim - rope_dim..], freqs, positions[r]);
        ci_fp4_pow2(&mut row);
        out[base..base + key_dim].copy_from_slice(&row);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ci_scores_ref_row(
    q: &[f32],
    w: &[f32],
    wscale: f32,
    keys: &[f32],
    n_head: usize,
    key_dim: usize,
    row: usize,
    n_cells: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_cells];
    let q_row = &q[row * n_head * key_dim..(row + 1) * n_head * key_dim];
    let w_row = &w[row * n_head..(row + 1) * n_head];
    for j in 0..n_cells {
        let kj = &keys[j * key_dim..(j + 1) * key_dim];
        let mut sum = 0.0f64;
        for h in 0..n_head {
            let qh = &q_row[h * key_dim..(h + 1) * key_dim];
            let mut dot = 0.0f64;
            for d in 0..key_dim {
                dot += f64::from(qh[d]) * f64::from(kj[d]);
            }
            if dot > 0.0 {
                sum += dot * f64::from(w_row[h]) * f64::from(wscale);
            }
        }
        out[j] = sum;
    }
    out
}

fn ci_candidate_mask_ref(scores: &[f32], topk_blocks: u32, words: usize) -> Vec<u32> {
    let nb = scores.len();
    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let mut mask = vec![0u32; words];
    for &b in order.iter().take((topk_blocks as usize).min(nb)) {
        if scores[b] > f32::NEG_INFINITY {
            mask[b / 32] |= 1u32 << (b % 32);
        }
    }
    mask
}

fn ci_select_ref(scores: &[f32], top_k: usize) -> Vec<u32> {
    let n = scores.len();
    let k = top_k.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let mut selected: Vec<u32> = order.into_iter().take(k).map(|i| i as u32).collect();
    selected.sort_unstable();
    selected
}

fn ci_make_key_pool(key_vals: &[f32], table_base: u32, pages: usize) -> (Vec<u8>, Vec<u32>) {
    let table_len = table_base as usize + pages;
    let mut table = vec![0u32; table_len];
    for page in 0..pages {
        table[table_base as usize + page] = (table_base as usize + page + 1) as u32;
    }
    let pool_slots = table_len + 1;
    let mut pool = vec![0u8; pool_slots * 32768];
    for cell in 0..key_vals.len() / 128 {
        let slot = table[table_base as usize + cell / 128] as usize;
        let base = slot * 32768 + (cell % 128) * 256;
        for e in 0..128 {
            let bits = ares_quant::f32_to_f16(key_vals[cell * 128 + e]);
            pool[base + e * 2..base + e * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    (pool, table)
}

// ---- compressor ----

#[test]
fn compressor_ratio_two_pools_and_keeps_partial_state() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (dim, ratio, total) = (512usize, 2u32, 5usize);
    let eps = 1e-5f32;
    let kv_vals = values(total * dim, 11);
    let gate_vals = values(total * dim, 12);
    let weight = values(dim, 13);
    let kv_all = gpu.floats(&kv_vals);
    let gate_all = gpu.floats(&gate_vals);
    let weight_buf = gpu.floats(&weight);
    let kv_state = gpu.empty(ratio as usize * dim);
    let score_state = gpu.empty(ratio as usize * dim);

    // p0 = 0, T = 1: partial block only, no latent row.
    let latent0 = gpu.empty(dim);
    unsafe {
        gpu.kernels
            .compress_pool(
                &gpu.stream,
                kv_all.ptr(),
                gate_all.ptr(),
                weight_buf.ptr(),
                kv_state.ptr(),
                score_state.ptr(),
                ratio,
                0,
                1,
                dim as u32,
                eps,
                latent0.ptr(),
            )
            .unwrap();
    }
    let got0 = gpu.read(&latent0, dim);
    assert!(got0.iter().all(|v| v.is_nan()), "p0=0 T=1 wrote a latent row");
    let state_kv = gpu.read(&kv_state, ratio as usize * dim);
    let state_sc = gpu.read(&score_state, ratio as usize * dim);
    assert_eq!(&state_kv[..dim], &kv_vals[..dim]);
    assert_eq!(&state_sc[..dim], &gate_vals[..dim]);

    // p0 = 1, T = 1: completes cell 0 from the carried slot and the new row.
    let latent1 = gpu.empty(dim);
    let byte1 = (dim * 4) as u64;
    unsafe {
        gpu.kernels
            .compress_pool(
                &gpu.stream,
                kv_all.ptr().offset(byte1),
                gate_all.ptr().offset(byte1),
                weight_buf.ptr(),
                kv_state.ptr(),
                score_state.ptr(),
                ratio,
                1,
                1,
                dim as u32,
                eps,
                latent1.ptr(),
            )
            .unwrap();
    }
    let got1 = gpu.read(&latent1, dim);
    let want0 = ci_compress_pair(&kv_vals, &gate_vals, 0, 1, dim, &weight, eps);
    assert!(rel_max(&got1, &want0.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5);
    let state_kv = gpu.read(&kv_state, ratio as usize * dim);
    let state_sc = gpu.read(&score_state, ratio as usize * dim);
    assert_eq!(&state_kv[..dim], &kv_vals[..dim]);
    assert_eq!(&state_kv[dim..2 * dim], &kv_vals[dim..2 * dim]);
    assert_eq!(&state_sc[..dim], &gate_vals[..dim]);
    assert_eq!(&state_sc[dim..2 * dim], &gate_vals[dim..2 * dim]);

    // p0 = 2, T = 3: completes cell 1 at position 3 and leaves position 4
    // in the partial state.
    let latent2 = gpu.empty(dim);
    let byte2 = (2 * dim * 4) as u64;
    unsafe {
        gpu.kernels
            .compress_pool(
                &gpu.stream,
                kv_all.ptr().offset(byte2),
                gate_all.ptr().offset(byte2),
                weight_buf.ptr(),
                kv_state.ptr(),
                score_state.ptr(),
                ratio,
                2,
                3,
                dim as u32,
                eps,
                latent2.ptr(),
            )
            .unwrap();
    }
    let got2 = gpu.read(&latent2, dim);
    let want1 = ci_compress_pair(&kv_vals, &gate_vals, 2, 3, dim, &weight, eps);
    assert!(rel_max(&got2, &want1.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5);
    let state_kv = gpu.read(&kv_state, ratio as usize * dim);
    let state_sc = gpu.read(&score_state, ratio as usize * dim);
    assert_eq!(&state_kv[..dim], &kv_vals[4 * dim..5 * dim]);
    assert_eq!(&state_kv[dim..2 * dim], &kv_vals[3 * dim..4 * dim]);
    assert_eq!(&state_sc[..dim], &gate_vals[4 * dim..5 * dim]);
    assert_eq!(&state_sc[dim..2 * dim], &gate_vals[3 * dim..4 * dim]);
}

#[test]
fn compressor_ratio_one_is_rmsnorm() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (rows, dim) = (4usize, 512usize);
    let eps = 1e-5f32;
    let kv_vals = values(rows * dim, 21);
    let weight = values(dim, 22);
    let kv_buf = gpu.floats(&kv_vals);
    let weight_buf = gpu.floats(&weight);
    let latent = gpu.empty(rows * dim);
    unsafe {
        gpu.kernels
            .compress_pool(
                &gpu.stream,
                kv_buf.ptr(),
                ares_cuda::DevicePtr::NULL,
                weight_buf.ptr(),
                ares_cuda::DevicePtr::NULL,
                ares_cuda::DevicePtr::NULL,
                1,
                7,
                rows as u32,
                dim as u32,
                eps,
                latent.ptr(),
            )
            .unwrap();
    }
    let got = gpu.read(&latent, rows * dim);
    for r in 0..rows {
        let want = ci_rms_row(&kv_vals[r * dim..(r + 1) * dim], &weight, eps);
        let got_row = &got[r * dim..(r + 1) * dim];
        assert!(rel_max(got_row, &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5);
    }
}

#[test]
fn compressor_ratio_two_supports_1024_columns() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (dim, rows) = (1024usize, 2usize);
    let eps = 1e-5f32;
    let kv_vals = values(rows * dim, 31);
    let gate_vals = values(rows * dim, 32);
    let weight = values(dim, 33);
    let kv_buf = gpu.floats(&kv_vals);
    let gate_buf = gpu.floats(&gate_vals);
    let weight_buf = gpu.floats(&weight);
    let kv_state = gpu.empty(2 * dim);
    let score_state = gpu.empty(2 * dim);
    let latent = gpu.empty(dim);
    unsafe {
        gpu.kernels
            .compress_pool(
                &gpu.stream,
                kv_buf.ptr(),
                gate_buf.ptr(),
                weight_buf.ptr(),
                kv_state.ptr(),
                score_state.ptr(),
                2,
                0,
                rows as u32,
                dim as u32,
                eps,
                latent.ptr(),
            )
            .unwrap();
    }
    let got = gpu.read(&latent, dim);
    let want = ci_compress_pair(&kv_vals, &gate_vals, 0, 1, dim, &weight, eps);
    assert!(rel_max(&got, &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5);
}

// ---- indexer rope and finishes ----

const CI_ROPE_BASE: f32 = 160_000.0;
const CI_ROPE_FACTOR: f32 = 16.0;
const CI_ROPE_ORIGINAL: u32 = 65_536;
const CI_ROPE_BETA_FAST: f32 = 32.0;
const CI_ROPE_BETA_SLOW: f32 = 1.0;

fn ci_comp_freqs() -> Vec<f64> {
    ci_rope_frequencies(
        64,
        CI_ROPE_ORIGINAL as usize,
        f64::from(CI_ROPE_BASE),
        f64::from(CI_ROPE_FACTOR),
        f64::from(CI_ROPE_BETA_FAST),
        f64::from(CI_ROPE_BETA_SLOW),
    )
}

#[test]
fn indexer_rope_table_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let positions = [0i32, 1, 1000, 131_072];
    let rows = positions.len();
    let pos_buf = ci_upload_i32(&gpu, &positions);
    let table = ci_empty_bytes(&gpu, rows * 32 * 8);
    unsafe {
        gpu.kernels
            .indexer_rope_table(
                &gpu.stream,
                pos_buf.ptr(),
                table.ptr(),
                64,
                rows as u32,
                CI_ROPE_BASE,
                CI_ROPE_FACTOR,
                CI_ROPE_ORIGINAL,
                CI_ROPE_BETA_FAST,
                CI_ROPE_BETA_SLOW,
            )
            .unwrap();
    }
    let got = ci_read_f32(&gpu, &table, rows * 64);
    let freqs = ci_comp_freqs();
    for (r, &pos) in positions.iter().enumerate() {
        for p in 0..32 {
            let angle = pos as f64 * freqs[p];
            let (sin, cos) = angle.sin_cos();
            let c = got[r * 64 + 2 * p];
            let s = got[r * 64 + 2 * p + 1];
            assert!((f64::from(c) - cos).abs() <= 1e-6, "cos row {r} p {p}");
            assert!((f64::from(s) - sin).abs() <= 1e-6, "sin row {r} p {p}");
        }
    }
}

fn ci_build_rope(gpu: &Gpu, positions: &[i32]) -> DeviceBuffer {
    let pos_buf = ci_upload_i32(gpu, positions);
    let table = ci_empty_bytes(gpu, positions.len() * 32 * 8);
    unsafe {
        gpu.kernels
            .indexer_rope_table(
                &gpu.stream,
                pos_buf.ptr(),
                table.ptr(),
                64,
                positions.len() as u32,
                CI_ROPE_BASE,
                CI_ROPE_FACTOR,
                CI_ROPE_ORIGINAL,
                CI_ROPE_BETA_FAST,
                CI_ROPE_BETA_SLOW,
            )
            .unwrap();
    }
    gpu.stream.synchronize().unwrap();
    table
}

#[test]
fn indexer_query_finish_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (rows, n_head, key_dim, rope_dim) = (3usize, 32usize, 128usize, 64usize);
    let positions = [0usize, 1, 37];
    let pos_i32 = positions.map(|p| p as i32);
    let rope = ci_build_rope(&gpu, &pos_i32);
    let q_vals = values(rows * n_head * key_dim, 41);
    let q_buf = gpu.floats(&q_vals);
    let out = gpu.empty(rows * n_head * key_dim);
    unsafe {
        gpu.kernels
            .indexer_query_finish(
                &gpu.stream,
                q_buf.ptr(),
                rope.ptr(),
                out.ptr(),
                rows as u32,
                n_head as u32,
                key_dim as u32,
                rope_dim as u32,
            )
            .unwrap();
    }
    let got = gpu.read(&out, rows * n_head * key_dim);
    let want =
        ci_query_finish_ref(&q_vals, rows, n_head, key_dim, rope_dim, &positions, &ci_comp_freqs());
    assert!(rel_max(&got, &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5);

    // In place is allowed.
    let in_place = gpu.floats(&q_vals);
    unsafe {
        gpu.kernels
            .indexer_query_finish(
                &gpu.stream,
                in_place.ptr(),
                rope.ptr(),
                in_place.ptr(),
                rows as u32,
                n_head as u32,
                key_dim as u32,
                rope_dim as u32,
            )
            .unwrap();
    }
    let got_in_place = gpu.read(&in_place, rows * n_head * key_dim);
    assert!(
        rel_max(&got_in_place, &want.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) <= 1e-5
    );
}

#[test]
fn indexer_key_finish_writes_f16_keys_to_pool() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let (rows, key_dim, rope_dim) = (5usize, 128usize, 64usize);
    let (cell0, ratio, table_base) = (126u32, 2u32, 3u32);
    let eps = 1e-5f32;
    let positions: Vec<usize> = (0..rows).map(|r| (cell0 as usize + r) * ratio as usize).collect();
    let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
    let rope = ci_build_rope(&gpu, &pos_i32);
    let k_vals = values(rows * key_dim, 51);
    let k_norm = values(key_dim, 52);
    let k_buf = gpu.floats(&k_vals);
    let norm_buf = gpu.floats(&k_norm);
    let mut table = vec![0u32; table_base as usize + 2];
    table[table_base as usize] = 7;
    table[table_base as usize + 1] = 11;
    let table_buf = ci_upload_u32(&gpu, &table);
    let pool_slots = 12usize;
    let pool = ci_empty_bytes(&gpu, pool_slots * 32768);
    unsafe {
        gpu.kernels
            .indexer_key_finish(
                &gpu.stream,
                k_buf.ptr(),
                norm_buf.ptr(),
                rope.ptr(),
                table_buf.ptr(),
                pool.ptr(),
                table_base,
                cell0,
                128,
                rows as u32,
                key_dim as u32,
                rope_dim as u32,
                eps,
            )
            .unwrap();
    }
    let got = ci_read_bytes(&gpu, &pool, pool_slots * 32768);
    let want = ci_key_finish_ref(
        &k_vals,
        &k_norm,
        rows,
        key_dim,
        rope_dim,
        &positions,
        &ci_comp_freqs(),
        eps,
    );
    for r in 0..rows {
        let cell = cell0 as usize + r;
        let page = cell / 128;
        let slot = table[table_base as usize + page] as usize;
        let base = slot * 32768 + (cell % 128) * 256;
        for e in 0..128 {
            let got_bits = u16::from_le_bytes([got[base + e * 2], got[base + e * 2 + 1]]);
            let want_bits = ares_quant::f32_to_f16(want[r * 128 + e]);
            assert_eq!(
                got_bits,
                want_bits,
                "cell {cell} e {e}: {} vs {}",
                ares_quant::f16_to_f32(got_bits),
                ares_quant::f16_to_f32(want_bits)
            );
        }
    }
    // Cells of the targeted slots outside the written cells keep the 0xFF poison.
    assert!(got[7 * 32768] == 0xFF && got[7 * 32768 + 1] == 0xFF);
    let next_cell = (cell0 as usize + rows - 128) % 128; // cell 131 -> offset 3 in page 1
    let untouched = 11 * 32768 + next_cell * 256;
    assert!(got[untouched] == 0xFF && got[untouched + 1] == 0xFF);
}

// ---- indexer scores, candidates and selection ----

fn ci_score_fixture(
    rows: usize,
    max_cells: usize,
    seed: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>, Vec<u32>) {
    let n_head = 32usize;
    let key_dim = 128usize;
    let mut q = values(rows * n_head * key_dim, seed);
    for chunk in q.chunks_exact_mut(32) {
        ci_fp4_pow2(chunk);
    }
    for v in &mut q {
        *v = ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v));
    }
    let mut keys = values(max_cells * key_dim, seed + 1);
    for chunk in keys.chunks_exact_mut(32) {
        ci_fp4_pow2(chunk);
    }
    for v in &mut keys {
        *v = ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v));
    }
    if max_cells >= 2 {
        keys.copy_within(0..key_dim, key_dim);
    }
    if max_cells >= 12 {
        keys.copy_within(10 * key_dim..11 * key_dim, 11 * key_dim);
    }
    let mut w = values(rows * n_head, seed + 2);
    if !w.is_empty() {
        w[0] = -0.75;
        if w.len() > 5 {
            w[5] = 0.0;
        }
        if w.len() > 7 {
            w[7] = 1.25;
        }
    }
    let pages = max_cells.div_ceil(128);
    let (pool, table) = ci_make_key_pool(&keys, 2, pages);
    (q, w, keys, pool, table)
}

#[test]
fn indexer_scores_match_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let rows = 3usize;
    let n_cells = [1usize, 137, 5000];
    let max_cells = 5000usize;
    let stride = max_cells;
    let (q_vals, w_vals, keys, pool, table) = ci_score_fixture(rows, max_cells, 71);
    let q_buf = gpu.floats(&q_vals);
    let w_buf = gpu.floats(&w_vals);
    let pool_buf = ci_upload_bytes(&gpu, &pool);
    let table_buf = ci_upload_u32(&gpu, &table);
    let n_cells_u32: Vec<u32> = n_cells.iter().map(|&n| n as u32).collect();
    let n_cells_buf = ci_upload_u32(&gpu, &n_cells_u32);
    let scores = gpu.empty(rows * stride);
    let wscale = 0.015625f32; // 1 / sqrt(128) / sqrt(32)
    unsafe {
        gpu.kernels
            .indexer_score(
                &gpu.stream,
                q_buf.ptr(),
                w_buf.ptr(),
                wscale,
                pool_buf.ptr(),
                table_buf.ptr(),
                2,
                128,
                128,
                32,
                n_cells_buf.ptr(),
                None,
                8,
                0,
                rows as u32,
                max_cells as u32,
                scores.ptr(),
                stride as u32,
            )
            .unwrap();
    }
    let got = gpu.read(&scores, rows * stride);
    for r in 0..rows {
        let want = ci_scores_ref_row(&q_vals, &w_vals, wscale, &keys, 32, 128, r, n_cells[r]);
        let got_row = &got[r * stride..r * stride + n_cells[r]];
        assert!(rel_max(got_row, &want) <= 1e-3, "score row {r}");
    }
    // Cells past n_cells are not written (poisoned NaN stays).
    assert!(got[stride + n_cells[1]].is_nan());
}

#[test]
fn indexer_scores_candidate_mask() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let rows = 1usize;
    let n_cells = [1000usize];
    let max_cells = 1000usize;
    let (q_vals, w_vals, keys, pool, table) = ci_score_fixture(rows, max_cells, 81);
    let q_buf = gpu.floats(&q_vals);
    let w_buf = gpu.floats(&w_vals);
    let pool_buf = ci_upload_bytes(&gpu, &pool);
    let table_buf = ci_upload_u32(&gpu, &table);
    let n_cells_u32 = [n_cells[0] as u32];
    let n_cells_buf = ci_upload_u32(&gpu, &n_cells_u32);
    let nb = n_cells[0].div_ceil(8);
    let mask_words = nb.div_ceil(32);
    let mut mask_host = vec![0u32; mask_words];
    for b in 0..nb {
        if b % 3 != 1 {
            mask_host[b / 32] |= 1u32 << (b % 32);
        }
    }
    let mask_buf = ci_upload_u32(&gpu, &mask_host);
    let scores = gpu.empty(max_cells);
    let wscale = 0.015625f32;
    unsafe {
        gpu.kernels
            .indexer_score(
                &gpu.stream,
                q_buf.ptr(),
                w_buf.ptr(),
                wscale,
                pool_buf.ptr(),
                table_buf.ptr(),
                2,
                128,
                128,
                32,
                n_cells_buf.ptr(),
                Some(mask_buf.ptr()),
                8,
                mask_words as u32,
                rows as u32,
                max_cells as u32,
                scores.ptr(),
                max_cells as u32,
            )
            .unwrap();
    }
    let got = gpu.read(&scores, max_cells);
    let want = ci_scores_ref_row(&q_vals, &w_vals, wscale, &keys, 32, 128, 0, n_cells[0]);
    for cell in 0..n_cells[0] {
        let block = cell / 8;
        let keep = (mask_host[block / 32] >> (block % 32)) & 1 != 0;
        if keep {
            assert!((f64::from(got[cell]) - want[cell]).abs() <= 1e-3 * want[cell].abs().max(1.0));
        } else {
            assert!(got[cell].is_infinite() && got[cell] < 0.0, "cell {cell}");
        }
    }
}

#[test]
fn candidate_block_max_pins_last_block() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let rows = 2usize;
    let n_cells = [17u32, 16u32];
    let stride = 17usize;
    let block = 8u32;
    let block_stride = 3usize;
    let mut scores_vals = values(rows * stride, 91);
    // Make the last block's own cells small, so the pinned +INFINITY is visible.
    scores_vals[16] = -100.0;
    scores_vals[stride + 8] = -50.0;
    scores_vals[stride + 15] = -40.0;
    let scores = gpu.floats(&scores_vals);
    let n_cells_buf = ci_upload_u32(&gpu, &n_cells);
    let out = gpu.empty(rows * block_stride);
    unsafe {
        gpu.kernels
            .candidate_max(
                &gpu.stream,
                scores.ptr(),
                n_cells_buf.ptr(),
                out.ptr(),
                rows as u32,
                stride as u32,
                block_stride as u32,
                block,
            )
            .unwrap();
    }
    let got = gpu.read(&out, rows * block_stride);
    for r in 0..rows {
        let n = n_cells[r] as usize;
        let nb = n.div_ceil(block as usize);
        for b in 0..nb {
            let mut want = f32::NEG_INFINITY;
            for p in b * block as usize..((b + 1) * block as usize).min(n) {
                want = want.max(scores_vals[r * stride + p]);
            }
            if b == (n - 1) / block as usize {
                want = f32::INFINITY;
            }
            assert_eq!(got[r * block_stride + b].to_bits(), want.to_bits());
        }
    }
}

fn ci_check_candidate_blocks(gpu: &Gpu, rows_scores: &[Vec<f32>], topk_blocks: u32) {
    let nrows = rows_scores.len();
    let max_nb = rows_scores.iter().map(Vec::len).max().unwrap_or(0);
    let block_stride = max_nb.max(1);
    let mask_stride = max_nb.div_ceil(32).max(1);
    let mut flat = vec![0.0f32; nrows * block_stride];
    let mut n_blocks = vec![0u32; nrows];
    for (r, row) in rows_scores.iter().enumerate() {
        n_blocks[r] = row.len() as u32;
        flat[r * block_stride..r * block_stride + row.len()].copy_from_slice(row);
    }
    let scores_buf = gpu.floats(&flat);
    let n_blocks_buf = ci_upload_u32(gpu, &n_blocks);
    let mask_buf = ci_empty_bytes(gpu, nrows * mask_stride * 4);
    unsafe {
        gpu.kernels
            .candidate_blocks(
                &gpu.stream,
                scores_buf.ptr(),
                n_blocks_buf.ptr(),
                mask_buf.ptr(),
                nrows as u32,
                block_stride as u32,
                topk_blocks,
                mask_stride as u32,
            )
            .unwrap();
    }
    let got = ci_read_u32(gpu, &mask_buf, nrows * mask_stride);
    for (r, row) in rows_scores.iter().enumerate() {
        let want = ci_candidate_mask_ref(row, topk_blocks, mask_stride);
        assert_eq!(
            &got[r * mask_stride..(r + 1) * mask_stride],
            want.as_slice(),
            "row {r} topk {topk_blocks}"
        );
    }
}

#[test]
fn candidate_blocks_match_reference_with_ties_negatives_and_neg_inf() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let neg_inf = f32::NEG_INFINITY;
    let small: Vec<Vec<f32>> = vec![
        vec![5.0],
        vec![2.0, neg_inf],
        vec![3.0, 3.0, -1.0],
        vec![-4.0, -4.0, 0.0, neg_inf, 1.5],
        vec![neg_inf, neg_inf, neg_inf],
        (0..8).map(|i| ((i * 5) % 7) as f32 - 3.0).collect(),
        (0..17).map(|i| if i % 4 == 0 { 2.0 } else { ((i * 3) % 5) as f32 - 2.5 }).collect(),
    ];
    for topk in [1u32, 2, 3, 2048] {
        ci_check_candidate_blocks(&gpu, &small, topk);
    }
    let make_large = |nb: usize, salt: usize| -> Vec<f32> {
        (0..nb)
            .map(|i| {
                if i % 13 == salt % 13 {
                    neg_inf
                } else if i % 11 == 0 {
                    3.5
                } else {
                    ((i * 37 + salt) % 1009) as f32 / 7.0 - 70.0
                }
            })
            .collect()
    };
    let large = vec![make_large(20_000, 1), make_large(131_072, 2)];
    ci_check_candidate_blocks(&gpu, &large, 2048);
}

fn ci_check_select(gpu: &Gpu, rows: &[Vec<f32>], top_k: u32) {
    let nrows = rows.len();
    let max_n = rows.iter().map(Vec::len).max().unwrap_or(0);
    let stride = max_n.max(1);
    let cell_stride = top_k as usize;
    let mut flat = vec![0.0f32; nrows * stride];
    let mut n_cells = vec![0u32; nrows];
    for (r, row) in rows.iter().enumerate() {
        n_cells[r] = row.len() as u32;
        flat[r * stride..r * stride + row.len()].copy_from_slice(row);
    }
    let scores_buf = gpu.floats(&flat);
    let n_cells_buf = ci_upload_u32(gpu, &n_cells);
    let cells_buf = ci_empty_bytes(gpu, nrows * cell_stride * 4);
    let counts_buf = ci_empty_bytes(gpu, nrows * 4);
    unsafe {
        gpu.kernels
            .select_cells(
                &gpu.stream,
                scores_buf.ptr(),
                n_cells_buf.ptr(),
                cells_buf.ptr(),
                counts_buf.ptr(),
                nrows as u32,
                stride as u32,
                top_k,
                cell_stride as u32,
            )
            .unwrap();
    }
    let got_counts = ci_read_u32(gpu, &counts_buf, nrows);
    let got_cells = ci_read_u32(gpu, &cells_buf, nrows * cell_stride);
    for (r, row) in rows.iter().enumerate() {
        let want = ci_select_ref(row, top_k as usize);
        assert_eq!(got_counts[r] as usize, want.len(), "row {r} count");
        assert_eq!(
            &got_cells[r * cell_stride..r * cell_stride + want.len()],
            want.as_slice(),
            "row {r} cells"
        );
    }
}

#[test]
fn selection_matches_reference_for_negative_and_tied_scores() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let neg_inf = f32::NEG_INFINITY;
    let rows: Vec<Vec<f32>> = vec![
        vec![neg_inf],
        vec![-3.25; 100],
        (0..511).map(|i| ((i * 7) % 19) as f32 - 9.0).collect(),
        vec![-1.0; 512],
        vec![4.0; 513],
        (0..5000)
            .map(|i| {
                if i % 17 == 0 {
                    neg_inf
                } else if i % 5 == 0 {
                    2.0
                } else {
                    ((i * 37 + 5) % 1009) as f32 - 504.5
                }
            })
            .collect(),
        (0..131_072)
            .map(|i| {
                if i % 29 == 0 {
                    neg_inf
                } else if i % 7 == 0 {
                    -1.5
                } else {
                    ((i * 37 + 9) % 1009) as f32 / 4.0 - 126.0
                }
            })
            .collect(),
    ];
    ci_check_select(&gpu, &rows, 512);
}

#[test]
fn indexer_candidate_mask_layer_above_candidate_source() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let rows = 1usize;
    let n = 5000usize;
    let stride = n;
    let (q_vals, w_vals, keys, pool, table) = ci_score_fixture(rows, n, 101);
    let q2 = {
        let mut v = values(32 * 128, 201);
        for chunk in v.chunks_exact_mut(32) {
            ci_fp4_pow2(chunk);
        }
        for x in &mut v {
            *x = ares_quant::f16_to_f32(ares_quant::f32_to_f16(*x));
        }
        v
    };
    let w2 = values(32, 203);
    let q_buf = gpu.floats(&q_vals);
    let w_buf = gpu.floats(&w_vals);
    let q2_buf = gpu.floats(&q2);
    let w2_buf = gpu.floats(&w2);
    let pool_buf = ci_upload_bytes(&gpu, &pool);
    let table_buf = ci_upload_u32(&gpu, &table);
    let n_cells_buf = ci_upload_u32(&gpu, &[n as u32]);
    let wscale = 0.015625f32;

    // Candidate source layer (20): scores without mask.
    let scores20 = gpu.empty(stride);
    unsafe {
        gpu.kernels
            .indexer_score(
                &gpu.stream,
                q_buf.ptr(),
                w_buf.ptr(),
                wscale,
                pool_buf.ptr(),
                table_buf.ptr(),
                2,
                128,
                128,
                32,
                n_cells_buf.ptr(),
                None,
                8,
                0,
                rows as u32,
                n as u32,
                scores20.ptr(),
                stride as u32,
            )
            .unwrap();
    }
    let block = 8u32;
    let nb = n.div_ceil(block as usize);
    let block_stride = nb;
    let block_scores = gpu.empty(nb);
    unsafe {
        gpu.kernels
            .candidate_max(
                &gpu.stream,
                scores20.ptr(),
                n_cells_buf.ptr(),
                block_scores.ptr(),
                rows as u32,
                stride as u32,
                block_stride as u32,
                block,
            )
            .unwrap();
    }
    let nb_u32 = [nb as u32];
    let nb_buf = ci_upload_u32(&gpu, &nb_u32);
    let mask_stride = nb.div_ceil(32);
    let mask = ci_empty_bytes(&gpu, mask_stride * 4);
    let topk_blocks = 200u32;
    unsafe {
        gpu.kernels
            .candidate_blocks(
                &gpu.stream,
                block_scores.ptr(),
                nb_buf.ptr(),
                mask.ptr(),
                rows as u32,
                block_stride as u32,
                topk_blocks,
                mask_stride as u32,
            )
            .unwrap();
    }
    let block_scores_got = ci_read_f32(&gpu, &block_scores, nb);
    let mask_got = ci_read_u32(&gpu, &mask, mask_stride);
    assert_eq!(mask_got, ci_candidate_mask_ref(&block_scores_got, topk_blocks, mask_stride));

    // Later layer (> 20): its own query/weights, masked by the layer 20 mask.
    let scores21 = gpu.empty(stride);
    unsafe {
        gpu.kernels
            .indexer_score(
                &gpu.stream,
                q2_buf.ptr(),
                w2_buf.ptr(),
                wscale,
                pool_buf.ptr(),
                table_buf.ptr(),
                2,
                128,
                128,
                32,
                n_cells_buf.ptr(),
                Some(mask.ptr()),
                8,
                mask_stride as u32,
                rows as u32,
                n as u32,
                scores21.ptr(),
                stride as u32,
            )
            .unwrap();
    }
    let got21 = ci_read_f32(&gpu, &scores21, n);
    let ref21 = ci_scores_ref_row(&q2, &w2, wscale, &keys, 32, 128, 0, n);
    for cell in 0..n {
        let b = cell / block as usize;
        let keep = (mask_got[b / 32] >> (b % 32)) & 1 != 0;
        if keep {
            assert!(
                (f64::from(got21[cell]) - ref21[cell]).abs() <= 1e-3 * ref21[cell].abs().max(1.0)
            );
        } else {
            assert!(got21[cell].is_infinite() && got21[cell] < 0.0, "cell {cell}");
        }
    }

    // Top-512 of the masked layer: the kernel and the reference agree.
    let cells_buf = ci_empty_bytes(&gpu, 512 * 4);
    let counts_buf = ci_empty_bytes(&gpu, 4);
    unsafe {
        gpu.kernels
            .select_cells(
                &gpu.stream,
                scores21.ptr(),
                n_cells_buf.ptr(),
                cells_buf.ptr(),
                counts_buf.ptr(),
                rows as u32,
                stride as u32,
                512,
                512,
            )
            .unwrap();
    }
    let count = ci_read_u32(&gpu, &counts_buf, 1)[0] as usize;
    let got_cells = ci_read_u32(&gpu, &cells_buf, 512);
    let want_cells = ci_select_ref(&got21, 512);
    assert_eq!(count, 512);
    assert_eq!(&got_cells[..count], want_cells.as_slice());
}

// The attention block: sparse window and selected compressed cells over q8 and
// f16 pools with sinks, the merge of pieces, far copies and the reference finish.
mod ds4_attention_tests {
    use ares_cuda::{
        AttnItem, AttnRow, CacheFormat, CacheGeometry, DeepSeek41Kernels, Device, DeviceBuffer,
        DevicePtr, Stream,
    };
    use ares_quant::{KvFormat, decode_row, encode_row};

    use crate::common::{bytes_f32, download, gpus, rel_max, u32_bytes, upload, upload_f32};

    const D: usize = 512;
    const HEADS: usize = 64;
    const WINDOW: usize = 128;
    const ITEM_CONVERTED: u32 = 1;
    const ITEM_CAUSAL: u32 = 2;
    const ITEM_SLIDING: u32 = 16;

    struct AttnGpu {
        device: Device,
        stream: Stream,
        kernels: DeepSeek41Kernels,
    }

    impl AttnGpu {
        fn new(device: &Device) -> Self {
            let device = device.clone();
            let stream = Stream::new(&device, 0).unwrap();
            let kernels = DeepSeek41Kernels::load(&device).unwrap();
            Self { device, stream, kernels }
        }

        fn zeros_f32(&self, n: usize) -> DeviceBuffer {
            let bytes = (n * 4).max(16);
            let buffer = DeviceBuffer::new(&self.device, bytes as u64).unwrap();
            buffer.write(0, &vec![0u8; bytes]).unwrap();
            buffer
        }

        fn read_f32(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
            self.stream.synchronize().unwrap();
            bytes_f32(&download(buffer, n * 4))
        }
    }

    fn attn_values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i * 37 + seed * 101 + (i / 7) * 13) % 1009) as f32 / 1009.0 - 0.5;
                x * 1.5 + (((i * 17 + seed) % 23) as f32 - 11.0) * 0.01
            })
            .collect()
    }

    fn attn_rope_freqs(
        dim: usize,
        base: f64,
        original_context: usize,
        factor: f64,
        beta_fast: f64,
        beta_slow: f64,
    ) -> Vec<f64> {
        let mut freqs: Vec<f64> =
            (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / dim as f64)).collect();
        if original_context > 0 {
            let corr = |rot: f64| -> f64 {
                dim as f64 * (original_context as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * base.ln())
            };
            let low = corr(beta_fast).floor().max(0.0);
            let high = corr(beta_slow).ceil().min((dim - 1) as f64);
            let den = (high - low).max(1e-3);
            for (i, f) in freqs.iter_mut().enumerate() {
                let ramp = ((i as f64 - low) / den).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *f = *f / factor * (1.0 - smooth) + *f * smooth;
            }
        }
        freqs
    }

    fn attn_rope_f32(x: &mut [f32], freqs: &[f64], pos: usize, inverse: bool) {
        assert_eq!(x.len(), 2 * freqs.len());
        let sign = if inverse { -1.0 } else { 1.0 };
        for (i, &freq) in freqs.iter().enumerate() {
            let angle = pos as f64 * freq * sign;
            let (sin, cos) = angle.sin_cos();
            let x0 = f64::from(x[2 * i]);
            let x1 = f64::from(x[2 * i + 1]);
            x[2 * i] = (x0 * cos - x1 * sin) as f32;
            x[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
        }
    }

    fn attn_e4m3_round(x: f32) -> f32 {
        let x = f64::from(x).clamp(-448.0, 448.0);
        if x == 0.0 {
            return x as f32;
        }
        let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
        let a = x.abs();
        if a < 2f64.powi(-6) {
            let q = (a * 512.0).round_ties_even().clamp(0.0, 8.0);
            return (sign * q * 2f64.powi(-9)) as f32;
        }
        let mut exp = a.log2().floor() as i32;
        let scaled = a * 2f64.powi(3 - exp);
        let mut m = scaled.round_ties_even() as i32;
        if m == 16 {
            exp += 1;
            m = 8;
        }
        if exp > 8 {
            return (sign * 448.0) as f32;
        }
        if exp == 8 && m > 14 {
            m = 14;
        }
        let value = f64::from(m) / 8.0 * 2f64.powi(exp);
        (sign * value) as f32
    }

    fn attn_e2m1_round(x: f64) -> f64 {
        const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
        let a = x.abs();
        if a >= 6.0 {
            return sign * 6.0;
        }
        let mut lo = 0usize;
        while lo + 1 < GRID.len() - 1 && GRID[lo + 1] <= a {
            lo += 1;
        }
        let dlo = a - GRID[lo];
        let dhi = GRID[lo + 1] - a;
        let take_hi = if dhi < dlo {
            true
        } else if dhi > dlo {
            false
        } else {
            lo & 1 == 1
        };
        sign * if take_hi { GRID[lo + 1] } else { GRID[lo] }
    }

    fn attn_fp8_round(values: &mut [f32], block: usize) {
        assert!(block > 0 && values.len().is_multiple_of(block));
        for group in values.chunks_exact_mut(block) {
            let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs())).max(1e-4);
            let scale = 2f64.powf((amax / 448.0).log2().ceil());
            for v in group {
                let scaled = (f64::from(*v) / scale).clamp(-448.0, 448.0) as f32;
                *v = (f64::from(attn_e4m3_round(scaled)) * scale) as f32;
            }
        }
    }

    fn attn_fp4_round(values: &mut [f32], block: usize, e4m3_scale: bool) {
        assert!(block > 0 && values.len().is_multiple_of(block));
        for group in values.chunks_exact_mut(block) {
            let amax = group.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
            let scale = if e4m3_scale {
                let amax = amax.max(6.0 * 2f64.powi(-9));
                f64::from(attn_e4m3_round((amax / 6.0) as f32))
            } else {
                let amax = amax.max(6.0 * 2f64.powi(-126));
                2f64.powf((amax / 6.0).log2().ceil())
            };
            for v in group {
                let q = (f64::from(*v) / scale).clamp(-6.0, 6.0);
                *v = (attn_e2m1_round(q) * scale) as f32;
            }
        }
    }

    fn kv_format(fmt: CacheFormat) -> KvFormat {
        match fmt {
            CacheFormat::F16 => KvFormat::F16,
            CacheFormat::Q8 => KvFormat::Q8,
            _ => panic!("the DeepSeek-V4.1 tests use q8 and f16"),
        }
    }

    fn attn_geo(fmt: CacheFormat) -> CacheGeometry {
        CacheGeometry {
            k: fmt,
            v: fmt,
            head_dim: D as u32,
            kv_heads: 1,
            kv_total: 1,
            first_kv_head: 0,
            q_per_kv: HEADS as u32,
        }
    }

    struct AttnStore {
        geo: CacheGeometry,
        conv: Vec<u8>,
        exact: Vec<u8>,
        tables: Vec<u32>,
    }

    impl AttnStore {
        fn new(fmt: CacheFormat) -> Self {
            Self { geo: attn_geo(fmt), conv: Vec::new(), exact: Vec::new(), tables: Vec::new() }
        }

        fn add_converted(&mut self) -> usize {
            let entry = self.geo.converted_entry_bytes() as usize;
            let slot = self.conv.len() / entry;
            assert!(slot < 0x2000_0000);
            self.conv.resize(self.conv.len() + entry, 0);
            self.tables.push(0x8000_0000 | slot as u32);
            self.tables.len() - 1
        }

        fn add_exact(&mut self) -> usize {
            let entry = self.geo.exact_entry_bytes() as usize;
            let slot = self.exact.len() / entry;
            assert!(slot < 0x2000_0000);
            self.exact.resize(self.exact.len() + entry, 0);
            self.tables.push(slot as u32);
            self.tables.len() - 1
        }

        fn put(&mut self, table_index: usize, cell_local: usize, values: &[f32]) {
            assert_eq!(values.len(), D);
            let cell = cell_local % 128;
            let entry = self.tables[table_index];
            if entry & 0x8000_0000 != 0 {
                let fmt = kv_format(self.geo.k);
                let rb = self.geo.k.row_bytes(D as u32) as usize;
                let mut enc = vec![0u8; rb];
                encode_row(fmt, values, &mut enc).unwrap();
                let slot = (entry & 0x3fff_ffff) as usize;
                let base = slot * self.geo.converted_entry_bytes() as usize;
                let k_at = base + cell * rb;
                let v_at = base + 128 * rb + cell * rb;
                self.conv[k_at..k_at + rb].copy_from_slice(&enc);
                self.conv[v_at..v_at + rb].copy_from_slice(&enc);
            } else {
                assert_eq!(self.geo.k, CacheFormat::F16);
                let rb = 2 * D;
                let mut enc = vec![0u8; rb];
                encode_row(KvFormat::F16, values, &mut enc).unwrap();
                let slot = (entry & 0x3fff_ffff) as usize;
                let base = slot * self.geo.exact_entry_bytes() as usize;
                let k_at = base + cell * rb;
                let v_at = base + 128 * rb + cell * rb;
                self.exact[k_at..k_at + rb].copy_from_slice(&enc);
                self.exact[v_at..v_at + rb].copy_from_slice(&enc);
            }
        }

        fn decoded(&self, table_index: usize, cell_local: usize) -> Vec<f32> {
            let cell = cell_local % 128;
            let entry = self.tables[table_index];
            let mut out = vec![0.0f32; D];
            if entry & 0x8000_0000 != 0 {
                let fmt = kv_format(self.geo.k);
                let rb = self.geo.k.row_bytes(D as u32) as usize;
                let slot = (entry & 0x3fff_ffff) as usize;
                let at = slot * self.geo.converted_entry_bytes() as usize + cell * rb;
                decode_row(fmt, &self.conv[at..at + rb], &mut out).unwrap();
            } else {
                let slot = (entry & 0x3fff_ffff) as usize;
                let rb = 2 * D;
                let at = slot * self.geo.exact_entry_bytes() as usize + cell * rb;
                decode_row(KvFormat::F16, &self.exact[at..at + rb], &mut out).unwrap();
            }
            out
        }
    }

    #[derive(Clone, Debug)]
    struct RowCase {
        pos: u32,
        sel: Vec<usize>,
        split: bool,
    }

    struct PlanData {
        items: Vec<AttnItem>,
        ranges: Vec<u32>,
        rows: Vec<AttnRow>,
        slots: u32,
    }

    fn contiguous_ranges(cells: &[usize]) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        if cells.is_empty() {
            return out;
        }
        let mut start = cells[0];
        let mut prev = cells[0];
        for &cell in &cells[1..] {
            if cell == prev + 1 {
                prev = cell;
            } else {
                out.push((start as u32, (prev + 1) as u32));
                start = cell;
                prev = cell;
            }
        }
        out.push((start as u32, (prev + 1) as u32));
        out
    }

    fn build_plan(cases: &[RowCase], win_table: u32, comp_table: u32, converted: bool) -> PlanData {
        let mut plan =
            PlanData { items: Vec::new(), ranges: Vec::new(), rows: Vec::new(), slots: 0 };
        let mut next_slot = 0u32;
        for (r, case) in cases.iter().enumerate() {
            let row0 = r as u32;
            let base_flags = if converted { ITEM_CONVERTED } else { 0 };
            let row_slot = next_slot;
            let mut piece = 0u32;
            let win_off = plan.ranges.len() as u32;
            plan.ranges.extend([0, case.pos + 1, 0]);
            plan.items.push(AttnItem {
                table: win_table,
                row0,
                n_rows: 1,
                kv_head: 0,
                ranges_off: win_off,
                n_ranges: 1,
                total: case.pos + 1,
                flags: base_flags | ITEM_CAUSAL | ITEM_SLIDING,
                slot: piece,
                swap_tile: 0,
                swap_entry: 0,
                window: WINDOW as u32,
            });
            piece += 1;
            if !case.sel.is_empty() {
                let mut sel = case.sel.clone();
                sel.sort_unstable();
                sel.dedup();
                let parts: Vec<Vec<usize>> = if case.split && sel.len() >= 2 {
                    let mid = sel.len() / 2;
                    vec![sel[..mid].to_vec(), sel[mid..].to_vec()]
                } else {
                    vec![sel]
                };
                for part in parts {
                    let ranges_vec = contiguous_ranges(&part);
                    let ranges_off = plan.ranges.len() as u32;
                    let mut total = 0u32;
                    let mut before = 0u32;
                    for &(start, end) in &ranges_vec {
                        plan.ranges.extend([start, end, before]);
                        total += end - start;
                        before += end - start;
                    }
                    plan.items.push(AttnItem {
                        table: comp_table,
                        row0,
                        n_rows: 1,
                        kv_head: 0,
                        ranges_off,
                        n_ranges: ranges_vec.len() as u32,
                        total,
                        flags: base_flags,
                        slot: piece,
                        swap_tile: 0,
                        swap_entry: 0,
                        window: 0,
                    });
                    piece += 1;
                }
            }
            plan.rows.push(AttnRow {
                table: 0,
                pos: case.pos,
                slot_base: row_slot,
                n_slots: piece,
            });
            next_slot += piece;
        }
        plan.slots = next_slot;
        plan
    }

    struct FarInputs<'a> {
        pool: &'a [u8],
        map: Option<&'a [i32]>,
        blocks: Option<&'a [u8]>,
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn run_plan_states(
        gpu: &AttnGpu,
        store: &AttnStore,
        plan: &PlanData,
        n_rows: usize,
        q: &[f32],
        sinks: &[f32],
        far: Option<FarInputs<'_>>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        assert_eq!(plan.rows.len(), n_rows);
        assert_eq!(q.len(), n_rows * HEADS * D);
        assert_eq!(sinks.len(), HEADS);
        let items_buf = upload(&gpu.device, &AttnItem::to_bytes(&plan.items));
        let ranges_buf = upload(&gpu.device, &u32_bytes(&plan.ranges));
        let rows_buf = upload(&gpu.device, &AttnRow::to_bytes(&plan.rows));
        let row_ids: Vec<u32> = (0..n_rows as u32).collect();
        let row_ids_buf = upload(&gpu.device, &u32_bytes(&row_ids));
        let tables_buf = upload(&gpu.device, &u32_bytes(&store.tables));
        let exact_buf = upload(&gpu.device, &store.exact);
        let conv_buf = upload(&gpu.device, &store.conv);
        let far_pool_buf = far.as_ref().map(|f| upload(&gpu.device, f.pool));
        let far_map_buf =
            far.as_ref().and_then(|f| f.map.map(|m| upload(&gpu.device, &i32_bytes(m))));
        let far_blocks_buf = far.as_ref().and_then(|f| f.blocks.map(|b| upload(&gpu.device, b)));
        let far_pool = far_pool_buf.as_ref().map_or(DevicePtr::NULL, |b| b.ptr());
        let far_map = far_map_buf.as_ref().map_or(DevicePtr::NULL, |b| b.ptr());
        let far_blocks = far_blocks_buf.as_ref().map_or(DevicePtr::NULL, |b| b.ptr());
        let q_buf = upload_f32(&gpu.device, q);
        let sinks_buf = upload_f32(&gpu.device, sinks);
        let st_acc = gpu.zeros_f32(plan.slots as usize * HEADS * D);
        let st_lse = gpu.zeros_f32(plan.slots as usize * HEADS);
        let out = gpu.zeros_f32(n_rows * HEADS * D);
        let scale = 1.0f32 / (D as f32).sqrt();
        // SAFETY: all buffers are live device memory of the sizes the plan and
        // geometry imply; the manifest's pools hold the encoded rows.
        unsafe {
            gpu.kernels
                .sparse_attn(
                    &gpu.stream,
                    &store.geo,
                    items_buf.ptr(),
                    ranges_buf.ptr(),
                    rows_buf.ptr(),
                    row_ids_buf.ptr(),
                    plan.items.len() as u32,
                    tables_buf.ptr(),
                    exact_buf.ptr(),
                    conv_buf.ptr(),
                    far_pool,
                    far_map,
                    far_blocks,
                    q_buf.ptr(),
                    st_acc.ptr(),
                    st_lse.ptr(),
                    scale,
                )
                .unwrap();
            gpu.kernels
                .attn_merge(
                    &gpu.stream,
                    rows_buf.ptr(),
                    st_acc.ptr(),
                    st_lse.ptr(),
                    sinks_buf.ptr(),
                    n_rows as u32,
                    HEADS as u32,
                    D as u32,
                    out.ptr(),
                )
                .unwrap();
        }
        let acc = gpu.read_f32(&st_acc, plan.slots as usize * HEADS * D);
        let lse = gpu.read_f32(&st_lse, plan.slots as usize * HEADS);
        let out = gpu.read_f32(&out, n_rows * HEADS * D);
        (acc, lse, out)
    }

    fn run_plan(
        gpu: &AttnGpu,
        store: &AttnStore,
        plan: &PlanData,
        n_rows: usize,
        q: &[f32],
        sinks: &[f32],
        far: Option<FarInputs<'_>>,
    ) -> Vec<f32> {
        run_plan_states(gpu, store, plan, n_rows, q, sinks, far).2
    }

    fn make_query(pos: usize, freqs: &[f64], seed: usize) -> Vec<f32> {
        let mut q = attn_values(HEADS * D, seed);
        for head in q.chunks_exact_mut(D) {
            attn_rope_f32(&mut head[D - 64..], freqs, pos, false);
        }
        q
    }

    fn attn_sinks() -> Vec<f32> {
        (0..HEADS)
            .map(|h| match h {
                0..=4 => -0.5 + h as f32 * 0.4,
                5 => 6.0,
                6 => -50.0,
                7 => 0.0,
                8 => 2.5,
                _ => ((h * 37 % 17) as f32 - 8.0) * 0.15,
            })
            .collect()
    }

    fn dot64(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
    }

    fn reference_attention(
        store: &AttnStore,
        win_tables: &[usize],
        comp_tables: &[usize],
        cases: &[RowCase],
        q: &[f32],
        sinks: &[f32],
    ) -> Vec<f64> {
        let scale = (D as f64).powf(-0.5);
        let mut out = vec![0.0f64; cases.len() * HEADS * D];
        for (r, case) in cases.iter().enumerate() {
            let pos = case.pos as usize;
            let win_start = (pos + 1).saturating_sub(WINDOW);
            let win_rows: Vec<Vec<f32>> = (win_start..=pos)
                .map(|cell| store.decoded(win_tables[cell / 128], cell % 128))
                .collect();
            let sel_rows: Vec<Vec<f32>> = case
                .sel
                .iter()
                .map(|&cell| store.decoded(comp_tables[cell / 128], cell % 128))
                .collect();
            for h in 0..HEADS {
                let qh = &q[(r * HEADS + h) * D..(r * HEADS + h + 1) * D];
                let sink = f64::from(sinks[h]);
                let mut m = sink.max(-1e30);
                let mut scores = Vec::with_capacity(win_rows.len() + sel_rows.len());
                for v in win_rows.iter().chain(sel_rows.iter()) {
                    let s = dot64(qh, v) * scale;
                    scores.push(s);
                    if s > m {
                        m = s;
                    }
                }
                let mut den = (sink - m).exp();
                let mut acc = vec![0.0f64; D];
                for (i, &s) in scores.iter().enumerate() {
                    let p = (s - m).exp();
                    den += p;
                    let v = if i < win_rows.len() {
                        &win_rows[i]
                    } else {
                        &sel_rows[i - win_rows.len()]
                    };
                    for (a, &x) in acc.iter_mut().zip(v) {
                        *a += p * f64::from(x);
                    }
                }
                for d in 0..D {
                    out[(r * HEADS + h) * D + d] = f64::from((acc[d] / den) as f32);
                }
            }
        }
        out
    }

    fn main_cases() -> Vec<RowCase> {
        let sparse512: Vec<usize> = (0..512).map(|i| 2 * i).collect();
        vec![
            RowCase { pos: 0, sel: vec![], split: false },
            RowCase { pos: 9, sel: vec![2, 7], split: false },
            RowCase {
                pos: 127,
                sel: vec![0, 2, 5, 9, 17, 31, 32, 47, 60, 63, 100, 127],
                split: false,
            },
            RowCase {
                pos: 130,
                sel: vec![3, 5, 6, 10, 16, 17, 20, 30, 44, 80, 120, 130],
                split: true,
            },
            RowCase { pos: 1023, sel: sparse512, split: false },
            RowCase { pos: 77, sel: vec![11], split: false },
        ]
    }

    const WINDOW_CELLS: usize = 1024;
    const COMP_CELLS: usize = 1024;

    #[test]
    fn attn_window_sparse_sinks_match_reference_for_q8_and_f16() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let cases = main_cases();
        let sinks = attn_sinks();
        let mut q_all = Vec::with_capacity(cases.len() * HEADS * D);
        for (i, case) in cases.iter().enumerate() {
            q_all.extend(make_query(case.pos as usize, &freqs, 300 + i));
        }
        for fmt in [CacheFormat::Q8, CacheFormat::F16] {
            let mut store = AttnStore::new(fmt);
            let win_tables: Vec<usize> =
                (0..WINDOW_CELLS / 128).map(|_| store.add_converted()).collect();
            let comp_tables: Vec<usize> =
                (0..COMP_CELLS / 128).map(|_| store.add_converted()).collect();
            for cell in 0..WINDOW_CELLS {
                let mut v = attn_values(D, 100 + cell);
                attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
                attn_fp8_round(&mut v, 32);
                store.put(win_tables[cell / 128], cell % 128, &v);
            }
            for cell in 0..COMP_CELLS {
                let mut v = attn_values(D, 10000 + cell);
                attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
                attn_fp4_round(&mut v, 16, true);
                store.put(comp_tables[cell / 128], cell % 128, &v);
            }
            let plan = build_plan(&cases, win_tables[0] as u32, comp_tables[0] as u32, true);
            let got = run_plan(&gpu, &store, &plan, cases.len(), &q_all, &sinks, None);
            let want =
                reference_attention(&store, &win_tables, &comp_tables, &cases, &q_all, &sinks);
            let rel = rel_max(&got, &want);
            assert!(rel <= 3e-3, "{fmt:?}: relative error {rel} (window/sparse/sink)");
        }
    }

    fn reference_piece_lse(
        store: &AttnStore,
        tables: &[usize],
        cells: &[usize],
        qh: &[f32],
    ) -> f64 {
        let scale = (D as f64).powf(-0.5);
        let mut sum = 0.0f64;
        for &cell in cells {
            let v = store.decoded(tables[cell / 128], cell % 128);
            sum += (dot64(qh, &v) * scale).exp();
        }
        if sum == 0.0 { f64::NEG_INFINITY } else { sum.log2() }
    }

    #[test]
    fn attn_online_subchunks_tails_masked_rows_and_lse_match_reference() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let sparse512: Vec<usize> = (0..512).map(|i| 2 * i).collect();
        let cases = vec![
            RowCase { pos: 0, sel: vec![], split: false },
            RowCase { pos: 15, sel: vec![], split: false },
            RowCase { pos: 16, sel: vec![], split: false },
            RowCase { pos: 63, sel: vec![], split: false },
            RowCase { pos: 64, sel: vec![], split: false },
            RowCase { pos: 200, sel: vec![], split: false },
            RowCase {
                pos: 130,
                sel: vec![3, 5, 6, 10, 16, 17, 20, 30, 44, 80, 120, 130],
                split: true,
            },
            RowCase { pos: 1023, sel: sparse512.clone(), split: false },
            RowCase { pos: 77, sel: vec![11, 40, 41, 42, 77], split: false },
        ];
        let sinks = attn_sinks();
        let mut q_all = Vec::with_capacity(cases.len() * HEADS * D);
        for (i, case) in cases.iter().enumerate() {
            q_all.extend(make_query(case.pos as usize, &freqs, 300 + i));
        }
        for fmt in [CacheFormat::Q8, CacheFormat::F16] {
            let mut store = AttnStore::new(fmt);
            let win_tables: Vec<usize> =
                (0..WINDOW_CELLS / 128).map(|_| store.add_converted()).collect();
            let comp_tables: Vec<usize> =
                (0..COMP_CELLS / 128).map(|_| store.add_converted()).collect();
            for cell in 0..WINDOW_CELLS {
                let mut v = attn_values(D, 100 + cell);
                attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
                attn_fp8_round(&mut v, 32);
                store.put(win_tables[cell / 128], cell % 128, &v);
            }
            for cell in 0..COMP_CELLS {
                let mut v = attn_values(D, 10000 + cell);
                attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
                attn_fp4_round(&mut v, 16, true);
                store.put(comp_tables[cell / 128], cell % 128, &v);
            }
            let plan = build_plan(&cases, win_tables[0] as u32, comp_tables[0] as u32, true);
            let (acc, lse, got) =
                run_plan_states(&gpu, &store, &plan, cases.len(), &q_all, &sinks, None);
            assert_eq!(acc.len(), plan.slots as usize * HEADS * D);
            assert_eq!(lse.len(), plan.slots as usize * HEADS);
            let want =
                reference_attention(&store, &win_tables, &comp_tables, &cases, &q_all, &sinks);
            let rel = rel_max(&got, &want);
            assert!(rel <= 3e-3, "{fmt:?}: online subchunks relative error {rel}");

            // The window piece of pos=16 spans 16 + 1 cells (one full subchunk
            // and a one-row tail) and the split compressed piece of pos=130
            // spans 12 cells in two items. Check their base-2 log-sums too.
            let slot16 = plan.rows[2].slot_base as usize;
            for h in 0..HEADS {
                let q16 = &q_all[(2 * HEADS + h) * D..(2 * HEADS + h + 1) * D];
                let lse16 = reference_piece_lse(
                    &store,
                    &win_tables,
                    &(0..=16usize).collect::<Vec<_>>(),
                    q16,
                );
                let got_lse = f64::from(lse[slot16 * HEADS + h]);
                assert!(
                    (got_lse - lse16).abs() <= 5e-3,
                    "{fmt:?} pos=16 head {h}: lse {got_lse} vs {lse16}"
                );
            }
            let row130 = &plan.rows[6];
            assert_eq!(row130.n_slots, 3);
            let slot = (row130.slot_base + 1) as usize;
            let q130 = &q_all[6 * HEADS * D..7 * HEADS * D];
            let expected_cells: Vec<usize> = vec![3, 5, 6, 10, 16, 17];
            for h in 0..HEADS {
                let want_lse = reference_piece_lse(
                    &store,
                    &comp_tables,
                    &expected_cells,
                    &q130[h * D..(h + 1) * D],
                );
                let got_lse = f64::from(lse[slot * HEADS + h]);
                assert!(
                    (got_lse - want_lse).abs() <= 5e-3,
                    "{fmt:?} compressed head {h}: lse {got_lse} vs {want_lse}"
                );
            }

            // All cells masked: no piece has mass, so the state is zero and
            // its log-sum is -inf, and the merge leaves only the sink weight.
            let null_plan = PlanData {
                items: vec![AttnItem {
                    table: win_tables[0] as u32,
                    row0: 0,
                    n_rows: 1,
                    kv_head: 0,
                    ranges_off: 0,
                    n_ranges: 1,
                    total: 25,
                    flags: ITEM_CONVERTED,
                    slot: 0,
                    swap_tile: 0,
                    swap_entry: 0,
                    window: 0,
                }],
                ranges: vec![0, 0, 0],
                rows: vec![AttnRow {
                    table: win_tables[0] as u32,
                    pos: 24,
                    slot_base: 0,
                    n_slots: 1,
                }],
                slots: 1,
            };
            let q0 = make_query(24, &freqs, 9300);
            let (null_acc, null_lse, null_out) =
                run_plan_states(&gpu, &store, &null_plan, 1, &q0, &sinks, None);
            assert!(null_acc.iter().all(|&v| v == 0.0), "{fmt:?}: masked acc not zero");
            assert!(
                null_lse.iter().all(|&v| v == f32::NEG_INFINITY),
                "{fmt:?}: masked lse not -inf"
            );
            assert!(null_out.iter().all(|&v| v == 0.0), "{fmt:?}: masked merge not zero");
        }
    }

    #[test]
    fn attn_exact_f16_entries_match_reference() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let cases = vec![
            RowCase { pos: 0, sel: vec![], split: false },
            RowCase { pos: 9, sel: vec![], split: false },
            RowCase { pos: 15, sel: vec![], split: false },
            RowCase { pos: 16, sel: vec![], split: false },
            RowCase { pos: 63, sel: vec![], split: false },
            RowCase { pos: 64, sel: vec![], split: false },
            RowCase { pos: 127, sel: vec![], split: false },
            RowCase { pos: 128, sel: vec![], split: false },
            RowCase { pos: 200, sel: vec![], split: false },
        ];
        let sinks = attn_sinks();
        let mut q_all = Vec::with_capacity(cases.len() * HEADS * D);
        for (i, case) in cases.iter().enumerate() {
            q_all.extend(make_query(case.pos as usize, &freqs, 700 + i));
        }
        let mut store = AttnStore::new(CacheFormat::F16);
        let win_tables: Vec<usize> = (0..2).map(|_| store.add_exact()).collect();
        for cell in 0..256 {
            let mut v = attn_values(D, 2000 + cell);
            attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
            attn_fp8_round(&mut v, 32);
            store.put(win_tables[cell / 128], cell % 128, &v);
        }
        let plan = build_plan(&cases, win_tables[0] as u32, 0, false);
        let got = run_plan(&gpu, &store, &plan, cases.len(), &q_all, &sinks, None);
        let no_comp: Vec<usize> = Vec::new();
        let want = reference_attention(&store, &win_tables, &no_comp, &cases, &q_all, &sinks);
        let rel = rel_max(&got, &want);
        assert!(rel <= 1e-4, "exact f16: relative error {rel}");
    }

    // The f32 row attention option (`ARES_DS4_ATTN_F32=1` in the runtime): the
    // same converted f16 window ring, selected compressed cells and sinks as
    // `attn_exact`, with f32 arithmetic before the unchanged f64 finish. The
    // tolerance is the f32 accumulation error against the f64 reference.
    #[test]
    fn attn_f32_matches_reference_over_window_and_compressed_cells() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let cases = vec![
            RowCase { pos: 0, sel: vec![], split: false },
            RowCase { pos: 9, sel: vec![2, 7], split: false },
            RowCase {
                pos: 127,
                sel: vec![0, 2, 5, 9, 17, 31, 32, 47, 60, 63, 100, 127],
                split: false,
            },
            RowCase {
                pos: 130,
                sel: vec![3, 5, 6, 10, 16, 17, 20, 30, 44, 80, 120, 130],
                split: false,
            },
        ];
        let sinks = attn_sinks();
        let mut q_all = Vec::with_capacity(cases.len() * HEADS * D);
        for (i, case) in cases.iter().enumerate() {
            q_all.extend(make_query(case.pos as usize, &freqs, 700 + i));
        }
        let mut store = AttnStore::new(CacheFormat::F16);
        let win_tables: Vec<usize> = (0..2).map(|_| store.add_converted()).collect();
        for token in 0..=130 {
            let mut v = attn_values(D, 6000 + token);
            attn_rope_f32(&mut v[D - 64..], &freqs, token, false);
            attn_fp8_round(&mut v, 32);
            // The ring holds the newest WINDOW cells in slot 0; the reference
            // reads the same values through the global token's page.
            store.put(win_tables[0], token % WINDOW, &v);
            store.put(win_tables[token / WINDOW], token % WINDOW, &v);
        }
        let comp_tables: Vec<usize> = (0..2).map(|_| store.add_converted()).collect();
        for cell in 0..=130u32 {
            let mut v = attn_values(D, 8000 + cell as usize);
            attn_rope_f32(&mut v[D - 64..], &freqs, cell as usize, false);
            attn_fp8_round(&mut v, 32);
            store.put(comp_tables[cell as usize / 128], (cell % 128) as usize, &v);
        }
        let want = reference_attention(&store, &win_tables, &comp_tables, &cases, &q_all, &sinks);
        let conv_buf = upload(&gpu.device, &store.conv);
        let tables_buf = upload(&gpu.device, &u32_bytes(&store.tables));
        let q_buf = upload_f32(&gpu.device, &q_all);
        let sinks_buf = upload_f32(&gpu.device, &sinks);
        let entry_bytes = store.geo.converted_entry_bytes() as u32;
        let row_bytes = (2 * D) as u32;
        let out = gpu.zeros_f32(HEADS * D);
        for (r, case) in cases.iter().enumerate() {
            let cells: Vec<u32> = case.sel.iter().map(|&c| c as u32).collect();
            let cells_buf = upload(&gpu.device, &u32_bytes(&cells));
            let win_rows = (case.pos + 1).min(WINDOW as u32);
            let q = q_buf.ptr().offset((r * HEADS * D * 4) as u64);
            // SAFETY: the store's converted entry for the window ring and the
            // compressed pages hold the f16 rows; q, sinks, cells and out are
            // sized for one row.
            unsafe {
                gpu.kernels
                    .attn_f32(
                        &gpu.stream,
                        q,
                        sinks_buf.ptr(),
                        conv_buf.ptr(),
                        case.pos,
                        WINDOW as u32,
                        win_rows,
                        conv_buf.ptr(),
                        tables_buf.ptr(),
                        comp_tables[0] as u32,
                        128,
                        entry_bytes,
                        row_bytes,
                        cells_buf.ptr(),
                        cells.len() as u32,
                        out.ptr(),
                    )
                    .unwrap();
            }
            let got = gpu.read_f32(&out, HEADS * D);
            let at = r * HEADS * D;
            let rel = rel_max(&got, &want[at..at + HEADS * D]);
            assert!(rel <= 2e-3, "f32 attention row {r} (pos {}): relative error {rel}", case.pos);
        }
    }

    #[test]
    fn attn_causal_tokens_mask_future_cells() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let positions: Vec<u32> = vec![5, 6, 7, 8];
        let cases: Vec<RowCase> =
            positions.iter().map(|&pos| RowCase { pos, sel: vec![], split: false }).collect();
        let mut store = AttnStore::new(CacheFormat::Q8);
        let win_table = store.add_converted();
        for cell in 0..9 {
            let mut v = attn_values(D, 4000 + cell);
            attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
            attn_fp8_round(&mut v, 32);
            store.put(win_table, cell, &v);
        }
        let sinks = attn_sinks();
        let mut q_all = Vec::new();
        for (i, &pos) in positions.iter().enumerate() {
            q_all.extend(make_query(pos as usize, &freqs, 820 + i));
        }
        let mut plan = PlanData {
            items: Vec::new(),
            ranges: Vec::new(),
            rows: Vec::new(),
            slots: positions.len() as u32,
        };
        for (r, &pos) in positions.iter().enumerate() {
            let ranges_off = plan.ranges.len() as u32;
            plan.ranges.extend([0, 9, 0]);
            plan.items.push(AttnItem {
                table: win_table as u32,
                row0: r as u32,
                n_rows: 1,
                kv_head: 0,
                ranges_off,
                n_ranges: 1,
                total: 9,
                flags: ITEM_CONVERTED | ITEM_CAUSAL,
                slot: 0,
                swap_tile: 0,
                swap_entry: 0,
                window: 0,
            });
            plan.rows.push(AttnRow {
                table: win_table as u32,
                pos,
                slot_base: r as u32,
                n_slots: 1,
            });
        }
        let got = run_plan(&gpu, &store, &plan, positions.len(), &q_all, &sinks, None);
        let win_tables = vec![win_table];
        let no_comp: Vec<usize> = Vec::new();
        let want = reference_attention(&store, &win_tables, &no_comp, &cases, &q_all, &sinks);
        let rel = rel_max(&got, &want);
        assert!(rel <= 3e-3, "causal T=4: relative error {rel}");
    }

    #[test]
    fn attn_split_pieces_merge_equals_single_item() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let mut store = AttnStore::new(CacheFormat::Q8);
        let entries: Vec<usize> = (0..2).map(|_| store.add_converted()).collect();
        for cell in 0..131 {
            let mut v = attn_values(D, 5000 + cell);
            attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
            attn_fp8_round(&mut v, 32);
            store.put(entries[cell / 128], cell % 128, &v);
        }
        for k in 0..20 {
            let cell = 131 + k;
            let mut v = attn_values(D, 9000 + k);
            attn_rope_f32(&mut v[D - 64..], &freqs, cell, false);
            attn_fp4_round(&mut v, 16, true);
            store.put(entries[cell / 128], cell % 128, &v);
        }
        let q = make_query(130, &freqs, 777);
        let sinks = attn_sinks();
        let table = entries[0] as u32;

        let mut three =
            PlanData { items: Vec::new(), ranges: Vec::new(), rows: Vec::new(), slots: 3 };
        let push_range = |plan: &mut PlanData, slot: u32, ranges: &[(u32, u32)]| {
            let ranges_off = plan.ranges.len() as u32;
            let mut total = 0u32;
            let mut before = 0u32;
            for &(start, end) in ranges {
                plan.ranges.extend([start, end, before]);
                total += end - start;
                before += end - start;
            }
            plan.items.push(AttnItem {
                table,
                row0: 0,
                n_rows: 1,
                kv_head: 0,
                ranges_off,
                n_ranges: ranges.len() as u32,
                total,
                flags: ITEM_CONVERTED,
                slot,
                swap_tile: 0,
                swap_entry: 0,
                window: 0,
            });
        };
        push_range(&mut three, 0, &[(3, 131)]);
        push_range(&mut three, 1, &[(131, 141)]);
        push_range(&mut three, 2, &[(141, 151)]);
        three.rows.push(AttnRow { table, pos: 130, slot_base: 0, n_slots: 3 });

        let mut one =
            PlanData { items: Vec::new(), ranges: Vec::new(), rows: Vec::new(), slots: 1 };
        let ranges_off = one.ranges.len() as u32;
        one.ranges.extend([3, 131, 0, 131, 151, 128]);
        one.items.push(AttnItem {
            table,
            row0: 0,
            n_rows: 1,
            kv_head: 0,
            ranges_off,
            n_ranges: 2,
            total: 148,
            flags: ITEM_CONVERTED,
            slot: 0,
            swap_tile: 0,
            swap_entry: 0,
            window: 0,
        });
        one.rows.push(AttnRow { table, pos: 130, slot_base: 0, n_slots: 1 });

        let got_three = run_plan(&gpu, &store, &three, 1, &q, &sinks, None);
        let got_one = run_plan(&gpu, &store, &one, 1, &q, &sinks, None);
        let want: Vec<f64> = got_one.iter().map(|&v| f64::from(v)).collect();
        let rel = rel_max(&got_three, &want);
        assert!(rel <= 1e-3, "1 vs 3 pieces: relative error {rel}");
    }

    #[test]
    fn attn_merge_matches_reference() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let slots = 7usize;
        let acc = attn_values(slots * HEADS * D, 123);
        let mut lse: Vec<f32> =
            (0..slots * HEADS).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.1).collect();
        for v in &mut lse[2 * HEADS..3 * HEADS] {
            *v = f32::NEG_INFINITY;
        }
        for v in &mut lse[4 * HEADS..7 * HEADS] {
            *v = f32::NEG_INFINITY;
        }
        let sinks = attn_sinks();
        let rows = vec![
            AttnRow { table: 0, pos: 0, slot_base: 0, n_slots: 1 },
            AttnRow { table: 0, pos: 0, slot_base: 1, n_slots: 3 },
            AttnRow { table: 0, pos: 0, slot_base: 4, n_slots: 3 },
        ];
        let rows_buf = upload(&gpu.device, &AttnRow::to_bytes(&rows));
        let acc_buf = upload_f32(&gpu.device, &acc);
        let lse_buf = upload_f32(&gpu.device, &lse);
        let sinks_buf = upload_f32(&gpu.device, &sinks);
        let out_buf = gpu.zeros_f32(rows.len() * HEADS * D);
        // SAFETY: buffers hold the states and sinks the merge reads.
        unsafe {
            gpu.kernels
                .attn_merge(
                    &gpu.stream,
                    rows_buf.ptr(),
                    acc_buf.ptr(),
                    lse_buf.ptr(),
                    sinks_buf.ptr(),
                    rows.len() as u32,
                    HEADS as u32,
                    D as u32,
                    out_buf.ptr(),
                )
                .unwrap();
        }
        let got = gpu.read_f32(&out_buf, rows.len() * HEADS * D);
        let log2e = std::f64::consts::LOG2_E;
        let mut want = vec![0.0f64; rows.len() * HEADS * D];
        for (r, row) in rows.iter().enumerate() {
            for h in 0..HEADS {
                let sink_log2 = f64::from(sinks[h]) * log2e;
                let mut m = sink_log2;
                for i in 0..row.n_slots {
                    let s = f64::from(lse[((row.slot_base + i) as usize) * HEADS + h]);
                    if s > m {
                        m = s;
                    }
                }
                let empty = m == f64::NEG_INFINITY;
                for d in 0..D {
                    let mut acc_sum = 0.0f64;
                    let mut den = 0.0f64;
                    if !empty {
                        den += (sink_log2 - m).exp2();
                        for i in 0..row.n_slots {
                            let slot = (row.slot_base + i) as usize;
                            let s = f64::from(lse[slot * HEADS + h]);
                            let w = (s - m).exp2();
                            den += w;
                            acc_sum += w * f64::from(acc[(slot * HEADS + h) * D + d]);
                        }
                    }
                    want[(r * HEADS + h) * D + d] = if den > 0.0 { acc_sum / den } else { 0.0 };
                }
            }
        }
        let rel = rel_max(&got, &want);
        assert!(rel <= 1e-4, "merge: relative error {rel}");
    }

    #[test]
    fn attn_far_entries_read_copies_same_bits() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let geo = attn_geo(CacheFormat::Q8);
        let entry_bytes = geo.converted_entry_bytes() as usize;
        let rb = geo.k.row_bytes(D as u32) as usize;
        let mut far_pool = vec![0u8; entry_bytes];
        for cell in 0..8 {
            let v = attn_values(D, 900 + cell);
            let mut enc = vec![0u8; rb];
            encode_row(KvFormat::Q8, &v, &mut enc).unwrap();
            far_pool[cell * rb..(cell + 1) * rb].copy_from_slice(&enc);
            far_pool[128 * rb + cell * rb..128 * rb + (cell + 1) * rb].copy_from_slice(&enc);
        }
        let far_block_c = 4 * (rb + rb);
        let mut map = vec![-1i32; 32];
        map[0] = 0;
        map[1] = 1;
        let mut blocks = vec![0u8; 2 * far_block_c];
        for b in 0..2 {
            let at = b * far_block_c;
            blocks[at..at + 4 * rb].copy_from_slice(&far_pool[4 * b * rb..4 * b * rb + 4 * rb]);
            blocks[at + 4 * rb..at + 8 * rb]
                .copy_from_slice(&far_pool[128 * rb + 4 * b * rb..128 * rb + 4 * b * rb + 4 * rb]);
        }
        let mut store = AttnStore::new(CacheFormat::Q8);
        store.tables.push(0x8000_0000 | 0x4000_0000);
        let plan = PlanData {
            items: vec![AttnItem {
                table: 0,
                row0: 0,
                n_rows: 1,
                kv_head: 0,
                ranges_off: 0,
                n_ranges: 1,
                total: 5,
                flags: ITEM_CONVERTED,
                slot: 0,
                swap_tile: 0,
                swap_entry: 0,
                window: 0,
            }],
            ranges: vec![0, 5, 0],
            rows: vec![AttnRow { table: 0, pos: 4, slot_base: 0, n_slots: 1 }],
            slots: 1,
        };
        let freqs = attn_rope_freqs(64, 160000.0, 0, 1.0, 32.0, 1.0);
        let q = make_query(4, &freqs, 55);
        let sinks = attn_sinks();
        let direct = run_plan(
            &gpu,
            &store,
            &plan,
            1,
            &q,
            &sinks,
            Some(FarInputs { pool: &far_pool, map: None, blocks: None }),
        );
        let copied = run_plan(
            &gpu,
            &store,
            &plan,
            1,
            &q,
            &sinks,
            Some(FarInputs { pool: &far_pool, map: Some(&map), blocks: Some(&blocks) }),
        );
        assert_eq!(
            direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            copied.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "far copies must give the same bits as the far pool"
        );
    }

    fn f64_bytes(values: &[f64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn attn_finish_applies_inverse_rope_and_fp8_round_at_positions() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let freqs = attn_rope_freqs(64, 160000.0, 4096, 4.0, 32.0, 1.0);
        let positions: Vec<u32> = vec![0, 127, 131071];
        let input = attn_values(positions.len() * HEADS * D, 4242);
        let out_buf = upload_f32(&gpu.device, &input);
        let pos_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
        let pos_buf = upload(&gpu.device, &pos_bytes);
        let freqs_buf = upload(&gpu.device, &f64_bytes(&freqs));
        // SAFETY: buffers hold rows * heads * 512 floats and 32 frequencies.
        unsafe {
            gpu.kernels
                .attn_finish(
                    &gpu.stream,
                    out_buf.ptr(),
                    pos_buf.ptr(),
                    freqs_buf.ptr(),
                    positions.len() as u32,
                    HEADS as u32,
                    D as u32,
                )
                .unwrap();
        }
        let got = gpu.read_f32(&out_buf, input.len());
        let mut want = input.clone();
        for (r, &pos) in positions.iter().enumerate() {
            for h in 0..HEADS {
                let base = (r * HEADS + h) * D;
                attn_rope_f32(&mut want[base + D - 64..base + D], &freqs, pos as usize, true);
                attn_fp8_round(&mut want[base..base + D], 32);
            }
        }
        let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
        let rel = rel_max(&got, &want64);
        assert!(rel <= 0.13, "finish: relative error {rel}");
        let mismatches = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| (f64::from(**a) - f64::from(**b)).abs() > 1e-6)
            .count();
        assert!(mismatches <= got.len() / 200, "finish: {mismatches} differing values");
    }

    #[test]
    fn attn_geometry_is_checked() {
        let Some(gpus) = gpus() else { return };
        let gpu = AttnGpu::new(&gpus[0]);
        let null = DevicePtr::NULL;
        let good = attn_geo(CacheFormat::Q8);
        let mut bad_geos = Vec::new();
        let mut wrong_dim = good;
        wrong_dim.head_dim = 256;
        bad_geos.push(wrong_dim);
        let mut wrong_g = good;
        wrong_g.q_per_kv = 32;
        bad_geos.push(wrong_g);
        let mut wrong_heads = good;
        wrong_heads.kv_heads = 2;
        wrong_heads.kv_total = 2;
        bad_geos.push(wrong_heads);
        let mut wrong_v = good;
        wrong_v.v = CacheFormat::F16;
        bad_geos.push(wrong_v);
        let mut wrong_fmt = good;
        wrong_fmt.k = CacheFormat::Q7;
        wrong_fmt.v = CacheFormat::Q7;
        bad_geos.push(wrong_fmt);
        let mut wrong_total = good;
        wrong_total.kv_total = 2;
        bad_geos.push(wrong_total);
        let mut wrong_first = good;
        wrong_first.first_kv_head = 1;
        bad_geos.push(wrong_first);
        for geo in &bad_geos {
            // SAFETY: the host validates the geometry before touching pointers.
            let res = unsafe {
                gpu.kernels.sparse_attn(
                    &gpu.stream,
                    geo,
                    null,
                    null,
                    null,
                    null,
                    1,
                    null,
                    null,
                    null,
                    null,
                    null,
                    null,
                    null,
                    null,
                    null,
                    1.0,
                )
            };
            assert!(res.is_err(), "geometry should be rejected: {geo:?}");
        }
        // SAFETY: with zero items the launch is skipped before pointer use.
        let res = unsafe {
            gpu.kernels.sparse_attn(
                &gpu.stream,
                &good,
                null,
                null,
                null,
                null,
                0,
                null,
                null,
                null,
                null,
                null,
                null,
                null,
                null,
                null,
                1.0,
            )
        };
        assert!(res.is_ok());
        // SAFETY: invalid merge/finish arguments are rejected before launch.
        let res = unsafe {
            gpu.kernels.attn_merge(&gpu.stream, null, null, null, null, 0, 64, 256, null)
        };
        assert!(res.is_err());
        // SAFETY: invalid merge arguments are rejected before launch.
        let res = unsafe {
            gpu.kernels.attn_merge(&gpu.stream, null, null, null, null, 0, 64, 512, null)
        };
        assert!(res.is_ok());
        // SAFETY: invalid finish dimensions are rejected before launch.
        let res = unsafe { gpu.kernels.attn_finish(&gpu.stream, null, null, null, 0, 32, 512) };
        assert!(res.is_err());
    }
}

fn moe_upload(device: &Device, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, (bytes.len() as u64).max(16)).unwrap();
    if !bytes.is_empty() {
        buffer.write(0, bytes).unwrap();
    }
    buffer
}

fn moe_floats(device: &Device, values: &[f32]) -> DeviceBuffer {
    moe_upload(device, &f32_bytes(values))
}

fn moe_empty(device: &Device, bytes: u64) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, bytes.max(16)).unwrap();
    buffer.write(0, &vec![0u8; bytes.max(16) as usize]).unwrap();
    buffer
}

fn moe_read_bytes(stream: &Stream, buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
    stream.synchronize().unwrap();
    let mut out = vec![0u8; len];
    buffer.read(0, &mut out).unwrap();
    out
}

fn moe_read_f32(stream: &Stream, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    bytes_f32(&moe_read_bytes(stream, buffer, 4 * len))
}

/// The DeepSeek-V4.1 MoE width of the model: 384 experts, top-6, width 5120,
/// inner width 2304, with the gate/up and down types of the arguments.
fn moe_shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
    let shape =
        ExpertShape { n_embd: 5120, n_ff: 2304, n_experts: 384, top_k: 6, gate_ty, down_ty };
    shape.check().unwrap();
    shape
}

/// The reference route of one row: `score = sqrt(softplus(logit))` (softplus
/// in f64), sort `score + bias` descending with the lower index first on ties,
/// and weights `score / (sum of picked scores + 1e-20) * route_scale`.
fn moe_route_reference(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    route_scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let scores: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let x = f64::from(l);
            let sp = if x > 34.0 { x } else { x.exp().ln_1p() };
            sp.sqrt() as f32
        })
        .collect();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| {
        let ba = scores[a as usize] + bias[a as usize];
        let bb = scores[b as usize] + bias[b as usize];
        bb.total_cmp(&ba).then(a.cmp(&b))
    });
    let picked: Vec<u32> = order[..top_k].to_vec();
    let sum: f64 = picked.iter().map(|&i| f64::from(scores[i as usize])).sum();
    let weights = picked
        .iter()
        .map(|&i| (f64::from(scores[i as usize]) / (sum + 1e-20) * f64::from(route_scale)) as f32)
        .collect();
    (picked, weights)
}

#[allow(clippy::too_many_arguments)]
fn moe_check_route(
    device: &Device,
    stream: &Stream,
    kernels: &Kernels,
    experts: &ExpertKernels,
    shape: &ExpertShape,
    router: &DeviceBuffer,
    table: &DeviceBuffer,
    logits: &DeviceBuffer,
    x_rows: &[Vec<f32>],
    bias: &[f32],
    token: u32,
) {
    let (e, k) = (shape.n_experts as usize, shape.top_k as usize);
    let n_rows = x_rows.len() as u32;
    let x: Vec<f32> = x_rows.iter().flatten().copied().collect();
    let x_buf = moe_floats(device, &x);
    let act = moe_empty(device, Kernels::quantized_activation_bytes(shape.n_embd, n_rows));
    let bias_buf = moe_floats(device, bias);
    let record = moe_empty(device, shape.record_bytes(n_rows));
    // SAFETY: every buffer is sized for this shape and number of rows.
    unsafe {
        kernels.quantize_activations(stream, x_buf.ptr(), act.ptr(), shape.n_embd, n_rows).unwrap();
        experts
            .route_sqrt_softplus(
                stream,
                shape,
                router.ptr(),
                act.ptr(),
                logits.ptr(),
                bias_buf.ptr(),
                table.ptr(),
                record.ptr(),
                n_rows,
                token,
                1.5,
            )
            .unwrap();
    }
    let bytes = moe_read_bytes(stream, &record, shape.record_bytes(n_rows) as usize);
    let parsed = RouteRecord::parse(&bytes, shape.top_k, n_rows).unwrap();
    assert_eq!(parsed.token(), token);
    for row in 0..n_rows as usize {
        let logits_row = &x_rows[row][..e];
        let (want_ids, want_w) = moe_route_reference(logits_row, bias, k, 1.5);
        let ids: Vec<u32> = parsed.ids(row).collect();
        let weights: Vec<f32> = parsed.weights(row).collect();
        assert_eq!(ids, want_ids, "row {row} of {n_rows}");
        assert_eq!(ids.len(), k);
        for (j, (&got, &want)) in weights.iter().zip(&want_w).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1e-3),
                "row {row} of {n_rows}, pick {j}: {got} against {want} (ids {ids:?})"
            );
        }
    }
    let groups: Vec<_> = parsed.groups().collect();
    assert!(groups.windows(2).all(|w| w[0].expert < w[1].expert));
    for row in 0..n_rows as usize {
        for (id, weight) in parsed.ids(row).zip(parsed.weights(row)) {
            let group = groups.iter().find(|g| g.expert == id).expect("a group per pick");
            assert_ne!(group.rows >> row & 1, 0);
            assert_eq!(group.weight[row], weight);
        }
    }
    assert_eq!(
        groups.iter().map(|g| g.rows.count_ones()).sum::<u32>(),
        n_rows * shape.top_k,
        "one pair per pick"
    );
}

#[test]
fn router_sqrt_softplus_bias_top6_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let shape = moe_shape(GgmlType::IQ1_S, GgmlType::IQ1_S);
    let (n, e) = (shape.n_embd as usize, shape.n_experts as usize);
    // Router row i has its only 1 at column i, so logit[i] is exactly x[i].
    let mut router = vec![0.0f32; e * n];
    for i in 0..e {
        router[i * n + i] = 1.0;
    }
    let mut rows_logits: Vec<Vec<f32>> = Vec::new();
    // Ties at two places and across experts that share a score.
    let mut ties = vec![-20.0f32; e];
    ties[10..18].fill(3.0);
    ties[100..108].fill(3.0);
    ties[200] = 4.0;
    ties[201] = 4.0;
    rows_logits.push(ties);
    // Bias changes which experts are picked, not the weights' scores.
    rows_logits.push((0..e).map(|i| 4.0 - 0.01 * i as f32).collect());
    // sqrt(softplus) across its range and the softplus threshold.
    let pattern = [80.0f32, 34.0, 25.0, 20.0, 19.0, 5.0, 1.0, 0.0, -1.0, -10.0, -50.0, -100.0];
    let mut range = vec![-5.0f32; e];
    range[..pattern.len()].copy_from_slice(&pattern);
    for i in 12..20 {
        range[i] = 0.5 + (i as f32 - 12.0) * 0.01;
    }
    rows_logits.push(range);
    // A moderate random row with a tie group and equal endpoints.
    let mut rng = Rng(0x6d6f_6534);
    let mut random: Vec<f32> = (0..e).map(|_| rng.unit() * 20.0).collect();
    random[300..310].fill(-0.5);
    random[383] = random[0];
    rows_logits.push(random);
    let x_rows: Vec<Vec<f32>> = rows_logits
        .iter()
        .map(|l| {
            let mut row = vec![0.0f32; n];
            row[..e].copy_from_slice(l);
            row
        })
        .collect();
    let x: Vec<f32> = x_rows.iter().flatten().copied().collect();
    let bias_zero = vec![0.0f32; e];
    let mut bias = vec![0.0f32; e];
    bias[300] = 20.0;
    bias[301] = 19.5;
    bias[50] = 5.0;
    bias[51] = 4.5;
    bias[52] = -3.0;
    bias[0] = 2.0;
    bias[383] = 2.0;
    for device in gpus {
        let stream = Stream::new(device, 0).unwrap();
        let kernels = Kernels::load(device).unwrap();
        let experts = ExpertKernels::load(device).unwrap();
        let router_buf = moe_floats(device, &router);
        let table = moe_upload(device, &vec![0xFFu8; 4 * e]);
        let logits = moe_empty(device, shape.logits_bytes(4));
        // Logits have stride n_experts (384), not 1024.
        let x_buf = moe_floats(device, &x);
        let act = moe_empty(device, Kernels::quantized_activation_bytes(shape.n_embd, 4));
        // SAFETY: the buffers were sized for four rows of this shape.
        unsafe {
            kernels.quantize_activations(&stream, x_buf.ptr(), act.ptr(), shape.n_embd, 4).unwrap();
            experts.logits(&stream, &shape, router_buf.ptr(), act.ptr(), logits.ptr(), 4).unwrap();
        }
        let got_logits = moe_read_f32(&stream, &logits, 4 * e);
        for row in 0..4 {
            for i in 0..e {
                let got = got_logits[row * e + i];
                let want = rows_logits[row][i];
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "logits stride or value, row {row} expert {i}: {got} against {want}"
                );
            }
        }
        for (token, rows, bias_slice) in [
            (1u32, &x_rows[0..1], &bias_zero),
            (2, &x_rows[0..1], &bias),
            (3, &x_rows[1..2], &bias),
            (4, &x_rows[2..3], &bias_zero),
            (5, &x_rows[0..2], &bias),
            (6, &x_rows[0..4], &bias_zero),
            (7, &x_rows[0..4], &bias),
        ] {
            moe_check_route(
                device,
                &stream,
                &kernels,
                &experts,
                &shape,
                &router_buf,
                &table,
                &logits,
                rows,
                bias_slice,
                token,
            );
        }
    }
}

/// Six experts of a DeepSeek-V4.1 layer, generated from the expert number, so
/// only the experts a test picks are held in host memory.
fn moe_experts(shape: &ExpertShape, count: u32) -> Vec<[Vec<u8>; 3]> {
    (0..count)
        .map(|e| {
            let mut rng =
                Rng(0x51ed_270b_5f00_0001u64 ^ u64::from(e).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let gate_blocks = (shape.n_ff * shape.n_embd / shape.gate_ty.block_values()) as usize;
            let down_blocks = (shape.n_embd * shape.n_ff / shape.down_ty.block_values()) as usize;
            [
                common::blocks::random_blocks_of_one_size(&mut rng, shape.gate_ty, gate_blocks),
                common::blocks::random_blocks_of_one_size(&mut rng, shape.gate_ty, gate_blocks),
                common::blocks::random_blocks_of_one_size(&mut rng, shape.down_ty, down_blocks),
            ]
        })
        .collect()
}

/// The picks of `n_rows` rows: each row picks experts 0..k, so every expert
/// gets a run of `n_rows` pairs and the pair index is `expert * n_rows + row`.
fn moe_picks(n_rows: u32, k: u32) -> Vec<Vec<u32>> {
    (0..n_rows).map(|_| (0..k).collect()).collect()
}

fn moe_slot_table(shape: &ExpertShape, pool_experts: &[u32]) -> (Vec<i32>, Vec<u64>) {
    let n_slots = pool_experts.len() as u64 + 2;
    let mut slot_of = vec![-1i32; shape.n_experts as usize];
    let mut slots = Vec::new();
    let mut used = vec![false; n_slots as usize];
    for (i, &expert) in pool_experts.iter().enumerate() {
        let mut slot = ((i as u64 * 3 + 1) % n_slots) as usize;
        while used[slot] {
            slot = (slot + 1) % used.len();
        }
        used[slot] = true;
        slots.push(slot as u64);
        slot_of[expert as usize] = slot as i32;
    }
    (slot_of, slots)
}

fn moe_pool(
    device: &Device,
    shape: &ExpertShape,
    experts: &[[Vec<u8>; 3]],
    slots: &[u64],
) -> DeviceBuffer {
    let stride = shape.slot_bytes().unwrap();
    let pool = DeviceBuffer::new(device, (slots.len() as u64 + 2) * stride).unwrap();
    for (i, matrices) in experts.iter().enumerate() {
        let base = slots[i] * stride;
        pool.write(base, &matrices[0]).unwrap();
        pool.write(base + shape.up_offset().unwrap(), &matrices[1]).unwrap();
        pool.write(base + shape.down_offset().unwrap(), &matrices[2]).unwrap();
    }
    pool
}

/// `w` (`n_out` rows of `n_in` values of `ty`) times the f32 rows `xs`, in f32:
/// weights are dequantized once per row, then dotted with every row.
fn moe_matvec_rows(
    ty: GgmlType,
    w: &[u8],
    n_out: usize,
    n_in: usize,
    xs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let row_bytes = ty.bytes_for(n_in as u64).unwrap() as usize;
    let mut out = vec![vec![0.0f32; n_out]; xs.len()];
    let mut row = vec![0.0f32; n_in];
    for o in 0..n_out {
        ares_quant::dequantize(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut row).unwrap();
        for (b, x) in xs.iter().enumerate() {
            out[b][o] = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
    }
    out
}

fn moe_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn moe_clamp(g: f32, u: f32, lim: f32) -> (f32, f32) {
    if lim > 0.0 { (g.min(lim), u.clamp(-lim, lim)) } else { (g, u) }
}

fn moe_swiglu_f32(g: f32, u: f32, lim: f32) -> f32 {
    let (g, u) = moe_clamp(g, u, lim);
    g / (1.0 + (-g).exp()) * u
}

fn moe_relative_rms(got: &[f32], want: &[f64]) -> f64 {
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - w;
        err += d * d;
        norm += w * w;
    }
    (err / norm.max(1e-30)).sqrt()
}

fn moe_relative_rms_pairs(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in pairs {
        err += (g - w).powi(2);
        norm += w * w;
    }
    (err / norm.max(1e-30)).sqrt()
}

/// The exact hidden values and output of the six experts for eight rows, for
/// each limit: `hidden[lim][expert * 8 + row][j]` and `out[lim][row * n + o]`.
struct MoeReference {
    hidden: Vec<Vec<Vec<f64>>>,
    out: Vec<Vec<f64>>,
}

fn moe_reference(
    shape: &ExpertShape,
    experts: &[[Vec<u8>; 3]],
    x_rows: &[Vec<f32>],
    lims: &[f32],
) -> MoeReference {
    let (n, ff, k) = (shape.n_embd as usize, shape.n_ff as usize, shape.top_k as usize);
    assert_eq!(x_rows.len(), 8);
    let xq: Vec<Vec<f32>> = x_rows.iter().map(|row| act::dequantized(row)).collect();
    let mut hidden: Vec<Vec<Vec<f64>>> =
        vec![vec![vec![0.0f64; ff]; experts.len() * x_rows.len()]; lims.len()];
    let mut out = vec![vec![0.0f64; x_rows.len() * n]; lims.len()];
    let weight = 1.0f32 / k as f32;
    for (e, matrices) in experts.iter().enumerate() {
        let gate = moe_matvec_rows(shape.gate_ty, &matrices[0], ff, n, &xq);
        let up = moe_matvec_rows(shape.gate_ty, &matrices[1], ff, n, &xq);
        for (li, &lim) in lims.iter().enumerate() {
            for b in 0..x_rows.len() {
                let h = &mut hidden[li][e * x_rows.len() + b];
                for j in 0..ff {
                    let (g, u) = moe_clamp(gate[b][j], up[b][j], lim);
                    h[j] = moe_silu(f64::from(g)) * f64::from(u);
                }
            }
        }
        let down_row_bytes = shape.down_ty.bytes_for(ff as u64).unwrap() as usize;
        let mut wrow = vec![0.0f32; ff];
        for o in 0..n {
            let row = &matrices[2][o * down_row_bytes..(o + 1) * down_row_bytes];
            ares_quant::dequantize(shape.down_ty, row, &mut wrow).unwrap();
            for b in 0..x_rows.len() {
                for li in 0..lims.len() {
                    let h = &hidden[li][e * x_rows.len() + b];
                    let dot: f64 = wrow.iter().zip(h).map(|(w, h)| f64::from(*w) * *h).sum();
                    out[li][b * n + o] += f64::from(weight) * dot;
                }
            }
        }
    }
    MoeReference { hidden, out }
}

/// Checks the clamped decode kernels at the model's width: 384 experts, top-6,
/// 5120 x 2304, for IQ1_S/IQ1_S, IQ1_S/IQ2_XXS and IQ2_XXS/IQ2_XXS, with
/// `lim = 10` (clamps) and `lim = 0` (unchanged values), against the reference.
#[test]
fn experts_with_swiglu_clamp_match_reference() {
    let Some(gpus) = gpus() else { return };
    let types = [
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
        (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
    ];
    let lims = [10.0f32, 0.0f32];
    for (ti, (gate_ty, down_ty)) in types.into_iter().enumerate() {
        let shape = moe_shape(gate_ty, down_ty);
        let (n, ff, k) = (shape.n_embd as usize, shape.n_ff as usize, shape.top_k as usize);
        let experts = moe_experts(&shape, k as u32);
        let pool_experts: Vec<u32> = (0..k as u32).collect();
        let (slot_of, slots) = moe_slot_table(&shape, &pool_experts);
        let mut rng = Rng(0x6d6f_655f_0000_0001u64 + ti as u64);
        let rows = 8usize;
        let x_rows: Vec<Vec<f32>> =
            (0..rows).map(|_| (0..n).map(|_| rng.activation() * 50.0).collect()).collect();
        let reference = moe_reference(&shape, &experts, &x_rows, &lims);
        let mut changed_ref = false;
        for e in 0..experts.len() {
            for row in 0..rows {
                let a = &reference.hidden[0][e * rows + row];
                let b = &reference.hidden[1][e * rows + row];
                if a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6 * x.abs().max(1.0)) {
                    changed_ref = true;
                }
            }
        }
        assert!(changed_ref, "{gate_ty}/{down_ty}: the clamp changed no hidden value");
        for device in gpus {
            let stream = Stream::new(device, 0).unwrap();
            let kernels = Kernels::load(device).unwrap();
            let experts_k = ExpertKernels::load(device).unwrap();
            let pool = moe_pool(device, &shape, &experts, &slots);
            let table_bytes: Vec<u8> = slot_of.iter().flat_map(|s| s.to_le_bytes()).collect();
            let table = moe_upload(device, &table_bytes);
            for n_rows in [1u32, 2, 4, 8] {
                let picks = moe_picks(n_rows, k as u32);
                let record = moe_upload(device, &shape.host_record(&picks, &slot_of));
                let x: Vec<f32> = x_rows[..n_rows as usize].iter().flatten().copied().collect();
                let x_buf = moe_floats(device, &x);
                let act =
                    moe_empty(device, Kernels::quantized_activation_bytes(shape.n_embd, n_rows));
                // SAFETY: the buffers were sized for this shape and number of rows.
                unsafe {
                    kernels
                        .quantize_activations(&stream, x_buf.ptr(), act.ptr(), shape.n_embd, n_rows)
                        .unwrap();
                }
                let hidden_plain = moe_empty(device, shape.hidden_bytes(n_rows));
                let out_plain = moe_empty(device, 4 * u64::from(n_rows) * n as u64);
                let mut runs = Vec::new();
                for &lim in &lims {
                    let hidden = moe_empty(device, shape.hidden_bytes(n_rows));
                    let out = moe_empty(device, 4 * u64::from(n_rows) * n as u64);
                    // SAFETY: the buffers were sized for this shape and number of rows.
                    unsafe {
                        experts_k
                            .experts_clamped(
                                &stream,
                                &shape,
                                pool.ptr(),
                                table.ptr(),
                                None,
                                record.ptr(),
                                act.ptr(),
                                hidden.ptr(),
                                out.ptr(),
                                None,
                                n_rows,
                                Some(k as u32),
                                lim,
                            )
                            .unwrap();
                    }
                    runs.push((
                        moe_read_bytes(&stream, &hidden, shape.hidden_bytes(n_rows) as usize),
                        moe_read_f32(&stream, &out, n_rows as usize * n),
                    ));
                }
                // lim = 0 must give the bits of the existing unclamped kernel.
                // SAFETY: the buffers are sized as above.
                unsafe {
                    experts_k
                        .experts(
                            &stream,
                            &shape,
                            pool.ptr(),
                            table.ptr(),
                            None,
                            record.ptr(),
                            act.ptr(),
                            hidden_plain.ptr(),
                            out_plain.ptr(),
                            None,
                            n_rows,
                            Some(k as u32),
                        )
                        .unwrap();
                }
                let plain_hidden =
                    moe_read_bytes(&stream, &hidden_plain, shape.hidden_bytes(n_rows) as usize);
                let plain_out = moe_read_f32(&stream, &out_plain, n_rows as usize * n);
                assert_eq!(&plain_hidden, &runs[1].0, "{gate_ty}/{down_ty}: lim 0 hidden");
                assert_eq!(&plain_out, &runs[1].1, "{gate_ty}/{down_ty}: lim 0 output");
                for (li, &lim) in lims.iter().enumerate() {
                    let (hidden_bytes, out_vals) = &runs[li];
                    let pairs = (n_rows as usize) * k;
                    let scales_at = (pairs * ff).next_multiple_of(16);
                    let mut hidden_steps = 0.0f64;
                    for p in 0..pairs {
                        let expert = p / n_rows as usize;
                        let row = p % n_rows as usize;
                        let want = &reference.hidden[li][expert * rows + row];
                        let codes = &hidden_bytes[p * ff..(p + 1) * ff];
                        let scales = bytes_f32(
                            &hidden_bytes[scales_at + p * (ff / 32) * 8..][..(ff / 32) * 8],
                        );
                        for (j, code) in codes.iter().enumerate() {
                            let d = scales[2 * (j / 32)];
                            let got = f64::from(d) * f64::from(*code as i8);
                            let step = f64::from(d).max(1e-12);
                            let steps = ((got - want[j]).abs() - 1e-4 * want[j].abs()) / step;
                            assert!(
                                steps.is_finite(),
                                "{gate_ty}/{down_ty}, lim {lim}, pair {p} value {j}: {got} \
                                 against {}",
                                want[j]
                            );
                            hidden_steps = hidden_steps.max(steps);
                        }
                        for (group, s) in scales.chunks_exact(2).enumerate() {
                            let sum: i32 = codes[group * 32..(group + 1) * 32]
                                .iter()
                                .map(|c| i32::from(*c as i8))
                                .sum();
                            assert!(
                                (s[1] - s[0] * sum as f32).abs() <= 1e-5 * s[1].abs().max(1e-20),
                                "{gate_ty}/{down_ty}: hidden scale sum, pair {p}"
                            );
                        }
                    }
                    assert!(
                        hidden_steps <= 0.75,
                        "{gate_ty}/{down_ty}, lim {lim}, {n_rows} rows: hidden off by \
                         {hidden_steps} steps"
                    );
                    let want_out = &reference.out[li][..n_rows as usize * n];
                    let dev = moe_relative_rms(out_vals, want_out);
                    assert!(
                        dev <= 0.05,
                        "{gate_ty}/{down_ty}, lim {lim}, {n_rows} rows: output off by {dev}"
                    );
                }
                assert_ne!(
                    runs[0].0, runs[1].0,
                    "{gate_ty}/{down_ty}, {n_rows} rows: clamp changed no hidden bytes"
                );
                assert_ne!(
                    runs[0].1, runs[1].1,
                    "{gate_ty}/{down_ty}, {n_rows} rows: clamp changed no output"
                );
            }
        }
    }
}

/// The hidden value at `(pair position, column)` of the many-row gate and up
/// kernel, decoded from the f16 layout (`rows_hidden_bytes`).
fn moe_rows_hidden_value(
    shape: &ExpertShape,
    n_rows: u32,
    hidden: &[u8],
    pos: usize,
    j: usize,
) -> f64 {
    let ff = shape.n_ff as usize;
    let pairs = (n_rows * shape.top_k) as usize;
    let scales_at = (2 * ff * pairs).next_multiple_of(16);
    let (group, r) = (j / 16, j % 16);
    let at = group * 16 + 2 * (r % 8) + r / 8;
    let bytes_at = 2 * (pos * ff + at);
    let value = f64::from(ares_quant::f16_to_f32(u16::from_le_bytes([
        hidden[bytes_at],
        hidden[bytes_at + 1],
    ])));
    let scale_at = scales_at + 4 * ((j / 64) * pairs + pos);
    let scale = f64::from(f32::from_le_bytes(hidden[scale_at..scale_at + 4].try_into().unwrap()));
    value * scale
}

/// The many-row gate and up clamp at the model's width (384 experts, top-6,
/// 5120 x 2304, 32 rows, tile 64 = the largest shared-memory item): the hidden
/// values of 48 sampled columns against the clamped formula, lim 0 bit for bit
/// equal to the unclamped kernel, and `rows_experts_clamped` against down on
/// the device's hidden values.
#[test]
fn rows_experts_with_swiglu_clamp_match_reference() {
    let Some(gpus) = gpus() else { return };
    let types = [
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
        (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
    ];
    for (ti, (gate_ty, down_ty)) in types.into_iter().enumerate() {
        let shape = moe_shape(gate_ty, down_ty);
        let (n, ff, k) = (shape.n_embd as usize, shape.n_ff as usize, shape.top_k as usize);
        let n_rows = 32u32;
        let tile = 64u32;
        let experts = moe_experts(&shape, k as u32);
        let pool_experts: Vec<u32> = (0..k as u32).collect();
        let (_, slots) = moe_slot_table(&shape, &pool_experts);
        let mut rng = Rng(0x6d6f_655f_0001_0001u64 + ti as u64);
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation() * 50.0).collect();
        let samples: Vec<usize> = (0..48).map(|i| i * ff / 48).collect();
        // The reference of the sampled columns from the original f32 rows (the
        // device reads f16 activations, hence the 2e-3 tolerance).
        let mut want_hidden = Vec::new();
        for &lim in &[10.0f32, 0.0f32] {
            let mut per_lim = Vec::new();
            for e in 0..k {
                let [gate_w, up_w, _] = &experts[e];
                let gate_row = shape.gate_ty.bytes_for(n as u64).unwrap() as usize;
                let mut gw = vec![0.0f32; n];
                let mut uw = vec![0.0f32; n];
                for &j in &samples {
                    ares_quant::dequantize(
                        shape.gate_ty,
                        &gate_w[j * gate_row..(j + 1) * gate_row],
                        &mut gw,
                    )
                    .unwrap();
                    ares_quant::dequantize(
                        shape.gate_ty,
                        &up_w[j * gate_row..(j + 1) * gate_row],
                        &mut uw,
                    )
                    .unwrap();
                    let mut values = Vec::with_capacity(n_rows as usize);
                    for b in 0..n_rows as usize {
                        let xr = &x[b * n..(b + 1) * n];
                        let g: f32 = gw.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let u: f32 = uw.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let (gc, uc) = moe_clamp(g, u, lim);
                        values.push(moe_silu(f64::from(gc)) * f64::from(uc));
                    }
                    per_lim.push((j, e, values));
                }
            }
            want_hidden.push(per_lim);
        }
        let mut changed_ref = false;
        for a in &want_hidden[0] {
            let b = want_hidden[1].iter().find(|entry| entry.0 == a.0 && entry.1 == a.1).unwrap();
            if a.2.iter().zip(&b.2).any(|(x, y)| (x - y).abs() > 1e-6 * x.abs().max(1.0)) {
                changed_ref = true;
            }
        }
        assert!(changed_ref, "{gate_ty}/{down_ty}: the clamp changed no sampled hidden value");
        for device in gpus {
            let stream = Stream::new(device, 0).unwrap();
            let kernels = Kernels::load(device).unwrap();
            let rows_k = ExpertRowKernels::load(device).unwrap();
            let pool = moe_pool(device, &shape, &experts, &slots);
            let stride = shape.slot_bytes().unwrap();
            let mut addresses = vec![0u64; shape.n_experts as usize];
            for (i, &expert) in pool_experts.iter().enumerate() {
                addresses[expert as usize] = pool.ptr().as_raw() + slots[i] * stride;
            }
            let addresses_buf = moe_upload(
                device,
                &addresses.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<_>>(),
            );
            let picks = moe_picks(n_rows, k as u32);
            let mut record_bytes = vec![0u8; 16];
            for ids in &picks {
                for id in ids {
                    record_bytes.extend(id.to_le_bytes());
                }
            }
            let weight = 1.0f32 / k as f32;
            for _ in 0..n_rows as usize * k {
                record_bytes.extend(weight.to_le_bytes());
            }
            let record = moe_upload(device, &record_bytes);
            let plan_bytes = shape.rows_plan_bytes(n_rows, tile);
            let plan = moe_empty(device, plan_bytes);
            // SAFETY: buffers sized for this shape, rows and tile.
            unsafe {
                rows_k
                    .plan_rows(&stream, &shape, n_rows, tile, record.ptr(), plan.ptr(), 17)
                    .unwrap();
            }
            let plan_data = moe_read_bytes(&stream, &plan, plan_bytes as usize);
            let parsed_plan = RowsPlan::parse(&plan_data, &shape, n_rows, tile).unwrap();
            let x_buf = moe_floats(device, &x);
            let act = moe_empty(device, shape.rows_activation_bytes(n_rows));
            // SAFETY: the activation buffer holds the f16 form of these rows.
            unsafe {
                kernels
                    .prepare_prefill_activations(
                        &stream,
                        PrefillPath::F16,
                        x_buf.ptr(),
                        act.ptr(),
                        shape.n_embd,
                        n_rows,
                    )
                    .unwrap();
            }
            let mut hidden_runs = Vec::new();
            for &lim in &[10.0f32, 0.0f32] {
                let hidden = moe_empty(device, shape.rows_hidden_bytes(n_rows));
                // SAFETY: the buffers are sized for this shape, rows and tile.
                unsafe {
                    rows_k
                        .rows_gate_up_clamped(
                            &stream,
                            &shape,
                            n_rows,
                            tile,
                            addresses_buf.ptr(),
                            plan.ptr(),
                            act.ptr(),
                            hidden.ptr(),
                            lim,
                        )
                        .unwrap();
                }
                hidden_runs.push(moe_read_bytes(
                    &stream,
                    &hidden,
                    shape.rows_hidden_bytes(n_rows) as usize,
                ));
            }
            // lim = 0 is the bits of rows_gate_up.
            let hidden_plain = moe_empty(device, shape.rows_hidden_bytes(n_rows));
            // SAFETY: the buffers are sized as above.
            unsafe {
                rows_k
                    .rows_gate_up(
                        &stream,
                        &shape,
                        n_rows,
                        tile,
                        addresses_buf.ptr(),
                        plan.ptr(),
                        act.ptr(),
                        hidden_plain.ptr(),
                    )
                    .unwrap();
            }
            let hidden_plain_bytes =
                moe_read_bytes(&stream, &hidden_plain, shape.rows_hidden_bytes(n_rows) as usize);
            assert_eq!(
                hidden_plain_bytes, hidden_runs[1],
                "{gate_ty}/{down_ty}: lim 0 rows_gate_up bits"
            );
            for (li, &lim) in [10.0f32, 0.0f32].iter().enumerate() {
                let hidden_bytes = &hidden_runs[li];
                let pairs = (0..k)
                    .flat_map(|e| (0..n_rows as usize).map(move |b| (e, b)))
                    .flat_map(|(e, b)| samples.iter().map(move |j| (e, b, *j)));
                let pairs: Vec<_> = pairs
                    .map(|(e, b, j)| {
                        let pair = (b * k + e) as u32;
                        let pos = parsed_plan.position(pair).unwrap() as usize;
                        let got = moe_rows_hidden_value(&shape, n_rows, hidden_bytes, pos, j);
                        let want = want_hidden[li]
                            .iter()
                            .find(|entry| entry.0 == j && entry.1 == e)
                            .unwrap()
                            .2[b];
                        (got, want)
                    })
                    .collect();
                let dev = moe_relative_rms_pairs(pairs.into_iter());
                assert!(dev <= 5e-3, "{gate_ty}/{down_ty}, lim {lim}: rows hidden off by {dev}");
            }
            assert_ne!(
                hidden_runs[0], hidden_runs[1],
                "{gate_ty}/{down_ty}: clamp changed no rows hidden byte"
            );
            // rows_experts_clamped: same hidden as the gate and up launch, and
            // the output of down on the device's hidden values. The down kernels add to the
            // rows' fixed-point sums, which rows_sum_fold adds once to the output.
            let hidden_c = moe_empty(device, shape.rows_hidden_bytes(n_rows));
            let out_c = moe_empty(device, 4 * u64::from(n_rows) * n as u64);
            let sum_c = moe_empty(device, shape.rows_sum_bytes(n_rows));
            let hidden_s = moe_empty(device, shape.rows_hidden_bytes(n_rows));
            let out_s = moe_empty(device, 4 * u64::from(n_rows) * n as u64);
            let sum_s = moe_empty(device, shape.rows_sum_bytes(n_rows));
            let factors = act.ptr().offset(shape.rows_activation_scales_offset(n_rows));
            // SAFETY: buffers sized for this shape, rows and tile.
            unsafe {
                rows_k
                    .rows_experts_clamped(
                        &stream,
                        &shape,
                        n_rows,
                        tile,
                        addresses_buf.ptr(),
                        plan.ptr(),
                        act.ptr(),
                        hidden_c.ptr(),
                        sum_c.ptr(),
                        10.0,
                    )
                    .unwrap();
                rows_k
                    .rows_gate_up_clamped(
                        &stream,
                        &shape,
                        n_rows,
                        tile,
                        addresses_buf.ptr(),
                        plan.ptr(),
                        act.ptr(),
                        hidden_s.ptr(),
                        10.0,
                    )
                    .unwrap();
                rows_k
                    .rows_down(
                        &stream,
                        &shape,
                        n_rows,
                        tile,
                        addresses_buf.ptr(),
                        plan.ptr(),
                        act.ptr(),
                        hidden_s.ptr(),
                        sum_s.ptr(),
                    )
                    .unwrap();
                rows_k
                    .rows_sum_fold(&stream, &shape, n_rows, factors, out_c.ptr(), sum_c.ptr())
                    .unwrap();
                rows_k
                    .rows_sum_fold(&stream, &shape, n_rows, factors, out_s.ptr(), sum_s.ptr())
                    .unwrap();
            }
            let hidden_c_bytes =
                moe_read_bytes(&stream, &hidden_c, shape.rows_hidden_bytes(n_rows) as usize);
            assert_eq!(hidden_c_bytes, hidden_runs[0], "{gate_ty}/{down_ty}: rows_experts hidden");
            let out_c_vals = moe_read_f32(&stream, &out_c, n_rows as usize * n);
            let out_s_vals = moe_read_f32(&stream, &out_s, n_rows as usize * n);
            let out_s_f64: Vec<f64> = out_s_vals.iter().map(|v| f64::from(*v)).collect();
            let out_dev = moe_relative_rms(&out_c_vals, &out_s_f64);
            assert!(out_dev <= 1e-5, "{gate_ty}/{down_ty}: rows_experts output {out_dev}");
            // Sampled output rows against down times the device's hidden values.
            let hidden_bytes = &hidden_runs[0];
            let weight = 1.0f64 / k as f64;
            let mut output_pairs = Vec::new();
            for o in [0usize, 512, 1024, 2048, 5119] {
                for b in 0..n_rows as usize {
                    let mut want = 0.0f64;
                    for e in 0..k {
                        let pair = (b * k + e) as u32;
                        let pos = parsed_plan.position(pair).unwrap() as usize;
                        let mut h = vec![0.0f64; ff];
                        for j in 0..ff {
                            h[j] = moe_rows_hidden_value(&shape, n_rows, hidden_bytes, pos, j);
                        }
                        let down_row_bytes = shape.down_ty.bytes_for(ff as u64).unwrap() as usize;
                        let mut wrow = vec![0.0f32; ff];
                        ares_quant::dequantize(
                            shape.down_ty,
                            &experts[e][2][o * down_row_bytes..(o + 1) * down_row_bytes],
                            &mut wrow,
                        )
                        .unwrap();
                        let dot: f64 = wrow.iter().zip(&h).map(|(w, h)| f64::from(*w) * *h).sum();
                        want += weight * dot;
                    }
                    let got = f64::from(out_c_vals[b * n + o]);
                    output_pairs.push((got, want));
                }
            }
            let output_dev = moe_relative_rms_pairs(output_pairs.into_iter());
            assert!(output_dev <= 2e-3, "{gate_ty}/{down_ty}: down product off by {output_dev}");
        }
    }
}

/// `silu(min(gate, lim)) * clamp(up, -lim, lim)` quantized for the shared
/// expert's down product, over n_ff = 2304 values, 1 and 32 rows, lim 10 and 0:
/// the f32 copy within 1e-6 of the formula and the whole layout byte for byte
/// equal to `ares_quant::act::quantize`.
#[test]
fn shared_swiglu_clamp_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let n_in = 2304usize;
    for device in gpus {
        let stream = Stream::new(device, 0).unwrap();
        let kernels = DeepSeek41Kernels::load(device).unwrap();
        for rows in [1u32, 32] {
            let n_values = rows as usize * n_in;
            let mut rng = Rng(0x6d6f_655f_0002_0001u64 + u64::from(rows));
            let mut gate: Vec<f32> = (0..n_values).map(|_| rng.activation() * 15.0).collect();
            let mut up: Vec<f32> = (0..n_values).map(|_| rng.activation() * 15.0).collect();
            gate[0] = 25.0;
            up[0] = -25.0;
            gate[1] = 15.0;
            up[1] = 20.0;
            let gate_buf = moe_floats(device, &gate);
            let up_buf = moe_floats(device, &up);
            let mut seen_quant = Vec::new();
            for &lim in &[10.0f32, 0.0f32] {
                let layout = act::Layout::of(n_values as u64);
                let out = moe_empty(device, layout.bytes);
                // SAFETY: the buffers hold n_values f32 values and the act layout.
                unsafe {
                    kernels
                        .swiglu_clamp_quant(
                            &stream,
                            gate_buf.ptr(),
                            up_buf.ptr(),
                            lim,
                            out.ptr(),
                            n_values as u32,
                        )
                        .unwrap();
                }
                let bytes = moe_read_bytes(&stream, &out, layout.bytes as usize);
                let values_at = layout.values_at as usize;
                let got: Vec<f32> = bytes[values_at..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let want: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| f64::from(moe_swiglu_f32(g, u, lim)))
                    .collect();
                let dev = rel_max(&got, &want);
                assert!(dev <= 1e-6, "lim {lim}, {rows} rows: swiglu f32 off by {dev}");
                assert_eq!(
                    bytes,
                    act::quantize(&got),
                    "lim {lim}, {rows} rows: the activation layout"
                );
                seen_quant.push(got);
            }
            assert!(
                seen_quant[0].iter().zip(&seen_quant[1]).any(|(a, b)| a != b),
                "{rows} rows: the clamp changed no value"
            );
        }
    }
}

/// The shared expert's f16 SwiGLU clamp over n_ff = 2304 values, 1 and 32 rows:
/// decoded values within 1e-3 of the formula, and lim 0 byte for byte equal to
/// `LayerKernels::swiglu_f16` (the same f16 row layout and row factors).
#[test]
fn shared_swiglu_clamp_f16_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let n_in = 2304usize;
    let pitch = {
        let lines = (n_in * 2 + 127) / 128 + 1;
        (lines | 1) * 64
    };
    for device in gpus {
        let stream = Stream::new(device, 0).unwrap();
        let kernels = DeepSeek41Kernels::load(device).unwrap();
        let layers = LayerKernels::load(device).unwrap();
        for rows in [1u32, 32] {
            let n_rows = rows as usize;
            let mut rng = Rng(0x6d6f_655f_0003_0001u64 + u64::from(rows));
            let mut gate: Vec<f32> = (0..n_rows * n_in).map(|_| rng.activation() * 15.0).collect();
            let mut up: Vec<f32> = (0..n_rows * n_in).map(|_| rng.activation() * 15.0).collect();
            gate[0] = 25.0;
            up[0] = -25.0;
            gate[1] = 15.0;
            up[1] = 20.0;
            if gate.len() > n_in {
                gate[n_in] = 15.0;
            }
            let gate_buf = moe_floats(device, &gate);
            let up_buf = moe_floats(device, &up);
            let bytes_len =
                Kernels::prefill_activation_bytes(PrefillPath::F16, n_in as u32, rows) as usize;
            let factors_at = (n_rows * pitch * 2 + 15) & !15usize;
            let mut seen = Vec::new();
            for &lim in &[10.0f32, 0.0f32] {
                let out = moe_empty(device, bytes_len as u64);
                // SAFETY: the buffers hold rows of n_in f32 values and the f16 form.
                unsafe {
                    kernels
                        .swiglu_clamp_f16(
                            &stream,
                            gate_buf.ptr(),
                            up_buf.ptr(),
                            lim,
                            out.ptr(),
                            rows,
                            n_in as u32,
                        )
                        .unwrap();
                }
                let bytes = moe_read_bytes(&stream, &out, bytes_len);
                let factors: Vec<f32> = bytes[factors_at..factors_at + 4 * n_rows]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let mut got = Vec::with_capacity(n_rows * n_in);
                for row in 0..n_rows {
                    for j in 0..n_in {
                        let at = 2 * (row * pitch + j);
                        let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                        got.push(ares_quant::f16_to_f32(bits) * factors[row]);
                    }
                }
                let want: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| f64::from(moe_swiglu_f32(g, u, lim)))
                    .collect();
                let dev = rel_max(&got, &want);
                assert!(dev <= 1e-3, "lim {lim}, {rows} rows: swiglu f16 off by {dev}");
                seen.push(got);
                if lim == 0.0 {
                    let plain = moe_empty(device, bytes_len as u64);
                    // SAFETY: the buffers hold the same rows.
                    unsafe {
                        layers
                            .swiglu_f16(
                                &stream,
                                gate_buf.ptr(),
                                up_buf.ptr(),
                                plain.ptr(),
                                rows,
                                n_in as u32,
                            )
                            .unwrap();
                    }
                    assert_eq!(
                        bytes,
                        moe_read_bytes(&stream, &plain, bytes_len),
                        "{rows} rows: lim 0 f16 bits differ from ares_swiglu_f16"
                    );
                }
            }
            assert!(
                seen[0].iter().zip(&seen[1]).any(|(a, b)| a != b),
                "{rows} rows: the clamp changed no f16 value"
            );
        }
    }
}

// Tests of the DeepSeek-V4.1 Engram kernels (`ares_ds4_engram_dequant` and
// `ares_ds4_engram_gate`).

/// The `apply_engram` gate and value update, with f64 sums and the gate
/// rounded to f32, as `crates/model/src/deepseek41/reference/mod.rs` does it.
fn engram_gate_reference(
    h: &[f32],
    kv: &[f32],
    w: &[f32],
    hc: usize,
    dim: usize,
    rows: usize,
    eps: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; h.len()];
    for r in 0..rows {
        let row_kv = &kv[r * (hc + 1) * dim..(r + 1) * (hc + 1) * dim];
        let value = &row_kv[hc * dim..(hc + 1) * dim];
        for s in 0..hc {
            let stream_h = &h[(r * hc + s) * dim..(r * hc + s + 1) * dim];
            let stream_k = &row_kv[s * dim..(s + 1) * dim];
            let stream_w = &w[s * dim..(s + 1) * dim];
            let mut dot = 0.0f64;
            let mut sum_h = 0.0f64;
            let mut sum_k = 0.0f64;
            for d in 0..dim {
                let hv = f64::from(stream_h[d]);
                let kv = f64::from(stream_k[d]);
                let wv = f64::from(stream_w[d]);
                dot += hv * wv * kv;
                sum_h += hv * hv;
                sum_k += kv * kv;
            }
            let width = dim as f64;
            dot *= 1.0 / (sum_h / width + eps).sqrt();
            dot *= 1.0 / (sum_k / width + eps).sqrt();
            dot *= width.powf(-0.5);
            let signed = dot.abs().max(1e-6).sqrt().copysign(dot);
            let gate = sigmoid(signed) as f32;
            let g = f64::from(gate);
            let base = (r * hc + s) * dim;
            for d in 0..dim {
                out[base + d] = (f64::from(stream_h[d]) + g * f64::from(value[d])) as f32;
            }
        }
    }
    out
}

/// Eight IQ4_NL rows of 256 values (144 bytes) at the extremes of the f16
/// scale: the largest finite scale with both signs, the smallest subnormal
/// with both signs, signed zero, the smallest normal and `-1.0`, with nibbles
/// that reach every code point of the table.
fn engram_iq4nl_extreme_rows() -> Vec<Vec<u8>> {
    let scales = [0x7bffu16, 0xfbff, 0x0001, 0x8001, 0x0000, 0x8000, 0x0400, 0xbc00];
    let mut rows = Vec::with_capacity(scales.len());
    for (r, &scale) in scales.iter().enumerate() {
        let mut row = Vec::with_capacity(144);
        for block in 0..8usize {
            row.extend_from_slice(&scale.to_le_bytes());
            for j in 0..16usize {
                let low = ((j + 3 * r + 5 * block) & 0xf) as u8;
                let high = ((j + 5 * r + 3 * block + 1) & 0xf) as u8;
                row.push(low | (high << 4));
            }
        }
        rows.push(row);
    }
    rows
}

#[test]
fn engram_dequant_iq4nl_rounds_to_bf16() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let ty = ares_core::GgmlType::IQ4_NL;
    let (row_dim, row_bytes) = (256usize, 144usize);
    let extremes = engram_iq4nl_extreme_rows();
    // 24 rows is one token of one Engram layer and 48 rows are two tokens (or
    // both Engram layers of one token): `(ngram_size - 1) * heads_per_ngram`.
    for (rows, seed) in [(24usize, 0x41d2_9f3b_7c5e_1001u64), (48usize, 0x9a37_c4e1_25b8_7f03)] {
        let mut rng = ares_testing::Rng(seed);
        let mut staged = Vec::with_capacity(rows * row_bytes);
        for row in &extremes {
            staged.extend_from_slice(row);
        }
        let random = ares_testing::blocks::random_blocks(
            &mut rng,
            ty,
            (rows - extremes.len()) * (row_dim / 32),
        );
        staged.extend_from_slice(&random);
        assert_eq!(staged.len(), rows * row_bytes);

        let mut want = vec![0.0f32; rows * row_dim];
        for r in 0..rows {
            let mut decoded = vec![0.0f32; row_dim];
            ares_quant::dequantize(ty, &staged[r * row_bytes..(r + 1) * row_bytes], &mut decoded)
                .unwrap();
            for (e, v) in decoded.into_iter().enumerate() {
                want[r * row_dim + e] = bf16_round(v);
            }
        }

        let staged_buf = common::upload(&gpu.device, &staged);
        let out = gpu.empty(rows * row_dim);
        unsafe {
            gpu.kernels
                .engram_dequant(
                    &gpu.stream,
                    staged_buf.ptr(),
                    out.ptr(),
                    rows as u32,
                    row_bytes as u32,
                    row_dim as u32,
                    ty,
                )
                .unwrap();
        }
        let got = gpu.read(&out, rows * row_dim);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "rows {rows}, row {}, value {}: {g} for {w}",
                i / row_dim,
                i % row_dim
            );
        }
    }
}

#[test]
fn engram_gate_matches_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let eps = 1e-6f32;
    let cases = [
        (4usize, 5120usize, 4usize, 0x3a9c_51e7_2b4d_6f11u64),
        (1, 5120, 1, 0x7e21_b9c4_8a3f_d502),
        (2, 6144, 2, 0xc4d7_13e9_6a25_8b03),
        (3, 384, 2, 0x5b68_2f91_d4c7_3e04),
    ];
    for (hc, dim, rows, seed) in cases {
        let mut rng = ares_testing::Rng(seed);
        let h_vals = rng.floats(rows * hc * dim, 1.5);
        let kv_vals = rng.floats(rows * (hc + 1) * dim, 2.0);
        let w_vals = rng.floats(hc * dim, 1.0);
        let h = gpu.floats(&h_vals);
        let kv = gpu.floats(&kv_vals);
        let w = gpu.floats(&w_vals);
        unsafe {
            gpu.kernels
                .engram_gate(
                    &gpu.stream,
                    h.ptr(),
                    kv.ptr(),
                    w.ptr(),
                    hc as u32,
                    dim as u32,
                    rows as u32,
                    eps,
                )
                .unwrap();
        }
        let got = gpu.read(&h, rows * hc * dim);
        let want = engram_gate_reference(&h_vals, &kv_vals, &w_vals, hc, dim, rows, f64::from(eps));
        let want64: Vec<f64> = want.iter().map(|v| f64::from(*v)).collect();
        let error = rel_max(&got, &want64);
        assert!(error <= 1e-5, "hc {hc}, dim {dim}, rows {rows}: rel_max {error:.3e}");
        assert_eq!(gpu.read(&kv, rows * (hc + 1) * dim), kv_vals, "kv was modified");
        assert_eq!(gpu.read(&w, hc * dim), w_vals, "gate weights were modified");
    }

    // A targeted case with the real geometry: stream 0 has an exactly
    // orthogonal key (`dot` 0), streams 1 and 2 are just inside the 1e-6 clamp
    // with opposite signs, and stream 3 is strongly negative.
    let (hc, dim, rows) = (4usize, 5120usize, 1usize);
    let h_vals = vec![1.0f32; hc * dim];
    let mut kv_vals = vec![0.0f32; (hc + 1) * dim];
    let w_vals = vec![1.0f32; hc * dim];
    for d in 0..dim {
        let alternating = if d % 2 == 0 { 1.0f32 } else { -1.0f32 };
        // Stream 0 is exactly orthogonal to h: dot is 0.
        kv_vals[d] = alternating;
        // Streams 1 and 2 sit just inside the 1e-6 clamp, negative and positive.
        kv_vals[dim + d] = if d == 0 { 1.0 - 1e-5 } else { alternating };
        kv_vals[2 * dim + d] = if d == 0 { 1.0 + 1e-5 } else { alternating };
        // Stream 3 is strongly negative.
        kv_vals[3 * dim + d] = -1.0;
        // The shared value is nonzero and of both signs.
        kv_vals[4 * dim + d] = if d % 3 == 0 { -0.75f32 } else { 0.5 + (d % 5) as f32 * 0.1 };
    }
    let h = gpu.floats(&h_vals);
    let kv = gpu.floats(&kv_vals);
    let w = gpu.floats(&w_vals);
    unsafe {
        gpu.kernels
            .engram_gate(
                &gpu.stream,
                h.ptr(),
                kv.ptr(),
                w.ptr(),
                hc as u32,
                dim as u32,
                rows as u32,
                eps,
            )
            .unwrap();
    }
    let got = gpu.read(&h, hc * dim);
    let want = engram_gate_reference(&h_vals, &kv_vals, &w_vals, hc, dim, rows, f64::from(eps));
    let want64: Vec<f64> = want.iter().map(|v| f64::from(*v)).collect();
    let error = rel_max(&got, &want64);
    assert!(error <= 1e-5, "near-zero dot: rel_max {error:.3e}");
    assert_eq!(gpu.read(&kv, (hc + 1) * dim), kv_vals, "kv was modified");
    assert_eq!(gpu.read(&w, hc * dim), w_vals, "gate weights were modified");
}

/// `matvec_precise` over many activation rows decodes each output row once and
/// reuses it, and every row of the batch has the exact bits of a one-row launch
/// on that row, for every weight type. Also checks the accepted batch range.
#[test]
fn precise_matvec_batch_matches_one_row_launches_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x6d76_6261_7463_6831);
    for device in gpus {
        let gpu = Gpu::new(device);
        for ty in TYPES {
            let bv = ty.block_values() as usize;
            let n_in = if bv == 1 { 128 } else { bv };
            let n_out = 5usize;
            let w = random_blocks(&mut rng, ty, n_out * (n_in / bv));
            let dw = ds4_rfs_bytes(&gpu, &w);
            let batches: &[usize] = if matches!(ty, GgmlType::Q4_K) {
                &[2, 11, MAX_PRECISE_BATCH as usize]
            } else {
                &[2, 11]
            };
            for &n_batch in batches {
                let x: Vec<f32> = (0..n_in * n_batch).map(|_| rng.activation()).collect();
                let q = act::quantize(&x);
                let dq = ds4_rfs_bytes(&gpu, &q);
                let dy = DeviceBuffer::new(device, (n_batch * n_out * 4).max(16) as u64).unwrap();
                dy.write(0, &vec![0xFFu8; n_batch * n_out * 4]).unwrap();
                // SAFETY: the buffers were sized for these shapes just above.
                unsafe {
                    gpu.kernels
                        .matvec_precise(
                            &gpu.stream,
                            ty,
                            dw.ptr(),
                            dq.ptr(),
                            dy.ptr(),
                            n_in as u32,
                            n_out as u32,
                            n_batch as u32,
                        )
                        .unwrap();
                }
                let got = gpu.read(&dy, n_batch * n_out);
                let dqr =
                    DeviceBuffer::new(device, act::Layout::of(n_in as u64).bytes.max(16)).unwrap();
                let dyr = DeviceBuffer::new(device, (n_out * 4).max(16) as u64).unwrap();
                dyr.write(0, &vec![0xFFu8; n_out * 4]).unwrap();
                for b in 0..n_batch {
                    let q_row = act::quantize(&x[b * n_in..(b + 1) * n_in]);
                    dqr.write(0, &q_row).unwrap();
                    // SAFETY: the buffers were sized for one row of this shape.
                    unsafe {
                        gpu.kernels
                            .matvec_precise(
                                &gpu.stream,
                                ty,
                                dw.ptr(),
                                dqr.ptr(),
                                dyr.ptr(),
                                n_in as u32,
                                n_out as u32,
                                1,
                            )
                            .unwrap();
                    }
                    let got_row = gpu.read(&dyr, n_out);
                    for r in 0..n_out {
                        assert_eq!(
                            got[b * n_out + r].to_bits(),
                            got_row[r].to_bits(),
                            "{ty}, {n_batch} rows, row {b}, output {r}"
                        );
                    }
                }
            }
        }
        let word = ds4_rfs_bytes(&gpu, &[0u8; 16]);
        let y = ds4_rfs_bytes(&gpu, &[0u8; 16]);
        // SAFETY: the pointers are valid for the calls that fail validation; no launch runs.
        unsafe {
            assert!(
                gpu.kernels
                    .matvec_precise(
                        &gpu.stream,
                        GgmlType::F32,
                        word.ptr(),
                        word.ptr(),
                        y.ptr(),
                        32,
                        1,
                        0,
                    )
                    .is_err()
            );
            assert!(
                gpu.kernels
                    .matvec_precise(
                        &gpu.stream,
                        GgmlType::F32,
                        word.ptr(),
                        word.ptr(),
                        y.ptr(),
                        32,
                        1,
                        MAX_PRECISE_BATCH + 1,
                    )
                    .is_err()
            );
        }
    }
}

/// The fast Q6_K head matvec stages each block in shared memory and decodes
/// eight values per lane, but keeps the generic precise kernel's lane
/// partition, double sum order and warp reduction. Every output is bit for
/// bit `matvec_precise`'s, for widths around the block and a weight pointer
/// only 2-byte aligned. The shape and alignment checks refuse bad calls.
#[test]
fn precise_q6_fast_matches_precise_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x7171_6661_7374_4831);
    for device in gpus {
        let gpu = Gpu::new(device);
        for &(n_in, n_out) in &[(256usize, 1usize), (512, 5), (768, 8), (1280, 9), (5120, 17)] {
            let blocks = n_in / 256;
            let w = random_blocks(&mut rng, GgmlType::Q6_K, n_out * blocks);
            let x: Vec<f32> = (0..n_in).map(|_| rng.activation()).collect();
            let q = act::quantize(&x);
            let dq = ds4_rfs_bytes(&gpu, &q);
            for w_offset in [0u64, 2] {
                let mut padded = vec![0u8; w_offset as usize];
                padded.extend_from_slice(&w);
                let dw = ds4_rfs_bytes(&gpu, &padded);
                let wptr = dw.ptr().offset(w_offset);
                let slow = ds4_rfs_sentinel(&gpu, n_out * 4);
                let fast = ds4_rfs_sentinel(&gpu, n_out * 4);
                // SAFETY: the buffers hold one activation row and the matrix
                // for these shapes; `wptr` is 2-byte aligned.
                unsafe {
                    gpu.kernels
                        .matvec_precise(
                            &gpu.stream,
                            GgmlType::Q6_K,
                            wptr,
                            dq.ptr(),
                            slow.ptr(),
                            n_in as u32,
                            n_out as u32,
                            1,
                        )
                        .unwrap();
                    gpu.kernels
                        .matvec_precise_q6_fast(
                            &gpu.stream,
                            wptr,
                            dq.ptr(),
                            fast.ptr(),
                            n_in as u32,
                            n_out as u32,
                        )
                        .unwrap();
                }
                let want = gpu.read(&slow, n_out);
                let got = gpu.read(&fast, n_out);
                for (r, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "n_in {n_in}, n_out {n_out}, weight offset {w_offset}, row {r}: {g:e} for {w:e}",
                    );
                }
            }
        }
        let wb = ds4_rfs_sentinel(&gpu, 512);
        let qb = ds4_rfs_sentinel(&gpu, 2048);
        let yb = ds4_rfs_sentinel(&gpu, 64);
        // SAFETY: the pointers are valid for the calls that fail validation;
        // no launch runs for those, and the zero-output call launches nothing.
        unsafe {
            assert!(
                gpu.kernels
                    .matvec_precise_q6_fast(&gpu.stream, wb.ptr(), qb.ptr(), yb.ptr(), 0, 1)
                    .is_err()
            );
            assert!(
                gpu.kernels
                    .matvec_precise_q6_fast(&gpu.stream, wb.ptr(), qb.ptr(), yb.ptr(), 255, 1)
                    .is_err()
            );
            assert!(
                gpu.kernels
                    .matvec_precise_q6_fast(
                        &gpu.stream,
                        wb.ptr().offset(1),
                        qb.ptr(),
                        yb.ptr(),
                        256,
                        1,
                    )
                    .is_err()
            );
            assert!(
                gpu.kernels
                    .matvec_precise_q6_fast(
                        &gpu.stream,
                        wb.ptr(),
                        qb.ptr().offset(4),
                        yb.ptr(),
                        256,
                        1,
                    )
                    .is_err()
            );
            assert!(
                gpu.kernels
                    .matvec_precise_q6_fast(
                        &gpu.stream,
                        wb.ptr(),
                        qb.ptr(),
                        yb.ptr().offset(2),
                        256,
                        1,
                    )
                    .is_err()
            );
            gpu.kernels
                .matvec_precise_q6_fast(&gpu.stream, wb.ptr(), qb.ptr(), yb.ptr(), 256, 0)
                .unwrap();
        }
    }
}

/// The grouped attention output projection computes every output with the bits
/// of the separate per-group quantize and `Kernels::matvec` launches, for every
/// weight type and groups that do not fill a tile.
#[test]
fn output_a_grouped_matches_separate_group_launches_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x006f_7574_7075_7461);
    for device in gpus {
        let gpu = Gpu::new(device);
        let kernels = Kernels::load(device).unwrap();
        for ty in TYPES {
            let bv = ty.block_values() as usize;
            let n_in = (bv * 8).max(256);
            let (groups, n_out) = (3usize, 9usize);
            let w = random_blocks(&mut rng, ty, groups * n_out * (n_in / bv));
            let row_bytes = w.len() / (groups * n_out);
            let x: Vec<f32> = (0..groups * n_in).map(|_| rng.activation()).collect();
            let dw = ds4_rfs_bytes(&gpu, &w);
            let dx = ds4_rfs_bytes(&gpu, &f32_bytes(&x));
            let act_bytes =
                Kernels::quantized_activation_bytes(n_in as u32, groups as u32) as usize;
            let dact = ds4_rfs_sentinel(&gpu, act_bytes);
            let one_bytes = Kernels::quantized_activation_bytes(n_in as u32, 1) as usize;
            let dact_one = ds4_rfs_sentinel(&gpu, one_bytes);
            let dy = ds4_rfs_sentinel(&gpu, groups * n_out * 4);
            let dy_ref = ds4_rfs_sentinel(&gpu, groups * n_out * 4);
            // SAFETY: every buffer is sized for these shapes above.
            unsafe {
                kernels
                    .quantize_activations(
                        &gpu.stream,
                        dx.ptr(),
                        dact.ptr(),
                        n_in as u32,
                        groups as u32,
                    )
                    .unwrap();
                gpu.kernels
                    .output_a_grouped(
                        &gpu.stream,
                        ty,
                        dw.ptr(),
                        dact.ptr(),
                        dy.ptr(),
                        n_in as u32,
                        n_out as u32,
                        groups as u32,
                    )
                    .unwrap();
                for g in 0..groups {
                    kernels
                        .quantize_activations(
                            &gpu.stream,
                            dx.ptr().offset((g * n_in * 4) as u64),
                            dact_one.ptr(),
                            n_in as u32,
                            1,
                        )
                        .unwrap();
                    kernels
                        .matvec(
                            &gpu.stream,
                            ty,
                            dw.ptr().offset((g * n_out * row_bytes) as u64),
                            dact_one.ptr(),
                            dy_ref.ptr().offset((g * n_out * 4) as u64),
                            n_in as u32,
                            n_out as u32,
                            1,
                        )
                        .unwrap();
                }
            }
            let got = gpu.read(&dy, groups * n_out);
            let want = gpu.read(&dy_ref, groups * n_out);
            for (at, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{ty}, output {at}: {a} against {b}");
            }
        }
    }
}

/// The on-device DeepSeek-V4.1 router pick (opt-in `ARES_DS4_ROUTER_GPU=1`
/// in the runtime) against the host `Part::moe` arithmetic. The device's f64
/// exp/log1p/sqrt may differ from the host libm by an ulp, so weights use a
/// small relative tolerance and ids must agree.
#[test]
fn router_pick_matches_host_reference() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let mut rng = Rng(0x726f_7574_6572_7069);
    let n_experts = 384usize;
    let top_k = 6usize;
    let logits: Vec<f32> = (0..n_experts).map(|_| rng.activation() * 2.0).collect();
    let bias: Vec<f32> = (0..n_experts).map(|_| rng.unit() * 0.05).collect();
    let logits_buf = gpu.floats(&logits);
    let bias_buf = gpu.floats(&bias);
    let ids_buf = gpu.empty(top_k);
    let weights_buf = gpu.empty(top_k);
    // SAFETY: the buffers hold the router logits, bias and the two pick lists.
    unsafe {
        gpu.kernels
            .router_pick(
                &gpu.stream,
                logits_buf.ptr(),
                bias_buf.ptr(),
                ids_buf.ptr(),
                weights_buf.ptr(),
                n_experts as u32,
                top_k as u32,
                1.5,
            )
            .unwrap();
    }
    let (want_ids, want_weights) = moe_route_reference(&logits, &bias, top_k, 1.5);
    gpu.stream.synchronize().unwrap();
    let mut id_bytes = vec![0u8; top_k * 4];
    ids_buf.read(0, &mut id_bytes).unwrap();
    let got_ids: Vec<u32> =
        id_bytes.as_chunks::<4>().0.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
    let got_weights = gpu.read(&weights_buf, top_k);
    assert_eq!(got_ids, want_ids);
    for (j, (&got, &want)) in got_weights.iter().zip(&want_weights).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1e-6),
            "pick {j}: {got} against {want} (ids {got_ids:?})"
        );
    }
}
