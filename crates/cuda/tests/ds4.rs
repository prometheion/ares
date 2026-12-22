//! Tests of the first DeepSeek-V4.1 kernels (`kernels/ds4.cu`) against plain
//! f64 references, for the embedding streams, the initial hyper-connection
//! state, the mix/split of the hyper-connections, their pre-norm and their
//! post step.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test ds4 -- --test-threads=1
//! ```

#![allow(clippy::undocumented_unsafe_blocks)]

use ares_cuda::{DeepSeek41Kernels, Device, DeviceBuffer, Stream};
use common::{bytes_f32, f32_bytes, gpus, rel_max};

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

    let mix_from_want = gpu.floats(&want_mixes);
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
                v += f64::from(want_mixes[r * 32 + s]) * f64::from(h_vals[r * hcdim + s * dim + e]);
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
