//! Tests of the image tower's kernels (`TowerKernels`) against host
//! computations: the f16 activations its norm and GELU write are the form of
//! `prepare_prefill_activations`, byte for byte; the residual, the placing of
//! parts and the positions are exact; the rotation and the attention are within
//! the rounding of their f16 operands.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test tower -- --test-threads=1 --nocapture
//! ```

use ares_cuda::{
    Device, DeviceBuffer, DevicePtr, HeadShape, Kernels, PositionGrid, PrefillPath, Stream,
    TowerKernels,
};
use ares_quant::{f16_to_f32, f32_to_f16};
use ares_testing::tower::{gate_f16_values, rms_norm_f16_values, rotate_2d_values};
use common::{Rng, download, gpus, read_f32, upload, upload_f32};

mod common;

/// The f32 values of `n_rows` rows of `n_in` f16 activations (the form of
/// `prepare_prefill_activations` on the f16 path): each value times its row's
/// factor, which is exact.
fn decode_act(bytes: &[u8], n_in: usize, n_rows: usize) -> Vec<f32> {
    let line = Kernels::ACTIVATION_LINE as usize;
    let pitch = (((n_in * 2).div_ceil(line) + 1) | 1) * line / 2;
    let factors = (n_rows * pitch * 2).next_multiple_of(16);
    let mut out = Vec::with_capacity(n_in * n_rows);
    for r in 0..n_rows {
        let at = factors + 4 * r;
        let factor = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        for i in 0..n_in {
            let at = 2 * (r * pitch + i);
            out.push(f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]])) * factor);
        }
    }
    out
}

/// A buffer of `bytes` bytes of 0xFF: the activations' layouts leave a gap after every row,
/// which the kernels do not write, so that two buffers compared byte for byte must start alike
/// (a fresh allocation holds what the process freed before).
fn poisoned(device: &Device, bytes: u64) -> DeviceBuffer {
    upload(device, &vec![0xFFu8; bytes as usize])
}

/// Encodes f32 rows with `prepare_prefill_activations` and returns the bytes.
fn convert(
    kernels: &Kernels,
    stream: &Stream,
    values: &[f32],
    n_in: usize,
    n_rows: usize,
) -> Vec<u8> {
    let device = kernels.device();
    let x = upload_f32(device, values);
    let bytes = Kernels::prefill_activation_bytes(PrefillPath::F16, n_in as u32, n_rows as u32);
    let out = poisoned(device, bytes);
    // SAFETY: the buffers hold the rows and the prepared bytes.
    unsafe {
        kernels
            .prepare_prefill_activations(
                stream,
                PrefillPath::F16,
                x.ptr(),
                out.ptr(),
                n_in as u32,
                n_rows as u32,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    download(&out, bytes as usize)
}

/// The bytes of f16 activations with every zero positive. AMD's cards round a product to f16 in one
/// instruction that adds a zero (`v_fma_mixlo_f16`), so a value that rounds to a negative zero in
/// one pass comes out positive when it is encoded again.
fn plain_zeros(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.as_chunks_mut::<2>().0.iter_mut().filter(|b| **b == [0x00, 0x80]).for_each(|b| b[1] = 0);
    bytes
}

/// The layer norm and the GELU write the form of `prepare_prefill_activations`:
/// what they write, decoded and encoded again by it, is the same bytes; the
/// values are the host's within the f16 rounding of the row; padding is zero.
#[test]
fn norm_and_gelu_write_the_f16_form_of_the_tile_kernels() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = Kernels::load(device).unwrap();
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(7);
        let (n, n_rows) = (1152usize, 9usize);
        for group in [1usize, 4] {
            let rows_in = n_rows * group;
            // Values around an offset, some rows with a large one: the residual's look.
            let mut x = rng.floats(rows_in * n, 3.0);
            for (r, row) in x.chunks_mut(n).enumerate() {
                let offset = if r % 3 == 0 { 400.0 } else { 0.5 };
                row.iter_mut().for_each(|v| *v += offset);
                row[r % n] = 6000.0;
            }
            let weight = rng.floats(n, 2.0);
            let bias = rng.floats(n, 0.5);
            let width = n * group;
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, width as u32, n_rows as u32);
            let out = poisoned(device, bytes);
            let (xb, wb, bb) =
                (upload_f32(device, &x), upload_f32(device, &weight), upload_f32(device, &bias));
            // SAFETY: the buffers have the sizes the launch reads and writes.
            unsafe {
                tower
                    .norm_f16(
                        &stream,
                        xb.ptr(),
                        wb.ptr(),
                        bb.ptr(),
                        out.ptr(),
                        n as u32,
                        group as u32,
                        n_rows as u32,
                        1e-6,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let ours = download(&out, bytes as usize);
            let decoded = decode_act(&ours, width, n_rows);
            let again = convert(&kernels, &stream, &decoded, width, n_rows);
            assert_eq!(plain_zeros(again), plain_zeros(ours), "group {group}");
            // Against the host's norm in f64.
            for (r, (row, out)) in x.chunks(n).zip(decoded.chunks(n)).enumerate() {
                let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64;
                let var =
                    row.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n as f64;
                let scale = 1.0 / (var + 1e-6).sqrt();
                let expect: Vec<f64> = (0..n)
                    .map(|i| {
                        (f64::from(row[i]) - mean) * scale * f64::from(weight[i])
                            + f64::from(bias[i])
                    })
                    .collect();
                let top = expect.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for (a, b) in out.iter().zip(&expect) {
                    assert!((f64::from(*a) - b).abs() <= top * 1e-3, "row {r}: {a} against {b}");
                }
            }
        }

        // GELU: rows of 4304 values padded to 4320.
        let (n, pad) = (4304usize, 4320usize);
        let y = rng.floats(n_rows * n, 30.0);
        let bias = rng.floats(n, 5.0);
        let bytes = Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
        let out = poisoned(device, bytes);
        let (yb, bb) = (upload_f32(device, &y), upload_f32(device, &bias));
        // SAFETY: as above.
        unsafe {
            tower
                .gelu_f16(
                    &stream,
                    yb.ptr(),
                    bb.ptr(),
                    out.ptr(),
                    n as u32,
                    pad as u32,
                    n_rows as u32,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let ours = download(&out, bytes as usize);
        let decoded = decode_act(&ours, pad, n_rows);
        let again = convert(&kernels, &stream, &decoded, pad, n_rows);
        assert_eq!(plain_zeros(again), plain_zeros(ours), "GELU");
        for (row, out) in y.chunks(n).zip(decoded.chunks(pad)) {
            assert!(out[n..].iter().all(|v| *v == 0.0), "padding");
            let gelu = |x: f64| {
                0.5 * x
                    * (1.0
                        + ((2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x))
                            .tanh())
            };
            let expect: Vec<f64> =
                row.iter().zip(&bias).map(|(v, b)| gelu(f64::from(*v + *b))).collect();
            let top = expect.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (a, b) in out.iter().zip(&expect) {
                assert!((f64::from(*a) - b).abs() <= top * 1e-3, "GELU {a} against {b}");
            }
        }
    }
}

/// The residual, the placing of a part's columns and the positions are the
/// host's operations in `f32`, bit for bit.
#[test]
fn residual_place_and_positions_are_exact() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(11);
        let (n, rows) = (1152usize, 37usize);
        let x = rng.floats(rows * n, 5000.0);
        let y = rng.floats(rows * n, 3.0);
        let bias = rng.floats(n, 1.0);
        let (xb, yb, bb) =
            (upload_f32(device, &x), upload_f32(device, &y), upload_f32(device, &bias));
        // SAFETY: the buffers hold the rows.
        unsafe {
            tower.residual(&stream, xb.ptr(), yb.ptr(), bb.ptr(), n as u32, rows as u32).unwrap()
        };
        stream.synchronize().unwrap();
        let ours = read_f32(&xb, rows * n);
        for (i, v) in ours.iter().enumerate() {
            assert_eq!(v.to_bits(), (x[i] + (y[i] + bias[i % n])).to_bits(), "residual {i}");
        }

        let (width, dst_width, at) = (300usize, 1000usize, 640usize);
        let src = rng.floats(rows * width, 2.0);
        let part_bias = rng.floats(width, 1.0);
        let dst = DeviceBuffer::new(device, (rows * dst_width * 4) as u64).unwrap();
        dst.write(0, &vec![0u8; rows * dst_width * 4]).unwrap();
        let (sb, pb) = (upload_f32(device, &src), upload_f32(device, &part_bias));
        // SAFETY: as above.
        unsafe {
            tower
                .place(
                    &stream,
                    sb.ptr(),
                    dst.ptr(),
                    pb.ptr(),
                    rows as u32,
                    width as u32,
                    dst_width as u32,
                    at as u32,
                )
                .unwrap();
            tower
                .place(
                    &stream,
                    sb.ptr(),
                    dst.ptr(),
                    DevicePtr::NULL,
                    rows as u32,
                    width as u32,
                    dst_width as u32,
                    0,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let placed = read_f32(&dst, rows * dst_width);
        for r in 0..rows {
            for i in 0..width {
                let s = src[r * width + i];
                assert_eq!(placed[r * dst_width + at + i].to_bits(), (s + part_bias[i]).to_bits());
                assert_eq!(placed[r * dst_width + i].to_bits(), s.to_bits());
            }
            assert!(placed[r * dst_width + width..r * dst_width + at].iter().all(|v| *v == 0.0));
        }

        // Positions: a table of 6 x 6 cells of 8 values, grids larger, smaller and equal.
        let (side, n) = (6usize, 8usize);
        let table = rng.floats(side * side * n, 4.0);
        let patch_bias = rng.floats(n, 1.0);
        let (tb, pb) = (upload_f32(device, &table), upload_f32(device, &patch_bias));
        for (pw, ph) in [(6usize, 6usize), (10, 4), (2, 14), (4, 2)] {
            let factor = |m: usize| (m - 1) as f32 / (side - 1) as f32;
            let patches = pw * ph;
            let x = rng.floats(patches * n, 2.0);
            let xb = upload_f32(device, &x);
            let grid = PositionGrid {
                n: n as u32,
                side: side as u32,
                pw: pw as u32,
                ph: ph as u32,
                sfx: factor(pw),
                sfy: factor(ph),
            };
            // SAFETY: as above.
            unsafe { tower.positions(&stream, xb.ptr(), pb.ptr(), tb.ptr(), grid).unwrap() };
            stream.synchronize().unwrap();
            let ours = read_f32(&xb, patches * n);
            let nx = pw / 2;
            for p in 0..patches {
                let (py, px) = (2 * (p / 4 / nx) + p % 4 / 2, 2 * (p / 4 % nx) + p % 2);
                let cell = |y: usize, x: usize, i: usize| table[(y * side + x) * n + i];
                let around = |i: usize, sf: f32| {
                    let pos = i as f32 / sf;
                    let lo = (pos.floor() as i64).clamp(0, side as i64 - 1);
                    let hi = (pos.floor() as i64 + 1).clamp(0, side as i64 - 1);
                    (lo as usize, hi as usize, (pos - lo as f32).clamp(0.0, 1.0))
                };
                for i in 0..n {
                    let position = if pw == side && ph == side {
                        cell(py, px, i)
                    } else {
                        let ((y0, y1, dy), (x0, x1, dx)) =
                            (around(py, grid.sfy), around(px, grid.sfx));
                        cell(y0, x0, i) * (1.0 - dx) * (1.0 - dy)
                            + cell(y0, x1, i) * dx * (1.0 - dy)
                            + cell(y1, x0, i) * (1.0 - dx) * dy
                            + cell(y1, x1, i) * dx * dy
                    };
                    let expect = (x[p * n + i] + patch_bias[i]) + position;
                    assert_eq!(
                        ours[p * n + i].to_bits(),
                        expect.to_bits(),
                        "{pw} x {ph}: patch {p} value {i}"
                    );
                }
            }
        }
    }
}

/// Query, key and value from a product's rows: bias, rotation by the patch's
/// row and column, f16 rows per head with zeros up to the pitch; then the
/// attention over them against the host's in `f64`, for patch counts that
/// leave partial tiles of queries and keys.
#[test]
fn rotation_and_attention_match_the_host() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(23);
        let (n_head, d) = (3usize, 72usize);
        let width = n_head * d;
        let step = 10000f32.powf(-2.0 / (d / 2) as f32);
        for (nx, ny) in [(1usize, 1usize), (5, 5), (12, 9)] {
            let patches = 4 * nx * ny;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let qkv = rng.floats(patches * 3 * width, 4.0);
            let bias = rng.floats(3 * width, 1.0);
            let heads = DeviceBuffer::new(device, shape.bytes()).unwrap();
            let (qb, bb) = (upload_f32(device, &qkv), upload_f32(device, &bias));
            // In two calls, as the groups of a block do.
            let half = (patches / 2) as u32;
            // SAFETY: the buffers hold the rows and the heads of `shape`.
            unsafe {
                tower
                    .rotate_heads(
                        &stream,
                        qb.ptr(),
                        bb.ptr(),
                        heads.ptr(),
                        shape,
                        0,
                        half,
                        nx as u32,
                        step,
                    )
                    .unwrap();
                let rest = qb.ptr().offset(u64::from(half) * 3 * width as u64 * 4);
                tower
                    .rotate_heads(
                        &stream,
                        rest,
                        bb.ptr(),
                        heads.ptr(),
                        shape,
                        half,
                        patches as u32 - half,
                        nx as u32,
                        step,
                    )
                    .unwrap();
            }
            let out = DeviceBuffer::new(device, (patches * width * 4) as u64).unwrap();
            let scale = 1.0 / (d as f32).sqrt();
            // SAFETY: as above.
            unsafe { tower.attention(&stream, heads.ptr(), out.ptr(), shape, scale).unwrap() };
            stream.synchronize().unwrap();
            let pitch = shape.pitch() as usize;
            let raw = download(&heads, shape.bytes() as usize);
            let half_at = |part: usize, head: usize, p: usize, k: usize| {
                let at = 2 * (((part * n_head + head) * patches + p) * pitch + k);
                f16_to_f32(u16::from_le_bytes([raw[at], raw[at + 1]]))
            };
            // The rows per head, against the host's rotation rounded to f16.
            let mut host = vec![vec![vec![0f32; patches * d]; n_head]; 3];
            let pairs = d / 2;
            for (part, heads) in host.iter_mut().enumerate() {
                for (head, rows) in heads.iter_mut().enumerate() {
                    let at = |k: usize| part * width + head * d + k;
                    for p in 0..patches {
                        let (py, px) = (2 * (p / 4 / nx) + p % 4 / 2, 2 * (p / 4 % nx) + p % 2);
                        let angle = |j: usize| {
                            let half = pairs / 2;
                            let mut theta = if j < half { py as f32 } else { px as f32 };
                            for _ in 0..(if j < half { j } else { j - half }) {
                                theta *= step;
                            }
                            theta
                        };
                        let v = |k: usize| qkv[p * 3 * width + at(k)] + bias[at(k)];
                        for k in 0..pitch {
                            let ours = half_at(part, head, p, k);
                            if k >= d {
                                assert_eq!(ours, 0.0, "padding");
                                continue;
                            }
                            let value = if part == 2 {
                                f64::from(v(k))
                            } else {
                                let theta = angle(k % pairs);
                                let (c, s) = (f64::from(theta.cos()), f64::from(theta.sin()));
                                if k < pairs {
                                    f64::from(v(k)) * c - f64::from(v(k + pairs)) * s
                                } else {
                                    f64::from(v(k)) * c + f64::from(v(k - pairs)) * s
                                }
                            };
                            let expect = f16_to_f32(f32_to_f16(value as f32));
                            let ulp = f16_to_f32(f32_to_f16(expect.abs()) + 1) - expect.abs();
                            assert!(
                                (ours - expect).abs() <= ulp,
                                "{nx} x {ny}: part {part} head {head} patch {p} value {k}: {ours} \
                                 against {expect}"
                            );
                            rows[p * d + k] = ours;
                        }
                    }
                }
            }
            // The attention over the device's f16 rows, in f64 on the host.
            let ours = read_f32(&out, patches * width);
            let (mut diff, mut norm) = (0f64, 0f64);
            for head in 0..n_head {
                let (q, k, v) = (&host[0][head], &host[1][head], &host[2][head]);
                for i in 0..patches {
                    let scores: Vec<f64> = (0..patches)
                        .map(|j| {
                            (0..d)
                                .map(|t| f64::from(q[i * d + t]) * f64::from(k[j * d + t]))
                                .sum::<f64>()
                                * f64::from(scale)
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for t in 0..d {
                        let expect =
                            (0..patches).map(|j| weights[j] * f64::from(v[j * d + t])).sum::<f64>()
                                / total;
                        let got = f64::from(ours[i * width + head * d + t]);
                        diff += (got - expect).powi(2);
                        norm += expect * expect;
                    }
                }
            }
            let rel = (diff / norm).sqrt();
            eprintln!(
                "{}: {patches} patches, attention rel {rel:.2e} from the host",
                device.info().name
            );
            assert!(ours.iter().all(|v| v.is_finite()));
            assert!(rel < 2e-3, "{nx} x {ny}: attention rel {rel:.2e}");
        }
    }
}

/// The attention in windows and with heads of 96 values (Muse Glimmer's tower) and 128 (pixtral's): each window's
/// queries attend its keys only, its rows are written and no other, and the values are the
/// host's f64 attention over the same f16 rows within their rounding. The whole image as one
/// window is what [`TowerKernels::attention`] computes.
#[test]
fn windows_attend_their_own_patches() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(31);
        for (d, patches, windows) in [
            // Muse Glimmer: windows of 1024 patches and a partial one at the edge, one not a
            // multiple of the block's 128 queries or the chunk's 64 keys.
            (96usize, 2301usize, vec![(0usize, 1024usize), (1024, 1024), (2048, 253)]),
            (96, 300, vec![(0, 300)]),
            // Two windows of few patches, the rest of the image in none.
            (96, 700, vec![(0, 5), (5, 130)]),
            (72, 300, vec![(0, 77), (77, 223)]),
            // Pixtral: the whole image, on and off the bounds of 128 queries and 64 keys.
            (128, 1, vec![(0, 1)]),
            (128, 64, vec![(0, 64)]),
            (128, 1024, vec![(0, 1024)]),
            (128, 2301, vec![(0, 2301)]),
            (128, 300, vec![(0, 77), (77, 223)]),
        ] {
            let n_head = 3usize;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let (pitch, width) = (shape.pitch() as usize, shape.width() as usize);
            // Rows of f16 values in the form the rotation writes, padding zero.
            let mut halves = vec![0u16; shape.bytes() as usize / 2];
            let mut host = vec![0f32; halves.len()];
            for (i, (h, v)) in halves.iter_mut().zip(host.iter_mut()).enumerate() {
                if i % pitch < d {
                    *h = f32_to_f16(rng.unit() * 4.0);
                    *v = f16_to_f32(*h);
                }
            }
            let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let heads = common::upload(device, &bytes);
            let sentinel = vec![-7.5f32; patches * width];
            let out = upload_f32(device, &sentinel);
            let scale = 1.0 / (d as f32).sqrt();
            for &(first, count) in &windows {
                // SAFETY: the buffers have the sizes of the shape.
                unsafe {
                    tower
                        .attention_window(
                            &stream,
                            heads.ptr(),
                            out.ptr(),
                            shape,
                            first as u32,
                            count as u32,
                            scale,
                        )
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            let ours = read_f32(&out, patches * width);
            let row = |part: usize, head: usize, p: usize| {
                let at = ((part * n_head + head) * patches + p) * pitch;
                &host[at..at + d]
            };
            let (mut diff, mut norm) = (0f64, 0f64);
            let covered: usize = windows.iter().map(|w| w.1).sum();
            for &(first, count) in &windows {
                for head in 0..n_head {
                    for i in first..first + count {
                        let q = row(0, head, i);
                        let scores: Vec<f64> = (first..first + count)
                            .map(|j| {
                                let k = row(1, head, j);
                                q.iter()
                                    .zip(k)
                                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for t in 0..d {
                            let expect = (first..first + count)
                                .zip(&weights)
                                .map(|(j, w)| w * f64::from(row(2, head, j)[t]))
                                .sum::<f64>()
                                / total;
                            let got = f64::from(ours[i * width + head * d + t]);
                            diff += (got - expect).powi(2);
                            norm += expect * expect;
                        }
                    }
                }
            }
            // The rows of no window keep what was there.
            for (p, line) in ours.chunks(width).enumerate().skip(covered) {
                assert!(line.iter().all(|v| *v == -7.5), "patch {p} is in no window");
            }
            let rel = (diff / norm).sqrt();
            eprintln!(
                "{}: heads of {d}, {patches} patches in {} windows: rel {rel:.2e}",
                device.info().name,
                windows.len()
            );
            assert!(rel < 2e-3, "heads of {d}, windows {windows:?}: rel {rel:.2e}");
        }
        // A window past the image is refused.
        let shape = HeadShape { n_head: 1, head_dim: 96, n_patches: 10 };
        let heads = DeviceBuffer::new(device, shape.bytes()).unwrap();
        let out = DeviceBuffer::new(device, 10 * 96 * 4).unwrap();
        // SAFETY: refused before a launch.
        let refused =
            unsafe { tower.attention_window(&stream, heads.ptr(), out.ptr(), shape, 4, 7, 0.1) };
        assert!(refused.is_err());
    }
}

/// The place of patch `p` of a `pw` x `ph` grid in an order that is not the raster's (a fixed
/// shuffle, as Muse Glimmer's windows reorder the patches): (column, row) pairs.
fn shuffled_places(pw: usize, ph: usize, rng: &mut Rng) -> Vec<(u32, u32)> {
    let mut places: Vec<(u32, u32)> =
        (0..pw * ph).map(|i| ((i % pw) as u32, (i / pw) as u32)).collect();
    for i in (1..places.len()).rev() {
        places.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    places
}

/// ggml's bilinear resize of the position table at half cells, in f32 as its CPU computes it
/// (`x = (i + 0.5) / (out / side) - 0.5`): the cells around output cell `i` and the weight.
fn half_around(i: u32, out: usize, side: usize) -> (usize, usize, f32) {
    let sf = out as f32 / side as f32;
    let pos = (i as f32 + 0.5) / sf - 0.5;
    let lo = (pos.floor() as i64).clamp(0, side as i64 - 1);
    let hi = (pos.floor() as i64 + 1).clamp(0, side as i64 - 1);
    (lo as usize, hi as usize, (pos - lo as f32).clamp(0.0, 1.0))
}

/// Muse Glimmer's row kernels against the host: the exact GELU (with its bias and without) in the f16 form of the tile kernels,
/// the positions at shuffled places and the gather bit for bit, and the 2D rotation of three
/// separate products within an f16 step.
#[test]
fn glimmer_row_kernels_match_the_host() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = Kernels::load(device).unwrap();
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(53);

        // The exact GELU: rows of 8960 values (Muse Glimmer's ffn_up) with their bias, and
        // rows of 4096 with none (its adapter), padded by one step.
        // The rows' peaks stay clear of a power of two (below 7 with the bias, 5 without): a
        // peak within half an f16 step below one rounds up to it, and `convert` scales a row
        // with that peak by the next power.
        for (n, pad, with_bias) in [(8960usize, 8960usize, true), (4090, 4128, false)] {
            let n_rows = 5usize;
            let y = rng.floats(n_rows * n, 5.0);
            let bias = rng.floats(n, 2.0);
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
            let out = poisoned(device, bytes);
            let (yb, bb) = (upload_f32(device, &y), upload_f32(device, &bias));
            let bias_ptr = if with_bias { bb.ptr() } else { DevicePtr::NULL };
            // SAFETY: as above.
            unsafe {
                tower
                    .gelu_erf_f16(
                        &stream,
                        yb.ptr(),
                        bias_ptr,
                        out.ptr(),
                        n as u32,
                        pad as u32,
                        n_rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let ours = download(&out, bytes as usize);
            let decoded = decode_act(&ours, pad, n_rows);
            let again = convert(&kernels, &stream, &decoded, pad, n_rows);
            assert_eq!(plain_zeros(again), plain_zeros(ours), "GELU form");
            for (row, out) in y.chunks(n).zip(decoded.chunks(pad)) {
                assert!(out[n..].iter().all(|v| *v == 0.0), "padding");
                let expect: Vec<f64> = (0..n)
                    .map(|i| {
                        let v = if with_bias { row[i] + bias[i] } else { row[i] };
                        ares_testing::gelu_erf(f64::from(v))
                    })
                    .collect();
                let top = expect.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for (a, b) in out.iter().zip(&expect) {
                    assert!((f64::from(*a) - b).abs() <= top * 1e-3, "GELU {a} against {b}");
                }
            }
        }

        // The positions at shuffled places: a table of 6 x 6 cells of 8 values, grids larger,
        // smaller, equal and odd.
        let (side, n) = (6usize, 8usize);
        let table = rng.floats(side * side * n, 4.0);
        let tb = upload_f32(device, &table);
        for (pw, ph) in [(6usize, 6usize), (10, 4), (2, 14), (4, 2), (7, 3)] {
            let places = shuffled_places(pw, ph, &mut rng);
            let flat: Vec<u32> = places.iter().flat_map(|&(x, y)| [x, y]).collect();
            let pos = common::upload(device, &common::u32_bytes(&flat));
            let patches = pw * ph;
            let x = rng.floats(patches * n, 2.0);
            let xb = upload_f32(device, &x);
            // SAFETY: as above.
            unsafe {
                tower
                    .positions_at(
                        &stream,
                        xb.ptr(),
                        tb.ptr(),
                        pos.ptr(),
                        n as u32,
                        side as u32,
                        pw as u32,
                        ph as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let ours = read_f32(&xb, patches * n);
            let cell = |y: usize, x: usize, i: usize| table[(y * side + x) * n + i];
            for (p, &(px, py)) in places.iter().enumerate() {
                let ((y0, y1, dy), (x0, x1, dx)) =
                    (half_around(py, ph, side), half_around(px, pw, side));
                for i in 0..n {
                    let v = cell(y0, x0, i) * (1.0 - dx) * (1.0 - dy)
                        + cell(y0, x1, i) * dx * (1.0 - dy)
                        + cell(y1, x0, i) * (1.0 - dx) * dy
                        + cell(y1, x1, i) * dx * dy;
                    let expect = x[p * n + i] + v;
                    assert_eq!(ours[p * n + i].to_bits(), expect.to_bits(), "{pw} x {ph}: {p} {i}");
                }
            }
        }

        // The gather: rows by an index with repeats.
        let (width, n_src, n_rows) = (1536usize, 40usize, 64usize);
        let src = rng.floats(n_src * width, 9.0);
        let index: Vec<u32> = (0..n_rows).map(|_| (rng.next() % n_src as u64) as u32).collect();
        let (sb, ib) =
            (upload_f32(device, &src), common::upload(device, &common::u32_bytes(&index)));
        let dst = DeviceBuffer::new(device, (n_rows * width * 4) as u64).unwrap();
        // SAFETY: as above.
        unsafe {
            tower
                .gather(&stream, sb.ptr(), dst.ptr(), ib.ptr(), n_rows as u32, width as u32)
                .unwrap()
        };
        stream.synchronize().unwrap();
        let ours = read_f32(&dst, n_rows * width);
        for (r, &from) in index.iter().enumerate() {
            let from = from as usize;
            assert_eq!(&ours[r * width..(r + 1) * width], &src[from * width..(from + 1) * width]);
        }

        // The rotation: heads of 96 (Muse Glimmer's) and of 8, part of the patches of an
        // image, at shuffled places of a grid.
        for (n_head, d, pw, ph, p0, n_rows) in
            [(2usize, 96usize, 7usize, 5usize, 6usize, 21usize), (3, 8, 4, 4, 0, 16)]
        {
            let patches = pw * ph;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let width = n_head * d;
            let places = shuffled_places(pw, ph, &mut rng);
            let flat: Vec<u32> = places.iter().flat_map(|&(x, y)| [x, y]).collect();
            let pos = common::upload(device, &common::u32_bytes(&flat));
            let planes = rng.floats(3 * n_rows * width, 2.0);
            let bias = rng.floats(3 * width, 0.5);
            let (qb, bb) = (upload_f32(device, &planes), upload_f32(device, &bias));
            let heads = DeviceBuffer::new(device, shape.bytes()).unwrap();
            heads.write(0, &vec![0u8; shape.bytes() as usize]).unwrap();
            let step = 10000f32.powf(-4.0 / d as f32);
            // SAFETY: as above.
            unsafe {
                tower
                    .rotate_planes(
                        &stream,
                        qb.ptr(),
                        bb.ptr(),
                        heads.ptr(),
                        pos.ptr(),
                        shape,
                        p0 as u32,
                        n_rows as u32,
                        step,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let pitch = shape.pitch() as usize;
            let raw = download(&heads, shape.bytes() as usize);
            let half_at = |part: usize, head: usize, p: usize, k: usize| {
                let at = 2 * (((part * n_head + head) * patches + p) * pitch + k);
                f16_to_f32(u16::from_le_bytes([raw[at], raw[at + 1]]))
            };
            let half = d / 4;
            for r in 0..n_rows {
                let p = p0 + r;
                let (px, py) = places[p];
                for part in 0..3 {
                    for head in 0..n_head {
                        let v = |k: usize| {
                            let at = head * d + k;
                            planes[(part * n_rows + r) * width + at] + bias[part * width + at]
                        };
                        for k in 0..pitch {
                            let ours = half_at(part, head, p, k);
                            if k >= d {
                                assert_eq!(ours, 0.0, "padding");
                                continue;
                            }
                            let value = if part == 2 {
                                f64::from(v(k))
                            } else {
                                let pair = k / 2;
                                let (base, t) =
                                    if pair < half { (px, pair) } else { (py, pair - half) };
                                let mut theta = (base + 1) as f32;
                                for _ in 0..t {
                                    theta *= step;
                                }
                                let (c, s) = (f64::from(theta.cos()), f64::from(theta.sin()));
                                let (even, odd) = (f64::from(v(k & !1)), f64::from(v(k | 1)));
                                if k % 2 == 0 { even * c - odd * s } else { odd * c + even * s }
                            };
                            let expect = f16_to_f32(f32_to_f16(value as f32));
                            let ulp = f16_to_f32(f32_to_f16(expect.abs()) + 1) - expect.abs();
                            assert!(
                                (ours - expect).abs() <= ulp,
                                "heads of {d}: part {part} head {head} patch {p} value {k}: \
                                 {ours} against {expect}"
                            );
                        }
                    }
                }
            }
            // Patches outside `p0 .. p0 + n_rows` are not written.
            for p in (0..patches).filter(|p| *p < p0 || *p >= p0 + n_rows) {
                assert!((0..pitch).all(|k| half_at(0, 0, p, k) == 0.0), "patch {p}");
            }
        }
    }
}

/// The pixtral tower's row kernels against the host's twins (`ares_testing::tower`): the RMS norm
/// and the SiLU gate in the f16 form of the tile kernels, with rows that are the product's
/// inputs and rows padded to them, and the 2D rotation within an f16 step.
#[test]
fn pixtral_row_kernels_match_the_host() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = Kernels::load(device).unwrap();
        let tower = TowerKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(67);
        let check = |what: &str, ours: Vec<u8>, expect: &[f32], n: usize, pad: usize| {
            let n_rows = expect.len() / pad;
            let decoded = decode_act(&ours, pad, n_rows);
            let again = convert(&kernels, &stream, &decoded, pad, n_rows);
            assert_eq!(plain_zeros(again), plain_zeros(ours), "{what}: the form");
            for (r, (out, expect)) in decoded.chunks(pad).zip(expect.chunks(pad)).enumerate() {
                assert!(out[n..].iter().all(|v| *v == 0.0), "{what}: padding of row {r}");
                let top = expect.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let half = 1.02 * 2f32.powi(top.max(1e-30).log2().floor() as i32 + 1 - 12);
                for (i, (a, b)) in out.iter().zip(expect).enumerate() {
                    // Half an f16 step below the row's power of two, and the f32 roundings.
                    assert!((a - b).abs() <= half, "{what}: row {r} value {i}: {a} against {b}");
                }
            }
        };

        // The norm: the real width, a small one, and widths with padding; rows with an offset
        // and one large value (the residual's look), a row of zeros and a tiny one.
        for (n, pad, n_rows) in
            [(2048usize, 2048usize, 9usize), (256, 256, 1), (1156, 1184, 5), (4, 32, 33)]
        {
            let mut x = rng.floats(n_rows * n, 3.0);
            for (r, row) in x.chunks_mut(n).enumerate() {
                match r % 5 {
                    1 => row.iter_mut().for_each(|v| *v += 400.0),
                    2 => row[r % n] = 6000.0,
                    3 => row.fill(0.0),
                    4 => row.iter_mut().for_each(|v| *v *= 1e-6),
                    _ => {}
                }
            }
            let weight = rng.floats(n, 2.0);
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
            let out = poisoned(device, bytes);
            let (xb, wb) = (upload_f32(device, &x), upload_f32(device, &weight));
            // SAFETY: the buffers have the sizes the launch reads and writes.
            unsafe {
                tower
                    .rms_norm_f16(
                        &stream,
                        xb.ptr(),
                        wb.ptr(),
                        out.ptr(),
                        n as u32,
                        pad as u32,
                        n_rows as u32,
                        1e-5,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let expect = rms_norm_f16_values(&x, &weight, n, pad, n_rows, 1e-5);
            check(&format!("norm of {n}"), download(&out, bytes as usize), &expect, n, pad);
        }

        // The gate: the real width, one that is not a multiple of 4, and gates far out on both
        // sides, where the exponential overflows or vanishes.
        for (n, pad, n_rows) in [(6144usize, 6144usize, 5usize), (1023, 1056, 7), (3, 32, 2)] {
            let mut gate = rng.floats(n_rows * n, 12.0);
            gate[0] = -200.0;
            gate[1] = 200.0;
            let up = rng.floats(n_rows * n, 4.0);
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
            let out = poisoned(device, bytes);
            let (gb, ub) = (upload_f32(device, &gate), upload_f32(device, &up));
            // SAFETY: as above.
            unsafe {
                tower
                    .gate_f16(
                        &stream,
                        gb.ptr(),
                        ub.ptr(),
                        out.ptr(),
                        n as u32,
                        pad as u32,
                        n_rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let expect = gate_f16_values(&gate, &up, n, pad, n_rows);
            check(&format!("gate of {n}"), download(&out, bytes as usize), &expect, n, pad);
        }

        // The rotation: heads of 128 (the real tower's) and of 8, part of the patches of an
        // image, at shuffled places of grids as wide as the largest image.
        for (n_head, d, pw, ph, p0, n_rows) in [
            (16usize, 128usize, 110usize, 3usize, 65usize, 131usize),
            (2, 128, 7, 5, 0, 35),
            (3, 8, 4, 4, 5, 9),
        ] {
            let patches = pw * ph;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let places = shuffled_places(pw, ph, &mut rng);
            let flat: Vec<u32> = places.iter().flat_map(|&(x, y)| [x, y]).collect();
            let planes = rng.floats(3 * n_rows * n_head * d, 2.0);
            let (pos, qb) =
                (common::upload(device, &common::u32_bytes(&flat)), upload_f32(device, &planes));
            let heads = DeviceBuffer::new(device, shape.bytes()).unwrap();
            heads.write(0, &vec![0u8; shape.bytes() as usize]).unwrap();
            let (step, odd) = (10000f32.powf(-4.0 / d as f32), 10000f32.powf(-2.0 / d as f32));
            // SAFETY: as above.
            unsafe {
                tower
                    .rotate_2d(
                        &stream,
                        qb.ptr(),
                        heads.ptr(),
                        pos.ptr(),
                        shape,
                        p0 as u32,
                        n_rows as u32,
                        step,
                        odd,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            // Patches outside `p0 .. p0 + n_rows` and the padding stay zero, as in the twin.
            let expect =
                rotate_2d_values(&planes, &places, n_head, d, patches, p0, n_rows, step, odd);
            let raw = download(&heads, shape.bytes() as usize);
            for (i, (half, expect)) in raw.as_chunks::<2>().0.iter().zip(&expect).enumerate() {
                // An f16 step, and the f32 roundings of values below 2 where the two products
                // of a pair cancel; nothing where nothing is written.
                let ours = f16_to_f32(u16::from_le_bytes(*half));
                let ulp =
                    f16_to_f32(f32_to_f16(expect.abs()) + 1) - f16_to_f32(f32_to_f16(expect.abs()));
                let far = if *expect == 0.0 { 0.0 } else { ulp + 5e-7 };
                assert!((ours - expect).abs() <= far, "heads of {d}: {i}: {ours} against {expect}");
            }
        }
    }
}
