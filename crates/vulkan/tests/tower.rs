//! Tests of the image tower's kernels (`TowerKernels`, `shaders/tower_*`) against host
//! computations: the angles of the rotation are the f32 values nearest the exact sine and cosine;
//! the f16 activations its norm and GELU write are the form of `prepare_prefill_activations`,
//! byte for byte; the residual, the placing of parts and the positions are exact; the rotation
//! and the attention are within the rounding of their f16 operands.
//!
//! This file is the twin of `crates/cuda/tests/tower.rs`: the same references and the same
//! tolerances, so that the two backends are held to one standard. Like the other GPU tests they
//! run only with `ARES_TEST_VULKAN=1`:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test tower -- --test-threads=1 --nocapture
//! ```
//!
//! `ARES_TEST_VULKAN_PLAIN=1` runs the kernels on a device whose cooperative matrices are left
//! out, as the other tests do (`ares_vulkan::test_devices`).

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use std::sync::OnceLock;

use ares_quant::{f16_to_f32, f32_to_f16};
use ares_testing::Rng;
use ares_testing::tower::{gate_f16_values, rms_norm_f16_values, rotate_2d_values};
use ares_vulkan::{
    AttentionKind, Device, DeviceBuffer, DevicePtr, HeadShape, Kernels, PositionGrid, PrefillPath,
    Stream, TowerKernels, test_devices,
};

/// The devices every test shares, opened once and never closed: the process leaves through
/// [`leave`].
static DEVICES: OnceLock<Option<&'static [Device]>> = OnceLock::new();

/// Ends the process at once when it exits, with the status it exits with: no exit handler of the
/// driver runs and no device is destroyed (see `tests/layers.rs`: the NVIDIA driver crashes when
/// a device is destroyed while its compiler threads still work).
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

fn leave_at_exit() {
    unsafe extern "C" {
        fn on_exit(
            callback: extern "C" fn(i32, *mut std::ffi::c_void),
            arg: *mut std::ffi::c_void,
        ) -> i32;
    }
    // SAFETY: registering a function that ends the process; it uses no argument.
    unsafe { on_exit(leave, std::ptr::null_mut()) };
}

fn gpus() -> Option<&'static [Device]> {
    *DEVICES.get_or_init(|| {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return None;
        }
        let ordinals = test_devices().expect("the Vulkan loader");
        if ordinals.is_empty() {
            eprintln!("skipped: the switches leave no device (the reasons are above)");
            return None;
        }
        let opened: Vec<Device> =
            ordinals.into_iter().map(|i| Device::open(i).expect("open device")).collect();
        leave_at_exit();
        Some(Box::leak(opened.into_boxed_slice()) as &'static [Device])
    })
}

/// A device with its kernels and a stream; `None`, with the reason, on a device that cannot run
/// the tower (no f16 arithmetic in shaders, no f16 tile kernels).
struct Gpu {
    device: Device,
    kernels: Kernels,
    tower: TowerKernels,
    stream: Stream,
}

fn each_gpu(test: impl FnMut(&Gpu)) {
    each_gpu_for(72, test);
}

/// The same with the tower loaded for heads of `head_dim` values, for which the check at load
/// picks the kernel of the attention.
fn each_gpu_for(head_dim: u32, mut test: impl FnMut(&Gpu)) {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = Kernels::load(device).unwrap();
        let tower = match TowerKernels::load(&kernels, head_dim) {
            Ok(tower) => tower,
            Err(e) => {
                eprintln!("skipped on {}: {e}", device.info().name);
                continue;
            }
        };
        let stream = Stream::new(device).unwrap();
        test(&Gpu { device: device.clone(), kernels, tower, stream });
    }
}

impl Gpu {
    fn bytes(&self, data: &[u8]) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, (data.len() as u64).max(16)).unwrap();
        if !data.is_empty() {
            buffer.write(0, data).unwrap();
        }
        buffer
    }

    fn floats(&self, data: &[f32]) -> DeviceBuffer {
        self.bytes(&data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// A buffer of `bytes` bytes filled with a pattern, so that a kernel that does not write what
    /// it should is seen.
    fn poisoned(&self, bytes: u64) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, bytes.max(16)).unwrap();
        buffer.write(0, &vec![0xFFu8; bytes as usize]).unwrap();
        buffer
    }

    fn download(&self, buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; len];
        buffer.read(0, &mut bytes).unwrap();
        bytes
    }

    fn read_f32(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.download(buffer, n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn name(&self) -> String {
        self.device.info().name.clone()
    }
}

/// The distance in f32 steps between two values (the numbers' order, across zero too).
fn steps(a: f32, b: f32) -> u32 {
    let key = |x: f32| {
        let bits = x.to_bits() as i32;
        if bits < 0 { i64::from(i32::MIN) - i64::from(bits) } else { i64::from(bits) }
    };
    key(a).abs_diff(key(b)) as u32
}

/// The angle's cosine and sine from the kernel are the f32 nearest the exact ones (the host's
/// f64, rounded once): at most one step away for every angle, and the same value for nearly all.
/// The angles are those of the rotation (hundreds of radians, built by repeated multiplication
/// with a step below one), small ones, exact multiples of pi/2 and the ends of the range.
#[test]
fn the_rotation_angles_are_correctly_rounded() {
    each_gpu(|gpu| {
        let mut rng = Rng(1);
        let mut angles: Vec<f32> =
            (0..100_000).map(|_| (f64::from(rng.unit() + 1.0) * 1024.0) as f32).collect();
        angles.extend((0..20_000).map(|_| (f64::from(rng.unit() + 1.0) * 1e-3) as f32));
        // Positions of a 128 x 128 grid of patches times the steps of 72-value heads.
        let step = 10000f32.powf(-4.0 / 72.0);
        for position in 0..128 {
            let mut theta = position as f32;
            for _ in 0..18 {
                angles.push(theta);
                theta *= step;
            }
        }
        angles.extend([0.0, 1.0, 2.0, 0.5, 1e-9, 100.0, 255.999, 1e6, 16_777_215.0]);
        angles.extend((1..40).map(|k| (k as f64 * std::f64::consts::FRAC_PI_2) as f32));
        let n = angles.len();
        let input = gpu.floats(&angles);
        let out = gpu.poisoned(8 * n as u64);
        unsafe { gpu.tower.cos_sin(&gpu.stream, input.ptr(), out.ptr(), n as u32).unwrap() };
        let got = gpu.read_f32(&out, 2 * n);
        let (mut exact, mut worst) = (0usize, 0u32);
        for (i, angle) in angles.iter().enumerate() {
            let a = f64::from(*angle);
            for (value, expect) in [(got[2 * i], a.cos() as f32), (got[2 * i + 1], a.sin() as f32)]
            {
                let off = steps(value, expect);
                exact += usize::from(off == 0);
                worst = worst.max(off);
                assert!(off <= 1, "angle {angle}: {value} against {expect} ({off} steps)");
            }
        }
        eprintln!(
            "{}: {n} angles, {:.3} % the exact value, at most {worst} step",
            gpu.name(),
            100.0 * exact as f64 / (2 * n) as f64
        );
        assert!(exact as f64 >= 0.995 * (2 * n) as f64, "{exact} of {} exact", 2 * n);
    });
}

// ===== the row kernels

/// The f32 values of `n_rows` rows of `n_in` f16 activations (the form of
/// `prepare_prefill_activations` on the f16 path): each value times its row's factor, which is
/// exact.
fn decode_act(bytes: &[u8], n_in: usize, n_rows: usize) -> Vec<f32> {
    let factors = (2 * n_rows * n_in).next_multiple_of(16);
    let mut out = Vec::with_capacity(n_in * n_rows);
    for r in 0..n_rows {
        let at = factors + 4 * r;
        let factor = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        for i in 0..n_in {
            let at = 2 * (r * n_in + i);
            out.push(f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]])) * factor);
        }
    }
    out
}

/// Encodes f32 rows with `prepare_prefill_activations` and returns the bytes.
fn convert(gpu: &Gpu, values: &[f32], n_in: usize, n_rows: usize) -> Vec<u8> {
    let x = gpu.floats(values);
    let bytes = Kernels::prefill_activation_bytes(PrefillPath::F16, n_in as u32, n_rows as u32);
    let out = gpu.poisoned(bytes);
    unsafe {
        gpu.kernels
            .prepare_prefill_activations(
                &gpu.stream,
                PrefillPath::F16,
                x.ptr(),
                out.ptr(),
                n_in as u32,
                n_rows as u32,
            )
            .unwrap();
    }
    gpu.download(&out, bytes as usize)
}

/// The layer norm and the GELU write the form of `prepare_prefill_activations`: what they write,
/// decoded and encoded again by it, is the same bytes; the values are the host's within the f16
/// rounding of the row; padding is zero.
#[test]
fn norm_and_gelu_write_the_f16_form_of_the_tile_kernels() {
    each_gpu(|gpu| {
        let mut rng = Rng(7);
        let (n, n_rows) = (1152usize, 9usize);
        for group in [1usize, 4] {
            let rows_in = n_rows * group;
            // Values around an offset, some rows with a large one: the residual's look.
            let mut x = rng.floats(rows_in * n, 3.0);
            for (r, row) in x.chunks_mut(n).enumerate() {
                let offset = if r.is_multiple_of(3) { 400.0 } else { 0.5 };
                row.iter_mut().for_each(|v| *v += offset);
                row[r % n] = 6000.0;
            }
            let weight = rng.floats(n, 2.0);
            let bias = rng.floats(n, 0.5);
            let width = n * group;
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, width as u32, n_rows as u32);
            let out = gpu.poisoned(bytes);
            let (xb, wb, bb) = (gpu.floats(&x), gpu.floats(&weight), gpu.floats(&bias));
            unsafe {
                gpu.tower
                    .norm_f16(
                        &gpu.stream,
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
            let ours = gpu.download(&out, bytes as usize);
            let decoded = decode_act(&ours, width, n_rows);
            assert_eq!(convert(gpu, &decoded, width, n_rows), ours, "group {group}");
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

        // GELU: rows of 4304 values padded to 4352, a multiple of the kernels' step of 64.
        let (n, pad) = (4304usize, 4352usize);
        let y = rng.floats(n_rows * n, 30.0);
        let bias = rng.floats(n, 5.0);
        let bytes = Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
        let out = gpu.poisoned(bytes);
        let (yb, bb) = (gpu.floats(&y), gpu.floats(&bias));
        unsafe {
            gpu.tower
                .gelu_f16(
                    &gpu.stream,
                    yb.ptr(),
                    bb.ptr(),
                    out.ptr(),
                    n as u32,
                    pad as u32,
                    n_rows as u32,
                )
                .unwrap();
        }
        let ours = gpu.download(&out, bytes as usize);
        let decoded = decode_act(&ours, pad, n_rows);
        assert_eq!(convert(gpu, &decoded, pad, n_rows), ours, "GELU");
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
    });
}

/// The residual, the placing of a part's columns and the positions are the host's operations in
/// `f32`, bit for bit.
#[test]
fn residual_place_and_positions_are_exact() {
    each_gpu(|gpu| {
        let mut rng = Rng(11);
        let (n, rows) = (1152usize, 37usize);
        let x = rng.floats(rows * n, 5000.0);
        let y = rng.floats(rows * n, 3.0);
        let bias = rng.floats(n, 1.0);
        let (xb, yb, bb) = (gpu.floats(&x), gpu.floats(&y), gpu.floats(&bias));
        unsafe {
            gpu.tower
                .residual(&gpu.stream, xb.ptr(), yb.ptr(), bb.ptr(), n as u32, rows as u32)
                .unwrap()
        };
        let ours = gpu.read_f32(&xb, rows * n);
        for (i, v) in ours.iter().enumerate() {
            assert_eq!(v.to_bits(), (x[i] + (y[i] + bias[i % n])).to_bits(), "residual {i}");
        }

        let (width, dst_width, at) = (300usize, 1000usize, 640usize);
        let src = rng.floats(rows * width, 2.0);
        let part_bias = rng.floats(width, 1.0);
        let dst = gpu.bytes(&vec![0u8; rows * dst_width * 4]);
        let (sb, pb) = (gpu.floats(&src), gpu.floats(&part_bias));
        unsafe {
            gpu.tower
                .place(
                    &gpu.stream,
                    sb.ptr(),
                    dst.ptr(),
                    pb.ptr(),
                    rows as u32,
                    width as u32,
                    dst_width as u32,
                    at as u32,
                )
                .unwrap();
            gpu.tower
                .place(
                    &gpu.stream,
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
        let placed = gpu.read_f32(&dst, rows * dst_width);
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
        let (tb, pb) = (gpu.floats(&table), gpu.floats(&patch_bias));
        for (pw, ph) in [(6usize, 6usize), (10, 4), (2, 14), (4, 2)] {
            let factor = |m: usize| (m - 1) as f32 / (side - 1) as f32;
            let patches = pw * ph;
            let x = rng.floats(patches * n, 2.0);
            let xb = gpu.floats(&x);
            let grid = PositionGrid {
                n: n as u32,
                side: side as u32,
                pw: pw as u32,
                ph: ph as u32,
                sfx: factor(pw),
                sfy: factor(ph),
            };
            unsafe {
                gpu.tower.positions(&gpu.stream, xb.ptr(), pb.ptr(), tb.ptr(), grid).unwrap()
            };
            let ours = gpu.read_f32(&xb, patches * n);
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
    });
}

// ===== the rotation and the attention

/// The rows of query, key and value of every head and patch as the kernels leave them, from the
/// device: `[part][head][patch][k]` f32 values of the f16 rows, `pitch` per row.
fn heads_of(gpu: &Gpu, buffer: &DeviceBuffer, shape: HeadShape) -> Vec<f32> {
    let raw = gpu.download(buffer, shape.bytes() as usize);
    raw.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect()
}

/// Query, key and value from a product's rows: bias, rotation by the patch's row and column, f16
/// rows per head with zeros up to the pitch.
#[test]
fn the_rotation_matches_the_host() {
    each_gpu(|gpu| {
        let mut rng = Rng(23);
        let (n_head, d) = (3usize, 72usize);
        let width = n_head * d;
        let step = 10000f32.powf(-2.0 / (d / 2) as f32);
        for (nx, ny) in [(1usize, 1usize), (5, 5), (12, 9), (33, 32)] {
            let patches = 4 * nx * ny;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let qkv = rng.floats(patches * 3 * width, 4.0);
            let bias = rng.floats(3 * width, 1.0);
            let heads = gpu.poisoned(shape.bytes());
            let (qb, bb) = (gpu.floats(&qkv), gpu.floats(&bias));
            // In two calls, as the groups of a block do.
            let half = (patches / 2) as u32;
            unsafe {
                gpu.tower
                    .rotate_heads(
                        &gpu.stream,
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
                gpu.tower
                    .rotate_heads(
                        &gpu.stream,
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
            let pitch = shape.pitch() as usize;
            let rows = heads_of(gpu, &heads, shape);
            let at = |part: usize, head: usize, p: usize, k: usize| {
                rows[((part * n_head + head) * patches + p) * pitch + k]
            };
            let pairs = d / 2;
            for part in 0..3 {
                for head in 0..n_head {
                    let index = |k: usize| part * width + head * d + k;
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
                        let v = |k: usize| qkv[p * 3 * width + index(k)] + bias[index(k)];
                        for k in 0..pitch {
                            let ours = at(part, head, p, k);
                            if k >= d {
                                assert_eq!(ours, 0.0, "padding");
                                continue;
                            }
                            // The kernel's own arithmetic on the host: the products with one
                            // rounding of the second, then a fused one with the first, from the
                            // correctly rounded cosine and sine.
                            let expect = if part == 2 {
                                v(k)
                            } else {
                                let theta = f64::from(angle(k % pairs));
                                let (c, s) = (theta.cos() as f32, theta.sin() as f32);
                                if k < pairs {
                                    v(k).mul_add(c, -(v(k + pairs) * s))
                                } else {
                                    v(k).mul_add(c, v(k - pairs) * s)
                                }
                            };
                            let expect = f16_to_f32(f32_to_f16(expect));
                            assert_eq!(
                                ours, expect,
                                "{nx} x {ny}: part {part} head {head} patch {p} value {k}"
                            );
                            // And the exact rotation of the f32 operands in f64 within a step of
                            // f16 and the f32 roundings of the two products, which a result
                            // near zero (a difference of two numbers of a few units) makes
                            // larger than a step.
                            if part < 2 {
                                let theta = f64::from(angle(k % pairs));
                                let (c, s) = (theta.cos(), theta.sin());
                                let (a, b) = if k < pairs {
                                    (f64::from(v(k)) * c, -f64::from(v(k + pairs)) * s)
                                } else {
                                    (f64::from(v(k)) * c, f64::from(v(k - pairs)) * s)
                                };
                                let exact = (a + b) as f32;
                                let step_of_f16 =
                                    f16_to_f32(f32_to_f16(exact.abs()) + 1) - exact.abs();
                                let rounding = 1.5e-7 * (a.abs() + b.abs()) as f32;
                                assert!(
                                    (ours - exact).abs() <= step_of_f16 + rounding,
                                    "{nx} x {ny}: part {part} head {head} patch {p} value {k}: \
                                     {ours} against {exact}"
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Attention of every patch over every patch against the host's in f64, for patch counts that
/// leave partial chunks of queries and keys (and one over a launch's chunk of queries). Large
/// images are checked on a sample of queries: the host's work is the keys of each.
#[test]
fn the_attention_matches_the_host() {
    each_gpu(|gpu| {
        let mut rng = Rng(29);
        let d = 72usize;
        for (n_head, patches) in
            [(3usize, 1usize), (3, 63), (3, 64), (3, 65), (2, 2047), (2, 16384)]
        {
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let pitch = shape.pitch() as usize;
            let width = n_head * d;
            // Rows as the rotation leaves them: f16 values, the pitch's padding zero.
            let mut raw = vec![0u8; shape.bytes() as usize];
            let mut host = vec![0f32; 3 * n_head * patches * pitch];
            for (i, value) in host.iter_mut().enumerate() {
                if i % pitch < d {
                    let v = f16_to_f32(f32_to_f16(rng.unit() * 4.0));
                    *value = v;
                    raw[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            let heads = gpu.bytes(&raw);
            let scale = 1.0 / (d as f32).sqrt();
            // The kernel the device runs, and the one on tiles (which the first is when the
            // device has no cooperative matrices): both are held to the host.
            for on_tiles in [false, true] {
                let out = gpu.poisoned((patches * width * 4) as u64);
                unsafe {
                    if on_tiles {
                        let all = shape.n_patches;
                        gpu.tower
                            .attention_on_tiles(
                                &gpu.stream,
                                heads.ptr(),
                                out.ptr(),
                                shape,
                                0,
                                all,
                                scale,
                            )
                            .unwrap()
                    } else {
                        gpu.tower
                            .attention(&gpu.stream, heads.ptr(), out.ptr(), shape, scale)
                            .unwrap()
                    }
                };
                let ours = gpu.read_f32(&out, patches * width);
                let row = |part: usize, head: usize, p: usize| {
                    let at = (((part * n_head + head) * patches) + p) * pitch;
                    &host[at..at + d]
                };
                let sample: Vec<usize> = if patches <= 256 {
                    (0..patches).collect()
                } else {
                    (0..48).map(|i| i * (patches - 1) / 47).chain([patches - 1, 127, 128]).collect()
                };
                let (mut diff, mut norm) = (0f64, 0f64);
                for head in 0..n_head {
                    for &i in &sample {
                        let q = row(0, head, i);
                        let scores: Vec<f64> = (0..patches)
                            .map(|j| {
                                let k = row(1, head, j);
                                (0..d).map(|t| f64::from(q[t]) * f64::from(k[t])).sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for t in 0..d {
                            let expect = (0..patches)
                                .map(|j| weights[j] * f64::from(row(2, head, j)[t]))
                                .sum::<f64>()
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
                    gpu.name()
                );
                assert!(ours.iter().all(|v| v.is_finite()), "{patches} patches");
                assert!(rel < 2e-3, "{patches} patches: attention rel {rel:.2e}");
            }
        }
    });
}

/// The probabilities are rounded to f16 before they are summed and multiplied with the values,
/// as CUDA's kernel does (`__float2half_rn`), and rounded to nearest, not cut: `float(float16_t(x))`
/// is the identity on some drivers (the NVIDIA one folds the pair away), so the shaders store the
/// probabilities as f16 and sum and multiply what they read back. Every query is the same, with
/// a first key that scores 0 (the largest) and other keys that score `-x` for the f16 values `x`
/// in a range, so that the probabilities `2^-x` lie where the f16 values are a known step apart,
/// and the keys taken are those whose probability lies a fifth to two fifths of a step above an
/// f16 value (rounding cuts) or below the next (rounding raises), far from a tie and from the f32
/// roundings of `exp2`. Two ranges: probabilities of [0.5, 0.71), where the steps are 2^-11, and
/// of 7.6e-6 to 3.1e-5, which f16 holds as subnormal values, in steps of 2^-24 (there the keys all
/// round up, the sums of the rounded and the unrounded part by 6e-5). The attention is the host's
/// with the rounded probabilities, and far from the one that rounds nothing or cuts.
#[test]
fn the_attention_rounds_the_probabilities_to_f16() {
    for d in [72, 128] {
        rounds_the_probabilities(d);
    }
}

fn rounds_the_probabilities(d: usize) {
    // The f16 value nearest `p` and the one at or below it, as the host's conversions see them.
    let rounded = |p: f64| f64::from(f16_to_f32(f32_to_f16(p as f32)));
    let cut = |p: f64| {
        let bits = f32_to_f16(p as f32);
        let nearest = f64::from(f16_to_f32(bits));
        if nearest > p { f64::from(f16_to_f32(bits - 1)) } else { nearest }
    };
    let exact = |p: f64| p;
    struct Case {
        name: &'static str,
        scores: Vec<f32>,
        raw: Vec<u8>,
        shape: HeadShape,
        want: Vec<f64>,
        uncut: Vec<f64>,
        cuts: Vec<f64>,
        /// How far the kernel may be from the rounded rows, and how near the unrounded and the
        /// cut rows it must not come.
        bounds: (f64, f64, f64),
    }
    let distance = |a: &[f64], b: &[f64]| {
        let diff: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        (diff / b.iter().map(|y| y * y).sum::<f64>()).sqrt()
    };
    let case = |name: &'static str, scores: Vec<f32>, bounds: (f64, f64, f64)| -> Case {
        let patches = scores.len();
        let shape = HeadShape { n_head: 1, head_dim: d as u32, n_patches: patches as u32 };
        let pitch = shape.pitch() as usize;
        let mut rng = Rng(71);
        let values: Vec<f32> =
            (0..patches * d).map(|_| f16_to_f32(f32_to_f16(rng.unit() * 2.0))).collect();
        let mut raw = vec![0u8; shape.bytes() as usize];
        let mut put = |part: usize, patch: usize, k: usize, v: f32| {
            let at = 2 * ((part * patches + patch) * pitch + k);
            raw[at..at + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
        };
        for patch in 0..patches {
            put(0, patch, 0, 1.0);
            put(1, patch, 0, scores[patch]);
            for k in 0..d {
                put(2, patch, k, values[patch * d + k]);
            }
        }
        let expected = |how: &dyn Fn(f64) -> f64| -> Vec<f64> {
            let p: Vec<f64> = scores.iter().map(|s| how(2f64.powf(f64::from(*s)))).collect();
            let total: f64 = p.iter().sum();
            (0..d)
                .map(|k| {
                    (0..patches).map(|j| p[j] * f64::from(values[j * d + k])).sum::<f64>() / total
                })
                .collect()
        };
        let (want, uncut, cuts) = (expected(&rounded), expected(&exact), expected(&cut));
        eprintln!(
            "{name}, {patches} keys: the host's rounded probabilities are {:.2e} from the \
             unrounded and {:.2e} from the cut ones",
            distance(&want, &uncut),
            distance(&want, &cuts)
        );
        Case { name, scores, raw, shape, want, uncut, cuts, bounds }
    };
    // The keys of the first range: `-x` for the f16 values x in [0.5, 1) whose probability lies in
    // a band of a step of 2^-11.
    let mut near_one = vec![0f32];
    for bits in 0x3800u16..0x3c00 {
        let x = f64::from(f16_to_f32(bits));
        let position = (2f64.powf(-x) * 2048.0).fract();
        if (0.2..0.4).contains(&position) || (0.6..0.8).contains(&position) {
            near_one.push(-(x as f32));
        }
    }
    assert!(near_one.len() > 400, "{} keys", near_one.len());
    // The second: f16 values x in [15, 17), whose probability lies in the band that rounds up, a
    // step of 2^-24 each, taken over and over so that the roundings add up.
    let mut subnormal = vec![0f32];
    let tiny: Vec<f32> = (0x4b80u16..0x4c40)
        .map(|bits| -f16_to_f32(bits))
        .filter(|x| {
            let position = (2f64.powf(f64::from(*x)) * 16777216.0).fract();
            (0.6..0.8).contains(&position)
        })
        .collect();
    assert!(tiny.len() >= 10, "{} distinct scores", tiny.len());
    while subnormal.len() < 4000 {
        subnormal.push(tiny[subnormal.len() % tiny.len()]);
    }
    let cases = [
        case("probabilities of 0.5 to 0.71", near_one, (3e-6, 1e-4, 1e-4)),
        // The kernel on matrices is up to 1e-5 from the host's rounded rows here (the one on tiles
        // 2e-6), and as far with the rounding done on the bits: it is its f32 accumulation of 125
        // chunks onto the first key's 1, not the rounding. The rounding carries 7e-5, so the
        // bounds still part the three.
        case("subnormal probabilities", subnormal, (2.5e-5, 4e-5, 1e-4)),
    ];
    // The scale makes the scores' base-2 form the scores themselves.
    let scale = std::f32::consts::LN_2;
    each_gpu_for(d as u32, |gpu| {
        for c in &cases {
            let patches = c.scores.len();
            let heads = gpu.bytes(&c.raw);
            for on_tiles in [false, true] {
                let out = gpu.poisoned((patches * d * 4) as u64);
                unsafe {
                    if on_tiles {
                        gpu.tower
                            .attention_on_tiles(
                                &gpu.stream,
                                heads.ptr(),
                                out.ptr(),
                                c.shape,
                                0,
                                c.shape.n_patches,
                                scale,
                            )
                            .unwrap()
                    } else {
                        gpu.tower
                            .attention(&gpu.stream, heads.ptr(), out.ptr(), c.shape, scale)
                            .unwrap()
                    }
                };
                let ours = gpu.read_f32(&out, patches * d);
                // Every query is the same, so every row is.
                let (mut worst_rounded, mut worst_uncut, mut worst_cut) =
                    (0f64, f64::MAX, f64::MAX);
                for row in ours.chunks(d) {
                    let row: Vec<f64> = row.iter().map(|v| f64::from(*v)).collect();
                    worst_rounded = worst_rounded.max(distance(&row, &c.want));
                    worst_uncut = worst_uncut.min(distance(&row, &c.uncut));
                    worst_cut = worst_cut.min(distance(&row, &c.cuts));
                }
                eprintln!(
                    "{}{}, heads of {d}, {}: {worst_rounded:.2e} from the rounded, at least {worst_uncut:.2e} \
                     from the unrounded and {worst_cut:.2e} from the cut",
                    gpu.name(),
                    if on_tiles { " on tiles" } else { "" },
                    c.name
                );
                let (near, far_uncut, far_cut) = c.bounds;
                let at = format!("heads of {d}, {}, on tiles {on_tiles}", c.name);
                assert!(worst_rounded < near, "{at}: {worst_rounded:.2e}");
                assert!(worst_uncut > far_uncut, "{at}: unrounded probabilities");
                assert!(worst_cut > far_cut, "{at}: cut probabilities");
            }
        }
    });
}

/// The attention runs on cooperative matrices wherever the device trusts them and the check at
/// load finds them within tolerance of the kernel on tiles and faster than it, on the
/// attention's own problem and whichever family the prefill's quantized products take; on tiles
/// elsewhere, with its reason, and with what the check measured where it got that far.
#[test]
fn the_attention_kind_is_what_the_check_at_load_measured() {
    each_gpu(|gpu| {
        let kind = gpu.tower.attention_kind();
        eprintln!("{}: {kind}", gpu.name());
        let trusted = gpu.kernels.f16_matrices();
        match kind {
            AttentionKind::Matrices(check) => {
                assert!(trusted, "matrices on a device that does not trust them");
                assert!(check.distance < 5e-3, "{check:?}");
                assert!(check.matrices_ms < check.tiles_ms, "{check:?}");
            }
            AttentionKind::Tiles { why, check: Some(check) } => {
                assert!(trusted);
                assert!(check.matrices_ms >= check.tiles_ms, "{check:?}: {why}");
                assert!(why.contains("not faster"), "{why}");
            }
            AttentionKind::Tiles { why, check: None } => {
                assert!(!why.is_empty());
                assert!(
                    !trusted
                        || why.contains("shared memory")
                        || why.contains("subgroups")
                        || why.contains("check of the matrices")
                        || why.contains("cooperative matrices of this driver"),
                    "the device that trusts its matrices fell back to tiles: {why}"
                );
            }
        }
    });
}

/// The attention in windows and with heads of 96 values (Muse Glimmer's tower), as on CUDA
/// (`windows_attend_their_own_patches` there): each window's queries attend its keys only, its
/// rows are written and no other, and the values are the host's f64 attention over the same f16
/// rows. The kernels are loaded for heads of 96 and of 128 (pixtral's), so the check at load
/// picks the kernel for them; both kernels are held to the host, the one on tiles and the one the device runs.
#[test]
fn windows_attend_their_own_patches() {
    // Windows of 1024 patches and a partial one at the edge, one not a multiple of a launch's
    // 2048 queries, a workgroup's 64 or a chunk's 14, 16 or 32 keys; two windows of few patches,
    // the rest of the image in none.
    windows_of(
        96,
        &[
            (96, 2301, vec![(0, 1024), (1024, 1024), (2048, 253)]),
            (96, 4100, vec![(0, 4100)]),
            (96, 700, vec![(0, 5), (5, 130)]),
            (72, 300, vec![(0, 77), (77, 223)]),
        ],
    );
    // Pixtral: the whole image, on and off the same bounds.
    windows_of(
        128,
        &[
            (128, 1, vec![(0, 1)]),
            (128, 64, vec![(0, 64)]),
            (128, 448, vec![(0, 448)]),
            (128, 4100, vec![(0, 4100)]),
            (128, 300, vec![(0, 77), (77, 223)]),
        ],
    );
}

/// Heads of so many values, the image's patches, and its windows as (first patch, patches).
type WindowCase = (usize, usize, Vec<(usize, usize)>);

/// The cases of `windows_attend_their_own_patches` with the kernels
/// loaded for heads of `head_dim` values.
fn windows_of(head_dim: u32, cases: &[WindowCase]) {
    each_gpu_for(head_dim, |gpu| {
        eprintln!("{}, heads of {head_dim}: {}", gpu.name(), gpu.tower.attention_kind());
        let mut rng = Rng(31);
        for (d, patches, windows) in cases {
            let (d, patches) = (*d, *patches);
            let n_head = 3usize;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let (pitch, width) = (shape.pitch() as usize, shape.width() as usize);
            let mut raw = vec![0u8; shape.bytes() as usize];
            let mut host = vec![0f32; 3 * n_head * patches * pitch];
            for (i, value) in host.iter_mut().enumerate() {
                if i % pitch < d {
                    let v = f16_to_f32(f32_to_f16(rng.unit() * 4.0));
                    *value = v;
                    raw[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            let heads = gpu.bytes(&raw);
            let scale = 1.0 / (d as f32).sqrt();
            let row = |part: usize, head: usize, p: usize| {
                let at = ((part * n_head + head) * patches + p) * pitch;
                &host[at..at + d]
            };
            let covered: usize = windows.iter().map(|w| w.1).sum();
            for on_tiles in [false, true] {
                let out = gpu.poisoned((patches * width * 4) as u64);
                for &(first, count) in windows {
                    unsafe {
                        let (first, count) = (first as u32, count as u32);
                        if on_tiles {
                            gpu.tower.attention_on_tiles(
                                &gpu.stream,
                                heads.ptr(),
                                out.ptr(),
                                shape,
                                first,
                                count,
                                scale,
                            )
                        } else {
                            gpu.tower.attention_window(
                                &gpu.stream,
                                heads.ptr(),
                                out.ptr(),
                                shape,
                                first,
                                count,
                                scale,
                            )
                        }
                        .unwrap()
                    };
                }
                let ours = gpu.read_f32(&out, patches * width);
                let (mut diff, mut norm) = (0f64, 0f64);
                for &(first, count) in windows {
                    // Every query of a small window, a sample of a large one with its ends.
                    let sample: Vec<usize> = if count <= 256 {
                        (first..first + count).collect()
                    } else {
                        (0..40).map(|i| first + i * (count - 1) / 39).chain([first + 64]).collect()
                    };
                    for head in 0..n_head {
                        for &i in &sample {
                            let q = row(0, head, i);
                            let scores: Vec<f64> = (first..first + count)
                                .map(|j| {
                                    let k = row(1, head, j);
                                    (0..d).map(|t| f64::from(q[t]) * f64::from(k[t])).sum::<f64>()
                                        * f64::from(scale)
                                })
                                .collect();
                            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let weights: Vec<f64> =
                                scores.iter().map(|s| (s - top).exp()).collect();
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
                // The rows of no window keep the poison.
                for (p, line) in ours.chunks(width).enumerate().skip(covered) {
                    assert!(line.iter().all(|v| v.to_bits() == u32::MAX), "patch {p} is written");
                }
                let rel = (diff / norm).sqrt();
                eprintln!(
                    "{}: heads of {d}, {patches} patches in {} windows{}: rel {rel:.2e}",
                    gpu.name(),
                    windows.len(),
                    if on_tiles { " on tiles" } else { "" }
                );
                assert!(rel < 2e-3, "heads of {d}, windows {windows:?}: rel {rel:.2e}");
            }
        }
        // A window past the image is refused.
        let shape = HeadShape { n_head: 1, head_dim: 96, n_patches: 10 };
        let heads = gpu.poisoned(shape.bytes());
        let out = gpu.poisoned(10 * 96 * 4);
        let refused = unsafe {
            gpu.tower.attention_window(&gpu.stream, heads.ptr(), out.ptr(), shape, 4, 7, 0.1)
        };
        assert!(refused.is_err());
    });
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

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Muse Glimmer's row kernels against the host, as on CUDA (`glimmer_row_kernels_match_the_host`
/// there): the exact GELU with its bias and without in the f16 form of the
/// tile kernels, the positions at shuffled places and the gather bit for bit, and the 2D
/// rotation of three separate products within an f16 step.
#[test]
fn glimmer_row_kernels_match_the_host() {
    each_gpu(|gpu| {
        let mut rng = Rng(53);

        // The rows' peaks stay clear of a power of two (below 7 with the bias, 5 without): a
        // peak within half an f16 step below one rounds up to it, and `convert` scales a row
        // with that peak by the next power.
        for (n, pad, with_bias) in [(8960usize, 8960usize, true), (4090, 4160, false)] {
            let n_rows = 5usize;
            let y: Vec<f32> = (0..n_rows * n).map(|_| rng.unit() * 5.0).collect();
            let bias: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
            let out = gpu.poisoned(bytes);
            let (yb, bb) = (gpu.floats(&y), gpu.floats(&bias));
            let bias_ptr = if with_bias { bb.ptr() } else { DevicePtr::NULL };
            unsafe {
                gpu.tower
                    .gelu_erf_f16(
                        &gpu.stream,
                        yb.ptr(),
                        bias_ptr,
                        out.ptr(),
                        n as u32,
                        pad as u32,
                        n_rows as u32,
                    )
                    .unwrap();
            }
            let ours = gpu.download(&out, bytes as usize);
            let decoded = decode_act(&ours, pad, n_rows);
            assert_eq!(convert(gpu, &decoded, pad, n_rows), ours, "GELU form");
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

        let (side, n) = (6usize, 8usize);
        let table: Vec<f32> = (0..side * side * n).map(|_| rng.unit() * 4.0).collect();
        let tb = gpu.floats(&table);
        for (pw, ph) in [(6usize, 6usize), (10, 4), (2, 14), (4, 2), (7, 3)] {
            let places = shuffled_places(pw, ph, &mut rng);
            let flat: Vec<u32> = places.iter().flat_map(|&(x, y)| [x, y]).collect();
            let pos = gpu.bytes(&u32_bytes(&flat));
            let patches = pw * ph;
            let x: Vec<f32> = (0..patches * n).map(|_| rng.unit() * 2.0).collect();
            let xb = gpu.floats(&x);
            unsafe {
                gpu.tower
                    .positions_at(
                        &gpu.stream,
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
            let ours = gpu.read_f32(&xb, patches * n);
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

        let (width, n_src, n_rows) = (1536usize, 40usize, 64usize);
        let src: Vec<f32> = (0..n_src * width).map(|_| rng.unit() * 9.0).collect();
        let index: Vec<u32> = (0..n_rows).map(|_| (rng.next() % n_src as u64) as u32).collect();
        let (sb, ib) = (gpu.floats(&src), gpu.bytes(&u32_bytes(&index)));
        let dst = gpu.poisoned((n_rows * width * 4) as u64);
        unsafe {
            gpu.tower
                .gather(&gpu.stream, sb.ptr(), dst.ptr(), ib.ptr(), n_rows as u32, width as u32)
                .unwrap()
        };
        let ours = gpu.read_f32(&dst, n_rows * width);
        for (r, &from) in index.iter().enumerate() {
            let from = from as usize;
            assert_eq!(&ours[r * width..(r + 1) * width], &src[from * width..(from + 1) * width]);
        }

        for (n_head, d, pw, ph, p0, n_rows) in
            [(2usize, 96usize, 7usize, 5usize, 6usize, 21usize), (3, 8, 4, 4, 0, 16)]
        {
            let patches = pw * ph;
            let shape =
                HeadShape { n_head: n_head as u32, head_dim: d as u32, n_patches: patches as u32 };
            let width = n_head * d;
            let places = shuffled_places(pw, ph, &mut rng);
            let flat: Vec<u32> = places.iter().flat_map(|&(x, y)| [x, y]).collect();
            let pos = gpu.bytes(&u32_bytes(&flat));
            let planes: Vec<f32> = (0..3 * n_rows * width).map(|_| rng.unit() * 2.0).collect();
            let bias: Vec<f32> = (0..3 * width).map(|_| rng.unit() * 0.5).collect();
            let (qb, bb) = (gpu.floats(&planes), gpu.floats(&bias));
            let heads = gpu.bytes(&vec![0u8; shape.bytes() as usize]);
            let step = 10000f32.powf(-4.0 / d as f32);
            unsafe {
                gpu.tower
                    .rotate_planes(
                        &gpu.stream,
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
            let pitch = shape.pitch() as usize;
            let raw = gpu.download(&heads, shape.bytes() as usize);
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
                                let (c, s) = (f64::from(theta).cos(), f64::from(theta).sin());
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
            for p in (0..patches).filter(|p| *p < p0 || *p >= p0 + n_rows) {
                assert!((0..pitch).all(|k| half_at(0, 0, p, k) == 0.0), "patch {p}");
            }
        }
    });
}

/// The pixtral tower's row kernels against the host's twins (`ares_testing::tower`): the RMS norm
/// and the SiLU gate in the f16 form of the tile kernels, with rows that are the product's
/// inputs and rows padded to them, and the 2D rotation within an f16 step.
#[test]
fn pixtral_row_kernels_match_the_host() {
    each_gpu(|gpu| {
        let mut rng = Rng(67);
        let check = |what: &str, ours: Vec<u8>, expect: &[f32], n: usize, pad: usize| {
            let n_rows = expect.len() / pad;
            let decoded = decode_act(&ours, pad, n_rows);
            let again = convert(gpu, &decoded, pad, n_rows);
            assert!(again == ours, "{what}: the form");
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
            [(2048usize, 2048usize, 9usize), (256, 256, 1), (1156, 1216, 5), (4, 64, 33)]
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
            let out = gpu.poisoned(bytes);
            let (xb, wb) = (gpu.floats(&x), gpu.floats(&weight));
            unsafe {
                gpu.tower
                    .rms_norm_f16(
                        &gpu.stream,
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
            let expect = rms_norm_f16_values(&x, &weight, n, pad, n_rows, 1e-5);
            check(&format!("norm of {n}"), gpu.download(&out, bytes as usize), &expect, n, pad);
        }

        // The gate: the real width, one that is not a multiple of 4, and gates far out on both
        // sides, where the exponential overflows or vanishes.
        for (n, pad, n_rows) in [(6144usize, 6144usize, 5usize), (1023, 1088, 7), (3, 64, 2)] {
            let mut gate = rng.floats(n_rows * n, 12.0);
            gate[0] = -200.0;
            gate[1] = 200.0;
            let up = rng.floats(n_rows * n, 4.0);
            let bytes =
                Kernels::prefill_activation_bytes(PrefillPath::F16, pad as u32, n_rows as u32);
            let out = gpu.poisoned(bytes);
            let (gb, ub) = (gpu.floats(&gate), gpu.floats(&up));
            unsafe {
                gpu.tower
                    .gate_f16(
                        &gpu.stream,
                        gb.ptr(),
                        ub.ptr(),
                        out.ptr(),
                        n as u32,
                        pad as u32,
                        n_rows as u32,
                    )
                    .unwrap();
            }
            let expect = gate_f16_values(&gate, &up, n, pad, n_rows);
            check(&format!("gate of {n}"), gpu.download(&out, bytes as usize), &expect, n, pad);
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
            let (pos, qb) = (gpu.bytes(&u32_bytes(&flat)), gpu.floats(&planes));
            let heads = gpu.bytes(&vec![0u8; shape.bytes() as usize]);
            let (step, odd) = (10000f32.powf(-4.0 / d as f32), 10000f32.powf(-2.0 / d as f32));
            unsafe {
                gpu.tower
                    .rotate_2d(
                        &gpu.stream,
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
            // Patches outside `p0 .. p0 + n_rows` and the padding stay zero, as in the twin.
            let expect =
                rotate_2d_values(&planes, &places, n_head, d, patches, p0, n_rows, step, odd);
            let raw = gpu.download(&heads, shape.bytes() as usize);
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
    });
}
