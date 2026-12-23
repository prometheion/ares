//! Tests of the DFlash drafter's kernels built on Vulkan (`DflashKernels`): the tap, the dynamic
//! convolution, SwiGLU and the write of the ring, each against a CPU formula in the same order.
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test dflash -- --test-threads=1
//! ```

use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_testing::Rng;
use ares_testing::blocks::random_blocks_of_one_size;
use ares_vulkan::{
    DFLASH_HEAD_DIM, DFLASH_MAX_BLOCK, DFLASH_MAX_RANK, DFLASH_MAX_TOP_K, Device, DeviceBuffer,
    DevicePtr, DflashKernels, DflashSelect, DflashSeq, DflashTreeNode, Ring, Selector, Stream,
    test_devices,
};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn read_bytes(buffer: &DeviceBuffer, n: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; n];
    buffer.read(0, &mut bytes).unwrap();
    bytes
}

extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

struct Gpu {
    device: Device,
    kernels: DflashKernels,
    stream: Stream,
}

/// The devices every test shares, opened once and never closed. With `ARES_TEST_VULKAN` set, a
/// device that refuses the kernels is named, and a run in which every device refuses them fails.
fn gpus() -> Option<&'static [Gpu]> {
    static GPUS: OnceLock<Result<Option<&'static [Gpu]>, String>> = OnceLock::new();
    let opened = GPUS.get_or_init(|| {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return Ok(None);
        }
        let mut refused = Vec::new();
        let opened: Vec<Gpu> = test_devices()
            .expect("the Vulkan loader")
            .into_iter()
            .filter_map(|i| {
                let device = Device::open(i).expect("open device");
                match DflashKernels::load(&device) {
                    Ok(kernels) => {
                        let stream = Stream::new(&device).unwrap();
                        Some(Gpu { device, kernels, stream })
                    }
                    Err(e) => {
                        eprintln!("skipped on {}: {e}", device.info().name);
                        refused.push(format!("{}: {e}", device.info().name));
                        None
                    }
                }
            })
            .collect();
        unsafe extern "C" {
            fn on_exit(
                callback: extern "C" fn(i32, *mut std::ffi::c_void),
                arg: *mut std::ffi::c_void,
            ) -> i32;
        }
        // SAFETY: registering a function that ends the process; it uses no argument.
        unsafe { on_exit(leave, std::ptr::null_mut()) };
        if opened.is_empty() {
            return Err(format!(
                "ARES_TEST_VULKAN is set and no device runs the DFlash kernels: {}",
                if refused.is_empty() { "no device".to_owned() } else { refused.join("; ") }
            ));
        }
        Ok(Some(Box::leak(opened.into_boxed_slice()) as &'static [Gpu]))
    });
    match opened {
        Ok(gpus) => *gpus,
        Err(why) => panic!("{why}"),
    }
}

fn upload(device: &Device, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, (bytes.len() as u64).max(16)).unwrap();
    buffer.write(0, bytes).unwrap();
    buffer
}

fn upload_f32(device: &Device, values: &[f32]) -> DeviceBuffer {
    upload(device, &f32_bytes(values))
}

fn upload_u32(device: &Device, values: &[u32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload(device, &bytes)
}

fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    let bytes = read_bytes(buffer, 4 * n);
    bytes_f32(&bytes)
}

/// The distance of two finite f32 values in units in the last place.
fn ulps(a: f32, b: f32) -> u32 {
    let key = |x: f32| {
        let u = x.to_bits();
        if u & 0x8000_0000 != 0 { !u } else { u ^ 0x8000_0000 }
    };
    key(a).abs_diff(key(b))
}

/// The f16 bits nearest to `x`, ties to even, as the shaders' `f2h`.
fn f16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let e = (u >> 23) & 0xff;
    let mut m = u & 0x7fffff;
    if e == 0xff {
        let payload = if m != 0 { 0x200 | ((m >> 13) as u16) } else { 0 };
        return sign | 0x7c00 | payload;
    }
    let ex = e as i32 - 127 + 15;
    if ex >= 31 {
        return sign | 0x7c00;
    }
    if ex <= 0 {
        if ex < -10 {
            return sign;
        }
        m |= 0x800000;
        let shift = (14 - ex) as u32;
        let mut half_bits = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        if rem > mid || (rem == mid && (half_bits & 1) != 0) {
            half_bits += 1;
        }
        return sign | half_bits as u16;
    }
    let mut half_bits = ((ex as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half_bits & 1) != 0) {
        half_bits += 1;
    }
    sign | half_bits as u16
}

#[test]
fn the_public_constants_are_the_kernels() {
    assert_eq!(DFLASH_HEAD_DIM, 128);
    assert_eq!(DFLASH_MAX_BLOCK, 16);
    assert_eq!(DFLASH_MAX_TOP_K, 16);
    assert_eq!(DFLASH_MAX_RANK, 256);
    assert_eq!(DflashSeq::BYTES, 16);
    assert_eq!(DflashSelect::BYTES, 16);
    let _ = (
        Selector {
            successor: ares_vulkan::DevicePtr::NULL,
            predecessor: ares_vulkan::DevicePtr::NULL,
            ty: 0,
            row_bytes: 0,
            rank: 0,
            top_k: 0,
        },
        Ring { ptr: ares_vulkan::DevicePtr::NULL, layers: 1, cells: 1, kv: 128 },
    );
}

#[test]
fn the_tap_averages_the_streams_bit_for_bit() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(29);
    for (d, rows, n) in [(37u32, 3u32, 1u32), (37, 4, 4), (300, 5, 4), (300, 2, 1)] {
        let row_pitch = d + 3;
        let dst_pitch = d + 5;
        let stream_pitch = u64::from(rows * row_pitch + 7);
        let src: Vec<f32> = (0..n as u64 * stream_pitch).map(|_| rng.unit() * 2.0).collect();
        let sentinel = -999.0f32;
        let dst0 = vec![sentinel; (rows * dst_pitch) as usize];
        let mut want = dst0.clone();
        for r in 0..rows {
            for i in 0..d {
                let mut sum = 0.0f32;
                for s in 0..n {
                    let at = (u64::from(s) * stream_pitch
                        + u64::from(r) * u64::from(row_pitch)
                        + u64::from(i)) as usize;
                    sum += src[at];
                }
                let v = if n == 1 { sum } else { sum / n as f32 };
                want[(r * dst_pitch + i) as usize] = v;
            }
        }
        for gpu in gpus {
            let src_b = upload_f32(&gpu.device, &src);
            let dst_b = upload_f32(&gpu.device, &dst0);
            // SAFETY: the buffers hold `n * stream_pitch` and `rows * dst_pitch` values.
            unsafe {
                gpu.kernels
                    .tap(
                        &gpu.stream,
                        src_b.ptr(),
                        n,
                        stream_pitch,
                        row_pitch,
                        dst_b.ptr(),
                        dst_pitch,
                        d,
                        rows,
                    )
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let got = read_f32(&dst_b, dst0.len());
            for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "d {d}, rows {rows}, n {n}, at {at}: {g} against {w}"
                );
            }
        }
    }
}

#[test]
fn the_convolution_follows_the_cuda_order() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(31);
    for (d, group) in [(300u32, 2u32), (64, 4)] {
        for kernel in [2u32, 4] {
            for side in [0u32, 1] {
                for block in [4u32, 16] {
                    let rows = 2 * block;
                    let groups = d / group;
                    let values = groups * kernel * 2;
                    let x: Vec<f32> = (0..(rows * d) as usize).map(|_| rng.unit() * 2.0).collect();
                    let dyn_vals: Vec<f32> =
                        (0..(rows * values) as usize).map(|_| rng.unit() * 2.0).collect();
                    let base: Vec<f32> =
                        (0..(d * kernel * 2) as usize).map(|_| rng.unit() * 2.0).collect();
                    let y0: Vec<f32> = (0..(rows * d) as usize).map(|_| rng.unit() * 2.0).collect();
                    let mut want = vec![0.0f32; (rows * d) as usize];
                    let mut want_fma = vec![0.0f32; (rows * d) as usize];
                    for row in 0..rows {
                        let t = row % block;
                        for c in 0..d {
                            let g = c / group;
                            let mut sum = 0.0f32;
                            let mut sum_fma = 0.0f32;
                            let mut j = 0;
                            while j < kernel && j < block {
                                if j > t {
                                    break;
                                }
                                let at = j + kernel * side;
                                let w = dyn_vals[(row * values + g + groups * at) as usize]
                                    + base[(c + d * at) as usize];
                                let x = x[((row - j) * d + c) as usize];
                                sum += w * x;
                                sum_fma = w.mul_add(x, sum_fma);
                                j += 1;
                            }
                            want[(row * d + c) as usize] = sum;
                            want_fma[(row * d + c) as usize] = sum_fma;
                        }
                    }
                    for gpu in gpus {
                        let x_b = upload_f32(&gpu.device, &x);
                        let dyn_b = upload_f32(&gpu.device, &dyn_vals);
                        let base_b = upload_f32(&gpu.device, &base);
                        let y_b = upload_f32(&gpu.device, &y0);
                        // SAFETY: the buffers hold the sizes the launch reads and writes.
                        unsafe {
                            gpu.kernels
                                .conv(
                                    &gpu.stream,
                                    x_b.ptr(),
                                    dyn_b.ptr(),
                                    base_b.ptr(),
                                    y_b.ptr(),
                                    d,
                                    group,
                                    kernel,
                                    side,
                                    block,
                                    rows,
                                )
                                .unwrap();
                        }
                        gpu.stream.synchronize().unwrap();
                        let got = read_f32(&y_b, want.len());
                        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                            // Either side may fuse the multiply and the add.
                            let distance = ulps(*g, *w).min(ulps(*g, want_fma[at]));
                            assert!(
                                distance <= 2,
                                "d {d}, group {group}, kernel {kernel}, side {side}, block {block}, \
                                 at {at}: {g} against {w} (fused {}), {distance} ulp",
                                want_fma[at]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn swiglu_is_silu_of_the_gate_times_up() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(37);
    for n in [1u32, 4, 257, 1000] {
        let gate: Vec<f32> = (0..n as usize).map(|_| rng.unit() * 4.0).collect();
        let up: Vec<f32> = (0..n as usize).map(|_| rng.unit() * 2.0).collect();
        let want: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let d = 1.0f32 + (-g).exp();
                (g / d) * u
            })
            .collect();
        for gpu in gpus {
            let gate_b = upload_f32(&gpu.device, &gate);
            let up_b = upload_f32(&gpu.device, &up);
            let out_b = DeviceBuffer::new(&gpu.device, 4 * u64::from(n)).unwrap();
            // SAFETY: the buffers hold `n` values.
            unsafe {
                gpu.kernels.swiglu(&gpu.stream, gate_b.ptr(), up_b.ptr(), out_b.ptr(), n).unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let got = read_f32(&out_b, n as usize);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // Device `exp` is an approximation of the library's, as on CUDA.
                let distance = ulps(*g, *w);
                assert!(distance <= 4, "n {n}, at {i}: {g} against {w}, {distance} ulp");
            }
        }
    }
}

#[test]
fn the_ring_is_written_as_half_pairs_at_wrapped_cells() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(41);
    let (slots, layers, cells) = (2u32, 2u32, 8u32);
    let slot_rows = [0u32, 1, u32::MAX, 1, 0, 1, 0];
    let positions = [0u32, cells + 3, 2, cells - 1, 2 * cells + 5, 5, 3];
    let rows = slot_rows.len() as u32;
    for kv in [128u32, 384] {
        let ring_len = slots as usize * Ring::slot_bytes(layers, cells, kv) as usize;
        let sentinel = vec![0xa5u8; ring_len];
        let k: Vec<f32> = (0..(rows * kv) as usize).map(|_| rng.unit() * 60000.0).collect();
        let v: Vec<f32> = (0..(rows * kv) as usize).map(|_| rng.unit() * 1000.0).collect();
        for layer in 0..layers {
            let mut want = sentinel.clone();
            for r in 0..rows {
                let slot = slot_rows[r as usize];
                if slot == u32::MAX {
                    continue;
                }
                let cell = positions[r as usize] % cells;
                let keys = ((slot as usize * layers as usize + layer as usize) * 2)
                    * cells as usize
                    * kv as usize;
                let values = keys + cells as usize * kv as usize;
                for i in 0..kv as usize {
                    let kb = f16_bits(k[r as usize * kv as usize + i]).to_le_bytes();
                    let vb = f16_bits(v[r as usize * kv as usize + i]).to_le_bytes();
                    let kat = keys + cell as usize * kv as usize + i;
                    let vat = values + cell as usize * kv as usize + i;
                    want[2 * kat..2 * kat + 2].copy_from_slice(&kb);
                    want[2 * vat..2 * vat + 2].copy_from_slice(&vb);
                }
            }
            for gpu in gpus {
                let k_b = upload_f32(&gpu.device, &k);
                let v_b = upload_f32(&gpu.device, &v);
                let ring_b = upload(&gpu.device, &sentinel);
                let slots_b = upload(
                    &gpu.device,
                    &slot_rows.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>(),
                );
                let positions_b = upload(
                    &gpu.device,
                    &positions.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<u8>>(),
                );
                let ring = Ring { ptr: ring_b.ptr(), layers, cells, kv };
                // SAFETY: the buffers hold the rows and the ring of both slots.
                unsafe {
                    gpu.kernels
                        .ring_write(
                            &gpu.stream,
                            k_b.ptr(),
                            v_b.ptr(),
                            &ring,
                            slots_b.ptr(),
                            positions_b.ptr(),
                            layer,
                            rows,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let got = read_bytes(&ring_b, ring_len);
                assert_eq!(got, want, "kv {kv}, layer {layer}: the ring bytes differ");
            }
        }
    }
}

/// The butterfly sum of 32 values in lanes, as `sum32` in `attn_common.glsl`: pairs at distance
/// 16 first, then 8, 4, 2, 1.
fn sum32(values: [f32; 32]) -> f32 {
    let mut v = values;
    for h in [16usize, 8, 4, 2, 1] {
        let old = v;
        for i in 0..32 {
            v[i] = old[i] + old[i ^ h];
        }
    }
    v[0]
}

/// The CUDA formula of `head_norm_rope` (`crates/cuda/kernels/dflash.cu:83-107`) in f32.
fn cpu_head_norm_rope(
    x: &mut [f32],
    norm: Option<&[f32]>,
    heads: u32,
    dim: u32,
    positions: &[u32],
    base: f32,
    eps: f32,
) {
    let half = (dim / 2) as usize;
    let dim = dim as usize;
    for (row, &position) in positions.iter().enumerate() {
        for h in 0..heads as usize {
            let head = &mut x[(row * heads as usize + h) * dim..][..dim];
            if let Some(w) = norm {
                let warps = half / 32;
                let mut sq = 0.0f32;
                for warp in 0..warps {
                    let mut v = [0.0f32; 32];
                    for (lane, value) in v.iter_mut().enumerate() {
                        let i = warp * 32 + lane;
                        *value = head[i] * head[i] + head[i + half] * head[i + half];
                    }
                    sq += sum32(v);
                }
                let scale = 1.0 / (sq / dim as f32 + eps).sqrt();
                for (value, weight) in head.iter_mut().zip(w) {
                    *value *= scale * weight;
                }
            }
            for i in 0..half {
                let theta = position as f32 * base.powf(-2.0 * i as f32 / dim as f32);
                // The turn's angle in double, rounded once to f32, is what the shader's
                // `sincos_f32` promises; the platform's f32 `sin_cos` can be an ulp off.
                let (sin, cos) = (f64::from(theta).sin() as f32, f64::from(theta).cos() as f32);
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * cos - b * sin;
                head[i + half] = a * sin + b * cos;
            }
        }
    }
}

#[test]
fn the_head_norm_rope_turns_angles_to_million_positions() {
    let Some(gpus) = gpus() else { return };
    let positions = [0u32, 1, 2047, 65_535, 262_143, 1_000_003, 1_600_000];
    let heads = 2u32;
    let rows = positions.len() as u32;
    let mut rng = Rng(43);
    for dim in [128u32, 256] {
        for base in [1e7f32, 5e5, 1e4] {
            for with_norm in [false, true] {
                let x0: Vec<f32> =
                    (0..(rows * heads * dim) as usize).map(|_| rng.unit() * 2.0 - 1.0).collect();
                let w: Vec<f32> = (0..dim as usize).map(|_| rng.unit() * 2.0 - 1.0).collect();
                let mut want = x0.clone();
                cpu_head_norm_rope(
                    &mut want,
                    with_norm.then_some(w.as_slice()),
                    heads,
                    dim,
                    &positions,
                    base,
                    1e-6,
                );
                let position_bytes: Vec<u8> =
                    positions.iter().flat_map(|p| p.to_le_bytes()).collect();
                for gpu in gpus {
                    let x_b = upload_f32(&gpu.device, &x0);
                    let w_b = upload_f32(&gpu.device, &w);
                    let p_b = upload(&gpu.device, &position_bytes);
                    // SAFETY: the buffers hold rows * heads * dim values, dim weights and the
                    // rows' positions.
                    unsafe {
                        gpu.kernels
                            .head_norm_rope(
                                &gpu.stream,
                                x_b.ptr(),
                                with_norm.then(|| w_b.ptr()),
                                heads,
                                dim,
                                p_b.ptr(),
                                base,
                                1e-6,
                                rows,
                            )
                            .unwrap();
                    }
                    gpu.stream.synchronize().unwrap();
                    let got = read_f32(&x_b, want.len());
                    for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                        let distance = ulps(*g, *w);
                        assert!(
                            distance <= 2,
                            "dim {dim}, base {base}, norm {with_norm}, at {at}: {g} against \
                             {w}, {distance} ulp"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_rotary_sine_and_cosine_agree_with_the_library_at_a_million_tokens() {
    let Some(gpus) = gpus() else { return };
    let dim = DFLASH_HEAD_DIM;
    let half = (dim / 2) as usize;
    let positions = [1_000_003u32];
    let base = 1e7f32;
    // Each pair is (1, 0): the turn's cosines and sines come back directly.
    let mut x = vec![0.0f32; dim as usize];
    x[..half].fill(1.0);
    let position_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    for gpu in gpus {
        let x_b = upload_f32(&gpu.device, &x);
        let p_b = upload(&gpu.device, &position_bytes);
        // SAFETY: the buffers hold one row of one head and one position.
        unsafe {
            gpu.kernels
                .head_norm_rope(&gpu.stream, x_b.ptr(), None, 1, dim, p_b.ptr(), base, 0.0, 1)
                .unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let got = read_f32(&x_b, dim as usize);
        for i in 0..half {
            let theta = positions[0] as f32 * base.powf(-2.0 * i as f32 / dim as f32);
            let (sin, cos) = theta.sin_cos();
            assert!(
                ulps(got[i], cos) <= 1,
                "pair {i} cos: {} against {cos}, {} ulp",
                got[i],
                ulps(got[i], cos)
            );
            assert!(
                ulps(got[i + half], sin) <= 1,
                "pair {i} sin: {} against {sin}, {} ulp",
                got[i + half],
                ulps(got[i + half], sin)
            );
        }
    }
}

#[test]
fn head_norm_rope_refuses_dimensions_it_cannot_take() {
    let Some(gpus) = gpus() else { return };
    let gpu = &gpus[0];
    let x_b = upload_f32(&gpu.device, &[0.0; 128]);
    let p_b = upload(&gpu.device, &0u32.to_le_bytes());
    for dim in [120u32, 576] {
        // SAFETY: the buffers are never read: the wrapper refuses the shape first.
        let err = unsafe {
            gpu.kernels
                .head_norm_rope(&gpu.stream, x_b.ptr(), None, 1, dim, p_b.ptr(), 1e4, 0.0, 1)
                .unwrap_err()
        };
        assert!(err.to_string().contains(&dim.to_string()), "{dim}: {err}");
    }
}

/// The double literal `name` declared in `dflash_sincos.glsl`.
fn shader_double(src: &str, name: &str) -> f64 {
    let tag = format!("const double {name} = ");
    let start = src.find(&tag).unwrap_or_else(|| panic!("{name} in the shader")) + tag.len();
    let rest = &src[start..];
    let end = rest.find("LF;").unwrap();
    rest[..end].parse().unwrap()
}

#[test]
fn the_double_angle_constants_come_from_pi() {
    // pi to 40 significant digits.
    let pi = "3.141592653589793238462643383279502884197";
    let (integer, fraction) = pi.split_once('.').unwrap();
    // The bits of pi from its most significant bit: the significand of pi/2.
    let mut bits: Vec<u8> =
        format!("{:b}", integer.parse::<u32>().unwrap()).bytes().map(|b| b - b'0').collect();
    let mut digits: Vec<u8> = fraction.bytes().map(|b| b - b'0').collect();
    while bits.len() < 102 {
        let mut carry = 0u8;
        for d in digits.iter_mut().rev() {
            let v = *d * 2 + carry;
            *d = v % 10;
            carry = v / 10;
        }
        bits.push(carry);
    }
    // A 33-bit significand starting at `start` with exponent `exp` as an f64.
    let take = |start: usize, exp: i32| -> f64 {
        let mut m = 0u64;
        for &b in &bits[start..start + 33] {
            m = (m << 1) | u64::from(b);
        }
        assert_eq!(m >> 32, 1, "leading bit at {start}");
        f64::from_bits(((1023 + exp) as u64) << 52 | ((m & 0xffff_ffff) << 20))
    };
    let pio2_1 = take(0, 0);
    let pio2_2 = take(34, -34);
    let pio2_3 = take(69, -69);
    let src = include_str!("../shaders/dflash_sincos.glsl");
    for (name, want) in [("PIO2_1", pio2_1), ("PIO2_2", pio2_2), ("PIO2_3", pio2_3)] {
        let got = shader_double(src, name);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{name}: {got:e} ({:x}) against {want:e} ({:x})",
            got.to_bits(),
            want.to_bits()
        );
    }
    let pi_f: f64 = pi.parse().unwrap();
    let inv = shader_double(src, "INV_PIO2");
    assert_eq!(inv.to_bits(), (2.0 / pi_f).to_bits(), "INV_PIO2: {inv:e}");
    // The three terms truncated from pi/2 sum to it no more than its nearest double does.
    assert!(
        pio2_1 <= std::f64::consts::FRAC_PI_2
            && pio2_1 + pio2_2 <= std::f64::consts::FRAC_PI_2
            && pio2_1 + pio2_2 + pio2_3 <= std::f64::consts::FRAC_PI_2,
        "the three terms stay within pi/2"
    );
}

/// The f32 nearest to the f16 with these bits (exact: f16 is a subset of f32).
fn f16_to_f32(bits: u16) -> f32 {
    let u = u32::from(bits);
    let sign = (u & 0x8000) << 16;
    let e = (u >> 10) & 0x1f;
    let m = u & 0x3ff;
    let word = if e == 0 {
        if m == 0 {
            sign
        } else {
            let mut m = m;
            let mut exp = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                exp -= 1;
            }
            sign | (((exp + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 0x1f {
        sign | 0x7f80_0000 | (m << 13)
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(word)
}

/// The CUDA formula of `attend` (`crates/cuda/kernels/dflash.cu:129-234`) in the same order of
/// sums, on the decoded ring halves.
#[allow(clippy::too_many_arguments)]
fn cpu_attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ring: &[u16],
    layers: u32,
    cells: u32,
    kv_heads: u32,
    layer: u32,
    seqs: &[DflashSeq],
    window: u32,
    block: u32,
    causal: bool,
    heads: u32,
    scale: f32,
) -> Vec<f32> {
    let kv = (kv_heads * DFLASH_HEAD_DIM) as usize;
    let mut out = vec![0.0f32; seqs.len() * block as usize * heads as usize * 128];
    let half = |slot: u32, part: u32, cell: u32, kh: u32, dim: u32| -> f32 {
        let index = (((slot as usize * layers as usize + layer as usize) * 2 + part as usize)
            * cells as usize
            + cell as usize)
            * kv
            + kh as usize * 128
            + dim as usize;
        f16_to_f32(ring[index])
    };
    let block_len = block as usize;
    let heads_len = heads as usize;
    let kv_heads_len = kv_heads as usize;
    let ratio = heads / kv_heads;
    for (qs, seq) in seqs.iter().enumerate() {
        for h in 0..heads_len {
            let kh = h / ratio as usize;
            for r in 0..block_len {
                let row = qs * block_len + r;
                let q_base = (row * heads_len + h) * 128;
                let qrow: Vec<f32> = (0..128).map(|i| q[q_base + i] * scale).collect();
                let at = i64::from(seq.position) + r as i64;
                let mut lo = at - i64::from(window) + 1;
                lo = lo.max(i64::from(seq.from)).max(0);
                let hi = i64::from(seq.position);
                let mut m = -f32::MAX;
                let mut sum = 0.0f32;
                let mut acc = [0.0f32; 128];
                let mut first = lo;
                while first < hi {
                    let mut s = [-f32::MAX; 32];
                    for (lane, slot) in s.iter_mut().enumerate() {
                        let mine = first + lane as i64;
                        if mine < hi {
                            let cell = (mine % i64::from(cells)) as u32;
                            let mut dot = 0.0f32;
                            let mut i = 0usize;
                            while i < 128 {
                                for e in 0..4 {
                                    let k0 = half(seq.slot, 0, cell, kh as u32, (i + 2 * e) as u32);
                                    let k1 =
                                        half(seq.slot, 0, cell, kh as u32, (i + 2 * e + 1) as u32);
                                    dot += k0 * qrow[i + 2 * e] + k1 * qrow[i + 2 * e + 1];
                                }
                                i += 8;
                            }
                            *slot = dot;
                        }
                    }
                    let cl = s.iter().copied().fold(-f32::MAX, f32::max);
                    let mn = m.max(cl);
                    let mut p = [0.0f32; 32];
                    for lane in 0..32 {
                        let mine = first + lane as i64;
                        if mine < hi {
                            p[lane] = (s[lane] - mn).exp();
                        }
                    }
                    let fix = (m - mn).exp();
                    sum = sum * fix + sum32(p);
                    for a in &mut acc {
                        *a *= fix;
                    }
                    m = mn;
                    let count = (hi - first).min(32) as usize;
                    for (j, &wj) in p.iter().enumerate().take(count) {
                        let cell = ((first + j as i64) % i64::from(cells)) as u32;
                        for (d, a) in acc.iter_mut().enumerate() {
                            *a += wj * half(seq.slot, 1, cell, kh as u32, d as u32);
                        }
                    }
                    first += 32;
                }
                {
                    let seen = if causal { r + 1 } else { block_len };
                    let mut s = [-f32::MAX; 32];
                    for (lane, slot) in s.iter_mut().enumerate() {
                        if lane < seen {
                            let k_base = ((qs * block_len + lane) * kv_heads_len + kh) * 128;
                            let mut dot = 0.0f32;
                            for i in 0..128 {
                                dot += k[k_base + i] * qrow[i];
                            }
                            *slot = dot;
                        }
                    }
                    let cl = s.iter().copied().fold(-f32::MAX, f32::max);
                    let mn = m.max(cl);
                    let mut p = [0.0f32; 32];
                    for lane in 0..32 {
                        if lane < seen {
                            p[lane] = (s[lane] - mn).exp();
                        }
                    }
                    let fix = (m - mn).exp();
                    sum = sum * fix + sum32(p);
                    for a in &mut acc {
                        *a *= fix;
                    }
                    for (j, &wj) in p.iter().enumerate().take(seen) {
                        let v_base = ((qs * block_len + j) * kv_heads_len + kh) * 128;
                        for (d, a) in acc.iter_mut().enumerate() {
                            *a += wj * v[v_base + d];
                        }
                    }
                }
                let out_base = q_base;
                for d in 0..128 {
                    out[out_base + d] = acc[d] / sum;
                }
            }
        }
    }
    out
}

/// Puts the random keys and values of cell `cell` of `slot`'s ring at `layer` into `ring`.
#[allow(clippy::too_many_arguments)]
fn fill_ring_cell(
    ring: &mut [u16],
    rng: &mut Rng,
    slot: u32,
    layers: u32,
    layer: u32,
    cells: u32,
    kv: u32,
    cell: u32,
) {
    for part in 0..2u32 {
        for d in 0..kv {
            let index = ((slot * layers + layer) * 2 + part) * cells * kv + cell * kv + d;
            ring[index as usize] = f16_bits(rng.unit());
        }
    }
}

/// The shared checks of an attention launch: uploads, runs, and compares every output value
/// with the CPU formula within 1e-5 (all readings are finite, so no poisoned cell was read).
#[allow(clippy::too_many_arguments)]
fn check_attend(
    gpus: &[Gpu],
    label: &str,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ring: &[u16],
    layers: u32,
    cells: u32,
    layer: u32,
    seqs: &[DflashSeq],
    window: u32,
    block: u32,
    causal: bool,
    heads: u32,
    kv_heads: u32,
) {
    let kv = kv_heads * DFLASH_HEAD_DIM;
    let scale = 1.0 / (DFLASH_HEAD_DIM as f32).sqrt();
    let want = cpu_attend(
        q, k, v, ring, layers, cells, kv_heads, layer, seqs, window, block, causal, heads, scale,
    );
    let ring_bytes: Vec<u8> = ring.iter().flat_map(|h| h.to_le_bytes()).collect();
    let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
    for gpu in gpus {
        let q_b = upload_f32(&gpu.device, q);
        let k_b = upload_f32(&gpu.device, k);
        let v_b = upload_f32(&gpu.device, v);
        let ring_b = upload(&gpu.device, &ring_bytes);
        let seqs_b = upload(&gpu.device, &seq_bytes);
        let out_b = DeviceBuffer::new(&gpu.device, 4 * want.len() as u64).unwrap();
        let ring_d = Ring { ptr: ring_b.ptr(), layers, cells, kv };
        // SAFETY: the buffers hold the shapes the launch reads and writes.
        unsafe {
            gpu.kernels
                .attend(
                    &gpu.stream,
                    q_b.ptr(),
                    k_b.ptr(),
                    v_b.ptr(),
                    &ring_d,
                    out_b.ptr(),
                    seqs_b.ptr(),
                    layer,
                    window,
                    block,
                    causal,
                    heads,
                    kv_heads,
                    seqs.len() as u32,
                )
                .unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let got = read_f32(&out_b, want.len());
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(w.is_finite() && g.is_finite(), "{label}, at {at}: got {g}, want {w}");
            let diff = (*g - *w).abs();
            assert!(diff <= 1e-5, "{label}, at {at}: {g} against {w}, differs by {diff}");
        }
    }
}

#[test]
fn the_attention_reads_the_window_and_the_block() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(53);
    let window = 64u32;
    let layers = 2u32;
    let layer = 1u32;
    let heads = 4u32;
    let kv_heads = 1u32;
    let kv = kv_heads * DFLASH_HEAD_DIM;
    for block in [4u32, 8, 16] {
        let cells = window + block;
        for causal in [false, true] {
            // From below the window, at it, far past it with the ring wrapped, and far past
            // it with `from` inside the window.
            let scenarios = [
                (40u32, 0u32),
                (window, 0u32),
                (3 * cells + 17, 3 * cells + 17 - 20),
                (3 * cells + 17, 0u32),
            ];
            for &(position, from) in &scenarios {
                let seq = DflashSeq { slot: 0, position, from };
                let q: Vec<f32> =
                    (0..(block * heads * DFLASH_HEAD_DIM) as usize).map(|_| rng.unit()).collect();
                let k: Vec<f32> = (0..(block * kv_heads * DFLASH_HEAD_DIM) as usize)
                    .map(|_| rng.unit())
                    .collect();
                let v: Vec<f32> = (0..(block * kv_heads * DFLASH_HEAD_DIM) as usize)
                    .map(|_| rng.unit())
                    .collect();
                // Every ring cell starts as a quiet NaN; only the cells of positions the rows
                // must read are filled.
                let mut ring = vec![0x7e00u16; (layers * 2 * cells * kv) as usize];
                let first_at = i64::from(position);
                let lo = (first_at - i64::from(window) + 1).max(i64::from(from)).max(0);
                for p in lo..first_at {
                    fill_ring_cell(
                        &mut ring,
                        &mut rng,
                        0,
                        layers,
                        layer,
                        cells,
                        kv,
                        (p % i64::from(cells)) as u32,
                    );
                }
                let label =
                    format!("block {block}, causal {causal}, position {position}, from {from}");
                check_attend(
                    gpus,
                    &label,
                    &q,
                    &k,
                    &v,
                    &ring,
                    layers,
                    cells,
                    layer,
                    &[seq],
                    window,
                    block,
                    causal,
                    heads,
                    kv_heads,
                );
            }
        }
    }
}

#[test]
fn the_attention_serves_two_sequences_and_several_kv_heads() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(59);
    let window = 64u32;
    let block = 8u32;
    let cells = window + block;
    let layers = 2u32;
    let layer = 0u32;
    let heads = 8u32;
    let kv_heads = 2u32;
    let kv = kv_heads * DFLASH_HEAD_DIM;
    let far = 2 * cells + 9;
    let seqs = [
        DflashSeq { slot: 0, position: far, from: far - 25 },
        DflashSeq { slot: 1, position: window + 3, from: 0 },
    ];
    for causal in [false, true] {
        let q: Vec<f32> = (0..(seqs.len() as u32 * block * heads * DFLASH_HEAD_DIM) as usize)
            .map(|_| rng.unit())
            .collect();
        let k: Vec<f32> = (0..(seqs.len() as u32 * block * kv_heads * DFLASH_HEAD_DIM) as usize)
            .map(|_| rng.unit())
            .collect();
        let v: Vec<f32> = (0..(seqs.len() as u32 * block * kv_heads * DFLASH_HEAD_DIM) as usize)
            .map(|_| rng.unit())
            .collect();
        let mut ring = vec![0x7e00u16; (2 * layers * 2 * cells * kv) as usize];
        for seq in &seqs {
            let first_at = i64::from(seq.position);
            let lo = (first_at - i64::from(window) + 1).max(i64::from(seq.from)).max(0);
            for p in lo..first_at {
                fill_ring_cell(
                    &mut ring,
                    &mut rng,
                    seq.slot,
                    layers,
                    layer,
                    cells,
                    kv,
                    (p % i64::from(cells)) as u32,
                );
            }
        }
        check_attend(
            gpus,
            &format!("two sequences, causal {causal}"),
            &q,
            &k,
            &v,
            &ring,
            layers,
            cells,
            layer,
            &seqs,
            window,
            block,
            causal,
            heads,
            kv_heads,
        );
    }
}

/// `ares_dflash_before`: the larger value first, equal values by the smaller column.
fn top_before(v: f32, c: u32, bv: f32, bc: u32) -> bool {
    v > bv || (v == bv && c < bc)
}

/// The CUDA formula of `top` (`crates/cuda/kernels/dflash.cu:245-311`) on one row.
fn cpu_top_row(row: &[f32], n: u32, k: u32) -> (Vec<u32>, Vec<f32>) {
    let mut cols = Vec::with_capacity(k as usize);
    let mut vals = Vec::with_capacity(k as usize);
    let mut last_v = f32::MAX;
    let mut last_c = 0u32;
    for round in 0..k {
        let mut v = -f32::MAX;
        let mut c = u32::MAX;
        for i in 0..n {
            let x = row[i as usize];
            if round != 0 && !top_before(last_v, last_c, x, i) {
                continue;
            }
            if c == u32::MAX || top_before(x, i, v, c) {
                v = x;
                c = i;
            }
        }
        if c == u32::MAX {
            c = 0;
        }
        cols.push(c);
        vals.push(v);
        last_v = v;
        last_c = c;
    }
    (cols, vals)
}

fn read_u32(buffer: &DeviceBuffer, n: usize) -> Vec<u32> {
    read_bytes(buffer, 4 * n).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

#[test]
fn the_top_takes_the_best_columns_in_order() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(67);
    // n, rows, stride > n (the values past n are huge guards that must not be read).
    for (n, rows, stride) in
        [(17u32, 3u32, 33u32), (257, 2, 300), (700, 2, 999), (250_000, 1, 250_100)]
    {
        let mut logits: Vec<f32> =
            (0..rows as usize * stride as usize).map(|_| rng.unit()).collect();
        for row in 0..rows as usize {
            for i in n as usize..stride as usize {
                logits[row * stride as usize + i] = 1e30;
            }
        }
        if n == 700 {
            // Ties across a 256-column round and across clusters.
            logits[..n as usize].fill(-1.0);
            for i in [5usize, 260, 261, 599] {
                logits[i] = 2.0;
            }
            for i in [7usize, 256, 512] {
                logits[i] = 1.0;
            }
            for i in 0..n as usize {
                logits[stride as usize + i] = 0.0;
            }
            for i in [0usize, 255, 256, 511, 512, 699] {
                logits[stride as usize + i] = 0.5;
            }
        }
        for k in [1u32, 4, 16] {
            if k > n {
                continue;
            }
            let mut want_cols = Vec::new();
            let mut want_vals = Vec::new();
            for row in 0..rows as usize {
                let (c, v) =
                    cpu_top_row(&logits[row * stride as usize..(row + 1) * stride as usize], n, k);
                want_cols.extend(c);
                want_vals.extend(v);
            }
            for gpu in gpus {
                let logits_b = upload_f32(&gpu.device, &logits);
                let cols_b = upload(&gpu.device, &vec![0u8; 4 * want_cols.len()]);
                let vals_b = upload(&gpu.device, &vec![0u8; 4 * want_vals.len()]);
                // SAFETY: the buffers hold the shapes the launch reads and writes.
                unsafe {
                    gpu.kernels
                        .top(
                            &gpu.stream,
                            logits_b.ptr(),
                            n,
                            stride,
                            k,
                            cols_b.ptr(),
                            vals_b.ptr(),
                            rows,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let got_cols = read_u32(&cols_b, want_cols.len());
                let got_vals = read_f32(&vals_b, want_vals.len());
                assert_eq!(got_cols, want_cols, "n {n}, k {k}");
                for (at, (g, w)) in got_vals.iter().zip(&want_vals).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "n {n}, k {k}, at {at}: {g} against {w}");
                }
            }
        }
    }
    // The wrapper's refusals.
    let gpu = &gpus[0];
    let b = upload_f32(&gpu.device, &[1.0, 2.0, 3.0, 4.0]);
    for (n, k) in [(4u32, 0u32), (4, 5)] {
        // SAFETY: the wrapper refuses the shape before reading the buffers.
        let err = unsafe { gpu.kernels.top(&gpu.stream, b.ptr(), n, 4, k, b.ptr(), b.ptr(), 1) }
            .unwrap_err();
        assert!(err.to_string().contains("dflash candidates"), "{err}");
    }
}

/// What [`cpu_select`] computes: the lattice, the drafts and their shares by place, the writes
/// into the record's tokens (row, token), and the smallest gap of a walk's pick from the second
/// best of its row (a near tie would make the walk's pick a matter of rounding).
struct Selected {
    lattice: Vec<f32>,
    drafts: Vec<u32>,
    probs: Vec<f32>,
    record_writes: Vec<(usize, u32)>,
    min_gap: f32,
}

/// The CPU formula of `select` (`crates/cuda/kernels/dflash.cu:313-409`) in the same order.
#[allow(clippy::too_many_arguments)]
fn cpu_select(
    cols: &[u32],
    vals: &[f32],
    gate: &[f32],
    head_tokens: Option<&[u32]>,
    succ: &[Vec<f32>],
    pred: &[Vec<f32>],
    rank: u32,
    k: u32,
    positions: u32,
    seqs: &[DflashSelect],
) -> Selected {
    let k = k as usize;
    let positions = positions as usize;
    let stride = k + k * k;
    let mut lattice = vec![0f32; seqs.len() * positions * stride];
    let places = seqs.iter().map(|s| (s.place + s.wanted) as usize).max().unwrap_or(0);
    let mut drafts = vec![0xdead_beefu32; places];
    let mut probs = vec![-1234.0f32; places];
    let mut record_writes = Vec::new();
    let mut min_gap = f32::MAX;
    for (q, seq) in seqs.iter().enumerate() {
        let mut picked = 0usize;
        let mut prev_tokens: Vec<u32> = Vec::new();
        for j in 0..positions {
            let at = q * positions + j;
            let tokens: Vec<u32> = (0..k)
                .map(|c| {
                    let col = cols[at * k + c];
                    head_tokens.map_or(col, |h| h[col as usize])
                })
                .collect();
            let n_pred = if j == 0 { 1 } else { k };
            let mut scores = vec![0f32; k * k];
            for p in 0..k {
                for c in 0..k {
                    let mut dot = 0.0f32;
                    if p < n_pred {
                        let t = if j == 0 { seq.newest } else { prev_tokens[p] };
                        for e in 0..rank as usize {
                            dot += succ[tokens[c] as usize][e]
                                * (pred[t as usize][e] * gate[at * rank as usize + e]);
                        }
                    }
                    scores[p * k + c] = vals[at * k + c] + dot;
                }
            }
            if j == 0 {
                for p in 0..k {
                    for c in 0..k {
                        scores[p * k + c] = scores[c];
                    }
                }
            }
            let lat_at = at * stride;
            for c in 0..k {
                lattice[lat_at + c] = tokens[c] as f32;
            }
            lattice[lat_at + k..lat_at + stride].copy_from_slice(&scores);
            let row = picked * k;
            let mut best = 0usize;
            for c in 1..k {
                if scores[row + c] > scores[row + best] {
                    best = c;
                }
            }
            let mut second = -f32::MAX;
            for c in 0..k {
                if c != best {
                    second = second.max(scores[row + c]);
                }
            }
            min_gap = min_gap.min(scores[row + best] - second);
            let mut sum = 0.0f32;
            for c in 0..k {
                sum += (scores[row + c] - scores[row + best]).exp();
            }
            if (j as u32) < seq.wanted {
                let token = tokens[best];
                if seq.record_row != u32::MAX {
                    record_writes.push((seq.record_row as usize + j, token));
                }
                drafts[seq.place as usize + j] = token;
                probs[seq.place as usize + j] = 1.0 / sum;
            }
            picked = best;
            prev_tokens = tokens;
        }
    }
    Selected { lattice, drafts, probs, record_writes, min_gap }
}

/// Decodes each row of a table of `tokens` rows, `row_bytes` apart, of `ty`; returns the first
/// `rank` values of every row.
fn decode_table(
    ty: GgmlType,
    bytes: &[u8],
    row_bytes: usize,
    row_values: usize,
    tokens: usize,
    rank: usize,
) -> Vec<Vec<f32>> {
    (0..tokens)
        .map(|t| {
            let src = &bytes[t * row_bytes..(t + 1) * row_bytes];
            let mut decoded = vec![0f32; row_values];
            ares_quant::dequantize(ty, src, &mut decoded).unwrap();
            decoded.truncate(rank);
            decoded
        })
        .collect()
}

#[test]
fn the_selector_walks_the_lattice_with_every_table_type() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(71);
    let positions = 5u32;
    let vocab = 48u32;
    let head_cols = 32u32;
    let cases = [
        (GgmlType::BF16, 64u32, 4u32, false),
        (GgmlType::BF16, 256, 16, true),
        (GgmlType::Q8_0, 64, 16, true),
        (GgmlType::Q8_0, 256, 4, false),
        (GgmlType::Q4_K, 64, 4, true),
        (GgmlType::Q4_K, 256, 16, false),
        (GgmlType::IQ4_XS, 64, 16, false),
        (GgmlType::IQ4_XS, 256, 4, true),
    ];
    let seqs = [
        DflashSelect { newest: 7, record_row: 2, wanted: 3, place: 1 },
        DflashSelect { newest: 31, record_row: u32::MAX, wanted: 4, place: 7 },
    ];
    for (ty, rank, k, with_head) in cases {
        let (bv, bb) = ty.block();
        let blocks_per_row = rank.div_ceil(bv);
        let row_bytes = (blocks_per_row * bb) as usize;
        let row_values = (blocks_per_row * bv) as usize;
        let succ_bytes =
            random_blocks_of_one_size(&mut rng, ty, vocab as usize * blocks_per_row as usize);
        let pred_bytes =
            random_blocks_of_one_size(&mut rng, ty, vocab as usize * blocks_per_row as usize);
        let succ =
            decode_table(ty, &succ_bytes, row_bytes, row_values, vocab as usize, rank as usize);
        let pred =
            decode_table(ty, &pred_bytes, row_bytes, row_values, vocab as usize, rank as usize);
        let cols: Vec<u32> =
            (0..2 * positions * k).map(|_| rng.below(head_cols as u64) as u32).collect();
        let vals: Vec<f32> = (0..2 * positions * k).map(|_| rng.unit() * 3.0).collect();
        let gate: Vec<f32> = (0..2 * positions * rank).map(|_| rng.unit()).collect();
        let head_tokens: Option<Vec<u32>> = if with_head {
            Some((0..head_cols).map(|i| (i * 7 + 3) % vocab).collect())
        } else {
            None
        };
        let Selected {
            lattice: want_lattice,
            drafts: want_drafts,
            probs: want_probs,
            record_writes: writes,
            min_gap: gap,
        } = cpu_select(
            &cols,
            &vals,
            &gate,
            head_tokens.as_deref(),
            &succ,
            &pred,
            rank,
            k,
            positions,
            &seqs,
        );
        let label = format!("{ty:?}, rank {rank}, k {k}, head {with_head}");
        assert!(gap > 1e-4, "{label}: near tie {gap}");
        let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
        let mut want_record = vec![0xdead_beefu32; 16];
        for &(at, token) in &writes {
            want_record[at] = token;
        }
        for gpu in gpus {
            let cols_b = upload_u32(&gpu.device, &cols);
            let vals_b = upload_f32(&gpu.device, &vals);
            let gate_b = upload_f32(&gpu.device, &gate);
            let succ_b = upload(&gpu.device, &succ_bytes);
            let pred_b = upload(&gpu.device, &pred_bytes);
            let seqs_b = upload(&gpu.device, &seq_bytes);
            let head_b = head_tokens.as_ref().map(|h| upload_u32(&gpu.device, h));
            let selector = Selector {
                successor: succ_b.ptr(),
                predecessor: pred_b.ptr(),
                ty: ty.id(),
                row_bytes: row_bytes as u32,
                rank,
                top_k: k,
            };
            let lattice_b = upload(&gpu.device, &vec![0u8; 4 * want_lattice.len()]);
            let record_b = upload_u32(&gpu.device, &[0xdead_beefu32; 16]);
            let drafts_b = upload_u32(&gpu.device, &[0xdead_beefu32; 16]);
            let probs_b = upload_f32(&gpu.device, &[-1234.0f32; 16]);
            // SAFETY: the buffers hold the shapes the launch reads and writes.
            unsafe {
                gpu.kernels
                    .select(
                        &gpu.stream,
                        cols_b.ptr(),
                        vals_b.ptr(),
                        gate_b.ptr(),
                        head_b.as_ref().map_or(DevicePtr::NULL, |b| b.ptr()),
                        &selector,
                        positions,
                        seqs_b.ptr(),
                        lattice_b.ptr(),
                        record_b.ptr(),
                        drafts_b.ptr(),
                        probs_b.ptr(),
                        seqs.len() as u32,
                    )
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let got_lattice = read_f32(&lattice_b, want_lattice.len());
            // Per position the k token ids exactly, then the k * k scores within 1e-5 of the
            // largest score.
            let stride = (k + k * k) as usize;
            let is_token = |at: usize| at % stride < k as usize;
            let scale = want_lattice
                .iter()
                .enumerate()
                .filter(|(at, _)| !is_token(*at))
                .fold(0f32, |m, (_, v)| m.max(v.abs()))
                .max(1e-30);
            for (at, (g, w)) in got_lattice.iter().zip(&want_lattice).enumerate() {
                assert!(g.is_finite(), "{label}, lattice {at}: {g}");
                if is_token(at) {
                    assert_eq!(g.to_bits(), w.to_bits(), "{label}, lattice {at}: a token");
                    continue;
                }
                let diff = (*g - *w).abs();
                assert!(
                    diff <= 1e-5 * scale,
                    "{label}, lattice {at}: {g} against {w}, differs by {diff} (scale {scale})"
                );
            }
            let got_record = read_u32(&record_b, 16);
            assert_eq!(got_record, want_record, "{label}: record tokens");
            let got_drafts = read_u32(&drafts_b, 16);
            assert_eq!(&got_drafts[..want_drafts.len()], &want_drafts[..], "{label}: drafts");
            assert!(got_drafts[want_drafts.len()..].iter().all(|&v| v == 0xdead_beefu32));
            let got_probs = read_f32(&probs_b, 16);
            for at in 0..want_probs.len() {
                if want_probs[at] == -1234.0 {
                    assert_eq!(got_probs[at], -1234.0, "{label}, probs {at}: untouched");
                } else {
                    let (g, w) = (got_probs[at], want_probs[at]);
                    assert!(
                        (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                        "{label}, probs {at}: {g} against {w}"
                    );
                }
            }
            assert!(got_probs[want_probs.len()..].iter().all(|&v| v == -1234.0));
        }
    }
    // The wrapper's refusals.
    let gpu = &gpus[0];
    let empty = upload(&gpu.device, &[0u8; 16]);
    for (top_k, rank) in [(17u32, 256u32), (16, 257)] {
        let selector = Selector {
            successor: DevicePtr::NULL,
            predecessor: DevicePtr::NULL,
            ty: GgmlType::BF16.id(),
            row_bytes: 0,
            rank,
            top_k,
        };
        // SAFETY: the wrapper refuses the shape before reading any buffer.
        let err = unsafe {
            gpu.kernels.select(
                &gpu.stream,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                &selector,
                1,
                empty.ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                1,
            )
        }
        .unwrap_err();
        assert!(err.to_string().contains("dflash selector"), "{err}");
    }
}

/// A node of the CPU port's heap (`ares_dflash_tree_children`'s): its path's log chance, the
/// order it was made in, its parent, depth and token, and the candidate it stands for.
#[derive(Clone, Copy, Debug)]
struct HeapNode {
    logp: f32,
    seq: u32,
    parent: i32,
    depth: u32,
    token: u32,
    pred: u32,
}

/// Whether `a` comes out of the heap before `b`: the larger chance, then the older node.
fn heap_better(a: &HeapNode, b: &HeapNode) -> bool {
    a.logp > b.logp || (a.logp == b.logp && a.seq < b.seq)
}

/// The CPU port of `ares_dflash_tree_children` (`crates/cuda/kernels/dflash.cu:410-493`).
#[allow(clippy::too_many_arguments)]
fn cpu_tree_children(
    heap: &mut Vec<HeapNode>,
    order: &mut u32,
    vals: &[f32],
    lattice: &[f32],
    seq: usize,
    k: u32,
    positions: u32,
    depth: u32,
    pred: u32,
    parent: i32,
    parent_logp: f32,
) {
    if depth >= positions {
        return;
    }
    let k = k as usize;
    let stride = k + k * k;
    let at = seq * positions as usize + depth as usize;
    let row = &lattice[at * stride..(at + 1) * stride];
    let scores = &row[k..];
    let unary = &vals[at * k..(at + 1) * k];
    let mut logits = vec![0f32; k];
    let mut best = -f32::MAX;
    for c in 0..k {
        let u = unary[c];
        let s = u + 0.6f32 * (scores[pred as usize * k + c] - u);
        logits[c] = s / 1.5f32;
        best = best.max(logits[c]);
    }
    let mut sum = 0.0f32;
    for &l in &logits {
        sum += (l - best).exp();
    }
    if best.is_nan() || sum.is_nan() {
        return;
    }
    sum = sum.max(f32::MIN_POSITIVE);
    let mut used = vec![false; k];
    for _ in 0..k.min(4) {
        let mut pick = -1i32;
        let mut pbest = -1.0f32;
        for c in 0..k {
            if used[c] {
                continue;
            }
            let p = (logits[c] - best).exp() / sum;
            if p > pbest {
                pbest = p;
                pick = c as i32;
            }
        }
        if pick < 0 || pbest <= 0.0 {
            break;
        }
        used[pick as usize] = true;
        if heap.len() >= 64 {
            break;
        }
        let idx = heap.len();
        let node = HeapNode {
            logp: parent_logp + pbest.ln(),
            seq: *order,
            parent,
            depth: depth + 1,
            token: row[pick as usize] as u32,
            pred: pick as u32,
        };
        *order += 1;
        heap.push(node);
        let mut i = idx;
        while i > 0 {
            let up = (i - 1) >> 1;
            if !heap_better(&heap[i], &heap[up]) {
                break;
            }
            heap.swap(i, up);
            i = up;
        }
    }
}

/// The CPU port of `ares_dflash_tree` (`crates/cuda/kernels/dflash.cu:495-550`).
fn cpu_tree(
    vals: &[f32],
    lattice: &[f32],
    seqs: &[DflashSelect],
    k: u32,
    positions: u32,
) -> Vec<DflashTreeNode> {
    let total = seqs.iter().map(|s| (s.place + s.wanted) as usize).max().unwrap_or(0);
    let mut out = vec![DflashTreeNode { token: 0, parent: -2, depth: 0, chance: 0.0 }; total];
    for (q, seq) in seqs.iter().enumerate() {
        let mut heap = Vec::new();
        let mut order = 0u32;
        cpu_tree_children(&mut heap, &mut order, vals, lattice, q, k, positions, 0, 0, -1, 0.0);
        let mut made = 0u32;
        while !heap.is_empty() && made < seq.wanted {
            let root = heap[0];
            let last = heap.pop().unwrap();
            if !heap.is_empty() {
                heap[0] = last;
                let mut i = 0usize;
                loop {
                    let l = 2 * i + 1;
                    let r = l + 1;
                    let mut top = i;
                    if l < heap.len() && heap_better(&heap[l], &heap[top]) {
                        top = l;
                    }
                    if r < heap.len() && heap_better(&heap[r], &heap[top]) {
                        top = r;
                    }
                    if top == i {
                        break;
                    }
                    heap.swap(i, top);
                    i = top;
                }
            }
            out[(seq.place + made) as usize] = DflashTreeNode {
                token: root.token,
                parent: root.parent,
                depth: root.depth,
                chance: root.logp.exp().min(1.0),
            };
            let node_index = made as i32;
            made += 1;
            cpu_tree_children(
                &mut heap, &mut order, vals, lattice, q, k, positions, root.depth, root.pred,
                node_index, root.logp,
            );
        }
    }
    out
}

#[test]
fn the_draft_tree_grows_best_first_from_the_lattice() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(79);
    // (positions, k, wanted, place) per case; the second sequence has a later place.
    let cases = [(5u32, 4u32, 6u32, 10u32), (4, 16, 12, 4), (1, 2, 10, 3), (6, 16, 70, 0)];
    for (positions, k, wanted0, wanted1) in cases {
        let seqs = [
            DflashSelect { newest: 5, record_row: u32::MAX, wanted: wanted0, place: 2 },
            DflashSelect { newest: 9, record_row: 0, wanted: wanted1, place: 90 },
        ];
        let stride = (k + k * k) as usize;
        let mut vals = Vec::new();
        let mut lattice = Vec::new();
        for _ in 0..seqs.len() * positions as usize * k as usize {
            vals.push(rng.unit() * 3.0);
        }
        for _ in 0..seqs.len() * positions as usize {
            let mut used = std::collections::HashSet::new();
            for _ in 0..k {
                let token = loop {
                    let t = rng.below(100_000) as u32;
                    if used.insert(t) {
                        break t;
                    }
                };
                lattice.push(token as f32);
            }
            for _ in 0..k * k {
                lattice.push(rng.unit() * 3.0);
            }
            assert_eq!(lattice.len() % stride, 0);
        }
        let want = cpu_tree(&vals, &lattice, &seqs, k, positions);
        let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
        let total = want.len();
        for gpu in gpus {
            let vals_b = upload_f32(&gpu.device, &vals);
            let lattice_b = upload_f32(&gpu.device, &lattice);
            let seqs_b = upload(&gpu.device, &seq_bytes);
            let tree_b = upload(&gpu.device, &vec![0xAAu8; 16 * total]);
            // SAFETY: the buffers hold the shapes the launch reads and writes.
            unsafe {
                gpu.kernels
                    .tree(
                        &gpu.stream,
                        vals_b.ptr(),
                        lattice_b.ptr(),
                        seqs_b.ptr(),
                        k,
                        positions,
                        tree_b.ptr(),
                        seqs.len() as u32,
                    )
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let bytes = read_bytes(&tree_b, 16 * total);
            let label = format!("positions {positions}, k {k}, wanted {wanted0}/{wanted1}");
            for (seq_i, seq) in seqs.iter().enumerate() {
                let start = seq.place as usize;
                let end = start + seq.wanted as usize;
                for at in start..end {
                    let got = DflashTreeNode::from_bytes(&bytes[at * 16..(at + 1) * 16]);
                    let w = want[at];
                    assert_eq!(
                        (got.token, got.parent, got.depth),
                        (w.token, w.parent, w.depth),
                        "{label}, seq {seq_i}, place {at}: got {got:?} want {w:?}"
                    );
                    assert!(
                        (got.chance - w.chance).abs() <= 1e-5,
                        "{label}, seq {seq_i}, place {at}: chance {} against {}",
                        got.chance,
                        w.chance
                    );
                }
            }
            // The places neither sequence wrote are untouched.
            let written = |at: usize| {
                seqs.iter().any(|s| {
                    let p = at as u32;
                    p >= s.place && p < s.place + s.wanted
                })
            };
            for at in 0..total {
                if !written(at) {
                    assert!(
                        bytes[at * 16..(at + 1) * 16].iter().all(|&b| b == 0xAA),
                        "{label}: place {at} was written"
                    );
                }
            }
        }
    }
    // The wrapper's refusals.
    let gpu = &gpus[0];
    let empty = upload(&gpu.device, &[0u8; 16]);
    for k in [0u32, 17] {
        // SAFETY: the wrapper refuses the shape before reading any buffer.
        let err = unsafe {
            gpu.kernels.tree(
                &gpu.stream,
                DevicePtr::NULL,
                DevicePtr::NULL,
                empty.ptr(),
                k,
                1,
                DevicePtr::NULL,
                1,
            )
        }
        .unwrap_err();
        assert!(err.to_string().contains("dflash tree"), "{err}");
    }
}
