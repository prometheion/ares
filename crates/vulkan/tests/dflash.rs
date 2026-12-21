//! Tests of the DFlash drafter's kernels built on Vulkan (`DflashKernels`): the tap, the dynamic
//! convolution, SwiGLU and the write of the ring, each against a CPU formula in the same order.
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test dflash -- --test-threads=1
//! ```

use std::sync::OnceLock;

use ares_testing::Rng;
use ares_vulkan::{
    DFLASH_HEAD_DIM, DFLASH_MAX_BLOCK, DFLASH_MAX_RANK, DFLASH_MAX_TOP_K, Device, DeviceBuffer,
    DflashKernels, DflashSelect, DflashSeq, Ring, Selector, Stream, test_devices,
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
