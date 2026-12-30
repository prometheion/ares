//! Tests of the `qwen4exp` kernels (`kernels/q4.cu`, `src/q4.rs`) on random
//! inputs against plain f64 formulas written here; the same kernels are held to
//! `ares_model`'s reference in `crates/model/tests/qwen4exp_gpu.rs`.
//!
//! Like the other GPU tests they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test q4 -- --test-threads=1 --nocapture
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_cuda::{
    Arrival, Arrivals, AttendBuffers, AttentionKernels, AttnItem, AttnRow, AttnShape, CacheFormat,
    CacheGeometry, CommitSet, Departure, Departures, Device, DeviceBuffer, IndexNorm, IndexerShape,
    Kernels, KeyFormat, LayerKernels, ListHandOver, MixerMatrix, MixerReadShape, NgramShape, Plan,
    PrefillPath, Q4Kernels, READ_ROWS, ReadChoice, ReadWrite, RopeParams, Segment, SelectionRule,
    StepRecord, Stream,
};
use ares_quant::act;
use ares_testing::indexer::{ROUND_EDGES, best, cell_score, head_weights, long_rows, signed_rows};
use common::blocks::{TYPES, random_blocks};
use common::{Rng, gpus, rel_max};

mod common;

struct Gpu {
    device: Device,
    stream: Stream,
    q4: Q4Kernels,
    layers: LayerKernels,
    kernels: Kernels,
}

impl Gpu {
    fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            stream: Stream::new(device, 0).unwrap(),
            q4: Q4Kernels::load(device).unwrap(),
            layers: LayerKernels::load(device).unwrap(),
            kernels: Kernels::load(device).unwrap(),
        }
    }
    fn name(&self) -> String {
        self.device.info().name.clone()
    }
    fn bytes(&self, data: &[u8]) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, data.len().max(16) as u64).unwrap();
        if !data.is_empty() {
            buffer.write(0, data).unwrap();
        }
        buffer
    }
    fn floats(&self, data: &[f32]) -> DeviceBuffer {
        self.bytes(&data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn words(&self, data: &[u32]) -> DeviceBuffer {
        self.bytes(&data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }
    /// A buffer of `bytes` bytes, poisoned so that a kernel that does not write what it should
    /// is seen.
    fn empty(&self, bytes: u64) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, bytes.max(16)).unwrap();
        buffer.write(0, &vec![0xFFu8; bytes as usize]).unwrap();
        buffer
    }
    fn read_bytes(&self, buffer: &DeviceBuffer, offset: u64, n: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; n];
        buffer.read(offset, &mut bytes).unwrap();
        bytes
    }
    fn read(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.read_at(buffer, 0, n)
    }
    fn read_at(&self, buffer: &DeviceBuffer, offset: u64, n: usize) -> Vec<f32> {
        let bytes = self.read_bytes(buffer, offset, n * 4);
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
    fn read_words(&self, buffer: &DeviceBuffer, n: usize) -> Vec<u32> {
        let bytes = self.read_bytes(buffer, 0, n * 4);
        bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }
}

fn report(name: &str, value: f64) {
    eprintln!("    {name}: {value:.3e}");
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// `x / sqrt(mean(x^2) + eps) * w`.
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f64> {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
    x.iter().zip(w).map(|(&v, &w)| f64::from(v) * scale * f64::from(w)).collect()
}

fn to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

const EPS: f32 = 1e-6;

// ---------------------------------------------------------------------------
// The stream mixer.

#[test]
fn the_stream_mixer_matches_its_formulas() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x51ab_77e1_0235_9d0f);
        let mut worst = [0.0f64; 5];
        for (rows, hc, n, rank) in
            [(1usize, 4usize, 2560usize, 320usize), (5, 3, 96, 5), (40, 4, 2560, 320)]
        {
            let d = hc * n;
            let r = rng.floats(rows * d, 3.0);
            let norm = rng.floats(d, 1.5);
            let out = rng.floats(rows * n, 2.0);
            let inj = rng.floats(rows * hc, 6.0);
            let (rows32, hc32, n32) = (rows as u32, hc as u32, n as u32);

            // The write, in f64.
            let mut written = vec![0.0f64; rows * d];
            for t in 0..rows {
                for c in 0..hc {
                    let factor = 2.0 * sigmoid(f64::from(inj[t * hc + c]) / hc as f64);
                    for i in 0..n {
                        let at = t * d + c * n + i;
                        written[at] = f64::from(r[at]) + f64::from(out[t * n + i]) * factor;
                    }
                }
            }
            let norm_of = |r: &[f32]| -> Vec<f64> {
                let mut xn = Vec::with_capacity(rows * d);
                for t in 0..rows {
                    for c in 0..hc {
                        let at = t * d + c * n;
                        xn.extend(rms_norm(&r[at..at + n], &norm[c * n..(c + 1) * n], EPS));
                    }
                }
                xn
            };

            let (norm_b, out_b, inj_b) = (gpu.floats(&norm), gpu.floats(&out), gpu.floats(&inj));
            // Norm alone.
            let r_b = gpu.floats(&r);
            let xn_b = gpu.empty((rows * d * 4) as u64);
            unsafe {
                gpu.q4
                    .stream_norm(
                        &gpu.stream,
                        r_b.ptr(),
                        norm_b.ptr(),
                        xn_b.ptr(),
                        rows32,
                        hc32,
                        n32,
                        EPS,
                    )
                    .unwrap();
            }
            worst[0] = worst[0].max(rel_max(&gpu.read(&xn_b, rows * d), &norm_of(&r)));
            assert_eq!(gpu.read(&r_b, rows * d), r, "the norm does not write the residual");
            // Write alone.
            unsafe {
                gpu.q4
                    .stream_write(
                        &gpu.stream,
                        r_b.ptr(),
                        out_b.ptr(),
                        inj_b.ptr(),
                        rows32,
                        hc32,
                        n32,
                    )
                    .unwrap();
            }
            let wrote = gpu.read(&r_b, rows * d);
            worst[1] = worst[1].max(rel_max(&wrote, &written));
            // The write alone of the fused read, a block per row whatever the rows.
            let r_b = gpu.floats(&r);
            let partials = gpu.empty(16);
            let write = ReadWrite { own: Some(out_b.ptr()), inj: inj_b.ptr(), peers: None };
            unsafe {
                gpu.q4
                    .read_down(
                        &gpu.stream,
                        r_b.ptr(),
                        r_b.ptr(),
                        Some(write),
                        None,
                        partials.ptr(),
                        rows32,
                        hc32,
                        n32,
                        rank as u32,
                        EPS,
                    )
                    .unwrap();
            }
            worst[1] = worst[1].max(rel_max(&gpu.read(&r_b, rows * d), &written));
            // Write and norm in one pass give the same residual and its norm.
            let r_b = gpu.floats(&r);
            let xn_b = gpu.empty((rows * d * 4) as u64);
            unsafe {
                gpu.q4
                    .stream_write_norm(
                        &gpu.stream,
                        r_b.ptr(),
                        out_b.ptr(),
                        inj_b.ptr(),
                        norm_b.ptr(),
                        xn_b.ptr(),
                        rows32,
                        hc32,
                        n32,
                        EPS,
                    )
                    .unwrap();
            }
            assert_eq!(gpu.read(&r_b, rows * d), wrote);
            worst[2] =
                worst[2].max(rel_max(&gpu.read(&xn_b, rows * d), &norm_of(&to_f32(&written))));

            // The squash.
            let down = rng.floats(rows * rank, 8.0);
            let down_b = gpu.floats(&down);
            let lo_b = gpu.empty((rows * rank * 4) as u64);
            unsafe {
                gpu.q4
                    .squash(&gpu.stream, down_b.ptr(), lo_b.ptr(), (rows * rank) as u32, hc32)
                    .unwrap();
            }
            let want: Vec<f64> = down.iter().map(|&x| silu(f64::from(x) / hc as f64)).collect();
            worst[3] = worst[3].max(rel_max(&gpu.read(&lo_b, rows * rank), &want));

            // The gated mean, and its quantization byte for byte.
            if n % 32 == 0 {
                let xn = rng.floats(rows * d, 2.0);
                let gate = rng.floats(rows * d, 5.0);
                let (xn_b, gate_b) = (gpu.floats(&xn), gpu.floats(&gate));
                let bytes = act::Layout::of((rows * n) as u64).bytes;
                let act = gpu.empty(bytes);
                unsafe {
                    gpu.q4
                        .mix_quant(
                            &gpu.stream,
                            xn_b.ptr(),
                            gate_b.ptr(),
                            act.ptr(),
                            rows32,
                            hc32,
                            n32,
                        )
                        .unwrap();
                }
                let mut want = vec![0.0f64; rows * n];
                for t in 0..rows {
                    for i in 0..n {
                        let sum: f64 = (0..hc)
                            .map(|c| {
                                let at = t * d + c * n + i;
                                f64::from(xn[at]) * sigmoid(f64::from(gate[at]))
                            })
                            .sum();
                        want[t * n + i] = sum / hc as f64;
                    }
                }
                let m = gpu.read_at(&act, bytes - (rows * n * 4) as u64, rows * n);
                worst[4] = worst[4].max(rel_max(&m, &want));
                // The whole layout is what the quantization kernel writes for these values. It
                // takes up to 8 rows per launch, which is a limit of its interface only: here the
                // values are one row.
                if rows * n <= 8 * 2560 {
                    let m_b = gpu.floats(&m);
                    let again = gpu.empty(bytes);
                    unsafe {
                        gpu.kernels
                            .quantize_activations(
                                &gpu.stream,
                                m_b.ptr(),
                                again.ptr(),
                                (rows * n) as u32,
                                1,
                            )
                            .unwrap();
                    }
                    assert_eq!(
                        gpu.read_bytes(&act, 0, bytes as usize),
                        gpu.read_bytes(&again, 0, bytes as usize),
                        "the fused quantization differs from quantize_activations"
                    );
                }
            }
        }
        eprintln!("  {}", gpu.name());
        for (name, value) in ["norm", "write", "write+norm", "squash", "mix"].iter().zip(worst) {
            report(&format!("stream mixer {name} rel_max"), value);
            assert!(value < 2e-6, "{name}: {value}");
        }
    }
}

/// The read of a prompt's rows (`wide_read`, `wide_squash`): the residual, the normed streams and
/// the inject values are those of the formulas for every type of `inject`, with and without a
/// write, the f16 rows the bytes `prepare_prefill_activations` writes for the f32 ones, also where
/// those are not asked for, the gated mean of the f16 rows (`wide_mix`) that of the f32 ones as
/// closely as f16 allows, and the low-rank values those of the sum of the parts. A row has the
/// same bits alone and among others.
#[test]
fn the_wide_read_matches_its_formulas() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x0b7e_1516_28ae_d2a6);
        eprintln!("  {}", gpu.name());
        let f16_bytes = |n_in: usize, rows: usize| {
            Kernels::prefill_activation_bytes(PrefillPath::F16, n_in as u32, rows as u32)
        };
        // The f16 rows and their factors at `b`, without the bytes between the rows.
        let f16_rows = |b: &DeviceBuffer, n_in: usize, rows: usize| -> (Vec<u8>, Vec<u8>) {
            let bytes = gpu.read_bytes(b, 0, f16_bytes(n_in, rows) as usize);
            let factors_at = bytes.len() - 4 * rows;
            let pitch = factors_at / rows;
            let values = (0..rows).flat_map(|t| bytes[t * pitch..][..2 * n_in].to_vec()).collect();
            (values, bytes[factors_at..].to_vec())
        };
        let converted = |x: &DeviceBuffer, n_in: usize, rows: usize| {
            let out = gpu.empty(f16_bytes(n_in, rows));
            unsafe {
                gpu.kernels
                    .prepare_prefill_activations(
                        &gpu.stream,
                        PrefillPath::F16,
                        x.ptr(),
                        out.ptr(),
                        n_in as u32,
                        rows as u32,
                    )
                    .unwrap();
            }
            f16_rows(&out, n_in, rows)
        };
        let types = TYPES.into_iter().map(Some).chain([None]);
        for (k, inject_ty) in types.enumerate() {
            // The streams of the 35B, of Flash-Next where a row is whole blocks, and small ones.
            let (hc, n) = [(4usize, 2048usize), (4, 2560), (3, 256)][k % 3];
            let (d, rows, with_write) = (hc * n, 11usize, k % 2 == 0);
            let r = rng.floats(rows * d, 3.0);
            let norm = rng.floats(d, 1.5);
            let out = rng.floats(rows * n, 2.0);
            let inj = rng.floats(rows * hc, 6.0);
            let gate = rng.floats(rows * d, 5.0);
            let ty = inject_ty.unwrap_or(GgmlType::F32);
            let inject = random_blocks(&mut rng, ty, hc * d / ty.block_values() as usize);
            let mut weights = vec![0f32; hc * d];
            ares_quant::dequantize(ty, &inject, &mut weights).unwrap();
            let (norm_b, out_b, inj_b) = (gpu.floats(&norm), gpu.floats(&out), gpu.floats(&inj));
            let inject_b = gpu.bytes(&inject);
            // What a read of the first `rows` rows that does not give the f32 rows leaves: the
            // residual, the f16 rows and their factors, and the inject values.
            let without = |rows: usize| {
                let r_b = gpu.floats(&r[..rows * d]);
                let x16 = gpu.empty(f16_bytes(d, rows));
                let inj_out = gpu.empty((rows * hc * 4) as u64);
                let matrix = MixerMatrix { ptr: inject_b.ptr(), ty };
                unsafe {
                    gpu.q4
                        .wide_read(
                            &gpu.stream,
                            r_b.ptr(),
                            with_write.then_some((out_b.ptr(), inj_b.ptr())),
                            (norm_b.ptr(), None, x16.ptr()),
                            inject_ty.map(|_| (matrix, inj_out.ptr())),
                            rows as u32,
                            (hc as u32, n as u32),
                            EPS,
                        )
                        .unwrap();
                }
                let (written, injected) = (gpu.read(&r_b, rows * d), gpu.read(&inj_out, rows * hc));
                (written, f16_rows(&x16, d, rows), injected)
            };
            let run = |rows: usize| {
                let r_b = gpu.floats(&r[..rows * d]);
                let xn = gpu.empty((rows * d * 4) as u64);
                let x16 = gpu.empty(f16_bytes(d, rows));
                let inj_out = gpu.empty((rows * hc * 4) as u64);
                let matrix = MixerMatrix { ptr: inject_b.ptr(), ty };
                unsafe {
                    gpu.q4
                        .wide_read(
                            &gpu.stream,
                            r_b.ptr(),
                            with_write.then_some((out_b.ptr(), inj_b.ptr())),
                            (norm_b.ptr(), Some(xn.ptr()), x16.ptr()),
                            inject_ty.map(|_| (matrix, inj_out.ptr())),
                            rows as u32,
                            (hc as u32, n as u32),
                            EPS,
                        )
                        .unwrap();
                }
                let written = gpu.read(&r_b, rows * d);
                let normed = gpu.read(&xn, rows * d);
                assert!(
                    f16_rows(&x16, d, rows) == converted(&xn, d, rows),
                    "{inject_ty:?}: the f16 rows"
                );
                let (again, alone) = (gpu.floats(&written), gpu.empty(f16_bytes(d, rows)));
                let gate_b = gpu.floats(&gate[..rows * d]);
                let bytes = act::Layout::of((rows * n) as u64).bytes;
                let (exact, mixed) = (gpu.empty(bytes), gpu.empty(bytes));
                let (r32, h32, n32) = (rows as u32, hc as u32, n as u32);
                unsafe {
                    let norm = (norm_b.ptr(), None, alone.ptr());
                    let (q4, s) = (&gpu.q4, &gpu.stream);
                    q4.wide_read(s, again.ptr(), None, norm, None, r32, (h32, n32), EPS).unwrap();
                    q4.mix_quant(s, xn.ptr(), gate_b.ptr(), exact.ptr(), r32, h32, n32).unwrap();
                    q4.wide_mix(s, alone.ptr(), gate_b.ptr(), mixed.ptr(), r32, h32, n32).unwrap();
                }
                let values_at = act::Layout::of((rows * n) as u64).values_at;
                let of = |b: &DeviceBuffer| gpu.read_at(b, values_at, rows * n);
                let want: Vec<f64> = of(&exact).into_iter().map(f64::from).collect();
                let worst = rel_max(&of(&mixed), &want);
                assert!(worst < 5e-4, "{inject_ty:?}: the mean of the f16 rows {worst}");
                (written, normed, gpu.read(&inj_out, rows * hc))
            };
            let (written, normed, injected) = run(rows);
            let mut want_r: Vec<f64> = r.iter().map(|v| f64::from(*v)).collect();
            if with_write {
                for (at, v) in want_r.iter_mut().enumerate() {
                    let (t, c, i) = (at / d, at % d / n, at % n);
                    let factor = 2.0 * sigmoid(f64::from(inj[t * hc + c]) / hc as f64);
                    *v += f64::from(out[t * n + i]) * factor;
                }
            }
            let want_r32 = to_f32(&want_r);
            let want_xn: Vec<f64> = (0..rows * hc)
                .flat_map(|j| rms_norm(&want_r32[j * n..][..n], &norm[j % hc * n..][..n], EPS))
                .collect();
            let worst = rel_max(&written, &want_r).max(rel_max(&normed, &want_xn));
            assert!(worst < 2e-6, "{inject_ty:?}: write and norm {worst}");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let (r1, x1, i1) = run(1);
            assert_eq!(bits(&r1), bits(&written[..d]), "{inject_ty:?}: row 0 alone");
            assert_eq!(bits(&x1), bits(&normed[..d]), "{inject_ty:?}: row 0 alone");
            let (held_r, (held_x, held_f), held_i) = without(rows);
            assert_eq!(bits(&held_r), bits(&written), "{inject_ty:?}: the write");
            let factors = held_f.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
            let factors: Vec<f32> = factors.collect();
            let f16_values = held_x
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
                .map(|(i, b)| ares_quant::f16_to_f32(u16::from_le_bytes(*b)) * factors[i / d]);
            let worst = rel_max(&f16_values.collect::<Vec<f32>>(), &want_xn);
            assert!(worst < 5e-4, "{inject_ty:?}: the f16 rows without the f32 ones {worst}");
            let (one_r, (one_x, one_f), one_i) = without(1);
            assert_eq!(bits(&one_r), bits(&held_r[..d]), "{inject_ty:?}: row 0 alone, held");
            assert!(one_x == held_x[..2 * d] && one_f == held_f[..4], "{inject_ty:?}: row 0, held");
            if inject_ty.is_none() {
                continue;
            }
            assert_eq!(bits(&i1), bits(&injected[..hc]), "{inject_ty:?}: row 0 alone");
            assert_eq!(bits(&one_i), bits(&held_i[..hc]), "{inject_ty:?}: row 0 alone, held");
            let want: Vec<f64> = (0..rows * hc)
                .map(|j| {
                    let (x, w) = (&want_xn[j / hc * d..][..d], &weights[j % hc * d..][..d]);
                    x.iter().zip(w).map(|(x, w)| x * f64::from(*w)).sum()
                })
                .collect();
            let worst = rel_max(&injected, &want);
            report(&format!("wide read, inject {ty} rel_max"), worst);
            // As the fused read's sums over as many values.
            assert!(worst < 2e-4, "{ty}: {worst}");
            let worst = rel_max(&held_i, &want);
            assert!(worst < 2e-4, "{ty}, held: {worst}");
        }
        for (rows, rank, pieces, hc) in
            [(9usize, 256usize, 8usize, 4usize), (3, 320, 1, 3), (2, 1024, 16, 4), (5, 32, 17, 2)]
        {
            let parts = rng.floats(pieces * rows * rank, 3.0);
            let parts_b = gpu.floats(&parts);
            let lo = gpu.empty((rows * rank * 4) as u64);
            let lo16 = gpu.empty(f16_bytes(rank, rows));
            unsafe {
                gpu.q4
                    .wide_squash(
                        &gpu.stream,
                        (parts_b.ptr(), pieces as u32),
                        lo.ptr(),
                        lo16.ptr(),
                        rows as u32,
                        rank as u32,
                        hc as u32,
                    )
                    .unwrap();
            }
            let want: Vec<f64> = (0..rows * rank)
                .map(|i| {
                    let part = |p: usize| f64::from(parts[p * rows * rank + i]);
                    silu((0..pieces).map(part).sum::<f64>() / hc as f64)
                })
                .collect();
            let worst = rel_max(&gpu.read(&lo, rows * rank), &want);
            assert!(worst < 2e-6, "wide squash: {worst}");
            assert!(
                f16_rows(&lo16, rank, rows) == converted(&lo, rank, rows),
                "wide squash: the f16 rows"
            );
        }
    }
}

/// The product of `up` with the gated mean (`wide_up_mix`), for every type it takes and from 1 to
/// 1 024 rows: the mean is that of the formula, no further from it than the product and the mean
/// by kernels of their own, its codes and scales are the quantization of its values, and a row
/// has the same bits whatever rows a launch has beside it.
#[test]
fn the_up_product_with_the_mean_matches_its_formula() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x2f1c_9d3e_77a4_0b65);
        eprintln!("  {}", gpu.name());
        let (path, q4, s) = (PrefillPath::F16, &gpu.q4, &gpu.stream);
        let f16_of = |x: &[f32], n_in: usize| {
            let rows = x.len() / n_in;
            let bytes = Kernels::prefill_activation_bytes(path, n_in as u32, rows as u32);
            let (from, to) = (gpu.floats(x), gpu.empty(bytes));
            let (n32, r32) = (n_in as u32, rows as u32);
            unsafe {
                gpu.kernels
                    .prepare_prefill_activations(s, path, from.ptr(), to.ptr(), n32, r32)
                    .unwrap();
            }
            s.synchronize().unwrap();
            to
        };
        let mut types = 0;
        for (k, ty) in TYPES.into_iter().enumerate() {
            // Four streams, three, and a rank that is no multiple of 64 where the type has one.
            let (hc, n, rank) = [(4usize, 256usize, 256usize), (3, 320, 256), (4, 96, 288)][k % 3];
            let rank = if rank % ty.block_values().max(32) as usize == 0 { rank } else { 256 };
            let sizes = (hc as u32, n as u32, rank as u32);
            if !q4.mixes_in_up(ty, sizes) {
                // NVFP4's matrices have a factor; AMD's cards have none of these kernels.
                assert!(ty == GgmlType::NVFP4 || device.info().gfx.is_some(), "{ty}");
                continue;
            }
            types += 1;
            let d = hc * n;
            let up = random_blocks(&mut rng, ty, d * rank / ty.block_values() as usize);
            let mut weights = vec![0f32; d * rank];
            ares_quant::dequantize(ty, &up, &mut weights).unwrap();
            let up_b = gpu.bytes(&up);
            let most = if k % 3 == 0 { 1024usize } else { 300 };
            // Rows of very different sizes, and gates of a few units whatever the type's scale.
            let square = weights.iter().map(|w| w * w).sum::<f32>() / weights.len() as f32;
            let mut lo = rng.floats(most * rank, 3.0 / (square * rank as f32).sqrt());
            let mut xn = rng.floats(most * d, 3.0);
            for t in 0..most {
                let by = [1.0f32, 1e-3, 40.0][t % 3];
                lo[t * rank..][..rank].iter_mut().for_each(|v| *v *= by.min(2.0));
                xn[t * d..][..d].iter_mut().for_each(|v| *v *= by);
            }
            // And one whose gates are hundreds, where a sigmoid is 0 or 1.
            let far = most - 2;
            lo[far * rank..][..rank].iter_mut().for_each(|v| *v *= 300.0);
            // The codes, the (scale, scale * sum) pairs and the values of rows `from..to`.
            let parts = |act: &DeviceBuffer, rows: usize| {
                let at = act::Layout::of((rows * n) as u64);
                let codes = gpu.read_bytes(act, 0, rows * n);
                let pairs = gpu.read_at(act, at.pairs_at, rows * n / 32 * 2);
                (codes, pairs, gpu.read_at(act, at.values_at, rows * n))
            };
            let run = |from: usize, to: usize| {
                let rows = to - from;
                let lo16 = f16_of(&lo[from * rank..to * rank], rank);
                let x16 = f16_of(&xn[from * d..to * d], d);
                // A row's worth of a pattern behind the last section, which no launch may touch.
                let (bytes, guard) = (act::Layout::of((rows * n) as u64).bytes as usize, n * 4);
                let act = gpu.bytes(&vec![0xa5u8; bytes + guard]);
                let matrix = MixerMatrix { ptr: up_b.ptr(), ty };
                unsafe {
                    let inputs = (lo16.ptr(), x16.ptr());
                    q4.wide_up_mix(s, inputs, matrix, act.ptr(), rows as u32, sizes).unwrap();
                }
                let behind = gpu.read_bytes(&act, bytes as u64, guard);
                assert!(behind.iter().all(|b| *b == 0xa5), "{ty}: written past {rows} rows");
                parts(&act, rows)
            };
            let (codes, pairs, values) = run(0, most);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let cuts =
                [(0, 1), (1, 34), (34, 162), (162, 163), (163, most), (0, 9), (0, 64), (65, 129)];
            for (from, to) in cuts {
                let (c, p, v) = run(from, to);
                assert!(c == codes[from * n..to * n], "{ty}: the codes of rows {from}..{to}");
                let of = n / 32 * 2;
                assert_eq!(bits(&p), bits(&pairs[from * of..to * of]), "{ty}: {from}..{to}");
                assert_eq!(bits(&v), bits(&values[from * n..to * n]), "{ty}: {from}..{to}");
            }
            // The kernels of their own.
            let (r32, d32, n32, k32) = (most as u32, d as u32, n as u32, rank as u32);
            let (lo16, x16) = (f16_of(&lo, rank), f16_of(&xn, d));
            let gate = gpu.empty((most * d * 4) as u64);
            let act = gpu.empty(act::Layout::of((most * n) as u64).bytes);
            unsafe {
                gpu.kernels
                    .matmul(s, ty, path, up_b.ptr(), lo16.ptr(), gate.ptr(), k32, d32, r32)
                    .unwrap();
                q4.wide_mix(s, x16.ptr(), gate.ptr(), act.ptr(), r32, hc as u32, n32).unwrap();
            }
            let apart = parts(&act, most).2;
            let mut worst = [0.0f64; 2];
            for t in [0, 1, 2, 127, 128, 170, most - 1] {
                let want: Vec<f64> = (0..n)
                    .map(|i| {
                        let of = |c: usize| {
                            let w = &weights[(c * n + i) * rank..][..rank];
                            let l = &lo[t * rank..][..rank];
                            let gate: f64 =
                                w.iter().zip(l).map(|(w, l)| f64::from(*w) * f64::from(*l)).sum();
                            f64::from(xn[t * d + c * n + i]) * sigmoid(gate)
                        };
                        (0..hc).map(of).sum::<f64>() / hc as f64
                    })
                    .collect();
                worst[0] = worst[0].max(rel_max(&values[t * n..][..n], &want));
                worst[1] = worst[1].max(rel_max(&apart[t * n..][..n], &want));
            }
            let of_far = |v: &[f32]| v[far * n..][..n].to_vec();
            let want: Vec<f64> = of_far(&apart).into_iter().map(f64::from).collect();
            let off = rel_max(&of_far(&values), &want);
            assert!(off < 1e-6, "{ty}: a row of far gates {off}");
            report(&format!("up with the mean, {ty} rel_max"), worst[0]);
            assert!(worst[0] <= worst[1] * 1.01 + 1e-7, "{ty}: {worst:?} (itself, apart)");
            assert!(worst[0] < 5e-3, "{ty}: {worst:?}");
            for (g, v) in values.as_chunks::<32>().0.iter().enumerate() {
                let (scale, sum) = (pairs[2 * g], pairs[2 * g + 1]);
                let peak = v.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert_eq!(scale.to_bits(), (peak / 127.0).to_bits(), "{ty}: scale {g}");
                let codes = &codes[g * 32..][..32];
                let of_codes: i32 = codes.iter().map(|c| i32::from(*c as i8)).sum();
                assert_eq!(sum.to_bits(), (scale * of_codes as f32).to_bits(), "{ty}: sum {g}");
                for (c, v) in codes.iter().zip(v) {
                    let off = (f32::from(*c as i8) * scale - v).abs();
                    assert!(off <= 0.5001 * scale, "{ty}: code {} of {v}, scale {scale}", *c as i8);
                }
            }
        }
        assert!(types >= 20 || device.info().gfx.is_some(), "{types} types");
    }
}

/// Gates so far below zero that a group's largest value is beneath what f32 can divide by: the
/// group's codes and sum are zeros, and nothing of the row is NaN.
#[test]
fn the_up_product_with_the_mean_stays_finite_under_closed_gates() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let (path, q4, s) = (PrefillPath::F16, &gpu.q4, &gpu.stream);
        let (hc, n, rank) = (4usize, 256usize, 256usize);
        let (d, sizes) = (hc * n, (hc as u32, n as u32, rank as u32));
        if !q4.mixes_in_up(GgmlType::BF16, sizes) {
            assert!(device.info().gfx.is_some());
            continue;
        }
        // Every weight is 1, so a row's gates are all the sum of its low-rank values.
        let up = gpu.bytes(&[0x80u8, 0x3f].repeat(d * rank));
        let gates = [-60.0f32, -80.0, -82.0, -83.0, -84.0, -85.0, -86.0, -87.0, -88.0, -100.0];
        let rows = gates.len();
        let lo: Vec<f32> =
            gates.iter().flat_map(|g| std::iter::repeat_n(g / rank as f32, rank)).collect();
        let x: Vec<f32> = (0..rows * d).map(|i| [0.0f32, 1.0, -0.5, 0.25][i % 4]).collect();
        let f16_of = |x: &[f32], width: usize| {
            let (w32, r32) = (width as u32, rows as u32);
            let to = gpu.empty(Kernels::prefill_activation_bytes(path, w32, r32));
            let from = gpu.floats(x);
            unsafe {
                gpu.kernels
                    .prepare_prefill_activations(s, path, from.ptr(), to.ptr(), w32, r32)
                    .unwrap();
            }
            s.synchronize().unwrap();
            to
        };
        let (lo16, x16) = (f16_of(&lo, rank), f16_of(&x, d));
        let at = act::Layout::of((rows * n) as u64);
        let act = gpu.empty(at.bytes);
        let matrix = MixerMatrix { ptr: up.ptr(), ty: GgmlType::BF16 };
        unsafe {
            let inputs = (lo16.ptr(), x16.ptr());
            q4.wide_up_mix(s, inputs, matrix, act.ptr(), rows as u32, sizes).unwrap();
        }
        let values = gpu.read_at(&act, at.values_at, rows * n);
        let pairs = gpu.read_at(&act, at.pairs_at, rows * n / 32 * 2);
        for (t, gate) in gates.iter().enumerate() {
            let of = |v: &[f32], width: usize| v[t * width..][..width].to_vec();
            let (v, p) = (of(&values, n), of(&pairs, n / 32 * 2));
            assert!(v.iter().chain(&p).all(|v| v.is_finite()), "gates of {gate}: {:?}", &p[..2]);
        }
        assert!(values[..n].iter().any(|v| *v != 0.0), "gates of -60 leave values");
    }
}

/// The whole read of a prompt's rows, launch after launch as `Mixer::wide_read` runs them, from 1 to
/// 1 024 rows: a row leaves the same residual, inject values and mixed input, bit for bit, whatever
/// rows its launches have beside it.
#[test]
fn a_prompts_read_gives_a_row_the_same_bits_in_any_cut() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let (path, q4, s) = (PrefillPath::F16, &gpu.q4, &gpu.stream);
        let mut rng = Rng(0x7d12_40f5_c3b9_6e81);
        // Pieces of `down`: two and one; the second has streams of a width of its own.
        for (ty, hc, n, rank) in
            [(GgmlType::Q8_0, 4usize, 512usize, 256usize), (GgmlType::BF16, 3, 160, 96)]
        {
            let (d, most) = (hc * n, 1024usize);
            let sizes = (hc as u32, n as u32, rank as u32);
            if !q4.mixes_in_up(ty, sizes) {
                assert!(device.info().gfx.is_some(), "{ty}");
                continue;
            }
            let mut matrix = |rows: usize, width: usize| {
                random_blocks(&mut rng, ty, rows * width / ty.block_values() as usize)
            };
            let [down, up, inject] =
                [matrix(rank, d), matrix(d, rank), matrix(hc, d)].map(|m| gpu.bytes(&m));
            let of = |b: &DeviceBuffer| MixerMatrix { ptr: b.ptr(), ty };
            let norm = gpu.floats(&rng.floats(d, 1.5));
            let (r, out) = (rng.floats(most * d, 3.0), rng.floats(most * n, 2.0));
            let inj = rng.floats(most * hc, 6.0);
            let run = |from: usize, to: usize| {
                let rows = to - from;
                let (r32, d32) = (rows as u32, d as u32);
                let f16 =
                    |width: u32| gpu.empty(Kernels::prefill_activation_bytes(path, width, r32));
                let r_b = gpu.floats(&r[from * d..to * d]);
                let (out_b, inj_b) =
                    (gpu.floats(&out[from * n..to * n]), gpu.floats(&inj[from * hc..to * hc]));
                let (x16, lo16) = (f16(d32), f16(sizes.2));
                let lo = gpu.empty((rows * rank * 4) as u64);
                let pieces = Kernels::product_pieces(d32, sizes.2);
                let parts = gpu.empty(u64::from(pieces) * (rows * rank * 4) as u64);
                let act = gpu.empty(act::Layout::of((rows * n) as u64).bytes);
                unsafe {
                    let write = Some((out_b.ptr(), inj_b.ptr()));
                    let to = (norm.ptr(), None, x16.ptr());
                    let product = Some((of(&inject), inj_b.ptr()));
                    q4.wide_read(s, r_b.ptr(), write, to, product, r32, (sizes.0, sizes.1), EPS)
                        .unwrap();
                    gpu.kernels
                        .matmul_parts(
                            s,
                            ty,
                            path,
                            down.ptr(),
                            x16.ptr(),
                            parts.ptr(),
                            d32,
                            sizes.2,
                            r32,
                        )
                        .unwrap();
                    q4.wide_squash(
                        s,
                        (parts.ptr(), pieces),
                        lo.ptr(),
                        lo16.ptr(),
                        r32,
                        sizes.2,
                        sizes.0,
                    )
                    .unwrap();
                    q4.wide_up_mix(s, (lo16.ptr(), x16.ptr()), of(&up), act.ptr(), r32, sizes)
                        .unwrap();
                }
                let at = act::Layout::of((rows * n) as u64);
                [
                    (gpu.read_bytes(&r_b, 0, rows * d * 4), d * 4),
                    (gpu.read_bytes(&inj_b, 0, rows * hc * 4), hc * 4),
                    (gpu.read_bytes(&act, 0, rows * n), n),
                    (gpu.read_bytes(&act, at.pairs_at, rows * n / 4), n / 4),
                    (gpu.read_bytes(&act, at.values_at, rows * n * 4), n * 4),
                ]
            };
            let whole = run(0, most);
            assert!(
                whole[4].0.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes(*b).is_finite())
            );
            for (from, to) in [
                (0, 1),
                (1, 10),
                (10, 74),
                (75, 204),
                (204, 717),
                (717, most),
                (1023, most),
                (65, 129),
            ] {
                for (k, ((cut, width), (all, _))) in run(from, to).iter().zip(&whole).enumerate() {
                    assert!(
                        *cut == all[from * width..to * width],
                        "{ty}: part {k} of rows {from}..{to}"
                    );
                }
            }
        }
    }
}

/// The f64 reference of a fused read of `rows` rows (no write in front): the mixed input
/// `m` (`rows * n`) and the inject values (`rows * hc`), from the residual `r`, the norm
/// weights and the decoded matrices (`down`: `rank` rows of `hc * n`, `inject`: `hc` rows of
/// `hc * n`, `up`: `hc * n` rows of `rank`).
#[allow(clippy::too_many_arguments)]
fn read_reference(
    r: &[f32],
    norm: &[f32],
    down: &[f32],
    inject: &[f32],
    up: &[f32],
    (rows, hc, n, rank): (usize, usize, usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let d = hc * n;
    let (mut m, mut inj) = (Vec::with_capacity(rows * n), Vec::with_capacity(rows * hc));
    for t in 0..rows {
        let xn: Vec<f64> = (0..hc)
            .flat_map(|c| rms_norm(&r[t * d + c * n..][..n], &norm[c * n..][..n], EPS))
            .collect();
        let dot =
            |row: &[f32]| -> f64 { row.iter().zip(&xn).map(|(w, x)| f64::from(*w) * x).sum() };
        let lo: Vec<f64> = (0..rank).map(|j| silu(dot(&down[j * d..][..d]) / hc as f64)).collect();
        inj.extend((0..hc).map(|k| dot(&inject[k * d..][..d])));
        for i in 0..n {
            let mut sum = 0.0;
            for c in 0..hc {
                let row = &up[(c * n + i) * rank..][..rank];
                let gate: f64 = row.iter().zip(&lo).map(|(w, l)| f64::from(*w) * l).sum();
                sum += xn[c * n + i] * sigmoid(gate);
            }
            m.push(sum / hc as f64);
        }
    }
    (m, inj)
}

/// A fused read (`read_down`, then `read_up`, no write in front) of `rows` rows of the residual
/// `r` normed by `norm`, with the matrices `down`, `inject` and `up` each in its own type: the
/// mixed input (`rows * n`) and the inject values (`rows * hc`).
fn fused_read(
    gpu: &Gpu,
    (r, norm): (&DeviceBuffer, &DeviceBuffer),
    [(down_ty, down), (inject_ty, inject), (up_ty, up)]: [(GgmlType, &[u8]); 3],
    (rows, hc, n, rank): (usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let d = hc * n;
    let act_bytes = act::Layout::of((rows * n) as u64).bytes;
    let (down_b, inject_b, up_b) = (gpu.bytes(down), gpu.bytes(inject), gpu.bytes(up));
    let xn = gpu.empty((rows * d * 4) as u64);
    let partials = gpu.empty(Q4Kernels::read_partials(rows as u32, hc as u32, rank as u32) * 4);
    let act = gpu.empty(act_bytes);
    let inj = gpu.empty((rows * hc * 4) as u64);
    let matrix = |b: &DeviceBuffer, ty: GgmlType| MixerMatrix { ptr: b.ptr(), ty };
    unsafe {
        gpu.q4
            .read_down(
                &gpu.stream,
                r.ptr(),
                r.ptr(),
                None,
                Some((
                    norm.ptr(),
                    xn.ptr(),
                    matrix(&down_b, down_ty),
                    Some(matrix(&inject_b, inject_ty)),
                )),
                partials.ptr(),
                rows as u32,
                hc as u32,
                n as u32,
                rank as u32,
                EPS,
            )
            .unwrap();
        gpu.q4
            .read_up(
                &gpu.stream,
                xn.ptr(),
                partials.ptr(),
                matrix(&up_b, up_ty),
                act.ptr(),
                Some(inj.ptr()),
                None,
                rows as u32,
                hc as u32,
                n as u32,
                rank as u32,
            )
            .unwrap();
    }
    let m = gpu.read_at(&act, act_bytes - (rows * n * 4) as u64, rows * n);
    (m, gpu.read(&inj, rows * hc))
}

/// The exchange of a mixer with any number of workers, on one device (each peer's memory
/// stands in for another device's): the write in front of a read adds every peer's partial
/// output to its own, in the order of the peers, after their flags, in the write alone and in
/// the fused read alike, and reads no region past the peers it is told; the fused read writes
/// the mixed input into every peer's memory with its flags; the route split gives each peer
/// the groups of the experts it owns, with their pairs counted anew and no slot.
#[test]
fn the_exchange_takes_any_number_of_peers() {
    let Some(gpus) = gpus() else { return };
    let gpu = Gpu::new(&gpus[0]);
    let mut rng = Rng(0x9e37);
    let (rows, hc, n, rank) = (3usize, 4usize, 256usize, 64usize);
    let d = hc * n;
    let token = 77u32;
    let (r, own, inj, norm) = (
        rng.floats(rows * d, 3.0),
        rng.floats(rows * n, 2.0),
        rng.floats(rows * hc, 6.0),
        rng.floats(d, 1.5),
    );
    // Three regions of an exchange buffer, each its flags (rounded to 64 bytes) and a partial
    // output, as a mixer of three workers has them.
    let flag_bytes = 64usize;
    let stride = flag_bytes + rows * n * 4;
    let partials: Vec<Vec<f32>> = (0..3).map(|_| rng.floats(rows * n, 2.0)).collect();
    let mut exchange = vec![0u8; 3 * stride];
    for (k, p) in partials.iter().enumerate() {
        for row in 0..rows {
            exchange[k * stride + row * 4..][..4].copy_from_slice(&token.to_le_bytes());
        }
        for (i, v) in p.iter().enumerate() {
            exchange[k * stride + flag_bytes + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let exchange_b = gpu.bytes(&exchange);
    let (own_b, inj_b, norm_b) = (gpu.floats(&own), gpu.floats(&inj), gpu.floats(&norm));
    let arrivals = |count: u32| Arrivals {
        first: Arrival {
            data: exchange_b.ptr().offset(flag_bytes as u64),
            flags: exchange_b.ptr(),
            token,
        },
        count,
        stride: stride as u64,
    };
    let write = |count: u32| ReadWrite {
        own: Some(own_b.ptr()),
        inj: inj_b.ptr(),
        peers: Some(arrivals(count)),
    };
    let expected = |count: usize| {
        let mut out: Vec<f64> = r.iter().map(|v| f64::from(*v)).collect();
        for row in 0..rows {
            for c in 0..hc {
                let factor = 2.0 * sigmoid(f64::from(inj[row * hc + c]) / hc as f64);
                for i in 0..n {
                    let sum: f64 = f64::from(own[row * n + i])
                        + partials[..count].iter().map(|p| f64::from(p[row * n + i])).sum::<f64>();
                    out[(row * hc + c) * n + i] =
                        f64::from(r[(row * hc + c) * n + i]) + sum * factor;
                }
            }
        }
        out
    };
    let scratch = gpu.empty(Q4Kernels::read_partials(rows as u32, hc as u32, rank as u32) * 4);
    let write_alone = |count: u32| {
        let r_b = gpu.floats(&r);
        unsafe {
            gpu.q4
                .read_down(
                    &gpu.stream,
                    r_b.ptr(),
                    r_b.ptr(),
                    Some(write(count)),
                    None,
                    scratch.ptr(),
                    rows as u32,
                    hc as u32,
                    n as u32,
                    rank as u32,
                    EPS,
                )
                .unwrap();
        }
        gpu.read(&r_b, rows * d)
    };
    let down = random_blocks(&mut rng, GgmlType::F32, rank * d);
    let inject = random_blocks(&mut rng, GgmlType::F32, hc * d);
    let (down_b, inject_b) = (gpu.bytes(&down), gpu.bytes(&inject));
    let xn = gpu.empty((rows * d * 4) as u64);
    let fused_write = |count: u32| {
        let (src, dst) = (gpu.floats(&r), gpu.empty((rows * d * 4) as u64));
        let matrix = |b: &DeviceBuffer| MixerMatrix { ptr: b.ptr(), ty: GgmlType::F32 };
        unsafe {
            gpu.q4
                .read_down(
                    &gpu.stream,
                    src.ptr(),
                    dst.ptr(),
                    Some(write(count)),
                    Some((norm_b.ptr(), xn.ptr(), matrix(&down_b), Some(matrix(&inject_b)))),
                    scratch.ptr(),
                    rows as u32,
                    hc as u32,
                    n as u32,
                    rank as u32,
                    EPS,
                )
                .unwrap();
        }
        gpu.read(&dst, rows * d)
    };
    for count in [1u32, 2, 3] {
        let alone = write_alone(count);
        let worst = rel_max(&alone, &expected(count as usize));
        report(&format!("write with {count} peer(s)"), worst);
        assert!(worst < 1e-5, "{count} peers: {worst}");
        assert_eq!(
            fused_write(count),
            alone,
            "{count} peers: the fused read writes as the write alone"
        );
    }
    // A region past the peers is not read: poisoned, the write of two peers is the same.
    let two = write_alone(2);
    exchange_b.write(2 * stride as u64 + flag_bytes as u64, &vec![0xFFu8; rows * n * 4]).unwrap();
    assert_eq!(write_alone(2), two);

    // The mixed input goes to every peer, with its flags.
    let up = random_blocks(&mut rng, GgmlType::F32, d * rank);
    let up_b = gpu.bytes(&up);
    let act_bytes = act::Layout::of((rows * n) as u64).bytes;
    let n_flags = Q4Kernels::read_flags(rows as u32, n as u32) as usize;
    let act = gpu.empty(act_bytes);
    let to: Vec<(DeviceBuffer, DeviceBuffer)> =
        (0..3).map(|_| (gpu.empty(act_bytes), gpu.words(&vec![0; n_flags]))).collect();
    let list: Vec<u8> = to
        .iter()
        .flat_map(|(data, flags)| {
            Departures::entry(&Departure { data: data.ptr(), flags: flags.ptr(), token: 0 })
        })
        .collect();
    let list_b = gpu.bytes(&list);
    unsafe {
        gpu.q4
            .read_up(
                &gpu.stream,
                xn.ptr(),
                scratch.ptr(),
                MixerMatrix { ptr: up_b.ptr(), ty: GgmlType::F32 },
                act.ptr(),
                None,
                Some(Departures { list: list_b.ptr(), count: 3, token }),
                rows as u32,
                hc as u32,
                n as u32,
                rank as u32,
            )
            .unwrap();
    }
    let mine = gpu.read_bytes(&act, 0, act_bytes as usize);
    for (k, (data, flags)) in to.iter().enumerate() {
        assert_eq!(gpu.read_bytes(data, 0, act_bytes as usize), mine, "peer {k}'s mixed input");
        assert!(gpu.read_words(flags, n_flags).iter().all(|f| *f == token), "peer {k}'s flags");
    }

    // The route split: experts 0..6 owned by this device (0) and peers 0 and 1 (1, 2).
    let (k_top, cap) = (2usize, rows * 2);
    let owner: [u8; 6] = [0, 1, 2, 0, 2, 1];
    let groups: [(u32, i32, u32); 6] = [
        (0, 3, 0b001),
        (1, 5, 0b011),
        (2, -1, 0b100),
        (3, -1, 0b110),
        (4, 2, 0b001),
        (5, 0, 0b100),
    ];
    let group_bytes = 48usize;
    let record_bytes = 16 + 8 * cap + cap * group_bytes;
    let mut record = vec![0u8; record_bytes];
    let header = [9u32, groups.len() as u32, 2, (rows * k_top) as u32];
    for (i, v) in header.iter().enumerate() {
        record[i * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    for i in 0..2 * cap {
        record[16 + i * 4..][..4].copy_from_slice(&(1000 + i as u32).to_le_bytes());
    }
    let mut first = 0u32;
    for (g, (expert, slot, rows_of)) in groups.iter().enumerate() {
        let at = 16 + 8 * cap + g * group_bytes;
        record[at..][..4].copy_from_slice(&expert.to_le_bytes());
        record[at + 4..][..4].copy_from_slice(&slot.to_le_bytes());
        record[at + 8..][..4].copy_from_slice(&rows_of.to_le_bytes());
        record[at + 12..][..4].copy_from_slice(&first.to_le_bytes());
        record[at + 16..][..4].copy_from_slice(&(0.5f32 + g as f32).to_le_bytes());
        first += rows_of.count_ones();
    }
    let (record_b, owner_b, own_b) =
        (gpu.bytes(&record), gpu.bytes(&owner), gpu.empty(record_bytes as u64));
    let peers: Vec<(DeviceBuffer, DeviceBuffer)> =
        (0..2).map(|_| (gpu.empty(record_bytes as u64), gpu.words(&[0]))).collect();
    let list: Vec<u8> = peers
        .iter()
        .flat_map(|(data, flag)| {
            Departures::entry(&Departure { data: data.ptr(), flags: flag.ptr(), token: 0 })
        })
        .collect();
    let list_b = gpu.bytes(&list);
    unsafe {
        gpu.q4
            .route_split(
                &gpu.stream,
                record_b.ptr(),
                owner_b.ptr(),
                own_b.ptr(),
                Departures { list: list_b.ptr(), count: 2, token },
                None,
                cap as u32,
            )
            .unwrap();
    }
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let check = |bytes: &[u8], device: u8, who: &str| {
        let mine: Vec<usize> =
            (0..groups.len()).filter(|g| owner[groups[*g].0 as usize] == device).collect();
        assert_eq!(word(bytes, 0), 9, "{who}: the token");
        assert_eq!(word(bytes, 4), mine.len() as u32, "{who}: groups");
        let missing = mine.iter().filter(|g| groups[**g].1 < 0).count() as u32;
        assert_eq!(word(bytes, 8), if device == 0 { missing } else { 0 }, "{who}: missing");
        assert_eq!(bytes[16..16 + 8 * cap], record[16..16 + 8 * cap], "{who}: the pairs");
        let mut first = 0u32;
        for (j, g) in mine.iter().enumerate() {
            let at = 16 + 8 * cap + j * group_bytes;
            let (expert, slot, rows_of) = groups[*g];
            assert_eq!(word(bytes, at), expert, "{who}: group {j}");
            let slot_found = word(bytes, at + 4) as i32;
            assert_eq!(slot_found, if device == 0 { slot } else { -1 }, "{who}: group {j}'s slot");
            assert_eq!(word(bytes, at + 12), first, "{who}: group {j}'s first pair");
            assert_eq!(
                bytes[at + 16..at + 20],
                record[16 + 8 * cap + g * group_bytes + 16..][..4],
                "{who}"
            );
            first += rows_of.count_ones();
        }
    };
    check(&gpu.read_bytes(&own_b, 0, record_bytes), 0, "this device");
    for (k, (data, flag)) in peers.iter().enumerate() {
        check(&gpu.read_bytes(data, 0, record_bytes), k as u8 + 1, &format!("peer {k}"));
        assert_eq!(gpu.read_words(flag, 1), [token], "peer {k}'s flag");
    }
}

/// The fused read of the stream mixer (`read_down`, `read_up`) with its three matrices in
/// every weight type: the mixed input and the inject values are those of the f64 formulas
/// over the decoded weights, and a quantized type gives the bits of its decoded copy in F32,
/// except for the last bit of a weight of Q2_K, a type with an offset (`d * q + m`, which the
/// decoder by the type at run time may fuse; the inlined decoders round as the CPU does). The
/// shapes are the model's (four streams of 2560, rank 320) where a row of `up` is whole blocks
/// of the type, else rank 256 over streams of 512; one row and five, and the first of the five
/// alone, which must give the same bits.
#[test]
fn the_fused_read_takes_every_weight_type() {
    let Some(gpus) = gpus() else { return };
    let offset_types = [GgmlType::Q2_K];
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x3a91_c4f7_0b2e_6d15);
        eprintln!("  {}", gpu.name());
        for ty in TYPES {
            let bv = ty.block_values() as usize;
            let (hc, n, rank) = if 320 % bv == 0 { (4, 2560, 320) } else { (4, 512, 256) };
            let d = hc * n;
            let (mut worst, mut differ) = (0f64, 0usize);
            for rows in [1usize, 5] {
                let down = random_blocks(&mut rng, ty, rank * d / bv);
                let inject = random_blocks(&mut rng, ty, hc * d / bv);
                let up = random_blocks(&mut rng, ty, d * rank / bv);
                let decode = |bytes: &[u8], values: usize| -> Vec<f32> {
                    let mut out = vec![0f32; values];
                    ares_quant::dequantize(ty, bytes, &mut out).unwrap();
                    out
                };
                let (down_w, inject_w, up_w) =
                    (decode(&down, rank * d), decode(&inject, hc * d), decode(&up, d * rank));
                let r = rng.floats(rows * d, 3.0);
                let norm = rng.floats(d, 1.5);
                let (r_b, norm_b) = (gpu.floats(&r), gpu.floats(&norm));
                // A read of the first `rows` rows of `r`.
                let run = |rows: usize, ty: GgmlType, down: &[u8], inject: &[u8], up: &[u8]| {
                    fused_read(
                        &gpu,
                        (&r_b, &norm_b),
                        [(ty, down), (ty, inject), (ty, up)],
                        (rows, hc, n, rank),
                    )
                };
                let (m, inj) = run(rows, ty, &down, &inject, &up);
                // A row read alone gives the bits it gets beside others: drafts must not change
                // a token.
                let (m1, inj1) = run(1, ty, &down, &inject, &up);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                assert_eq!(bits(&m1), bits(&m[..n]), "{ty}: row 0 alone and among {rows}");
                assert_eq!(bits(&inj1), bits(&inj[..hc]), "{ty}: row 0 alone and among {rows}");
                let (want_m, want_inj) =
                    read_reference(&r, &norm, &down_w, &inject_w, &up_w, (rows, hc, n, rank));
                worst = worst.max(rel_max(&m, &want_m)).max(rel_max(&inj, &want_inj));
                if ty != GgmlType::F32 {
                    let f32_bytes =
                        |w: &[f32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
                    let (cm, cinj) = run(
                        rows,
                        GgmlType::F32,
                        &f32_bytes(&down_w),
                        &f32_bytes(&inject_w),
                        &f32_bytes(&up_w),
                    );
                    differ += m
                        .iter()
                        .chain(&inj)
                        .zip(cm.iter().chain(&cinj))
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
            report(&format!("fused read {ty} rel_max ({differ} values differ from F32)"), worst);
            // The sums run over 10240 values in f32: 6e-5 of the largest output for IQ4_XS,
            // whose weights are large, with the same bits as the F32 copy gives.
            assert!(worst < 2e-4, "{ty}: {worst}");
            if !offset_types.contains(&ty) {
                assert_eq!(
                    differ, 0,
                    "{ty}: the read differs from that of the decoded copy in F32"
                );
            }
        }
    }
}

/// The fused read with `inject` in another type than `down` (a file may store `hc_*_inject`
/// apart from `hc_*_down`): the inject tile then decodes with the decoder by the type at run
/// time, its own block size and run of bytes, in a stage pitch made for the wider of the two
/// types. The results are those of the f64 formulas, the bits of the decoded copy in F32, and a
/// row read alone gives the bits it gets beside others.
#[test]
fn the_fused_read_takes_inject_in_another_type_than_down() {
    let Some(gpus) = gpus() else { return };
    let pairs = [
        (GgmlType::Q8_0, GgmlType::F32),
        (GgmlType::Q8_0, GgmlType::BF16),
        (GgmlType::Q4_K, GgmlType::F32),
        (GgmlType::Q4_K, GgmlType::BF16),
        (GgmlType::Q5_K, GgmlType::Q8_0),
        (GgmlType::BF16, GgmlType::Q8_0),
        (GgmlType::F32, GgmlType::Q4_K),
    ];
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x51c7_2e09_d4a3_8b61);
        eprintln!("  {}", gpu.name());
        for (down_ty, inject_ty) in pairs {
            let bv = down_ty.block_values().max(inject_ty.block_values()) as usize;
            let (hc, n, rank) = if 320 % bv == 0 { (4, 2560, 320) } else { (4, 512, 256) };
            let d = hc * n;
            let decode = |ty: GgmlType, bytes: &[u8], values: usize| -> Vec<f32> {
                let mut out = vec![0f32; values];
                ares_quant::dequantize(ty, bytes, &mut out).unwrap();
                out
            };
            let f32_bytes =
                |w: &[f32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
            let down = random_blocks(&mut rng, down_ty, rank * d / down_ty.block_values() as usize);
            let inject =
                random_blocks(&mut rng, inject_ty, hc * d / inject_ty.block_values() as usize);
            let up = random_blocks(&mut rng, down_ty, d * rank / down_ty.block_values() as usize);
            let (down_w, inject_w, up_w) = (
                decode(down_ty, &down, rank * d),
                decode(inject_ty, &inject, hc * d),
                decode(down_ty, &up, d * rank),
            );
            let rows = 5;
            let r = rng.floats(rows * d, 3.0);
            let norm = rng.floats(d, 1.5);
            let (r_b, norm_b) = (gpu.floats(&r), gpu.floats(&norm));
            let shape = (rows, hc, n, rank);
            let mixed = [(down_ty, &down[..]), (inject_ty, &inject[..]), (down_ty, &up[..])];
            let (m, inj) = fused_read(&gpu, (&r_b, &norm_b), mixed, shape);
            let (m1, inj1) = fused_read(&gpu, (&r_b, &norm_b), mixed, (1, hc, n, rank));
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            let what = format!("down {down_ty}, inject {inject_ty}");
            assert_eq!(bits(&m1), bits(&m[..n]), "{what}: row 0 alone and among {rows}");
            assert_eq!(bits(&inj1), bits(&inj[..hc]), "{what}: row 0 alone and among {rows}");
            let (want_m, want_inj) = read_reference(&r, &norm, &down_w, &inject_w, &up_w, shape);
            let worst = rel_max(&m, &want_m).max(rel_max(&inj, &want_inj));
            let copy = [
                (GgmlType::F32, &f32_bytes(&down_w)[..]),
                (GgmlType::F32, &f32_bytes(&inject_w)[..]),
                (GgmlType::F32, &f32_bytes(&up_w)[..]),
            ];
            let (cm, cinj) = fused_read(&gpu, (&r_b, &norm_b), copy, shape);
            report(&format!("fused read, {what}, rel_max"), worst);
            assert!(worst < 2e-4, "{what}: {worst}");
            assert_eq!(bits(&m), bits(&cm), "{what}: the mixed input differs from the F32 copy's");
            assert_eq!(bits(&inj), bits(&cinj), "{what}: inject differs from the F32 copy's");
        }
    }
}

// ---------------------------------------------------------------------------
// The indexer.

const ROPE: RopeParams = RopeParams {
    dim: 64,
    freq_base: 10_000_000.0,
    sections: [11, 11, 10, 0],
    normal: false,
    yarn: None,
};

/// The 35B's indexer: 4 query heads of 128.
const NARROW: (u32, u32) = (4, 128);
/// transformers' default for a dense Qwen4: 16 query heads of 256 (#254).
const WIDE: (u32, u32) = (16, 256);

/// The buffers of one read with everything a read can do: the write of the last half block's
/// output (this device's and a peer's) in front, `inject`, and the mixed input sent to a peer.
/// The peer is memory of the same device here, with its flags set before the read.
struct ReadCase {
    r_src: DeviceBuffer,
    r_dst: DeviceBuffer,
    out: DeviceBuffer,
    inj_in: DeviceBuffer,
    peer_out: DeviceBuffer,
    peer_flags: DeviceBuffer,
    norm: DeviceBuffer,
    xn: DeviceBuffer,
    partials: DeviceBuffer,
    act: DeviceBuffer,
    inj: DeviceBuffer,
    peer_act: DeviceBuffer,
    flags_out: DeviceBuffer,
}

impl ReadCase {
    fn new(gpu: &Gpu, rng: &mut Rng, (rows, hc, n, rank): (usize, usize, usize, usize)) -> Self {
        let d = hc * n;
        let act_bytes = act::Layout::of((rows * n) as u64).bytes;
        Self {
            r_src: gpu.floats(&rng.floats(rows * d, 3.0)),
            r_dst: gpu.empty((rows * d * 4) as u64),
            out: gpu.floats(&rng.floats(rows * n, 1.0)),
            inj_in: gpu.floats(&rng.floats(rows * hc, 2.0)),
            peer_out: gpu.floats(&rng.floats(rows * n, 1.0)),
            peer_flags: gpu.words(&vec![TOKEN_IN; rows]),
            norm: gpu.floats(&rng.floats(d, 1.5)),
            xn: gpu.empty((rows * d * 4) as u64),
            partials: gpu.empty(Q4Kernels::read_partials(rows as u32, hc as u32, rank as u32) * 4),
            act: gpu.empty(act_bytes),
            inj: gpu.empty((rows * hc * 4) as u64),
            peer_act: gpu.empty(act_bytes),
            flags_out: gpu.words(&vec![0; Q4Kernels::read_flags(rows as u32, n as u32) as usize]),
        }
    }

    /// What the read wrote: the residual, the normed streams, the activations, the inject
    /// values, the peer's activations and its flags, as bytes.
    fn results(&self, gpu: &Gpu, (rows, hc, n, _): (usize, usize, usize, usize)) -> Vec<Vec<u8>> {
        let act_bytes = act::Layout::of((rows * n) as u64).bytes as usize;
        let flags = Q4Kernels::read_flags(rows as u32, n as u32) as usize;
        vec![
            gpu.read_bytes(&self.r_dst, 0, rows * hc * n * 4),
            gpu.read_bytes(&self.xn, 0, rows * hc * n * 4),
            gpu.read_bytes(&self.act, 0, act_bytes),
            gpu.read_bytes(&self.inj, 0, rows * hc * 4),
            gpu.read_bytes(&self.peer_act, 0, act_bytes),
            gpu.read_bytes(&self.flags_out, 0, flags * 4),
        ]
    }
}

const TOKEN_IN: u32 = 7;
const TOKEN_OUT: u32 = 9;

/// The read in one launch (`Q4Kernels::read`) gives the bits of the two launches
/// (`read_down`, `read_up`) it does the work of, in every weight type, for one row and for
/// several, with streams of 2048 and 2560 values, with a write of this device's and a peer's
/// output in front and the mixed input sent to the peer, and for the pair of float types one
/// reader takes (`down` F16, `up` BF16). It takes the one launch where it should: for one row
/// of the 35B's shape in the types with a reader of their own on Ampere and Ada (the first
/// launch's 80 registers, `kernels/q4_read_one.cuh`), on every device; and the two launches
/// for blocks narrower than the second half's (streams of 256 and 512 values) and for a pair
/// of types no one reader takes (`down` Q8_0, `up` Q4_K). Unmeasured, a read takes the two
/// launches; the test keeps the choice of the one launch wherever it can run.
#[test]
fn the_read_in_one_launch_gives_the_bits_of_the_two() {
    let Some(gpus) = gpus() else { return };
    let mut cases: Vec<(GgmlType, GgmlType, (usize, usize, usize))> =
        TYPES.iter().map(|&ty| (ty, ty, (4, 2048, 256))).collect();
    for ty in [GgmlType::F32, GgmlType::BF16, GgmlType::Q8_0] {
        cases.push((ty, ty, (4, 2560, 320)));
        cases.push((ty, ty, (3, 256, 32)));
    }
    cases.push((GgmlType::F16, GgmlType::BF16, (4, 2048, 256)));
    cases.push((GgmlType::F16, GgmlType::BF16, (4, 512, 64)));
    cases.push((GgmlType::Q8_0, GgmlType::Q4_K, (4, 2048, 256)));
    // The types whose reads are not the one that decodes by the type at run time.
    let own_reader = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::IQ4_NL,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
    ];
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x6b1d_93e4_27c0_a58f);
        // A test build of the Turing paths holds the card to Turing's shared memory per block,
        // which leaves the one launch fewer blocks than the two.
        let ampere_ada =
            matches!(device.info().compute_capability, (8, 6) | (8, 9)) && !ares_cuda::TURING_PATHS;
        eprintln!("  {}", gpu.name());
        let mut fused = 0;
        for &(ty, up_ty, (hc, n, rank)) in &cases {
            let floats = [ty, up_ty].iter().all(|t| own_reader[..3].contains(t));
            let one_reader = (ty == up_ty || floats) && own_reader.contains(&ty);
            let shape = (hc as u32, n as u32, rank as u32);
            let matrices = (ty, Some(ty), up_ty);
            let mixers = MixerReadShape {
                hc: shape.0,
                n: shape.1,
                rank: shape.2,
                down: ty,
                inject: Some(ty),
                up: up_ty,
            };
            // Unmeasured, the two launches; here the one wherever it can run.
            assert!(!gpu.q4.reads_in_one_launch(1, shape, matrices).unwrap());
            gpu.q4.keep_read_choice(&mixers, ReadChoice::ONE_LAUNCH);
            for rows in [1, 3, 8] {
                let one = gpu.q4.reads_in_one_launch(rows, shape, matrices).unwrap();
                fused += usize::from(one);
                let what = format!("{ty}/{up_ty} {hc}x{n} rank {rank}, {rows} rows");
                if n < 2048 || !(ty == up_ty || floats) {
                    assert!(!one, "{what}: in one launch");
                } else if ampere_ada && one_reader && n == 2048 && rows == 1 {
                    assert!(one, "{what}: in two launches");
                }
            }
            let d = hc * n;
            let blocks = |ty: GgmlType, values: usize| values / ty.block_values() as usize;
            let down = gpu.bytes(&random_blocks(&mut rng, ty, blocks(ty, rank * d)));
            let inject = gpu.bytes(&random_blocks(&mut rng, ty, blocks(ty, hc * d)));
            let up = gpu.bytes(&random_blocks(&mut rng, up_ty, blocks(up_ty, d * rank)));
            for (rows, peer) in [(1usize, false), (1, true), (3, true), (8, false)] {
                let shape = (rows, hc, n, rank);
                let seed = rng.0;
                let mut results = Vec::new();
                for one in [false, true] {
                    // The same inputs for both.
                    let c = ReadCase::new(&gpu, &mut Rng(seed), shape);
                    let write = ReadWrite {
                        own: Some(c.out.ptr()),
                        inj: c.inj_in.ptr(),
                        peers: peer.then_some(Arrivals {
                            first: Arrival {
                                data: c.peer_out.ptr(),
                                flags: c.peer_flags.ptr(),
                                token: TOKEN_IN,
                            },
                            count: 1,
                            stride: 0,
                        }),
                    };
                    let norm = (
                        c.norm.ptr(),
                        c.xn.ptr(),
                        MixerMatrix { ptr: down.ptr(), ty },
                        Some(MixerMatrix { ptr: inject.ptr(), ty }),
                    );
                    let up_m = MixerMatrix { ptr: up.ptr(), ty: up_ty };
                    // The peer's activations and flags, as a list of one in device memory.
                    let to =
                        Departure { data: c.peer_act.ptr(), flags: c.flags_out.ptr(), token: 0 };
                    let list = gpu.bytes(&Departures::entry(&to));
                    let push =
                        peer.then_some(Departures { list: list.ptr(), count: 1, token: TOKEN_OUT });
                    let (r32, h32, n32, k32) = (rows as u32, hc as u32, n as u32, rank as u32);
                    unsafe {
                        if one {
                            gpu.q4
                                .read(
                                    &gpu.stream,
                                    (c.r_src.ptr(), c.r_dst.ptr()),
                                    Some(write),
                                    norm,
                                    c.partials.ptr(),
                                    (up_m, c.act.ptr(), Some(c.inj.ptr())),
                                    push,
                                    r32,
                                    (h32, n32, k32),
                                    EPS,
                                )
                                .unwrap();
                        } else {
                            gpu.q4
                                .read_down(
                                    &gpu.stream,
                                    c.r_src.ptr(),
                                    c.r_dst.ptr(),
                                    Some(write),
                                    Some(norm),
                                    c.partials.ptr(),
                                    r32,
                                    h32,
                                    n32,
                                    k32,
                                    EPS,
                                )
                                .unwrap();
                            gpu.q4
                                .read_up(
                                    &gpu.stream,
                                    c.xn.ptr(),
                                    c.partials.ptr(),
                                    up_m,
                                    c.act.ptr(),
                                    Some(c.inj.ptr()),
                                    push,
                                    r32,
                                    h32,
                                    n32,
                                    k32,
                                )
                                .unwrap();
                        }
                    }
                    results.push(c.results(&gpu, shape));
                }
                let what = ["residual", "normed streams", "activations", "inject", "peer", "flags"];
                for (k, name) in what.iter().enumerate() {
                    assert!(
                        results[0][k] == results[1][k],
                        "{ty}/{up_ty} {hc}x{n} rank {rank}, {rows} rows, peer {peer}: {name} differ"
                    );
                }
                let flags = &results[1][5];
                let set = flags.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b));
                let want = if peer { TOKEN_OUT } else { 0 };
                assert!(set.into_iter().all(|f| f == want), "{ty}: the peer's flags");
            }
        }
        eprintln!(
            "    {} cases the same, {fused} of {} reads in one launch",
            cases.len(),
            3 * cases.len()
        );
    }
}

/// The read on the tensor cores (`ReadChoice::tiles`) of mixers in Q8_0, with `inject` in its type
/// and in others: the mixed input and the inject values are those of the f64
/// formulas as closely as f16 weights and values allow, a row has the same bits alone, at any
/// place and among any others, and with a write of this device's and a peer's output in front and
/// the mixed input sent to a peer it writes the residual's bits of the two launches, the peer's
/// copy and its flags. Other types and narrow streams are left to the other reads. So are the
/// shapes of which only some numbers of rows fit the tensor cores' shared memory (the last two on
/// an RTX 5060 Ti: `inject` in F32 beside one row's own streams); they hold to the same.
#[test]
fn the_read_on_tensor_cores_matches_its_formulas() {
    let Some(gpus) = gpus() else { return };
    let q8 = GgmlType::Q8_0;
    let cases = [
        (q8, (4usize, 2048usize, 256usize)),
        (q8, (4, 2560, 320)),
        (GgmlType::BF16, (4, 2048, 256)),
        (GgmlType::Q4_K, (3, 2048, 64)),
        (q8, (8, 2048, 32)),
        (q8, (2, 4096, 128)),
        (GgmlType::F32, (4, 2048, 256)),
        (GgmlType::F32, (4, 3072, 512)),
        (GgmlType::F32, (3, 2816, 288)),
    ];
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x2f1c_63d8_94ab_7e05);
        eprintln!("  {}", gpu.name());
        let bf16 = GgmlType::BF16;
        assert!(!gpu.q4.can_read_in_tiles((4, 2048, 256), (bf16, Some(bf16), bf16)).unwrap());
        assert!(!gpu.q4.can_read_in_tiles((4, 512, 256), (q8, Some(q8), q8)).unwrap());
        for (inject_ty, (hc, n, rank)) in cases {
            let ty = q8;
            let sizes = (hc as u32, n as u32, rank as u32);
            let what = format!("{ty}, inject {inject_ty}, {hc}x{n} rank {rank}");
            let of = MixerReadShape {
                hc: sizes.0,
                n: sizes.1,
                rank: sizes.2,
                down: ty,
                inject: Some(inject_ty),
                up: ty,
            };
            // As a loader chooses.
            let chosen = gpu.q4.measure_read(&of, true).unwrap();
            let what = format!("{} cores, {what}", if chosen.tiles { "tensor" } else { "CUDA" });
            let d = hc * n;
            let blocks = |ty: GgmlType, values: usize| values / ty.block_values() as usize;
            let decode = |ty: GgmlType, bytes: &[u8], values: usize| -> Vec<f32> {
                let mut out = vec![0f32; values];
                ares_quant::dequantize(ty, bytes, &mut out).unwrap();
                out
            };
            let down = random_blocks(&mut rng, ty, blocks(ty, rank * d));
            let inject = random_blocks(&mut rng, inject_ty, blocks(inject_ty, hc * d));
            let up = random_blocks(&mut rng, ty, blocks(ty, d * rank));
            let (down_b, inject_b, up_b) = (gpu.bytes(&down), gpu.bytes(&inject), gpu.bytes(&up));
            let rows = 8;
            // The rows of different sizes, so that each has a power of two of its own.
            let mut r = rng.floats(rows * d, 3.0);
            for (t, row) in r.chunks_exact_mut(d).enumerate() {
                row.iter_mut().for_each(|v| *v *= [1.0, 40.0, 0.01][t % 3]);
            }
            // Small enough that the gates are of the size a sigmoid is not flat at, whatever the
            // scale of the random weights.
            let norm: Vec<f32> = rng.floats(d, 1.5).iter().map(|v| v * 0.01).collect();
            let norm_b = gpu.floats(&norm);
            let matrix = |b: &DeviceBuffer, ty: GgmlType| MixerMatrix { ptr: b.ptr(), ty };
            // A read of the rows `of` of `r`, in that order.
            let read = |of: &[usize]| -> (Vec<f32>, Vec<f32>) {
                let some: Vec<f32> = of.iter().flat_map(|t| r[t * d..][..d].to_vec()).collect();
                let c = ReadCase::new(&gpu, &mut Rng(1), (of.len(), hc, n, rank));
                let r_b = gpu.floats(&some);
                unsafe {
                    gpu.q4
                        .read(
                            &gpu.stream,
                            (r_b.ptr(), r_b.ptr()),
                            None,
                            (
                                norm_b.ptr(),
                                c.xn.ptr(),
                                matrix(&down_b, ty),
                                Some(matrix(&inject_b, inject_ty)),
                            ),
                            c.partials.ptr(),
                            (matrix(&up_b, ty), c.act.ptr(), Some(c.inj.ptr())),
                            None,
                            of.len() as u32,
                            sizes,
                            EPS,
                        )
                        .unwrap();
                }
                let values_at = act::Layout::of((of.len() * n) as u64).values_at;
                (gpu.read_at(&c.act, values_at, of.len() * n), gpu.read(&c.inj, of.len() * hc))
            };
            let all: Vec<usize> = (0..rows).collect();
            let (m, inj) = read(&all);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            for of in [vec![0], vec![5], vec![7, 2, 6], vec![4, 3, 2, 1, 0]] {
                let (some, some_inj) = read(&of);
                for (k, t) in of.iter().enumerate() {
                    let (a, b) = (&some[k * n..][..n], &m[t * n..][..n]);
                    assert_eq!(bits(a), bits(b), "{what}: row {t} among {of:?}");
                    let (a, b) = (&some_inj[k * hc..][..hc], &inj[t * hc..][..hc]);
                    assert_eq!(bits(a), bits(b), "{what}: row {t} among {of:?}");
                }
            }
            let (down_w, inject_w, up_w) = (
                decode(ty, &down, rank * d),
                decode(inject_ty, &inject, hc * d),
                decode(ty, &up, d * rank),
            );
            let shape = (rows, hc, n, rank);
            let (want_m, want_inj) = read_reference(&r, &norm, &down_w, &inject_w, &up_w, shape);
            let (worst, inj_worst) = (rel_max(&m, &want_m), rel_max(&inj, &want_inj));
            report(&format!("{what}: mixed input rel_max"), worst);
            report(&format!("{what}: inject rel_max"), inj_worst);
            assert!(worst < 1e-3 && inj_worst < 1e-3, "{what}: {worst}, {inj_worst}");

            // With everything a read can do, against the two launches.
            let shape = (3, hc, n, rank);
            let mut results = Vec::new();
            for tiles in [false, true] {
                let c = ReadCase::new(&gpu, &mut Rng(7), shape);
                let first =
                    Arrival { data: c.peer_out.ptr(), flags: c.peer_flags.ptr(), token: TOKEN_IN };
                let write = ReadWrite {
                    own: Some(c.out.ptr()),
                    inj: c.inj_in.ptr(),
                    peers: Some(Arrivals { first, count: 1, stride: 0 }),
                };
                let to = Departure { data: c.peer_act.ptr(), flags: c.flags_out.ptr(), token: 0 };
                let list = gpu.bytes(&Departures::entry(&to));
                let push = Some(Departures { list: list.ptr(), count: 1, token: TOKEN_OUT });
                let choice = if tiles { chosen } else { ReadChoice::DEFAULT };
                gpu.q4.keep_read_choice(&of, choice);
                unsafe {
                    gpu.q4
                        .read(
                            &gpu.stream,
                            (c.r_src.ptr(), c.r_dst.ptr()),
                            Some(write),
                            (
                                norm_b.ptr(),
                                c.xn.ptr(),
                                matrix(&down_b, ty),
                                Some(matrix(&inject_b, inject_ty)),
                            ),
                            c.partials.ptr(),
                            (matrix(&up_b, ty), c.act.ptr(), Some(c.inj.ptr())),
                            push,
                            3,
                            sizes,
                            EPS,
                        )
                        .unwrap();
                }
                results.push(c.results(&gpu, shape));
            }
            assert!(results[0][0] == results[1][0], "{what}: the residual");
            assert!(results[1][2] == results[1][4], "{what}: the peer's copy");
            assert!(results[0][5] == results[1][5], "{what}: the peer's flags");
            let values = |bytes: &[u8]| -> Vec<f32> {
                bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            };
            let at = act::Layout::of((3 * n) as u64).values_at as usize;
            let two: Vec<f64> = values(&results[0][2][at..]).into_iter().map(f64::from).collect();
            let worst = rel_max(&values(&results[1][2][at..]), &two);
            assert!(worst < 1e-3, "{what}: against the two launches {worst}");
        }
    }
}

/// `Q4Kernels::measure_read` times the two ways of a read of the 35B's mixers (Q8_0) where the
/// one launch can run, keeps the faster, and the read then takes it; a pair of types no one
/// reader takes is kept as two launches without a probe.
#[test]
fn the_read_takes_the_launches_its_probe_measured_faster() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let q8 = GgmlType::Q8_0;
        let shape =
            MixerReadShape { hc: 4, n: 2048, rank: 256, down: q8, inject: Some(q8), up: q8 };
        let sizes = (shape.hc, shape.n, shape.rank);
        // Without the tensor cores first: weights that f16 does not hold.
        let choice = gpu.q4.measure_read(&shape, false).unwrap();
        assert!(choice.measured && !choice.tiles);
        assert_eq!(gpu.q4.read_choice(&shape), choice);
        for (k, rows) in READ_ROWS.into_iter().enumerate() {
            let can = gpu.q4.can_read_in_one_launch(rows, sizes, (q8, Some(q8), q8)).unwrap();
            let [two, one] = choice.us[k];
            if can {
                assert!(two > 0.0 && one > 0.0, "{rows} rows: not timed");
                assert_eq!(choice.one_launch[k], one < two, "{rows} rows");
            } else {
                assert!(!choice.one_launch[k] && one == 0.0, "{rows} rows: timed");
            }
            let takes = gpu.q4.reads_in_one_launch(rows, sizes, (q8, Some(q8), q8)).unwrap();
            assert_eq!(takes, choice.one_launch[k], "{rows} rows");
        }
        eprintln!("  {}: {:?}", gpu.name(), choice);
        let mixed = MixerReadShape { up: GgmlType::Q4_K, ..shape };
        let choice = gpu.q4.measure_read(&mixed, true).unwrap();
        assert!(choice.measured && choice.one_launch == [false; 4] && choice.us == [[0.0; 2]; 4]);
        // With them: taken wherever the device can, by rule, so that every load reads alike.
        let can = gpu.q4.can_read_in_tiles(sizes, (q8, Some(q8), q8)).unwrap();
        let choice = gpu.q4.measure_read(&shape, true).unwrap();
        assert_eq!((choice.tiles, choice.us == [[0.0; 2]; 4]), (can, can));
    }
}

fn indexer_shape(top_k: u32) -> IndexerShape {
    indexer_shape_of(NARROW, top_k)
}

fn indexer_shape_of((n_head, key_dim): (u32, u32), top_k: u32) -> IndexerShape {
    IndexerShape { n_head, key_dim, block: 4, top_k, rope_dim: ROPE.dim }
}

/// `(cos, sin)` of every rotated pair of a text cell.
fn rope_pairs(cell: usize) -> Vec<(f64, f64)> {
    (0..ROPE.dim as usize / 2)
        .map(|i| {
            let freq = f64::from(ROPE.freq_base).powf(-2.0 * i as f64 / f64::from(ROPE.dim));
            let angle = cell as f64 * freq;
            (angle.cos(), angle.sin())
        })
        .collect()
}

/// The norm of a query head or a key: `w` holds the weights, and behind them a layer norm's biases.
fn index_norm(x: &[f32], w: &[f32], norm: IndexNorm) -> Vec<f64> {
    let IndexNorm::Layer(eps) = norm else { return rms_norm(x, w, norm.eps()) };
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let variance = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (variance + f64::from(eps)).sqrt();
    let (weights, biases) = w.split_at(x.len());
    x.iter()
        .zip(weights.iter().zip(biases))
        .map(|(&v, (&w, &b))| (f64::from(v) - mean) * scale * f64::from(w) + f64::from(b))
        .collect()
}

/// `rope(norm(x))` at `cell`, with the first `rot` values rotated.
fn norm_rope(x: &[f32], w: &[f32], norm: IndexNorm, rot: usize, cell: usize) -> Vec<f64> {
    let normed = to_f32(&index_norm(x, w, norm));
    let mut out: Vec<f64> = normed.iter().map(|&v| f64::from(v)).collect();
    let pairs = if rot == 0 { Vec::new() } else { rope_pairs(cell) };
    let half = pairs.len();
    for (i, &(cos, sin)) in pairs.iter().enumerate() {
        let (x0, x1) = (f64::from(normed[i]), f64::from(normed[i + half]));
        out[i] = x0 * cos - x1 * sin;
        out[i + half] = x0 * sin + x1 * cos;
    }
    out
}

/// The pooled key of a block from the raw keys of its cells.
fn pool_key(raw: &[&[f32]], w: &[f32], norm: IndexNorm, rot: usize, first_cell: usize) -> Vec<f64> {
    let id = raw[0].len();
    let mean: Vec<f32> = (0..id)
        .map(|i| (raw.iter().map(|r| f64::from(r[i])).sum::<f64>() / raw.len() as f64) as f32)
        .collect();
    norm_rope(&mean, w, norm, rot, first_cell)
}

fn half_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| {
            let h = u16::from_le_bytes(*b);
            let (sign, exp, frac) = (h >> 15, (h >> 10) & 31, f32::from(h & 1023));
            let value = match exp {
                0 => frac * 2.0f32.powi(-24),
                31 => f32::INFINITY,
                e => (1.0 + frac / 1024.0) * 2.0f32.powi(i32::from(e) - 15),
            };
            if sign != 0 { -value } else { value }
        })
        .collect()
}

/// A sequence as the test's oracle keeps it: the raw key of every cell from `start` on.
struct HostSeq {
    slot: u32,
    table: u32,
    /// The position of the first cell of `raw`, a multiple of the block: the cells before it
    /// are in the pool already and not looked at.
    start: usize,
    raw: Vec<Vec<f32>>,
}

/// Runs steps of three sequences, which begin at the positions `starts`, through the window
/// and the commit and compares the pooled keys in the pool and the carried state with the
/// oracle after every step. Without `queries` the window makes keys alone.
fn indexer_protocol(
    gpu: &Gpu,
    shape: IndexerShape,
    norm: IndexNorm,
    queries: bool,
    format: KeyFormat,
    starts: [usize; 3],
) -> (f64, f64, f64) {
    let (id, ih, block) = (shape.key_dim as usize, shape.n_head as usize, shape.block as usize);
    let (rot, bpe) = (shape.rope_dim as usize, shape.blocks_per_entry() as usize);
    let half = rot / 2;
    let mut rng = Rng(0x0123_4567_89ab_cdef ^ format as u64);
    let q_norm = rng.floats(norm.values(id), 1.5);
    let k_norm = rng.floats(norm.values(id), 1.5);
    let (q_norm_b, k_norm_b) = (gpu.floats(&q_norm), gpu.floats(&k_norm));

    // Three sequences with tables of the same length, which reach 8 entries past the furthest
    // start; the key slots of the entries from a sequence's start on are scattered in the
    // pool, and the entries before it all name slot 0, which nothing may write.
    let entries = (starts.iter().max().unwrap() / 128) as u32 + 8;
    let n_seq = 3usize;
    let mut real: Vec<u32> =
        (1..=starts.iter().map(|&s| entries - (s / 128) as u32).sum()).collect();
    for i in (1..real.len()).rev() {
        real.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut real = real.into_iter();
    let slots: Vec<u32> = (0..entries * n_seq as u32)
        .map(|at| {
            let (seq, entry) = ((at / entries) as usize, at % entries);
            if entry < (starts[seq] / 128) as u32 { 0 } else { real.next().unwrap() }
        })
        .collect();
    let key_table = gpu.words(&slots);
    let slot_bytes = shape.key_slot_bytes(format);
    let n_slots = 1 + slots.iter().filter(|&&slot| slot != 0).count() as u64;
    let pool = gpu.empty(slot_bytes * n_slots);
    let carry_stride = shape.carry_len() + 6; // some slack between the slots
    let carry = gpu.empty(carry_stride * 4 * n_seq as u64);
    let mut seqs: Vec<HostSeq> = (0..n_seq)
        .map(|i| HostSeq {
            slot: (n_seq - 1 - i) as u32,
            table: i as u32 * entries,
            start: starts[i],
            raw: Vec::new(),
        })
        .collect();
    let (mut worst_u, mut worst_pool, mut worst_carry) = (0.0f64, 0.0f64, 0.0f64);

    // Per step: for each sequence the rows of its window, whether it is direct, and the rows
    // accepted. Lengths are chosen so that blocks begin before a step and end in a later one,
    // that a rejection cuts a block open again, and that a window completes several blocks.
    let steps: [[(usize, bool, usize); 3]; 6] = [
        [(1, true, 1), (6, false, 2), (37, true, 37)],
        [(1, true, 1), (3, false, 3), (5, false, 0)],
        [(4, false, 1), (1, true, 1), (2, true, 2)],
        [(9, false, 9), (8, false, 5), (1, false, 1)],
        [(2, true, 2), (0, false, 0), (130, true, 130)],
        [(1, false, 1), (7, false, 7), (3, false, 2)],
    ];
    for step_plan in steps {
        let mut segments = Vec::new();
        let mut attn_rows = Vec::new();
        let (mut iq, mut raw) = (Vec::new(), Vec::new());
        for (seq, &(rows, direct, _)) in seqs.iter().zip(&step_plan) {
            if rows == 0 {
                continue;
            }
            let c0 = seq.start + seq.raw.len();
            segments.push(Segment {
                row0: attn_rows.len() as u32,
                n_rows: rows as u32,
                slot: seq.slot,
                pos0: c0 as i32,
                direct,
            });
            for t in 0..rows {
                attn_rows.push(AttnRow {
                    table: seq.table,
                    pos: (c0 + t) as u32,
                    slot_base: 0,
                    n_slots: 0,
                });
                iq.extend(rng.floats(ih * id, 2.0));
                // Keys of a layer norm lie away from zero, and one in five is one value.
                let away = if matches!(norm, IndexNorm::Layer(_)) { 3.0 } else { 0.0 };
                let spread = if away != 0.0 && rng.below(5) == 0 { 0.0 } else { 2.0 };
                raw.extend(rng.floats(id, spread).into_iter().map(|v| v + away));
            }
        }
        let n_rows = attn_rows.len();
        let mut record = StepRecord::new(&segments, &vec![0u32; n_rows], None, &[]).unwrap();
        let dims = record.dims();
        let step_b = gpu.bytes(record.as_bytes());
        let rows_b = gpu.bytes(&AttnRow::to_bytes(&attn_rows));
        let rope_b = gpu.empty((n_rows * ROPE.dim as usize * 4) as u64);
        let (iq_b, raw_b) = (gpu.floats(&iq), gpu.floats(&raw));
        let u_b = gpu.empty((n_rows * ih * id * 4) as u64);
        unsafe {
            gpu.layers.rope_table(&gpu.stream, step_b.ptr(), dims, rope_b.ptr(), ROPE).unwrap();
            gpu.q4
                .indexer_window(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    format,
                    norm,
                    rows_b.ptr(),
                    queries.then(|| iq_b.ptr()),
                    raw_b.ptr(),
                    q_norm_b.ptr(),
                    k_norm_b.ptr(),
                    rope_b.ptr(),
                    u_b.ptr(),
                    carry.ptr(),
                    carry_stride,
                    key_table.ptr(),
                    pool.ptr(),
                )
                .unwrap();
            // Direct segments commit right after their window.
            gpu.q4
                .indexer_commit(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    CommitSet::Direct,
                    rows_b.ptr(),
                    raw_b.ptr(),
                    rope_b.ptr(),
                    carry.ptr(),
                    carry_stride,
                )
                .unwrap();
        }
        // The queries.
        let u = gpu.read(&u_b, n_rows * ih * id);
        for (row, attn_row) in attn_rows.iter().enumerate().filter(|_| queries) {
            for e in 0..ih {
                let at = (row * ih + e) * id;
                let want = norm_rope(&iq[at..at + id], &q_norm, norm, rot, attn_row.pos as usize);
                worst_u = worst_u.max(rel_max(&u[at..at + id], &want));
            }
        }
        // The verifier's verdict, then the deferred commit.
        let mut seg = 0;
        for (seq, &(rows, direct, accepted)) in seqs.iter_mut().zip(&step_plan) {
            if rows == 0 {
                continue;
            }
            if !direct {
                record.set_accepted(seg, accepted as u32).unwrap();
            }
            let row0 = segments[seg].row0 as usize;
            for t in 0..accepted {
                seq.raw.push(raw[(row0 + t) * id..(row0 + t + 1) * id].to_vec());
            }
            seg += 1;
        }
        let step_b = gpu.bytes(record.as_bytes());
        unsafe {
            gpu.q4
                .indexer_commit(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    CommitSet::Deferred,
                    rows_b.ptr(),
                    raw_b.ptr(),
                    rope_b.ptr(),
                    carry.ptr(),
                    carry_stride,
                )
                .unwrap();
        }
        // The pool holds the key of every complete block; the carried state the unfinished one.
        let pool_bytes = gpu.read_bytes(&pool, 0, pool.len() as usize);
        let carried = gpu.read(&carry, carry_stride as usize * n_seq);
        for seq in &seqs {
            let cells = seq.raw.len();
            for j in 0..cells / block {
                let members: Vec<&[f32]> =
                    (0..block).map(|m| seq.raw[j * block + m].as_slice()).collect();
                let want = pool_key(&members, &k_norm, norm, rot, seq.start + j * block);
                let jj = seq.start / block + j;
                let slot = slots[seq.table as usize + jj / bpe] as usize;
                let at = slot * slot_bytes as usize + (jj % bpe) * id * format.bytes() as usize;
                let got = match format {
                    KeyFormat::F32 => pool_bytes[at..at + id * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                    KeyFormat::F16 => half_to_f32(&pool_bytes[at..at + id * 2]),
                };
                worst_pool = worst_pool.max(rel_max(&got, &want));
            }
            let first = cells / block * block;
            let base = seq.slot as usize * carry_stride as usize;
            for cell in first..cells {
                let got = &carried[base + (cell - first) * id..][..id];
                assert_eq!(got, seq.raw[cell].as_slice(), "carried raw key of cell {cell}");
            }
            if cells > first {
                let pairs: Vec<f64> =
                    rope_pairs(seq.start + first).iter().flat_map(|&(c, s)| [c, s]).collect();
                let got = &carried[base + (block - 1) * id..][..2 * half];
                worst_carry = worst_carry.max(rel_max(got, &pairs));
            }
        }
    }
    // The entries before the starts were not written.
    let trap = gpu.read_bytes(&pool, 0, slot_bytes as usize);
    assert!(trap.iter().all(|&b| b == 0xFF), "a key went to an entry before a sequence's start");
    (worst_u, worst_pool, worst_carry)
}

#[test]
fn the_indexer_window_and_commit_follow_the_sequences() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        eprintln!("  {}", gpu.name());
        // From the start, and from just before pages 8192, 2048 and 4096 of 128 cells (the
        // window and the commit at positions past 2^20 and table entries past 8192, #236).
        let far = [8192 * 128 - 4, 2048 * 128 - 8, 4096 * 128 - 64];
        let runs = [KeyFormat::F32, KeyFormat::F16].map(|f| [(f, [0; 3]), (f, far)]);
        // The 35B's shape and transformers' default for a dense Qwen4 (#254).
        // Then blocks of one cell, which carry nothing: with a rotation, and with Mistral 5
        // Nano's layer norm, without one and without queries of the window's own.
        let single = IndexerShape { block: 1, ..indexer_shape_of(NARROW, 2048) };
        let bare = IndexerShape { rope_dim: 0, ..single };
        assert_eq!((single.carry_len(), bare.carry_len()), (0, 0));
        let kinds = [
            (indexer_shape_of(NARROW, 2048), IndexNorm::Rms(EPS), true),
            (indexer_shape_of(WIDE, 2048), IndexNorm::Rms(EPS), true),
            (single, IndexNorm::Rms(EPS), true),
            (single, IndexNorm::Layer(1e-3), true),
            (bare, IndexNorm::Layer(EPS), false),
        ];
        let runs = kinds.map(|kind| runs.map(|r| r.map(|(f, s)| (kind, f, s))));
        for ((shape, norm, queries), format, starts) in runs.into_iter().flatten().flatten() {
            let (u, pool, carry) = indexer_protocol(&gpu, shape, norm, queries, format, starts);
            eprintln!("  {shape:?}, {norm:?}, starts {starts:?}");
            report(&format!("indexer queries rel_max ({format:?} pool)"), u);
            report(&format!("pooled keys rel_max ({format:?} pool)"), pool);
            report("carried rotation rel_max", carry);
            assert!(u < 2e-6 && carry < 1e-6, "{u} {carry}");
            // f16 rounds to 11 bits: half a unit in the last place of the largest value's binade.
            assert!(pool < if format == KeyFormat::F32 { 2e-6 } else { 6e-4 }, "{pool}");
        }
    }
}

// ---------------------------------------------------------------------------
// Block scores and the selection.

/// The cells a row attends to, by the rule of the architecture document: the transcription of
/// `ares_model`'s `select_cells`.
fn select_cells(rule: SelectionRule, shape: &IndexerShape, n: usize, scores: &[f32]) -> Vec<u32> {
    let (block, limit) = (shape.block as usize, shape.dense_limit() as usize);
    if n <= limit {
        return (0..n as u32).collect();
    }
    let (blocks, tail) = (n / block, n % block);
    let mut order: Vec<u32> = (0..blocks as u32).collect();
    // A stable sort by value: equal scores, `0.0` and `-0.0` among them, keep the lower block first.
    order.sort_by(|&a, &b| scores[b as usize].partial_cmp(&scores[a as usize]).unwrap());
    let budget = match rule {
        SelectionRule::CellBudget => limit - tail,
        SelectionRule::WholeBlocks => shape.top_k as usize,
    };
    let mut cells = Vec::new();
    for &j in &order {
        let take = block.min(budget - cells.len());
        if take == 0 {
            break;
        }
        cells.extend((0..take as u32).map(|i| j * block as u32 + i));
    }
    cells.extend((blocks * block) as u32..n as u32);
    cells.sort_unstable();
    cells
}

/// The cells of a list of `(start, end, before)` triples, with the checks every list must pass.
fn cells_of(list: &[u32], cells_claimed: u32) -> Vec<u32> {
    let mut cells = Vec::new();
    for triple in list.as_chunks::<3>().0 {
        assert!(triple[0] < triple[1], "an empty range {triple:?}");
        assert_eq!(triple[2] as usize, cells.len(), "the cells before a range");
        if let Some(&last) = cells.last() {
            assert!(
                triple[0] > last,
                "ranges ascend and do not touch needlessly: {triple:?} after {last}"
            );
        }
        cells.extend(triple[0]..triple[1]);
    }
    assert_eq!(cells.len(), cells_claimed as usize);
    cells
}

struct Selected {
    /// Per row the converted list and the exact list, as cells.
    cells: Vec<[Vec<u32>; 2]>,
    /// Per row the two lists as triples (converted, then exact).
    triples: Vec<[Vec<u32>; 2]>,
}

#[allow(clippy::too_many_arguments)]
fn run_select(
    gpu: &Gpu,
    shape: IndexerShape,
    rule: SelectionRule,
    attn_rows: &[AttnRow],
    scores: &DeviceBuffer,
    stride: u32,
    tables: Option<&DeviceBuffer>,
    cap: u32,
) -> Selected {
    let n = attn_rows.len();
    let rows_b = gpu.bytes(&AttnRow::to_bytes(attn_rows));
    let lists = gpu.empty(n as u64 * u64::from(cap) * 12);
    let counts = gpu.empty(n as u64 * 16);
    // The selection uses the scores up (the chunks of long rows, #300): it takes a copy, so
    // that the caller's stay for the next rule.
    let scores_copy = gpu.empty(scores.len());
    unsafe {
        gpu.stream.copy(scores_copy.ptr(), scores.ptr(), scores.len() as usize).unwrap();
        gpu.q4
            .select(
                &gpu.stream,
                shape,
                rule,
                rows_b.ptr(),
                scores_copy.ptr(),
                tables.map(DeviceBuffer::ptr),
                lists.ptr(),
                counts.ptr(),
                0,
                n as u32,
                stride,
                cap,
            )
            .unwrap();
    }
    let lists = gpu.read_words(&lists, n * cap as usize * 3);
    let counts = gpu.read_words(&counts, n * 4);
    let mut out = Selected { cells: Vec::new(), triples: Vec::new() };
    for row in 0..n {
        let c = &counts[row * 4..row * 4 + 4];
        assert!(c[0] + c[2] <= cap, "row {row} needs {} ranges of {cap}", c[0] + c[2]);
        let list = &lists[row * cap as usize * 3..];
        let conv = list[..c[0] as usize * 3].to_vec();
        let exact = list[c[0] as usize * 3..(c[0] + c[2]) as usize * 3].to_vec();
        out.cells.push([cells_of(&conv, c[1]), cells_of(&exact, c[3])]);
        out.triples.push([conv, exact]);
    }
    out
}

#[test]
fn block_scores_match_and_the_selection_follows_the_rule() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        eprintln!("  {}", gpu.name());
        let mut rng = Rng(0x7e57_5e1e_c7ed_0001);
        for (width, top_k, cells, format) in [
            (NARROW, 8u32, 300usize, KeyFormat::F32),
            (NARROW, 2048, 9000, KeyFormat::F32),
            (NARROW, 2048, 9000, KeyFormat::F16),
            (NARROW, 2048, 40_000, KeyFormat::F32),
            (NARROW, 2048, 262_144, KeyFormat::F16),
            // Past 2048 and 4096 pages of 128 cells: until 2026-12-07 the selection took 65 536
            // blocks at most, and a row past them wrote outside its shared memory (#236).
            (NARROW, 2048, 600_000, KeyFormat::F16),
            // Wider than 4 heads of 128: the queries staged in shared memory (#254).
            (WIDE, 8, 300, KeyFormat::F32),
            (WIDE, 2048, 9000, KeyFormat::F32),
            (WIDE, 2048, 40_000, KeyFormat::F16),
        ] {
            eprintln!("  {} heads of {}, {cells} cells, {format:?}", width.0, width.1);
            let shape = indexer_shape_of(width, top_k);
            let (id, ih, block) =
                (shape.key_dim as usize, shape.n_head as usize, shape.block as usize);
            let n_blocks = cells / block;
            let entries = cells.div_ceil(128);
            // Pooled keys with a spread of norms, so that scores are spread too; the slots of
            // the entries are in reverse order in the pool.
            let keys: Vec<f32> = (0..n_blocks)
                .flat_map(|_| {
                    let scale = 0.2 + rng.unit().abs() * 2.0;
                    (0..id).map(|_| rng.unit() * scale).collect::<Vec<f32>>()
                })
                .collect();
            let stored: Vec<f32> = match format {
                KeyFormat::F32 => keys.clone(),
                KeyFormat::F16 => half_to_f32(&f32_to_half_bytes(&keys)),
            };
            let slots: Vec<u32> = (0..entries as u32).rev().collect();
            let slot_bytes = shape.key_slot_bytes(format) as usize;
            let mut pool = vec![0u8; entries * slot_bytes];
            for j in 0..n_blocks {
                let key = &keys[j * id..(j + 1) * id];
                let bytes = match format {
                    KeyFormat::F32 => key.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                    KeyFormat::F16 => f32_to_half_bytes(key),
                };
                let at = slots[j / 32] as usize * slot_bytes + (j % 32) * bytes.len();
                pool[at..at + bytes.len()].copy_from_slice(&bytes);
            }
            let (pool_b, table_b) = (gpu.bytes(&pool), gpu.words(&slots));

            // Rows at the dense limit, just past it with every tail, and at the end.
            let limit = shape.dense_limit() as usize;
            let mut positions: Vec<usize> =
                vec![0, limit - 1, limit, limit + 1, limit + 2, limit + 3];
            positions.extend([cells - 4, cells - 3, cells - 2, cells - 1]);
            positions.extend((0..6).map(|_| limit + rng.below((cells - limit) as u64) as usize));
            for page in [2048usize, 4096] {
                let cell = page * 128;
                positions.extend([cell - 1, cell, cell + 3].into_iter().filter(|&p| p < cells));
            }
            let attn_rows: Vec<AttnRow> = positions
                .iter()
                .map(|&p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
                .collect();
            let n = attn_rows.len();
            let u = rng.floats(n * ih * id, 1.0);
            let (u_b, rows_b) = (gpu.floats(&u), gpu.bytes(&AttnRow::to_bytes(&attn_rows)));
            let stride = n_blocks as u32 + 3;
            let scores_b = gpu.empty(n as u64 * u64::from(stride) * 4);
            unsafe {
                gpu.q4
                    .block_scores(
                        &gpu.stream,
                        shape,
                        format,
                        rows_b.ptr(),
                        u_b.ptr(),
                        None,
                        table_b.ptr(),
                        pool_b.ptr(),
                        scores_b.ptr(),
                        0,
                        n as u32,
                        stride,
                    )
                    .unwrap();
            }
            let scores = gpu.read(&scores_b, n * stride as usize);
            let mut worst = 0.0f64;
            let mut want_scores = vec![Vec::new(); n];
            let mut moved_by_f16 = (0usize, 0usize);
            for (row, &p) in positions.iter().enumerate() {
                let visible = (p + 1) / block;
                if p < limit {
                    continue;
                }
                let scores_with = |keys: &[f32]| -> Vec<f64> {
                    (0..visible)
                        .map(|j| {
                            (0..ih)
                                .map(|e| {
                                    let dot: f64 = (0..id)
                                        .map(|i| {
                                            f64::from(u[(row * ih + e) * id + i])
                                                * f64::from(keys[j * id + i])
                                        })
                                        .sum();
                                    dot.max(0.0)
                                })
                                .sum()
                        })
                        .collect()
                };
                let want = scores_with(&stored);
                let got = &scores[row * stride as usize..][..visible];
                worst = worst.max(rel_max(got, &want));
                if format == KeyFormat::F16 {
                    // What the rounding of the keys to f16 does to the selection.
                    let rule = SelectionRule::CellBudget;
                    let as_f32 = |x: &[f64]| x.iter().map(|&s| s as f32).collect::<Vec<f32>>();
                    let rounded = select_cells(rule, &shape, p + 1, &as_f32(&want));
                    let exact = select_cells(rule, &shape, p + 1, &as_f32(&scores_with(&keys)));
                    moved_by_f16.0 +=
                        rounded.iter().filter(|c| exact.binary_search(c).is_err()).count();
                    moved_by_f16.1 += rounded.len();
                }
                want_scores[row] = want;
            }
            if format == KeyFormat::F16 {
                eprintln!(
                    "    f16 keys instead of f32: {} of {} selected cells differ ({cells} cells)",
                    moved_by_f16.0, moved_by_f16.1
                );
            }
            report(&format!("block scores rel_max, {cells} cells, {format:?} keys"), worst);
            assert!(worst < 3e-6, "{worst}");

            // The selection of the device's own scores is the reference's selection of them,
            // under both rules; from the exact scores it differs only where scores are within
            // the error above.
            for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                let cap = shape.max_ranges(0);
                let selected =
                    run_select(&gpu, shape, rule, &attn_rows, &scores_b, stride, None, cap);
                let mut differ = 0usize;
                for (row, &p) in positions.iter().enumerate() {
                    let row_scores = &scores[row * stride as usize..][..(p + 1) / block];
                    let want = select_cells(rule, &shape, p + 1, row_scores);
                    assert_eq!(selected.cells[row][0], want, "row at cell {p}, {rule:?}");
                    assert!(selected.cells[row][1].is_empty());
                    if p + 1 > limit {
                        let exact: Vec<f32> = want_scores[row].iter().map(|&s| s as f32).collect();
                        let ideal = select_cells(rule, &shape, p + 1, &exact);
                        differ += want.iter().filter(|c| ideal.binary_search(c).is_err()).count();
                    }
                }
                report(
                    &format!("cells that differ from the selection by f64 scores, {rule:?}"),
                    differ as f64,
                );
            }
        }
    }
}

/// Rows past 2048 and 4096 pages of 128 cells and at the 35B's own context of 1 048 576 cells,
/// on scores with ties and on tables of both kinds: the selection is the reference's. Until
/// 2026-12-07 the selection kept a bitmap of 65 536 blocks (262 144 cells), and the rows past it
/// wrote outside the kernel's shared memory: `CUDA_ERROR_ILLEGAL_ADDRESS` on the 35B (#236).
#[test]
fn the_selection_reaches_past_2048_and_4096_pages() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x2621_4400_0000_0236);
        let shape = indexer_shape(2048);
        let block = shape.block as usize;
        let cells = 1 << 20;
        let n_blocks = cells / block;
        let entries = cells / 128;
        // Exact entries at the start, around page 2048 and at the end; the rest converted.
        let kinds: Vec<bool> =
            (0..entries).map(|e| !(e == 0 || e == 2048 || e + 2 >= entries)).collect();
        let table: Vec<u32> = kinds
            .iter()
            .enumerate()
            .map(|(e, &c)| e as u32 | if c { 1 << 31 } else { 0 })
            .collect();
        let table_b = gpu.words(&table);
        let mut positions = Vec::new();
        for page in [2048usize, 4096, 8192] {
            let cell = page * 128;
            positions.extend([cell - 5, cell - 1, cell, cell + 1, cell + 2, cell + 3, cell + 130]);
        }
        positions.retain(|&p| p < cells);
        positions.push(cells - 1);
        let attn_rows: Vec<AttnRow> = positions
            .iter()
            .map(|&p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
            .collect();
        let n = attn_rows.len();
        // Spread scores in most rows, a few levels with many ties in the others, so that the
        // lowest blocks of a tie and the block that gives part of its cells lie anywhere.
        let mut scores = vec![0.0f32; n * n_blocks];
        for (row, chunk) in scores.chunks_exact_mut(n_blocks).enumerate() {
            let levels = [0u64, 3, 1000][row % 3];
            for s in chunk.iter_mut() {
                *s = if levels == 0 { rng.unit().abs() } else { rng.below(levels) as f32 * 0.5 };
            }
        }
        let scores_b = gpu.floats(&scores);
        let cap = shape.max_ranges(0);
        for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
            for tables in [None, Some(&table_b)] {
                let selected = run_select(
                    &gpu,
                    shape,
                    rule,
                    &attn_rows,
                    &scores_b,
                    n_blocks as u32,
                    tables,
                    cap,
                );
                for (row, &p) in positions.iter().enumerate() {
                    let want = select_cells(
                        rule,
                        &shape,
                        p + 1,
                        &scores[row * n_blocks..][..(p + 1) / block],
                    );
                    let [conv, exact] = &selected.cells[row];
                    let mut all: Vec<u32> = conv.iter().chain(exact).copied().collect();
                    all.sort_unstable();
                    assert_eq!(all, want, "row at cell {p}, {rule:?}, tables {}", tables.is_some());
                    if tables.is_some() {
                        assert!(conv.iter().all(|&c| kinds[c as usize / 128]));
                        assert!(exact.iter().all(|&c| !kinds[c as usize / 128]));
                    } else {
                        assert!(exact.is_empty());
                    }
                }
            }
        }
        eprintln!("  {}: {} rows up to {cells} cells hold", gpu.name(), positions.len());
    }
}

fn f32_to_half_bytes(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|&v| {
            // Round to nearest even through the bits; the test values are far from the limits.
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let frac = bits & 0x7f_ffff;
            let half = if exp <= 0 {
                // Subnormal half: shift the significand (with its leading one) down.
                let shift = 14 - exp;
                if shift > 24 {
                    0
                } else {
                    let sig = frac | 0x80_0000;
                    let (q, rest, halfway) =
                        (sig >> shift, sig & ((1 << shift) - 1), 1u32 << (shift - 1));
                    (q + u32::from(rest > halfway || (rest == halfway && q & 1 == 1))) as u16
                }
            } else {
                let (q, rest) = (((exp as u32) << 10) | (frac >> 13), frac & 0x1fff);
                (q + u32::from(rest > 0x1000 || (rest == 0x1000 && q & 1 == 1))) as u16
            };
            (sign | half).to_le_bytes()
        })
        .collect()
}

#[test]
fn the_selection_breaks_ties_by_index_and_splits_lists_by_entry_kind() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x0dd5_ba11_5eed_7777);
        for top_k in [8u32, 64, 2048] {
            let shape = indexer_shape(top_k);
            let block = shape.block as usize;
            let cells = shape.dense_limit() as usize * 3 + 700;
            let n_blocks = cells / block;
            let entries = cells.div_ceil(128);
            // Tables of mixed kinds: converted entries (bit 31) with exact ones at both ends and
            // one in the middle.
            let kinds: Vec<bool> =
                (0..entries).map(|e| !(e == 0 || e == entries / 2 || e + 2 >= entries)).collect();
            let table: Vec<u32> = kinds
                .iter()
                .enumerate()
                .map(|(e, &c)| e as u32 | if c { 1 << 31 } else { 0 })
                .collect();
            let kind_changes = kinds.windows(2).filter(|w| w[0] != w[1]).count() as u32;
            let table_b = gpu.words(&table);
            // Scores with many ties: a few levels only, zeros included, and a row of all zeros.
            let positions: Vec<usize> = (0..12).map(|i| cells - 1 - i).collect();
            let attn_rows: Vec<AttnRow> = positions
                .iter()
                .map(|&p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
                .collect();
            let n = attn_rows.len();
            let stride = n_blocks as u32;
            let mut scores = vec![0.0f32; n * n_blocks];
            for (row, chunk) in scores.chunks_exact_mut(n_blocks).enumerate() {
                let levels = [1u64, 2, 3, 5, 40, 1000][row % 6];
                for s in chunk.iter_mut() {
                    *s = if row == 7 { 0.0 } else { rng.below(levels) as f32 * 0.25 };
                }
            }
            let scores_b = gpu.floats(&scores);
            for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                let cap = shape.max_ranges(kind_changes);
                let selected = run_select(
                    &gpu,
                    shape,
                    rule,
                    &attn_rows,
                    &scores_b,
                    stride,
                    Some(&table_b),
                    cap,
                );
                for (row, &p) in positions.iter().enumerate() {
                    let want = select_cells(
                        rule,
                        &shape,
                        p + 1,
                        &scores[row * n_blocks..][..(p + 1) / block],
                    );
                    let [conv, exact] = &selected.cells[row];
                    assert!(
                        conv.iter().all(|&c| kinds[c as usize / 128]),
                        "a cell of an exact entry"
                    );
                    assert!(
                        exact.iter().all(|&c| !kinds[c as usize / 128]),
                        "a cell of a converted entry"
                    );
                    let mut all: Vec<u32> = conv.iter().chain(exact).copied().collect();
                    all.sort_unstable();
                    assert_eq!(all, want, "top_k {top_k}, row at cell {p}, {rule:?}");
                    // No range crosses from an entry of one kind into one of the other.
                    for triple in selected.triples[row].iter().flat_map(|l| l.as_chunks::<3>().0) {
                        let (a, b) = (triple[0] as usize / 128, (triple[1] as usize - 1) / 128);
                        assert!(kinds[a..=b].iter().all(|&k| k == kinds[a]));
                    }
                }
                // A capacity that is too small is reported, not overrun.
                let small = 2;
                let rows_b = gpu.bytes(&AttnRow::to_bytes(&attn_rows));
                let lists = gpu.empty(n as u64 * small * 12 + 64);
                let counts = gpu.empty(n as u64 * 16);
                unsafe {
                    gpu.q4
                        .select(
                            &gpu.stream,
                            shape,
                            rule,
                            rows_b.ptr(),
                            scores_b.ptr(),
                            Some(table_b.ptr()),
                            lists.ptr(),
                            counts.ptr(),
                            0,
                            n as u32,
                            stride,
                            small as u32,
                        )
                        .unwrap();
                }
                let counts = gpu.read_words(&counts, n * 4);
                for (row, c) in counts.as_chunks::<4>().0.iter().enumerate() {
                    let [conv, exact] = &selected.triples[row];
                    assert_eq!([c[0] as usize, c[2] as usize], [conv.len() / 3, exact.len() / 3]);
                }
                assert!(counts.as_chunks::<4>().0.iter().any(|c| u64::from(c[0] + c[2]) > small));
                let guard = gpu.read_bytes(&lists, n as u64 * small * 12, 64);
                assert!(guard.iter().all(|&b| b == 0xFF), "the lists were overrun");
            }
        }
        eprintln!("  {}: ties, kinds and capacity hold", gpu.name());
    }
}

// ---------------------------------------------------------------------------
// The hand-over to the attention kernels.

/// `ITEM_CONVERTED` of the attention plan: the item reads converted entries.
const ITEM_CONVERTED: u32 = 1;

/// The score of a block as the kernels sum it: each lane's chain of fused multiply-adds over its
/// values (`l`, `l + 32`, ...), the sum over the 32 lanes in the order of `ares_warp_sum`, and the
/// rectified sums over the heads in head order. The kernel of 4 heads of 128 at most runs its
/// chain over 4 values a lane whatever the key's width (zeros past it), the wider one over the
/// key's.
fn kernel_score(u: &[f32], key: &[f32], (ih, id): (usize, usize)) -> f32 {
    let lane_values = id / 32;
    let chain = if ih <= 4 && id <= 128 { 4 } else { lane_values };
    let mut score = 0.0f32;
    for e in 0..ih {
        let mut x = [0.0f32; 32];
        for (lane, x) in x.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            for k in 0..chain {
                let (a, b) = match k < lane_values {
                    true => (u[e * id + k * 32 + lane], key[k * 32 + lane]),
                    false => (0.0, 0.0),
                };
                dot = a.mul_add(b, dot);
            }
            *x = dot;
        }
        for offset in [16, 8, 4, 2, 1] {
            let before = x;
            for (lane, x) in x.iter_mut().enumerate() {
                *x = before[lane] + before[lane ^ offset];
            }
        }
        score += x[0].max(0.0);
    }
    score
}

/// Windows of 1 to 8 rows of one sequence, and a step of rows of two sequences between rows
/// within the dense limit, at the 35B's shape (4 heads of 128) and transformers' default for a
/// dense Qwen4 (16 of 256), from 4096 cells to the 35B's 1 048 576: every score is the bits of
/// `kernel_score` (the sums of the kernels before 2026-12-13, which scored one row per grid row
/// and read the keys once per row), and the selection of the device's scores is the reference's
/// under both rules, with a block of 1024 threads per row and, for more rows than the device
/// has multiprocessors, of 256.
#[test]
fn windows_score_and_select_as_one_row_at_a_time() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        eprintln!("  {}", gpu.name());
        let mut rng = Rng(0x0a5a_5e1e_c7ed_0013);
        let sms = device.info().multiprocessors as usize;
        for (width, cells, format) in [
            (NARROW, 4096usize, KeyFormat::F32),
            (NARROW, 131_072, KeyFormat::F32),
            (NARROW, 393_216, KeyFormat::F16),
            (NARROW, 1 << 20, KeyFormat::F32),
            (WIDE, 4096, KeyFormat::F32),
            (WIDE, 131_072, KeyFormat::F16),
            (WIDE, 1 << 20, KeyFormat::F32),
        ] {
            let shape = indexer_shape_of(width, 2048);
            let (ih, id, block) =
                (shape.n_head as usize, shape.key_dim as usize, shape.block as usize);
            let n_blocks = cells / block;
            let entries = cells.div_ceil(128);
            // One pool; the first sequence's entries in reverse order, the second's in order, so
            // that the same block of the two has another key.
            let keys: Vec<f32> = (0..n_blocks)
                .flat_map(|_| {
                    let scale = 0.2 + rng.unit().abs() * 2.0;
                    (0..id).map(|_| rng.unit() * scale).collect::<Vec<f32>>()
                })
                .collect();
            let stored: Vec<f32> = match format {
                KeyFormat::F32 => keys,
                KeyFormat::F16 => half_to_f32(&f32_to_half_bytes(&keys)),
            };
            let slot_bytes = shape.key_slot_bytes(format) as usize;
            let mut pool = vec![0u8; entries * slot_bytes];
            for slot in 0..entries {
                for b in 0..128 / block {
                    let j = slot * (128 / block) + b;
                    if j >= n_blocks {
                        break;
                    }
                    let key = &stored[j * id..(j + 1) * id];
                    let bytes = match format {
                        KeyFormat::F32 => {
                            key.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
                        }
                        KeyFormat::F16 => f32_to_half_bytes(key),
                    };
                    let at = slot * slot_bytes + b * bytes.len();
                    pool[at..at + bytes.len()].copy_from_slice(&bytes);
                }
            }
            // Sequence 0 at table 0 (slots reversed), sequence 1 at table `entries` (in order).
            let mut table: Vec<u32> = (0..entries as u32).rev().collect();
            table.extend(0..entries as u32);
            let (pool_b, table_b) = (gpu.bytes(&pool), gpu.words(&table));
            let key_of = |seq: usize, j: usize| -> &[f32] {
                let slot = table[seq * entries + j / (128 / block)] as usize;
                let at = slot * (128 / block) + j % (128 / block);
                &stored[at * id..(at + 1) * id]
            };

            let limit = shape.dense_limit() as usize;
            let mut launches: Vec<Vec<(usize, usize)>> =
                (1..=8).map(|w| (cells - w..cells).map(|p| (0, p)).collect()).collect();
            let mixed = [(0, cells - 3), (0, cells - 2), (1, cells - 9), (1, cells - 8)];
            let mut step = vec![(0, 5), (1, limit - 1)];
            step.extend(mixed);
            step.extend([(0, cells - 1), (1, limit), (1, cells - 1)]);
            launches.push(step);
            if cells <= 131_072 {
                // More rows than multiprocessors: the selection's blocks of 256 threads.
                launches.push((cells - sms - 5..cells).map(|p| (p % 2, p)).collect());
            }
            for rows in &launches {
                let attn_rows: Vec<AttnRow> = rows
                    .iter()
                    .map(|&(seq, p)| AttnRow {
                        table: (seq * entries) as u32,
                        pos: p as u32,
                        slot_base: 0,
                        n_slots: 0,
                    })
                    .collect();
                let n = attn_rows.len();
                let u = rng.floats(n * ih * id, 1.0);
                let (u_b, rows_b) = (gpu.floats(&u), gpu.bytes(&AttnRow::to_bytes(&attn_rows)));
                let stride = n_blocks as u32 + 1;
                let scores_b = gpu.empty(n as u64 * u64::from(stride) * 4);
                unsafe {
                    gpu.q4
                        .block_scores(
                            &gpu.stream,
                            shape,
                            format,
                            rows_b.ptr(),
                            u_b.ptr(),
                            None,
                            table_b.ptr(),
                            pool_b.ptr(),
                            scores_b.ptr(),
                            0,
                            n as u32,
                            stride,
                        )
                        .unwrap();
                }
                let scores = gpu.read(&scores_b, n * stride as usize);
                for (row, &(seq, p)) in rows.iter().enumerate() {
                    if p < limit {
                        continue;
                    }
                    let visible = (p + 1) / block;
                    // The first and last blocks and a sample between them.
                    let mut sample: Vec<usize> = (0..64.min(visible)).collect();
                    sample.extend(visible.saturating_sub(64)..visible);
                    sample.extend((0..256).map(|_| rng.below(visible as u64) as usize));
                    let ur = &u[row * ih * id..(row + 1) * ih * id];
                    for j in sample {
                        let want = kernel_score(ur, key_of(seq, j), (ih, id));
                        let got = scores[row * stride as usize + j];
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{ih} x {id}, {cells} cells, row {row} of {n} (cell {p}), block {j}: \
                             {got} against {want}"
                        );
                    }
                }
                for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                    let cap = shape.max_ranges(0);
                    let selected =
                        run_select(&gpu, shape, rule, &attn_rows, &scores_b, stride, None, cap);
                    for (row, &(_, p)) in rows.iter().enumerate() {
                        let row_scores = &scores[row * stride as usize..][..(p + 1) / block];
                        let want = select_cells(rule, &shape, p + 1, row_scores);
                        assert_eq!(selected.cells[row][0], want, "row at cell {p}, {rule:?}");
                    }
                }
            }
            eprintln!("    {ih} x {id}, {cells} cells, {format:?}: {} launches", launches.len());
        }
    }
}

/// The scores of rows with a weight for each head, most of them negative: 1K, 20K and 200K single
/// cells at Mistral 5 Nano's shape (4 heads of 128), 8 heads of 128, DeepSeek-V4.1's 32 of 128 and
/// blocks of four at 16 of 256; steps of 1, 3, 4 and 64 rows of two sequences, behind rows that the
/// launch leaves out. Every score is the definition's, a row's bits do not depend on the rows
/// beside it, and the cells picked from the scores are the best, the lower of equal ones first.
#[test]
fn weighted_heads_score_with_their_signs() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        eprintln!("  {}", gpu.name());
        let mut rng = Rng(0x0a5a_5e1e_c7ed_0411);
        for (width, cells, block, top_k, format) in [
            (NARROW, 1024usize, 1u32, 512u32, KeyFormat::F32),
            (NARROW, 20_000, 1, 2048, KeyFormat::F16),
            (NARROW, 200_000, 1, 2048, KeyFormat::F16),
            ((8, 128), 20_000, 1, 2048, KeyFormat::F16),
            ((32, 128), 20_000, 1, 512, KeyFormat::F16),
            (WIDE, 20_000, 4, 2048, KeyFormat::F32),
        ] {
            let shape = IndexerShape { block, ..indexer_shape_of(width, top_k) };
            let (ih, id) = (shape.n_head as usize, shape.key_dim as usize);
            let n_blocks = cells / block as usize;
            let bpe = 128 / block as usize;
            let entries = n_blocks.div_ceil(bpe);
            let random = rng.floats(entries * bpe * id, 1.0);
            let (stored, pool_b) = match format {
                KeyFormat::F32 => (random.clone(), gpu.floats(&random)),
                KeyFormat::F16 => {
                    let halves = f32_to_half_bytes(&random);
                    (half_to_f32(&halves), gpu.bytes(&halves))
                }
            };
            // Sequence 0 has the pool's slots in reverse, sequence 1 in order.
            let table: Vec<u32> = (0..entries as u32).rev().chain(0..entries as u32).collect();
            let table_b = gpu.words(&table);
            let key_of = |seq: usize, j: usize| -> &[f32] {
                let at = table[seq * entries + j / bpe] as usize * bpe + j % bpe;
                &stored[at * id..(at + 1) * id]
            };
            let stride = n_blocks as u32 + 3;
            let before = 3; // rows of the step in front of the launch's
            for n in [1usize, 3, 4, 64] {
                let of = |row: usize| (row % 4 / 2, cells - 1 - row);
                let attn_rows: Vec<AttnRow> = (0..before + n)
                    .map(|row| {
                        let (seq, pos) = of(row);
                        let table = (seq * entries) as u32;
                        AttnRow { table, pos: pos as u32, slot_base: 0, n_slots: 0 }
                    })
                    .collect();
                let u = rng.floats((before + n) * ih * id, 1.0);
                let weights = head_weights(&mut rng, before + n, ih);
                let rows_b = gpu.bytes(&AttnRow::to_bytes(&attn_rows));
                let (u_b, weights_b) = (gpu.floats(&u), gpu.floats(&weights));
                let run = |row0: usize, rows: usize| {
                    let scores = gpu.empty(rows as u64 * u64::from(stride) * 4);
                    unsafe {
                        gpu.q4
                            .block_scores(
                                &gpu.stream,
                                shape,
                                format,
                                rows_b.ptr(),
                                u_b.ptr(),
                                Some(weights_b.ptr()),
                                table_b.ptr(),
                                pool_b.ptr(),
                                scores.ptr(),
                                row0 as u32,
                                rows as u32,
                                stride,
                            )
                            .unwrap();
                    }
                    scores
                };
                let scores_b = run(before, n);
                let scores = gpu.read(&scores_b, n * stride as usize);
                let (mut worst, mut negative, mut seen) = (0.0f64, 0, 0);
                for i in 0..n {
                    let (seq, pos) = of(before + i);
                    let got = &scores[i * stride as usize..][..(pos + 1) / block as usize];
                    negative += got.iter().filter(|s| **s < 0.0).count();
                    seen += got.len();
                    let row = before + i;
                    let (ur, wr) = (&u[row * ih * id..][..ih * id], &weights[row * ih..][..ih]);
                    let step = if n <= 4 { 1.max(got.len() / 5000) } else { got.len() / 100 };
                    let largest = got.iter().fold(0.0f32, |a, s| a.max(s.abs()));
                    for j in (0..got.len()).step_by(step).chain([got.len() - 1]) {
                        let want = cell_score(ur, Some(wr), key_of(seq, j));
                        worst = worst.max((f64::from(got[j]) - want).abs() / f64::from(largest));
                    }
                    if i < 5 {
                        let alone = gpu.read(&run(row, 1), got.len());
                        assert!(
                            got.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{ih} x {id}, {cells} cells: row {i} of {n} is another alone"
                        );
                    }
                }
                // The kernels for a step of many rows round the queries to f16, and give a row
                // the same bits whatever rows are beside it.
                let many = |row0: usize, rows: usize, weights: Option<ares_cuda::DevicePtr>| {
                    let scores = gpu.empty(rows as u64 * u64::from(stride) * 4);
                    scores.write(0, &vec![0xC3; rows * stride as usize * 4]).unwrap();
                    let began = std::time::Instant::now();
                    unsafe {
                        gpu.q4
                            .block_scores_of_many(
                                &gpu.stream,
                                shape,
                                format,
                                rows_b.ptr(),
                                u_b.ptr(),
                                weights,
                                table_b.ptr(),
                                pool_b.ptr(),
                                scores.ptr(),
                                row0 as u32,
                                rows as u32,
                                stride,
                            )
                            .unwrap();
                    }
                    gpu.stream.synchronize().unwrap();
                    (scores, began.elapsed().as_secs_f64() * 1e3)
                };
                let (many_b, _) = many(before, n, Some(weights_b.ptr()));
                let ms = (0..5)
                    .map(|_| many(before, n, Some(weights_b.ptr())).1)
                    .fold(f64::INFINITY, f64::min);
                gpu.stream.synchronize().unwrap();
                let few = (0..5)
                    .map(|_| {
                        let began = std::time::Instant::now();
                        let _scores = run(before, n);
                        gpu.stream.synchronize().unwrap();
                        began.elapsed().as_secs_f64() * 1e3
                    })
                    .fold(f64::INFINITY, f64::min);
                let of_many = gpu.read(&many_b, n * stride as usize);
                let plain = gpu.read(&many(before, n, None).0, n * stride as usize);
                let untouched = f32::from_bits(0xC3C3_C3C3).to_bits();
                let mut worst_of_many = 0.0f64;
                for i in 0..n {
                    let (seq, pos) = of(before + i);
                    let len = (pos + 1) / block as usize;
                    let row = &of_many[i * stride as usize..][..stride as usize];
                    assert!(row[len..].iter().all(|s| s.to_bits() == untouched), "past the row");
                    let largest = row[..len].iter().fold(0.0f32, |a, s| a.max(s.abs()));
                    let at = before + i;
                    let (ur, wr) = (&u[at * ih * id..][..ih * id], &weights[at * ih..][..ih]);
                    let top =
                        plain[i * stride as usize..][..len].iter().fold(0.0f32, |a, s| a.max(*s));
                    for j in (0..len).step_by(len / 100).chain([len - 1]) {
                        let want = cell_score(ur, Some(wr), key_of(seq, j));
                        let off = (f64::from(row[j]) - want).abs() / f64::from(largest);
                        let one = cell_score(ur, None, key_of(seq, j));
                        let other = (f64::from(plain[i * stride as usize + j]) - one).abs();
                        worst_of_many = worst_of_many.max(off).max(other / f64::from(top));
                    }
                    if i % 7 == 3 {
                        let alone = gpu.read(&many(at, 1, Some(weights_b.ptr())).0, len);
                        assert!(
                            row.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{ih} x {id}, {cells} cells: row {i} of {n} is another alone"
                        );
                    }
                }
                eprintln!(
                    "    for many rows: off by {worst_of_many:.1e}, {ms:.2} ms, for few {few:.2}"
                );
                assert!(worst_of_many < 5e-4, "{worst_of_many}");
                let share = 100.0 * negative as f64 / seen as f64;
                eprintln!(
                    "    {ih} x {id}, {cells} cells, {format:?}, {n} rows: off by {worst:.1e}, \
                     {share:.0} % negative"
                );
                assert!(worst < 1e-6, "{worst}");
                assert!(n < 3 || share > 40.0, "a test of few negative scores: {share} %");
                let rule = SelectionRule::CellBudget;
                let cap = shape.max_ranges(0);
                let launched = &attn_rows[before..];
                let selected =
                    run_select(&gpu, shape, rule, launched, &scores_b, stride, None, cap);
                for (i, row) in launched.iter().enumerate() {
                    let len = row.pos as usize + 1;
                    let got = &scores[i * stride as usize..][..len / block as usize];
                    let want = select_cells(rule, &shape, len, got);
                    assert_eq!(selected.cells[i][0], want, "row {i} of {n}, {cells} cells");
                }
            }
        }
    }
}

/// The selection at the lengths where it changes how a thread holds its scores (8, 16 and 32 a
/// thread in registers, then read again on every pass), with blocks of 1024 threads (rows up to
/// the multiprocessors) and of 256 (more rows), on scores with many ties and spread ones: the
/// cells are the reference's under both rules.
#[test]
fn the_selection_holds_where_its_paths_change() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x0a5a_5e1e_c7ed_0014);
        let sms = device.info().multiprocessors as usize;
        let shape = indexer_shape(2048);
        let block = shape.block as usize;
        // Blocks of 1024 threads take a few rows when the stride is past what 256 hold in
        // registers (8192 blocks): a longer stride than the rows' brings shorter rows to them.
        // Blocks of 256 take many rows, or a few rows within that stride.
        for (threads, n_rows, long) in
            [(1024usize, 3usize, true), (256, sms + 1, false), (256, 3, false)]
        {
            let mut lengths = Vec::new();
            for per in [8usize, 16, 32] {
                for blocks in [per * threads, per * threads + 1] {
                    lengths.extend([blocks * block, blocks * block + 3]);
                }
            }
            for cells in lengths {
                let n_blocks = cells / block;
                let stride = if long { n_blocks.max(256 * 32 + 1) } else { n_blocks };
                let positions: Vec<usize> = (0..n_rows).map(|i| cells - 1 - (i % 4)).collect();
                let attn_rows: Vec<AttnRow> = positions
                    .iter()
                    .map(|&p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
                    .collect();
                let mut scores = vec![0.0f32; n_rows * stride];
                for (row, chunk) in scores.chunks_exact_mut(stride).enumerate() {
                    let levels = [0u64, 2, 3, 700][row % 4];
                    for s in chunk.iter_mut() {
                        *s = match levels {
                            0 => rng.unit().abs(),
                            _ => rng.below(levels) as f32 * 0.25,
                        };
                    }
                }
                let scores_b = gpu.floats(&scores);
                for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                    let cap = shape.max_ranges(0);
                    let selected = run_select(
                        &gpu,
                        shape,
                        rule,
                        &attn_rows,
                        &scores_b,
                        stride as u32,
                        None,
                        cap,
                    );
                    for (row, &p) in positions.iter().enumerate() {
                        let row_scores = &scores[row * stride..][..(p + 1) / block];
                        let want = select_cells(rule, &shape, p + 1, row_scores);
                        assert_eq!(
                            selected.cells[row][0], want,
                            "{n_rows} rows, row at cell {p}, {rule:?}"
                        );
                    }
                }
            }
        }
        // Long rows picked in chunks (#300): a launch of few rows whose stride is past 32 768
        // blocks, rows of other lengths beside the longest (at the edge of the chunks, in
        // registers, within the dense limit, past it by little), and chunks of many lengths; ties
        // of few levels.
        for longest in [32_770usize, 98_311, 196_608] {
            let lengths = [longest, longest - 5, 32_769, 32_768, 8193, 3000, 600, 400];
            for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                let positions: Vec<usize> =
                    lengths.iter().enumerate().map(|(i, &b)| b * block + (i % block)).collect();
                let attn_rows: Vec<AttnRow> = positions
                    .iter()
                    .map(|&p| AttnRow { table: 0, pos: p as u32, slot_base: 0, n_slots: 0 })
                    .collect();
                let stride = longest + 1;
                let mut scores = vec![0.0f32; lengths.len() * stride];
                for (row, chunk) in scores.chunks_exact_mut(stride).enumerate() {
                    let levels = [0u64, 2, 3, 700][row % 4];
                    for s in chunk.iter_mut() {
                        *s = match levels {
                            0 => rng.unit().abs(),
                            _ => rng.below(levels) as f32 * 0.25,
                        };
                    }
                }
                let scores_b = gpu.floats(&scores);
                let cap = shape.max_ranges(0);
                let selected =
                    run_select(&gpu, shape, rule, &attn_rows, &scores_b, stride as u32, None, cap);
                for (row, &p) in positions.iter().enumerate() {
                    let row_scores = &scores[row * stride..][..(p + 1) / block];
                    let want = select_cells(rule, &shape, p + 1, row_scores);
                    assert_eq!(
                        selected.cells[row][0], want,
                        "chunks: longest {longest} blocks, row at cell {p}, {rule:?}"
                    );
                }
            }
        }
        eprintln!("  {}: the selection holds at the edges of its paths", gpu.name());
    }
}

/// 2048 picks from long rows of single cells: the chunks leave more candidates than the last
/// kernel holds from 131 073 cells on, and rounds pick among them first. The longest row at each
/// edge, shorter rows beside it that need fewer rounds or none, scores of few levels (most ties
/// lie across the chunks) and spread ones: the picks are the reference's.
#[test]
fn the_selection_picks_long_rows_in_rounds() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x0a5a_5e1e_c7ed_2048);
        let shape = IndexerShape { block: 1, ..indexer_shape(2048) };
        for longest in ROUND_EDGES {
            let (lengths, scores) = long_rows(&mut rng, longest);
            let attn_rows: Vec<AttnRow> = lengths
                .iter()
                .map(|&n| AttnRow { table: 0, pos: n as u32 - 1, slot_base: 0, n_slots: 0 })
                .collect();
            let scores_b = gpu.floats(&scores);
            for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                let selected = run_select(
                    &gpu,
                    shape,
                    rule,
                    &attn_rows,
                    &scores_b,
                    longest as u32,
                    None,
                    shape.max_ranges(0),
                );
                for (row, &n) in lengths.iter().enumerate() {
                    let want = best(&scores[row * longest..][..n], 2048);
                    assert_eq!(
                        selected.cells[row][0], want,
                        "longest {longest} cells, row {row} of {n}, {rule:?}"
                    );
                }
            }
        }
        eprintln!("  {}: the picks of long rows are the best of all rounds", gpu.name());
    }
}

/// Scores of both signs, as an indexer with a weight for each head gives them, in rows of blocks
/// of one cell and of four: 512 picks of 1K cells and 2048 of 20K and 200K, a few rows and more
/// than the device has multiprocessors. The picks are the best by value, `0.0` and `-0.0` one
/// value, and of equal scores the lower cell.
#[test]
fn the_selection_orders_scores_of_both_signs() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x0a5a_5e1e_c7ed_1000);
        let sms = device.info().multiprocessors as usize;
        for (cells, top_k, block) in [
            (1024usize, 512u32, 1u32),
            (20_000, 2048, 1),
            (200_000, 2048, 1),
            (20_000, 2048, 4),
            (200_000, 2048, 4),
        ] {
            let shape = IndexerShape { block, ..indexer_shape(top_k) };
            let stride = cells / block as usize;
            let picks = (top_k / block) as usize;
            let kinds = signed_rows(&mut rng, stride, picks);
            for n_rows in [kinds.len(), sms + kinds.len()] {
                let attn_rows: Vec<AttnRow> = (0..n_rows)
                    .map(|i| AttnRow {
                        table: 0,
                        pos: (cells - 1 - i % 7) as u32,
                        slot_base: 0,
                        n_slots: 0,
                    })
                    .collect();
                let scores: Vec<f32> =
                    (0..n_rows).flat_map(|i| kinds[i % kinds.len()].1.iter().copied()).collect();
                let scores_b = gpu.floats(&scores);
                for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                    let selected = run_select(
                        &gpu,
                        shape,
                        rule,
                        &attn_rows,
                        &scores_b,
                        stride as u32,
                        None,
                        shape.max_ranges(0),
                    );
                    for (i, row) in attn_rows.iter().enumerate() {
                        let (what, scores) = &kinds[i % kinds.len()];
                        let n = row.pos as usize + 1;
                        let seen = &scores[..n / block as usize];
                        let want = select_cells(rule, &shape, n, seen);
                        assert_eq!(
                            selected.cells[i][0], want,
                            "{what}: {n} cells in blocks of {block}, row {i} of {n_rows}, {rule:?}"
                        );
                        if block == 1 {
                            assert_eq!(want, best(seen, picks), "one rule for single cells");
                        }
                    }
                }
            }
        }
        eprintln!("  {}: scores of both signs are in order", gpu.name());
    }
}

#[test]
fn selected_lists_reach_the_attention_kernels() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let attention = AttentionKernels::load(device).unwrap();
        eprintln!("  {}", gpu.name());
        // A short sequence, every entry its own.
        let positions = [1499, 1498, 1497, 1496, 700, 68, 40];
        lists_reach_the_attention(&gpu, &attention, 1500, &positions, &|_| true);
        // Past 8192 pages of 128 cells (#236): positions past 2^20 and table entries past 2048,
        // 4096 and 8192. Entries near those pages and at both ends are their own; every other
        // entry names one shared converted entry with keys too small to be selected, so that
        // the pools stay small and the budget goes to the entries past the pages.
        let cells = 8192 * 128 + 300usize;
        let own = |e: usize| {
            [0, 2047, 2048, 4095, 4096, 8191, 8192].contains(&e) || e + 2 >= cells.div_ceil(128)
        };
        let positions = [
            cells - 1,
            cells - 2,
            8192 * 128 + 7,
            4096 * 128 + 5,
            4096 * 128 - 1,
            2048 * 128 + 3,
            40,
        ];
        let selected = lists_reach_the_attention(&gpu, &attention, cells, &positions, &own);
        for page in [2048u32, 4096, 8192] {
            let past = |c: &u32| (page * 128..(page + 1) * 128).contains(c);
            assert!(selected.iter().flatten().any(past), "nothing selected in page {page}");
        }
    }
}

/// Builds a sequence of `cells` cells, scores and selects the rows at `positions` and hands
/// their lists to the attention kernels, then compares the plan's pieces with the selection
/// rule and the output with an f64 attention over the selected cells. The entries for which
/// `own` is false all name one shared converted entry, which holds the K, V and pooled keys
/// of entry 1 (scaled down, so that they lose to the others). Returns every row's cells.
fn lists_reach_the_attention(
    gpu: &Gpu,
    attention: &AttentionKernels,
    cells: usize,
    positions: &[usize],
    own: &dyn Fn(usize) -> bool,
) -> Vec<Vec<u32>> {
    {
        let mut rng = Rng(0xa77e_17d0_0000_0b0b ^ cells as u64);
        // A small budget, so that every selected cell weighs enough to be seen in the output.
        let shape = indexer_shape(64);
        let (id, ih, block) = (shape.key_dim as usize, shape.n_head as usize, shape.block as usize);
        let (hd, kv_heads, g) = (128usize, 2usize, 4usize);
        let geo = CacheGeometry {
            k: CacheFormat::F16,
            v: CacheFormat::F16,
            head_dim: hd as u32,
            kv_heads: kv_heads as u32,
            kv_total: kv_heads as u32,
            first_kv_head: 0,
            q_per_kv: g as u32,
        };
        let entries = cells.div_ceil(128);
        // The first entry and the two newest are exact, the others converted.
        let kinds: Vec<bool> = (0..entries).map(|e| !(e == 0 || e + 2 >= entries)).collect();
        // The entry whose K, V and keys a shared entry holds.
        let shared = (0..entries).find(|&e| !own(e));
        assert!(shared.is_none_or(|e| (e..entries).all(|e| own(e) || kinds[e])));
        let (mut n_conv, mut n_exact) = (0u32, 0u32);
        let mut shared_word = None;
        let table: Vec<u32> = (0..entries)
            .map(|e| {
                if !own(e)
                    && let Some(word) = shared_word
                {
                    return word;
                }
                let converted = kinds[e];
                let counter = if converted { &mut n_conv } else { &mut n_exact };
                *counter += 1;
                let word = (*counter - 1) | if converted { 1 << 31 } else { 0 };
                if !own(e) {
                    shared_word = Some(word);
                }
                word
            })
            .collect();
        // The cell whose K and V cell `c` reads, and the cells appended: those of the own
        // entries and of the one shared entry.
        let source = |c: usize| match shared {
            Some(e) if !own(c / 128) => e * 128 + c % 128,
            _ => c,
        };
        let stored: Vec<u32> =
            (0..cells as u32).filter(|&c| source(c as usize) == c as usize).collect();
        let at = |c: usize| stored.binary_search(&(source(c) as u32)).unwrap();
        let table_b = gpu.words(&table);
        let exact_pool = gpu.empty(geo.exact_entry_bytes() * u64::from(n_exact));
        let conv_pool = gpu.empty(geo.converted_entry_bytes() * u64::from(n_conv));

        // The sequence's K and V, appended by the attention module's own kernel.
        let k = rng.floats(stored.len() * kv_heads * hd, 1.0);
        let v = rng.floats(stored.len() * kv_heads * hd, 1.0);
        let all_rows: Vec<AttnRow> =
            stored.iter().map(|&pos| AttnRow { table: 0, pos, slot_base: 0, n_slots: 0 }).collect();
        let (k_b, v_b) = (gpu.floats(&k), gpu.floats(&v));
        let all_rows_b = gpu.bytes(&AttnRow::to_bytes(&all_rows));
        let status = gpu.words(&[0]);
        unsafe {
            attention
                .append(
                    &gpu.stream,
                    &geo,
                    all_rows_b.ptr(),
                    stored.len() as u32,
                    k_b.ptr(),
                    v_b.ptr(),
                    table_b.ptr(),
                    exact_pool.ptr(),
                    conv_pool.ptr(),
                    ares_cuda::DevicePtr::NULL,
                    ares_cuda::DevicePtr::NULL,
                    status.ptr(),
                )
                .unwrap();
        }
        assert_eq!(gpu.read_words(&status, 1), [0], "the append reported a problem");
        // What is stored is f16.
        let k16 = half_to_f32(&f32_to_half_bytes(&k));
        let v16 = half_to_f32(&f32_to_half_bytes(&v));

        // Pooled keys of every block, in a pool of their own, in slots of reverse order; a
        // shared entry's keys are in slot 0.
        let n_blocks = cells / block;
        let own_entries = (0..entries).filter(|&e| own(e)).count();
        let n_key_slots = own_entries + usize::from(shared.is_some());
        let mut next = n_key_slots;
        let key_slots: Vec<u32> = (0..entries)
            .map(|e| {
                if own(e) {
                    next -= 1;
                    next as u32
                } else {
                    0
                }
            })
            .collect();
        let slot_bytes = shape.key_slot_bytes(KeyFormat::F32) as usize;
        let mut pool = vec![0u8; n_key_slots * slot_bytes];
        for (e, &slot) in key_slots.iter().enumerate() {
            if !own(e) && Some(e) != shared {
                continue;
            }
            let scale = if own(e) { 1.0 } else { 0.01 };
            let keys = rng.floats(32 * id, scale);
            let at = slot as usize * slot_bytes;
            for (i, value) in keys.iter().enumerate() {
                pool[at + i * 4..at + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let (key_pool, key_table) = (gpu.bytes(&pool), gpu.words(&key_slots));

        // The rows of the step: the newest cells, some in the middle, one within the dense
        // limit (all of its cells are in the first, exact entry).
        let n = positions.len();
        let (pc, pe) = (3u32, 2u32);
        let pieces = pc + pe;
        let cap = shape.max_ranges(2);
        let heads = kv_heads as u32;
        let mut plan = Plan {
            rows: positions
                .iter()
                .enumerate()
                .map(|(row, &p)| AttnRow {
                    table: 0,
                    pos: p as u32,
                    slot_base: row as u32 * pieces,
                    n_slots: pieces,
                })
                .collect(),
            row_ids: (0..n as u32).collect(),
            device_ranges: n * cap as usize * 3,
            state_slots: n as u32 * pieces,
            needs_merge: true,
            ..Plan::default()
        };
        for (flags, count, slot0) in [(ITEM_CONVERTED, pc, 0), (0, pe, pc)] {
            let start = plan.items.len();
            for row in 0..n as u32 {
                for piece in 0..count {
                    for kv_head in 0..heads {
                        plan.items.push(AttnItem {
                            table: 0,
                            row0: row,
                            n_rows: 1,
                            kv_head,
                            flags,
                            slot: slot0 + piece,
                            ..AttnItem::default()
                        });
                    }
                }
            }
            plan.groups.push((AttnShape::for_vecs(g as u32), start..plan.items.len()));
        }
        let hands: Vec<ListHandOver> = (0..n as u32)
            .map(|row| ListHandOver {
                ranges_off: row * cap * 3,
                item_conv: row * pc * heads,
                pieces_conv: pc,
                item_exact: n as u32 * pc * heads + row * pe * heads,
                pieces_exact: pe,
                kv_heads: heads,
            })
            .collect();
        let layout = plan.layout();
        let mut plan_bytes = vec![0u8; layout.bytes as usize];
        plan.write(&mut plan_bytes);
        let plan_b = gpu.bytes(&plan_bytes);
        let buffers = unsafe { plan.on_device(plan_b.ptr()) };

        let u = rng.floats(n * ih * id, 1.0);
        let q = rng.floats(n * kv_heads * g * hd, 4.0);
        let (u_b, q_b) = (gpu.floats(&u), gpu.floats(&q));
        let stride = n_blocks as u32;
        let scores_b = gpu.empty(n as u64 * u64::from(stride) * 4);
        // The scores as the block scores wrote them: the selection uses the long rows' up.
        let scores_kept = gpu.empty(scores_b.len());
        let counts = gpu.empty(n as u64 * 16);
        let hands_b = gpu.bytes(&ListHandOver::to_bytes(&hands));
        let out = gpu.empty((n * kv_heads * g * hd * 4) as u64);
        let scratch = gpu.empty(plan.state_bytes(&geo));
        let rows_ptr = plan_b.ptr().offset(layout.rows);
        let ranges_ptr = plan_b.ptr().offset(layout.ranges);
        unsafe {
            gpu.q4
                .block_scores(
                    &gpu.stream,
                    shape,
                    KeyFormat::F32,
                    rows_ptr,
                    u_b.ptr(),
                    None,
                    key_table.ptr(),
                    key_pool.ptr(),
                    scores_b.ptr(),
                    0,
                    n as u32,
                    stride,
                )
                .unwrap();
            gpu.stream.copy(scores_kept.ptr(), scores_b.ptr(), scores_b.len() as usize).unwrap();
            gpu.q4
                .select(
                    &gpu.stream,
                    shape,
                    SelectionRule::CellBudget,
                    rows_ptr,
                    scores_b.ptr(),
                    Some(table_b.ptr()),
                    ranges_ptr,
                    counts.ptr(),
                    0,
                    n as u32,
                    stride,
                    cap,
                )
                .unwrap();
            gpu.q4
                .hand_over(
                    &gpu.stream,
                    hands_b.ptr(),
                    counts.ptr(),
                    ranges_ptr,
                    plan_b.ptr().offset(layout.items),
                    n as u32,
                )
                .unwrap();
            attention
                .attend(
                    &gpu.stream,
                    &geo,
                    &buffers,
                    &AttendBuffers {
                        tables: table_b.ptr(),
                        exact_pool: exact_pool.ptr(),
                        converted_pool: conv_pool.ptr(),
                        far_pool: ares_cuda::DevicePtr::NULL,
                        far_in_host: false,
                        far_map: ares_cuda::DevicePtr::NULL,
                        far_blocks: ares_cuda::DevicePtr::NULL,
                        q: q_b.ptr(),
                        gate: None,
                        out: out.ptr(),
                        scratch: scratch.ptr(),
                    },
                    1.0 / (hd as f32).sqrt(),
                )
                .unwrap();
        }

        // The plan on the device: the pieces of a row cover exactly the cells the rule selects,
        // each in entries of its item's kind, the same for every KV head.
        let scores = gpu.read(&scores_kept, n * stride as usize);
        let after = gpu.read_bytes(&plan_b, 0, layout.bytes as usize);
        let word = |at: usize| u32::from_le_bytes(after[at..at + 4].try_into().unwrap());
        let mut empty_pieces = 0;
        let mut selected = Vec::new();
        for (row, &p) in positions.iter().enumerate() {
            let want = select_cells(
                SelectionRule::CellBudget,
                &shape,
                p + 1,
                &scores[row * stride as usize..][..(p + 1) / block],
            );
            let mut got = Vec::new();
            for (kind, hand_item, count) in
                [(true, hands[row].item_conv, pc), (false, hands[row].item_exact, pe)]
            {
                for piece in 0..count {
                    let mut per_head = Vec::new();
                    for head in 0..heads {
                        let at = layout.items as usize
                            + (hand_item + piece * heads + head) as usize * 48;
                        let (off, n_ranges, total) = (word(at + 16), word(at + 20), word(at + 24));
                        let triples: Vec<u32> = (0..n_ranges * 3)
                            .map(|i| word(layout.ranges as usize + (off + i) as usize * 4))
                            .collect();
                        per_head.push(cells_of(&triples, total));
                    }
                    assert!(per_head.windows(2).all(|w| w[0] == w[1]));
                    assert!(per_head[0].iter().all(|&c| kinds[c as usize / 128] == kind));
                    empty_pieces += usize::from(per_head[0].is_empty());
                    got.extend_from_slice(&per_head[0]);
                }
            }
            got.sort_unstable();
            assert_eq!(got, want, "row at cell {p}");
            selected.push(want);
        }

        // The attention of the selected cells, in f64 over the stored f16 values.
        let got = gpu.read(&out, n * kv_heads * g * hd);
        let mut worst = 0.0f64;
        for (row, cells) in selected.iter().enumerate() {
            for head in 0..kv_heads * g {
                let b = head / g;
                let qh = &q[(row * kv_heads * g + head) * hd..][..hd];
                let logits: Vec<f64> = cells
                    .iter()
                    .map(|&c| {
                        let key = &k16[(at(c as usize) * kv_heads + b) * hd..][..hd];
                        qh.iter().zip(key).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut want = vec![0.0f64; hd];
                for (&c, w) in cells.iter().zip(&weights) {
                    let value = &v16[(at(c as usize) * kv_heads + b) * hd..][..hd];
                    for (o, &x) in want.iter_mut().zip(value) {
                        *o += w / total * f64::from(x);
                    }
                }
                worst = worst.max(rel_max(&got[(row * kv_heads * g + head) * hd..][..hd], &want));
            }
        }
        report(
            &format!(
                "attention over device-made lists of {cells} cells rel_max ({empty_pieces} \
                 empty pieces)"
            ),
            worst,
        );
        assert!(empty_pieces > 0, "the test should cover pieces without cells");
        assert!(worst < 6e-3, "{worst}");
        selected
    }
}

// ---------------------------------------------------------------------------
// The hashed n-gram embedding.

const NGRAM_REAL: NgramShape = NgramShape {
    n_stream: 4,
    n_embd: 2560,
    heads: 16,
    row_dim: 160,
    ty: GgmlType::IQ4_NL,
    factor: 1.0,
    conv_kernel: 4,
    dilation: 3,
};
const NGRAM_SMALL: NgramShape = NgramShape {
    n_stream: 3,
    n_embd: 96,
    heads: 3,
    row_dim: 32,
    ty: GgmlType::IQ4_NL,
    factor: 1.0,
    conv_kernel: 3,
    dilation: 2,
};

/// The table rows of the n-gram block in every weight type: rows of 256 values (every
/// type's block divides them), decoded as `ares_quant::dequantize` decodes them, up to the
/// last bit of a value of a type with an offset (`d * q + m`, which the device may fuse).
#[test]
fn the_ngram_rows_of_every_weight_type_are_decoded() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x51c3_0d2a_77e4_9b01);
        for ty in TYPES {
            let shape = NgramShape {
                n_stream: 2,
                n_embd: 512,
                heads: 2,
                row_dim: 256,
                ty,
                factor: 1.0,
                conv_kernel: 4,
                dilation: 3,
            };
            let rows = 3usize;
            let n = shape.n_embd as usize;
            let values = rows * n;
            let fetched = random_blocks(&mut rng, ty, values / ty.block_values() as usize);
            assert_eq!(fetched.len(), rows * shape.fetched_row_bytes() as usize);
            let mut want = vec![0.0f32; values];
            ares_quant::dequantize(ty, &fetched, &mut want).unwrap();
            let fetched_b = gpu.bytes(&fetched);
            let emb_b = gpu.empty((values * 4) as u64);
            unsafe {
                gpu.q4
                    .ngram_decode(&gpu.stream, shape, fetched_b.ptr(), emb_b.ptr(), rows as u32)
                    .unwrap();
            }
            let got = gpu.read(&emb_b, values);
            let scale = want.iter().filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 2e-6 * scale, "{ty} value {i}: {g} for {w}");
            }
        }
    }
}

#[test]
fn the_ngram_rows_are_decoded_and_gated() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x9e37_79b9_0000_4242);
        let (mut worst_decode, mut worst_gate, mut worst_gated, mut worst_nrm) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (shape, rows) in [(NGRAM_REAL, 1usize), (NGRAM_SMALL, 7), (NGRAM_REAL, 19)] {
            let (hc, n) = (shape.n_stream as usize, shape.n_embd as usize);
            let d = hc * n;
            // Fetched rows: IQ4_NL blocks with random scales and nibbles.
            let n_blocks = rows * n / 32;
            assert_eq!(n_blocks * 18, rows * shape.fetched_row_bytes() as usize);
            let mut fetched = Vec::with_capacity(n_blocks * 18);
            for _ in 0..n_blocks {
                fetched.extend(f32_to_half_bytes(&[rng.unit() * 0.02]));
                fetched.extend((0..16).map(|_| rng.next() as u8));
            }
            let mut want = vec![0.0f32; rows * n];
            ares_quant::dequantize(GgmlType::IQ4_NL, &fetched, &mut want).unwrap();
            let fetched_b = gpu.bytes(&fetched);
            let emb_b = gpu.empty((rows * n * 4) as u64);
            unsafe {
                gpu.q4
                    .ngram_decode(&gpu.stream, shape, fetched_b.ptr(), emb_b.ptr(), rows as u32)
                    .unwrap();
            }
            let want64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
            worst_decode = worst_decode.max(rel_max(&gpu.read(&emb_b, rows * n), &want64));

            // The gate, with some streams whose key is nearly orthogonal to the residual.
            let key = rng.floats(rows * d, 2.0);
            let value = rng.floats(rows * n, 1.5);
            let r = rng.floats(rows * d, 3.0);
            let (nk, nq, nc) = (rng.floats(d, 1.5), rng.floats(d, 1.5), rng.floats(d, 1.5));
            let bufs = [&key, &value, &r, &nk, &nq, &nc].map(|x| gpu.floats(x));
            let gated_b = gpu.empty((rows * d * 4) as u64);
            let nrm_b = gpu.empty((rows * d * 4) as u64);
            let gate_b = gpu.empty((rows * hc * 4) as u64);
            unsafe {
                gpu.q4
                    .ngram_gate(
                        &gpu.stream,
                        shape,
                        EPS,
                        bufs[0].ptr(),
                        bufs[1].ptr(),
                        bufs[2].ptr(),
                        bufs[3].ptr(),
                        bufs[4].ptr(),
                        bufs[5].ptr(),
                        gated_b.ptr(),
                        nrm_b.ptr(),
                        Some(gate_b.ptr()),
                        rows as u32,
                    )
                    .unwrap();
            }
            let (mut want_gate, mut want_gated, mut want_nrm) =
                (Vec::new(), Vec::new(), Vec::new());
            for t in 0..rows {
                for c in 0..hc {
                    let (at, w) = (t * d + c * n, c * n);
                    let kn = to_f32(&rms_norm(&key[at..at + n], &nk[w..w + n], EPS));
                    let qn = to_f32(&rms_norm(&r[at..at + n], &nq[w..w + n], EPS));
                    let s =
                        kn.iter().zip(&qn).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
                            / (n as f64).sqrt();
                    let sign = if s > 0.0 {
                        1.0
                    } else if s < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let g = sigmoid(sign * s.abs().max(1e-6).sqrt()) as f32;
                    want_gate.push(f64::from(g));
                    let gated: Vec<f32> = value[t * n..(t + 1) * n]
                        .iter()
                        .map(|&v| (f64::from(v) * f64::from(g)) as f32)
                        .collect();
                    want_nrm.extend(rms_norm(&gated, &nc[w..w + n], EPS));
                    want_gated.extend(gated.iter().map(|&v| f64::from(v)));
                }
            }
            worst_gate = worst_gate.max(rel_max(&gpu.read(&gate_b, rows * hc), &want_gate));
            worst_gated = worst_gated.max(rel_max(&gpu.read(&gated_b, rows * d), &want_gated));
            worst_nrm = worst_nrm.max(rel_max(&gpu.read(&nrm_b, rows * d), &want_nrm));
        }
        eprintln!("  {}", gpu.name());
        report("n-gram decode rel_max", worst_decode);
        report("n-gram gate rel_max", worst_gate);
        report("n-gram gated value rel_max", worst_gated);
        report("n-gram normed gated value rel_max", worst_nrm);
        assert!(worst_decode == 0.0, "{worst_decode}");
        assert!(worst_gate < 2e-6 && worst_gated < 2e-6 && worst_nrm < 2e-6);
    }
}

/// Steps of two sequences through the window and the commit of the n-gram convolution; the
/// history on the device is compared with the oracle's after every step. Returns the largest
/// error of the residual.
fn ngram_protocol(gpu: &Gpu, shape: NgramShape, taps_type: GgmlType) -> f64 {
    let d = shape.wide() as usize;
    let (kernel, dilation, back) =
        (shape.conv_kernel as usize, shape.dilation as usize, shape.back() as usize);
    let mut rng = Rng(0x00c0_ffee_1234_5678 + u64::from(shape.n_embd));
    let taps = rng.floats(d * kernel, 1.0);
    let (taps_b, taps_used) = match taps_type {
        GgmlType::F16 => {
            let bytes = f32_to_half_bytes(&taps);
            (gpu.bytes(&bytes), half_to_f32(&bytes))
        }
        _ => (gpu.floats(&taps), taps.clone()),
    };
    let n_slots = 3usize;
    let stride = shape.history_len() + 8;
    let history = gpu.floats(&vec![0.0f32; stride as usize * n_slots]);
    // Per sequence its slot and the nrm of every committed cell.
    let mut seqs: Vec<(u32, Vec<Vec<f32>>)> = vec![(2, Vec::new()), (0, Vec::new())];
    let steps: [[(usize, bool, usize); 2]; 6] = [
        [(1, true, 1), (5, false, 2)],
        [(2, false, 2), (1, true, 1)],
        [(7, false, 3), (40, true, 40)],
        [(1, true, 1), (3, false, 0)],
        [(12, true, 12), (2, false, 1)],
        [(1, false, 1), (70, false, 70)],
    ];
    let mut worst = 0.0f64;
    for plan in steps {
        let mut segments = Vec::new();
        let mut n_rows = 0usize;
        for (seq, &(rows, direct, _)) in seqs.iter().zip(&plan) {
            segments.push(Segment {
                row0: n_rows as u32,
                n_rows: rows as u32,
                slot: seq.0,
                pos0: seq.1.len() as i32,
                direct,
            });
            n_rows += rows;
        }
        let mut record = StepRecord::new(&segments, &vec![0u32; n_rows], None, &[]).unwrap();
        let dims = record.dims();
        let r = rng.floats(n_rows * d, 3.0);
        let gated = rng.floats(n_rows * d, 1.0);
        let nrm = rng.floats(n_rows * d, 2.0);
        let (r_b, gated_b, nrm_b) = (gpu.floats(&r), gpu.floats(&gated), gpu.floats(&nrm));
        let step_b = gpu.bytes(record.as_bytes());
        unsafe {
            gpu.q4
                .ngram_window(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    r_b.ptr(),
                    gated_b.ptr(),
                    nrm_b.ptr(),
                    taps_b.ptr(),
                    taps_type,
                    history.ptr(),
                    stride,
                )
                .unwrap();
            gpu.q4
                .ngram_commit(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    CommitSet::Direct,
                    nrm_b.ptr(),
                    history.ptr(),
                    stride,
                )
                .unwrap();
        }
        // The residual, from the oracle's committed cells and the rows of the window.
        let got = gpu.read(&r_b, n_rows * d);
        let mut want = vec![0.0f64; n_rows * d];
        for (seg, (_, committed)) in segments.iter().zip(&seqs) {
            let row0 = seg.row0 as usize;
            for t in 0..seg.n_rows as usize {
                let cell = committed.len() + t;
                for ch in 0..d {
                    let mut conv = 0.0f64;
                    for k in 0..kernel {
                        let behind = (kernel - 1 - k) * dilation;
                        let x = if behind > cell {
                            0.0
                        } else if cell - behind < committed.len() {
                            committed[cell - behind][ch]
                        } else {
                            nrm[(row0 + cell - behind - committed.len()) * d + ch]
                        };
                        conv += f64::from(taps_used[ch * kernel + k]) * f64::from(x);
                    }
                    let at = (row0 + t) * d + ch;
                    want[at] = f64::from(r[at]) + f64::from(gated[at]) + silu(conv);
                }
            }
        }
        worst = worst.max(rel_max(&got, &want));
        // The verdict and the deferred commit.
        for (i, ((_, committed), &(_, direct, accepted))) in seqs.iter_mut().zip(&plan).enumerate()
        {
            if !direct {
                record.set_accepted(i, accepted as u32).unwrap();
            }
            let row0 = segments[i].row0 as usize;
            for t in 0..accepted {
                committed.push(nrm[(row0 + t) * d..(row0 + t + 1) * d].to_vec());
            }
        }
        let step_b = gpu.bytes(record.as_bytes());
        unsafe {
            gpu.q4
                .ngram_commit(
                    &gpu.stream,
                    step_b.ptr(),
                    dims,
                    shape,
                    CommitSet::Deferred,
                    nrm_b.ptr(),
                    history.ptr(),
                    stride,
                )
                .unwrap();
        }
        let device_history = gpu.read(&history, stride as usize * n_slots);
        for (slot, committed) in &seqs {
            for i in 0..back {
                let got = &device_history[*slot as usize * stride as usize + i * d..][..d];
                // Entry i is the cell `back - i` places before the next one.
                match committed.len().checked_sub(back - i) {
                    Some(cell) => {
                        assert_eq!(got, committed[cell].as_slice(), "history of cell {cell}")
                    }
                    None => assert!(got.iter().all(|&v| v == 0.0), "history before the start"),
                }
            }
        }
    }
    worst
}

#[test]
fn the_ngram_window_and_commit_follow_the_sequences() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        eprintln!("  {}", gpu.name());
        for (shape, taps_type) in
            [(NGRAM_SMALL, GgmlType::F32), (NGRAM_REAL, GgmlType::F16), (NGRAM_REAL, GgmlType::F32)]
        {
            let worst = ngram_protocol(&gpu, shape, taps_type);
            report(
                &format!("n-gram residual rel_max, width {}, {taps_type} taps", shape.wide()),
                worst,
            );
            assert!(worst < 2e-6, "{worst}");
        }
    }
}
