//! Tests of the `qwen4exp` kernels built on Vulkan (`Q4Kernels`): the pointwise parts of the
//! stream mixer, the shared expert's gate, and the device part of the hashed n-gram embedding,
//! against references in f64 (the definitions of `docs/dev/studies/qwen4exp-architecture.md`,
//! sections 3.3 and 3.4, as `crates/cuda/tests/q4.rs` holds CUDA's) and against `ares_quant`
//! (the decoding of the table rows, the quantization of the gated mean).
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test q4 -- --test-threads=1 --nocapture
//! ```

use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_vulkan::{
    AttnItem, AttnRow, CommitSet, Device, DeviceBuffer, DevicePtr, IndexNorm, IndexerShape,
    Kernels, KeyFormat, ListHandOver, NgramShape, Q4Kernels, Segment, SelectionRule, StepRecord,
    Stream, test_devices,
};

use ares_testing::Rng;
use ares_testing::blocks;
use ares_testing::indexer::{ROUND_EDGES, best, cell_score, head_weights, long_rows, signed_rows};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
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
    q4: Q4Kernels,
    stream: Stream,
}

/// The devices every test shares, opened once and never closed. With `ARES_TEST_VULKAN` set, a
/// device that refuses the kernels is named ("skipped on ...": nothing ran there), and a run in
/// which every device refuses them fails, so that it cannot pass without a launch.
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
                match Q4Kernels::load(&device) {
                    Ok(q4) => {
                        let stream = Stream::new(&device).unwrap();
                        Some(Gpu { device, q4, stream })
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
                "ARES_TEST_VULKAN is set and no device runs the qwen4exp kernels, so nothing \
                 would be tested: {}",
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
    let mut bytes = vec![0u8; 4 * n];
    buffer.read(0, &mut bytes).unwrap();
    bytes_f32(&bytes)
}

/// The largest difference of `got` from `want`, relative to the largest value of `want`.
fn rel_max(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(want).map(|(g, w)| (f64::from(*g) - w).abs()).fold(0.0, f64::max) / scale
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// The fused read's two pipelines are made at their first use, not when the kernels load: no
/// step takes them on Vulkan, and the driver took 35.7 to 165 s to compile `q4_read_down` at a
/// first start (#345). The kernels that load make eight pipelines, nine with the selection.
#[test]
fn loading_the_kernels_does_not_make_the_fused_reads_pipelines() {
    let Some(gpus) = gpus() else { return };
    for gpu in gpus {
        let (before, _) = gpu.device.pipelines_made();
        let _q4 = Q4Kernels::load(&gpu.device).unwrap();
        let (after, _) = gpu.device.pipelines_made();
        let made = after - before;
        assert!((8..=9).contains(&made), "{}: {made} pipelines made", gpu.device.info().name);
    }
}

/// The write of a block's output into the streams and the norm of the next read, apart and in
/// one pass, at Flash-Next's and the 35B's widths.
#[test]
fn the_stream_mixer_writes_and_norms_as_defined() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(3);
    for (rows, hc, n) in [(1u32, 4u32, 2560u32), (5, 4, 2048), (3, 2, 64)] {
        let (rows_u, hc_u, n_u) = (rows as usize, hc as usize, n as usize);
        let r0 = rng.floats(rows_u * hc_u * n_u, 2.0);
        let out = rng.floats(rows_u * n_u, 1.0);
        let inj = rng.floats(rows_u * hc_u, 3.0);
        let norm = rng.floats(hc_u * n_u, 1.5);
        let eps = 1e-6f32;
        // The references.
        let written: Vec<f64> = (0..r0.len())
            .map(|i| {
                let (row, c, k) = (i / (hc_u * n_u), i / n_u % hc_u, i % n_u);
                let factor = 2.0 * sigmoid(f64::from(inj[row * hc_u + c]) / f64::from(hc));
                f64::from(r0[i]) + f64::from(out[row * n_u + k]) * factor
            })
            .collect();
        let normed = |r: &[f64]| -> Vec<f64> {
            let mut xn = vec![0.0; r.len()];
            for (s, chunk) in r.chunks(n_u).enumerate() {
                let c = s % hc_u;
                let ms = chunk.iter().map(|v| v * v).sum::<f64>() / f64::from(n);
                let scale = 1.0 / (ms + f64::from(eps)).sqrt();
                for (k, v) in chunk.iter().enumerate() {
                    xn[s * n_u + k] = v * scale * f64::from(norm[c * n_u + k]);
                }
            }
            xn
        };
        let r0_f64: Vec<f64> = r0.iter().map(|v| f64::from(*v)).collect();
        for gpu in gpus {
            let d = &gpu.device;
            let (out_b, inj_b, norm_b) =
                (upload_f32(d, &out), upload_f32(d, &inj), upload_f32(d, &norm));
            let xn = DeviceBuffer::new(d, 4 * r0.len() as u64).unwrap();
            for mode in 0..3 {
                let r = upload_f32(d, &r0);
                // SAFETY: the buffers have the sizes the launches read and write.
                unsafe {
                    match mode {
                        0 => gpu.q4.stream_norm(
                            &gpu.stream,
                            r.ptr(),
                            norm_b.ptr(),
                            xn.ptr(),
                            rows,
                            hc,
                            n,
                            eps,
                        ),
                        1 => gpu.q4.stream_write(
                            &gpu.stream,
                            r.ptr(),
                            out_b.ptr(),
                            inj_b.ptr(),
                            rows,
                            hc,
                            n,
                        ),
                        _ => gpu.q4.stream_write_norm(
                            &gpu.stream,
                            r.ptr(),
                            out_b.ptr(),
                            inj_b.ptr(),
                            norm_b.ptr(),
                            xn.ptr(),
                            rows,
                            hc,
                            n,
                            eps,
                        ),
                    }
                    .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let r_dev = read_f32(&r, r0.len());
                let want_r = if mode == 0 { &r0_f64 } else { &written };
                let err_r = rel_max(&r_dev, want_r);
                assert!(err_r < 1e-6, "mode {mode}, {rows}x{hc}x{n}: residual off by {err_r}");
                if mode != 1 {
                    let err = rel_max(&read_f32(&xn, r0.len()), &normed(want_r));
                    assert!(err < 2e-6, "mode {mode}, {rows}x{hc}x{n}: norm off by {err}");
                }
            }
        }
    }
}

/// `squash` (`silu(down / hc)`), the shared expert's gate (`y * sigmoid(s)`, in place too), and
/// the gated mean of a read written as quantized activations: its f32 values within f32
/// rounding of the definition, and its codes and scales exactly what `ares_quant` makes of
/// those values.
#[test]
fn the_pointwise_kernels_and_the_gated_mean_compute_the_definitions() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(5);
    for gpu in gpus {
        let d = &gpu.device;
        // Squash.
        let (n_values, hc) = (3 * 320u32, 4u32);
        let down = rng.floats(n_values as usize, 8.0);
        let down_b = upload_f32(d, &down);
        let lo = DeviceBuffer::new(d, 4 * u64::from(n_values)).unwrap();
        // Gate.
        let (rows, n) = (3u32, 2560u32);
        let y = rng.floats((rows * n) as usize, 1.0);
        let s = rng.floats(rows as usize, 4.0);
        let (y_b, s_b) = (upload_f32(d, &y), upload_f32(d, &s));
        let gated = DeviceBuffer::new(d, 4 * u64::from(rows * n)).unwrap();
        // SAFETY: the buffers have the sizes the launches read and write.
        unsafe {
            gpu.q4.squash(&gpu.stream, down_b.ptr(), lo.ptr(), n_values, hc).unwrap();
            gpu.q4.gate_scale(&gpu.stream, y_b.ptr(), s_b.ptr(), gated.ptr(), rows, n).unwrap();
            gpu.q4.gate_scale(&gpu.stream, y_b.ptr(), s_b.ptr(), y_b.ptr(), rows, n).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let want: Vec<f64> = down.iter().map(|v| silu(f64::from(*v) / f64::from(hc))).collect();
        let err = rel_max(&read_f32(&lo, n_values as usize), &want);
        assert!(err < 2e-6, "squash off by {err}");
        let want: Vec<f64> =
            (0..y.len()).map(|i| f64::from(y[i]) * sigmoid(f64::from(s[i / n as usize]))).collect();
        assert!(rel_max(&read_f32(&gated, y.len()), &want) < 2e-6, "gate off");
        assert_eq!(read_f32(&gated, y.len()), read_f32(&y_b, y.len()), "in place is the same");

        // The gated mean.
        for (rows, hc, n) in [(1u32, 4u32, 2560u32), (6, 4, 2048), (2, 3, 32)] {
            let len = (rows * hc * n) as usize;
            let xn = rng.floats(len, 2.0);
            let gate = rng.floats(len, 4.0);
            let (xn_b, gate_b) = (upload_f32(d, &xn), upload_f32(d, &gate));
            let m_values = (rows * n) as usize;
            let layout = ares_quant::act::Layout::of(m_values as u64);
            let act = DeviceBuffer::new(d, layout.bytes).unwrap();
            // SAFETY: as above.
            unsafe {
                gpu.q4
                    .mix_quant(&gpu.stream, xn_b.ptr(), gate_b.ptr(), act.ptr(), rows, hc, n)
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let mut bytes = vec![0u8; layout.bytes as usize];
            act.read(0, &mut bytes).unwrap();
            let m = bytes_f32(&bytes[layout.values_at as usize..][..4 * m_values]);
            let want: Vec<f64> = (0..m_values)
                .map(|i| {
                    let (row, k) = (i / n as usize, i % n as usize);
                    (0..hc as usize)
                        .map(|c| {
                            let at = (row * hc as usize + c) * n as usize + k;
                            f64::from(xn[at]) * sigmoid(f64::from(gate[at]))
                        })
                        .sum::<f64>()
                        / f64::from(hc)
                })
                .collect();
            let err = rel_max(&m, &want);
            assert!(err < 2e-6, "gated mean {rows}x{hc}x{n} off by {err}");
            assert_eq!(bytes, ares_quant::act::quantize(&m), "the codes of the device's values");
        }
    }
}

/// The n-gram embedding's rows decoded on the device are `ares_quant`'s, for every weight type
/// (the K types and the others of 256-value blocks in rows of 256 values, the rest in the files'
/// rows of 160): exactly, or within an ulp for the types whose value is a sum
/// (`d * q + m`, the K types' `d * sc * q - dmin * m`).
#[test]
fn the_ngram_rows_decode_as_the_cpu_decodes_them() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(7);
    let base = NgramShape {
        n_stream: 4,
        n_embd: 2560,
        heads: 16,
        row_dim: 160,
        ty: GgmlType::IQ4_NL,
        factor: 1.0,
        conv_kernel: 4,
        dilation: 3,
    };
    for gpu in gpus {
        for ty in blocks::TYPES {
            let row_dim = if 160 % ty.block_values() == 0 { 160 } else { 256 };
            let shape = NgramShape { ty, row_dim, heads: base.n_embd / row_dim, ..base };
            let n_rows = 3u32;
            let blocks_per_row = (row_dim / ty.block_values()) as usize;
            let rows: Vec<Vec<u8>> = (0..n_rows * shape.heads)
                .map(|_| blocks::random_blocks_of_one_size(&mut rng, ty, blocks_per_row))
                .collect();
            let fetched: Vec<u8> = rows.concat();
            let fetched_b = upload(&gpu.device, &fetched);
            let emb = DeviceBuffer::new(&gpu.device, 4 * u64::from(n_rows * shape.n_embd)).unwrap();
            // SAFETY: the buffers have the sizes the launch reads and writes.
            unsafe {
                gpu.q4
                    .ngram_decode(&gpu.stream, shape, fetched_b.ptr(), emb.ptr(), n_rows)
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let got = read_f32(&emb, (n_rows * shape.n_embd) as usize);
            let mut want = vec![0.0f32; row_dim as usize];
            for (t, row) in rows.iter().enumerate() {
                ares_quant::dequantize(ty, row, &mut want).unwrap();
                for (i, w) in want.iter().enumerate() {
                    let g = got[t * row_dim as usize + i];
                    let ulps = (g.to_bits() as i64 - w.to_bits() as i64).abs();
                    assert!(
                        g == *w || (has_offset(ty) && ulps <= 1),
                        "{ty}: table row {t} value {i}: {g} against {w}"
                    );
                }
            }
        }
        let other = NgramShape { ty: GgmlType::Q8_K, ..base };
        // SAFETY: the launch is refused before anything runs.
        let refused =
            unsafe { gpu.q4.ngram_decode(&gpu.stream, other, DevicePtr::NULL, DevicePtr::NULL, 1) };
        assert!(refused.unwrap_err().to_string().contains("q8_K"));
    }
}

/// The types whose value is a sum of two products or a product and an offset: a compiler that
/// ignores `precise` may fuse it, an ulp off the CPU's two roundings.
fn has_offset(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q2_K | GgmlType::Q4_K | GgmlType::Q5_K)
}

/// The gate of the n-gram block, its gated value and norm, then the convolution over the history
/// and the rows (two sequences, one of a window of drafts), and the commits of the history: the
/// deferred one with the accepted rows, the direct one with all.
#[test]
fn the_ngram_gate_convolution_and_history_follow_the_definition() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(11);
    let shape = NgramShape {
        n_stream: 2,
        n_embd: 160,
        heads: 1,
        row_dim: 160,
        ty: GgmlType::F32,
        factor: 1.0,
        conv_kernel: 4,
        dilation: 3,
    };
    let (hc, n, wide, back) = (
        shape.n_stream as usize,
        shape.n_embd as usize,
        shape.wide() as usize,
        shape.back() as usize,
    );
    // Segment 0: slot 1, 4 rows, a window of drafts (2 accepted); segment 1: slot 0, 3 rows,
    // direct.
    let segs = [
        Segment { row0: 0, n_rows: 4, slot: 1, pos0: 7, direct: false },
        Segment { row0: 4, n_rows: 3, slot: 0, pos0: 0, direct: true },
    ];
    let n_rows = 7usize;
    let mut record = StepRecord::new(&segs, &[1, 2, 3, 4, 5, 6, 7], None, &[]).unwrap();
    record.set_accepted(0, 2).unwrap();
    let mut key = rng.floats(n_rows * wide, 1.0);
    let value = rng.floats(n_rows * n, 1.0);
    let mut r0 = rng.floats(n_rows * wide, 1.0);
    let (mut nk, mut nq, nc) =
        (rng.floats(wide, 1.0), rng.floats(wide, 1.0), rng.floats(wide, 1.0));
    // Row 0, stream 0: a dot product that cancels to about 1e-4 of the sum of its terms' sizes
    // (the keys in pairs x and -x + 1e-6, the query and both norms 1), where the rounding of
    // f32 sums would put the gate off by several 1e-6; the float-float sums keep it exact.
    for i in 0..n {
        nk[i] = 1.0;
        nq[i] = 1.0;
        r0[i] = 1.0;
        key[i] = if i % 2 == 0 {
            0.5 + 0.5 * rng.unit().abs()
        } else {
            -key[i - 1] + 1e-6 * (1.0 + rng.unit().abs())
        };
    }
    let taps = rng.floats(wide * shape.conv_kernel as usize, 0.5);
    let slot_stride = shape.history_len();
    let history0 = rng.floats(2 * slot_stride as usize, 1.0);
    let eps = 1e-6f32;

    // The references in f64.
    let mut gated = vec![0.0f64; n_rows * wide];
    let mut nrm = vec![0.0f64; n_rows * wide];
    let mut gates = vec![0.0f64; n_rows * hc];
    for row in 0..n_rows {
        for c in 0..hc {
            let at = (row * hc + c) * n;
            let (mut sk, mut sq, mut sv, mut sd) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let (k, q, x) =
                    (f64::from(key[at + i]), f64::from(r0[at + i]), f64::from(value[row * n + i]));
                sk += k * k;
                sq += q * q;
                sv += x * x;
                sd += k * f64::from(nk[c * n + i]) * q * f64::from(nq[c * n + i]);
            }
            let width = n as f64;
            let s = sd
                / (sk / width + f64::from(eps)).sqrt()
                / (sq / width + f64::from(eps)).sqrt()
                / width.sqrt();
            let g = sigmoid(s.signum() * s.abs().max(1e-6).sqrt());
            gates[row * hc + c] = g;
            let scale = 1.0 / (g * g * sv / width + f64::from(eps)).sqrt();
            for i in 0..n {
                let x = f64::from(value[row * n + i]) * g;
                gated[at + i] = x;
                nrm[at + i] = x * scale * f64::from(nc[c * n + i]);
            }
        }
    }
    let mut r = vec![0.0f64; n_rows * wide];
    for seg in &segs {
        let hist = &history0[seg.slot as usize * slot_stride as usize..];
        for t in 0..seg.n_rows as usize {
            for ch in 0..wide {
                let mut acc = 0.0;
                for k in 0..shape.conv_kernel as usize {
                    let at =
                        t + back - (shape.conv_kernel as usize - 1 - k) * shape.dilation as usize;
                    let x = if at < back {
                        f64::from(hist[at * wide + ch])
                    } else {
                        nrm[(seg.row0 as usize + at - back) * wide + ch]
                    };
                    acc += f64::from(taps[ch * shape.conv_kernel as usize + k]) * x;
                }
                let at = (seg.row0 as usize + t) * wide + ch;
                r[at] = f64::from(r0[at]) + gated[at] + silu(acc);
            }
        }
    }
    let committed = |which: CommitSet| -> Vec<f64> {
        let mut out: Vec<f64> = history0.iter().map(|v| f64::from(*v)).collect();
        for (i, seg) in segs.iter().enumerate() {
            let take = match (which, seg.direct) {
                (CommitSet::Deferred, false) | (CommitSet::All, false) => (i == 0).then_some(2),
                (CommitSet::Direct, true) | (CommitSet::All, true) => Some(seg.n_rows as usize),
                _ => None,
            };
            let Some(m) = take else { continue };
            let base = seg.slot as usize * slot_stride as usize;
            let old: Vec<f64> = out[base..base + back * wide].to_vec();
            for j in 0..back {
                for ch in 0..wide {
                    let at = m + j;
                    out[base + j * wide + ch] = if at < back {
                        old[at * wide + ch]
                    } else {
                        nrm[(seg.row0 as usize + at - back) * wide + ch]
                    };
                }
            }
        }
        out
    };

    for gpu in gpus {
        let d = &gpu.device;
        let step = upload(d, record.as_bytes());
        let (key_b, value_b, r_b) =
            (upload_f32(d, &key), upload_f32(d, &value), upload_f32(d, &r0));
        let (nk_b, nq_b, nc_b) = (upload_f32(d, &nk), upload_f32(d, &nq), upload_f32(d, &nc));
        let taps_b = upload_f32(d, &taps);
        let gated_b = DeviceBuffer::new(d, 4 * (n_rows * wide) as u64).unwrap();
        let nrm_b = DeviceBuffer::new(d, 4 * (n_rows * wide) as u64).unwrap();
        let gate_b = DeviceBuffer::new(d, 4 * (n_rows * hc) as u64).unwrap();
        let hist_b = upload_f32(d, &history0);
        // SAFETY: the buffers have the sizes the launches read and write.
        unsafe {
            gpu.q4
                .ngram_gate(
                    &gpu.stream,
                    shape,
                    eps,
                    key_b.ptr(),
                    value_b.ptr(),
                    r_b.ptr(),
                    nk_b.ptr(),
                    nq_b.ptr(),
                    nc_b.ptr(),
                    gated_b.ptr(),
                    nrm_b.ptr(),
                    Some(gate_b.ptr()),
                    n_rows as u32,
                )
                .unwrap();
            gpu.q4
                .ngram_window(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    shape,
                    r_b.ptr(),
                    gated_b.ptr(),
                    nrm_b.ptr(),
                    taps_b.ptr(),
                    GgmlType::F32,
                    hist_b.ptr(),
                    slot_stride,
                )
                .unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let err = rel_max(&read_f32(&gate_b, n_rows * hc), &gates);
        assert!(err < 1e-6, "gate off by {err}");
        assert!(rel_max(&read_f32(&gated_b, n_rows * wide), &gated) < 2e-6, "gated value");
        assert!(rel_max(&read_f32(&nrm_b, n_rows * wide), &nrm) < 4e-6, "norm of the gated value");
        let err = rel_max(&read_f32(&r_b, n_rows * wide), &r);
        assert!(err < 4e-6, "residual after the convolution off by {err}");
        let unchanged: Vec<f64> = history0.iter().map(|v| f64::from(*v)).collect();
        assert!(rel_max(&read_f32(&hist_b, history0.len()), &unchanged) == 0.0, "window wrote");
        for which in [CommitSet::Direct, CommitSet::Deferred, CommitSet::All] {
            let hist_b = upload_f32(d, &history0);
            // SAFETY: as above.
            unsafe {
                gpu.q4
                    .ngram_commit(
                        &gpu.stream,
                        step.ptr(),
                        record.dims(),
                        shape,
                        which,
                        nrm_b.ptr(),
                        hist_b.ptr(),
                        slot_stride,
                    )
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let err = rel_max(&read_f32(&hist_b, history0.len()), &committed(which));
            assert!(err < 4e-6, "{which:?} commit off by {err}");
        }
    }
}

/// The rotation of `x` by the (cos, sin) pairs `tab`: pair p < rot / 2 is (x[p], x[p + rot / 2]).
fn rotate(x: &[f64], tab: &[f32], rot: usize) -> Vec<f64> {
    let half = rot / 2;
    let mut out = x.to_vec();
    for p in 0..half {
        let (c, s) = (f64::from(tab[2 * p]), f64::from(tab[2 * p + 1]));
        out[p] = x[p] * c - x[p + half] * s;
        out[p + half] = x[p] * s + x[p + half] * c;
    }
    out
}

fn rms_normed(x: &[f64], weight: &[f32], eps: f32) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (ms + f64::from(eps)).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * f64::from(*w)).collect()
}

/// The indexer of an attention layer: the rows' queries, the pooled keys of the blocks a step
/// completes (from the carried raw keys and rotation where a block began before the window, in
/// both key formats; none for a replay), the block scores the rows past the dense limit read,
/// and the commit of the carried state.
#[test]
fn the_indexer_pools_scores_and_carries_as_defined() {
    let Some(gpus) = gpus() else { return };
    // The 35B's shape, and transformers' default for a dense Qwen4 (#254), whose scores read
    // the queries from the buffer.
    for (n_head, key_dim) in [(4, 128), (16, 256)] {
        eprintln!("  {n_head} query heads of {key_dim}");
        let shape = IndexerShape { n_head, key_dim, block: 4, top_k: 16, rope_dim: 64 };
        indexer_pools_scores_and_carries(gpus, shape);
    }
}

fn indexer_pools_scores_and_carries(gpus: &[Gpu], shape: IndexerShape) {
    let mut rng = Rng(13);
    let (ih, id, b) = (shape.n_head as usize, shape.key_dim as usize, shape.block as usize);
    let half = shape.rope_dim as usize / 2;
    let eps = 1e-6f32;
    // Segment 0: slot 1, 6 rows from cell 130 (cells 128 and 129 carried), a window of drafts
    // with 3 accepted; segment 1: slot 0, 3 rows from cell 8, direct.
    let segs = [
        Segment { row0: 0, n_rows: 6, slot: 1, pos0: 130, direct: false },
        Segment { row0: 6, n_rows: 3, slot: 0, pos0: 8, direct: true },
    ];
    let n_rows = 9usize;
    let mut record = StepRecord::new(&segs, &[0; 9], None, &[]).unwrap();
    record.set_accepted(0, 3).unwrap();
    // Sequence 0's table starts at entry 0 (two entries), sequence 1's at entry 2.
    let rows: Vec<AttnRow> = (0..n_rows)
        .map(|r| {
            let (table, pos) = if r < 6 { (0, 130 + r as u32) } else { (2, 8 + r as u32 - 6) };
            AttnRow { table, pos, slot_base: 0, n_slots: 0 }
        })
        .collect();
    let key_table: Vec<u32> = vec![3, 0, 1, 2];
    let iq = rng.floats(n_rows * ih * id, 2.0);
    let raw = rng.floats(n_rows * id, 2.0);
    let (q_norm, k_norm) = (rng.floats(id, 1.5), rng.floats(id, 1.5));
    let rope: Vec<f32> = (0..n_rows * half)
        .flat_map(|_| {
            let angle = rng.unit() * 3.0;
            [angle.cos(), angle.sin()]
        })
        .collect();
    let carry_stride = shape.carry_len() as usize;
    let mut carry = rng.floats(2 * carry_stride, 2.0);
    // The carried rotation of slot 1 is a real one.
    for p in 0..half {
        let angle = rng.unit() * 3.0;
        carry[carry_stride + (b - 1) * id + 2 * p] = angle.cos();
        carry[carry_stride + (b - 1) * id + 2 * p + 1] = angle.sin();
    }

    // The references: the queries and the keys of blocks 32 and 33 of sequence 0.
    let u_want: Vec<f64> = (0..n_rows * ih)
        .flat_map(|item| {
            let row = item / ih;
            let x: Vec<f64> =
                iq[item * id..(item + 1) * id].iter().map(|v| f64::from(*v)).collect();
            rotate(&rms_normed(&x, &q_norm, eps), &rope[row * 2 * half..(row + 1) * 2 * half], 64)
        })
        .collect();
    let key_want = |j: usize| -> Vec<f64> {
        let first = j * b;
        let mean: Vec<f64> = (0..id)
            .map(|i| {
                (first..first + b)
                    .map(|cell| {
                        if cell < 130 {
                            f64::from(carry[carry_stride + (cell - 128) * id + i])
                        } else {
                            f64::from(raw[(cell - 130) * id + i])
                        }
                    })
                    .sum::<f64>()
                    / b as f64
            })
            .collect();
        let tab = if first >= 130 {
            &rope[(first - 130) * 2 * half..][..2 * half]
        } else {
            &carry[carry_stride + (b - 1) * id..][..2 * half]
        };
        rotate(&rms_normed(&mean, &k_norm, eps), tab, 64)
    };

    for gpu in gpus {
        let d = &gpu.device;
        for format in [KeyFormat::F32, KeyFormat::F16] {
            for replay in [false, true] {
                let mut bytes = record.as_bytes().to_vec();
                if replay {
                    // Segment 0 a replay: the flag of the runtime's record (bit 2).
                    let at = 32 + 20;
                    bytes[at] |= 1 | 4;
                }
                let step = upload(d, &bytes);
                let rows_b = upload(d, &AttnRow::to_bytes(&rows));
                let (iq_b, raw_b) = (upload_f32(d, &iq), upload_f32(d, &raw));
                let (qn_b, kn_b, rope_b) =
                    (upload_f32(d, &q_norm), upload_f32(d, &k_norm), upload_f32(d, &rope));
                let carry_b = upload_f32(d, &carry);
                let table_b =
                    upload(d, &key_table.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
                let slot_bytes = shape.key_slot_bytes(format) as usize;
                let pool0: Vec<u8> = (0..4 * slot_bytes).map(|_| rng.next() as u8 & 0x3B).collect();
                let pool_b = upload(d, &pool0);
                let u_b = DeviceBuffer::new(d, 4 * (n_rows * ih * id) as u64).unwrap();
                // SAFETY: the buffers have the sizes the launches read and write.
                unsafe {
                    gpu.q4
                        .indexer_window(
                            &gpu.stream,
                            step.ptr(),
                            record.dims(),
                            shape,
                            format,
                            IndexNorm::Rms(eps),
                            rows_b.ptr(),
                            Some(iq_b.ptr()),
                            raw_b.ptr(),
                            qn_b.ptr(),
                            kn_b.ptr(),
                            rope_b.ptr(),
                            u_b.ptr(),
                            carry_b.ptr(),
                            carry_stride as u64,
                            table_b.ptr(),
                            pool_b.ptr(),
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let u = read_f32(&u_b, n_rows * ih * id);
                assert!(rel_max(&u, &u_want) < 2e-6, "{format:?}: queries");
                let mut pool = vec![0u8; pool0.len()];
                pool_b.read(0, &mut pool).unwrap();
                let key_at = |pool: &[u8], j: usize| -> Vec<f32> {
                    let slot = key_table[j / 32] as usize;
                    let at = slot * slot_bytes + (j % 32) * id * format.bytes() as usize;
                    (0..id)
                        .map(|i| match format {
                            KeyFormat::F32 => f32::from_le_bytes(
                                pool[at + 4 * i..at + 4 * i + 4].try_into().unwrap(),
                            ),
                            KeyFormat::F16 => half_value(u16::from_le_bytes(
                                pool[at + 2 * i..at + 2 * i + 2].try_into().unwrap(),
                            )),
                        })
                        .collect()
                };
                for j in [32usize, 33] {
                    if replay {
                        assert_eq!(key_at(&pool, j), key_at(&pool0, j), "a replay wrote key {j}");
                    } else {
                        let tolerance = if format == KeyFormat::F16 { 1e-3 } else { 2e-6 };
                        let err = rel_max(&key_at(&pool, j), &key_want(j));
                        assert!(err < tolerance, "{format:?}: key {j} off by {err}");
                    }
                }
                // Block 34 is not complete in the window, and sequence 1 completes none.
                assert_eq!(key_at(&pool, 34), key_at(&pool0, 34));
                assert_eq!(key_at(&pool, 64), key_at(&pool0, 64));

                // The scores of every row past the dense limit, from the device's u and pool.
                let max_blocks = 40u32;
                let scores_b =
                    DeviceBuffer::new(d, 4 * u64::from(max_blocks) * n_rows as u64).unwrap();
                // SAFETY: as above.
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
                            n_rows as u32,
                            max_blocks,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let scores = read_f32(&scores_b, max_blocks as usize * n_rows);
                for (r, row) in rows.iter().enumerate().take(6) {
                    let nb = (row.pos as usize + 1) / b;
                    let want: Vec<f64> = (0..nb)
                        .map(|j| {
                            let key = key_at(&pool, j);
                            (0..ih)
                                .map(|e| {
                                    let dot: f64 = (0..id)
                                        .map(|i| {
                                            f64::from(u[(r * ih + e) * id + i]) * f64::from(key[i])
                                        })
                                        .sum();
                                    dot.max(0.0)
                                })
                                .sum()
                        })
                        .collect();
                    let got = &scores[r * max_blocks as usize..][..nb];
                    assert!(rel_max(got, &want) < 1e-5, "{format:?}: scores of row {r}");
                }
            }
        }

        // The commit: slot 1 carries cell 132 and the rotation of row 2; slot 0 cells 8 to 10 and
        // the rotation of row 6.
        let step = upload(d, record.as_bytes());
        let rows_b = upload(d, &AttnRow::to_bytes(&rows));
        let (raw_b, rope_b) = (upload_f32(d, &raw), upload_f32(d, &rope));
        let carry_b = upload_f32(d, &carry);
        // SAFETY: as above.
        unsafe {
            gpu.q4
                .indexer_commit(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    shape,
                    CommitSet::All,
                    rows_b.ptr(),
                    raw_b.ptr(),
                    rope_b.ptr(),
                    carry_b.ptr(),
                    carry_stride as u64,
                )
                .unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let got = read_f32(&carry_b, carry.len());
        let mut want = carry.clone();
        want[carry_stride..carry_stride + id].copy_from_slice(&raw[2 * id..3 * id]);
        want[carry_stride + (b - 1) * id..][..2 * half]
            .copy_from_slice(&rope[2 * 2 * half..3 * 2 * half]);
        want[..3 * id].copy_from_slice(&raw[6 * id..9 * id]);
        want[(b - 1) * id..][..2 * half].copy_from_slice(&rope[6 * 2 * half..7 * 2 * half]);
        assert_eq!(got, want, "the carried state after the commit");
    }
}

/// The block scores of a prompt's rows, which the kernel for many rows takes eight at a time,
/// against the same rows one at a time: rows of two sequences side by side in a group, rows
/// within the dense limit among them, a group that is not full, both key formats, and up to
/// several workgroups of blocks.
#[test]
fn the_scores_of_many_rows_are_those_of_each_row() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(19);
    let shape = IndexerShape { n_head: 4, key_dim: 128, block: 4, top_k: 16, rope_dim: 64 };
    let (rows, entries) = (21usize, 14u32);
    // Eleven rows of the sequence whose table starts at entry 0, ten of the one at entry 9.
    let attn: Vec<AttnRow> = (0..rows as u32)
        .map(|r| {
            let (table, pos) = if r < 11 { (0, 1100 + 3 * r) } else { (9, 60 + 40 * (r - 11)) };
            AttnRow { table, pos, slot_base: 0, n_slots: 0 }
        })
        .collect();
    let table: Vec<u32> = (0..entries).map(|e| (e * 5) % entries).collect();
    let u = rng.floats(rows * 4 * 128, 1.0);
    let keys = rng.floats(entries as usize * 32 * 128, 1.0);
    let halves: Vec<u8> =
        keys.iter().flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes()).collect();
    let max_blocks = 300u32;
    for gpu in gpus {
        let d = &gpu.device;
        let (rows_b, u_b) = (upload(d, &AttnRow::to_bytes(&attn)), upload_f32(d, &u));
        let table_b = upload(d, &table.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        for (format, pool) in
            [(KeyFormat::F32, upload_f32(d, &keys)), (KeyFormat::F16, upload(d, &halves))]
        {
            let run = |row0: u32, n: u32| -> Vec<f32> {
                let scores = upload_f32(d, &vec![-1.0; (n * max_blocks) as usize]);
                // SAFETY: the buffers hold the rows, their queries, the table, the pool and the
                // scores of `n` rows.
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
                            pool.ptr(),
                            scores.ptr(),
                            row0,
                            n,
                            max_blocks,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                read_f32(&scores, (n * max_blocks) as usize)
            };
            let together = run(0, rows as u32);
            for (r, row) in attn.iter().enumerate() {
                let alone: Vec<f64> = run(r as u32, 1).iter().map(|v| f64::from(*v)).collect();
                let got = &together[r * max_blocks as usize..][..max_blocks as usize];
                let scored = alone.iter().filter(|v| **v >= 0.0).count();
                let n = row.pos + 1;
                let want = if n > shape.dense_limit() { n / 4 } else { 0 };
                assert_eq!(scored, want as usize, "row {r}");
                assert_eq!(got.iter().filter(|v| **v >= 0.0).count(), scored, "row {r}");
                if scored > 0 {
                    let off = rel_max(&got[..scored], &alone[..scored]);
                    assert!(off < 1e-6, "{format:?}: row {r} off by {off}");
                }
            }
        }
    }
}

/// The scores of rows with a weight for each head, most of them negative (the CUDA tests' cases):
/// the kernel of one row and the one of eight, at Mistral 5 Nano's shape and at shapes whose
/// queries stay in the buffer, behind rows of the step that the launch leaves out.
#[test]
fn weighted_heads_score_with_their_signs() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x0411);
    for ((n_head, key_dim), cells, block, top_k) in [
        ((4u32, 128u32), 1024usize, 1u32, 512u32),
        ((4, 128), 20_000, 1, 2048),
        ((4, 128), 200_000, 1, 2048),
        ((8, 128), 20_000, 1, 2048),
        ((32, 128), 5000, 1, 512),
        ((16, 256), 20_000, 4, 2048),
    ] {
        let shape = IndexerShape { n_head, key_dim, block, top_k, rope_dim: 0 };
        let (ih, id) = (n_head as usize, key_dim as usize);
        let bpe = 128 / block as usize;
        let n_blocks = cells / block as usize;
        let entries = n_blocks.div_ceil(bpe);
        let halves: Vec<u16> =
            (0..entries * bpe * id).map(|_| ares_quant::f32_to_f16(rng.unit())).collect();
        let keys: Vec<f32> = halves.iter().map(|h| half_value(*h)).collect();
        // Sequence 0 has the pool's slots in reverse, sequence 1 in order.
        let table: Vec<u32> = (0..entries as u32).rev().chain(0..entries as u32).collect();
        let key_of = |seq: usize, j: usize| -> &[f32] {
            let at = table[seq * entries + j / bpe] as usize * bpe + j % bpe;
            &keys[at * id..(at + 1) * id]
        };
        let stride = n_blocks as u32 + 3;
        let before = 3usize;
        for n in [1usize, 3, 21] {
            let of = |row: usize| (row % 4 / 2, cells - 1 - row);
            let attn: Vec<AttnRow> = (0..before + n)
                .map(|row| {
                    let (seq, pos) = of(row);
                    let table = (seq * entries) as u32;
                    AttnRow { table, pos: pos as u32, slot_base: 0, n_slots: 0 }
                })
                .collect();
            let u = rng.floats((before + n) * ih * id, 1.0);
            let weights = head_weights(&mut rng, before + n, ih);
            for gpu in gpus {
                let d = &gpu.device;
                let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
                let pool = upload(d, &bytes);
                let slots: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
                let table_b = upload(d, &slots);
                let rows_b = upload(d, &AttnRow::to_bytes(&attn));
                let (u_b, weights_b) = (upload_f32(d, &u), upload_f32(d, &weights));
                let scores = DeviceBuffer::new(d, 4 * n as u64 * u64::from(stride)).unwrap();
                // SAFETY: the buffers hold the step's rows, their queries and weights, the table,
                // the pool and the scores of `n` rows.
                unsafe {
                    gpu.q4
                        .block_scores(
                            &gpu.stream,
                            shape,
                            KeyFormat::F16,
                            rows_b.ptr(),
                            u_b.ptr(),
                            Some(weights_b.ptr()),
                            table_b.ptr(),
                            pool.ptr(),
                            scores.ptr(),
                            before as u32,
                            n as u32,
                            stride,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let scores = read_f32(&scores, n * stride as usize);
                let mut worst = 0.0f64;
                for i in 0..n {
                    let row = before + i;
                    let (seq, pos) = of(row);
                    let got = &scores[i * stride as usize..][..(pos + 1) / block as usize];
                    let (ur, wr) = (&u[row * ih * id..][..ih * id], &weights[row * ih..][..ih]);
                    let largest = got.iter().fold(0.0f32, |a, s| a.max(s.abs()));
                    for j in (0..got.len()).step_by(1 + got.len() / 1000) {
                        let want = cell_score(ur, Some(wr), key_of(seq, j));
                        worst = worst.max((f64::from(got[j]) - want).abs() / f64::from(largest));
                    }
                }
                eprintln!("    {ih} x {id}, {cells} cells, {n} rows: off by {worst:.1e}");
                assert!(worst < 5e-6, "{ih} x {id}, {cells} cells, {n} rows: {worst}");
            }
        }
    }
}

/// The value of f16 bits.
fn half_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1F);
    let mant = f32::from(h & 0x3FF);
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// The cells a row selects by the rule (the CUDA tests' reference): all up to the dense limit,
/// else the tail and the best blocks by score, equal scores by the lower block first.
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
            assert!(triple[0] > last, "ranges ascend: {triple:?} after {last}");
        }
        cells.extend(triple[0]..triple[1]);
    }
    assert_eq!(cells.len(), cells_claimed as usize);
    cells
}

fn read_words(buffer: &DeviceBuffer, n: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; 4 * n];
    buffer.read(0, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// The selection of both rules on rows of many lengths (within the dense limit, a tail, the
/// budget ending inside a block, past 2048 and 4096 pages of 128 cells and at 1 048 576 cells),
/// with scores that tie in runs, with every entry of one kind and with tables of mixed kinds; then
/// the hand-over of the lists to the items of a plan. Until 2026-12-07 the selection kept a bitmap
/// of 65 536 blocks (262 144 cells) in shared memory, and longer rows wrote past it (#236).
#[test]
fn the_selection_follows_the_rule_and_hands_its_lists_over() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(17);
    let shape = IndexerShape { n_head: 4, key_dim: 128, block: 4, top_k: 64, rope_dim: 64 };
    // Rows of one sequence whose table starts at entry 0 (entries of 128 cells).
    let lengths =
        [10u32, 67, 68, 70, 300, 515, 1027, 4099, 20001, 262_143, 262_150, 524_289, 1 << 20];
    let longest = 1u32 << 20;
    let rows: Vec<AttnRow> = lengths
        .iter()
        .map(|n| AttnRow { table: 0, pos: n - 1, slot_base: 0, n_slots: 0 })
        .collect();
    let stride = longest.div_ceil(4) + 8;
    // Scores in runs of equal values, so that ties decide.
    let scores: Vec<f32> =
        (0..rows.len() * stride as usize).map(|_| (rng.next() % 40) as f32 * 0.25).collect();
    let entries = longest.div_ceil(128) as usize;
    let mixed: Vec<u32> =
        (0..entries).map(|e| if e % 3 == 1 { e as u32 } else { (1 << 31) | e as u32 }).collect();
    let cap = shape.max_ranges(entries as u32) + 8;
    for gpu in gpus {
        let d = &gpu.device;
        let rows_b = upload(d, &AttnRow::to_bytes(&rows));
        let tables_b = upload(d, &mixed.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
            for tables in [None, Some(&tables_b)] {
                let n = rows.len();
                // The selection uses the scores of long rows up.
                let scores_b = upload_f32(d, &scores);
                let lists = DeviceBuffer::new(d, (n * cap as usize * 12) as u64).unwrap();
                let counts = DeviceBuffer::new(d, (n * 16) as u64).unwrap();
                // SAFETY: the buffers have the sizes the launch reads and writes.
                unsafe {
                    gpu.q4
                        .select(
                            &gpu.stream,
                            shape,
                            rule,
                            rows_b.ptr(),
                            scores_b.ptr(),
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
                gpu.stream.synchronize().unwrap();
                let lists_w = read_words(&lists, n * cap as usize * 3);
                let counts_w = read_words(&counts, n * 4);
                for (r, &len) in lengths.iter().enumerate() {
                    let c = &counts_w[r * 4..r * 4 + 4];
                    assert!(c[0] + c[2] <= cap, "row {r} needs {} ranges", c[0] + c[2]);
                    let list = &lists_w[r * cap as usize * 3..];
                    let conv = cells_of(&list[..c[0] as usize * 3], c[1]);
                    let exact =
                        cells_of(&list[c[0] as usize * 3..(c[0] + c[2]) as usize * 3], c[3]);
                    let row_scores = &scores[r * stride as usize..];
                    let want = select_cells(rule, &shape, len as usize, row_scores);
                    let mut got = [conv.clone(), exact.clone()].concat();
                    got.sort_unstable();
                    assert_eq!(
                        got,
                        want,
                        "{rule:?}, tables {}, row of {len} cells",
                        tables.is_some()
                    );
                    // Each list holds the cells of its kind of entry.
                    let exact_entry = |cell: &u32| tables.is_some() && (cell / 128) % 3 == 1;
                    assert!(conv.iter().all(|c| !exact_entry(c)), "a converted list's cells");
                    assert!(exact.iter().all(exact_entry), "an exact list's cells");
                }

                // The hand-over: the row's lists at their place in the plan's ranges, cut into
                // 3 pieces of 2 KV heads each per list.
                let hands: Vec<ListHandOver> = (0..n as u32)
                    .map(|r| ListHandOver {
                        ranges_off: r * cap * 3,
                        item_conv: r * 12,
                        pieces_conv: 3,
                        item_exact: r * 12 + 6,
                        pieces_exact: 3,
                        kv_heads: 2,
                    })
                    .collect();
                let hands_b = upload(d, &ListHandOver::to_bytes(&hands));
                let items = DeviceBuffer::new(d, (n * 12 * std::mem::size_of::<AttnItem>()) as u64)
                    .unwrap();
                items.write(0, &vec![0u8; n * 12 * 48]).unwrap();
                // SAFETY: the records name items and ranges inside the buffers.
                unsafe {
                    gpu.q4
                        .hand_over(
                            &gpu.stream,
                            hands_b.ptr(),
                            counts.ptr(),
                            lists.ptr(),
                            items.ptr(),
                            n as u32,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let ranges = read_words(&lists, n * cap as usize * 3);
                let items_w = read_words(&items, n * 12 * 12);
                for r in 0..n {
                    let c = &counts_w[r * 4..r * 4 + 4];
                    for kind in 0..2 {
                        let (n_ranges, cells) = (c[2 * kind], c[2 * kind + 1]);
                        let mut seen_ranges = 0;
                        let mut seen_cells = 0;
                        for piece in 0..3 {
                            for head in 0..2 {
                                let item =
                                    &items_w[(r * 12 + kind * 6 + piece * 2 + head) * 12..][..12];
                                let (off, nr, total) = (item[4], item[5], item[6]);
                                if head == 0 {
                                    let triples = &ranges[off as usize..][..3 * nr as usize];
                                    // A piece's ranges count their cells from the piece's start.
                                    let piece_cells: u32 = triples
                                        .as_chunks::<3>()
                                        .0
                                        .iter()
                                        .map(|t| t[1] - t[0])
                                        .sum();
                                    assert_eq!(
                                        piece_cells, total,
                                        "row {r}, list {kind}, piece {piece}"
                                    );
                                    if nr > 0 {
                                        assert_eq!(triples[2], 0, "the first range of a piece");
                                    }
                                    seen_ranges += nr;
                                    seen_cells += total;
                                }
                            }
                        }
                        assert_eq!(
                            (seen_ranges, seen_cells),
                            (n_ranges, cells),
                            "row {r}, list {kind}"
                        );
                    }
                }
            }
        }
    }
}

/// Scores of both signs, as an indexer with a weight for each head gives them, in rows of blocks
/// of one cell and of four (the CUDA tests' cases): the picks are the best by value, `0.0` and
/// `-0.0` one value, and of equal scores the lower cell.
#[test]
fn the_selection_orders_scores_of_both_signs() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x1001);
    for (cells, top_k, block) in [
        (1024usize, 512u32, 1u32),
        (20_000, 2048, 1),
        (200_000, 2048, 1),
        (20_000, 2048, 4),
        (200_000, 2048, 4),
    ] {
        let shape = IndexerShape { n_head: 4, key_dim: 128, block, top_k, rope_dim: 0 };
        let stride = cells / block as usize;
        let kinds = signed_rows(&mut rng, stride, (top_k / block) as usize);
        let n = kinds.len();
        let rows: Vec<AttnRow> = (0..n)
            .map(|i| AttnRow { table: 0, pos: (cells - 1 - i) as u32, slot_base: 0, n_slots: 0 })
            .collect();
        let scores: Vec<f32> = kinds.iter().flat_map(|(_, row)| row.iter().copied()).collect();
        let cap = shape.max_ranges(0);
        for gpu in gpus {
            let d = &gpu.device;
            let rows_b = upload(d, &AttnRow::to_bytes(&rows));
            for rule in [SelectionRule::CellBudget, SelectionRule::WholeBlocks] {
                // The selection uses the scores of long rows up.
                let scores_b = upload_f32(d, &scores);
                let lists = DeviceBuffer::new(d, (n * cap as usize * 12) as u64).unwrap();
                let counts = DeviceBuffer::new(d, (n * 16) as u64).unwrap();
                // SAFETY: the buffers have the sizes the launch reads and writes.
                unsafe {
                    gpu.q4
                        .select(
                            &gpu.stream,
                            shape,
                            rule,
                            rows_b.ptr(),
                            scores_b.ptr(),
                            None,
                            lists.ptr(),
                            counts.ptr(),
                            0,
                            n as u32,
                            stride as u32,
                            cap,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let lists = read_words(&lists, n * cap as usize * 3);
                let counts = read_words(&counts, n * 4);
                for (r, (what, scores)) in kinds.iter().enumerate() {
                    let c = &counts[r * 4..r * 4 + 4];
                    let list = &lists[r * cap as usize * 3..][..c[0] as usize * 3];
                    let len = rows[r].pos as usize + 1;
                    let want = select_cells(rule, &shape, len, &scores[..len / block as usize]);
                    assert_eq!(
                        cells_of(list, c[1]),
                        want,
                        "{what}: {len} cells in blocks of {block}, {rule:?}"
                    );
                }
            }
        }
    }
}

/// 2048 picks from long rows of single cells, in chunks and in rounds behind them (the CUDA tests'
/// cases): the picks are the reference's.
#[test]
fn the_selection_picks_long_rows_in_rounds() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2048);
    let shape = IndexerShape { n_head: 4, key_dim: 128, block: 1, top_k: 2048, rope_dim: 0 };
    let cap = shape.max_ranges(0);
    for longest in ROUND_EDGES {
        let (lengths, scores) = long_rows(&mut rng, longest);
        let rows: Vec<AttnRow> = lengths
            .iter()
            .map(|&n| AttnRow { table: 0, pos: n as u32 - 1, slot_base: 0, n_slots: 0 })
            .collect();
        let n = rows.len();
        for gpu in gpus {
            let d = &gpu.device;
            let (rows_b, scores_b) = (upload(d, &AttnRow::to_bytes(&rows)), upload_f32(d, &scores));
            let lists = DeviceBuffer::new(d, (n * cap as usize * 12) as u64).unwrap();
            let counts = DeviceBuffer::new(d, (n * 16) as u64).unwrap();
            // SAFETY: the buffers have the sizes the launch reads and writes.
            unsafe {
                gpu.q4
                    .select(
                        &gpu.stream,
                        shape,
                        SelectionRule::CellBudget,
                        rows_b.ptr(),
                        scores_b.ptr(),
                        None,
                        lists.ptr(),
                        counts.ptr(),
                        0,
                        n as u32,
                        longest as u32,
                        cap,
                    )
                    .unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let lists = read_words(&lists, n * cap as usize * 3);
            let counts = read_words(&counts, n * 4);
            for (row, &cells) in lengths.iter().enumerate() {
                let list = &lists[row * cap as usize * 3..][..counts[row * 4] as usize * 3];
                let got = cells_of(list, counts[row * 4 + 1]);
                let want = best(&scores[row * longest..][..cells], 2048);
                assert_eq!(got, want, "longest {longest} cells, row {row} of {cells}");
            }
        }
    }
}

/// The exact weight kernel (`Kernels::matvec_exact`, the stream mixers' and the n-gram block's
/// products) of every weight type gives the bits the F32 kernel gives for the decoded matrix
/// (within 1e-6 for the types whose value is a sum, and on a device that gives each type's kernel
/// a width of its own), and the definition within f32 rounding; a
/// type that holds no weights is refused by name.
#[test]
fn the_exact_products_are_those_of_the_decoded_matrix() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(23);
    for gpu in gpus {
        let d = &gpu.device;
        let kernels = Kernels::load(d).unwrap();
        for ty in blocks::TYPES {
            for (n_in, n_out, n_batch) in [(2560u32, 40u32, 1u32), (320, 77, 3), (10240, 9, 8)] {
                // The widths of the mixers' matrices, and 512 for a narrow one where 320 is not
                // whole blocks of the type.
                let n_in = if n_in % ty.block_values() == 0 { n_in } else { 512 };
                let blocks_per_row = (n_in / ty.block_values()) as usize;
                let rows: Vec<Vec<u8>> = (0..n_out)
                    .map(|_| blocks::random_blocks_of_one_size(&mut rng, ty, blocks_per_row))
                    .collect();
                let w = upload(d, &rows.concat());
                let mut decoded = vec![0.0f32; (n_in * n_out) as usize];
                for (row, bytes) in decoded.chunks_mut(n_in as usize).zip(&rows) {
                    ares_quant::dequantize(ty, bytes, row).unwrap();
                }
                let w_f32 = upload_f32(d, &decoded);
                let x = rng.floats((n_in * n_batch) as usize, 2.0);
                let act = upload(d, &ares_quant::act::quantize(&x));
                let y = DeviceBuffer::new(d, 4 * u64::from(n_out * n_batch)).unwrap();
                let y_f32 = DeviceBuffer::new(d, 4 * u64::from(n_out * n_batch)).unwrap();
                // SAFETY: the buffers have the sizes the launches read and write.
                unsafe {
                    kernels
                        .matvec_exact(
                            &gpu.stream,
                            ty,
                            w.ptr(),
                            act.ptr(),
                            y.ptr(),
                            n_in,
                            n_out,
                            n_batch,
                        )
                        .unwrap();
                    kernels
                        .matvec(
                            &gpu.stream,
                            GgmlType::F32,
                            w_f32.ptr(),
                            act.ptr(),
                            y_f32.ptr(),
                            n_in,
                            n_out,
                            n_batch,
                        )
                        .unwrap();
                }
                gpu.stream.synchronize().unwrap();
                let (got, want) = (
                    read_f32(&y, (n_out * n_batch) as usize),
                    read_f32(&y_f32, (n_out * n_batch) as usize),
                );
                if has_offset(ty) || d.runs_narrow_warps() {
                    let want64: Vec<f64> = want.iter().map(|v| f64::from(*v)).collect();
                    assert!(rel_max(&got, &want64) < 1e-6, "{ty} {n_in}x{n_out}x{n_batch}");
                } else {
                    assert_eq!(
                        got, want,
                        "{ty} {n_in}x{n_out}x{n_batch}: the bits of the decoded copy"
                    );
                }
                let exact: Vec<f64> = (0..(n_out * n_batch) as usize)
                    .map(|i| {
                        let (b, o) = (i / n_out as usize, i % n_out as usize);
                        (0..n_in as usize)
                            .map(|k| {
                                f64::from(decoded[o * n_in as usize + k])
                                    * f64::from(x[b * n_in as usize + k])
                            })
                            .sum()
                    })
                    .collect();
                assert!(rel_max(&got, &exact) < 1e-5, "{ty}: the product");
            }
        }
        // SAFETY: the launch is refused before anything runs.
        let refused = unsafe {
            kernels.matvec_exact(
                &gpu.stream,
                GgmlType::Q8_K,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                256,
                1,
                1,
            )
        };
        assert!(refused.unwrap_err().to_string().contains("q8_K"));
    }
}
