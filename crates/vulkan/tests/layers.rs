//! Tests of the layer kernels (`shaders/layer_*.comp`, `src/layers.rs`) that need
//! nothing but the quantization reference: the step record, the embedding
//! gather against `ares_quant::dequantize`, the norms, the fused quantization
//! (byte for byte against `Kernels::quantize_activations`), the rotary table and
//! the attention preparation against plain f64 formulas, and the merges of a tensor
//! split. The recurrent kernels (convolution, delta rule, commit) are held to
//! `ares_model`'s reference in `crates/model/tests/layers_vulkan.rs`, which needs that
//! crate.
//!
//! This file is the twin of `crates/cuda/tests/layers.rs`: the same references and the
//! same tolerances, so that the two backends are held to one standard.
//!
//! Like the other GPU tests they run only with `ARES_TEST_VULKAN=1`:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test layers
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use std::sync::OnceLock;

use ares_core::{Activation, GgmlType};
use ares_quant::act;
use ares_vulkan::{
    ActivationForm, AttentionShape, Device, DeviceBuffer, DevicePtr, EmbedRows, GatedNorm,
    KeptRows, Kernels, LayerKernels, MergeNorm, NormKind, OutputGate, PrefillPath, RopeParams,
    RopeYarn, Segment, StepRecord, Stream, Wire, partial_wire_bytes, test_devices,
};

/// The devices every test shares, opened once and never closed: the process leaves through
/// [`leave`].
static DEVICES: OnceLock<Option<&'static [Device]>> = OnceLock::new();

/// Ends the process at once when it exits, with the status it exits with (glibc's `on_exit`
/// hands it over): no exit handler of the driver runs and no device is destroyed. The NVIDIA
/// driver (615.78) compiles pipelines on threads of its own, and it crashes there when a
/// device is destroyed or its exit handlers run while one of them still works: seen as a
/// segmentation fault with devices that were never destroyed, and as an abort ("corrupted
/// size vs. prev_size" in `libnvidia-gpucomp`) with devices dropped by a handler at exit
/// after a long run that had made hundreds of pipelines. The kernel frees what the process
/// held.
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

/// Registers [`leave`] for the exit of the process.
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
        // The devices and switches of `ares_vulkan::test_devices` (`ARES_TEST_VULKAN_DEVICE`,
        // `ARES_TEST_VULKAN_SUBGROUP`, `ARES_TEST_VULKAN_PLAIN`).
        let ordinals = test_devices().expect("the Vulkan loader");
        if ordinals.is_empty() {
            eprintln!("skipped: the switches leave no device (the reasons are above)");
            return None;
        }
        // A device that refuses the layer kernels (lavapipe: its subgroups are narrower than 32) is
        // skipped, with its reason.
        let reports = ares_vulkan::device_reports().expect("the Vulkan loader");
        let opened: Vec<Device> = ordinals
            .into_iter()
            .filter(|&i| match &reports[i as usize].quantized_unsupported {
                Some(reason) => {
                    eprintln!("skipped on {}: {reason}", reports[i as usize].driver_name);
                    false
                }
                None => true,
            })
            .map(|i| Device::open(i).expect("open device"))
            .collect();
        leave_at_exit();
        if opened.is_empty() {
            return None;
        }
        Some(Box::leak(opened.into_boxed_slice()) as &'static [Device])
    })
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A value in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

struct Gpu {
    device: Device,
    stream: Stream,
    layers: LayerKernels,
    kernels: Kernels,
}

impl Gpu {
    fn new(device: &Device) -> Self {
        let kernels = Kernels::load(device).unwrap();
        Self {
            device: device.clone(),
            stream: Stream::new(device).unwrap(),
            layers: LayerKernels::load(&kernels).unwrap(),
            kernels,
        }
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
    fn empty(&self, bytes: u64) -> DeviceBuffer {
        let buffer = DeviceBuffer::new(&self.device, bytes.max(16)).unwrap();
        // Poison, so a kernel that does not write what it should is seen.
        buffer.write(0, &vec![0xFFu8; bytes as usize]).unwrap();
        buffer
    }
    fn read(&self, buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; n * 4];
        buffer.read(0, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
    fn read_bytes(&self, buffer: &DeviceBuffer, n: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0u8; n];
        buffer.read(0, &mut bytes).unwrap();
        bytes
    }
    fn step(&self, record: &StepRecord) -> DeviceBuffer {
        self.bytes(record.as_bytes())
    }
}

/// Prints the largest error a test saw on a device (`--nocapture`), as `ERR name value`.
fn report(gpu: &Gpu, name: &str, worst: f64) {
    eprintln!("ERR {name} [{}] {worst:.3e}", gpu.device.info().name);
}

fn random_floats(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.unit() * scale).collect()
}

/// Largest absolute difference, relative to the largest value of `reference`.
fn rel_max(got: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let scale = reference.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(reference).fold(0.0f64, |m, (g, r)| m.max((f64::from(*g) - r).abs())) / scale
}

// ---------------------------------------------------------------------------

#[test]
fn the_step_record_is_checked_and_laid_out() {
    let seg = |row0, n_rows, slot, direct| Segment { row0, n_rows, slot, pos0: 7, direct };
    let tokens = [10u32, 11, 12, 13, 14];
    let record =
        StepRecord::new(&[seg(0, 2, 5, true), seg(2, 3, 1, false)], &tokens, None, &[1, 4])
            .unwrap();
    let dims = record.dims();
    assert_eq!((dims.n_rows, dims.n_segs, dims.max_seg_rows, dims.n_out), (5, 2, 3, 2));
    let b = record.as_bytes();
    assert_eq!(b.len() % 16, 0);
    let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    assert_eq!((word(0), word(4), word(8)), (5, 2, 2));
    let (off_segs, off_tokens, off_pos, off_out) =
        (word(16) as usize, word(20) as usize, word(24) as usize, word(28) as usize);
    assert!([off_segs, off_tokens, off_pos, off_out].iter().all(|o| o % 16 == 0));
    // Segment 1: row0 2, 3 rows, slot 1, all accepted until told otherwise, position 7, not direct.
    let s1 = off_segs + 32;
    assert_eq!([word(s1), word(s1 + 4), word(s1 + 8), word(s1 + 12)], [2, 3, 1, 3]);
    assert_eq!((word(s1 + 16), word(s1 + 20)), (7, 0));
    assert_eq!(word(off_segs + 20), 1, "segment 0 is direct");
    assert_eq!(word(off_tokens + 12), 13);
    // Text positions: row 3 is the second row of segment 1: (8, 8, 8, 0).
    assert_eq!([0, 1, 2, 3].map(|k| word(off_pos + 3 * 16 + k * 4)), [8, 8, 8, 0]);
    assert_eq!((word(off_out), word(off_out + 4)), (1, 4));

    let mut record = record;
    record.set_accepted(1, 2).unwrap();
    assert_eq!(u32::from_le_bytes(record.as_bytes()[s1 + 12..s1 + 16].try_into().unwrap()), 2);
    assert!(record.set_accepted(1, 4).is_err());
    assert!(record.set_accepted(2, 0).is_err());
    assert_eq!(StepRecord::accepted_offset(1), (s1 + 12) as u64);

    // Overlap, overrun, a bad output row and a wrong number of positions are refused.
    assert!(
        StepRecord::new(&[seg(0, 3, 0, false), seg(2, 3, 1, false)], &tokens, None, &[]).is_err()
    );
    assert!(StepRecord::new(&[seg(3, 3, 0, false)], &tokens, None, &[]).is_err());
    assert!(StepRecord::new(&[seg(0, 5, 0, false)], &tokens, None, &[5]).is_err());
    assert!(StepRecord::new(&[seg(0, 5, 0, false)], &tokens, Some(&[[0; 4]; 4]), &[]).is_err());
    // An empty step is a valid record.
    let empty = StepRecord::new(&[], &[], None, &[]).unwrap();
    assert_eq!(empty.dims().n_rows, 0);
}

// ---------------------------------------------------------------------------

/// The blocks of the golden fixture of `ty` in `ares-quant` (`tests/golden/dequant_<type>.bin`),
/// which ggml's own code produced: blocks its quantizer made from float data, then raw random
/// ones whose index fields reach every entry of the type's codebooks and whose scales have
/// the values the format allows (f16 scales of the whole finite range, every E8M0 and UE4M3
/// byte, all the digits of a TQ1_0 byte). `ares_quant::dequantize` is held to ggml's values
/// for them bit for bit.
fn golden_blocks(ty: GgmlType) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../quant/tests/golden")
        .join(format!("dequant_{}.bin", ty.name()));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let word = |i: usize| u32::from_le_bytes(bytes[4 + 4 * i..8 + 4 * i].try_into().unwrap());
    assert_eq!(&bytes[..4], b"EQGD", "{}", path.display());
    assert_eq!((word(1), word(2), word(3)), (ty.id(), ty.block_values(), ty.block_bytes()));
    let n_blocks = word(4) as usize;
    bytes[32..32 + n_blocks * ty.block_bytes() as usize].to_vec()
}

#[test]
fn the_embedding_gather_decodes_every_weight_type() {
    let Some(gpus) = gpus() else { return };
    let types: Vec<GgmlType> =
        ares_core::ggml_type::ALL_TYPES.into_iter().filter(|t| t.is_weight()).collect();
    assert_eq!(types.len(), 28);
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut seen = 0.0f64;
        for &ty in &types {
            // Rows of three blocks (of 32 values for the float types, whose blocks are one
            // value), made of the blocks of the fixture in order.
            let n_embd = if ty.block_values() == 1 { 32 } else { 3 * ty.block_values() as usize };
            let row_bytes = ty.bytes_for(n_embd as u64).unwrap() as usize;
            let blocks = golden_blocks(ty);
            let n_vocab = blocks.len() / row_bytes;
            assert!(n_vocab >= 8, "{ty}: the fixture has {} rows of {n_embd} values", n_vocab);
            let table = &blocks[..n_vocab * row_bytes];
            // Every row once, backwards, then a repeated row, the first one and two tokens
            // past the table.
            let mut tokens: Vec<u32> = (0..n_vocab as u32).rev().collect();
            tokens.extend([3, 0, n_vocab as u32, 77 + n_vocab as u32]);
            let segments =
                [Segment { row0: 0, n_rows: tokens.len() as u32, slot: 0, pos0: 0, direct: false }];
            let record = StepRecord::new(&segments, &tokens, None, &[]).unwrap();
            let (step, table_buf) = (gpu.step(&record), gpu.bytes(table));
            let out = gpu.empty((tokens.len() * n_embd * 4) as u64);
            let rows = EmbedRows {
                ty,
                n_vocab: n_vocab as u32,
                n_embd: n_embd as u32,
                kept: KeptRows {
                    rows: table_buf.ptr(),
                    tokens: DevicePtr::NULL,
                    count: n_vocab as u32,
                },
                staged: DevicePtr::NULL,
            };
            unsafe {
                gpu.layers
                    .embed_gather(&gpu.stream, step.ptr(), record.dims(), &rows, out.ptr())
                    .unwrap();
            }
            let got = gpu.read(&out, tokens.len() * n_embd);
            for (r, &token) in tokens.iter().enumerate() {
                let mut want = vec![0.0f32; n_embd];
                if (token as usize) < n_vocab {
                    let src = &table[token as usize * row_bytes..][..row_bytes];
                    ares_quant::dequantize(ty, src, &mut want).unwrap();
                }
                // The kernel may fuse a multiply and an add where the reference does not: a
                // tolerance of the largest finite value of the row. Infinities (the largest
                // MXFP4 scales overflow) and the NaNs of the float types must be the same.
                let scale =
                    want.iter().filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
                for (i, (g, w)) in got[r * n_embd..][..n_embd].iter().zip(&want).enumerate() {
                    let ok = if w.is_finite() {
                        seen = seen.max(f64::from((g - w).abs() / scale.max(f32::MIN_POSITIVE)));
                        (g - w).abs() <= 2e-6 * scale
                    } else {
                        g == w || (g.is_nan() && w.is_nan())
                    };
                    assert!(
                        ok,
                        "{ty} row {r} (token {token}) value {i}: {g} for {w}, scale {scale}"
                    );
                }
            }
        }
        report(&gpu, "embed_gather", seen);
        // A type that holds no weights is refused by name.
        let record = StepRecord::new(&[], &[], None, &[]).unwrap();
        let buf = gpu.bytes(&[0u8; 64]);
        for ty in [GgmlType::Q8_K, GgmlType::I8, GgmlType::F64] {
            let rows = EmbedRows {
                ty,
                n_vocab: 1,
                n_embd: 256,
                kept: KeptRows { rows: buf.ptr(), tokens: DevicePtr::NULL, count: 1 },
                staged: DevicePtr::NULL,
            };
            let err = unsafe {
                gpu.layers.embed_gather(&gpu.stream, buf.ptr(), record.dims(), &rows, buf.ptr())
            };
            assert!(err.unwrap_err().to_string().contains(ty.name()), "{ty}");
        }
    }
}

/// A table of `n` rows of three Q8_0 blocks with scales of one, so that no value is a NaN.
fn q8_table(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut table: Vec<u8> = (0..n * 102).map(|_| (rng.unit() * 120.0) as i8 as u8).collect();
    assert_eq!(GgmlType::Q8_0.block_bytes(), 34);
    for block in table.as_chunks_mut::<34>().0 {
        block[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    }
    table
}

#[test]
fn the_embedding_gather_takes_a_row_from_the_rows_the_device_keeps_or_the_staged_one() {
    let Some(gpus) = gpus() else { return };
    let ty = GgmlType::Q8_0;
    let (n_vocab, n_embd) = (40usize, 96usize);
    let row_bytes = ty.bytes_for(n_embd as u64).unwrap() as usize;
    assert_eq!(row_bytes, 102);
    let mut rng = Rng(11);
    // The table, and the rows the host stages, which differ from it so that the source of
    // a row shows in its values.
    let table = q8_table(&mut rng, n_vocab);
    let other = q8_table(&mut rng, n_vocab);
    let decode = |rows: &[u8], row: usize| {
        let mut values = vec![0.0f32; n_embd];
        ares_quant::dequantize(ty, &rows[row * row_bytes..][..row_bytes], &mut values).unwrap();
        values
    };
    let zeros = vec![0.0f32; n_embd];
    // The device keeps the rows of the tokens 3, 4, 17, 18 and 30 (as a list), or of the
    // tokens 0 to 4 (as a prefix).
    let listed: Vec<u32> = vec![3, 4, 17, 18, 30];
    let listed_rows: Vec<u8> = listed
        .iter()
        .flat_map(|&t| table[t as usize * row_bytes..][..row_bytes].to_vec())
        .collect();
    let prefix = 5;
    // Tokens kept by both, by one, by neither, and past the table.
    let tokens: Vec<u32> = vec![17, 5, 30, 3, 39, 0, 4, 40, 41, u32::MAX, 18, 2];
    let n = tokens.len();
    for device in gpus {
        let gpu = Gpu::new(device);
        let segments = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: false }];
        let record = StepRecord::new(&segments, &tokens, None, &[]).unwrap();
        let step = gpu.step(&record);
        // Row `r` of the step is staged from `other` for the token it has; a kept token's
        // staged row is the wrong one, which must not be read.
        let staged: Vec<u8> = tokens
            .iter()
            .flat_map(|&t| {
                let row = (t as usize + 1) % n_vocab;
                other[row * row_bytes..][..row_bytes].to_vec()
            })
            .collect();
        let (listed_buf, tokens_buf) = (
            gpu.bytes(&listed_rows),
            gpu.bytes(&listed.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()),
        );
        let prefix_buf = gpu.bytes(&table[..prefix * row_bytes]);
        let staged_buf = gpu.bytes(&staged);
        let run = |kept: KeptRows, staged: DevicePtr| {
            let out = gpu.empty((n * n_embd * 4) as u64);
            let source =
                EmbedRows { ty, n_vocab: n_vocab as u32, n_embd: n_embd as u32, kept, staged };
            unsafe {
                gpu.layers
                    .embed_gather(&gpu.stream, step.ptr(), record.dims(), &source, out.ptr())
                    .unwrap();
            }
            gpu.read(&out, n * n_embd)
        };
        let list = KeptRows { rows: listed_buf.ptr(), tokens: tokens_buf.ptr(), count: 5 };
        let first = KeptRows { rows: prefix_buf.ptr(), tokens: DevicePtr::NULL, count: 5 };
        let cases: [(&str, KeptRows, DevicePtr); 4] = [
            ("a list and staged rows", list, staged_buf.ptr()),
            ("a prefix and staged rows", first, staged_buf.ptr()),
            ("staged rows only", KeptRows::NONE, staged_buf.ptr()),
            ("a list only", list, DevicePtr::NULL),
        ];
        for (what, kept, staged_ptr) in cases {
            let got = run(kept, staged_ptr);
            for (r, &t) in tokens.iter().enumerate() {
                let in_list = listed.iter().position(|&l| l == t);
                let kept_row = match what {
                    "a prefix and staged rows" => (t as usize) < prefix,
                    "staged rows only" => false,
                    _ => in_list.is_some(),
                };
                let want = if t as usize >= n_vocab {
                    zeros.clone()
                } else if kept_row {
                    match what {
                        "a prefix and staged rows" => decode(&table, t as usize),
                        _ => decode(&listed_rows, in_list.unwrap()),
                    }
                } else if staged_ptr != DevicePtr::NULL {
                    decode(&staged, r)
                } else {
                    zeros.clone()
                };
                assert_eq!(
                    &got[r * n_embd..][..n_embd],
                    want.as_slice(),
                    "{what}: row {r} (token {t})"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------

fn norm_reference(
    x: &[f32],
    weight: Option<&[f32]>,
    w: usize,
    eps: f32,
    kind: NormKind,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(w) {
        let ssq: f64 = row.iter().map(|v| f64::from(*v).powi(2)).sum();
        let denom = match kind {
            NormKind::Rms => ssq / w as f64 + f64::from(eps),
            NormKind::L2 => ssq + f64::from(eps),
        };
        let scale = 1.0 / denom.sqrt();
        for (j, v) in row.iter().enumerate() {
            out.push(f64::from(*v) * scale * weight.map_or(1.0, |wt| f64::from(wt[j])));
        }
    }
    out
}

#[test]
fn head_norms_match_the_formulas() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0002);
        let mut seen = 0.0f64;
        for &width in &[32usize, 64, 128, 256, 1024] {
            for &rows in &[1usize, 7, 37] {
                for kind in [NormKind::Rms, NormKind::L2] {
                    for with_weight in [false, true] {
                        let x = random_floats(&mut rng, rows * width, 5.0);
                        let weight: Vec<f32> = (0..width).map(|_| 0.5 + rng.unit().abs()).collect();
                        let eps = 1e-6;
                        let want = norm_reference(
                            &x,
                            with_weight.then_some(&weight[..]),
                            width,
                            eps,
                            kind,
                        );
                        let (xb, wb) = (gpu.floats(&x), gpu.floats(&weight));
                        let yb = gpu.empty((x.len() * 4) as u64);
                        unsafe {
                            gpu.layers
                                .head_norm(
                                    &gpu.stream,
                                    kind,
                                    xb.ptr(),
                                    with_weight.then(|| wb.ptr()),
                                    yb.ptr(),
                                    rows as u32,
                                    width as u32,
                                    eps,
                                )
                                .unwrap();
                        }
                        let err = rel_max(&gpu.read(&yb, x.len()), &want);
                        seen = seen.max(err);
                        assert!(
                            err < 3e-7,
                            "{kind:?} w={width} rows={rows} weight={with_weight}: {err}"
                        );
                        // In place gives the same.
                        unsafe {
                            gpu.layers
                                .head_norm(
                                    &gpu.stream,
                                    kind,
                                    xb.ptr(),
                                    with_weight.then(|| wb.ptr()),
                                    xb.ptr(),
                                    rows as u32,
                                    width as u32,
                                    eps,
                                )
                                .unwrap();
                        }
                        assert_eq!(gpu.read(&xb, x.len()), gpu.read(&yb, x.len()));
                    }
                }
            }
        }
        report(&gpu, "head_norm", seen);
        // Widths the kernel does not do are refused.
        let b = gpu.floats(&[0.0; 64]);
        assert!(
            unsafe {
                gpu.layers.head_norm(&gpu.stream, NormKind::Rms, b.ptr(), None, b.ptr(), 1, 6, 1e-6)
            }
            .is_err()
        );
        assert!(
            unsafe {
                gpu.layers.head_norm(
                    &gpu.stream,
                    NormKind::Rms,
                    b.ptr(),
                    None,
                    b.ptr(),
                    1,
                    2048,
                    1e-6,
                )
            }
            .is_err()
        );
    }
}

#[test]
fn the_gather_of_output_rows_copies_and_norms() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0003);
        let (n_rows, d) = (11usize, 1024usize);
        let x = random_floats(&mut rng, n_rows * d, 3.0);
        let weight: Vec<f32> = (0..d).map(|_| 0.5 + rng.unit().abs()).collect();
        let out_rows = [10u32, 0, 4, 4, 7];
        let segments = [Segment { row0: 0, n_rows: 11, slot: 0, pos0: 0, direct: false }];
        let record = StepRecord::new(&segments, &vec![0; n_rows], None, &out_rows).unwrap();
        let (step, xb, wb) = (gpu.step(&record), gpu.floats(&x), gpu.floats(&weight));
        let yb = gpu.empty((out_rows.len() * d * 4) as u64);
        unsafe {
            gpu.layers
                .gather_rows(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    xb.ptr(),
                    None,
                    yb.ptr(),
                    d as u32,
                    1e-6,
                )
                .unwrap();
        }
        let copied = gpu.read(&yb, out_rows.len() * d);
        for (i, &r) in out_rows.iter().enumerate() {
            assert_eq!(&copied[i * d..(i + 1) * d], &x[r as usize * d..(r as usize + 1) * d]);
        }
        unsafe {
            gpu.layers
                .gather_rows(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    xb.ptr(),
                    Some(wb.ptr()),
                    yb.ptr(),
                    d as u32,
                    1e-6,
                )
                .unwrap();
        }
        let picked: Vec<f32> = out_rows
            .iter()
            .flat_map(|&r| x[r as usize * d..(r as usize + 1) * d].to_vec())
            .collect();
        let want = norm_reference(&picked, Some(&weight), d, 1e-6, NormKind::Rms);
        let err = rel_max(&gpu.read(&yb, out_rows.len() * d), &want);
        report(&gpu, "gather_rows", err);
        assert!(err < 3e-7, "{err}");
    }
}

// ---------------------------------------------------------------------------

/// Checks the output of a fused kernel over `n_values` values against
/// `Kernels::quantize_activations` run on the f32 values the fused kernel kept behind its
/// codes and pairs, and returns those values. Equal bytes mean the fused kernel's codes,
/// scales, sums and copy are those of the separate kernel for the values it computed, so the
/// weight kernels cannot tell the two apart.
fn check_fused_layout(gpu: &Gpu, fused: &DeviceBuffer, n_values: usize, what: &str) -> Vec<f32> {
    let layout = act::Layout::of(n_values as u64);
    let total = layout.bytes as usize;
    let fused_bytes = gpu.read_bytes(fused, total);
    let x_at = layout.values_at as usize;
    assert_eq!(total, x_at + n_values * 4, "{what}: size");
    let copy: Vec<f32> =
        fused_bytes[x_at..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    // What the separate kernel writes: the same layout.
    let read = Kernels::quantized_activation_bytes(n_values as u32, 1) as usize;
    assert_eq!(read, total, "{what}: the layouts of the two");
    let (xb, qb) = (gpu.floats(&copy), gpu.empty(read as u64));
    unsafe {
        gpu.kernels
            .quantize_activations(&gpu.stream, xb.ptr(), qb.ptr(), n_values as u32, 1)
            .unwrap();
    }
    let separate = gpu.read_bytes(&qb, read);
    let codes = n_values;
    assert_eq!(&fused_bytes[..codes], &separate[..codes], "{what}: int8 codes");
    let (ds_at, ds_end) = (layout.pairs_at as usize, layout.pairs_end as usize);
    assert_eq!(&fused_bytes[ds_at..ds_end], &separate[ds_at..ds_end], "{what}: scales and sums");
    assert_eq!(&fused_bytes[x_at..], &separate[x_at..], "{what}: the f32 values");
    copy
}

#[test]
fn swiglu_with_quantization_is_the_separate_kernels() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0004);
        let mut seen = 0.0f64;
        for &n_values in &[32usize, 96, 4096, 17408 * 2] {
            let gate = random_floats(&mut rng, n_values, 6.0);
            let up = random_floats(&mut rng, n_values, 2.0);
            let (gb, ub) = (gpu.floats(&gate), gpu.floats(&up));
            let act = gpu.empty(act::Layout::of(n_values as u64).bytes);
            unsafe {
                gpu.layers
                    .hidden_quant(
                        &gpu.stream,
                        Activation::PLAIN,
                        Some(gb.ptr()),
                        ub.ptr(),
                        act.ptr(),
                        n_values as u32,
                    )
                    .unwrap();
            }
            let copy = check_fused_layout(&gpu, &act, n_values, "swiglu");
            let want: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    let g = f64::from(*g);
                    g / (1.0 + (-g).exp()) * f64::from(*u)
                })
                .collect();
            let err = rel_max(&copy, &want);
            seen = seen.max(err);
            assert!(err < 3e-7, "swiglu n={n_values}: {err}");
        }
        report(&gpu, "hidden_quant", seen);
        let b = gpu.floats(&[0.0; 64]);
        assert!(
            unsafe {
                gpu.layers.hidden_quant(
                    &gpu.stream,
                    Activation::PLAIN,
                    Some(b.ptr()),
                    b.ptr(),
                    b.ptr(),
                    40,
                )
            }
            .is_err()
        );
    }
}

/// The other activations of a feed-forward part as `hidden_quant` writes the quantized form: the
/// formula of the reference, and a value that is no number stays one. The f16 form is held in
/// `qwen35_layout.rs` and `the_fused_kernels_write_the_f16_activations_of_a_conversion`. A gate
/// that the activation has no matrix for is refused, as is one that is missing.
#[test]
fn every_activation_of_a_part_matches_its_formula_when_quantized() {
    let Some(gpus) = gpus() else { return };
    let activations = [
        Activation::SwiGlu { clamp: Some(10.0) },
        Activation::SwiGlu { clamp: Some(0.5) },
        Activation::SquaredRelu { bound: 16.0 },
        Activation::SquaredRelu { bound: 1.0 },
    ];
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0014);
        let (rows, width) = (3u32, 4096u32);
        let n = (rows * width) as usize;
        let (gate, up) = (random_floats(&mut rng, n, 12.0), random_floats(&mut rng, n, 12.0));
        let (gb, ub) = (gpu.floats(&gate), gpu.floats(&up));
        let wide = |v: &[f32]| v.iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
        for activation in activations {
            let gate_ptr = activation.has_gate().then(|| gb.ptr());
            // An up without a gate is one matrix here: the halves of the reference in one.
            let want = match activation.has_gate() {
                true => activation.hidden(&wide(&gate), &wide(&up)),
                false => activation.hidden(&wide(&up), &[]),
            };
            let layout = act::Layout::of(n as u64);
            let act = gpu.empty(layout.bytes);
            // SAFETY: the buffers hold `n` values and their activations.
            unsafe {
                gpu.layers
                    .hidden_quant(&gpu.stream, activation, gate_ptr, ub.ptr(), act.ptr(), n as u32)
                    .unwrap();
            }
            let copy = check_fused_layout(&gpu, &act, n, "hidden values");
            let err = rel_max(&copy, &want);
            assert!(err < 1e-6, "{activation:?}: {err}");
            // SAFETY: as above; refused before anything runs.
            let other = unsafe {
                let gate = if activation.has_gate() { None } else { Some(gb.ptr()) };
                gpu.layers.hidden_quant(&gpu.stream, activation, gate, ub.ptr(), act.ptr(), 64)
            };
            assert!(other.is_err(), "{activation:?} with the other number of matrices");
        }
        // One value that is no number in gate and one in up stay ones, as the design says (the
        // clamp is a comparison and a choice). An activation without a gate reads only up.
        let (gate_nan, up_nan) = (n / 3 + 3, 2 * n / 3 + 5);
        let (mut gate_at, mut up_at) = (gate.clone(), up.clone());
        gate_at[gate_nan] = f32::NAN;
        up_at[up_nan] = f32::NAN;
        let (gb_nan, ub_nan) = (gpu.floats(&gate_at), gpu.floats(&up_at));
        for activation in activations {
            let gate_ptr = activation.has_gate().then(|| gb_nan.ptr());
            let want = match activation.has_gate() {
                true => activation.hidden(&wide(&gate), &wide(&up)),
                false => activation.hidden(&wide(&up), &[]),
            };
            let layout = act::Layout::of(n as u64);
            let act = gpu.empty(layout.bytes);
            // SAFETY: the buffers hold `n` values and their activations.
            unsafe {
                gpu.layers
                    .hidden_quant(
                        &gpu.stream,
                        activation,
                        gate_ptr,
                        ub_nan.ptr(),
                        act.ptr(),
                        n as u32,
                    )
                    .unwrap();
            }
            let bytes = gpu.read_bytes(&act, layout.bytes as usize);
            let copy: Vec<f32> = bytes[layout.values_at as usize..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert_eq!(copy.len(), n);
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
            let mut err = 0.0f64;
            for (i, (got, expected)) in copy.iter().zip(&want).enumerate() {
                let is_nan = i == up_nan || (activation.has_gate() && i == gate_nan);
                if is_nan {
                    assert!(got.is_nan(), "{activation:?}: value {i} is {got}, not a number");
                } else {
                    assert!(got.is_finite(), "{activation:?}: value {i} is {got}");
                    err = err.max((f64::from(*got) - expected).abs());
                }
            }
            assert!(err / scale < 1e-6, "{activation:?}: {:.2e} from the formula", err / scale);
        }
    }
}

#[test]
fn the_gated_norm_with_quantization_matches_its_formula_and_the_layout() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0005);
        let mut seen = 0.0f64;
        for &(heads, width, rows) in
            &[(48usize, 128usize, 1usize), (16, 128, 7), (6, 64, 5), (4, 256, 3)]
        {
            let (silu, sigmoid) = (OutputGate::Silu, OutputGate::Sigmoid);
            let in_front = GatedNorm { gate: silu, in_front: true };
            // The gate behind the norm and one weight for all heads, as the Qwen models have it; in
            // front of it and a weight for each head, as Mistral 5 Nano has it.
            for (norm, weight_heads) in [
                (GatedNorm::behind(silu), 1),
                (GatedNorm::behind(sigmoid), 1),
                (in_front, heads),
                (in_front, 1),
            ] {
                let n = rows * heads * width;
                let o = random_floats(&mut rng, n, 4.0);
                let z = random_floats(&mut rng, n, 5.0);
                let weight: Vec<f32> =
                    (0..weight_heads * width).map(|_| 0.3 + rng.unit().abs()).collect();
                let (ob, zb, wb) = (gpu.floats(&o), gpu.floats(&z), gpu.floats(&weight));
                let act = gpu.empty(act::Layout::of(n as u64).bytes);
                unsafe {
                    gpu.layers
                        .gated_norm_quant(
                            &gpu.stream,
                            norm,
                            ob.ptr(),
                            zb.ptr(),
                            (wb.ptr(), weight_heads as u32),
                            act.ptr(),
                            (rows * heads) as u32,
                            width as u32,
                            1e-6,
                            None,
                        )
                        .unwrap();
                }
                let copy = check_fused_layout(&gpu, &act, n, "gated norm");
                let gates: Vec<f64> = z
                    .iter()
                    .map(|z| {
                        let z = f64::from(*z);
                        let sigmoid = 1.0 / (1.0 + (-z).exp());
                        match norm.gate {
                            OutputGate::Silu => z * sigmoid,
                            OutputGate::Sigmoid => sigmoid,
                        }
                    })
                    .collect();
                let gate = |(v, gate): (f64, &f64)| v * gate;
                let normed = |v: &[f32]| norm_reference(v, None, width, 1e-6, NormKind::Rms);
                let mut want: Vec<f64> = if norm.in_front {
                    let gated = o.iter().map(|v| f64::from(*v)).zip(&gates).map(gate);
                    normed(&gated.map(|v| v as f32).collect::<Vec<f32>>())
                } else {
                    normed(&o).into_iter().zip(&gates).map(gate).collect()
                };
                for (v, w) in want.iter_mut().zip(weight.iter().cycle()) {
                    *v *= f64::from(*w);
                }
                let err = rel_max(&copy, &want);
                seen = seen.max(err);
                assert!(err < 6e-7, "{norm:?} {heads}x{width} rows={rows}: {err}");
            }
        }
        report(&gpu, "gated_norm_quant", seen);
        let b = gpu.floats(&[0.0; 64]);
        assert!(
            unsafe {
                gpu.layers.gated_norm_quant(
                    &gpu.stream,
                    GatedNorm::behind(OutputGate::Silu),
                    b.ptr(),
                    b.ptr(),
                    (b.ptr(), 1),
                    b.ptr(),
                    1,
                    96,
                    1e-6,
                    None,
                )
            }
            .is_err()
        );
        // A weight of no heads, and items that are no multiple of the weight heads, are refused.
        let n = 3 * 64;
        let (ob, zb, wb) = (
            gpu.floats(&vec![0.0f32; n]),
            gpu.floats(&vec![0.0f32; n]),
            gpu.floats(&vec![0.0f32; 2 * 64]),
        );
        let act = gpu.empty(act::Layout::of(n as u64).bytes);
        for (items, weight_heads) in [(1u32, 0u32), (3, 2)] {
            // SAFETY: the buffers hold three items' values and the weight heads' norm.
            let refused = unsafe {
                gpu.layers.gated_norm_quant(
                    &gpu.stream,
                    GatedNorm::behind(OutputGate::Silu),
                    ob.ptr(),
                    zb.ptr(),
                    (wb.ptr(), weight_heads),
                    act.ptr(),
                    items,
                    64,
                    1e-6,
                    None,
                )
            };
            assert!(refused.is_err(), "{items} items of {weight_heads} weight heads were taken");
        }
    }
}

// ---------------------------------------------------------------------------

/// `(cos, sin)` of pair `p` of a row with positions `pos` (time, height, width, extra).
fn rope_pair(pos: [i32; 4], p: usize, rope: &RopeParams) -> (f64, f64) {
    let total: usize = rope.sections.iter().map(|s| *s as usize).sum();
    let sector = p % total;
    let s = rope.sections.map(|s| s as usize);
    let stream = if sector.is_multiple_of(3) && sector < 3 * s[0] {
        0
    } else if sector % 3 == 1 && sector < 3 * s[1] {
        1
    } else if sector % 3 == 2 && sector < 3 * s[2] {
        2
    } else {
        3
    };
    let freq = f64::from(rope.freq_base).powf(-2.0 * p as f64 / f64::from(rope.dim));
    let angle = f64::from(pos[stream]) * freq;
    (angle.cos(), angle.sin())
}

/// `(cos, sin)` of pair `p` with `yarn`'s scaling: ggml's `rope_yarn` with the ramp's bounds
/// as the table kernel takes them (`ares_model::yarn` holds the same arithmetic to ggml's).
fn yarn_pair(pos: [i32; 4], p: usize, rope: &RopeParams, yarn: &RopeYarn) -> (f64, f64) {
    let total: usize = rope.sections.iter().map(|s| *s as usize).sum();
    let sector = p % total;
    let s3 = rope.sections.map(|s| s as usize);
    let stream = if sector.is_multiple_of(3) && sector < 3 * s3[0] {
        0
    } else if sector % 3 == 1 && sector < 3 * s3[1] {
        1
    } else if sector % 3 == 2 && sector < 3 * s3[2] {
        2
    } else {
        3
    };
    let freq = f64::from(rope.freq_base).powf(-2.0 * p as f64 / f64::from(rope.dim));
    let angle = f64::from(pos[stream]) * freq;
    let (low, high) = (f64::from(yarn.low), f64::from(yarn.high));
    let y = (p as f64 - low) / (high - low).max(0.001);
    let mix = (1.0 - y.clamp(0.0, 1.0)) * f64::from(yarn.keep);
    let angle = angle / f64::from(yarn.factor) * (1.0 - mix) + angle * mix;
    let m = f64::from(yarn.magnitude);
    (angle.cos() * m, angle.sin() * m)
}

/// YaRN's table (#344) for Qwen4-35B-A3B's rotary geometry, trained to 262 144 tokens as
/// Flash-Next and Qwen3.8 27B are, at positions past that, to a million, for
/// factors 2 and 4, with the trained angle kept whole and in part, and with an empty ramp:
/// the formula's cosines and sines, scaled by the magnitude.
#[test]
fn the_rope_table_scales_by_yarn() {
    let Some(gpus) = gpus() else { return };
    let rope = RopeParams {
        dim: 64,
        freq_base: 1e7,
        sections: [11, 11, 10, 0],
        normal: false,
        yarn: None,
    };
    let yarns = [
        RopeYarn { factor: 4.0, low: 14, high: 22, keep: 1.0, magnitude: 1.138_629_4 },
        RopeYarn { factor: 2.0, low: 15, high: 23, keep: 0.5, magnitude: 1.069_314_7 },
        RopeYarn { factor: 4.0, low: 18, high: 18, keep: 1.0, magnitude: 1.0 },
    ];
    for device in gpus {
        let gpu = Gpu::new(device);
        let segments = [
            Segment { row0: 0, n_rows: 2, slot: 0, pos0: 0, direct: true },
            Segment { row0: 2, n_rows: 2, slot: 1, pos0: 524_286, direct: false },
            Segment { row0: 4, n_rows: 1, slot: 2, pos0: 1_000_000, direct: false },
            Segment { row0: 5, n_rows: 1, slot: 3, pos0: 300_000, direct: false },
        ];
        let positions = vec![
            [0, 0, 0, 0],
            [1, 1, 1, 0],
            [524_286, 524_286, 524_286, 0],
            [524_287, 524_287, 524_287, 0],
            [1_000_000, 1_000_000, 1_000_000, 0],
            [300_000, 7, 35, 3],
        ];
        let n = positions.len();
        let record = StepRecord::new(&segments, &vec![0u32; n], Some(&positions), &[]).unwrap();
        let step = gpu.step(&record);
        let half = rope.dim as usize / 2;
        for yarn in yarns {
            let scaled = RopeParams { yarn: Some(yarn), ..rope };
            let table = gpu.empty((n * half * 8) as u64);
            unsafe {
                gpu.layers
                    .rope_table(&gpu.stream, step.ptr(), record.dims(), table.ptr(), scaled)
                    .unwrap();
            }
            let got = gpu.read(&table, n * half * 2);
            for r in 0..n {
                for p in 0..half {
                    let (c, s) = yarn_pair(positions[r], p, &rope, &yarn);
                    let (gc, gs) = (
                        f64::from(got[(r * half + p) * 2]),
                        f64::from(got[(r * half + p) * 2 + 1]),
                    );
                    assert!(
                        (gc - c).abs() < 2e-7 && (gs - s).abs() < 2e-7,
                        "{yarn:?} row {r} pair {p}: ({gc}, {gs}) vs ({c}, {s})"
                    );
                }
            }
        }
    }
}

#[test]
fn the_rope_table_and_the_attention_preparation_match_the_formulas() {
    let Some(gpus) = gpus() else { return };
    let rope = RopeParams {
        dim: 64,
        freq_base: 1e7,
        sections: [11, 11, 10, 0],
        normal: false,
        yarn: None,
    };
    let (nh, nkv, hd) = (6usize, 2usize, 256usize);
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0006);
        // Two sequences: one at position 0, one deep in its history, and a row with
        // three different position kinds (an image token) to exercise the sections.
        let segments = [
            Segment { row0: 0, n_rows: 3, slot: 0, pos0: 0, direct: true },
            Segment { row0: 3, n_rows: 2, slot: 1, pos0: 262_100, direct: false },
        ];
        let tokens = [0u32; 6];
        let mut positions = vec![[0i32; 4]; 6];
        for (t, p) in positions.iter_mut().enumerate().take(3) {
            *p = [t as i32; 4];
            p[3] = 0;
        }
        positions[3] = [262_100, 262_100, 262_100, 0];
        positions[4] = [262_101, 262_101, 262_101, 0];
        positions[5] = [100, 7, 35, 3];
        let segments5 = [
            segments[0],
            segments[1],
            Segment { row0: 5, n_rows: 1, slot: 2, pos0: 100, direct: false },
        ];
        let record = StepRecord::new(&segments5, &tokens, Some(&positions), &[]).unwrap();
        let n = 6usize;
        let step = gpu.step(&record);
        let half = rope.dim as usize / 2;
        let table = gpu.empty((n * half * 8) as u64);
        unsafe {
            gpu.layers
                .rope_table(&gpu.stream, step.ptr(), record.dims(), table.ptr(), rope)
                .unwrap();
        }
        let got = gpu.read(&table, n * half * 2);
        let mut seen = 0.0f64;
        for r in 0..n {
            for p in 0..half {
                let (c, s) = rope_pair(positions[r], p, &rope);
                let (gc, gs) =
                    (f64::from(got[(r * half + p) * 2]), f64::from(got[(r * half + p) * 2 + 1]));
                seen = seen.max((gc - c).abs()).max((gs - s).abs());
                assert!(
                    (gc - c).abs() < 1e-7 && (gs - s).abs() < 1e-7,
                    "row {r} pair {p}: ({gc}, {gs}) vs ({c}, {s})"
                );
            }
        }

        report(&gpu, "rope_table(absolute)", seen);

        // Plain RoPE (`normal`, the layers of a text model): every pair takes the row's first
        // position, whatever sections are given, and none are needed. The row with different
        // positions per kind tells it from the sectioned table.
        for sections in [[11, 11, 10, 0], [0, 0, 0, 0]] {
            let plain = RopeParams { sections, normal: true, ..rope };
            let table = gpu.empty((n * half * 8) as u64);
            unsafe {
                gpu.layers
                    .rope_table(&gpu.stream, step.ptr(), record.dims(), table.ptr(), plain)
                    .unwrap();
            }
            let got = gpu.read(&table, n * half * 2);
            for r in 0..n {
                for p in 0..half {
                    let freq =
                        f64::from(plain.freq_base).powf(-2.0 * p as f64 / f64::from(plain.dim));
                    let angle = f64::from(positions[r][0]) * freq;
                    let (gc, gs) = (
                        f64::from(got[(r * half + p) * 2]),
                        f64::from(got[(r * half + p) * 2 + 1]),
                    );
                    assert!(
                        (gc - angle.cos()).abs() < 1e-7 && (gs - angle.sin()).abs() < 1e-7,
                        "plain rope, sections {sections:?}, row {r} pair {p}: ({gc}, {gs})"
                    );
                }
            }
        }
        // The sectioned table of row 5 differs from the plain one, so the check above could fail.
        let (sectioned, _) = rope_pair(positions[5], 1, &rope);
        let freq = f64::from(rope.freq_base).powf(-2.0 / f64::from(rope.dim));
        assert!((sectioned - (f64::from(positions[5][0]) * freq).cos()).abs() > 1e-4);

        let qg = random_floats(&mut rng, n * nh * 2 * hd, 3.0);
        let k = random_floats(&mut rng, n * nkv * hd, 3.0);
        let q_norm: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
        let k_norm: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
        let (qgb, kb, qnb, knb) =
            (gpu.floats(&qg), gpu.floats(&k), gpu.floats(&q_norm), gpu.floats(&k_norm));
        for normal_rope in [false, true] {
            let shape = AttentionShape {
                n_head: nh as u32,
                n_kv_head: nkv as u32,
                head_dim: hd as u32,
                separate_gate: false,
                normal_rope,
            };
            for with_gate in [true, false] {
                let q_out = gpu.empty((n * nh * hd * 4) as u64);
                let gate_out = gpu.empty((n * nh * hd * 4) as u64);
                let k_out = gpu.empty((n * nkv * hd * 4) as u64);
                unsafe {
                    gpu.layers
                        .attn_prep(
                            &gpu.stream,
                            step.ptr(),
                            record.dims(),
                            shape,
                            rope.dim,
                            1e-6,
                            qgb.ptr(),
                            kb.ptr(),
                            Some(qnb.ptr()),
                            Some(knb.ptr()),
                            table.ptr(),
                            q_out.ptr(),
                            with_gate.then(|| gate_out.ptr()),
                            k_out.ptr(),
                        )
                        .unwrap();
                }
                let mut want_q = vec![0.0f64; n * nh * hd];
                let mut want_g = vec![0.0f64; n * nh * hd];
                let mut want_k = vec![0.0f64; n * nkv * hd];
                let rotate = |row: usize, head: &mut [f64]| {
                    let src = head.to_vec();
                    for p in 0..half {
                        let (c, s) = rope_pair(positions[row], p, &rope);
                        let (a, b) = if normal_rope { (2 * p, 2 * p + 1) } else { (p, p + half) };
                        head[a] = src[a] * c - src[b] * s;
                        head[b] = src[a] * s + src[b] * c;
                    }
                };
                for r in 0..n {
                    for h in 0..nh {
                        let src = &qg[(r * nh + h) * 2 * hd..][..2 * hd];
                        let mut head =
                            norm_reference(&src[..hd], Some(&q_norm), hd, 1e-6, NormKind::Rms);
                        rotate(r, &mut head);
                        want_q[(r * nh + h) * hd..][..hd].copy_from_slice(&head);
                        for j in 0..hd {
                            want_g[(r * nh + h) * hd + j] = f64::from(src[hd + j]);
                        }
                    }
                    for h in 0..nkv {
                        let src = &k[(r * nkv + h) * hd..][..hd];
                        let mut head = norm_reference(src, Some(&k_norm), hd, 1e-6, NormKind::Rms);
                        rotate(r, &mut head);
                        want_k[(r * nkv + h) * hd..][..hd].copy_from_slice(&head);
                    }
                }
                let (eq, ek) = (
                    rel_max(&gpu.read(&q_out, n * nh * hd), &want_q),
                    rel_max(&gpu.read(&k_out, n * nkv * hd), &want_k),
                );
                report(&gpu, "attn_prep", eq.max(ek));
                assert!(eq < 5e-7 && ek < 5e-7, "q {eq}, k {ek}");
                if with_gate {
                    assert_eq!(rel_max(&gpu.read(&gate_out, n * nh * hd), &want_g), 0.0);
                } else {
                    assert!(
                        gpu.read(&gate_out, 4).iter().all(|v| v.is_nan()),
                        "the gate must be left alone"
                    );
                }
            }
        }
    }
}

/// A separate output gate (`muse-glimmer`): the query projection holds the queries alone,
/// `attn_prep` leaves a gate output alone and refuses one given, and the queries match the
/// norm and normal RoPE of the formula.
#[test]
fn attention_prep_with_a_separate_gate_reads_queries_alone_and_refuses_a_gate_output() {
    let Some(gpus) = gpus() else { return };
    let rope = RopeParams {
        dim: 64,
        freq_base: 1e7,
        sections: [11, 11, 10, 0],
        normal: false,
        yarn: None,
    };
    let (nh, nkv, hd, n) = (4usize, 2usize, 128usize, 3usize);
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_005E);
        let positions: Vec<[i32; 4]> = (0..n).map(|i| [i as i32, i as i32, i as i32, 0]).collect();
        let segments = [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: 0, direct: true }];
        let record = StepRecord::new(&segments, &[0u32; 3], Some(&positions), &[]).unwrap();
        let step = gpu.step(&record);
        let half = rope.dim as usize / 2;
        let table = gpu.empty((n * half * 8) as u64);
        unsafe {
            gpu.layers
                .rope_table(&gpu.stream, step.ptr(), record.dims(), table.ptr(), rope)
                .unwrap();
        }
        let q = random_floats(&mut rng, n * nh * hd, 3.0);
        let k = random_floats(&mut rng, n * nkv * hd, 3.0);
        let q_norm: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
        let k_norm: Vec<f32> = (0..hd).map(|_| 0.5 + rng.unit().abs()).collect();
        let (qb, kb, qnb, knb) =
            (gpu.floats(&q), gpu.floats(&k), gpu.floats(&q_norm), gpu.floats(&k_norm));
        let shape = AttentionShape {
            n_head: nh as u32,
            n_kv_head: nkv as u32,
            head_dim: hd as u32,
            separate_gate: true,
            normal_rope: true,
        };
        let q_out = gpu.empty((n * nh * hd * 4) as u64);
        let k_out = gpu.empty((n * nkv * hd * 4) as u64);
        unsafe {
            gpu.layers
                .attn_prep(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    shape,
                    rope.dim,
                    1e-6,
                    qb.ptr(),
                    kb.ptr(),
                    Some(qnb.ptr()),
                    Some(knb.ptr()),
                    table.ptr(),
                    q_out.ptr(),
                    None,
                    k_out.ptr(),
                )
                .unwrap();
        }
        let rotate = |row: usize, head: &mut [f64]| {
            let src = head.to_vec();
            for p in 0..half {
                let (c, s) = rope_pair(positions[row], p, &rope);
                let (a, b) = (2 * p, 2 * p + 1);
                head[a] = src[a] * c - src[b] * s;
                head[b] = src[a] * s + src[b] * c;
            }
        };
        let mut want_q = vec![0.0f64; n * nh * hd];
        let mut want_k = vec![0.0f64; n * nkv * hd];
        for r in 0..n {
            for h in 0..nh {
                let src = &q[(r * nh + h) * hd..][..hd];
                let mut head = norm_reference(src, Some(&q_norm), hd, 1e-6, NormKind::Rms);
                rotate(r, &mut head);
                want_q[(r * nh + h) * hd..][..hd].copy_from_slice(&head);
            }
            for h in 0..nkv {
                let src = &k[(r * nkv + h) * hd..][..hd];
                let mut head = norm_reference(src, Some(&k_norm), hd, 1e-6, NormKind::Rms);
                rotate(r, &mut head);
                want_k[(r * nkv + h) * hd..][..hd].copy_from_slice(&head);
            }
        }
        let (eq, ek) = (
            rel_max(&gpu.read(&q_out, n * nh * hd), &want_q),
            rel_max(&gpu.read(&k_out, n * nkv * hd), &want_k),
        );
        assert!(eq < 5e-7 && ek < 5e-7, "separate gate: q {eq}, k {ek}");
        let gate = gpu.empty((n * nh * hd * 4) as u64);
        assert!(
            unsafe {
                gpu.layers.attn_prep(
                    &gpu.stream,
                    step.ptr(),
                    record.dims(),
                    shape,
                    rope.dim,
                    1e-6,
                    qb.ptr(),
                    kb.ptr(),
                    Some(qnb.ptr()),
                    Some(knb.ptr()),
                    table.ptr(),
                    q_out.ptr(),
                    Some(gate.ptr()),
                    k_out.ptr(),
                )
            }
            .is_err(),
            "a gate output is refused with a separate gate"
        );
    }
}

/// `scale_softcap_f32`: `scale * x`, then `cap * tanh(v / cap)` when `cap > 0`.
#[test]
fn scale_softcap_scales_then_caps_as_the_formula() {
    let Some(gpus) = gpus() else { return };
    let n = 1031usize;
    let input: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.137).sin() * 500.0).collect();
    for device in gpus {
        let gpu = Gpu::new(device);
        for (scale, cap) in [(0.196_116_13f32, 0.0f32), (0.196_116_13, 20.0), (1.0, 0.5)] {
            let x = gpu.floats(&input);
            unsafe {
                gpu.kernels.scale_softcap_f32(&gpu.stream, x.ptr(), n as u32, scale, cap).unwrap();
            }
            let got = gpu.read(&x, n);
            let scale = f64::from(scale);
            let cap = f64::from(cap);
            for (i, (g, v)) in got.iter().zip(&input).enumerate() {
                let scaled = f64::from(*v) * scale;
                let want = if cap > 0.0 { cap * (scaled / cap).tanh() } else { scaled };
                assert!(
                    (f64::from(*g) - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{scale} {cap}: value {i}: {g} vs {want}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------

/// A row as a reader of its wire form gets it: rounded to f16 after the division by the
/// power of two that keeps it in range, or as it is in the wide form. Returns the factor too.
fn through_the_wire(row: &[f32], form: Wire) -> (Vec<f32>, f32) {
    if form == Wire::F32 {
        return (row.to_vec(), 1.0);
    }
    let m = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let e = ((m.to_bits() >> 23) & 0xff) as i32 - 126;
    let k = (e - 15).max(0);
    let (down, up) = (2f32.powi(-k), 2f32.powi(k));
    (
        row.iter().map(|v| ares_quant::f16_to_f32(ares_quant::f32_to_f16(v * down)) * up).collect(),
        up,
    )
}

/// The merge of a tensor split on one device standing in for two: both partials are put
/// into wire form and merged once as the first device and once as the second. The wire
/// bytes and the sum must be the host's bit for bit (so every device holds the same
/// residual stream), the norm the formula's, and the quantized form the separate kernel's.
#[test]
fn the_merges_of_a_tensor_split_give_the_same_sum_and_its_norm() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0007);
        let mut seen = 0.0f64;
        for &(n_rows, d) in &[(5usize, 1024usize), (3, 96), (4, 5120), (1, 32)] {
            for form in [Wire::F16, Wire::F32] {
                // Row 1 is large enough to overflow f16 and row 2 is tiny.
                let rows = |rng: &mut Rng, scale: f32| -> Vec<f32> {
                    (0..n_rows * d)
                        .map(|i| {
                            let factor = match i / d {
                                1 => 3.0e5,
                                2 => 1.0e-6,
                                _ => 1.0,
                            };
                            rng.unit() * scale * factor
                        })
                        .collect()
                };
                let (pa, pb) = (rows(&mut rng, 2.0), rows(&mut rng, 3.0));
                let x0 = rows(&mut rng, 5.0);
                let weight: Vec<f32> = (0..d).map(|_| 0.5 + rng.unit().abs()).collect();
                let post_weight: Vec<f32> = (0..d).map(|_| 0.5 + rng.unit().abs()).collect();
                let wire_bytes = partial_wire_bytes(form, n_rows as u32, d as u32);
                let (pab, pbb, wb, pwb) = (
                    gpu.floats(&pa),
                    gpu.floats(&pb),
                    gpu.floats(&weight),
                    gpu.floats(&post_weight),
                );
                let (wa, wbuf) = (gpu.empty(wire_bytes), gpu.empty(wire_bytes));
                unsafe {
                    for (p, wire) in [(&pab, &wa), (&pbb, &wbuf)] {
                        gpu.layers
                            .partial_to_wire(
                                &gpu.stream,
                                form,
                                p.ptr(),
                                wire.ptr(),
                                n_rows as u32,
                                d as u32,
                            )
                            .unwrap();
                    }
                }
                // The wire bytes are the host's.
                let mut want = vec![0.0f32; n_rows * d];
                for (p, wire) in [(&pa, &wa), (&pb, &wbuf)] {
                    let got = gpu.read_bytes(wire, wire_bytes as usize);
                    let values_bytes = match form {
                        Wire::F16 => (n_rows * d * 2).next_multiple_of(4),
                        Wire::F32 => n_rows * d * 4,
                    };
                    for r in 0..n_rows {
                        let (seen, up) = through_the_wire(&p[r * d..(r + 1) * d], form);
                        let factor = f32::from_le_bytes(
                            got[values_bytes + 4 * r..][..4].try_into().unwrap(),
                        );
                        assert_eq!(factor, up, "{form:?} {n_rows}x{d}: factor of row {r}");
                        for (j, s) in seen.iter().enumerate() {
                            let on_wire = match form {
                                Wire::F16 => {
                                    let at = (r * d + j) * 2;
                                    ares_quant::f16_to_f32(u16::from_le_bytes([
                                        got[at],
                                        got[at + 1],
                                    ])) * factor
                                }
                                Wire::F32 => f32::from_le_bytes(
                                    got[(r * d + j) * 4..][..4].try_into().unwrap(),
                                ),
                            };
                            assert_eq!(
                                on_wire.to_bits(),
                                s.to_bits(),
                                "{form:?} {n_rows}x{d}: row {r} value {j} on the wire"
                            );
                            want[r * d + j] += s;
                        }
                    }
                }
                // x + (a + b), a first: the order of the devices.
                let sum: Vec<f32> = x0.iter().zip(&want).map(|(x, s)| x + s).collect();
                let sum64: Vec<f64> = sum.iter().map(|v| f64::from(*v)).collect();
                let normed = norm_reference(&sum, Some(&weight), d, 1e-6, NormKind::Rms);
                let post_eps = 1e-5f32;
                // The post-norm is of the partials before they join the residual.
                let post: Vec<f64> =
                    norm_reference(&want, Some(&post_weight), d, post_eps, NormKind::Rms);
                let post_x: Vec<f32> = x0.iter().zip(&post).map(|(v, p)| *v + *p as f32).collect();
                let post_x64: Vec<f64> = post_x.iter().map(|v| f64::from(*v)).collect();
                let post_normed = norm_reference(&post_x, Some(&weight), d, 1e-6, NormKind::Rms);
                for own_rank in [0u32, 1] {
                    let (own, peer) = if own_rank == 0 { (&wa, &wbuf) } else { (&wbuf, &wa) };
                    for mode in 0..6 {
                        let xb = gpu.floats(&x0);
                        let xn = gpu.empty((n_rows * d * 4) as u64);
                        let act = gpu.empty(act::Layout::of((n_rows * d) as u64).bytes);
                        let norm = match mode {
                            0 => MergeNorm::None,
                            1 => MergeNorm::Rows { weight: wb.ptr(), out: xn.ptr() },
                            2 => MergeNorm::Quantized { weight: wb.ptr(), act: act.ptr() },
                            3 => MergeNorm::PostNone { post_weight: pwb.ptr(), post_eps },
                            4 => MergeNorm::PostRows {
                                post_weight: pwb.ptr(),
                                post_eps,
                                weight: wb.ptr(),
                                out: xn.ptr(),
                            },
                            _ => MergeNorm::PostQuantized {
                                post_weight: pwb.ptr(),
                                post_eps,
                                weight: wb.ptr(),
                                act: act.ptr(),
                            },
                        };
                        unsafe {
                            gpu.layers
                                .merge_wire(
                                    &gpu.stream,
                                    form,
                                    xb.ptr(),
                                    own.ptr(),
                                    peer.ptr(),
                                    wire_bytes.next_multiple_of(16),
                                    1,
                                    own_rank,
                                    n_rows as u32,
                                    d as u32,
                                    norm,
                                    1e-6,
                                )
                                .unwrap();
                        }
                        let what = format!("{form:?} {n_rows}x{d} rank {own_rank} mode {mode}");
                        let got = gpu.read(&xb, n_rows * d);
                        let post = mode >= 3;
                        let want_x = if post { &post_x } else { &sum };
                        let want64 = if post { &post_x64 } else { &sum64 };
                        if !post {
                            for (i, (g, w)) in got.iter().zip(want_x).enumerate() {
                                assert_eq!(
                                    g.to_bits(),
                                    w.to_bits(),
                                    "{what}: value {i} of the sum"
                                );
                            }
                        }
                        let xerr = rel_max(&got, want64);
                        if post {
                            seen = seen.max(xerr);
                            assert!(xerr < 3e-7, "{what}: post-normed residual: {xerr}");
                        } else {
                            assert_eq!(xerr, 0.0, "{what}: the sum");
                        }
                        let want_norm = if post { &post_normed } else { &normed };
                        match mode {
                            1 | 4 => {
                                // Row by row: the rows differ by eleven orders of magnitude.
                                for r in 0..n_rows {
                                    let err = rel_max(
                                        &gpu.read(&xn, n_rows * d)[r * d..(r + 1) * d],
                                        &want_norm[r * d..(r + 1) * d],
                                    );
                                    seen = seen.max(err);
                                    assert!(err < 3e-7, "{what}: norm of row {r}: {err}");
                                }
                            }
                            2 | 5 => {
                                let copy = check_fused_layout(&gpu, &act, n_rows * d, &what);
                                for r in 0..n_rows {
                                    let err = rel_max(
                                        &copy[r * d..(r + 1) * d],
                                        &want_norm[r * d..(r + 1) * d],
                                    );
                                    seen = seen.max(err);
                                    assert!(err < 3e-7, "{what}: quantized norm of row {r}: {err}");
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        report(&gpu, "merge_wire(norm)", seen);
        // Rows that are not whole groups of 32 values, or wider than the register array, are
        // refused.
        let b = gpu.floats(&[0.0; 64]);
        assert!(
            unsafe { gpu.layers.partial_to_wire(&gpu.stream, Wire::F16, b.ptr(), b.ptr(), 1, 40) }
                .is_err()
        );
        assert!(
            unsafe {
                gpu.layers.partial_to_wire(
                    &gpu.stream,
                    Wire::F16,
                    b.ptr(),
                    b.ptr(),
                    1,
                    ares_vulkan::MAX_MERGE_WIDTH + 32,
                )
            }
            .is_err()
        );
    }
}

/// The fused kernels that write f16 activations write, byte for byte, what the conversion of
/// the values they compute writes: the gated norm and SwiGLU against the f32 copy their
/// quantizing twins keep (the twin of the test in `crates/model/tests/qwen35_layout.rs`; the
/// merges that write f16 are not built on Vulkan yet).
#[test]
fn the_fused_kernels_write_the_f16_activations_of_a_conversion() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        if !gpu.kernels.has_prefill_path(PrefillPath::F16) {
            if device.info().cooperative_matrix.is_empty() {
                // No f16 path without cooperative matrices means no f16 arithmetic in shaders
                // (which the tile kernels need): both kernels are refused by name, as the
                // conversion is, before any pipeline.
                let x = gpu.floats(&[0.0; 256]);
                let act = gpu.empty(4096);
                let refused = [
                    unsafe {
                        gpu.layers.gated_norm_f16(
                            &gpu.stream,
                            GatedNorm::behind(OutputGate::Silu),
                            x.ptr(),
                            x.ptr(),
                            (x.ptr(), 1),
                            act.ptr(),
                            1,
                            1,
                            128,
                            1e-6,
                            None,
                        )
                    },
                    unsafe {
                        gpu.layers.hidden_f16(
                            &gpu.stream,
                            Activation::PLAIN,
                            Some(x.ptr()),
                            x.ptr(),
                            act.ptr(),
                            1,
                            128,
                        )
                    },
                ];
                for result in refused {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(error, ares_vulkan::Error::Unsupported { .. }),
                        "{}: {error}",
                        device.info().name
                    );
                }
                eprintln!("{}: no f16 arithmetic, the f16 kernels refused", device.info().name);
            } else {
                eprintln!("skipped on {}: no f16 cooperative matrices", device.info().name);
            }
            continue;
        }
        let mut rng = Rng(0x5EED_000F);
        let f16_bytes = |n_in: u32, n: u32| Kernels::activation_bytes(ActivationForm::F16, n_in, n);
        let convert = |rows: DevicePtr, n_in: u32, n: u32| -> Vec<u8> {
            let out = gpu.empty(f16_bytes(n_in, n));
            unsafe {
                gpu.kernels
                    .prepare_activations(&gpu.stream, ActivationForm::F16, rows, out.ptr(), n_in, n)
                    .unwrap();
            }
            gpu.read_bytes(&out, f16_bytes(n_in, n) as usize)
        };

        // The gated norm: heads of every width, rows of one head to more heads than a
        // workgroup has clusters, both gates.
        for &(n, heads, width) in &[
            (1u32, 6u32, 128u32),
            (3, 40, 128),
            (9, 2, 64),
            (2, 1, 256),
            (5, 33, 64),
            (2, 48, 128),
        ] {
            let n_in = heads * width;
            let values = u64::from(n) * u64::from(n_in);
            let o = gpu.floats(&random_floats(&mut rng, values as usize, 3.0));
            let z = gpu.floats(&random_floats(&mut rng, values as usize, 4.0));
            let weight = gpu.floats(&random_floats(&mut rng, n_in as usize, 2.0));
            let act = gpu.empty(act::Layout::of(values).bytes);
            let got = gpu.empty(f16_bytes(n_in, n));
            let in_front = GatedNorm { gate: OutputGate::Silu, in_front: true };
            for (norm, weight_heads) in [
                (GatedNorm::behind(OutputGate::Silu), 1),
                (GatedNorm::behind(OutputGate::Sigmoid), 1),
                (in_front, heads),
            ] {
                unsafe {
                    gpu.layers
                        .gated_norm_quant(
                            &gpu.stream,
                            norm,
                            o.ptr(),
                            z.ptr(),
                            (weight.ptr(), weight_heads),
                            act.ptr(),
                            n * heads,
                            width,
                            1e-6,
                            None,
                        )
                        .unwrap();
                    gpu.layers
                        .gated_norm_f16(
                            &gpu.stream,
                            norm,
                            o.ptr(),
                            z.ptr(),
                            (weight.ptr(), weight_heads),
                            got.ptr(),
                            n,
                            heads,
                            width,
                            1e-6,
                            None,
                        )
                        .unwrap();
                }
                let want = convert(act.ptr().offset(act::Layout::of(values).values_at), n_in, n);
                let got = gpu.read_bytes(&got, f16_bytes(n_in, n) as usize);
                assert!(got == want, "gated norm, {n} rows of {heads} heads of {width}, {norm:?}");
            }
        }

        // The hidden values of a feed-forward part: rows up to the width of a large one.
        for &(n, n_in) in &[(1u32, 3584u32), (4, 17408), (7, 32), (2, 10880)] {
            let values = u64::from(n) * u64::from(n_in);
            let gate = gpu.floats(&random_floats(&mut rng, values as usize, 5.0));
            let up = gpu.floats(&random_floats(&mut rng, values as usize, 3.0));
            let act = gpu.empty(act::Layout::of(values).bytes);
            let got = gpu.empty(f16_bytes(n_in, n));
            for activation in [
                Activation::PLAIN,
                Activation::SwiGlu { clamp: Some(2.0) },
                Activation::SquaredRelu { bound: 4.0 },
            ] {
                let gate = activation.has_gate().then(|| gate.ptr());
                unsafe {
                    gpu.layers
                        .hidden_quant(&gpu.stream, activation, gate, up.ptr(), act.ptr(), n * n_in)
                        .unwrap();
                    gpu.layers
                        .hidden_f16(&gpu.stream, activation, gate, up.ptr(), got.ptr(), n, n_in)
                        .unwrap();
                }
                let want = convert(act.ptr().offset(act::Layout::of(values).values_at), n_in, n);
                let got = gpu.read_bytes(&got, f16_bytes(n_in, n) as usize);
                assert!(got == want, "{activation:?}, {n} rows of {n_in}");
            }
        }
        println!("{}: the fused f16 activations equal the conversion", device.info().name);
    }
}

/// The logits of a head that lies on the device in parts: the rows of each part put in their
/// place (the twin of the test in `crates/model/tests/qwen35_layout.rs`).
#[test]
fn rows_of_parts_are_put_in_their_place() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0010);
        let (n, widths) = (5u32, [777u32, 1234, 3]);
        let total: u32 = widths.iter().sum();
        let dst = gpu.floats(&vec![-1.0f32; (n * total) as usize]);
        let mut want = vec![0.0f32; (n * total) as usize];
        let mut at = 0;
        for width in widths {
            let src = random_floats(&mut rng, (n * width) as usize, 9.0);
            for r in 0..n as usize {
                let row = &src[r * width as usize..(r + 1) * width as usize];
                want[r * total as usize + at as usize..][..width as usize].copy_from_slice(row);
            }
            let src = gpu.floats(&src);
            unsafe {
                gpu.layers
                    .place_rows(&gpu.stream, src.ptr(), dst.ptr(), n, width, total, at)
                    .unwrap()
            };
            at += width;
        }
        let got = gpu.read(&dst, (n * total) as usize);
        assert!(
            got.iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())),
            "rows in their place"
        );
        // A part that does not fit the row is refused.
        let src = gpu.floats(&[0.0; 8]);
        let refused = unsafe {
            gpu.layers.place_rows(&gpu.stream, src.ptr(), dst.ptr(), 1, 8, total, total - 4)
        };
        assert!(refused.is_err());
    }
}
