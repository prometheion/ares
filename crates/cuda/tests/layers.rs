//! Tests of the layer kernels (`kernels/layers.cu`, `src/layers.rs`) that need
//! nothing but the quantization reference: the step record, the embedding
//! gather against `ares_quant::dequantize`, the norms, the fused quantization
//! (byte for byte against `Kernels::quantize_activations`), the rotary table and
//! the attention preparation against plain f64 formulas, and the chunked delta
//! rule of prompts against the row walk. The recurrent kernels (convolution,
//! delta rule, commit) are held to `ares_model`'s reference in
//! `crates/model/tests/layers_gpu.rs`, which needs that crate.
//!
//! Like the other GPU tests they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test layers
//! ```
//!
//! `ARES_TEST_GGUF` is not used here; the real-weight checks are in the model crate.

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::{Activation, GgmlType};
use ares_cuda::{
    AttentionShape, DELTA_CHUNK_MIN_ROWS, DELTA_CHUNK_STRIPES, DeltaPath, Device, DeviceBuffer,
    DevicePtr, EmbedRows, GatedNorm, KeptRows, Kernels, LayerKernels, NormKind, OutputGate,
    RecurrentShape, RopeParams, RopeYarn, Segment, StateFormat, StepDims, StepRecord, Stream,
    chunks_by_default,
};
use ares_quant::act;
use common::{Rng, gpus, rel_max};

mod common;

struct Gpu {
    device: Device,
    stream: Stream,
    layers: LayerKernels,
    kernels: Kernels,
}

impl Gpu {
    fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            stream: Stream::new(device, 0).unwrap(),
            layers: LayerKernels::load(device).unwrap(),
            kernels: Kernels::load(device).unwrap(),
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
            unsafe {
                gpu.layers
                    .embed_gather(
                        &gpu.stream,
                        step.ptr(),
                        record.dims(),
                        &EmbedRows {
                            ty,
                            n_vocab: n_vocab as u32,
                            n_embd: n_embd as u32,
                            kept: KeptRows {
                                rows: table_buf.ptr(),
                                tokens: DevicePtr::NULL,
                                count: n_vocab as u32,
                            },
                            staged: DevicePtr::NULL,
                        },
                        out.ptr(),
                    )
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
        // A type that holds no weights is refused by name.
        let record = StepRecord::new(&[], &[], None, &[]).unwrap();
        let buf = gpu.bytes(&[0u8; 64]);
        for ty in [GgmlType::Q8_K, GgmlType::I8, GgmlType::F64] {
            let err = unsafe {
                gpu.layers.embed_gather(
                    &gpu.stream,
                    buf.ptr(),
                    record.dims(),
                    &EmbedRows {
                        ty,
                        n_vocab: 1,
                        n_embd: 256,
                        kept: KeptRows::NONE,
                        staged: buf.ptr(),
                    },
                    buf.ptr(),
                )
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
        for &width in &[32usize, 64, 128, 256, 1024] {
            for &rows in &[1usize, 7, 37] {
                for kind in [NormKind::Rms, NormKind::L2] {
                    for with_weight in [false, true] {
                        let x = rng.floats(rows * width, 5.0);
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
        let x = rng.floats(n_rows * d, 3.0);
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
        assert!(err < 3e-7, "{err}");
    }
}

// ---------------------------------------------------------------------------

/// The quantized-activation bytes the weight kernels expect for `values`, made by
/// `Kernels::quantize_activations` from the f32 copy that a fused kernel
/// wrote into its own output. Equal bytes mean the fused kernel's codes, scales
/// and sums are those of the separate kernel for the values it computed.
fn check_fused_layout(gpu: &Gpu, fused: &DeviceBuffer, n_values: usize, what: &str) -> Vec<f32> {
    let total = act::Layout::of(n_values as u64).bytes as usize;
    let fused_bytes = gpu.read_bytes(fused, total);
    let x_at = total - n_values * 4;
    let copy: Vec<f32> =
        fused_bytes[x_at..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (xb, qb) = (gpu.floats(&copy), gpu.empty(total as u64));
    unsafe {
        gpu.kernels
            .quantize_activations(&gpu.stream, xb.ptr(), qb.ptr(), n_values as u32, 1)
            .unwrap();
    }
    let separate = gpu.read_bytes(&qb, total);
    assert_eq!(
        total as u64,
        Kernels::quantized_activation_bytes(n_values as u32, 1),
        "{what}: size"
    );
    let codes = n_values;
    assert_eq!(&fused_bytes[..codes], &separate[..codes], "{what}: int8 codes");
    let ds_at = codes.next_multiple_of(16);
    let ds_end = ds_at + n_values / 32 * 8;
    assert_eq!(&fused_bytes[ds_at..ds_end], &separate[ds_at..ds_end], "{what}: scales and sums");
    assert_eq!(&fused_bytes[x_at..], &separate[x_at..], "{what}: f32 copy");
    copy
}

#[test]
fn swiglu_with_quantization_is_the_separate_kernels() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0004);
        for &n_values in &[32usize, 96, 4096, 17408 * 2] {
            let gate = rng.floats(n_values, 6.0);
            let up = rng.floats(n_values, 2.0);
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
            assert!(err < 3e-7, "swiglu n={n_values}: {err}");
        }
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
        let (gate, up) = (rng.floats(n, 12.0), rng.floats(n, 12.0));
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

/// Room for the f16 activations of `rows` rows of `width` values, with their pitch.
fn act_f16_bytes(rows: usize, width: usize) -> u32 {
    Kernels::prefill_activation_bytes(ares_cuda::PrefillPath::F16, width as u32, rows as u32) as u32
}

#[test]
fn the_gated_norm_with_quantization_matches_its_formula_and_the_layout() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0x5EED_0005);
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
                let o = rng.floats(n, 4.0);
                let z = rng.floats(n, 5.0);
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
                // The f16 kernel gives the values the quantizing one does.
                let f16 = gpu.empty(u64::from(act_f16_bytes(rows, heads * width)));
                let values = gpu.empty((n * 4) as u64);
                // SAFETY: the buffers hold the rows of the case.
                unsafe {
                    gpu.layers
                        .gated_norm_f16(
                            &gpu.stream,
                            norm,
                            ob.ptr(),
                            zb.ptr(),
                            (wb.ptr(), weight_heads as u32),
                            f16.ptr(),
                            rows as u32,
                            heads as u32,
                            width as u32,
                            1e-6,
                            Some(values.ptr()),
                        )
                        .unwrap();
                }
                assert!(gpu.read(&values, n) == copy, "{norm:?} {heads}x{width}: the f16 kernel");
                let err = rel_max(&copy, &want);
                assert!(err < 6e-7, "{norm:?} {heads}x{width} rows={rows}: {err}");
            }
        }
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
        for r in 0..n {
            for p in 0..half {
                let (c, s) = rope_pair(positions[r], p, &rope);
                let (gc, gs) =
                    (f64::from(got[(r * half + p) * 2]), f64::from(got[(r * half + p) * 2 + 1]));
                assert!(
                    (gc - c).abs() < 1e-7 && (gs - s).abs() < 1e-7,
                    "row {r} pair {p}: ({gc}, {gs}) vs ({c}, {s})"
                );
            }
        }

        let qg = rng.floats(n * nh * 2 * hd, 3.0);
        let k = rng.floats(n * nkv * hd, 3.0);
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
        let q = rng.floats(n * nh * hd, 3.0);
        let k = rng.floats(n * nkv * hd, 3.0);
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
// The chunked delta rule of prompts against the row walk.

/// Rows of `heads` heads of 128 values, each head of length 1: q and k as the
/// convolution's norm leaves them.
fn unit_heads(rng: &mut Rng, rows: usize, heads: usize) -> Vec<f32> {
    let mut v = rng.floats(rows * heads * 128, 1.0);
    for head in v.chunks_mut(128) {
        let norm = head.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        head.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

/// A step of the delta rule: the rows of its segments and the state of their slots.
struct DeltaStep {
    shape: RecurrentShape,
    segments: Vec<Segment>,
    rows: usize,
    q: Vec<f32>,
    kv: Vec<f32>,
    alpha: Vec<f32>,
    beta_in: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    /// `[slot][value head][value][key]`, `slot_stride` values a slot.
    state: Vec<f32>,
    slot_stride: usize,
}

impl DeltaStep {
    fn new(rng: &mut Rng, n_k_heads: u32, n_v_heads: u32, segments: &[(u32, bool)]) -> Self {
        Self::of(rng, RecurrentShape::delta_rule(n_k_heads, n_v_heads, 128, 4), segments)
    }

    fn of(rng: &mut Rng, shape: RecurrentShape, segments: &[(u32, bool)]) -> Self {
        let (nk, nv) = (shape.n_k_heads as usize, shape.n_v_heads as usize);
        let updates = shape.updates as usize;
        let mut row0 = 0u32;
        // Slots in another order than the segments.
        let n = segments.len() as u32;
        let segments: Vec<Segment> = segments
            .iter()
            .enumerate()
            .map(|(i, &(n_rows, direct))| {
                let s = Segment { row0, n_rows, slot: (i as u32 * 3 + 1) % n, pos0: 0, direct };
                row0 += n_rows;
                s
            })
            .collect();
        let rows = row0 as usize;
        let q = unit_heads(rng, rows, nk);
        let (keys, values) = (updates * nk * 128, updates * shape.value_dim() as usize);
        let k = unit_heads(rng, rows, updates * nk);
        let v = rng.floats(rows * values, 1.0);
        let mut kv = Vec::with_capacity(rows * (keys + values));
        for r in 0..rows {
            kv.extend_from_slice(&k[r * keys..][..keys]);
            kv.extend_from_slice(&v[r * values..][..values]);
        }
        let slot_stride = shape.delta_state_len() as usize + 64;
        let mut state = vec![0.0f32; segments.len() * slot_stride];
        for slot in state.chunks_mut(slot_stride) {
            let values = rng.floats(shape.delta_state_len() as usize, 0.3);
            slot[..values.len()].copy_from_slice(&values);
        }
        Self {
            shape,
            segments,
            rows,
            q,
            kv,
            alpha: rng.floats(rows * nv, 2.0),
            beta_in: rng.floats(rows * updates * nv, 2.0),
            dt_bias: rng.floats(nv, 1.0),
            ssm_a: rng.floats(nv, 1.5).iter().map(|v| -v.exp()).collect(),
            state,
            slot_stride,
        }
    }

    /// The outputs and the state after the delta rule on `path`, from fresh copies of the
    /// inputs.
    fn run(
        &self,
        gpu: &Gpu,
        path: DeltaPath,
        format: StateFormat,
    ) -> ares_cuda::Result<(Vec<f32>, Vec<f32>)> {
        self.run_with_trees(gpu, path, format, DevicePtr::NULL)
    }

    /// [`DeltaStep::run`] with a tree scratch: the step then runs the kernel that walks trees.
    fn run_with_trees(
        &self,
        gpu: &Gpu,
        path: DeltaPath,
        format: StateFormat,
        tree_scratch: DevicePtr,
    ) -> ares_cuda::Result<(Vec<f32>, Vec<f32>)> {
        let record = StepRecord::new(&self.segments, &vec![0; self.rows], None, &[]).unwrap();
        let step = gpu.step(&record);
        let (q, kv) = (gpu.floats(&self.q), gpu.floats(&self.kv));
        let (alpha, beta_in) = (gpu.floats(&self.alpha), gpu.floats(&self.beta_in));
        let (dt_bias, ssm_a) = (gpu.floats(&self.dt_bias), gpu.floats(&self.ssm_a));
        let state = match format {
            StateFormat::F32 => gpu.floats(&self.state),
            StateFormat::F16 => gpu.bytes(
                &self
                    .state
                    .iter()
                    .flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
        };
        let out = gpu.empty((self.rows * self.shape.value_dim() as usize * 4) as u64);
        unsafe {
            gpu.layers.delta_window_on(
                path,
                &gpu.stream,
                step.ptr(),
                record.dims(),
                self.shape,
                format,
                q.ptr(),
                kv.ptr(),
                alpha.ptr(),
                beta_in.ptr(),
                dt_bias.ptr(),
                ssm_a.ptr(),
                state.ptr(),
                self.slot_stride as u64,
                out.ptr(),
                tree_scratch,
                0,
            )?;
        }
        let out = gpu.read(&out, self.rows * self.shape.value_dim() as usize);
        let state = match format {
            StateFormat::F32 => gpu.read(&state, self.state.len()),
            StateFormat::F16 => gpu
                .read_bytes(&state, self.state.len() * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| ares_quant::f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
        };
        Ok((out, state))
    }
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        d += (f64::from(*g) - f64::from(*w)).powi(2);
        n += f64::from(*w).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}

/// The bounds of the chunked delta rule against the row walk: q, k, the state and Delta go to
/// the tensor cores as f16 (2^-11), the solve and the decayed q.k products as TF32 rounded to
/// nearest (2^-11), and the walk rounds in another order. Relative to the largest value of the
/// walk's rows (outputs) or matrix (state), the same on the RTX 4070 and 3060 and every stripe
/// width. Measured 2026-12-08 over segments of up to a thousand rows with a short memory,
/// against the walk in the same state format: at most 7.5e-4 (outputs) and 1.03e-3 (state), as
/// root mean squares 5.6e-4 and 5.6e-4. Measured 2026-12-09 over 4096 rows with a long memory,
/// against the f32 walk in both formats: at most 1.01e-3 and 1.23e-3, as root mean squares
/// 9.0e-4 and 9.4e-4 (keys that share a direction; random keys about 6e-4).
const CHUNK_OUT_MAX: f64 = 3e-3;
const CHUNK_STATE_MAX: f64 = 3e-3;
/// The same as root mean squares.
const CHUNK_OUT_L2: f64 = 2e-3;
const CHUNK_STATE_L2: f64 = 2e-3;

#[test]
fn the_chunked_delta_rule_holds_to_the_row_walk() {
    let Some(gpus) = gpus() else { return };
    // A long prompt slice with a tail past its last chunk, one of whole chunks, one too short
    // for chunks, a window of drafts (never in chunks) and a decode row.
    let segments = [(1000, true), (48, true), (20, true), (70, false), (1, true)];
    let min_rows = 32;
    for device in gpus {
        let gpu = Gpu::new(device);
        let mut rng = Rng(0xC4_0251);
        for (n_k_heads, n_v_heads) in [(2u32, 2u32), (2, 4), (2, 6)] {
            let case = DeltaStep::new(&mut rng, n_k_heads, n_v_heads, &segments);
            let vd = case.shape.value_dim() as usize;
            let len = case.shape.delta_state_len() as usize;
            for format in [StateFormat::F32, StateFormat::F16] {
                let (want_out, want_state) = case.run(&gpu, DeltaPath::Rows, format).unwrap();
                for stripe in DELTA_CHUNK_STRIPES {
                    let path = DeltaPath::Chunks { min_rows, stripe };
                    let (out, state) = case.run(&gpu, path, format).unwrap();
                    let what = format!(
                        "{} {n_k_heads}/{n_v_heads} heads {format:?} stripe {stripe}",
                        device.info().name
                    );
                    let (mut worst_out, mut worst_state) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64));
                    for s in &case.segments {
                        let rows = s.row0 as usize * vd..(s.row0 + s.n_rows) as usize * vd;
                        let slot = s.slot as usize * case.slot_stride..;
                        let (got_s, want_s) =
                            (&state[slot.clone()][..len], &want_state[slot][..len]);
                        let (got_o, want_o) = (&out[rows.clone()], &want_out[rows]);
                        if !(s.direct && s.n_rows >= min_rows) {
                            assert!(got_o == want_o, "{what}: a segment not in chunks changed");
                            assert!(got_s == want_s, "{what}: a state not in chunks changed");
                            continue;
                        }
                        let w64: Vec<f64> = want_o.iter().map(|v| f64::from(*v)).collect();
                        let e_out = (rel_max(got_o, &w64), rel_l2(got_o, want_o));
                        let w64: Vec<f64> = want_s.iter().map(|v| f64::from(*v)).collect();
                        let e_state = (rel_max(got_s, &w64), rel_l2(got_s, want_s));
                        assert!(
                            e_out.0 < CHUNK_OUT_MAX && e_out.1 < CHUNK_OUT_L2,
                            "{what}: {} rows: outputs {e_out:?}",
                            s.n_rows
                        );
                        assert!(
                            e_state.0 < CHUNK_STATE_MAX && e_state.1 < CHUNK_STATE_L2,
                            "{what}: {} rows: state {e_state:?}",
                            s.n_rows
                        );
                        worst_out = (worst_out.0.max(e_out.0), worst_out.1.max(e_out.1));
                        worst_state = (worst_state.0.max(e_state.0), worst_state.1.max(e_state.1));
                    }
                    // The padding between slots stays as it was.
                    for slot in state.chunks(case.slot_stride) {
                        assert!(slot[len..].iter().all(|v| *v == 0.0), "{what}: wrote past a slot");
                    }
                    eprintln!(
                        "{what}: outputs max {:.2e} l2 {:.2e}, state max {:.2e} l2 {:.2e}",
                        worst_out.0, worst_out.1, worst_state.0, worst_state.1
                    );
                }
            }
        }
    }
}

/// A step with no tree segment runs the window kernel that has no tree walk. What tells is the shared
/// memory: the arrays of the tree's nodes are there where the walk is. And an SM holds no fewer blocks
/// of it than of the kernel that walks draft trees (the review of #437 measured 167 and 168 registers
/// against 213 and 198 on an RTX 4070, three blocks against two; the compiler gives other kernels a
/// few registers more or less either way). The tree kernel, launched by a step that names a tree
/// scratch, runs the chains beside the trees as the chain kernel does.
#[test]
fn a_step_without_trees_runs_the_window_kernel_without_the_tree_walk() {
    let Some(gpus) = gpus() else { return };
    for device in gpus {
        let gpu = Gpu::new(device);
        let rule = RecurrentShape::delta_rule(2, 4, 128, 4);
        let product = RecurrentShape { n_v_heads: 2, head_v_dim: 64, updates: 3, ..rule };
        let formats = [StateFormat::F32, StateFormat::F16];
        for (shape, format) in formats.iter().flat_map(|f| [(rule, *f), (product, *f)]) {
            let [(chain_registers, chain_shared), (tree_registers, tree_shared)] =
                gpu.layers.delta_window_resources(shape, format).unwrap();
            assert!(
                chain_shared < tree_shared,
                "{format:?}: {chain_shared} bytes of shared memory against {tree_shared}: the tree \
                 walk is back in the chain kernel"
            );
            // Both walks have 128 threads a block, and an SM 65536 registers, given out by eight.
            let blocks = |registers: u32| 65536 / (registers.next_multiple_of(8) * 128);
            assert!(
                blocks(chain_registers) >= blocks(tree_registers),
                "{format:?}: the chain window kernel has {chain_registers} registers, the tree \
                 kernel {tree_registers}"
            );
            let mut rng = Rng(0x7EE_C0DE);
            let case = DeltaStep::of(
                &mut rng,
                shape,
                &[(1, false), (5, false), (8, true), (16, false), (23, false)],
            );
            let scratch = gpu.empty(4096);
            let chain = case.run(&gpu, DeltaPath::Rows, format).unwrap();
            let tree = case.run_with_trees(&gpu, DeltaPath::Rows, format, scratch.ptr()).unwrap();
            assert_eq!(
                chain, tree,
                "{format:?}: the tree kernel's chains differ from the chain kernel's"
            );
        }
    }
}

/// The chunks over a long memory: decays of 0.98 to 0.9999 a row (as trained heads have; the
/// inputs of [`the_chunked_delta_rule_holds_to_the_row_walk`] forget within a few rows) over
/// segments of 4096 rows, with random keys and with keys that share a direction. Held to the
/// row walk in f32 from the same state, in both state formats: with the state in f16 the walk
/// rounds it after every row and drifts from the f32 walk on such inputs (1.9e-2 of the largest
/// value of the state, 7.2e-3 of the outputs, in the review of 2026-12-09), while the chunks carry it
/// in f32 and round once at the end, so the f32 walk is the reference for both.
#[test]
fn the_chunked_delta_rule_holds_to_the_f32_walk_over_a_long_memory() {
    let Some(gpus) = gpus() else { return };
    let (n_k_heads, n_v_heads) = (2u32, 4u32);
    for device in gpus {
        let gpu = Gpu::new(device);
        for (shift, correlated) in [(5.0f32, false), (8.0, false), (5.0, true), (8.0, true)] {
            let mut rng = Rng(0xC4_0252);
            let mut case = DeltaStep::new(&mut rng, n_k_heads, n_v_heads, &[(4096, true)]);
            case.alpha.iter_mut().for_each(|a| *a = *a * 0.5 - shift);
            case.dt_bias = vec![0.0; n_v_heads as usize];
            case.ssm_a = (0..n_v_heads).map(|_| -rng.unit().exp()).collect();
            if correlated {
                // The keys of a head: one direction plus noise, of length 1.
                let nk = n_k_heads as usize;
                let base = rng.floats(nk * 128, 1.0);
                let stride = (nk + n_v_heads as usize) * 128;
                for r in 0..case.rows {
                    for h in 0..nk {
                        let key = &mut case.kv[r * stride + h * 128..][..128];
                        for (x, b) in key.iter_mut().zip(&base[h * 128..]) {
                            *x = b + 0.3 * rng.unit();
                        }
                        let norm = key.iter().map(|x| x * x).sum::<f32>().sqrt();
                        key.iter_mut().for_each(|x| *x /= norm);
                    }
                }
            }
            // A state both formats hold exactly, so that both start where the f32 walk does.
            for v in &mut case.state {
                *v = ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v));
            }
            let vd = case.shape.value_dim() as usize;
            let len = case.shape.delta_state_len() as usize;
            let s = &case.segments[0];
            let rows = s.row0 as usize * vd..(s.row0 + s.n_rows) as usize * vd;
            let slot = s.slot as usize * case.slot_stride..;
            let (want_out, want_state) = case.run(&gpu, DeltaPath::Rows, StateFormat::F32).unwrap();
            let (want_o, want_s) = (&want_out[rows.clone()], &want_state[slot.clone()][..len]);
            let (wo64, ws64): (Vec<f64>, Vec<f64>) = (
                want_o.iter().map(|v| f64::from(*v)).collect(),
                want_s.iter().map(|v| f64::from(*v)).collect(),
            );
            for format in [StateFormat::F32, StateFormat::F16] {
                for stripe in DELTA_CHUNK_STRIPES {
                    let path = DeltaPath::Chunks { min_rows: DELTA_CHUNK_MIN_ROWS, stripe };
                    let (out, state) = case.run(&gpu, path, format).unwrap();
                    let (got_o, got_s) = (&out[rows.clone()], &state[slot.clone()][..len]);
                    let e_out = (rel_max(got_o, &wo64), rel_l2(got_o, want_o));
                    let e_state = (rel_max(got_s, &ws64), rel_l2(got_s, want_s));
                    let what = format!(
                        "{} decays from alpha - {shift}, keys correlated {correlated}, {format:?} \
                         stripe {stripe}",
                        device.info().name
                    );
                    eprintln!(
                        "{what}: outputs max {:.2e} l2 {:.2e}, state max {:.2e} l2 {:.2e}",
                        e_out.0, e_out.1, e_state.0, e_state.1
                    );
                    assert!(
                        e_out.0 < CHUNK_OUT_MAX && e_out.1 < CHUNK_OUT_L2,
                        "{what}: outputs {e_out:?}"
                    );
                    assert!(
                        e_state.0 < CHUNK_STATE_MAX && e_state.1 < CHUNK_STATE_L2,
                        "{what}: state {e_state:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_delta_rule_takes_chunks_only_for_shapes_and_steps_they_hold() {
    let Some(gpus) = gpus() else { return };
    let dims = |max_seg_rows| StepDims { n_rows: max_seg_rows, n_segs: 1, max_seg_rows, n_out: 0 };
    for device in gpus {
        let gpu = Gpu::new(device);
        let shape = |n_k_heads, n_v_heads, head_dim| {
            RecurrentShape::delta_rule(n_k_heads, n_v_heads, head_dim, 4)
        };
        // A prompt step of the 35B-A3B's heads and of the 27B's: chunks on the classes they
        // were measured on, rows elsewhere.
        for n_v_heads in [32, 48] {
            let path = gpu.layers.delta_path(shape(16, n_v_heads, 128), dims(512));
            if chunks_by_default(device.info().compute_capability) {
                assert!(matches!(path, DeltaPath::Chunks { min_rows: DELTA_CHUNK_MIN_ROWS, .. }));
            } else {
                assert_eq!(path, DeltaPath::Rows);
            }
        }
        // Decode and windows of drafts, four value heads a key head, other head widths: rows.
        assert_eq!(gpu.layers.delta_path(shape(16, 48, 128), dims(16)), DeltaPath::Rows);
        let short = DELTA_CHUNK_MIN_ROWS - 1;
        assert_eq!(gpu.layers.delta_path(shape(16, 48, 128), dims(short)), DeltaPath::Rows);
        assert_eq!(gpu.layers.delta_path(shape(4, 16, 128), dims(512)), DeltaPath::Rows);
        assert_eq!(gpu.layers.delta_path(shape(16, 32, 64), dims(512)), DeltaPath::Rows);
        // The delta product has no chunks yet.
        let product = RecurrentShape { head_v_dim: 64, updates: 3, ..shape(24, 24, 128) };
        assert_eq!(gpu.layers.delta_path(product, dims(512)), DeltaPath::Rows);
        // Asked for chunks anyway, the kernels refuse what they cannot hold.
        let mut rng = Rng(7);
        let case = DeltaStep::new(&mut rng, 1, 4, &[(64, true)]);
        let path = DeltaPath::Chunks { min_rows: 16, stripe: 32 };
        assert!(case.run(&gpu, path, StateFormat::F32).is_err());
        let case = DeltaStep::new(&mut rng, 1, 1, &[(64, true)]);
        let path = DeltaPath::Chunks { min_rows: 16, stripe: 24 };
        assert!(case.run(&gpu, path, StateFormat::F32).is_err());
    }
}
