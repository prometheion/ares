//! Host reference for the block staging, Q6_K decoding and lane accumulation
//! order of `ares_ds4_mv_precise_q6_K_fast` (`crates/cuda/kernels/ds4.cu`).
//!
//! The kernel stages each 210-byte Q6_K block through aligned 16-byte chunks
//! and 2-byte head/tail words into 224 bytes of shared memory per warp, then
//! decodes the eight values of each lane from those bytes. This mirrors that
//! staging and decode and checks the result against `ares_quant::dequantize`
//! bit for bit at every possible 2-byte block alignment. It also checks that
//! the kernel's per-lane double accumulation order and XOR-tree warp reduction
//! reproduce the generic precise kernel's result bits.

use ares_core::GgmlType;
use ares_quant::{dequantize, f16_to_f32, f32_to_f16};

const BLOCK_BYTES: usize = 210;
const BLOCK_VALUES: usize = 256;
const STAGE_BYTES: usize = 224;

/// Mirrors the warp staging in `ares_ds4_mv_precise_q6_K_fast` for one block
/// whose address has `offset` (even, 0..14) modulo 16.
fn stage_block(block: &[u8; BLOCK_BYTES], offset: usize) -> [u8; STAGE_BYTES] {
    assert!(offset < 16 && offset.is_multiple_of(2));
    let mut sh = [0u8; STAGE_BYTES];
    let first_full = if offset == 0 { 0 } else { 1 };
    let end_full = (offset + BLOCK_BYTES) >> 4;
    let full = end_full - first_full;
    for i in 0..full {
        let chunk = first_full + i;
        let src = 16 * chunk - offset;
        let dst = 16 * chunk;
        sh[dst..dst + 16].copy_from_slice(&block[src..src + 16]);
    }
    let head_words = if offset == 0 { 0 } else { (16 - offset) >> 1 };
    let tail = offset + BLOCK_BYTES - (end_full << 4);
    let tail_words = tail >> 1;
    for word in 0..head_words {
        let src = 2 * word;
        let dst = offset + 2 * word;
        sh[dst..dst + 2].copy_from_slice(&block[src..src + 2]);
    }
    for word in 0..tail_words {
        let src = BLOCK_BYTES - tail + 2 * word;
        let dst = (end_full << 4) + 2 * word;
        sh[dst..dst + 2].copy_from_slice(&block[src..src + 2]);
    }
    assert_eq!(&sh[offset..offset + BLOCK_BYTES], &block[..], "offset {offset}");
    sh
}

/// Mirrors the lane decode of `ares_ds4_mv_precise_q6_K_fast`: lane `l` gets
/// the positions `l + 32 * j`, in the order of the kernel's accumulation.
fn decode_fast(block: &[u8; BLOCK_BYTES], offset: usize) -> [f32; BLOCK_VALUES] {
    let sh = stage_block(block, offset);
    let sb = &sh[offset..offset + BLOCK_BYTES];
    let d = f16_to_f32(u16::from_le_bytes([sb[208], sb[209]]));
    let mut values = [0.0f32; BLOCK_VALUES];
    for lane in 0..32usize {
        let scale_base = lane >> 4;
        let ql0 = u32::from(sb[lane]);
        let ql0b = u32::from(sb[lane + 32]);
        let ql1 = u32::from(sb[lane + 64]);
        let ql1b = u32::from(sb[lane + 96]);
        let qh0 = u32::from(sb[lane + 128]);
        let qh1 = u32::from(sb[lane + 160]);
        let codes: [i32; 8] = [
            ((ql0 & 0xF) | ((qh0 & 3) << 4)) as i32 - 32,
            ((ql0b & 0xF) | (((qh0 >> 2) & 3) << 4)) as i32 - 32,
            ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) as i32 - 32,
            ((ql0b >> 4) | (((qh0 >> 6) & 3) << 4)) as i32 - 32,
            ((ql1 & 0xF) | ((qh1 & 3) << 4)) as i32 - 32,
            ((ql1b & 0xF) | (((qh1 >> 2) & 3) << 4)) as i32 - 32,
            ((ql1 >> 4) | (((qh1 >> 4) & 3) << 4)) as i32 - 32,
            ((ql1b >> 4) | (((qh1 >> 6) & 3) << 4)) as i32 - 32,
        ];
        let scales: [i32; 8] = [
            i32::from(sb[192 + scale_base] as i8),
            i32::from(sb[194 + scale_base] as i8),
            i32::from(sb[196 + scale_base] as i8),
            i32::from(sb[198 + scale_base] as i8),
            i32::from(sb[200 + scale_base] as i8),
            i32::from(sb[202 + scale_base] as i8),
            i32::from(sb[204 + scale_base] as i8),
            i32::from(sb[206 + scale_base] as i8),
        ];
        for j in 0..8 {
            let weight = (d * (scales[j] as f32)) * (codes[j] as f32);
            values[lane + 32 * j] = weight;
        }
    }
    values
}

fn block_pattern(seed: usize) -> [u8; BLOCK_BYTES] {
    let mut block = [0u8; BLOCK_BYTES];
    for (i, byte) in block.iter_mut().enumerate() {
        let mixed = i.wrapping_mul(73).wrapping_add(seed.wrapping_mul(151)).wrapping_add(i >> 3);
        *byte = mixed as u8;
    }
    let scales = [127u8, 0x80, 1, 0xFF, 64, 0xC0, 7, 0xF9, 16, 0xF0, 63, 0xC1, 3, 0xFD, 100, 0x9C];
    for (i, &scale) in scales.iter().enumerate() {
        block[192 + i] = scale ^ (seed as u8 & 0x0F);
    }
    let d = [0.01171875f32, -0.0234375, 0.0, -0.0001220703125, 0.5, -2.0, 0.001953125];
    let bits = f32_to_f16(d[seed % d.len()]);
    block[208..210].copy_from_slice(&bits.to_le_bytes());
    block
}

fn warp_sum_double(mut v: [f64; 32]) -> f64 {
    for offset in [16usize, 8, 4, 2, 1] {
        let previous = v;
        for lane in 0..32 {
            v[lane] = previous[lane] + previous[lane ^ offset];
        }
    }
    assert!(v.iter().all(|x| x.to_bits() == v[0].to_bits()));
    v[0]
}

fn row_dot(weights: &[f32], x: &[f32]) -> f32 {
    assert_eq!(weights.len(), x.len());
    let mut lanes = [0.0f64; 32];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        for e in (lane..weights.len()).step_by(32) {
            *acc = f64::mul_add(f64::from(weights[e]), f64::from(x[e]), *acc);
        }
    }
    warp_sum_double(lanes) as f32
}

#[test]
fn staged_q6_k_decode_matches_dequantize_at_every_alignment() {
    for seed in 0..7 {
        let block = block_pattern(seed);
        let mut want = [0.0f32; BLOCK_VALUES];
        dequantize(GgmlType::Q6_K, &block, &mut want).unwrap();
        for offset in (0..16).step_by(2) {
            let got = decode_fast(&block, offset);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "seed {seed}, offset {offset}, value {i}: {g:e} for {w:e}",
                );
            }
        }
    }
}

#[test]
fn staged_q6_k_dot_matches_generic_precise_order() {
    let cases = [(1usize, 2usize, 0usize), (2, 3, 2), (5, 2, 0), (20, 2, 0)];
    for (n_blocks, n_out, base_offset) in cases {
        let n_in = n_blocks * BLOCK_VALUES;
        let row_bytes = n_blocks * BLOCK_BYTES;
        let mut matrix = Vec::with_capacity(n_out * row_bytes);
        for row in 0..n_out {
            for b in 0..n_blocks {
                matrix.extend_from_slice(&block_pattern(row * 13 + b));
            }
        }
        let x: Vec<f32> = (0..n_in).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        for row in 0..n_out {
            let row_bytes_slice = &matrix[row * row_bytes..(row + 1) * row_bytes];
            let mut generic = vec![0.0f32; n_in];
            dequantize(GgmlType::Q6_K, row_bytes_slice, &mut generic).unwrap();
            let mut staged = vec![0.0f32; n_in];
            for b in 0..n_blocks {
                let block: &[u8; BLOCK_BYTES] =
                    row_bytes_slice[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES].try_into().unwrap();
                let offset = (base_offset + row * row_bytes + b * BLOCK_BYTES) % 16;
                assert!(offset.is_multiple_of(2), "odd weight offset");
                staged[b * BLOCK_VALUES..(b + 1) * BLOCK_VALUES]
                    .copy_from_slice(&decode_fast(block, offset));
            }
            for (i, (s, g)) in staged.iter().zip(&generic).enumerate() {
                assert_eq!(s.to_bits(), g.to_bits(), "row {row}, value {i}");
            }
            let want = row_dot(&generic, &x);
            let got = row_dot(&staged, &x);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{n_blocks} blocks, row {row}, offset {base_offset}: {got:e} for {want:e}",
            );
        }
    }
}
