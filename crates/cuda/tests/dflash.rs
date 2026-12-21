//! Tests of the DFlash drafter's kernels (`DflashKernels`) against a plain computation on the
//! host.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test dflash --release -- --test-threads=1 --nocapture
//! ```
//!
//! What is checked: the best columns of each row of logits (`top`) are the host's, column for
//! column and bit for bit, for every row count of a pass, widths from a few columns to the
//! largest draft head, and rows full of ties, infinities and equal values; the attention of a
//! block over a ring (`attend`, split over the ring's cells) is the host's in f64 to 1e-5, over
//! a ring that has wrapped, a window clipped by the sequence's first position and by the
//! window's, blocks of 8 and 16 rows, 1 and 4 query heads per K/V head, with and without a causal
//! block.

use ares_cuda::{
    DFLASH_ATTEND_QUERIES, DFLASH_HEAD_DIM, DFLASH_MAX_TOP_K, DFLASH_TOP_CHUNK, Device,
    DeviceBuffer, DflashKernels, DflashSeq, Ring, Stream, dflash_attend_scratch_bytes,
    dflash_top_scratch_bytes,
};
use ares_quant::{f16_to_f32, f32_to_f16};
use common::{bytes_f32, download, gpus, rel_max, upload, upload_f32};

mod common;

/// The shapes of rows the top must get right.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// As a head's: normal values.
    Normal,
    /// A few distinct values, so every cut falls on a tie.
    Tied,
    /// Normal values with a share of minus infinity, and a few plus infinity.
    Infinite,
    /// Every value the same.
    Equal,
    /// Minus infinity everywhere but a few places.
    Empty,
    /// The best values at the two sides of every chunk boundary, all equal.
    Boundaries,
}

const SHAPES: [Shape; 6] =
    [Shape::Normal, Shape::Tied, Shape::Infinite, Shape::Equal, Shape::Empty, Shape::Boundaries];

fn row(rng: &mut common::Rng, n: usize, shape: Shape) -> Vec<f32> {
    let chunk = DFLASH_TOP_CHUNK as usize;
    match shape {
        Shape::Normal => (0..n).map(|_| rng.normal() * 3.0).collect(),
        Shape::Tied => (0..n).map(|_| (rng.normal() * 2.0).round() * 0.5).collect(),
        Shape::Infinite => (0..n)
            .map(|_| match rng.below(16) {
                0..=4 => f32::NEG_INFINITY,
                5 => f32::INFINITY,
                6 => -0.0,
                7 => 0.0,
                _ => rng.normal(),
            })
            .collect(),
        Shape::Equal => vec![1.25; n],
        Shape::Empty => {
            let mut row = vec![f32::NEG_INFINITY; n];
            for _ in 0..5 {
                row[rng.below(n as u64) as usize] = rng.normal();
            }
            row
        }
        Shape::Boundaries => {
            let mut row: Vec<f32> = (0..n).map(|_| rng.normal() - 8.0).collect();
            for edge in (chunk..n).step_by(chunk) {
                for c in [edge - 2, edge - 1, edge, edge + 1] {
                    if c < n {
                        row[c] = 9.0;
                    }
                }
            }
            row[0] = 9.0;
            row[n - 1] = 9.0;
            row
        }
    }
}

/// The best `k` columns of a row: the larger value first, equal values by the smaller column.
fn best(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    order.iter().take(k).map(|&c| (c as u32, row[c])).collect()
}

/// Runs the top on the rows (`stride` values apart) and returns the columns and values of each.
fn run(
    device: &Device,
    kernels: &DflashKernels,
    stream: &Stream,
    rows: &[Vec<f32>],
    stride: usize,
    k: u32,
) -> Vec<Vec<(u32, f32)>> {
    let n = rows[0].len();
    let mut flat = vec![-3.0f32; rows.len() * stride];
    for (r, values) in rows.iter().enumerate() {
        flat[r * stride..r * stride + n].copy_from_slice(values);
    }
    let logits = upload_f32(device, &flat);
    let count = rows.len() * k as usize;
    let cols = DeviceBuffer::new(device, count as u64 * 4).unwrap();
    let vals = DeviceBuffer::new(device, count as u64 * 4).unwrap();
    let scratch =
        DeviceBuffer::new(device, dflash_top_scratch_bytes(rows.len() as u32, n as u32, k))
            .unwrap();
    // SAFETY: the buffers hold what `top` documents.
    unsafe {
        kernels
            .top(
                stream,
                logits.ptr(),
                n as u32,
                stride as u32,
                k,
                cols.ptr(),
                vals.ptr(),
                scratch.ptr(),
                rows.len() as u32,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let cols: Vec<u32> = download(&cols, count * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let vals = bytes_f32(&download(&vals, count * 4));
    (0..rows.len())
        .map(|r| {
            (0..k as usize).map(|i| (cols[r * k as usize + i], vals[r * k as usize + i])).collect()
        })
        .collect()
}

#[test]
fn the_top_is_the_exact_top_with_ties() {
    let Some(devices) = gpus() else { return };
    let mut checked = 0;
    for (ordinal, device) in devices.iter().enumerate() {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0xd1f1a5 + ordinal as u64);
        // The widths: below a chunk, a chunk and one column more, a drafter's draft vocabulary
        // (the 27B's), Glimmer's head, a large vocabulary, and the last width the merge takes.
        for n in [16usize, 100, 1000, 2048, 2049, 4096, 66_343, 117_083, 202_048] {
            for rows in [1usize, 2, 7, 15, 16] {
                // The widest cases once per shape with a few rows, the narrow ones with all.
                if n > 100_000 && rows > 7 && rows != 15 {
                    continue;
                }
                for (i, shape) in SHAPES.into_iter().enumerate() {
                    let k = [16u32, 16, 8, 1, 16, 16][i].min(n as u32);
                    let list: Vec<Vec<f32>> = (0..rows).map(|_| row(&mut rng, n, shape)).collect();
                    // Rows a little apart, as a head's logits may be.
                    let stride = n + if i % 2 == 0 { 0 } else { 40 };
                    let got = run(device, &kernels, &stream, &list, stride, k);
                    for (r, values) in list.iter().enumerate() {
                        let want = best(values, k as usize);
                        for (j, ((gc, gv), (wc, wv))) in got[r].iter().zip(&want).enumerate() {
                            assert!(
                                gc == wc && gv.to_bits() == wv.to_bits(),
                                "device {ordinal}, n {n}, {rows} rows, {shape:?}, row {r}, place {j}: \
                                 column {gc} value {gv}, wanted column {wc} value {wv}"
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    println!("{checked} rows checked");
}

#[test]
fn the_top_refuses_what_it_cannot_take() {
    let Some(devices) = gpus() else { return };
    let device = &devices[0];
    let kernels = DflashKernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    let buffer = DeviceBuffer::new(device, 4096).unwrap();
    let p = buffer.ptr();
    // SAFETY: nothing is launched: the arguments are refused first.
    unsafe {
        // More candidates than columns, none, more than the selector takes.
        assert!(kernels.top(&stream, p, 8, 8, 16, p, p, p, 1).is_err());
        assert!(kernels.top(&stream, p, 8, 8, 0, p, p, p, 1).is_err());
        assert!(kernels.top(&stream, p, 4096, 4096, DFLASH_MAX_TOP_K + 1, p, p, p, 1).is_err());
        // Wider than the second stage's shared memory holds.
        assert!(kernels.top(&stream, p, 400 * DFLASH_TOP_CHUNK, 0, 16, p, p, p, 1).is_err());
    }
}

/// One launch of the attention against the host's, in f64: returns the relative error of every
/// output value (against the largest of the reference).
#[allow(clippy::too_many_arguments)]
fn attend_case(
    device: &Device,
    kernels: &DflashKernels,
    stream: &Stream,
    rng: &mut common::Rng,
    heads: usize,
    kv_heads: usize,
    block: usize,
    causal: bool,
    window: usize,
    cells: usize,
    seqs: &[DflashSeq],
) -> f64 {
    const DIM: usize = DFLASH_HEAD_DIM as usize;
    let (kv, group, layers, layer) = (kv_heads * DIM, heads / kv_heads, 2usize, 1usize);
    let n = seqs.len();
    let slots = seqs.iter().map(|s| s.slot as usize + 1).max().unwrap();
    // The ring: every cell of every slot and layer, as f16, keys then values.
    let ring_values: Vec<u16> = (0..slots * layers * 2 * cells * kv)
        .map(|_| f32_to_f16(rng.normal() * if rng.below(7) == 0 { 3.0 } else { 1.0 }))
        .collect();
    let ring_bytes: Vec<u8> = ring_values.iter().flat_map(|h| h.to_le_bytes()).collect();
    let ring_buf = upload(device, &ring_bytes);
    let ring =
        Ring { ptr: ring_buf.ptr(), layers: layers as u32, cells: cells as u32, kv: kv as u32 };
    // Queries (some rows with large scores), the block's keys and values in f32.
    let q: Vec<f32> = (0..n * block * heads * DIM)
        .map(|i| rng.normal() * if (i / (heads * DIM)).is_multiple_of(3) { 2.5 } else { 1.0 })
        .collect();
    let k: Vec<f32> = (0..n * block * kv).map(|_| rng.normal()).collect();
    let v: Vec<f32> = (0..n * block * kv).map(|_| rng.normal()).collect();
    let (q_buf, k_buf, v_buf) =
        (upload_f32(device, &q), upload_f32(device, &k), upload_f32(device, &v));
    let out = DeviceBuffer::new(device, (n * block * heads * DIM * 4) as u64).unwrap();
    // NaN everywhere: a value the kernels do not write fails the comparison.
    out.write(0, &vec![0xffu8; n * block * heads * DIM * 4]).unwrap();
    let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
    let seq_buf = upload(device, &seq_bytes);
    let scratch = DeviceBuffer::new(
        device,
        dflash_attend_scratch_bytes(n as u32, heads as u32, block as u32, window as u32),
    )
    .unwrap();
    // SAFETY: the buffers hold what `attend` documents.
    unsafe {
        kernels
            .attend(
                stream,
                q_buf.ptr(),
                k_buf.ptr(),
                v_buf.ptr(),
                &ring,
                out.ptr(),
                seq_buf.ptr(),
                scratch.ptr(),
                layer as u32,
                window as u32,
                block as u32,
                causal,
                heads as u32,
                kv_heads as u32,
                n as u32,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let got = bytes_f32(&download(&out, n * block * heads * DIM * 4));
    let scale = 1.0 / (DIM as f64).sqrt();
    let mut want = vec![0f64; got.len()];
    for (s, seq) in seqs.iter().enumerate() {
        let base = ((seq.slot as usize * layers + layer) * 2) * cells * kv;
        let key = |p: usize, kh: usize, i: usize| -> f64 {
            f64::from(f16_to_f32(ring_values[base + (p % cells) * kv + kh * DIM + i]))
        };
        let value = |p: usize, kh: usize, i: usize| -> f64 {
            f64::from(f16_to_f32(ring_values[base + (cells + p % cells) * kv + kh * DIM + i]))
        };
        for r in 0..block {
            let at = seq.position as i64 + r as i64;
            let lo = (at - window as i64 + 1).max(i64::from(seq.from)).max(0) as usize;
            let seen = if causal { r + 1 } else { block };
            for h in 0..heads {
                let kh = h / group;
                let row = s * block + r;
                let query = &q[row * heads * DIM + h * DIM..][..DIM];
                // The scores of the ring's cells, then of the block's rows.
                let mut scores: Vec<f64> = Vec::new();
                for p in lo..seq.position as usize {
                    let dot: f64 = (0..DIM).map(|i| key(p, kh, i) * f64::from(query[i])).sum();
                    scores.push(dot * scale);
                }
                let ring_n = scores.len();
                for j in 0..seen {
                    let kr = &k[(s * block + j) * kv + kh * DIM..][..DIM];
                    let dot: f64 = (0..DIM).map(|i| f64::from(kr[i]) * f64::from(query[i])).sum();
                    scores.push(dot * scale);
                }
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..DIM {
                    let mut acc = 0.0;
                    for (c, w) in weights.iter().enumerate() {
                        let x = if c < ring_n {
                            value(lo + c, kh, i)
                        } else {
                            f64::from(v[(s * block + c - ring_n) * kv + kh * DIM + i])
                        };
                        acc += w * x;
                    }
                    want[row * heads * DIM + h * DIM + i] = acc / total;
                }
            }
        }
    }
    rel_max(&got, &want)
}

/// A window, the cells of the ring that holds it, and the position and first position of each
/// sequence of a launch.
struct Window(usize, usize, &'static [(u32, u32)]);

#[test]
fn the_split_attention_is_the_attention() {
    let Some(devices) = gpus() else { return };
    let mut worst = 0f64;
    let mut cases = 0;
    for (ordinal, device) in devices.iter().enumerate() {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0x00a7_7e0d + ordinal as u64);
        // (window, ring cells, the sequences' positions and first positions): short of the
        // window; at the window's edge; a ring that has wrapped; the first position inside the
        // window; no cell of the ring at all.
        let rings = [
            Window(
                600,
                616,
                &[
                    (0, 0),
                    (5, 0),
                    (300, 0),
                    (599, 0),
                    (600, 0),
                    (1500, 0),
                    (1500, 1450),
                    (2000, 1990),
                ],
            ),
            Window(
                2048,
                2064,
                &[(100, 0), (2047, 0), (2048, 0), (5000, 0), (5001, 4900), (7000, 6999)],
            ),
        ];
        for Window(window, cells, specs) in rings {
            for (heads, kv_heads) in [(2usize, 2usize), (8, 2), (4, 1)] {
                for block in [8usize, 16] {
                    if heads / kv_heads * block > DFLASH_ATTEND_QUERIES as usize {
                        continue;
                    }
                    for causal in [false, true] {
                        // Three sequences at a time, in slots in another order than theirs.
                        for group in specs.chunks(3) {
                            let seqs: Vec<DflashSeq> = group
                                .iter()
                                .enumerate()
                                .map(|(i, &(position, from))| DflashSeq {
                                    slot: [2, 0, 1][i],
                                    position,
                                    from,
                                })
                                .collect();
                            let err = attend_case(
                                device, &kernels, &stream, &mut rng, heads, kv_heads, block,
                                causal, window, cells, &seqs,
                            );
                            assert!(
                                err < 1e-5,
                                "device {ordinal}: {heads} heads over {kv_heads}, block {block}, \
                                 causal {causal}, window {window}, sequences {seqs:?}: off by {err:e}"
                            );
                            worst = worst.max(err);
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    println!("{cases} launches checked, worst relative error {worst:e}");
}

#[test]
fn the_attention_refuses_what_it_cannot_take() {
    let Some(devices) = gpus() else { return };
    let device = &devices[0];
    let kernels = DflashKernels::load(device).unwrap();
    let stream = Stream::new(device, 0).unwrap();
    let buffer = DeviceBuffer::new(device, 4096).unwrap();
    let p = buffer.ptr();
    let ring = |kv: u32| Ring { ptr: p, layers: 1, cells: 16, kv };
    let call = |ring: &Ring, window, block, heads, kv_heads| {
        // SAFETY: nothing is launched: the arguments are refused first.
        unsafe {
            kernels.attend(
                &stream, p, p, p, ring, p, p, p, 0, window, block, false, heads, kv_heads, 1,
            )
        }
    };
    // The ring's rows are not those of the K/V heads, a block of 17 rows, none, a window of none,
    // heads that are not a multiple of the K/V heads, more queries than a block holds.
    assert!(call(&ring(256), 8, 8, 2, 1).is_err());
    assert!(call(&ring(256), 8, 17, 2, 2).is_err());
    assert!(call(&ring(256), 8, 0, 2, 2).is_err());
    assert!(call(&ring(256), 0, 8, 2, 2).is_err());
    assert!(call(&ring(256), 8, 8, 3, 2).is_err());
    assert!(call(&ring(256), 8, 16, 10, 2).is_err());
}
