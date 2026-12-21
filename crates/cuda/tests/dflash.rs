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
//! largest draft head, and rows full of ties, infinities and equal values.

use ares_cuda::{
    DFLASH_MAX_TOP_K, DFLASH_TOP_CHUNK, Device, DeviceBuffer, DflashKernels, Stream,
    dflash_top_scratch_bytes,
};
use common::{bytes_f32, download, gpus, upload_f32};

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
