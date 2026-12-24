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
//! block; the kernels over rows (the tap, the convolution, the norm and turn of the heads, the
//! ring's cells, the SwiGLU) are the host's in f64 to 1e-5; the draft tree is the host's, node for
//! node; the selector's lattice and walk (`select`, the lattice a block for each position, then
//! the walk) are today's single-kernel selector's on the host, bit for bit in the scores, the
//! tokens and the drafts, with the shares to 1e-5 (the device's `__expf`).

use ares_cuda::{
    DFLASH_ATTEND_QUERIES, DFLASH_HEAD_DIM, DFLASH_MAX_TOP_K, DFLASH_TOP_CHUNK, Device,
    DeviceBuffer, DflashKernels, DflashSelect, DflashSeq, DflashTreeNode, Ring, Selector, Stream,
    dflash_attend_scratch_bytes, dflash_top_scratch_bytes,
};
use ares_quant::{f16_to_f32, f32_to_f16};
use common::{bytes_f32, download, gpus, read_f32, rel_max, u32_bytes, upload, upload_f32};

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
        for n in [16usize, 100, 1000, 2048, 2049, 4096, 66_343, 117_083, 202_048, 786_432] {
            for rows in [1usize, 2, 7, 15, 16] {
                // The widest cases once per shape with a few rows, the narrow ones with all.
                if n > 100_000 && rows > 7 && rows != 15 {
                    continue;
                }
                if n > 500_000 && rows > 2 {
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

/// What the single-kernel selector of before the lattice was split computed, on the host: the
/// scores of each position (the successor row of a candidate against the predecessor row of the
/// candidate before it, times the gate, summed in order of the rank with a fused multiply-add as
/// the device compiles them), the lattice, and the walk through it.
struct Chain {
    lattice: Vec<f32>,
    /// By place; `u32::MAX` where no draft goes.
    drafts: Vec<u32>,
    probs: Vec<f32>,
    record: Vec<u32>,
}

struct SelectCase {
    sequences: usize,
    positions: usize,
    k: usize,
    rank: usize,
    /// The ggml type of the tables: 0 (f32) or 1 (f16).
    ty: u32,
    cols: Vec<u32>,
    vals: Vec<f32>,
    gate: Vec<f32>,
    /// None: the columns are tokens.
    head_tokens: Option<Vec<u32>>,
    successor: Vec<f32>,
    predecessor: Vec<f32>,
    seqs: Vec<DflashSelect>,
    places: usize,
}

impl SelectCase {
    fn token(&self, col: u32) -> u32 {
        self.head_tokens.as_ref().map_or(col, |t| t[col as usize])
    }

    fn host(&self) -> Chain {
        let (k, rank, positions) = (self.k, self.rank, self.positions);
        let stride = k + k * k;
        let mut lattice = vec![0.0f32; self.sequences * positions * stride];
        let mut drafts = vec![u32::MAX; self.places];
        let mut probs = vec![f32::NAN; self.places];
        let mut record = vec![u32::MAX; self.places + 64];
        for (q, seq) in self.seqs.iter().enumerate() {
            let mut picked = 0usize;
            for j in 0..positions {
                let at = q * positions + j;
                let now: Vec<u32> = (0..k).map(|c| self.token(self.cols[at * k + c])).collect();
                let before: Vec<u32> = if j == 0 {
                    vec![seq.newest]
                } else {
                    (0..k).map(|c| self.token(self.cols[(at - 1) * k + c])).collect()
                };
                let mut scores = vec![vec![0.0f32; k]; k];
                for p in 0..k {
                    for c in 0..k {
                        let mut dot = 0.0f32;
                        if p < before.len() {
                            for e in 0..rank {
                                let s = self.successor[now[c] as usize * rank + e];
                                let r = self.predecessor[before[p] as usize * rank + e]
                                    * self.gate[at * rank + e];
                                dot = s.mul_add(r, dot);
                            }
                        }
                        scores[p][c] = self.vals[at * k + c] + dot;
                    }
                }
                if j == 0 {
                    for p in 1..k {
                        scores[p] = scores[0].clone();
                    }
                }
                let out = &mut lattice[at * stride..(at + 1) * stride];
                for c in 0..k {
                    out[c] = now[c] as f32;
                }
                for p in 0..k {
                    for c in 0..k {
                        out[k + p * k + c] = scores[p][c];
                    }
                }
                let row = &scores[picked];
                let mut best = 0usize;
                for c in 1..k {
                    if row[c] > row[best] {
                        best = c;
                    }
                }
                let sum: f32 = row.iter().map(|v| (v - row[best]).exp()).sum();
                if (j as u32) < seq.wanted {
                    if seq.record_row != u32::MAX {
                        record[seq.record_row as usize + j] = now[best];
                    }
                    drafts[seq.place as usize + j] = now[best];
                    probs[seq.place as usize + j] = 1.0 / sum;
                }
                picked = best;
            }
        }
        Chain { lattice, drafts, probs, record }
    }

    fn device(&self, device: &Device, kernels: &DflashKernels, stream: &Stream) -> Chain {
        let table = |values: &[f32]| -> DeviceBuffer {
            match self.ty {
                0 => upload_f32(device, values),
                _ => upload(
                    device,
                    &values.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect::<Vec<u8>>(),
                ),
            }
        };
        let (successor, predecessor) = (table(&self.successor), table(&self.predecessor));
        let row_bytes = self.rank as u32 * if self.ty == 0 { 4 } else { 2 };
        let selector = Selector {
            successor: successor.ptr(),
            predecessor: predecessor.ptr(),
            ty: self.ty,
            row_bytes,
            rank: self.rank as u32,
            top_k: self.k as u32,
        };
        let (cols, vals, gate) = (
            upload(device, &u32_bytes(&self.cols)),
            upload_f32(device, &self.vals),
            upload_f32(device, &self.gate),
        );
        let head_tokens = self.head_tokens.as_ref().map(|t| upload(device, &u32_bytes(t)));
        let seqs =
            upload(device, &self.seqs.iter().flat_map(|s| s.to_bytes()).collect::<Vec<u8>>());
        let stride = self.k + self.k * self.k;
        let lattice_len = self.sequences * self.positions * stride;
        let lattice = upload_f32(device, &vec![f32::NAN; lattice_len]);
        let record = upload(device, &u32_bytes(&vec![u32::MAX; self.places + 64]));
        let drafts = upload(device, &u32_bytes(&vec![u32::MAX; self.places]));
        let probs = upload_f32(device, &vec![f32::NAN; self.places]);
        // SAFETY: the buffers hold what `select` documents.
        unsafe {
            kernels
                .select(
                    stream,
                    cols.ptr(),
                    vals.ptr(),
                    gate.ptr(),
                    head_tokens.as_ref().map_or(ares_cuda::DevicePtr::NULL, |t| t.ptr()),
                    &selector,
                    self.positions as u32,
                    seqs.ptr(),
                    lattice.ptr(),
                    record.ptr(),
                    drafts.ptr(),
                    probs.ptr(),
                    self.sequences as u32,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let words = |b: &DeviceBuffer, n: usize| -> Vec<u32> {
            download(b, n * 4).as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
        };
        Chain {
            lattice: bytes_f32(&download(&lattice, lattice_len * 4)),
            drafts: words(&drafts, self.places),
            probs: bytes_f32(&download(&probs, self.places * 4)),
            record: words(&record, self.places + 64),
        }
    }
}

/// A table value as the device holds it: the f16 tables keep the values rounded to f16.
fn stored(rng: &mut common::Rng, ty: u32) -> f32 {
    let value = rng.normal() * 0.3;
    if ty == 1 { f16_to_f32(f32_to_f16(value)) } else { value }
}

#[test]
fn the_lattice_and_walk_are_the_select() {
    let Some(devices) = gpus() else { return };
    let mut checked = 0;
    for (ordinal, device) in devices.iter().enumerate() {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0x5e1ec7 + ordinal as u64);
        // The drafters' shapes: the 27B (7 positions, rank 128 or less), Glimmer (15 positions),
        // few candidates, one position, and the largest rank and candidate count.
        for (sequences, positions, k, rank, ty, mapped) in [
            (1usize, 7usize, 16usize, 128usize, 0u32, true),
            (3, 7, 16, 256, 1, true),
            (2, 15, 16, 64, 0, false),
            (4, 15, 16, 256, 1, false),
            (2, 1, 16, 32, 0, true),
            (3, 5, 4, 48, 1, true),
            (2, 9, 1, 16, 0, false),
            (1, 15, 7, 100, 0, true),
        ] {
            let (vocab, columns) = (400usize, 900usize);
            let tokens = if mapped { vocab } else { columns.min(vocab) };
            let at = sequences * positions;
            // Distinct scores make the walk's picks distinct; a few equal ones test the tie rule.
            let mut vals: Vec<f32> = (0..at * k).map(|_| rng.normal() * 2.0).collect();
            for i in (0..vals.len()).step_by(7) {
                vals[i] = 0.5;
            }
            let case = SelectCase {
                sequences,
                positions,
                k,
                rank,
                ty,
                cols: (0..at * k)
                    .map(|_| rng.below(if mapped { columns } else { tokens } as u64) as u32)
                    .collect(),
                vals,
                gate: (0..at * rank).map(|_| rng.normal()).collect(),
                head_tokens: mapped
                    .then(|| (0..columns).map(|_| rng.below(vocab as u64) as u32).collect()),
                successor: (0..vocab * rank).map(|_| stored(&mut rng, ty)).collect(),
                predecessor: (0..vocab * rank).map(|_| stored(&mut rng, ty)).collect(),
                seqs: (0..sequences)
                    .map(|q| DflashSelect {
                        newest: rng.below(vocab as u64) as u32,
                        // A sequence with no row in the record, one whose window takes none.
                        record_row: if q == 1 { u32::MAX } else { 3 + (q * 20) as u32 },
                        wanted: [positions, 0, positions / 2, positions.min(3)][q % 4] as u32,
                        place: (q * 17) as u32,
                    })
                    .collect(),
                places: sequences * 17 + 17,
            };
            let want = case.host();
            let got = case.device(device, &kernels, &stream);
            let what = format!(
                "device {ordinal}: {sequences} sequences, {positions} positions, k {k}, rank {rank}, type {ty}"
            );
            let (at_bad, g, w) = got
                .lattice
                .iter()
                .zip(&want.lattice)
                .enumerate()
                .find(|(_, (g, w))| g.to_bits() != w.to_bits())
                .map_or((0, 0.0, 0.0), |(i, (g, w))| (i + 1, *g, *w));
            assert!(
                at_bad == 0,
                "{what}: lattice value {} is {g}, wanted {w}",
                at_bad.saturating_sub(1)
            );
            assert_eq!(got.drafts, want.drafts, "{what}: the drafts");
            assert_eq!(got.record, want.record, "{what}: the record's tokens");
            for (i, (g, w)) in got.probs.iter().zip(&want.probs).enumerate() {
                assert!(
                    (g.is_nan() && w.is_nan()) || ((g - w).abs() <= 1e-5 * w.abs().max(1e-3)),
                    "{what}: share {i} is {g}, wanted {w}"
                );
            }
            checked += 1;
        }
    }
    println!("{checked} selector passes checked");
}

#[test]
fn the_kernels_over_rows_match_the_host() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0xf1a5);
        let close = |what: &str, got: &[f32], want: &[f64]| {
            let error = rel_max(got, want);
            assert!(error < 1e-5, "{what} is {error:.1e} from the host");
        };

        // The tap: the mean of three streams, and one stream copied, rows with gaps.
        let (d, rows, row_pitch, dst_pitch) = (300usize, 5usize, 320usize, 330usize);
        let stream_pitch = rows * row_pitch;
        let src = rng.floats(3 * stream_pitch, 4.0);
        let src_buf = upload_f32(device, &src);
        for n in [3usize, 1] {
            let dst = upload_f32(device, &vec![7.0; rows * dst_pitch]);
            // SAFETY: the buffers hold the rows with their pitches.
            unsafe {
                kernels
                    .tap(
                        &stream,
                        src_buf.ptr(),
                        n as u32,
                        stream_pitch as u64,
                        row_pitch as u32,
                        dst.ptr(),
                        dst_pitch as u32,
                        d as u32,
                        rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let want: Vec<f64> = (0..rows * dst_pitch)
                .map(|i| {
                    let (r, c) = (i / dst_pitch, i % dst_pitch);
                    let of = |s: usize| f64::from(src[s * stream_pitch + r * row_pitch + c]);
                    if c < d { (0..n).map(of).sum::<f64>() / n as f64 } else { 7.0 }
                })
                .collect();
            close("the tap", &read_f32(&dst, rows * dst_pitch), &want);
        }

        // The convolution of either side, over blocks shorter and longer than its kernel.
        let (d, group, kernel) = (320usize, 16usize, 4usize);
        for (block, rows, side) in [(8usize, 24usize, 0usize), (3, 9, 1)] {
            let (groups, taps) = (d / group, kernel * 2);
            let x = rng.floats(rows * d, 1.0);
            let dynamic = rng.floats(rows * groups * taps, 1.0);
            let base = rng.floats(d * taps, 1.0);
            let (xb, db, bb) =
                (upload_f32(device, &x), upload_f32(device, &dynamic), upload_f32(device, &base));
            let y = DeviceBuffer::new(device, (rows * d * 4) as u64).unwrap();
            // SAFETY: the buffers hold what `conv` documents.
            unsafe {
                kernels
                    .conv(
                        &stream,
                        xb.ptr(),
                        db.ptr(),
                        bb.ptr(),
                        y.ptr(),
                        d as u32,
                        group as u32,
                        kernel as u32,
                        side as u32,
                        block as u32,
                        rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let want: Vec<f64> = (0..rows * d)
                .map(|i| {
                    let (row, c) = (i / d, i % d);
                    (0..kernel.min(block).min(row % block + 1))
                        .map(|j| {
                            let at = j + kernel * side;
                            let own = dynamic[row * groups * taps + c / group + groups * at];
                            (f64::from(own) + f64::from(base[c + d * at]))
                                * f64::from(x[(row - j) * d + c])
                        })
                        .sum()
                })
                .collect();
            close("the convolution", &read_f32(&y, rows * d), &want);
        }

        // The heads: normed and turned, and turned alone. The angle is formed in f32 from an f32
        // power, so a value is off by the position's share of a rounding: small positions.
        let (heads, dim, rows) = (3usize, 128usize, 5usize);
        let (theta, eps) = (1e6f32, 1e-6f32);
        let positions: Vec<u32> = (0..rows).map(|_| rng.below(60) as u32).collect();
        let pos_buf = upload(device, &u32_bytes(&positions));
        let weight = rng.floats(dim, 1.5);
        let weight_buf = upload_f32(device, &weight);
        for norm in [true, false] {
            let x = rng.floats(rows * heads * dim, 3.0);
            let xb = upload_f32(device, &x);
            // SAFETY: the buffers hold the rows, the positions and the weights.
            unsafe {
                kernels
                    .head_norm_rope(
                        &stream,
                        xb.ptr(),
                        norm.then(|| weight_buf.ptr()),
                        heads as u32,
                        dim as u32,
                        pos_buf.ptr(),
                        theta,
                        eps,
                        rows as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let mut want = Vec::with_capacity(x.len());
            for (h, head) in x.chunks(dim).enumerate() {
                let mean = head.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / dim as f64;
                let scale = 1.0 / (mean + f64::from(eps)).sqrt();
                let of = |i: usize| {
                    let v = f64::from(head[i]);
                    if norm { v * scale * f64::from(weight[i]) } else { v }
                };
                let position = f64::from(positions[h / heads]);
                let half = dim / 2;
                want.extend((0..dim).map(|i| {
                    let k = i % half;
                    let angle = position * f64::from(theta).powf(-2.0 * k as f64 / dim as f64);
                    let (s, c) = angle.sin_cos();
                    if i < half {
                        of(k) * c - of(k + half) * s
                    } else {
                        of(k) * s + of(k + half) * c
                    }
                }));
            }
            close("the heads", &read_f32(&xb, x.len()), &want);
        }

        // The ring: rows of two slots into the second of two layers, one row that is skipped, one
        // whose cell wraps; every other cell stays.
        let (layers, cells, kv, slots) = (2usize, 10usize, 300usize, 2usize);
        let (row_slots, row_positions) = ([1u32, 0, u32::MAX, 1], [3u32, 27, 5, 9]);
        let (k, v) = (rng.floats(4 * kv, 5.0), rng.floats(4 * kv, 5.0));
        let halves = slots * layers * 2 * cells * kv;
        let ring_buf = upload(device, &vec![0x11u8; halves * 2]);
        let ring =
            Ring { ptr: ring_buf.ptr(), layers: layers as u32, cells: cells as u32, kv: kv as u32 };
        let (kb, vb) = (upload_f32(device, &k), upload_f32(device, &v));
        let (slot_buf, at_buf) =
            (upload(device, &u32_bytes(&row_slots)), upload(device, &u32_bytes(&row_positions)));
        // SAFETY: the buffers hold four rows and the rings of both slots.
        unsafe {
            kernels
                .ring_write(&stream, kb.ptr(), vb.ptr(), &ring, slot_buf.ptr(), at_buf.ptr(), 1, 4)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut want = vec![0x1111u16; halves];
        for r in [0usize, 1, 3] {
            let cell = row_positions[r] as usize % cells;
            let at = (row_slots[r] as usize * layers + 1) * 2 * cells * kv + cell * kv;
            for i in 0..kv {
                want[at + i] = f32_to_f16(k[r * kv + i]);
                want[at + cells * kv + i] = f32_to_f16(v[r * kv + i]);
            }
        }
        let want: Vec<u8> = want.iter().flat_map(|h| h.to_le_bytes()).collect();
        assert!(download(&ring_buf, halves * 2) == want, "the ring's cells");

        let (gate, up) = (rng.floats(700, 20.0), rng.floats(700, 2.0));
        let (gb, ub) = (upload_f32(device, &gate), upload_f32(device, &up));
        let out = DeviceBuffer::new(device, 2800).unwrap();
        // SAFETY: the buffers hold 700 values.
        unsafe { kernels.swiglu(&stream, gb.ptr(), ub.ptr(), out.ptr(), 700).unwrap() };
        stream.synchronize().unwrap();
        let silu = |g: f32| f64::from(g) / (1.0 + (-f64::from(g)).exp());
        let want: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * f64::from(*u)).collect();
        close("the SwiGLU", &read_f32(&out, 700), &want);
    }
}

/// The tree of `kernels/dflash.cu` on the host, in f64: the best path first, at most four children
/// a node, the scores half way from the head's own to the selector's (0.6) at temperature 1.5.
fn host_tree(
    vals: &[f32],
    lattice: &[f32],
    k: usize,
    positions: usize,
    wanted: usize,
) -> Vec<DflashTreeNode> {
    struct Open {
        logp: f64,
        parent: i32,
        depth: usize,
        token: u32,
        pred: usize,
    }
    let children = |open: &mut Vec<Open>, depth: usize, pred: usize, parent: i32, logp: f64| {
        if depth >= positions {
            return;
        }
        let row = &lattice[depth * (k + k * k)..][..k + k * k];
        let scores: Vec<f64> = (0..k)
            .map(|c| {
                let own = f64::from(vals[depth * k + c]);
                (own + 0.6 * (f64::from(row[k + pred * k + c]) - own)) / 1.5
            })
            .collect();
        let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = scores.iter().map(|s| (s - best).exp()).sum();
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        for c in order.into_iter().take(4) {
            let share = (scores[c] - best).exp() / sum;
            let logp = logp + share.ln();
            open.push(Open { logp, parent, depth: depth + 1, token: row[c] as u32, pred: c });
        }
    };
    let (mut open, mut nodes) = (Vec::new(), Vec::new());
    children(&mut open, 0, 0, -1, 0.0);
    while nodes.len() < wanted && !open.is_empty() {
        let best = (0..open.len()).max_by(|a, b| open[*a].logp.total_cmp(&open[*b].logp)).unwrap();
        let node = open.remove(best);
        nodes.push(DflashTreeNode {
            token: node.token,
            parent: node.parent,
            depth: node.depth as u32,
            chance: node.logp.exp() as f32,
        });
        children(&mut open, node.depth, node.pred, nodes.len() as i32 - 1, node.logp);
    }
    nodes.resize(wanted, DflashTreeNode { parent: -2, ..Default::default() });
    nodes
}

#[test]
fn the_tree_is_the_hosts() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0x7ee);
        // The last case runs out of candidates before it has its nodes.
        for (k, positions, wanted) in [(16usize, 7usize, 7usize), (8, 15, 15), (2, 2, 9)] {
            let (sequences, cell) = (3usize, k + k * k);
            let vals: Vec<f32> =
                (0..sequences * positions * k).map(|_| rng.normal() * 2.0).collect();
            let lattice: Vec<f32> = (0..sequences * positions * cell)
                .map(|i| if i % cell < k { rng.below(5000) as f32 } else { rng.normal() * 3.0 })
                .collect();
            let seqs: Vec<u8> = (0..sequences)
                .flat_map(|q| {
                    let place = (q * wanted) as u32;
                    DflashSelect { newest: 1, record_row: u32::MAX, wanted: wanted as u32, place }
                        .to_bytes()
                })
                .collect();
            let (vb, lb, sb) =
                (upload_f32(device, &vals), upload_f32(device, &lattice), upload(device, &seqs));
            let bytes = sequences * wanted * DflashTreeNode::BYTES;
            let tree = DeviceBuffer::new(device, bytes as u64).unwrap();
            // SAFETY: the buffers hold the pass and a node for every place.
            unsafe {
                kernels
                    .tree(
                        &stream,
                        vb.ptr(),
                        lb.ptr(),
                        sb.ptr(),
                        k as u32,
                        positions as u32,
                        tree.ptr(),
                        sequences as u32,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let got = download(&tree, bytes);
            for q in 0..sequences {
                let own = q * positions;
                let want =
                    host_tree(&vals[own * k..], &lattice[own * cell..], k, positions, wanted);
                for (i, want) in want.iter().enumerate() {
                    let at = (q * wanted + i) * DflashTreeNode::BYTES;
                    let got = DflashTreeNode::from_bytes(&got[at..at + DflashTreeNode::BYTES]);
                    assert!(
                        (got.token, got.parent, got.depth) == (want.token, want.parent, want.depth)
                            && (got.chance - want.chance).abs() <= 1e-5 * want.chance.abs() + 1e-9,
                        "k {k}, sequence {q}, node {i}: {got:?}, wanted {want:?}"
                    );
                }
            }
        }
    }
}
