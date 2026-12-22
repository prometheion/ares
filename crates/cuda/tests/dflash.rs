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
//! block; the selector's lattice and walk (`select`, the lattice a block for each position, then
//! the walk) are today's single-kernel selector's on the host, bit for bit in the scores, the
//! tokens and the drafts, with the shares to 1e-5 (the device's `__expf`); the heads of q and of
//! k in one launch (`head_norm_rope_qk`) and the final norm of every sequence in one launch
//! (`final_norm`) are what the launches they replace give, bit for bit.

use ares_cuda::{
    DFLASH_ATTEND_QUERIES, DFLASH_HEAD_DIM, DFLASH_MAX_TOP_K, DFLASH_TOP_CHUNK, Device,
    DeviceBuffer, DflashKernels, DflashSelect, DflashSeq, Kernels, Ring, Selector, Stream,
    dflash_attend_scratch_bytes, dflash_top_scratch_bytes,
};
use ares_quant::{f16_to_f32, f32_to_f16};
use common::{bytes_f32, download, gpus, rel_max, u32_bytes, upload, upload_f32};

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

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The heads of q and of k turned by one launch are what two launches of `head_norm_rope` give,
/// bit for bit: head sizes of 64 to 512, the drafters' own 32 heads of q over 8 of k and smaller
/// counts, rows from 1 to 33, with the norms of both, of one and of none, and large positions.
#[test]
fn the_heads_of_q_and_k_turn_in_one_launch_as_each_alone() {
    let Some(devices) = gpus() else { return };
    let mut checked = 0;
    for (ordinal, device) in devices.iter().enumerate() {
        let kernels = DflashKernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0x70e5 + ordinal as u64);
        for (q_heads, k_heads, dim) in
            [(32usize, 8usize, 128usize), (16, 4, 128), (8, 8, 64), (4, 1, 256), (2, 2, 512)]
        {
            for rows in [1usize, 5, 16, 33] {
                for (norm_q, norm_k) in [(true, true), (false, false), (true, false), (false, true)]
                {
                    let q: Vec<f32> =
                        (0..rows * q_heads * dim).map(|_| rng.normal() * 2.0).collect();
                    let k: Vec<f32> = (0..rows * k_heads * dim).map(|_| rng.normal()).collect();
                    let qw: Vec<f32> = (0..dim).map(|_| 0.5 + rng.normal().abs()).collect();
                    let kw: Vec<f32> = (0..dim).map(|_| 0.5 + rng.normal().abs()).collect();
                    let positions: Vec<u32> =
                        (0..rows).map(|_| rng.below(250_000) as u32).collect();
                    let (qw_buf, kw_buf) = (upload_f32(device, &qw), upload_f32(device, &kw));
                    let positions = upload(device, &u32_bytes(&positions));
                    let (qn, kn) = (norm_q.then(|| qw_buf.ptr()), norm_k.then(|| kw_buf.ptr()));
                    let (base, eps) = (1.0e6f32, 1e-6f32);
                    let (q_each, k_each) = (upload_f32(device, &q), upload_f32(device, &k));
                    let (q_pair, k_pair) = (upload_f32(device, &q), upload_f32(device, &k));
                    // SAFETY: the buffers hold what `head_norm_rope` and the pair document.
                    unsafe {
                        kernels
                            .head_norm_rope(
                                &stream,
                                q_each.ptr(),
                                qn,
                                q_heads as u32,
                                dim as u32,
                                positions.ptr(),
                                base,
                                eps,
                                rows as u32,
                            )
                            .unwrap();
                        kernels
                            .head_norm_rope(
                                &stream,
                                k_each.ptr(),
                                kn,
                                k_heads as u32,
                                dim as u32,
                                positions.ptr(),
                                base,
                                eps,
                                rows as u32,
                            )
                            .unwrap();
                        kernels
                            .head_norm_rope_qk(
                                &stream,
                                q_pair.ptr(),
                                qn,
                                q_heads as u32,
                                k_pair.ptr(),
                                kn,
                                k_heads as u32,
                                dim as u32,
                                positions.ptr(),
                                base,
                                eps,
                                rows as u32,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();
                    let what = format!(
                        "device {ordinal}: {q_heads} + {k_heads} heads of {dim}, {rows} rows, \
                         norms {norm_q} {norm_k}"
                    );
                    let (want_q, got_q) = (read(&q_each, q.len()), read(&q_pair, q.len()));
                    let (want_k, got_k) = (read(&k_each, k.len()), read(&k_pair, k.len()));
                    assert_ne!(bits(&want_q), bits(&q), "{what}: q was not turned");
                    assert_eq!(bits(&got_q), bits(&want_q), "{what}: q");
                    assert_eq!(bits(&got_k), bits(&want_k), "{what}: k");
                    checked += 1;
                }
            }
        }
        // A head the kernel cannot turn is refused, as the single launch refuses it.
        let buffer = DeviceBuffer::new(device, 4096).unwrap();
        let p = buffer.ptr();
        // SAFETY: nothing is launched: the arguments are refused first.
        unsafe {
            assert!(
                kernels
                    .head_norm_rope_qk(&stream, p, None, 1, p, None, 1, 96, p, 1.0, 1.0, 1)
                    .is_err()
            );
            assert!(
                kernels
                    .head_norm_rope_qk(&stream, p, None, 1, p, None, 1, 576, p, 1.0, 1.0, 1)
                    .is_err()
            );
        }
    }
    println!("{checked} launches of the pair checked");
}

fn read(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    bytes_f32(&download(buffer, n * 4))
}

/// The final norm of every sequence of a pass in one launch is `rms_norm_f32` on each of its rows,
/// bit for bit: widths below, at and above the rows a thread keeps in registers (6 144 values),
/// the drafters' own (5 120, 6 656, 2 560), blocks of 4 to 16 rows, as many positions as a window
/// takes, one to four sequences, with a weight and without.
#[test]
fn the_final_norm_is_the_norm_of_each_row_it_takes() {
    let Some(devices) = gpus() else { return };
    let mut checked = 0;
    for (ordinal, device) in devices.iter().enumerate() {
        let kernels = DflashKernels::load(device).unwrap();
        let main = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = common::Rng(0xf1a7 + ordinal as u64);
        for n in [64usize, 2560, 5120, 6144, 6145, 6656, 8200] {
            for (block, positions) in [(4usize, 3usize), (8, 1), (8, 4), (8, 7), (16, 7), (16, 15)]
            {
                for sequences in [1usize, 2, 4] {
                    for weighted in [true, false] {
                        let x: Vec<f32> =
                            (0..sequences * block * n).map(|_| rng.normal() * 3.0).collect();
                        let w: Vec<f32> = (0..n).map(|_| 0.5 + rng.normal().abs()).collect();
                        let (x_buf, w_buf) = (upload_f32(device, &x), upload_f32(device, &w));
                        let weight =
                            if weighted { w_buf.ptr() } else { ares_cuda::DevicePtr::NULL };
                        let rows = sequences * positions;
                        // What one rms_norm_f32 launch gives the rows the pass takes, gathered.
                        let taken: Vec<f32> = (0..rows)
                            .flat_map(|r| {
                                let at = ((r / positions) * block + 1 + r % positions) * n;
                                x[at..at + n].to_vec()
                            })
                            .collect();
                        let taken_buf = upload_f32(device, &taken);
                        let want = DeviceBuffer::new(device, (rows * n * 4) as u64).unwrap();
                        let got = DeviceBuffer::new(device, (rows * n * 4) as u64).unwrap();
                        // SAFETY: the buffers hold what the two kernels document.
                        unsafe {
                            main.rms_norm_f32(
                                &stream,
                                taken_buf.ptr(),
                                weight,
                                want.ptr(),
                                n as u32,
                                rows as u32,
                                1e-6,
                            )
                            .unwrap();
                            kernels
                                .final_norm(
                                    &stream,
                                    x_buf.ptr(),
                                    weight,
                                    got.ptr(),
                                    n as u32,
                                    block as u32,
                                    positions as u32,
                                    sequences as u32,
                                    1e-6,
                                )
                                .unwrap();
                        }
                        stream.synchronize().unwrap();
                        let what = format!(
                            "device {ordinal}: {sequences} sequences of {block} rows, {positions} \
                             positions of {n} values, weight {weighted}"
                        );
                        assert_eq!(
                            bits(&read(&got, rows * n)),
                            bits(&read(&want, rows * n)),
                            "{what}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        let buffer = DeviceBuffer::new(device, 4096).unwrap();
        let p = buffer.ptr();
        // SAFETY: nothing is launched: the arguments are refused first.
        unsafe {
            // No positions, and the block's own row 0 is not one that makes drafts.
            assert!(kernels.final_norm(&stream, p, p, p, 64, 8, 0, 1, 1e-6).is_err());
            assert!(kernels.final_norm(&stream, p, p, p, 64, 8, 8, 1, 1e-6).is_err());
        }
    }
    println!("{checked} final norms checked");
}
