//! Tests of the LoRA kernels (`kernels/lora.cu`, through [`Kernels`]) against a plain computation
//! on the host in f64.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test lora --release -- --test-threads=1 --nocapture
//! ```
//!
//! What is checked: the two halves of a delta (`A x`, then `y += scale B t`) for rows, ranks and
//! widths that do not fill their blocks, a scale for each row and one of every few; the delta of a
//! gathered embedding by the row's token, with a token past the table left alone; the delta of the
//! wanted rows, whose scale is that of their row in the step; and the f32 SwiGLU.

use ares_cuda::{Activation, Kernels, Stream};
use common::{Rng, gpus, read_f32, rel_max, u32_bytes, upload, upload_f32};

mod common;

/// The parts of a step record the kernels here read (`AresStep` in `kernels/layer_step.cuh`): the
/// tokens and the wanted rows, behind the header of 32 bytes.
fn record(tokens: &[u32], wanted: &[u32]) -> Vec<u8> {
    let off_tokens = 32;
    let off_out = off_tokens + (tokens.len() * 4).next_multiple_of(16);
    let header = [tokens.len(), 0, wanted.len(), 0, off_tokens, off_tokens, off_tokens, off_out];
    let mut bytes = u32_bytes(&header.map(|v| v as u32));
    bytes.extend(u32_bytes(tokens));
    bytes.resize(off_out, 0);
    bytes.extend(u32_bytes(wanted));
    bytes
}

/// `base[row][j] + scale[row] * sum_r b[r][j] * t[row][r]`.
fn plus_delta(
    base: &[f32],
    b: &[f32],
    n_out: usize,
    rank: usize,
    scale: impl Fn(usize) -> f32,
    t: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let value = |i: usize| {
        let (row, j) = (i / n_out, i % n_out);
        let sum: f64 = (0..rank).map(|r| f64::from(b[r * n_out + j]) * t(row, r)).sum();
        f64::from(base[i]) + f64::from(scale(row)) * sum
    };
    (0..base.len()).map(value).collect()
}

#[test]
fn the_deltas_are_the_hosts() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut rng = Rng(77);
        for (rows, rank, n_in, n_out, stride) in [
            (1usize, 8usize, 256usize, 512usize, 1usize),
            (3, 5, 300, 77, 2),
            (9, 33, 1025, 700, 3),
        ] {
            let what = format!("{rows} rows, rank {rank}, {n_in} to {n_out}");
            let x = rng.floats(rows * n_in, 2.0);
            let a = rng.floats(rank * n_in, 0.1);
            let b = rng.floats(rank * n_out, 0.1);
            let y = rng.floats(rows * n_out, 3.0);
            let vocab = 40usize;
            let table = rng.floats(vocab * rank, 1.0);
            // The wanted rows are picked from a step twice as long, after two others.
            let steps = 2 * rows + 2;
            let scales = rng.floats(steps * stride, 1.5);
            let tokens: Vec<u32> = (0..steps)
                .map(|r| if r == 1 { vocab as u32 } else { rng.below(vocab as u64) as u32 })
                .collect();
            let wanted: Vec<u32> = (0..rows).map(|r| (2 * r + 1) as u32).collect();
            let (xb, ab, bb, tb) = (
                upload_f32(device, &x),
                upload_f32(device, &a),
                upload_f32(device, &b),
                upload_f32(device, &table),
            );
            let sb = upload_f32(device, &scales);
            let rb = upload(device, &record(&tokens, &wanted));
            let tmp = upload_f32(device, &vec![f32::NAN; rows * rank]);
            let (added, picked, embedded) =
                (upload_f32(device, &y), upload_f32(device, &y), upload_f32(device, &y));
            let (r, k, ni, no, st) =
                (rows as u32, rank as u32, n_in as u32, n_out as u32, stride as u32);
            // SAFETY: the buffers hold the rows and matrices named, the record what the kernels
            // read of it.
            unsafe {
                kernels.lora_rank(&stream, xb.ptr(), ab.ptr(), tmp.ptr(), r, ni, k).unwrap();
                kernels
                    .lora_add(&stream, tmp.ptr(), bb.ptr(), added.ptr(), sb.ptr(), r, k, no, st)
                    .unwrap();
                kernels
                    .lora_add_picked(
                        &stream,
                        rb.ptr(),
                        tmp.ptr(),
                        bb.ptr(),
                        picked.ptr(),
                        sb.ptr(),
                        r,
                        k,
                        no,
                        st,
                        2,
                    )
                    .unwrap();
                kernels
                    .lora_embed_add(
                        &stream,
                        rb.ptr(),
                        tb.ptr(),
                        bb.ptr(),
                        embedded.ptr(),
                        sb.ptr(),
                        r,
                        k,
                        no,
                        vocab as u32,
                        st,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let host: Vec<f64> = (0..rows * rank)
                .map(|i| {
                    let (row, r) = (i / rank, i % rank);
                    (0..n_in)
                        .map(|c| f64::from(x[row * n_in + c]) * f64::from(a[r * n_in + c]))
                        .sum()
                })
                .collect();
            let close = |name: &str, got: &[f32], want: &[f64]| {
                let error = rel_max(got, want);
                assert!(error < 1e-5, "{what}: {name} is {error:.1e} from the host");
            };
            close("A x", &read_f32(&tmp, rows * rank), &host);
            let product = |row: usize, r: usize| host[row * rank + r];
            let want = plus_delta(&y, &b, n_out, rank, |row| scales[row * stride], product);
            close("the delta", &read_f32(&added, rows * n_out), &want);
            let scale = |row: usize| scales[(2 + wanted[row] as usize) * stride];
            let want = plus_delta(&y, &b, n_out, rank, scale, product);
            close("the wanted rows' delta", &read_f32(&picked, rows * n_out), &want);
            let row_of = |row: usize, r: usize| {
                let token = tokens[row] as usize;
                if token < vocab { f64::from(table[token * rank + r]) } else { 0.0 }
            };
            let want = plus_delta(&y, &b, n_out, rank, |row| scales[row * stride], row_of);
            close("the embedding's delta", &read_f32(&embedded, rows * n_out), &want);
        }

        let n = 1000usize;
        let (gate, up) = (rng.floats(n, 30.0), rng.floats(n, 2.0));
        let (gb, ub) = (upload_f32(device, &gate), upload_f32(device, &up));
        // SAFETY: each buffer holds `n` values; the output may be the gate.
        unsafe {
            kernels
                .hidden_f32(
                    &stream,
                    Activation::PLAIN,
                    Some(gb.ptr()),
                    ub.ptr(),
                    gb.ptr(),
                    n as u32,
                )
                .unwrap()
        };
        stream.synchronize().unwrap();
        for (i, got) in read_f32(&gb, n).into_iter().enumerate() {
            let g = f64::from(gate[i]);
            let want = g / (1.0 + (-g).exp()) * f64::from(up[i]);
            assert!(
                (f64::from(got) - want).abs() <= 1e-6 * want.abs() + 1e-12,
                "SwiGLU {i}: {got}"
            );
        }
        // Without a gate, in place of up.
        let squared = Activation::SquaredRelu { bound: 1.5 };
        // SAFETY: as above.
        unsafe {
            kernels.hidden_f32(&stream, squared, None, ub.ptr(), ub.ptr(), n as u32).unwrap()
        };
        stream.synchronize().unwrap();
        let wide: Vec<f64> = up.iter().map(|v| f64::from(*v)).collect();
        for (got, want) in read_f32(&ub, n).into_iter().zip(squared.hidden(&wide, &[])) {
            assert!((f64::from(got) - want).abs() <= 1e-6 * want + 1e-12, "{got} for {want}");
        }
    }
}
