//! The device implementation of `qwen35` on one GPU against the CPU reference,
//! on the synthetic served `qwen35` model, whose matrices are quantized: every
//! block, and the whole forward pass. What every dense model must do (graphs,
//! draft windows, placements) is in the pipeline's suite (`dense_pipeline.rs`).
//!
//! Needs `ARES_TEST_CUDA=1` (on CUDA) or `ARES_TEST_VULKAN=1` (on Vulkan, with the switches
//! of `ares_vulkan::test_devices`). `ARES_TEST_DEVICE` picks the GPU (default 0).
//! Lines that start with `ERR` or `RES` are the measurements; they name the backend.

use std::path::Path;

use ares_cuda::{CacheFormat, Precision, Segment, StateFormat};
use ares_gguf::Gguf;
use ares_gpu::{Gpu, GpuDevice};
use ares_model::qwen35::device::{Harness, Options};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
use common::gpu::{gpu, vulkan};
use common::helpers::{argmax, argmax_lead, log_softmax, rel_l2, rel_max};

mod common;

fn options(precision: Precision) -> Options {
    Options { precision, max_rows: 256, logit_rows: 16, window_rows: 16, ..Options::default() }
}

fn direct(n: usize, pos0: usize) -> [Segment; 1] {
    [Segment { row0: 0, n_rows: n as u32, slot: 0, pos0: pos0 as i32, direct: true }]
}

/// Every block of the model alone, fed with the hidden state and the state
/// the reference has there: the error of one block's kernels.
#[test]
fn every_block_matches_the_reference() {
    let path = common::synthetic_qwen35_path();
    if let Some(device) = gpu() {
        every_block_on(device, &path);
    }
    if let Some(device) = vulkan() {
        every_block_on(device, &path);
    }
}

fn every_block_on<D: GpuDevice>(device: &D, path: &Path) {
    let backend = D::Gpu::NAME;
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    for (language, seed) in [("english", 1u64), ("german", 2)] {
        let ids = common::synthetic_prompt(120, c.n_vocab, seed);
        let history = 40usize;
        let mut state = SequenceState::new(&c);
        reference.forward(&mut state, &ids[..history], LogitRows::None).unwrap();
        // Exact products with K and V as f16 show the attention kernel alone;
        // with q8, the default, the format's rounding is in the number too.
        for (precision, kv) in [
            (Precision::Exact, CacheFormat::F16),
            (Precision::Exact, CacheFormat::Q8),
            (Precision::Fast, CacheFormat::Q8),
        ] {
            let opts = Options { kv: (kv, kv), ..options(precision) };
            let mut harness =
                Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
            // One row (decode kernels), eight (their limit), 21 (odd, tensor cores).
            for n in [1usize, 8, 21] {
                let tokens = &ids[history..history + n];
                let window = reference.window(&state, tokens, LogitRows::None).unwrap();
                let mut committed = state.clone();
                reference.commit(&mut committed, &window, n).unwrap();
                let (mut worst_r, mut worst_a, mut worst_state) = (0.0f64, 0.0f64, 0.0f64);
                for layer in 0..c.n_layer {
                    let x_in: Vec<f32> = if layer == 0 {
                        tokens
                            .iter()
                            .flat_map(|t| {
                                let mut row = vec![0.0f32; c.n_embd];
                                w.token_embd.decode_row(*t as usize, &mut row);
                                row
                            })
                            .collect()
                    } else {
                        window.hidden[layer - 1].clone()
                    };
                    let want = reference.block(layer, &state, &x_in);
                    if c.is_attention(layer) {
                        let (k, v) = state.kv(layer).unwrap();
                        harness.write_kv(layer, 0, history as u32, k, v).unwrap();
                    } else {
                        harness
                            .write_recurrent_state(
                                layer,
                                0,
                                state.conv(layer).unwrap(),
                                state.delta(layer).unwrap(),
                            )
                            .unwrap();
                    }
                    let got = harness.block(layer, &direct(n, history), &x_in).unwrap();
                    // Compare the block's delta, not x_in plus it: the input's
                    // own norm would dilute an error in the block.
                    let delta = |v: &[f32]| -> Vec<f32> {
                        v.iter().zip(&x_in).map(|(a, b)| a - b).collect()
                    };
                    let e = rel_l2(&delta(&got), &delta(&want));
                    if c.is_attention(layer) {
                        worst_a = worst_a.max(e);
                    } else {
                        worst_r = worst_r.max(e);
                        let (conv, delta) = harness.read_recurrent_state(layer, 0).unwrap();
                        worst_state = worst_state
                            .max(rel_max(&conv, committed.conv(layer).unwrap()))
                            .max(rel_max(&delta, committed.delta(layer).unwrap()));
                    }
                    eprintln!(
                        "{language} block {layer:2} n={n:2} {precision:?} kv {kv:?}: output {e:.2e}"
                    );
                }
                eprintln!(
                    "ERR {backend} block {language} n={n} {precision:?} kv {kv:?} recurrent {worst_r:.2e} attention {worst_a:.2e} state {worst_state:.2e}"
                );
                // An attention block also carries the f16 operands of its
                // tensor-core kernel and, with q8, the format of K and V.
                let (limit, attention_limit, state_limit) = match precision {
                    Precision::Fast => (5e-2, 5e-2, 2e-2),
                    Precision::Exact => (5e-3, 2e-2, 2e-3),
                };
                assert!(worst_r < limit, "{precision:?} n={n}: recurrent block {worst_r}");
                assert!(
                    worst_a < attention_limit,
                    "{precision:?} n={n}: attention block {worst_a}"
                );
                assert!(worst_state < state_limit, "{precision:?} n={n}: state {worst_state}");
            }
        }
    }
}

/// The attention blocks with YaRN (#344), on a model taken as trained to 64 tokens so that
/// positions past 64 are scaled by 4 and the ramp lies among the rotated pairs: the
/// device's rotary table and the reference's agree, and differ from the unscaled ones.
#[test]
fn the_attention_blocks_with_yarn_match_the_reference() {
    let path = common::synthetic_qwen35_path();
    if let Some(device) = gpu() {
        yarn_blocks_on(device, &path);
    }
    if let Some(device) = vulkan() {
        yarn_blocks_on(device, &path);
    }
}

fn yarn_blocks_on<D: GpuDevice>(device: &D, path: &Path) {
    let gguf = Gguf::open(path).unwrap();
    let plain = Config::from_gguf(&gguf).unwrap();
    let mut c = plain.clone();
    let yarn = ares_model::yarn::Yarn::new(4.0, 64);
    let [low, high] = yarn.correction(c.attention.rope.dim, c.attention.rope.freq_base);
    assert!(low < high && high < (c.attention.rope.dim / 2) as f64, "{low} {high}");
    c.attention.rope.yarn = Some(yarn);
    let w = Weights::load(&gguf, &c).unwrap();
    let (reference, unscaled) = (Reference::new(&c, &w), Reference::new(&plain, &w));
    let ids = common::synthetic_prompt(400, c.n_vocab, 3);
    let history = 300usize;
    let mut state = SequenceState::new(&c);
    reference.forward(&mut state, &ids[..history], LogitRows::None).unwrap();
    let opts = Options { kv: (CacheFormat::F16, CacheFormat::F16), ..options(Precision::Exact) };
    let mut harness = Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
    let n = 8usize;
    let tokens = &ids[history..history + n];
    let window = reference.window(&state, tokens, LogitRows::None).unwrap();
    let mut worst = 0.0f64;
    let mut apart = f64::INFINITY;
    for layer in (0..c.n_layer).filter(|&l| c.is_attention(l)) {
        let x_in = window.hidden[layer - 1].clone();
        let want = reference.block(layer, &state, &x_in);
        let other = unscaled.block(layer, &state, &x_in);
        let (k, v) = state.kv(layer).unwrap();
        harness.write_kv(layer, 0, history as u32, k, v).unwrap();
        let got = harness.block(layer, &direct(n, history), &x_in).unwrap();
        let delta = |v: &[f32]| -> Vec<f32> { v.iter().zip(&x_in).map(|(a, b)| a - b).collect() };
        worst = worst.max(rel_l2(&delta(&got), &delta(&want)));
        apart = apart.min(rel_l2(&delta(&other), &delta(&want)));
    }
    eprintln!("ERR {} yarn attention {worst:.2e}, unscaled apart {apart:.2e}", D::Gpu::NAME);
    assert!(worst < 2e-2, "attention with yarn {worst}");
    assert!(apart > 10.0 * worst, "the scaling changes the blocks: {apart} against {worst}");
}

/// The device forward pass on the synthetic served model against its CPU
/// reference: every row's top-1 pick, the greedy continuation and the logits
/// of the last row, on one device, with exact and fast products and both
/// state formats. No real model file or capture is needed.
#[test]
fn the_synthetic_forward_pass_agrees_with_the_reference() {
    if let Some(device) = gpu() {
        synthetic_forward_on(device);
    }
    if let Some(device) = vulkan() {
        synthetic_forward_on(device);
    }
}

fn synthetic_forward_on<D: GpuDevice>(device: &D) {
    let path = common::synthetic_qwen35_path();
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let ids = common::synthetic_prompt(120, c.n_vocab, 3);
    let reference = Reference::new(&c, &w);
    let mut state = SequenceState::new(&c);
    let window = reference.forward(&mut state, &ids, LogitRows::All).unwrap();
    let want: Vec<(u32, f32)> =
        (0..ids.len()).map(|r| argmax_lead(window.logits_of(r).unwrap())).collect();
    let reference_prompt: Vec<Vec<f32>> =
        (0..ids.len()).map(|r| window.logits_of(r).unwrap().to_vec()).collect();
    let last = reference_prompt[ids.len() - 1].clone();
    let mut generated = vec![argmax(&last)];
    let mut reference_rows = vec![last.clone()];
    while generated.len() < 24 {
        let token = *generated.last().unwrap();
        let next = reference.forward(&mut state, &[token], LogitRows::Last).unwrap();
        let row = next.logits_of(0).unwrap().to_vec();
        generated.push(argmax(&row));
        reference_rows.push(row);
    }
    let mut failures = Vec::new();
    for (precision, kv) in [
        (Precision::Exact, CacheFormat::F16),
        (Precision::Exact, CacheFormat::Q8),
        (Precision::Fast, CacheFormat::Q8),
    ] {
        for state_format in [StateFormat::F32, StateFormat::F16] {
            if state_format == StateFormat::F16 && precision == Precision::Exact {
                continue;
            }
            let opts = Options { state: state_format, kv: (kv, kv), ..options(precision) };
            let mut harness =
                Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
            let mut picks = Vec::new();
            let mut got_rows: Vec<Vec<f32>> = Vec::new();
            for (at, chunk) in ids.chunks(16).enumerate() {
                let rows: Vec<u32> = (0..chunk.len() as u32).collect();
                let logits = harness.step(&direct(chunk.len(), at * 16), chunk, &rows).unwrap();
                let vocab = logits.len() / chunk.len();
                picks.extend(logits.chunks_exact(vocab).map(argmax));
                got_rows.extend(logits.chunks_exact(vocab).map(<[f32]>::to_vec));
            }
            let got_last = got_rows[ids.len() - 1].clone();
            let agree = picks.iter().zip(&want).filter(|(p, r)| **p == r.0).count();
            let e = rel_l2(&got_last, &last);
            let tag = format!("{} {precision:?} state {state_format:?}", D::Gpu::NAME);
            eprintln!(
                "RES synthetic forward {tag}: top-1 {agree}/{} with the reference, last row {e:.2e}",
                ids.len()
            );
            // Each row's log-probabilities agree with the reference's: the
            // pick is the reference's best or within 0.5 nats of it, and its
            // log-probability is within 0.5 nats (the self-check's judge).
            let (mut worst_gap, mut worst_diff) = (0.0f64, 0.0f64);
            for (pick, (got_row, want_row)) in
                picks.iter().zip(got_rows.iter().zip(&reference_prompt))
            {
                let want_lp = log_softmax(want_row);
                let got_lp = log_softmax(got_row);
                let best =
                    (0..want_lp.len()).max_by(|&a, &b| want_lp[a].total_cmp(&want_lp[b])).unwrap();
                worst_gap = worst_gap.max(want_lp[best] - want_lp[*pick as usize]);
                worst_diff =
                    worst_diff.max((got_lp[*pick as usize] - want_lp[*pick as usize]).abs());
            }
            eprintln!(
                "RES synthetic judge {tag}: worst gap {worst_gap:.3}, worst log-probability difference {worst_diff:.3}"
            );
            // Where the picks part it is at a near tie (above), so the share is
            // that of the rounding: f16 products part at more of them.
            let least = if precision == Precision::Fast { 80 } else { 90 };
            if agree * 100 < ids.len() * least {
                failures.push(format!("{tag}: top-1 {agree}/{}", ids.len()));
            }
            if worst_gap > 0.5 || worst_diff > 0.5 {
                failures.push(format!("{tag}: gap {worst_gap:.3}, difference {worst_diff:.3}"));
            }
            let row_limit = if precision == Precision::Fast { 1.5e-1 } else { 3e-2 };
            if e >= row_limit {
                failures.push(format!("{tag}: last row {e:.2e}"));
            }
            // Feed the reference's picks, so both read the same context, and
            // compare the logits (equivalently the log-probabilities) of every
            // row: a free-running greedy text parts at near ties.
            let mut worst_row = 0.0f64;
            let mut got_row = got_last;
            for i in 0..24 {
                worst_row = worst_row.max(rel_l2(&got_row, &reference_rows[i]));
                if i + 1 < 24 {
                    let pos = ids.len() + i;
                    got_row = harness.step(&direct(1, pos), &[generated[i]], &[0]).unwrap();
                }
            }
            eprintln!("RES synthetic logits {tag}: rows up to {worst_row:.2e} from the reference");
            if worst_row >= row_limit {
                failures.push(format!("{tag}: row logits {worst_row:.2e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
