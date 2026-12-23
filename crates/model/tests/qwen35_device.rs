//! The device implementation of `qwen35` on one GPU against the CPU reference,
//! on the synthetic served `qwen35` model: every block, the whole forward
//! pass, graphs, and a draft window.
//!
//! Needs `ARES_TEST_CUDA=1` (on CUDA) or `ARES_TEST_VULKAN=1` (on Vulkan, with the switches
//! of `ares_vulkan::test_devices`). `ARES_TEST_DEVICE` picks the GPU (default 0).
//! Lines that start with `ERR` or `RES` are the measurements; they name the backend.

use std::path::Path;

use ares_cuda::{CacheFormat, Precision, Segment, StateFormat};
use ares_gguf::Gguf;
use ares_gpu::{Gpu, GpuDevice};
use ares_model::qwen35::device::{Harness, Layouts, Options};
use ares_model::qwen35::{Config, LogitRows, Reference, SequenceState, Weights};
use common::gpu::{gpu, vulkan};
use common::helpers::{argmax, argmax_lead, log_softmax, rel_l2, rel_max};

mod common;

/// The synthetic served model and a prompt of `n` ids from its vocabulary.
fn model_and_prompt(n: usize) -> (common::ModelFile, Vec<u32>) {
    let path = common::synthetic_qwen35_path();
    let n_vocab = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap().n_vocab;
    (path, common::synthetic_prompt(n, n_vocab, 1))
}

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

/// Feeds `tokens` from position `pos0` in steps of `chunk` rows and returns
/// the arg-max of every row's logits and the logits of the last row.
fn feed<B: Gpu>(
    harness: &mut Harness<B>,
    tokens: &[u32],
    pos0: usize,
    chunk: usize,
    all_rows: bool,
) -> (Vec<u32>, Vec<f32>) {
    let mut picks = Vec::new();
    let mut last = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let n = chunk.min(tokens.len() - at);
        let out: Vec<u32> = if all_rows {
            (0..n as u32).collect()
        } else if at + n == tokens.len() {
            vec![n as u32 - 1]
        } else {
            Vec::new()
        };
        let logits = harness.step(&direct(n, pos0 + at), &tokens[at..at + n], &out).unwrap();
        if !out.is_empty() {
            let vocab = logits.len() / out.len();
            picks.extend(logits.chunks_exact(vocab).map(argmax));
            last = logits[logits.len() - vocab..].to_vec();
        }
        at += n;
    }
    (picks, last)
}

/// Steps of few rows run their blocks as CUDA graphs, recorded again at every step: the
/// logits are those of the same steps launched kernel by kernel, bit for bit, through decode
/// steps, draft windows with their commits and a wide step between them.
#[test]
fn steps_in_graphs_give_the_bits_of_their_launches() {
    let Some(device) = gpu() else { return };
    let (path, ids) = model_and_prompt(200);
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let prompt = 60usize;
    // The layouts fixed: measured at each load, they may differ between the two harnesses.
    for (precision, layouts) in [
        (Precision::Fast, Layouts::File),
        (Precision::Fast, Layouts::Device),
        (Precision::Exact, Layouts::File),
    ] {
        let opts = Options { layouts, ..options(precision) };
        let run = |graphs: bool| {
            let mut harness =
                Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
            harness.set_graphs(graphs);
            let bits = |logits: Vec<f32>| logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut out = Vec::new();
            // A prompt in steps of 40 and 20 rows: the first launches, the second is few.
            let (_, last) = feed(&mut harness, &ids[..prompt], 0, 40, false);
            out.push(bits(last));
            for i in 0..6 {
                let logits = harness.step(&direct(1, prompt + i), &[ids[prompt + i]], &[0]);
                out.push(bits(logits.unwrap()));
            }
            let at = prompt + 6;
            let mut tokens: Vec<u32> = ids[at..at + 3].to_vec();
            tokens.extend([11u32, 12, 13]);
            let window = [Segment { row0: 0, n_rows: 6, slot: 0, pos0: at as i32, direct: false }];
            out.push(bits(harness.step(&window, &tokens, &[0, 1, 2, 3, 4, 5]).unwrap()));
            harness.commit(&[3]).unwrap();
            for i in 0..4 {
                let p = at + 3 + i;
                out.push(bits(harness.step(&direct(1, p), &[ids[p]], &[0]).unwrap()));
            }
            // Sixteen rows, the most a graph takes, and seventeen, which launch.
            let (_, last) = feed(&mut harness, &ids[at + 7..at + 40], at + 7, 16, false);
            out.push(bits(last));
            (out, harness.part().graph_counts())
        };
        let (launched, none) = run(false);
        let (graphed, counts) = run(true);
        assert_eq!(none.pieces, 0);
        assert!(counts.pieces > 0 && counts.instantiated < counts.pieces, "{counts:?}");
        eprintln!("RES graphs {precision:?} {layouts:?}: {counts:?}");
        assert_eq!(launched.len(), graphed.len());
        for (i, (a, b)) in launched.iter().zip(&graphed).enumerate() {
            assert!(
                a == b,
                "{precision:?} {layouts:?}: step {i} differs between launches and graphs"
            );
        }
    }
}

/// A draft window whose rows are partly rejected, then its commit: the
/// sequence goes on as if only the accepted rows had ever run.
#[test]
fn a_draft_window_and_its_commit_equal_the_direct_steps() {
    let (path, ids) = model_and_prompt(200);
    if let Some(device) = gpu() {
        draft_window_on(device, &path, &ids);
    }
    if let Some(device) = vulkan() {
        draft_window_on(device, &path, &ids);
    }
}

fn draft_window_on<D: GpuDevice>(device: &D, path: &Path, ids: &[u32]) {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let ids = ids.to_vec();
    let prompt = 60usize;
    for precision in [Precision::Exact, Precision::Fast] {
        let opts = options(precision);
        // The direct run: the prompt, then eight more tokens one at a time.
        let mut plain = Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
        feed(&mut plain, &ids[..prompt], 0, 64, false);
        let mut want = Vec::new();
        for i in 0..8 {
            want.push(plain.step(&direct(1, prompt + i), &[ids[prompt + i]], &[0]).unwrap());
        }
        // With drafts: a window of six rows of which three are accepted (the
        // rejected rows carry wrong tokens), then a window of five, all accepted.
        let mut drafted = Harness::open(device, &c.shape(), &w.tensors(), &opts, 1, 512).unwrap();
        feed(&mut drafted, &ids[..prompt], 0, 64, false);
        let mut first: Vec<u32> = ids[prompt..prompt + 3].to_vec();
        first.extend([11u32, 12, 13]);
        let window = [Segment { row0: 0, n_rows: 6, slot: 0, pos0: prompt as i32, direct: false }];
        let rows: Vec<u32> = (0..6).collect();
        let got = drafted.step(&window, &first, &rows).unwrap();
        drafted.commit(&[3]).unwrap();
        let vocab = got.len() / 6;
        let mut worst = 0.0f64;
        for i in 0..3 {
            worst = worst.max(rel_l2(&got[i * vocab..(i + 1) * vocab], &want[i]));
        }
        let second =
            [Segment { row0: 0, n_rows: 5, slot: 0, pos0: prompt as i32 + 3, direct: false }];
        let rows: Vec<u32> = (0..5).collect();
        let got = drafted.step(&second, &ids[prompt + 3..prompt + 8], &rows).unwrap();
        drafted.commit(&[5]).unwrap();
        for i in 0..5 {
            worst = worst.max(rel_l2(&got[i * vocab..(i + 1) * vocab], &want[3 + i]));
        }
        // And the state after both commits is the state of the direct run.
        let mut worst_state = 0.0f64;
        for layer in (0..c.n_layer).filter(|l| !c.is_attention(*l)) {
            let (conv_a, delta_a) = plain.read_recurrent_state(layer, 0).unwrap();
            let (conv_b, delta_b) = drafted.read_recurrent_state(layer, 0).unwrap();
            worst_state =
                worst_state.max(rel_max(&conv_b, &conv_a)).max(rel_max(&delta_b, &delta_a));
        }
        eprintln!(
            "ERR {} drafts {precision:?}: logits {worst:.2e}, state {worst_state:.2e} from the direct run",
            D::Gpu::NAME
        );
        // Fast products round a row differently in a window of six or five
        // rows than in a step of one (7.5e-2 of the logits' norm here, where
        // the served model's logits have a small spread around a mean; a
        // window bug is a much larger error, and exact products, which agree
        // up to f16 K and V, are held to 5e-3).
        let limit = match precision {
            Precision::Fast => 1e-1,
            Precision::Exact => 5e-3,
        };
        assert!(worst < limit && worst_state < limit, "{precision:?}: {worst} {worst_state}");
    }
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
