//! A row of a draft window computes with the bits it has alone: `qwen35` on a
//! device, with the fast kernels, on made-up models.
//!
//! A reply must not depend on what was drafted for it. A step verifies a
//! window of rows of a sequence (its newest token and drafts), and the drafts
//! that equal the picks are accepted, so row `k` of a window has to give the
//! logits that a step of that row alone gives after the `k` rows before it
//! were committed, bit for bit. The tests run the same tokens through two
//! sequences, one a row at a time and one in windows of several lengths, some
//! with a wrong draft that is rejected, and compare every logit of every
//! accepted row, the recurrent state and the stored keys and values:
//!
//! - for models of recurrent blocks only, of attention blocks only and of
//!   both, so that a difference names its kind of block;
//! - for every format of K and V (`f16`, `q8`, and `q7` to `q4`, whose tiles
//!   are converted while the windows run), with float matrices and with
//!   `Q8_0` ones (8-bit activations);
//! - block by block, every block fed the rows the single rows fed it.
//!
//! Needs `ARES_TEST_CUDA=1` (the models are made here) and says so when it
//! skips. `ARES_TEST_DEVICE` picks the GPU (default 0).

mod common;

use ares_core::GgmlType;
use ares_cuda::{CacheFormat, Device, Precision, Segment, StateFormat};
use ares_gguf::Gguf;
use ares_gpu::{Gpu, GpuDevice};
use ares_model::qwen35::Architecture;
use ares_model::qwen35::device::{Harness, Options};
use ares_model::qwen35::{Config, Weights};
use common::gpu::gpu;
use common::helpers::Rng;
use common::{Spec, Synth, TempDir};

/// Which blocks a made-up model has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Blocks {
    Recurrent,
    Attention,
    Both,
}

/// A model of four blocks at widths the device kernels take (heads of 256 for
/// attention, of 128 for the delta rule), two query heads per KV head.
fn model(blocks: Blocks, matrix_type: GgmlType) -> Vec<u8> {
    let spec = Spec {
        n_layer: 4,
        n_embd: 256,
        n_ff: 256,
        n_vocab: 256,
        n_ctx: 1024,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 256,
        k_heads: 2,
        v_heads: 6,
        state: 128,
        interval: match blocks {
            Blocks::Recurrent => 5,
            Blocks::Attention => 1,
            Blocks::Both => 2,
        },
        matrix_type,
        ..Spec::default()
    };
    Synth::new(spec).builder().build()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn segment(slot: u32, pos0: usize, rows: usize, direct: bool) -> [Segment; 1] {
    [Segment { row0: 0, n_rows: rows as u32, slot, pos0: pos0 as i32, direct }]
}

/// What a comparison covered.
#[derive(Clone, Copy, Debug, Default)]
struct Covered {
    rows: usize,
    windows: usize,
    rejected: usize,
}

/// Runs `tokens` through slot 0 a row at a time and through slot 1 in draft
/// windows of up to `longest` rows after a prompt of `prompt` rows, and
/// asserts that every accepted row of a window has the logits of the row
/// alone, and that the two sequences end with the same recurrent state and the
/// same stored keys and values. `window` gives every layer a sliding window of
/// that many cells.
#[allow(clippy::too_many_arguments)]
fn windows_equal_single_rows(
    device: &Device,
    file: &[u8],
    what: &str,
    opts: &Options,
    window: Option<usize>,
    prompt: usize,
    tokens: &[u32],
    longest: usize,
    rng: &mut Rng,
) -> Covered {
    let dir = TempDir::new("windows");
    let gguf = Gguf::open(dir.file("model.gguf", file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let cells = (tokens.len() + longest).next_multiple_of(128) as u32;
    let mut shape = c.shape();
    if let Some(window) = window {
        shape.windows = vec![Some(window); shape.n_layer()];
    }
    shape.n_ctx = shape.n_ctx.max(cells as usize);
    let mut h = Harness::open(device, &shape, &w.tensors(), opts, 2, cells).unwrap();
    let vocab = c.n_vocab;
    for slot in 0..2 {
        for (i, chunk) in tokens[..prompt].chunks(64).enumerate() {
            h.step(&segment(slot, i * 64, chunk.len(), true), chunk, &[]).unwrap();
        }
    }
    // Slot 0: every row alone.
    let alone: Vec<Vec<f32>> = (prompt..tokens.len())
        .map(|p| h.step(&segment(0, p, 1, true), &tokens[p..p + 1], &[0]).unwrap())
        .collect();
    // Slot 1: windows. Some have a wrong draft: the rows from it on are
    // rejected and the next window starts at the first of them.
    let mut covered = Covered::default();
    let mut at = prompt;
    while at < tokens.len() {
        let rows = (1 + rng.below(longest as u64) as usize).min(tokens.len() - at);
        let mut window = tokens[at..at + rows].to_vec();
        let accepted = if rows > 1 && rng.below(3) == 0 {
            let wrong = 1 + rng.below(rows as u64 - 1) as usize;
            window[wrong] = (window[wrong] + 1) % vocab as u32;
            covered.rejected += 1;
            wrong
        } else {
            rows
        };
        let out: Vec<u32> = (0..rows as u32).collect();
        // A window of one row is a row without drafts: it needs no commit.
        let deferred = rows > 1;
        let logits = h.step(&segment(1, at, rows, !deferred), &window, &out).unwrap();
        if deferred {
            h.commit(&[accepted as u32]).unwrap();
        }
        for r in 0..accepted {
            assert_eq!(
                bits(&logits[r * vocab..(r + 1) * vocab]),
                bits(&alone[at + r - prompt]),
                "{what}: row {r} of a window of {rows} rows at position {at} is not the row alone"
            );
        }
        covered.rows += accepted;
        covered.windows += usize::from(deferred);
        at += accepted;
    }
    // One more row in both, so that both tables are of the same position, and
    // then what the sequences keep.
    let last = [tokens[0]];
    let a = h.step(&segment(0, tokens.len(), 1, true), &last, &[0]).unwrap();
    let b = h.step(&segment(1, tokens.len(), 1, true), &last, &[0]).unwrap();
    assert_eq!(bits(&a), bits(&b), "{what}: the row after the windows");
    for i in 0..h.part().n_blocks() {
        if h.part().kv_place(i, 0, 0).is_some() {
            // A ring of a sliding layer holds only its newest window, not the full context, and
            // the cells ahead of the sequences' ends differ by what rejected drafts wrote.
            if h.part().ringed_layers() == 0 {
                let cells = tokens.len() as u32 + 1;
                assert!(
                    h.read_kv(i, 0, cells).unwrap() == h.read_kv(i, 1, cells).unwrap(),
                    "{what}: the stored K/V of block {i}"
                );
            }
        } else {
            let (conv_a, delta_a) = h.read_recurrent_state(i, 0).unwrap();
            let (conv_b, delta_b) = h.read_recurrent_state(i, 1).unwrap();
            assert_eq!(bits(&conv_a), bits(&conv_b), "{what}: convolution windows of block {i}");
            assert_eq!(bits(&delta_a), bits(&delta_b), "{what}: delta matrices of block {i}");
        }
    }
    covered
}

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.below(256) as u32).collect()
}

const FORMATS: [CacheFormat; 6] = [
    CacheFormat::F16,
    CacheFormat::Q8,
    CacheFormat::Q7,
    CacheFormat::Q6,
    CacheFormat::Q5,
    CacheFormat::Q4,
];

fn options(kv: (CacheFormat, CacheFormat)) -> Options {
    Options {
        precision: Precision::Fast,
        kv,
        max_rows: 64,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    }
}

/// Every kind of block and every format of K and V: the rows of windows of up
/// to 8 rows against the rows alone, over 560 positions, so that the windows
/// cross the entries of the K/V tables and, with `q7` to `q4`, the positions
/// at which a tile is converted (with `q4`, whose 256 newest cells stay
/// exact, the first at position 512).
#[test]
fn a_row_of_a_window_has_the_logits_of_the_row_alone_for_every_block_and_format() {
    let Some(device) = gpu() else { return };
    let ids = tokens(560, 0x0051_0E57);
    let mut rng = Rng(0xD4AF_7001);
    for blocks in [Blocks::Recurrent, Blocks::Attention, Blocks::Both] {
        let file = model(blocks, GgmlType::F32);
        // A model without attention keeps no K and V: one format says it all.
        let formats: &[CacheFormat] =
            if blocks == Blocks::Recurrent { &FORMATS[1..2] } else { &FORMATS };
        for &format in formats {
            let what = format!("{blocks:?} blocks, K and V as {format:?}");
            let covered = windows_equal_single_rows(
                device,
                &file,
                &what,
                &options((format, format)),
                None,
                100,
                &ids,
                8,
                &mut rng,
            );
            eprintln!(
                "RES {what}: {} rows in {} windows ({} with a rejected draft) equal the rows alone",
                covered.rows, covered.windows, covered.rejected
            );
            assert!(covered.windows >= 60 && covered.rejected >= 15, "{what}: {covered:?}");
        }
    }
}

/// Sliding layers, whose K and V lie in rings with every format: the rows of a draft window,
/// some with a rejected draft, give the logits and the stored state of the row alone. With a
/// tile mean, a tile that leaves the newest cells inside a window is read exact before its
/// leaving point and converted from it on.
#[test]
fn sliding_rows_of_windows_equal_the_rows_alone() {
    let Some(device) = gpu() else { return };
    let ids = tokens(4500, 0x0051_1DE5);
    let mut rng = Rng(0xD4AF_7001);
    let file = model(Blocks::Attention, GgmlType::F32);
    for format in FORMATS {
        let what = format!("sliding window, K and V as {format:?}");
        let covered = windows_equal_single_rows(
            device,
            &file,
            &what,
            &options((format, format)),
            Some(4096),
            300,
            &ids,
            16,
            &mut rng,
        );
        eprintln!(
            "RES {what}: {} rows in {} windows ({} with a rejected draft) equal the rows alone",
            covered.rows, covered.windows, covered.rejected
        );
        assert!(covered.windows >= 60 && covered.rejected >= 15, "{what}: {covered:?}");
    }
}

/// K and V in different formats, matrices of 8-bit weights (whose products
/// read 8-bit activations), the delta-rule matrices kept as `f16`, and windows
/// longer than one launch of the weight kernels takes.
#[test]
fn rows_of_windows_equal_the_rows_alone_with_mixed_formats_and_other_kernels() {
    let Some(device) = gpu() else { return };
    let ids = tokens(420, 0x000A_110E);
    let mut rng = Rng(0x00DD_5EED);
    let float = model(Blocks::Both, GgmlType::F32);
    let quantized = model(Blocks::Both, GgmlType::Q8_0);
    let pairs = [
        (CacheFormat::Q8, CacheFormat::Q4),
        (CacheFormat::Q4, CacheFormat::F16),
        (CacheFormat::F16, CacheFormat::Q8),
        (CacheFormat::Q6, CacheFormat::Q8),
    ];
    for kv in pairs {
        let what = format!("K as {:?}, V as {:?}", kv.0, kv.1);
        windows_equal_single_rows(device, &float, &what, &options(kv), None, 70, &ids, 8, &mut rng);
    }
    for kv in [(CacheFormat::Q8, CacheFormat::Q8), (CacheFormat::Q5, CacheFormat::Q5)] {
        let what = format!("Q8_0 matrices, K and V as {:?}", kv.0);
        windows_equal_single_rows(
            device,
            &quantized,
            &what,
            &options(kv),
            None,
            70,
            &ids,
            8,
            &mut rng,
        );
    }
    let state = Options { state: StateFormat::F16, ..options((CacheFormat::Q8, CacheFormat::Q8)) };
    windows_equal_single_rows(device, &float, "f16 state", &state, None, 70, &ids, 8, &mut rng);
    windows_equal_single_rows(
        device,
        &quantized,
        "f16 state, Q8_0",
        &state,
        None,
        70,
        &ids,
        8,
        &mut rng,
    );
    // Windows of up to 16 rows: more than one launch of the decode kernels.
    for (file, name) in [(&float, "float"), (&quantized, "Q8_0")] {
        let what = format!("windows of up to 16 rows, {name} matrices");
        let opts = options((CacheFormat::Q8, CacheFormat::Q8));
        windows_equal_single_rows(device, file, &what, &opts, None, 70, &ids, 16, &mut rng);
    }
}

/// Block by block: every block of a window fed the rows that the single rows
/// fed it gives their outputs, so a block that fails here is the one at
/// fault, whatever the blocks before it did.
#[test]
fn every_block_gives_a_row_of_a_window_what_it_gives_the_row_alone() {
    let Some(device) = gpu() else { return };
    let ids = tokens(300, 0xB10C);
    let file = model(Blocks::Both, GgmlType::F32);
    let dir = TempDir::new("blocks");
    let gguf = Gguf::open(dir.file("model.gguf", &file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let d = c.n_embd;
    let embed = |tokens: &[u32]| -> Vec<f32> {
        let mut x = vec![0.0f32; tokens.len() * d];
        for (row, t) in x.chunks_mut(d).zip(tokens) {
            w.token_embd.decode_row(*t as usize, row);
        }
        x
    };
    for format in [CacheFormat::Q8, CacheFormat::Q4, CacheFormat::F16] {
        let mut h =
            Harness::open(device, &c.shape(), &w.tensors(), &options((format, format)), 2, 512)
                .unwrap();
        // 250 cells and a window of 8: it crosses the entry that begins at 256.
        let (prompt, rows) = (250usize, 8usize);
        for slot in 0..2 {
            for (i, chunk) in ids[..prompt].chunks(64).enumerate() {
                h.step(&segment(slot, i * 64, chunk.len(), true), chunk, &[]).unwrap();
            }
        }
        let window = &ids[prompt..prompt + rows];
        let alone: Vec<Vec<Vec<f32>>> = (0..rows)
            .map(|r| {
                let x = embed(&window[r..r + 1]);
                h.blocks(&segment(0, prompt + r, 1, true), |i| (i == 0).then(|| x.clone())).unwrap()
            })
            .collect();
        let together = h
            .blocks(&segment(1, prompt, rows, false), |i| {
                Some(if i == 0 {
                    embed(window)
                } else {
                    (0..rows).flat_map(|r| alone[r][i - 1].iter().copied()).collect()
                })
            })
            .unwrap();
        h.commit(&[rows as u32]).unwrap();
        for (i, block) in together.iter().enumerate() {
            let kind = if h.part().kv_place(i, 0, 0).is_some() { "attention" } else { "recurrent" };
            for r in 0..rows {
                assert_eq!(
                    bits(&block[r * d..(r + 1) * d]),
                    bits(&alone[r][i]),
                    "K and V as {format:?}: block {i} ({kind}), row {r} of the window"
                );
            }
        }
    }
}

/// What is on the graphics cards the tests may open, of either backend, with every format of K
/// and V.
macro_rules! on_every_backend {
    ($test:ident) => {
        if let Some(device) = gpu() {
            FORMATS.into_iter().for_each(|format| $test(device, format));
        }
        if let Some(device) = common::gpu::vulkan() {
            FORMATS.into_iter().for_each(|format| $test(device, format));
        }
    };
}

type Rig<D> = ares_model::dense::Harness<<D as GpuDevice>::Gpu, Architecture>;

/// A sliding layer kept in a per-sequence ring gives the logits and the
/// stored state of the same layer kept in full-context pages: two made-up
/// attention-only models with the same sliding windows, one whose context is
/// larger than the ring (so the ring layers wrap once while the sequences run
/// prompts and rows one at a time, on two slots) and one whose context is
/// exactly the ring's pages (so every layer stays in the full-context pages).
#[test]
fn a_ring_of_sliding_layers_matches_the_full_pages_after_it_wraps() {
    on_every_backend!(ring_against_pages);
}

fn ring_against_pages<D: GpuDevice>(device: &D, format: CacheFormat) {
    let file = model(Blocks::Attention, GgmlType::F32);
    let dir = TempDir::new("ring");
    let gguf = Gguf::open(dir.file("model.gguf", &file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let opts = Options {
        precision: Precision::Fast,
        kv: (format, format),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    };
    // A window of 512 cells and a step of up to 128 rows: four window pages and one step
    // page, 640 cells (five pages).
    let windows = vec![Some(512); c.shape().n_layer()];
    let run = |n_ctx: usize| -> (Vec<Vec<u32>>, u64) {
        let mut shape = c.shape();
        shape.windows = windows.clone();
        shape.n_ctx = n_ctx;
        let mut h = Rig::<D>::open(device, &shape, &w.tensors(), &opts, 2, 1000).unwrap();
        let ids = tokens(960, 0x000A_11AA);
        let mut out = Vec::new();
        for at in (0..900).step_by(100) {
            for slot in 0..2u32 {
                let chunk = &ids[at + slot as usize * 17..at + slot as usize * 17 + 100];
                let seg = [Segment { row0: 0, n_rows: 100, slot, pos0: at as i32, direct: true }];
                let logits = h.step(&seg, chunk, &[99]).unwrap();
                out.push(bits(&logits));
            }
        }
        for i in 0..80u32 {
            for slot in 0..2u32 {
                let seg =
                    [Segment { row0: 0, n_rows: 1, slot, pos0: (900 + i) as i32, direct: true }];
                let logits = h.step(&seg, &[ids[i as usize % ids.len()]], &[0]).unwrap();
                out.push(bits(&logits));
            }
        }
        (out, h.part().state_bytes_per_slot())
    };
    let (pages, pages_state) = run(640);
    let (ring, ring_state) = run(4096);
    assert_eq!(pages_state, 0, "a model without recurrent state keeps no per-slot state");
    assert!(ring_state > 0, "the ring pages are per-slot state");
    assert_eq!(pages.len(), ring.len());
    for (i, (p, r)) in pages.iter().zip(&ring).enumerate() {
        assert_eq!(
            p, r,
            "{format:?}, step {i}: a ringed sliding layer differs from the full pages"
        );
    }
}

/// A full `max_rows` step that starts one cell past a tile boundary touches one tile more than
/// the ring has pages (W=512, n=128 at position 513: tiles 0 to 5 on a ring of 5 pages), and its
/// first and last tiles share a page without sharing a cell. At every such alignment, before and
/// after the ring wraps, the ringed layers give the logits of the same layers in full pages.
#[test]
fn a_step_that_touches_one_tile_more_than_the_ring_has_pages_reads_what_the_pages_read() {
    on_every_backend!(steps_across_tiles);
}

fn steps_across_tiles<D: GpuDevice>(device: &D, format: CacheFormat) {
    let file = model(Blocks::Attention, GgmlType::F32);
    let dir = TempDir::new("ring-span");
    let gguf = Gguf::open(dir.file("model.gguf", &file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let opts = Options {
        precision: Precision::Fast,
        kv: (format, format),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    };
    let shape_with = |n_ctx: usize| {
        let mut shape = c.shape();
        shape.windows = vec![Some(512); shape.n_layer()];
        shape.n_ctx = n_ctx;
        shape
    };
    let cells = 1280;
    let ids = tokens(1200, 0x000A_11BB);
    // 5 ring pages (4 window, 1 step) against 10 context pages; the pages model has exactly 5
    // context pages, so its rings are off.
    let (ring_shape, pages_shape) = (shape_with(1280), shape_with(640));
    let mut ring = Rig::<D>::open(device, &ring_shape, &w.tensors(), &opts, 2, cells).unwrap();
    let mut pages = Rig::<D>::open(device, &pages_shape, &w.tensors(), &opts, 2, cells).unwrap();
    assert!(ring.part().ringed_layers() > 0 && pages.part().ringed_layers() == 0);
    if format == CacheFormat::Q8 {
        assert_eq!(ring.part().ring_entries(), (5, 0));
    }
    // Two sequences run steps of 128 rows after a first step of 1 or of 127 rows: their steps
    // begin one cell past a tile boundary (at 1, 129, ..., 513, 641, ...) or one cell before
    // one (at 127, 255, ...). The ring wraps from 640. Both end with rows alone.
    for (slot, first) in [(0u32, 1usize), (1, 127)] {
        let mut steps = vec![(0usize, first)];
        let mut pos = first;
        while pos + 128 <= 1152 {
            steps.push((pos, 128));
            pos += 128;
        }
        steps.extend((pos..pos + 12).map(|p| (p, 1)));
        for (pos, len) in steps {
            let seg =
                [Segment { row0: 0, n_rows: len as u32, slot, pos0: pos as i32, direct: true }];
            let outs: Vec<u32> =
                if len > 1 { vec![0, len as u32 / 2, len as u32 - 1] } else { vec![0] };
            let (a, b) = (
                ring.step(&seg, &ids[pos..pos + len], &outs).unwrap(),
                pages.step(&seg, &ids[pos..pos + len], &outs).unwrap(),
            );
            assert_eq!(
                bits(&a),
                bits(&b),
                "{format:?}, slot {slot}: step at {pos} of {len} rows: ring vs pages"
            );
        }
    }
}

/// A checkpoint saves and restores the ring: a slot that restores the checkpoint, replays the
/// rows after it and continues gives the logits of the sequence that ran on, bit for bit, and
/// ends with the same ring. The checkpoint is saved after the ring has wrapped, and only the
/// rows after it are replayed, as a resumed prefix does ("5232 cached, 76 replayed"): a restore
/// that copied no ring bytes leaves the cells of the window before the checkpoint empty.
#[test]
fn a_checkpoint_of_a_wrapped_ring_replays_into_another_slot() {
    on_every_backend!(checkpoint_of_a_ring);
}

fn checkpoint_of_a_ring<D: GpuDevice>(device: &D, format: CacheFormat) {
    let file = model(Blocks::Attention, GgmlType::F32);
    let dir = TempDir::new("ring-checkpoint");
    let gguf = Gguf::open(dir.file("model.gguf", &file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let opts = Options {
        precision: Precision::Fast,
        kv: (format, format),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    };
    let mut shape = c.shape();
    shape.windows = vec![Some(512); shape.n_layer()];
    shape.n_ctx = 1280;
    let cells = 1280;
    let ids = tokens(1200, 0x000A_11CC);
    let mut h =
        Rig::<D>::open_with_checkpoints(device, &shape, &w.tensors(), &opts, 2, cells, 2, 64 << 20)
            .unwrap();
    if format == CacheFormat::Q8 {
        assert_eq!(h.part().ring_entries(), (5, 0), "the ring wraps from position 640");
    }
    assert!(h.part().checkpoint_bytes() > 0, "a checkpoint holds the rings");
    let run = |h: &mut Rig<D>, slot: u32, from: usize, to: usize, replay: bool| -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut pos = from;
        while pos < to {
            let len = (to - pos).min(64);
            let seg =
                [Segment { row0: 0, n_rows: len as u32, slot, pos0: pos as i32, direct: true }];
            let logits = if replay {
                let range = 0..len as u32;
                h.step_replay(
                    &seg,
                    &ids[pos..pos + len],
                    &[len as u32 - 1],
                    std::slice::from_ref(&range),
                )
                .unwrap()
            } else {
                h.step(&seg, &ids[pos..pos + len], &[len as u32 - 1]).unwrap()
            };
            out.push(bits(&logits));
            pos += len;
        }
        out
    };
    // Slot 0 runs to the checkpoint at 800 (past the wrap at 640), saves it, and runs on to 900
    // (the prefix that was cached) and to 1100.
    run(&mut h, 0, 0, 800, false);
    h.save_state(0, 0).unwrap();
    // The RAM limit had room for the place (a place it has none for is refused, and nothing
    // is copied, silently as far as this harness goes).
    assert!(h.part().checkpoint_ram() >= h.part().checkpoint_bytes(), "the place is locked");
    let saved = h.read_state(0).unwrap();
    run(&mut h, 0, 800, 900, false);
    let at_900 = h.read_state(0).unwrap();
    let want = run(&mut h, 0, 900, 1100, false);
    // Slot 1 restores the checkpoint: its ring is the slot's at the save, ...
    h.restore_state(1, 0).unwrap();
    assert_eq!(h.read_state(1).unwrap(), saved, "a restored slot holds the ring that was saved");
    // ... replays the 100 rows after it, which gives the ring slot 0 had at 900, ...
    run(&mut h, 1, 800, 900, true);
    assert_eq!(h.read_state(1).unwrap(), at_900, "a replayed slot holds the ring of the run");
    // ... and continues as the sequence that ran on.
    let got = run(&mut h, 1, 900, 1100, false);
    assert_eq!(
        got, want,
        "{format:?}: a restored, replayed slot continues like the sequence that ran on"
    );
    assert_eq!(
        h.read_state(1).unwrap(),
        h.read_state(0).unwrap(),
        "the restored slot's ring equals the one that ran on"
    );
}

/// Checkpoints at positions inside a step, saved after it: another slot that goes on from each of
/// them gives the logits of the sequence that ran on, up to what other steps change: the rows
/// behind the checkpoint are computed again in a step of their own, which rounds differently and
/// finds a tile converted that the longer step read exact. A ring of another text is a hundred
/// times further off. The steps begin off the tile boundaries and wrap the ring.
#[test]
fn a_checkpoint_inside_a_step_goes_on_as_the_sequence_did() {
    on_every_backend!(checkpoints_inside_steps);
}

fn checkpoints_inside_steps<D: GpuDevice>(device: &D, format: CacheFormat) {
    let file = model(Blocks::Attention, GgmlType::F32);
    let dir = TempDir::new("ring-inside");
    let gguf = Gguf::open(dir.file("model.gguf", &file)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let opts = Options {
        precision: Precision::Fast,
        kv: (format, format),
        max_rows: 300,
        logit_rows: 16,
        window_rows: 16,
        ..Options::default()
    };
    let mut shape = c.shape();
    shape.windows = vec![Some(512); shape.n_layer()];
    shape.n_ctx = 1920;
    let ids = tokens(1900, 0x000A_11DD);
    let (tensors, ram) = (w.tensors(), 128 << 20);
    let mut h =
        Rig::<D>::open_with_checkpoints(device, &shape, &tensors, &opts, 2, 1920, 2, ram).unwrap();
    assert!(h.part().ringed_layers() > 0);
    let step = |h: &mut Rig<D>, slot: u32, from: usize, to: usize| -> Vec<f32> {
        let rows = to - from;
        let at = segment(slot, from, rows, true);
        h.step(&at, &ids[from..to], &[rows as u32 - 1]).unwrap()
    };
    let distance = |a: &[f32], b: &[f32]| -> f64 {
        let square = |x: f32| f64::from(x) * f64::from(x);
        let apart: f64 = a.iter().zip(b).map(|(a, b)| square(a - b)).sum();
        (apart / b.iter().map(|b| square(*b)).sum::<f64>()).sqrt()
    };
    let mut worst = 0.0f64;
    step(&mut h, 0, 0, 37);
    let mut pos = 37;
    while pos + 600 <= ids.len() {
        // Slot 0 takes a step; the checkpoints of its two page boundaries are saved behind it.
        step(&mut h, 0, pos, pos + 300);
        let page = pos.next_multiple_of(128);
        let saves = [page, page + 128].map(|at| ares_runtime::InnerSave {
            slot: 0,
            place: u32::from(at != page),
            position: at as u32,
        });
        h.save_inside(&saves).unwrap();
        let end = pos + 300;
        let want = step(&mut h, 0, end, end + 100);
        for save in saves {
            h.restore_state(1, save.place).unwrap();
            // The rows behind the checkpoint are computed again, as those of another turn.
            step(&mut h, 1, save.position as usize, end);
            let apart = distance(&step(&mut h, 1, end, end + 100), &want);
            assert!(
                apart < 2e-2,
                "{format:?}: from the checkpoint at {} inside the step at {pos}: {apart:.1e}",
                save.position
            );
            worst = worst.max(apart);
        }
        pos = end + 100;
    }
    eprintln!("RES checkpoints inside steps, {} {format:?}: {worst:.1e}", <D::Gpu as Gpu>::NAME);
    if format == CacheFormat::Q8 {
        // The same step behind another text's ring.
        h.step(&segment(1, 0, 300, true), &tokens(300, 7), &[]).unwrap();
        for at in (300..pos - 100).step_by(100) {
            h.step(&segment(1, at, 100, true), &tokens(100, at as u64), &[]).unwrap();
        }
        let want = step(&mut h, 0, pos, pos + 100);
        step(&mut h, 1, pos - 100, pos);
        let other = distance(&step(&mut h, 1, pos, pos + 100), &want);
        eprintln!("RES checkpoints inside steps, another ring: {other:.1e}");
        assert!(other > 0.5, "the logits depend on the ring: {other:.1e}");
    }
}
