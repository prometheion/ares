//! The suite of the dense pipeline: every architecture of the table
//! (`ares_model::architectures`) that has made-up models without experts
//! (`ares_model::synthetic::made_up`) runs all of it, on CUDA and on Vulkan. A model is a row
//! here, never a test: what is left out for one is left out by its shape alone (a model without
//! an indexer keeps no K and V in RAM).
//!
//! - every layer alone and the whole pass against the CPU reference, with K and V in every
//!   format;
//! - every placement (one device, by layers, by tensors, whole and in groups of rows) picks the
//!   reference's tokens, and gives its logits with K and V in every format, past the wrap of a
//!   sliding layer's ring;
//! - a row of a draft window computes with the bits it has alone;
//! - a step recorded as a CUDA graph gives the bits of its launches;
//! - K and V in RAM give the picks they give in VRAM;
//! - a prompt that resumes from the prompt cache is answered as a cold one.
//!
//! A made-up model may have a description no file of an architecture gives (an attention without a
//! gate): it runs where the shape and the tensors are given apart, on one device.
//!
//! What only one architecture has is tested in the files of its name.
//!
//! Needs `ARES_TEST_CUDA=1` or `ARES_TEST_VULKAN=1`; the splits need two devices. Lines that
//! start with `RES` are measurements.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ares_cuda::{CacheFormat, Precision, Segment};
use ares_gguf::Gguf;
use ares_gpu::{Gpu, GpuDevice};
use ares_model::architectures::ARCHITECTURES;
use ares_model::dense::reference::Trace;
use ares_model::dense::{Dense, Harness, Layouts, Options, Rows, Scoring, Session, Spread, Wanted};
use ares_model::pipeline::{MixerTensors, Shape};
use ares_model::synthetic::{Case, PICKS_WITHIN, made_up};
use ares_runtime::{GpuConfig, Runtime, RuntimeConfig};
use common::gpu::{TestDevice, enabled, gpu, vulkan, vulkan_enabled};
use common::helpers::{Rng, argmax, behind_the_best, rel_l2};
use common::model::{Answer, Wrapped, submit_words};

mod common;

const FORMATS: [CacheFormat; 6] = [
    CacheFormat::F16,
    CacheFormat::Q8,
    CacheFormat::Q7,
    CacheFormat::Q6,
    CacheFormat::Q5,
    CacheFormat::Q4,
];

/// Holds the sums of a Vulkan device's fast f16 products to one arithmetic until it is dropped.
///
/// The load times the tile kernels with f32 sums against f16 sums and takes f32 where the ratio
/// is under 1.3 (`ares_vulkan::PrefillFamily::accumulation_ms`): a card whose ratio lies near
/// that takes either from one load to the next, and the rounding of every fast product follows
/// (the RTX 4070 on tiles measures 1.27 to 1.30). A test that holds a number of rows or picks to
/// a limit runs with each of the two, each with a limit that fits it. A device that cannot sum
/// in f16 keeps f32 sums, whatever is asked.
struct PinnedSums;

impl PinnedSums {
    /// Pins the sums and loads the kernels once to say what they took: f32 sums must be taken.
    fn pin(device: &ares_vulkan::Device, sums: ares_vulkan::Sums) -> Self {
        ares_vulkan::pin_fast_sums(Some(sums));
        let pinned = PinnedSums;
        let kernels = ares_vulkan::Kernels::load(device).unwrap();
        let (family, f32_sums) = (kernels.prefill_family(), kernels.tensor_cores_full_rate());
        eprintln!(
            "RES fast products pinned to {sums:?} sums: f32 sums taken {f32_sums} ({family:?})"
        );
        assert!(f32_sums || sums == ares_vulkan::Sums::F16, "the f32 sums were not taken");
        pinned
    }
}

impl Drop for PinnedSums {
    fn drop(&mut self) {
        ares_vulkan::pin_fast_sums(None);
    }
}

/// A made-up model of an architecture, its file written.
struct Model {
    label: String,
    path: PathBuf,
    case: Case,
    shape: Shape,
    _dir: common::TempDir,
}

/// The made-up models of an architecture that run on this pipeline. An architecture without any
/// made-up model fails.
fn models_of(architecture: &str) -> Vec<Model> {
    let cases = made_up(architecture);
    assert!(!cases.is_empty(), "{architecture} has no made-up model (synthetic::made_up)");
    let row = ares_model::architectures::named(architecture).unwrap();
    let write = |case: Case| {
        let dir = common::TempDir::new("dense-suite");
        let path = dir.file("model.gguf", &case.file);
        let gguf = Gguf::open(&path).unwrap();
        if (row.shape)(&gguf).unwrap().has_experts() {
            return None;
        }
        let (shape, _) = case.describe(&gguf);
        let label = format!("{architecture}, {}", case.name);
        Some(Model { label, path, case, shape, _dir: dir })
    };
    cases.into_iter().filter_map(write).collect()
}

/// The made-up models of every architecture.
fn models() -> Vec<Model> {
    ARCHITECTURES.iter().flat_map(|architecture| models_of(architecture.name)).collect()
}

/// Those that are what their file says, which the runtime opens.
fn files() -> Vec<Model> {
    models().into_iter().filter(|model| model.case.is_its_file()).collect()
}

impl Model {
    fn gguf(&self) -> Gguf {
        Gguf::open(&self.path).unwrap()
    }

    fn tokens(&self, n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.below(self.shape.n_vocab as u64) as u32).collect()
    }

    fn trace(&self, tokens: &[u32]) -> Trace {
        self.case.trace(&self.gguf(), tokens)
    }

    /// The cells whose logits the reference and the device agree on: past an indexer's dense limit
    /// a row reads the cells it selects, and a near tie there selects others
    /// (`tests/qwen4_dense.rs` follows them).
    fn compared(&self) -> usize {
        self.shape.attention_tree_rows().map_or(self.case.cells, |limit| limit as usize)
    }

    /// The formats K and V are tried in: one says it all of a model that keeps none.
    fn formats(&self) -> &'static [CacheFormat] {
        if self.shape.n_attention_layers() == 0 { &FORMATS[1..2] } else { &FORMATS }
    }

    /// What the model is held to the reference in: the exact products, and the fast ones with K
    /// and V in every format.
    fn settings(&self) -> impl Iterator<Item = (Precision, CacheFormat)> {
        let fast = self.formats().iter().map(|format| (Precision::Fast, *format));
        std::iter::once((Precision::Exact, CacheFormat::F16)).chain(fast)
    }

    /// How much more than usual the logits, layers and picks may be off with K and V in `format`:
    /// without norms of its heads an attention's scores are larger, and so is what six bits and
    /// fewer round. With the norms nothing is let off.
    fn room(&self, format: CacheFormat) -> f64 {
        let gguf = self.gguf();
        let bare =
            self.case.describe(&gguf).1.layers.iter().any(
                |layer| matches!(&layer.mixer, MixerTensors::Attention(a) if a.q_norm.is_none()),
            );
        let coarse = matches!(format, CacheFormat::Q6 | CacheFormat::Q5 | CacheFormat::Q4);
        if bare && coarse { 3.0 } else { 1.0 }
    }
}

fn options(kv: CacheFormat) -> Options {
    Options {
        kv: (kv, kv),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 16,
        // Fixed: measured at each load they vary, and with them the rounding.
        layouts: Layouts::File,
        ..Options::default()
    }
}

/// A digest of the bits of `values`: two builds that compute the same print the same.
fn digest(values: impl IntoIterator<Item = u32>) -> String {
    let hash = values
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    format!("{hash:016x}")
}

fn rows(slot: u32, at: usize, n: usize, direct: bool) -> [Segment; 1] {
    [Segment { row0: 0, n_rows: n as u32, slot, pos0: at as i32, direct }]
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The steps a sequence of `n` tokens is read in: a row alone, steps of 128 rows that begin one
/// cell past a tile boundary, and the last rows one at a time.
fn steps(n: usize) -> Vec<(usize, usize)> {
    let (written, mut at) = (n.saturating_sub(6), 1);
    let mut steps = vec![(0, 1)];
    while at < written {
        let rows = (written - at).min(128);
        steps.push((at, rows));
        at += rows;
    }
    steps.extend((at..n).map(|at| (at, 1)));
    steps
}

/// Every layer of a model with one residual stream, fed the rows the reference feeds it, gives
/// the reference's output, and the whole pass gives the reference's logits, through a prompt,
/// the wrap of a sliding layer's ring and rows alone, with K and V in every format.
#[test]
fn every_layer_and_the_whole_pass_match_the_reference() {
    for model in models() {
        if let Some(device) = gpu() {
            matches_the_reference(device, &model);
        }
        if let Some(device) = vulkan() {
            matches_the_reference(device, &model);
        }
    }
}

fn matches_the_reference<D: GpuDevice>(device: &D, model: &Model) {
    let backend = D::Gpu::NAME;
    let gguf = model.gguf();
    let tensors = model.case.describe(&gguf).1;
    let c = &model.shape;
    let tokens = model.tokens(model.compared(), 0x0051_0E57);
    let trace = model.trace(&tokens);
    let cells = tokens.len().next_multiple_of(128) as u32;
    for (precision, format) in model.settings() {
        let opts = Options { precision, ..options(format) };
        let open = || Harness::<D::Gpu>::open(device, c, &tensors, &opts, 1, cells).unwrap();
        let (mut layers, mut logits, mut behind) = (0.0f64, 0.0f64, 0.0f64);
        if c.n_stream == 1 {
            let mut harness = open();
            let d = c.n_embd;
            let mut embedded = vec![0.0f32; tokens.len() * d];
            for (row, token) in embedded.chunks_exact_mut(d).zip(&tokens) {
                tensors.embedding.decode_row(*token as usize, row);
                if c.embedding_norm {
                    let scale = ares_model::reference::rms_scale(row, c.rms_eps);
                    row.iter_mut().for_each(|v| *v = (f64::from(*v) * scale) as f32);
                }
            }
            for (at, n) in steps(tokens.len()) {
                let part = at * d..(at + n) * d;
                let input = |i: usize| match i {
                    0 => embedded[part.clone()].to_vec(),
                    _ => trace.hidden[i - 1][part.clone()].to_vec(),
                };
                let got = harness.blocks(&rows(0, at, n, true), |i| Some(input(i))).unwrap();
                for (i, got) in got.iter().enumerate() {
                    // The layer's own part: its input's norm would dilute an error.
                    let own = |x: &[f32]| -> Vec<f32> {
                        x.iter().zip(input(i)).map(|(a, b)| a - b).collect()
                    };
                    layers = layers.max(rel_l2(&own(got), &own(&trace.hidden[i][part.clone()])));
                }
            }
        }
        let mut harness = open();
        let mut all = Vec::new();
        for (at, n) in steps(tokens.len()) {
            let mut wanted = vec![0, n as u32 / 2, n as u32 - 1];
            wanted.dedup();
            let got = harness.step(&rows(0, at, n, true), &tokens[at..at + n], &wanted).unwrap();
            all.extend(bits(&got));
            for (got, row) in got.chunks_exact(c.n_vocab).zip(&wanted) {
                let want = &trace.logits[at + *row as usize];
                logits = logits.max(rel_l2(got, want));
                behind = behind.max(behind_the_best(want, argmax(got)));
            }
        }
        let what = format!("{}, {backend}, {precision:?}, K and V as {format:?}", model.label);
        eprintln!(
            "RES {what}: layers within {layers:.2e} and logits within {logits:.2e} of the \
             reference, picks {behind:.3} of the RMS behind its best (bits {})",
            digest(all)
        );
        let (room, within) = (model.room(format), model.case.logits_within);
        assert!(layers < 5e-2 * room, "{what}: a layer is {layers:.2e} off");
        assert!(logits < within * room, "{what}: logits are {logits:.2e} off");
        assert!(behind < 0.13 * room, "{what}: a pick is {behind:.3} behind");
    }
}

/// Past the dense limit of an indexer every row reads the cells it picks: each layer, fed the rows
/// the reference feeds it, gives the reference's output there too, in steps of many rows and rows
/// alone. Two cells whose scores nearly tie at the edge of the picks may change places, and a row
/// that reads the other of them is off by its share, so a few rows in a hundred may be: with the
/// exact products fewer than with the fast ones, whose activations have 8 bits, and with those the
/// more the coarser the products round: 5 % at 0.1 % of rounding (F32 matrices on Vulkan), 16 % at
/// 1.3 % (Q8_0 on CUDA). Weights of the heads that read a stale input move 98 % (2026-12-28).
#[test]
fn rows_past_the_dense_limit_read_the_cells_the_reference_picks() {
    let mut seen = 0;
    for model in models().iter().filter(|m| m.shape.n_stream == 1) {
        let Some(limit) = model.shape.attention_tree_rows() else { continue };
        seen += 1;
        for (precision, most) in [(Precision::Exact, 0.03), (Precision::Fast, 0.08)] {
            if let Some(device) = gpu() {
                reads_the_picks(device, model, limit as usize, precision, most);
            }
            if let Some(device) = vulkan() {
                if precision == Precision::Exact {
                    reads_the_picks(device, model, limit as usize, precision, most);
                    continue;
                }
                // The fast products with f32 sums and with f16 sums: the second rounds more, so
                // more rows read the other of two cells that nearly tie (154 of 1728 against 61
                // on an RTX 4070 on tiles).
                for (sums, most) in [(ares_vulkan::Sums::F32, most), (ares_vulkan::Sums::F16, 0.12)]
                {
                    let _pinned = PinnedSums::pin(device, sums);
                    reads_the_picks(device, model, limit as usize, precision, most);
                }
            }
        }
    }
    assert!(seen > 0, "no made-up model of one stream has an indexer");
}

fn reads_the_picks<D: GpuDevice>(
    device: &D,
    model: &Model,
    limit: usize,
    precision: Precision,
    most: f64,
) {
    let gguf = model.gguf();
    let tensors = model.case.describe(&gguf).1;
    let c = &model.shape;
    let tokens = model.tokens(model.case.cells, 0x0051_0E58);
    let trace = model.trace(&tokens);
    let d = c.n_embd;
    let mut embedded = vec![0.0f32; tokens.len() * d];
    for (row, token) in embedded.chunks_exact_mut(d).zip(&tokens) {
        tensors.embedding.decode_row(*token as usize, row);
    }
    let cells = tokens.len().next_multiple_of(128) as u32;
    let opts = Options { precision, ..options(CacheFormat::F16) };
    let mut harness = Harness::<D::Gpu>::open(device, c, &tensors, &opts, 1, cells).unwrap();
    // The rows past the limit, and those within it, which read every cell: what they are off by is
    // the products' rounding alone, 8 bits of the activations for Q8_0.
    let (mut off, mut within) = (Vec::new(), Vec::new());
    for (at, n) in steps(tokens.len()) {
        let input = |i: usize| match i {
            0 => embedded[at * d..(at + n) * d].to_vec(),
            _ => trace.hidden[i - 1][at * d..(at + n) * d].to_vec(),
        };
        let got = harness.blocks(&rows(0, at, n, true), |i| Some(input(i))).unwrap();
        for (i, got) in got.iter().enumerate() {
            let own = |x: &[f32], row: usize| -> Vec<f32> {
                let of = row * d..(row + 1) * d;
                x[of.clone()].iter().zip(&input(i)[of]).map(|(a, b)| a - b).collect()
            };
            let want = &trace.hidden[i][at * d..(at + n) * d];
            for row in 0..n {
                let error = rel_l2(&own(got, row), &own(want, row));
                if at + row >= limit { off.push(error) } else { within.push(error) }
            }
        }
    }
    within.sort_by(f64::total_cmp);
    let rounding = within[within.len() / 2];
    // Another cell is told from the rounding where it moves a row several times as far.
    let another = f64::max(1e-2, 4.0 * rounding);
    let far = off.iter().filter(|e| **e > another).count();
    let most = if rounding > 5e-3 { 0.25 } else { most };
    off.sort_by(f64::total_cmp);
    let (middle, worst) = (off[off.len() / 2], off[off.len() - 1]);
    eprintln!(
        "RES {}, {}, {precision:?}: past {limit} cells {far} of {} rows of a layer read another cell than the \
         reference (the middle one off by {middle:.1e}, the worst by {worst:.1e}; within the limit \
         {rounding:.1e})",
        model.label,
        D::Gpu::NAME,
        off.len()
    );
    assert!(middle < f64::max(5e-3, 1.5 * rounding), "{middle} against {rounding}");
    assert!((far as f64) < most * off.len() as f64, "{far} of {} rows", off.len());
}

/// A reply must not depend on what was drafted for it: the tokens run through two sequences, one
/// a row at a time and one in windows of up to eight rows, some with a wrong draft that is
/// rejected, give the same logits at every accepted row, and leave the same recurrent state and
/// the same stored keys and values, bit for bit, with K and V in every format (whose tiles are
/// converted while the windows run).
#[test]
fn a_row_of_a_draft_window_has_the_bits_it_has_alone() {
    for model in models() {
        if let Some(device) = gpu() {
            for format in model.formats() {
                windows_equal_rows(device, &model, *format);
            }
        }
        if let Some(device) = vulkan() {
            for format in model.formats() {
                windows_equal_rows(device, &model, *format);
            }
        }
    }
}

fn windows_equal_rows<D: GpuDevice>(device: &D, model: &Model, format: CacheFormat) {
    let (c, prompt, longest) = (&model.shape, 100usize, 8usize);
    let gguf = model.gguf();
    let tokens = model.tokens(model.case.cells, 0x0051_1DE5);
    let mut rng = Rng(0xD4AF_7001);
    let cells = (tokens.len() + longest).next_multiple_of(128) as u32;
    let what = format!("{}, {}, K and V as {format:?}", model.label, D::Gpu::NAME);
    let mut h = Harness::<D::Gpu>::open(
        device,
        c,
        &model.case.describe(&gguf).1,
        &options(format),
        2,
        cells,
    )
    .unwrap();
    for slot in 0..2 {
        for (i, chunk) in tokens[..prompt].chunks(64).enumerate() {
            h.step(&rows(slot, i * 64, chunk.len(), true), chunk, &[]).unwrap();
        }
    }
    let alone: Vec<Vec<f32>> = (prompt..tokens.len())
        .map(|p| h.step(&rows(0, p, 1, true), &tokens[p..p + 1], &[0]).unwrap())
        .collect();
    let (mut at, mut windows, mut rejected) = (prompt, 0, 0);
    while at < tokens.len() {
        let mut n = (1 + rng.below(longest as u64) as usize).min(tokens.len() - at);
        // A step that crosses an indexer's dense limit reads device-made lists for all its rows,
        // with another kernel for quantized K and V than a row within the limit takes alone: those
        // windows end there.
        if let Some(limit) = c.attention_tree_rows().map(|limit| limit as usize)
            && format != CacheFormat::F16
        {
            n = if at < limit { n.min(limit - at) } else { n };
        }
        let mut window = tokens[at..at + n].to_vec();
        let mut accepted = n;
        if n > 1 && rng.below(3) == 0 {
            // The rows from a wrong draft on are rejected, and the next window starts there.
            accepted = 1 + rng.below(n as u64 - 1) as usize;
            window[accepted] = (window[accepted] + 1) % c.n_vocab as u32;
            rejected += 1;
        }
        let wanted: Vec<u32> = (0..n as u32).collect();
        // A window of one row is a row without drafts: it needs no commit.
        let logits = h.step(&rows(1, at, n, n == 1), &window, &wanted).unwrap();
        if n > 1 {
            h.commit(&[accepted as u32]).unwrap();
            windows += 1;
        }
        for r in 0..accepted {
            assert_eq!(
                bits(&logits[r * c.n_vocab..(r + 1) * c.n_vocab]),
                bits(&alone[at + r - prompt]),
                "{what}: row {r} of a window of {n} rows at {at} is not the row alone"
            );
        }
        at += accepted;
    }
    // One more row in both, so that both tables are of the same position, and then what the
    // sequences keep.
    let last = [tokens[0]];
    let after = [0, 1].map(|slot| h.step(&rows(slot, at, 1, true), &last, &[0]).unwrap());
    assert_eq!(bits(&after[0]), bits(&after[1]), "{what}: the row after the windows");
    for i in 0..h.part().n_blocks() {
        if h.part().kv_place(i, 0, 0).is_none() {
            let state = [0, 1].map(|slot| h.read_recurrent_state(i, slot).unwrap());
            assert_eq!(bits(&state[0].0), bits(&state[1].0), "{what}: convolution of layer {i}");
            assert_eq!(bits(&state[0].1), bits(&state[1].1), "{what}: matrices of layer {i}");
        } else if h.part().ringed_layers() == 0 {
            // (A ring holds its newest window alone, and behind the sequence's end what rejected
            // drafts wrote.)
            let kv = [0, 1].map(|slot| h.read_kv(i, slot, at as u32 + 1).unwrap());
            assert!(kv[0] == kv[1], "{what}: the stored K and V of layer {i}");
        }
    }
    eprintln!("RES {what}: {windows} windows ({rejected} with a wrong draft) equal the rows alone");
    assert!(windows >= 20 && rejected >= 5, "{what}: {windows} windows, {rejected} rejected");
}

/// Steps of few rows run their layers as CUDA graphs, recorded again at every step: the logits
/// are those of the same steps launched kernel by kernel, bit for bit, through a prompt, rows
/// alone, a draft window with its commit, and steps of the most rows a graph takes and one more.
#[test]
fn a_step_in_a_graph_gives_the_bits_of_its_launches() {
    let Some(device) = gpu() else { return };
    for model in models() {
        graphs_equal_launches(device, &model);
    }
}

fn graphs_equal_launches(device: &ares_cuda::Device, model: &Model) {
    let (c, gguf) = (&model.shape, model.gguf());
    let tensors = model.case.describe(&gguf).1;
    let tokens = model.tokens(130, 5);
    // The layouts fixed: measured at each load, they may differ between the two harnesses.
    for (precision, layouts) in [
        (Precision::Fast, Layouts::File),
        (Precision::Fast, Layouts::Device),
        (Precision::Exact, Layouts::File),
    ] {
        let opts = Options { layouts, precision, ..options(CacheFormat::Q8) };
        let run = |graphs: bool| {
            let mut h =
                Harness::<ares_gpu::Cuda>::open(device, c, &tensors, &opts, 1, 256).unwrap();
            h.set_graphs(graphs);
            let (mut at, mut out) = (0, Vec::new());
            for n in [40, 20, 1, 1, 1, 1, 6, 1, 1, 16, 17, 1] {
                // Of the window of six rows the first three are accepted.
                let accepted = if n == 6 { 3 } else { n };
                let wanted = [0, n as u32 - 1];
                let wanted = &wanted[usize::from(n == 1)..];
                let step = &rows(0, at, n, accepted == n);
                out.push(bits(&h.step(step, &tokens[at..at + n], wanted).unwrap()));
                if accepted < n {
                    h.commit(&[accepted as u32]).unwrap();
                }
                at += accepted;
            }
            (out, h.part().graph_counts())
        };
        let ((launched, none), (graphed, counts)) = (run(false), run(true));
        let what = format!("{}, {precision:?}, {layouts:?}", model.label);
        eprintln!("RES graphs, {what}: {counts:?}");
        assert_eq!(none.pieces, 0);
        assert!(counts.pieces > 0 && counts.instantiated < counts.pieces, "{what}: {counts:?}");
        for (i, (a, b)) in launched.iter().zip(&graphed).enumerate() {
            assert!(a == b, "{what}: step {i} differs between launches and graphs");
        }
    }
}

/// How a model lies on its devices.
struct Placed {
    name: &'static str,
    spread: Spread,
    ordinals: Vec<u32>,
    /// The rows a prompt's step is handed over in, 0 for whole.
    group: u32,
}

/// One device; two by layers, whole and in groups of rows; and on CUDA two by tensors, whole, in
/// groups, and with the heads by shares of their own (layers whose heads are all on the second
/// device, and layers with heads on both).
fn placements<D: TestDevice>() -> Vec<Placed> {
    let placed = |name, spread, ordinals, group| Placed { name, spread, ordinals, group };
    let mut all = vec![placed("one device", Spread::Single, vec![0], 0)];
    if D::count() < 2 {
        eprintln!("one device: the splits are not tested on {}", D::Gpu::NAME);
        return all;
    }
    let two = || vec![0, 1];
    let layers = || Spread::Layer(vec![0.5, 0.5]);
    all.push(placed("by layers", layers(), two(), 0));
    all.push(placed("by layers in groups", layers(), two(), 8));
    if D::TENSOR_SPLIT {
        let tensors = || Spread::Tensor(vec![0.625, 0.375]);
        all.push(placed("by tensors", tensors(), two(), 0));
        all.push(placed("by tensors in groups", tensors(), two(), 8));
        let heads = Spread::TensorWithAttention(vec![0.625, 0.375], vec![1.0, 3.0]);
        all.push(placed("by tensors, heads 1:3", heads, two(), 0));
    }
    all
}

/// The picks of the model placed as `placed` through the runtime's executor: every row of
/// `prompt` in steps of 16 rows, and of `written` tokens written after it; with the K and V of
/// the pages from `near` on in page-locked RAM (`None`: every page in VRAM), and its matrices in
/// `layouts`. Returns the picks
/// and the text.
fn picks_of<D: TestDevice>(
    path: &Path,
    placed: &Placed,
    prompt: &[u32],
    written: usize,
    (near, layouts): (Option<u32>, Layouts),
) -> (Vec<u32>, Vec<u32>) {
    let cells = ((prompt.len() + written) as u32).next_multiple_of(128);
    let options = Options {
        max_rows: 16,
        logit_rows: 16,
        window_rows: 8,
        pipeline_rows: placed.group,
        pool_pages: cells / 128,
        near_pages: near,
        layouts,
        ..Options::default()
    };
    let model = Dense::new(
        Gguf::open(path).unwrap(),
        common::model::byte_tokenizer(None),
        "made",
        &placed.spread,
        options,
        cells,
    )
    .unwrap();
    let devices: Vec<D> = placed.ordinals.iter().map(|d| D::open(*d)).collect();
    let mut session = Session::start(Arc::new(model), devices, 1, cells, 256 << 20).unwrap();
    let mut step = |at: usize, tokens: &[u32], wanted: Wanted| -> Vec<u32> {
        let rows = Rows { slot: 0, position: at as u32, tokens, direct: true, wanted };
        let picks = session.step(&[rows]).unwrap_or_else(|e| panic!("the step at {at}: {e}"));
        picks.iter().map(|p| p.token).collect()
    };
    let (mut picks, mut text) = (Vec::new(), prompt.to_vec());
    for (i, chunk) in prompt.chunks(16).enumerate() {
        picks.extend(step(i * 16, chunk, Wanted::All));
    }
    text.push(picks[prompt.len() - 1]);
    while text.len() < prompt.len() + written {
        let at = text.len() - 1;
        let pick = step(at, &text[at..], Wanted::Last)[0];
        picks.push(pick);
        text.push(pick);
    }
    (picks, text)
}

/// Every placement picks the reference's most likely token or a near tie of it, at every row of a
/// prompt and of a text written after it; past an indexer's dense limit too.
#[test]
fn every_placement_picks_the_references_tokens() {
    for model in files() {
        if enabled() {
            placements_match::<ares_cuda::Device>(&model, 200, 30, 1.0);
        }
        if let Some(device) = vulkan() {
            // The f16 sums round more: a pick of the NVFP4 model is 0.139 of the RMS behind the
            // best against 0.013 with f32 sums (an RTX 4070 on tiles), so they have a limit of
            // their own, half as far again.
            for (sums, slack) in [(ares_vulkan::Sums::F32, 1.0), (ares_vulkan::Sums::F16, 1.5)] {
                let _pinned = PinnedSums::pin(device, sums);
                placements_match::<ares_vulkan::Device>(&model, 200, 30, slack);
            }
        }
    }
}

/// The same for T2, the made-up dense Qwen4 of Qwen4-35B-A3B's widths, whose file
/// `ARES_TEST_QWEN4_T2` names (`q4synth OUT dense-35b q4_k`); its reference takes minutes.
#[test]
fn every_placement_picks_the_references_tokens_at_a_real_models_widths() {
    let Some(path) = common::helpers::env_path("ARES_TEST_QWEN4_T2").filter(|_| enabled()) else {
        return;
    };
    let architecture = ares_model::architectures::named("qwen4exp").unwrap();
    let made = models_of(architecture.name).pop().expect("a dense Qwen4");
    let shape = (architecture.shape)(&Gguf::open(&path).unwrap()).unwrap();
    let model = Model { label: "T2".into(), path, shape, ..made };
    placements_match::<ares_cuda::Device>(&model, 40, 12, 1.0);
}

/// `slack` widens the limit of the picks, for the arithmetic that rounds more.
fn placements_match<D: TestDevice>(model: &Model, prompt: usize, written: usize, slack: f64) {
    let prompt = model.tokens(prompt, 13);
    for placed in placements::<D>() {
        for layouts in [Layouts::File, Layouts::Device] {
            let kept = (None, layouts);
            let (picks, text) = picks_of::<D>(&model.path, &placed, &prompt, written, kept);
            let trace = model.trace(&text[..text.len() - 1]);
            let behind = picks.iter().zip(&trace.logits).map(|(p, want)| behind_the_best(want, *p));
            let worst = behind.fold(0.0f64, f64::max);
            let what = format!("{}, {} {}, {layouts:?}", model.label, D::Gpu::NAME, placed.name);
            eprintln!(
                "RES {what}: {} picks, at most {worst:.3} of the RMS behind (digest {})",
                picks.len(),
                digest(picks.iter().copied())
            );
            let grouped = placed.group != 0;
            let within =
                slack * if grouped { model.case.grouped_picks_within } else { PICKS_WITHIN };
            assert!(worst < within, "{what}: a pick is {worst:.3} of the RMS behind the best");
        }
    }
}

/// The logits of every placement are the reference's, in the exact products and with K and V in
/// every format, for a sequence long enough to wrap the ring of a sliding layer: each device has a
/// ring, its exact cells and its step's entries of its own.
#[test]
fn every_placement_gives_the_references_logits_in_every_format() {
    for model in files() {
        if enabled() {
            placed_logits_match::<ares_cuda::Device>(&model);
        }
        if vulkan_enabled() {
            placed_logits_match::<ares_vulkan::Device>(&model);
        }
    }
}

fn placed_logits_match<D: TestDevice>(model: &Model) {
    let tokens = model.tokens(model.compared(), 0x0051_0E57);
    let trace = model.trace(&tokens);
    let longest = steps(tokens.len()).iter().map(|step| step.1).max().unwrap();
    // A ring holds the tiles of the window and of a step.
    let widest = (0..model.shape.n_layer()).filter_map(|layer| model.shape.window(layer)).max();
    if let Some(window) = widest {
        let ring = (window.div_ceil(128) + longest.div_ceil(128)) * 128;
        assert!(tokens.len() > ring + 128, "{}: a ring of {ring} cells wraps", model.label);
    }
    // One device is `every_layer_and_the_whole_pass_match_the_reference`'s.
    for placed in placements::<D>().into_iter().filter(|placed| placed.ordinals.len() > 1) {
        for (precision, format) in model.settings() {
            logits_match::<D>(model, &placed, (precision, format), &tokens, &trace);
        }
    }
}

/// The logits of `tokens` with the model placed as `placed` are those of `trace`; returns the
/// digest of their bits.
fn logits_match<D: TestDevice>(
    model: &Model,
    placed: &Placed,
    (precision, format): (Precision, CacheFormat),
    tokens: &[u32],
    trace: &Trace,
) -> String {
    let cells = tokens.len().next_multiple_of(128) as u32;
    let options = Options { precision, pipeline_rows: placed.group, ..options(format) };
    let dense = Dense::new(
        model.gguf(),
        common::model::byte_tokenizer(None),
        "made",
        &placed.spread,
        Options { pool_pages: cells / 128, ..options },
        cells,
    )
    .unwrap();
    let devices: Vec<D> = placed.ordinals.iter().map(|d| D::open(*d)).collect();
    let mut session = Session::start(Arc::new(dense), devices, 1, cells, 256 << 20).unwrap();
    let n_vocab = model.shape.n_vocab;
    let (mut worst, mut behind, mut all) = (0.0f64, 0.0f64, Vec::new());
    for (at, n) in steps(tokens.len()) {
        // Every row of a short step, the last of a long one.
        let (wanted, n_wanted) = if n <= 16 { (Wanted::All, n) } else { (Wanted::Last, 1) };
        let scores: Vec<(u32, u32)> = (0..n_wanted as u32)
            .flat_map(|row| (0..n_vocab as u32).map(move |token| (row, token)))
            .collect();
        let rows = Rows {
            slot: 0,
            position: at as u32,
            tokens: &tokens[at..at + n],
            direct: true,
            wanted,
        };
        let scoring = Scoring { top: 0, scores: &scores };
        let scored = session.step_scored(&[rows], scoring).unwrap();
        all.extend(bits(scored.scores));
        let want = &trace.logits[at + n - n_wanted..at + n];
        assert_eq!(scored.scores.len(), n_wanted * n_vocab);
        for (got, want) in scored.scores.chunks_exact(n_vocab).zip(want) {
            worst = worst.max(rel_l2(got, want));
            behind = behind.max(behind_the_best(want, argmax(got)));
        }
    }
    let bits = digest(all);
    let what = format!(
        "{}, {} {}, {precision:?}, K and V as {format:?}",
        model.label,
        D::Gpu::NAME,
        placed.name
    );
    eprintln!(
        "RES {what}: logits within {worst:.2e} of the reference, picks {behind:.3} of the \
         RMS behind its best (bits {bits})"
    );
    let room = model.room(format);
    assert!(worst < model.case.logits_within * room, "{what}: logits are {worst:.2e} off");
    assert!(behind < 0.13 * room, "{what}: a pick is {behind:.3} behind");
    bits
}

/// The prompts of NVFP4 matrices on the FP4 instruction, which a load takes where it measures them
/// faster: here it is told to, and not to. Both give the reference's logits, by other kernels.
#[test]
fn the_fp4_products_of_a_prompt_give_the_references_logits() {
    if !enabled() {
        return;
    }
    let device = <ares_cuda::Device as TestDevice>::open(0);
    if device.info().compute_capability != (12, 0) {
        eprintln!("skipped: device 0 has no FP4 instruction");
        return;
    }
    let kernels = ares_cuda::Kernels::load(&device).unwrap();
    let ty = ares_core::GgmlType::NVFP4;
    let placed = placements::<ares_cuda::Device>().swap_remove(0);
    let mut models = files();
    models.retain(|model| model.label.contains("NVFP4"));
    assert!(!models.is_empty());
    for model in models {
        let tokens = model.tokens(model.compared(), 0x0051_0E57);
        let trace = model.trace(&tokens);
        let run = |from| {
            kernels.set_fp4(ty, from).unwrap();
            let setting = (Precision::Fast, CacheFormat::Q8);
            logits_match::<ares_cuda::Device>(&model, &placed, setting, &tokens, &trace)
        };
        let (tiles, fp4) = (run(None), run(Some(64)));
        kernels.set_fp4(ty, None).unwrap();
        assert_ne!(tiles, fp4, "{}: the FP4 products were not taken", model.label);
    }
}

/// An attention with an indexer reads a bounded number of cells a row, so the K and V of all but
/// the first pages may lie in RAM: every placement picks the same tokens as with all in VRAM.
#[test]
fn k_and_v_in_ram_change_no_pick() {
    for model in files() {
        if model.shape.attention_indexer().is_none() {
            continue;
        }
        if enabled() {
            ram_changes_nothing::<ares_cuda::Device>(&model);
        }
        if let Some(device) = vulkan() {
            for sums in [ares_vulkan::Sums::F32, ares_vulkan::Sums::F16] {
                let _pinned = PinnedSums::pin(device, sums);
                ram_changes_nothing::<ares_vulkan::Device>(&model);
            }
        }
    }
}

fn ram_changes_nothing<D: TestDevice>(model: &Model) {
    let prompt = model.tokens(200, 13);
    for placed in placements::<D>() {
        let run = |near| picks_of::<D>(&model.path, &placed, &prompt, 30, (near, Layouts::File)).0;
        let (vram, ram) = (run(None), run(Some(1)));
        let what = format!("{}, {} {}", model.label, D::Gpu::NAME, placed.name);
        assert_eq!(vram, ram, "{what}: K and V in RAM changed a pick");
        eprintln!("RES {what}: {} picks the same with K and V in RAM", ram.len());
    }
}

/// A prompt whose pages and checkpoint are in the prompt cache is answered as an engine without
/// the cache answers it: the same prompt asked twice, and the next turn of the conversation. The
/// texts may part at a near tie of the reference, since the cache changes the steps that compute
/// a prompt.
#[test]
fn a_prompt_from_the_cache_is_answered_as_a_cold_one() {
    for model in files() {
        if enabled() {
            cache_changes_nothing::<ares_cuda::Device>(&model);
        }
        if vulkan_enabled() {
            cache_changes_nothing::<ares_vulkan::Device>(&model);
        }
    }
}

fn cache_changes_nothing<D: TestDevice>(model: &Model) {
    let cells = 1024u32;
    let ask = |placed: &Placed, cached: bool| -> (Vec<Vec<u32>>, Vec<Answer>) {
        let options = Options {
            precision: Precision::Exact,
            max_rows: 64,
            pipeline_rows: placed.group,
            ..options(CacheFormat::Q8)
        };
        let dense = Dense::new(
            model.gguf(),
            common::model::byte_tokenizer(None),
            "made",
            &placed.spread,
            options,
            cells,
        )
        .unwrap();
        let dense: Arc<dyn ares_runtime::Model> =
            Arc::new(Wrapped::new(Arc::new(dense)).words().cache(cached));
        let checkpoint = dense.prefix_cache().map_or(0, |cache| cache.bytes());
        let config = RuntimeConfig {
            pages: 32,
            cells_per_page: 128,
            max_slots: 2,
            window_rows: 1,
            // As dense as a page, so that a short prompt has some inside.
            checkpoint_prompt_interval: 128,
            checkpoint_generation_interval: 128,
            cache_ram: 16 * checkpoint,
            ..RuntimeConfig::default()
        };
        let devices: Vec<D> = placed.ordinals.iter().map(|d| D::open(*d)).collect();
        let gpu = GpuConfig::new(&config, &*dense);
        let runtime = Runtime::start_gpu(dense, devices, config, gpu).unwrap();
        // The prompt again, and the turn after its answer.
        let (mut texts, mut answers) = (Vec::new(), Vec::<Answer>::new());
        for id in 0..3u64 {
            let mut text = model.tokens(300, 21);
            if id == 2 {
                text.extend(&answers[1].tokens);
                text.extend(model.tokens(50, 22));
            }
            let answer = submit_words(&runtime, id + 1, &text, 24)
                .recv_timeout(Duration::from_secs(180))
                .expect("the engine answers")
                .expect("the request succeeds");
            texts.push(text);
            answers.push(answer);
        }
        runtime.shutdown();
        (texts, answers)
    };
    for placed in placements::<D>() {
        let what = format!("{}, {} {}", model.label, D::Gpu::NAME, placed.name);
        let ((_, cold), (texts, warm)) = (ask(&placed, false), ask(&placed, true));
        let cached: Vec<u32> = warm.iter().map(|a| a.usage.cached_prompt_tokens).collect();
        eprintln!("RES {what}: {cached:?} prompt tokens from the cache");
        assert!(cached[0] == 0 && cached[1] >= 256 && cached[2] >= 256, "{what}: {cached:?}");
        for (turn, (cold, warm)) in cold.iter().zip(&warm).enumerate() {
            let same = cold.tokens.iter().zip(&warm.tokens).take_while(|(a, b)| a == b).count();
            if same == cold.tokens.len() {
                continue;
            }
            // Where they part (the turns after that are of other texts), the reference has both
            // for a near tie.
            let mut text = texts[turn].clone();
            text.extend(&warm.tokens[..same]);
            let want = model.trace(&text).logits.pop().unwrap();
            let behind =
                [cold, warm].map(|a| behind_the_best(&want, a.tokens[same])).map(|b| b < 0.05);
            assert_eq!(behind, [true, true], "{what}: turn {turn} parts at token {same}");
            eprintln!("RES {what}: turn {turn} parts at a near tie, token {same}");
            break;
        }
    }
}
