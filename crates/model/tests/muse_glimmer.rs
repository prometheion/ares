//! The configuration, the weight table and the CPU reference of `muse-glimmer` on a small
//! made-up model.

use std::path::PathBuf;

use ares_cuda::CacheFormat;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::muse_glimmer::{Config, LogitRows, Reference, SequenceState, Weights};

mod common;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "ares-muse-{tag}-{}-{}",
            std::process::id(),
            rand_suffix()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rand_suffix() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(std::process::id() as u64);
    h.finish()
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
            let top = ((x >> 33) as u32) % 2001;
            (top as f32 - 1000.0) / 1000.0 * 0.15
        })
        .collect()
}

fn matrix(builder: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
    let vals = values(cols * rows, seed);
    builder.tensor_f32(name, &[cols as u64, rows as u64], &vals)
}

fn vector(builder: GgufBuilder, name: &str, len: usize, value: f32) -> GgufBuilder {
    builder.tensor_f32(name, &[len as u64], &vec![value; len])
}

/// A small four-layer model: two sliding-window layers with RoPE, then a global layer without
/// RoPE, then a sliding layer.
fn builder(n_layer: usize, sliding: &[bool], window: usize) -> GgufBuilder {
    builder_with(n_layer, sliding, window, 128, 128, 32, 2, 1)
}

/// What a made-up model varies beyond the plain one: its context, the soft cap of its logits,
/// and whether its norm weights differ from layer to layer and from value to value (the plain
/// ones are all 1, which hides a post-norm that is swapped or taken from the wrong layer).
struct Variation {
    context: u32,
    cap: f32,
    varied_norms: bool,
}

impl Variation {
    const PLAIN: Self = Self { context: 64, cap: 20.0, varied_norms: false };
}

/// A norm weight vector: 1 everywhere, or values of 0.4 to 1.6 that differ with `seed`.
fn norm(builder: GgufBuilder, name: &str, len: usize, seed: u64, varied: bool) -> GgufBuilder {
    if !varied {
        return vector(builder, name, len, 1.0);
    }
    let vals: Vec<f32> = values(len, seed).iter().map(|v| 1.0 + v * 4.0).collect();
    builder.tensor_f32(name, &[len as u64], &vals)
}

#[allow(clippy::too_many_arguments)]
fn builder_with(
    n_layer: usize,
    sliding: &[bool],
    window: usize,
    n_embd: usize,
    n_ff: usize,
    n_vocab: usize,
    n_head: usize,
    n_head_kv: usize,
) -> GgufBuilder {
    builder_varied(
        n_layer,
        sliding,
        window,
        n_embd,
        n_ff,
        n_vocab,
        n_head,
        n_head_kv,
        &Variation::PLAIN,
    )
}

#[allow(clippy::too_many_arguments)]
fn builder_varied(
    n_layer: usize,
    sliding: &[bool],
    window: usize,
    n_embd: usize,
    n_ff: usize,
    n_vocab: usize,
    n_head: usize,
    n_head_kv: usize,
    variation: &Variation,
) -> GgufBuilder {
    let varied = variation.varied_norms;
    let head_dim = 128usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let mut b = GgufBuilder::new()
        .str("general.architecture", "muse-glimmer")
        .u32("muse-glimmer.block_count", n_layer as u32)
        .u32("muse-glimmer.context_length", variation.context)
        .u32("muse-glimmer.embedding_length", n_embd as u32)
        .u32("muse-glimmer.feed_forward_length", n_ff as u32)
        .u32("muse-glimmer.attention.head_count", n_head as u32)
        .u32("muse-glimmer.attention.head_count_kv", n_head_kv as u32)
        .u32("muse-glimmer.attention.key_length", head_dim as u32)
        .u32("muse-glimmer.attention.value_length", head_dim as u32)
        .f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("muse-glimmer.attention.sliding_window", window as u32)
        .bool_array("muse-glimmer.attention.sliding_window_pattern", sliding)
        .f32("muse-glimmer.rope.freq_base", 500_000.0)
        .f32("muse-glimmer.final_logit_softcapping", variation.cap)
        .f32("muse-glimmer.logit_scale", 0.19611613);
    b = matrix(b, "token_embd.weight", n_embd, n_vocab, 1);
    b = norm(b, "output_norm.weight", n_embd, 3, varied);
    b = matrix(b, "output.weight", n_embd, n_vocab, 2);
    for layer in 0..n_layer {
        let pre = format!("blk.{layer}");
        let seed = 100 * (layer as u64 + 1);
        b = norm(b, &format!("{pre}.attn_norm.weight"), n_embd, seed + 11, varied);
        b = norm(b, &format!("{pre}.post_attention_norm.weight"), n_embd, seed + 12, varied);
        b = norm(b, &format!("{pre}.ffn_norm.weight"), n_embd, seed + 13, varied);
        b = norm(b, &format!("{pre}.post_ffw_norm.weight"), n_embd, seed + 14, varied);
        b = matrix(b, &format!("{pre}.attn_q.weight"), n_embd, q_dim, seed + 1);
        b = matrix(b, &format!("{pre}.attn_gate.weight"), n_embd, q_dim, seed + 2);
        b = matrix(b, &format!("{pre}.attn_k.weight"), n_embd, kv_dim, seed + 3);
        b = matrix(b, &format!("{pre}.attn_v.weight"), n_embd, kv_dim, seed + 4);
        b = matrix(b, &format!("{pre}.attn_output.weight"), q_dim, n_embd, seed + 5);
        b = norm(b, &format!("{pre}.attn_q_norm.weight"), head_dim, seed + 15, varied);
        b = norm(b, &format!("{pre}.attn_k_norm.weight"), head_dim, seed + 16, varied);
        b = matrix(b, &format!("{pre}.ffn_gate.weight"), n_embd, n_ff, seed + 6);
        b = matrix(b, &format!("{pre}.ffn_up.weight"), n_embd, n_ff, seed + 7);
        b = matrix(b, &format!("{pre}.ffn_down.weight"), n_ff, n_embd, seed + 8);
    }
    b
}

fn with_model<R>(builder: GgufBuilder, run: impl FnOnce(&Config, &Weights<'_>) -> R) -> R {
    let dir = TempDir::new("model");
    let gguf = Gguf::open(dir.file("model.gguf", &builder.build())).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    run(&config, &weights)
}

#[test]
fn the_configuration_and_shape_carry_the_sliding_pattern_and_rope() {
    let sliding = [true, true, false, true];
    with_model(builder(4, &sliding, 4), |c, w| {
        assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_vocab, c.n_ctx), (4, 128, 128, 32, 64));
        assert_eq!(c.attention.rope.dim, 128);
        assert!(c.attention.rope.normal);
        assert_eq!(c.attention.rope.sections, [0; 4], "normal RoPE takes no sections");
        assert_eq!(c.sliding, sliding);
        assert_eq!(w.layers.len(), 4);
        assert_eq!(w.layers[0].attention.gate.rows(), 256);
        let shape = c.shape();
        assert_eq!(shape.windows, vec![Some(4), Some(4), None, Some(4)]);
        assert_eq!(shape.rotary, vec![true, true, false, true]);
        assert_eq!(shape.post_norm_eps, 1e-8);
        assert!(shape.embedding_norm);
        assert_eq!(shape.logit_plus(), (Some(0.19611613), Some(20.0)));
    });
}

trait ShapeExt {
    fn logit_plus(&self) -> (Option<f32>, Option<f32>);
}
impl ShapeExt for ares_model::dense::Shape {
    fn logit_plus(&self) -> (Option<f32>, Option<f32>) {
        (self.logit_scale, self.logit_softcap)
    }
}

#[test]
fn the_reference_window_masks_stay_within_their_window() {
    for sliding in [[true, true, true, true], [true, true, false, true]] {
        let b = builder(4, &sliding, 4);
        with_model(b, |c, w| {
            let reference = Reference::new(c, w).threads(2);
            let mut x = vec![0.0f32; 8 * 128];
            for row in 0..8 {
                w.token_embd.decode_row(row + 1, &mut x[row * 128..(row + 1) * 128]);
            }
            let mut other = x.clone();
            for v in &mut other[..128] {
                *v += 0.25;
            }
            let state = SequenceState::new(c);
            let a = reference.block(0, &state, &x);
            let b = reference.block(0, &state, &other);
            assert_eq!(&a[7 * 128..8 * 128], &b[7 * 128..8 * 128], "sliding layer {sliding:?}");
            if !sliding[2] {
                let a = reference.block(2, &state, &x);
                let b = reference.block(2, &state, &other);
                assert_ne!(
                    &a[7 * 128..8 * 128],
                    &b[7 * 128..8 * 128],
                    "the global layer must see row 0"
                );
            }
        });
    }
}

#[test]
fn the_reference_commits_a_prefix_and_continues_the_same_way() {
    with_model(builder(4, &[true, true, false, true], 4), |c, w| {
        let reference = Reference::new(c, w).threads(2);
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let mut whole = SequenceState::new(c);
        let full = reference.forward(&mut whole, &tokens, LogitRows::All).unwrap();
        let mut split = SequenceState::new(c);
        let first = reference.forward(&mut split, &tokens[..3], LogitRows::None).unwrap();
        assert_eq!(first.rows(), 3);
        let second = reference.forward(&mut split, &tokens[3..], LogitRows::All).unwrap();
        for (layer, whole) in full.hidden.iter().enumerate() {
            for row in 0..second.rows() {
                let at = (row + 3) * 128;
                assert_eq!(
                    &whole[at..at + 128],
                    &second.hidden[layer][row * 128..(row + 1) * 128],
                    "layer {layer} row {row}"
                );
            }
        }
        let a = full.logits_of(7).unwrap();
        let b = second.logits_of(4).unwrap();
        assert_eq!(a.len(), 32);
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{x} != {y}");
        }
        // The logits are scaled and soft-capped.
        assert!(a.iter().all(|v| v.abs() <= 20.0 + 1e-4));
    });
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += (f64::from(*g) - f64::from(*w)).powi(2);
        norm += f64::from(*w).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt()
}

/// What the pipeline tests run: a made-up Muse Glimmer model of three sliding layers and one
/// global layer, norm weights that differ from layer to layer (so a post-norm that is swapped
/// or taken from the wrong layer shows), the separate gate, and a soft cap of 0.5 on logits of
/// about that size (a cap of 20 leaves tanh linear). The context is larger than the sliding
/// layers' ring (3 pages of 128 cells for a window of 200), the prompt of 514 tokens wraps it,
/// and decode rows follow.
struct Run {
    path: PathBuf,
    tokens: Vec<u32>,
    /// The reference's logits of every row.
    all: ares_model::muse_glimmer::Window,
    /// `(first row, rows)` of every step.
    steps: Vec<(usize, usize)>,
}

const VOCAB: usize = 32;

const FORMATS: [CacheFormat; 6] = [
    CacheFormat::F16,
    CacheFormat::Q8,
    CacheFormat::Q7,
    CacheFormat::Q6,
    CacheFormat::Q5,
    CacheFormat::Q4,
];
const PROMPT: usize = 514;
const DECODE: usize = 6;
const CELLS: u32 = 1024;

fn pipeline_options(format: CacheFormat) -> ares_model::dense::Options {
    ares_model::dense::Options {
        kv: (format, format),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 0,
        ..ares_model::dense::Options::default()
    }
}

fn pipeline_run(dir: &TempDir) -> Run {
    let variation = Variation { context: CELLS, cap: 0.5, varied_norms: true };
    let bytes =
        builder_varied(4, &[true, true, false, true], 200, 128, 256, VOCAB, 4, 2, &variation)
            .build();
    let path = dir.file("model.gguf", &bytes);
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w).threads(2);
    // A sequence that does not repeat inside the window.
    let tokens: Vec<u32> = (0..PROMPT + DECODE)
        .map(|i| ((i * i * 13 + i * 7 + (i / 5) * 3 + 3) % VOCAB) as u32)
        .collect();
    let all = reference.forward(&mut SequenceState::new(&c), &tokens, LogitRows::All).unwrap();
    // One row, then steps of 128 rows that begin one cell past a tile boundary (at 1, 129, 257
    // and 385), the rest of the prompt, and the decode rows one at a time.
    let mut steps = vec![(0usize, 1usize)];
    let mut at = 1;
    while at + 128 <= PROMPT {
        steps.push((at, 128));
        at += 128;
    }
    steps.push((at, PROMPT - at));
    steps.extend((PROMPT..PROMPT + DECODE).map(|p| (p, 1)));
    Run { path, tokens, all, steps }
}

/// The rows of a step whose logits are compared: its first, middle and last.
fn compared_rows(rows: usize) -> Vec<u32> {
    let mut rows = vec![0, rows as u32 / 2, rows as u32 - 1];
    rows.dedup();
    rows
}

/// The pipeline on one device of either backend (the sliding layers' rows are planned as
/// sliding tiles on CUDA and as sparse rows on Vulkan) gives the reference's logits row by row
/// through the prompt, the ring's wrap and the decode rows, with every format of K and V.
fn pipeline_on_one_device<D: ares_gpu::GpuDevice>(device: &D, run: &Run, format: CacheFormat) {
    use ares_cuda::Segment;
    use ares_model::dense::{DenseArchitecture, Harness};
    use ares_model::muse_glimmer::Architecture;
    let gguf = Gguf::open(&run.path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let tensors = Architecture::tensors(&gguf, &c).unwrap();
    let mut harness = Harness::<D::Gpu, Architecture>::open(
        device,
        &c.shape(),
        &tensors,
        &pipeline_options(format),
        1,
        CELLS,
    )
    .unwrap();
    assert!(harness.part().ringed_layers() > 0, "the sliding layers keep a ring");
    if matches!(format, CacheFormat::F16 | CacheFormat::Q8) {
        assert_eq!(harness.part().ring_entries(), (3, 0));
    }
    let mut worst = 0.0f64;
    for &(first, rows) in &run.steps {
        let seg =
            [Segment { row0: 0, n_rows: rows as u32, slot: 0, pos0: first as i32, direct: true }];
        let out = compared_rows(rows);
        let got = harness.step(&seg, &run.tokens[first..first + rows], &out).unwrap();
        for (i, &row) in out.iter().enumerate() {
            let want = run.all.logits_of(first + row as usize).unwrap();
            let error = rel_rms(&got[i * VOCAB..(i + 1) * VOCAB], want);
            assert!(
                error < 5e-2,
                "{}, {format:?}: row {row} of the step at {first}: {error:.2e}",
                <D::Gpu as ares_gpu::Gpu>::NAME
            );
            worst = worst.max(error);
        }
    }
    eprintln!(
        "RES Muse pipeline on one {} device, K and V as {format:?}: logits within {worst:.2e} of the reference",
        <D::Gpu as ares_gpu::Gpu>::NAME
    );
}

#[test]
fn the_dense_pipeline_matches_the_reference_on_one_device() {
    let dir = TempDir::new("pipeline");
    let run = pipeline_run(&dir);
    if let Some(device) = common::gpu::gpu() {
        FORMATS.into_iter().for_each(|format| pipeline_on_one_device(device, &run, format));
    }
    if let Some(device) = common::gpu::vulkan() {
        FORMATS.into_iter().for_each(|format| pipeline_on_one_device(device, &run, format));
    }
}

/// Over two devices, in steps the same, the logits of the whole vocabulary of the rows a step
/// asks for: under a tensor split (which exercises the post-norm merges; CUDA) and under a
/// split by layers (CUDA and Vulkan), whole and in groups of rows.
#[test]
fn the_dense_pipeline_matches_the_reference_over_two_devices() {
    if common::gpu::enabled() {
        pipeline_over_two_devices::<ares_cuda::Device>();
    }
    if common::gpu::vulkan_enabled() {
        pipeline_over_two_devices::<ares_vulkan::Device>();
    }
}

fn pipeline_over_two_devices<D: common::gpu::TestDevice>() {
    use ares_model::dense::Spread;
    let backend = <D::Gpu as ares_gpu::Gpu>::NAME;
    if D::count() < 2 {
        eprintln!("one GPU: the splits are not tested on {backend}");
        return;
    }
    let dir = TempDir::new("pipeline-split");
    let run = pipeline_run(&dir);
    for format in FORMATS {
        if D::TENSOR_SPLIT {
            let what = format!("{backend}, tensor split, K and V as {format:?}");
            split_matches::<D>(&what, &run, Spread::Tensor(vec![0.5, 0.5]), 256, format);
        }
        for (rows, how) in [(256, "whole"), (8, "in groups of 8 rows")] {
            let what = format!("{backend}, split by layers {how}, K and V as {format:?}");
            split_matches::<D>(&what, &run, Spread::Layer(vec![0.5, 0.5]), rows, format);
        }
    }
}

/// The logits of `run`'s steps placed as `spread` over two devices, whose steps are cut into
/// groups of `pipeline_rows` rows, against the reference's.
fn split_matches<D: common::gpu::TestDevice>(
    what: &str,
    run: &Run,
    spread: ares_model::dense::Spread,
    pipeline_rows: u32,
    format: CacheFormat,
) {
    use ares_model::dense::{Dense, Options, Rows, Scoring, Session, Wanted};
    use ares_model::muse_glimmer::Architecture;
    use std::sync::Arc;
    let model = Arc::new(
        Dense::<Architecture>::new(
            Gguf::open(&run.path).unwrap(),
            common::model::byte_tokenizer(None),
            "muse",
            &spread,
            Options { pipeline_rows, ..pipeline_options(format) },
            CELLS,
        )
        .unwrap(),
    );
    let devices: Vec<D> = (0..2).map(D::open).collect();
    let mut session = Session::start(model, devices, 1, CELLS, 256 << 20).unwrap();
    let (tokens, steps, all) = (&run.tokens, &run.steps, &run.all);
    let mut worst = 0.0f64;
    for &(first, rows) in steps {
        // The last row of a step of the prompt; every row of a short one.
        let (which, n_wanted) = if rows <= 16 { (Wanted::All, rows) } else { (Wanted::Last, 1) };
        let pairs: Vec<(u32, u32)> =
            (0..n_wanted as u32).flat_map(|row| (0..VOCAB as u32).map(move |t| (row, t))).collect();
        let part = Rows {
            slot: 0,
            position: first as u32,
            tokens: &tokens[first..first + rows],
            direct: true,
            wanted: which,
        };
        let scored = session.step_scored(&[part], Scoring { top: 0, scores: &pairs }).unwrap();
        let first_wanted = rows - n_wanted;
        for row in 0..n_wanted {
            let want = all.logits_of(first + first_wanted + row).unwrap();
            let error = rel_rms(&scored.scores[row * VOCAB..(row + 1) * VOCAB], want);
            assert!(
                error < 5e-2,
                "{what}: row {} of the step at {first}: {error:.2e}",
                first_wanted + row
            );
            worst = worst.max(error);
        }
    }
    eprintln!("RES Muse pipeline, {what}: logits within {worst:.2e} of the reference");
}

/// A model with sliding-window layers verifies chains only: the rows of a draft tree would read
/// their window over the cells of other rows, and a ring has no commit for the cells of an
/// accepted path (`DenseArchitecture::DRAFT_TREES`). Its plan keeps no memory for trees, whatever
/// the options ask for, where a model that verifies trees keeps the K/V rows of the commit.
#[test]
fn a_glimmer_plan_keeps_no_tree_memory() {
    use ares_model::dense::{DenseArchitecture, Estimate, Options, Spread};
    use ares_model::muse_glimmer::Architecture;

    const { assert!(!Architecture::DRAFT_TREES) };
    const { assert!(ares_model::qwen35::Architecture::DRAFT_TREES) };
    let dir = TempDir::new("trees");
    let bytes = builder(4, &[true, true, false, true], 4).build();
    let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
    let estimate = Estimate::<Architecture>::new(&gguf).unwrap();
    let plan = |trees: bool| {
        let options = Options { window_rows: 16, logit_rows: 16, trees, ..Options::default() };
        estimate.footprint_of(&Spread::Single, &options, 2, &[46]).unwrap()
    };
    assert_eq!(plan(true), plan(false));
}

/// The drafter's selector gets the draft head's logits as the head gives them, without the
/// model's logit scale and soft cap: the best logits of every draft position, the selector's
/// scores of the first and the chain are the CPU reference's of the drafter over the head's plain
/// product. The made-up model has a scale of 0.196 and a cap of 0.5, with which every logit would
/// be less than a fifth. That shows in the logits and the scores; this drafter's chain is the
/// same either way.
#[test]
fn the_dflash_drafter_reads_the_heads_logits_without_the_models_scale_and_cap() {
    if let Some(device) = common::gpu::gpu() {
        drafter_reads_plain_logits(device);
    }
    if let Some(device) = common::gpu::vulkan() {
        drafter_reads_plain_logits(device);
    }
}

fn drafter_reads_plain_logits<D: ares_gpu::GpuDevice>(device: &D) {
    use ares_cuda::Segment;
    use ares_gpu::DeviceBuffer as _;
    use ares_model::dense::{DenseArchitecture, Harness, Options, Placement};
    use ares_model::dflash;
    use ares_model::muse_glimmer::Architecture;

    const ROWS: usize = 100;
    const WIDTH: usize = 256;
    let name = <D::Gpu as ares_gpu::Gpu>::NAME;
    let vocab = common::dflash::VOCAB as usize;
    let dir = TempDir::new("raw-logits");
    let variation = Variation { context: 256, cap: 0.5, varied_norms: true };
    let bytes =
        builder_varied(4, &[true, true, false, true], 64, WIDTH, 256, vocab, 2, 1, &variation)
            .build();
    let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let path = dir.file("drafter.gguf", &common::dflash::on_device(false).build());
    let drafter = std::sync::Arc::new(dflash::File::open(&path).unwrap());
    let tokens: Vec<u32> = (0..ROWS).map(|i| ((i * i * 13 + i * 7 + 3) % vocab) as u32).collect();
    let (newest, position) = (11u32, ROWS as u32);

    // The reference: the taps are the residual before the drafter's target layers.
    let model = Reference::new(&c, &w).threads(2);
    let rows = model.forward(&mut SequenceState::new(&c), &tokens, LogitRows::None).unwrap();
    let mut taps = Vec::new();
    for row in 0..ROWS {
        for &layer in &drafter.config.target_layers {
            taps.extend_from_slice(rows.hidden_row(layer as usize - 1, row));
        }
    }
    let row_of = |token: u32| {
        let mut row = vec![0f32; WIDTH];
        w.token_embd.decode_row(token as usize, &mut row);
        row
    };
    let plain_head = |h: &[f32]| dflash::reference::product(w.head(), h);
    let reference = dflash::Reference::new(drafter.config.clone(), drafter.weights().unwrap());
    let mut cells = dflash::Cells::default();
    reference.inject(&mut cells, &taps, &(0..position).collect::<Vec<u32>>());
    let embeddings = (&*row_of(newest), &*row_of(drafter.config.mask_token));
    let want = reference.pass(&cells, 0, position, newest, embeddings, &plain_head, None);
    let chain: Vec<u32> = want.chain().iter().map(|(token, _)| *token).collect();

    let shape = c.shape();
    let options = Options {
        window_rows: 8,
        dflash: Some(drafter.clone()),
        mtp: false,
        ..pipeline_options(CacheFormat::F16)
    };
    let placement = Placement::single(&shape).with_head_view(&shape, None, false).unwrap();
    let tensors = Architecture::tensors(&gguf, &c).unwrap();
    let mut harness = Harness::<D::Gpu, Architecture>::open_placed(
        device, &shape, &tensors, &placement, &options, 1, 256,
    )
    .unwrap();
    let step = [Segment { row0: 0, n_rows: position, slot: 0, pos0: 0, direct: true }];
    harness.step(&step, &tokens, &[]).unwrap();
    let drafts = harness.dflash_draft(position, newest).unwrap();

    let part = harness.part().dflash().unwrap();
    let (scratch, lattice, ..) = part.lattice();
    let read = |at: u64, count: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; count * 4];
        scratch.read(at, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    let (n, k) = (drafter.config.drafts(), drafter.config.top_k);
    let best = read(part.selection_vals(), n * k);
    let scores = read(lattice, n * (k + k * k));
    let logits_off = rel_rms(&best, &want.unary.concat());
    // The first position's scores: a row, behind the position's tokens.
    let scores_off = rel_rms(&scores[k..2 * k], &want.scores[0][0]);
    eprintln!(
        "RES Muse drafter on {name}: best logits within {logits_off:.2e} of the head's, scores \
         within {scores_off:.2e}; drafts {drafts:?}, reference {chain:?}"
    );
    assert!(logits_off < 5e-2, "{name}: {best:?} against {:?}", want.unary);
    assert!(scores_off < 5e-2, "{name}: {scores:?} against {:?}", want.scores[0]);
    assert_eq!(drafts, chain, "{name}");
}
