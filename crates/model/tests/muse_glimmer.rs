//! The configuration, the weight table and the CPU reference of `muse-glimmer` on a small
//! made-up model. On devices the dense pipeline's suite runs it (`tests/dense_pipeline.rs`).

use ares_gguf::Gguf;
use ares_model::muse_glimmer::synthetic::Shape;
use ares_model::muse_glimmer::{Config, LogitRows, Reference, SequenceState, Weights};

use common::TempDir;

mod common;

fn with_model<R>(model: &Shape, run: impl FnOnce(&Config, &Weights<'_>) -> R) -> R {
    let dir = TempDir::new("model");
    let gguf = Gguf::open(dir.file("model.gguf", &model.bytes())).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    run(&config, &weights)
}

#[test]
fn the_configuration_and_shape_carry_the_sliding_pattern_and_rope() {
    let sliding = [true, true, false, true];
    with_model(&Shape::small(&sliding, 4), |c, w| {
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
impl ShapeExt for ares_model::pipeline::Shape {
    fn logit_plus(&self) -> (Option<f32>, Option<f32>) {
        (self.logit_scale, self.logit_softcap)
    }
}

#[test]
fn the_reference_window_masks_stay_within_their_window() {
    for sliding in [[true, true, true, true], [true, true, false, true]] {
        with_model(&Shape::small(&sliding, 4), |c, w| {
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
    with_model(&Shape::small(&[true, true, false, true], 4), |c, w| {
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

/// A model with sliding-window layers verifies chains only: the rows of a draft tree would read
/// their window over the cells of other rows, and a ring has no commit for the cells of an
/// accepted path (`Shape::draft_trees`). Its plan keeps no memory for trees, whatever
/// the options ask for, where a model that verifies trees keeps the K/V rows of the commit.
#[test]
fn a_glimmer_plan_keeps_no_tree_memory() {
    use ares_model::dense::{Estimate, Options, Spread};

    let dir = TempDir::new("trees");
    let bytes = Shape::small(&[true, true, false, true], 4).bytes();
    let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
    let estimate = Estimate::new(&gguf).unwrap();
    assert!(!estimate.shape().draft_trees());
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
    use ares_cuda::{CacheFormat, Segment};
    use ares_gpu::DeviceBuffer as _;
    use ares_model::dense::{Harness, Options, Placement};
    use ares_model::dflash;
    use ares_model::pipeline::Tensors;

    const ROWS: usize = 100;
    const WIDTH: usize = 256;
    let name = <D::Gpu as ares_gpu::Gpu>::NAME;
    let vocab = common::dflash::VOCAB as usize;
    let dir = TempDir::new("raw-logits");
    let bytes = Shape {
        n_embd: WIDTH,
        n_ff: 256,
        n_vocab: vocab,
        n_ctx: 256,
        cap: 0.5,
        varied_norms: true,
        ..Shape::small(&[true, true, false, true], 64)
    }
    .bytes();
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
        kv: (CacheFormat::F16, CacheFormat::F16),
        max_rows: 128,
        logit_rows: 16,
        window_rows: 8,
        dflash: Some(drafter.clone()),
        mtp: false,
        ..Options::default()
    };
    let placement = Placement::single(&shape).with_head_view(&shape, None, false).unwrap();
    let tensors = Tensors::from(Weights::load(&gguf, &c).unwrap());
    let mut harness =
        Harness::<D::Gpu>::open_placed(device, &shape, &tensors, &placement, &options, 1, 256)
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

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += (f64::from(*g) - f64::from(*w)).powi(2);
        norm += f64::from(*w).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt()
}
