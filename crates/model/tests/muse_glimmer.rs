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
impl ShapeExt for ares_model::dense::Shape {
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
/// accepted path (`DenseArchitecture::DRAFT_TREES`). Its plan keeps no memory for trees, whatever
/// the options ask for, where a model that verifies trees keeps the K/V rows of the commit.
#[test]
fn a_glimmer_plan_keeps_no_tree_memory() {
    use ares_model::dense::{DenseArchitecture, Estimate, Options, Spread};
    use ares_model::muse_glimmer::Architecture;

    const { assert!(!Architecture::DRAFT_TREES) };
    const { assert!(ares_model::qwen35::Architecture::DRAFT_TREES) };
    let dir = TempDir::new("trees");
    let bytes = Shape::small(&[true, true, false, true], 4).bytes();
    let gguf = Gguf::open(dir.file("model.gguf", &bytes)).unwrap();
    let estimate = Estimate::<Architecture>::new(&gguf).unwrap();
    let plan = |trees: bool| {
        let options = Options { window_rows: 16, logit_rows: 16, trees, ..Options::default() };
        estimate.footprint_of(&Spread::Single, &options, 2, &[46]).unwrap()
    };
    assert_eq!(plan(true), plan(false));
}
