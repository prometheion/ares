//! The feed-forward halves of Mistral 5 Nano (`nemochonk`) as the pipeline describes them: the
//! router with its bias, the narrow experts of two matrices, the shared expert and the dense parts,
//! computed by the reference that reads the description (`ares_model::pipeline::reference`) from the
//! inputs the architecture's own reference gives each layer. That one is held to llama.cpp
//! (`nemochonk.rs`), and the pipeline is held to the reference of the description
//! (`mixture_pipeline.rs`).
//!
//! The made-up model needs no file; `ARES_TEST_MISTRAL5_NANO` names the first part of the real one.

use std::path::{Path, PathBuf};

use ares_gguf::Gguf;
use ares_model::nemochonk::synthetic::{Holds, Synthetic, Types};
use ares_model::nemochonk::{Config, LogitRows, Recorder, Reference, SequenceState, Weights};
use ares_model::pipeline::reference::feed_forward;
use ares_model::pipeline::shape::FeedForward;

/// Compares every feed-forward half of the model in `path` over `tokens`; returns how many layers
/// have experts, a dense part, and nothing.
fn compare(path: &Path, tokens: &[u32]) -> [usize; 3] {
    let gguf = Gguf::open(path).expect("the file opens");
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let mut seen = Recorder::default();
    let state = SequenceState::new(&config);
    Reference::new(&config, &weights)
        .window_observed(&state, tokens, LogitRows::Last, &mut seen)
        .expect("a window");
    let n = tokens.len();
    let mut kinds = [0; 3];
    for (layer, w) in weights.layers.iter().enumerate() {
        let (ff, tensors) = (config.feed_forward(layer), w.feed_forward());
        let input = seen.tensor_of(Some(layer), "ffn_in");
        let routed = seen.tensor_of(Some(layer), "moe_in");
        let kind = match &ff {
            FeedForward::Experts(_) => 0,
            FeedForward::Dense { .. } => 1,
            FeedForward::None => 2,
        };
        kinds[kind] += 1;
        let Some(input) = input else {
            assert_eq!(ff, FeedForward::None, "layer {layer}");
            continue;
        };
        let got = feed_forward(&ff, &tensors, input, routed.unwrap_or(input), n, config.rms_eps);
        let want = seen.tensor_of(Some(layer), "ffn_out").expect("the half has an output");
        let square = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>();
        let off = square(&mut got.out.iter().zip(want).map(|(g, w)| f64::from(g - w)));
        let off = (off / square(&mut want.iter().map(|v| f64::from(*v)))).sqrt();
        assert!(off < 1e-5, "layer {layer}: the output is {off:.1e} from the architecture's");
        for (row, picks) in got.picks.iter().enumerate() {
            let (ids, weights) = &seen.routing[&(layer, row)];
            assert_eq!(picks.iter().map(|pick| pick.0).collect::<Vec<_>>(), *ids, "layer {layer}");
            for ((_, got), want) in picks.iter().zip(weights) {
                assert!((got - want).abs() < 1e-5, "layer {layer}, row {row}: {got} for {want}");
            }
        }
    }
    kinds
}

#[test]
fn the_parts_of_the_tiny_model_are_the_pipelines() {
    for (name, types) in [("floats", None), ("shipped", Some(Types::Shipped))] {
        let mut model = Synthetic::tiny(1);
        if let Some(types) = types {
            model = model.types(types);
        }
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("parts-{name}.gguf"));
        std::fs::write(&path, model.bytes(Holds::Model)).expect("the test directory is writable");
        let kinds = compare(&path, &model.shape.tokens(24, 3));
        assert!(kinds.iter().all(|layers| *layers > 0), "every kind of layer: {kinds:?}");
    }
}

#[test]
fn the_parts_of_mistral_5_nano_are_the_pipelines() {
    let Some(path) = std::env::var_os("ARES_TEST_MISTRAL5_NANO") else {
        eprintln!("skipped: set ARES_TEST_MISTRAL5_NANO to the first part of the model file");
        return;
    };
    assert_eq!(compare(Path::new(&path), &[1, 4531, 1294, 1032]), [28, 4, 8]);
}
