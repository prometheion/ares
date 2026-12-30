//! The `nemochonk` reference (Mistral 5 Nano) on a small made-up model: no model
//! file is needed.
//!
//! The model is `ares_model::nemochonk::synthetic` ("The tiny model" in
//! `docs/dev/studies/mistral-5-nano.md`). What is tested here: what a file must
//! hold; the reference against itself (a row has the same bits alone, in a
//! window and after a commit; rejected rows leave no trace); and the reference
//! against what llama.cpp computed for the same file
//! (`tests/golden/nemochonk-tiny.txt`, `tools/q4capture/README.md`, section 7).
//! The real model is in `nemochonk_real.rs`.

use std::path::PathBuf;

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::files::FileError;
use ares_model::nemochonk::reference::{L2_EPS, pieces};
use ares_model::nemochonk::synthetic::{
    FAVOURED, FORGETFUL, Faint, Holds, Shape, Synthetic, Types,
};
use ares_model::nemochonk::weights::{FeedForwardWeights, Mixer};
use ares_model::nemochonk::{
    Config, Error, FeedForward, LogitRows, MtpState, MtpWeights, Recorder, Reference,
    SequenceState, Weights,
};

/// Writes `bytes` as a model file of its own and opens it.
fn open(name: &str, bytes: &[u8]) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("nemochonk-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Where `what` stands in the file for the first time.
fn find(bytes: &[u8], what: &[u8]) -> usize {
    bytes.windows(what.len()).position(|w| w == what).expect("the file has it")
}

/// The file with the bytes from `skip` on of the value of the key `nemochonk.<key>`
/// overwritten.
fn with_bytes(mut bytes: Vec<u8>, key: &str, skip: usize, value: &[u8]) -> Vec<u8> {
    let key = format!("nemochonk.{key}");
    // The name, four bytes of type, the value.
    let at = find(&bytes, key.as_bytes()) + key.len() + 4 + skip;
    bytes[at..at + value.len()].copy_from_slice(value);
    bytes
}

/// The file with the value of a key overwritten: `value` is as long as the value was.
fn with_value(bytes: Vec<u8>, key: &str, value: &[u8]) -> Vec<u8> {
    with_bytes(bytes, key, 0, value)
}

/// The file with entry `block` of an array of `u32` overwritten.
fn with_entry(bytes: Vec<u8>, key: &str, block: usize, value: u32) -> Vec<u8> {
    // An array: four bytes of its elements' type, eight of its length, the elements.
    with_bytes(bytes, key, 12 + 4 * block, &value.to_le_bytes())
}

#[test]
fn the_tiny_model_loads_as_described() {
    let model = Synthetic::tiny(1);
    let gguf = open("loads", &model.bytes(Holds::ModelAndBlock));
    let config = Config::from_gguf(&gguf).expect("config");
    let s = &model.shape;
    assert_eq!((config.n_layer(), config.wide(), config.n_vocab), (7, 768, 512));
    let attention: Vec<bool> = (0..7).map(|layer| config.is_attention(layer)).collect();
    assert_eq!(attention, [false, false, true, false, false, true, false]);
    let second: Vec<char> = config
        .layers
        .iter()
        .map(|layer| match layer.ffn {
            FeedForward::None => ' ',
            FeedForward::Dense { .. } => '-',
            FeedForward::Experts(_) => 'E',
        })
        .collect();
    assert_eq!(second, ['-', ' ', 'E', 'E', ' ', 'E', '-']);
    let ares_model::nemochonk::Mixer::Delta(delta) = &config.layers[0].mixer else {
        panic!("layer 0 is recurrent")
    };
    assert_eq!((delta.updates, delta.key_dim, delta.value_dim), (3, 128, 64));
    assert_eq!(delta.conv_dim(), 1408);
    let ares_model::nemochonk::Mixer::Attention(a) = &config.layers[2].mixer else {
        panic!("layer 2 is an attention layer")
    };
    assert_eq!((a.indexer.top_k, a.indexer.n_head), (s.top_k, s.indexer_heads));
    // The layer norms of the indexer and the RMS norms have epsilons of their own.
    assert_eq!((a.indexer.eps, config.rms_eps), (1e-6, 1e-5));

    let weights = Weights::load(&gguf, &config).expect("weights");
    assert_eq!(weights.layers.len(), 7);
    let block = MtpWeights::load(&gguf, &config).expect("the MTP block");
    assert_eq!((block.input.cols(), block.input.rows()), (512, 256));
    assert!(!MtpWeights::is_block_file(&gguf));
    let values: u64 =
        gguf.tensors().iter().map(|t| t.dims.as_slice().iter().product::<u64>()).sum();
    assert!((6_000_000..10_000_000).contains(&values), "{values} values");
}

/// What the pipelines read of a file: the shape with the kinds of the architecture, which the mixture
/// runs, and tensors that agree with it. What does not agree is refused by its layer.
#[test]
fn the_description_of_the_tiny_model_is_one_the_mixture_runs() {
    use ares_model::pipeline::shape::StreamMix;
    use ares_model::pipeline::{
        LayerStreams, MixerTensors, Projection, StreamMixerTensors, Tensors,
    };
    let model = Synthetic { types: Types::Mixed, shape: Shape::kernels(), seed: 2 };
    let gguf = open("described", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&gguf).expect("config");
    let shape = config.shape();
    assert_eq!(shape.check_mixture(), Ok(()));
    let r = &shape.recurrent;
    assert_eq!((r.updates, r.head_k_dim, r.head_v_dim), (3, 128, 64));
    assert_eq!((r.key_eps, shape.rms_eps, r.norm.in_front), (L2_EPS, 1e-5, true));
    assert_eq!((shape.stream_mix, shape.experts().early), (StreamMix::Fixed, true));
    assert_eq!(r.conv_dim(), 4 * 128 * 4 + 3 * 4 * 64);
    let tensors: Tensors<'_> = Weights::load(&gguf, &config).expect("weights").into();
    tensors.check_feed_forward(&shape).expect("the feed-forward parts are the shape's");
    tensors.check_mixers(&shape).expect("the mixers are the shape's");
    let MixerTensors::Recurrent(first) = &tensors.layers[0].mixer else { panic!("recurrent") };
    let types: Vec<GgmlType> = first.qkv.matrices().map(|m| m.ty()).collect();
    assert_eq!(types, [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_0]);

    // The read in front of the mixer that nobody takes, or that the experts miss.
    let refused = |change: &dyn Fn(&mut Tensors<'_>)| {
        let mut tensors = tensors.clone();
        change(&mut tensors);
        let checked =
            tensors.check_feed_forward(&shape).and_then(|()| tensors.check_mixers(&shape));
        checked.expect_err("the tensors are not the shape's")
    };
    fn streams<'g>(t: &Tensors<'g>, layer: usize) -> LayerStreams<'g> {
        t.layers[layer].streams.clone().expect("a layer reads the streams")
    }
    let routed = refused(&|t| {
        let mut own = streams(t, 2);
        own.routed = None;
        t.layers[2].streams = Some(own);
    });
    assert!(routed.contains("layer 2") && routed.contains("in front of the layer's mixer"));
    // A half that writes nothing back, and the head's that would.
    let silent = refused(&|t| {
        let mut own = streams(t, 1);
        let StreamMixerTensors::Fixed(mixer) = &mut own.mixer else { panic!("constants") };
        mixer.write.clear();
        t.layers[1].streams = Some(own);
    });
    assert!(silent.contains("layer 1") && silent.contains("stream mixers"), "{silent}");
    let head = refused(&|t| t.head_mixer = Some(streams(t, 0).mixer));
    assert!(head.contains("the head's"), "{head}");
    // Keys and values in each other's place.
    let swapped = refused(&|t| {
        let MixerTensors::Recurrent(r) = &mut t.layers[0].mixer else { panic!("recurrent") };
        if let Projection::Apart(parts) = &mut r.qkv {
            parts.swap(1, 2);
        }
    });
    assert!(swapped.contains("layer 0, recurrent block"), "{swapped}");
    // Mixers of another kind, a layer without its streams, no head mixer, one layer too few.
    let wrong_kind = refused(&|t| {
        let (a, b) = t.layers.split_at_mut(2);
        std::mem::swap(&mut a[1].mixer, &mut b[0].mixer);
    });
    assert!(wrong_kind.contains("layer 1") && wrong_kind.contains("kind"), "{wrong_kind}");
    let missing_streams = refused(&|t| t.layers[1].streams = None);
    assert!(
        missing_streams.contains("layer 1") && missing_streams.contains("streams"),
        "{missing_streams}"
    );
    let missing_head = refused(&|t| t.head_mixer = None);
    assert!(missing_head.contains("head"), "{missing_head}");
    let fewer = refused(&|t| {
        t.layers.pop();
    });
    assert!(fewer.contains("layers"), "{fewer}");
}

#[test]
fn a_block_in_a_file_of_its_own_is_the_block_in_the_model() {
    let model = Synthetic::tiny(1);
    let both = open("block-in", &model.bytes(Holds::ModelAndBlock));
    let alone = open("block-alone", &model.bytes(Holds::Block));
    let plain = open("block-none", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&plain).expect("config");
    assert!(config.block.is_none());
    let weights = Weights::load(&plain, &config).expect("weights");

    let own = MtpWeights::load(&alone, &config).expect("the block alone");
    let inside = MtpWeights::load(&both, &config).expect("the block in the model");
    assert!(MtpWeights::is_block_file(&alone) && !MtpWeights::is_block_file(&plain));
    let reference = Reference::new(&config, &weights);
    let y = vec![0.25f32; config.n_embd];
    let logits = |head| {
        let window = reference.draft_window(head, &MtpState::new(), &y, &[7], LogitRows::All);
        bits(&window.expect("a row").logits)
    };
    assert_eq!(logits(&own), logits(&inside));

    // Each is refused where the other was asked for, and a block of another model.
    let e = MtpWeights::load(&plain, &config).unwrap_err();
    assert!(matches!(e, Error::NoBlock), "{e}");
    let described = Config::from_gguf(&alone).expect("the block's file describes the model");
    let e = Weights::load(&alone, &described).unwrap_err();
    assert!(matches!(e, Error::BlockAlone { layer: 7 }), "{e}");
    let mut other = config.clone();
    other.layers.pop();
    let e = MtpWeights::load(&alone, &other).unwrap_err();
    assert!(e.to_string().contains("of another model") && e.to_string().contains("layers"), "{e}");
}

/// What the pipelines read of the block: a layer of the model's kind on a plain residual, from the
/// model's file or from one of its own, which need not have the embedding and the head again. A
/// copy of them of another shape is refused by its name.
#[test]
fn the_block_is_a_layer_of_the_models_kind_on_a_plain_residual() {
    use ares_model::architectures;
    use ares_model::pipeline::{BlockResidual, DraftBlock, FeedForwardTensors, StreamMixerTensors};
    let model = Synthetic { types: Types::Shipped, shape: Shape::kernels(), seed: 2 };
    let plain = open("block-of-plain", &model.bytes(Holds::Model));
    let both = open("block-of-both", &model.bytes(Holds::ModelAndBlock));
    let alone = open("block-of-alone", &model.bytes(Holds::Block));
    let architecture = architectures::of(&plain).unwrap();
    assert!(architectures::carries_block(&both));
    assert!(!architectures::carries_block(&plain) && !architectures::carries_block(&alone));
    let described = (architecture.shape)(&plain).unwrap();
    let mut inputs = Vec::new();
    for file in [&both, &alone] {
        let DraftBlock::Streams(block) = architecture.block_of(file, &plain).unwrap() else {
            panic!("a layer of the model's kind");
        };
        assert_eq!(block.residual, BlockResidual::Plain);
        let experts = block.layer.ffn.experts();
        let shape = described.draft_block(
            ares_model::pipeline::shape::FeedForward::Experts(
                experts.numbers(&described.experts()),
            ),
            block.residual,
        );
        assert_eq!((shape.n_layer(), shape.wide()), (1, described.n_embd));
        assert_eq!(shape.experts(), described.experts());
        assert!(matches!(block.layer.ffn, FeedForwardTensors::Experts(_)));
        // Every half reads the residual whole and adds to it.
        let streams = block.layer.streams.as_ref().unwrap();
        for mixer in [&streams.mixer, streams.ffn.as_ref().unwrap()] {
            let StreamMixerTensors::Fixed(mixer) = mixer else { panic!("constants") };
            assert_eq!([&mixer.read.read, &mixer.keep, &mixer.write], [&vec![1.0]; 3]);
        }
        // The two halves of one matrix: the embedding's columns come first.
        let n = described.n_embd;
        let (e, h) = (&block.inbound.fc_embedding, &block.inbound.fc_hidden);
        assert_eq!((&e.columns, &h.columns), (&(0..n), &(n..2 * n)));
        inputs.push(e.matrix.bytes().to_vec());
    }
    assert_eq!(inputs[0], inputs[1]);
    // The experts are no weights of the device for good, and the second copies are none of the
    // block.
    let of_block = |name: &str| name.starts_with("blk.8.") && !name.contains("_exps");
    let own = |file: &Gguf| -> u64 {
        file.tensors().iter().filter(|t| of_block(&t.name)).map(|t| t.size).sum()
    };
    assert_eq!(architectures::block_bytes_but_experts(&alone), own(&alone));
    assert_eq!(architectures::block_bytes_but_experts(&both), own(&both));

    let larger = Shape { n_vocab: 672, ..Shape::kernels() };
    let other = Synthetic { shape: larger, ..model }.bytes(Holds::Block);
    let other = open("block-of-other", &other);
    let refused = architecture.block_of(&other, &plain).unwrap_err().to_string();
    assert!(refused.contains("another model") && refused.contains("vocabulary"), "{refused}");
}

#[test]
fn a_value_the_implementation_does_not_compute_is_refused_by_its_key() {
    let bytes = Synthetic::tiny(1).bytes(Holds::Model);
    let refused = |name: &str, bytes: &[u8]| Config::from_gguf(&open(name, bytes)).unwrap_err();
    let one = |v: u32| v.to_le_bytes();
    // (key, its value, a word of the message). The first two are values of the larger sister.
    let logit = [&5u64.to_le_bytes()[..], b"logit"].concat();
    let cases: [(&str, &[u8], &str); 9] = [
        ("router_bias_space", &logit, "logit"),
        ("expert_gating_func", &one(1), "sigmoid"),
        ("expert_weights_norm", &[0], "normalized"),
        ("expert_shared_count", &one(2), "one shared expert"),
        ("block_count", &one(5000), "4096"),
        ("ssm.state_size", &one(u32::MAX), "1048576"),
        ("hyper_connection.count", &one(0), "at least 1"),
        ("vocab_size", &one(500), "512 rows"),
        ("block_count", &one(6), "7 entries for 6 blocks"),
    ];
    for (i, (key, value, why)) in cases.into_iter().enumerate() {
        let e = refused(&format!("value-{i}"), &with_value(bytes.clone(), key, value));
        let Error::File(FileError::BadKey { key: named, .. }) = &e else { panic!("{key}: {e}") };
        assert!(named.starts_with("nemochonk."), "{named}");
        assert!(named.ends_with(key) || why.contains("entries"), "{key}: {named}");
        assert!(e.to_string().contains(why), "{key}: {e}");
    }
    for (i, (key, value, why)) in [
        ("ssm.time_step_rank", 4u32, "ssm.group_count"),
        ("attention.value_length", 128, "value_length"),
        ("expert_used_count", 17, "expert_count"),
        ("ssm.inner_size", 129, "not a multiple of 2 heads"),
    ]
    .into_iter()
    .enumerate()
    {
        let e = refused(&format!("sizes-{i}"), &with_value(bytes.clone(), key, &one(value)));
        assert!(matches!(&e, Error::Inconsistent { what } if what.contains(why)), "{key}: {e}");
    }

    // Blocks of no kind the implementation knows.
    let several = with_entry(bytes.clone(), "attention.head_count_kv", 2, 2);
    let e = refused("kv-heads", &several);
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, problem })
            if key.ends_with("head_count_kv") && problem.contains("is 2 in block 2")),
        "{e}"
    );
    let both = with_entry(bytes.clone(), "feed_forward_length", 2, 256);
    let e = refused("dense-and-experts", &both);
    assert!(
        matches!(&e, Error::Inconsistent { what } if what == "block 2 has a dense part and experts"),
        "{e}"
    );
    // An MTP block that is recurrent, one without experts, and two of them.
    let with_block = Synthetic::tiny(1).bytes(Holds::ModelAndBlock);
    for (i, key) in
        ["attention.head_count_kv", "expert_feed_forward_length"].into_iter().enumerate()
    {
        let e = refused(&format!("block-{i}"), &with_entry(with_block.clone(), key, 7, 0));
        assert!(
            matches!(&e, Error::Inconsistent { what } if what.contains("the MTP block must be")),
            "{key}: {e}"
        );
    }
    let e = refused("blocks-two", &with_value(with_block, "nextn_predict_layers", &one(2)));
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, problem })
            if key.ends_with("nextn_predict_layers") && problem.contains("is 2")),
        "{e}"
    );

    // A key nobody knows, as the sister's floor under the decay.
    let more = Synthetic::tiny(1).file(Holds::Model).f32("nemochonk.ssm.decay_min", -5.0).build();
    let e = refused("unknown", &more);
    assert!(
        matches!(&e, Error::File(FileError::UnknownKey { key, .. }) if key.ends_with("decay_min")),
        "{e}"
    );
    // A key that is not there.
    let mut less = bytes.clone();
    let at = find(&less, b"nemochonk.moe_latent_size");
    less[at] = b'x';
    let e = refused("missing", &less);
    assert!(
        matches!(&e, Error::File(FileError::MissingKey { key }) if key.ends_with("moe_latent_size")),
        "{e}"
    );
    // Another architecture.
    let mut other = bytes;
    let at = find(&other, b"nemochonk");
    other[at] = b'x';
    let e = refused("other", &other);
    assert!(matches!(&e, Error::File(FileError::Architecture { .. })), "{e}");
}

#[test]
fn a_tensor_that_is_missing_too_many_or_mixes_the_streams_is_refused_by_name() {
    let model = Synthetic::tiny(1);
    let load = |name: &str, bytes: &[u8]| {
        let gguf = open(name, bytes);
        let config = Config::from_gguf(&gguf).expect("config");
        Weights::load(&gguf, &config).map(|_| ()).unwrap_err()
    };
    let bytes = model.bytes(Holds::Model);

    let mut missing = bytes.clone();
    let at = find(&missing, b"blk.3.hc_moe_read.weight");
    missing[at] = b'x';
    let e = load("tensor-missing", &missing);
    assert!(
        matches!(&e, Error::File(FileError::MissingTensor { name }) if name == "blk.3.hc_moe_read.weight"),
        "{e}"
    );

    // A layer that is a mixer alone has no norm for a second half.
    let more = model.file(Holds::Model).tensor_f32("blk.1.ffn_norm.weight", &[256], &[1.0; 256]);
    let e = load("tensor-more", &more.build());
    assert!(
        matches!(&e, Error::File(FileError::UnexpectedTensor { name, .. }) if name == "blk.1.ffn_norm.weight"),
        "{e}"
    );

    // A value beside the diagonal of what the streams keep.
    let gguf = open("tensor-diagonal", &bytes);
    let info = gguf.tensor("blk.2.hc_ffn_mix.weight").expect("the matrix");
    let at = info.offset as usize + 4;
    let mut mixed = bytes.clone();
    assert_eq!(mixed[at..at + 4], [0; 4]);
    mixed[at..at + 4].copy_from_slice(&0.5f32.to_le_bytes());
    let e = load("tensor-mixed", &mixed);
    assert!(
        matches!(&e, Error::MixedStreams { name, value } if name == "blk.2.hc_ffn_mix.weight" && *value == 0.5),
        "{e}"
    );
}

/// The cases the study's list of mistakes asks for are in the tiny model, and the tokens of
/// the fixture meet them.
#[test]
fn the_tiny_model_has_the_cases_it_was_made_for() {
    let model = Synthetic::tiny(1);
    let gguf = open("cases", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let tokens = model.shape.tokens(48, 1);
    let mut seen = Recorder::default();
    reference
        .window_observed(&SequenceState::new(&config), &tokens, LogitRows::None, &mut seen)
        .expect("window");

    // The clamp binds: in front of the activation of a dense part, of a shared and of a
    // routed expert many values are past 8, where it takes more than 7 % away.
    let FeedForwardWeights::Dense(dense) = &weights.layers[0].second.as_ref().expect("-").ffn
    else {
        panic!("layer 0 has a dense part")
    };
    let FeedForwardWeights::Experts { moe, .. } =
        &weights.layers[2].second.as_ref().expect("E").ffn
    else {
        panic!("layer 2 has experts")
    };
    let matmul = ares_model::reference::matmul;
    let read = |layer, name| &seen.tensor_of(Some(layer), name).expect("seen")[..config.n_embd];
    let latent = matmul(1, &moe.latent_down, read(2, "moe_in"), 1);
    let expert = moe.up.expert(FAVOURED);
    for (what, up, x) in [
        ("dense", &dense.up, read(0, "ffn_in")),
        ("shared", &moe.shared.up, read(2, "ffn_in")),
        ("routed", &expert, &latent[..]),
    ] {
        let y = matmul(1, up, x, 1);
        let bent = y.iter().filter(|&&y| y > 8.0).count();
        assert!(bent * 10 > y.len(), "{what}: {bent} of {} values", y.len());
    }

    // The bias of 1: every row picks the expert, and its weight is the share its sigmoid has
    // without the bias. With the bias in the weights it would be another one in every row.
    let early = seen.tensor_of(Some(2), "moe_in").expect("seen");
    let logits = matmul(1, &moe.router, early, tokens.len());
    for (row, logits) in logits.chunks_exact(model.shape.n_expert).enumerate() {
        let (ids, picked) = &seen.routing[&(2, row)];
        let place = ids.iter().position(|&id| id == FAVOURED as u32).expect("the favoured one");
        let share = |bias: &dyn Fn(usize) -> f64| {
            let score =
                |id: u32| 1.0 / (1.0 + (-f64::from(logits[id as usize])).exp()) + bias(id as usize);
            3.16 * score(ids[place]) / ids.iter().map(|&id| score(id)).sum::<f64>()
        };
        let (plain, biased) = (share(&|_| 0.0), share(&|id| f64::from(moe.bias[id])));
        let own = f64::from(picked[place]);
        assert!((own - plain).abs() < 1e-6, "row {row}: {own} is not {plain}");
        assert!((own - biased).abs() > 1e-2, "row {row}: {own} shows no bias");
    }

    // Rows past the budget pick cells of negative scores, and no row's limit lies among equal
    // scores, whose order llama.cpp leaves open.
    let top_k = model.shape.top_k;
    let mut negative = 0;
    for layer in [2, 5] {
        for row in top_k..tokens.len() {
            let (cells, scores) = &seen.selection[&(layer, row)];
            assert_eq!((cells.len(), scores.len()), (top_k, row + 1));
            negative += usize::from(cells.iter().any(|&cell| scores[cell as usize] < 0.0));
            let mut order = scores.clone();
            order.sort_by(|a, b| b.total_cmp(a));
            let lead = order[top_k - 1] - order[top_k];
            assert!(lead > 1e-5, "layer {layer}, row {row}: a lead of {lead}");
        }
    }
    assert!(negative >= 16, "{negative} of 32 rows pick a cell of a negative score");

    let Mixer::Delta(delta) = &weights.layers[1].mixer else { panic!("layer 1 is recurrent") };
    assert_eq!(delta.a[1], FORGETFUL);
}

/// Each epsilon of the architecture is added somewhere to a square that is about as small: a
/// kernel with another epsilon gives other numbers for this model.
#[test]
fn every_epsilon_decides_something_in_the_tiny_model() {
    let model = Synthetic::tiny(1);
    assert_eq!(model.shape.faint(), Faint { delta: Some(4), routed: Some(3), indexer: Some(5) });
    let gguf = open("epsilons", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let tokens = model.shape.tokens(48, 1);
    let (n, wide) = (tokens.len(), config.n_embd);
    let mut seen = Recorder::default();
    reference
        .window_observed(&SequenceState::new(&config), &tokens, LogitRows::None, &mut seen)
        .expect("window");
    let matmul = ares_model::reference::matmul;
    let near = |what: &str, eps: f32, squares: Vec<f64>| {
        // Half of the rows at least, so that no odd row decides.
        let mut squares = squares;
        squares.sort_by(f64::total_cmp);
        let ratio = squares[squares.len() / 2] / f64::from(eps);
        assert!((0.1..10.0).contains(&ratio), "{what}: {ratio} times the epsilon");
    };
    let mean_square =
        |x: &[f32]| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
    let variance = |x: &[f32]| {
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
        mean_square(x) - mean * mean
    };

    // The read of layer 0: three times the embedding, each with its weight.
    let read: f64 = weights.layers[0].streams.read.iter().map(|&w| f64::from(w)).sum();
    let embedding = seen.tensor_of(None, "embedding").expect("seen");
    let squares = embedding.chunks_exact(wide).map(|x| mean_square(x) * read * read).collect();
    near("the read of layer 0", config.rms_eps, squares);

    // A query head and a key head of a recurrent layer, behind the convolution.
    let Mixer::Delta(delta) = &weights.layers[4].mixer else { panic!("layer 4 is recurrent") };
    let x = seen.tensor_of(Some(4), "attn_in").expect("seen");
    let (heads, width) = (model.shape.delta_heads, model.shape.state_size);
    for (what, matrix, first, head) in
        [("a query", &delta.q, 0, 0), ("a key", &delta.k, heads * width, heads - 1)]
    {
        let raw = matmul(1, matrix, x, n);
        let channels = matrix.rows();
        let (taps, start) = (&delta.conv[first * 4..][..channels * 4], vec![0.0; channels * 3]);
        let mixed = ares_model::reference::conv_silu(taps, 3, &start, &raw, channels, n);
        let squares = mixed
            .chunks_exact(channels)
            .map(|row| mean_square(&row[head * width..][..width]) * width as f64)
            .collect();
        near(what, L2_EPS, squares);
    }

    // The indexer's two norms.
    let Mixer::Attention(attention) = &weights.layers[5].mixer else { panic!("attention") };
    let x = seen.tensor_of(Some(5), "attn_in").expect("seen");
    let keys = matmul(1, &attention.indexer_k, x, n);
    near("the indexer's query", 1e-6, x.chunks_exact(wide).map(variance).collect());
    let keys = keys.chunks_exact(model.shape.indexer_dim).map(variance).collect();
    near("the indexer's key", 1e-6, keys);

    // The sum of the routed experts, as the experts' own matrices give it.
    let FeedForwardWeights::Experts { moe, .. } =
        &weights.layers[3].second.as_ref().expect("E").ffn
    else {
        panic!("layer 3 has experts")
    };
    let latent = matmul(1, &moe.latent_down, seen.tensor_of(Some(3), "moe_in").expect("seen"), n);
    let sums = latent.chunks_exact(model.shape.latent).enumerate().map(|(row, x)| {
        let (ids, picked) = &seen.routing[&(3, row)];
        let mut sum = vec![0.0f32; model.shape.latent];
        for (&id, &weight) in ids.iter().zip(picked) {
            let mut inner = matmul(1, &moe.up.expert(id as usize), x, 1);
            pieces::clamped_relu2(&mut inner, config.clamp);
            let out = matmul(1, &moe.down.expert(id as usize), &inner, 1);
            sum.iter_mut().zip(out).for_each(|(sum, out)| *sum += weight * out);
        }
        mean_square(&sum)
    });
    near("the routed experts", config.rms_eps, sums.collect());
}

#[test]
fn a_row_has_the_same_bits_alone_in_a_window_and_after_a_commit() {
    let model = Synthetic::tiny(3);
    let gguf = open("bits", &model.bytes(Holds::ModelAndBlock));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&gguf, &config).expect("the MTP block");
    let reference = Reference::new(&config, &weights);
    let tokens = model.shape.tokens(40, 5);
    let n = tokens.len();

    let mut whole_state = SequenceState::new(&config);
    let whole = reference.window(&whole_state, &tokens, LogitRows::All).expect("window");
    reference.commit(&mut whole_state, &whole, n).expect("commit");
    // The number of threads changes nothing.
    let few = Reference::new(&config, &weights).threads(1).keep_residual(false);
    let again =
        few.window(&SequenceState::new(&config), &tokens[..5], LogitRows::All).expect("window");
    assert_eq!(bits(&again.logits), bits(&whole.logits[..again.logits.len()]));
    assert!(again.residual.is_empty());

    // The MTP block over the same cells, whole.
    let y = &whole.final_mix;
    let next: Vec<u32> = tokens[1..].iter().copied().chain([9]).collect();
    let mut whole_block = MtpState::new();
    let follow =
        reference.draft_window(&head, &whole_block, y, &next, LogitRows::All).expect("block");
    reference.mtp_commit(&mut whole_block, &follow, n).expect("commit");

    // Parts across the budget of 32 cells, and each row on its own.
    for part in [1, 7] {
        let (mut state, mut block) = (SequenceState::new(&config), MtpState::new());
        for (i, rows) in tokens.chunks(part).enumerate() {
            let at = i * part;
            let window = reference.forward(&mut state, rows, LogitRows::All).expect("part");
            for row in 0..rows.len() {
                let own = window.logits_of(row).expect("logits");
                let other = whole.logits_of(at + row).expect("logits");
                assert_eq!(bits(own), bits(other), "parts of {part}, row {}", at + row);
                assert_eq!(
                    window.residual_row(3, row).map(bits),
                    whole.residual_row(3, at + row).map(bits)
                );
            }
            let paired = &next[at..at + rows.len()];
            let draft = reference
                .draft_window(&head, &block, &window.final_mix, paired, LogitRows::Last)
                .expect("block");
            assert_eq!(draft.logits_of(0).is_some(), rows.len() == 1);
            let last = rows.len() - 1;
            assert_eq!(
                draft.logits_of(last).map(bits),
                follow.logits_of(at + last).map(bits),
                "MTP block, parts of {part}"
            );
            reference.mtp_commit(&mut block, &draft, rows.len()).expect("commit");
        }
        assert_eq!(state, whole_state, "the state after parts of {part}");
        assert_eq!(block, whole_block, "the block's cells after parts of {part}");
    }

    // A chain is the block run link by link on its own state.
    let last = &y[(n - 1) * config.n_embd..];
    let mut state = MtpState::new();
    reference.mtp_commit(&mut state, &follow, n - 1).expect("commit");
    let drafts = reference.draft_chain(&head, &state, last, 9, 3).expect("chain");
    assert_eq!(state.position(), n - 1, "the cells of a chain are provisional");
    assert_eq!(drafts[0], follow.draft(n - 1).expect("logits"));
    let (mut y, mut token) = (last.to_vec(), 9);
    for (link, &draft) in drafts.iter().enumerate() {
        let row = reference.draft_window(&head, &state, &y, &[token], LogitRows::All);
        let row = row.expect("a link");
        assert_eq!(row.draft(0), Some(draft), "link {link}");
        reference.mtp_commit(&mut state, &row, 1).expect("commit");
        (y, token) = (row.state, draft);
    }
}

#[test]
fn committing_a_prefix_drops_the_rejected_rows_without_a_trace() {
    let model = Synthetic::tiny(4);
    let gguf = open("prefix", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).keep_residual(false);
    let tokens = model.shape.tokens(38, 6);
    let mut before = SequenceState::new(&config);
    reference.forward(&mut before, &tokens[..30], LogitRows::None).expect("prompt");
    let window = reference.window(&before, &tokens[30..], LogitRows::None).expect("window");
    for accepted in [0, 1, 2, 3, 5, 8] {
        let (mut state, mut expected) = (before.clone(), before.clone());
        reference.commit(&mut state, &window, accepted).expect("commit");
        for &token in &tokens[30..30 + accepted] {
            reference.forward(&mut expected, &[token], LogitRows::None).expect("row");
        }
        assert_eq!(state, expected, "{accepted} rows accepted");
        assert_eq!(state.position(), 30 + accepted);
    }

    let mut state = before.clone();
    let e = reference.commit(&mut state, &window, 9).unwrap_err();
    assert!(matches!(e, Error::Accepted { accepted: 9, rows: 8 }), "{e}");
    let e = reference.commit(&mut SequenceState::new(&config), &window, 1).unwrap_err();
    assert!(matches!(e, Error::WindowPosition { window: 30, state: 0 }), "{e}");
    let refused = |tokens: &[u32]| reference.window(&before, tokens, LogitRows::None).unwrap_err();
    assert!(matches!(refused(&[]), Error::NoTokens));
    assert!(matches!(refused(&[1, 512]), Error::Token { token: 512, .. }));
    assert!(matches!(refused(&[1; 4096]), Error::Context { end: 4126, limit: 4096 }));
}

#[test]
fn a_layer_run_alone_gives_the_rows_of_the_window() {
    let model = Synthetic::tiny(8);
    let gguf = open("layer", &model.bytes(Holds::Model));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let tokens = model.shape.tokens(36, 6);
    let mut state = SequenceState::new(&config);
    reference.forward(&mut state, &tokens[..31], LogitRows::None).expect("forward");
    let rows = &tokens[31..];
    let mut seen = Recorder::default();
    let window =
        reference.window_observed(&state, rows, LogitRows::None, &mut seen).expect("window");
    let embedding = seen.tensor_of(None, "embedding").expect("seen");
    let mut h: Vec<f32> =
        embedding.chunks_exact(config.n_embd).flat_map(|row| row.repeat(3)).collect();
    for (layer, residual) in window.residual.iter().enumerate() {
        h = reference.block(layer, &state, &h, &mut ());
        assert_eq!(bits(&h), bits(residual), "layer {layer}");
    }
}

/// The published types: experts in MXFP4, the other matrices in Q8_0. llama.cpp rounds the
/// input of such a matrix to int8 codes, and the reference does the same here. In the rows of
/// the fixture no value lies on the edge between two codes, so nothing but float rounding
/// remains between the two; in later rows of the same text one does, and falls on the other side.
#[test]
fn the_published_types_give_what_llama_cpp_computed_for_them() {
    let model = Synthetic::tiny(1).types(Types::Shipped);
    let gguf = open("shipped", &model.bytes(Holds::ModelAndBlock));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let second = weights.layers[2].second.as_ref().expect("a second half");
    let FeedForwardWeights::Experts { moe, .. } = &second.ffn else { panic!("experts") };
    assert_eq!((moe.up.ty(), moe.down.ty()), (GgmlType::MXFP4, GgmlType::MXFP4));
    assert_eq!((moe.latent_down.ty(), moe.router.ty()), (GgmlType::Q8_0, GgmlType::F32));

    let fixture = include_str!("golden/nemochonk-tiny-shipped.txt");
    let tokens = ids(fixture, "tokens");
    let (rows, drafts) = (lines(fixture, "logits"), lines(fixture, "draft-logits"));
    let n = rows.len();
    // The last token is only what the block's last cell is paired with.
    assert_eq!((tokens.len(), drafts.len()), (n + 1, n));
    assert_eq!(tokens, model.shape.tokens(48, 1)[..=n], "the fixture is of these tokens");
    let run = |rounded: bool| {
        let reference = Reference::new(&config, &weights).round_as_llama_cpp(rounded);
        let mut seen = Recorder::default();
        let state = SequenceState::new(&config);
        let window = reference.window_observed(&state, &tokens[..n], LogitRows::All, &mut seen);
        let window = window.expect("window");
        let head = MtpWeights::load(&gguf, &config).expect("the MTP block");
        let (y, paired) = (&window.final_mix, &tokens[1..]);
        let block = reference.draft_window(&head, &MtpState::new(), y, paired, LogitRows::All);
        (window.logits, block.expect("the block").logits, seen)
    };
    let (logits, block, seen) = run(true);
    let vocab = config.n_vocab;
    for (row, (line, draft)) in rows.iter().zip(&drafts).enumerate() {
        close("the model", line, &logits[row * vocab..][..vocab]);
        close("the MTP block", draft, &block[row * vocab..][..vocab]);
    }
    let experts = lines(fixture, "experts");
    assert_eq!(experts.len(), 3 * n);
    for line in &experts {
        let (ids, _) = &seen.routing[&(line[0] as usize, line[1] as usize)];
        assert_eq!(sorted(ids), line[2..], "layer {}, row {}", line[0], line[1]);
    }

    // Without the rounding, which is the default, the logits are others: near ones, though the
    // second row picks another expert in two layers.
    let (exact, ..) = run(false);
    let square = |x: &mut dyn Iterator<Item = f32>| x.map(|v| f64::from(v).powi(2)).sum::<f64>();
    let apart = square(&mut exact.iter().zip(&logits).map(|(a, b)| a - b));
    let apart = (apart / square(&mut logits.iter().copied())).sqrt();
    assert!((1e-4..0.5).contains(&apart), "{apart} of the logits");
}

/// The largest difference of a logit from llama.cpp's. Logits have a deviation of about 3.
const LOGIT: f64 = 1e-4;

/// Holds every 32nd logit of a row to a line of a fixture: the row and those logits.
fn close(name: &str, line: &[f64], logits: &[f32]) {
    let row = line[0];
    assert_eq!(line.len() - 1, logits.len() / 32);
    for (own, &other) in logits.iter().step_by(32).zip(&line[1..]) {
        let own = f64::from(*own);
        assert!((own - other).abs() < LOGIT, "{name}, row {row}: {own} against {other}");
    }
}

/// Experts or cells as a set, in the numbers of a fixture.
fn sorted(ids: &[u32]) -> Vec<f64> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    ids.into_iter().map(f64::from).collect()
}

/// The tokens of the fixture's line `name`.
fn ids(fixture: &str, name: &str) -> Vec<u32> {
    lines(fixture, name)[0].iter().map(|&v| v as u32).collect()
}

/// The lines of a fixture that begin with `name`, each its numbers.
fn lines(fixture: &str, name: &str) -> Vec<Vec<f64>> {
    fixture
        .lines()
        .filter_map(|line| line.strip_prefix(name)?.strip_prefix(' '))
        .map(|rest| rest.split(' ').map(|word| word.parse().expect("a number")).collect())
        .collect()
}

/// What llama.cpp's CPU backend computed for the tiny model with seed 1 and its 48 tokens (how
/// it was made stands in the fixture). With `f32` weights, `f32` caches and no flash attention
/// llama.cpp rounds no activation, and what remains between the two is rounding.
#[test]
fn the_tiny_model_gives_what_llama_cpp_computed_for_it() {
    let fixture = include_str!("golden/nemochonk-tiny.txt");
    let model = Synthetic::tiny(1);
    let gguf = open("llama", &model.bytes(Holds::ModelAndBlock));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&gguf, &config).expect("the MTP block");
    let reference = Reference::new(&config, &weights);
    let lines = |name: &str| lines(fixture, name);
    let tokens = ids(fixture, "tokens");
    assert_eq!(tokens, model.shape.tokens(48, 1), "the fixture is of these tokens");
    let n = tokens.len();

    let mut state = SequenceState::new(&config);
    let mut seen = Recorder::default();
    let window =
        reference.window_observed(&state, &tokens, LogitRows::All, &mut seen).expect("window");
    reference.commit(&mut state, &window, n).expect("commit");

    let rows = lines("logits");
    assert_eq!(rows.len(), n);
    for (row, line) in rows.iter().enumerate() {
        close("the model", line, window.logits_of(row).expect("logits"));
    }

    // The experts and the cells of some rows, as sets.
    let (experts, cells) = (lines("experts"), lines("cells"));
    assert_eq!((experts.len(), cells.len()), (3 * 10, 2 * 4));
    for line in &experts {
        let (ids, _) = &seen.routing[&(line[0] as usize, line[1] as usize)];
        assert_eq!(sorted(ids), line[2..], "layer {}, row {}", line[0], line[1]);
    }
    for line in &cells {
        let (cells, _) = &seen.selection[&(line[0] as usize, line[1] as usize)];
        assert_eq!(sorted(cells), line[2..], "layer {}, row {}", line[0], line[1]);
    }
    // The scores behind that choice, with their scale: of every fourth cell.
    let scores = lines("scores");
    assert_eq!(scores.len(), cells.len());
    for line in &scores {
        let (layer, row) = (line[0] as usize, line[1] as usize);
        let (_, own) = &seen.selection[&(layer, row)];
        assert_eq!(line.len() - 2, own.len().div_ceil(4));
        for (own, &other) in own.iter().step_by(4).zip(&line[2..]) {
            let own = f64::from(*own);
            assert!((own - other).abs() < 5e-5, "layer {layer}, row {row}: {own}, not {other}");
        }
    }

    // The matrices of the recurrent layers behind the window.
    let states = lines("state");
    assert_eq!(states.len(), 5 * 2);
    for line in &states {
        let (layer, head) = (line[0] as usize, line[1] as usize);
        let matrix = &state.delta(layer).expect("a recurrent layer")[head * 64 * 128..];
        for (i, &other) in line[2..].iter().enumerate() {
            let own = f64::from(matrix[(4 * i + 1) * 128 + 7 * i + 3]);
            assert!((own - other).abs() < 2e-5, "layer {layer}: {own} against {other}");
        }
    }

    // The MTP block: every cell whose next token is known, then a chain on its own state.
    let paired = ids(fixture, "draft-tokens");
    let rows = lines("draft-logits");
    assert_eq!((paired.len(), rows.len()), (n - 1 + 3, n - 1 + 3));
    let (before, last) = window.final_mix.split_at((n - 1) * config.n_embd);
    let mut state = MtpState::new();
    let follow = reference
        .draft_window(&head, &state, before, &paired[..n - 1], LogitRows::All)
        .expect("the block");
    reference.mtp_commit(&mut state, &follow, n - 1).expect("commit");
    for (row, line) in rows[..n - 1].iter().enumerate() {
        close("the MTP block", line, follow.logits_of(row).expect("logits"));
    }
    let mut y = last.to_vec();
    for (link, line) in rows[n - 1..].iter().enumerate() {
        let token = paired[n - 1 + link];
        let row =
            reference.draft_window(&head, &state, &y, &[token], LogitRows::All).expect("a link");
        close("a link", line, &row.logits);
        reference.mtp_commit(&mut state, &row, 1).expect("commit");
        y = row.state;
    }

    // The same chain in one call, against llama.cpp's three picks.
    let drafts = ids(fixture, "drafts");
    assert_eq!(drafts[..2], paired[n..], "each draft is what the next link is paired with");
    let mut state = MtpState::new();
    reference.mtp_commit(&mut state, &follow, n - 1).expect("commit");
    let chain = reference.draft_chain(&head, &state, last, paired[n - 1], 3).expect("a chain");
    assert_eq!(chain, drafts);
    // A chain whose links all start from the trunk's state drafts something else.
    let (mut token, mut wrong) = (paired[n - 1], Vec::new());
    for _ in 0..3 {
        let row = reference.draft_window(&head, &state, last, &[token], LogitRows::All);
        let row = row.expect("a link");
        reference.mtp_commit(&mut state, &row, 1).expect("commit");
        token = row.draft(0).expect("logits");
        wrong.push(token);
    }
    assert_eq!(wrong[0], drafts[0]);
    assert!(wrong[1] != drafts[1] && wrong[2] != drafts[2], "{wrong:?} and {drafts:?}");
}

/// The shape of the tests is the shape the documents and the fixture speak of.
#[test]
fn the_seed_alone_makes_the_values() {
    let tiny = Synthetic::tiny(1);
    assert_eq!(tiny.shape, Shape::tiny());
    let bytes = tiny.bytes(Holds::Model);
    assert_eq!(bytes, Synthetic::tiny(1).bytes(Holds::Model));
    assert_ne!(bytes, Synthetic::tiny(2).bytes(Holds::Model));
}
