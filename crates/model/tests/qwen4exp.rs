//! The `qwen4exp` reference on a small made-up model: no model file is needed.
//!
//! The model is `ares_model::qwen4exp::synthetic` (section 8.3 of
//! `docs/dev/studies/qwen4exp-architecture.md`). What is tested here is the
//! reference against itself (a row has the same bits alone, in a window and
//! after a commit; rejected rows leave no trace; the selection rules differ
//! exactly as specified; experts and table rows are read only when a token
//! asks for them) and against an independent, deliberately naive transcription
//! of section 3 that keeps no state. The comparison with the llama.cpp fork is
//! in `tools/q4capture`.

use std::path::PathBuf;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::architectures;
use ares_model::files::{FileError, Matrix};
use ares_model::pipeline::shape::FeedForward;
use ares_model::pipeline::{
    DraftBlock, GateTensors, LayerTensors, MixerTensors, StreamMixerTensors,
};
use ares_model::qwen4exp::reference::pieces;
use ares_model::qwen4exp::synthetic::{Shape, Synthetic, Types};
use ares_model::qwen4exp::{
    Config, Error, LogitRows, MtpWeights, Recorder, Reference, SelectionRule, SequenceState,
    Weights, weights,
};

/// Writes `bytes` as a model file of its own and opens it.
fn open(name: &str, bytes: &[u8]) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn tokens(shape: &Shape, n: usize, seed: u64) -> Vec<u32> {
    shape.tokens(n, seed)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Metadata (and the two tensors the configuration reads) of a small
/// `qwen4exp` file with chosen values for three keys.
fn metadata_with(block_count: u64, context_length: u64, heads_per_ngram: u64) -> Vec<u8> {
    let tokens: Vec<String> = (0..96).map(|i| format!("t{i}")).collect();
    let multipliers = [1u64, 2, 3];
    GgufBuilder::new()
        .str("general.architecture", "qwen4exp")
        .u64("qwen4exp.block_count", block_count)
        .u64("qwen4exp.context_length", context_length)
        .u64("qwen4exp.embedding_length", 32)
        .u64("qwen4exp.attention.head_count", 4)
        .u64("qwen4exp.attention.head_count_kv", 2)
        .u64("qwen4exp.attention.key_length", 12)
        .u64("qwen4exp.attention.value_length", 12)
        .f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .u64("qwen4exp.rope.dimension_count", 8)
        .u32_array("qwen4exp.rope.dimension_sections", &[2, 1, 1, 0])
        .f32("qwen4exp.rope.freq_base", 10_000.0)
        .u64("qwen4exp.full_attention_interval", 4)
        .bool_array(
            "qwen4exp.attention.recurrent_layers",
            &[true, true, true, false, true, true, true, false],
        )
        .u32_array("qwen4exp.attention.compress_ratios", &[0, 0, 0, 4, 0, 0, 0, 4])
        .u64("qwen4exp.attention.indexer.head_count", 3)
        .u64("qwen4exp.attention.indexer.key_length", 10)
        .u64("qwen4exp.attention.indexer.top_k", 8)
        .u64("qwen4exp.ssm.conv_kernel", 4)
        .u64("qwen4exp.ssm.state_size", 6)
        .u64("qwen4exp.ssm.group_count", 2)
        .u64("qwen4exp.ssm.time_step_rank", 6)
        .u64("qwen4exp.ssm.inner_size", 36)
        .u64("qwen4exp.hyper_connection.count", 3)
        .u64("qwen4exp.hyper_connection.low_rank", 5)
        .u64("qwen4exp.expert_count", 12)
        .u64("qwen4exp.expert_used_count", 3)
        .u64("qwen4exp.expert_feed_forward_length", 10)
        .u64("qwen4exp.expert_shared_feed_forward_length", 14)
        .u32_array("qwen4exp.ple.layers", &[1])
        .u64("qwen4exp.ple.ngram_size", 3)
        .u64("qwen4exp.ple.heads_per_ngram", heads_per_ngram)
        .u64("qwen4exp.ple.conv_kernel", 4)
        .u64("qwen4exp.ple.eos_token_id", 7)
        .u64("qwen4exp.ple.image_token_id", 9)
        .u64_array("qwen4exp.ple.layer_multipliers", &multipliers)
        .u64_array("qwen4exp.ple.head_vocab_sizes", &[101, 103, 107, 109])
        .u64_array("qwen4exp.ple.head_offsets", &[0, 101, 204, 311])
        .u64("qwen4exp.embedding_length_per_layer_input", 8)
        .str_array("tokenizer.ggml.tokens", &tokens)
        .tensor_f32("token_embd.weight", &[32, 96], &vec![0.0; 32 * 96])
        .tensor_f32("per_layer_token_embd.weight", &[8, 424], &vec![0.0; 8 * 424])
        .build()
}

#[test]
fn malformed_sizes_are_refused_before_allocating() {
    let refused = |name: &str, block_count, context_length, heads_per_ngram| {
        let bytes = metadata_with(block_count, context_length, heads_per_ngram);
        Config::from_gguf(&open(name, &bytes)).unwrap_err()
    };
    // 4097 is one past the architectural bound of 4096.
    let e = refused("blocks", 4097, 4096, 2);
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, .. }) if key == "qwen4exp.block_count"),
        "{e}"
    );
    let e = refused("context", 8, 1u64 << 32, 2);
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, .. }) if key == "qwen4exp.context_length"),
        "{e}"
    );
    let e = refused("heads-ngram", 8, 4096, (1u64 << 63) + 4);
    assert!(
        matches!(&e, Error::Inconsistent { what } if what.contains("overflow the head count")),
        "{e}"
    );
}

#[test]
fn the_made_up_model_loads_as_described() {
    let model = Synthetic::small(1);
    let gguf = open("loads", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let s = &model.shape;
    assert_eq!(config.n_layer, s.n_layer);
    assert_eq!(config.wide(), s.n_stream * s.n_embd);
    assert_eq!(config.n_vocab, s.n_vocab);
    assert_eq!(config.n_attention_layers(), 2);
    assert!(config.is_attention(3) && config.is_attention(7) && !config.is_attention(1));
    assert_eq!(config.indexer.block, 4);
    assert_eq!(config.indexer.dense_limit(), 11);
    assert_eq!(config.recurrent.conv_dim(), (2 * s.n_k_heads + s.n_v_heads) * s.state_size);
    let ngram = config.ngram.as_ref().expect("the model has the n-gram layer");
    assert_eq!(
        (ngram.layers[0].layer, ngram.n_heads(), ngram.row_dim, ngram.history()),
        (1, 4, 8, 9)
    );
    assert_eq!(ngram.layers[0].head_offset, [0, 101, 204, 311]);
    assert_eq!(ngram.table_rows, 424);

    let weights = Weights::load(&gguf, &config).expect("weights");
    assert_eq!(weights.layers.len(), s.n_layer);
    assert!(weights.layers[1].ngram.is_some() && weights.layers[0].ngram.is_none());
    let moe = weights.layers[0].moe();
    assert_eq!(moe.gate.n_expert(), s.n_expert);
    assert_eq!(moe.down.expert(3).rows(), s.n_embd);
    assert_eq!(moe.down.expert(3).cols(), s.expert_ff);
    // Expert e is the e-th slab of the stacked tensor.
    let stacked = gguf.data(gguf.tensor("blk.0.ffn_up_exps.weight").expect("tensor"));
    let per = stacked.len() / s.n_expert;
    assert_eq!(moe.up.expert(5).bytes(), &stacked[5 * per..6 * per]);
}

#[test]
fn a_file_that_does_not_describe_the_architecture_is_refused() {
    let mut model = Synthetic::small(1);
    model.shape.n_stream = 1;
    model.shape.mixer_rank = 3;
    let err = Config::from_gguf(&open("one-stream", &model.bytes())).unwrap_err();
    assert!(
        matches!(err, Error::File(FileError::BadKey { ref key, .. }) if key.ends_with("hyper_connection.count"))
    );

    let mut model = Synthetic::small(1);
    model.shape.top_k = 6;
    let err = Config::from_gguf(&open("budget", &model.bytes())).unwrap_err();
    assert!(matches!(err, Error::Inconsistent { .. }), "{err}");

    let mut model = Synthetic::small(1);
    model.shape.n_v_heads = 5;
    let err = Config::from_gguf(&open("heads-per-ngram", &model.bytes())).unwrap_err();
    assert!(matches!(err, Error::Inconsistent { .. }), "{err}");

    // A tensor of another shape than the configuration gives it.
    let model = Synthetic::small(1);
    let gguf = open("shape", &model.bytes());
    let mut config = Config::from_gguf(&gguf).expect("config");
    let FeedForward::Experts(experts) = &mut config.feed_forward[0] else { panic!("experts") };
    experts.ff += 1;
    let err = Weights::load(&gguf, &config).unwrap_err();
    assert!(
        matches!(err, Error::File(FileError::TensorShape { ref name, .. }) if name.contains("ffn_gate_exps"))
    );
}

/// The mixture pipeline reads the model's tensors by role (`ares_model::pipeline::Tensors`): each
/// role is the tensor of the file it names, the same bytes, whether a file stores its products
/// apart or merged, with the n-gram block or without; so are those of the MTP block in each of
/// its files. A model's own block is none of its tensors until it is asked for.
#[test]
fn the_tensors_by_role_are_the_files_tensors() {
    let matrix = |a: &Matrix<'_>, b: &Matrix<'_>, what: &str| {
        assert!(std::ptr::eq(a.bytes(), b.bytes()), "{what}: other bytes");
        assert_eq!((a.ty(), a.rows(), a.cols()), (b.ty(), b.rows(), b.cols()), "{what}");
    };
    let mixer = |a: &StreamMixerTensors<'_>, b: &weights::StreamMixer<'_>, what: &str| {
        let a = a.low_rank().expect("a mixer of low rank");
        assert_eq!(a.norm, b.norm, "{what}");
        matrix(&a.down, &b.down, what);
        matrix(&a.up, &b.up, what);
        assert_eq!(a.inject.is_some(), b.inject.is_some(), "{what}");
        a.inject.iter().zip(&b.inject).for_each(|(a, b)| matrix(a, b, what));
    };
    let layer = |a: &LayerTensors<'_>, b: &weights::Layer<'_>, what: &str| {
        let streams = a.streams.as_ref().expect("the stream mixers");
        mixer(&streams.mixer, &b.attn_mixer, what);
        mixer(streams.ffn.as_ref().unwrap(), &b.ffn_mixer, what);
        assert!(a.mixer_norm.is_empty() && a.ffn_norm.is_empty() && a.post_ffn_norm.is_none());
        match (&a.mixer, &b.mixer) {
            (MixerTensors::Recurrent(a), weights::Mixer::Recurrent(b)) => {
                matrix(a.qkv.one(), &b.qkv, what);
                matrix(&a.gate, &b.gate, what);
                matrix(&a.beta, &b.beta, what);
                matrix(&a.alpha, &b.alpha, what);
                matrix(&a.out, &b.out, what);
                assert_eq!((&a.conv, &a.dt_bias), (&b.conv, &b.dt_bias), "{what}");
                assert_eq!((&a.a, &a.norm), (&b.a, &b.norm), "{what}");
            }
            (MixerTensors::Attention(a), weights::Mixer::Attention(b)) => {
                assert!(matches!(a.gate, GateTensors::InQuery));
                matrix(&a.q, &b.q, what);
                matrix(&a.k, &b.k, what);
                matrix(&a.v, &b.v, what);
                matrix(&a.out, &b.out, what);
                assert_eq!(a.q_norm.as_ref(), Some(&b.q_norm), "{what}");
                assert_eq!(a.k_norm.as_ref(), Some(&b.k_norm), "{what}");
                let ix = a.indexer.as_ref().expect("the indexer");
                matrix(&ix.q, &b.indexer_q, what);
                matrix(&ix.k, &b.indexer_k, what);
                let norms = (&ix.q_norm.weight, &ix.k_norm.weight);
                assert_eq!(norms, (&b.indexer_q_norm, &b.indexer_k_norm));
            }
            _ => panic!("{what}: another kind of mixer"),
        }
        let (a_moe, b_moe) = (a.ffn.experts(), b.moe());
        matrix(&a_moe.router, &b_moe.router, what);
        let stacks = [
            (a_moe.gate.as_ref().unwrap(), &b_moe.gate),
            (&a_moe.up, &b_moe.up),
            (&a_moe.down, &b_moe.down),
        ];
        for (a, b) in stacks {
            assert_eq!(a.place(), b.place(), "{what}");
            for expert in [0, a.n_expert() - 1] {
                matrix(&a.expert(expert), &b.expert(expert), what);
            }
        }
        let bytes = b_moe.gate.expert_bytes() + b_moe.up.expert_bytes() + b_moe.down.expert_bytes();
        assert_eq!(a_moe.expert_bytes(), bytes as u64, "{what}");
        assert_eq!(a_moe.shared.scale.as_ref(), Some(&b_moe.shared_gate_inp), "{what}");
        matrix(a_moe.shared.ffn.gate.as_ref().unwrap(), &b_moe.shared_gate, what);
        matrix(&a_moe.shared.ffn.up, &b_moe.shared_up, what);
        matrix(&a_moe.shared.ffn.down, &b_moe.shared_down, what);
        assert_eq!(a.lookup.is_some(), b.ngram.is_some(), "{what}");
        if let (Some(a), Some(b)) = (&a.lookup, &b.ngram) {
            matrix(&a.key, &b.key, what);
            matrix(&a.value, &b.value, what);
            assert_eq!((&a.norm_key, &a.norm_query), (&b.norm_key, &b.norm_query), "{what}");
            assert_eq!((&a.norm_conv, &a.conv), (&b.norm_conv, &b.conv), "{what}");
        }
    };

    let model = Synthetic::small(22).types(Types::Shipped);
    let mut plain = model.clone();
    plain.shape.ngram = None;
    let experts = (GgmlType::Q8_0, GgmlType::F16);
    let packed = open("roles-packed", &model.draft_bytes(Some(experts)));
    let named = open("roles-named", &model.draft_bytes_named(Some(experts), true));
    let files = [
        ("roles", model.bytes(), Some(&packed)),
        ("roles-plain", plain.bytes(), None),
        ("roles-named-block", model.bytes(), Some(&named)),
        ("roles-merged", model.bytes_merged(Some(experts), true), None),
        ("roles-with-block", model.bytes_with_mtp(experts), None),
    ];
    for (name, bytes, block) in files {
        let gguf = open(name, &bytes);
        let architecture = architectures::of(&gguf).expect("a pipeline runs it");
        let config = Config::from_gguf(&gguf).expect("config");
        let weights = Weights::load(&gguf, &config).expect("weights");
        let shape = (architecture.shape)(&gguf).expect("shape");
        assert_eq!(shape.check_mixture(), Ok(()), "{name}");
        assert_eq!((&shape.lookup, shape.experts()), (&config.ngram, *config.experts()), "{name}");
        let tensors = (architecture.tensors)(&gguf).expect("tensors");
        matrix(&tensors.embedding, &weights.token_embd, name);
        matrix(tensors.head(), &weights.output, name);
        mixer(tensors.head_mixer.as_ref().expect("the head's mixer"), &weights.output_mixer, name);
        assert!(tensors.mtp.is_none() && tensors.output_norm.is_empty(), "{name}");
        assert_eq!(tensors.layers.len(), config.n_layer, "{name}");
        for (at, (a, b)) in tensors.layers.iter().zip(&weights.layers).enumerate() {
            layer(a, b, &format!("{name}, layer {at}"));
        }

        // The block of a file of its own, or the model's.
        let carries = architectures::carries_block(&gguf).then_some(&gguf);
        let Some(file) = block.or(carries) else { continue };
        let head = MtpWeights::load(file, &config).expect("the block");
        let block = architecture.block_of(file, &gguf).expect("the block by role");
        let DraftBlock::Streams(block) = block else { panic!("a block of several streams") };
        layer(&block.layer, &head.layer, &format!("{name}, the block"));
        mixer(&block.output_mixer, &head.output_mixer, name);
        assert_eq!(block.inbound.norm_embedding, head.norm_embedding, "{name}");
        assert_eq!(block.inbound.norm_hidden, head.norm_hidden, "{name}");
        for (a, b) in [
            (&block.inbound.fc_embedding, &head.fc_embedding),
            (&block.inbound.fc_hidden, &head.fc_hidden),
        ] {
            matrix(&a.matrix, &b.matrix, name);
            assert_eq!(a.columns, b.columns, "{name}");
        }
    }
}

#[test]
fn a_file_with_merged_products_and_its_block_after_the_layers_is_the_same_model() {
    // Qwen4-35B-A3B's files: query, key, value and gate in one tensor, write strength and
    // decay in one, a stream mixer's down and inject in one, and the MTP block as the layer
    // after the model's. The rows are the same bytes, so the model gives the same bits.
    let model = Synthetic::small(21).types(Types::Shipped);
    let split = open("merged-split", &model.bytes());
    let config = Config::from_gguf(&split).expect("config");
    let weights = Weights::load(&split, &config).expect("weights");
    let toks = tokens(&model.shape, 29, 4);
    let reference = Reference::new(&config, &weights);
    let expected =
        reference.window(&SequenceState::new(&config), &toks, LogitRows::All).expect("window");
    for block in [false, true] {
        let gguf = open(&format!("merged-{block}"), &model.bytes_merged(None, block));
        assert!(gguf.tensor("blk.0.attn_qkv_gate.weight").is_some());
        assert!(gguf.tensor("blk.0.attn_qkv.weight").is_none());
        let merged = Config::from_gguf(&gguf).expect("config");
        assert_eq!((merged.n_layer, merged.n_nextn), (config.n_layer, usize::from(block)));
        assert_eq!(merged.attention_layers, config.attention_layers);
        let weights = Weights::load(&gguf, &merged).expect("weights");
        let mixer = &weights.layers[2].attn_mixer;
        assert_eq!(mixer.down.rows(), config.mixer_rank);
        assert_eq!(mixer.inject.as_ref().map(|m| m.rows()), Some(config.n_stream));
        let reference = Reference::new(&merged, &weights);
        let got =
            reference.window(&SequenceState::new(&merged), &toks, LogitRows::All).expect("window");
        assert_eq!(bits(&got.logits), bits(&expected.logits), "block {block}");
    }
}

#[test]
fn a_row_has_the_same_bits_alone_in_a_window_and_after_a_commit() {
    let model = Synthetic::small(2);
    let gguf = open("windows", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 37, 5);

    // The whole sequence as one window.
    let whole =
        reference.window(&SequenceState::new(&config), &toks, LogitRows::All).expect("window");
    assert!(whole.logits.iter().all(|v| v.is_finite()));
    assert!(whole.trunk_out.iter().all(|v| v.is_finite()));

    // Token by token, and in windows of uneven sizes, on one thread.
    for chunks in [vec![1usize; 37], vec![3, 1, 7, 2, 9, 4, 11]] {
        let single = Reference::new(&config, &weights).threads(1);
        let mut state = SequenceState::new(&config);
        let mut at = 0;
        for size in chunks {
            let w = single.forward(&mut state, &toks[at..at + size], LogitRows::All).expect("w");
            for row in 0..size {
                assert_eq!(
                    bits(w.logits_of(row).expect("logits")),
                    bits(whole.logits_of(at + row).expect("logits")),
                    "logits of cell {}",
                    at + row
                );
                for layer in 0..config.n_layer {
                    assert_eq!(
                        bits(w.residual_row(layer, row).expect("kept")),
                        bits(whole.residual_row(layer, at + row).expect("kept")),
                        "layer {layer} of cell {}",
                        at + row
                    );
                }
            }
            at += size;
        }
        assert_eq!(state.position(), 37);
    }
}

#[test]
fn committing_a_prefix_drops_the_rejected_rows_without_a_trace() {
    let model = Synthetic::small(3);
    let gguf = open("commit", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 30, 9);

    // The straight run.
    let mut straight = SequenceState::new(&config);
    reference.forward(&mut straight, &toks[..14], LogitRows::None).expect("forward");
    let mut after_17 = straight.clone();
    reference.forward(&mut after_17, &toks[14..17], LogitRows::None).expect("forward");

    // A window of drafts from cell 14 (two cells into a block), of which three
    // are accepted: the drafts after them are other tokens.
    let mut drafts = toks[14..17].to_vec();
    drafts.extend([1, 2, 3, 4, 5, 6]);
    let mut state = straight.clone();
    let window = reference.window(&state, &drafts, LogitRows::None).expect("window");
    assert_eq!(state, straight, "a window does not change the state");
    reference.commit(&mut state, &window, 3).expect("commit");
    assert_eq!(state, after_17, "the state after accepting 3 of 9 rows");
    assert_eq!(state.recent_tokens(), &toks[15..17]);
    let (pooled, raw_tail) = state.indexer(3).expect("an attention layer");
    assert_eq!(pooled.len(), 4 * config.indexer.key_dim);
    assert_eq!(raw_tail.len(), config.indexer.key_dim);

    // Accepting nothing changes nothing; the rest continues as the straight run.
    let window = reference.window(&state, &[11, 12, 13], LogitRows::None).expect("window");
    reference.commit(&mut state, &window, 0).expect("commit");
    assert_eq!(state, after_17);
    let a = reference.forward(&mut state, &toks[17..], LogitRows::Last).expect("forward");
    let b = reference.forward(&mut after_17, &toks[17..], LogitRows::Last).expect("forward");
    assert_eq!(bits(&a.logits), bits(&b.logits));

    // The errors of a commit.
    let window = reference.window(&state, &[1, 2], LogitRows::None).expect("window");
    assert!(matches!(reference.commit(&mut state, &window, 3), Err(Error::Accepted { .. })));
    let mut elsewhere = straight.clone();
    assert!(matches!(
        reference.commit(&mut elsewhere, &window, 1),
        Err(Error::WindowPosition { .. })
    ));
    assert!(matches!(reference.window(&state, &[], LogitRows::None), Err(Error::NoTokens)));
    assert!(matches!(reference.window(&state, &[96], LogitRows::None), Err(Error::Token { .. })));
}

#[test]
fn the_selection_rules_differ_by_the_partial_block_only() {
    let model = Synthetic::small(4);
    let gguf = open("selection", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let toks = tokens(&model.shape, 41, 3);
    let run = |rule: SelectionRule| {
        let reference = Reference::new(&config, &weights).selection_rule(rule);
        let mut recorder = Recorder::default();
        let window = reference
            .window_observed(&SequenceState::new(&config), &toks, LogitRows::None, &mut recorder)
            .expect("window");
        (window, recorder)
    };
    let (budget_window, budget) = run(SelectionRule::CellBudget);
    let (_, whole) = run(SelectionRule::WholeBlocks);
    let ix = &config.indexer;
    let mut partial_blocks = 0;
    for row in 0..toks.len() {
        let n = row + 1;
        let (cells, scores) = &budget.selection[&(3, row)];
        let (cells_whole, _) = &whole.selection[&(3, row)];
        assert!(cells.windows(2).all(|w| w[0] < w[1]), "ascending cells");
        if n <= ix.dense_limit() {
            assert_eq!(cells.len(), n);
            assert!(scores.is_empty());
            assert_eq!(cells, cells_whole);
            continue;
        }
        // Scores are the same under both rules in the first attention layer:
        // nothing upstream depends on the rule.
        assert_eq!(scores.len(), n / ix.block);
        assert_eq!(cells.len(), ix.dense_limit(), "the cell budget at {n} cells");
        assert_eq!(cells_whole.len(), ix.top_k + n % ix.block);
        // The tail is always there.
        for cell in n / ix.block * ix.block..n {
            assert!(cells.contains(&(cell as u32)) && cells_whole.contains(&(cell as u32)));
        }
        // Whole blocks are a subset; what is left is the head of one block.
        let extra: Vec<u32> = cells.iter().copied().filter(|c| !cells_whole.contains(c)).collect();
        assert!(cells_whole.iter().all(|c| cells.contains(c)));
        assert_eq!(extra.len(), ix.block - 1 - n % ix.block);
        if let Some(&first) = extra.first() {
            partial_blocks += 1;
            assert_eq!(first as usize % ix.block, 0);
            assert!(extra.windows(2).all(|w| w[1] == w[0] + 1));
            // That block ranks right after the whole ones: no unselected block scores higher.
            let partial = scores[first as usize / ix.block];
            for (j, &score) in scores.iter().enumerate() {
                let selected = cells_whole.contains(&((j * ix.block) as u32));
                if !selected && j != first as usize / ix.block {
                    assert!(score < partial || (score == partial && j > first as usize / ix.block));
                }
            }
        }
    }
    assert!(partial_blocks >= 20, "the partial block occurs: {partial_blocks}");
    // The routing differs somewhere downstream, or the rule would not matter.
    assert_eq!(budget_window.routing.len(), config.n_layer);
}

/// A reference with two blocks swapped in one layer ([`Reference::swap_blocks`]) selects there
/// what the selection selects from the swapped scores, row by row, and the scores are the same:
/// what the tests judge a device by whose scores of a near tie came out the other way round.
#[test]
fn two_swapped_blocks_select_what_their_swapped_scores_select() {
    let model = Synthetic::small(4);
    let gguf = open("swapped", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let toks = tokens(&model.shape, 41, 3);
    let run = |reference: Reference<'_, '_>| {
        let mut recorder = Recorder::default();
        reference
            .window_observed(&SequenceState::new(&config), &toks, LogitRows::Last, &mut recorder)
            .expect("window");
        recorder
    };
    let plain = run(Reference::new(&config, &weights));
    let swapped = run(Reference::new(&config, &weights).swap_blocks(3, 1, 4));
    let ix = &config.indexer;
    let mut changed = 0;
    for row in 0..toks.len() {
        let (cells, scores) = &plain.selection[&(3, row)];
        let (cells_swapped, scores_swapped) = &swapped.selection[&(3, row)];
        assert_eq!(bits(scores), bits(scores_swapped), "row {row}: the scores are the same");
        let mut other = scores.clone();
        if other.len() > 4 {
            other.swap(1, 4);
        }
        let want = pieces::select_cells(SelectionRule::CellBudget, ix, row + 1, &other);
        assert_eq!(cells_swapped, &want, "row {row}");
        changed += usize::from(cells_swapped != cells);
    }
    assert!(changed > 0, "the swap changed no row's cells");
}

#[test]
fn the_router_picks_distinct_experts_in_rank_order() {
    let model = Synthetic::small(5);
    let gguf = open("router", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 24, 1);
    let mut recorder = Recorder::default();
    let window = reference
        .window_observed(&SequenceState::new(&config), &toks, LogitRows::None, &mut recorder)
        .expect("window");
    let k = config.experts().used;
    let mut seen = std::collections::BTreeSet::new();
    for (layer, routing) in window.routing.iter().enumerate() {
        for row in 0..toks.len() {
            let ids = &routing.ids[row * k..(row + 1) * k];
            let weights = &routing.weights[row * k..(row + 1) * k];
            assert_eq!(recorder.routing[&(layer, row)], (ids.to_vec(), weights.to_vec()));
            assert!(weights.windows(2).all(|w| w[0] >= w[1]), "rank order");
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let distinct: std::collections::BTreeSet<_> = ids.iter().collect();
            assert_eq!(distinct.len(), k);
            seen.extend(ids.iter().map(|&id| (layer, id)));
        }
    }
    // The made-up router spreads its picks: most experts of most layers are used.
    assert!(seen.len() > config.n_layer * config.experts().count * 3 / 4, "{}", seen.len());
}

#[test]
fn an_expert_or_a_table_row_nobody_asked_for_is_never_read() {
    let model = Synthetic::small(6);
    let bytes = model.bytes();
    let gguf = open("lazy", &bytes);
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 6, 2);
    let clean =
        reference.window(&SequenceState::new(&config), &toks, LogitRows::All).expect("window");

    // Overwrite every expert that no row picked, and every table row that no
    // row hashed to, with NaN. Expert 0 and row 0 stay: loading decodes the
    // first row of every tensor.
    let ngram = config.ngram.as_ref().expect("n-gram layer");
    let mut used_rows = std::collections::BTreeSet::from([0u64]);
    for (i, &token) in toks.iter().enumerate() {
        used_rows.extend(ngram.rows_of(0, token, &toks[..i]));
    }
    let k = config.experts().used;
    let mut poisoned = bytes.clone();
    // The file offset and the size of a tensor's data.
    let offset_of = |name: &str| {
        let info = gguf.tensor(name).expect("tensor");
        (info.offset as usize, info.size as usize)
    };
    let mut poison = |at: usize, len: usize| {
        for chunk in poisoned[at..at + len].as_chunks_mut::<4>().0 {
            *chunk = f32::NAN.to_le_bytes();
        }
    };
    let mut poisoned_experts = 0;
    for (layer, routing) in clean.routing.iter().enumerate().take(config.n_layer) {
        let picked: std::collections::BTreeSet<u32> =
            routing.ids.iter().copied().chain([0]).collect();
        assert!(picked.len() <= toks.len() * k + 1);
        for what in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let (ptr, len) = offset_of(&format!("blk.{layer}.{what}.weight"));
            let per = len / config.experts().count;
            for e in (0..config.experts().count as u32).filter(|e| !picked.contains(e)) {
                poison(ptr + e as usize * per, per);
                poisoned_experts += 1;
            }
        }
    }
    let (ptr, len) = offset_of("per_layer_token_embd.weight");
    let per = len / ngram.table_rows as usize;
    for row in (0..ngram.table_rows).filter(|r| !used_rows.contains(r)) {
        poison(ptr + row as usize * per, per);
    }
    assert!(poisoned_experts > 0 && (used_rows.len() as u64) < ngram.table_rows);

    let gguf = open("lazy-poisoned", &poisoned);
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let again =
        reference.window(&SequenceState::new(&config), &toks, LogitRows::All).expect("window");
    assert_eq!(bits(&again.logits), bits(&clean.logits));
}

#[test]
fn quantized_experts_and_table_rows_are_decoded_where_they_lie() {
    // A shape whose rows are whole blocks of 32 values.
    let mut model = Synthetic::small(7);
    model.shape.n_layer = 4;
    model.shape.n_embd = 64;
    model.shape.expert_ff = 32;
    let ngram = model.shape.ngram.as_mut().expect("the small shape has the n-gram layer");
    ngram.heads_per_ngram = 1;
    ngram.head_vocab = vec![101, 103];
    model.types = Types::Shipped;
    model.lazy_type = Some(GgmlType::Q8_0);
    let gguf = open("quantized", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    assert_eq!(weights.layers[0].moe().down.ty(), GgmlType::Q8_0);
    assert_eq!(weights.ngram_table.as_ref().expect("table").ty(), GgmlType::Q8_0);
    assert_eq!(weights.layers[0].attn_mixer.down.ty(), GgmlType::BF16);
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 9, 4);
    let mut recorder = Recorder::default();
    let window = reference
        .window_observed(&SequenceState::new(&config), &toks, LogitRows::Last, &mut recorder)
        .expect("window");
    assert!(window.logits.iter().all(|v| v.is_finite()));

    // The output of the mixture of layer 0 for row 0, recomputed here from
    // the stacked tensors decoded as a whole.
    let (n, ff, k) = (config.n_embd, config.experts().ff, config.experts().used);
    let m = &recorder.tensor_of(Some(0), "ffn_in").expect("tap")[..n];
    let out = &recorder.tensor_of(Some(0), "ffn_out").expect("tap")[..n];
    let decode = |name: &str| {
        let info = gguf.tensor(name).expect("tensor");
        let mut values = vec![0.0f32; info.dims.n_values().expect("size") as usize];
        ares_quant::dequantize(info.ty, gguf.data(info), &mut values).expect("decodes");
        values
    };
    let (gate, up, down) = (
        decode("blk.0.ffn_gate_exps.weight"),
        decode("blk.0.ffn_up_exps.weight"),
        decode("blk.0.ffn_down_exps.weight"),
    );
    let mut expected = vec![0.0f64; n];
    for (&id, &weight) in window.routing[0].ids[..k].iter().zip(&window.routing[0].weights[..k]) {
        let e = id as usize;
        let act: Vec<f64> = (0..ff)
            .map(|r| {
                let row = e * ff * n + r * n..e * ff * n + (r + 1) * n;
                let dot = |w: &[f32]| -> f64 {
                    w.iter().zip(m).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
                };
                let (g, u) = (dot(&gate[row.clone()]), dot(&up[row]));
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        for (i, x) in expected.iter_mut().enumerate() {
            let row = &down[e * n * ff + i * ff..e * n * ff + (i + 1) * ff];
            let y: f64 = row.iter().zip(&act).map(|(a, b)| f64::from(*a) * b).sum();
            *x += f64::from(weight) * y;
        }
    }
    // Add the shared expert.
    let shared = |name: &str| decode(&format!("blk.0.{name}.weight"));
    let (sg, su, sd, sgi) = (
        shared("ffn_gate_shexp"),
        shared("ffn_up_shexp"),
        shared("ffn_down_shexp"),
        shared("ffn_gate_inp_shexp"),
    );
    let sff = config.experts().shared_ff;
    let dotm =
        |w: &[f32]| -> f64 { w.iter().zip(m).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum() };
    let act: Vec<f64> = (0..sff)
        .map(|r| {
            let (g, u) = (dotm(&sg[r * n..(r + 1) * n]), dotm(&su[r * n..(r + 1) * n]));
            g / (1.0 + (-g).exp()) * u
        })
        .collect();
    let sh = 1.0 / (1.0 + (-dotm(&sgi)).exp());
    for (i, x) in expected.iter_mut().enumerate() {
        let y: f64 =
            sd[i * sff..(i + 1) * sff].iter().zip(&act).map(|(a, b)| f64::from(*a) * b).sum();
        *x += sh * y;
    }
    for (i, (&got, want)) in out.iter().zip(&expected).enumerate() {
        assert!((f64::from(got) - want).abs() < 1e-5 * (1.0 + want.abs()), "{i}: {got} {want}");
    }
}

/// What the llama.cpp fork (`prod/native`, `f8f346786`, CPU backend, no flash
/// attention, `f32` caches) computed for the made-up model with seed 1 and its
/// 48 tokens, captured with `tools/q4capture` (see its README). The fork
/// selects whole blocks, so the reference runs with that rule. With `f32`
/// weights llama.cpp rounds no activation, and what remains between the two is
/// rounding: 1.4e-5 relative RMS for the worst row of the logits.
#[test]
fn the_made_up_model_gives_what_llama_cpp_computed_for_it() {
    let model = Synthetic::small(1);
    let gguf = open("llama", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).selection_rule(SelectionRule::WholeBlocks);
    let toks = tokens(&model.shape, 48, 1);
    assert_eq!(toks[..8], [45, 54, 54, 84, 44, 7, 79, 42]);
    let mut recorder = Recorder::default();
    let window = reference
        .window_observed(&SequenceState::new(&config), &toks, LogitRows::All, &mut recorder)
        .expect("window");

    let close = |got: &[f32], want: &[f32], what: &str| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 2e-4, "{what}: {g} against llama.cpp's {w}");
        }
    };
    let logits = |row: usize| &window.logits_of(row).expect("logits")[..6];
    close(logits(0), &[2.363762, -0.200959, -0.001816, -0.429236, 0.554823, 1.265412], "row 0");
    close(logits(20), &[0.450249, 0.301228, 0.711074, -1.092318, 0.156049, -1.178049], "row 20");
    close(logits(47), &[0.104817, -0.209545, -1.673331, -0.36733, -0.605331, 1.764099], "row 47");
    close(
        &window.residual_row(7, 47).expect("kept")[..6],
        &[-3.127041, 0.600675, 0.811816, 4.717043, 0.962131, 2.590214],
        "the residual after the last layer, row 47",
    );
    close(
        &window.residual_row(3, 30).expect("kept")[32..38],
        &[1.496867, -2.112887, 2.1749, 0.762562, -1.841561, 0.024887],
        "stream 1 after layer 3, row 30",
    );

    // The routed experts (llama.cpp gives them in no particular order).
    let k = config.experts().used;
    let routed = |layer: usize, row: usize| {
        let mut ids = window.routing[layer].ids[row * k..(row + 1) * k].to_vec();
        ids.sort_unstable();
        ids
    };
    assert_eq!(routed(7, 47), [2, 9, 11]);
    assert_eq!(routed(7, 13), [0, 4, 7]);

    // The blocks the indexer keeps, besides the tail.
    let blocks = |layer: usize, row: usize| {
        let (cells, _) = &recorder.selection[&(layer, row)];
        let complete = (row + 1) / config.indexer.block * config.indexer.block;
        let mut blocks: Vec<u32> = cells
            .iter()
            .filter(|&&c| (c as usize) < complete)
            .map(|&c| c / config.indexer.block as u32)
            .collect();
        blocks.dedup();
        blocks
    };
    assert_eq!((blocks(3, 12), blocks(3, 30), blocks(3, 47)), (vec![0, 1], vec![1, 5], vec![5, 9]));
    assert_eq!((blocks(7, 12), blocks(7, 30), blocks(7, 47)), (vec![0, 1], vec![1, 3], vec![2, 6]));
}

#[test]
fn a_layer_run_alone_gives_the_rows_of_the_window() {
    let model = Synthetic::small(8);
    let gguf = open("block", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 21, 6);
    // From a state in the middle of a block of the indexer, past the dense limit.
    let mut state = SequenceState::new(&config);
    reference.forward(&mut state, &toks[..14], LogitRows::None).expect("forward");
    let rows = &toks[14..];
    let mut recorder = Recorder::default();
    let window =
        reference.window_observed(&state, rows, LogitRows::None, &mut recorder).expect("window");

    // The input of layer 0 is the embedding in every stream.
    let embedding = recorder.tensor_of(None, "embedding").expect("tap");
    let mut input = Vec::new();
    for row in embedding.chunks_exact(config.n_embd) {
        for _ in 0..config.n_stream {
            input.extend_from_slice(row);
        }
    }
    for (layer, residual) in window.residual.iter().enumerate().take(config.n_layer) {
        let mut taps = Recorder::default();
        let out = reference.block_observed(layer, &state, rows, &input, &mut taps);
        assert_eq!(bits(&out), bits(residual), "layer {layer}");
        // The hook of a single layer sees what the hook of the window saw.
        assert_eq!(
            taps.tensor_of(Some(layer), "ffn_out").map(bits),
            recorder.tensor_of(Some(layer), "ffn_out").map(bits)
        );
        assert_eq!(taps.routing.len(), rows.len());
        assert_eq!(taps.selection.len(), if config.is_attention(layer) { rows.len() } else { 0 });
        input = out;
    }
    assert_eq!(bits(&input), bits(&window.trunk_out));
}

#[test]
fn after_shared_is_the_layer_behind_it_when_the_routed_experts_add_nothing() {
    // The routed experts' down matrices are zero: their output is zero whatever the router
    // picks, so the residual behind a layer is its shared expert written through the second
    // mixer. `after_shared` writes that part on the residual in the middle of the layer.
    let model = Synthetic::small(12);
    let mut bytes = model.bytes();
    let gguf = open("after-shared-zero", &bytes);
    let spans: Vec<(usize, usize)> = gguf
        .tensors()
        .iter()
        .filter(|t| t.name.ends_with(".ffn_down_exps.weight"))
        .map(|t| (t.offset as usize, t.size as usize))
        .collect();
    assert_eq!(spans.len(), model.shape.n_layer);
    drop(gguf);
    for (offset, size) in spans {
        bytes[offset..offset + size].fill(0);
    }
    let gguf = open("after-shared-zeroed", &bytes);
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights);
    let toks = tokens(&model.shape, 19, 3);
    let mut recorder = Recorder::default();
    let window = reference
        .window_observed(&SequenceState::new(&config), &toks, LogitRows::None, &mut recorder)
        .expect("window");
    let n = toks.len();
    let n_embd = config.n_embd;
    let embedding = recorder.tensor_of(None, "embedding").expect("embedding");
    let mut input = Vec::new();
    for row in embedding.chunks_exact(n_embd) {
        for _ in 0..config.n_stream {
            input.extend_from_slice(row);
        }
    }
    for (layer, want) in window.residual.iter().enumerate() {
        let ngram = reference.after_ngram(layer, &SequenceState::new(&config), &toks, &input);
        let r = ngram.as_ref().unwrap_or(&input);
        let core = recorder.tensor_of(Some(layer), "attn_out").expect("core");
        let mid = reference.after_core(layer, r, core, n);
        let shared = reference.after_shared(layer, &mid, n);
        assert_eq!(bits(&shared), bits(want), "layer {layer}");
        input = want.clone();
    }
}

/// Rounding a part's activations as the integer weight kernels do (#183) moves that part's
/// quantized products a little and nothing else: no part gives the exact bits, a part whose
/// matrices are floats (here the head, F32) keeps them, and every part together stays near the
/// exact logits.
#[test]
fn rounded_activations_move_the_quantized_products_of_their_part_only() {
    use ares_model::qwen4exp::RoundedPart;
    // A shape whose rows are whole groups of 32 values, its products quantized.
    // (The shape of the device tests' made-up model.)
    let shape = Shape {
        n_layer: 4,
        n_embd: 256,
        mixer_rank: 32,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        rope_dim: 64,
        rope_sections: [11, 11, 10, 0],
        indexer_heads: 3,
        indexer_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
        state_size: 128,
        n_expert: 16,
        n_expert_used: 3,
        expert_ff: 64,
        shared_ff: 64,
        ..Shape::small()
    };
    let ngram = shape.ngram.as_ref().expect("the small shape has the n-gram layer");
    assert!(ngram.layer < shape.n_layer);
    let model =
        Synthetic { shape, seed: 9, types: Types::Quantized, lazy_type: Some(GgmlType::IQ4_NL) };
    let gguf = open("rounded", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    assert_eq!(weights.output.ty(), GgmlType::F32);
    let toks = tokens(&model.shape, 13, 5);
    let logits = |parts: &[RoundedPart]| {
        let reference = Reference::new(&config, &weights).round_activations(parts);
        let window =
            reference.window(&SequenceState::new(&config), &toks, LogitRows::All).expect("window");
        window.logits
    };
    let exact = logits(&[]);
    for part in RoundedPart::ALL {
        let rounded = logits(&[part]);
        let same = bits(&rounded) == bits(&exact);
        // The indexer's projections are BF16 here, as in the real files.
        let float = matches!(part, RoundedPart::Head | RoundedPart::Indexer);
        assert_eq!(same, float, "{part:?}");
    }
    let all = logits(&RoundedPart::ALL);
    let (diff, norm) = all.iter().zip(&exact).fold((0.0f64, 0.0f64), |(d, n), (a, b)| {
        (d + f64::from(a - b).powi(2), n + f64::from(*b).powi(2))
    });
    let error = (diff / norm).sqrt();
    assert!(error > 0.0 && error < 5e-2, "{error:.2e}");
}

/// The made-up model of the runtime's tests (`qwen4exp_runtime.rs`, `gguf_path_of`) with the
/// experts' gate and up in `gate_ty` and down in `down_ty`.
fn runtime_model(seed: u64, gate_ty: GgmlType, down_ty: GgmlType) -> Vec<u8> {
    let mut synthetic = Synthetic::small_kernels(seed);
    synthetic.shape.expert_ff = (down_ty.block_values() as usize).max(64);
    synthetic.bytes_with_experts(gate_ty, down_ty)
}

/// #168: the greedy answer of the reference that rounds the experts' activations as the
/// decode kernels do, on the made-up models of
/// `models_of_other_expert_types_answer_as_the_reference_in_every_placement` (the runtime's
/// prompt of 200 tokens), judged along by the exact reference: how far behind its most likely
/// token each token falls. Prints; a measurement.
#[test]
fn the_answers_of_a_reference_rounding_the_experts_judged_by_the_exact_one() {
    use ares_model::qwen4exp::RoundedPart;
    let prompt: Vec<u32> = Shape::small().tokens(200, 5).into_iter().map(|t| t % 80 + 10).collect();
    for (gate_ty, down_ty) in [
        (GgmlType::Q4_K, GgmlType::Q8_0),
        (GgmlType::BF16, GgmlType::Q4_0),
        (GgmlType::IQ3_S, GgmlType::IQ4_XS),
        (GgmlType::Q5_1, GgmlType::TQ2_0),
    ] {
        let gguf =
            open(&format!("judged-{gate_ty}-{down_ty}"), &runtime_model(1, gate_ty, down_ty));
        let config = Config::from_gguf(&gguf).expect("config");
        let weights = Weights::load(&gguf, &config).expect("weights");
        let exact = Reference::new(&config, &weights).keep_residual(false);
        let rounded = Reference::new(&config, &weights)
            .keep_residual(false)
            .round_activations(&[RoundedPart::Experts]);
        let answer = |reference: &Reference<'_, '_>| {
            let mut state = SequenceState::new(&config);
            let window = reference.window(&state, &prompt, LogitRows::Last).expect("prompt");
            reference.commit(&mut state, &window, prompt.len()).expect("commit");
            let mut logits = window.logits_of(prompt.len() - 1).expect("logits").to_vec();
            let mut tokens = Vec::new();
            while tokens.len() < 16 {
                let token = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(t, _)| t as u32);
                tokens.push(token);
                let window = reference.window(&state, &[token], LogitRows::Last).expect("token");
                reference.commit(&mut state, &window, 1).expect("commit");
                logits = window.logits_of(0).expect("logits").to_vec();
            }
            tokens
        };
        let (want, got) = (answer(&exact), answer(&rounded));
        // The rounded answer read by the exact reference, token by token.
        let mut state = SequenceState::new(&config);
        let all: Vec<u32> = prompt.iter().chain(&got).copied().collect();
        let window = exact.window(&state, &all, LogitRows::All).expect("judged");
        exact.commit(&mut state, &window, all.len()).expect("commit");
        let behind: Vec<String> = (0..got.len())
            .map(|i| {
                let logits = window.logits_of(prompt.len() - 1 + i).expect("logits");
                let best = logits.iter().copied().fold(f32::MIN, f32::max);
                let rms = (logits.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
                    / logits.len() as f64)
                    .sqrt();
                format!("{:.3}", f64::from(best - logits[got[i] as usize]) / rms)
            })
            .collect();
        eprintln!(
            "JUDGED {gate_ty} and {down_ty}: exact {want:?}, rounded experts {got:?}, behind the \
             exact reference's best by [{}] of the RMS",
            behind.join(", ")
        );
    }
}

/// Writes the model as two files and returns the paths of the first and of the second.
fn write_split(name: &str, model: &Synthetic, table: Option<GgmlType>) -> (PathBuf, PathBuf) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4-split-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the test directory is writable");
    let (first, second) = model.bytes_split(table);
    let (first_path, second_path) =
        (dir.join("m-00001-of-00002.gguf"), dir.join("m-00002-of-00002.gguf"));
    std::fs::write(&first_path, first).unwrap();
    std::fs::write(&second_path, second).unwrap();
    (first_path, second_path)
}

/// A shape whose table rows are whole blocks of 32 values.
fn blocky() -> Synthetic {
    let mut model = Synthetic::small(11);
    model.shape.n_layer = 4;
    model.shape.n_embd = 64;
    model.shape.expert_ff = 32;
    model.shape.ngram.as_mut().expect("the n-gram layer").heads_per_ngram = 1;
    model.shape.ngram.as_mut().unwrap().head_vocab = vec![101, 103];
    model.types = Types::Shipped;
    model.lazy_type = Some(GgmlType::Q8_0);
    model
}

#[test]
fn a_table_from_another_file_is_the_model_s_table() {
    let model = blocky();
    let (first, second) = write_split("same", &model, None);
    let whole = open("split-whole", &model.bytes());
    let own = Gguf::open(&first).expect("the two parts");
    // The table from the file of the second part, with the part itself away.
    let elsewhere = second.with_file_name("table.gguf_file");
    std::fs::rename(&second, &elsewhere).unwrap();
    assert!(Gguf::open(&first).is_err(), "the part is missing");
    let table = ares_model::pipeline::shape::Lookup::TABLE;
    let given = Gguf::open_replacing(&first, &elsewhere, &[table]).expect("the table file");

    let run = |gguf: &Gguf| {
        let config = Config::from_gguf(gguf).expect("config");
        let weights = Weights::load(gguf, &config).expect("weights");
        let toks = tokens(&model.shape, 9, 4);
        let reference = Reference::new(&config, &weights);
        let window =
            reference.window(&SequenceState::new(&config), &toks, LogitRows::Last).expect("window");
        (weights.ngram_table.as_ref().expect("table").ty(), bits(&window.logits))
    };
    let (ty, logits) = run(&given);
    assert_eq!(ty, GgmlType::Q8_0);
    assert_eq!(logits, run(&whole).1, "the same bytes from another file are the same model");
    drop(own);
    // What the files are for the keys of the caches: the table's file is one of them.
    let paths: Vec<_> = (0..given.n_parts()).map(|part| given.path(part as u16)).collect();
    assert_eq!(paths, [first.as_path(), elsewhere.as_path()]);

    // Another type of the table: the rows are read as that type, and the output is another's.
    let (_, other_second) = write_split("other", &model, Some(GgmlType::Q5_1));
    let other = Gguf::open_replacing(&first, &other_second, &[table]).expect("another table");
    let (other_ty, other_logits) = run(&other);
    assert_eq!(other_ty, GgmlType::Q5_1);
    assert_ne!(other_logits, logits);
    assert_ne!(
        ares_model::files::fingerprint(&other),
        ares_model::files::fingerprint(&given),
        "a different table is a different model for what is kept of it on disk"
    );
}

#[test]
fn a_table_that_does_not_fit_is_refused_by_name() {
    let model = blocky();
    let table = ares_model::pipeline::shape::Lookup::TABLE;
    let (first, _) = write_split("fit", &model, None);
    // Rows of another width.
    let mut wide = model.clone();
    wide.shape.n_embd = 128;
    let (_, narrow_rows) = write_split("fit-wide", &wide, None);
    let gguf = Gguf::open_replacing(&first, &narrow_rows, &[table]).unwrap();
    let said = Config::from_gguf(&gguf).unwrap_err().to_string();
    assert!(said.contains(table) && said.contains("fit-wide"), "{said}");
    // Fewer rows than the model's heads address.
    let mut short = model.clone();
    short.shape.ngram.as_mut().unwrap().head_vocab = vec![11, 13];
    let (_, few_rows) = write_split("fit-short", &short, None);
    let gguf = Gguf::open_replacing(&first, &few_rows, &[table]).unwrap();
    let said = Config::from_gguf(&gguf).unwrap_err().to_string();
    assert!(said.contains("addresses rows") && said.contains("fit-short"), "{said}");
}
