//! The `deepseek41` configuration on small headers: every field of the
//! description, its optional Engram and DSpark parts, and every refusal.
//! The real part 1 header is in `deepseek41_real.rs`.

use std::path::PathBuf;

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::deepseek41::Error;
use ares_model::deepseek41::{Config, Gating};
use ares_model::files::FileError;

type Entries = Vec<(String, Val)>;

#[derive(Clone, Debug)]
enum Val {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    U32s(Vec<u32>),
    U64s(Vec<u64>),
    F32s(Vec<f32>),
    Strs(Vec<String>),
}

fn set(entries: &mut Entries, key: &str, value: Val) {
    match entries.iter_mut().find(|(name, _)| name == key) {
        Some((_, old)) => *old = value,
        None => entries.push((key.to_owned(), value)),
    }
}

fn remove(entries: &mut Entries, key: &str) {
    entries.retain(|(name, _)| name != key);
}

fn remove_prefix(entries: &mut Entries, prefix: &str) {
    entries.retain(|(name, _)| !name.starts_with(prefix));
}

fn build(entries: &Entries) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    for (key, value) in entries {
        b = match value {
            Val::U32(x) => b.u32(key, *x),
            Val::U64(x) => b.u64(key, *x),
            Val::F32(x) => b.f32(key, *x),
            Val::Bool(x) => b.bool(key, *x),
            Val::Str(x) => b.str(key, x),
            Val::U32s(x) => b.u32_array(key, x),
            Val::U64s(x) => b.u64_array(key, x),
            Val::F32s(x) => b.f32_array(key, x),
            Val::Strs(x) => b.str_array(key, x),
        };
    }
    b.build()
}

fn open(name: &str, entries: &Entries) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-{name}.gguf"));
    std::fs::write(&path, build(entries)).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn load(name: &str, entries: &Entries) -> Config {
    let gguf = open(name, entries);
    Config::from_gguf(&gguf).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn refused(name: &str, entries: &Entries) -> Error {
    Config::from_gguf(&open(name, entries)).expect_err("the configuration is refused")
}

fn header() -> Entries {
    let mut e: Entries = Vec::new();
    let mut put = |key: &str, value: Val| e.push((key.to_owned(), value));

    put("general.architecture", Val::Str("deepseek41".into()));
    put("deepseek41.block_count", Val::U32(5));
    put("deepseek41.context_length", Val::U32(1024));
    put("deepseek41.embedding_length", Val::U32(32));
    put("deepseek41.embedding_length_out", Val::U32(64));
    put("deepseek41.attention.head_count", Val::U32(4));
    put("deepseek41.attention.head_count_kv", Val::U32(1));
    put("deepseek41.attention.key_length", Val::U32(32));
    put("deepseek41.attention.value_length", Val::U32(32));
    put("deepseek41.rope.dimension_count", Val::U32(8));
    put("deepseek41.rope.freq_base", Val::F32(10_000.0));
    put("deepseek41.rope.scaling.type", Val::Str("yarn".into()));
    put("deepseek41.rope.scaling.factor", Val::F32(16.0));
    put("deepseek41.rope.scaling.original_context_length", Val::U32(64));
    put("deepseek41.rope.scaling.yarn_beta_fast", Val::F32(32.0));
    put("deepseek41.rope.scaling.yarn_beta_slow", Val::F32(1.0));
    put("deepseek41.attention.layer_norm_rms_epsilon", Val::F32(1e-20));
    put("deepseek41.attention.sliding_window", Val::U32(16));
    put("deepseek41.attention.q_lora_rank", Val::U32(8));
    put("deepseek41.attention.output_group_count", Val::U32(2));
    put("deepseek41.attention.output_lora_rank", Val::U32(4));
    put("deepseek41.attention.compress_ratios", Val::U32s(vec![0, 2, 2, 1, 1]));
    put("deepseek41.attention.compress_rope_freq_base", Val::F32(160_000.0));
    put("deepseek41.attention.kv_source_layers", Val::U32s(vec![1, 3]));
    put("deepseek41.attention.indexer.head_count", Val::U32(2));
    put("deepseek41.attention.indexer.key_length", Val::U32(32));
    put("deepseek41.attention.indexer.top_k", Val::U32(4));
    put("deepseek41.attention.indexer.source_layers", Val::U32s(vec![1, 3, 4]));
    put("deepseek41.attention.indexer.candidate_source_layer", Val::U32(3));
    put("deepseek41.attention.indexer.candidate_top_k_blocks", Val::U32(4));
    put("deepseek41.attention.indexer.candidate_block_size", Val::U32(2));
    put("deepseek41.expert_count", Val::U32(8));
    put("deepseek41.expert_used_count", Val::U32(2));
    put("deepseek41.expert_feed_forward_length", Val::U32(16));
    put("deepseek41.expert_shared_count", Val::U32(1));
    put("deepseek41.expert_weights_scale", Val::F32(1.5));
    put("deepseek41.expert_weights_norm", Val::Bool(true));
    put("deepseek41.expert_gating_func", Val::U32(4));
    put("deepseek41.swiglu_clamp_exp", Val::F32s(vec![10.0; 5]));
    put("deepseek41.swiglu_clamp_shexp", Val::F32s(vec![10.0; 5]));
    put("deepseek41.hyper_connection.count", Val::U32(2));
    put("deepseek41.hyper_connection.sinkhorn_iterations", Val::U32(3));
    put("deepseek41.hyper_connection.epsilon", Val::F32(1e-6));
    put("deepseek41.hash_layer_count", Val::U32(0));

    put("deepseek41.ple.layers", Val::U32s(vec![0, 4]));
    put("deepseek41.ple.ngram_size", Val::U32(4));
    put("deepseek41.ple.heads_per_ngram", Val::U32(2));
    put("deepseek41.embedding_length_per_layer_input", Val::U32(8));
    put("deepseek41.ple.layer_multipliers", Val::U64s(vec![1, 2, 3, 4, 5, 6, 7, 8]));
    put(
        "deepseek41.ple.head_vocab_sizes",
        Val::U64s(vec![17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61]),
    );
    put(
        "deepseek41.ple.head_offsets",
        Val::U64s(vec![0, 17, 36, 59, 88, 119, 156, 197, 240, 287, 340, 399]),
    );
    put("deepseek41.engram.vocab_size", Val::U32(100));
    put("deepseek41.engram.pad_token_id", Val::U32(2));
    put("deepseek41.engram.compressed_vocab_size", Val::U32(16));
    put("deepseek41.engram.token_map", Val::U32s((0..32).map(|i| i % 16).collect()));

    put("deepseek41.dspark.block_size", Val::U32(2));
    put("deepseek41.dspark.noise_token_id", Val::U32(5));
    put("deepseek41.dspark.target_layers", Val::U32s(vec![2, 3]));
    put("deepseek41.dspark.markov_rank", Val::U32(4));
    put("deepseek41.dspark.expert_count", Val::U32(2));
    put("deepseek41.dspark.expert_used_count", Val::U32(1));

    let tokens: Vec<String> = (0..32).map(|i| format!("t{i}")).collect();
    put("tokenizer.ggml.tokens", Val::Strs(tokens));
    put("tokenizer.ggml.padding_token_id", Val::U32(1));
    e
}

#[test]
fn the_small_header_loads_as_described() {
    let c = load("baseline", &header());
    assert_eq!((c.n_layer, c.n_embd, c.n_vocab, c.n_ctx), (5, 32, 32, 1024));
    assert_eq!((c.hyper_connection.count, c.wide()), (2, 64));
    assert_eq!((c.hyper_connection.sinkhorn_iterations, c.hyper_connection.epsilon), (3, 1e-6));
    assert_eq!(c.rms_eps, 1e-20);

    let a = &c.attention;
    assert_eq!((a.n_head, a.n_head_kv, a.head_dim), (4, 1, 32));
    assert_eq!(a.q_dim(), 128);
    assert_eq!((a.q_lora_rank, a.output_groups, a.output_lora_rank), (8, 2, 4));
    assert_eq!(a.group_cols(), 64);
    assert_eq!((a.rope_dim, a.sliding_window), (8, 16));
    assert_eq!((a.rope_freq_base, a.compressed_rope_freq_base), (10_000.0, 160_000.0));
    assert_eq!((a.rope_scaling.factor, a.rope_scaling.original_context), (16.0, 64));
    assert_eq!((a.rope_scaling.beta_fast, a.rope_scaling.beta_slow), (32.0, 1.0));
    let ix = &a.indexer;
    assert_eq!((ix.n_head, ix.key_dim, ix.top_k), (2, 32, 4));
    assert_eq!((ix.candidate_source_layer, ix.candidate_top_k_blocks), (3, 4));
    assert_eq!(ix.candidate_block_size, 2);

    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (8, 2, 16));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm);
    assert_eq!(c.experts.gating, Gating::SqrtSoftplus);

    let layers = &c.layers;
    assert_eq!(layers.len(), 5);
    assert_eq!(layers[0].compression, 0);
    assert_eq!(layers[0].kv_source, None);
    assert_eq!(layers[0].indexer_source, None);
    assert!(layers[0].engram);
    assert_eq!(layers[1].compression, 2);
    assert_eq!(layers[1].kv_source, Some(1));
    assert_eq!(layers[1].indexer_source, Some(1));
    assert!(!layers[1].engram);
    assert!(c.is_kv_source(1) && c.is_indexer_source(1));
    assert_eq!(layers[2].kv_source, Some(1));
    assert_eq!(layers[2].indexer_source, Some(1));
    assert!(!c.is_kv_source(2) && !c.is_indexer_source(2));
    assert_eq!(layers[3].kv_source, Some(3));
    assert_eq!(layers[3].indexer_source, Some(3));
    assert!(c.is_kv_source(3) && c.is_indexer_source(3));
    assert_eq!(layers[4].compression, 1);
    assert_eq!(layers[4].kv_source, Some(3));
    assert_eq!(layers[4].indexer_source, Some(4));
    assert!(!c.is_kv_source(4) && c.is_indexer_source(4));
    assert!(layers[4].engram);
    for layer in layers {
        assert_eq!((layer.clamp_exp, layer.clamp_shexp), (10.0, 10.0));
    }

    let e = c.engram.as_ref().expect("the Engram description");
    assert_eq!(e.layers, [0, 4]);
    assert_eq!((e.ngram_size, e.heads_per_ngram, e.cols()), (4, 2, 6));
    assert_eq!(e.row_dim, 8);
    assert_eq!(e.multipliers.len(), 8);
    assert_eq!(e.head_vocab_sizes.len(), 12);
    assert_eq!(e.head_offsets.len(), 12);
    assert_eq!(e.table_rows, 460);
    assert_eq!(e.vocab_size, 100);
    assert_eq!(e.compressed_vocab_size, 16);
    assert_eq!((e.pad_token_id, e.pad_token), (2, 2));
    assert_eq!(e.token_map.len(), 32);
    assert_eq!(e.layer_index(0), Some(0));
    assert_eq!(e.layer_index(4), Some(1));
    assert_eq!(e.layer_index(2), None);

    let d = c.dspark.as_ref().expect("the DSpark description");
    assert_eq!(d.block_size, 2);
    assert_eq!(d.noise_token_id, 5);
    assert_eq!(d.target_layers, [2, 3]);
    assert_eq!((d.markov_rank, d.expert_count, d.expert_used_count), (4, 2, 1));

    // The Engram padding id is not the tokenizer's padding id.
    let gguf = open("padding", &header());
    assert_eq!(gguf.u64("tokenizer.ggml.padding_token_id"), Some(1));
    assert_eq!(c.engram.as_ref().unwrap().pad_token_id, 2);
}

#[test]
fn extra_ratio_entries_for_the_dspark_blocks_are_accepted_when_zero() {
    let mut e = header();
    set(&mut e, "deepseek41.attention.compress_ratios", Val::U32s(vec![0, 2, 2, 1, 1, 0, 0, 0]));
    let c = load("extra-ratios", &e);
    assert_eq!(c.layers.len(), 5);
    assert_eq!(c.layers[4].compression, 1);
}

#[test]
fn the_engram_and_dspark_descriptions_may_be_absent() {
    let mut e = header();
    remove_prefix(&mut e, "deepseek41.ple.");
    remove_prefix(&mut e, "deepseek41.engram.");
    remove(&mut e, "deepseek41.embedding_length_per_layer_input");
    remove_prefix(&mut e, "deepseek41.dspark.");
    let c = load("absent", &e);
    assert!(c.engram.is_none() && c.dspark.is_none());
    assert!(c.layers.iter().all(|layer| !layer.engram));
}

#[test]
fn a_key_or_value_the_implementation_does_not_know_is_refused_by_name() {
    let mut case = 0;
    let mut add = |key: &str, val: Val, why: &'static str| {
        let full = if key.starts_with("deepseek41.") {
            key.to_owned()
        } else {
            format!("deepseek41.{key}")
        };
        let mut e = header();
        set(&mut e, &full, val.clone());
        let err = match Config::from_gguf(&open(&format!("bad-{case}"), &e)) {
            Ok(_) => panic!("{key} = {val:?} was accepted"),
            Err(err) => err,
        };
        case += 1;
        let Error::File(FileError::BadKey { key: named, problem }) = &err else {
            panic!("{key}: expected BadKey, got {err}");
        };
        assert!(named.starts_with("deepseek41."), "{key}: {named}");
        assert!(named.ends_with(key), "{key}: {named}");
        assert!(
            problem.contains(why) || err.to_string().contains(why),
            "{key}: {err} does not say {why}"
        );
    };

    add("block_count", Val::U32(5000), "4096");
    add("block_count", Val::U32(0), "is 0");
    add("context_length", Val::U64(5_000_000_000), "32-bit context");
    add("embedding_length", Val::U32(0), "is 0");
    add("embedding_length", Val::U32(2_000_000), "more than 1048576");
    add("embedding_length_out", Val::U32(0), "is 0");
    add("hyper_connection.count", Val::U32(1), "at least 2 streams");
    add("hyper_connection.sinkhorn_iterations", Val::U32(0), "is 0");
    add("hyper_connection.epsilon", Val::F32(0.0), "must be positive");
    add("attention.layer_norm_rms_epsilon", Val::F32(-1.0), "must be positive");
    add("attention.sliding_window", Val::U32(0), "is 0");
    add("attention.head_count", Val::U32(0), "is 0");
    add("attention.head_count_kv", Val::U32(0), "is 0");
    add("attention.key_length", Val::U32(0), "is 0");
    add("attention.value_length", Val::U32(0), "is 0");
    add("rope.dimension_count", Val::U32(0), "is 0");
    add("rope.freq_base", Val::F32(0.0), "must be positive");
    add("rope.scaling.type", Val::Str("linear".into()), "yarn");
    add("rope.scaling.type", Val::U32(1), "not a string");
    add("rope.scaling.factor", Val::F32(0.0), "must be positive");
    add("rope.scaling.original_context_length", Val::U32(0), "is 0");
    add("rope.scaling.yarn_beta_fast", Val::F32(0.0), "must be positive");
    add("rope.scaling.yarn_beta_slow", Val::F32(0.0), "must be positive");
    add("attention.q_lora_rank", Val::U32(0), "is 0");
    add("attention.output_group_count", Val::U32(0), "is 0");
    add("attention.output_lora_rank", Val::U32(0), "is 0");
    add("attention.compress_ratios", Val::U32s(vec![0, 2, 2, 1]), "4 entries for 5 blocks");
    add("attention.compress_rope_freq_base", Val::F32(0.0), "must be positive");
    add("attention.indexer.head_count", Val::U32(0), "is 0");
    add("attention.indexer.key_length", Val::U32(0), "is 0");
    add("attention.indexer.top_k", Val::U32(0), "is 0");
    add("attention.indexer.candidate_top_k_blocks", Val::U32(0), "is 0");
    add("attention.indexer.candidate_block_size", Val::U32(0), "is 0");
    add("expert_count", Val::U32(0), "is 0");
    add("expert_used_count", Val::U32(0), "is 0");
    add("expert_feed_forward_length", Val::U32(0), "is 0");
    add("expert_shared_count", Val::U32(0), "is 0");
    add("expert_shared_count", Val::U32(2), "one shared expert");
    add("expert_weights_scale", Val::F32(0.0), "must be positive");
    add("expert_weights_norm", Val::Bool(false), "normalises");
    add("expert_weights_norm", Val::U32(1), "not a boolean");
    add("expert_gating_func", Val::U32(3), "sqrt(softplus)");
    add("expert_gating_func", Val::Str("x".into()), "not an integer");
    add("swiglu_clamp_exp", Val::F32s(vec![10.0; 4]), "4 entries for 5 blocks");
    add("swiglu_clamp_shexp", Val::F32s(vec![10.0; 4]), "4 entries for 5 blocks");
    add("swiglu_clamp_exp", Val::F32s(vec![-1.0, 10.0, 10.0, 10.0, 10.0]), "[0] is -1");
    add("swiglu_clamp_shexp", Val::F32s(vec![10.0, 10.0, 10.0, 10.0, 0.0]), "positive and finite");
    add(
        "swiglu_clamp_exp",
        Val::F32s(vec![f32::NAN, 10.0, 10.0, 10.0, 10.0]),
        "positive and finite",
    );
    add("hash_layer_count", Val::U32(1), "routed mixture");

    add("ple.layers", Val::U32s(vec![]), "has no entries");
    add("ple.ngram_size", Val::U32(1), "at least 2");
    add("ple.heads_per_ngram", Val::U32(0), "is 0");
    add("embedding_length_per_layer_input", Val::U32(0), "is 0");
    add("engram.vocab_size", Val::U32(0), "is 0");
    add("engram.compressed_vocab_size", Val::U32(0), "is 0");
    add("engram.compressed_vocab_size", Val::U64(u32::MAX as u64 + 1), "32-bit token id");

    add("dspark.block_size", Val::U32(0), "is 0");
    add("dspark.noise_token_id", Val::U32(0), "is 0");
    add("dspark.markov_rank", Val::U32(0), "is 0");
    add("dspark.expert_count", Val::U32(0), "is 0");
    add("dspark.expert_used_count", Val::U32(0), "is 0");

    // A key that is not there.
    let mut e = header();
    remove(&mut e, "deepseek41.attention.sliding_window");
    let err = refused("missing", &e);
    assert!(
        matches!(&err, Error::File(FileError::MissingKey { key })
            if key == "deepseek41.attention.sliding_window"),
        "{err}"
    );
    // A description whose keys are only partly there names the missing key.
    let mut e = header();
    remove(&mut e, "deepseek41.ple.layers");
    let err = refused("partial-engram", &e);
    assert!(
        matches!(&err, Error::File(FileError::MissingKey { key }) if key == "deepseek41.ple.layers"),
        "{err}"
    );
    let mut e = header();
    remove(&mut e, "deepseek41.dspark.block_size");
    let err = refused("partial-dspark", &e);
    assert!(
        matches!(&err, Error::File(FileError::MissingKey { key })
            if key == "deepseek41.dspark.block_size"),
        "{err}"
    );
    // A key nobody knows.
    let mut e = header();
    e.push(("deepseek41.something_new".into(), Val::U32(1)));
    let err = refused("unknown", &e);
    assert!(
        matches!(&err, Error::File(FileError::UnknownKey { key, .. })
            if key == "deepseek41.something_new"),
        "{err}"
    );
    // Another architecture.
    let mut e = header();
    set(&mut e, "general.architecture", Val::Str("other".into()));
    let err = refused("architecture", &e);
    assert!(matches!(&err, Error::File(FileError::Architecture { .. })), "{err}");
}

#[test]
fn relations_between_keys_are_refused_with_a_sentence_each() {
    let cases: Vec<(&str, Val, &str)> = vec![
        ("deepseek41.embedding_length_out", Val::U32(32), "embedding_length_out is 32"),
        ("deepseek41.attention.head_count_kv", Val::U32(2), "one shared key/value row"),
        ("deepseek41.attention.value_length", Val::U32(16), "value_length is 16"),
        ("deepseek41.rope.dimension_count", Val::U32(9), "must be even"),
        ("deepseek41.rope.dimension_count", Val::U32(64), "at most the head width 32"),
        ("deepseek41.attention.output_group_count", Val::U32(3), "cannot be split"),
        ("deepseek41.attention.output_group_count", Val::U32(8), "cannot be grouped"),
        (
            "deepseek41.attention.indexer.key_length",
            Val::U32(4),
            "more than the indexer key width 4",
        ),
        (
            "deepseek41.attention.compress_ratios",
            Val::U32s(vec![0, 3, 2, 1, 1]),
            "knows 0, 1 and 2",
        ),
        (
            "deepseek41.attention.compress_ratios",
            Val::U32s(vec![0, 2, 2, 1, 1, 2]),
            "beyond block_count 5",
        ),
        (
            "deepseek41.attention.compress_ratios",
            Val::U32s(vec![2, 2, 2, 1, 1]),
            "before any source layer",
        ),
        (
            "deepseek41.attention.compress_ratios",
            Val::U32s(vec![0, 2, 1, 1, 1]),
            "K and V source layer 1 has 2",
        ),
        ("deepseek41.attention.kv_source_layers", Val::U32s(vec![3, 1]), "strictly increasing"),
        ("deepseek41.attention.kv_source_layers", Val::U32s(vec![1, 5]), "names layer 5, beyond 5"),
        ("deepseek41.attention.kv_source_layers", Val::U32s(vec![0, 3]), "compression ratio 0"),
        (
            "deepseek41.attention.kv_source_layers",
            Val::U32s(vec![2, 3]),
            "not an indexer source layer",
        ),
        ("deepseek41.attention.indexer.candidate_source_layer", Val::U32(5), "beyond 5"),
        (
            "deepseek41.attention.indexer.source_layers",
            Val::U32s(vec![1, 4, 3]),
            "strictly increasing",
        ),
        (
            "deepseek41.attention.indexer.source_layers",
            Val::U32s(vec![1, 3, 7]),
            "names layer 7, beyond 5",
        ),
        (
            "deepseek41.attention.indexer.source_layers",
            Val::U32s(vec![0, 1, 3]),
            "compression ratio 0",
        ),
        (
            "deepseek41.attention.indexer.candidate_source_layer",
            Val::U32(2),
            "not an indexer source layer",
        ),
        ("deepseek41.expert_used_count", Val::U32(9), "more than expert_count 8"),
        ("deepseek41.ple.layers", Val::U32s(vec![0, 7]), "beyond 5"),
        ("deepseek41.ple.layers", Val::U32s(vec![4, 0]), "strictly increasing"),
        (
            "deepseek41.ple.layer_multipliers",
            Val::U64s(vec![1, 2, 3, 4]),
            "entries for 2 layers of 4-grams",
        ),
        (
            "deepseek41.ple.head_vocab_sizes",
            Val::U64s(vec![17, 19, 23]),
            "entries for 2 layers x 6 columns",
        ),
        (
            "deepseek41.ple.head_offsets",
            Val::U64s(vec![0, 18, 36, 59, 88, 119, 156, 197, 240, 287, 340, 399]),
            "sum of the vocabularies before it is 17",
        ),
        (
            "deepseek41.ple.head_vocab_sizes",
            Val::U64s(vec![17, 19, 23, 29, 31, 0, 41, 43, 47, 53, 59, 61]),
            "is 0",
        ),
        (
            "deepseek41.engram.token_map",
            Val::U32s((0..31).map(|i| i % 16).collect()),
            "entries for a vocabulary of 32",
        ),
        (
            "deepseek41.engram.token_map",
            Val::U32s((0..32).map(|i| if i == 0 { 16 } else { i % 16 }).collect()),
            "beyond engram.compressed_vocab_size 16",
        ),
        (
            "deepseek41.engram.token_map",
            Val::U64s((0..32).map(|i| if i == 0 { u32::MAX as u64 + 1 } else { i % 16 }).collect()),
            "not a compressed token id",
        ),
        ("deepseek41.engram.pad_token_id", Val::U64(32), "outside the vocabulary of 32"),
        ("deepseek41.dspark.noise_token_id", Val::U32(32), "outside the vocabulary of 32"),
        ("deepseek41.dspark.target_layers", Val::U32s(vec![]), "has no entries"),
        ("deepseek41.dspark.target_layers", Val::U32s(vec![2, 5]), "names layer 5, beyond 5"),
        ("deepseek41.dspark.expert_used_count", Val::U32(3), "more than dspark.expert_count 2"),
    ];
    for (i, (key, val, why)) in cases.into_iter().enumerate() {
        let mut e = header();
        set(&mut e, key, val);
        let err = refused(&format!("relation-{i}"), &e);
        assert!(matches!(&err, Error::Inconsistent { .. }), "{key}: {err}");
        assert!(err.to_string().contains(why), "{key}: {err} does not say {why}");
    }

    // A candidate consumer of another compression ratio: a new source pair
    // after the candidate source keeps the layer loop happy.
    let mut e = header();
    set(&mut e, "deepseek41.attention.compress_ratios", Val::U32s(vec![0, 2, 2, 1, 2]));
    set(&mut e, "deepseek41.attention.kv_source_layers", Val::U32s(vec![1, 3, 4]));
    let err = refused("relation-candidate-ratio", &e);
    assert!(matches!(&err, Error::Inconsistent { .. }), "{err}");
    assert!(err.to_string().contains("candidate mask is shared across one ratio"), "{err}");
}
