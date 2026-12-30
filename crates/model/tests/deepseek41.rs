//! The `deepseek41` configuration on small headers: every field of the
//! description, its optional Engram and DSpark parts, and every refusal.
//! The real part 1 header is in `deepseek41_real.rs`.

use std::collections::HashSet;
use std::path::PathBuf;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::deepseek41::Error;
use ares_model::deepseek41::reference::{EngramToken, engram_hash};
use ares_model::deepseek41::{Config, Gating, Weights};
use ares_model::files::FileError;
use ares_model::pipeline::shape::{HashedTokens, Lookup};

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

    // Token id 0 is a valid DSpark noise token (BOS).
    let mut e = header();
    set(&mut e, "deepseek41.dspark.noise_token_id", Val::U32(0));
    let c = load("noise-zero", &e);
    assert_eq!(c.dspark.as_ref().expect("DSpark").noise_token_id, 0);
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
    // A header without a tensor needs the tokenizer's token list for its vocabulary.
    let mut e = header();
    remove(&mut e, "tokenizer.ggml.tokens");
    let err = refused("missing-vocabulary", &e);
    assert!(
        matches!(&err, Error::File(FileError::MissingKey { key })
            if key == "tokenizer.ggml.tokens"),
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
        ("deepseek41.attention.indexer.top_k", Val::U32(9), "more than the 8 cells"),
        (
            "deepseek41.rope.scaling.yarn_beta_fast",
            Val::F32(0.5),
            "below rope.scaling.yarn_beta_slow",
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
            "deepseek41.ple.head_vocab_sizes",
            Val::U64s(vec![17, 1, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61]),
            "is 1, it must be at least 2",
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
        ("deepseek41.dspark.target_layers", Val::U32s(vec![2, 2]), "must be strictly increasing"),
        ("deepseek41.dspark.target_layers", Val::U32s(vec![3, 2]), "must be strictly increasing"),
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

    // An Engram table whose rows pass i32 is refused, naming the head.
    let mut e = header();
    let mut vocab = vec![2u64; 12];
    let mut offsets = vec![0u64; 12];
    vocab[0] = i32::MAX as u64;
    offsets[1] = i32::MAX as u64;
    set(&mut e, "deepseek41.ple.head_vocab_sizes", Val::U64s(vocab));
    set(&mut e, "deepseek41.ple.head_offsets", Val::U64s(offsets));
    let err = refused("relation-engram-overflow", &e);
    assert!(matches!(&err, Error::Inconsistent { .. }), "{err}");
    assert!(err.to_string().contains("head 1 ends at row"), "{err}");
    assert!(err.to_string().contains("beyond the 32-bit row count"), "{err}");
}

/// The metadata of the real UD-IQ2_XXS header, without its token list so that
/// the vocabulary comes from the embedding table the golden list describes.
fn real_header() -> Entries {
    let mut e = header();
    remove(&mut e, "tokenizer.ggml.tokens");
    set(&mut e, "deepseek41.block_count", Val::U32(40));
    set(&mut e, "deepseek41.context_length", Val::U32(1_048_576));
    set(&mut e, "deepseek41.embedding_length", Val::U32(5120));
    set(&mut e, "deepseek41.embedding_length_out", Val::U32(20480));
    set(&mut e, "deepseek41.attention.head_count", Val::U32(64));
    set(&mut e, "deepseek41.attention.key_length", Val::U32(512));
    set(&mut e, "deepseek41.attention.value_length", Val::U32(512));
    set(&mut e, "deepseek41.rope.dimension_count", Val::U32(64));
    set(&mut e, "deepseek41.rope.scaling.original_context_length", Val::U32(65_536));
    set(&mut e, "deepseek41.attention.sliding_window", Val::U32(128));
    set(&mut e, "deepseek41.attention.q_lora_rank", Val::U32(1280));
    set(&mut e, "deepseek41.attention.output_group_count", Val::U32(8));
    set(&mut e, "deepseek41.attention.output_lora_rank", Val::U32(1024));
    let ratios: Vec<u32> = [0, 0].into_iter().chain([2; 18]).chain([1; 20]).chain([0; 3]).collect();
    set(&mut e, "deepseek41.attention.compress_ratios", Val::U32s(ratios));
    set(&mut e, "deepseek41.attention.kv_source_layers", Val::U32s(vec![2, 8, 14, 20]));
    set(&mut e, "deepseek41.attention.indexer.head_count", Val::U32(32));
    set(&mut e, "deepseek41.attention.indexer.key_length", Val::U32(128));
    set(&mut e, "deepseek41.attention.indexer.top_k", Val::U32(512));
    set(
        &mut e,
        "deepseek41.attention.indexer.source_layers",
        Val::U32s(vec![2, 8, 14, 20, 24, 28, 32, 36]),
    );
    set(&mut e, "deepseek41.attention.indexer.candidate_source_layer", Val::U32(20));
    set(&mut e, "deepseek41.attention.indexer.candidate_top_k_blocks", Val::U32(2048));
    set(&mut e, "deepseek41.attention.indexer.candidate_block_size", Val::U32(8));
    set(&mut e, "deepseek41.expert_count", Val::U32(384));
    set(&mut e, "deepseek41.expert_used_count", Val::U32(6));
    set(&mut e, "deepseek41.expert_feed_forward_length", Val::U32(2304));
    set(&mut e, "deepseek41.swiglu_clamp_exp", Val::F32s(vec![10.0; 40]));
    set(&mut e, "deepseek41.swiglu_clamp_shexp", Val::F32s(vec![10.0; 40]));
    set(&mut e, "deepseek41.hyper_connection.count", Val::U32(4));
    set(&mut e, "deepseek41.hyper_connection.sinkhorn_iterations", Val::U32(20));
    set(&mut e, "deepseek41.ple.layers", Val::U32s(vec![1, 14]));
    set(&mut e, "deepseek41.ple.ngram_size", Val::U32(4));
    set(&mut e, "deepseek41.ple.heads_per_ngram", Val::U32(8));
    set(&mut e, "deepseek41.embedding_length_per_layer_input", Val::U32(256));
    set(
        &mut e,
        "deepseek41.ple.layer_multipliers",
        Val::U64s(vec![
            76632096046245,
            4839876093313,
            35959672319349,
            73987337458391,
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591,
        ]),
    );
    set(
        &mut e,
        "deepseek41.ple.head_offsets",
        Val::U64s(vec![
            0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697, 128000880,
            144001069, 160001276, 176001487, 192001740, 208002017, 224002306, 240002613, 256002934,
            272003273, 288003654, 304004047, 320004446, 336004849, 352005258, 368005705, 384006168,
            400006645, 416007132, 432007631, 448008138, 464008649, 480009222, 496009831, 512010458,
            528011125, 544011794, 560012487, 576013184, 592013895, 608014624, 624015383, 640016152,
            656016933, 672017732, 688018545, 704019364, 720020205, 736021082, 752021961,
        ]),
    );
    set(
        &mut e,
        "deepseek41.ple.head_vocab_sizes",
        Val::U64s(vec![
            16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
            16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
            16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
            16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
            16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
            16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
        ]),
    );
    set(&mut e, "deepseek41.engram.vocab_size", Val::U32(16_000_000));
    set(&mut e, "deepseek41.engram.compressed_vocab_size", Val::U32(99_092));
    // The golden test needs only the real token map's length (129 280); its
    // values are made up.
    set(
        &mut e,
        "deepseek41.engram.token_map",
        Val::U32s((0..129_280u32).map(|i| i % 99_092).collect()),
    );
    set(&mut e, "deepseek41.dspark.block_size", Val::U32(5));
    set(&mut e, "deepseek41.dspark.noise_token_id", Val::U32(128_799));
    set(&mut e, "deepseek41.dspark.target_layers", Val::U32s(vec![37, 38, 39]));
    set(&mut e, "deepseek41.dspark.markov_rank", Val::U32(256));
    set(&mut e, "deepseek41.dspark.expert_count", Val::U32(128));
    set(&mut e, "deepseek41.dspark.expert_used_count", Val::U32(3));
    e
}

#[derive(Clone, Debug)]
struct GoldenTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
}

fn golden_tensors() -> Vec<GoldenTensor> {
    let text = include_str!("golden/deepseek41-tensors.txt");
    let mut tensors = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("TENSOR ") else { continue };
        let (name, rest) = rest.split_once(" [").expect("a tensor's dims");
        let (dims, rest) = rest.split_once("] type ").expect("a tensor's type");
        let dims: Vec<u64> = dims.split(", ").map(|d| d.parse().expect("a dimension")).collect();
        let id: u32 = rest.trim().parse().expect("a type id");
        let ty = GgmlType::from_id(id).expect("a known type");
        tensors.push(GoldenTensor { name: name.to_owned(), dims, ty });
    }
    tensors
}

fn put_str(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn put_value(out: &mut Vec<u8>, value: &Val) {
    match value {
        Val::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Val::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Val::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Val::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*x));
        }
        Val::Str(x) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, x.as_bytes());
        }
        Val::U32s(x) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            for v in x {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Val::U64s(x) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            for v in x {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Val::F32s(x) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            for v in x {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Val::Strs(x) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(x.len() as u64).to_le_bytes());
            for v in x {
                put_str(out, v.as_bytes());
            }
        }
    }
}

fn align32(x: u64) -> u64 {
    (x + 31) & !31
}

/// A hollow model file with `metadata` and the tensors of `tensors` (their
/// shapes and types, all zeros): enough for the weight table to check every
/// name and shape without allocating the weights.
fn hollow(metadata: &Entries, tensors: &[GoldenTensor]) -> Gguf {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        put_str(&mut header, key.as_bytes());
        put_value(&mut header, value);
    }
    let mut offset = 0u64;
    for tensor in tensors {
        put_str(&mut header, tensor.name.as_bytes());
        header.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in &tensor.dims {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&tensor.ty.id().to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        let values = tensor.dims.iter().try_fold(1u64, |a, &b| a.checked_mul(b)).expect("values");
        let size = tensor.ty.bytes_for(values).expect("a size");
        offset = align32(offset + size);
    }
    let data_start = align32(header.len() as u64);
    Gguf::hollow(&header, data_start + offset).expect("a hollow model header")
}

#[test]
fn every_tensor_of_the_real_files_has_a_role_and_every_role_has_a_tensor() {
    let tensors = golden_tensors();
    assert_eq!(tensors.len(), 1043);
    let mut names = HashSet::new();
    for tensor in &tensors {
        assert!(names.insert(tensor.name.as_str()), "{} twice", tensor.name);
    }
    let gguf = hollow(&real_header(), &tensors);
    let config = Config::from_gguf(&gguf).expect("the real description");
    let weights = Weights::load(&gguf, &config).expect("every tensor is taken by its role");
    assert_eq!(weights.layers.len(), 40);
    assert!(weights.engram_table.is_some());
    assert!(weights.layers[1].engram.is_some() && weights.layers[14].engram.is_some());
    assert!(weights.layers[0].engram.is_none());
    assert!(weights.layers[2].compressor.as_ref().is_some_and(|c| c.gate.is_some()));
    assert!(weights.layers[20].compressor.as_ref().is_some_and(|c| c.gate.is_none()));
    assert!(weights.layers[24].compressor.is_none());
    assert!(weights.layers[24].indexer.as_ref().is_some_and(|i| i.k.is_none()));
    assert!(weights.layers[2].indexer.as_ref().is_some_and(|i| i.k.is_some()));
    assert!(weights.layers[3].indexer.is_none());
    assert_eq!(weights.layers[0].moe.gate_exps.n_expert(), 384);
}

#[test]
fn a_missing_wrongly_shaped_or_unknown_tensor_is_refused_by_name() {
    let base = golden_tensors();

    let mut golden = base.clone();
    golden.retain(|t| t.name != "blk.3.attn_norm.weight");
    let gguf = hollow(&real_header(), &golden);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = Weights::load(&gguf, &config).unwrap_err();
    assert!(
        matches!(&e, Error::File(FileError::MissingTensor { name })
            if name == "blk.3.attn_norm.weight"),
        "{e}"
    );

    let mut golden = base.clone();
    let tensor = golden.iter_mut().find(|t| t.name == "blk.3.attn_output_a.weight").unwrap();
    tensor.dims = vec![4096, 4096];
    let gguf = hollow(&real_header(), &golden);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = Weights::load(&gguf, &config).unwrap_err();
    assert!(
        matches!(&e, Error::File(FileError::TensorShape { name, found, expected })
            if name == "blk.3.attn_output_a.weight"
                && found == &[4096, 4096]
                && expected == &[4096, 8192]),
        "{e}"
    );

    let mut golden = base.clone();
    golden.push(GoldenTensor {
        name: "blk.3.not_a_tensor.weight".into(),
        dims: vec![32],
        ty: GgmlType::F32,
    });
    let gguf = hollow(&real_header(), &golden);
    let config = Config::from_gguf(&gguf).expect("config");
    let e = Weights::load(&gguf, &config).unwrap_err();
    assert!(
        matches!(&e, Error::File(FileError::UnexpectedTensor { name, .. })
            if name == "blk.3.not_a_tensor.weight"),
        "{e}"
    );

    // The Engram table may lie beside the model's shards: without the tensor
    // the table still has no role, and its absence is not an error.
    let mut golden = base;
    golden.retain(|t| t.name != "per_layer_token_embd.weight");
    let gguf = hollow(&real_header(), &golden);
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("the table is beside the shards");
    assert!(weights.engram_table.is_none());
}

fn open_bytes(name: &str, bytes: &[u8]) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("deepseek41-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

#[test]
fn the_made_up_file_reads_back_as_the_description_it_was_made_from() {
    use ares_model::deepseek41::synthetic::{Shape, Synthetic};
    let shape = Shape::tiny();
    let model = Synthetic::tiny(1);
    let bytes = model.bytes();
    assert_eq!(bytes, Synthetic::tiny(1).bytes());
    assert_ne!(bytes, Synthetic::tiny(2).bytes());
    let gguf = open_bytes("tiny", &bytes);
    let c = Config::from_gguf(&gguf).expect("the made-up configuration");
    assert_eq!((c.n_layer, c.n_embd, c.n_vocab, c.n_ctx), (8, 64, 97, 2048));
    assert_eq!((c.hyper_connection.count, c.wide()), (9, 576));
    assert_eq!(c.hyper_connection.sinkhorn_iterations, shape.sinkhorn_iterations);
    assert_eq!(c.hyper_connection.epsilon, 1e-6);
    assert_eq!(c.rms_eps, 1e-5);

    let a = &c.attention;
    assert_eq!((a.n_head, a.n_head_kv, a.head_dim), (12, 1, 40));
    assert_eq!((a.rope_dim, a.q_lora_rank), (16, 20));
    assert_eq!((a.output_groups, a.output_lora_rank), (4, 14));
    assert_eq!((a.q_dim(), a.group_cols()), (480, 120));
    assert_eq!(a.sliding_window, 11);
    assert_eq!((a.rope_freq_base, a.compressed_rope_freq_base), (10_000.0, 160_000.0));
    assert_eq!((a.rope_scaling.factor, a.rope_scaling.original_context), (16.0, 512));
    assert_eq!((a.rope_scaling.beta_fast, a.rope_scaling.beta_slow), (32.0, 2.0));
    let ix = &a.indexer;
    assert_eq!((ix.n_head, ix.key_dim, ix.top_k), (10, 24, 23));
    assert_eq!((ix.candidate_source_layer, ix.candidate_top_k_blocks), (5, 6));
    assert_eq!(ix.candidate_block_size, 17);

    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (31, 13, 18));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm);
    assert_eq!(c.experts.gating, Gating::SqrtSoftplus);

    let compression: Vec<usize> = c.layers.iter().map(|l| l.compression).collect();
    assert_eq!(compression, [0, 0, 2, 2, 2, 1, 1, 1]);
    let kv: Vec<Option<usize>> = c.layers.iter().map(|l| l.kv_source).collect();
    assert_eq!(kv, [None, None, Some(2), Some(2), Some(2), Some(5), Some(5), Some(5)]);
    let indexer: Vec<Option<usize>> = c.layers.iter().map(|l| l.indexer_source).collect();
    assert_eq!(indexer, [None, None, Some(2), Some(2), Some(2), Some(5), Some(5), Some(7)]);
    assert!(c.is_kv_source(2) && c.is_kv_source(5));
    assert!(!c.is_kv_source(7) && c.is_indexer_source(7));
    let engram: Vec<bool> = c.layers.iter().map(|l| l.engram).collect();
    assert_eq!(engram, [false, true, false, false, true, false, false, false]);
    for (at, layer) in c.layers.iter().enumerate() {
        assert_eq!(layer.clamp_exp, shape.layers[at].clamp_exp);
        assert_eq!(layer.clamp_shexp, shape.layers[at].clamp_shexp);
    }

    let e = c.engram.as_ref().expect("Engram");
    assert_eq!(e.layers, [1, 4]);
    assert_eq!((e.ngram_size, e.heads_per_ngram, e.cols()), (3, 7, 14));
    assert_eq!(e.row_dim, 22);
    assert_eq!(e.multipliers.len(), 2 * 3);
    assert_eq!(e.head_vocab_sizes.len(), 2 * 14);
    assert_eq!(e.head_offsets.len(), 2 * 14);
    assert_eq!(e.head_vocab_sizes[0], 100);
    assert_eq!(e.head_offsets[1], 100);
    assert_eq!(e.table_rows, shape.engram_table_rows());
    assert_eq!(e.table_rows, 3_178);
    assert_eq!(e.vocab_size, 400);
    assert_eq!(e.compressed_vocab_size, 50);
    assert_eq!(e.pad_token_id, 41);
    assert_eq!(e.pad_token, 41);
    assert_eq!(e.token_map.len(), 97);

    let d = c.dspark.as_ref().expect("DSpark");
    assert_eq!(d.block_size, 15);
    assert_eq!(d.noise_token_id, 71);
    assert_eq!(d.target_layers, [6, 7]);
    assert_eq!((d.markov_rank, d.expert_count, d.expert_used_count), (30, 25, 19));

    let w = Weights::load(&gguf, &c).expect("the made-up weights");
    assert_eq!(w.layers.len(), 8);
    let table = w.engram_table.as_ref().expect("the Engram table");
    assert_eq!((table.rows(), table.cols()), (3_178, 22));
    assert!(w.layers[2].compressor.as_ref().is_some_and(|c| c.gate.is_some()));
    assert!(w.layers[5].compressor.as_ref().is_some_and(|c| c.gate.is_none()));
    assert!(w.layers[0].compressor.is_none());
    assert!(w.layers[2].indexer.as_ref().is_some_and(|i| i.k.is_some()));
    assert!(w.layers[7].indexer.as_ref().is_some_and(|i| i.k.is_none()));
    assert!(w.layers[3].indexer.is_none());
    assert!(w.layers[1].engram.is_some() && w.layers[4].engram.is_some());
    assert!(w.layers[0].engram.is_none());
    assert_eq!(w.layers[0].moe.gate_exps.n_expert(), 31);
}

#[test]
fn a_made_up_file_without_engram_or_dspark_loads() {
    use ares_model::deepseek41::synthetic::{Shape, Synthetic};
    let mut shape = Shape::tiny();
    for layer in &mut shape.layers {
        layer.engram = false;
    }
    shape.dspark = None;
    let model = Synthetic { shape, seed: 2 };
    let gguf = open_bytes("tiny-plain", &model.bytes());
    let c = Config::from_gguf(&gguf).expect("config");
    assert!(c.engram.is_none() && c.dspark.is_none());
    assert!(c.lookup(GgmlType::F32).is_none());
    assert!(c.layers.iter().all(|l| !l.engram));
    let w = Weights::load(&gguf, &c).expect("weights");
    assert!(w.engram_table.is_none());
    assert!(w.layers.iter().all(|l| l.engram.is_none()));
}

#[test]
fn the_made_up_file_refuses_a_missing_wrongly_shaped_or_unknown_tensor() {
    use ares_model::deepseek41::synthetic::Synthetic;
    let model = Synthetic::tiny(1);
    let load = |name: &str, bytes: &[u8]| {
        let gguf = open_bytes(name, bytes);
        let config = Config::from_gguf(&gguf).expect("config");
        Weights::load(&gguf, &config).map(|_| ()).unwrap_err()
    };

    let bytes = model.bytes();
    let mut missing = bytes.clone();
    let missing_name = b"blk.3.attn_norm.weight";
    let at = bytes
        .windows(missing_name.len())
        .position(|w| w == missing_name)
        .expect("the tensor's name");
    missing[at] = b'X';
    let e = load("tiny-missing", &missing);
    assert!(
        matches!(&e, Error::File(FileError::MissingTensor { name })
            if name == "blk.3.attn_norm.weight"),
        "{e}"
    );

    let name = b"blk.3.attn_output_a.weight";
    let at = bytes.windows(name.len()).position(|w| w == name).expect("the tensor's name");
    let dims_at = at + name.len() + 4;
    let mut wrong = bytes.clone();
    assert_eq!(&wrong[dims_at..dims_at + 8], &120u64.to_le_bytes());
    wrong[dims_at..dims_at + 8].copy_from_slice(&104u64.to_le_bytes());
    let e = load("tiny-shape", &wrong);
    assert!(
        matches!(&e, Error::File(FileError::TensorShape { name, found, expected })
            if name == "blk.3.attn_output_a.weight"
                && found == &[104, 56]
                && expected == &[120, 56]),
        "{e}"
    );

    let more = model.file().tensor_f32("blk.3.not_a_tensor.weight", &[8], &[0.0; 8]).build();
    let e = load("tiny-more", &more);
    assert!(
        matches!(&e, Error::File(FileError::UnexpectedTensor { name, .. })
            if name == "blk.3.not_a_tensor.weight"),
        "{e}"
    );
}

/// The GGUF kinds (type id and, for an array, element type id) of every
/// metadata key the made-up file writes, read from the real part 1 header
/// (`headers.txt` lines 2-97).
fn real_key_kinds() -> Vec<(&'static str, u32, Option<u32>)> {
    vec![
        ("general.architecture", 8, None),
        ("general.name", 8, None),
        ("tokenizer.ggml.model", 8, None),
        ("tokenizer.ggml.tokens", 9, Some(8)),
        ("tokenizer.ggml.token_type", 9, Some(5)),
        ("tokenizer.ggml.merges", 9, Some(8)),
        ("tokenizer.ggml.padding_token_id", 4, None),
        ("deepseek41.block_count", 4, None),
        ("deepseek41.context_length", 4, None),
        ("deepseek41.embedding_length", 4, None),
        ("deepseek41.embedding_length_out", 4, None),
        ("deepseek41.attention.head_count", 4, None),
        ("deepseek41.attention.head_count_kv", 4, None),
        ("deepseek41.attention.key_length", 4, None),
        ("deepseek41.attention.value_length", 4, None),
        ("deepseek41.rope.dimension_count", 4, None),
        ("deepseek41.rope.freq_base", 6, None),
        ("deepseek41.rope.scaling.type", 8, None),
        ("deepseek41.rope.scaling.factor", 6, None),
        ("deepseek41.rope.scaling.original_context_length", 4, None),
        ("deepseek41.rope.scaling.yarn_beta_fast", 6, None),
        ("deepseek41.rope.scaling.yarn_beta_slow", 6, None),
        ("deepseek41.attention.layer_norm_rms_epsilon", 6, None),
        ("deepseek41.attention.sliding_window", 4, None),
        ("deepseek41.attention.q_lora_rank", 4, None),
        ("deepseek41.attention.output_group_count", 4, None),
        ("deepseek41.attention.output_lora_rank", 4, None),
        ("deepseek41.attention.compress_ratios", 9, Some(5)),
        ("deepseek41.attention.compress_rope_freq_base", 6, None),
        ("deepseek41.attention.kv_source_layers", 9, Some(4)),
        ("deepseek41.attention.indexer.head_count", 4, None),
        ("deepseek41.attention.indexer.key_length", 4, None),
        ("deepseek41.attention.indexer.top_k", 4, None),
        ("deepseek41.attention.indexer.source_layers", 9, Some(4)),
        ("deepseek41.attention.indexer.candidate_source_layer", 5, None),
        ("deepseek41.attention.indexer.candidate_top_k_blocks", 4, None),
        ("deepseek41.attention.indexer.candidate_block_size", 4, None),
        ("deepseek41.expert_count", 4, None),
        ("deepseek41.expert_used_count", 4, None),
        ("deepseek41.expert_feed_forward_length", 4, None),
        ("deepseek41.expert_shared_count", 4, None),
        ("deepseek41.expert_weights_scale", 6, None),
        ("deepseek41.expert_weights_norm", 7, None),
        ("deepseek41.expert_gating_func", 4, None),
        ("deepseek41.swiglu_clamp_exp", 9, Some(6)),
        ("deepseek41.swiglu_clamp_shexp", 9, Some(6)),
        ("deepseek41.hyper_connection.count", 4, None),
        ("deepseek41.hyper_connection.sinkhorn_iterations", 4, None),
        ("deepseek41.hyper_connection.epsilon", 6, None),
        ("deepseek41.hash_layer_count", 4, None),
        ("deepseek41.ple.layers", 9, Some(4)),
        ("deepseek41.ple.ngram_size", 4, None),
        ("deepseek41.ple.heads_per_ngram", 4, None),
        ("deepseek41.embedding_length_per_layer_input", 4, None),
        ("deepseek41.ple.layer_multipliers", 9, Some(10)),
        ("deepseek41.ple.head_offsets", 9, Some(10)),
        ("deepseek41.ple.head_vocab_sizes", 9, Some(10)),
        ("deepseek41.engram.vocab_size", 4, None),
        ("deepseek41.engram.pad_token_id", 4, None),
        ("deepseek41.engram.compressed_vocab_size", 4, None),
        ("deepseek41.engram.token_map", 9, Some(5)),
        ("deepseek41.dspark.block_size", 4, None),
        ("deepseek41.dspark.noise_token_id", 4, None),
        ("deepseek41.dspark.target_layers", 9, Some(4)),
        ("deepseek41.dspark.markov_rank", 4, None),
        ("deepseek41.dspark.expert_count", 4, None),
        ("deepseek41.dspark.expert_used_count", 4, None),
    ]
}

#[test]
fn the_made_up_files_keys_have_the_real_headers_kinds() {
    use ares_model::deepseek41::synthetic::Synthetic;
    let gguf = open_bytes("tiny-kinds", &Synthetic::tiny(1).bytes());
    let mut found = std::collections::BTreeMap::new();
    for (key, ty, bytes) in gguf.raw_metadata() {
        let elem = (ty == ares_gguf::ValueType::Array)
            .then(|| u32::from_le_bytes(bytes[..4].try_into().expect("an array's element type")));
        found.insert(key.to_owned(), (ty as u32, elem));
    }
    let expected: std::collections::BTreeMap<String, (u32, Option<u32>)> =
        real_key_kinds().into_iter().map(|(key, ty, elem)| (key.to_owned(), (ty, elem))).collect();
    assert_eq!(found, expected);
}

#[test]
fn the_matrices_load_in_other_types_on_the_golden_shapes() {
    let base = golden_tensors();
    for (name, ty) in [("f16", GgmlType::F16), ("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4_K)] {
        let mut tensors = base.clone();
        for tensor in &mut tensors {
            if tensor.dims.len() >= 2 {
                assert!(
                    tensor.dims[0].is_multiple_of(u64::from(ty.block_values())),
                    "{} has {} values a row, not a whole {ty:?} block",
                    tensor.name,
                    tensor.dims[0]
                );
                tensor.ty = ty;
            }
        }
        let gguf = hollow(&real_header(), &tensors);
        let config = Config::from_gguf(&gguf).unwrap_or_else(|e| panic!("{name}: {e}"));
        Weights::load(&gguf, &config).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    // F8_E4M3 loads for every matrix but the Engram table, which is refused below.
    let mut tensors = base;
    for tensor in &mut tensors {
        if tensor.dims.len() >= 2 && tensor.name != "per_layer_token_embd.weight" {
            let ty = GgmlType::F8_E4M3;
            assert!(
                tensor.dims[0].is_multiple_of(u64::from(ty.block_values())),
                "{} has {} values a row, not a whole {ty:?} block",
                tensor.name,
                tensor.dims[0]
            );
            tensor.ty = ty;
        }
    }
    let gguf = hollow(&real_header(), &tensors);
    let config = Config::from_gguf(&gguf).expect("config");
    Weights::load(&gguf, &config).expect("F8_E4M3 matrices load");
}

#[test]
fn the_mxfp8_table_type_is_refused_by_name() {
    let mut tensors = golden_tensors();
    let table =
        tensors.iter_mut().find(|t| t.name == "per_layer_token_embd.weight").expect("the table");
    table.ty = GgmlType::F8_E4M3;
    let gguf = hollow(&real_header(), &tensors);
    let config = Config::from_gguf(&gguf).expect("config");
    let Err(error) = Weights::load(&gguf, &config) else {
        panic!("type 43 was read");
    };
    assert!(matches!(&error, Error::Inconsistent { .. }), "{error}");
    let text = error.to_string();
    assert!(text.contains("per_layer_token_embd.weight"), "{text}");
    assert!(text.contains("F8_E4M3") && text.contains("43"), "{text}");
    assert!(text.contains("MXFP8"), "{text}");
}

/// Parses the golden Engram hash rows of the made-up model.
fn engram_golden_cases() -> Vec<(usize, usize, Vec<EngramToken>, Vec<u64>)> {
    let text = include_str!("golden/deepseek41-engram.txt");
    let lines: Vec<&str> =
        text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).collect();
    let mut cases = Vec::new();
    for chunk in lines.as_chunks::<3>().0 {
        let header: Vec<&str> = chunk[0].split_whitespace().collect();
        assert_eq!(header[0], "case");
        let layer: usize = header[1].parse().unwrap();
        let position: usize = header[2].parse().unwrap();
        let tokens: Vec<&str> = chunk[1].split_whitespace().collect();
        assert_eq!(tokens[0], "tokens");
        let window = tokens[1..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| EngramToken { id: pair[0].parse().unwrap(), image: pair[1] != "0" })
            .collect();
        let rows: Vec<&str> = chunk[2].split_whitespace().collect();
        assert_eq!(rows[0], "rows");
        let rows = rows[1..].iter().map(|word| word.parse().unwrap()).collect();
        cases.push((layer, position, window, rows));
    }
    assert_eq!(lines.len(), cases.len() * 3, "the golden file has three lines a case");
    cases
}

#[test]
fn the_lookup_hash_matches_the_reference_on_random_windows() {
    use ares_model::deepseek41::synthetic::Synthetic;
    let gguf = open_bytes("lookup-random", &Synthetic::tiny(1).bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("Engram");
    let lookup = config.lookup(GgmlType::F32).expect("lookup");
    assert_eq!(lookup.layers.iter().map(|l| l.layer).collect::<Vec<_>>(), e.layers);
    assert_eq!(lookup.n_heads(), e.cols());
    assert_eq!(lookup.rows_per_token(), e.layers.len() * e.cols());
    assert_eq!(lookup.conv_kernel, 1);
    assert_eq!(lookup.history(), 0);
    assert_eq!(lookup.image_token, Lookup::NO_TOKEN);
    assert_eq!(lookup.row_dim, e.row_dim);
    assert_eq!(lookup.table_rows, e.table_rows);
    match &lookup.tokens {
        HashedTokens::Mapped { map, pad } => {
            assert_eq!(map.as_ref(), e.token_map.as_slice());
            assert_eq!(pad, &e.pad_token);
        }
        HashedTokens::Plain { .. } => panic!("the deepseek41 table is mapped"),
    }
    let mut state = 0x1234_5678_9abc_def1u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let token_map_len = e.token_map.len() as u32;
    let (mut images, mut outside) = (0, 0);
    for case in 0..400 {
        let mut window = Vec::with_capacity(9);
        for _ in 0..9 {
            let image = next() % 5 == 0;
            let raw = next();
            let id = match next() % 5 == 0 {
                true => token_map_len + (raw % 128) as u32,
                false => raw as u32 % token_map_len,
            };
            if image {
                images += 1;
            } else if id >= token_map_len {
                outside += 1;
            }
            window.push(EngramToken { id, image });
        }
        let mapped: Vec<u32> = window
            .iter()
            .map(|token| if token.image { Lookup::NO_TOKEN } else { token.id })
            .collect();
        for position in 0..=8usize {
            for (at, &layer) in e.layers.iter().enumerate() {
                let want = engram_hash(e, layer, position, &window[..=position]);
                let got = lookup.rows_of(at, mapped[position], &mapped[..position]);
                assert_eq!(got, want, "case {case}, layer {layer}, position {position}");
            }
        }
    }
    assert!(images > 0 && outside > 0, "{images} images, {outside} outside ids");

    // The same comparison for four-token windows, three heads an order and large odd multipliers,
    // as the real model has.
    let mut config4 = config.clone();
    {
        let e4 = config4.engram.as_mut().expect("Engram");
        e4.ngram_size = 4;
        e4.heads_per_ngram = 3;
        let cols = e4.cols();
        let primes = [101u64, 103, 107, 109, 113, 127, 131, 137, 139];
        e4.head_vocab_sizes =
            (0..e4.layers.len() * cols).map(|i| primes[i % primes.len()]).collect();
        let mut offsets = Vec::with_capacity(e4.head_vocab_sizes.len());
        let mut running = 0u64;
        for &size in &e4.head_vocab_sizes {
            offsets.push(running);
            running += size;
        }
        e4.head_offsets = offsets;
        e4.table_rows = running;
        e4.multipliers = (0..e4.layers.len() * e4.ngram_size).map(|_| next() | 1).collect();
    }
    let e4 = config4.engram.as_ref().expect("Engram");
    let lookup4 = config4.lookup(GgmlType::F32).expect("lookup");
    assert_eq!((lookup4.ngram_size, lookup4.heads_per_ngram), (4, 3));
    assert_eq!(lookup4.n_heads(), 9);
    let (mut images4, mut outside4) = (0, 0);
    for case in 0..400 {
        let mut window = Vec::with_capacity(10);
        for _ in 0..10 {
            let image = next() % 5 == 0;
            let raw = next();
            let id = match next() % 5 == 0 {
                true => token_map_len + (raw % 128) as u32,
                false => raw as u32 % token_map_len,
            };
            if image {
                images4 += 1;
            } else if id >= token_map_len {
                outside4 += 1;
            }
            window.push(EngramToken { id, image });
        }
        let mapped: Vec<u32> = window
            .iter()
            .map(|token| if token.image { Lookup::NO_TOKEN } else { token.id })
            .collect();
        for position in 0..=9usize {
            for (at, &layer) in e4.layers.iter().enumerate() {
                let want = engram_hash(e4, layer, position, &window[..=position]);
                let got = lookup4.rows_of(at, mapped[position], &mapped[..position]);
                assert_eq!(got, want, "ngram4 case {case}, layer {layer}, position {position}");
            }
        }
    }
    assert!(images4 > 0 && outside4 > 0, "{images4} images, {outside4} outside ids");
}

#[test]
fn the_lookup_hash_matches_the_llama_cpp_golden_rows() {
    use ares_model::deepseek41::synthetic::Synthetic;
    let gguf = open_bytes("lookup-golden", &Synthetic::tiny(1).bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let e = config.engram.as_ref().expect("Engram");
    let lookup = config.lookup(GgmlType::F32).expect("lookup");
    let cases = engram_golden_cases();
    assert!(cases.len() >= 10);
    for (i, (layer, _position, tokens, want)) in cases.iter().enumerate() {
        let at = lookup.layers.iter().position(|l| l.layer == *layer).expect("an Engram layer");
        let mapped: Vec<u32> = tokens
            .iter()
            .map(|token| if token.image { Lookup::NO_TOKEN } else { token.id })
            .collect();
        let (&current, before) = mapped.split_last().expect("a current token");
        let got = lookup.rows_of(at, current, before);
        assert_eq!(got.len(), e.cols(), "case {i}");
        assert_eq!(&got, want, "case {i}, layer {layer}");
    }
}
