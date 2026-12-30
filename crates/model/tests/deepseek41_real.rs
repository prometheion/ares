//! The `deepseek41` configuration on the real part 1 header of
//! DeepSeek-V4.1-Flash. The file holds all metadata keys and no tensor, so it
//! needs no weights and no model download beyond its header (5.8 MB):
//!
//! ```sh
//! ARES_TEST_DEEPSEEK41=<...>/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf \
//!   cargo test -p ares-model --test deepseek41_real -- --nocapture
//! ```

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::deepseek41::{Config, Gating};

#[test]
fn the_real_part_one_header_loads_as_described() {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!("skipped: set ARES_TEST_DEEPSEEK41 to the first part's GGUF header");
        return;
    };
    let gguf = Gguf::open_alone(&path).expect("the header opens alone");
    assert!(gguf.tensors().is_empty(), "part 1 carries no tensor");
    let c = Config::from_gguf(&gguf).expect("config");
    assert_eq!((c.n_layer, c.n_embd, c.n_vocab, c.n_ctx), (40, 5120, 129280, 1_048_576));
    assert_eq!((c.hyper_connection.count, c.wide()), (4, 20480));
    assert_eq!(c.hyper_connection.sinkhorn_iterations, 20);
    assert!((c.hyper_connection.epsilon - 1e-6).abs() < 1e-12);
    assert!((c.rms_eps - 1e-20).abs() < 1e-25, "{}", c.rms_eps);

    let a = &c.attention;
    assert_eq!((a.n_head, a.n_head_kv, a.head_dim), (64, 1, 512));
    assert_eq!((a.rope_dim, a.q_lora_rank), (64, 1280));
    assert_eq!((a.output_groups, a.output_lora_rank), (8, 1024));
    assert_eq!((a.q_dim(), a.group_cols()), (32768, 4096));
    assert_eq!(a.sliding_window, 128);
    assert_eq!((a.rope_freq_base, a.compressed_rope_freq_base), (10_000.0, 160_000.0));
    assert_eq!((a.rope_scaling.factor, a.rope_scaling.original_context), (16.0, 65_536));
    assert_eq!((a.rope_scaling.beta_fast, a.rope_scaling.beta_slow), (32.0, 1.0));
    let ix = &a.indexer;
    assert_eq!((ix.n_head, ix.key_dim, ix.top_k), (32, 128, 512));
    assert_eq!(
        (ix.candidate_source_layer, ix.candidate_top_k_blocks, ix.candidate_block_size),
        (20, 2048, 8)
    );

    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (384, 6, 2304));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm);
    assert_eq!(c.experts.gating, Gating::SqrtSoftplus);

    let ratios: Vec<usize> = c.layers.iter().map(|layer| layer.compression).collect();
    let expected: Vec<usize> = [0, 0].into_iter().chain([2; 18]).chain([1; 20]).collect();
    assert_eq!(ratios, expected);
    let kv_sources: Vec<usize> = (0..c.n_layer).filter(|&l| c.is_kv_source(l)).collect();
    assert_eq!(kv_sources, [2, 8, 14, 20]);
    let indexer_sources: Vec<usize> = (0..c.n_layer).filter(|&l| c.is_indexer_source(l)).collect();
    assert_eq!(indexer_sources, [2, 8, 14, 20, 24, 28, 32, 36]);
    let engram_layers: Vec<usize> = (0..c.n_layer).filter(|&l| c.layers[l].engram).collect();
    assert_eq!(engram_layers, [1, 14]);
    for (layer, config) in c.layers.iter().enumerate() {
        let kv = match layer {
            0..=1 => None,
            2..=7 => Some(2),
            8..=13 => Some(8),
            14..=19 => Some(14),
            _ => Some(20),
        };
        let indexer = match layer {
            0..=1 => None,
            2..=7 => Some(2),
            8..=13 => Some(8),
            14..=19 => Some(14),
            20..=23 => Some(20),
            24..=27 => Some(24),
            28..=31 => Some(28),
            32..=35 => Some(32),
            _ => Some(36),
        };
        assert_eq!((config.kv_source, config.indexer_source), (kv, indexer), "layer {layer}");
        assert_eq!(config.compression, ratios[layer]);
        assert_eq!((config.clamp_exp, config.clamp_shexp), (10.0, 10.0), "layer {layer}");
    }

    let e = c.engram.as_ref().expect("the Engram description");
    assert_eq!(e.layers, [1, 14]);
    assert_eq!((e.ngram_size, e.heads_per_ngram, e.cols()), (4, 8, 24));
    assert_eq!(e.row_dim, 256);
    assert_eq!(e.multipliers.len(), 8);
    assert_eq!(e.head_vocab_sizes.len(), 48);
    assert_eq!(e.head_offsets.len(), 48);
    assert_eq!(e.head_offsets[24], 384_006_168);
    assert_eq!(e.head_offsets[47], 752_021_961);
    assert_eq!(e.head_vocab_sizes[47], 16_000_889);
    assert_eq!(e.table_rows, 768_022_850);
    assert_eq!(e.vocab_size, 16_000_000);
    assert_eq!(e.compressed_vocab_size, 99_092);
    assert_eq!(e.pad_token_id, 2);
    assert_eq!(gguf.u64("tokenizer.ggml.padding_token_id"), Some(1));
    assert_eq!(e.pad_token, e.token_map[e.pad_token_id]);
    assert_eq!(e.token_map.len(), 129_280);

    let d = c.dspark.as_ref().expect("the DSpark description");
    assert_eq!(d.block_size, 5);
    assert_eq!(d.noise_token_id, 128_799);
    assert_eq!(d.target_layers, [37, 38, 39]);
    assert_eq!((d.markov_rank, d.expert_count, d.expert_used_count), (256, 128, 3));
}

#[test]
fn the_engram_lookup_matches_the_study_vectors() {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!("skipped: set ARES_TEST_DEEPSEEK41 to the first part's GGUF header");
        return;
    };
    let gguf = Gguf::open_alone(&path).expect("the header opens alone");
    let c = Config::from_gguf(&gguf).expect("config");
    let lookup = c.lookup(GgmlType::Q8_0).expect("the Engram lookup");
    assert_eq!(lookup.layers.iter().map(|l| l.layer).collect::<Vec<_>>(), [1, 14]);
    assert_eq!(lookup.n_heads(), 24);
    assert_eq!(lookup.rows_per_token(), 48);
    let layer1 = 0;
    let layer14 = 1;

    let single = lookup.rows_of(layer1, 11, &[]);
    assert_eq!(&single[..4], &[5935489, 27383162, 35151319, 49297276]);
    assert_eq!(single[23], 376233586);

    let after = [11, 22, 33];
    let first = lookup.rows_of(layer1, 44, &after);
    assert_eq!(&first[..4], &[3057966, 30651080, 44796572, 61963654]);
    assert_eq!(first[23], 377270028);
    let second = lookup.rows_of(layer14, 44, &after);
    assert_eq!(&second[..4], &[392922644, 412122504, 419165521, 434530089]);
    assert_eq!(second[23], 757301463);
}
