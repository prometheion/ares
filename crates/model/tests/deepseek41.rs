//! The configuration, weights and CPU reference of `deepseek41` on a small
//! made-up model.

use std::path::PathBuf;

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::deepseek41::{Config, LogitRows, Reference, SequenceState, Weights};

struct TempDir(PathBuf);

impl TempDir {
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

impl TempDir {
    fn new_with_suffix(tag: &str) -> Self {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(std::process::id() as u64);
        let path = std::env::temp_dir().join(format!("ares-ds4-{tag}-{}", h.finish()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
            let top = ((x >> 33) as u32) % 2001;
            (top as f32 - 1000.0) / 1000.0 * 0.06
        })
        .collect()
}

fn matrix(b: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
    b.tensor_f32(name, &[cols as u64, rows as u64], &values(cols * rows, seed))
}

fn vector(b: GgufBuilder, name: &str, len: usize, value: f32) -> GgufBuilder {
    b.tensor_f32(name, &[len as u64], &vec![value; len])
}

fn builder(n_layer: usize) -> GgufBuilder {
    builder_with_engram(n_layer, true)
}

fn builder_with_engram(n_layer: usize, with_engram: bool) -> GgufBuilder {
    let n_embd = 64usize;
    let n_head = 4usize;
    let head_dim = 32usize;
    let rope_dim = 4usize;
    let q_lora = 4usize;
    let o_groups = 2usize;
    let o_lora = 4usize;
    let n_expert = 4usize;
    let used = 2usize;
    let ff = 8usize;
    let hc = 4usize;
    let n_mix = hc * (2 + hc);
    let wide = hc * n_embd;
    let n_vocab = 32usize;
    let ix_heads = 2usize;
    let ix_key = 32usize;
    let q_dim = n_head * head_dim;
    let group_cols = q_dim / o_groups;

    let ratios: Vec<u32> = (0..n_layer)
        .map(|l| {
            if l == 2 {
                2
            } else if l == 3 {
                1
            } else {
                0
            }
        })
        .collect();
    let kv_sources: Vec<u32> =
        (0..n_layer).filter(|&l| l == 2 || l == 3).map(|l| l as u32).collect();
    let ix_sources = kv_sources.clone();
    let engram_layer = 1usize;
    let engram_ngram = 2usize;
    let engram_heads = 1usize;
    let engram_row_dim = 8usize;
    let engram_cols = (engram_ngram - 1) * engram_heads;
    let engram_rows = 8u64;

    let mut b = GgufBuilder::new()
        .str("general.architecture", "deepseek41")
        .u32("deepseek41.block_count", n_layer as u32)
        .u32("deepseek41.context_length", 128)
        .u32("deepseek41.embedding_length", n_embd as u32)
        .u32("deepseek41.attention.head_count", n_head as u32)
        .u32("deepseek41.attention.head_count_kv", 1)
        .str("deepseek41.rope.scaling.type", "yarn")
        .f32("deepseek41.rope.scaling.factor", 16.0)
        .u32("deepseek41.rope.scaling.original_context_length", 64)
        .f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0)
        .f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0)
        .f32("deepseek41.rope.freq_base", 10_000.0)
        .f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("deepseek41.expert_count", n_expert as u32)
        .u32("deepseek41.expert_used_count", used as u32)
        .u32("deepseek41.expert_gating_func", 4)
        .u32("deepseek41.attention.key_length", head_dim as u32)
        .u32("deepseek41.attention.value_length", head_dim as u32)
        .u32("deepseek41.rope.dimension_count", rope_dim as u32)
        .u32("deepseek41.attention.q_lora_rank", q_lora as u32)
        .u32("deepseek41.attention.sliding_window", 32)
        .u32("deepseek41.expert_feed_forward_length", ff as u32)
        .u32("deepseek41.expert_shared_count", 1)
        .f32("deepseek41.expert_weights_scale", 1.5)
        .bool("deepseek41.expert_weights_norm", true)
        .f32_array("deepseek41.swiglu_clamp_exp", &vec![10.0; n_layer])
        .f32_array("deepseek41.swiglu_clamp_shexp", &vec![10.0; n_layer])
        .u32("deepseek41.attention.indexer.head_count", ix_heads as u32)
        .u32("deepseek41.attention.indexer.key_length", ix_key as u32)
        .u32("deepseek41.attention.indexer.top_k", 3)
        .u32("deepseek41.attention.output_group_count", o_groups as u32)
        .u32("deepseek41.attention.output_lora_rank", o_lora as u32)
        .u32_array("deepseek41.attention.compress_ratios", &ratios)
        .f32("deepseek41.attention.compress_rope_freq_base", 160_000.0)
        .u32("deepseek41.hyper_connection.count", hc as u32)
        .u32("deepseek41.hyper_connection.sinkhorn_iterations", 3)
        .f32("deepseek41.hyper_connection.epsilon", 1e-6)
        .u32("deepseek41.embedding_length_out", wide as u32)
        .u32_array("deepseek41.attention.kv_source_layers", &kv_sources)
        .u32_array("deepseek41.attention.indexer.source_layers", &ix_sources)
        .u32("deepseek41.attention.indexer.candidate_source_layer", 3)
        .u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2)
        .u32("deepseek41.attention.indexer.candidate_block_size", 2)
        .u32("deepseek41.hash_layer_count", 0);
    if with_engram {
        b = b
            .u32_array("deepseek41.ple.layers", &[engram_layer as u32])
            .u32("deepseek41.ple.ngram_size", engram_ngram as u32)
            .u32("deepseek41.ple.heads_per_ngram", engram_heads as u32)
            .u32("deepseek41.embedding_length_per_layer_input", engram_row_dim as u32)
            .u64_array("deepseek41.ple.layer_multipliers", &[12_345, 67_891])
            .u64_array("deepseek41.ple.head_offsets", &[0])
            .u64_array("deepseek41.ple.head_vocab_sizes", &[engram_rows])
            .u32("deepseek41.engram.vocab_size", 100)
            .u32("deepseek41.engram.pad_token_id", 2)
            .u32("deepseek41.engram.compressed_vocab_size", 16)
            .u32_array(
                "deepseek41.engram.token_map",
                &(0..n_vocab as u32).map(|i| i % 16).collect::<Vec<_>>(),
            );
    }
    b = b
        .u32("deepseek41.dspark.block_size", 2)
        .u32("deepseek41.dspark.noise_token_id", 5)
        .u32_array("deepseek41.dspark.target_layers", &[1])
        .u32("deepseek41.dspark.markov_rank", 4)
        .u32("deepseek41.dspark.expert_count", 2)
        .u32("deepseek41.dspark.expert_used_count", 1);

    b = matrix(b, "token_embd.weight", n_embd, n_vocab, 1);
    b = vector(b, "output_norm.weight", n_embd, 1.0);
    b = matrix(b, "output.weight", n_embd, n_vocab, 2);
    if with_engram {
        b = matrix(b, "per_layer_token_embd.weight", engram_row_dim, engram_rows as usize, 3);
    }

    for (layer, &ratio) in ratios.iter().enumerate().take(n_layer) {
        let p = format!("blk.{layer}");
        let seed = 100 * (layer as u64 + 1);
        b = vector(b, &format!("{p}.attn_norm.weight"), n_embd, 1.0);
        b = vector(b, &format!("{p}.attn_sinks.weight"), n_head, 0.0);
        b = matrix(b, &format!("{p}.attn_q_a.weight"), n_embd, q_lora, seed + 1);
        b = vector(b, &format!("{p}.attn_q_a_norm.weight"), q_lora, 1.0);
        b = matrix(b, &format!("{p}.attn_q_b.weight"), q_lora, q_dim, seed + 2);
        b = matrix(b, &format!("{p}.attn_kv.weight"), n_embd, head_dim, seed + 3);
        b = vector(b, &format!("{p}.attn_kv_a_norm.weight"), head_dim, 1.0);
        b = matrix(
            b,
            &format!("{p}.attn_output_a.weight"),
            group_cols,
            o_groups * o_lora,
            seed + 4,
        );
        b = matrix(b, &format!("{p}.attn_output_b.weight"), o_groups * o_lora, n_embd, seed + 5);

        let is_source = layer == 2 || layer == 3;
        if is_source {
            b = matrix(b, &format!("{p}.attn_compressor_kv.weight"), n_embd, head_dim, seed + 6);
            b = vector(b, &format!("{p}.attn_compressor_norm.weight"), head_dim, 1.0);
            if ratio > 1 {
                b = matrix(
                    b,
                    &format!("{p}.attn_compressor_gate.weight"),
                    n_embd,
                    head_dim,
                    seed + 7,
                );
            }
        }
        let is_ix = layer == 2 || layer == 3;
        if is_ix {
            b = matrix(
                b,
                &format!("{p}.indexer.attn_q_b.weight"),
                q_lora,
                ix_heads * ix_key,
                seed + 8,
            );
            b = matrix(b, &format!("{p}.indexer.proj.weight"), n_embd, ix_heads, seed + 9);
            b = matrix(b, &format!("{p}.indexer.attn_k.weight"), head_dim, ix_key, seed + 10);
            b = vector(b, &format!("{p}.indexer.k_norm.weight"), ix_key, 1.0);
        }
        b = matrix(b, &format!("{p}.hc_attn_fn.weight"), wide, n_mix, seed + 11);
        b = vector(b, &format!("{p}.hc_attn_base.weight"), n_mix, 0.0);
        b = vector(b, &format!("{p}.hc_attn_scale.weight"), 3, 0.1);
        b = matrix(b, &format!("{p}.hc_ffn_fn.weight"), wide, n_mix, seed + 12);
        b = vector(b, &format!("{p}.hc_ffn_base.weight"), n_mix, 0.0);
        b = vector(b, &format!("{p}.hc_ffn_scale.weight"), 3, 0.1);
        b = vector(b, &format!("{p}.ffn_norm.weight"), n_embd, 1.0);
        b = matrix(b, &format!("{p}.ffn_gate_inp.weight"), n_embd, n_expert, seed + 13);
        b = vector(b, &format!("{p}.exp_probs_b.bias"), n_expert, 0.0);
        b = vector(b, &format!("{p}.exp_probs_b_vl.bias"), n_expert, 0.0);
        b = matrix(b, &format!("{p}.ffn_gate_shexp.weight"), n_embd, ff, seed + 14);
        b = matrix(b, &format!("{p}.ffn_up_shexp.weight"), n_embd, ff, seed + 15);
        b = matrix(b, &format!("{p}.ffn_down_shexp.weight"), ff, n_embd, seed + 16);
        b = b.tensor_f32(
            &format!("{p}.ffn_gate_exps.weight"),
            &[n_embd as u64, ff as u64, n_expert as u64],
            &values(n_embd * ff * n_expert, seed + 17),
        );
        b = b.tensor_f32(
            &format!("{p}.ffn_up_exps.weight"),
            &[n_embd as u64, ff as u64, n_expert as u64],
            &values(n_embd * ff * n_expert, seed + 18),
        );
        b = b.tensor_f32(
            &format!("{p}.ffn_down_exps.weight"),
            &[ff as u64, n_embd as u64, n_expert as u64],
            &values(ff * n_embd * n_expert, seed + 19),
        );
        if with_engram && layer == engram_layer {
            b = matrix(
                b,
                &format!("{p}.engram_kv.weight"),
                engram_cols * engram_row_dim,
                (hc + 1) * n_embd,
                seed + 20,
            );
            b = b.tensor_f32(
                &format!("{p}.engram_gate.weight"),
                &[n_embd as u64, hc as u64],
                &values(n_embd * hc, seed + 21),
            );
        }
    }
    b
}

fn with_model<R>(builder: GgufBuilder, run: impl FnOnce(&Config, &Weights<'_>) -> R) -> R {
    let dir = TempDir::new_with_suffix("model");
    let gguf = Gguf::open(dir.file("model.gguf", &builder.build())).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    run(&config, &weights)
}

#[test]
fn the_configuration_and_weights_of_the_small_model_load() {
    with_model(builder(4), |config, weights| {
        assert_eq!(config.n_layer, 4);
        assert_eq!(config.n_embd, 64);
        assert_eq!(config.n_vocab, 32);
        assert_eq!(config.attention.compress_ratios, vec![0, 0, 2, 1]);
        assert_eq!(config.attention.kv_source_of, vec![None, None, Some(2), Some(3)]);
        let engram = config.engram.as_ref().unwrap();
        assert_eq!(engram.layers, [1]);
        assert_eq!(engram.rows_per_layer, [8]);
        assert_eq!(engram.pad_token, 2);
        assert_eq!(weights.layers.len(), 4);
        assert_eq!(weights.engram_tables.len(), 1);
        assert!(weights.layers[2].compressor.as_ref().unwrap().gate.is_some());
        assert!(weights.layers[3].compressor.as_ref().unwrap().gate.is_none());
        assert!(weights.layers[2].indexer.is_some());
        assert!(weights.layers[3].indexer.is_some());
        assert!(weights.layers[0].engram.is_none());
        assert!(weights.layers[1].engram.is_some());
    });
}

#[test]
fn the_configuration_refuses_unknown_and_missing_keys() {
    let dir = TempDir::new_with_suffix("refuse");
    let mut b = builder(4);
    b = b.u32("deepseek41.something_new", 1);
    let gguf = Gguf::open(dir.file("unknown.gguf", &b.build())).unwrap();
    let error = Config::from_gguf(&gguf).unwrap_err().to_string();
    assert!(error.contains("deepseek41.something_new"), "{error}");

    // Missing a required key.
    let mut b = GgufBuilder::new()
        .str("general.architecture", "deepseek41")
        .u32("deepseek41.block_count", 4)
        .u32("deepseek41.context_length", 128)
        .u32("deepseek41.embedding_length", 16);
    b = vector(b, "token_embd.weight", 16, 0.0);
    let gguf = Gguf::open(dir.file("missing.gguf", &b.build())).unwrap();
    let error = Config::from_gguf(&gguf).unwrap_err().to_string();
    assert!(!error.is_empty());
}

#[test]
fn the_reference_runs_and_is_deterministic() {
    with_model(builder(4), |config, weights| {
        let reference = Reference::new(config, weights).threads(2);
        let tokens = [1, 2, 3, 2, 4];
        let state = SequenceState::new(config);
        let window = reference.window(&state, &tokens, LogitRows::All).unwrap();
        assert_eq!(window.rows(), tokens.len());
        assert_eq!(window.logit_rows, [0, 1, 2, 3, 4]);
        assert_eq!(window.logits.len(), tokens.len() * config.n_vocab);
        assert!(window.logits.iter().all(|x| x.is_finite()));
        assert_eq!(window.residuals.len(), config.n_layer);
        assert_eq!(window.residual_row(0, 0).unwrap().len(), config.wide());
        assert_eq!(state.position(), 0, "window does not change the state");
        assert_eq!(reference.window(&state, &tokens, LogitRows::Last).unwrap().logit_rows, [4]);

        let mut state = SequenceState::new(config);
        let first = reference.forward(&mut state, &tokens[..2], LogitRows::Last).unwrap();
        assert_eq!(state.position(), 2);
        assert_eq!(first.logit_rows, [1]);
        let second = reference.forward(&mut state, &tokens[2..], LogitRows::Last).unwrap();
        assert_eq!(state.position(), tokens.len());
        let whole =
            reference.window(&SequenceState::new(config), &tokens, LogitRows::Last).unwrap();
        let a = second.logits_of(second.rows() - 1).unwrap();
        let b = whole.logits_of(whole.rows() - 1).unwrap();
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
        // Compressed cells: ratio 2 on layer 2 completes one block per two tokens;
        // ratio 1 on layer 3 completes one per token.
        assert_eq!(state.compressed(2).unwrap().len(), 2 * config.attention.head_dim);
        assert_eq!(state.compressed(3).unwrap().len(), tokens.len() * config.attention.head_dim);
    });
}

#[test]
fn the_reference_counts_the_routed_experts_it_picks() {
    with_model(builder(4), |config, weights| {
        let reference = Reference::new(config, weights).record_routes(true);
        assert_eq!(reference.take_route_counts().unwrap(), vec![vec![0u64; 4]; 4]);
        let tokens = [1, 2, 3, 2, 4];
        reference.forward(&mut SequenceState::new(config), &tokens, LogitRows::None).unwrap();
        let counts = reference.take_route_counts().unwrap();
        assert_eq!(counts.len(), config.n_layer);
        for row in &counts {
            assert_eq!(row.len(), config.experts.count);
            assert_eq!(row.iter().sum::<u64>(), (tokens.len() * config.experts.used) as u64);
        }
        assert!(counts.iter().any(|row| row.iter().any(|&count| count > 0)));
        // Taking them resets the counts.
        assert!(
            reference.take_route_counts().unwrap().iter().all(|row| row.iter().all(|&c| c == 0))
        );
        // Without recording there is nothing to take.
        let plain = Reference::new(config, weights);
        assert!(plain.take_route_counts().is_none());
    });
}

#[test]
fn engram_hashes_use_the_compressed_token_map_and_pad() {
    let e = { with_model(builder(4), |config, _| config.engram.clone().unwrap()) };
    let rows = ares_model::deepseek41::reference::engram_hash_rows(&e, 0, 0, 5, &[]);
    assert_eq!(rows.len(), e.cols());
    let mult = &e.multipliers[0..2];
    let pad = u64::from(e.pad_token);
    let rolling = 5u64.wrapping_mul(mult[0]) ^ pad.wrapping_mul(mult[1]);
    assert_eq!(rows[0], e.offsets[0] + rolling % e.primes[0]);
}

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits(bits.wrapping_add(0x7fff + lsb) & 0xffff_0000)
}

#[test]
fn block_matches_the_full_forward_for_every_layer_class() {
    with_model(builder(4), |config, weights| {
        let reference = Reference::new(config, weights).threads(2);
        let tokens = [1, 2, 3, 2, 4];
        let state = SequenceState::new(config);
        let window = reference.window(&state, &tokens, LogitRows::None).unwrap();
        let n = config.n_embd;
        let hc = config.hyper_connection.count;
        let wide = config.wide();

        // Layer 0 from the embedding, as `step_token` starts.
        let mut residual = vec![0.0f32; tokens.len() * wide];
        let mut scratch = vec![0.0f32; n];
        for (row, &token) in tokens.iter().enumerate() {
            weights.token_embd.decode_row(token as usize, &mut scratch);
            for v in &mut scratch {
                *v = bf16_round(*v);
            }
            for stream in 0..hc {
                let at = row * wide + stream * n;
                residual[at..at + n].copy_from_slice(&scratch);
            }
        }
        let mut pre = vec![0.0f32; tokens.len() * hc];
        for row in 0..tokens.len() {
            pre[row * hc] = 1.0;
        }
        let mut got = residual.clone();
        let mut gates = pre;
        for layer in 0..config.n_layer {
            let (out, out_pre) = reference.block(layer, &state, &tokens, &got, &gates).unwrap();
            let mut max_abs = 0.0f32;
            for row in 0..tokens.len() {
                let want = window.residual_row(layer, row).unwrap();
                let have = &out[row * wide..(row + 1) * wide];
                for (a, b) in have.iter().zip(want) {
                    max_abs = max_abs.max((a - b).abs());
                }
            }
            assert!(max_abs < 1e-5, "layer {layer}: max diff {max_abs}");
            got = out;
            gates = out_pre;
        }
    });
}

#[test]
fn the_configuration_and_weights_load_without_engram() {
    with_model(builder_with_engram(4, false), |config, weights| {
        assert!(config.engram.is_none());
        assert!(weights.engram_tables.is_empty());
        assert!(weights.layers.iter().all(|l| l.engram.is_none()));
        let reference = Reference::new(config, weights).threads(2);
        let window =
            reference.window(&SequenceState::new(config), &[1, 2, 3, 4], LogitRows::Last).unwrap();
        assert_eq!(window.logit_rows, [3]);
        assert!(window.logits.iter().all(|v| v.is_finite()));
    });
}
