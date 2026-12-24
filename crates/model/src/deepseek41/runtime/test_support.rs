//! Synthetic `deepseek41` files for the runtime's unit tests. No device is
//! opened: the tables are only checked, planned and parsed.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_gpu::ExpertShape;

use crate::deepseek41::config::Config;

static NEXT: AtomicU64 = AtomicU64::new(0);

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

fn builder_with(
    n_layer: usize,
    with_engram: bool,
    n_embd: usize,
    ff: usize,
    expert_types: Option<(GgmlType, GgmlType)>,
) -> GgufBuilder {
    let n_head = 4usize;
    let head_dim = 32usize;
    let rope_dim = 4usize;
    let q_lora = 4usize;
    let o_groups = 2usize;
    let o_lora = 4usize;
    let n_expert = 4usize;
    let used = 2usize;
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
        if let Some((gate_ty, down_ty)) = expert_types {
            let gate_values = n_embd * ff * n_expert;
            let down_values = ff * n_embd * n_expert;
            let mut rng = ares_testing::Rng(seed ^ 0x5eed_1234);
            let mut blocks = |ty: GgmlType, values: usize| {
                ares_testing::blocks::random_blocks(
                    &mut rng,
                    ty,
                    values / ty.block_values() as usize,
                )
            };
            let gate = blocks(gate_ty, gate_values);
            let up = blocks(gate_ty, gate_values);
            let down = blocks(down_ty, down_values);
            b = b.tensor(
                &format!("{p}.ffn_gate_exps.weight"),
                &[n_embd as u64, ff as u64, n_expert as u64],
                gate_ty,
                gate,
            );
            b = b.tensor(
                &format!("{p}.ffn_up_exps.weight"),
                &[n_embd as u64, ff as u64, n_expert as u64],
                gate_ty,
                up,
            );
            b = b.tensor(
                &format!("{p}.ffn_down_exps.weight"),
                &[ff as u64, n_embd as u64, n_expert as u64],
                down_ty,
                down,
            );
        } else {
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
        }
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

fn builder(n_layer: usize, with_engram: bool, ff: usize) -> GgufBuilder {
    builder_with(n_layer, with_engram, 64, ff, None)
}

pub(crate) fn small_gguf_file(n_layer: usize, with_engram: bool) -> (Gguf, PathBuf) {
    let bytes = builder(n_layer, with_engram, 8).build();
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("ares-ds4-runtime-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    (gguf, path)
}

pub(crate) fn small_gguf(n_layer: usize, with_engram: bool) -> Gguf {
    let (gguf, path) = small_gguf_file(n_layer, with_engram);
    let _ = std::fs::remove_file(&path);
    gguf
}

/// [`small_gguf`] with a chosen expert feed-forward width.
pub(crate) fn small_gguf_ff(n_layer: usize, with_engram: bool, ff: usize) -> Gguf {
    let bytes = builder(n_layer, with_engram, ff).build();
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("ares-ds4-runtime-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    gguf
}

/// A small model whose routed experts have the types of a quantized file,
/// with the embedding width a whole block of them needs.
pub(crate) fn small_gguf_quant(
    n_layer: usize,
    ff: usize,
    gate_ty: GgmlType,
    down_ty: GgmlType,
) -> Gguf {
    let bytes = builder_with(n_layer, false, 256, ff, Some((gate_ty, down_ty))).build();
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("ares-ds4-runtime-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    gguf
}

pub(crate) fn small_config(n_layer: usize, with_engram: bool) -> Config {
    Config::from_gguf(&small_gguf(n_layer, with_engram)).unwrap()
}

pub(crate) fn small_shape(config: &Config) -> ExpertShape {
    let e = &config.experts;
    ExpertShape {
        n_embd: config.n_embd as u32,
        n_ff: e.ff as u32,
        n_experts: e.count as u32,
        top_k: e.used as u32,
        gate_ty: ares_core::GgmlType::F32,
        down_ty: ares_core::GgmlType::F32,
    }
}
