//! A writer for small made-up models of the `deepseek41` architecture
//! (`docs/dev/studies/deepseek-v41-flash.md`), so that the configuration, the
//! weight table and later the CPU reference can be checked without a file of
//! 148 GiB.
//!
//! The model has every kind of layer at least once, and every size in its
//! [`Shape`] is distinct: a swapped field fails the read-back test. The values
//! of a tensor depend only on the seed and the tensor's name and are therefore
//! the same on every machine.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

use crate::qwen4exp::synthetic::normal_at;

/// What one layer of a made-up model is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind {
    /// Compressed latents per `compression` tokens; 0 for a window-only layer.
    pub compression: usize,
    /// Whether this layer owns its compressed K and V.
    pub kv_source: bool,
    /// Whether this layer computes its own indexer queries.
    pub indexer_source: bool,
    /// Whether the layer applies the Engram block.
    pub engram: bool,
    /// Clamp of the routed experts' gate (`swiglu_clamp_exp`).
    pub clamp_exp: f32,
    /// Clamp of the shared expert's gate (`swiglu_clamp_shexp`).
    pub clamp_shexp: f32,
}

/// The DSpark geometry recorded in a made-up model's metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkShape {
    /// Drafts in a block (`dspark.block_size`).
    pub block_size: usize,
    /// The noise token (`dspark.noise_token_id`).
    pub noise_token_id: usize,
    /// The trunk layers whose outputs the drafter reads.
    pub target_layers: Vec<usize>,
    /// The Markov head rank (`dspark.markov_rank`).
    pub markov_rank: usize,
    /// The drafter's routed experts (`dspark.expert_count`).
    pub expert_count: usize,
    /// The experts a draft position uses (`dspark.expert_used_count`).
    pub expert_used_count: usize,
}

/// The sizes of a made-up model. Every size is distinct from the others.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// The model's layers.
    pub layers: Vec<Kind>,
    /// The width of one residual stream.
    pub n_embd: usize,
    /// Residual streams.
    pub n_stream: usize,
    /// Tokens.
    pub n_vocab: usize,
    /// The trained context.
    pub n_ctx: usize,
    /// Query heads of attention.
    pub n_head: usize,
    /// The width of an attention head.
    pub head_dim: usize,
    /// Rotated values of a head (the last ones).
    pub rope_dim: usize,
    /// The rank of the query projection.
    pub q_lora_rank: usize,
    /// Groups of the output projection.
    pub output_groups: usize,
    /// Rank of each output group.
    pub output_lora_rank: usize,
    /// Sliding window in cells.
    pub sliding_window: usize,
    /// Indexer query heads.
    pub indexer_heads: usize,
    /// Width of an indexer key and query head.
    pub indexer_key_dim: usize,
    /// Compressed cells selected per row.
    pub indexer_top_k: usize,
    /// The candidate source layer.
    pub candidate_source_layer: usize,
    /// Blocks the candidate source keeps.
    pub candidate_top_k_blocks: usize,
    /// Compressed cells per candidate block.
    pub candidate_block_size: usize,
    /// Routed experts per layer.
    pub n_expert: usize,
    /// Experts a token uses.
    pub n_expert_used: usize,
    /// Inner width of the experts.
    pub expert_ff: usize,
    /// Tokens hashed together at most.
    pub engram_ngram_size: usize,
    /// Hash heads per n-gram order.
    pub engram_heads_per_ngram: usize,
    /// Values per Engram table row.
    pub engram_row_dim: usize,
    /// The hash vocabulary size (`engram.vocab_size`).
    pub engram_vocab_size: usize,
    /// Compressed token ids (`engram.compressed_vocab_size`).
    pub engram_compressed_vocab: usize,
    /// The Engram padding token id (`engram.pad_token_id`).
    pub engram_pad_token_id: usize,
    /// Iterations of the Sinkhorn normalisation.
    pub sinkhorn_iterations: usize,
    /// The DSpark geometry, when the file records one.
    pub dspark: Option<DsparkShape>,
}

impl Shape {
    /// The tiny model: every kind of layer (window-only, ratio 2 with and
    /// without engram, ratio 1, a K/V and indexer source, an indexer source
    /// that reads another layer's K/V, a reader and a candidate consumer),
    /// every size distinct, and both the Engram and DSpark descriptions.
    pub fn tiny() -> Self {
        let layer = |compression, kv_source, indexer_source, engram, clamp_exp, clamp_shexp| Kind {
            compression,
            kv_source,
            indexer_source,
            engram,
            clamp_exp,
            clamp_shexp,
        };
        Self {
            layers: vec![
                layer(0, false, false, false, 10.0, 20.0),
                layer(0, false, false, true, 11.0, 21.0),
                layer(2, true, true, false, 12.0, 22.0),
                layer(2, false, false, false, 13.0, 23.0),
                layer(2, false, false, true, 14.0, 24.0),
                layer(1, true, true, false, 15.0, 25.0),
                layer(1, false, false, false, 16.0, 26.0),
                layer(1, false, true, false, 17.0, 27.0),
            ],
            n_embd: 64,
            n_stream: 9,
            n_vocab: 97,
            n_ctx: 2048,
            n_head: 12,
            head_dim: 40,
            rope_dim: 16,
            q_lora_rank: 20,
            output_groups: 4,
            output_lora_rank: 14,
            sliding_window: 11,
            indexer_heads: 10,
            indexer_key_dim: 24,
            indexer_top_k: 23,
            candidate_source_layer: 5,
            candidate_top_k_blocks: 6,
            candidate_block_size: 17,
            n_expert: 31,
            n_expert_used: 13,
            expert_ff: 18,
            engram_ngram_size: 3,
            engram_heads_per_ngram: 7,
            engram_row_dim: 22,
            engram_vocab_size: 400,
            engram_compressed_vocab: 50,
            engram_pad_token_id: 41,
            sinkhorn_iterations: 21,
            dspark: Some(DsparkShape {
                block_size: 15,
                noise_token_id: 71,
                target_layers: vec![6, 7],
                markov_rank: 30,
                expert_count: 25,
                expert_used_count: 19,
            }),
        }
    }

    /// The layers that apply Engram, in order.
    pub fn engram_layers(&self) -> Vec<usize> {
        self.layers.iter().enumerate().filter_map(|(at, kind)| kind.engram.then_some(at)).collect()
    }

    /// The columns of one Engram layer: `(ngram_size - 1) * heads_per_ngram`.
    pub fn engram_cols(&self) -> usize {
        (self.engram_ngram_size - 1) * self.engram_heads_per_ngram
    }

    /// The rows of the Engram table.
    pub fn engram_table_rows(&self) -> u64 {
        let cols = self.engram_layers().len() * self.engram_cols();
        (0..cols).map(|i| 100 + i as u64).sum()
    }
}

/// A made-up model.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthetic {
    /// Its sizes.
    pub shape: Shape,
    /// The seed of its values.
    pub seed: u64,
}

impl Synthetic {
    /// The model of [`Shape::tiny`] with `seed`.
    pub fn tiny(seed: u64) -> Self {
        Self { shape: Shape::tiny(), seed }
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.bytes())
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self) -> Vec<u8> {
        self.file().build()
    }

    /// The file before it is laid out, for a test that adds to it.
    pub fn file(&self) -> GgufBuilder {
        let s = &self.shape;
        let mut file = File { of: self, builder: self.metadata() };
        let n = s.n_embd;

        file.matrix("token_embd.weight", &[n, s.n_vocab], 1.0);
        file.vector("output_norm.weight", n, 1.0, 0.1);
        file.matrix("output.weight", &[n, s.n_vocab], 1.0);
        let engram_layers = s.engram_layers();
        if !engram_layers.is_empty() {
            let rows = s.engram_table_rows() as usize;
            file.matrix("per_layer_token_embd.weight", &[s.engram_row_dim, rows], 1.0);
        }

        for (at, kind) in s.layers.iter().enumerate() {
            self.layer(&mut file, at, *kind);
        }
        file.builder
    }

    fn metadata(&self) -> GgufBuilder {
        let s = &self.shape;
        let n_layer = s.layers.len();
        let mut file = GgufBuilder::new()
            .str("general.architecture", "deepseek41")
            .str("general.name", "ares synthetic deepseek41");
        let sizes: [(&str, usize); 25] = [
            ("block_count", n_layer),
            ("context_length", s.n_ctx),
            ("embedding_length", s.n_embd),
            ("embedding_length_out", s.n_stream * s.n_embd),
            ("attention.head_count", s.n_head),
            ("attention.head_count_kv", 1),
            ("attention.key_length", s.head_dim),
            ("attention.value_length", s.head_dim),
            ("rope.dimension_count", s.rope_dim),
            ("attention.sliding_window", s.sliding_window),
            ("attention.q_lora_rank", s.q_lora_rank),
            ("attention.output_group_count", s.output_groups),
            ("attention.output_lora_rank", s.output_lora_rank),
            ("attention.indexer.head_count", s.indexer_heads),
            ("attention.indexer.key_length", s.indexer_key_dim),
            ("attention.indexer.top_k", s.indexer_top_k),
            ("attention.indexer.candidate_top_k_blocks", s.candidate_top_k_blocks),
            ("attention.indexer.candidate_block_size", s.candidate_block_size),
            ("expert_count", s.n_expert),
            ("expert_used_count", s.n_expert_used),
            ("expert_feed_forward_length", s.expert_ff),
            ("expert_shared_count", 1),
            ("expert_gating_func", 4),
            ("hyper_connection.count", s.n_stream),
            ("hyper_connection.sinkhorn_iterations", s.sinkhorn_iterations),
        ];
        for (key, value) in sizes {
            file = file.u32(&format!("deepseek41.{key}"), value as u32);
        }
        let ratios: Vec<i32> = s
            .layers
            .iter()
            .map(|kind| kind.compression as i32)
            .chain(s.dspark.iter().flat_map(|d| d.target_layers.iter().map(|_| 0i32)))
            .collect();
        let kv_sources: Vec<u32> = s
            .layers
            .iter()
            .enumerate()
            .filter_map(|(at, kind)| kind.kv_source.then_some(at as u32))
            .collect();
        let indexer_sources: Vec<u32> = s
            .layers
            .iter()
            .enumerate()
            .filter_map(|(at, kind)| kind.indexer_source.then_some(at as u32))
            .collect();
        let clamp_exp: Vec<f32> = s.layers.iter().map(|kind| kind.clamp_exp).collect();
        let clamp_shexp: Vec<f32> = s.layers.iter().map(|kind| kind.clamp_shexp).collect();
        let tokens: Vec<String> = (0..s.n_vocab).map(|i| format!("t{i}")).collect();

        file = file
            .u32("deepseek41.hash_layer_count", 0)
            .str("deepseek41.rope.scaling.type", "yarn")
            .i32(
                "deepseek41.attention.indexer.candidate_source_layer",
                s.candidate_source_layer as i32,
            )
            .i32_array("deepseek41.attention.compress_ratios", &ratios)
            .u32_array("deepseek41.attention.kv_source_layers", &kv_sources)
            .u32_array("deepseek41.attention.indexer.source_layers", &indexer_sources)
            .f32_array("deepseek41.swiglu_clamp_exp", &clamp_exp)
            .f32_array("deepseek41.swiglu_clamp_shexp", &clamp_shexp)
            .f32("deepseek41.rope.freq_base", 10_000.0)
            .f32("deepseek41.rope.scaling.factor", 16.0)
            .u32("deepseek41.rope.scaling.original_context_length", 512)
            .f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0)
            .f32("deepseek41.rope.scaling.yarn_beta_slow", 2.0)
            .f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-5)
            .f32("deepseek41.attention.compress_rope_freq_base", 160_000.0)
            .f32("deepseek41.hyper_connection.epsilon", 1e-6)
            .f32("deepseek41.expert_weights_scale", 1.5)
            .bool("deepseek41.expert_weights_norm", true)
            .str("tokenizer.ggml.model", "gpt2")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .i32_array("tokenizer.ggml.token_type", &vec![1; s.n_vocab])
            .str_array::<&str>("tokenizer.ggml.merges", &[])
            .u32("tokenizer.ggml.padding_token_id", 1);

        let engram_layers = s.engram_layers();
        if !engram_layers.is_empty() {
            let cols = s.engram_cols();
            let n_cols = engram_layers.len() * cols;
            let multipliers: Vec<u64> = (0..engram_layers.len() * s.engram_ngram_size)
                .map(|i| 1_234_567 + i as u64 * 89_101)
                .collect();
            let vocab: Vec<u64> = (0..n_cols).map(|i| 100 + i as u64).collect();
            let mut offsets = Vec::with_capacity(n_cols);
            let mut running = 0u64;
            for &size in &vocab {
                offsets.push(running);
                running += size;
            }
            let token_map: Vec<i32> =
                (0..s.n_vocab).map(|i| (i % s.engram_compressed_vocab) as i32).collect();
            file = file
                .u32_array(
                    "deepseek41.ple.layers",
                    &engram_layers.iter().map(|&l| l as u32).collect::<Vec<_>>(),
                )
                .u32("deepseek41.ple.ngram_size", s.engram_ngram_size as u32)
                .u32("deepseek41.ple.heads_per_ngram", s.engram_heads_per_ngram as u32)
                .u32("deepseek41.embedding_length_per_layer_input", s.engram_row_dim as u32)
                .u64_array("deepseek41.ple.layer_multipliers", &multipliers)
                .u64_array("deepseek41.ple.head_vocab_sizes", &vocab)
                .u64_array("deepseek41.ple.head_offsets", &offsets)
                .u32("deepseek41.engram.vocab_size", s.engram_vocab_size as u32)
                .u32("deepseek41.engram.pad_token_id", s.engram_pad_token_id as u32)
                .u32("deepseek41.engram.compressed_vocab_size", s.engram_compressed_vocab as u32)
                .i32_array("deepseek41.engram.token_map", &token_map);
        }
        if let Some(d) = &s.dspark {
            file = file
                .u32("deepseek41.dspark.block_size", d.block_size as u32)
                .u32("deepseek41.dspark.noise_token_id", d.noise_token_id as u32)
                .u32_array(
                    "deepseek41.dspark.target_layers",
                    &d.target_layers.iter().map(|&l| l as u32).collect::<Vec<_>>(),
                )
                .u32("deepseek41.dspark.markov_rank", d.markov_rank as u32)
                .u32("deepseek41.dspark.expert_count", d.expert_count as u32)
                .u32("deepseek41.dspark.expert_used_count", d.expert_used_count as u32);
        }
        file
    }

    fn layer(&self, file: &mut File<'_>, at: usize, kind: Kind) {
        let s = &self.shape;
        let n = s.n_embd;
        let name = |what: &str| format!("blk.{at}.{what}");
        let q_dim = s.n_head * s.head_dim;
        let group_cols = q_dim / s.output_groups;
        let o_lora = s.output_groups * s.output_lora_rank;
        let wide = s.n_stream * n;
        let n_mix = s.n_stream * (2 + s.n_stream);

        file.vector(&name("attn_norm.weight"), n, 1.0, 0.1);
        file.vector(&name("attn_sinks.weight"), s.n_head, 0.0, 0.1);
        file.matrix(&name("attn_q_a.weight"), &[n, s.q_lora_rank], 1.0);
        file.vector(&name("attn_q_a_norm.weight"), s.q_lora_rank, 1.0, 0.1);
        file.matrix(&name("attn_q_b.weight"), &[s.q_lora_rank, q_dim], 1.0);
        file.matrix(&name("attn_kv.weight"), &[n, s.head_dim], 1.0);
        file.vector(&name("attn_kv_a_norm.weight"), s.head_dim, 1.0, 0.1);
        file.matrix(&name("attn_output_a.weight"), &[group_cols, o_lora], 1.0);
        file.matrix(&name("attn_output_b.weight"), &[o_lora, n], 1.0);
        if kind.kv_source {
            file.matrix(&name("attn_compressor_kv.weight"), &[n, s.head_dim], 1.0);
            file.vector(&name("attn_compressor_norm.weight"), s.head_dim, 1.0, 0.1);
            if kind.compression > 1 {
                file.matrix(&name("attn_compressor_gate.weight"), &[n, s.head_dim], 1.0);
            }
        }
        if kind.indexer_source {
            file.matrix(
                &name("indexer.attn_q_b.weight"),
                &[s.q_lora_rank, s.indexer_heads * s.indexer_key_dim],
                1.0,
            );
            file.matrix(&name("indexer.proj.weight"), &[n, s.indexer_heads], 1.0);
            if kind.kv_source {
                file.matrix(&name("indexer.attn_k.weight"), &[s.head_dim, s.indexer_key_dim], 1.0);
                file.vector(&name("indexer.k_norm.weight"), s.indexer_key_dim, 1.0, 0.1);
            }
        }
        for which in ["attn", "ffn"] {
            file.matrix(&name(&format!("hc_{which}_fn.weight")), &[wide, n_mix], 1.0);
            file.vector(&name(&format!("hc_{which}_base.weight")), n_mix, 0.0, 0.1);
            file.vector(&name(&format!("hc_{which}_scale.weight")), 3, 0.1, 0.02);
        }
        file.vector(&name("ffn_norm.weight"), n, 1.0, 0.1);
        file.matrix(&name("ffn_gate_inp.weight"), &[n, s.n_expert], 1.0);
        file.vector(&name("exp_probs_b.bias"), s.n_expert, 0.0, 0.1);
        file.vector(&name("exp_probs_b_vl.bias"), s.n_expert, 0.0, 0.1);
        file.matrix(&name("ffn_gate_shexp.weight"), &[n, s.expert_ff], 1.0);
        file.matrix(&name("ffn_up_shexp.weight"), &[n, s.expert_ff], 1.0);
        file.matrix(&name("ffn_down_shexp.weight"), &[s.expert_ff, n], 1.0);
        file.matrix(&name("ffn_gate_exps.weight"), &[n, s.expert_ff, s.n_expert], 1.0);
        file.matrix(&name("ffn_up_exps.weight"), &[n, s.expert_ff, s.n_expert], 1.0);
        file.matrix(&name("ffn_down_exps.weight"), &[s.expert_ff, n, s.n_expert], 1.0);
        if kind.engram {
            file.matrix(
                &name("engram_kv.weight"),
                &[s.engram_cols() * s.engram_row_dim, (s.n_stream + 1) * n],
                1.0,
            );
            file.tensor(&name("engram_gate.weight"), &[n, s.n_stream], 1.0, 0.1);
        }
    }
}

/// The file being written.
struct File<'s> {
    of: &'s Synthetic,
    builder: GgufBuilder,
}

impl File<'_> {
    fn add(&mut self, name: &str, dims: &[usize], data: Vec<u8>) {
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        self.builder = std::mem::take(&mut self.builder).tensor(name, &dims, GgmlType::F32, data);
    }

    /// Adds a matrix of `dims`, `gain` times the RMS of its inputs.
    fn matrix(&mut self, name: &str, dims: &[usize], gain: f32) {
        let scale = gain / (dims[0] as f32).sqrt();
        self.tensor(name, dims, scale, 0.0);
    }

    /// Adds a tensor of `dims` whose values have mean `mean` and deviation
    /// `scale`.
    fn tensor(&mut self, name: &str, dims: &[usize], scale: f32, mean: f32) {
        let count: usize = dims.iter().product();
        let values = normal_at(self.of.seed, name, 0, count, scale, mean);
        let data = values.into_iter().flat_map(f32::to_le_bytes).collect();
        self.add(name, dims, data);
    }

    fn vector(&mut self, name: &str, len: usize, mean: f32, scale: f32) {
        self.tensor(name, &[len], scale, mean);
    }
}
