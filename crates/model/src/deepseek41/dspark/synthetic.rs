//! A writer for small made-up DSpark drafter files, with the same geometry as
//! the made-up main model's `deepseek41.dspark.*` description.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

use crate::deepseek41::dspark::config::Config;
use crate::deepseek41::synthetic::Shape as MainShape;
use crate::qwen4exp::synthetic::normal_at;

/// A made-up DSpark drafter.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthetic {
    /// Its geometry; it can be changed before writing.
    pub config: Config,
    /// The seed of its values.
    pub seed: u64,
}

impl Synthetic {
    /// The drafter for the made-up main model's `Shape::tiny` geometry.
    pub fn tiny(seed: u64) -> Self {
        let main = MainShape::tiny();
        let d = main.dspark.expect("Shape::tiny has a DSpark description");
        Self {
            config: Config {
                n_layer: 3,
                n_embd: main.n_embd,
                n_ff: main.expert_ff,
                n_head: main.n_head,
                n_head_kv: 1,
                head_dim: main.head_dim,
                rope_dim: main.rope_dim,
                rope_base: 10_000.0,
                eps: 1e-5,
                q_lora_rank: main.q_lora_rank,
                output_groups: main.output_groups,
                output_lora_rank: main.output_lora_rank,
                window: main.sliding_window,
                block: d.block_size,
                target_layers: d.target_layers.iter().map(|&l| l as u32).collect(),
                noise_token: d.noise_token_id as u32,
                n_vocab: main.n_vocab,
                experts: crate::deepseek41::dspark::config::Experts {
                    count: d.expert_count,
                    used: d.expert_used_count,
                    ff: main.expert_ff,
                    shared: 1,
                    weights_scale: 1.5,
                    weights_norm: true,
                    gating_func: 4,
                },
                hc: crate::deepseek41::dspark::config::HyperConnection {
                    count: main.n_stream,
                    sinkhorn_iterations: main.sinkhorn_iterations,
                    epsilon: 1e-6,
                    single_pass: true,
                },
                clamp_exp: vec![10.0; 3],
                clamp_shexp: vec![10.0; 3],
                sample_from_anchor: true,
                has_confidence_head: true,
                markov_rank: d.markov_rank,
            },
            seed,
        }
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self) -> Vec<u8> {
        self.file().build()
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.bytes())
    }

    /// The file before it is laid out, for a test that adds to it.
    pub fn file(&self) -> GgufBuilder {
        let c = &self.config;
        let n = c.n_embd;
        let n_head = c.n_head;
        let head_dim = c.head_dim;
        let q_dim = n_head * head_dim;
        let group_cols = q_dim / c.output_groups;
        let o_lora = c.output_groups * c.output_lora_rank;
        let wide = c.hc.count * n;
        let n_mix = c.hc.count * (2 + c.hc.count);
        let tokens: Vec<String> = (0..c.n_vocab).map(|i| format!("t{i}")).collect();
        let zeros = vec![0u32; c.n_layer];
        let mut file = GgufBuilder::new()
            .str("general.architecture", super::config::ARCHITECTURE)
            .str("general.name", "ares synthetic deepseek41 dspark")
            .u32("dflash.block_count", c.n_layer as u32)
            .u32("dflash.context_length", 2048)
            .u32("dflash.embedding_length", n as u32)
            .u32("dflash.feed_forward_length", c.n_ff as u32)
            .u32("dflash.attention.head_count", n_head as u32)
            .u32("dflash.attention.head_count_kv", c.n_head_kv as u32)
            .u32("dflash.attention.key_length", head_dim as u32)
            .u32("dflash.attention.value_length", head_dim as u32)
            .u32("dflash.rope.dimension_count", c.rope_dim as u32)
            .f32("dflash.rope.freq_base", c.rope_base)
            .f32("dflash.attention.layer_norm_rms_epsilon", c.eps)
            .u32("dflash.attention.q_lora_rank", c.q_lora_rank as u32)
            .u32("dflash.attention.sliding_window", c.window as u32)
            .u32("dflash.attention.output_group_count", c.output_groups as u32)
            .u32("dflash.attention.output_lora_rank", c.output_lora_rank as u32)
            .u32_array("dflash.attention.compress_ratios", &zeros)
            .u32("dflash.expert_count", c.experts.count as u32)
            .u32("dflash.expert_used_count", c.experts.used as u32)
            .u32("dflash.expert_feed_forward_length", c.experts.ff as u32)
            .u32("dflash.expert_shared_count", c.experts.shared as u32)
            .f32("dflash.expert_weights_scale", c.experts.weights_scale)
            .bool("dflash.expert_weights_norm", c.experts.weights_norm)
            .u32("dflash.expert_gating_func", c.experts.gating_func as u32)
            .f32_array("dflash.swiglu_clamp_exp", &c.clamp_exp)
            .f32_array("dflash.swiglu_clamp_shexp", &c.clamp_shexp)
            .u32("dflash.hyper_connection.count", c.hc.count as u32)
            .u32("dflash.hyper_connection.sinkhorn_iterations", c.hc.sinkhorn_iterations as u32)
            .f32("dflash.hyper_connection.epsilon", c.hc.epsilon)
            .bool("dflash.hyper_connection.single_pass", c.hc.single_pass)
            .u32("dflash.block_size", c.block as u32)
            .u32_array("dflash.target_layers", &c.target_layers)
            .bool("dflash.sample_from_anchor", c.sample_from_anchor)
            .bool("dflash.has_confidence_head", c.has_confidence_head)
            .str("tokenizer.ggml.model", "gpt2")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .i32_array("tokenizer.ggml.token_type", &vec![1; c.n_vocab])
            .str_array::<&str>("tokenizer.ggml.merges", &[])
            .u32("tokenizer.ggml.padding_token_id", 1)
            .u32("tokenizer.ggml.mask_token_id", c.noise_token);
        let mut out = Writer { synthetic: self, builder: file };
        out.matrix("fc.weight", &[c.target_layers.len() * n, n], 1.0);
        out.vector("enc.output_norm.weight", n, 1.0, 0.1);
        out.vector("output_norm.weight", n, 1.0, 0.1);
        out.matrix("markov_w1.weight", &[c.markov_rank, c.n_vocab], 1.0);
        out.matrix("markov_w2.weight", &[c.markov_rank, c.n_vocab], 1.0);
        out.vector("conf_proj.weight", n + c.markov_rank, 0.0, 0.1);
        for layer in 0..c.n_layer {
            let name = |what: &str| format!("blk.{layer}.{what}");
            out.vector(&name("attn_norm.weight"), n, 1.0, 0.1);
            out.vector(&name("attn_sinks.weight"), n_head, 0.0, 0.1);
            out.matrix(&name("attn_q_a.weight"), &[n, c.q_lora_rank], 1.0);
            out.vector(&name("attn_q_a_norm.weight"), c.q_lora_rank, 1.0, 0.1);
            out.matrix(&name("attn_q_b.weight"), &[c.q_lora_rank, q_dim], 1.0);
            out.matrix(&name("attn_kv.weight"), &[n, head_dim], 1.0);
            out.vector(&name("attn_kv_a_norm.weight"), head_dim, 1.0, 0.1);
            out.matrix(&name("attn_output_a.weight"), &[group_cols, o_lora], 1.0);
            out.matrix(&name("attn_output_b.weight"), &[o_lora, n], 1.0);
            for which in ["attn", "ffn"] {
                out.matrix(&name(&format!("hc_{which}_fn.weight")), &[wide, n_mix], 1.0);
                out.vector(&name(&format!("hc_{which}_base.weight")), n_mix, 0.0, 0.1);
                out.vector(&name(&format!("hc_{which}_scale.weight")), 3, 0.1, 0.02);
            }
            out.vector(&name("ffn_norm.weight"), n, 1.0, 0.1);
            out.matrix(&name("ffn_gate_inp.weight"), &[n, c.experts.count], 1.0);
            out.vector(&name("exp_probs_b.bias"), c.experts.count, 0.0, 0.1);
            out.matrix(&name("ffn_gate_shexp.weight"), &[n, c.experts.ff], 1.0);
            out.matrix(&name("ffn_up_shexp.weight"), &[n, c.experts.ff], 1.0);
            out.matrix(&name("ffn_down_shexp.weight"), &[c.experts.ff, n], 1.0);
            out.matrix(&name("ffn_gate_exps.weight"), &[n, c.experts.ff, c.experts.count], 1.0);
            out.matrix(&name("ffn_up_exps.weight"), &[n, c.experts.ff, c.experts.count], 1.0);
            out.matrix(&name("ffn_down_exps.weight"), &[c.experts.ff, n, c.experts.count], 1.0);
        }
        file = out.builder;
        file
    }
}

struct Writer<'s> {
    synthetic: &'s Synthetic,
    builder: GgufBuilder,
}

impl Writer<'_> {
    fn matrix(&mut self, name: &str, dims: &[usize], gain: f32) {
        let scale = gain / (dims[0] as f32).sqrt();
        self.tensor(name, dims, scale, 0.0);
    }

    fn vector(&mut self, name: &str, len: usize, mean: f32, scale: f32) {
        self.tensor(name, &[len], scale, mean);
    }

    fn tensor(&mut self, name: &str, dims: &[usize], scale: f32, mean: f32) {
        let count: usize = dims.iter().product();
        let values = normal_at(self.synthetic.seed, name, 0, count, scale, mean);
        let data: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        self.builder = std::mem::take(&mut self.builder).tensor(name, &dims, GgmlType::F32, data);
    }
}
