//! A writer for small made-up `muse-glimmer` models, as GGUF files, so that the architecture and
//! the dense pipeline are tested without the 30B file. The values of a tensor depend only on its
//! seed, so a model is the same on every machine.

use ares_gguf::GgufBuilder;

use crate::muse_glimmer::config::ARCHITECTURE;

/// The width of a head, the one the implementation runs.
const HEAD_DIM: usize = 128;

/// A made-up model.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// Per layer: whether it reads a sliding window, with rotation, and not every cell without.
    pub sliding: Vec<bool>,
    /// The cells of the window.
    pub window: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ctx: u32,
    /// The soft cap of the logits.
    pub cap: f32,
    /// Whether the norm weights differ from layer to layer and from value to value: all 1, they
    /// hide a post-norm that is swapped or taken from the wrong layer.
    pub varied_norms: bool,
}

impl Shape {
    /// A model of a few layers for the configuration and the CPU reference.
    pub fn small(sliding: &[bool], window: usize) -> Self {
        Self {
            sliding: sliding.to_vec(),
            window,
            n_embd: 128,
            n_ff: 128,
            n_vocab: 32,
            n_head: 2,
            n_head_kv: 1,
            n_ctx: 64,
            cap: 20.0,
            varied_norms: false,
        }
    }

    /// The model the pipeline runs: three sliding layers and a global one, norms that differ, and
    /// a soft cap of 0.5 on logits of about that size (a cap of 20 leaves tanh linear). Its
    /// context is larger than the ring of a sliding layer (3 pages of 128 cells for a window of
    /// 200 and steps of 128 rows), so a few hundred cells wrap it.
    pub fn kernels() -> Self {
        Self {
            n_ff: 256,
            n_head: 4,
            n_head_kv: 2,
            n_ctx: 1024,
            cap: 0.5,
            varied_norms: true,
            ..Self::small(&[true, true, false, true], 200)
        }
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self) -> Vec<u8> {
        let (q_dim, kv_dim) = (self.n_head * HEAD_DIM, self.n_head_kv * HEAD_DIM);
        let (n_embd, n_ff) = (self.n_embd, self.n_ff);
        let key = |what: &str| format!("{ARCHITECTURE}.{what}");
        let mut b = GgufBuilder::new()
            .str("general.architecture", ARCHITECTURE)
            .u32(&key("block_count"), self.sliding.len() as u32)
            .u32(&key("context_length"), self.n_ctx)
            .u32(&key("embedding_length"), n_embd as u32)
            .u32(&key("feed_forward_length"), n_ff as u32)
            .u32(&key("attention.head_count"), self.n_head as u32)
            .u32(&key("attention.head_count_kv"), self.n_head_kv as u32)
            .u32(&key("attention.key_length"), HEAD_DIM as u32)
            .u32(&key("attention.value_length"), HEAD_DIM as u32)
            .f32(&key("attention.layer_norm_rms_epsilon"), 1e-5)
            .u32(&key("attention.sliding_window"), self.window as u32)
            .bool_array(&key("attention.sliding_window_pattern"), &self.sliding)
            .f32(&key("rope.freq_base"), 500_000.0)
            .f32(&key("final_logit_softcapping"), self.cap)
            .f32(&key("logit_scale"), 0.19611613);
        b = matrix(b, "token_embd.weight", n_embd, self.n_vocab, 1);
        b = self.norm(b, "output_norm.weight", n_embd, 3);
        b = matrix(b, "output.weight", n_embd, self.n_vocab, 2);
        for layer in 0..self.sliding.len() {
            let name = |what: &str| format!("blk.{layer}.{what}.weight");
            let seed = 100 * (layer as u64 + 1);
            for (what, len, at) in [
                ("attn_norm", n_embd, 11),
                ("post_attention_norm", n_embd, 12),
                ("ffn_norm", n_embd, 13),
                ("post_ffw_norm", n_embd, 14),
                ("attn_q_norm", HEAD_DIM, 15),
                ("attn_k_norm", HEAD_DIM, 16),
            ] {
                b = self.norm(b, &name(what), len, seed + at);
            }
            for (what, cols, rows, at) in [
                ("attn_q", n_embd, q_dim, 1),
                ("attn_gate", n_embd, q_dim, 2),
                ("attn_k", n_embd, kv_dim, 3),
                ("attn_v", n_embd, kv_dim, 4),
                ("attn_output", q_dim, n_embd, 5),
                ("ffn_gate", n_embd, n_ff, 6),
                ("ffn_up", n_embd, n_ff, 7),
                ("ffn_down", n_ff, n_embd, 8),
            ] {
                b = matrix(b, &name(what), cols, rows, seed + at);
            }
        }
        b.build()
    }

    /// The weight of a norm: 1 everywhere, or values of 0.4 to 1.6 that differ with `seed`.
    fn norm(&self, b: GgufBuilder, name: &str, len: usize, seed: u64) -> GgufBuilder {
        let weight = match self.varied_norms {
            true => values(len, seed).iter().map(|v| 1.0 + v * 4.0).collect(),
            false => vec![1.0; len],
        };
        b.tensor_f32(name, &[len as u64], &weight)
    }
}

/// `count` values in `[-0.15, 0.15]`.
fn values(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
            let top = ((x >> 33) as u32) % 2001;
            (top as f32 - 1000.0) / 1000.0 * 0.15
        })
        .collect()
}

fn matrix(b: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
    b.tensor_f32(name, &[cols as u64, rows as u64], &values(cols * rows, seed))
}
