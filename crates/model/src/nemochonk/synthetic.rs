//! A writer for small made-up models of the `nemochonk` architecture
//! (`docs/dev/studies/mistral-5-nano.md`, "The tiny model"), so that the
//! architecture can be checked without a file of 50 GB: by the tests of this
//! crate, by GPU implementations against the reference, and by the reference
//! against llama.cpp, which reads the same file.
//!
//! A model is fully determined by its [`Shape`], a seed and the tensor types.
//! The values of a tensor depend only on the seed and the tensor's name and
//! are the same on every machine (they are made as the `qwen4exp` models' are).
//! The file is laid out as llama.cpp's converter writes the published model:
//! keys, values, write strengths and taps update by update, the sigmoids of the
//! stream weights applied, what the streams keep as a diagonal matrix, `ssm_a`
//! negative.
//!
//! # What the values are made for
//!
//! - The matrices in front of the activation have a gain of [`UP_GAIN`], so its
//!   clamp bends many values. (A larger input would do nothing: it is normed.)
//! - The weights of the indexer's heads have both signs, so many cells score
//!   below 0 and rows pick some of those.
//! - The bias of the router moves the choice, and in the first layer with
//!   experts one expert ([`FAVOURED`]) has a bias of 1: every token picks it,
//!   and its weight must not show the bias.
//! - The first recurrent layer without a second half has one head with the
//!   largest decay factor of the published file ([`FORGETFUL`]): it forgets its
//!   state at every token.
//! - Every epsilon of the architecture decides something. An epsilon shows only
//!   where the square it is added to is about as small, so one place is faint
//!   for each: the embeddings have the published file's scale ([`EMBEDDING`]) and
//!   layer 0 reads them with its small weights, 0.05 a stream; and [`Faint`]
//!   names the layers of the others.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

use crate::nemochonk::config::UPDATES;
use crate::qwen4exp::synthetic::{encode, has_encoder, made_up_blocks, normal_at};

/// The gain of the matrices in front of the activation: their outputs have
/// about this RMS, half of the clamp.
pub const UP_GAIN: f32 = 8.0;

/// The gain of the matrices behind the activation, whose values have an RMS of
/// about 60: it brings the outputs back to about 1.
const DOWN_GAIN: f32 = 1.0 / 60.0;

/// The expert with a bias of 1 in the first layer that has experts.
pub const FAVOURED: usize = 5;

/// `ssm_a` of the last head of the first layer that is a recurrent mixer alone:
/// the largest in the published file.
pub const FORGETFUL: f32 = -2550.0;

/// The RMS of an embedding. In the published file the mean square of a token's
/// is 1e-4 to 5e-4 (measured on a text of code), near the epsilon of the norms.
pub const EMBEDDING: f32 = 0.014;

/// What the mixer of layer 0 reads of each stream, as in the published file,
/// where the three weights add up to 0.149. The mean square of the read is then
/// 4.4e-6, less than the epsilon of 1e-5 in the norm behind it.
const FAINT_READ: Spread = Spread { mean: 0.05, scale: 0.005 };

/// The RMS of what the epsilons of a layer in [`Faint`] are added to: near the
/// root of 1e-6, the epsilon of the layer norms.
const FAINT: f32 = 1e-3;

/// The layers of a made-up model with a value as small as an epsilon. `None`
/// where the model has no layer of the kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Faint {
    /// The last layer that is a recurrent mixer alone. The convolution's taps of
    /// its first query head and of its last key head, in every update, are so
    /// small that the squares of a head add up to about 1e-6. The two are apart
    /// because a query's length alone cancels in the norm behind the head.
    pub delta: Option<usize>,
    /// The last recurrent layer with experts: the sum of its routed experts has a
    /// mean square of about 1e-5.
    pub routed: Option<usize>,
    /// The last attention layer: its input, which the indexer's queries are
    /// normed from, and the indexer's keys in front of their norm have a variance
    /// of about 1e-6. The matrices that read the input make up for it.
    pub indexer: Option<usize>,
}

/// What one layer of a made-up model is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    /// An attention layer; otherwise recurrent.
    pub attention: bool,
    /// Its second half.
    pub second: Second,
}

/// The second half of a layer of a made-up model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Second {
    /// None.
    None,
    /// A dense part.
    Dense,
    /// Experts.
    Experts,
}

/// The sizes of a made-up model.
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
    /// Whether a tokenizer reads the vocabulary, as a served model needs it: the 256 bytes of the
    /// byte-level alphabet as its first tokens, through the published file's pre-tokenizer, and the
    /// rest control tokens, which no text makes. Otherwise the tokens are made-up names (`t0`,
    /// `t1`, ...).
    pub byte_vocab: bool,
    /// The trained context.
    pub n_ctx: usize,
    /// Heads of the recurrent layers.
    pub delta_heads: usize,
    /// The width of a query and key head of the recurrent layers.
    pub state_size: usize,
    /// The width of a value head of the recurrent layers.
    pub value_dim: usize,
    /// Taps of the recurrent layers' convolution.
    pub conv_kernel: usize,
    /// Query heads of the attention layers.
    pub n_head: usize,
    /// The width of an attention head.
    pub head_dim: usize,
    /// Indexer query heads.
    pub indexer_heads: usize,
    /// The width of an indexer key.
    pub indexer_dim: usize,
    /// The cells a row reads at most.
    pub top_k: usize,
    /// Routed experts per layer.
    pub n_expert: usize,
    /// Experts a token uses.
    pub n_expert_used: usize,
    /// The width the routed experts read and write.
    pub latent: usize,
    /// The inner width of the experts, routed and shared.
    pub expert_ff: usize,
    /// The inner width of the dense parts.
    pub dense_ff: usize,
    /// How large the weights of the norm behind the routed experts' sum are, which is what these
    /// give beside the shared expert.
    pub routed_gain: f32,
}

impl Shape {
    /// The tiny model: every kind of layer of the published model, the first
    /// and the last without experts and layers without them between those that
    /// have some; the kernels' widths; a budget of 32 cells, so that some forty
    /// tokens test the selection. About 8 million values with its MTP block.
    ///
    /// It has eight indexer heads, where the study planned two and the published
    /// model has four. A cell whose products are all negative scores exactly 0.
    /// With four heads one row in ten had its limit among such cells (measured
    /// with seed 1), and which of them it reads is open: llama.cpp chose others
    /// than the reference in one row of 48, and every later layer differed there.
    pub fn tiny() -> Self {
        let layer = |attention, second| Kind { attention, second };
        Self {
            layers: vec![
                layer(false, Second::Dense),
                layer(false, Second::None),
                layer(true, Second::Experts),
                layer(false, Second::Experts),
                layer(false, Second::None),
                layer(true, Second::Experts),
                layer(false, Second::Dense),
            ],
            n_embd: 256,
            n_stream: 3,
            n_vocab: 512,
            byte_vocab: false,
            n_ctx: 4096,
            delta_heads: 2,
            state_size: 128,
            value_dim: 64,
            conv_kernel: 4,
            n_head: 2,
            head_dim: 256,
            indexer_heads: 8,
            indexer_dim: 128,
            top_k: 32,
            n_expert: 16,
            n_expert_used: 4,
            latent: 128,
            expert_ff: 128,
            dense_ff: 256,
            routed_gain: 1.0,
        }
    }

    /// The tiny model's layers with sizes of which no two are equal, but for those the kernels fix
    /// (keys of 128 and values of 64 in the recurrent heads, attention heads of 256): for the
    /// device kernels, where a size in the place of another must show.
    ///
    /// It has one layer more, a recurrent one with experts in front of the last, so that two devices
    /// that take half of the layers each have as many with experts.
    pub fn kernels() -> Self {
        let mut layers = Self::tiny().layers;
        layers.insert(6, Kind { attention: false, second: Second::Experts });
        Self {
            layers,
            n_embd: 384,
            n_vocab: 640,
            delta_heads: 4,
            n_head: 3,
            // More than a step of eight rows can pick, so that a tier smaller than all misses some.
            n_expert: 72,
            n_expert_used: 5,
            // Experts so large that their slots can lend the scratch of a wide step.
            latent: 256,
            expert_ff: 512,
            dense_ff: 768,
            // The kernels round what an expert reads and its hidden values. With experts as strong as
            // the tiny model's that alone moves the logits of the row in the middle by 0.01 to 0.16
            // of their size, with these by 0.003 to 0.015 (the reference with llama.cpp's rounding,
            // eight seeds and two texts, 2026-12-29).
            routed_gain: 0.25,
            ..Self::tiny()
        }
    }

    /// The layers whose epsilons decide something.
    pub fn faint(&self) -> Faint {
        let last = |attention, second: Option<Second>| {
            self.layers.iter().rposition(|kind| {
                kind.attention == attention && second.is_none_or(|second| kind.second == second)
            })
        };
        Faint {
            delta: last(false, Some(Second::None)),
            routed: last(false, Some(Second::Experts)),
            indexer: last(true, None),
        }
    }

    /// A sequence of `n` tokens that depends on `seed`.
    pub fn tokens(&self, n: usize, seed: u64) -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % self.n_vocab as u64) as u32
            })
            .collect()
    }
}

/// The element types of a made-up model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Types {
    /// Everything `f32`. With it llama.cpp's CPU backend rounds no activation,
    /// so what remains between it and the reference is rounding.
    F32,
    /// The types of the published UD-Q4_K_XL file: the experts in MXFP4 (blocks
    /// of made-up content, not the encoding of a float matrix), the other
    /// matrices in Q8_0, the router, the weights of the indexer's heads and
    /// every vector in `f32`.
    Shipped,
    /// The experts as in the published file, everything else `f32`: products that round no
    /// activation around those that do.
    FloatsAndExperts,
    /// The types of the published file, but queries, keys and values of the recurrent layers in
    /// three of their own and the decay's input in BF16, as the smaller published files have them.
    Mixed,
}

/// What of a model a file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holds {
    /// The model alone, as the published quants.
    Model,
    /// The model with its MTP block behind the layers.
    ModelAndBlock,
    /// The MTP block alone, with the model's embedding and head a second time,
    /// as the published `mtp-*.gguf`.
    Block,
}

/// A made-up model.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthetic {
    /// Its sizes.
    pub shape: Shape,
    /// The seed of its values.
    pub seed: u64,
    /// The element types of its tensors.
    pub types: Types,
}

/// How the values of a tensor are drawn: with this mean and deviation, within
/// three and a half deviations.
#[derive(Clone, Copy)]
struct Spread {
    mean: f32,
    scale: f32,
}

impl Spread {
    /// The same values, each `factor` times as large.
    fn times(self, factor: f32) -> Self {
        Self { mean: self.mean * factor, scale: self.scale * factor }
    }
}

impl Synthetic {
    /// The model of [`Shape::tiny`] with `seed`, all `f32`.
    pub fn tiny(seed: u64) -> Self {
        Self { shape: Shape::tiny(), seed, types: Types::F32 }
    }

    /// The same model with other tensor types.
    pub fn types(mut self, types: Types) -> Self {
        self.types = types;
        self
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>, holds: Holds) -> std::io::Result<()> {
        std::fs::write(path, self.bytes(holds))
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self, holds: Holds) -> Vec<u8> {
        self.file(holds).build()
    }

    /// The file before it is laid out, for a test that adds to it.
    pub fn file(&self, holds: Holds) -> GgufBuilder {
        let s = &self.shape;
        let mut file = File { of: self, builder: self.metadata(holds != Holds::Model) };
        let n = s.n_embd;
        file.matrix("token_embd.weight", &[n, s.n_vocab], EMBEDDING * (n as f32).sqrt());
        file.matrix("output.weight", &[n, s.n_vocab], 3.0);
        if holds != Holds::Block {
            file.vector("output_norm.weight", n, NORM);
            file.vector("hc_head_read.weight", s.n_stream, READ);
            for (at, &kind) in s.layers.iter().enumerate() {
                self.layer(&mut file, at, kind);
            }
        }
        if holds != Holds::Model {
            self.block(&mut file);
        }
        file.builder
    }

    /// The metadata of the file, with the MTP block's entries at the end of the
    /// arrays when `block`.
    fn metadata(&self, block: bool) -> GgufBuilder {
        let s = &self.shape;
        let mut kinds = s.layers.clone();
        if block {
            kinds.push(Kind { attention: true, second: Second::Experts });
        }
        let per_block = |value: &dyn Fn(&Kind) -> usize| -> Vec<u32> {
            kinds.iter().map(|kind| value(kind) as u32).collect()
        };
        let kv_heads = per_block(&|kind| usize::from(kind.attention));
        let dense = per_block(&|kind| if kind.second == Second::Dense { s.dense_ff } else { 0 });
        let experts =
            per_block(&|kind| if kind.second == Second::Experts { s.expert_ff } else { 0 });
        let mut file = GgufBuilder::new()
            .str("general.architecture", "nemochonk")
            .str("general.name", "ares synthetic nemochonk");
        let sizes = [
            ("block_count", kinds.len()),
            ("context_length", s.n_ctx),
            ("embedding_length", s.n_embd),
            ("vocab_size", s.n_vocab),
            ("attention.head_count", s.n_head),
            ("attention.key_length", s.head_dim),
            ("attention.value_length", s.head_dim),
            ("attention.indexer.head_count", s.indexer_heads),
            ("attention.indexer.key_length", s.indexer_dim),
            ("attention.indexer.top_k", s.top_k),
            ("ssm.conv_kernel", s.conv_kernel),
            ("ssm.group_count", s.delta_heads),
            ("ssm.time_step_rank", s.delta_heads),
            ("ssm.state_size", s.state_size),
            ("ssm.inner_size", s.delta_heads * s.value_dim),
            ("hyper_connection.count", s.n_stream),
            ("expert_count", s.n_expert),
            ("expert_used_count", s.n_expert_used),
            ("expert_shared_count", 1),
            ("expert_gating_func", 2),
            ("moe_latent_size", s.latent),
        ];
        for (key, value) in sizes {
            file = file.u32(&format!("nemochonk.{key}"), value as u32);
        }
        if block {
            file = file.u32("nemochonk.nextn_predict_layers", 1);
        }
        let (tokens, types) = match s.byte_vocab {
            true => crate::synthetic::vocab::byte_vocabulary(s.n_vocab),
            false => ((0..s.n_vocab).map(|i| format!("t{i}")).collect(), vec![1; s.n_vocab]),
        };
        if s.byte_vocab {
            file = file.str("tokenizer.ggml.pre", "tekken-num3");
        }
        file.u32_array("nemochonk.attention.head_count_kv", &kv_heads)
            .u32_array("nemochonk.feed_forward_length", &dense)
            .u32_array("nemochonk.expert_feed_forward_length", &experts)
            .f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5)
            .f32("nemochonk.attention.layer_norm_epsilon", 1e-6)
            .f32("nemochonk.rope.freq_base", 10_000.0)
            .f32("nemochonk.expert_weights_scale", 3.16)
            .bool("nemochonk.expert_weights_norm", true)
            .str("nemochonk.router_bias_space", "score")
            .str("tokenizer.ggml.model", "gpt2")
            .str_array("tokenizer.ggml.tokens", &tokens)
            .i32_array("tokenizer.ggml.token_type", &types)
            .str_array::<&str>("tokenizer.ggml.merges", &[])
    }

    fn layer(&self, file: &mut File<'_>, at: usize, kind: Kind) {
        let s = &self.shape;
        let n = s.n_embd;
        let name = |what: &str| format!("blk.{at}.{what}");
        let faint = s.faint().indexer == Some(at);
        let norm = if faint { NORM.times(FAINT) } else { NORM };
        file.vector(&name("attn_norm.weight"), n, norm);
        file.streams(at, "attn", if at == 0 { FAINT_READ } else { READ });
        if kind.attention {
            self.attention(file, at, faint);
        } else {
            self.delta(file, at, kind);
        }
        if kind.second == Second::None {
            return;
        }
        file.vector(&name("ffn_norm.weight"), n, NORM);
        file.streams(at, "ffn", READ);
        if kind.second == Second::Dense {
            file.matrix(&name("ffn_up.weight"), &[n, s.dense_ff], UP_GAIN);
            file.matrix(&name("ffn_down.weight"), &[s.dense_ff, n], DOWN_GAIN);
        } else {
            file.vector(&name("hc_moe_read.weight"), s.n_stream, READ);
            self.experts(file, at);
        }
    }

    fn delta(&self, file: &mut File<'_>, at: usize, kind: Kind) {
        let s = &self.shape;
        let (n, heads) = (s.n_embd, s.delta_heads);
        let (keys, values) = (heads * s.state_size, heads * s.value_dim);
        let name = |what: &str| format!("blk.{at}.{what}");
        file.matrix(&name("attn_q.weight"), &[n, keys], 1.5);
        file.matrix(&name("attn_k.weight"), &[n, UPDATES * keys], 1.5);
        file.matrix(&name("attn_v.weight"), &[n, UPDATES * values], 1.5);
        file.matrix(&name("attn_gate.weight"), &[n, values], 1.5);
        file.matrix(&name("attn_output.weight"), &[values, n], 1.5);
        file.matrix(&name("ssm_alpha.weight"), &[n, heads], 2.0);
        file.matrix(&name("ssm_beta.weight"), &[n, UPDATES * heads], 2.0);
        let channels = keys + UPDATES * (keys + values);
        let taps = Spread { mean: 0.0, scale: 0.5 };
        // The squares of a head's `state_size` values, each half its input, whose RMS is
        // about 1.5, add up to 1e-6 with this.
        let small = 1e-3 / (0.75 * (s.state_size as f32).sqrt());
        let faint = s.faint().delta == Some(at);
        file.floats(&name("ssm_conv1d.weight"), &[s.conv_kernel, channels], taps, |i, tap| {
            // The query's heads, then the keys': update by update, the heads inside.
            let head = i / s.conv_kernel / s.state_size;
            let update_key = (heads..(1 + UPDATES) * heads).contains(&head);
            let chosen = head == 0 || (update_key && head % heads == heads - 1);
            if faint && chosen { tap * small } else { tap }
        });
        file.vector(&name("ssm_dt.bias"), heads, Spread { mean: 0.0, scale: 1.0 });
        file.vector(&name("ssm_norm.weight"), values, NORM);
        // -exp(A_log): negative, over two orders of magnitude.
        let first_alone =
            s.layers.iter().position(|k| !k.attention && k.second == Second::None) == Some(at);
        debug_assert!(!first_alone || kind.second == Second::None);
        let factor = Spread { mean: -1.0, scale: 1.2 };
        file.floats(&name("ssm_a.weight"), &[heads], factor, |head, log| {
            if first_alone && head + 1 == heads { FORGETFUL } else { -log.exp() }
        });
    }

    /// The attention of layer `at`. With `faint` its input is [`FAINT`] times as large as in the
    /// other layers: only the indexer's own norms are to see it.
    fn attention(&self, file: &mut File<'_>, at: usize, faint: bool) {
        let s = &self.shape;
        let (n, id) = (s.n_embd, s.indexer_dim);
        let name = |what: &str| format!("blk.{at}.{what}");
        // The products of queries and keys have a deviation of about 2, so the
        // softmax is not flat.
        let gain = if faint { 1.5 / FAINT } else { 1.5 };
        file.matrix(&name("attn_q.weight"), &[n, s.n_head * s.head_dim], gain);
        file.matrix(&name("attn_k.weight"), &[n, s.head_dim], gain);
        file.matrix(&name("attn_v.weight"), &[n, s.head_dim], gain);
        file.matrix(&name("attn_output.weight"), &[s.n_head * s.head_dim, n], 1.5);
        file.matrix(&name("indexer.attn_q_b.weight"), &[n, s.indexer_heads * id], 1.5);
        file.matrix(&name("indexer.attn_k.weight"), &[n, id], 1.5);
        file.matrix(&name("indexer.proj.weight"), &[n, s.indexer_heads], gain);
        for (which, len) in [("q_norm", n), ("k_norm", id)] {
            file.vector(&name(&format!("indexer.{which}.weight")), len, NORM);
            let bias = Spread { mean: 0.0, scale: 0.1 };
            file.vector(&name(&format!("indexer.{which}.bias")), len, bias);
        }
    }

    fn experts(&self, file: &mut File<'_>, at: usize) {
        let s = &self.shape;
        let (n, latent, ff) = (s.n_embd, s.latent, s.expert_ff);
        let name = |what: &str| format!("blk.{at}.{what}");
        file.vector(&name("ffn_pre_exp_norm.weight"), n, NORM);
        // The router's logits are spread over a few units.
        file.matrix(&name("ffn_gate_inp.weight"), &[n, s.n_expert], 2.0);
        let first = s.layers.iter().position(|k| k.second == Second::Experts) == Some(at);
        let bias = Spread { mean: 0.0, scale: 0.1 };
        file.floats(&name("exp_probs_b.bias"), &[s.n_expert], bias, |expert, bias| {
            if first && expert == FAVOURED { 1.0 } else { bias }
        });
        file.matrix(&name("ffn_latent_down.weight"), &[n, latent], 1.0);
        file.matrix(&name("ffn_up_exps.weight"), &[latent, ff, s.n_expert], UP_GAIN);
        // The sum of an ordinary layer's picks has an RMS of about 1.
        let down = if s.faint().routed == Some(at) { DOWN_GAIN * 3.0 * FAINT } else { DOWN_GAIN };
        file.matrix(&name("ffn_down_exps.weight"), &[ff, latent, s.n_expert], down);
        file.vector(&name("ffn_routed_norm.weight"), latent, NORM.times(s.routed_gain));
        file.matrix(&name("ffn_latent_up.weight"), &[latent, n], 1.0);
        file.matrix(&name("ffn_up_shexp.weight"), &[n, ff], UP_GAIN);
        file.matrix(&name("ffn_down_shexp.weight"), &[ff, n], DOWN_GAIN);
    }

    /// The MTP block, as the layer behind the model's.
    fn block(&self, file: &mut File<'_>) {
        let n = self.shape.n_embd;
        let at = self.shape.layers.len();
        let name = |what: &str| format!("blk.{at}.{what}");
        file.matrix(&name("nextn.eh_proj.weight"), &[2 * n, n], 1.0);
        for norm in
            ["nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_norm", "ffn_norm"]
        {
            file.vector(&name(&format!("{norm}.weight")), n, NORM);
        }
        self.attention(file, at, false);
        self.experts(file, at);
    }
}

/// The weights of a norm.
const NORM: Spread = Spread { mean: 1.0, scale: 0.1 };

/// What a half reads of a stream, a sigmoid.
const READ: Spread = Spread { mean: 0.5, scale: 0.1 };

/// The file being written.
struct File<'s> {
    of: &'s Synthetic,
    builder: GgufBuilder,
}

impl File<'_> {
    fn add(&mut self, name: &str, dims: &[usize], ty: GgmlType, data: Vec<u8>) {
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        self.builder = std::mem::take(&mut self.builder).tensor(name, &dims, ty, data);
    }

    /// Adds a matrix `[cols, rows, ...]` whose outputs have about `gain` times
    /// the RMS of its inputs, in the type the model gives it.
    fn matrix(&mut self, name: &str, dims: &[usize], gain: f32) {
        let ty = match self.of.types {
            Types::F32 => GgmlType::F32,
            _ if name.ends_with("_exps.weight") => GgmlType::MXFP4,
            Types::FloatsAndExperts => GgmlType::F32,
            _ if name.ends_with("ffn_gate_inp.weight") => GgmlType::F32,
            _ if name.ends_with("indexer.proj.weight") => GgmlType::F32,
            Types::Mixed if name.ends_with("attn_k.weight") => GgmlType::Q4_0,
            Types::Mixed if name.ends_with("attn_v.weight") => GgmlType::Q5_0,
            Types::Mixed if name.ends_with("ssm_alpha.weight") => GgmlType::BF16,
            Types::Mixed | Types::Shipped => GgmlType::Q8_0,
        };
        let rms = gain / (dims[0] as f32).sqrt();
        let count: usize = dims.iter().product();
        let seed = self.of.seed;
        let data = if has_encoder(ty) {
            encode(name, dims[0], ty, &normal_at(seed, name, 0, count, rms, 0.0))
        } else {
            let blocks = count / ty.block_values() as usize;
            made_up_blocks(seed, name, ty, dims, rms, 0..blocks)
        };
        self.add(name, dims, ty, data);
    }

    /// Adds an `f32` tensor of drawn values, each changed by `change`, which is
    /// given its index.
    fn floats(
        &mut self,
        name: &str,
        dims: &[usize],
        spread: Spread,
        change: impl Fn(usize, f32) -> f32,
    ) {
        let count = dims.iter().product();
        let drawn = normal_at(self.of.seed, name, 0, count, spread.scale, spread.mean);
        let data = drawn
            .into_iter()
            .enumerate()
            .flat_map(|(i, value)| change(i, value).to_le_bytes())
            .collect();
        self.add(name, dims, GgmlType::F32, data);
    }

    fn vector(&mut self, name: &str, len: usize, spread: Spread) {
        self.floats(name, &[len], spread, |_, value| value);
    }

    /// Adds the stream weights of the half `which` of layer `at`, which reads `read`.
    fn streams(&mut self, at: usize, which: &str, read: Spread) {
        let hc = self.of.shape.n_stream;
        let name = |what: &str| format!("blk.{at}.hc_{which}_{what}.weight");
        self.vector(&name("read"), hc, read);
        self.vector(&name("write"), hc, Spread { mean: 1.0, scale: 0.2 });
        // Between 0.90 and 0.97, as in the published model.
        let keep = Spread { mean: 0.935, scale: 0.0095 };
        self.floats(
            &name("mix"),
            &[hc, hc],
            keep,
            |i, value| {
                if i / hc == i % hc { value } else { 0.0 }
            },
        );
    }
}
