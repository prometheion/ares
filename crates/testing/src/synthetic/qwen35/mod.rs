//! A small made-up `qwen35` model, written as a GGUF file with `GgufBuilder`,
//! and its weights as generated: the model the tests of the architecture,
//! the dense pipeline and the server use instead of a real Qwen3.5/Qwen3.8 file.
//!
//! The shape defaults to eight blocks of width 64 (blocks 3 and 7 are
//! attention), three value heads per key head, two query heads per key/value
//! head and a vocabulary of 128 made-up token names. With [`Shape::byte_vocab`]
//! the file carries a byte-level vocabulary (the 256 bytes plus the tokens of
//! Qwen3.5's chat template) and that template, so the server can tokenize,
//! detokenize and serve conversations from it. [`Synthetic::draft_bytes`]
//! writes the same next-token block as a file of architecture `qwen35-mtp`.
//!
//! The weights depend only on the seed and the shape; the values are drawn in
//! a fixed order with no thread or clock in them.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

use crate::synthetic::vocab::{
    QWEN35_CHAT_TEMPLATE, QWEN35_SPECIAL_TOKENS, byte_vocab_len, qwen35_byte_vocabulary,
    qwen35_special_id,
};

/// The shape of a made-up `qwen35` model. Defaults give eight blocks (blocks 3
/// and 7 are attention), three value heads per key head and two query heads
/// per key/value head, which is the grouping of the 27B model.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub sections: [u32; 4],
    pub rope_base: f32,
    pub eps: f32,
    pub interval: usize,
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub state: usize,
    /// Adds the next-token-prediction block after the model's blocks.
    pub nextn: bool,
    /// Leaves out `output.weight`, so the head is `token_embd.weight`.
    pub tied: bool,
    /// Writes a byte-level vocabulary and Qwen3.5's chat template, so that a
    /// server can read text with the file. Otherwise the tokens are made-up
    /// names (`t0`, `t1`, ...) and there is no template.
    pub byte_vocab: bool,
    /// How the matrices are stored: `F32` or a type `ares_quant::quantize`
    /// encodes (`Q8_0` is what the tests use), or NVFP4, whose matrices have factors as a converted
    /// file's do. Vectors and norms stay `F32`.
    pub matrix_type: GgmlType,
    /// Biases the output head so that served byte-level models emit printable
    /// ASCII text rather than arbitrary bytes and control tokens: every token's
    /// embedding carries a large constant in the first value, and the head's
    /// first column is positive only for printable ASCII tokens. The weights
    /// stay deterministic; a test of the server gets text it can stop, stream
    /// and compare.
    pub printable_output: bool,
    /// How much the attention blocks add to the residual stream: the scale of
    /// `attn_output.weight`. At 1 an attention block averages the values of
    /// many positions into a small contribution, and a model whose attention
    /// is broken still answers nearly as the good one does; a larger gain
    /// makes the answer depend on which positions the queries find. (A
    /// sharper output head is no remedy: rounding noise in nats grows with
    /// the head's gain as the signal does.)
    pub attention_gain: f64,
    pub seed: u64,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            n_layer: 8,
            n_embd: 64,
            n_ff: 96,
            n_vocab: 128,
            n_ctx: 512,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 32,
            rope_dim: 16,
            sections: [3, 3, 2, 0],
            rope_base: 10_000_000.0,
            eps: 1e-6,
            interval: 4,
            conv_kernel: 4,
            k_heads: 2,
            v_heads: 6,
            state: 16,
            nextn: false,
            tied: false,
            byte_vocab: false,
            matrix_type: GgmlType::F32,
            printable_output: false,
            attention_gain: 1.0,
            seed: 7,
        }
    }
}

impl Shape {
    /// The default shape with a byte-level vocabulary and Qwen3.5's chat
    /// template, sized for a server: 288 tokens (the 256 bytes, the 18 tokens
    /// of the template and 14 spare control tokens) and a context of 262 144
    /// tokens, as the real qwen35 files say.
    pub fn byte_vocab() -> Self {
        Self { n_vocab: 288, n_ctx: 262_144, byte_vocab: true, ..Self::default() }
    }

    /// The smallest vocabulary a byte-level `qwen35` shape can carry: the 256
    /// bytes and the control tokens of the chat template.
    pub const fn byte_vocab_min() -> usize {
        byte_vocab_len(QWEN35_SPECIAL_TOKENS)
    }

    /// The served shape the numerical tests and the self-check run on:
    /// [`Shape::byte_vocab`] at widths every row of a `Q4_K` matrix holds
    /// (embedding 256, feed-forward 512, query and value widths 256, a head of
    /// 64 and recurrent state 128), with its matrices in `Q4_K` as the real
    /// qwen35 files are in K-quants. About 3 MiB: small enough to load in a
    /// test, and through the same weight kernels and log lines as a real model.
    /// The weights are unbiased, so its output depends on every block and on
    /// the prompt, and its attention blocks add as much as the others (an
    /// `attention_gain` of 6), so that a model with broken attention gives
    /// answers that differ from the good one's by more than the rounding of
    /// any device class.
    pub fn served() -> Self {
        Self {
            n_embd: 256,
            n_ff: 512,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 256,
            rope_dim: 64,
            sections: [11, 11, 10, 0],
            k_heads: 2,
            v_heads: 6,
            state: 128,
            matrix_type: GgmlType::Q4_K,
            printable_output: false,
            attention_gain: 6.0,
            ..Self::byte_vocab()
        }
    }

    /// The served shape with the printable output head for server suites that
    /// need readable text to stop, stream and compare. Numeric tests and the
    /// self-check use [`Shape::served`] instead: the head flattens the model's
    /// dependence on the prompt and on the blocks.
    pub fn served_printable() -> Self {
        Self { printable_output: true, attention_gain: 1.0, ..Self::served() }
    }

    pub fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.interval)
    }
    pub fn key_dim(&self) -> usize {
        self.k_heads * self.state
    }
    pub fn value_dim(&self) -> usize {
        self.v_heads * self.state
    }
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// One tensor as generated: its GGUF dimensions and the values it holds when
/// decoded.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    /// What the file's tensor decodes to. For a quantized type these are the
    /// values of [`Tensor::bytes`] decoded, not the values drawn: quantizing
    /// decoded values again does not give the same blocks back, so the file
    /// writes `bytes` as they are. Change them through [`Tensor::set_values`].
    pub values: Vec<f32>,
    pub ty: GgmlType,
    /// The tensor as the file stores it, when `ty` is not `F32`.
    pub bytes: Vec<u8>,
    /// What the decoded `bytes` are multiplied by to give `values`: not 1 for a matrix of NVFP4,
    /// and then a tensor of the file beside it (`<matrix>.scale`).
    pub factor: f32,
}

impl Tensor {
    /// A tensor of `ty` that holds `values` as the type stores them.
    pub fn new(name: String, dims: Vec<u64>, ty: GgmlType, values: Vec<f32>) -> Self {
        let mut tensor =
            Tensor { name, dims, values: Vec::new(), ty, bytes: Vec::new(), factor: 1.0 };
        tensor.set_values(values);
        tensor
    }

    /// Replaces the tensor's values by `values` as its type stores them: they
    /// are encoded once, and `values` and `bytes` hold the same tensor after.
    pub fn set_values(&mut self, values: Vec<f32>) {
        if self.ty == GgmlType::F32 {
            self.values = values;
            self.bytes.clear();
            return;
        }
        let mut bytes = vec![0u8; self.ty.bytes_for(values.len() as u64).unwrap() as usize];
        if self.ty == GgmlType::NVFP4 {
            // The embedding's rows are read, not multiplied: no factor applies to them.
            if self.name != "token_embd.weight" {
                let largest = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                self.factor = largest / (6.0 * 448.0);
            }
            bytes = crate::blocks::nvfp4_blocks(&values, self.factor);
        } else {
            ares_quant::quantize(self.ty, &values, &mut bytes).unwrap();
        }
        self.bytes = bytes;
        self.values = self.decoded();
    }

    /// What the stored bytes and the factor make.
    fn decoded(&self) -> Vec<f32> {
        let n: u64 = self.dims.iter().product();
        let mut decoded = vec![0.0f32; n as usize];
        ares_quant::dequantize(self.ty, &self.bytes, &mut decoded).unwrap();
        decoded.iter_mut().for_each(|v| *v *= self.factor);
        decoded
    }

    /// Adds the tensor to a file. A test that wrote `values` or `ty` directly
    /// gets a panic in a debug build when the stored bytes no longer decode to
    /// the values.
    fn add_to(&self, b: GgufBuilder) -> GgufBuilder {
        if self.ty == GgmlType::F32 {
            return b.tensor_f32(&self.name, &self.dims, &self.values);
        }
        debug_assert!(
            self.decoded() == self.values,
            "tensor {}: `values` changed without `set_values`",
            self.name
        );
        let b = b.tensor(&self.name, &self.dims, self.ty, self.bytes.clone());
        if self.factor == 1.0 {
            return b;
        }
        let scale = self.name.replace(".weight", ".scale");
        b.tensor_f32(&scale, &[1], &[self.factor])
    }
}

/// A generated model.
#[derive(Clone, Debug)]
pub struct Synthetic {
    pub shape: Shape,
    pub tensors: Vec<Tensor>,
    /// The number of tokens the vocabulary lists, when it is not `n_vocab`.
    pub listed_tokens: Option<usize>,
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

impl Synthetic {
    pub fn new(shape: Shape) -> Self {
        let mut rng = Rng(shape.seed);
        let mut tensors = Vec::new();
        let s = &shape;
        let matrix = |rng: &mut Rng,
                      tensors: &mut Vec<Tensor>,
                      name: String,
                      cols: usize,
                      rows: usize,
                      gain: f64| {
            let sigma = gain / (cols as f64).sqrt();
            let values: Vec<f32> =
                (0..cols * rows).map(|_| (rng.normal() * sigma) as f32).collect();
            tensors.push(Tensor::new(name, vec![cols as u64, rows as u64], s.matrix_type, values));
        };
        let vector = |rng: &mut Rng,
                      tensors: &mut Vec<Tensor>,
                      name: String,
                      dims: Vec<u64>,
                      f: &dyn Fn(&mut Rng) -> f64| {
            let n: u64 = dims.iter().product();
            let values: Vec<f32> = (0..n).map(|_| f(rng) as f32).collect();
            tensors.push(Tensor::new(name, dims, GgmlType::F32, values));
        };
        let norm = |r: &mut Rng| 1.0 + 0.1 * r.normal();

        matrix(&mut rng, &mut tensors, "token_embd.weight".into(), s.n_embd, s.n_vocab, 1.0);
        vector(&mut rng, &mut tensors, "output_norm.weight".into(), vec![s.n_embd as u64], &norm);
        if !s.tied {
            matrix(&mut rng, &mut tensors, "output.weight".into(), s.n_embd, s.n_vocab, 1.0);
        }
        let blocks = s.n_layer + usize::from(s.nextn);
        for l in 0..blocks {
            let p = |what: &str| format!("blk.{l}.{what}");
            let attention = l >= s.n_layer || s.is_attention(l);
            vector(&mut rng, &mut tensors, p("attn_norm.weight"), vec![s.n_embd as u64], &norm);
            vector(
                &mut rng,
                &mut tensors,
                p("post_attention_norm.weight"),
                vec![s.n_embd as u64],
                &norm,
            );
            matrix(&mut rng, &mut tensors, p("ffn_gate.weight"), s.n_embd, s.n_ff, 1.0);
            matrix(&mut rng, &mut tensors, p("ffn_up.weight"), s.n_embd, s.n_ff, 1.0);
            matrix(&mut rng, &mut tensors, p("ffn_down.weight"), s.n_ff, s.n_embd, 1.0);
            if attention {
                let q = s.n_head * s.head_dim;
                let kv = s.n_head_kv * s.head_dim;
                matrix(&mut rng, &mut tensors, p("attn_q.weight"), s.n_embd, q * 2, 1.5);
                matrix(&mut rng, &mut tensors, p("attn_k.weight"), s.n_embd, kv, 1.5);
                matrix(&mut rng, &mut tensors, p("attn_v.weight"), s.n_embd, kv, 1.0);
                matrix(
                    &mut rng,
                    &mut tensors,
                    p("attn_output.weight"),
                    q,
                    s.n_embd,
                    s.attention_gain,
                );
                vector(
                    &mut rng,
                    &mut tensors,
                    p("attn_q_norm.weight"),
                    vec![s.head_dim as u64],
                    &norm,
                );
                vector(
                    &mut rng,
                    &mut tensors,
                    p("attn_k_norm.weight"),
                    vec![s.head_dim as u64],
                    &norm,
                );
            } else {
                matrix(&mut rng, &mut tensors, p("attn_qkv.weight"), s.n_embd, s.conv_dim(), 1.0);
                matrix(&mut rng, &mut tensors, p("attn_gate.weight"), s.n_embd, s.value_dim(), 1.0);
                vector(
                    &mut rng,
                    &mut tensors,
                    p("ssm_conv1d.weight"),
                    vec![s.conv_kernel as u64, s.conv_dim() as u64],
                    &|r| 0.5 * r.normal(),
                );
                vector(&mut rng, &mut tensors, p("ssm_dt.bias"), vec![s.v_heads as u64], &|r| {
                    0.3 * r.normal()
                });
                vector(&mut rng, &mut tensors, p("ssm_a"), vec![s.v_heads as u64], &|r| {
                    -(0.2 + 2.0 * r.uniform())
                });
                matrix(&mut rng, &mut tensors, p("ssm_beta.weight"), s.n_embd, s.v_heads, 1.0);
                matrix(&mut rng, &mut tensors, p("ssm_alpha.weight"), s.n_embd, s.v_heads, 1.0);
                vector(&mut rng, &mut tensors, p("ssm_norm.weight"), vec![s.state as u64], &norm);
                matrix(&mut rng, &mut tensors, p("ssm_out.weight"), s.value_dim(), s.n_embd, 1.0);
            }
            if l >= s.n_layer {
                matrix(
                    &mut rng,
                    &mut tensors,
                    p("nextn.eh_proj.weight"),
                    2 * s.n_embd,
                    s.n_embd,
                    1.0,
                );
                vector(
                    &mut rng,
                    &mut tensors,
                    p("nextn.enorm.weight"),
                    vec![s.n_embd as u64],
                    &norm,
                );
                vector(
                    &mut rng,
                    &mut tensors,
                    p("nextn.hnorm.weight"),
                    vec![s.n_embd as u64],
                    &norm,
                );
                vector(
                    &mut rng,
                    &mut tensors,
                    p("nextn.shared_head_norm.weight"),
                    vec![s.n_embd as u64],
                    &norm,
                );
            }
        }
        if shape.printable_output {
            assert!(shape.byte_vocab, "printable output needs a byte-level vocabulary");
            let n_embd = shape.n_embd;
            for t in &mut tensors {
                match t.name.as_str() {
                    "token_embd.weight" => {
                        for row in 0..shape.n_vocab {
                            t.values[row * n_embd] = 100.0;
                        }
                    }
                    "output_norm.weight" => {
                        t.values.fill(1.0);
                    }
                    "output.weight" => {
                        for row in 0..shape.n_vocab {
                            // Token ids 0..=255 are the bytes; `a` to `z` are
                            // the tokens the served model writes. Their values
                            // spread by 0.64 nats a letter through the first
                            // value of the hidden state (its RMS is 16): the
                            // top letter has p about 0.45 at temperature 0.9,
                            // sampling gives different texts, and a step's
                            // rounding does not change a pick.
                            let letter = (b'a' as usize..=b'z' as usize).contains(&row);
                            t.values[row * n_embd] = if letter {
                                1.0 + 0.04 * ((row - b'a' as usize) as f32)
                            } else {
                                -5.0
                            };
                        }
                    }
                    _ => {}
                }
            }
            // Store the edited matrices in their types.
            for t in &mut tensors {
                if t.ty != GgmlType::F32 {
                    let values = std::mem::take(&mut t.values);
                    t.set_values(values);
                }
            }
        }
        Synthetic { shape, tensors, listed_tokens: None }
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// The metadata as the real files have it (plus a vocabulary of the right
    /// size, so that llama.cpp and the server can load the file too), without
    /// the key `skip`.
    pub fn metadata(&self, skip: Option<&str>) -> GgufBuilder {
        enum Kv {
            U(usize),
            F(f32),
            Sections([i32; 4]),
        }
        let s = &self.shape;
        let mut keys = vec![
            ("block_count", Kv::U(s.n_layer + usize::from(s.nextn))),
            ("context_length", Kv::U(s.n_ctx)),
            ("embedding_length", Kv::U(s.n_embd)),
            ("feed_forward_length", Kv::U(s.n_ff)),
            ("attention.head_count", Kv::U(s.n_head)),
            ("attention.head_count_kv", Kv::U(s.n_head_kv)),
            ("attention.key_length", Kv::U(s.head_dim)),
            ("attention.value_length", Kv::U(s.head_dim)),
            ("attention.layer_norm_rms_epsilon", Kv::F(s.eps)),
            ("rope.dimension_count", Kv::U(s.rope_dim)),
            ("rope.dimension_sections", Kv::Sections(s.sections.map(|n| n as i32))),
            ("rope.freq_base", Kv::F(s.rope_base)),
            ("ssm.conv_kernel", Kv::U(s.conv_kernel)),
            ("ssm.state_size", Kv::U(s.state)),
            ("ssm.group_count", Kv::U(s.k_heads)),
            ("ssm.time_step_rank", Kv::U(s.v_heads)),
            ("ssm.inner_size", Kv::U(s.value_dim())),
            ("full_attention_interval", Kv::U(s.interval)),
        ];
        if s.nextn {
            keys.push(("nextn_predict_layers", Kv::U(1)));
        }
        let mut b = GgufBuilder::new()
            .str("general.architecture", "qwen35")
            .str("general.name", "ares synthetic qwen35");
        for (key, value) in keys {
            if Some(key) == skip {
                continue;
            }
            let full = format!("qwen35.{key}");
            b = match value {
                Kv::U(v) => b.u32(&full, v as u32),
                Kv::F(v) => b.f32(&full, v),
                Kv::Sections(v) => b.i32_array(&full, &v),
            };
        }
        let listed = self.listed_tokens.unwrap_or(s.n_vocab);
        let b = b.str("tokenizer.ggml.model", "gpt2");
        if s.byte_vocab {
            let (tokens, types) = qwen35_byte_vocabulary(s.n_vocab);
            let tokens: Vec<&str> = tokens.iter().take(listed).map(String::as_str).collect();
            let types = &types[..listed];
            b.str("tokenizer.ggml.pre", "qwen35")
                .str_array("tokenizer.ggml.tokens", &tokens)
                .i32_array("tokenizer.ggml.token_type", types)
                .str_array::<&str>("tokenizer.ggml.merges", &[])
                .u32(
                    "tokenizer.ggml.eos_token_id",
                    qwen35_special_id("<|endoftext|>").expect("a token of the template"),
                )
                .str("tokenizer.chat_template", QWEN35_CHAT_TEMPLATE)
        } else {
            let tokens: Vec<String> = (0..listed).map(|i| format!("t{i}")).collect();
            b.str_array("tokenizer.ggml.tokens", &tokens)
                .i32_array("tokenizer.ggml.token_type", &vec![1; listed])
                .str_array::<&str>("tokenizer.ggml.merges", &[])
        }
    }

    pub fn builder(&self) -> GgufBuilder {
        self.tensors.iter().fold(self.metadata(None), |b, t| t.add_to(b))
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self) -> Vec<u8> {
        self.builder().build()
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.bytes())
    }

    /// The bytes of a file that holds the next-token-prediction block alone,
    /// of architecture `qwen35-mtp`, as `--drafters` takes it: the block at
    /// layer `n_layer` under the model's names (`blk.<n_layer>.*`), beside a
    /// copy of the model's embedding, head and output norm. The same weights
    /// the file carries when [`Shape::nextn`] is true.
    ///
    /// # Panics
    ///
    /// Panics when [`Synthetic::listed_tokens`] is not the model's vocabulary.
    pub fn draft_bytes(&self) -> Vec<u8> {
        assert!(
            self.listed_tokens.is_none_or(|listed| listed == self.shape.n_vocab),
            "an MTP file's copies need the model's whole vocabulary"
        );
        let shape = Shape { nextn: true, ..self.shape.clone() };
        let full = Synthetic::new(shape);
        let layer = self.shape.n_layer;
        let prefix = format!("blk.{layer}.");
        let mut b = GgufBuilder::new()
            .str("general.architecture", "qwen35-mtp")
            .str("general.name", "ares synthetic qwen35 MTP block")
            .u32("qwen35-mtp.block_count", (layer + 1) as u32)
            .u32("qwen35-mtp.embedding_length", self.shape.n_embd as u32);
        for t in &full.tensors {
            let copy = ["token_embd.weight", "output.weight", "output_norm.weight"]
                .iter()
                .any(|name| t.name == *name);
            if copy || t.name.starts_with(&prefix) {
                b = t.add_to(b);
            }
        }
        if self.shape.tied {
            // `mtp_of_file` takes a copy of `output.weight` in the file too;
            // a tied model uses its embedding table as the head.
            let t =
                Tensor { name: "output.weight".into(), ..full.tensor("token_embd.weight").clone() };
            b = t.add_to(b);
        }
        b.build()
    }
}
