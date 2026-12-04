//! A writer for small made-up models of the `qwen4exp` architecture
//! (`docs/dev/studies/qwen4exp-architecture.md`, section 8.3), so that the
//! architecture can be checked without the 63 GiB file: by the tests of this
//! crate, by GPU implementations against the reference, and by the reference
//! against the llama.cpp fork, which reads the same file.
//!
//! A model is fully determined by its [`Shape`], a seed and the tensor types.
//! The values of a tensor depend only on the seed and the tensor's name, are
//! drawn with integer arithmetic and a few multiplications, and are therefore
//! the same on every machine. Scales are chosen so that activations stay
//! finite over many layers and so that router logits and block scores are
//! spread out: a random router packs its logits so closely that two
//! implementations pick different experts.
//!
//! The file carries every tensor of section 2.3 and the metadata of 2.2, with
//! a placeholder vocabulary so that llama.cpp loads it.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

/// The n-gram embedding of a made-up model.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramShape {
    /// The layer that applies it.
    pub layer: usize,
    /// Tokens hashed together at most.
    pub ngram_size: usize,
    /// Table rows per n-gram order.
    pub heads_per_ngram: usize,
    /// Taps of the convolution.
    pub conv_kernel: usize,
    /// The token that cuts the hash window.
    pub eos_token: u32,
    /// The token an image cell hashes as.
    pub image_token: u32,
    /// Rows of each head, `(ngram_size - 1) * heads_per_ngram` values.
    pub head_vocab: Vec<u64>,
    /// Rows of the table that no head addresses (the real table has 90).
    pub spare_rows: u64,
}

/// The sizes of a made-up model; the names are those of
/// [`Config`](crate::qwen4exp::Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// Layers.
    pub n_layer: usize,
    /// The width of one residual stream.
    pub n_embd: usize,
    /// Residual streams.
    pub n_stream: usize,
    /// The rank of the stream mixer.
    pub mixer_rank: usize,
    /// Tokens.
    pub n_vocab: usize,
    /// The trained context.
    pub n_ctx: usize,
    /// Query heads of the attention layers.
    pub n_head: usize,
    /// Key and value heads.
    pub n_head_kv: usize,
    /// The width of an attention head.
    pub head_dim: usize,
    /// Rotated values of a head.
    pub rope_dim: usize,
    /// Rotated pairs per position stream.
    pub rope_sections: [u32; 4],
    /// The rotary base.
    pub rope_base: f32,
    /// Every `interval`-th layer is an attention layer.
    pub interval: usize,
    /// Indexer query heads.
    pub indexer_heads: usize,
    /// The width of an indexer key.
    pub indexer_dim: usize,
    /// Cells per indexer block.
    pub block: usize,
    /// The selection budget in cells.
    pub top_k: usize,
    /// Taps of the recurrent layers' convolution.
    pub conv_kernel: usize,
    /// Key heads of the recurrent layers.
    pub n_k_heads: usize,
    /// Value heads of the recurrent layers.
    pub n_v_heads: usize,
    /// The width of a recurrent head.
    pub state_size: usize,
    /// Routed experts per layer.
    pub n_expert: usize,
    /// Experts a token uses.
    pub n_expert_used: usize,
    /// The inner width of a routed expert.
    pub expert_ff: usize,
    /// The inner width of the shared expert.
    pub shared_ff: usize,
    /// The n-gram embedding, when the model has one.
    pub ngram: Option<NgramShape>,
}

impl Shape {
    /// The shape the tests use. It exercises every rule section 8.3 lists:
    /// eight layers, two of them attention; an indexer budget of two blocks;
    /// three value heads per key head; two query heads per key/value head;
    /// four times as many experts as a token uses; three streams, so that a
    /// division by the stream count is not a division by a power of two; an
    /// n-gram layer with a small table and the real hash multipliers.
    pub fn small() -> Self {
        Self {
            n_layer: 8,
            n_embd: 32,
            n_stream: 3,
            mixer_rank: 5,
            n_vocab: 96,
            n_ctx: 4096,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 12,
            rope_dim: 8,
            rope_sections: [2, 1, 1, 0],
            rope_base: 10000.0,
            interval: 4,
            indexer_heads: 3,
            indexer_dim: 10,
            block: 4,
            top_k: 8,
            conv_kernel: 4,
            n_k_heads: 2,
            n_v_heads: 6,
            state_size: 6,
            n_expert: 12,
            n_expert_used: 3,
            expert_ff: 10,
            shared_ff: 14,
            ngram: Some(NgramShape {
                layer: 1,
                ngram_size: 3,
                heads_per_ngram: 2,
                conv_kernel: 4,
                eos_token: 7,
                image_token: 9,
                head_vocab: vec![101, 103, 107, 109],
                spare_rows: 4,
            }),
        }
    }

    /// A sequence of `n` tokens that depends on `seed`, with the cut token of
    /// the n-gram hash at every thirteenth place (from the sixth on), so that
    /// the cut of the hash window occurs.
    pub fn tokens(&self, n: usize, seed: u64) -> Vec<u32> {
        let cut = self.ngram.as_ref().map(|g| g.eos_token);
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match cut {
                    Some(cut) if i % 13 == 5 => cut,
                    _ => (state % self.n_vocab as u64) as u32,
                }
            })
            .collect()
    }

    fn wide(&self) -> usize {
        self.n_stream * self.n_embd
    }

    fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.interval)
    }
}

/// The element types of a made-up model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Types {
    /// Everything `f32`. With it llama.cpp's CPU backend rounds no
    /// activation, so what remains between it and the reference is rounding.
    F32,
    /// The unquantized types of the real file: BF16 for the mixers, the
    /// indexer projections, `ssm_alpha`, `ssm_beta`, `ple_key` and
    /// `ple_value`, F16 for `ple_conv1d`, `f32` for everything else (which is
    /// quantized in the real file).
    Shipped,
    /// The types of [`Types::Shipped`], and the matrices of the recurrent and attention
    /// layers and of the shared experts quantized as the real file has them (IQ4_NL, a
    /// type whose block divides the row widths), so that the products with them take the
    /// weight kernels' integer and tile paths.
    Quantized,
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
    /// The type of the routed experts and of the n-gram table when it is not
    /// `f32`: any type [`ares_quant::quantize`] writes, or IQ4_NL (the type
    /// of the real n-gram table), whose block divides the row widths. `None`
    /// leaves them `f32`.
    pub lazy_type: Option<GgmlType>,
}

impl Synthetic {
    /// The model of [`Shape::small`] with `seed`, all `f32`.
    pub fn small(seed: u64) -> Self {
        Self { shape: Shape::small(), seed, types: Types::F32, lazy_type: None }
    }

    /// The same model with other tensor types.
    pub fn types(mut self, types: Types) -> Self {
        self.types = types;
        self
    }

    /// The bytes of the GGUF file.
    ///
    /// # Panics
    ///
    /// Panics when [`Synthetic::lazy_type`] names a type that cannot hold the
    /// rows of this shape.
    pub fn bytes(&self) -> Vec<u8> {
        let mut file = File::default();
        self.metadata(&mut file);
        self.tensors(&mut file, None, None);
        file.build()
    }

    /// The bytes of the GGUF file with the routed experts in any weight type: gate and up
    /// as `gate_ty`, down as `down_ty`. A type the writer has an encoder for (the float
    /// types, IQ4_NL and what [`ares_quant::quantize`] writes: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0)
    /// holds the encoding of the experts' values. Every other type holds valid blocks of
    /// made-up content, not the encoding of any float matrix: what they decode to is the
    /// model. Everything else is as in [`Synthetic::bytes`].
    ///
    /// # Panics
    ///
    /// Panics when a type cannot hold the rows of this shape (gate and up have rows of
    /// `n_embd` values, down of `expert_ff`) or holds no weights.
    pub fn bytes_with_experts(&self, gate_ty: GgmlType, down_ty: GgmlType) -> Vec<u8> {
        let mut file = File::default();
        self.metadata(&mut file);
        self.tensors(&mut file, Some((gate_ty, down_ty)), None);
        file.build()
    }

    /// The bytes of the GGUF file with the routed experts as [`Synthetic::bytes_with_experts`]
    /// makes them (as [`Synthetic::bytes`] when `experts` is `None`) and the matrices the
    /// device multiplies unquantized in `float_path`: the stream mixers' (`hc_*` and
    /// `output_hc_*`: down, up and inject) and the n-gram block's projections (`ple_key`,
    /// `ple_value`). A type without an encoder holds made-up blocks, as for the experts.
    ///
    /// # Panics
    ///
    /// Panics when a type cannot hold the rows of this shape: `float_path` needs rows of
    /// `n_stream * n_embd`, `mixer_rank` and `n_embd` values.
    pub fn bytes_with_types(
        &self,
        experts: Option<(GgmlType, GgmlType)>,
        float_path: GgmlType,
    ) -> Vec<u8> {
        let mut file = File::default();
        self.metadata(&mut file);
        self.tensors(&mut file, experts, Some(float_path));
        file.build()
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.bytes())
    }

    /// The bytes of a file that holds an MTP block for this model, laid out
    /// as Strata packs the real one (section 2.5 of the specification): the
    /// architecture `qwen4exp-mtp`, the checkpoint's tensor names under `mtp.`,
    /// norm weights as the `w` of `1 + w`, gate and up of the routed experts in
    /// one tensor and the indexer's two projections in one. The types follow
    /// [`Synthetic::types`]; `experts` gives the routed experts another type
    /// (gate and up, down), as [`Synthetic::bytes_with_experts`] does.
    ///
    /// # Panics
    ///
    /// Panics when a type cannot hold the rows of this shape.
    pub fn draft_bytes(&self, experts: Option<(GgmlType, GgmlType)>) -> Vec<u8> {
        let mut file = File::default();
        file.put(|f| f.str("general.architecture", "qwen4exp-mtp"));
        file.put(|f| f.str("general.name", "ares synthetic qwen4exp MTP block"));
        self.mtp_tensors(&mut file, experts);
        file.build()
    }

    /// The bytes of a file that holds the same MTP block as
    /// [`Synthetic::draft_bytes`] under the fork's names, as llama.cpp's
    /// converter writes the model's own MTP files: the architecture
    /// `qwen4exp` with `block_count` one more than the model's and
    /// `nextn_predict_layers` 1, the block as that last layer under the
    /// model's tensor names and `nextn.*`, its two input projections side by
    /// side in `nextn.eh_proj` (the embedding's columns first), gate, up and
    /// the indexer's projections in tensors of their own and every norm
    /// weight as `1 + w`. The stored blocks are those of the packed file.
    /// `copies` adds an embedding and a head of the model's shape (made-up
    /// values), as the self-contained variants carry.
    pub fn draft_bytes_named(
        &self,
        experts: Option<(GgmlType, GgmlType)>,
        copies: bool,
    ) -> Vec<u8> {
        let s = &self.shape;
        let mut file = File::default();
        let layer = s.n_layer;
        file.put(|f| f.str("general.architecture", "qwen4exp"));
        file.put(|f| f.str("general.name", "ares synthetic qwen4exp MTP block, the fork's names"));
        file.put(|f| f.u32("qwen4exp.block_count", layer as u32 + 1));
        file.put(|f| f.u32("qwen4exp.nextn_predict_layers", 1));
        file.put(|f| f.u32("qwen4exp.embedding_length", s.n_embd as u32));
        file.put(|f| f.bool("qwen4exp.nextn_shared_target_tensors", !copies));
        self.named_block(&mut file, experts, false);
        if copies {
            for name in ["token_embd.weight", "output.weight"] {
                let values = self.normal(&format!("copy {name}"), s.n_embd * s.n_vocab, 1.0, 0.0);
                file.tensor(name, &[s.n_embd, s.n_vocab], GgmlType::F32, &values);
            }
        }
        file.build()
    }

    /// The bytes of the model file of [`Synthetic::bytes_with_types`] (with `experts` and the
    /// float path of the stream mixers as BF16) laid out as llama.cpp's converter writes
    /// Qwen4-35B-A3B: the products that read one input in one tensor, the rows of the first
    /// followed by those of the second (`attn_qkv_gate`: query, key and value, then the output
    /// gate; `ssm_beta_alpha`: the write strength, then the decay; `hc_*_down_inject`: the
    /// stream mixer's down projection, then its inject). The stored rows are those of the
    /// separate tensors, so the model is the same. With `block` the file carries the MTP block
    /// of [`Synthetic::draft_bytes_named`] as the layer after the model's
    /// (`nextn_predict_layers` 1, the per-layer arrays one entry longer), its mixers merged as
    /// the model's are.
    pub fn bytes_merged(&self, experts: Option<(GgmlType, GgmlType)>, block: bool) -> Vec<u8> {
        let mut kept = File::keeping();
        self.tensors(&mut kept, experts, None);
        let mut file = File::default();
        self.metadata_with(&mut file, block);
        write_merged(&mut file, kept.take_kept());
        if block {
            self.named_block(&mut file, experts, true);
        }
        file.build()
    }

    /// Writes the MTP block of [`Synthetic::draft_bytes`] into `file` under the fork's names,
    /// as layer `n_layer`; `merged` merges its stream mixers' down and inject as
    /// [`Synthetic::bytes_merged`] does.
    fn named_block(&self, file: &mut File, experts: Option<(GgmlType, GgmlType)>, merged: bool) {
        let s = &self.shape;
        let mut packed = File::keeping();
        self.mtp_tensors(&mut packed, experts);
        let mut tensors: std::collections::HashMap<String, (Vec<usize>, GgmlType, Vec<u8>)> =
            packed
                .take_kept()
                .into_iter()
                .map(|(name, dims, ty, data)| (name, (dims, ty, data)))
                .collect();
        let mut take = |name: &str| tensors.remove(name).unwrap_or_else(|| panic!("no {name}"));
        let layer = s.n_layer;
        let named = |what: &str| format!("blk.{layer}.{what}");
        // Rows of `rows` stored rows each, as the first `first` rows of each group and the rest.
        let split = |data: &[u8], groups: usize, rows: usize, first: usize| {
            let row = data.len() / (groups * rows);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for group in data.chunks_exact(rows * row) {
                a.extend_from_slice(&group[..first * row]);
                b.extend_from_slice(&group[first * row..]);
            }
            (a, b)
        };
        let plus_one = |data: Vec<u8>| -> Vec<u8> {
            data.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|v| (f32::from_le_bytes(*v) + 1.0).to_le_bytes())
                .collect()
        };
        // The two projections side by side, row by row.
        let (dims, ty, embedding) = take("mtp.fc_embedding.weight");
        let (_, hidden_ty, hidden) = take("mtp.fc_hidden.weight");
        assert_eq!(ty, hidden_ty, "the two projections are of one type");
        let row = embedding.len() / dims[1];
        let eh: Vec<u8> = embedding
            .chunks_exact(row)
            .zip(hidden.chunks_exact(row))
            .flat_map(|(e, h)| e.iter().chain(h).copied())
            .collect();
        file.raw_tensor(&named("nextn.eh_proj.weight"), &[2 * dims[0], dims[1]], ty, eh);
        let renamed = [
            ("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight", true),
            ("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight", true),
            ("mtp.hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", true),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                "nextn.hc_head_down.weight",
                false,
            ),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                "nextn.hc_head_up.weight",
                false,
            ),
            ("mtp.layers.0.self_attn.q_proj.weight", "attn_q.weight", false),
            ("mtp.layers.0.self_attn.k_proj.weight", "attn_k.weight", false),
            ("mtp.layers.0.self_attn.v_proj.weight", "attn_v.weight", false),
            ("mtp.layers.0.self_attn.o_proj.weight", "attn_output.weight", false),
            ("mtp.layers.0.self_attn.q_norm.weight", "attn_q_norm.weight", true),
            ("mtp.layers.0.self_attn.k_norm.weight", "attn_k_norm.weight", true),
            ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", true),
            ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", true),
            ("mtp.layers.0.mlp.gate.weight", "ffn_gate_inp.weight", false),
            ("mtp.layers.0.mlp.experts.down_proj", "ffn_down_exps.weight", false),
            ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", false),
            ("mtp.layers.0.mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", false),
            ("mtp.layers.0.mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", false),
        ];
        for (from, to, norm) in renamed {
            let (dims, ty, data) = take(from);
            file.raw_tensor(&named(to), &dims, ty, if norm { plus_one(data) } else { data });
        }
        for (from, to) in [("attn_hyper_connection", "attn"), ("mlp_hyper_connection", "ffn")] {
            let from = |what: &str| format!("mtp.layers.0.{from}.{what}.weight");
            let to = |what: &str| named(&format!("hc_{to}_{what}.weight"));
            let (dims, ty, data) = take(&from("hc_norm"));
            file.raw_tensor(&to("norm"), &dims, ty, plus_one(data));
            let (dims, ty, data) = take(&from("input_mix_weight_up"));
            file.raw_tensor(&to("up"), &dims, ty, data);
            let down = take(&from("input_mix_weight_down"));
            let inject = take(&from("block_inject_weight"));
            if merged {
                let (dims, ty, data) = merge_rows(down, inject);
                file.raw_tensor(&to("down_inject"), &dims, ty, data);
            } else {
                for (what, (dims, ty, data)) in [("down", down), ("inject", inject)] {
                    file.raw_tensor(&to(what), &dims, ty, data);
                }
            }
        }
        let (dims, ty, data) = take("mtp.layers.0.mlp.shared_expert_gate.weight");
        file.raw_tensor(&named("ffn_gate_inp_shexp.weight"), &dims[..1], ty, data);
        let (dims, ty, data) = take("mtp.layers.0.self_attn.indexer.index_qk_proj.weight");
        let queries = s.indexer_heads * s.indexer_dim;
        let (q, k) = split(&data, 1, dims[1], queries);
        file.raw_tensor(&named("indexer.q_proj.weight"), &[dims[0], queries], ty, q);
        file.raw_tensor(&named("indexer.k_proj.weight"), &[dims[0], dims[1] - queries], ty, k);
        let (dims, ty, data) = take("mtp.layers.0.mlp.experts.gate_up_proj");
        let (gate, up) = split(&data, dims[2], dims[1], dims[1] / 2);
        let one = [dims[0], dims[1] / 2, dims[2]];
        file.raw_tensor(&named("ffn_gate_exps.weight"), &one, ty, gate);
        file.raw_tensor(&named("ffn_up_exps.weight"), &one, ty, up);
        assert!(tensors.is_empty(), "every tensor of the block is renamed: {:?}", tensors.keys());
    }

    /// The bytes of the model file with its MTP block in it: the model's
    /// tensors (the routed experts as [`Synthetic::bytes_with_experts`] gives
    /// them) and the block's of [`Synthetic::draft_bytes`], under the same
    /// names, for `--drafters mtp`.
    pub fn bytes_with_mtp(&self, experts: (GgmlType, GgmlType)) -> Vec<u8> {
        let mut file = File::default();
        self.metadata(&mut file);
        self.tensors(&mut file, Some(experts), None);
        self.mtp_tensors(&mut file, Some(experts));
        file.build()
    }

    /// Adds the tensors of the MTP block to `file`.
    fn mtp_tensors(&self, file: &mut File, experts: Option<(GgmlType, GgmlType)>) {
        let s = &self.shape;
        let (n, wide, lr) = (s.n_embd, s.wide(), s.mixer_rank);
        let shipped = self.types != Types::F32;
        let dense = if self.types == Types::Quantized { GgmlType::IQ4_NL } else { GgmlType::F32 };
        let bf16 = if shipped { GgmlType::BF16 } else { GgmlType::F32 };
        let lazy = self.lazy_type.unwrap_or(GgmlType::F32);
        let f32t = GgmlType::F32;
        let matrix = |file: &mut File, name: &str, dims: &[usize], gain: f32, ty: GgmlType| {
            let scale = gain / (dims[0] as f32).sqrt();
            let values = self.normal(name, dims.iter().product(), scale, 0.0);
            file.tensor(name, dims, ty, &values);
        };
        let vector = |file: &mut File, name: &str, dims: &[usize], scale: f32, mean: f32| {
            let values = self.normal(name, dims.iter().product(), scale, mean);
            file.tensor(name, dims, f32t, &values);
        };
        // The two projections keep the scale of what they read: the residual
        // of a made-up trunk and its embeddings have an RMS of about one.
        matrix(file, "mtp.fc_embedding.weight", &[n, n], 0.7, dense);
        matrix(file, "mtp.fc_hidden.weight", &[n, n], 0.7, dense);
        vector(file, "mtp.pre_fc_norm_embedding.weight", &[n], 0.1, 0.0);
        vector(file, "mtp.pre_fc_norm_hidden.weight", &[wide], 0.1, 0.0);
        let mixers = [
            ("mtp.layers.0.attn_hyper_connection", true),
            ("mtp.layers.0.mlp_hyper_connection", true),
            ("mtp.hyper_connection_mixer", false),
        ];
        for (prefix, inject) in mixers {
            let name = |what: &str| format!("{prefix}.{what}");
            vector(file, &name("hc_norm.weight"), &[wide], 0.1, 0.0);
            matrix(file, &name("input_mix_weight_down.weight"), &[wide, lr], 2.0, bf16);
            matrix(file, &name("input_mix_weight_up.weight"), &[lr, wide], 2.0, bf16);
            if inject {
                matrix(file, &name("block_inject_weight.weight"), &[wide, s.n_stream], 2.0, bf16);
            }
        }
        let name = |what: &str| format!("mtp.layers.0.{what}");
        let (q_dim, kv_dim) = (s.n_head * s.head_dim, s.n_head_kv * s.head_dim);
        matrix(file, &name("self_attn.q_proj.weight"), &[n, q_dim * 2], 1.5, dense);
        matrix(file, &name("self_attn.k_proj.weight"), &[n, kv_dim], 1.5, dense);
        matrix(file, &name("self_attn.v_proj.weight"), &[n, kv_dim], 1.5, dense);
        matrix(file, &name("self_attn.o_proj.weight"), &[q_dim, n], 1.5, dense);
        vector(file, &name("self_attn.q_norm.weight"), &[s.head_dim], 0.2, 0.5);
        vector(file, &name("self_attn.k_norm.weight"), &[s.head_dim], 0.2, 0.5);
        let idx = s.indexer_dim;
        matrix(
            file,
            &name("self_attn.indexer.index_qk_proj.weight"),
            &[n, (s.indexer_heads + 1) * idx],
            1.5,
            bf16,
        );
        vector(file, &name("self_attn.indexer.q_layernorm.weight"), &[idx], 0.1, 0.0);
        vector(file, &name("self_attn.indexer.k_layernorm.weight"), &[idx], 0.1, 0.0);
        // The real block's router is BF16 where the model's own are F32.
        matrix(file, &name("mlp.gate.weight"), &[n, s.n_expert], 6.0, bf16);
        let stack = |file: &mut File, what: &str, dims: &[usize], gain: f32, which: usize| {
            let name = name(what);
            match experts.map(|types| [types.0, types.1][which]) {
                Some(ty) if has_encoder(ty) => matrix(file, &name, dims, gain, ty),
                Some(ty) => {
                    let rms = gain / (dims[0] as f32).sqrt();
                    let data = self.made_up_blocks(&name, ty, dims, rms);
                    file.raw_tensor(&name, dims, ty, data);
                }
                None => matrix(file, &name, dims, gain, lazy),
            }
        };
        stack(file, "mlp.experts.gate_up_proj", &[n, 2 * s.expert_ff, s.n_expert], 1.5, 0);
        stack(file, "mlp.experts.down_proj", &[s.expert_ff, n, s.n_expert], 1.0, 1);
        matrix(file, &name("mlp.shared_expert_gate.weight"), &[n, 1], 2.0, bf16);
        matrix(file, &name("mlp.shared_expert.gate_proj.weight"), &[n, s.shared_ff], 1.5, dense);
        matrix(file, &name("mlp.shared_expert.up_proj.weight"), &[n, s.shared_ff], 1.5, dense);
        matrix(file, &name("mlp.shared_expert.down_proj.weight"), &[s.shared_ff, n], 1.0, dense);
    }

    fn metadata(&self, file: &mut File) {
        self.metadata_with(file, false);
    }

    /// The metadata of the model, with `block` of a file that carries its MTP block as the
    /// layer after the model's: one block more, its entries at the end of the arrays.
    fn metadata_with(&self, file: &mut File, block: bool) {
        let s = &self.shape;
        file.put(|f| f.str("general.architecture", "qwen4exp"));
        file.put(|f| f.str("general.name", "ares synthetic qwen4exp"));
        let u = |file: &mut File, key: &str, value: usize| {
            file.put(|f| f.u32(&format!("qwen4exp.{key}"), value as u32));
        };
        u(file, "block_count", s.n_layer + usize::from(block));
        if block {
            u(file, "nextn_predict_layers", 1);
        }
        u(file, "context_length", s.n_ctx);
        u(file, "embedding_length", s.n_embd);
        u(file, "attention.head_count", s.n_head);
        u(file, "attention.head_count_kv", s.n_head_kv);
        u(file, "attention.key_length", s.head_dim);
        u(file, "attention.value_length", s.head_dim);
        file.put(|f| f.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
        u(file, "rope.dimension_count", s.rope_dim);
        file.put(|f| f.u32_array("qwen4exp.rope.dimension_sections", &s.rope_sections));
        file.put(|f| f.f32("qwen4exp.rope.freq_base", s.rope_base));
        u(file, "full_attention_interval", s.interval);
        let mut attention: Vec<bool> = (0..s.n_layer).map(|l| s.is_attention(l)).collect();
        if block {
            attention.push(true);
        }
        let recurrent: Vec<bool> = attention.iter().map(|a| !a).collect();
        file.put(|f| f.bool_array("qwen4exp.attention.recurrent_layers", &recurrent));
        let ratios: Vec<u32> =
            attention.iter().map(|&a| if a { s.block as u32 } else { 0 }).collect();
        file.put(|f| f.u32_array("qwen4exp.attention.compress_ratios", &ratios));
        u(file, "attention.indexer.head_count", s.indexer_heads);
        u(file, "attention.indexer.key_length", s.indexer_dim);
        u(file, "attention.indexer.top_k", s.top_k);
        u(file, "ssm.state_size", s.state_size);
        u(file, "ssm.group_count", s.n_k_heads);
        u(file, "ssm.time_step_rank", s.n_v_heads);
        u(file, "ssm.inner_size", s.n_v_heads * s.state_size);
        u(file, "ssm.conv_kernel", s.conv_kernel);
        u(file, "hyper_connection.count", s.n_stream);
        u(file, "hyper_connection.low_rank", s.mixer_rank);
        u(file, "expert_count", s.n_expert);
        u(file, "expert_used_count", s.n_expert_used);
        u(file, "expert_feed_forward_length", s.expert_ff);
        u(file, "expert_shared_feed_forward_length", s.shared_ff);
        if let Some(g) = &s.ngram {
            let heads = (g.ngram_size - 1) * g.heads_per_ngram;
            file.put(|f| f.u32_array("qwen4exp.ple.layers", &[g.layer as u32]));
            u(file, "ple.ngram_size", g.ngram_size);
            u(file, "ple.heads_per_ngram", g.heads_per_ngram);
            u(file, "ple.conv_kernel", g.conv_kernel);
            file.put(|f| f.u32("qwen4exp.ple.eos_token_id", g.eos_token));
            file.put(|f| f.u32("qwen4exp.ple.image_token_id", g.image_token));
            u(file, "embedding_length_per_layer_input", s.n_embd / heads);
            file.put(|f| {
                f.u64_array("qwen4exp.ple.layer_multipliers", &MULTIPLIERS[..g.ngram_size])
            });
            file.put(|f| f.u64_array("qwen4exp.ple.head_vocab_sizes", &g.head_vocab));
            let mut at = 0;
            let offsets: Vec<u64> = g
                .head_vocab
                .iter()
                .map(|size| {
                    at += size;
                    at - size
                })
                .collect();
            file.put(|f| f.u64_array("qwen4exp.ple.head_offsets", &offsets));
        }
        let tokens: Vec<String> = (0..s.n_vocab).map(|i| format!("t{i}")).collect();
        file.put(|f| f.str("tokenizer.ggml.model", "gpt2"));
        file.put(|f| f.str_array("tokenizer.ggml.tokens", &tokens));
        file.put(|f| f.i32_array("tokenizer.ggml.token_type", &vec![1; s.n_vocab]));
        file.put(|f| f.str_array::<&str>("tokenizer.ggml.merges", &[]));
    }

    fn tensors(
        &self,
        file: &mut File,
        experts: Option<(GgmlType, GgmlType)>,
        float_path: Option<GgmlType>,
    ) {
        let s = &self.shape;
        let (n, wide, lr) = (s.n_embd, s.wide(), s.mixer_rank);
        let shipped = self.types != Types::F32;
        let dense = if self.types == Types::Quantized { GgmlType::IQ4_NL } else { GgmlType::F32 };
        let bf16 = if shipped { GgmlType::BF16 } else { GgmlType::F32 };
        let lazy = self.lazy_type.unwrap_or(GgmlType::F32);
        let f32t = GgmlType::F32;
        // A matrix `[cols, rows]` whose outputs have about `gain` times the
        // RMS of its inputs.
        let matrix = |file: &mut File, name: &str, dims: &[usize], gain: f32, ty: GgmlType| {
            let scale = gain / (dims[0] as f32).sqrt();
            let values = self.normal(name, dims.iter().product(), scale, 0.0);
            file.tensor(name, dims, ty, &values);
        };

        // A matrix the device multiplies unquantized: BF16 as shipped, or `float_path`.
        let exact = |file: &mut File, name: &str, dims: &[usize], gain: f32| match float_path {
            Some(ty) if !has_encoder(ty) => {
                let rms = gain / (dims[0] as f32).sqrt();
                let data = self.made_up_blocks(name, ty, dims, rms);
                file.raw_tensor(name, dims, ty, data);
            }
            Some(ty) => matrix(file, name, dims, gain, ty),
            None => matrix(file, name, dims, gain, bf16),
        };

        matrix(file, "token_embd.weight", &[n, s.n_vocab], (n as f32).sqrt(), f32t);
        matrix(file, "output.weight", &[n, s.n_vocab], 3.0, f32t);
        exact(file, "output_hc_down.weight", &[wide, lr], 2.0);
        exact(file, "output_hc_up.weight", &[lr, wide], 2.0);
        if let Some(g) = &s.ngram {
            let heads = (g.ngram_size - 1) * g.heads_per_ngram;
            let rows = (g.head_vocab.iter().sum::<u64>() + g.spare_rows) as usize;
            let dim = n / heads;
            matrix(file, "per_layer_token_embd.weight", &[dim, rows], (dim as f32).sqrt(), lazy);
        }
        for layer in 0..s.n_layer {
            let name = |what: &str| format!("blk.{layer}.{what}");
            for which in ["attn", "ffn"] {
                exact(file, &name(&format!("hc_{which}_down.weight")), &[wide, lr], 2.0);
                exact(file, &name(&format!("hc_{which}_up.weight")), &[lr, wide], 2.0);
                exact(file, &name(&format!("hc_{which}_inject.weight")), &[wide, s.n_stream], 2.0);
            }
            // The router's logits are spread over several units.
            matrix(file, &name("ffn_gate_inp.weight"), &[n, s.n_expert], 6.0, f32t);
            let stack = |file: &mut File, what: &str, dims: &[usize], gain: f32, which: usize| {
                let name = name(what);
                match experts.map(|types| [types.0, types.1][which]) {
                    Some(ty) if has_encoder(ty) => matrix(file, &name, dims, gain, ty),
                    Some(ty) => {
                        let rms = gain / (dims[0] as f32).sqrt();
                        let data = self.made_up_blocks(&name, ty, dims, rms);
                        file.raw_tensor(&name, dims, ty, data);
                    }
                    None => matrix(file, &name, dims, gain, lazy),
                }
            };
            stack(file, "ffn_gate_exps.weight", &[n, s.expert_ff, s.n_expert], 1.5, 0);
            stack(file, "ffn_up_exps.weight", &[n, s.expert_ff, s.n_expert], 1.5, 0);
            stack(file, "ffn_down_exps.weight", &[s.expert_ff, n, s.n_expert], 1.0, 1);
            matrix(file, &name("ffn_gate_inp_shexp.weight"), &[n], 2.0, f32t);
            matrix(file, &name("ffn_gate_shexp.weight"), &[n, s.shared_ff], 1.5, dense);
            matrix(file, &name("ffn_up_shexp.weight"), &[n, s.shared_ff], 1.5, dense);
            matrix(file, &name("ffn_down_shexp.weight"), &[s.shared_ff, n], 1.0, dense);
            if s.is_attention(layer) {
                let (q_dim, kv_dim) = (s.n_head * s.head_dim, s.n_head_kv * s.head_dim);
                matrix(file, &name("attn_q.weight"), &[n, q_dim * 2], 1.5, dense);
                matrix(file, &name("attn_k.weight"), &[n, kv_dim], 1.5, dense);
                matrix(file, &name("attn_v.weight"), &[n, kv_dim], 1.5, dense);
                matrix(file, &name("attn_output.weight"), &[q_dim, n], 1.5, dense);
                let idx = s.indexer_dim;
                matrix(
                    file,
                    &name("indexer.q_proj.weight"),
                    &[n, s.indexer_heads * idx],
                    1.5,
                    bf16,
                );
                matrix(file, &name("indexer.k_proj.weight"), &[n, idx], 1.5, bf16);
            } else {
                let (kd, vd) = (s.n_k_heads * s.state_size, s.n_v_heads * s.state_size);
                matrix(file, &name("attn_qkv.weight"), &[n, 2 * kd + vd], 1.5, dense);
                matrix(file, &name("attn_gate.weight"), &[n, vd], 1.5, dense);
                matrix(file, &name("ssm_alpha.weight"), &[n, s.n_v_heads], 2.0, bf16);
                matrix(file, &name("ssm_beta.weight"), &[n, s.n_v_heads], 2.0, bf16);
                matrix(file, &name("ssm_out.weight"), &[vd, n], 1.5, dense);
            }
            if s.ngram.as_ref().is_some_and(|g| g.layer == layer) {
                exact(file, &name("ple_key.weight"), &[n, wide], 1.5);
                exact(file, &name("ple_value.weight"), &[n, n], 1.5);
            }
        }

        // Vectors: norm weights hold `1 + w`, attention norms a larger weight
        // so that the softmax is not flat.
        let vector =
            |file: &mut File, name: &str, dims: &[usize], scale: f32, mean: f32, ty: GgmlType| {
                let values = self.normal(name, dims.iter().product(), scale, mean);
                file.tensor(name, dims, ty, &values);
            };
        vector(file, "output_hc_norm.weight", &[wide], 0.1, 1.0, f32t);
        for layer in 0..s.n_layer {
            let name = |what: &str| format!("blk.{layer}.{what}");
            vector(file, &name("hc_attn_norm.weight"), &[wide], 0.1, 1.0, f32t);
            vector(file, &name("hc_ffn_norm.weight"), &[wide], 0.1, 1.0, f32t);
            if s.is_attention(layer) {
                vector(file, &name("attn_q_norm.weight"), &[s.head_dim], 0.2, 1.5, f32t);
                vector(file, &name("attn_k_norm.weight"), &[s.head_dim], 0.2, 1.5, f32t);
                vector(file, &name("indexer.q_norm.weight"), &[s.indexer_dim], 0.1, 1.0, f32t);
                vector(file, &name("indexer.k_norm.weight"), &[s.indexer_dim], 0.1, 1.0, f32t);
            } else {
                let cg = (2 * s.n_k_heads + s.n_v_heads) * s.state_size;
                vector(file, &name("ssm_conv1d.weight"), &[s.conv_kernel, cg], 0.5, 0.0, f32t);
                vector(file, &name("ssm_dt.bias"), &[s.n_v_heads], 1.0, 0.0, f32t);
                vector(file, &name("ssm_norm.weight"), &[s.state_size], 0.1, 1.0, f32t);
                // ssm_a = -exp(A_log): negative, over two orders of magnitude.
                let a: Vec<f32> = self
                    .normal(&name("ssm_a"), s.n_v_heads, 1.2, -1.0)
                    .iter()
                    .map(|x| -x.exp())
                    .collect();
                file.tensor(&name("ssm_a"), &[s.n_v_heads], f32t, &a);
            }
            if let Some(g) = s.ngram.as_ref().filter(|g| g.layer == layer) {
                let f16 = if shipped { GgmlType::F16 } else { GgmlType::F32 };
                vector(file, &name("ple_norm_key.weight"), &[wide], 0.1, 1.0, f32t);
                vector(file, &name("ple_norm_query.weight"), &[wide], 0.1, 1.0, f32t);
                vector(file, &name("ple_norm_conv.weight"), &[wide], 0.1, 1.0, f32t);
                vector(file, &name("ple_conv1d.weight"), &[g.conv_kernel, wide], 0.5, 0.0, f16);
            }
        }
    }

    /// Valid blocks of `ty` for a tensor of `dims` whose rows have `dims[0]`
    /// values: every byte is drawn from the seed and the tensor's name, and
    /// the scales of a block are then set so that the decoded values have about the
    /// RMS `rms` ([`set_scale`]). For the quantized types, in which any bytes are a
    /// block once the scales are finite.
    fn made_up_blocks(&self, name: &str, ty: GgmlType, dims: &[usize], rms: f32) -> Vec<u8> {
        let (values, block) = (ty.block_values() as usize, ty.block_bytes() as usize);
        assert!(dims[0].is_multiple_of(values), "{ty} cannot hold rows of {} values", dims[0]);
        let n_blocks = dims.iter().product::<usize>() / values;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in name.bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut state = hash ^ self.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut data: Vec<u8> = (0..n_blocks * block).map(|_| (next() >> 32) as u8).collect();
        // What the bytes decode to with a scale of one, over the first blocks.
        let sample = n_blocks.min(64);
        for blk in data.chunks_exact_mut(block).take(sample) {
            set_scale(ty, blk, 1.0);
        }
        let mut decoded = vec![0.0f32; sample * values];
        ares_quant::dequantize(ty, &data[..sample * block], &mut decoded)
            .unwrap_or_else(|e| panic!("tensor '{name}' as {ty}: {e}"));
        let unit = (decoded.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
            / decoded.len() as f64)
            .sqrt() as f32;
        for blk in data.chunks_exact_mut(block) {
            // Between 0.75 and 1.25 times the scale that gives `rms`.
            let jitter = 0.75 + (next() >> 40) as f32 / 16_777_216.0 * 0.5;
            set_scale(ty, blk, rms / unit * jitter);
        }
        data
    }

    /// `count` values of mean `mean` and standard deviation `scale`, bounded
    /// by `2 * sqrt(3) * scale` around the mean, that depend only on the seed
    /// and `name`: each is the sum of four uniform numbers, which needs no
    /// function of the math library.
    fn normal(&self, name: &str, count: usize, scale: f32, mean: f32) -> Vec<f32> {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in name.bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut state = hash ^ self.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut uniform = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            // 24 random bits as a number in [-0.5, 0.5).
            (z >> 40) as f32 / 16_777_216.0 - 0.5
        };
        (0..count)
            .map(|_| {
                let sum = uniform() + uniform() + uniform() + uniform();
                mean + sum * 3.0f32.sqrt() * scale
            })
            .collect()
    }
}

/// One tensor of the rows of `a` followed by those of `b`, which have rows of one width and
/// one type.
fn merge_rows(a: (Vec<usize>, GgmlType, Vec<u8>), b: (Vec<usize>, GgmlType, Vec<u8>)) -> Kept3 {
    let ((dims_a, ty, mut data), (dims_b, ty_b, data_b)) = (a, b);
    assert!(ty == ty_b && dims_a[0] == dims_b[0], "rows of one width and type are merged");
    data.extend_from_slice(&data_b);
    (vec![dims_a[0], dims_a[1] + dims_b[1]], ty, data)
}

/// A tensor's dimensions, type and stored bytes.
type Kept3 = (Vec<usize>, GgmlType, Vec<u8>);

/// Writes `tensors` into `file`, the pairs of a layer that newer files merge as one tensor
/// ([`Synthetic::bytes_merged`]) in the place of the first of the two.
fn write_merged(file: &mut File, tensors: Vec<Kept>) {
    const PAIRS: [(&str, &str, &str); 4] = [
        ("attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight"),
        ("ssm_beta.weight", "ssm_alpha.weight", "ssm_beta_alpha.weight"),
        ("hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_down_inject.weight"),
        ("hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_down_inject.weight"),
    ];
    let mut all: std::collections::HashMap<String, Kept3> = tensors
        .iter()
        .map(|(name, dims, ty, data)| (name.clone(), (dims.clone(), *ty, data.clone())))
        .collect();
    for (name, ..) in &tensors {
        let Some(found) = all.remove(name) else { continue };
        let (layer, what) =
            name.strip_prefix("blk.").and_then(|rest| rest.split_once('.')).unwrap_or(("", ""));
        let pair = PAIRS.iter().find(|(a, b, _)| *a == what || *b == what);
        match pair {
            Some(&(a, b, merged)) => {
                let other = if what == a { b } else { a };
                let other = all.remove(&format!("blk.{layer}.{other}")).expect("both of a pair");
                let (first, second) = if what == a { (found, other) } else { (other, found) };
                let (dims, ty, data) = merge_rows(first, second);
                file.raw_tensor(&format!("blk.{layer}.{merged}"), &dims, ty, data);
            }
            _ => file.raw_tensor(name, &found.0, found.1, found.2),
        }
    }
}

/// Whether the writer encodes values as `ty` ([`File::tensor`]); of the other weight types
/// it makes blocks of made-up content.
fn has_encoder(ty: GgmlType) -> bool {
    use GgmlType::{BF16, F16, F32, IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
    matches!(ty, F32 | F16 | BF16 | IQ4_NL | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0)
}

/// Sets every scale of a block of `ty` to `scale`, or to the nearest value its encoding
/// has: the decoded values of a block are proportional to it. Most types keep their scales
/// as f16 fields (a scale and a minimum for the types that have both); IQ1_M spreads one
/// over the top nibbles of four 16-bit words, MXFP4 has an exponent byte (a power of two)
/// and NVFP4 four bytes of four exponent and three mantissa bits.
///
/// # Panics
///
/// Panics for a type that has no blocks with scales (the float types) or holds no weights.
fn set_scale(ty: GgmlType, blk: &mut [u8], scale: f32) {
    use GgmlType::*;
    let fields: &[usize] = match ty {
        Q4_K | Q5_K | Q4_1 | Q5_1 => &[0, 2],
        Q2_K => &[80, 82],
        Q6_K => &[208],
        Q3_K => &[108],
        TQ1_0 => &[52],
        TQ2_0 => &[64],
        Q4_0 | Q5_0 | Q8_0 | Q1_0 | Q2_0 => &[0],
        IQ4_XS | IQ4_NL | IQ3_S | IQ3_XXS | IQ2_S | IQ2_XS | IQ2_XXS | IQ1_S => &[0],
        IQ1_M | MXFP4 | NVFP4 => &[],
        other => panic!("no made-up blocks of {other}"),
    };
    let d = ares_quant::f32_to_f16(scale);
    for &at in fields {
        blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
    }
    match ty {
        IQ1_M => {
            for i in 0..4 {
                let at = 48 + 2 * i;
                let word = u16::from_le_bytes([blk[at], blk[at + 1]]);
                let word = (word & 0x0fff) | (((d >> (4 * i)) & 0xf) << 12);
                blk[at..at + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        // The scale is 2^(e - 128).
        MXFP4 => blk[0] = (128.0 + scale.log2().round()).clamp(1.0, 254.0) as u8,
        // The scale is (1 + m / 8) 2^(e - 8), e from 1 to 15 (0 is the subnormals; e 15
        // with m 7 is the code of a NaN).
        NVFP4 => {
            let exp = scale.log2().floor().clamp(-7.0, 7.0);
            let man = ((scale / exp.exp2() - 1.0) * 8.0).round().clamp(0.0, 7.0) as u8;
            let code = (((exp + 8.0) as u8) << 3) | man;
            blk[..4].fill(code.min(0x7e));
        }
        _ => {}
    }
}

/// The hash multipliers of Qwen3.8-Flash-Next.
const MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

/// The file being written: a builder of `ares_gguf` that the writes below
/// change in place.
#[derive(Default)]
struct File {
    builder: GgufBuilder,
    /// When set, the tensors are kept here instead of being written.
    kept: Option<Vec<Kept>>,
}

/// A tensor kept by a [`File`]: its name, dimensions, type and stored bytes.
type Kept = (String, Vec<usize>, GgmlType, Vec<u8>);

impl File {
    /// A file that keeps its tensors for [`File::take_kept`].
    fn keeping() -> Self {
        Self { kept: Some(Vec::new()), ..Self::default() }
    }

    fn take_kept(&mut self) -> Vec<Kept> {
        self.kept.take().unwrap_or_default()
    }

    fn put(&mut self, write: impl FnOnce(GgufBuilder) -> GgufBuilder) {
        self.builder = write(std::mem::take(&mut self.builder));
    }

    /// Adds a tensor of `values` in GGUF dimension order, encoded as `ty`.
    fn tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, values: &[f32]) {
        let data = match ty {
            GgmlType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            GgmlType::F16 => {
                values.iter().flat_map(|&v| ares_quant::f32_to_f16(v).to_le_bytes()).collect()
            }
            GgmlType::BF16 => {
                values.iter().flat_map(|&v| ares_quant::f32_to_bf16(v).to_le_bytes()).collect()
            }
            GgmlType::IQ4_NL => iq4_nl_rows(dims[0], values),
            other => {
                // Row by row, so that every row is whole blocks.
                let (cols, mut data) = (dims[0], Vec::new());
                let row_bytes = other
                    .bytes_for(cols as u64)
                    .unwrap_or_else(|| panic!("{other} cannot hold rows of {cols} values"));
                for row in values.chunks_exact(cols) {
                    let at = data.len();
                    data.resize(at + row_bytes as usize, 0u8);
                    ares_quant::quantize(other, row, &mut data[at..])
                        .unwrap_or_else(|e| panic!("tensor '{name}' as {other}: {e}"));
                }
                data
            }
        };
        self.raw_tensor(name, dims, ty, data);
    }

    /// Adds a tensor whose stored bytes are `data`.
    fn raw_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, data: Vec<u8>) {
        if let Some(kept) = &mut self.kept {
            return kept.push((name.to_owned(), dims.to_vec(), ty, data));
        }
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        self.put(|file| file.tensor(name, &dims, ty, data));
    }

    fn build(&self) -> Vec<u8> {
        self.builder.build()
    }
}

/// Rows of `cols` values as IQ4_NL blocks: per block of 32 values an f16 scale
/// that maps the largest magnitude to the end of the code table, and for every
/// value the nearest of the 16 codes. [`ares_quant::quantize`] has no encoder
/// for this type, and a made-up table needs valid blocks, not the best ones.
fn iq4_nl_rows(cols: usize, values: &[f32]) -> Vec<u8> {
    const CODES: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];
    assert!(cols.is_multiple_of(32), "iq4_nl cannot hold rows of {cols} values");
    let mut data = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.as_chunks::<32>().0 {
        let largest = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let stored = ares_quant::f32_to_f16(largest / 127.0);
        let scale = ares_quant::f16_to_f32(stored);
        let code = |v: f32| -> u8 {
            let nearest = CODES
                .iter()
                .enumerate()
                .min_by(|a, b| (v - scale * a.1).abs().total_cmp(&(v - scale * b.1).abs()));
            nearest.map_or(0, |(i, _)| i as u8)
        };
        data.extend_from_slice(&stored.to_le_bytes());
        data.extend((0..16).map(|j| code(block[j]) | code(block[j + 16]) << 4));
    }
    data
}
