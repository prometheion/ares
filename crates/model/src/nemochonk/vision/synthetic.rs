//! A made-up `pixtral` projector (`clip`), for tests of the tower without the
//! real file.
//!
//! [`Shape::small`] is for the host: two layers, patches of 3 x 3 pixels, a
//! 2 x 2 merge, width 32, four heads of eight, a feed-forward part of 44, an
//! adapter of 26 and rows of 20, a largest side of 36 pixels and a 48-pixel
//! `vision.image_size`; every size is different from every other so that a
//! swapped size is seen. Its norms are the real file's: `v.pre_ln` and
//! `mm.input_norm` are there, `v.post_ln` is not, and no norm has a bias. The
//! adapter's matrices are BF16 as the real file's; the blocks' and the patch
//! merger's are F32. Every value depends only on the seed and the tensor's name.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

/// The shape of a made-up projector. The names are those of
/// [`Config`](crate::nemochonk::vision::Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub patch: usize,
    pub merge: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_adapter: usize,
    pub n_out: usize,
    pub n_layer: usize,
    pub image_size: usize,
    pub longest_edge: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub pre_ln: bool,
    pub post_ln: bool,
    pub input_norm: bool,
    pub seed: u64,
}

impl Shape {
    /// The small projector of the host tests.
    pub fn small() -> Self {
        Self {
            patch: 3,
            merge: 2,
            n_embd: 32,
            n_ff: 44,
            n_head: 4,
            n_adapter: 26,
            n_out: 20,
            n_layer: 2,
            image_size: 48,
            longest_edge: 36,
            eps: 1e-4,
            rope_base: 1000.0,
            mean: [0.5, 0.4, 0.3],
            std: [0.5, 0.25, 0.2],
            pre_ln: true,
            post_ln: false,
            input_norm: true,
            seed: 7,
        }
    }
}

/// A made-up projector.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthetic {
    pub shape: Shape,
}

impl Synthetic {
    pub fn new(shape: Shape) -> Self {
        Self { shape }
    }

    pub fn small(seed: u64) -> Self {
        Self::new(Shape { seed, ..Shape::small() })
    }

    /// The bytes of the GGUF file.
    pub fn bytes(&self) -> Vec<u8> {
        self.builder().build()
    }

    /// Writes the GGUF file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.bytes())
    }

    /// The file as a `GgufBuilder`.
    pub fn builder(&self) -> GgufBuilder {
        self.builder_except(&[])
    }

    /// The file without the keys and tensors `skip` names, for a test that writes them
    /// otherwise (a builder takes a key twice, which a reader refuses).
    pub fn builder_except(&self, skip: &[&str]) -> GgufBuilder {
        let s = &self.shape;
        let (e, ff, patch) = (s.n_embd, s.n_ff, s.patch);
        let keep = |name: &str| !skip.contains(&name);
        let mut b = GgufBuilder::new();
        let strings = [
            ("general.architecture", "clip"),
            ("general.name", "ares synthetic pixtral projector"),
            ("clip.projector_type", crate::nemochonk::vision::config::PROJECTOR_TYPE),
            ("clip.vision.image_resize_algo", "bicubic_opencv"),
        ];
        for (key, value) in strings.into_iter().filter(|(k, _)| keep(k)) {
            b = b.str(key, value);
        }
        if keep("clip.has_vision_encoder") {
            b = b.bool("clip.has_vision_encoder", true);
        }
        if keep("clip.use_silu") {
            b = b.bool("clip.use_silu", true);
        }
        let numbers = [
            ("clip.vision.projection_dim", s.n_out),
            ("clip.vision.image_size", s.image_size),
            ("clip.vision.preproc_image_size", s.longest_edge),
            ("clip.vision.patch_size", patch),
            ("clip.vision.embedding_length", e),
            ("clip.vision.feed_forward_length", ff),
            ("clip.vision.block_count", s.n_layer),
            ("clip.vision.attention.head_count", s.n_head),
            ("clip.vision.spatial_merge_size", s.merge),
        ];
        for (key, value) in numbers.into_iter().filter(|(k, _)| keep(k)) {
            b = b.u32(key, value as u32);
        }
        if keep("clip.vision.attention.layer_norm_epsilon") {
            b = b.f32("clip.vision.attention.layer_norm_epsilon", s.eps);
        }
        if keep("clip.rope.freq_base") {
            b = b.f32("clip.rope.freq_base", s.rope_base);
        }
        for (key, values) in
            [("clip.vision.image_mean", &s.mean), ("clip.vision.image_std", &s.std)]
        {
            if keep(key) {
                b = b.f32_array(key, values);
            }
        }
        let vector = |b: GgufBuilder, name: &str, dims: &[u64], scale: f32| {
            if !keep(name) {
                return b;
            }
            b.tensor_f32(name, dims, &self.values(name, dims, scale))
        };
        let matrix = |b: GgufBuilder, name: &str, cols, rows, ty, scale| {
            if !keep(name) {
                return b;
            }
            self.matrix(b, name, cols, rows, ty, scale)
        };
        let norm = |b: GgufBuilder, name: &str, len: usize| {
            if !keep(name) {
                return b;
            }
            let values = self.norm_values(name, len);
            b.tensor_f32(name, &[len as u64], &values)
        };
        let kernel = [patch as u64, patch as u64, 3, e as u64];
        b = vector(b, "v.patch_embd.weight", &kernel, 1.0);
        b = vector(b, "v.token_embd.img_break", &[s.n_out as u64], 1.0);
        if s.pre_ln {
            b = norm(b, "v.pre_ln.weight", e);
        }
        if s.post_ln {
            b = norm(b, "v.post_ln.weight", e);
        }
        if s.input_norm {
            b = norm(b, "mm.input_norm.weight", e);
        }
        for i in 0..s.n_layer {
            let block = |part: &str| format!("v.blk.{i}.{part}");
            b = norm(b, &block("ln1.weight"), e);
            for part in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                b = matrix(b, &block(&format!("{part}.weight")), e, e, GgmlType::F32, 1.5);
            }
            b = norm(b, &block("ln2.weight"), e);
            b = matrix(b, &block("ffn_gate.weight"), e, ff, GgmlType::F32, 1.5);
            b = matrix(b, &block("ffn_up.weight"), e, ff, GgmlType::F32, 1.5);
            b = matrix(b, &block("ffn_down.weight"), ff, e, GgmlType::F32, 1.5);
        }
        b = matrix(b, "mm.patch_merger.weight", s.merge * s.merge * e, e, GgmlType::F32, 1.5);
        b = matrix(b, "mm.1.weight", e, s.n_adapter, GgmlType::BF16, 1.5);
        matrix(b, "mm.2.weight", s.n_adapter, s.n_out, GgmlType::BF16, 1.0)
    }

    /// A matrix of `rows` rows of `cols` values stored as `ty`.
    fn matrix(
        &self,
        b: GgufBuilder,
        name: &str,
        cols: usize,
        rows: usize,
        ty: GgmlType,
        scale: f32,
    ) -> GgufBuilder {
        let dims = [cols as u64, rows as u64];
        let values = self.values(name, &dims, scale);
        if ty == GgmlType::F32 {
            return b.tensor_f32(name, &dims, &values);
        }
        let len = ty.bytes_for(values.len() as u64).expect("whole blocks") as usize;
        let mut bytes = vec![0u8; len];
        ares_quant::quantize(ty, &values, &mut bytes).expect("a type ares-quant writes");
        b.tensor(name, &dims, ty, bytes)
    }

    /// A norm's weights: around 1, from the seed and the tensor's name.
    fn norm_values(&self, name: &str, len: usize) -> Vec<f32> {
        self.values(name, &[len as u64], 0.25).into_iter().map(|v| 1.0 + v).collect()
    }

    /// The values of the tensor `name` of `dims`, uniform in `[-scale, scale)` from the seed
    /// and the name; a matrix's scale is divided by the square root of its input width, so
    /// that its products keep about that spread.
    fn values(&self, name: &str, dims: &[u64], scale: f32) -> Vec<f32> {
        let count: u64 = dims.iter().product();
        let scale = if dims.len() >= 2 { scale / (dims[0] as f32).sqrt() } else { scale };
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in name.bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut state = hash ^ self.shape.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 40) as f32 / 16_777_216.0 - 0.5
        };
        (0..count).map(|_| 2.0 * scale * uniform()).collect()
    }
}
