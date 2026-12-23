//! A made-up `muse-glimmer-1.5` projector (`clip`), for tests of the tower, the device tower and
//! the server's image path without the real file.
//!
//! [`Shape::small`] is for the host: patches of 2 x 2 pixels, width 8, two heads of four, five
//! blocks (three sparse, then a global one and the last), a position table of 4 x 4 cells
//! (windows of 4 x 4 patches) and rows of 6. [`Shape::device`] has the real projector's heads
//! of 96 values and patches of 14 x 14 pixels, at a fraction of its width and depth. The
//! adapter's matrices are BF16 as the real file's; the blocks' matrices are of
//! [`Shape::block_types`]. Every value depends only on the seed and the tensor's name.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

/// The shape of a made-up projector. The names are those of
/// [`Config`](crate::muse_glimmer::vision::Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub patch: usize,
    pub table_side: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_adapter: usize,
    pub n_out: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The types of a block's matrices (q, k, v, out, up, down): F32 or a type
    /// `ares_quant::quantize` writes.
    pub block_types: [GgmlType; 6],
    pub seed: u64,
}

impl Shape {
    /// The small projector of the host tests.
    pub fn small() -> Self {
        Self {
            patch: 2,
            table_side: 4,
            n_embd: 8,
            n_ff: 12,
            n_adapter: 10,
            n_out: 6,
            n_layer: 5,
            n_head: 2,
            eps: 1e-5,
            mean: [0.5, 0.4, 0.3],
            std: [0.5, 0.25, 0.2],
            block_types: [GgmlType::F32; 6],
            seed: 7,
        }
    }

    /// A projector of the real one's heads (96 values) and patches (14 x 14 pixels) for the
    /// device tests: two heads, five blocks, a position table of 8 x 8 cells, and the types of
    /// the real Q4_K_M file's blocks (Q4_1, and Q8_0 for value and down).
    pub fn device() -> Self {
        use GgmlType::{Q4_1, Q8_0};
        Self {
            patch: 14,
            table_side: 8,
            n_embd: 192,
            n_ff: 320,
            n_adapter: 256,
            n_out: 128,
            n_layer: 5,
            n_head: 2,
            eps: 1e-5,
            mean: [0.5; 3],
            std: [0.5; 3],
            block_types: [Q4_1, Q4_1, Q8_0, Q4_1, Q4_1, Q8_0],
            seed: 11,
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
            ("general.name", "ares synthetic muse-glimmer projector"),
            ("clip.vision.projector_type", crate::muse_glimmer::vision::config::PROJECTOR_TYPE),
        ];
        for (key, value) in strings.into_iter().filter(|(k, _)| keep(k)) {
            b = b.str(key, value);
        }
        if keep("clip.has_vision_encoder") {
            b = b.bool("clip.has_vision_encoder", true);
        }
        let numbers = [
            ("clip.vision.projection_dim", s.n_out),
            ("clip.vision.image_size", 2 * patch * s.table_side),
            ("clip.vision.patch_size", patch),
            ("clip.vision.embedding_length", e),
            ("clip.vision.feed_forward_length", ff),
            ("clip.vision.block_count", s.n_layer),
            ("clip.vision.attention.head_count", s.n_head),
            ("clip.vision.spatial_merge_size", 2),
        ];
        for (key, value) in numbers.into_iter().filter(|(k, _)| keep(k)) {
            b = b.u32(key, value as u32);
        }
        if keep("clip.vision.attention.layer_norm_epsilon") {
            b = b.f32("clip.vision.attention.layer_norm_epsilon", s.eps);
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
        let kernel = [patch as u64, patch as u64, 3, e as u64];
        b = vector(b, "v.patch_embd.weight", &kernel, 1.0);
        b = vector(b, "v.patch_embd.weight.1", &kernel, 1.0);
        let table = [e as u64, (s.table_side * s.table_side) as u64];
        b = vector(b, "v.position_embd.weight", &table, 2.0);
        for norm in ["v.pre_ln", "v.post_ln"] {
            b = vector(b, &format!("{norm}.weight"), &[e as u64], 3.0);
            b = vector(b, &format!("{norm}.bias"), &[e as u64], 1.0);
        }
        for i in 0..s.n_layer {
            let parts = [
                ("attn_q", e, e),
                ("attn_k", e, e),
                ("attn_v", e, e),
                ("attn_out", e, e),
                ("ffn_up", e, ff),
                ("ffn_down", ff, e),
            ];
            for ((part, cols, rows), ty) in parts.into_iter().zip(s.block_types) {
                let name = format!("v.blk.{i}.{part}.weight");
                b = matrix(b, &name, cols, rows, ty, 1.5);
                b = vector(b, &format!("v.blk.{i}.{part}.bias"), &[rows as u64], 1.0);
            }
            for norm in ["ln1", "ln2"] {
                b = vector(b, &format!("v.blk.{i}.{norm}.weight"), &[e as u64], 3.0);
                b = vector(b, &format!("v.blk.{i}.{norm}.bias"), &[e as u64], 1.0);
            }
        }
        b = matrix(b, "mm.0.weight", 4 * e, s.n_adapter, GgmlType::BF16, 1.5);
        b = matrix(b, "mm.1.weight", s.n_adapter, s.n_adapter, GgmlType::BF16, 1.5);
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
