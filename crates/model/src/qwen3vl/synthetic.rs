//! A small made-up `qwen3vl` image projector (`clip`, projector type
//! `qwen3vl_merger`), for tests of the tower, the merger, the device tower and
//! the server's image path without a real projector file.
//!
//! The default shape is patches of 2 x 2 pixels, width 8, two heads of four
//! values, two blocks, a learned position table of 4 x 4 patches and output
//! rows of 6 values; `mm.0` is stored as BF16 as the real projectors' merger
//! matrices are. Every value depends only on the seed and the tensor's name.

use std::path::Path;

use ares_core::GgmlType;
use ares_gguf::GgufBuilder;

/// The shape of a made-up projector. The names are those of
/// [`Config`](crate::qwen3vl::Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub projector_type: String,
    pub use_gelu: bool,
    pub merge: usize,
    pub patch: usize,
    pub table_side: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_out: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub seed: u64,
}

impl Shape {
    /// The small projector the host tests use: 8 values wide, 12 in the
    /// feed-forward part, rows of 6, 2 x 2 patches, a 4 x 4 position table,
    /// two blocks and two heads.
    pub fn small() -> Self {
        Self {
            projector_type: crate::qwen3vl::config::PROJECTOR_TYPE.to_owned(),
            use_gelu: true,
            merge: 2,
            patch: 2,
            table_side: 4,
            n_embd: 8,
            n_ff: 12,
            n_out: 6,
            n_layer: 2,
            n_head: 2,
            eps: 1e-6,
            mean: [0.5, 0.4, 0.3],
            std: [0.5, 0.25, 0.2],
            seed: 7,
        }
    }

    /// The image side (`vision.image_size`), in pixels.
    pub fn image_size(&self) -> usize {
        self.patch * self.table_side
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
        let s = &self.shape;
        let (e, ff, out, patch) = (s.n_embd, s.n_ff, s.n_out, s.patch);
        let image_size = s.image_size();
        let mut b = GgufBuilder::new()
            .str("general.architecture", "clip")
            .str("general.name", "ares synthetic qwen3vl projector")
            .str("clip.projector_type", &s.projector_type)
            .bool("clip.use_gelu", s.use_gelu)
            .bool("clip.has_vision_encoder", true)
            .u32("clip.vision.projection_dim", out as u32)
            .u32("clip.vision.image_size", image_size as u32)
            .u32("clip.vision.patch_size", patch as u32)
            .u32("clip.vision.embedding_length", e as u32)
            .u32("clip.vision.feed_forward_length", ff as u32)
            .u32("clip.vision.block_count", s.n_layer as u32)
            .u32("clip.vision.attention.head_count", s.n_head as u32)
            .f32("clip.vision.attention.layer_norm_epsilon", s.eps)
            .f32_array("clip.vision.image_mean", &s.mean)
            .f32_array("clip.vision.image_std", &s.std)
            .u32("clip.vision.spatial_merge_size", s.merge as u32);
        let vector = |b: GgufBuilder, name: &str, dims: &[u64], scale: f32| {
            let count: u64 = dims.iter().product();
            // A weight of a matrix is spread over its input width, so that
            // its rows' sums keep a standard deviation of about `scale`.
            let scale = if dims.len() >= 2 { scale / (dims[0] as f32).sqrt() } else { scale };
            let values = self.values(name, count, scale);
            b.tensor_f32(name, dims, &values)
        };
        b = vector(b, "v.patch_embd.weight", &[patch as u64, patch as u64, 3, e as u64], 1.0);
        b = vector(b, "v.patch_embd.weight.1", &[patch as u64, patch as u64, 3, e as u64], 1.0);
        b = vector(b, "v.patch_embd.bias", &[e as u64], 1.0);
        b = vector(
            b,
            "v.position_embd.weight",
            &[e as u64, (s.table_side * s.table_side) as u64],
            2.0,
        );
        for i in 0..s.n_layer {
            for (part, cols, rows) in
                [("attn_qkv", e, 3 * e), ("attn_out", e, e), ("ffn_up", e, ff), ("ffn_down", ff, e)]
            {
                b = vector(
                    b,
                    &format!("v.blk.{i}.{part}.weight"),
                    &[cols as u64, rows as u64],
                    1.5,
                );
                b = vector(b, &format!("v.blk.{i}.{part}.bias"), &[rows as u64], 1.0);
            }
            for norm in ["ln1", "ln2"] {
                b = vector(b, &format!("v.blk.{i}.{norm}.weight"), &[e as u64], 3.0);
                b = vector(b, &format!("v.blk.{i}.{norm}.bias"), &[e as u64], 1.0);
            }
        }
        b = vector(b, "v.post_ln.weight", &[e as u64], 3.0);
        b = vector(b, "v.post_ln.bias", &[e as u64], 1.0);
        let cols = (4 * e) as u64;
        let mm0: Vec<u8> = self
            .values("mm.0.weight", cols * cols, 1.0 / (cols as f32).sqrt())
            .iter()
            .flat_map(|v| ares_quant::f32_to_bf16(*v).to_le_bytes())
            .collect();
        b = b.tensor("mm.0.weight", &[cols, cols], GgmlType::BF16, mm0);
        b = vector(b, "mm.0.bias", &[cols], 1.0);
        b = vector(b, "mm.2.weight", &[cols, out as u64], 1.0);
        vector(b, "mm.2.bias", &[out as u64], 1.0)
    }

    /// `count` values uniform in `[-scale, scale)`, with standard deviation
    /// `scale / sqrt(3)`, from the seed and `name`. The scalars that the
    /// builder passes are divided by the square root of the input width of a
    /// matrix (a value's row sums then keep about that standard deviation).
    fn values(&self, name: &str, count: u64, scale: f32) -> Vec<f32> {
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
