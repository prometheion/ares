//! The configuration of a `pixtral` projector, read from the metadata of its
//! GGUF file and the shape of its adapter.
//!
//! The keys and their meaning are llama.cpp's (`tools/mtmd/mtmd-model.cpp:496-529`
//! for the pixtral branch, `:1734-1818` for the tower's tensors and
//! `tools/mtmd/mtmd-impl.h:132-182` for their names, at 50283ac). Parsing is
//! strict: a key under `clip.` that this implementation does not know, a
//! missing key, another projector type, a merge other than 2 x 2 and a value
//! that asks for something the pass does not compute are refused by name.

use ares_gguf::{Gguf, Value};

use crate::files::{Keys, MAX_BLOCKS};
use crate::qwen3vl::error::{Error, Result};

/// `general.architecture` of a projector file.
pub const ARCHITECTURE: &str = "clip";
/// `clip.projector_type` of the projector implemented here.
pub const PROJECTOR_TYPE: &str = "pixtral";

/// Every key under `clip.` that the implementation knows. The real
/// `mmproj-BF16.gguf` of Mistral 5 Nano has exactly these.
const KNOWN_KEYS: &[&str] = &[
    "has_vision_encoder",
    "projector_type",
    "use_silu",
    "rope.freq_base",
    "vision.projection_dim",
    "vision.image_size",
    "vision.preproc_image_size",
    "vision.patch_size",
    "vision.embedding_length",
    "vision.feed_forward_length",
    "vision.block_count",
    "vision.attention.head_count",
    "vision.attention.layer_norm_epsilon",
    "vision.image_mean",
    "vision.image_std",
    "vision.spatial_merge_size",
    "vision.image_resize_algo",
];

/// The shape of the tower and its adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The side of a patch in pixels (`vision.patch_size`).
    pub patch: usize,
    /// How many patches per side the 2 x 2 merge joins
    /// (`vision.spatial_merge_size`); always 2.
    pub merge: usize,
    /// The width of the tower (`vision.embedding_length`).
    pub n_embd: usize,
    /// The hidden width of a block's MLP (`vision.feed_forward_length`).
    pub n_ff: usize,
    /// The number of blocks (`vision.block_count`).
    pub n_layer: usize,
    /// The attention heads of a block (`vision.attention.head_count`).
    pub n_head: usize,
    /// The epsilon of every RMS norm (`vision.attention.layer_norm_epsilon`).
    pub eps: f32,
    /// The base of the rotation's angles (`clip.rope.freq_base`). Ares reads
    /// the key; llama.cpp hard-codes 10000 for pixtral and never reads it
    /// (`tools/mtmd/mtmd-model.cpp:502`).
    pub rope_base: f32,
    /// What is subtracted from a pixel value in `0..=1`, per channel
    /// (`vision.image_mean`).
    pub mean: [f32; 3],
    /// What the difference is divided by (`vision.image_std`).
    pub std: [f32; 3],
    /// The width of an output row, which is the language model's embedding
    /// width (`vision.projection_dim`).
    pub n_out: usize,
    /// The hidden width of the adapter, read from the rows of `mm.1.weight`
    /// as Muse Glimmer's is from `mm.0.weight`.
    pub n_adapter: usize,
    /// The side the file names (`vision.image_size`); the largest side of the
    /// resized image is [`Config::longest_edge`].
    pub image_size: usize,
    /// The largest side of the resized image in pixels
    /// (`vision.preproc_image_size`, llama.cpp's `image_longest_edge`).
    pub longest_edge: usize,
    /// Whether the file holds `v.pre_ln.weight` (an RMS norm before the first
    /// block, `tools/mtmd/mtmd-graph.cpp:130-133`).
    pub pre_ln: bool,
    /// Whether the file holds `v.post_ln.weight` (an RMS norm after the last
    /// block, `tools/mtmd/mtmd-graph.cpp:330-332`); the real file has none.
    pub post_ln: bool,
}

impl Config {
    /// The width of one attention head.
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// The values of one patch: three channels of `patch * patch` pixels.
    pub fn patch_len(&self) -> usize {
        3 * self.patch * self.patch
    }

    /// What both sides of a resized image are multiples of, in pixels.
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// The width of a merged row before `mm.patch_merger`: the `merge * merge`
    /// patches of a cell interleaved channel by channel.
    pub fn merged_width(&self) -> usize {
        self.merge * self.merge * self.n_embd
    }

    /// Reads and checks the configuration.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let found = gguf.architecture().unwrap_or("(none)");
        if found != ARCHITECTURE {
            return Err(kind("general.architecture", found, ARCHITECTURE));
        }
        let keys = Keys::under(gguf, ARCHITECTURE);
        keys.only_known(KNOWN_KEYS, "the projector")?;
        let ty = keys.value("projector_type")?.as_str().unwrap_or("(not a string)");
        if ty != PROJECTOR_TYPE {
            return Err(kind("clip.projector_type", ty, PROJECTOR_TYPE));
        }
        if let Some(value) = keys.get("has_vision_encoder")
            && value.as_bool() != Some(true)
        {
            return Err(keys.bad("has_vision_encoder", "must be true").into());
        }
        if keys.value("use_silu")?.as_bool() != Some(true) {
            let problem = "must be true: the reference computes the SiLU-gated MLP";
            return Err(keys.bad("use_silu", problem).into());
        }
        let algo = keys.value("vision.image_resize_algo")?.as_str().unwrap_or("(not a string)");
        if algo != "bicubic_opencv" {
            return Err(kind("clip.vision.image_resize_algo", algo, "bicubic_opencv"));
        }
        let n_layer = keys.uint("vision.block_count")?;
        if n_layer > MAX_BLOCKS {
            return Err(keys
                .bad("vision.block_count", format!("is {n_layer}, more than {MAX_BLOCKS}"))
                .into());
        }
        let patch = keys.uint("vision.patch_size")?;
        let merge = keys.uint("vision.spatial_merge_size")?;
        let n_embd = keys.uint("vision.embedding_length")?;
        let n_ff = keys.uint("vision.feed_forward_length")?;
        let n_head = keys.uint("vision.attention.head_count")?;
        let image_size = keys.uint("vision.image_size")?;
        let longest_edge = keys.uint("vision.preproc_image_size")?;
        let eps = finite_float(&keys, "vision.attention.layer_norm_epsilon")?;
        // llama.cpp hard-codes 10000 for pixtral and never reads this key
        // (`tools/mtmd/mtmd-model.cpp:502`); Ares reads it.
        let rope_base = finite_float(&keys, "rope.freq_base")?;
        let mean = triple(&keys, "vision.image_mean")?;
        let std = triple(&keys, "vision.image_std")?;
        let n_out = keys.uint("vision.projection_dim")?;

        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        if merge != 2 {
            return inconsistent(format!(
                "clip.vision.spatial_merge_size is {merge}, only a 2 x 2 merge is implemented"
            ));
        }
        if !n_embd.is_multiple_of(n_head) || !(n_embd / n_head).is_multiple_of(4) {
            return inconsistent(format!(
                "a head of {n_embd} / {n_head} values cannot be rotated in two halves of pairs"
            ));
        }
        let align = patch.checked_mul(merge);
        let Some(align) = align else {
            return inconsistent(format!(
                "clip.vision.patch_size {patch} times clip.vision.spatial_merge_size {merge} overflows"
            ));
        };
        if patch.checked_mul(patch).and_then(|v| v.checked_mul(3)).is_none() {
            return inconsistent(format!("clip.vision.patch_size {patch} overflows its patch"));
        }
        if merge.checked_mul(merge).and_then(|v| v.checked_mul(n_embd)).is_none() {
            return inconsistent(format!(
                "clip.vision.embedding_length {n_embd} overflows the merged row width"
            ));
        }
        let n_tokens_per_side = longest_edge.div_ceil(align);
        // llama.cpp's check of the preprocessing image size (mtmd-model.cpp:510-514).
        let side_pixels = n_tokens_per_side.checked_mul(align);
        if side_pixels.is_none_or(|pixels| pixels > i32::MAX.isqrt() as usize) {
            return inconsistent(format!(
                "clip.vision.preproc_image_size {longest_edge} is too large with patches of \
                 {align} pixels: {n_tokens_per_side} tokens a side"
            ));
        }
        if std.contains(&0.0) {
            return inconsistent("clip.vision.image_std has a zero".to_owned());
        }
        let n_adapter = match gguf.tensor("mm.1.weight") {
            Some(info) => match ares_gguf::trimmed_dims_keeping(info.dims.as_slice(), 2) {
                [cols, rows] if *cols as usize == n_embd && *rows > 0 => *rows as usize,
                dims => {
                    return inconsistent(format!(
                        "mm.1.weight has dimensions {dims:?}, not [{n_embd}, rows]"
                    ));
                }
            },
            None => {
                return inconsistent(
                    "the file has no mm.1.weight, which the configuration is read from".to_owned(),
                );
            }
        };
        Ok(Self {
            patch,
            merge,
            n_embd,
            n_ff,
            n_layer,
            n_head,
            eps,
            rope_base,
            mean,
            std,
            n_out,
            n_adapter,
            image_size,
            longest_edge,
            pre_ln: gguf.tensor("v.pre_ln.weight").is_some(),
            post_ln: gguf.tensor("v.post_ln.weight").is_some(),
        })
    }
}

/// A float of `key` that stays finite and above zero as an `f32`, as
/// [`Keys::float`] checks before the cast.
fn finite_float(keys: &Keys<'_>, key: &str) -> Result<f32> {
    let value = keys.float(key)?;
    if !(value.is_finite() && value > 0.0) {
        let problem = format!("is {value}, not a finite f32 above zero");
        return Err(keys.bad(key, problem).into());
    }
    Ok(value)
}

fn kind(key: &'static str, found: &str, expected: &'static str) -> Error {
    Error::Kind { key, found: found.to_owned(), expected }
}

/// Three finite numbers, one per colour channel.
fn triple(keys: &Keys<'_>, key: &str) -> Result<[f32; 3]> {
    let problem = || keys.bad(key, "must be an array of three finite numbers");
    let Value::Array(array) = keys.value(key)? else { return Err(problem().into()) };
    let values: Vec<f32> = array.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
    if array.len() != 3 || values.len() != 3 || values.iter().any(|v| !v.is_finite()) {
        return Err(problem().into());
    }
    Ok([values[0], values[1], values[2]])
}
