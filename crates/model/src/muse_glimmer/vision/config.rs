//! The configuration of a `muse-glimmer-1.5` projector, read from the metadata of its GGUF
//! file and the shapes of two of its tensors.
//!
//! Parsing is strict, as for Qwen's projectors (`crate::qwen3vl::config`): every key the pass
//! needs must be present, a key under `clip.` that this implementation does not know is an
//! error, and a file that asks for something the pass does not compute (another projector
//! type, a merge other than `2 x 2`) is refused. What llama.cpp's `mtmd` fixes in its code for
//! this projector rather than reading from the file (the windows of the sparse layers, which
//! layers are global, the rotation's base) is fixed here the same way.

use ares_gguf::{Gguf, Value};

use crate::files::{Keys, MAX_BLOCKS};
use crate::qwen3vl::error::{Error, Result};

/// `general.architecture` of a projector file.
pub const ARCHITECTURE: &str = "clip";
/// `clip.vision.projector_type` of the projector implemented here (Muse Glimmer 1.5's files
/// name it under `vision.`, not as `clip.projector_type`).
pub const PROJECTOR_TYPE: &str = "muse-glimmer-1.5";
/// Every fourth block and the last attend over the whole image; the others in windows
/// (llama.cpp's `muse_glimmer_sparse_factor`).
pub const SPARSE_FACTOR: usize = 4;
/// The base of the rotation's angles (llama.cpp's `rope_theta` for this projector).
pub const ROPE_BASE: f64 = 10000.0;
/// The rows an image becomes at most when nothing else is asked: 32 x 32, llama.cpp's default
/// for this projector (`set_default_max_tokens(32*32)`; its limit is 4096).
pub const DEFAULT_MAX_ROWS: usize = 1024;

/// Every key under `clip.` that the implementation knows.
const KNOWN_KEYS: &[&str] = &[
    "has_vision_encoder",
    "vision.projector_type",
    "vision.projection_dim",
    "vision.image_size",
    "vision.patch_size",
    "vision.embedding_length",
    "vision.feed_forward_length",
    "vision.block_count",
    "vision.attention.head_count",
    "vision.attention.layer_norm_epsilon",
    "vision.image_mean",
    "vision.image_std",
    "vision.spatial_merge_size",
];

/// The shape of the tower and its adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The side of a patch in pixels (`vision.patch_size`).
    pub patch: usize,
    /// How many patches per side the pixel shuffle joins into one row
    /// (`vision.spatial_merge_size`, 2 when absent as llama.cpp reads it); always 2.
    pub merge: usize,
    /// The width of the tower (`vision.embedding_length`).
    pub n_embd: usize,
    /// The hidden width of a block's MLP (`vision.feed_forward_length`).
    pub n_ff: usize,
    /// The number of blocks (`vision.block_count`).
    pub n_layer: usize,
    /// The attention heads of a block (`vision.attention.head_count`).
    pub n_head: usize,
    /// The epsilon of every layer norm (`vision.attention.layer_norm_epsilon`).
    pub eps: f32,
    /// What is subtracted from a pixel value in `0..=1`, per channel (`vision.image_mean`).
    pub mean: [f32; 3],
    /// What the difference is divided by (`vision.image_std`).
    pub std: [f32; 3],
    /// The width of an output row, which is the language model's embedding width
    /// (`vision.projection_dim`).
    pub n_out: usize,
    /// The hidden width of the adapter (`mm.0`'s and `mm.1`'s outputs).
    pub n_adapter: usize,
    /// The side of the learned position table in cells (the square root of the rows of
    /// `v.position_embd.weight`: 32 for Muse Glimmer 1.5, whose `vision.image_size` / patch
    /// would be 64), which is also the side of the windows of the sparse layers in patches.
    pub table_side: usize,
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

    /// What both sides of an image are multiples of, in pixels.
    pub fn align(&self) -> usize {
        self.patch * self.merge
    }

    /// The width of a merged row going into the adapter: the `merge * merge` patches of a row
    /// side by side.
    pub fn merged_width(&self) -> usize {
        self.merge * self.merge * self.n_embd
    }

    /// The rows of the learned position table.
    pub fn table_rows(&self) -> usize {
        self.table_side * self.table_side
    }

    /// The side of the windows the sparse layers attend in, in patches (llama.cpp's
    /// `pgrid`: the table's side).
    pub fn window(&self) -> usize {
        self.table_side
    }

    /// Whether block `il` attends over the whole image (every [`SPARSE_FACTOR`]th and the
    /// last), not in windows.
    pub fn is_global(&self, il: usize) -> bool {
        il + 1 == self.n_layer || (il + 1).is_multiple_of(SPARSE_FACTOR)
    }

    /// Reads and checks the configuration.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let found = gguf.architecture().unwrap_or("(none)");
        if found != ARCHITECTURE {
            return Err(kind("general.architecture", found, ARCHITECTURE));
        }
        let keys = Keys::under(gguf, ARCHITECTURE);
        keys.only_known(KNOWN_KEYS, "the projector")?;
        let ty = keys.value("vision.projector_type")?.as_str().unwrap_or("(not a string)");
        if ty != PROJECTOR_TYPE {
            return Err(kind("clip.vision.projector_type", ty, PROJECTOR_TYPE));
        }
        if let Some(value) = keys.get("has_vision_encoder")
            && value.as_bool() != Some(true)
        {
            return Err(keys.bad("has_vision_encoder", "must be true").into());
        }
        let n_layer = keys.uint("vision.block_count")?;
        if n_layer > MAX_BLOCKS {
            return Err(keys
                .bad("vision.block_count", format!("is {n_layer}, more than {MAX_BLOCKS}"))
                .into());
        }
        let merge = match keys.get("vision.spatial_merge_size") {
            Some(_) => keys.uint("vision.spatial_merge_size")?,
            None => 2,
        };
        // Read for strictness; the pass does not depend on it (the table's side does).
        let _image_size = keys.uint("vision.image_size")?;
        let n_embd = keys.uint("vision.embedding_length")?;
        let inconsistent = |what: String| Err(Error::Inconsistent { what });
        let side_of = |name: &str| -> Result<usize> {
            let info = gguf.tensor(name).ok_or_else(|| Error::Inconsistent {
                what: format!("the file has no {name}, which the configuration is read from"),
            })?;
            let dims = ares_gguf::trimmed_dims_keeping(info.dims.as_slice(), 2);
            match dims {
                [cols, rows] if *cols as usize == n_embd => Ok(*rows as usize),
                _ => Err(Error::Inconsistent {
                    what: format!("{name} has dimensions {dims:?}, not [{n_embd}, rows]"),
                }),
            }
        };
        let table_rows = side_of("v.position_embd.weight")?;
        let table_side = (table_rows as f64).sqrt() as usize;
        if table_side == 0 || table_side * table_side != table_rows {
            return inconsistent(format!(
                "v.position_embd.weight has {table_rows} rows, not a square table"
            ));
        }
        let n_adapter = match gguf.tensor("mm.0.weight") {
            Some(info) => match ares_gguf::trimmed_dims_keeping(info.dims.as_slice(), 2) {
                [_, rows] if *rows > 0 => *rows as usize,
                dims => {
                    return inconsistent(format!("mm.0.weight has dimensions {dims:?}"));
                }
            },
            None => return inconsistent("the file has no mm.0.weight".to_owned()),
        };
        let config = Self {
            patch: keys.uint("vision.patch_size")?,
            merge,
            n_embd,
            n_ff: keys.uint("vision.feed_forward_length")?,
            n_layer,
            n_head: keys.uint("vision.attention.head_count")?,
            eps: keys.float("vision.attention.layer_norm_epsilon")?,
            mean: triple(&keys, "vision.image_mean")?,
            std: triple(&keys, "vision.image_std")?,
            n_out: keys.uint("vision.projection_dim")?,
            n_adapter,
            table_side,
        };
        if config.merge != 2 {
            return inconsistent(format!(
                "vision.spatial_merge_size is {}, only a 2 x 2 merge is implemented",
                config.merge
            ));
        }
        if !config.n_embd.is_multiple_of(config.n_head) || !config.head_dim().is_multiple_of(4) {
            return inconsistent(format!(
                "a head of {} / {} values cannot be rotated in two halves of pairs",
                config.n_embd, config.n_head
            ));
        }
        if !config.window().is_multiple_of(config.merge) {
            return inconsistent(format!(
                "windows of {} patches would cut the merged rows of {} x {} patches",
                config.window(),
                config.merge,
                config.merge
            ));
        }
        if config.std.contains(&0.0) {
            return inconsistent("vision.image_std has a zero".to_owned());
        }
        Ok(config)
    }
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
