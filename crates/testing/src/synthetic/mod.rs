//! Made-up models and their shared test helpers: the synthetic `qwen35`
//! generator with its byte-level vocabulary and Qwen3.5 chat template, and a
//! temporary directory whose files go away with it.

pub mod qwen35;
pub mod vocab;

pub use crate::temp::{ModelFile, TempDir};

use crate::synthetic::qwen35::{Shape, Synthetic};

/// A synthetic `qwen35` file in a temporary directory that removes it when
/// dropped.
pub fn qwen35_file(shape: Shape) -> ModelFile {
    ModelFile::new("qwen35", "synthetic-qwen35.gguf", &Synthetic::new(shape).bytes())
}
