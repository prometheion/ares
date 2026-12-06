//! `qwen35` on devices: the dense pipeline (`crate::dense`, `src/dense/`) runs it with the
//! `qwen35` builder ([`super::Architecture`], `qwen35/arch.rs`), and its names are here for the
//! callers of the model, with the architecture filled in.

pub use crate::dense::*;

use super::Architecture;
use ares_gpu::Cuda;

/// A `qwen35` model file, placed: the dense pipeline's model of this architecture.
pub type Qwen35 = crate::dense::Dense<Architecture>;
/// One device's part of a `qwen35` model.
pub type Part<B = Cuda> = crate::dense::Part<B, Architecture>;
/// A `qwen35` model on one device, driven step by step.
pub type Harness<B = Cuda> = crate::dense::Harness<B, Architecture>;
/// A `qwen35` model file read for the plan.
pub type Estimate<'a> = crate::dense::Estimate<'a, Architecture>;
/// A `qwen35` model on its devices, stepped by hand.
pub type Session = crate::dense::Session<Architecture>;
