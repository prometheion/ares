//! What both pipelines share around the blocks (`docs/dev/architecture/pipelines.md`, step 9):
//! the frame of a step that is not a block's state. The dense pipeline ([`crate::dense`]) and the
//! mixture's (`qwen4exp::device`) each fill it with their own tables.
//!
//! - [`profile`]: the device time of a step's kernels by a pipeline's phases.
//! - `meeting`: the rendezvous of the parts of a model that open together.
//! - `weights`: the arena of a device's weights and a matrix in it.
//! - `model`: the half of a `Model` impl both pipelines write the same.

pub(crate) mod halves;
pub(crate) mod meeting;
pub(crate) mod model;
pub mod profile;
pub(crate) mod weights;
