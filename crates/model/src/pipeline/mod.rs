//! What both pipelines share around the blocks (`docs/dev/architecture/pipelines.md`, step 9):
//! the frame of a step that is not a block's state. The dense pipeline ([`crate::dense`]) and the
//! mixture's (`qwen4exp::device`) each fill it with their own tables.
//!
//! - [`profile`]: the device time of a step's kernels by a pipeline's phases.
//! - `meeting`: the rendezvous of the parts of a model that open together.
//! - `weights`: the arena of a device's weights and a matrix in it.
//! - `model`: the half of a `Model` impl both pipelines write the same.
//! - `step`: the start of every step (commit, pages, tables, the MTP block's following, the
//!   prefix cache's copies) in one order for both pipelines' device models.
//! - `dflash`: the DFlash drafter's hooks in a part, over what a pipeline gives it.
//! - `handover`: what a layer split hands from one device to the next, and the taps of a DFlash
//!   drafter on the last device.
//! - `away`: a drafter on a device of its own, which the thread of the head's device drives.

pub(crate) mod away;
pub(crate) mod dflash;
pub(crate) mod halves;
pub(crate) mod handover;
pub(crate) mod meeting;
pub(crate) mod model;
pub mod profile;
pub(crate) mod step;
pub(crate) mod weights;
