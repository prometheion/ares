//! The dense pipeline: a model whose weights live wholly on the GPUs, placed on
//! one or more devices, with the step built from the kernels of `ares-gpu` on
//! CUDA or Vulkan. Every dense model runs through it; today that is `qwen35`
//! (Qwen3.5 and Qwen3.8 dense), and the dense Qwen4 (`qwen4exp/arch.rs`) on one
//! device or split by layers within its indexer's dense limit, its residual of
//! several streams read through its stream mixers (`part/streams.rs`). The pipeline reads a model's shape from
//! [`Shape`] and its tensors by role from [`Tensors`], and runs its layer graph,
//! all of which the architecture gives it ([`DenseArchitecture`]; `qwen35/arch.rs`
//! for `qwen35`). The pipeline is generic over the architecture and
//! monomorphized. `crate::qwen35::device` names it for `qwen35`
//! (`docs/dev/architecture/pipelines.md`).
//!
//! - [`Placement`] decides which device holds what: everything, a slice of
//!   every block (tensor split) or a range of blocks (layer split).
//! - [`Part`] is one device's share: its weights in one arena, the recurrent
//!   state of every sequence slot, the scratch of a step, and
//!   [`Part::enqueue`], which queues the kernels of a step and does not wait.
//!   Every weight matrix lies there in the layout that timing both on the
//!   device found faster for the rows the model runs ([`Layouts`]).
//! - [`Dense`] is the model as the runtime drives it: it opens a part on
//!   every device's thread and hands each step to it.
//! - [`Estimate`] (`plan.rs`) is what the server asks before it opens the
//!   model: the placement of a spread and what each device would take
//!   ([`Footprint`]), without a device.
//! - [`Harness`] drives one part on one device step by step, for tests and
//!   measurements; [`Session`] drives a whole model, on one device or
//!   several, through the runtime's executor.
//!
//! The CPU reference in [`crate::qwen35::reference`] is what every path here
//! is measured against (`tests/qwen35_device.rs`).

pub(crate) mod arch;
mod choose;
pub(crate) mod halves;
mod harness;
mod load;
mod part;
pub mod placement;
mod plan;
mod runtime;
mod session;
pub mod shape;
pub mod tensors;

pub use crate::blocks::kv::draft_window_limit;
pub use crate::blocks::mtp::MtpDrafted;
pub use crate::blocks::rows::EmbeddingReport;
pub use arch::{DenseArchitecture, LayerHalf};
pub use ares_runtime::GraphCounts;
pub use choose::{Balance, LayoutProbe, LayoutReport, Layouts};
pub use harness::{GraphProbe, Harness};
#[cfg(test)]
pub(crate) use part::GRAPH_ROWS;
pub use part::{
    CopyTimes, Exchange, MTP_KV, MtpBytes, MtpChain, MtpStep, MtpTimes, Options, PAGE_ENTRY,
    PHASES, Part, PartSetup, Phase, Profile, StepEnv, TAILS_PER_SLOT, attention_state_bytes,
    checkpoint_bytes, exact_bytes, page_bytes, page_parts, partial_state_bytes, state_slot_bytes,
    vram_page_bytes,
};
pub use placement::{BlockSlice, DevicePlan, DraftPlan, Placement, PlacementError};
pub use plan::{Estimate, Footprint, Whole, attention_by_room, fit_shares, heads_for_context};
pub use runtime::{Dense, OpenError, PartReport, Spread};
pub use session::{Rows, Scored, Scoring, Session, StepTime, Wanted};
pub use shape::{LayerKind, Shape};
pub use tensors::{
    AttentionTensors, Columns, DraftBlock, FfnTensors, InboundTensors, IndexerTensors,
    LayerStreams, LayerTensors, MixerTensors, MtpTensors, RecurrentTensors, StreamMixerTensors,
    StreamsBlockTensors, Tensors,
};

// What an architecture's layer graph names of the pipeline (`qwen35/arch.rs`).
pub(crate) use load::{AttentionW, FfnW, RecurrentW};
pub(crate) use part::{AttentionAt, RecurrentAt};
