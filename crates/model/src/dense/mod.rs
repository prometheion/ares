//! The dense pipeline: a model whose weights live wholly on the GPUs, placed on
//! one or more devices, with the step built from the kernels of `ares-gpu` on
//! CUDA or Vulkan. Every dense model runs through it: Qwen3.5 and Qwen3.8 dense
//! (`qwen35`), Muse Glimmer (`muse-glimmer`) and the dense Qwen4 (`qwen4exp`
//! without experts). It reads a model's description and nothing else of it: its
//! [`Shape`] and its tensors by role ([`Tensors`]), which the model's row in the
//! table of architectures ([`crate::architectures`]) reads from the file. What a
//! layer computes follows from them (`part/graph.rs`, `halves.rs`,
//! `docs/dev/architecture/pipelines.md`).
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
//!   ([`Footprint`]), without a device; and [`wide_steps`], whether prompts are worth
//!   steps of [`WIDE_ROWS`] rows, which a device measures.
//! - [`Harness`] drives one part on one device step by step, for tests and
//!   measurements; [`Session`] drives a whole model, on one device or
//!   several, through the runtime's executor.
//!
//! Every path here is measured against the CPU references of the architectures and
//! [`mod@reference`], which reads the description (`tests/dense_pipeline.rs`).

mod choose;
mod halves;
mod harness;
mod load;
mod part;
pub mod placement;
mod plan;
pub mod reference;
mod runtime;
mod session;
pub mod shape;
mod steps;
pub mod tensors;

pub use crate::blocks::kv::draft_window_limit;
pub use crate::blocks::mtp::MtpDrafted;
pub use crate::blocks::rows::EmbeddingReport;
pub use ares_runtime::GraphCounts;
pub use choose::{Balance, LayoutProbe, LayoutReport, Layouts};
pub use harness::{GraphProbe, Harness};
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
pub use steps::{WIDE_ROWS, WideSteps, may_gain, wide_steps};
pub use tensors::{
    AttentionTensors, Columns, DraftBlock, FfnTensors, GateTensors, InboundTensors, IndexerTensors,
    LayerStreams, LayerTensors, MixerTensors, MtpTensors, RecurrentTensors, StreamMixerTensors,
    StreamsBlockTensors, Tensors,
};
