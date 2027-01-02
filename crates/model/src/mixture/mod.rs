//! The mixture pipeline (`docs/dev/architecture/pipelines.md`): a mixture of
//! experts on devices. The dense weights of a GGUF file placed on one or more
//! GPUs, the routed experts in the tiers of the expert store, and the step
//! built from the kernels of `ares-cuda`.
//!
//! - [`Placement`] decides which device holds what of which layer and what
//!   each has left for expert slots: a range of layers per device, or both
//!   devices on every layer.
//! - [`Part`] is one device's share: its dense weights in one arena, the
//!   recurrent state of every sequence slot, the K/V and key pools of its
//!   attention layers, the scratch of a step, and [`Part::enqueue`], which
//!   queues the kernels of a step and does not wait.
//! - [`Mixture`] (`runtime.rs`) is the model as the runtime and the server
//!   drive it ([`ModelOptions`], `options.rs`): a thread per device opens its
//!   part (`runtime/parts.rs`) and steps it (`runtime/device.rs`), with the
//!   expert store's tiers behind it (`feed.rs`, `misses.rs`, `board.rs`,
//!   `usage.rs`), the n-gram rows (`ngram.rs`), the prefix cache's checkpoints
//!   (`resume.rs`) and a long prompt run layer by layer (`runtime/pass.rs`).
//! - `open.rs` holds the stages every way of opening the parts goes through,
//!   and `flow.rs` what the threads that drive a step share: the store behind
//!   its lock, the n-gram rows, the lead over the route records, the rounds of
//!   a wide step's missed experts and the waits; `yielding.rs` the lock whose
//!   helpers give way to the threads that need it.
//! - `mtp.rs` runs the model's MTP block next to the part that holds the
//!   output head, for a model the runtime drives ([`Mixture::with_mtp`]).
//! - `roles.rs` times, when two devices share every layer, the second
//!   computing a share of the dense parts against it holding experts only,
//!   and keeps the faster ([`RoleTrial`]).
//! - `prune.rs` lets the routers leave out, or stand an expert of a tier in
//!   for, a pick that only the file holds ([`PruneSetup`]; off unless asked).
//! - [`Session`] steps a whole model by hand from one host thread, for the
//!   tests and the tools: the same stages and flow, with a hook that sees
//!   every layer ([`Probe`]) and the logits on the host.
//!
//! The CPU reference in [`crate::qwen4exp::reference`] is what every path
//! here is measured against (`tests/qwen4exp_device.rs`).

mod backend;
mod board;
mod feed;
mod flow;
mod load;
mod misses;
mod mtp;
mod ngram;
mod open;
mod options;
mod part;
pub mod placement;
mod prune;
mod resume;
mod roles;
mod runtime;
mod session;
mod usage;
mod yielding;

pub use crate::pipeline::away::AwayReport;
pub use ares_io::{Copier, CopierConfig, CopyNews, ModelCopies, NoOwnCopy};
pub use backend::MixtureGpu;
pub use board::Board;
pub use feed::Fill;
pub use load::{LayerShare, Role};
pub use misses::WideStats;
pub use mtp::{BlockBytes, BlockPlan, MtpDrafted, MtpReport, MtpTimes};
pub use open::PartReport;
pub use options::{HandOver, InRam, ModelOptions, Spread, WorkerLag, insist_on_in_ram};
pub use part::{
    ExpertAt, Options, PAGE_ENTRY, PHASES, Part, PartSetup, PassPieces, Phase, Ports, Profile,
    StepEnv,
};
pub use placement::{
    DeviceMemory, DevicePlan, PartPlan, Placement, TensorChoice, TensorPlan, ram_tier_bytes,
    read_time, refuse_unshared,
};
pub use prune::{PruneMask, PruneSetup, PruneStats};
pub use roles::{LayerTrial, RoleMemory, RoleTime, RoleTrial};
pub use runtime::{
    DRAFTER_MARGIN, DflashFused, ExpertCosts, Mixture, NearPrice, OpenError, StageReport, TierWant,
    away_bytes, away_bytes_of, batch_rows, drafter_bytes, memory_of, near_price, page_parts,
    page_parts_for, place, place_for, reads_layer_by_layer, slot_floors, step_growth, step_rows,
    step_rows_for, tier_want,
};
pub use session::{
    IndexerOut, LayerOut, Probe, Rows, Session, SessionOptions, StepTime, StoreRef, Wanted,
};
pub use usage::{IDLE_AFTER, Log, ProfileFound, ProfileReport, UsageStats, profile_key};

/// Why a model could not be opened on its devices or a step could not run.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A part of the model on a device.
    #[error(transparent)]
    Model(#[from] ares_runtime::ModelError),
    /// The expert store.
    #[error(transparent)]
    Store(#[from] ares_runtime::expert_store::StoreError),
    /// A device call of the session itself.
    #[error(transparent)]
    Gpu(#[from] ares_gpu::Error),
    /// Reading the model file.
    #[error(transparent)]
    Io(#[from] ares_io::Error),
    /// Where the experts or the table rows are in the model file.
    #[error(transparent)]
    Layout(#[from] ares_io::LayoutError),
    /// A budget that does not hold what is asked of it.
    #[error(transparent)]
    Memory(#[from] ares_core::LedgerError),
    /// The request cannot be served as it is.
    #[error("{0}")]
    Invalid(String),
}

use ares_gguf::Gguf;

use crate::architectures::{self, Architecture};
use crate::blocks::invalid;
use crate::pipeline::Shape;
use crate::pipeline::shape::Indexer;

/// What the mixture in `gguf` is: its row in the table of architectures, which reads its tensors
/// ([`Architecture::tensors`]), and its shape. What the pipeline does not run of it is refused by
/// name ([`Shape::check_mixture`]).
pub fn describe(gguf: &Gguf) -> Result<(&'static Architecture, Shape), architectures::Error> {
    let architecture = architectures::read(gguf)?;
    Ok((architecture, shape_of(architecture, gguf)?))
}

/// The shape of the mixture in `gguf` as `architecture` reads it, which the pipeline runs.
fn shape_of(architecture: &Architecture, gguf: &Gguf) -> Result<Shape, architectures::Error> {
    let shape = (architecture.shape)(gguf)?;
    shape.check_mixture().map_err(architectures::Error::of)?;
    Ok(shape)
}

/// The name of the architecture of the model in `gguf`, by which the books of memory call its parts: a
/// caller that describes the model itself need not have a row in the table.
fn architecture_name(gguf: &Gguf) -> Result<&str, Error> {
    gguf.architecture().ok_or_else(|| Error::invalid("a file that names no architecture"))
}

/// The indexer of every attention layer of a mixture ([`Shape::check_mixture`]).
pub fn indexer_of(shape: &Shape) -> Indexer {
    shape.attention_indexer().expect("a mixture's attention layers have an indexer")
}

impl Error {
    /// A request the device part cannot serve as it is.
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// Whether the error is a lack of memory: no room in a placement or a
    /// budget, or an allocation the driver refused.
    pub fn is_no_room(&self) -> bool {
        match self {
            Self::Gpu(e) => e.is_out_of_memory(),
            Self::Memory(_) => true,
            Self::Model(e) => e.is_no_room(),
            _ => false,
        }
    }
}

impl From<ares_cuda::Error> for Error {
    fn from(error: ares_cuda::Error) -> Self {
        Self::Gpu(error.into())
    }
}

impl From<ares_vulkan::Error> for Error {
    fn from(error: ares_vulkan::Error) -> Self {
        Self::Gpu(error.into())
    }
}

impl From<ares_core::Invalid> for Error {
    fn from(error: ares_core::Invalid) -> Self {
        Self::Invalid(error.to_string())
    }
}

/// What the runtime hears of an error of the model on its devices: the part's
/// own error as it is, anything else as its message.
impl From<Error> for ares_runtime::ModelError {
    fn from(error: Error) -> Self {
        match error {
            Error::Model(e) => e,
            other => invalid(other.to_string()),
        }
    }
}
