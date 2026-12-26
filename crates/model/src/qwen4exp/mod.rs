//! The `qwen4exp` architecture: Qwen3.8-Flash-Next, the preview of Qwen4. A
//! mixture of experts over several residual streams, with recurrent layers (a
//! gated delta rule), every fourth layer an attention layer that reads the
//! cells an indexer selects, and a hashed n-gram embedding. The specification
//! is `docs/dev/studies/qwen4exp-architecture.md`. A file of the architecture
//! with a dense feed-forward part in place of the experts is the dense Qwen4
//! (Qwen4-27B, `docs/dev/studies/qwen4-dense.md`): the same architecture. What a
//! pipeline reads of a file is its description ([`crate::architectures`]);
//! [`Config`] and [`Weights`] read the file for it, and for the CPU reference.

pub mod config;
mod error;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use config::{Config, SelectionRule};
pub use error::{Error, Result};
pub use reference::{
    Inputs, LogitRows, MtpState, MtpWindow, Observer, Recorder, Reference, RoundedPart, Routing,
    SequenceState, Window,
};
pub use weights::{MtpWeights, Weights};
