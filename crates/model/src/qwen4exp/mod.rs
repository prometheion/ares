//! The `qwen4exp` architecture: Qwen3.8-Flash-Next, the preview of Qwen4. A
//! mixture of experts over several residual streams, with recurrent layers (a
//! gated delta rule), every fourth layer an attention layer that reads the
//! cells an indexer selects, and a hashed n-gram embedding. The specification
//! is `docs/dev/studies/qwen4exp-architecture.md`. A file of the architecture
//! with a dense feed-forward part in place of the experts is the dense Qwen4
//! (Qwen4-27B, `docs/dev/studies/qwen4-dense.md`): the same architecture, which
//! the mixture pipeline refuses by name ([`Config::mixture_only`]).

pub(crate) mod arch;
pub mod config;
mod error;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use arch::Architecture;
pub use config::{Config, FeedForward, NGRAM_TABLE, SelectionRule};
pub use error::{Error, Result};
pub use reference::{
    Inputs, LogitRows, MtpState, MtpWindow, Observer, Recorder, Reference, RoundedPart, Routing,
    SequenceState, Window,
};
pub use weights::{MtpWeights, Weights};

/// The mixture pipeline ([`crate::mixture`]) under the name its callers know: a `qwen4exp` file
/// with experts runs there (`docs/dev/architecture/pipelines.md`, step 10).
pub mod device {
    pub use crate::mixture::*;
}
