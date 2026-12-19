//! The `qwen35` architecture: Qwen3.5 and Qwen3.8 dense models, which mix
//! recurrent blocks (a gated delta rule) with every fourth block of full
//! attention. The specification is `docs/dev/studies/qwen35-architecture.md`.

mod arch;
pub mod config;
pub mod device;
mod error;
pub mod reference;
pub use ares_testing::synthetic::qwen35 as synthetic;
pub mod weights;

pub use arch::Architecture;
pub use config::Config;
pub use error::{Error, Result};
pub use reference::{
    Inputs, LogitRows, MtpDraft, MtpRows, MtpState, Reference, SequenceState, StateStorage, Window,
};
pub use weights::{MTP_ARCHITECTURE, Weights, is_mtp_file};
