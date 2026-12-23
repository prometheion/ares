//! The `deepseek41` architecture: DeepSeek-V4.1-Flash.
//!
//! The model is a mixture of experts over several residual streams
//! (hyper-connections), with compressed K/V attention, a lightning indexer
//! that picks the compressed cells a row reads, and a hashed n-gram
//! embedding ("Engram") on some layers.

pub mod config;
mod error;
pub mod profile;
pub mod prune;
pub mod reference;
pub mod runtime;
pub mod weights;

pub use config::{ARCHITECTURE, Config};
pub use error::{Error, Result};
pub use profile::{ProfileError, TOKENS, from_counts, from_heat, from_maya};
pub use reference::{LogitRows, Reference, SequenceState, Window};
pub use weights::Weights;
