//! The `deepseek41` architecture: DeepSeek-V4.1-Flash.
//!
//! A mixture of experts over several residual streams (hyper-connections),
//! with compressed K/V attention, a two-level indexer that picks the latents
//! a row reads, and a hashed n-gram embedding ("Engram") on some layers. The
//! specification is `docs/dev/studies/deepseek-v41-flash.md`.
//!
//! What exists: the configuration and the weight table. No pipeline runs the
//! architecture yet, so the server refuses its files by name.

pub mod config;
pub mod dspark;
mod error;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use config::{
    ARCHITECTURE, Attention, Config, Dspark, Engram, Experts, Gating, HyperConnection, Indexer,
    Layer, RopeScaling,
};
pub use error::{Error, Result};
pub use weights::Weights;
