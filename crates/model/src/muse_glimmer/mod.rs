//! The `muse-glimmer` architecture: Meta's Muse Glimmer 1.5 30B dense vision-language
//! model's text transformer. Every layer is attention: three sliding-window layers with
//! RoPE and their window of 2048 cells, then one global layer without RoPE.

mod arch;
pub mod config;
mod error;
pub mod reference;
pub mod weights;

pub use arch::Architecture;
pub use config::Config;
pub use error::{Error, Result};
pub use reference::{LogitRows, Reference, SequenceState, Window};
pub use weights::Weights;
