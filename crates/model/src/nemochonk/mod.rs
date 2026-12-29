//! The `nemochonk` architecture: Mistral 5 Nano (NemoChonk-Nano-95B-A7B). A
//! mixture of experts over three residual streams that are mixed by constants
//! of the block. Most blocks have a recurrent mixer (a delta product: three
//! updates of the state a token), the others attention over the cells an
//! indexer selects. Behind the mixer a block has experts, a dense part or
//! nothing. The router and the experts read the streams as they are in front of
//! the mixer. The specification is `docs/dev/studies/mistral-5-nano.md`,
//! sections 2 to 4.
//!
//! The mixture pipeline ([`crate::mixture`]) runs the model from its description
//! ([`Config::shape`], [`Weights`]). Beside them are a CPU reference and a
//! writer of small made-up models. The MTP block, inside a model file or in one
//! of its own ([`MtpWeights`]), drafts for it there.

pub mod config;
mod error;
pub mod reference;
pub mod synthetic;
pub mod vision;
pub mod weights;

pub use config::{Attention, Config, Delta, Experts, FeedForward, Layer, Mixer};
pub use error::{Error, Result};
pub use reference::{
    LogitRows, MtpState, MtpWindow, Observer, Recorder, Reference, Routing, SequenceState, Window,
};
pub use weights::{MtpWeights, Weights};
