//! DeepSeek-V4.1-Flash's DSpark drafter: its description, tensors by role,
//! made-up file and CPU reference (`docs/dev/studies/deepseek-v41-flash.md`,
//! section 5). The file has `general.architecture = dflash`; the main model
//! records its geometry in `deepseek41.dspark.*`.

pub mod config;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use config::{ARCHITECTURE, Config, Experts, HyperConnection};
pub use reference::{BlockOut, Draft, DraftTies, Reference, State, pick_experts, pick_token};
pub use synthetic::Synthetic;
pub use weights::{Layer, Weights};
