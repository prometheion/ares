//! Model architectures of the engine: for each, the configuration read from a
//! GGUF file, the table of its weights, a CPU reference of the forward pass,
//! and the implementation on devices that is held to it.
//!
//! `qwen35` (dense) and `qwen4exp` (a mixture of experts) exist so far, with
//! `qwen3vl`, the image tower and merger that both read images through (Muse
//! Glimmer's projector is `muse_glimmer::vision`, and [`vision`] serves either
//! kind), and `dflash`, the drafter both can draft with; `reference` holds what their
//! CPU references share. `chat` is the way from a request's prompt to a model's
//! tokens; `drafters` writes a drafter smaller; the blocks (`blocks/`) are the
//! parts of a step every model is built from, and `files` is what every model
//! reads from its GGUF files the same way. [`architectures`] is the table of the architectures a
//! pipeline runs: how a file of each is read into a description. The dense pipeline ([`dense`])
//! runs every dense model on the devices from its description, and the mixture pipeline
//! ([`mixture`]) the mixtures, so far `qwen4exp`'s (`qwen4exp::device` names
//! it); [`pipeline`] holds what both share around the blocks
//! (`docs/dev/architecture/pipelines.md`). [`nemochonk`] (Mistral 5 Nano, a mixture) has its
//! configuration, weights, CPU reference and made-up models, and no pipeline runs it yet.

pub mod architectures;
mod blocks;
pub use blocks::arena::uploaded_bytes;
pub mod chat;
pub mod dense;
pub mod dflash;
pub mod drafters;
pub mod files;
pub mod lora;
pub mod mixture;
pub mod muse_glimmer;
pub mod nemochonk;
pub mod pipeline;
pub mod qwen35;
pub mod qwen3vl;
pub mod qwen4exp;
pub mod reference;
pub mod synthetic;
pub mod vision;
pub mod yarn;

pub use blocks::far::copies::pause_far_copies;
