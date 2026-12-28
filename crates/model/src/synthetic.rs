//! Made-up GGUF models for the architectures below, so that the
//! configuration, the references, the pipelines, the drafters, the tokenizer,
//! the grammar engine and the server can all be tested without downloading a
//! real model.
//!
//! Each of these architectures has its generator under its own module:
//!
//! - [`qwen35`] (`crates/testing/src/synthetic/qwen35`, re-exported here): dense recurrent and
//!   attention models, in memory, with optional next-token-prediction block,
//!   tied or untied head and a byte-level vocabulary with Qwen3.5's chat
//!   template;
//! - [`qwen4exp`] (`crates/model/src/qwen4exp/synthetic`): mixtures of experts
//!   and dense Qwen4 models, small and of realistic widths, written streamed;
//! - [`nemochonk`] (`crates/model/src/nemochonk/synthetic`): the tiny model of Mistral 5
//!   Nano's architecture, every kind of its layers and its MTP block;
//! - [`deepseek41`] (`crates/model/src/deepseek41/synthetic`): the tiny model of
//!   DeepSeek-V4.1-Flash's architecture, every kind of its layers and its Engram table;
//! - [`muse_glimmer`] (`crates/model/src/muse_glimmer/synthetic`): attention with sliding windows
//!   and without, a gate of its own and post-norms;
//! - [`qwen3vl`] (`crates/model/src/qwen3vl/synthetic`): the image tower and
//!   its merger, `clip` projector files.
//!
//! Values are generated from a seed, so a test's inputs are the same on every
//! machine. A file carries the metadata its loader checks and, when byte-level
//! vocabulary mode is on, the tokenizer keys a served file needs.
//!
//! [`made_up`] gives the models of an architecture that the test suites of the pipelines run
//! (`tests/dense_pipeline.rs`, `tests/mixture_pipeline.rs`), each with its CPU reference.

mod cases;

pub use ares_testing::synthetic::vocab;
pub use cases::{Case, PICKS_WITHIN, made_up};

pub use crate::deepseek41::synthetic as deepseek41;
pub use crate::muse_glimmer::synthetic as muse_glimmer;
pub use crate::nemochonk::synthetic as nemochonk;
pub use crate::qwen3vl::synthetic as qwen3vl;
pub use crate::qwen4exp::synthetic as qwen4exp;
pub use crate::qwen35::synthetic as qwen35;
