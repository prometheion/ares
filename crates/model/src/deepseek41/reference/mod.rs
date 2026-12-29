//! The CPU reference of the parts of `deepseek41` that do not need attention,
//! written to be read next to `docs/dev/studies/deepseek-v41-flash.md`
//! (sections 2 and 3) and to be right: hyper-connections, router and experts,
//! Engram with its hash, the norms, the final mix and the output head.
//!
//! It is an oracle, not an engine: clarity and exactness come before speed.
//! Storage and results are `f32`; sums and transcendental functions are `f64`
//! with one rounding per result, as in the references of the other
//! architectures, and no rounding of another implementation is imitated.
//! Weights are decoded row by row from the mapped file when they are
//! multiplied. Every part is a function taking the description and the weights
//! by role; the values after each stage are returned so tests and later
//! kernels can compare them one by one.

mod blocks;

pub use blocks::{
    EngramStages, EngramToken, Mixes, MoeStages, Routed, engram_apply, engram_block, engram_gates,
    engram_gather, engram_hash, engram_project, engram_token, expert_ffn, hc_mix, hc_read,
    hc_write, moe, routed_experts, router, router_pick, router_scores, shared_expert,
    swiglu_clamped,
};

/// The operations of the reference that GPU kernels are held to one by one.
/// Each is a pure function with one documented order of summation.
pub mod pieces {
    pub use super::blocks::{
        engram_apply, engram_block, engram_gates, engram_gather, engram_hash, engram_project,
        engram_token, expert_ffn, hc_mix, hc_read, hc_write, moe, routed_experts, router,
        router_pick, router_scores, shared_expert, swiglu_clamped,
    };
    pub use crate::reference::{matmul, rms_norm, rms_scale, sigmoid, silu, softplus};
}

use crate::deepseek41::config::Config;
use crate::deepseek41::weights::Weights;

/// Runs the Engram layer `layer` on the streams `h` at `position`, hashing the
/// token window `tokens` itself and returning the values after every stage.
pub fn engram_layer(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    position: usize,
    tokens: &[EngramToken],
    h: &[f32],
) -> EngramStages {
    let e = config.engram.as_ref().expect("the model has an Engram description");
    let w = weights.layers[layer].engram.as_ref().expect("the layer applies Engram");
    let table = weights.engram_table.as_ref().expect("the model file holds the Engram table");
    let rows = engram_hash(e, layer, position, tokens);
    let image = tokens.last().expect("a token window has the current token").image;
    engram_block(config, e, w, table, h, &rows, image)
}
