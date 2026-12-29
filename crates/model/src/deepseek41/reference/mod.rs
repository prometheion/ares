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

mod attention;
mod blocks;
mod model;
mod ops;

pub use crate::qwen4exp::reference::LogitRows;
pub use attention::{
    AttentionStages, RowSelections, SequenceState, attention_block, candidate_blocks, pick_cells,
};
pub use model::{ChoiceTies, Reference, Window};
pub use ops::Rounding;

pub(crate) use blocks::{hc_mix_values, hc_read_values, hc_write_values};

pub use blocks::{
    EngramStages, EngramToken, Mixes, MoeStages, Routed, engram_apply, engram_block, engram_gates,
    engram_gather, engram_hash, engram_project, engram_token, expert_ffn, final_mix, hc_mix,
    hc_read, hc_write, moe, norm, output_head, routed_experts, router, router_pick, router_scores,
    shared_expert, swiglu_clamped,
};

/// The operations of the reference that GPU kernels are held to one by one.
/// Each is a pure function with one documented order of summation.
pub mod pieces {
    pub use super::blocks::{
        engram_apply, engram_block, engram_gates, engram_gather, engram_hash, engram_project,
        engram_token, expert_ffn, final_mix, hc_mix, hc_read, hc_write, moe, norm, output_head,
        routed_experts, router, router_pick, router_scores, shared_expert, swiglu_clamped,
    };
    pub use super::ops::{rope_apply, rope_frequencies, round4, round4p, round8};
    pub use crate::reference::{matmul, rms_norm, rms_scale, sigmoid, silu, softplus};
}

use crate::deepseek41::config::Config;
use crate::deepseek41::weights::Weights;
use blocks::{engram_project_with, moe_with};

/// The values of a layer's feed-forward half after each stage.
#[derive(Clone, Debug, PartialEq)]
pub struct FeedForwardStages {
    /// The hyper-connection coefficients of the half.
    pub mixes: Mixes,
    /// The collapse of the streams with the attention half's pre weights.
    pub collapsed: Vec<f32>,
    /// The normed input of the mixture.
    pub input: Vec<f32>,
    /// The mixture of experts: routing, routed sum, shared expert and output.
    pub moe: MoeStages,
    /// The streams after the write.
    pub output: Vec<f32>,
}

/// Runs the feed-forward half of `layer` on the streams `h`. `collapse` is the
/// pre weight from the attention half's mix, which this half reads the streams
/// with; the new pending pre for the next layer's attention is this half's
/// `mixes.pre`. The vision router bias is used inside an image. With
/// `Rounding::AsTrained`, the routed and shared experts round their matrix
/// inputs with `round8`.
pub fn feed_forward_half(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    h: &[f32],
    collapse: &[f32],
    image: bool,
    rounding: Rounding,
) -> FeedForwardStages {
    let lw = &weights.layers[layer];
    let mixes = hc_mix(config, &lw.hc_ffn, h);
    let collapsed = final_mix(config, h, collapse);
    let input = norm(config, &collapsed, &lw.ffn_norm);
    let moe = moe_with(config, layer, &lw.moe, &input, image, rounding);
    let output = hc_write(config, h, &moe.output, &mixes.post, &mixes.comb);
    FeedForwardStages { mixes, collapsed, input, moe, output }
}

/// Runs the Engram layer `layer` on the streams `h` at `position`, hashing the
/// token window `tokens` itself and returning the values after every stage.
/// With `Rounding::AsTrained`, the gathered rows round before the Engram
/// matrix with `round8`.
pub fn engram_layer(
    config: &Config,
    weights: &Weights<'_>,
    layer: usize,
    position: usize,
    tokens: &[EngramToken],
    h: &[f32],
    rounding: Rounding,
) -> EngramStages {
    let e = config.engram.as_ref().expect("the model has an Engram description");
    let w = weights.layers[layer].engram.as_ref().expect("the layer applies Engram");
    let table = weights.engram_table.as_ref().expect("the model file holds the Engram table");
    let rows = engram_hash(e, layer, position, tokens);
    let image = tokens.last().expect("a token window has the current token").image;
    let gathered = engram_gather(e, table, &rows);
    let projection = engram_project_with(w, &gathered, rounding);
    let gates = engram_gates(config, w, h, &projection, image);
    let output = engram_apply(h, &projection, &gates);
    EngramStages { rows, gathered, projection, gates, output }
}
