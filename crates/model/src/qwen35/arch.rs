//! The `qwen35` builder of the dense pipeline ([`DenseArchitecture`]): how a Qwen3.5 or
//! Qwen3.8 dense file is read (its configuration, shape and tensors by role), and its layer
//! graph, what each half of a layer computes from its normed input: the recurrent block, gated
//! attention and SwiGLU of `dense/halves.rs`. The halves' read and write, the merges and the head
//! are the pipeline's defaults: the RMS norm of the residual stream, the sum into it, the output
//! norm.

use ares_gpu::Gpu;
use ares_runtime::ModelError;

use crate::dense::arch::{HalfKind, LayerHalf};
use crate::dense::{DenseArchitecture, Part, StepEnv, halves};

/// The `qwen35` architecture: Qwen3.5 and Qwen3.8 dense.
#[derive(Clone, Copy, Debug, Default)]
pub struct Architecture;

impl DenseArchitecture for Architecture {
    const NAME: &'static str = "qwen35";
    const MTP_LABEL: &'static str = "qwen35 MTP block";

    fn enqueue_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        match half.kind {
            HalfKind::Recurrent { weights, state, .. } => {
                halves::recurrent(part, env, weights, &state)
            }
            HalfKind::Attention { weights, state, .. } => {
                halves::attend(part, env, weights, &state, false)
            }
            HalfKind::Ffn { weights, .. } => halves::ffn(part, env, weights),
        }
    }
}
