//! The `muse-glimmer` builder of the dense pipeline: its configuration and tensors by role,
//! its layer graph (attention with a separate output gate, post-norms and a feed-forward part)
//! and its logit scale and soft cap.

use ares_gguf::Gguf;
use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::ModelError;

use crate::dense::arch::{HalfKind, LayerHalf};
use crate::dense::{DenseArchitecture, DraftBlock, Part, Shape, StepEnv, Tensors, halves};
use crate::muse_glimmer::{Config, Error, Weights};

/// The `muse-glimmer` architecture.
#[derive(Clone, Copy, Debug, Default)]
pub struct Architecture;

impl DenseArchitecture for Architecture {
    const NAME: &'static str = "muse-glimmer";
    const MTP_LABEL: &'static str = "muse-glimmer MTP block";
    // Its sliding-window layers keep their K and V in rings, which have no commit for the cells
    // of an accepted draft-tree path, and a tree row would read its window over the cells of
    // other rows: its drafters offer chains.
    const DRAFT_TREES: bool = false;
    // A tensor split sums the halves' partial results and applies the post-norm to the sum
    // before the residual add (`dense/part/tensor.rs`).
    type Config = Config;
    type Error = Error;

    fn config(gguf: &Gguf) -> Result<Config, Error> {
        Config::from_gguf(gguf)
    }

    fn shape(config: &Config) -> Shape {
        config.shape()
    }

    fn tensors<'g>(gguf: &'g Gguf, config: &Config) -> Result<Tensors<'g>, Error> {
        Ok(Weights::load(gguf, config)?.into())
    }

    fn mtp_file<'g>(_file: &'g Gguf, _config: &Config) -> Result<DraftBlock<'g>, Error> {
        Err(Error::Inconsistent { what: "a muse-glimmer model has no MTP block".into() })
    }

    fn embedding_input<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        x: DevicePtr,
    ) -> Result<(), ModelError> {
        let d = part.width();
        let eps = part.rms_eps();
        let rows = env.dims.n_rows;
        // SAFETY: `x` holds the step's rows of `d` values on the stream's device.
        unsafe { part.normalise_rows(env.stream, x, DevicePtr::NULL, x, d, rows, eps) }
    }

    fn enqueue_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        match half.kind {
            HalfKind::Attention { block, weights, state } => {
                halves::attend(part, env, weights, &state, false)?;
                if let Some(weight) = block.attn_post_norm
                    && !part.is_tensor_split()
                {
                    part.post_norm_partial(env, part.weight_at(weight))?;
                }
                Ok(())
            }
            HalfKind::Ffn { block, weights } => {
                halves::ffn(part, env, weights)?;
                if let Some(weight) = block.ffn_post_norm
                    && !part.is_tensor_split()
                {
                    part.post_norm_partial(env, part.weight_at(weight))?;
                }
                Ok(())
            }
            HalfKind::Recurrent { .. } => {
                Err(ModelError::Invalid("a muse-glimmer layer is not recurrent".into()))
            }
        }
    }

    fn transform_logits<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        logits: DevicePtr,
        rows: u32,
        stride: u32,
    ) -> Result<(), ModelError> {
        part.transform_logits(env.stream, logits, rows, stride)
    }
}
