//! The `qwen4exp` builder of the dense pipeline ([`DenseArchitecture`], Q7 of
//! `docs/dev/architecture/pipelines.md`): how a dense Qwen4 file is read (its configuration,
//! shape and tensors by role), and its layer graph. A layer's halves read their input from the
//! residual's streams through their stream mixer and write their output back through it
//! (`blocks/mixer.rs`, the part's `part/streams.rs`); what they compute in between is the dense
//! pipeline's recurrent block (gated by the sigmoid, as the shape says), gated attention and
//! SwiGLU (`dense/halves.rs`), and the head reads the streams through the head's mixer.
//!
//! What is not on the dense pipeline yet is refused by name: a file with experts (the mixture
//! pipeline's), the n-gram block, an MTP block, a tensor split (the split by layers runs), and
//! rows past the indexer's dense limit (within it a row reads all its cells, which is the
//! attention without the indexer).

use ares_gguf::Gguf;
use ares_gpu::Gpu;
use ares_runtime::ModelError;

use crate::dense::arch::{HalfKind, LayerHalf};
use crate::dense::{DenseArchitecture, MtpTensors, Part, Shape, StepEnv, Tensors, halves};
use crate::qwen4exp::{Config, Error, Weights};

/// The `qwen4exp` architecture in the dense pipeline: the dense Qwen4.
#[derive(Clone, Copy, Debug, Default)]
pub struct Architecture;

impl DenseArchitecture for Architecture {
    const NAME: &'static str = "qwen4exp";
    const MTP_LABEL: &'static str = "qwen4exp MTP block";
    // The halves read and write the streams their own way.
    const TENSOR_SPLIT: bool = false;
    type Config = Config;
    type Error = Error;

    fn config(gguf: &Gguf) -> Result<Config, Error> {
        let config = Config::from_gguf(gguf)?;
        if !config.is_dense() {
            return Err(Error::NotDense { what: "experts" });
        }
        if config.ngram.is_some() {
            return Err(Error::NotDense { what: "the n-gram block (ple.*)" });
        }
        Ok(config)
    }

    fn shape(config: &Config) -> Shape {
        config.shape()
    }

    fn tensors<'g>(gguf: &'g Gguf, config: &Config) -> Result<Tensors<'g>, Error> {
        Weights::load(gguf, config)?.dense_tensors()
    }

    fn mtp_file<'g>(_file: &'g Gguf, _config: &Config) -> Result<MtpTensors<'g>, Error> {
        Err(Error::NotDense { what: "its MTP block (not built for several streams yet)" })
    }

    fn read_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: &LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        part.stream_read(env, half)
    }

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

    fn write_half<B: Gpu>(
        part: &mut Part<B, Self>,
        _env: &StepEnv<'_, B>,
    ) -> Result<(), ModelError> {
        part.stream_pend()
    }

    fn read_head<B: Gpu>(part: &mut Part<B, Self>, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        part.stream_head(env)
    }
}
