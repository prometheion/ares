//! The `qwen4exp` builder, one layer graph for both pipelines (Q7 and step 10 of
//! `docs/dev/architecture/pipelines.md`). A layer's halves read their input from the residual's
//! streams through their stream mixer and write their output back through it
//! (`blocks/mixer.rs`); what the recurrent and attention half computes in between is [`core`]
//! (the gated delta rule gated by the sigmoid, as the shape says, or attention with the
//! indexer of sparse attention, both of `pipeline/halves.rs`), the same in both pipelines over
//! their parts' operations; the feed-forward half is the pipeline's: SwiGLU in the dense
//! pipeline (`dense/halves.rs`), the routed and shared experts in the mixture's. The head reads
//! the streams through the head's mixer.
//!
//! [`Architecture`] is the builder in the dense pipeline ([`DenseArchitecture`]): how a dense
//! Qwen4 file is read (its configuration, shape and tensors by role), its reads and writes
//! through the part's `part/streams.rs`. The mixture's part calls [`core`] and [`follow`] from
//! its layers (`mixture/part.rs`), between its reads and writes, which exchange the streams with
//! a peer where two devices share a layer.
//!
//! What is not on the dense pipeline is refused by name: a file with experts (the mixture
//! pipeline's) and the n-gram block. The MTP block is a layer of the model's kind behind an
//! input of its own, which the dense part opens as a part of one layer (`dense/part/block.rs`).
//! Within the indexer's dense limit a row reads all its cells, which is the attention without
//! the indexer; past it, the cells the indexer selects (`dense/part/index.rs`).

use ares_gguf::Gguf;
use ares_gpu::Gpu;
use ares_runtime::ModelError;

use crate::dense::arch::{HalfKind, LayerHalf};
use crate::dense::{DenseArchitecture, DraftBlock, Part, Shape, StepEnv, Tensors, halves};
use crate::pipeline::halves::{self as shared, Ops};
use crate::pipeline::weights::{AttentionW, RecurrentW};
use crate::qwen4exp::weights::MtpWeights;
use crate::qwen4exp::{Config, Error, Weights};

/// The recurrent or attention half of a layer on a part of either pipeline, with where its
/// state lies there.
pub(crate) enum Core<'w, P: Ops> {
    Recurrent(&'w RecurrentW, P::RecurrentAt),
    Attention(&'w AttentionW, P::AttentionAt),
}

/// The recurrent or attention half of a layer into the part's partial rows, from the input
/// its read prepared.
pub(crate) fn core<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    core: Core<'_, P>,
) -> Result<(), ModelError> {
    match core {
        Core::Recurrent(w, at) => shared::recurrent(part, env, w, &at),
        Core::Attention(w, at) => shared::attend(part, env, w, &at, false),
    }
}

/// The keys of an attention layer alone, its values and its indexer's keys, for rows that
/// read nothing: what a draft block does to follow the model.
pub(crate) fn follow<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    a: &AttentionW,
    at: P::AttentionAt,
) -> Result<(), ModelError> {
    shared::attend(part, env, a, &at, true)
}

/// The `qwen4exp` architecture in the dense pipeline: the dense Qwen4.
#[derive(Clone, Copy, Debug, Default)]
pub struct Architecture;

impl DenseArchitecture for Architecture {
    const NAME: &'static str = "qwen4exp";
    const MTP_LABEL: &'static str = "qwen4exp MTP block";
    // A tensor split reads the streams on every device, each with every stream mixer whole and
    // the indexer of every attention layer (`dense/part/tensor.rs`). Measured on T3 on an RTX
    // 4070 with an RTX 3060 (docs/dev/experiments/pipelines.md, 2026-12-16), it decodes 18 %
    // faster than the split by layers and reads prompts 1.4 to 1.5 times slower, so a load
    // takes it only when asked.
    const TENSOR_SPLIT_BY_DEFAULT: bool = false;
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

    fn attention_tree_rows(config: &Config) -> Option<u32> {
        config.attention_layers.iter().any(|a| *a).then(|| config.indexer.dense_limit() as u32)
    }

    fn tensors<'g>(gguf: &'g Gguf, config: &Config) -> Result<Tensors<'g>, Error> {
        let mut tensors = Weights::load(gguf, config)?.dense_tensors()?;
        // A file that carries its block as the layer after its own drafts with it.
        if config.n_nextn == 1 {
            tensors.mtp = Some(Self::mtp_file(gguf, config)?);
        }
        Ok(tensors)
    }

    fn mtp_file<'g>(file: &'g Gguf, config: &Config) -> Result<DraftBlock<'g>, Error> {
        Ok(DraftBlock::Streams(Box::new(MtpWeights::load(file, config)?.dense_block()?)))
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
                core(part, env, Core::Recurrent(weights, state))
            }
            HalfKind::Attention { weights, state, .. } => {
                core(part, env, Core::Attention(weights, state))
            }
            HalfKind::Ffn { weights, .. } => halves::ffn(part, env, weights),
        }
    }

    fn follow_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        match half.kind {
            HalfKind::Attention { weights, state, .. } => follow(part, env, weights, state),
            _ => Err(ModelError::Invalid("only an attention half follows the model".into())),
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
