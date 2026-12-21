//! What a dense architecture gives the dense pipeline (`docs/dev/architecture/pipelines.md`):
//! its name, how its configuration, shape and tensors are read from its file, and its layer
//! graph, as llama.cpp's `llm_build_*` functions are builders over shared operations. The
//! pipeline is generic over it ([`super::Part`], [`super::Dense`]) and monomorphized: a step
//! makes no dynamic call into the architecture.
//!
//! A layer is two halves, its mixer and its feed-forward part. For each half the pipeline
//! asks the architecture three things, in this order:
//!
//! - [`DenseArchitecture::read_half`]: the half's input from the residual stream, prepared for
//!   the half's products. By default the RMS norm with the half's weight (`qwen35`); an
//!   architecture with a residual of several streams reads it through its stream mixer.
//! - [`DenseArchitecture::enqueue_half`]: what the half computes from that input into the
//!   part's partial rows, from the operations the part offers (`part/ops.rs`): the product of
//!   a matrix, the gated norm, SwiGLU, the attention's preparation, the K/V group's append and
//!   attend, the recurrent block's window, and a mark for the profile.
//! - [`DenseArchitecture::write_half`]: the half's result into the residual stream. By default
//!   the sum (`qwen35`); under a tensor split the pipeline's merges write it.
//!
//! and before the head, [`DenseArchitecture::read_head`]: the final norm of the rows whose
//! logits are wanted. Which kinds of layer there are comes from the shape table
//! ([`super::LayerKind`]), never from the model's name; the two halves, the merges, the groups,
//! the splits, the graphs of steps and the head stay in the pipeline. A layer kind the pipeline
//! does not know (an attention with an indexer, a block in front of a mixer) is a new kind of
//! [`LayerHalf`] and new operations there, not code in a model (pipelines.md, "Qwen4 dense").

use ares_gguf::Gguf;
use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::{ModelError, Split};

use super::load::{AttentionW, BlockW, FfnW, RecurrentW};
use super::part::{AttentionAt, Part, RecurrentAt, StepEnv};
use super::{DraftBlock, Shape, Tensors};

/// A dense architecture: what the pipeline asks of it.
pub trait DenseArchitecture: Sized + Send + Sync + 'static {
    /// Its name, which the state fingerprint of a model and the names of its memory in the
    /// ledger start with.
    const NAME: &'static str;
    /// The ledger's name of its MTP block, which starts with [`DenseArchitecture::NAME`] (the
    /// MTP driver keeps a name that lives as long as the program).
    const MTP_LABEL: &'static str;
    /// Whether a model of it may run under a tensor split. The merge in front of each half of
    /// a tensor split stands in for the default [`DenseArchitecture::read_half`] (it norms the
    /// summed residual with the half's weight for the half's readers) and for the default
    /// [`DenseArchitecture::write_half`] (it sums the partial results into the residual). A
    /// residual of several streams is the pipeline's too: there the merge sums the partial
    /// results alone, the sum is written into the streams, and the architecture's own read
    /// (`Part::stream_read`) reads the next half's input from them on every device. An
    /// architecture that reads or writes a half another way sets this to false, and the
    /// pipeline refuses a tensor split for it by name (`check_split`).
    const TENSOR_SPLIT: bool = true;
    /// Whether a load that has to split the model and is not told how takes a tensor split
    /// (otherwise a split by layers): an architecture whose tensor split's speed against the
    /// split by layers is not measured yet keeps it off the default.
    const TENSOR_SPLIT_BY_DEFAULT: bool = Self::TENSOR_SPLIT;
    /// Whether the drafters of a model of it offer draft trees, verified in the shared blocks
    /// (`Options::trees`). An architecture with sliding-window layers verifies chains only: the
    /// rows of a tree read their window over the cells of other rows, and a ring of a sliding
    /// layer has no commit for the cells of an accepted path. A model of it keeps no tree memory.
    const DRAFT_TREES: bool = true;
    /// Its configuration as the file states it.
    type Config: Clone + std::fmt::Debug + Send + Sync + 'static;
    /// Why a file is refused.
    type Error: std::error::Error + Send + Sync + 'static;

    /// The configuration of `gguf`, refused by name when the file is not of this architecture.
    fn config(gguf: &Gguf) -> Result<Self::Config, Self::Error>;

    /// The shape the pipeline reads.
    fn shape(config: &Self::Config) -> Shape;

    /// The longest sequence (in cells) in which the model verifies a draft tree:
    /// a model whose sparse attention selects cells past a dense limit verifies
    /// chains there, not trees. `None`: a tree can be verified anywhere.
    fn attention_tree_rows(_config: &Self::Config) -> Option<u32> {
        None
    }

    /// The tensors of `gguf` by role, checked against the configuration.
    fn tensors<'g>(gguf: &'g Gguf, config: &Self::Config) -> Result<Tensors<'g>, Self::Error>;

    /// The MTP block of `file`, a file of the block alone, for a model of `config`.
    fn mtp_file<'g>(file: &'g Gguf, config: &Self::Config) -> Result<DraftBlock<'g>, Self::Error>;

    /// Applies what an architecture does to the embedding rows before the first block, after
    /// the gather has put them at `x` (`n_embd` f32 values a row).
    fn embedding_input<B: Gpu>(
        _part: &mut Part<B, Self>,
        _env: &StepEnv<'_, B>,
        _x: DevicePtr,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// Transforms the logits of the wanted rows (`rows` rows of `stride` values at `logits`)
    /// after the output head, before sampling.
    fn transform_logits<B: Gpu>(
        _part: &mut Part<B, Self>,
        _env: &StepEnv<'_, B>,
        _logits: DevicePtr,
        _rows: u32,
        _stride: u32,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// Reads the input of `half` from the residual stream and prepares it for the half's
    /// products: by default its RMS norm, which under a tensor split the merge in front of
    /// the half has made already.
    fn read_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: &LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        part.normed_half(env, half)
    }

    /// Enqueues what `half` computes on this device for the rows of the step, from what
    /// [`DenseArchitecture::read_half`] prepared: its result, or under a tensor split its
    /// partial result, into the part's partial rows.
    fn enqueue_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
        half: LayerHalf<'_>,
    ) -> Result<(), ModelError>;

    /// Enqueues what rows that only follow the model compute of the attention `half` of a draft
    /// block of the model's own kind (`part/block.rs`), from what
    /// [`DenseArchitecture::read_half`] prepared: the keys and values of its cells and what the
    /// attention keeps beside them, nothing read. An architecture whose MTP block is a layer
    /// of its own kind (`part/mtp.rs`) has none.
    fn follow_half<B: Gpu>(
        _part: &mut Part<B, Self>,
        _env: &StepEnv<'_, B>,
        _half: LayerHalf<'_>,
    ) -> Result<(), ModelError> {
        Err(ModelError::Invalid(format!(
            "a {} model has no draft block of its own kind",
            Self::NAME
        )))
    }

    /// Writes the result of a half into the residual stream when the part holds the whole
    /// half (no tensor split): by default the sum.
    fn write_half<B: Gpu>(
        part: &mut Part<B, Self>,
        env: &StepEnv<'_, B>,
    ) -> Result<(), ModelError> {
        part.merge(env)
    }

    /// Reads the rows whose logits are wanted from the residual stream, normed for the head,
    /// into the head's input: by default the gather of those rows with the output norm.
    fn read_head<B: Gpu>(part: &mut Part<B, Self>, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        part.normed_head(env)
    }
}

/// Refuses `split` by the architecture's name when it is a tensor split and the architecture
/// reads or writes a half its own way ([`DenseArchitecture::TENSOR_SPLIT`]).
pub(crate) fn check_split<A: DenseArchitecture>(split: Split) -> Result<(), String> {
    if split == Split::Tensor && !A::TENSOR_SPLIT {
        return Err(format!(
            "a {} model cannot run under a tensor split: its layers read or write the residual \
             stream their own way, which the merges of the split do not",
            A::NAME
        ));
    }
    Ok(())
}

/// A half of a layer that this device holds something of, as the pipeline hands it to the
/// architecture: its weights on the device and where its state is.
#[derive(Debug)]
pub struct LayerHalf<'a> {
    pub(crate) kind: HalfKind<'a>,
}

/// What [`LayerHalf`] is.
#[derive(Debug)]
pub(crate) enum HalfKind<'a> {
    /// The mixer of a recurrent layer, and the layer's recurrent state.
    Recurrent { block: &'a BlockW, weights: &'a RecurrentW, state: RecurrentAt },
    /// The mixer of an attention layer, and the layer's K/V pool.
    Attention { block: &'a BlockW, weights: &'a AttentionW, state: AttentionAt },
    /// The feed-forward part of a layer.
    Ffn { block: &'a BlockW, weights: &'a FfnW },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35;

    /// An architecture that reads and writes the residual stream its own way, as one with
    /// several streams would: `qwen35`'s graph with the split refused.
    struct Streams;

    impl DenseArchitecture for Streams {
        const NAME: &'static str = "streams";
        const MTP_LABEL: &'static str = "streams MTP block";
        const TENSOR_SPLIT: bool = false;
        type Config = <qwen35::Architecture as DenseArchitecture>::Config;
        type Error = <qwen35::Architecture as DenseArchitecture>::Error;

        fn config(gguf: &Gguf) -> Result<Self::Config, Self::Error> {
            qwen35::Architecture::config(gguf)
        }

        fn shape(config: &Self::Config) -> Shape {
            qwen35::Architecture::shape(config)
        }

        fn tensors<'g>(gguf: &'g Gguf, config: &Self::Config) -> Result<Tensors<'g>, Self::Error> {
            qwen35::Architecture::tensors(gguf, config)
        }

        fn mtp_file<'g>(
            file: &'g Gguf,
            config: &Self::Config,
        ) -> Result<DraftBlock<'g>, Self::Error> {
            qwen35::Architecture::mtp_file(file, config)
        }

        fn enqueue_half<B: Gpu>(
            _part: &mut Part<B, Self>,
            _env: &StepEnv<'_, B>,
            _half: LayerHalf<'_>,
        ) -> Result<(), ModelError> {
            unreachable!("the test enqueues nothing")
        }
    }

    #[test]
    fn a_tensor_split_is_refused_by_name_for_an_architecture_with_its_own_read_or_write() {
        let refused = check_split::<Streams>(Split::Tensor).unwrap_err();
        assert!(
            refused.starts_with("a streams model cannot run under a tensor split"),
            "{refused}"
        );
        for split in [Split::Single, Split::Layer] {
            assert_eq!(check_split::<Streams>(split), Ok(()), "{split:?}");
        }
        for split in [Split::Single, Split::Layer, Split::Tensor] {
            assert_eq!(check_split::<qwen35::Architecture>(split), Ok(()), "{split:?}");
        }
    }

    #[test]
    fn the_ledger_names_of_an_architecture_start_with_its_name() {
        let qwen35 = (qwen35::Architecture::NAME, qwen35::Architecture::MTP_LABEL);
        let streams = (Streams::NAME, Streams::MTP_LABEL);
        for (name, mtp) in [qwen35, streams] {
            assert!(mtp.starts_with(name), "{mtp} does not start with {name}");
        }
        // Today's model keeps the names its ledger had before the builder.
        assert_eq!(qwen35, ("qwen35", "qwen35 MTP block"));
    }
}
