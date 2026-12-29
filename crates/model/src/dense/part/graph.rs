//! The layer loop. A layer is its mixer and its feed-forward part; for each half that this device
//! holds something of, the part reads the half's input from the residual, computes it into the
//! partial rows (`dense/halves.rs`), and (without a tensor split) writes it into the residual. A
//! half the device holds nothing of has a partial result of zero. Which half is what comes from
//! the device's weights, which follow the description ([`Shape`](crate::pipeline::Shape),
//! [`Tensors`](crate::pipeline::Tensors)): a kind of layer the pipeline does not know is a new kind
//! there and new operations here, never code of a model.

use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::{ModelError, Split};

use super::super::load::{AttentionW, BlockW, GateW, Mat, MixerW, ProjectionW};
use super::{Part, StepEnv};
use crate::blocks::invalid;
use crate::dense::halves;
use crate::pipeline::shape::QueryNorm;

/// A half of a block: what a device computes between two merges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    Mixer,
    Ffn,
}

/// The norm weight of a half and the matrices that read the normalised rows: the one list
/// both the merge of a tensor split (`collect` in `tensor.rs`) and the default read of a
/// half (`Part::normed_half`) prepare the input for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Readers<'b> {
    pub(super) weight: DevicePtr,
    mats: [&'b Mat; 7],
    count: usize,
    /// Whether something beside the products reads the normalised rows as plain f32, in whatever
    /// forms the matrices take them ([`reads_plain`]).
    pub(super) plain: bool,
}

impl<'b> Readers<'b> {
    /// The matrices that read the normalised rows.
    pub(super) fn mats(&self) -> &[&'b Mat] {
        &self.mats[..self.count]
    }
}

/// The matrices of an attention block that read its normalised input, and how many: the three of
/// the heads, the indexer's (its queries' only where they read this input and not a norm of it of
/// their own; the weights of its heads where it has them) and a gate of its own.
fn attention_readers(a: &AttentionW) -> ([&Mat; 7], usize) {
    let mut mats = [&a.q, &a.k, &a.v, &a.v, &a.v, &a.v, &a.v];
    let queries = a.indexer.as_ref().filter(|ix| ix.query_norm != QueryNorm::Input).map(|ix| &ix.q);
    let keys = a.indexer.as_ref().map(|ix| &ix.k);
    let weights = a.indexer.as_ref().and_then(|ix| ix.weights.as_ref());
    let gate = match &a.gate {
        GateW::Own(gate) => Some(gate),
        GateW::InQuery | GateW::None => None,
    };
    let mut count = 3;
    for mat in [queries, keys, weights, gate].into_iter().flatten() {
        mats[count] = mat;
        count += 1;
    }
    (mats, count)
}

/// Whether the attention block `a` reads its normalised input as plain f32: the norm its indexer's
/// queries are made of does (`Part::index_input`).
fn reads_plain(a: &AttentionW) -> bool {
    a.indexer.as_ref().is_some_and(|ix| ix.query_norm == QueryNorm::Input)
}

impl<B: Gpu> Part<B> {
    /// Enqueues block `i` of this part for the rows of the step.
    pub fn enqueue_block(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        if self.split == Split::Tensor {
            return Err(invalid("a block of a tensor split cannot be enqueued without its merges"));
        }
        self.dflash_tap(env, i)?;
        let block: BlockW = self.w.blocks[i].clone();
        for half in [Half::Mixer, Half::Ffn] {
            self.half(env, i, &block, half)?;
            // A residual of one stream takes the sum; of several, the output waits with its
            // inject for the next read.
            match self.streams.is_some() {
                true => self.stream_pend()?,
                false => self.merge(env)?,
            }
        }
        Ok(())
    }

    /// Who reads the normalised residual stream in `half` of `block`, or
    /// `None` when this device holds nothing of that half.
    pub(super) fn readers<'b>(&self, block: &'b BlockW, half: Half) -> Option<Readers<'b>> {
        match half {
            Half::Mixer => match &block.mixer {
                MixerW::Recurrent(r) => {
                    let ProjectionW::One(qkv) = &r.qkv else {
                        unreachable!("the dense pipeline opens no projection in three matrices")
                    };
                    let mats = [qkv, &r.z, &r.beta, &r.alpha, &r.alpha, &r.alpha, &r.alpha];
                    Some(self.readers_of(block.attn_norm, mats, 4))
                }
                MixerW::Attention(a) => {
                    let (mats, count) = attention_readers(a);
                    Some(Readers {
                        plain: reads_plain(a),
                        ..self.readers_of(block.attn_norm, mats, count)
                    })
                }
                MixerW::Empty => None,
            },
            Half::Ffn => block.ffn.as_ref().map(|f| {
                let mats = [&f.gate, &f.up, &f.up, &f.up, &f.up, &f.up, &f.up];
                self.readers_of(block.post_norm, mats, 2)
            }),
        }
    }

    fn readers_of<'b>(&self, norm: u64, mats: [&'b Mat; 7], count: usize) -> Readers<'b> {
        Readers { weight: self.w.at(norm), mats, count, plain: false }
    }

    /// A half this device holds nothing of (a tensor split's share of none of its heads or
    /// units): its partial result is zero. A residual of several streams still reads the half's
    /// input, whose inject the write of the summed result takes on every device.
    fn no_share(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        if self.streams.is_some() {
            self.stream_read_alone(env, block, half)?;
        }
        self.zero_partial(env)
    }

    /// This device's partial result of `half` of block `i` for the rows of the group, into the
    /// partial rows: the half's input read, what the half computes from it, and its post-norm
    /// where it has one (under a tensor split the merge applies that to the sum); or nothing of
    /// the half is here and the result is zero.
    pub(super) fn half(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        if self.readers(block, half).is_none() {
            return self.no_share(env, block, half);
        }
        self.read_half(env, block, half)?;
        let post_norm = match (half, &block.mixer, &block.ffn) {
            (Half::Mixer, MixerW::Recurrent(weights), _) => {
                let state = self.recurrent_at[i].ok_or_else(|| invalid("recurrent state"))?;
                halves::recurrent(self, env, weights, &state)?;
                block.attn_post_norm
            }
            (Half::Mixer, MixerW::Attention(weights), _) => {
                let state = self.attention_at[i].ok_or_else(|| invalid("attention pool"))?;
                halves::attend(self, env, weights, &state, false)?;
                block.attn_post_norm
            }
            (Half::Ffn, _, Some(weights)) => {
                halves::ffn(self, env, weights)?;
                block.ffn_post_norm
            }
            _ => return Err(invalid("a half with no weights")),
        };
        match post_norm.filter(|_| self.split != Split::Tensor) {
            Some(weight) => self.post_norm_partial(env, self.weight_at(weight)),
            None => Ok(()),
        }
    }

    /// Reads the input of `half` of `block` from the residual and prepares it for the half's
    /// products: the RMS norm with the half's weight (which the merge in front of a half has made
    /// under a tensor split), or for a residual of several streams the half's stream mixer.
    pub(super) fn read_half(
        &mut self,
        env: &StepEnv<'_, B>,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        match self.streams.is_some() {
            true => self.stream_read(env, block, half),
            false => self.normed_half(env, block, half),
        }
    }
}

#[cfg(test)]
mod tests {
    use ares_core::GgmlType;
    use ares_gpu::{WeightLayout, WeightRange};

    use super::super::super::load::IndexerW;
    use super::*;
    use crate::pipeline::weights::NO_LORA;

    /// A matrix told from the others by where it lies.
    fn mat(at: u64) -> Mat {
        Mat {
            ty: GgmlType::F32,
            n_in: 64,
            n_out: 64,
            at,
            layout: WeightLayout::File,
            range: WeightRange::Any,
            factor: 1.0,
            lora: NO_LORA,
        }
    }

    fn attention(gate: GateW, indexer: Option<IndexerW>) -> AttentionW {
        let (q, k, v, out) = (mat(1), mat(2), mat(3), mat(4));
        let (q_norm, k_norm) = (None, None);
        let (n_head, n_kv, rope, normal_rope) = (1, 1, false, false);
        AttentionW { n_head, n_kv, q, gate, k, v, out, q_norm, k_norm, rope, normal_rope, indexer }
    }

    /// Every matrix that multiplies an attention block's input is in the list the input is
    /// prepared for, and none that reads something else: one that is missing reads what an
    /// earlier half left in the form it takes, without an error.
    #[test]
    fn the_input_of_an_attention_block_is_prepared_for_all_that_read_it() {
        let read = |a: &AttentionW| {
            let (mats, count) = attention_readers(a);
            (mats[..count].iter().map(|m| m.at).collect::<Vec<_>>(), reads_plain(a))
        };
        let own = GateW::Own(mat(9));
        assert_eq!(read(&attention(GateW::InQuery, None)), (vec![1, 2, 3], false));
        assert_eq!(read(&attention(own, None)), (vec![1, 2, 3, 9], false));
        let indexer = |weights, query_norm| {
            let (q, k) = (mat(5), mat(6));
            Some(IndexerW { q, k, q_norm: 0, k_norm: 0, weights, query_norm })
        };
        // Qwen4's: the norm is of the query heads.
        let qwen4 = indexer(None, QueryNorm::Heads);
        assert_eq!(read(&attention(GateW::InQuery, qwen4)), (vec![1, 2, 3, 5, 6], false));
        assert_eq!(read(&attention(own, qwen4)), (vec![1, 2, 3, 5, 6, 9], false));
        // Mistral 5 Nano's: the queries read a norm of the input, the weights the input.
        let mistral = indexer(Some(mat(7)), QueryNorm::Input);
        assert_eq!(read(&attention(GateW::None, mistral)), (vec![1, 2, 3, 6, 7], true));
        let all = indexer(Some(mat(7)), QueryNorm::None);
        assert_eq!(read(&attention(own, all)), (vec![1, 2, 3, 5, 6, 7, 9], false));
    }
}
