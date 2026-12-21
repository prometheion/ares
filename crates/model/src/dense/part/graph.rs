//! The layer loop's halves: what the pipeline does around the architecture's layer graph
//! ([`DenseArchitecture`]). A layer is its mixer and its feed-forward part; for each half that
//! this device holds something of, the architecture reads the half's input, computes it into
//! the partial rows, and (without a tensor split) writes it into the residual stream. A half
//! the device holds nothing of has a partial result of zero. Which half is which comes from
//! the device's weights, which follow the shape table.

use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::{ModelError, Split};

use super::super::load::{BlockW, Mat, MixerW};
use super::{Part, StepEnv};
use crate::blocks::invalid;
use crate::dense::DenseArchitecture;
use crate::dense::arch::{HalfKind, LayerHalf};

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
    mats: [&'b Mat; 6],
    count: usize,
}

impl<'b> Readers<'b> {
    /// The matrices that read the normalised rows.
    pub(super) fn mats(&self) -> &[&'b Mat] {
        &self.mats[..self.count]
    }
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    /// Enqueues block `i` of this part for the rows of the step.
    pub fn enqueue_block(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        if self.split == Split::Tensor {
            return Err(invalid("a block of a tensor split cannot be enqueued without its merges"));
        }
        self.dflash_tap(env, i)?;
        let block: BlockW = self.w.blocks[i].clone();
        self.half(env, i, &block, Half::Mixer)?;
        A::write_half(self, env)?;
        self.half(env, i, &block, Half::Ffn)?;
        A::write_half(self, env)
    }

    /// Who reads the normalised residual stream in `half` of `block`, or
    /// `None` when this device holds nothing of that half.
    pub(super) fn readers<'b>(&self, block: &'b BlockW, half: Half) -> Option<Readers<'b>> {
        match half {
            Half::Mixer => match &block.mixer {
                MixerW::Recurrent(r) => {
                    let mats = [&r.qkv, &r.z, &r.beta, &r.alpha, &r.alpha, &r.alpha];
                    Some(self.readers_of(block.attn_norm, mats, 4))
                }
                // The indexer's two projections and a separate gate read the normed input too.
                MixerW::Attention(a) => Some(match (&a.indexer, &a.gate) {
                    (Some(ix), Some(gate)) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, &ix.q, &ix.k, gate], 6)
                    }
                    (Some(ix), None) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, &ix.q, &ix.k, &ix.k], 5)
                    }
                    (None, Some(gate)) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, gate, &a.q, &a.q], 4)
                    }
                    (None, None) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, &a.v, &a.v, &a.v], 3)
                    }
                }),
                MixerW::Empty => None,
            },
            Half::Ffn => block.ffn.as_ref().map(|f| {
                self.readers_of(block.post_norm, [&f.gate, &f.up, &f.up, &f.up, &f.up, &f.up], 2)
            }),
        }
    }

    fn readers_of<'b>(&self, norm: u64, mats: [&'b Mat; 6], count: usize) -> Readers<'b> {
        Readers { weight: self.w.at(norm), mats, count }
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

    /// This device's partial result of `half` of block `i` for the rows of
    /// the group, into the partial rows: the architecture reads the half's input and
    /// computes it, or nothing of the half is here and the result is zero.
    pub(super) fn half(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        block: &BlockW,
        half: Half,
    ) -> Result<(), ModelError> {
        let kind = match half {
            Half::Mixer => match &block.mixer {
                MixerW::Recurrent(weights) => {
                    let state = self.recurrent_at[i].ok_or_else(|| invalid("recurrent state"))?;
                    HalfKind::Recurrent { block, weights, state }
                }
                MixerW::Attention(weights) => {
                    let state = self.attention_at[i].ok_or_else(|| invalid("attention pool"))?;
                    HalfKind::Attention { block, weights, state }
                }
                MixerW::Empty => return self.no_share(env, block, half),
            },
            Half::Ffn => match &block.ffn {
                Some(weights) => HalfKind::Ffn { block, weights },
                None => return self.no_share(env, block, half),
            },
        };
        let half = LayerHalf { kind };
        A::read_half(self, env, &half)?;
        A::enqueue_half(self, env, half)
    }
}
