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

/// The norm weight of a half and the matrices that read the normalised rows
/// (a half with fewer than four names one twice).
pub(super) type Readers<'b> = (DevicePtr, [&'b Mat; 4]);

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
                    Some((self.w.at(block.attn_norm), [&r.qkv, &r.z, &r.beta, &r.alpha]))
                }
                MixerW::Attention(a) => {
                    Some((self.w.at(block.attn_norm), [&a.q, &a.k, &a.v, &a.v]))
                }
                MixerW::Empty => None,
            },
            Half::Ffn => block
                .ffn
                .as_ref()
                .map(|f| (self.w.at(block.post_norm), [&f.gate, &f.up, &f.up, &f.up])),
        }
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
                MixerW::Empty => return self.zero_partial(env),
            },
            Half::Ffn => match &block.ffn {
                Some(weights) => HalfKind::Ffn { block, weights },
                None => return self.zero_partial(env),
            },
        };
        let half = LayerHalf { kind };
        A::read_half(self, env, &half)?;
        A::enqueue_half(self, env, half)
    }
}
