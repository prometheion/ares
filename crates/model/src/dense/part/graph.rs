//! The layer loop. A layer is its mixer and its feed-forward part; for each half that this device
//! holds something of, the part reads the half's input from the residual, computes it into the
//! partial rows (`dense/halves.rs`), and (without a tensor split) writes it into the residual. A
//! half the device holds nothing of has a partial result of zero. Which half is what comes from
//! the device's weights, which follow the description ([`Shape`](crate::pipeline::Shape),
//! [`Tensors`](crate::pipeline::Tensors)): a kind of layer the pipeline does not know is a new kind
//! there and new operations here, never code of a model.

use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::{ModelError, Split};

use super::super::load::{BlockW, GateW, Mat, MixerW};
use super::{Part, StepEnv};
use crate::blocks::invalid;
use crate::dense::halves;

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
                    let mats = [&r.qkv, &r.z, &r.beta, &r.alpha, &r.alpha, &r.alpha];
                    Some(self.readers_of(block.attn_norm, mats, 4))
                }
                // The indexer's two projections and a gate of its own read the normed input too.
                MixerW::Attention(a) => Some(match (&a.indexer, &a.gate) {
                    (Some(ix), GateW::Own(gate)) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, &ix.q, &ix.k, gate], 6)
                    }
                    (Some(ix), GateW::InQuery | GateW::None) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, &ix.q, &ix.k, &ix.k], 5)
                    }
                    (None, GateW::Own(gate)) => {
                        self.readers_of(block.attn_norm, [&a.q, &a.k, &a.v, gate, &a.q, &a.q], 4)
                    }
                    (None, GateW::InQuery | GateW::None) => {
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
