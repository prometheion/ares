//! The DFlash drafter's hooks in a part, written once for both pipelines (`crate::dflash` is
//! the drafter itself). A part holds its drafter in [`Hooks`] and calls them at the same
//! points of every step:
//!
//! - **the start of a step** ([`Hooks::begin`]): the drafter is told the step's rows;
//! - **before each target layer** ([`Hooks::tap`]): where the part keeps the residual of the
//!   step's rows ([`TapAt`]) when the layer is one the drafter reads;
//! - **after the model's layers** ([`Hooks::inject`]): the rows go into the drafter's ring;
//! - **a step without a pass** ([`Hooks::no_pass`]);
//! - **the pass** of a step that only drafts ([`Hooks::pass_layers`], then the pipeline's
//!   draft head on the hidden rows into [`Hooks::logits`], then [`Hooks::pass_select`]).
//!
//! What a pipeline gives is its own: where its residual is (one stream of the dense part, the
//! mixture's hyper-connection streams), how a token's embedding row is decoded on the host and
//! its draft head's product.

use ares_cuda::Segment;
use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::ModelError;

use crate::dflash::{Drafter, PassSeq};

/// Where a part keeps the residual of a step's rows: `streams` streams of `row_pitch` values a
/// row, `stream_pitch` values apart, rows `first..first + rows` of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TapAt {
    pub src: DevicePtr,
    pub streams: u32,
    pub stream_pitch: u64,
    pub row_pitch: u32,
    pub first: u32,
    pub rows: u32,
}

/// A part's DFlash drafter, when it holds one, and its hooks.
#[derive(Debug)]
pub(crate) struct Hooks<B: Gpu> {
    drafter: Option<Drafter<B>>,
}

impl<B: Gpu> Default for Hooks<B> {
    fn default() -> Self {
        Self { drafter: None }
    }
}

impl<B: Gpu> Hooks<B> {
    pub(crate) fn new(drafter: Option<Drafter<B>>) -> Self {
        Self { drafter }
    }

    pub(crate) fn get(&self) -> Option<&Drafter<B>> {
        self.drafter.as_ref()
    }

    pub(crate) fn get_mut(&mut self) -> Option<&mut Drafter<B>> {
        self.drafter.as_mut()
    }

    pub(crate) fn is_some(&self) -> bool {
        self.drafter.is_some()
    }

    /// The step enqueued next has no pass.
    pub(crate) fn no_pass(&mut self) {
        if let Some(d) = &mut self.drafter {
            d.no_pass();
        }
    }

    /// The start of a step: the drafter is told its rows, whose taps the layers give it and
    /// which it injects at the end.
    pub(crate) fn begin(
        &mut self,
        stream: &B::Stream,
        segments: &[Segment],
    ) -> Result<(), ModelError> {
        let Some(d) = &mut self.drafter else { return Ok(()) };
        d.begin_segments(stream, segments)
    }

    /// Before model layer `layer`: its tap, from where `at` says the residual is, when the
    /// drafter reads that layer.
    pub(crate) fn tap(
        &mut self,
        kernels: &B::Kernels,
        stream: &B::Stream,
        layer: usize,
        at: impl FnOnce() -> TapAt,
    ) -> Result<(), ModelError> {
        let Some(d) = &mut self.drafter else { return Ok(()) };
        let Some(tap) = d.config().target_layers.iter().position(|l| *l as usize == layer) else {
            return Ok(());
        };
        let at = at();
        d.tap(
            kernels,
            stream,
            tap,
            at.src,
            at.streams,
            at.stream_pitch,
            at.row_pitch,
            at.first,
            at.rows,
        )
    }

    /// After the model's layers: the step's rows into the drafter's ring.
    pub(crate) fn inject(
        &mut self,
        kernels: &B::Kernels,
        stream: &B::Stream,
    ) -> Result<(), ModelError> {
        let Some(d) = &mut self.drafter else { return Ok(()) };
        d.inject(kernels, stream)
    }

    /// The first half of the drafter's pass for the windows `seqs` of a step that only
    /// drafts: its layers, with `embed` decoding a token's row of the model's embedding table.
    /// Gives the hidden rows and how many, for the pipeline's draft head, which writes the
    /// drafter's [`Hooks::logits`]; [`Hooks::pass_select`] ends the pass.
    pub(crate) fn pass_layers(
        &mut self,
        kernels: &B::Kernels,
        stream: &B::Stream,
        seqs: &[PassSeq],
        embed: &dyn Fn(u32) -> Vec<f32>,
    ) -> Result<(DevicePtr, u32), ModelError> {
        let Some(d) = &mut self.drafter else {
            return Err(ModelError::Invalid("no DFlash drafter".into()));
        };
        d.pass_layers(kernels, stream, seqs, embed)
    }

    /// Where the draft head writes the drafter's logits.
    pub(crate) fn logits(&self) -> DevicePtr {
        self.drafter.as_ref().map_or(DevicePtr::NULL, Drafter::logits)
    }

    /// The end of the pass, behind the draft head: the selector. The drafts go into the step
    /// record's token array and into `list` at each window's place (the MTP block's list when
    /// it drafts on this part too), else the drafter's own.
    pub(crate) fn pass_select(
        &mut self,
        kernels: &B::Kernels,
        stream: &B::Stream,
        head_tokens: DevicePtr,
        record_tokens: DevicePtr,
        list: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        let Some(d) = &mut self.drafter else {
            return Err(ModelError::Invalid("no DFlash drafter".into()));
        };
        let list = list.unwrap_or_else(|| d.own_list());
        d.pass_select(kernels, stream, head_tokens, record_tokens, list)
    }
}
