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
//!
//! **A drafter on a device of its own** (`pipeline::away`): the hooks of a tap take the mean
//! of the streams on the head's device, into rows of every tap of a step; the step's rows go to
//! the drafter's device in one parcel after the model's layers, where the drafter fuses and
//! injects them. Its pass runs there with a copy of the draft head
//! ([`Hooks::pass_away`]), and its drafts come back to the head's device, where the runtime
//! reads them ([`Hooks::away_list`]).

use ares_core::Ledger;
use ares_cuda::Segment;
use ares_gpu::{DeviceBuffer as _, DflashKernels as _, Lane as _};
use ares_gpu::{DevicePtr, Gpu};
use ares_runtime::ModelError;

use crate::dflash::{Drafter, PassSeq};
use crate::pipeline::away::{Away, DraftHead};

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
    /// The device the drafter is on when it is not the part's.
    away: Option<Gear<B>>,
}

/// What the hooks of a drafter on a device of its own keep beside it.
#[derive(Debug)]
struct Gear<B: Gpu> {
    away: Away<B>,
    head: DraftHead<B>,
    /// The tap kernels on the head's device, for the mean of the streams.
    kernels: B::DflashKernels,
    /// On the head's device: a step's rows of every tap, row after row, each of `taps * d`.
    means: B::DeviceBuffer,
    /// The taps of the step so far: the tap, its first row and its rows.
    taps: Vec<(usize, u32, u32)>,
    /// The rows of the step.
    rows: u32,
    /// The drafts of the last pass on the head's device, until the runtime has read them.
    drafts: Option<(B::Parcel, DevicePtr)>,
}

impl<B: Gpu> Default for Hooks<B> {
    fn default() -> Self {
        Self { drafter: None, away: None }
    }
}

impl<B: Gpu> Drop for Hooks<B> {
    fn drop(&mut self) {
        // The drafter's buffers are on the other device's stream's way: it ends first.
        if let Some(gear) = &self.away {
            let _ = ares_gpu::Stream::synchronize(&gear.away.stream);
        }
    }
}

impl<B: Gpu> Hooks<B> {
    pub(crate) fn new(drafter: Option<Drafter<B>>) -> Self {
        Self { drafter, away: None }
    }

    /// The hooks of `drafter`, which is on the device of `away`, for a part on `head`: the
    /// part's device keeps the rows of every tap of a step of `max_rows` rows (booked in
    /// `ledger`, the part's) and the drafts that come back.
    pub(crate) fn away(
        drafter: Drafter<B>,
        away: Away<B>,
        head: DraftHead<B>,
        device: &B::Device,
        ledger: &mut Ledger,
        max_rows: u32,
    ) -> Result<Self, ModelError> {
        let c = drafter.config();
        let bytes = u64::from(max_rows) * c.target_layers.len() as u64 * c.n_embd as u64 * 4;
        ledger.reserve("dflash drafter: the rows of its taps, before they go", bytes)?;
        let gear = Gear {
            kernels: B::DflashKernels::load(device)?,
            means: B::DeviceBuffer::new(device, bytes.max(64))?,
            away,
            head,
            taps: Vec::new(),
            rows: 0,
            drafts: None,
        };
        Ok(Self { drafter: Some(drafter), away: Some(gear) })
    }

    /// The bytes of a parcel of a step's taps (`max_rows` rows) to the drafter's device and of
    /// its drafts back, as f32 values: for [`Away::open`].
    pub(crate) fn away_values(
        c: &crate::dflash::Config,
        max_rows: u32,
        max_slots: u32,
    ) -> (u32, u32) {
        let taps = c.target_layers.len() as u32;
        (max_rows * taps * c.n_embd as u32, max_slots * c.drafts() as u32)
    }

    /// The drafter's own device, when it has one.
    pub(crate) fn away_device(&self) -> Option<&Away<B>> {
        self.away.as_ref().map(|g| &g.away)
    }

    /// Where the drafts of the last pass are on the part's device, when the drafter is on
    /// another; `None` otherwise.
    pub(crate) fn away_list(&self) -> Option<DevicePtr> {
        self.away.as_ref().and_then(|g| g.drafts.as_ref().map(|(_, list)| *list))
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
        let Some(gear) = &mut self.away else { return d.begin_segments(stream, segments) };
        gear.release_drafts(stream)?;
        // The drafter's records of the step before are in host memory this one writes.
        gear.away.settle()?;
        gear.taps.clear();
        gear.rows = segments.iter().map(|s| s.n_rows).sum();
        d.begin_segments(&gear.away.stream, segments)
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
        if let Some(gear) = &mut self.away {
            return gear.tap(d.config(), stream, tap, at);
        }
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
        let Some(gear) = &mut self.away else { return d.inject(kernels, stream) };
        gear.inject(d, stream)
    }

    /// Whether the drafter is on a device of its own: its pass is [`Hooks::pass_away`].
    pub(crate) fn is_away(&self) -> bool {
        self.away.is_some()
    }

    /// The drafter's pass for the windows `seqs` of a step that only drafts, on its own
    /// device, with its copy of the draft head; `embed` decodes a token's row of the model's
    /// embedding table. The drafts come back to the part's device by the end of the part's
    /// `stream` ([`Hooks::away_list`]); the step record's tokens are not written.
    pub(crate) fn pass_away(
        &mut self,
        stream: &B::Stream,
        seqs: &[PassSeq],
        embed: &dyn Fn(u32) -> Vec<f32>,
    ) -> Result<(), ModelError> {
        let (Some(d), Some(gear)) = (&mut self.drafter, &mut self.away) else {
            return Err(ModelError::Invalid("no DFlash drafter on a device of its own".into()));
        };
        gear.release_drafts(stream)?;
        // The pass's records go into host memory the drafter's earlier work may read.
        gear.away.settle()?;
        let seqs: Vec<PassSeq> =
            seqs.iter().map(|s| PassSeq { record_row: u32::MAX, ..*s }).collect();
        let (xs, xk) = (&gear.away.stream, &gear.away.kernels);
        let (h, rows) = d.pass_layers(xk, xs, &seqs, embed)?;
        let head = &gear.head;
        d.head_product(xk, xs, head.ty, head.range, head.ptr(), h, rows)?;
        let list = d.own_list();
        d.pass_select(xk, xs, head.tokens(), DevicePtr::NULL, list)?;
        let drafted = d.drafted();
        if drafted > 0 {
            // SAFETY: the list holds `drafted` drafts on the drafter's device, a buffer of the
            // drafter's, which lives as long as the lane; this thread alone uses the lanes.
            let parcel = unsafe { gear.away.back.send_f32(xs, list, drafted)? };
            // SAFETY: the part's stream is of the head's device, the lane's receiver.
            let at = unsafe { gear.away.back.receive(stream, &parcel)? };
            gear.drafts = Some((parcel, at));
        }
        gear.away.mark()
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

impl<B: Gpu> Gear<B> {
    /// The tap `tap` of the rows `at` says: the mean of their streams into the step's rows of
    /// the taps, on the part's `stream`.
    fn tap(
        &mut self,
        c: &crate::dflash::Config,
        stream: &B::Stream,
        tap: usize,
        at: TapAt,
    ) -> Result<(), ModelError> {
        let (taps, d) = (c.target_layers.len() as u64, c.n_embd as u64);
        if at.first + at.rows > self.rows {
            return Err(ModelError::Invalid(format!(
                "tap {tap} of rows {}..{} in a step of {} rows",
                at.first,
                at.first + at.rows,
                self.rows
            )));
        }
        let dst = self.means.ptr().offset((u64::from(at.first) * taps + tap as u64) * d * 4);
        // SAFETY: the rows are the part's, the means hold the step's rows of every tap.
        unsafe {
            self.kernels.tap(
                stream,
                at.src,
                at.streams,
                at.stream_pitch,
                at.row_pitch,
                dst,
                (taps * d) as u32,
                d as u32,
                at.rows,
            )?;
        }
        self.taps.push((tap, at.first, at.rows));
        Ok(())
    }

    /// After the model's layers: the step's taps to the drafter's device, which fuses them
    /// and injects the rows into its ring.
    fn inject(&mut self, drafter: &mut Drafter<B>, stream: &B::Stream) -> Result<(), ModelError> {
        if self.rows == 0 {
            return Ok(());
        }
        let c = drafter.config();
        let (taps, d) = (c.target_layers.len() as u32, c.n_embd as u32);
        // SAFETY: the means hold the step's rows of every tap, written on `stream` before;
        // this thread alone uses the lanes.
        let parcel =
            unsafe { self.away.to.send_f32(stream, self.means.ptr(), self.rows * taps * d)? };
        let (xs, xk) = (&self.away.stream, &self.away.kernels);
        // SAFETY: the drafter's stream is of the lane's receiver.
        let rows = unsafe { self.away.to.receive(xs, &parcel)? };
        for &(tap, first, n) in &self.taps {
            let src =
                rows.offset((u64::from(first) * u64::from(taps) + tap as u64) * u64::from(d) * 4);
            drafter.tap(xk, xs, tap, src, 1, 0, taps * d, first, n)?;
        }
        drafter.inject(xk, xs)?;
        self.away.to.release(xs, parcel)?;
        self.taps.clear();
        self.rows = 0;
        self.away.mark()
    }

    /// The drafts of the last pass have been read: their parcel goes, after what `stream`
    /// has enqueued (the runtime's copy of them).
    fn release_drafts(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        if let Some((parcel, _)) = self.drafts.take() {
            self.away.back.release(stream, parcel)?;
        }
        Ok(())
    }
}
