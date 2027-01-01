//! The dense pipeline's layer-split hand-over: its rows, parcels and group base, over the
//! shared layer-split hand-over in `pipeline::handover` (the taps of a DFlash drafter and the
//! way parcels are cut and ordered).

use ares_gpu::{DeviceBuffer as _, DevicePtr, Gpu, Stream as _};
use ares_runtime::ModelError;

use super::{Exchange, GRAPH_ROWS, Options, Part, StepEnv, invalid};
use crate::dense::placement::Placement;
use crate::dense::{DenseArchitecture, Shape};
use crate::pipeline::dflash::TapAt;
use crate::pipeline::handover::{self, parcels, pieces, runs};

pub(super) use crate::pipeline::handover::Taps;

/// The most rows of a parcel of a layer split with `opts`: a group of a long step.
pub(crate) fn parcel_rows(opts: &Options) -> u32 {
    handover::parcel_rows(opts.max_rows, opts.pipeline_rows)
}

/// The taps of the DFlash drafter of `opts` that each device before the drafter's gives under
/// `placement` ([`Placement::taps_before`]); empty without a drafter.
fn taps_of(placement: &Placement, opts: &Options) -> Vec<Vec<usize>> {
    let Some(file) = &opts.dflash else { return Vec::new() };
    let layers: Vec<usize> = file.config.target_layers.iter().map(|l| *l as usize).collect();
    placement.taps_before(&layers)
}

/// The most taps that go from one device to the next with a group's rows: the parcels a lane
/// takes for them.
pub(crate) fn taps_crossing(placement: &Placement, opts: &Options) -> u32 {
    handover::taps_crossing(&taps_of(placement, opts))
}

/// The VRAM the taps take on device `index` beside the residual's way: the rows held of those
/// it gives, and their parcels in the ring it receives in.
pub(crate) fn taps_bytes(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> u64 {
    handover::taps_bytes(
        &taps_of(placement, opts),
        index,
        c.n_embd as u32,
        c.wide() as u32,
        parcel_rows(opts),
        GRAPH_ROWS,
    )
}

/// The taps of the drafter of `opts` for device `index` of `placement`, whose rows have `d`
/// values: `None` where no device before the drafter's gives any.
pub(super) fn open_taps<B: Gpu>(
    placement: &Placement,
    opts: &Options,
    index: usize,
    d: u32,
    device: &B::Device,
    ledger: &mut ares_core::Ledger,
) -> Result<Option<Taps<B>>, ModelError> {
    let before = taps_of(placement, opts);
    let layers = (opts.dflash.iter())
        .flat_map(|file| file.config.target_layers.iter().map(|l| *l as usize))
        .collect();
    handover::Taps::open(before, layers, index, d, GRAPH_ROWS, device, ledger)
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    /// The paths to the devices before and after this one.
    fn exchange_of<'e>(env: &StepEnv<'e, B>) -> Result<&'e Exchange<'e, B>, ModelError> {
        env.exchange.ok_or_else(|| invalid("a layer split needs the paths between devices"))
    }

    /// Sends `rows` rows of `width` f32 at `src` to the next device, in parcels.
    fn send_rows(
        &self,
        env: &StepEnv<'_, B>,
        src: DevicePtr,
        rows: u32,
        width: u32,
    ) -> Result<(), ModelError> {
        let exchange = Self::exchange_of(env)?;
        let per = parcel_rows(&self.opts);
        for (first, n) in parcels(rows, per) {
            exchange.send(src.offset(u64::from(first) * u64::from(width) * 4), n * width)?;
        }
        Ok(())
    }

    /// Takes `rows` rows the device before sent with [`Part::send_rows`]: `take` gets where a
    /// parcel lies, its first row and its rows, and what it enqueues reads the parcel.
    fn receive_rows(
        &mut self,
        env: &StepEnv<'_, B>,
        rows: u32,
        mut take: impl FnMut(&mut Self, DevicePtr, u32, u32) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let exchange = Self::exchange_of(env)?;
        let per = parcel_rows(&self.opts);
        for (first, n) in parcels(rows, per) {
            let from = exchange.receive()?;
            take(self, from, first, n)?;
            exchange.release()?;
        }
        Ok(())
    }

    /// Takes the residual of the rows of the step (or group) from the device before, behind
    /// the taps that go with it.
    pub(super) fn receive_residual(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.receive_taps(env)?;
        // A residual of several streams arrives whole, with the write of the device before's
        // last half taken in.
        let width = self.residual_width();
        let x = self.rows(self.s.x, width);
        let row = u64::from(width) * 4;
        self.receive_rows(env, env.dims.n_rows, |_, from, first, n| {
            let bytes = u64::from(n) * row;
            // SAFETY: the parcel holds `n` rows and `x` has room for the step's; the copy is
            // ordered after the parcel's arrival by the stream.
            unsafe { env.stream.copy(x.offset(u64::from(first) * row), from, bytes as usize)? };
            Ok(())
        })
    }

    /// Hands the residual of the rows of the step (or group) at `src`, `width` values a row, to
    /// the device after, behind the taps held of them.
    pub(super) fn send_residual(
        &mut self,
        env: &StepEnv<'_, B>,
        src: DevicePtr,
        width: u32,
    ) -> Result<(), ModelError> {
        let rows = env.dims.n_rows;
        if let Some(taps) = &self.taps
            && let Some(held) = taps.held()
            && rows <= GRAPH_ROWS
        {
            let given = taps.own(self.index).len() as u32;
            self.send_rows(env, held.ptr(), given * rows, self.d)?;
        }
        self.send_rows(env, src, rows, width)
    }

    /// Before model layer `layer` on a device before the drafter's: the residual of the rows of
    /// the step (or group), when the drafter reads that layer. It goes to the next device, or
    /// aside for a step of few rows.
    pub(super) fn hand_tap(
        &mut self,
        env: &StepEnv<'_, B>,
        layer: usize,
    ) -> Result<(), ModelError> {
        let Some(taps) = &self.taps else { return Ok(()) };
        let Some(place) = taps.place(self.index, layer) else { return Ok(()) };
        let (x, rows) = (self.rows(self.s.x, self.d), env.dims.n_rows);
        if rows > GRAPH_ROWS {
            return self.send_rows(env, x, rows, self.d);
        }
        let held = taps.held().ok_or_else(|| invalid("no room for the drafter's taps"))?;
        let bytes = u64::from(rows) * u64::from(self.d) * 4;
        // SAFETY: the residual holds the step's rows, the buffer `GRAPH_ROWS` rows of every tap
        // this device gives.
        unsafe { env.stream.copy(held.ptr().offset(place as u64 * bytes), x, bytes as usize)? };
        Ok(())
    }

    /// Takes the taps the devices before gave of the rows of the step (or group): to the
    /// drafter, or on to the next device.
    fn receive_taps(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let Some(taps) = &self.taps else { return Ok(()) };
        let before: Vec<Vec<usize>> = taps.before()[..self.index.min(taps.before().len())].to_vec();
        let (rows, d) = (env.dims.n_rows, self.d);
        for given in before.iter().filter(|given| !given.is_empty()) {
            for run in runs(given, rows, GRAPH_ROWS) {
                self.receive_rows(env, run.len() as u32 * rows, |part, from, first, n| {
                    if !part.dflash.is_some() {
                        let exchange = Self::exchange_of(env)?;
                        return exchange.send(from, n * d);
                    }
                    for piece in pieces(rows, first, n, part.row_base) {
                        let tap_at = TapAt {
                            src: from.offset(u64::from(piece.at) * u64::from(d) * 4),
                            streams: 1,
                            stream_pitch: 0,
                            row_pitch: d,
                            first: piece.first,
                            rows: piece.rows,
                        };
                        let layer = part.taps_layer(run[piece.tap]);
                        part.dflash.tap(&part.kernels, env.stream, layer, || tap_at)?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// The model's layer the drafter reads as tap `tap`.
    fn taps_layer(&self, tap: usize) -> usize {
        self.taps.as_ref().map_or(0, |taps| taps.layer(tap))
    }
}
