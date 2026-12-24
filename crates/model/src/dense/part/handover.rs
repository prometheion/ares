//! What a layer split hands from one device to the next: the residual rows of a step (or of a
//! group of its rows), and before them the taps of a DFlash drafter, which is on the last
//! device and reads the residual before target layers the devices before it hold.
//!
//! - **Parcels.** Rows travel in parcels of at most [`parcel_rows`] rows, so the ring of a lane
//!   is sized for a group whatever a step's rows and however many taps cross.
//! - **Order.** For each group the taps go before the residual, the taps of the first device
//!   first and each device's in the order of its layers. The last device gives them to its
//!   drafter in that order before its own, so the fusion adds up as on one device.
//! - **A step of few rows** may run its blocks as CUDA graphs, in which nothing waits for or is
//!   sent to another device. Its taps are copied aside as the blocks reach them and go in one
//!   run of rows behind the blocks. The taps of a wider step go as they are taken.
//! - **A device in the middle** sends on what it receives.

use ares_core::Ledger;
use ares_gpu::{DeviceBuffer as _, DevicePtr, Gpu, Stream as _};
use ares_runtime::ModelError;

use super::{Exchange, GRAPH_ROWS, Options, Part, StepEnv, invalid};
use crate::dense::placement::Placement;
use crate::dense::{DenseArchitecture, Shape};
use crate::pipeline::dflash::TapAt;

/// The most rows of a parcel of a layer split with `opts`: a group of a long step.
pub(crate) fn parcel_rows(opts: &Options) -> u32 {
    match opts.pipeline_rows {
        0 => opts.max_rows,
        per => opts.max_rows.min(per),
    }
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
    taps_of(placement, opts).iter().map(Vec::len).sum::<usize>() as u32
}

/// The VRAM the taps take on device `index` beside the residual's way: the rows held of those
/// it gives, and their parcels in the ring it receives in.
pub(crate) fn taps_bytes(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> u64 {
    let d = c.n_embd as u32;
    let own = taps_of(placement, opts).get(index).map_or(0, Vec::len);
    let ring = match index {
        0 => 0,
        _ => {
            let parcel = u64::from(parcel_rows(opts)) * c.wide() as u64 * 4;
            u64::from(taps_crossing(placement, opts)) * parcel
        }
    };
    held_tap_bytes(own, d) + ring
}

/// The bytes a device that gives `taps` taps of rows of `d` values keeps for those of a step of
/// few rows.
fn held_tap_bytes(taps: usize, d: u32) -> u64 {
    taps as u64 * u64::from(GRAPH_ROWS) * u64::from(d) * 4
}

/// The parcels of at most `per` rows that `rows` rows go in: the first row and the rows of each.
fn parcels(rows: u32, per: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..rows).step_by(per as usize).map(move |first| (first, (rows - first).min(per)))
}

/// The runs the taps `given` by a device go in, for a step (or group) of `rows` rows: those of
/// few rows are one run, a wider step's a run each.
fn runs(given: &[usize], rows: u32) -> std::slice::Chunks<'_, usize> {
    given.chunks(if rows > GRAPH_ROWS { 1 } else { given.len().max(1) })
}

/// The part of a parcel that holds rows of one tap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    /// The tap, by its place in the run.
    tap: usize,
    /// The row of the parcel the part begins at.
    at: u32,
    /// The step's row it begins with, and its rows.
    first: u32,
    rows: u32,
}

/// What the parcel of the `n` rows from row `first` of a run holds, tap by tap, where each tap of
/// the run has the `rows` rows of a step (or of the group that begins at the step's row `base`).
fn pieces(rows: u32, first: u32, n: u32, base: u32) -> impl Iterator<Item = Piece> {
    let mut next = first;
    std::iter::from_fn(move || {
        let left = (first + n).checked_sub(next).filter(|left| *left > 0)?;
        let row = next % rows;
        let taken = (rows - row).min(left);
        let tap = (next / rows) as usize;
        let piece = Piece { tap, at: next - first, first: base + row, rows: taken };
        next += taken;
        Some(piece)
    })
}

/// The taps of a drafter on the last device of a layer split, as a device sees them.
#[derive(Debug)]
pub(super) struct Taps<B: Gpu> {
    /// The drafter's taps (numbers in its list of target layers) that each device before the
    /// drafter's gives, in their order (`Placement::taps_before`).
    before: Vec<Vec<usize>>,
    /// The model's layers the drafter reads, by tap.
    layers: Vec<usize>,
    /// The taps of a step of few rows on a device that gives some, until they go: tap after
    /// tap, each the step's rows.
    held: Option<B::DeviceBuffer>,
}

impl<B: Gpu> Taps<B> {
    /// The taps of the drafter of `opts` for device `index` of `placement`, whose rows have `d`
    /// values: `None` where no device before the drafter's gives any.
    pub(super) fn open(
        placement: &Placement,
        opts: &Options,
        index: usize,
        d: u32,
        device: &B::Device,
        ledger: &mut Ledger,
    ) -> Result<Option<Self>, ModelError> {
        let before = taps_of(placement, opts);
        if before.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let bytes = held_tap_bytes(before.get(index).map_or(0, Vec::len), d);
        let held = if bytes > 0 {
            ledger.reserve("dflash drafter: the rows of its taps, before they go", bytes)?;
            Some(B::DeviceBuffer::new(device, bytes)?)
        } else {
            None
        };
        let layers = (opts.dflash.iter())
            .flat_map(|file| file.config.target_layers.iter().map(|l| *l as usize))
            .collect();
        Ok(Some(Self { before, layers, held }))
    }

    /// The taps device `index` gives.
    fn own(&self, index: usize) -> &[usize] {
        self.before.get(index).map_or(&[], Vec::as_slice)
    }

    /// The place of the tap of model layer `layer` among those device `index` gives.
    fn place(&self, index: usize, layer: usize) -> Option<usize> {
        self.own(index).iter().position(|tap| self.layers[*tap] == layer)
    }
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
            && let Some(held) = &taps.held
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
        let held = taps.held.as_ref().ok_or_else(|| invalid("no room for the drafter's taps"))?;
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
        let before: Vec<Vec<usize>> = taps.before[..self.index.min(taps.before.len())].to_vec();
        let (rows, d) = (env.dims.n_rows, self.d);
        for given in before.iter().filter(|given| !given.is_empty()) {
            for run in runs(given, rows) {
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
        self.taps.as_ref().map_or(0, |taps| taps.layers[tap])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step of 128 rows in groups of 24 and a last one of 8, a step of few rows and steps of
    /// one group: every row of every tap reaches the drafter once, at its row of the step,
    /// whichever way the group's rows go and wherever a parcel ends.
    #[test]
    fn every_row_of_a_tap_arrives_at_its_row_of_the_step() {
        // The drafter's taps the device before gives, by their numbers.
        let given = [1usize, 2, 4];
        for (step, group, per) in [(128u32, 24u32, 24u32), (128, 16, 16), (16, 16, 5), (40, 40, 24)]
        {
            let mut arrived = Vec::new();
            for (base, rows) in parcels(step, group) {
                for run in runs(&given, rows) {
                    // What the sender puts in the run: the rows of its taps, tap after tap.
                    let sent: Vec<(usize, u32)> = run
                        .iter()
                        .flat_map(|tap| (0..rows).map(move |row| (*tap, base + row)))
                        .collect();
                    for (first, n) in parcels(sent.len() as u32, per) {
                        assert!(n <= per);
                        let parcel = &sent[first as usize..(first + n) as usize];
                        for piece in pieces(rows, first, n, base) {
                            for i in 0..piece.rows {
                                let taken = (run[piece.tap], piece.first + i);
                                assert_eq!(parcel[(piece.at + i) as usize], taken);
                                arrived.push(taken);
                            }
                        }
                    }
                }
            }
            arrived.sort_unstable();
            let all: Vec<(usize, u32)> =
                given.iter().flat_map(|tap| (0..step).map(move |row| (*tap, row))).collect();
            assert_eq!(arrived, all, "a step of {step} rows in groups of {group}");
        }
        // The taps of a wide group go one by one, those of a narrow one together.
        assert_eq!(runs(&given, GRAPH_ROWS + 1).count(), 3);
        assert_eq!(runs(&given, GRAPH_ROWS).count(), 1);
    }
}
