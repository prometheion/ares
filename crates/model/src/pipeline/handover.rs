//! What a layer split hands from one device to the next, shared by both pipelines: the
//! residual rows of a step (or of a group of its rows), and before them the taps of a DFlash
//! drafter, which is on the last device and reads the residual before target layers the
//! devices before it hold.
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
use ares_gpu::{DeviceBuffer as _, Gpu};
use ares_runtime::ModelError;

/// The most rows of a parcel of a layer split, from the step's widest rows and the rows a
/// pipeline hands over at once (0: the step's rows).
pub(crate) fn parcel_rows(max_rows: u32, handover_rows: u32) -> u32 {
    match handover_rows {
        0 => max_rows,
        per => max_rows.min(per),
    }
}

/// Of the taps of a DFlash drafter, which reads the model's layers `layers` (in their order),
/// those each device before the drafter's gives under a layer split: the numbers of the taps,
/// per device. `holds` says whether a device holds a layer.
pub(crate) fn taps_before(
    layers: &[usize],
    draft_device: usize,
    holds: impl Fn(usize, usize) -> bool,
) -> Vec<Vec<usize>> {
    (0..draft_device)
        .map(|device| (0..layers.len()).filter(|tap| holds(device, layers[*tap])).collect())
        .collect()
}

/// The most taps that go from one device to the next with a group's rows: the parcels a lane
/// takes for them.
pub(crate) fn taps_crossing(before: &[Vec<usize>]) -> u32 {
    before.iter().map(Vec::len).sum::<usize>() as u32
}

/// The VRAM the taps take on device `index` beside the residual's way: the rows held of those
/// it gives, and their parcels in the ring it receives in.
pub(crate) fn taps_bytes(
    before: &[Vec<usize>],
    index: usize,
    d: u32,
    wide: u32,
    parcel_rows: u32,
    held_rows: u32,
) -> u64 {
    let own = before.get(index).map_or(0, Vec::len);
    let ring = match index {
        0 => 0,
        _ => {
            let parcel = u64::from(parcel_rows) * u64::from(wide) * 4;
            u64::from(taps_crossing(before)) * parcel
        }
    };
    held_tap_bytes(own, held_rows, d) + ring
}

/// The bytes a device that gives `taps` taps of rows of `d` values keeps for those of a step of
/// `held_rows` rows or fewer.
pub(crate) fn held_tap_bytes(taps: usize, held_rows: u32, d: u32) -> u64 {
    taps as u64 * u64::from(held_rows) * u64::from(d) * 4
}

/// The parcels of at most `per` rows that `rows` rows go in: the first row and the rows of each.
pub(crate) fn parcels(rows: u32, per: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..rows).step_by(per as usize).map(move |first| (first, (rows - first).min(per)))
}

/// The runs the taps `given` by a device go in, for a step (or group) of `rows` rows: those of
/// few rows are one run, a wider step's a run each.
pub(crate) fn runs(given: &[usize], rows: u32, held_rows: u32) -> std::slice::Chunks<'_, usize> {
    given.chunks(if rows > held_rows { 1 } else { given.len().max(1) })
}

/// The part of a parcel that holds rows of one tap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece {
    /// The tap, by its place in the run.
    pub(crate) tap: usize,
    /// The row of the parcel the part begins at.
    pub(crate) at: u32,
    /// The step's row it begins with, and its rows.
    pub(crate) first: u32,
    pub(crate) rows: u32,
}

/// What the parcel of the `n` rows from row `first` of a run holds, tap by tap, where each tap of
/// the run has the `rows` rows of a step (or of the group that begins at the step's row `base`).
pub(crate) fn pieces(rows: u32, first: u32, n: u32, base: u32) -> impl Iterator<Item = Piece> {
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
pub(crate) struct Taps<B: Gpu> {
    /// The drafter's taps (numbers in its list of target layers) that each device before the
    /// drafter's gives, in their order (`taps_before`).
    before: Vec<Vec<usize>>,
    /// The model's layers the drafter reads, by tap.
    layers: Vec<usize>,
    /// The taps of a step of few rows on a device that gives some, until they go: tap after
    /// tap, each the step's rows.
    held: Option<B::DeviceBuffer>,
}

impl<B: Gpu> Taps<B> {
    /// The taps of a drafter for device `index` of `before`, whose rows have `d` values: `None`
    /// where no device before the drafter's gives any. A step of up to `held_rows` rows keeps
    /// its taps on a device that gives some until they go.
    pub(crate) fn open(
        before: Vec<Vec<usize>>,
        layers: Vec<usize>,
        index: usize,
        d: u32,
        held_rows: u32,
        device: &B::Device,
        ledger: &mut Ledger,
    ) -> Result<Option<Self>, ModelError> {
        if before.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let bytes = held_tap_bytes(before.get(index).map_or(0, Vec::len), held_rows, d);
        let held = if bytes > 0 {
            ledger.reserve("dflash drafter: the rows of its taps, before they go", bytes)?;
            Some(B::DeviceBuffer::new(device, bytes)?)
        } else {
            None
        };
        Ok(Some(Self { before, layers, held }))
    }

    /// The taps device `index` gives.
    pub(crate) fn own(&self, index: usize) -> &[usize] {
        self.before.get(index).map_or(&[], Vec::as_slice)
    }

    /// The place of the tap of model layer `layer` among those device `index` gives.
    pub(crate) fn place(&self, index: usize, layer: usize) -> Option<usize> {
        self.own(index).iter().position(|tap| self.layers[*tap] == layer)
    }

    /// The model's layer the drafter reads as tap `tap`.
    pub(crate) fn layer(&self, tap: usize) -> usize {
        self.layers[tap]
    }

    /// The rows held of this device's taps of a step of few rows.
    pub(crate) fn held(&self) -> Option<&B::DeviceBuffer> {
        self.held.as_ref()
    }

    /// The taps each device before the drafter's gives.
    pub(crate) fn before(&self) -> &[Vec<usize>] {
        &self.before
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::GRAPH_ROWS;

    /// A step of 128 rows in groups of 24 and a last one of 8, a step of few rows and steps of
    /// one group: every row of every tap reaches the drafter once, at its row of the step,
    /// whichever way the group's rows go and wherever a parcel ends.
    #[test]
    fn every_row_of_a_tap_arrives_at_its_row_of_the_step() {
        // The drafter's taps the device before gives, by their numbers.
        let given = [1usize, 2, 4];
        for (step, group, per) in [
            (128u32, 24u32, 24u32),
            (128, GRAPH_ROWS, GRAPH_ROWS),
            (GRAPH_ROWS, GRAPH_ROWS, 5),
            (40, 40, 24),
        ] {
            let mut arrived = Vec::new();
            for (base, rows) in parcels(step, group) {
                for run in runs(&given, rows, GRAPH_ROWS) {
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
        assert_eq!(runs(&given, GRAPH_ROWS + 1, GRAPH_ROWS).count(), 3);
        assert_eq!(runs(&given, GRAPH_ROWS, GRAPH_ROWS).count(), 1);
    }
}
