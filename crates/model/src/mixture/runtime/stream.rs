//! Whether a pass streams a layer's experts (#304), from what the device measured.
//!
//! A pass of many rows picks nearly every expert of a layer, so the experts the RAM tier holds
//! and VRAM does not can cross the link ahead of the layer's record, while the layer before
//! computes (`ExpertStore::transit_stream`). That pays where the link brings them in the time
//! the layer before takes: then the pass runs at the device's pace. Where it does not (few
//! rows, a slow link, many experts outside VRAM), the link would set the pace for experts the
//! rows may not even pick, and the layer's record decides instead, with the CPU's share.
//!
//! The link's side is the time of an upload as the store timed them. The layer's side is
//! measured in the pass itself: the device time of a layer's micro-batches (everything up to
//! the router and the shared expert) per row, and of its first round of experts (those with a
//! VRAM slot, which waits for no upload) per (expert, row) pair, each timed between events on
//! the pass's stream. The first layer a process times has nothing to go by and does not
//! stream; every layer after it decides for the next one by the pass's rows.

use std::sync::Arc;

use ares_runtime::ModelError;

use super::super::invalid;
use crate::mixture::backend::prelude::*;
use ares_gpu::Cuda;

/// What a layer of a pass computes, as timed on the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LayerRate {
    /// Seconds a row of the layer's micro-batches takes.
    pub row: f64,
    /// Seconds an (expert, row) pair of the layer's experts takes.
    pub pair: f64,
}

impl LayerRate {
    /// Seconds a layer of `rows` rows takes, each row picking `top_k` experts.
    pub fn layer(&self, rows: u32, top_k: u32) -> f64 {
        f64::from(rows) * (self.row + f64::from(top_k) * self.pair)
    }

    /// `self` moved a quarter of the way to `next`: a layer's time moves with the context the
    /// rows attend to, and one timing is noisy.
    fn toward(self, next: LayerRate) -> LayerRate {
        LayerRate {
            row: self.row + (next.row - self.row) / 4.0,
            pair: self.pair + (next.pair - self.pair) / 4.0,
        }
    }
}

/// Whether a layer whose `missing` experts (held by the RAM tier, not by VRAM) take `upload`
/// seconds each on the link streams in a pass of `rows` rows (`top_k` picks a row): when the
/// link brings them in the time a layer of the pass computes, as `rate` says. Without a rate
/// or an upload time, nothing streams.
pub(super) fn streams(
    rate: Option<LayerRate>,
    upload: Option<f64>,
    missing: u32,
    rows: u32,
    top_k: u32,
) -> bool {
    match (rate, upload) {
        (Some(rate), Some(upload)) => f64::from(missing) * upload <= rate.layer(rows, top_k),
        _ => false,
    }
}

/// The events that time one layer of a pass at a time, and the rate they measured.
pub(super) struct PassClock<B: MixtureGpu = Cuda> {
    /// Before the layer's first micro-batch, after its last, and after its first round of
    /// experts.
    start: B::Event,
    routed: B::Event,
    first: Arc<B::Event>,
    /// The layer being timed: its rows, whether its first round is enqueued, and that round's
    /// pairs once its record has come.
    timing: Option<(u32, bool, Option<u64>)>,
    rate: Option<LayerRate>,
}

impl<B: MixtureGpu> PassClock<B> {
    pub(super) fn new(device: &B::Device) -> Result<Self, ModelError> {
        let timed = || B::Event::timed(device).map_err(|e| invalid(e.to_string()));
        let first = Arc::new(timed()?);
        Ok(Self { start: timed()?, routed: timed()?, first, timing: None, rate: None })
    }

    /// The rate measured so far.
    pub(super) fn rate(&self) -> Option<LayerRate> {
        self.rate
    }

    /// A layer of `rows` rows begins on `stream`, before its first micro-batch: it is timed
    /// unless the layer timed before has not run yet. (One whose record never came is let
    /// go.)
    pub(super) fn begin(&mut self, stream: &B::Stream, rows: u32) -> Result<(), ModelError> {
        self.read()?;
        if matches!(self.timing, Some((_, true, Some(_)))) {
            return Ok(());
        }
        self.start.record(stream).map_err(|e| invalid(e.to_string()))?;
        self.timing = Some((rows, false, None));
        Ok(())
    }

    /// The layer's micro-batches are enqueued.
    pub(super) fn routed(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        if matches!(self.timing, Some((_, false, None))) {
            self.routed.record(stream).map_err(|e| invalid(e.to_string()))?;
        }
        Ok(())
    }

    /// The event to record behind the layer's first round of experts, when the layer is
    /// timed.
    pub(super) fn first_round(&mut self) -> Option<Arc<B::Event>> {
        let Some((rows, false, None)) = self.timing else { return None };
        self.timing = Some((rows, true, None));
        Some(Arc::clone(&self.first))
    }

    /// The layer's record has come: its first round computed `pairs` pairs.
    pub(super) fn first_pairs(&mut self, pairs: u64) {
        if let Some((rows, true, None)) = self.timing {
            self.timing = Some((rows, true, Some(pairs)));
        }
    }

    /// A layer paused between its micro-batches: it is not timed.
    pub(super) fn drop_layer(&mut self) {
        if matches!(self.timing, Some((_, false, None))) {
            self.timing = None;
        }
    }

    /// Takes the timing of the layer timed last into the rate once the device has run it.
    pub(super) fn read(&mut self) -> Result<(), ModelError> {
        let Some((rows, true, Some(pairs))) = self.timing else { return Ok(()) };
        if !self.first.is_done().map_err(|e| invalid(e.to_string()))? {
            return Ok(());
        }
        self.timing = None;
        let ms = |to: &B::Event, from: &B::Event| {
            to.elapsed_ms_since(from).map(|ms| f64::from(ms) / 1e3)
        };
        let dense = ms(&self.routed, &self.start).map_err(|e| invalid(e.to_string()))?;
        let experts = ms(&*self.first, &self.routed).map_err(|e| invalid(e.to_string()))?;
        // A round of few pairs says little of a pair's time.
        if rows == 0 || pairs < 256 {
            return Ok(());
        }
        let next = LayerRate { row: dense / f64::from(rows), pair: experts / pairs as f64 };
        self.rate = Some(self.rate.map_or(next, |rate| rate.toward(next)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer streams when the link brings its experts outside VRAM in the time a layer of
    /// the pass's rows computes, and not before anything was measured.
    #[test]
    fn a_layer_streams_when_the_link_keeps_up_with_the_rows() {
        // 20 us a row up to the router, 1 us a pair, eight picks a row: 28 us a row.
        let rate = LayerRate { row: 20e-6, pair: 1e-6 };
        assert!((rate.layer(1000, 8) - 0.028).abs() < 1e-12);
        // 170 experts at 80 us: 13.6 ms of link, which 486 rows cover.
        assert!(!streams(Some(rate), Some(80e-6), 170, 485, 8));
        assert!(streams(Some(rate), Some(80e-6), 170, 486, 8));
        assert!(streams(Some(rate), Some(80e-6), 0, 1, 8));
        assert!(!streams(None, Some(80e-6), 170, 32768, 8));
        assert!(!streams(Some(rate), None, 170, 32768, 8));
    }

    /// A timing moves the rate a quarter of the way.
    #[test]
    fn the_rate_follows_its_timings_by_a_quarter() {
        let rate = LayerRate { row: 4.0, pair: 8.0 }.toward(LayerRate { row: 8.0, pair: 0.0 });
        assert_eq!(rate, LayerRate { row: 5.0, pair: 6.0 });
    }
}
