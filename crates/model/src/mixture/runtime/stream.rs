//! The stream of a pass on a part (#304): the experts of the next layer that VRAM lacks go up
//! while the layer before computes, ahead of the router that picks them.
//!
//! A pass of a thousand rows and more picks nearly every expert of a layer, so the experts VRAM
//! lacks are known before the router has run: all of them. Where the link brings them in less
//! time than a layer of the pass's rows takes, the pass streams. Its loan holds two halves of
//! a whole layer's experts (`part/pass.rs`, laid out with the pass's rows: the loan takes
//! slots of every layer, so a layer lacks more while the pass runs than before it); a layer's
//! experts go into one half while the layer before reads the other. In the order of the
//! device:
//!
//! - At the start of a layer `L` (its micro-batches not yet enqueued), the experts of layer
//!   `L + 1` go up into the other half, behind the kernels of layer `L - 1` that read it last
//!   (`Slots::uploads_wait`), the hottest first (`ExpertStore::stream_layer`), with an event
//!   behind them (`Slots::record_uploads`).
//! - Before layer `L`'s first round of experts, the device waits for that event of its half,
//!   and the round's table names the streamed experts where they lie (`Misses::begin_pass`).
//!   What neither VRAM nor the stream holds (an expert only in the file, one RAM did not
//!   hold, one beyond the half) comes through transit after the record as before; the CPU
//!   takes no part (`Part::cpu_takes_part`), and the layer guesses none of what is streamed.
//! - After the layer's rounds, an event behind them frees the half for layer `L + 2`.
//!
//! The first layer of a pass streams its own and the next layer's at the pass's start, the
//! last streams nothing ahead. A pass handed over in groups streams every layer of every group
//! in the order it runs them. A paused pass keeps its loan, so what is streamed stays valid. Its
//! step ends behind its kernels, not behind the uploads of the next layers: a pass given up while
//! paused leaves them on their way into the loan, and the pass that takes the loan over waits
//! until the store has seen them land (`ExpertStore::streaming`), since its rows may lie where
//! the halves lay.
//!
//! Whether a pass streams is decided when it takes its loan, per device, from what this machine
//! measured: the experts a layer of the part lacks in VRAM, with its share of what the pass's
//! loan takes, times what an expert takes over the link by the device's clock (the load's probe,
//! `near::link_price`, until the device has timed the uploads of a stream, between an event
//! before them and one behind them; `ExpertStore::link_per_byte`), against a layer's measured
//! time per row of the part's passes (the stage costs, `hand_over.rs`) times the pass's rows.
//! Until both are measured (the first pass), a pass routes its experts as before. The store's
//! upload times of its cost model are the host's, from one poll to the next: on one load they
//! ranged from 0 to 5 ms for an expert the link brings in about 45 us, and a choice on them was
//! close to random.
//!
//! What the link carries of a layer counts every expert VRAM lacks: those the stream brings and
//! those transit brings after the record (in no tier, beyond the half). Both go up on the
//! store's one upload stream, in order: a layer's own transit uploads queue behind what is left
//! of the next layer's stream when its record arrives. A layer whose link takes no longer than
//! its compute has its stream done by then or soon after; the same transit uploads of a pass
//! that routes queue behind that layer's own misses from RAM instead.

use ares_runtime::ModelError;
use ares_runtime::expert_store::StreamHalf;

use super::super::feed::Feed;
use super::super::flow::{Flow, Routing};
use super::super::invalid;
use super::super::options::Streams;
use super::pass::PassKey;
use crate::mixture::backend::prelude::*;

/// Whether a pass streams on a part, and why, for the log.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct StreamChoice {
    pub streams: bool,
    /// What the choice rests on, in words.
    pub why: String,
}

/// The choice for a pass of `rows` rows whose part lacks `lacking` experts a layer in VRAM (of
/// them a half takes `slots`), the link bringing one in `upload` seconds and a layer taking
/// `per_row` nanoseconds a row of the pass, each `None` before it was measured: it streams
/// where the link brings every expert a layer lacks in no more time than a layer computes,
/// those a half takes and those beyond it, which transit brings over the same link behind them.
pub(super) fn choose(
    rows: u32,
    lacking: f64,
    slots: u32,
    upload: Option<f64>,
    per_row: Option<f64>,
) -> StreamChoice {
    let streamed = lacking.min(f64::from(slots));
    let (Some(upload), Some(per_row)) = (upload, per_row) else {
        let what = match (upload, per_row) {
            (None, None) => "the link and a layer's compute",
            (None, _) => "the link",
            _ => "a layer's compute",
        };
        return StreamChoice {
            streams: false,
            why: format!("routes its experts: {what} not measured yet"),
        };
    };
    if streamed < 1.0 {
        return StreamChoice { streams: false, why: "VRAM lacks no expert".to_owned() };
    }
    let link = lacking * upload;
    let compute = f64::from(rows) * per_row * 1e-9;
    let streams = link <= compute;
    StreamChoice {
        streams,
        why: format!(
            "{}: the {lacking:.0} experts a layer VRAM lacks ({streamed:.0} of them streamed) \
             take the link {:.1} ms ({:.0} us an expert), a layer of its rows computes {:.1} ms \
             ({per_row:.0} ns a row)",
            if streams {
                "streams its experts ahead of their routers"
            } else {
                "routes its experts"
            },
            link * 1e3,
            upload * 1e6,
            compute * 1e3,
        ),
    }
}

impl<B: MixtureGpu> Flow<B> {
    /// Whether the pass `key` streams on each device, decided from what the store and the
    /// passes before measured ([`choose`]) and logged. A device the store plans no stream for,
    /// or whose part's passes do not stream (`PassSizes::with_stream`), does not. `far_slots`
    /// are those of the copy of the far K and V the pass's loan holds.
    pub(super) fn choose_streams(
        &self,
        feed: &Feed<B>,
        key: &PassKey,
        far_slots: u32,
    ) -> Vec<bool> {
        let costs = self.pass_stage.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut streams = Vec::with_capacity(self.pass_sizes.len());
        for (device, sizes) in self.pass_sizes.iter().enumerate() {
            let Some((slots, stride)) = feed.store.stream_plan(device) else {
                streams.push(false);
                continue;
            };
            if sizes.stream_half() == 0 {
                streams.push(false);
                continue;
            }
            let layers = feed.computed_layers(device);
            let n = layers.len().max(1) as f64;
            let lacking = layers.map(|layer| feed.lacking(device, layer) as f64).sum::<f64>() / n;
            // The pass's loan takes slots of every layer of the device, each in proportion to
            // what it holds above the floor: while the pass runs, a layer lacks its share more
            // (with VRAM for every expert at the load, a split by layers lacked 55 in a pass).
            let own = self.own_rows;
            let lendable = feed.store.lendable_pieces(device);
            let lent = super::pass::pass_held(sizes, &lendable, own, own, key.rows, far_slots)
                .map_or(0, |held| held.iter().sum::<u64>());
            let lacking = lacking + lent as f64 / stride as f64 / n;
            // The link as the device's clock has it, the load's probe until a stream was timed:
            // the cost model's upload times are the host's, from one poll to the next.
            let upload = feed.store.link_per_byte(device).map(|per_byte| per_byte * stride as f64);
            let per_row = costs.get(device).and_then(|cost| cost.own_per_row());
            let choice = match self.streams {
                Streams::Measured => choose(key.rows, lacking, slots, upload, per_row),
                Streams::Always => {
                    StreamChoice { streams: true, why: "streams: so it was asked".to_owned() }
                }
                Streams::Never => {
                    StreamChoice { streams: false, why: "routes: so it was asked".to_owned() }
                }
            };
            if let Some(log) = &self.log {
                log(&format!("a pass of {} rows on device {device} {}", key.rows, choice.why));
            }
            streams.push(choice.streams);
        }
        streams
    }
}

/// The stream of a pass on a part: its two halves, what each holds and the events that order
/// the device's work around them.
pub(super) struct PassStream<B: MixtureGpu> {
    halves: [StreamHalf; 2],
    /// Per half: the event behind the last kernels that read it, once any did.
    read: [B::Event; 2],
    read_once: [bool; 2],
    /// Per half: the events before and behind its uploads (timed), and the bytes of the uploads
    /// between them that are not timed yet (0: none).
    began: [B::Event; 2],
    arrived: [B::Event; 2],
    untimed: [u64; 2],
    /// Per half: the visit whose experts it holds, and their addresses by expert (0: not
    /// streamed). A visit is a layer of a group, `group * layers + layer`.
    holds: [Option<(usize, Vec<u64>)>; 2],
    /// The next visit to stream.
    next: usize,
}

impl<B: MixtureGpu> PassStream<B> {
    /// The stream of a pass on `device` into `halves`.
    pub(super) fn new(device: &B::Device, halves: [StreamHalf; 2]) -> Result<Self, ModelError> {
        Ok(Self {
            halves,
            read: [B::Event::new(device)?, B::Event::new(device)?],
            read_once: [false; 2],
            began: [B::Event::timed(device)?, B::Event::timed(device)?],
            arrived: [B::Event::timed(device)?, B::Event::timed(device)?],
            untimed: [0; 2],
            holds: [None, None],
            next: 0,
        })
    }

    /// Streams every visit up to `upto` that is not streamed yet, of `visits`: visit `v` into
    /// half `v % 2`, behind the kernels that read the half last. `model_layer(v)` is the
    /// model's layer of a visit, whose experts `routing` says part `index` computes.
    pub(super) fn stream_to(
        &mut self,
        feed: &mut Feed<B>,
        index: usize,
        upto: usize,
        visits: usize,
        model_layer: impl Fn(usize) -> usize,
        routing: &Routing,
    ) -> Result<(), ModelError> {
        while self.next <= upto && self.next < visits {
            let visit = self.next;
            let half = visit % 2;
            let layer = model_layer(visit);
            let at = feed.layout().store_layer(index, layer);
            let (device, _) = feed.store.place(at);
            let store = |e: ares_runtime::expert_store::StoreError| invalid(e.to_string());
            self.time_half(feed, device, half)?;
            if self.read_once[half] {
                feed.store.device_mut(device).uploads_wait(&self.read[half]).map_err(store)?;
            }
            // The device times the uploads from when its link begins them (behind the kernels
            // that read the half, and the uploads before) to when they have landed.
            feed.store.device_mut(device).record_uploads(&self.began[half]).map_err(store)?;
            let owned = |expert: u32| routing.owns(layer, expert);
            let placed = feed.store.stream_layer(at, &self.halves[half], &owned).map_err(store)?;
            feed.store.device_mut(device).record_uploads(&self.arrived[half]).map_err(store)?;
            self.untimed[half] = placed.len() as u64 * feed.store.stream_expert_bytes(at);
            let n = feed.layout().shapes[at].n_experts as usize;
            let base = feed.store.device(device).pool(self.halves[half].pool).0;
            let mut table = vec![0u64; n];
            for (expert, byte) in placed {
                table[expert as usize] = base.offset(byte).as_raw();
            }
            self.holds[half] = Some((visit, table));
            self.next += 1;
        }
        Ok(())
    }

    /// Takes the device's time of the uploads into `half`, where it has run them (else the
    /// sample goes: nothing waits for it), into the store's price of the link of `device`.
    fn time_half(
        &mut self,
        feed: &mut Feed<B>,
        device: usize,
        half: usize,
    ) -> Result<(), ModelError> {
        let bytes = std::mem::take(&mut self.untimed[half]);
        if bytes > 0 && self.arrived[half].is_done()? && self.began[half].is_done()? {
            let ms = self.arrived[half].elapsed_ms_since(&self.began[half])?;
            feed.store.stream_timed(device, f64::from(ms) / 1e3, bytes);
        }
        Ok(())
    }

    /// What visit `visit` streamed: the event behind its uploads and its experts' addresses by
    /// expert (0: not streamed); `None` when it streamed nothing.
    pub(super) fn of(&self, visit: usize) -> Option<(&B::Event, &[u64])> {
        let half = visit % 2;
        match &self.holds[half] {
            Some((at, table)) if *at == visit => Some((&self.arrived[half], table.as_slice())),
            _ => None,
        }
    }

    /// The kernels that read what visit `visit` streamed are enqueued on `stream`: the uploads
    /// of a later visit into its half wait for them.
    pub(super) fn read_by(&mut self, visit: usize, stream: &B::Stream) -> Result<(), ModelError> {
        let half = visit % 2;
        if self.holds[half].as_ref().is_some_and(|(at, _)| *at == visit) {
            self.read[half].record(stream)?;
            self.read_once[half] = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass streams where the link brings every expert a layer lacks in no more time than a
    /// layer of its rows computes, and routes them before both are measured or where the link is
    /// slower.
    #[test]
    fn a_pass_streams_where_the_link_keeps_up_with_a_layer() {
        // 160 experts lacking at 80 us each: 12.8 ms a layer over the link.
        let link = Some(80e-6);
        // 8 us a row: 4096 rows compute 32.8 ms a layer, 1024 rows 8.2 ms.
        let per_row = Some(8000.0);
        assert!(choose(4096, 160.0, 200, link, per_row).streams);
        assert!(!choose(1024, 160.0, 200, link, per_row).streams);
        // A half of 100 slots streams 100 of them in 8 ms, under the 8.2 ms of 1024 rows; the
        // other 60 go up through transit over the same link behind them: 12.8 ms.
        assert!(!choose(1024, 160.0, 100, link, per_row).streams);
        assert!(choose(2048, 160.0, 100, link, per_row).streams);
        for (upload, per_row) in [(None, per_row), (link, None), (None, None)] {
            let choice = choose(4096, 160.0, 200, upload, per_row);
            assert!(!choice.streams && choice.why.contains("not measured"), "{choice:?}");
        }
        assert!(!choose(4096, 0.0, 200, link, per_row).streams);
    }
}
