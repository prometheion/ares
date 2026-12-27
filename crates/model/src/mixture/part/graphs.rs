//! A decode step's layers as CUDA graphs (#219).
//!
//! A step of few rows launches about 30 kernels a layer, 1 000 to 1 300 on a device, and a
//! device runs the kernels of a graph with less time between them than the same kernels
//! launched one by one (`docs/dev/experiments/kernel-profile.md`, "Lever 6"). The layers are
//! recorded in pieces between the host's waits ([`Part::layer_pieces`]: none crosses the
//! layer whose n-gram rows the host waits for) and each piece is launched as one graph, as the
//! dense pipeline's blocks are (`blocks/graphs.rs`): recorded at every step, an instance of
//! its key brought up to date from the recording.
//!
//! What a mixture adds:
//! - **Instances are made only where no kernel waits for the host.** A layer's experts may
//!   wait on the device for a miss the host brings, and a new instance waits for the kernels
//!   the device runs (`kernel-profile.md`, "Flash-Next's layers as graphs: not taken"): the
//!   host would wait for ever. A piece that no instance takes first lets the device run empty
//!   while the host serves the store ([`Flow::enqueue_piece`](super::super::flow::Flow)), and is
//!   instantiated then. Updates never wait. The conductor's warm-up makes the instances of the
//!   decode and window shapes before the first request.
//! - **The host's share of a layer follows the launch.** The router's event is recorded in
//!   the graph; the copies of the route record and rows to the host and the predictions of
//!   the next layers' experts are enqueued on their streams behind the piece's launch
//!   ([`Part::after_router`]), and the store sees a layer only once they are.

use std::ops::Range;

use super::{DevicePtr, ModelError, Part, Role, StepEnv, invalid};
use crate::mixture::backend::prelude::*;

/// What [`Part::after_router`] enqueues for a layer: the route record and rows to copy to the
/// host, and the predictions behind the router.
#[derive(Clone, Copy, Debug)]
pub(super) struct Behind {
    /// The layer's number among the part's layers with experts.
    pub(super) moe: usize,
    pub(super) record: DevicePtr,
    pub(super) record_bytes: usize,
    /// The rows the router read, and those the experts read.
    pub(super) rows_at: DevicePtr,
    pub(super) input: DevicePtr,
    pub(super) rows: u32,
    pub(super) token: u32,
}

impl<B: MixtureGpu> Part<B> {
    /// Whether the layers of a step of `rows` rows run as recorded pieces: on CUDA, for a step
    /// that is not wide and not a pass, on a part that holds whole layers (one device, or a
    /// split by layers) and keeps no profile (whose marks the host reads). A piece with a layer
    /// that the step is split at ([`Part::splits_at_experts`]) is launched all the same
    /// ([`Flow::enqueue_piece`](super::super::flow::Flow)).
    pub(in crate::mixture) fn records_layers(&self, stream: &B::Stream, rows: u32) -> bool {
        self.use_graphs
            && !self.graphs.failed
            && B::cuda_stream(stream).is_some()
            && self.marks.is_none()
            && !Self::is_wide(rows)
            && self.role == Role::Whole
            && self.peers.is_empty()
            && self.pass_record().is_none()
    }

    /// The pieces the layers are recorded in: 1, 2, 4 and then 8 layers, so that the device
    /// starts after one layer's recording and the host stays ahead of it; a piece begins at the
    /// layer whose n-gram rows the host waits for.
    pub(in crate::mixture) fn layer_pieces(&self) -> Vec<Range<usize>> {
        let n = self.n_layers();
        match self.ngram_layer().filter(|&at| at > 0 && at < n) {
            Some(at) => {
                let mut pieces = crate::blocks::graphs::pieces(at);
                pieces.extend(
                    crate::blocks::graphs::pieces(n - at)
                        .into_iter()
                        .map(|r| r.start + at..r.end + at),
                );
                pieces
            }
            None => crate::blocks::graphs::pieces(n),
        }
    }

    /// Enqueues layers `layers` as one piece recorded and launched as a CUDA graph, then what
    /// follows each layer's router on the other streams. `idle` lets the device run empty; it
    /// is called before an instance is made.
    pub(in crate::mixture) fn enqueue_piece(
        &mut self,
        env: &StepEnv<'_, B>,
        layers: Range<usize>,
        idle: impl FnOnce() -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let stream = B::cuda_stream(env.stream)
            .ok_or_else(|| invalid("a piece of layers recorded on a stream that is not CUDA's"))?;
        let mut graphs = std::mem::take(&mut self.graphs);
        self.behind.clear();
        self.recording = true;
        let result = graphs.run(
            stream,
            layers.start,
            self,
            |part| layers.clone().try_for_each(|i| part.enqueue_layer(env, i)),
            idle,
        );
        self.recording = false;
        self.graphs = graphs;
        result?;
        for behind in std::mem::take(&mut self.behind) {
            self.after_router(behind)?;
        }
        Ok(())
    }

    /// What follows the router of a decode layer outside the step's stream: the predictions
    /// of the next layers' experts, and the copies of its route record and rows to the host,
    /// behind the router's event. Inside a recording it waits for the piece's launch.
    pub(super) fn after_router(&mut self, b: Behind) -> Result<(), ModelError> {
        if self.recording {
            self.behind.push(b);
            return Ok(());
        }
        if self.role != Role::Worker {
            self.enqueue_prediction(b.moe, b.rows_at, b.rows, b.token)?;
        }
        self.side.wait_event(&self.routed[b.moe])?;
        // SAFETY: the record and the rows are this part's buffers of layer `b.moe`, written
        // by its router before the event and not again before the next step; the board's
        // places hold a record and the rows of a decode step.
        unsafe {
            self.side.copy_to_host(self.board.record_dst(b.moe), b.record, b.record_bytes)?;
            // The rows as the kernels read them, behind the record: what the CPU needs if it
            // computes an expert the layer misses.
            self.side.copy_to_host(self.board.rows_dst(b.moe), b.input, rows_bytes(self, b))?;
        }
        self.board.copies_enqueued(b.moe, &self.side)
    }

    /// How the part ran pieces of its steps as CUDA graphs so far.
    pub fn graph_counts(&self) -> ares_runtime::GraphCounts {
        self.graphs.counts
    }

    /// Whether decode steps run their layers as CUDA graphs where the part can record them: on
    /// unless a test or a measurement compares them with the launches.
    pub fn set_graphs(&mut self, on: bool) {
        self.use_graphs = on;
    }
}

fn rows_bytes<B: MixtureGpu>(part: &Part<B>, b: Behind) -> usize {
    super::cpu_act_bytes(part.width as usize, b.rows as usize)
}
