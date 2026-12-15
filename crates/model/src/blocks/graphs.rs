//! Pieces of a step launched as CUDA graphs.
//!
//! A device runs the kernels of a graph with less time between them than the same kernels
//! launched one by one on a stream: 0.95 to 1.27 us less a kernel on the RTX 3060 and 0.52
//! to 0.65 on the RTX 4070, where a decode step of the 27B has about 1 300 kernels on a device
//! (`docs/dev/experiments/kernel-profile.md`, "Lever 6"). The arguments of a step's kernels
//! change from step to step (positions, the tokens of the exchanges' flags), so a piece is
//! recorded again at every step and the instance kept for its key takes the new arguments
//! ([`ares_cuda::GraphExec::update`]), the way of llama.cpp (`ggml/src/ggml-cuda/ggml-cuda.cu`,
//! `ggml_cuda_graph_update_executable`, at d92ea9b); only a piece whose shape the instances of
//! its key do not have is instantiated. Recording launches nothing, so a step is recorded in
//! pieces: the device starts on the first piece while the host records the next.
//!
//! What a piece enqueues must be kernels and copies on the step's stream: an event that the
//! host or another stream waits for is recorded with [`ares_cuda::Event::record_in_graph`],
//! the work of other streams is enqueued behind the launch, and nothing in it waits for the
//! device.

use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Range;

use ares_cuda::{GraphExec, Stream};
use ares_runtime::{GraphCounts, ModelError};

/// The instances a key keeps. An instance takes the arguments, the grids and even the kernels
/// of another recording of its piece as long as the nodes are as many and ordered alike, so a
/// key is a piece, not a piece and a row count: an instance takes about 7 KiB of the device's
/// memory a kernel (`docs/dev/experiments/kernel-profile.md`, "Lever 6"), and the 27B's
/// steps of 1 to 16 rows, windows and certain rows, would keep 200 MiB on each card in
/// instances by rows. A piece has a few shapes (a window that crosses the edge of a tile
/// converts it, a step of more than eight rows launches twice), each finds its instance.
const PER_KEY: usize = 4;

/// The pieces' instances by key, and what they did.
#[derive(Debug)]
pub(crate) struct StepGraphs<K> {
    execs: HashMap<K, Vec<GraphExec>>,
    pub(crate) counts: GraphCounts,
    /// An instance could not be made even with every other instance gone: the part's steps
    /// launch kernel by kernel from then on.
    pub(crate) failed: bool,
}

impl<K> Default for StepGraphs<K> {
    fn default() -> Self {
        Self { execs: HashMap::new(), counts: GraphCounts::default(), failed: false }
    }
}

impl<K: Hash + Eq + Copy> StepGraphs<K> {
    /// Records what `body` enqueues on `stream` and launches it there as one graph. An error
    /// of `body` ends the recording first; what it had enqueued does not run. `before_instance`
    /// runs before an instance is made: a pipeline whose kernels may wait for the host lets the
    /// device run empty there (`mixture/part/graphs.rs`).
    pub(crate) fn run<T>(
        &mut self,
        stream: &Stream,
        key: K,
        target: &mut T,
        body: impl FnOnce(&mut T) -> Result<(), ModelError>,
        before_instance: impl FnOnce() -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        stream.begin_capture()?;
        let enqueued = body(target);
        let graph = stream.end_capture();
        enqueued?;
        let graph = graph?;
        let execs = self.execs.entry(key).or_default();
        let mut found = None;
        for (at, exec) in execs.iter().enumerate() {
            if exec.update(&graph)? {
                found = Some(at);
                break;
            }
        }
        let at = match found {
            Some(at) => at,
            None => {
                if execs.len() == PER_KEY {
                    execs.pop();
                }
                before_instance()?;
                let exec = match graph.instantiate() {
                    Ok(exec) => exec,
                    // An instance takes memory of the driver's own, outside the plan's
                    // buffers. The instances of the other pieces give theirs back first;
                    // when that is not enough, the step ends with the error and the part
                    // launches kernel by kernel from then on (`StepGraphs::failed`): the
                    // recorded piece cannot be enqueued again, as the exchanges' tokens of
                    // the tensor split have moved on with its recording.
                    Err(_) => {
                        self.counts.failed += 1;
                        self.execs.clear();
                        match graph.instantiate() {
                            Ok(exec) => exec,
                            Err(e) => {
                                self.failed = true;
                                return Err(e.into());
                            }
                        }
                    }
                };
                let execs = self.execs.entry(key).or_default();
                execs.push(exec);
                self.counts.instantiated += 1;
                execs.len() - 1
            }
        };
        let execs = self.execs.entry(key).or_default();
        // The instance that served goes first: the next step most likely has its shape.
        execs[..=at].rotate_right(1);
        execs[0].launch(stream)?;
        self.counts.pieces += 1;
        Ok(())
    }
}

/// The pieces a step of `blocks` blocks is recorded in: 1, 2, 4 and then 8 blocks, so that
/// the device starts after one block's recording and the host stays ahead of it.
pub(crate) fn pieces(blocks: usize) -> Vec<Range<usize>> {
    let mut pieces = Vec::new();
    let (mut at, mut size) = (0, 1);
    while at < blocks {
        let end = (at + size).min(blocks);
        pieces.push(at..end);
        at = end;
        size = (size * 2).min(8);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pieces_cover_the_blocks_once_and_grow() {
        assert_eq!(pieces(0), Vec::<Range<usize>>::new());
        assert_eq!(pieces(1), vec![0..1]);
        assert_eq!(pieces(5), [0..1, 1..3, 3..5]);
        let all = pieces(64);
        assert_eq!(all[..4], [0..1, 1..3, 3..7, 7..15]);
        assert!(all.windows(2).all(|w| w[0].end == w[1].start));
        assert_eq!(all.last().map(|r| r.end), Some(64));
        assert!(all.iter().all(|r| r.len() <= 8));
    }
}
