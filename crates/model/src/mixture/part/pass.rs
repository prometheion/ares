//! A prompt read layer by layer: the part's side of a pass.
//!
//! A step of more rows than the part's own scratch holds reads each expert of a layer once
//! for its rows, so the longer the step the fewer times a prompt reads the file and uploads
//! the experts. A *pass* takes that to a whole span of a prompt (tens of thousands of rows)
//! without a scratch of that many rows: the rows go through one layer in *micro-batches*
//! that the own scratch holds, each up to the layer's router (the read of the stream mixer,
//! the recurrent or attention half, the second read, the router and the shared expert),
//! then the layer's routed experts run once for all rows of the span, then the next layer.
//! The kernels are the wide steps' (`wide.rs`).
//!
//! What a row keeps from one layer to the next lies in VRAM the expert slots lend for the
//! pass, in *chunks* of whole micro-batches (the many-row kernels index their input and
//! output by row, so each buffer of a chunk is one range): the residual streams, the output
//! of the layer's mixture of experts with its inject values (which the next read writes to
//! the streams), the experts' f16 input and the router's picks, and the routed experts'
//! fixed-point sums, which every round of the layer adds to
//! and its end adds to the output (`wide.rs`, `Part::fold_experts`). The hidden values and the plan
//! of the experts being computed are shared by the chunks. About 76 KiB a row on Flash-Next (20 of them
//! the sums), against the 0.5 to 0.7 MiB of a wide step's scratch.
//! Where the K and V of the context lie partly in host memory (`blocks/far.rs`), the loan
//! also holds a copy of one layer's far slots, which every micro-batch's attention reads in
//! place of the far pool ([`Part::pass_stage`]): a row reads the cells of its own pick, so
//! reading host memory would cross the link once per row.
//!
//! While a micro-batch runs, the scratch's residual, MoE output and inject values are its
//! rows of the chunk ([`Part::at`] maps those ranges), the router writes its picks into the
//! chunk's record (`ExpertKernels::pick_rows_into`), and its experts' input is copied into
//! the chunk's. The output of a micro-batch's last half block stays pending between layers,
//! one per micro-batch. The records, the attention plans and the rows of the n-gram table go
//! to the inbox per micro-batch and layer, from a ring of page-locked buffers.
//!
//! The rounds of a layer's experts (`Part::experts_round`) run, in a pass, over every chunk, each
//! the experts of its table for the rows of every chunk, by plans the host writes from the picks
//! (`rounds.rs`).

use std::ops::Range;

use ares_core::GgmlType;
use ares_gpu::{DevicePtr, ExpertShape, PlannedRows, RowsForm, RowsPlanLayout};
use ares_runtime::ModelError;

use super::rounds::{ChunkPicks, batches};
use super::{Part, Pending, Phase, Role, StepEnv, StepPlan, invalid, wide};
use crate::mixture::backend::prelude::*;
use crate::pipeline::Shape;
use crate::pipeline::shape::StreamMix;
use ares_gpu::Cuda;

/// The most rows of a chunk: how many times a round reads its experts' weights in a long pass
/// (once per chunk).
pub const CHUNK_ROWS: u32 = 8192;

/// The most bytes of the hidden values of the pairs a launch computes: a chunk whose pairs have more
/// is computed in several (`rounds.rs`). Flash-Next's take 12.9 KiB a row, so a whole chunk's
/// fit; ten picks of 4096 values take 82.5 KiB, the pairs of 1290 rows a launch.
const LAUNCH_HIDDEN: u64 = 104 << 20;

/// How large the pieces are a pass works in. The engine runs the default; a test of a small model
/// names smaller ones, so that a short prompt has several of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPieces {
    /// The most rows of a chunk: 8192.
    pub chunk_rows: u32,
    /// The most bytes of the hidden values of a launch: 104 MiB.
    pub launch_hidden: u64,
    /// The page-locked bytes the plans of the rounds are written to in turn: 4 MiB.
    pub plan_stage: usize,
    /// The most rows of the CPU's sums that go to the device at a time: 1024.
    pub sums_rows: u32,
}

impl Default for PassPieces {
    fn default() -> Self {
        Self {
            chunk_rows: CHUNK_ROWS,
            launch_hidden: LAUNCH_HIDDEN,
            plan_stage: PLAN_STAGE,
            sums_rows: wide::SUMS_ROWS,
        }
    }
}

/// The most micro-batches of a chunk.
const CHUNK_MICRO: u32 = 16;

/// Page-locked buffers the inbox of a micro-batch is sent from, in turn: the host sends this
/// many micro-batches of a layer ahead of the device.
pub const PASS_RING: usize = 4;

/// The fewest rows of a micro-batch: more than the decode kernels take, so that every
/// micro-batch runs on the many-row kernels.
const MIN_MICRO: u32 = 2 * ares_gpu::MAX_BATCH;

/// `total` rows in `parts` near-equal pieces, the larger first.
fn split_evenly(total: u32, parts: usize) -> Vec<u32> {
    let base = total / parts as u32;
    let extra = total % parts as u32;
    (0..parts).map(|i| base + u32::from((i as u32) < extra)).collect()
}

/// A split of `total` rows into micro-batches of at most `width` rows, all wider than the
/// decode kernels, whose last holds at most `keep` rows: the last as wide as `keep` allows,
/// the rows before it near-equal. `None` when no such split exists (17 rows with a keep of
/// 16 cannot be split into two micro-batches both wider than the decode kernels).
fn split_within(total: u32, width: u32, keep: u32) -> Option<Vec<u32>> {
    let width = width.max(MIN_MICRO);
    let most = keep.min(total / 2);
    for tail in (ares_gpu::MAX_BATCH + 1..=most).rev() {
        let rest = total - tail;
        if rest == 0 {
            continue;
        }
        let parts = rest.div_ceil(width) as usize;
        if rest < parts as u32 * (ares_gpu::MAX_BATCH + 1) {
            continue;
        }
        let pieces = split_evenly(rest, parts);
        if pieces.iter().all(|n| *n > ares_gpu::MAX_BATCH && *n <= width) {
            let mut sizes = pieces;
            sizes.push(tail);
            return Some(sizes);
        }
    }
    None
}

/// The micro-batches of a pass over `rows` rows in micro-batches of up to `own` rows (the
/// scratch they run on holds that many: the parts' own, or VRAM the expert slots lend for
/// the pass): the first row and the rows of each, `own` rows each but for the last two, which
/// share what is left when the last would be narrower than [`MIN_MICRO`]. The last
/// micro-batch holds at most `keep` rows: the residual of the pass's last rows is copied to
/// the parts' own scratch for the step that follows the pass ([`Part::keep_residual`]), which
/// holds `keep` rows. `keep` is the parts' own rows, whatever its width; a last micro-batch
/// wider than it is split before the pass runs.
pub fn micro_batches(rows: u32, own: u32, keep: u32) -> Vec<(u32, u32)> {
    let own = own.max(MIN_MICRO);
    let mut sizes: Vec<u32> = vec![own; (rows / own) as usize];
    let left = rows % own;
    if left > 0 {
        sizes.push(left);
    }
    // A narrow last micro-batch shares the previous one's rows; where that pair would be
    // too narrow for the many-row kernels (only a width of 16 and one row left over), it
    // shares the previous pieces as well.
    if sizes.len() >= 2 && *sizes.last().unwrap() < MIN_MICRO {
        let last = sizes.pop().unwrap();
        let mut total = sizes.pop().unwrap() + last;
        let mut parts = 2usize;
        while total / parts as u32 <= ares_gpu::MAX_BATCH {
            match sizes.pop() {
                Some(prev) => {
                    total += prev;
                    parts += 1;
                }
                None => break,
            }
        }
        sizes.extend(split_evenly(total, parts));
    }
    // The residual of the last micro-batch is copied into the own scratch by
    // `Part::keep_residual`, which holds `keep` rows: split the last micro-batch whenever it
    // is wider than that, for every own width the parts accept.
    if let Some(both) = sizes.last().copied()
        && both > keep
    {
        let tail = keep.min(both / 2);
        let head = both - tail;
        if tail > ares_gpu::MAX_BATCH && head > ares_gpu::MAX_BATCH {
            sizes.pop();
            sizes.push(head);
            sizes.push(tail);
        } else if sizes.len() >= 2 {
            // The last piece is 17 rows with a keep of 16: no two pieces wider than the
            // decode kernels sum to 17, so share the piece before it too.
            sizes.pop();
            let prev = sizes.pop().unwrap();
            match split_within(both + prev, own, keep) {
                Some(pieces) => sizes.extend(pieces),
                None => sizes.extend([prev, head, tail]),
            }
        } else {
            sizes.pop();
            sizes.push(head);
            sizes.push(tail);
        }
    }
    sizes
        .iter()
        .scan(0, |at, rows| {
            let first = *at;
            *at += rows;
            Some((first, *rows))
        })
        .collect()
}

/// [`micro_batches`] of a pass whose rows are cut at `cuts` (rows from its first, ascending,
/// each at least [`MIN_MICRO`] rows from the next and from the ends): no micro-batch crosses a
/// cut, so the pass is at a cut in every layer between two of its micro-batches. The pass's
/// last micro-batch holds at most `keep` rows, as in [`micro_batches`].
pub fn micro_batches_at(rows: u32, own: u32, keep: u32, cuts: &[u32]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut start = 0;
    for &cut in cuts.iter().chain(std::iter::once(&rows)) {
        if cut <= start || cut > rows {
            continue;
        }
        let last = cut == rows;
        let micro = micro_batches(cut - start, own, if last { keep } else { own });
        out.extend(micro.into_iter().map(|(f, n)| (f + start, n)));
        start = cut;
    }
    out
}

/// The chunks of a pass: consecutive micro-batches of at most `cap` rows together, at least
/// one each; the range of the micro-batches of each.
pub fn chunks_of(micro: &[(u32, u32)], cap: u32) -> Vec<Range<usize>> {
    let mut chunks = Vec::new();
    let (mut start, mut rows) = (0, 0);
    for (m, (_, n)) in micro.iter().enumerate() {
        if m > start && rows + n > cap {
            chunks.push(start..m);
            (start, rows) = (m, 0);
        }
        rows += n;
    }
    if start < micro.len() {
        chunks.push(start..micro.len());
    }
    chunks
}

/// What a pass keeps of its rows on a part, by the part's role.
#[derive(Clone, Copy, Debug)]
pub struct PassSizes {
    /// Whether the part holds the residual streams (all but a worker do).
    streams: bool,
    /// Values of a row of the streams and of a stream, and a row's inject values: one a stream, or
    /// none where constants mix the streams.
    wide: u64,
    n: u64,
    hc: u64,
    shape: ExpertShape,
    /// The bytes the backend's kernels take for the hidden values of so many pairs of so many rows
    /// ([`ares_gpu::ExpertRowKernels::planned_hidden_bytes`]).
    hidden_bytes: fn(&ExpertShape, u32, u32) -> u64,
    /// The bytes of one layer's converted entry of a page beyond VRAM on the part, 0 when
    /// none is (`blocks/far.rs`): the copy of a layer's far slots takes this per slot.
    far_entry: u64,
    pieces: PassPieces,
}

/// Where the routed experts' sums of a chunk's rows lie ([`Part::pass_sums`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct ChunkSums {
    /// The chunk's first row in the span of the pass.
    pub span: u32,
    /// The chunk's first row among the running group's, and its rows.
    pub first: u32,
    pub rows: u32,
    /// The rows' fixed-point sums, their output, and the factors of their activations.
    pub sum: DevicePtr,
    pub out: DevicePtr,
    pub factors: DevicePtr,
}

/// The buffers of a chunk, in the order [`PassSizes::chunk`] gives their bytes.
const BUFFERS: usize = 6;

impl PassSizes {
    /// The sizes on a part of `role` of the model `c`.
    pub(crate) fn of<B: MixtureGpu>(c: &Shape, role: Role, pieces: PassPieces) -> Self {
        Self {
            streams: role != Role::Worker,
            wide: c.wide() as u64,
            n: c.n_embd as u64,
            hc: match c.stream_mix {
                StreamMix::LowRank { .. } => c.n_stream as u64,
                StreamMix::Fixed => 0,
            },
            shape: c.experts().shape(c.n_embd, GgmlType::IQ2_S, GgmlType::Q2_0),
            hidden_bytes: B::ExpertRowKernels::planned_hidden_bytes,
            far_entry: 0,
            pieces,
        }
    }

    /// The sizes of a part whose attention layers keep the K and V of the pages beyond VRAM
    /// in host memory, `entry` bytes per page and layer ([`crate::blocks::far::FarPool`]).
    pub(crate) fn with_far(self, entry: u64) -> Self {
        Self { far_entry: entry, ..self }
    }

    /// The bytes of the buffers of a chunk of `rows` rows: the residual streams, the output
    /// of the mixture of experts, its inject values, the experts' f16 input, the record of
    /// the picks and the routed experts' fixed-point sums
    /// (the streams and the inject values only on a part that holds the streams).
    fn chunk(&self, rows: u32) -> [u64; BUFFERS] {
        let r = u64::from(rows);
        let streams = u64::from(self.streams);
        [
            streams * r * self.wide * 4,
            r * self.n * 4,
            streams * r * self.hc * 4,
            self.shape.rows_activation_bytes(rows),
            wide::record_bytes(&self.shape, rows),
            self.shape.rows_sum_bytes(rows),
        ]
    }

    /// The most rows of a chunk of a pass in micro-batches of up to `own` rows: [`CHUNK_ROWS`],
    /// or sixteen micro-batches, where those are fewer rows.
    pub fn chunk_rows(&self, own: u32) -> u32 {
        self.pieces.chunk_rows.min(CHUNK_MICRO * own.max(1))
    }

    /// The most pairs a launch of the experts computes of a chunk of `rows` rows: all of them, or as many
    /// as [`LAUNCH_HIDDEN`] holds the hidden values of.
    fn launch_pairs(&self, rows: u32) -> u32 {
        let held = self.pieces.launch_hidden / self.shape.pairs_hidden_bytes(1).max(1);
        let least = ares_gpu::ROWS_TILES[ares_gpu::ROWS_TILES.len() - 1];
        (u64::from(rows) * u64::from(self.shape.top_k)).min(held).max(u64::from(least)) as u32
    }

    /// The bytes of the hidden values of a launch for a chunk of `rows` rows.
    fn hidden(&self, rows: u32) -> u64 {
        (self.hidden_bytes)(&self.shape, rows, self.launch_pairs(rows))
    }

    /// The bytes of a launch's plan for a chunk of `rows` rows, with the table of the experts'
    /// addresses behind it.
    fn plan(&self, rows: u32) -> u64 {
        plan_bytes(&self.shape, self.launch_pairs(rows))
    }
}

/// The bytes of the largest plan the host writes for a launch of up to `pairs` pairs, and of the table of
/// the addresses of the layer's experts behind it.
fn plan_bytes(shape: &ExpertShape, pairs: u32) -> u64 {
    // The smallest tile has the most items.
    let layout = RowsPlanLayout::new(shape.n_experts, pairs, ares_gpu::ROWS_TILES[0]);
    layout.written_bytes().next_multiple_of(16) + 8 * u64::from(shape.n_experts)
}

/// Where the buffers of a pass lie in the layout of its loan, and what each piece of the
/// loan holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassLayout {
    /// Per chunk, the offset of each of its buffers.
    chunks: Vec<[u64; BUFFERS]>,
    /// The rows of each chunk.
    rows: Vec<u32>,
    /// The hidden values and the plan of a launch, and the most pairs it has.
    hidden: u64,
    hidden_bytes: u64,
    plan: u64,
    pairs: u32,
    /// The copy of one layer's far slots: its offset and its slots.
    far_stage: Option<(u64, u32)>,
    /// The bytes each piece holds, without the pieces it does not reach.
    pub held: Vec<u64>,
}

impl PassLayout {
    /// The layout of the buffers of a pass whose chunks have `rows` rows each, in `pieces`
    /// (the bytes each piece of a loan may hold, in the order of the loan's pieces): no
    /// buffer is cut by the end of a piece, each starts at a multiple of 256 bytes. Empty
    /// `pieces`: one piece as large as it needs. `None` when the buffers do not fit. With
    /// `far_slots` on a part whose K and V lie partly in host memory, the copy of a layer's
    /// first `far_slots` far slots comes first (in the first piece, the largest pool's).
    pub fn new(sizes: &PassSizes, rows: &[u32], pieces: &[u64], far_slots: u32) -> Option<Self> {
        let stage = sizes.far_entry * u64::from(far_slots);
        let mut buffers: Vec<u64> = Vec::with_capacity(rows.len() * BUFFERS + 3);
        if stage > 0 {
            buffers.push(stage);
        }
        buffers.extend(rows.iter().flat_map(|r| sizes.chunk(*r)));
        let most = rows.iter().copied().max().unwrap_or(0);
        buffers.extend([sizes.hidden(most), sizes.plan(most)]);
        let (offsets, held) = lay_out_in(pieces, &buffers)?;
        let (far_stage, offsets) = match stage > 0 {
            true => (Some((offsets[0], far_slots)), &offsets[1..]),
            false => (None, &offsets[..]),
        };
        let chunks = offsets.as_chunks::<BUFFERS>().0.to_vec();
        let [.., hidden, plan] = *offsets else { return None };
        let pairs = sizes.launch_pairs(most);
        let hidden_bytes = sizes.hidden(most);
        let rows = rows.to_vec();
        Some(Self { chunks, rows, hidden, hidden_bytes, plan, pairs, far_stage, held })
    }

    /// Where the pieces start in the layout: piece `k` where the pieces before it end, as
    /// [`PassLayout::new`] laid them out.
    pub fn starts(pieces: &[u64]) -> Vec<u64> {
        pieces
            .iter()
            .scan(0u64, |at, bytes| {
                let start = *at;
                *at += bytes / 256 * 256;
                Some(start)
            })
            .collect()
    }

    /// The addresses of the buffers, with `address` mapping an offset of the layout to
    /// where it lies.
    pub fn place(&self, address: impl Fn(u64) -> DevicePtr) -> PassAt {
        let mut first = 0;
        let chunks = self
            .chunks
            .iter()
            .zip(&self.rows)
            .map(|(at, rows)| {
                let chunk = ChunkAt {
                    first,
                    rows: *rows,
                    r: address(at[0]),
                    out: address(at[1]),
                    inj: address(at[2]),
                    xf16: address(at[3]),
                    record: address(at[4]),
                    sum: address(at[5]),
                };
                first += rows;
                chunk
            })
            .collect();
        let far_stage = self.far_stage.map(|(at, slots)| (address(at), slots));
        PassAt {
            chunks,
            hidden: address(self.hidden),
            plan: address(self.plan),
            hidden_bytes: self.hidden_bytes,
            pairs: self.pairs,
            far_stage,
        }
    }
}

/// Lays `buffers` (their bytes) out one after the other in `pieces` (the bytes of each, in
/// order), at multiples of 256 bytes, none cut by the end of a piece. Returns each buffer's
/// offset in the layout (piece `k` starts where the ones before it end, each rounded down to
/// 256 bytes) and the bytes each piece holds (without the pieces after the last used one).
/// Empty `pieces`: one piece without an end. `None` when the buffers do not fit.
fn lay_out_in(pieces: &[u64], buffers: &[u64]) -> Option<(Vec<u64>, Vec<u64>)> {
    let starts = PassLayout::starts(pieces);
    let ends: Vec<u64> =
        starts.iter().zip(pieces).map(|(start, bytes)| start + bytes / 256 * 256).collect();
    let mut held = vec![0u64; pieces.len()];
    let mut offsets = Vec::with_capacity(buffers.len());
    let mut len = 0u64;
    for bytes in buffers {
        let bytes = (*bytes).max(16);
        let mut at = len;
        if !ends.is_empty() {
            let mut k = ends.iter().position(|end| at < *end)?;
            while at + bytes > ends[k] {
                k += 1;
                at = at.max(*ends.get(k - 1)?);
                ends.get(k)?;
            }
            held[k] = held[k].max(at + bytes - starts[k]);
        }
        offsets.push(at);
        len = (at + bytes).next_multiple_of(256);
    }
    let used = held.iter().rposition(|h| *h > 0).map_or(0, |k| k + 1);
    held.truncate(used);
    Some((offsets, held))
}

/// Where the buffers of one chunk of a pass lie on a part.
#[derive(Clone, Copy, Debug)]
pub struct ChunkAt {
    /// The first row of the span the chunk holds, and its rows.
    pub first: u32,
    pub rows: u32,
    pub r: DevicePtr,
    pub out: DevicePtr,
    pub inj: DevicePtr,
    pub xf16: DevicePtr,
    pub record: DevicePtr,
    /// The routed experts' fixed-point sums of the chunk's rows.
    pub sum: DevicePtr,
}

/// Where a pass keeps its rows on a part.
#[derive(Clone, Debug)]
pub struct PassAt {
    pub chunks: Vec<ChunkAt>,
    /// The hidden values of the experts a launch computes and the bytes there are for them, its plan, and the
    /// most pairs it has.
    pub hidden: DevicePtr,
    pub hidden_bytes: u64,
    pub plan: DevicePtr,
    pub pairs: u32,
    /// The copy of one layer's far slots, and its slots ([`Part::pass_stage`]).
    pub far_stage: Option<(DevicePtr, u32)>,
}

/// The attention plan of a micro-batch, made when the pass starts.
pub struct MicroPlan<B: MixtureGpu = Cuda>(Option<StepPlan<B>>);

impl<B: MixtureGpu> std::fmt::Debug for MicroPlan<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MicroPlan").field("attention", &self.0.is_some()).finish()
    }
}

/// A pass on a part, between its first micro-batch and its end.
pub(super) struct State<B: MixtureGpu = Cuda> {
    at: PassAt,
    /// The chunks of the group the pass runs now (by layers, the chunks handed over as one
    /// piece; all chunks otherwise).
    group: Range<usize>,
    /// The most rows of a micro-batch of the pass: what its scratch is laid out for.
    rows: u32,
    /// Per micro-batch: its chunk, its first row in the chunk and its rows.
    micro: Vec<(usize, u32, u32)>,
    /// Per micro-batch: its first row in the span (its row offset in the step record's
    /// LoRA scales).
    starts: Vec<u32>,
    /// The output of each micro-batch's last half block, which its next read writes.
    pending: Vec<Option<Pending>>,
    /// The scratch ranges that are the rows of the running micro-batch: (offset, bytes,
    /// where).
    pub(super) redirects: Vec<(u64, u64, DevicePtr)>,
    /// The micro-batch that runs, while one does.
    running: Option<usize>,
    /// Page-locked buffers the inbox is sent from, each with the event behind its copy.
    ring: Vec<(B::PinnedBuffer, DevicePtr, B::Event)>,
    ring_at: usize,
    /// The buffer of the ring the running micro-batch was sent from.
    pub(super) host: Option<usize>,
    /// The picks of each chunk's rows in the layer whose experts run, from its first round on.
    picks: Vec<ChunkPicks>,
    /// The page-locked buffer the plans are written to.
    plans: PlanStage<B>,
    /// Whether the pass runs: between [`Part::pass_open`] (or [`Part::pass_resume`]) and
    /// [`Part::pass_pause`] (or [`Part::pass_close`]); the steps that run while it is paused
    /// are steps of their own.
    active: bool,
    /// The layer (of the part) whose far slots the copy in the loan holds, and up to which
    /// slot it is up to date ([`Part::pass_stage`]).
    staged: Option<(usize, u32)>,
    /// The layer whose routers have run in front of its mixers ([`Part::pass_route`]).
    routed: Option<usize>,
}

/// The page-locked bytes the plans of a pass are written to, in turn: the plans of 8192 rows of
/// ten picks take about 1 MiB a layer, and where they do not fit the host waits for the device.
const PLAN_STAGE: usize = 4 << 20;

/// The page-locked buffer the plans of a pass's rounds go up from, mapped for the device, whose cores
/// read it: a copy on the link's copy engine would wait for the experts that are uploaded meanwhile.
pub(super) struct PlanStage<B: MixtureGpu> {
    buffer: B::PinnedBuffer,
    mapped: DevicePtr,
    used: usize,
    /// Recorded behind the last plan's launch when the buffer is full.
    read: B::Event,
}

impl<B: MixtureGpu> PlanStage<B> {
    fn new(device: &B::Device, bytes: usize) -> Result<Self, ModelError> {
        let (buffer, mapped) = B::mapped_pinned(device, bytes)?;
        Ok(Self { buffer, mapped, used: 0, read: B::Event::new(device)? })
    }

    /// Room for `bytes` that the device reads by what is enqueued on `stream` next, and its address there. The
    /// room of the plans before is given again once the device has read them, which this waits for.
    fn room(
        &mut self,
        stream: &B::Stream,
        bytes: usize,
    ) -> Result<(&mut [u8], DevicePtr), ModelError> {
        let len = self.buffer.len();
        if bytes > len {
            return Err(invalid(format!("a plan of {bytes} bytes; the pass stages {len}")));
        }
        if self.used + bytes > len {
            self.read.record(stream)?;
            self.read.synchronize()?;
            self.used = 0;
        }
        let at = self.used;
        self.used = (at + bytes).next_multiple_of(256);
        // SAFETY: the bytes lie in the buffer, and the device has read what they held.
        let room =
            unsafe { std::slice::from_raw_parts_mut(self.buffer.as_mut_ptr().add(at), bytes) };
        Ok((room, self.mapped.offset(at as u64)))
    }
}

impl<B: MixtureGpu> Part<B> {
    /// Whether the part can read prompts layer by layer: its own scratch takes steps wider
    /// than the decode kernels, so a micro-batch runs on the many-row kernels.
    pub fn takes_passes(&self) -> bool {
        self.wide_state.is_some() && self.opts.own_rows() >= MIN_MICRO
    }

    /// Takes the page-locked buffers a pass sends its inbox from, when the part is opened:
    /// a pass runs inside a step, where page-locked memory does not change
    /// (`ares_gpu::gate`).
    pub fn prepare_passes(&mut self) -> Result<(), ModelError> {
        if self.pass.is_some() || !self.pass_ring.is_empty() {
            return Ok(());
        }
        self.pass_plans = Some(PlanStage::new(&self.device, self.opts.pieces.plan_stage)?);
        // Mapped for the device: the inbox goes up by the device's cores reading it
        // (`pass_enter`).
        self.pass_ring = (0..PASS_RING)
            .map(|_| {
                let (buffer, at) = B::mapped_pinned(&self.device, self.f.inbox.host_len as usize)?;
                Ok((buffer, at, B::Event::new(&self.device)?))
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(())
    }

    /// The attention plan of a micro-batch of a pass (`env` is the micro-batch as a step of
    /// its own), on a part with attention layers.
    pub fn pass_plan(&self, env: &StepEnv<'_, B>) -> Result<MicroPlan<B>, ModelError> {
        self.check(env)?;
        Ok(MicroPlan(self.attention.is_some().then(|| self.build_plan(env)).transpose()?))
    }

    /// Starts a pass of the prompt rows `segments` (one segment; `replay` its rows that are a
    /// replay, `pools` the pools of K/V and keys) whose rows lie at `at`, in the micro-batches
    /// `micro` (first row in the span and rows each), which fill the chunks in order: the
    /// scratch is the one of the widest micro-batch (the own one, or VRAM the expert slots
    /// lend for the pass), the K/V group's entries of every cell the pass reaches are in
    /// place (as a step's are), a sequence that starts in its slot starts from zero state,
    /// and what the step before predicted from the scratch is done with it.
    pub fn pass_open(
        &mut self,
        stream: &B::Stream,
        segments: &[ares_gpu::Segment],
        replay: &[Range<u32>],
        pools: DevicePtr,
        at: PassAt,
        micro: &[(u32, u32)],
    ) -> Result<(), ModelError> {
        if !self.takes_passes() {
            return Err(invalid("the part reads no prompt layer by layer"));
        }
        let widest = micro.iter().map(|(_, rows)| *rows).max().unwrap_or(0);
        self.lay_out(stream, widest)?;
        let status = self.at(self.f.s.status);
        if let Some(kv) = &mut self.kv {
            let reaches = crate::blocks::kv::reaches(segments, replay, &[]);
            let (tables, kernels) = (self.tables.ptr(), self.attention.as_ref());
            kv.prepare(kernels, stream, &reaches, &self.entries, tables, pools, status, true)?;
        }
        if let Some(marks) = &mut self.marks {
            marks.begin();
        }
        self.mark(stream, Phase::Other)?;
        self.predictions_done(stream)?;
        self.state.clear_starting(stream, segments)?;
        let mut placed = Vec::with_capacity(micro.len());
        for &(first, rows) in micro {
            let chunk = at
                .chunks
                .iter()
                .position(|c| c.first <= first && first + rows <= c.first + c.rows)
                .ok_or_else(|| invalid(format!("no chunk holds rows {first}..+{rows}")))?;
            if rows > self.lent_rows || rows <= ares_gpu::MAX_BATCH {
                return Err(invalid(format!("a micro-batch of {rows} rows")));
            }
            placed.push((chunk, first - at.chunks[chunk].first, rows));
        }
        let (ring, plans) = match (self.pass.take(), self.pass_plans.take()) {
            (Some(old), _) => (old.ring, old.plans),
            (None, Some(plans)) => (std::mem::take(&mut self.pass_ring), plans),
            _ => return Err(invalid("a pass on a part that was not prepared for passes")),
        };
        let picks = (0..at.chunks.len()).map(|_| ChunkPicks::default()).collect();
        let group = 0..at.chunks.len();
        self.pass = Some(State {
            at,
            group,
            rows: widest,
            pending: vec![None; placed.len()],
            starts: micro.iter().map(|&(first, _)| first).collect(),
            micro: placed,
            redirects: Vec::new(),
            running: None,
            ring,
            ring_at: 0,
            host: None,
            picks,
            plans,
            active: true,
            staged: None,
            routed: None,
        });
        self.pending = None;
        self.flipped = false;
        Ok(())
    }

    /// Ends the pass: the scratch is the part's own again. The ring of buffers stays for the
    /// next pass.
    pub fn pass_close(&mut self) {
        if let Some(state) = &mut self.pass {
            state.redirects.clear();
            state.running = None;
            state.host = None;
            state.pending.fill(None);
            state.micro.clear();
            state.at.chunks.clear();
            state.group = 0..0;
            state.at.far_stage = None;
            state.active = false;
            state.staged = None;
            state.routed = None;
        }
        self.pending = None;
        self.on_loan = false;
        self.base = self.scratch.ptr();
        self.f.s = self.f.own;
    }

    /// Copies the residual streams of `rows` rows at `from` (the kept rows of a pass's last
    /// micro-batch) into the own scratch, where [`Part::residual`] finds them: what the next
    /// step's start reads of this one (the MTP block follows its rows) does not lie in the
    /// pass's loan, which may go back before. The pass's last micro-batch holds at most the
    /// own rows, whatever the width of its micro-batches.
    pub fn keep_residual(
        &mut self,
        stream: &B::Stream,
        from: DevicePtr,
        rows: u32,
    ) -> Result<DevicePtr, ModelError> {
        if let Some(pass) = &mut self.pass {
            pass.redirects.clear();
        }
        self.flipped = false;
        let to = self.scratch.ptr().offset(self.f.own.r);
        // SAFETY: the own scratch holds the residual of the most rows of a micro-batch, and
        // `from` the caller's rows.
        unsafe { stream.copy(to, from, (u64::from(rows) * u64::from(self.wide) * 4) as usize)? };
        Ok(to)
    }

    /// Gives the output of micro-batch `m`'s last half block that is still to be written
    /// (or, on a worker, sent) the exchange number `no`: a pass numbers its exchanges with
    /// the peer by its pieces, in the order they run, and the pending output of a layer
    /// crosses in the piece of the next layer that writes it.
    pub fn pass_renumber(&mut self, m: usize, no: u32) {
        if let Some(Some(Pending::Moe { exchange: Some(at), .. })) =
            self.pass.as_mut().and_then(|p| p.pending.get_mut(m))
        {
            at.no = no;
        }
    }

    /// The bytes of a sequence slot that hold the state of layer `i` of the part, which a
    /// save inside a pass copies as the pass goes past its position.
    pub fn layer_slot(&self, i: usize) -> Range<u64> {
        self.f.layer_slot.get(i).cloned().unwrap_or(0..0)
    }

    /// While a pass is paused on the part: the rows of its running group, whose mixed input the CPU
    /// may still have to read ([`Part::cpu_act`]).
    pub(super) fn paused_rows(&self) -> Option<u32> {
        let state = self.pass.as_ref().filter(|p| !p.active && !p.micro.is_empty())?;
        Some(state.at.chunks.get(state.group.clone())?.iter().map(|c| c.rows).sum())
    }

    /// Whether a pass runs on the part (it is open and not paused).
    pub fn in_pass(&self) -> bool {
        self.pass.as_ref().is_some_and(|p| p.active && !p.micro.is_empty())
    }

    /// The pass stops between two micro-batches for steps of their own, which run on the own
    /// scratch as any step does; what it keeps stays where it is.
    pub fn pass_pause(&mut self) {
        if let Some(state) = &mut self.pass {
            state.active = false;
        }
        self.pending = None;
    }

    /// The paused pass goes on: after [`Part::pass_pause`] and the steps between, the scratch
    /// is the pass's again (what its micro-batches run in: the own one, or VRAM the expert
    /// slots lend for the pass, which they keep while it has rows to read), and what the
    /// steps between predicted from it is done with it.
    pub fn pass_resume(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        let Some(rows) = self.pass.as_ref().filter(|p| !p.micro.is_empty()).map(|p| p.rows) else {
            return Err(invalid("no pass is open to go on with"));
        };
        self.lay_out(stream, rows)?;
        if let Some(marks) = &mut self.marks {
            marks.begin();
        }
        self.mark(stream, Phase::Other)?;
        self.predictions_done(stream)?;
        if let Some(state) = &mut self.pass {
            state.active = true;
        }
        self.pending = None;
        Ok(())
    }

    /// Sets the group of chunks this part runs now (`pass_round`, `pass_sums`,
    /// `pass_rows` and `pass_record_to_host` work on its chunks and rows). A new group starts
    /// the copy of the far slots from its first micro-batch again.
    pub fn pass_group(&mut self, group: Range<usize>) -> Result<(), ModelError> {
        let state = self.pass.as_mut().ok_or_else(|| invalid("no pass is open"))?;
        if group.is_empty() || group.end > state.at.chunks.len() {
            return Err(invalid(format!(
                "a group of chunks {group:?} of a pass of {}",
                state.at.chunks.len()
            )));
        }
        if state.group != group {
            state.group = group;
            state.staged = None;
            state.routed = None;
        }
        Ok(())
    }

    /// The copy of layer `i`'s K and V beyond VRAM that the running micro-batch of a pass
    /// (`env`) reads in place of the far pool, brought up to date behind its append: `None`
    /// when no pass runs, its loan keeps no copy, or the micro-batch's rows reach no far
    /// page. The first micro-batch of a layer copies every far slot its rows reach (the
    /// cached cells before the pass's and its own); each later one the slots from the first
    /// page its own rows wrote on (the last page of the one before holds cells of both) and
    /// those the copy did not hold yet. Every micro-batch runs on the same layer before the
    /// next layer begins, and the steps between two pieces of a paused pass write no cell of
    /// its sequence, so the copy holds what the far pool holds for the pass's cells.
    pub(super) fn pass_stage(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        layer: &crate::blocks::kv::Layer,
    ) -> Result<Option<DevicePtr>, ModelError> {
        let Some(state) = self.pass.as_ref().filter(|p| p.active && p.running.is_some()) else {
            return Ok(None);
        };
        let Some((to, room)) = state.at.far_stage else { return Ok(None) };
        let staged = state.staged;
        let runs = self.far_runs(env);
        let Some(reach) = runs.last().map(|run| run.end) else { return Ok(None) };
        if reach > room {
            return Err(invalid(format!(
                "a micro-batch of a pass reaches far slot {reach}; its loan copies {room}"
            )));
        }
        let from = match staged {
            Some((layer_i, upto)) if layer_i == i => self.far_written(env).min(upto),
            _ => 0,
        };
        for run in runs.into_iter().filter(|run| run.end > from) {
            self.group()?.copy_far(env.stream, layer, run.start.max(from)..run.end, to)?;
        }
        let upto = staged.filter(|(layer_i, _)| *layer_i == i).map_or(0, |(_, upto)| upto);
        if let Some(state) = &mut self.pass {
            state.staged = Some((i, reach.max(upto)));
        }
        Ok(Some(to))
    }

    /// The residual streams of micro-batch `m`'s rows: where they are once what was enqueued
    /// so far has run.
    pub fn pass_residual(&self, m: usize) -> Result<DevicePtr, ModelError> {
        let state = self.pass.as_ref().ok_or_else(|| invalid("no pass is open"))?;
        let &(chunk, row0, _) =
            state.micro.get(m).ok_or_else(|| invalid(format!("no micro-batch {m}")))?;
        Ok(state.at.chunks[chunk].r.offset(u64::from(row0) * u64::from(self.wide) * 4))
    }

    /// Micro-batch `m` of the pass (`env`: its rows as a step of their own, `plan` its
    /// attention plan) through layer `i` of the part, up to the layer's router and shared
    /// expert: its record (and before an attention layer its plan) goes to the inbox, at the
    /// model's first layer its rows start from their embeddings, and its kept rows stand in
    /// for the scratch's residual, MoE output and inject values.
    pub fn pass_layer(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        m: usize,
        plan: &mut MicroPlan<B>,
    ) -> Result<(), ModelError> {
        self.pass_enter(env, m, plan, self.first && i == 0)?;
        if self.attention.is_some() && self.f.attention.get(i).is_some_and(Option::is_some) {
            // SAFETY: the record of the micro-batch is in the inbox, the rotary table in
            // the own scratch, which holds its rows.
            unsafe { self.rotary_rows(env.stream, env.record.dims())? };
        }
        let result = self.enqueue_layer(env, i);
        self.pass_leave(env.stream, m, plan)?;
        result
    }

    /// What the next micro-batch of the pass waits for before its inbox is written: the event
    /// behind the last copy from the buffer of the ring it takes, which the device has read
    /// once the kernels before it have run. The caller waits for it where a wait gives up when
    /// another part failed (`Flow::wait_for`): those kernels may wait for the other device,
    /// which then never comes.
    pub fn pass_inbox_read(&self) -> Option<&B::Event> {
        let state = self.pass.as_ref()?;
        state.ring.get(state.ring_at).map(|(_, _, event)| event)
    }

    /// Ends micro-batch `m` after the part's last layer: writes the last layer's output to
    /// its streams, or on the part with the head computes the logits of its rows that are
    /// wanted (`env` says which); returns how many.
    pub fn pass_end(
        &mut self,
        env: &StepEnv<'_, B>,
        m: usize,
        plan: &mut MicroPlan<B>,
    ) -> Result<u32, ModelError> {
        self.pass_enter(env, m, plan, false)?;
        let result = self.end(env);
        self.pass_leave(env.stream, m, plan)?;
        result
    }

    /// Whether router and experts of the part's layer `i` read the streams in front of its mixer, and a
    /// pass can so run them for every micro-batch before any mixer ([`Part::pass_route`]): not at
    /// the layer whose rows start from their embeddings, nor where the n-gram block changes the
    /// streams first.
    pub fn routes_first(&self, i: usize) -> bool {
        self.w.layers.get(i).is_some_and(|layer| {
            let early = layer.ffn.moe().is_some_and(|moe| moe.early.is_some());
            early && layer.ngram.is_none() && !(self.first && i == 0)
        })
    }

    /// The router of layer `i` for micro-batch `m` of a pass (`env`: its rows as a step of their
    /// own), where the layer routes in front of its mixer ([`Part::routes_first`]): writes the
    /// pending output of the layer before to the rows' streams, reads them, leaves the picks in the
    /// chunk's record and the experts' input in the chunk's. The host so has the picks of all rows while the
    /// device computes the layer's mixers, which [`Part::pass_layer`] enqueues then without this.
    pub fn pass_route(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        m: usize,
    ) -> Result<(), ModelError> {
        self.check(env)?;
        let (stream, rows) = (env.stream, env.record.dims().n_rows);
        let layer = *self.w.layers.get(i).ok_or_else(|| invalid("no such layer"))?;
        let k = self.moe_of(i).ok_or_else(|| invalid("a router in a layer without experts"))?;
        let moe = layer.ffn.moe().ok_or_else(|| invalid("a layer without experts"))?;
        let early = moe.early.ok_or_else(|| invalid("a router that reads behind its mixer"))?;
        self.pass_point(rows, m)?;
        // The input of the micro-batch before may still be on its way to the host from where the read
        // below leaves this one's.
        self.await_cpu_act(stream)?;
        let (write, _) = self.take_write();
        let to = self.router_rows(k, rows, true);
        let result = match self.fixed_step(stream, write, &[(early, to)], rows) {
            Ok(()) => self.route_wide(env, k, moe),
            Err(error) => Err(error),
        };
        if let Some(state) = &mut self.pass {
            state.redirects.clear();
            state.running = None;
            state.routed = Some(i);
        }
        result
    }

    /// Whether the routers of layer `i` have run for every micro-batch of the running pass.
    pub(super) fn has_routed(&self, i: usize) -> bool {
        self.pass.as_ref().is_some_and(|p| p.active && p.routed == Some(i))
    }

    /// Points the scratch's kept ranges at the `n` rows of micro-batch `m`, which runs from here to
    /// [`Part::pass_leave`], and takes its pending output up.
    fn pass_point(&mut self, n: u32, m: usize) -> Result<(), ModelError> {
        let (wide, n_embd, hc) = (u64::from(self.wide), u64::from(self.n), u64::from(self.hc));
        let s = self.f.s;
        let state = self.pass.as_mut().ok_or_else(|| invalid("no pass is open"))?;
        let start = *state.starts.get(m).ok_or_else(|| invalid(format!("no micro-batch {m}")))?;
        let &(chunk, row0, rows) =
            state.micro.get(m).ok_or_else(|| invalid(format!("no micro-batch {m}")))?;
        self.lora_row.set(start);
        if rows != n {
            return Err(invalid(format!("micro-batch {m} has {rows} rows, its step {n}")));
        }
        let c = state.at.chunks[chunk];
        let row = u64::from(row0);
        state.redirects.clear();
        if self.role != Role::Worker {
            state.redirects.push((s.r, u64::from(n) * wide * 4, c.r.offset(row * wide * 4)));
            // Streams mixed by constants have no inject values, nor room for them.
            if !self.fixed {
                let inj = c.inj.offset(row * hc * 4);
                state.redirects.push((s.inj_f, u64::from(n) * hc * 4, inj));
            }
        }
        state.redirects.push((s.out, u64::from(n) * n_embd * 4, c.out.offset(row * n_embd * 4)));
        state.running = Some(m);
        self.pending = state.pending[m].take();
        self.flipped = false;
        Ok(())
    }

    /// Makes micro-batch `m` the running one: sends its inbox (with the embeddings of its
    /// tokens when `embed`) and points the scratch's kept ranges at its rows.
    fn pass_enter(
        &mut self,
        env: &StepEnv<'_, B>,
        m: usize,
        plan: &mut MicroPlan<B>,
        embed: bool,
    ) -> Result<(), ModelError> {
        self.check(env)?;
        let stream = env.stream;
        let ib = self.f.inbox;
        self.pass_point(env.record.dims().n_rows, m)?;
        self.await_cpu_act(stream)?;
        let state = self.pass.as_mut().ok_or_else(|| invalid("no pass is open"))?;
        // The next buffer of the ring, once the device has read what it held.
        let k = state.ring_at;
        state.ring_at = (k + 1) % state.ring.len();
        state.host = Some(k);
        state.ring[k].2.synchronize()?;
        let host = state.ring[k].0.as_mut_ptr();
        let mapped = state.ring[k].1;
        std::mem::swap(&mut self.plan, &mut plan.0);
        // The record, and the plan with its hands where the part attends.
        let record = env.record.as_bytes();
        if record.len() as u64 > ib.record_cap {
            return Err(invalid(format!("a step record of {} bytes", record.len())));
        }
        // SAFETY: the pinned buffer has the sections of `Inbox`; the device has read what
        // the buffer held before (its event).
        unsafe {
            std::ptr::copy_nonoverlapping(
                record.as_ptr(),
                host.add(ib.record as usize),
                record.len(),
            );
        }
        let mut sent = ib.record..ib.record + record.len() as u64;
        if let Some(step_plan) = &self.plan {
            // SAFETY: as above.
            sent = unsafe { step_plan.stage(&ib, host) }?;
        }
        // The device's cores read the inbox from the buffer, mapped for the device: a copy
        // over the link's copy engine queued behind the experts a guess uploads on another
        // stream meanwhile, and the micro-batch waited for all of them (3.4 to 4.1 ms a layer
        // of a 4K prompt on an RTX 4070, #304).
        // SAFETY: the inbox holds the sections, and the buffer at `mapped` is the one at
        // `host`; it stays unchanged until its event says the micro-batch has run.
        unsafe {
            self.kernels.copy_bytes(
                stream,
                self.inbox_at(sent.start),
                mapped.offset(sent.start),
                (sent.end - sent.start) as usize,
            )?;
        }
        if embed {
            self.pass_embed(env, host)?;
        }
        Ok(())
    }

    /// The rows of the running micro-batch start from the embeddings of their tokens, staged
    /// in the ring's buffer at `host`, and the rows another source computed for it
    /// ([`Part::splice_rows`]: an image's), in every stream (as [`Part::begin`] starts a step).
    fn pass_embed(&mut self, env: &StepEnv<'_, B>, host: *mut u8) -> Result<(), ModelError> {
        let stream = env.stream;
        let dims = env.record.dims();
        let n = dims.n_rows;
        let ib = self.f.inbox;
        let table =
            self.token_rows.clone().ok_or_else(|| invalid("the part that embeds has no rows"))?;
        if env.tokens.len() != n as usize {
            return Err(invalid(format!("{} tokens for {n} rows", env.tokens.len())));
        }
        // SAFETY: the rows section of the pinned buffer ends where the device's own section
        // begins; the buffer's copy before has run.
        let section = unsafe {
            std::slice::from_raw_parts_mut(
                host.add(ib.rows as usize),
                (ib.host_len - ib.rows) as usize,
            )
        };
        let bytes = table.stage(env.tokens, section)?;
        let r = self.r();
        // SAFETY: the inbox and the kept rows hold the micro-batch's rows; the spliced rows lie
        // in the runtime's image stage, which holds them while the step runs (a record that
        // goes on with a paused pass stages them again).
        unsafe {
            let (at, x) = (self.inbox_at(ib.rows), self.inbox_at(ib.x));
            // By the device's cores, as the inbox (`pass_enter`).
            match self.staging_mapped() {
                Some(mapped) => {
                    self.kernels.copy_bytes(stream, at, mapped.offset(ib.rows), bytes)?
                }
                None => {
                    stream.copy_from_host(at, host.add(ib.rows as usize).cast_const(), bytes)?
                }
            }
            let source = crate::blocks::rows::source(&table.shape(), ares_gpu::KeptRows::NONE, at);
            self.layers.embed_gather(stream, self.inbox_at(ib.record), dims, &source, x)?;
            self.lora_embed(stream, self.inbox_at(ib.record), x, n)?;
            // Rows another source computed (an image's) go over theirs.
            crate::blocks::rows::splice(stream, x, self.n, &std::mem::take(&mut self.spliced))?;
            stream.fill(r, 0, (n * self.wide * 4) as usize)?;
            self.q4.mixer.stream_write(
                stream,
                r,
                x,
                self.at(self.f.s.zeros),
                n,
                self.hc,
                self.n,
            )?;
        }
        self.mark(stream, Phase::Exchange)
    }

    /// Micro-batch `m` stops running: its pending output and its plan are put aside, and
    /// the buffer of the ring it was sent from is free once the copies enqueued on `stream`
    /// so far (the n-gram rows of its layer among them) have run.
    fn pass_leave(
        &mut self,
        stream: &B::Stream,
        m: usize,
        plan: &mut MicroPlan<B>,
    ) -> Result<(), ModelError> {
        std::mem::swap(&mut self.plan, &mut plan.0);
        if let Some(state) = &mut self.pass {
            state.pending[m] = self.pending.take();
            state.redirects.clear();
            state.running = None;
            if let Some(k) = state.host.take() {
                state.ring[k].2.record(stream)?;
            }
        }
        Ok(())
    }

    /// The address the device reads the buffer of [`Part::staging_host`] at, while a pass
    /// runs a micro-batch (its ring's buffers are mapped for the device).
    pub(super) fn staging_mapped(&self) -> Option<DevicePtr> {
        self.pass.as_ref().and_then(|p| p.host.map(|k| p.ring[k].1))
    }

    /// The page-locked buffer the running micro-batch's inbox is sent from, while a pass
    /// runs one; the inbox's own otherwise.
    pub(super) fn staging_host(&self) -> *mut u8 {
        match self.pass.as_ref().and_then(|p| p.host.map(|k| &p.ring[k].0)) {
            Some(buffer) => buffer.as_ptr().cast_mut(),
            None => self.inbox_host.as_ptr().cast_mut(),
        }
    }

    /// In a pass: where the router of the running micro-batch writes its picks, as the
    /// record of its chunk, its first row there and the chunk's rows.
    pub(super) fn pass_record(&self) -> Option<(DevicePtr, u32, u32)> {
        let state = self.pass.as_ref()?;
        let (chunk, row0, _) = state.micro[state.running?];
        let c = state.at.chunks[chunk];
        Some((c.record, row0, c.rows))
    }

    /// In a pass, while a micro-batch runs: its first row among the running group's rows,
    /// the group's rows, and the rows of the whole pass.
    pub(super) fn pass_rows(&self) -> Option<(u32, u32, u32)> {
        let state = self.pass.as_ref()?;
        let (chunk, row0, _) = state.micro[state.running?];
        let chunks = &state.at.chunks[state.group.clone()];
        let group_first = state.at.chunks[state.group.start].first;
        let all = chunks.iter().map(|c| c.rows).sum();
        let pass_rows = state.at.chunks.iter().map(|c| c.rows).sum();
        Some((state.at.chunks[chunk].first + row0 - group_first, all, pass_rows))
    }

    /// While a pass runs: where the routed experts' sums of the running group's rows lie, per
    /// chunk, its first row counted among the group's, for experts of `shape`.
    pub(super) fn pass_sums(&self) -> Option<Vec<ChunkSums>> {
        let state = self.pass.as_ref().filter(|p| p.active)?;
        if state.group.is_empty() || state.group.end > state.at.chunks.len() {
            return None;
        }
        let group_first = state.at.chunks[state.group.start].first;
        let sums = state.at.chunks[state.group.clone()].iter().map(|c| ChunkSums {
            span: c.first,
            first: c.first - group_first,
            rows: c.rows,
            sum: c.sum,
            out: c.out,
            factors: c.xf16.offset(B::Kernels::f16_activation_sections(self.width, c.rows).1),
        });
        Some(sums.collect())
    }

    /// The form of the rows that the experts of `shape` read for a chunk of `rows` rows of a pass.
    fn chunk_form(&self, shape: &ExpertShape, rows: u32) -> Result<RowsForm, ModelError> {
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        Ok(wide.kernels.rows_form(shape, B::ExpertRowKernels::tile_for(shape, rows)))
    }

    /// In a pass: makes the experts' input of the running micro-batch's `rows` rows, in the form the
    /// experts of `shape` read, and copies it into its chunk's.
    ///
    /// # Safety
    ///
    /// What is enqueued on `stream` must have written the experts' input.
    pub(super) unsafe fn pass_keep_input(
        &self,
        stream: &B::Stream,
        shape: &ExpertShape,
        rows: u32,
    ) -> Result<(), ModelError> {
        let state = self.pass.as_ref().ok_or_else(|| invalid("no pass is open"))?;
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        let m = state.running.ok_or_else(|| invalid("no micro-batch runs"))?;
        let (chunk, row0, _) = state.micro[m];
        let c = state.at.chunks[chunk];
        let form = self.chunk_form(shape, c.rows)?;
        let prepared = self.at(self.f.s.experts_f16);
        let from = B::ExpertRowKernels::rows_sections(shape, form, rows);
        let to = B::ExpertRowKernels::rows_sections(shape, form, c.rows);
        // SAFETY: the scratch holds the rows of a step; the chunk's input its rows in the same form, each
        // part of a row at the same distance from the next's; the caller the rest.
        unsafe {
            let values = self.experts_input(rows);
            wide.kernels.prepare_rows(
                &self.kernels,
                stream,
                shape,
                form,
                rows,
                values,
                prepared,
            )?;
            for (from, to) in from.into_iter().zip(to).filter(|(from, _)| from.bytes > 0) {
                stream.copy(
                    c.xf16.offset(to.at + u64::from(row0) * to.bytes),
                    prepared.offset(from.at),
                    (from.bytes * u64::from(rows)) as usize,
                )?;
            }
        }
        Ok(())
    }

    /// In a pass: a round of the part's `i`-th layer with experts for every chunk: those that have an
    /// address in `addresses` (see [`Part::experts_round`]). The first round of a layer takes `record`, the
    /// picks of every row of the span as [`Part::pass_record_to_host`] leaves them, from which
    /// the plans of all its rounds are made (`rounds.rs`), and clears the rows' sums.
    pub(super) fn pass_round(
        &mut self,
        stream: &B::Stream,
        i: usize,
        addresses: &[u64],
        record: Option<&[u8]>,
    ) -> Result<(), ModelError> {
        let moe = *self.moe_at(i);
        let shape = moe.shape;
        let state = self.pass.as_ref().ok_or_else(|| invalid("no pass is open"))?;
        if state.group.is_empty() || state.group.end > state.at.chunks.len() {
            return Err(invalid("a pass has no group of chunks to run"));
        }
        let forms = state.at.chunks[state.group.clone()]
            .iter()
            .map(|c| self.chunk_form(&shape, c.rows))
            .collect::<Result<Vec<_>, _>>()?;
        let state = self.pass.as_mut().ok_or_else(|| invalid("no pass is open"))?;
        let (n_experts, top_k) = (shape.n_experts as usize, shape.top_k as usize);
        let chunks = &state.at.chunks[state.group.clone()];
        let picks = &mut state.picks[state.group.clone()];
        if let Some(record) = record {
            let rows: usize = chunks.iter().map(|c| c.rows as usize).sum();
            let (words, _) = record.get(16..).unwrap_or(&[]).as_chunks::<4>();
            if words.len() < 2 * top_k * rows {
                return Err(invalid("the picks of a pass are short"));
            }
            let (ids, weights) = words.split_at(top_k * rows);
            for (c, picks) in chunks.iter().zip(picks.iter_mut()) {
                let first = (c.first - chunks[0].first) as usize * top_k;
                let of = first..first + c.rows as usize * top_k;
                picks.sort(n_experts, top_k, &ids[of.clone()], &weights[of]);
                // SAFETY: the chunk's sums, which nothing adds to before this layer's rounds.
                unsafe { stream.fill(c.sum, 0, shape.rows_sum_bytes(c.rows) as usize)? };
            }
        }
        let experts: Vec<u32> =
            (0..shape.n_experts).filter(|e| addresses[*e as usize] != 0).collect();
        if experts.is_empty() {
            return Ok(());
        }
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        let (plan_at, hidden, plans) = (state.at.plan, state.at.hidden, &mut state.plans);
        let held = state.at.hidden_bytes;
        for ((c, picks), form) in chunks.iter().zip(picks.iter()).zip(forms) {
            batches(picks, &experts, state.at.pairs, |batch| {
                let pairs = batch.pairs.len() as u32;
                let layout = RowsPlanLayout::new(shape.n_experts, pairs, batch.tile);
                let table_at = layout.written_bytes().next_multiple_of(16) as usize;
                let bytes = table_at + 8 * n_experts;
                let (room, from) = plans.room(stream, bytes)?;
                layout.write(&batch.items, &batch.pairs, room)?;
                for (to, address) in
                    room[table_at..].as_chunks_mut::<8>().0.iter_mut().zip(addresses)
                {
                    *to = address.to_le_bytes();
                }
                let plan = PlannedRows {
                    at: plan_at,
                    pairs,
                    items: batch.items.len() as u32,
                    tile: batch.tile,
                    held,
                    form,
                };
                let table = self.w.experts(&moe, plan_at.offset(table_at as u64));
                // SAFETY: the loan holds the plan and the hidden values of `pairs` pairs, one launch
                // after the other on the stream; the chunk's buffers its rows' input in the
                // f16 form and their sums; the experts at the addresses are the caller's.
                unsafe {
                    self.kernels.copy_bytes(stream, plan_at, from, bytes)?;
                    wide.kernels.planned_experts(
                        stream, &shape, c.rows, plan, table, c.xf16, hidden, c.sum,
                    )?;
                }
                Ok::<_, ModelError>(())
            })?;
        }
        Ok(())
    }

    /// In a pass: copies the picks of every chunk of the part's `i`-th layer with experts (behind
    /// what is enqueued on `stream`) to `host`, as the record of all rows of the span reads to the
    /// host: a header of 16 bytes, then the ids of the rows in order, then their weights. Records
    /// `copied` behind the copies.
    ///
    /// # Safety
    ///
    /// `host` must be page-locked memory of `16 + 8 * top_k * rows` bytes for the rows of
    /// the pass, untouched until `copied` has passed.
    pub(crate) unsafe fn pass_record_to_host(
        &self,
        i: usize,
        host: *mut u8,
        copied: &B::Event,
    ) -> Result<(), ModelError> {
        let state = self.pass.as_ref().ok_or_else(|| invalid("no pass is open"))?;
        if state.group.is_empty() || state.group.end > state.at.chunks.len() {
            return Err(invalid("a pass has no group of chunks to copy"));
        }
        let k = self.moe_at(i).shape.top_k as u64;
        let group_first = state.at.chunks[state.group.start].first;
        let rows: u64 =
            state.at.chunks[state.group.clone()].iter().map(|c| u64::from(c.rows)).sum();
        let side = &self.side;
        side.wait_event(&self.routed[i])?;
        for c in &state.at.chunks[state.group.clone()] {
            let (first, n) = (u64::from(c.first - group_first), u64::from(c.rows));
            // SAFETY: the caller's guarantee; the chunk's record holds its ids after its
            // header and their weights after them.
            unsafe {
                side.copy_to_host(
                    host.add((16 + 4 * k * first) as usize),
                    c.record.offset(16),
                    (4 * k * n) as usize,
                )?;
                side.copy_to_host(
                    host.add((16 + 4 * k * (rows + first)) as usize),
                    c.record.offset(16 + 4 * k * n),
                    (4 * k * n) as usize,
                )?;
            }
        }
        copied.record(side)?;
        Ok(())
    }

    /// Records that the routers of the part's `i`-th layer with experts have run for every
    /// micro-batch enqueued so far (the event the copy of its picks waits for).
    pub(crate) fn pass_routed(&self, stream: &B::Stream, i: usize) -> Result<(), ModelError> {
        Ok(self.routed[i].record(stream)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A launch is bound by the bytes of its hidden values: a chunk of both files of Qwen4 is
    /// computed whole, one of wide experts in several launches, and no chunk is shorter for it.
    #[test]
    fn a_launch_has_the_pairs_its_hidden_values_have_room_for() {
        let sizes = |ff, used, width| {
            let shape = ExpertShape {
                n_embd: width,
                n_ff: ff,
                n_experts: 512,
                top_k: used,
                gate_ty: GgmlType::IQ2_S,
                down_ty: GgmlType::Q2_0,
                form: ares_gpu::ExpertForm::PLAIN,
            };
            PassSizes {
                streams: true,
                wide: 7680,
                n: 2560,
                hc: 3,
                shape,
                hidden_bytes: |shape, _, pairs| shape.pairs_hidden_bytes(u64::from(pairs)),
                far_entry: 0,
                pieces: PassPieces::default(),
            }
        };
        let (qwen35b, flash) = (sizes(512, 8, 2048), sizes(640, 10, 2560));
        for (own, rows) in [(1024, 8192), (512, 8192), (256, 4096)] {
            assert_eq!([qwen35b.chunk_rows(own), flash.chunk_rows(own)], [rows, rows]);
        }
        assert_eq!((qwen35b.launch_pairs(8192), flash.launch_pairs(8192)), (65_536, 81_920));
        let mistral = sizes(4096, 10, 768);
        assert_eq!((mistral.chunk_rows(512), mistral.chunk_rows(64)), (8192, 1024));
        assert_eq!((mistral.launch_pairs(1000), mistral.launch_pairs(8192)), (10_000, 12_908));
        assert!(mistral.hidden(8192) <= LAUNCH_HIDDEN);
    }

    #[test]
    fn micro_batches_cover_the_rows_and_none_is_too_narrow() {
        for (rows, own) in [
            (1000, 256),
            (1024, 256),
            (1030, 256),
            (513, 512),
            (40000, 512),
            (500, 16),
            (512, 16),
            (513, 16),
            (33, 16),
            (49, 16),
            (1030, 16),
        ] {
            let micro = micro_batches(rows, own, own);
            let mut at = 0;
            for &(first, n) in &micro {
                assert_eq!(first, at);
                assert!(n > ares_gpu::MAX_BATCH && n <= own, "{rows}/{own}: {micro:?}");
                at += n;
            }
            assert_eq!(at, rows);
        }
        assert_eq!(micro_batches(1030, 256, 256).last(), Some(&(899, 131)));
    }

    /// Micro-batches wider than the parts' own scratch end in one of at most the own rows:
    /// its residual is copied to the own scratch for the step after the pass.
    #[test]
    fn the_last_micro_batch_holds_at_most_the_own_rows() {
        for (rows, wide, own) in [
            (40000, 8192, 512),
            (30000, 4096, 512),
            (600, 8192, 512),
            (20000, 1024, 512),
            (500, 64, 16),
            (512, 64, 16),
            (500, 512, 16),
            (512, 512, 16),
            (500, 16, 16),
            (512, 16, 16),
            (81, 64, 16),
        ] {
            let micro = micro_batches(rows, wide, own);
            let mut at = 0;
            for &(first, n) in &micro {
                assert_eq!(first, at);
                assert!(n > ares_gpu::MAX_BATCH && n <= wide, "{rows}/{wide}/{own}: {micro:?}");
                at += n;
            }
            assert_eq!(at, rows);
            let (first, last) = *micro.last().unwrap();
            assert!(last <= own, "{rows}/{wide}/{own}: the last micro-batch has {last} rows");
            assert!(last > ares_gpu::MAX_BATCH, "{rows}/{wide}/{own}: {micro:?}");
            if rows > own {
                assert!(micro.len() >= 2 && first > 0, "{rows}/{wide}/{own}: {micro:?}");
            }
        }
        assert_eq!(micro_batches(30000, 4096, 512).last(), Some(&(29488, 512)));
        assert_eq!(micro_batches(600, 8192, 512), vec![(0, 300), (300, 300)]);
        assert_eq!(micro_batches(500, 64, 16).last(), Some(&(484, 16)));
        assert_eq!(micro_batches(512, 64, 16).last(), Some(&(496, 16)));
        // A cut inside the rows leaves the micro-batches before the last stretch alone.
        let cut = micro_batches_at(30000, 4096, 512, &[10000]);
        assert_eq!(cut.last(), Some(&(29488, 512)));
        assert!(cut.iter().any(|&(first, n)| first + n == 10000));
        assert!(cut.iter().all(|&(first, n)| !(first < 10000 && first + n > 10000)));
        for (rows, wide, own, cut) in [(512, 64, 16, 256), (500, 64, 16, 256), (500, 16, 16, 256)] {
            let micro = micro_batches_at(rows, wide, own, &[cut]);
            assert_eq!(micro.iter().map(|(_, n)| n).sum::<u32>(), rows);
            assert!(micro.iter().all(|&(first, n)| {
                n > ares_gpu::MAX_BATCH && n <= wide && !(first < cut && first + n > cut)
            }));
            assert!(micro.iter().any(|&(first, n)| first + n == cut));
            assert!(micro.last().unwrap().1 <= own, "{rows}/{wide}/{own}: {micro:?}");
        }
    }

    /// A last stretch too narrow for two micro-batches wider than the decode kernels shares
    /// rows with the pieces before it, and a last micro-batch wider than the own rows splits
    /// without needing a wide own scratch.
    #[test]
    fn narrow_last_micro_batches_and_last_splits_keep_every_piece_wide() {
        assert_eq!(micro_batches(33, 16, 16), vec![(0, 11), (11, 11), (22, 11)]);
        assert_eq!(micro_batches(513, 16, 16).last(), Some(&(502, 11)));
        assert_eq!(micro_batches(81, 64, 16), vec![(0, 33), (33, 32), (65, 16)]);
    }

    #[test]
    fn chunks_hold_whole_micro_batches_up_to_their_cap() {
        let micro = micro_batches(20000, 512, 512);
        let chunks = chunks_of(&micro, 8192);
        assert_eq!(chunks.first(), Some(&(0..16)));
        assert_eq!(chunks.iter().map(|c| c.len()).sum::<usize>(), micro.len());
        let one = chunks_of(&micro_batches(100, 512, 512), 64);
        assert_eq!(one, vec![0..1]);
    }

    #[test]
    fn no_buffer_is_cut_by_the_end_of_a_piece() {
        let (offsets, held) = lay_out_in(&[1000, 600, 4096], &[300, 300, 500, 2000]).unwrap();
        assert_eq!(offsets, vec![0, 768, 1280, 1792]);
        assert_eq!(held, vec![300, 300, 2512]);
        assert!(lay_out_in(&[1000], &[300, 900]).is_none());
        let (offsets, held) = lay_out_in(&[], &[300, 900]).unwrap();
        assert_eq!(offsets, vec![0, 512]);
        assert!(held.is_empty());
    }

    #[test]
    fn the_copy_of_far_slots_comes_first_in_the_loan_of_a_pass() {
        let sizes = PassSizes {
            streams: true,
            wide: 4 * 1024,
            n: 1024,
            hc: 4,
            shape: ExpertShape {
                n_embd: 1024,
                n_ff: 512,
                n_experts: 64,
                top_k: 8,
                gate_ty: ares_core::GgmlType::IQ2_S,
                down_ty: ares_core::GgmlType::Q2_0,
                form: ares_gpu::ExpertForm::PLAIN,
            },
            hidden_bytes: |shape, _, pairs| shape.pairs_hidden_bytes(u64::from(pairs)),
            far_entry: 0,
            pieces: PassPieces::default(),
        };
        let chunks = [1024, 512];
        let plain = PassLayout::new(&sizes, &chunks, &[], 100).unwrap();
        assert_eq!(plain.far_stage, None, "no far pool: no copy");
        let far = sizes.with_far(1 << 20);
        let with = PassLayout::new(&far, &chunks, &[], 100).unwrap();
        assert_eq!(with.far_stage, Some((0, 100)));
        assert_eq!(with.chunks[0][0], 100 << 20, "the chunks after the copy");
        let total = |l: &PassLayout| l.plan + sizes.plan(1024);
        assert_eq!(total(&with) - total(&plain), 100 << 20);
        // In pieces: the copy takes the first piece; what it cannot hold does not fit.
        let pieces = [(100 << 20) + total(&plain), 1 << 20];
        assert!(PassLayout::new(&far, &chunks, &pieces, 100).is_some());
        assert!(PassLayout::new(&far, &chunks, &[(99 << 20), 1 << 40], 100).is_some());
        assert!(PassLayout::new(&far, &chunks, &[(99 << 20)], 100).is_none());
    }
}
