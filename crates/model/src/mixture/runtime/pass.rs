//! A prompt read layer by layer, as the runtime drives it: the conductor's step of one
//! prompt wider than the parts' own scratch runs as a *pass* (`part/pass.rs` has the part's
//! side and what it keeps of a row).
//!
//! - **The loan.** The first part to begin the step lends on every device the VRAM the pass
//!   keeps its rows in, sized for the step's rows (`Flow::lend_pass`): a piece of each pool
//!   of expert slots, as the lent steps' scratch is. A pass that follows one that has ended
//!   takes the loan over when its rows fit in it; any other step gives it back before it
//!   begins. Where the K and V of the context lie partly in host memory, the loan also
//!   holds a copy of one layer's far slots, as many as the pages in use reach, which the
//!   micro-batches' attention reads (`part/pass.rs`); the most rows of a pass are those
//!   that fit beside a copy of every far slot.
//! - **The order.** On each part, layer by layer: every micro-batch through the layer up to
//!   its router and shared expert, each as a step of its own rows (its record and attention
//!   plan, made when the pass starts), then the layer's routed experts for all rows of the
//!   step (`Misses`, the rounds of a wide step, with the picks of every row), then the next
//!   layer. After the last layer, every micro-batch's output is written to its streams, and
//!   the part with the head computes the logits of the rows that are wanted.
//! - **The MTP block** follows the step's rows micro-batch by micro-batch after the trunk,
//!   as it would follow steps of those rows; the last micro-batch's residual is copied to
//!   the part's own scratch, where the next step's start follows it, so the loan is free.

use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ares_gpu::{Segment, StepRecord};
use ares_runtime::expert_store::{ExpertStore, SlotDevice};
use ares_runtime::{Logits, ModelError, SequenceFault, StepContext};

use super::super::feed::Feed;
use super::super::flow::{Flow, PassReads, Routing, Turn};
use super::super::invalid;
use super::super::misses::{Misses, SpanPicks, WideStats};
use super::super::options::WorkerLag;
use super::super::part::{
    MicroPlan, PASS_RING, Part, PassAt, PassLayout, PassSizes, StepEnv, chunks_of, micro_batches_at,
};
use super::device::MixtureDevice;
use super::hand_over::{Choice, PartLoad, choose, counts_for};
use crate::blocks::rows;
use crate::mixture::backend::prelude::*;
use crate::mixture::options::HandOver;
use ares_gpu::Cuda;

/// The prompt rows a pass reads: its sequence's slot, its first position and its rows, and
/// the rows (from its first) at which it saves the state for checkpoints inside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct PassKey {
    pub slot: u32,
    pub pos0: i32,
    pub rows: u32,
    pub cuts: Vec<u32>,
}

impl PassKey {
    /// Whether `other` reads the same rows: a record that goes on with a paused pass names
    /// no checkpoint inside it any more (the pass keeps those of its first record).
    pub(super) fn same(&self, other: &PassKey) -> bool {
        (self.slot, self.pos0, self.rows) == (other.slot, other.pos0, other.rows)
    }
}

/// The loan of a pass on every device.
pub(in super::super) struct PassLoan {
    key: PassKey,
    /// A number that is new for every pass that takes a loan: two passes of the same rows
    /// one after the other are two passes.
    generation: u64,
    /// Per device: the bytes of each piece lent (in the order of the store's pieces), and
    /// where the pass keeps its rows.
    held: Vec<Vec<u64>>,
    /// Per device: the bytes of each piece that the loan holds for the scratch of
    /// micro-batches wider than the parts' own, at the end of each piece's slots.
    top: Vec<Vec<u64>>,
    at: Vec<PassAt>,
    /// How the pass is handed from device to device, chosen when it took the loan, so that
    /// every part reads it the same way (`hand_over.rs`): group by group (else whole).
    grouped: bool,
    /// The width of the pass's micro-batches, as the loan was laid out for it: the lent
    /// width, or the own rows where the slots could not lend the scratch for the pass now.
    width: u32,
    /// The pass has read its rows: the loan may serve the next pass or go back.
    done: bool,
}

impl PassLoan {
    /// The pass numbered `generation` has read its rows or is given up: the loan may serve
    /// the next pass or go back, if it is still that pass's. Every part gives a paused pass
    /// up in its own time, and a later part may find that an earlier one has begun the step
    /// and lent to its pass already. There is no way to mark the loan done without the
    /// pass's number.
    fn end(&mut self, generation: u64) {
        if self.generation == generation {
            self.done = true;
        }
    }

    /// The loan of a pass that is done serves the pass `key`, numbered `generation`, whose
    /// rows lie where `placed` says (its loan holds `top` for the scratch of wider
    /// micro-batches, and its micro-batches have the width it names) and which is handed over
    /// in groups if `grouped`.
    fn lend_to(&mut self, key: &PassKey, placed: PassPlaced, grouped: bool, generation: u64) {
        let PassPlaced { at, top, width, .. } = placed;
        self.key = key.clone();
        self.at = at;
        self.top = top;
        self.width = width;
        self.grouped = grouped;
        self.done = false;
        self.generation = generation;
    }

    /// Whether the pass `key` numbered `generation` holds the loan and has not read all its
    /// rows.
    fn live(&self, key: &PassKey, generation: u64) -> bool {
        self.key.same(key) && self.generation == generation && !self.done
    }
}

/// Where a pass keeps its rows on every part, the bytes of each piece of its loan, and what
/// the loan holds for the scratch of micro-batches wider than the parts' own.
struct PassPlaced {
    at: Vec<PassAt>,
    held: Vec<Vec<u64>>,
    top: Vec<Vec<u64>>,
    /// The width of the pass's micro-batches that the loan was laid out for.
    width: u32,
}

/// The parcels a split by layers hands the residual over in (`Model::links`).
pub(super) const PARCELS: usize = super::super::placement::PARCELS;

/// How many chunks of a pass a split by layers hands over at once, where it hands them over in
/// groups. One chunk is handed to the next device as soon as this device has run its layers for
/// it, so the next device computes it while this one goes on with the next chunk.
const GROUP_CHUNKS: usize = 1;

/// A range of a pass's chunks that one device hands to the next as one piece: the chunks,
/// the micro-batches in them, and the rows of the pass they cover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PassGroup {
    pub(super) chunks: Range<usize>,
    pub(super) micro: Range<usize>,
    pub(super) first: u32,
    pub(super) rows: u32,
}

/// The ranges of a pass's chunks (their `rows`) that form its groups: one group of all of them,
/// unless the pass is `handed` over in groups of [`GROUP_CHUNKS`] chunks. A small last chunk
/// (less than a quarter of the group before it) is merged into that group: a group of its own
/// would bring nearly every expert of each layer again for its few rows, which costs more than
/// the overlap with the group before gains.
fn chunk_groups(rows: &[u32], handed: bool) -> Vec<Range<usize>> {
    let stride = if handed { GROUP_CHUNKS.max(1) } else { rows.len().max(1) };
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < rows.len() {
        let end = (start + stride).min(rows.len());
        groups.push(start..end);
        start = end;
    }
    if handed && groups.len() >= 2 {
        let sum =
            |group: &Range<usize>| rows[group.clone()].iter().map(|r| u64::from(*r)).sum::<u64>();
        let last = groups.len() - 1;
        if sum(&groups[last]) * 4 < sum(&groups[last - 1]) {
            let tail = groups.pop().expect("a last group");
            groups.last_mut().expect("a group before the last").end = tail.end;
        }
    }
    groups
}

/// The groups of a pass's chunks ([`chunk_groups`]): one group for a pass that is not `handed`
/// over group by group.
fn groups_of(
    at: &PassAt,
    micro: &[(u32, u32)],
    handed: bool,
) -> Result<Vec<PassGroup>, ModelError> {
    // The micro-batches of each chunk: chunks are whole micro-batches in order.
    let mut micro_ranges: Vec<Range<usize>> = Vec::with_capacity(at.chunks.len());
    let mut m = 0usize;
    for (k, c) in at.chunks.iter().enumerate() {
        let start = m;
        let mut rows = 0u32;
        while m < micro.len() && rows < c.rows {
            rows = rows
                .checked_add(micro[m].1)
                .ok_or_else(|| invalid(format!("the rows of chunk {k} of a pass overflow u32")))?;
            m += 1;
        }
        if rows != c.rows {
            return Err(invalid(format!(
                "chunk {k} of a pass has {} rows; its micro-batches cover {rows}",
                c.rows
            )));
        }
        micro_ranges.push(start..m);
    }
    if m != micro.len() {
        return Err(invalid(format!(
            "{} micro-batches of a pass lie in no chunk",
            micro.len() - m
        )));
    }
    let chunk_rows: Vec<u32> = at.chunks.iter().map(|c| c.rows).collect();
    Ok(chunk_groups(&chunk_rows, handed)
        .into_iter()
        .map(|chunks| PassGroup {
            first: at.chunks[chunks.start].first,
            rows: chunk_rows[chunks.clone()].iter().sum(),
            micro: micro_ranges[chunks.start].start..micro_ranges[chunks.end - 1].end,
            chunks,
        })
        .collect())
}

/// How far a pass has got, as this part knows it, for the progress of its prompt: the
/// micro-batches' work of the layers of the parts before it (`before`, in micro-batch times
/// layers: the micro-batches this part has received times the layers ahead of it), then the
/// groups before `group` done on this part's `own_layers`, `layer` layers of this group for
/// all its micro-batches, and `done_in_layer` micro-batches of the layer. Counted out of the
/// pass's micro-batches times the model's layers. Each part counts only what it has seen done
/// (the device before may be a group ahead of the next one, which has not run that group's
/// layers), so the largest count of the parts, which the step's share keeps, never runs
/// ahead of the work.
fn pass_share(
    group: &PassGroup,
    own_layers: usize,
    layer: usize,
    done_in_layer: usize,
    before: u64,
    micro_n: usize,
    model_layers: usize,
) -> u32 {
    let done = before
        + group.micro.start as u64 * own_layers as u64
        + layer as u64 * group.micro.len() as u64
        + done_in_layer as u64;
    ares_runtime::share_of(done, (micro_n * model_layers) as u64)
}

/// The rows of a pass of `rows` rows in micro-batches of up to `width` rows (the last of at
/// most `keep` rows): its micro-batches and the rows of each of its chunks, on parts that keep
/// `sizes`. The chunks are one device's as the other's: every device's experts have the same
/// hidden values.
fn shape_of(
    sizes: &PassSizes,
    rows: u32,
    width: u32,
    keep: u32,
    cuts: &[u32],
) -> (Vec<(u32, u32)>, Vec<u32>) {
    let micro_batches = micro_batches_at(rows, width, keep, cuts);
    let chunks = chunks_of(&micro_batches, sizes.chunk_rows(width))
        .into_iter()
        .map(|range| micro_batches[range].iter().map(|(_, n)| n).sum())
        .collect();
    (micro_batches, chunks)
}

/// Whether a pass of `rows` rows in micro-batches of up to `width` rows (the last of at most
/// `keep` rows) keeps them in what each device can lend (`lendable`, per device the bytes of
/// each piece), for parts that keep `sizes`, beside a copy of `far_slots` far slots of a layer
/// where a part has them.
pub(super) fn pass_fits(
    sizes: &[PassSizes],
    lendable: &[Vec<u64>],
    width: u32,
    keep: u32,
    rows: u32,
    far_slots: u32,
) -> bool {
    let Some(first) = sizes.first() else { return true };
    let (_, chunks) = shape_of(first, rows, width, keep, &[]);
    sizes.iter().zip(lendable).all(|(s, l)| PassLayout::new(s, &chunks, l, far_slots).is_some())
}

/// The bytes of each piece of a loan that a pass of `rows` rows without cuts keeps on a part
/// that keeps `sizes`, in what its device can lend (`lendable`), beside a copy of `far_slots`
/// far slots; `None` when it does not fit.
pub(super) fn pass_held(
    sizes: &PassSizes,
    lendable: &[u64],
    width: u32,
    keep: u32,
    rows: u32,
    far_slots: u32,
) -> Option<Vec<u64>> {
    let (_, chunks) = shape_of(sizes, rows, width, keep, &[]);
    PassLayout::new(sizes, &chunks, lendable, far_slots).map(|layout| layout.held)
}

/// The width of the micro-batches of a pass of `rows` rows whose parts keep `own` rows of
/// scratch and may lend `lent` rows of it for a pass (#409): the lent width for a pass of
/// more rows than that, the own rows for a shorter one, which then borrows nothing.
pub(super) fn micro_width(own: u32, lent: u32, rows: u32) -> u32 {
    if lent > own && rows > lent { lent } else { own }
}

/// The widths a pass of `rows` rows may be laid out at, the one the model chose at load
/// first, then, where that is wider than the own rows, the own rows (#409).
pub(super) fn widths_to_try(own: u32, lent: u32, rows: u32) -> Vec<u32> {
    match micro_width(own, lent, rows) {
        width if width > own => vec![width, own],
        width => vec![width],
    }
}

/// What each piece of a loan of `device` keeps for the scratch of micro-batches wider than
/// the parts' own: the whole slots at the end of the piece's pool that the scratch's bytes
/// take (`scratch`, per piece, as the frame laid it out when the parts were opened). The
/// scratch lies there whatever else the loan holds, so the addresses the parts were opened
/// with hold. `None` when the slots cannot lend the scratch.
pub(super) fn scratch_top<D: SlotDevice>(
    store: &ExpertStore<D>,
    device: usize,
    scratch: &[u64],
) -> Option<Vec<u64>> {
    if scratch.iter().all(|bytes| *bytes == 0) {
        return Some(vec![0; scratch.len()]);
    }
    let loans = store.scratch_pieces_at(device, scratch)?;
    let mut top = vec![0u64; scratch.len()];
    let mut loans = loans.iter();
    for (k, bytes) in scratch.iter().enumerate() {
        if *bytes == 0 {
            continue;
        }
        top[k] = loans.next()?.bytes();
    }
    Some(top)
}

/// The most rows up to `asked` (and above `own`) that `fits`, which holds for fewer rows
/// wherever it holds for more; `own` when no more rows fit.
pub(super) fn pass_span(own: u32, asked: u32, fits: impl Fn(u32) -> bool) -> u32 {
    if asked <= own {
        return own;
    }
    // `lo` fits (or is the own rows), `hi` does not.
    let (mut lo, mut hi) = (own, asked + 1);
    if fits(asked) {
        return asked;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

impl<B: MixtureGpu> Flow<B> {
    /// Before a step begins (by the first part to begin it): the loan of the pass the step
    /// is (`pass`), or of none. A pass that is not done keeps its loan against a step that
    /// is no pass; a new pass takes the loan of the one before when its rows fit in it, else
    /// that loan goes back and the devices lend anew; a step that is no pass gives a done
    /// pass's loan back. A new pass's loan holds a copy of `far_slots` far slots of a layer
    /// (the far slots the pages in use reach) where a part keeps K and V in host memory.
    /// A pass of other rows while one that is not done holds the loan gives that one up, and
    /// returns the fault of its sequence (#291).
    pub(in super::super) fn lend_pass(
        &self,
        feed: &mut Feed<B>,
        pass: Option<&PassKey>,
        far_slots: u32,
    ) -> Result<Option<SequenceFault>, ModelError> {
        let mut current = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(loan), Some(key)) = (current.as_ref(), pass)
            && loan.key.same(key)
            && !loan.done
        {
            return Ok(None);
        }
        let mut fault = None;
        if let (Some(loan), Some(key)) = (current.as_mut(), pass)
            && !loan.done
        {
            // Other rows than the pass that holds the loan (the check above returned
            // otherwise). A pass that has not read its rows cannot begin again: its
            // sequence's state is in the middle of its rows, and the n-gram feed is
            // past them. Until 2026-12-09 the loan went to the new pass all the same
            // (a step of the own rows with a copy of the far slots, which the conductor
            // does not know is a pass), and the paused pass began again when it went on;
            // until 2026-12-13 the step failed and took the engine down. That sequence
            // alone is wrong: its pass is given up here as a record that says so gives it
            // up (each part forgets it once the step has begun), the new pass takes the
            // loan as after a pass that is done, and the fault ends the paused pass's
            // request.
            fault = Some(SequenceFault::new(
                loan.key.slot,
                format!(
                    "a pass of {} rows for slot {} began while the pass of {} rows for slot \
                     {} has not read its rows",
                    key.rows, key.slot, loan.key.rows, loan.key.slot
                ),
            ));
            loan.done = true;
        }
        if let (Some(loan), Some(key)) = (current.as_mut(), pass)
            && loan.done
            && let Some(placed) =
                self.place_pass_at_a_width(feed, key, &loan.held, Some(&loan.top), far_slots)?
        {
            let grouped = self.choose_hand_over(feed, key, placed.width);
            loan.lend_to(key, placed, grouped, self.pass_count.fetch_add(1, Ordering::AcqRel) + 1);
            for sent in &self.pass_sent {
                sent.store(0, Ordering::Release);
            }
            for released in &self.pass_released {
                released.store(0, Ordering::Release);
            }
            self.pass_go.store(0, Ordering::Release);
            return Ok(fault);
        }
        if current.as_ref().is_some_and(|loan| loan.done || pass.is_some()) {
            for device in 0..self.pass_sizes.len() {
                feed.store.return_scratch(device).map_err(|e| invalid(e.to_string()))?;
            }
            *current = None;
        }
        let Some(key) = pass else { return Ok(fault) };
        for sent in &self.pass_sent {
            sent.store(0, Ordering::Release);
        }
        for released in &self.pass_released {
            released.store(0, Ordering::Release);
        }
        self.pass_go.store(0, Ordering::Release);
        let lendable: Vec<Vec<u64>> =
            (0..self.pass_sizes.len()).map(|d| feed.store.lendable_pieces(d)).collect();
        let PassPlaced { at, held, top, width } = self
            .place_pass_at_a_width(feed, key, &lendable, None, far_slots)?
            .ok_or_else(|| {
                invalid(format!("the expert slots cannot lend for a prompt of {} rows", key.rows))
            })?;
        let generation = self.pass_count.fetch_add(1, Ordering::AcqRel) + 1;
        let grouped = self.choose_hand_over(feed, key, width);
        *current = Some(PassLoan {
            key: key.clone(),
            generation,
            held,
            top,
            at,
            width,
            grouped,
            done: false,
        });
        Ok(fault)
    }

    /// Whether the pass `key`, whose loan the devices have just lent, is handed from device to
    /// device group by group, decided for all its parts at once from what the parts and the
    /// tiers measured (`hand_over.rs`), and logged where it is a choice. A pass that is no
    /// split by layers, or has no second group, is not handed over at all.
    fn choose_hand_over(&self, feed: &Feed<B>, key: &PassKey, width: u32) -> bool {
        let Some(sizes) = self.pass_sizes.first() else { return true };
        let (_, chunks) = shape_of(sizes, key.rows, width, self.own_rows, &key.cuts);
        let groups = chunk_groups(&chunks, true);
        if !self.by_layers || self.pass_sizes.len() < 2 || groups.len() < 2 {
            return true;
        }
        let rows: Vec<u32> = groups.iter().map(|g| chunks[g.clone()].iter().sum()).collect();
        let choice = match self.hand_over {
            HandOver::Groups => Choice::forced(true),
            HandOver::Whole => Choice::forced(false),
            HandOver::Measured => match self.hand_over_parts(feed) {
                Ok(parts) => choose(&parts, &rows),
                Err(why) => Choice::whole(why),
            },
        };
        if let Some(log) = &self.log {
            log(&choice.line(key.rows, rows.len()));
        }
        let grouped = choice.groups;
        *self.pass_choice.lock().unwrap_or_else(|e| e.into_inner()) = Some(choice);
        grouped
    }

    /// What the choice of the hand-over needs of each part: what its layers took in the passes
    /// before, and what each waited for its experts in the last pass read whole and in the last
    /// pass in groups. Or why something is not measured.
    fn hand_over_parts(&self, feed: &Feed<B>) -> Result<Vec<PartLoad>, String> {
        let costs = self.pass_stage.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut parts = Vec::with_capacity(costs.len());
        let layout = feed.layout();
        for (index, cost) in costs.iter().enumerate() {
            let layers = feed.part_layers(index);
            let first = layers.start;
            parts.push(cost.load(layers.len()).map_err(|at| {
                let name = layout
                    .moe_layer(first + at)
                    .map(|layer| format!("layer {layer}"))
                    .unwrap_or_else(|| format!("layer {}", first + at));
                format!("{name} has not run a pass read whole yet")
            })?);
        }
        Ok(parts)
    }

    /// `place_pass` at the width the model chose for the pass at load; where the slots lend
    /// less now than they did then (the tier gave slots back to other programs, #409) and
    /// cannot lend the scratch of that width beside the pass's rows, at the own rows, which
    /// needs no scratch beside the parts' own.
    fn place_pass_at_a_width(
        &self,
        feed: &mut Feed<B>,
        key: &PassKey,
        pieces: &[Vec<u64>],
        before: Option<&[Vec<u64>]>,
        far_slots: u32,
    ) -> Result<Option<PassPlaced>, ModelError> {
        for width in widths_to_try(self.own_rows, self.pass_micro, key.rows) {
            if let Some(placed) = self.place_pass(feed, key, width, pieces, before, far_slots)? {
                return Ok(Some(placed));
            }
        }
        Ok(None)
    }

    /// Lays the rows of the pass `key` out in `pieces` (per device, the bytes of each piece
    /// of its loan as the store orders them: what the device can lend, or what the loan of
    /// the pass before holds), beside a copy of `far_slots` far slots of a layer, and lends
    /// them unless `before` names the loan of the pass before (per device, what it holds for
    /// the scratch of wider micro-batches); returns where each part keeps the rows, the bytes
    /// of each piece of the loan and what it holds for the scratch, or `None` when they do
    /// not fit. Where the micro-batches of the pass are wider than the parts' own scratch,
    /// the loan holds their scratch as well: it takes the last slots of each pool, where the
    /// parts found it when they were opened, and the rows of the pass lie in the slots below.
    fn place_pass(
        &self,
        feed: &mut Feed<B>,
        key: &PassKey,
        width: u32,
        pieces: &[Vec<u64>],
        before: Option<&[Vec<u64>]>,
        far_slots: u32,
    ) -> Result<Option<PassPlaced>, ModelError> {
        let sizes = self.pass_sizes.first().ok_or_else(|| invalid("no part reads passes"))?;
        let (_, chunks) = shape_of(sizes, key.rows, width, self.own_rows, &key.cuts);
        let lend = before.is_none();
        let mut layouts = Vec::with_capacity(self.pass_sizes.len());
        let mut free: Vec<Vec<u64>> = Vec::with_capacity(self.pass_sizes.len());
        let mut tops: Vec<Vec<u64>> = Vec::with_capacity(self.pass_sizes.len());
        for (device, sizes) in self.pass_sizes.iter().enumerate() {
            // Only a pass whose micro-batches are wider than the own rows takes the scratch;
            // a loan that is taken over keeps what it holds for it, and serves a pass that
            // takes the scratch only where it holds it as a new loan would.
            let scratch = self.lent.get(device).map_or(&[][..], |pieces| pieces.as_slice());
            let top = match (before, width > self.own_rows) {
                (Some(top), true) => match scratch_top(&feed.store, device, scratch) {
                    Some(needed) if top.get(device) == Some(&needed) => needed,
                    _ => return Ok(None),
                },
                (Some(top), false) => top.get(device).cloned().unwrap_or_default(),
                (None, true) => match scratch_top(&feed.store, device, scratch) {
                    Some(top) => top,
                    None => return Ok(None),
                },
                (None, false) => Vec::new(),
            };
            let left: Vec<u64> = pieces[device]
                .iter()
                .enumerate()
                .map(|(k, bytes)| bytes.saturating_sub(top.get(k).copied().unwrap_or(0)))
                .collect();
            match PassLayout::new(sizes, &chunks, &left, far_slots) {
                Some(layout) => {
                    layouts.push(layout);
                    free.push(left);
                    tops.push(top);
                }
                None => return Ok(None),
            }
        }
        let started = Instant::now();
        let mut placed = Vec::with_capacity(layouts.len());
        let mut held = Vec::with_capacity(layouts.len());
        for (device, layout) in layouts.iter().enumerate() {
            let top = &tops[device];
            // What the loan of the pass before holds, which this pass is laid out in.
            let taken = pieces[device].clone();
            let asked: Vec<u64> = (0..pieces[device].len())
                .map(|k| {
                    layout.held.get(k).copied().unwrap_or(0) + top.get(k).copied().unwrap_or(0)
                })
                .collect();
            if lend {
                while feed
                    .store
                    .lend_pieces(device, &asked)
                    .map_err(|e| invalid(e.to_string()))?
                    .is_none()
                {
                    self.check(started, "the expert slots lent VRAM for a pass")?;
                    feed.store.poll().map_err(|e| invalid(e.to_string()))?;
                    std::hint::spin_loop();
                }
                while !feed.store.scratch_ready(device).map_err(|e| invalid(e.to_string()))? {
                    self.check(started, "the expert slots lent VRAM for a pass")?;
                    feed.store.poll().map_err(|e| invalid(e.to_string()))?;
                    std::hint::spin_loop();
                }
            }
            // Piece `k` of the layout starts where the pieces before it end; its loan is
            // the last slots of its pool, the scratch's at their end.
            let loans = feed.store.scratch_loans(device).unwrap_or_default();
            let starts = PassLayout::starts(&free[device]);
            let mut map = Vec::with_capacity(loans.len());
            let mut loans = loans.iter();
            let lent = if lend { &asked } else { &taken };
            for (k, bytes) in lent.iter().enumerate() {
                if *bytes == 0 {
                    continue;
                }
                let loan =
                    loans.next().ok_or_else(|| invalid("a piece of a pass without its loan"))?;
                if layout.held.get(k).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let (base, _) = feed.store.device(device).pool(loan.pool);
                map.push((starts[k], base.offset(u64::from(loan.first) * loan.stride)));
            }
            let pieces = super::Pieces(map);
            placed.push(layout.place(|offset| pieces.address(offset)));
            // A loan that was taken over keeps what it holds; the next pass is laid out in
            // that.
            held.push(if lend { asked } else { taken });
        }
        Ok(Some(PassPlaced { at: placed, held, top: tops, width }))
    }

    /// Where part `index` keeps the rows of the pass of the step being begun, the width of its
    /// micro-batches the loan was laid out for, and whether the pass is handed over group by
    /// group.
    fn pass_at(&self, index: usize, key: &PassKey) -> Result<(PassAt, u32, bool), ModelError> {
        let current = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        let loan = current
            .as_ref()
            .filter(|l| l.key.same(key))
            .ok_or_else(|| invalid("no loan for the pass"))?;
        let at = loan
            .at
            .get(index)
            .cloned()
            .ok_or_else(|| invalid(format!("no rows of the pass on part {index}")))?;
        Ok((at, loan.width, loan.grouped))
    }

    /// The next layer of a pass of `rows` rows (`layer` of the model, on part `index`): the
    /// experts the part computes that the RAM tier holds go up into the transit slots the layer
    /// before leaves free, while its micro-batches run. What no tier holds waits for the record:
    /// read on a guess, a third of it was for nothing, in front of what the record then named
    /// (`docs/dev/experiments/qwen4-35b.md`, "A pass reads nothing on a guess"). They count as a
    /// prediction's that names each for the rows that pick an expert of the layer on average
    /// (a row picks `top_k` of them), whose class of guesses (`transit.rs`) the layer's record
    /// then counts as named or not.
    pub(super) fn guess_layer(
        &self,
        index: usize,
        layer: usize,
        rows: u32,
        routing: &Routing,
    ) -> Result<(), ModelError> {
        let mut feed = self.lock_feed();
        let at = feed.store_layer(index, layer);
        if !feed.has_transit(at) {
            return Ok(());
        }
        let n = feed.layout().shapes[at].n_experts;
        let guessed = |e: &u32| routing.owns(layer, *e) && feed.store.in_ram(at, *e);
        let experts: Vec<u32> = (0..n).filter(guessed).collect();
        let each = (u64::from(rows) * u64::from(self.top_k) / u64::from(n.max(1))).max(1);
        let named = vec![u32::try_from(each).unwrap_or(u32::MAX); experts.len()];
        feed.store.transit_guess(at, &experts, Some(&named)).map_err(|e| invalid(e.to_string()))
    }

    /// Whether a pass that has not read all its rows holds the loan: `Some(true)` when it is
    /// the pass of `key`'s rows, which goes on, `Some(false)` when it is another, which a step
    /// between its pieces must leave its loan ([`Flow::lend_pass`]), `None` when none does.
    pub(super) fn pass_waiting(&self, key: &PassKey) -> Option<bool> {
        self.pass
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|loan| !loan.done)
            .map(|loan| loan.key.same(key))
    }

    /// Whether the pass `key` holds its loan and has not read all its rows.
    pub(super) fn pass_live(&self, key: &PassKey, generation: u64) -> bool {
        self.pass
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|loan| loan.live(key, generation))
    }

    /// The number of the pass that holds the loan now (0: none).
    pub(super) fn pass_generation(&self) -> u64 {
        self.pass.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |l| l.generation)
    }

    /// Layer `at` of part `index` (counted among its layers with experts) took `layer` for a
    /// pass's group of `rows` rows, and found and waited for what `stats` says: the measurement
    /// the choice of the hand-over rests on (`hand_over.rs`; the caller measures only groups
    /// that [`counts_for`]). A layer without experts records no stage: its time stays
    /// uncounted.
    pub(super) fn observe_stage(
        &self,
        index: usize,
        at: usize,
        rows: u32,
        layer: Duration,
        stats: &WideStats,
        whole: bool,
    ) {
        let mut costs = self.pass_stage.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cost) = costs.get_mut(index) {
            cost.observe(at, rows, layer, stats, whole);
        }
    }

    /// Both devices on every layer: the picks of the pass numbered `generation` that the
    /// mixer's thread made room for, once it has.
    fn await_picks(&self, generation: u64) -> Result<Arc<SpanPicks<B>>, ModelError> {
        let started = Instant::now();
        loop {
            if let Some((at, picks)) =
                self.pass_picks.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                && *at == generation
            {
                return Ok(picks.clone());
            }
            self.check(started, "the mixer opened a pass")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// Waits, serving the store, until part `part` has enqueued its read of what another sent it of
    /// micro-batch `m` in the pass numbered `generation` (`of`: in the first layer or at the end,
    /// [`Flow::pass_inputs`] and [`Flow::pass_reads`]): what happens behind it.
    fn await_pass_read(
        &self,
        of: &Mutex<PassReads<B::Event>>,
        part: usize,
        generation: u64,
        m: usize,
    ) -> Result<Arc<B::Event>, ModelError> {
        let started = Instant::now();
        loop {
            let read = of.lock().unwrap_or_else(|e| e.into_inner()).of(part, generation, m);
            if let Some(read) = read {
                return Ok(read);
            }
            self.check(started, "another device read what it was sent of a micro-batch")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// Both devices on every layer: waits, serving the store, until the mixer has decided
    /// whether piece `piece` of the pass runs (`true`) or the pass pauses before it. What runs is
    /// the mixer's word alone: a piece it runs and the worker leaves out has both devices wait for
    /// each other for ever.
    fn await_go(&self, piece: u64) -> Result<bool, ModelError> {
        let started = Instant::now();
        loop {
            if self.pass_go.load(Ordering::Acquire) > piece {
                return Ok(true);
            }
            if self.worker_lag == Some(WorkerLag::BetweenLooks) {
                self.hold_between_looks()?;
            }
            if self.pass_paused.load(Ordering::Acquire) {
                // Since the look above the mixer may have let this piece run and paused before a
                // later one. It lets none run once it has paused, and whoever sees the pause sees
                // every piece it let run before: this look is the last word.
                return Ok(self.pass_go.load(Ordering::Acquire) > piece);
            }
            self.check(started, "the mixer decided a piece of a pass")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// By layers: waits, serving the store, until the device before has handed over the
    /// residual of micro-batch `m` on `hop` (`true`) or paused the pass (`false`).
    fn await_parcel(&self, hop: usize, m: usize) -> Result<bool, ModelError> {
        let started = Instant::now();
        loop {
            if self.pass_sent[hop].load(Ordering::Acquire) > m {
                return Ok(true);
            }
            if self.pass_paused.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.check(started, "the device before handed a pass's rows over")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// By layers: waits, serving the store, until a parcel slot of `hop` is free for
    /// micro-batch `m`: the next device has released all but one of the parcels before it.
    /// `false` when the pass paused meanwhile.
    fn await_room(&self, hop: usize, m: usize) -> Result<bool, ModelError> {
        let started = Instant::now();
        while m >= self.pass_released[hop].load(Ordering::Acquire) + PARCELS {
            if self.pass_paused.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.check(started, "the next device took a pass's rows")?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(true)
    }

    /// For tests: holds the worker once between its two looks in [`Flow::await_go`] until the pass
    /// has paused ([`WorkerLag::BetweenLooks`]).
    fn hold_between_looks(&self) -> Result<(), ModelError> {
        if self.between_looks.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        self.hold_while("a test held the worker between two looks", || {
            !self.pass_paused.load(Ordering::Acquire)
        })
    }

    /// For tests: serves the store while `held` says so.
    fn hold_while(&self, what: &str, held: impl Fn() -> bool) -> Result<(), ModelError> {
        let started = Instant::now();
        while held() {
            self.check(started, what)?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// For tests: holds the worker's thread back as `lag` says before the experts of layer
    /// `layer` of `n_layers`, while the pass does not pause.
    fn hold_worker(
        &self,
        lag: WorkerLag,
        layer: usize,
        n_layers: usize,
        picks: &SpanPicks<B>,
    ) -> Result<(), ModelError> {
        let started = Instant::now();
        while match lag {
            WorkerLag::Overtaken => {
                layer + 1 < n_layers
                    && !picks.overtook(layer)
                    && !self.pass_paused.load(Ordering::Acquire)
            }
            WorkerLag::Stuck(from) => layer >= from,
            WorkerLag::LayersAwaitAsk
            | WorkerLag::AwaitAsk
            | WorkerLag::BetweenLooks
            | WorkerLag::Copies
            | WorkerLag::Input(_) => false,
        } {
            self.check(started, "a test held the worker's thread back")?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// The pass numbered `generation` has read its rows (by the last part to end the step)
    /// or is given up (by each part, in its own time): its loan, if it still has it, may
    /// serve the next pass or go back ([`PassLoan::end`]).
    pub(in super::super) fn pass_done(&self, generation: u64) {
        if let Some(loan) = self.pass.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            loan.end(generation);
        }
    }

    /// Forgets the loan of a pass that has read its rows, for its VRAM to go back; `false`
    /// when a pass that has not read them holds the loan.
    pub(in super::super) fn forget_done_pass(&self) -> bool {
        let mut pass = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        if pass.as_ref().is_some_and(|loan| !loan.done) {
            return false;
        }
        *pass = None;
        true
    }

    /// Whether a pass holds a loan.
    pub(in super::super) fn has_pass_loan(&self) -> bool {
        self.pass.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
}

/// A micro-batch of a pass as a step of its own.
struct Micro<B: MixtureGpu = Cuda> {
    segments: [Segment; 1],
    tokens: Vec<u32>,
    record: StepRecord,
    replay: Vec<std::ops::Range<u32>>,
    plan: MicroPlan<B>,
    /// Its rows' rotary positions where they are not their cells (a prompt with images;
    /// empty otherwise), and the rows the runtime staged for its image cells, which the part
    /// that embeds copies over the gathered ones.
    rotary: Vec<[i32; 4]>,
    splices: Vec<rows::Splice>,
    /// Its first row in the step, and its rows.
    first: u32,
    rows: u32,
}

/// A pass on one device part: its micro-batches and where it is.
pub(super) struct PassRun<B: MixtureGpu = Cuda> {
    key: PassKey,
    /// The loan's number of the pass ([`Flow::pass_generation`]).
    generation: u64,
    /// The checkpoints inside the pass: the row of the step each is at, and its place.
    saves: Vec<(u32, u32)>,
    micro: Vec<Micro<B>>,
    /// The step of all the rows, for the rounds of the experts, with its segments and tokens.
    span: StepRecord,
    segments: Vec<Segment>,
    tokens: Vec<u32>,
    /// The picks of a layer of all rows, as the host reads them.
    picks: Arc<SpanPicks<B>>,
    /// The rows of the n-gram table of all rows, read when the pass starts (a step that
    /// runs while the pass is paused asks for its own).
    fetched: Option<Vec<u8>>,
    /// The rows of a full chunk of the pass (`chunk_rows` of its micro-batches' width).
    chunk: u32,
    /// The groups of the pass's chunks, and the one this part is on.
    groups: Vec<PassGroup>,
    group: usize,
    /// Where the pass goes on: the layer of the part and the micro-batch of it.
    layer: usize,
    next: usize,
    /// By layers: the micro-batches whose residual this part has received from the device
    /// before, and those it has handed over to the next.
    received: usize,
    sent: usize,
    /// The end of the current group's micro-batches has run on this part (its outputs are
    /// written to the pass's rows) and the group's rows are ready to hand over.
    ended: bool,
    /// This part's share of the pass is done (a part before the last waits for the others).
    done: bool,
    /// The layer of the part whose experts the pass has guessed last.
    guessed: Option<usize>,
}

impl<B: MixtureGpu> PassRun<B> {
    /// The pass reads the rows of `key`.
    pub(super) fn is(&self, key: &PassKey) -> bool {
        self.key.same(key)
    }
}

impl<B: MixtureGpu> MixtureDevice<B> {
    /// The pass the step is, if it is one: a step of one prompt wider than the parts' own
    /// scratch, on a model that reads such prompts layer by layer; and a step of one prompt of
    /// the own rows that reads K and V in host memory ([`MixtureDevice::stages_far`]).
    pub(super) fn pass_of(&self, step: &StepContext<'_, B>) -> Result<Option<PassKey>, ModelError> {
        let record = &step.record;
        let rows = record.rows();
        if self.flow.pass_rows == 0 || record.drafts_only() {
            return Ok(None);
        }
        if rows <= self.flow.own_rows {
            let segment = record.segment(0);
            let key = PassKey { slot: segment.slot, pos0: segment.pos0, rows, cuts: Vec::new() };
            // A paused pass of the own rows goes on as the pass it began as, whatever the
            // pages beyond VRAM are now: they can all be freed between its pieces, and a step
            // of its rows that is no pass would begin them again over a state in the middle of
            // the pass. A step between the pieces of another pass leaves that pass its loan.
            return Ok(match self.flow.pass_waiting(&key) {
                Some(true) => Some(key),
                Some(false) => None,
                None => self.stages_far(step).then_some(key),
            });
        }
        if record.segments() != 1 || record.drafter(0).is_some() {
            return Err(invalid(format!(
                "a step of {rows} rows in {} segments; a step wider than {} rows reads one prompt",
                record.segments(),
                self.flow.own_rows
            )));
        }
        let segment = record.segment(0);
        if !segment.direct || rows > self.flow.pass_rows {
            return Err(invalid(format!(
                "a step of {rows} rows; prompts are read layer by layer in steps of up to {}",
                self.flow.pass_rows
            )));
        }
        // The checkpoints the conductor names inside the rows: the pass cuts its
        // micro-batches there and saves each layer's state as it goes past.
        let mut cuts: Vec<u32> = (0..record.inner_saves())
            .map(|i| record.inner_save(i))
            .filter(|s| s.slot == segment.slot)
            .map(|s| s.position.saturating_sub(segment.pos0 as u32))
            .collect();
        cuts.sort_unstable();
        if cuts.iter().any(|c| *c < 16 || *c + 16 > rows) {
            return Err(invalid(format!("checkpoints at rows {cuts:?} of a pass of {rows}")));
        }
        Ok(Some(PassKey { slot: segment.slot, pos0: segment.pos0, rows, cuts }))
    }

    /// Whether a step of the parts' own rows runs as a pass of one micro-batch, for the copy
    /// of each layer's far K and V that a pass keeps on its loan (#195): a step of one prompt of
    /// more rows than a pass's micro-batch takes at least, while pages in use lie in host
    /// memory. On its own scratch such a step's attention reads the far cells its indexer picks
    /// over the link, every row its own cells: 1.8 times the time of a step with them in VRAM
    /// at 32k cells and 2.2 times at 128k (512 rows, the 35B on the RTX 4070), and a short turn
    /// after a 30k history took 1.03 s against 0.78 s with its first pages in VRAM (2026-12-06).
    /// The copy reads each far cell of a layer once, for all rows. Steps of a few rows (decode,
    /// drafts) read their cells in place: they read fewer than the copy would move. A step that
    /// saves checkpoints inside its rows, of several sequences or with a drafter's rows runs on
    /// its own scratch as before. So does a step that comes between the pieces of a paused
    /// pass: that pass keeps its loan, which this step's would take (2026-12-09: the paused
    /// pass then began again, and the engine failed with the n-gram feed past its rows); and a
    /// paused pass of the own rows goes on as a pass without asking this again
    /// ([`MixtureDevice::pass_of`]).
    fn stages_far(&self, step: &StepContext<'_, B>) -> bool {
        let record = &step.record;
        if record.rows() < 2 * ares_gpu::MAX_BATCH
            || record.segments() != 1
            || record.drafter(0).is_some()
            || record.inner_saves() > 0
            || !record.segment(0).direct
        {
            return false;
        }
        self.flow.far_reach() > 0
    }

    /// Waits for the rows of the n-gram table of every row of the pass, once, on a part that
    /// holds the layer that reads them: at that layer, or before the pass pauses, because a
    /// step between the pieces asks for its own rows.
    fn fetch_rows(&mut self, run: &mut PassRun<B>) -> Result<(), ModelError> {
        if run.fetched.is_none() && self.part.ngram_layer().is_some() {
            run.fetched = Some(self.flow.await_rows()?);
        }
        Ok(())
    }

    /// Pauses the pass `run` (between two micro-batches, or before this part's first when the
    /// device before paused it): it goes on where it stopped in a later step. By layers, every
    /// parcel the device before has already sent is taken into the chunk buffer it belongs
    /// to (each chunk has its own), so the link is empty for the steps that run between the
    /// pieces, and a part before the last waits until the next device has taken everything it
    /// sent. A pause completes only when no parcel of the pass is in a link.
    fn pause_pass(
        &mut self,
        mut run: PassRun<B>,
        step: &StepContext<'_, B>,
    ) -> Result<Option<Logits>, ModelError> {
        self.flow.pass_paused.store(true, Ordering::Release);
        if self.by_layers && self.index + 1 < self.devices {
            self.flow.pass_stopped[self.index].store(true, Ordering::Release);
        }
        // Take every parcel the device before has sent, into its micro-batch's chunk
        // buffer, until it says it has stopped sending in this pause.
        if self.by_layers && self.index > 0 {
            let hop = self.index - 1;
            let started = Instant::now();
            loop {
                let sent = self.flow.pass_sent[hop].load(Ordering::Acquire);
                if run.received < sent {
                    let m = run.received;
                    if m >= run.micro.len() {
                        return Err(invalid(format!(
                            "parcel {m} of a pass of {} micro-batches",
                            run.micro.len()
                        )));
                    }
                    let from = step.links.receive(hop, step.stream)?;
                    let bytes = run.micro[m].rows as usize * self.wide as usize * 4;
                    // SAFETY: the parcel holds the residual of the micro-batch's rows, and
                    // its chunk's kept rows have room for them.
                    unsafe { step.stream.copy(self.part.pass_residual(m)?, from, bytes)? };
                    step.links.release(hop, step.stream)?;
                    self.flow.pass_released[hop].fetch_add(1, Ordering::AcqRel);
                    run.received += 1;
                    continue;
                }
                if self.flow.pass_stopped[hop].load(Ordering::Acquire) {
                    // The sender raises `stopped` after its last send of the pause: look at
                    // `sent` again after seeing it.
                    if run.received >= self.flow.pass_sent[hop].load(Ordering::Acquire) {
                        break;
                    }
                    continue;
                }
                self.flow.check(started, "the device before stopped a paused pass")?;
                self.flow.pump()?;
                std::hint::spin_loop();
            }
        }
        // Wait until the next device has taken every parcel this part sent.
        if self.by_layers && self.index + 1 < self.devices {
            let hop = self.index;
            let sent = self.flow.pass_sent[hop].load(Ordering::Acquire);
            let started = Instant::now();
            while self.flow.pass_released[hop].load(Ordering::Acquire) < sent {
                self.flow.check(started, "the next device took a paused pass's rows")?;
                self.flow.pump()?;
                std::hint::spin_loop();
            }
        }
        self.fetch_rows(&mut run)?;
        self.part.pass_pause();
        self.pass_run = Some(run);
        self.paused = true;
        Ok(None)
    }

    /// For tests: holds the last part of a split by layers after the first micro-batch of
    /// its first group until the engine has been asked something and the device before has
    /// filled the link with the next group's parcels ([`WorkerLag::LayersAwaitAsk`]).
    fn hold_layers_until_ask(
        &self,
        step: &StepContext<'_, B>,
        asked: u32,
    ) -> Result<(), ModelError> {
        let hop = self.index.saturating_sub(1);
        let started = Instant::now();
        let mut full = false;
        loop {
            let in_flight = self.flow.pass_sent[hop]
                .load(Ordering::Acquire)
                .saturating_sub(self.flow.pass_released[hop].load(Ordering::Acquire));
            if !full && in_flight >= PARCELS {
                full = true;
                self.flow.layers_lag_at.store(true, Ordering::Release);
            }
            if full && step.asks.load(Ordering::Acquire) as u32 != asked {
                return Ok(());
            }
            self.flow.check(started, "a test held the last part back in a pass")?;
            self.flow.pump()?;
            std::hint::spin_loop();
        }
    }

    /// For tests: holds the first part of a pass after the first micro-batch of its first
    /// group at its first layer until the engine has been asked something
    /// ([`WorkerLag::AwaitAsk`]).
    fn hold_until_ask(&self, step: &StepContext<'_, B>, asked: u32) -> Result<(), ModelError> {
        self.flow.hold_while("a test held a pass back until a request came", || {
            step.asks.load(Ordering::Acquire) as u32 == asked
        })
    }

    /// Drops what this part keeps of a pass that has ended or was given up meanwhile.
    pub(super) fn forget_ended_pass(&mut self) {
        if let Some(run) = &self.pass_run
            && !self.flow.pass_live(&run.key, run.generation)
        {
            self.pass_run = None;
            self.part.pass_close();
        }
    }

    /// Whether the step goes on with the pass this part paused (the same rows).
    pub(super) fn resumes(&self, key: Option<&PassKey>) -> bool {
        matches!((&self.pass_run, key), (Some(run), Some(key)) if run.is(key))
    }

    /// The record says the paused pass is given up: what this part keeps of it goes, and
    /// its loan with the next step that is no pass.
    pub(super) fn give_up_pass(&mut self) {
        if let Some(run) = self.pass_run.take() {
            self.part.pass_close();
            self.flow.pass_done(run.generation);
        }
    }

    /// Waits until the device has read the inbox buffer the next micro-batch takes, serving
    /// the store meanwhile, and gives up when another part failed or the step stood still
    /// ([`Flow::wait_for`]). The kernels before that copy can wait for the other device, and
    /// a part whose peer failed waited in the driver for them, its device at 100 % and the
    /// test after it waiting too (#67).
    fn wait_for_the_inbox(&self) -> Result<(), ModelError> {
        match self.part.pass_inbox_read() {
            Some(read) => self.flow.wait_for(read, "the device read a micro-batch's inbox"),
            None => Ok(()),
        }
    }

    /// The routers of the part's `moe`-th layer with experts have run for every micro-batch of the running
    /// group: the picks go to the host, from the part that routes.
    fn picks_to_host(
        &self,
        stream: &B::Stream,
        run: &PassRun<B>,
        moe: usize,
    ) -> Result<(), ModelError> {
        self.part.pass_routed(stream, moe)?;
        if self.routing.mixer.is_none() {
            let (host, copied) = run.picks.target();
            // SAFETY: the buffer holds the picks of the group's rows. The copies run
            // behind this layer's routers, which the device runs once the worker has
            // sent its output of the layer before: until then the buffer holds that
            // layer's picks, and no thread reads them any more (`SpanPicks`).
            unsafe { self.part.pass_record_to_host(moe, host, copied)? };
            run.picks.mark(moe);
        }
        self.flow.mark_enqueued(self.index, moe + 1);
        Ok(())
    }

    /// Runs the step as the pass `key` (the step's segments, tokens and wanted rows are in
    /// `self`), after everything a step does before its rows: from its start, or where it
    /// was paused. Pauses it between two micro-batches when the engine is asked something
    /// or the record's time for it has passed (after one micro-batch at least).
    pub(super) fn enqueue_pass(
        &mut self,
        step: &StepContext<'_, B>,
        key: PassKey,
        token: u32,
    ) -> Result<Option<Logits>, ModelError> {
        let begun = Instant::now();
        let asked = step.record.asked();
        let budget = step.record.pause_after();
        let stream = step.stream;
        let mut run = match self.pass_run.take().filter(|run| run.is(&key)) {
            // A part before the last that has handed its rows over waits for the others.
            Some(run) if run.done => {
                if self.by_layers && self.index + 1 < self.devices {
                    self.flow.pass_stopped[self.index].store(true, Ordering::Release);
                }
                self.pass_run = Some(run);
                return Ok(None);
            }
            Some(run) => {
                self.part.pass_resume(stream)?;
                run
            }
            None => {
                let (at, width, grouped) = self.flow.pass_at(self.index, &key)?;
                self.open_pass(step, key.clone(), at, width, grouped)?
            }
        };
        let n_layers = self.part.n_layers();
        let ngram_at = self.part.ngram_layer();
        // Both devices on every layer: the exchanges of a piece with the peer are numbered by
        // the pieces in the order they run, a block of eight each (the output of a layer's
        // experts crosses in the next layer's piece of the same micro-batch, first), and the
        // mixer decides for both whether a piece runs.
        let shared = self.routing.shared();
        let follows = self.routing.mixer.is_some();
        let micro_count = run.micro.len();
        let micro_n = micro_count as u64;
        let base = token.wrapping_mul(self.per_step).wrapping_add(1);
        let block =
            |i: usize, m: usize| base.wrapping_add(((i as u64 * micro_n + m as u64) * 8) as u32);
        let model_layers = self.model_layers;
        let mut n_out = 0u32;
        let mut ran = 0usize;
        while run.group < run.groups.len() {
            let group = run.groups[run.group].clone();
            self.part.pass_group(group.chunks.clone())?;
            // By layers: the residual of this group's micro-batches comes from the device
            // before, once it has run its layers for them (unless it paused the pass).
            if self.by_layers && self.index > 0 {
                let hop = self.index - 1;
                while run.received < group.micro.end {
                    let m = run.received;
                    if !self.flow.await_parcel(hop, m)? {
                        return self.pause_pass(run, step);
                    }
                    let from = step.links.receive(hop, stream)?;
                    let bytes = run.micro[m].rows as usize * self.wide as usize * 4;
                    // SAFETY: the parcel holds the residual of the micro-batch's rows, and its
                    // kept rows have room for them.
                    unsafe { stream.copy(self.part.pass_residual(m)?, from, bytes)? };
                    step.links.release(hop, stream)?;
                    self.flow.pass_released[hop].fetch_add(1, Ordering::AcqRel);
                    run.received += 1;
                }
            }
            // The rows of a pass pick nearly every expert of a layer (a row picks ten of 512),
            // and a layer's picks reach the host only when all its micro-batches have run:
            // what no tier holds of it is read ahead meanwhile, and what RAM holds goes up into
            // transit slots that are free, once the first micro-batches are on their way.
            let ahead = PASS_RING.min(group.micro.len());
            // The pass says how far it has got from its start (from where it stopped,
            // when it goes on), before its first micro-batch, which may wait long for
            // the drive.
            let before = run.received as u64 * self.part.layer_range().start as u64;
            let at = pass_share(
                &group,
                n_layers,
                run.layer,
                run.next - group.micro.start,
                before,
                micro_count,
                model_layers,
            );
            step.share.fetch_max(at, Ordering::Relaxed);
            while run.layer < n_layers {
                let i = run.layer;
                // A layer that this call runs from its first micro-batch to its experts' end
                // is timed (one that a pause cut in two is not).
                let layer_began = (run.next == group.micro.start).then(Instant::now);
                // The rows of the n-gram table arrive while the layers before theirs compute.
                if ngram_at == Some(i) && run.next == group.micro.start {
                    self.fetch_rows(&mut run)?;
                }
                // The step of all the pass's rows, for the layer's experts.
                macro_rules! span {
                    () => {
                        StepEnv {
                            trees: &[],
                            tree_parents: &[],
                            stream,
                            record: &run.span,
                            segments: &run.segments,
                            token,
                            tokens: &run.tokens,
                            ngram: None,
                            inbound: None,
                            xbase: 0,
                            pools: step.pages,
                            replay: &self.inputs.replay,
                        }
                    };
                }
                // Where router and experts read in front of the mixer, the routers of every
                // micro-batch run first: the link and the CPU then work while the device computes
                // the mixers, on what the picks name. From there to its experts' end the layer is
                // not paused.
                let routes_first = !shared && self.part.routes_first(i);
                let mut early: Option<(usize, Misses<B>)> = None;
                while run.next < group.micro.end {
                    let m = run.next;
                    let piece = i as u64 * micro_n + m as u64;
                    if follows {
                        if !self.flow.await_go(piece)? {
                            return self.pause_pass(run, step);
                        }
                    } else {
                        let asked_or_budget = (budget > 0
                            && begun.elapsed().as_millis() >= u128::from(budget))
                            || step.asks.load(Ordering::Acquire) as u32 != asked;
                        let paused = self.flow.pass_paused.load(Ordering::Acquire)
                            || (ran > 0 && asked_or_budget);
                        if paused && early.is_none() {
                            return self.pause_pass(run, step);
                        }
                        if self.flow.worker_lag == Some(WorkerLag::BetweenLooks) {
                            self.flow.hold_while("a test held the mixer for the worker", || {
                                !self.flow.between_looks.load(Ordering::Acquire)
                            })?;
                        }
                        self.flow.pass_go.store(piece + 1, Ordering::Release);
                    }
                    if let Some(moe) =
                        self.part.moe_of(i).filter(|_| routes_first && early.is_none())
                    {
                        debug_assert_eq!(m, group.micro.start, "a layer that is not paused inside");
                        for m in group.micro.clone() {
                            let micro = &run.micro[m];
                            let env = StepEnv {
                                trees: &[],
                                tree_parents: &[],
                                stream,
                                record: &micro.record,
                                segments: &micro.segments,
                                token,
                                tokens: &micro.tokens,
                                ngram: None,
                                inbound: None,
                                xbase: 0,
                                pools: step.pages,
                                replay: &micro.replay,
                            };
                            self.part.pass_route(&env, i, m)?;
                            self.flow.pump()?;
                        }
                        self.picks_to_host(stream, &run, moe)?;
                        let misses = begin_experts(
                            &mut self.part,
                            &self.flow,
                            self.index,
                            &span!(),
                            moe,
                            &group,
                            &self.routing,
                            &run.picks,
                            true,
                        )?;
                        early = Some((moe, misses));
                    }
                    let layer_no = self.part.layer_range().start + i;
                    let xbase = if shared {
                        self.part.pass_renumber(m, block(i, m));
                        block(i, m).wrapping_add(1).wrapping_sub(8 * layer_no as u32)
                    } else {
                        0
                    };
                    let micro = &mut run.micro[m];
                    // At the part's first layer the rows start from their embeddings, and an
                    // image's cells from the rows the runtime staged.
                    if i == 0 {
                        self.part.splice_rows(micro.splices.clone());
                    }
                    let ngram = match &run.fetched {
                        Some(rows) if ngram_at == Some(i) => {
                            let each = rows.len() / key.rows as usize;
                            let start = micro.first as usize * each;
                            Some(&rows[start..start + micro.rows as usize * each])
                        }
                        _ => None,
                    };
                    let env = StepEnv {
                        trees: &[],
                        tree_parents: &[],
                        stream,
                        record: &micro.record,
                        segments: &micro.segments,
                        token,
                        tokens: &micro.tokens,
                        ngram,
                        inbound: None,
                        xbase,
                        pools: step.pages,
                        replay: &micro.replay,
                    };
                    match &mut early {
                        // The wait for the inbox serves the layer's experts too.
                        Some((moe, misses)) => {
                            let began = Instant::now();
                            loop {
                                let read = match self.part.pass_inbox_read() {
                                    Some(read) => read.is_done()?,
                                    None => true,
                                };
                                let mut turn = Turn {
                                    part: &mut self.part,
                                    index: self.index,
                                    env: &span!(),
                                    routing: &self.routing,
                                    pass: true,
                                };
                                self.flow.advance(*moe, &mut turn, misses)?;
                                self.flow.pump()?;
                                if read {
                                    break;
                                }
                                self.flow.check(began, "the device read a micro-batch's inbox")?;
                                std::hint::spin_loop();
                            }
                        }
                        None => self.wait_for_the_inbox()?,
                    }
                    // Both devices on every layer: a worker has one buffer for the rows the mixer
                    // sends it. From the second layer on the mixer first waits for the worker's
                    // output of the layer before, which comes behind the worker's read of the
                    // micro-batch before. In the first layer there is none to wait for, and where the
                    // worker's thread was late the mixer wrote the rows of this micro-batch over
                    // those of the one before. Where the worker has recurrent heads in this layer the mixer
                    // waits for them and got one micro-batch ahead at most; otherwise nothing held it back
                    // at all.
                    let first_layer = shared && i == 0;
                    if first_layer && !follows && m > 0 {
                        let inputs = &self.flow.pass_inputs;
                        for worker in (0..self.devices).filter(|d| *d != self.index) {
                            let read =
                                self.flow.await_pass_read(inputs, worker, run.generation, m - 1)?;
                            stream.wait_event(&read)?;
                        }
                    }
                    if first_layer
                        && follows
                        && let Some(WorkerLag::Input(late)) = self.flow.worker_lag
                    {
                        self.part.read_input_late(late);
                    }
                    if self.flow.worker_lag == Some(WorkerLag::Copies) && (i, m) == (0, 0) {
                        self.part.hold_copies()?;
                    }
                    self.part.pass_layer(&env, i, m, &mut micro.plan)?;
                    if first_layer && follows && m + 1 < micro_count {
                        let read = B::Event::new(self.part.device())?;
                        read.record(stream)?;
                        let mut inputs =
                            self.flow.pass_inputs.lock().unwrap_or_else(|e| e.into_inner());
                        inputs.mark(self.index, run.generation, m, read);
                    }
                    // A checkpoint where this micro-batch ends: the layer's state there.
                    let end = micro.first + micro.rows;
                    if let Some(&(_, place)) = run.saves.iter().find(|(row, _)| *row == end) {
                        self.resume.save_layer(stream, &self.part, i, key.slot, place)?;
                    }
                    self.flow.pump()?;
                    run.next += 1;
                    ran += 1;
                    if self.flow.worker_lag == Some(WorkerLag::LayersAwaitAsk)
                        && self.by_layers
                        && self.index + 1 == self.devices
                        && run.group == 0
                        && i == 0
                        && run.next == group.micro.start + 1
                    {
                        self.hold_layers_until_ask(step, asked)?;
                    }
                    let lag = self.flow.worker_lag;
                    let awaits = [WorkerLag::AwaitAsk, WorkerLag::BetweenLooks, WorkerLag::Copies];
                    if lag.is_some_and(|lag| awaits.contains(&lag))
                        && self.flow.await_ask_armed.load(Ordering::Acquire)
                        && self.index == 0
                        && run.micro.len() > 1
                        && run.group == 0
                        && i == 0
                        && run.next == group.micro.start + 1
                    {
                        self.hold_until_ask(step, asked)?;
                    }
                    // The layer's experts are guessed once its first micro-batches are enqueued,
                    // as many as the ring of inboxes sends ahead: the uploads overlap the layer's
                    // micro-batches, whose inboxes the device's cores read (`Part::pass_enter`),
                    // so they do not queue behind them at the link's copy engine. Guessed before
                    // the layer, with the inbox on the copy engine, the uploads held the layer's
                    // first inbox back, and no kernel ran until they had all arrived (3.4 to 4.1 ms
                    // a layer of a 4K prompt on an RTX 4070; `docs/dev/experiments/qwen4-35b.md`,
                    // "The inbox by the cores").
                    // A layer without experts guesses those of the next that has some, so that
                    // the drive goes on.
                    // A layer whose routers ran first needs none.
                    let guess = self
                        .part
                        .next_moe(i)
                        .filter(|k| early.is_none() && run.guessed.is_none_or(|g| g < *k));
                    if let Some(k) = guess.filter(|_| run.next == group.micro.start + ahead) {
                        run.guessed = Some(k);
                        self.flow.guess_layer(self.index, k, group.rows, &self.routing)?;
                    }
                    // How far the pass has got, for the progress of its prompt: what this part
                    // has seen done, the layers of the parts before for the micro-batches it
                    // has received and its own.
                    let before = run.received as u64 * self.part.layer_range().start as u64;
                    let done = pass_share(
                        &group,
                        n_layers,
                        i,
                        m - group.micro.start + 1,
                        before,
                        micro_count,
                        model_layers,
                    );
                    step.share.fetch_max(done, Ordering::Relaxed);
                }
                let Some(moe) = self.part.moe_of(i) else {
                    run.layer += 1;
                    run.next = group.micro.start;
                    continue;
                };
                // Every micro-batch of the group has routed: the picks of its rows go to the
                // host, and the layer's experts run for all of them.
                let misses = match early.take() {
                    Some((_, mut misses)) => {
                        misses.all_enqueued();
                        misses
                    }
                    None => {
                        self.picks_to_host(stream, &run, moe)?;
                        begin_experts(
                            &mut self.part,
                            &self.flow,
                            self.index,
                            &span!(),
                            moe,
                            &group,
                            &self.routing,
                            &run.picks,
                            false,
                        )?
                    }
                };
                let mut turns = [Turn {
                    part: &mut self.part,
                    index: self.index,
                    env: &span!(),
                    routing: &self.routing,
                    pass: true,
                }];
                let mut layers = [misses];
                let what = "the experts of a layer of a pass were brought";
                self.flow.complete(moe, &mut turns, &mut layers, what)?;
                let found = layers[0].stats();
                self.flow.pump()?;
                if let Some(began) = layer_began
                    && self.by_layers
                    && counts_for(group.rows, run.chunk)
                {
                    let whole = run.groups.len() == 1;
                    self.flow.observe_stage(
                        self.index,
                        moe,
                        group.rows,
                        began.elapsed(),
                        &found,
                        whole,
                    );
                }
                run.layer += 1;
                run.next = group.micro.start;
            }
            // The last layer's output into every micro-batch's streams of the group, and the
            // logits of the rows that are wanted.
            if !run.ended {
                for m in group.micro.clone() {
                    let micro = &mut run.micro[m];
                    if shared {
                        self.part.pass_renumber(m, block(n_layers, m));
                    }
                    let env = StepEnv {
                        trees: &[],
                        tree_parents: &[],
                        stream,
                        record: &micro.record,
                        segments: &micro.segments,
                        token,
                        tokens: &micro.tokens,
                        ngram: None,
                        inbound: None,
                        xbase: 0,
                        pools: step.pages,
                        replay: &micro.replay,
                    };
                    self.wait_for_the_inbox()?;
                    // Both devices on every layer: the mixer has one buffer for the worker's
                    // shares that arrive, and the shares of the last layer's output follow each
                    // other with nothing in between, so each waits until the mixer has read the
                    // one before (GitHub issue #72: only the MTP block reads those rows, and it
                    // followed a mix of two micro-batches' outputs).
                    if let Some(mixer) = self.routing.mixer.filter(|_| m > 0) {
                        let reads = &self.flow.pass_reads;
                        let read =
                            self.flow.await_pass_read(reads, mixer, run.generation, m - 1)?;
                        stream.wait_event(&read)?;
                    }
                    n_out += self.part.pass_end(&env, m, &mut micro.plan)?;
                    if shared && !follows && m + 1 < micro_count {
                        let read = B::Event::new(self.part.device())?;
                        read.record(stream)?;
                        let mut reads =
                            self.flow.pass_reads.lock().unwrap_or_else(|e| e.into_inner());
                        reads.mark(self.index, run.generation, m, read);
                    }
                }
                run.ended = true;
            }
            // By layers: the residual of every micro-batch of the group goes to the next
            // device, two parcels at a time, before this device goes on with the next group.
            if self.by_layers && self.index + 1 < self.devices {
                let hop = self.index;
                while run.sent < group.micro.end {
                    let m = run.sent;
                    if self.flow.pass_paused.load(Ordering::Acquire) {
                        return self.pause_pass(run, step);
                    }
                    if !self.flow.await_room(hop, m)? {
                        return self.pause_pass(run, step);
                    }
                    if self.flow.pass_paused.load(Ordering::Acquire) {
                        return self.pause_pass(run, step);
                    }
                    let values = run.micro[m].rows * self.wide;
                    step.links.send(hop, stream, self.part.pass_residual(m)?, values)?;
                    self.flow.pass_sent[hop].fetch_add(1, Ordering::AcqRel);
                    run.sent += 1;
                }
            }
            run.group += 1;
            run.layer = 0;
            run.ended = false;
            run.guessed = None;
            if run.group < run.groups.len() {
                run.next = run.groups[run.group].micro.start;
                if self.by_layers && self.routing.mixer.is_none() {
                    let rows = run.groups[run.group].rows;
                    run.picks.reset(rows, self.flow.top_k);
                }
            }
        }
        // By layers: this part's share is done; it waits until the pass is.
        if self.by_layers && self.index + 1 < self.devices {
            self.part.pass_pause();
            self.flow.pass_stopped[self.index].store(true, Ordering::Release);
            run.done = true;
            self.pass_run = Some(run);
            return Ok(None);
        }
        // The MTP block follows the rows micro-batch by micro-batch, as it follows steps;
        // the next step follows the last one, whose residual is copied to the own scratch.
        let last = run.micro.len() - 1;
        if let Some(block) = &mut self.mtp {
            let direct = |_: u32, _: u32| None;
            for (m, micro) in run.micro.iter().enumerate() {
                if m > 0 {
                    // The block sends its records from page-locked buffers that a step's
                    // following and its newest cells use once each: the micro-batch before
                    // has to have taken them.
                    self.flow.wait_until_idle(stream, "the MTP block followed a pass's rows")?;
                    block.follow(stream, &direct, self.part.pass_residual(m - 1)?)?;
                    // A checkpoint where the micro-batch before ends: the block's state there.
                    if let Some(&(_, place)) = run.saves.iter().find(|(row, _)| *row == micro.first)
                    {
                        self.resume.save_block(stream, key.slot, place)?;
                    }
                }
                block.set_rotary(micro.rotary.clone());
                block.step(stream, &micro.segments, &micro.tokens, &micro.replay, None, false)?;
            }
        }
        if self.mtp.is_some() {
            let residual = self.part.pass_residual(last)?;
            self.residual =
                Some(self.part.keep_residual(stream, residual, run.micro[last].rows)?);
        }
        // Where the logits lie, before the scratch goes back to the part's own: they are in
        // the scratch the micro-batches ran on, which the loan keeps until the next step.
        let logits = (n_out > 0 && self.part.has_head()).then(|| self.part.head_logits());
        self.part.pass_close();
        self.flow.pass_completed.store(run.generation, Ordering::Release);
        Ok(logits.map(|ptr| Logits { ptr, stride: self.n_vocab, first_token: 0 }))
    }

    /// Opens the pass `key` on the part, its rows kept at `at`: the micro-batches as steps of
    /// their own, with their attention plans.
    fn open_pass(
        &mut self,
        step: &StepContext<'_, B>,
        key: PassKey,
        at: PassAt,
        width: u32,
        grouped: bool,
    ) -> Result<PassRun<B>, ModelError> {
        let stream = step.stream;
        let micro = micro_batches_at(key.rows, width, self.flow.own_rows, &key.cuts);
        let groups = groups_of(&at, &micro, grouped && self.by_layers && self.devices > 1)?;
        self.part.pass_open(
            stream,
            &self.inputs.segments,
            &self.inputs.replay,
            step.pages,
            at,
            &micro,
        )?;
        let replay = !self.inputs.replay.is_empty();
        let segment = self.inputs.segments[0];
        // The rows of the step's image cells, which the micro-batch of each row embeds.
        let splices = rows::image_splices(&step.record, step.image_stage, self.part.n_embd());
        let mut steps = Vec::with_capacity(micro.len());
        for &(first, rows) in &micro {
            let segments =
                [Segment { row0: 0, n_rows: rows, pos0: segment.pos0 + first as i32, ..segment }];
            let tokens = self.inputs.tokens[first as usize..(first + rows) as usize].to_vec();
            let wanted: Vec<u32> = self
                .out_rows
                .iter()
                .filter(|r| (first..first + rows).contains(r))
                .map(|r| r - first)
                .collect();
            let rotary = match self.inputs.rotary.is_empty() {
                true => Vec::new(),
                false => self.inputs.rotary[first as usize..(first + rows) as usize].to_vec(),
            };
            let at = (!rotary.is_empty()).then_some(rotary.as_slice());
            let mut record = StepRecord::new(&segments, &tokens, at, &wanted)?;
            if replay {
                record.mark_replay(0)?;
            }
            let splices = rows::splices_within(&splices, first, rows, self.part.n_embd());
            let replay: Vec<std::ops::Range<u32>> =
                if replay { std::iter::once(0..rows).collect() } else { Vec::new() };
            let env = StepEnv {
                trees: &[],
                tree_parents: &[],
                stream,
                record: &record,
                segments: &segments,
                token: 0,
                tokens: &tokens,
                ngram: None,
                inbound: None,
                xbase: 0,
                pools: step.pages,
                replay: &replay,
            };
            let plan = self.part.pass_plan(&env)?;
            steps.push(Micro {
                segments,
                tokens,
                record,
                replay,
                plan,
                rotary,
                splices,
                first,
                rows,
            });
        }
        let wanted_elsewhere = self.out_rows.iter().any(|r| *r < micro[micro.len() - 1].0);
        if wanted_elsewhere {
            return Err(invalid("a prompt read layer by layer wants logits only of its last rows"));
        }
        let rotary = (!self.inputs.rotary.is_empty()).then_some(self.inputs.rotary.as_slice());
        let mut span =
            StepRecord::new(&self.inputs.segments, &self.inputs.tokens, rotary, &self.out_rows)?;
        if replay {
            span.mark_replay(0)?;
        }
        let top_k = self.flow.top_k;
        let picks = match self.routing.mixer {
            // A worker reads the picks the mixer's router made, which the mixer's thread
            // makes room for when it opens the pass.
            Some(_) => self.flow.await_picks(self.flow.pass_generation())?,
            None => {
                // Taken when the part was opened, for the widest pass.
                let picks = match &self.picks {
                    Some(picks) if picks.holds(key.rows, top_k) => picks.clone(),
                    _ => {
                        return Err(invalid(format!(
                            "a pass of {} rows; the part was opened for {}",
                            key.rows, self.flow.pass_rows
                        )));
                    }
                };
                let rows = groups.first().map_or(key.rows, |group| group.rows);
                picks.reset(rows, top_k);
                *self.flow.pass_picks.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((self.flow.pass_generation(), picks.clone()));
                picks
            }
        };
        // The checkpoints inside the pass: the row each is at and its place. What the n-gram
        // feed keeps of the sequence there goes into the place now.
        let saves: Vec<(u32, u32)> = (0..step.record.inner_saves())
            .map(|i| step.record.inner_save(i))
            .filter(|s| s.slot == key.slot)
            .map(|s| (s.position - key.pos0 as u32, s.place))
            .collect();
        if self.drives_ngram {
            for &(row, place) in &saves {
                let position = key.pos0 as u32 + row;
                let bytes =
                    self.flow.lock_ngram().saved_at(position, &self.inputs.tokens[..row as usize]);
                self.resume.save_host(key.slot, place, &bytes)?;
            }
        }
        Ok(PassRun {
            key,
            generation: self.flow.pass_generation(),
            saves,
            micro: steps,
            span,
            segments: self.inputs.segments.clone(),
            tokens: self.inputs.tokens.clone(),
            picks,
            fetched: None,
            chunk: self.flow.pass_sizes.first().map_or(0, |sizes| sizes.chunk_rows(width)),
            groups,
            group: 0,
            layer: 0,
            next: 0,
            received: 0,
            sent: 0,
            ended: false,
            done: false,
            guessed: None,
        })
    }
}

/// Begins the routed experts of the `layer`-th layer with experts of `part` (the `index`-th) for the
/// rows of `group`, whose picks reach the host in `picks`: [`Misses`] over the rows (`env` is the step
/// of all of them), which [`Flow::advance`] and [`Flow::complete`] take on. `ahead`: they run beside
/// micro-batches that are still to be enqueued ([`Misses::all_enqueued`]).
#[allow(clippy::too_many_arguments)]
fn begin_experts<B: MixtureGpu>(
    part: &mut Part<B>,
    flow: &Flow<B>,
    index: usize,
    env: &StepEnv<'_, B>,
    layer: usize,
    group: &PassGroup,
    routing: &Routing,
    picks: &Arc<SpanPicks<B>>,
    ahead: bool,
) -> Result<Misses<B>, ModelError> {
    // A worker computes its experts of the picks the mixer's router made.
    let relay = routing.mixer.is_some();
    if let Some(lag) = flow.worker_lag.filter(|_| relay) {
        flow.hold_worker(lag, layer, part.n_moes(), picks)?;
    }
    let feed = flow.lock_feed();
    let owned = |expert: u32| routing.owns(layer, expert);
    let (first, rows, picks) = (group.first, group.rows, picks.clone());
    let span = (first, rows);
    Ok(Misses::begin_pass(part, env, &feed, index, layer, span, picks, relay, ahead, &owned)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step gives a paused pass up and reads another prompt as a pass. Each part gives the
    /// old pass up in its own time, and the first to begin the step lends the loan to the new
    /// pass (`Flow::lend_pass` takes a done loan that the new rows fit in). In either order the
    /// new pass keeps a live loan. Until 2026-12-01 a part that came late marked whatever loan
    /// there was done, the new pass's too: once it paused, it began again from its first
    /// layer. That `Flow::pass_done` now takes the pass's number keeps the call from going
    /// back to marking any loan.
    #[test]
    fn a_part_that_gives_a_pass_up_late_leaves_the_loan_to_the_pass_that_has_it_now() {
        let key = |pos0| PassKey { slot: 0, pos0, rows: 100, cuts: Vec::new() };
        let (old, new) = (key(0), key(100));
        let paused = || PassLoan {
            key: old.clone(),
            generation: 1,
            held: Vec::new(),
            top: Vec::new(),
            at: Vec::new(),
            width: 512,
            grouped: true,
            done: false,
        };
        let placed =
            || PassPlaced { at: Vec::new(), held: Vec::new(), top: Vec::new(), width: 512 };
        // The second part gives up after the first has begun the step and lent.
        let mut loan = paused();
        loan.end(1);
        assert!(loan.done && !loan.live(&old, 1));
        loan.lend_to(&new, placed(), true, 2);
        loan.end(1);
        assert!(loan.live(&new, 2));
        // Both give up before the step begins.
        let mut loan = paused();
        loan.end(1);
        loan.end(1);
        loan.lend_to(&new, placed(), true, 2);
        assert!(loan.live(&new, 2));
        // The new pass, once it has read its rows, lets its loan go.
        loan.end(2);
        assert!(!loan.live(&new, 2));
    }

    /// A pass longer than the lent scratch is tried at the lent width and then at the own
    /// rows (the slots may lend less than they did at load); a shorter one, or a model
    /// without lent micro-batches, has the own rows alone.
    #[test]
    fn a_wide_pass_falls_back_to_the_own_rows() {
        assert_eq!(widths_to_try(512, 8192, 20000), vec![8192, 512]);
        assert_eq!(widths_to_try(512, 8192, 8192), vec![512]);
        assert_eq!(widths_to_try(512, 8192, 600), vec![512]);
        assert_eq!(widths_to_try(512, 512, 20000), vec![512]);
    }

    #[test]
    fn a_pass_spans_the_most_rows_that_fit() {
        assert_eq!(pass_span(512, 32768, |rows| rows <= 40000), 32768);
        assert_eq!(pass_span(512, 32768, |rows| rows <= 20000), 20000);
        assert_eq!(pass_span(512, 32768, |_| false), 512);
        assert_eq!(pass_span(512, 256, |_| true), 512);
    }

    fn pass_at(rows: &[u32]) -> PassAt {
        let mut first = 0;
        let chunks = rows
            .iter()
            .map(|&rows| {
                let chunk = crate::mixture::part::ChunkAt {
                    first,
                    rows,
                    r: ares_gpu::DevicePtr::NULL,
                    out: ares_gpu::DevicePtr::NULL,
                    inj: ares_gpu::DevicePtr::NULL,
                    xf16: ares_gpu::DevicePtr::NULL,
                    record: ares_gpu::DevicePtr::NULL,
                    sum: ares_gpu::DevicePtr::NULL,
                };
                first += rows;
                chunk
            })
            .collect();
        let null = ares_gpu::DevicePtr::NULL;
        PassAt { chunks, hidden: null, hidden_bytes: 0, plan: null, pairs: 0, far_stage: None }
    }

    #[test]
    fn groups_cover_whole_chunks_and_keep_a_small_last_chunk_with_the_one_before() {
        let at = pass_at(&[8, 8, 8]);
        let micro = [(0, 8), (8, 8), (16, 8)];
        let groups = groups_of(&at, &micro, true).unwrap();
        assert_eq!(
            groups,
            [
                PassGroup { chunks: 0..1, micro: 0..1, first: 0, rows: 8 },
                PassGroup { chunks: 1..2, micro: 1..2, first: 8, rows: 8 },
                PassGroup { chunks: 2..3, micro: 2..3, first: 16, rows: 8 },
            ]
        );
        // A pass that is not handed over in groups (read whole, or no split by layers) is
        // one group of all the chunks.
        let groups = groups_of(&at, &micro, false).unwrap();
        assert_eq!(groups, [PassGroup { chunks: 0..3, micro: 0..3, first: 0, rows: 24 }]);
        // Several micro-batches in a chunk.
        let at = pass_at(&[16, 8]);
        let micro = [(0, 8), (8, 8), (16, 8)];
        let groups = groups_of(&at, &micro, true).unwrap();
        assert_eq!(
            groups,
            [
                PassGroup { chunks: 0..1, micro: 0..2, first: 0, rows: 16 },
                PassGroup { chunks: 1..2, micro: 2..3, first: 16, rows: 8 },
            ]
        );
        // A last chunk under a quarter of the one before joins it; one at a quarter does not.
        let at = pass_at(&[8192, 8192, 300]);
        let micro = [(0, 8192), (8192, 8192), (16384, 300)];
        let groups = groups_of(&at, &micro, true).unwrap();
        assert_eq!(
            groups,
            [
                PassGroup { chunks: 0..1, micro: 0..1, first: 0, rows: 8192 },
                PassGroup { chunks: 1..3, micro: 1..3, first: 8192, rows: 8492 },
            ]
        );
        let at = pass_at(&[8192, 8192, 3000]);
        let micro = [(0, 8192), (8192, 8192), (16384, 3000)];
        assert_eq!(groups_of(&at, &micro, true).unwrap().len(), 3);
    }

    /// A pass handed over in groups has a group a chunk; read whole it is one group of all its
    /// chunks, whatever the chunks are.
    #[test]
    fn chunks_form_groups_of_one_when_handed_over_and_one_group_when_read_whole() {
        // One group of the first `end` chunks (a one-element array of a range is a lint).
        let first = |end: usize| vec![Range { start: 0, end }];
        assert_eq!(chunk_groups(&[8192, 8192, 8192], true), [0..1, 1..2, 2..3]);
        assert_eq!(chunk_groups(&[8192, 8192, 8192], false), first(3));
        assert_eq!(chunk_groups(&[8192, 8192, 300], true), [0..1, 1..3]);
        assert_eq!(chunk_groups(&[8192, 8192, 300], false), first(3));
        assert_eq!(chunk_groups(&[8192], true), first(1));
        assert!(chunk_groups(&[], true).is_empty() && chunk_groups(&[], false).is_empty());
    }

    #[test]
    fn a_pass_whose_chunks_do_not_cover_its_micro_batches_is_refused() {
        let at = pass_at(&[8]);
        assert!(groups_of(&at, &[(0, 4)], true).is_err());
        assert!(groups_of(&at, &[(0, 8), (8, 8)], true).is_err());
    }

    #[test]
    fn a_passes_progress_counts_what_each_part_has_seen_done() {
        let micro: Vec<(u32, u32)> = (0..64).map(|i| (i * 512, 512)).collect();
        let at = pass_at(&[8192, 8192, 8192, 8192]);
        let groups = groups_of(&at, &micro, true).unwrap();
        assert_eq!(groups.len(), 4);
        // The first device (36 of 40 layers) has run 16 micro-batches through 35 layers and
        // one more: it has seen 36 * 16 + 16 = 592 of 2560 done, not 88 %.
        let first = pass_share(&groups[0], 36, 35, 16, 0, 64, 40);
        assert_eq!(first, ares_runtime::share_of(576, 2560));
        // In its second group it counts its own layers of the group before, not all the
        // model's: 16 * 36 + 20 * 16 = 896 of 2560 (35 %), where the model's layers would
        // give 16 * 40 + 20 * 16 = 960.
        let ahead = pass_share(&groups[1], 36, 20, 0, 0, 64, 40);
        assert_eq!(ahead, ares_runtime::share_of(896, 2560));
        // The next device (4 layers) has received the first group's 16 micro-batches, which
        // the 36 layers before it have run: 576 done before it runs a layer. The device
        // ahead's second group does not count for it.
        let behind = pass_share(&groups[0], 4, 0, 0, 16 * 36, 64, 40);
        assert_eq!(behind, ares_runtime::share_of(576, 2560));
        assert!(ahead > behind);
        // The first group done on all the model's layers is a quarter, and the next group
        // starts where it ended.
        let done = pass_share(&groups[0], 4, 4, 0, 16 * 36, 64, 40);
        assert_eq!(done, ares_runtime::share_of(640, 2560));
        assert_eq!(pass_share(&groups[1], 4, 0, 0, 16 * 36, 64, 40), done);
    }
}
