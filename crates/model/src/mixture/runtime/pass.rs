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

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ares_gpu::{Segment, StepRecord};
use ares_runtime::{Logits, ModelError, SequenceFault, StepContext};

use super::super::feed::Feed;
use super::super::flow::{Flow, Routing, Turn};
use super::super::invalid;
use super::super::misses::{Misses, SpanPicks};
use super::super::options::WorkerLag;
use super::super::part::{
    MicroPlan, Part, PassAt, PassLayout, PassSizes, StepEnv, chunk_rows, chunks_of,
    micro_batches_at,
};
use super::device::Qwen4ExpDevice;
use super::stream::{LayerRate, PassClock, streams};
use crate::blocks::rows;
use crate::mixture::backend::prelude::*;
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
    at: Vec<PassAt>,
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
    /// rows lie at `at`.
    fn lend_to(&mut self, key: &PassKey, at: Vec<PassAt>, generation: u64) {
        self.key = key.clone();
        self.at = at;
        self.done = false;
        self.generation = generation;
    }

    /// Whether the pass `key` numbered `generation` holds the loan and has not read all its
    /// rows.
    fn live(&self, key: &PassKey, generation: u64) -> bool {
        self.key.same(key) && self.generation == generation && !self.done
    }
}

/// The parcels a split by layers hands the residual over in (`Model::links`).
pub(super) const PARCELS: usize = super::super::placement::PARCELS;

/// The rows of a pass of `rows` rows on parts whose own scratch holds `own` rows: its
/// micro-batches and the rows of each of its chunks.
fn shape_of(rows: u32, own: u32, cuts: &[u32]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let micro = micro_batches_at(rows, own, cuts);
    let chunks = chunks_of(&micro, chunk_rows(own))
        .into_iter()
        .map(|range| micro[range].iter().map(|(_, n)| n).sum())
        .collect();
    (micro, chunks)
}

/// Whether a pass of `rows` rows on parts whose own scratch holds `own` rows keeps them in
/// what each device can lend (`lendable`, per device the bytes of each piece), for parts that
/// keep `sizes`, beside a copy of `far_slots` far slots of a layer where a part has them.
pub(super) fn pass_fits(
    sizes: &[PassSizes],
    lendable: &[Vec<u64>],
    own: u32,
    rows: u32,
    far_slots: u32,
) -> bool {
    let (_, chunks) = shape_of(rows, own, &[]);
    sizes.iter().zip(lendable).all(|(s, l)| PassLayout::new(s, &chunks, l, far_slots).is_some())
}

/// The bytes of each piece of a loan that a pass of `rows` rows without cuts keeps on a part
/// that keeps `sizes`, in what its device can lend (`lendable`), beside a copy of `far_slots`
/// far slots; `None` when it does not fit.
pub(super) fn pass_held(
    sizes: &PassSizes,
    lendable: &[u64],
    own: u32,
    rows: u32,
    far_slots: u32,
) -> Option<Vec<u64>> {
    let (_, chunks) = shape_of(rows, own, &[]);
    PassLayout::new(sizes, &chunks, lendable, far_slots).map(|layout| layout.held)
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
            && let Some(at) = self.place_pass(feed, key, &loan.held, false, far_slots)?
        {
            loan.lend_to(key, at, self.pass_count.fetch_add(1, Ordering::AcqRel) + 1);
            self.pass_sent.store(0, Ordering::Release);
            self.pass_released.store(0, Ordering::Release);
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
        self.pass_sent.store(0, Ordering::Release);
        self.pass_released.store(0, Ordering::Release);
        self.pass_go.store(0, Ordering::Release);
        let lendable: Vec<Vec<u64>> =
            (0..self.pass_sizes.len()).map(|d| feed.store.lendable_pieces(d)).collect();
        let at = self.place_pass(feed, key, &lendable, true, far_slots)?.ok_or_else(|| {
            invalid(format!("the expert slots cannot lend for a prompt of {} rows", key.rows))
        })?;
        let held = (0..self.pass_sizes.len())
            .map(|d| {
                let (_, chunks) = shape_of(key.rows, self.own_rows, &key.cuts);
                PassLayout::new(&self.pass_sizes[d], &chunks, &lendable[d], far_slots)
                    .map(|layout| layout.held)
                    .unwrap_or_default()
            })
            .collect();
        let generation = self.pass_count.fetch_add(1, Ordering::AcqRel) + 1;
        *current = Some(PassLoan { key: key.clone(), generation, held, at, done: false });
        Ok(fault)
    }

    /// Lays the rows of the pass `key` out in `pieces` (per device, the bytes of each piece
    /// of its loan as the store orders them), beside a copy of `far_slots` far slots of a
    /// layer, and, with `lend`, lends them; returns where each part keeps the rows, or `None`
    /// when they do not fit.
    fn place_pass(
        &self,
        feed: &mut Feed<B>,
        key: &PassKey,
        pieces: &[Vec<u64>],
        lend: bool,
        far_slots: u32,
    ) -> Result<Option<Vec<PassAt>>, ModelError> {
        let (_, chunks) = shape_of(key.rows, self.own_rows, &key.cuts);
        let mut layouts = Vec::with_capacity(self.pass_sizes.len());
        for (sizes, pieces) in self.pass_sizes.iter().zip(pieces) {
            match PassLayout::new(sizes, &chunks, pieces, far_slots) {
                Some(layout) => layouts.push(layout),
                None => return Ok(None),
            }
        }
        let started = Instant::now();
        let mut placed = Vec::with_capacity(layouts.len());
        for (device, layout) in layouts.iter().enumerate() {
            if lend {
                while feed
                    .store
                    .lend_pieces(device, &layout.held)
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
            // the last slots of its pool.
            let loans = feed.store.scratch_loans(device).unwrap_or_default();
            let starts = PassLayout::starts(&pieces[device]);
            let mut map = Vec::with_capacity(loans.len());
            let mut loans = loans.iter();
            for (k, bytes) in pieces[device].iter().enumerate() {
                let lent = if lend { layout.held.get(k).copied().unwrap_or(0) } else { *bytes };
                if lent == 0 {
                    continue;
                }
                let loan =
                    loans.next().ok_or_else(|| invalid("a piece of a pass without its loan"))?;
                let (base, _) = feed.store.device(device).pool(loan.pool);
                map.push((starts[k], base.offset(u64::from(loan.first) * loan.stride)));
            }
            let pieces = super::Pieces(map);
            placed.push(layout.place(|offset| pieces.address(offset)));
        }
        Ok(Some(placed))
    }

    /// Where part `index` keeps the rows of the pass of the step being begun.
    fn pass_at(&self, index: usize, key: &PassKey) -> Result<PassAt, ModelError> {
        let current = self.pass.lock().unwrap_or_else(|e| e.into_inner());
        let loan = current
            .as_ref()
            .filter(|l| l.key.same(key))
            .ok_or_else(|| invalid("no loan for the pass"))?;
        loan.at
            .get(index)
            .cloned()
            .ok_or_else(|| invalid(format!("no rows of the pass on part {index}")))
    }

    /// The next layer of a pass of `rows` rows (`layer` of the model, on part `index`): the
    /// experts the part computes and no tier holds are read ahead into staging, as far as the
    /// store's half of it for guesses goes, and those the RAM tier holds go up into the
    /// transit slots the layer before leaves free, while its micro-batches run. They count as a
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
        let at = feed.layout().store_layer(index, layer);
        if !feed.has_transit(at) {
            return Ok(());
        }
        let n = feed.layout().shapes[at].n_experts;
        let owned = |e: &u32| routing.owns(layer, *e);
        let experts: Vec<u32> = (0..n).filter(owned).collect();
        let each = (u64::from(rows) * u64::from(self.top_k) / u64::from(n.max(1))).max(1);
        let named = vec![u32::try_from(each).unwrap_or(u32::MAX); experts.len()];
        feed.store.transit_guess(at, &experts, Some(&named)).map_err(|e| invalid(e.to_string()))
    }

    /// Layer `layer` of the model, on part `index`, in a pass of `rows` rows (#304): when the
    /// link brings every expert the part computes that the RAM tier holds and VRAM does not in
    /// the time a layer of the pass computes on the part's device (`rate`, timed by the pass,
    /// [`super::stream`]), they go up into transit now, ahead of the layer's record, which will
    /// name nearly all of them. Returns whether they do.
    pub(super) fn stream_layer(
        &self,
        index: usize,
        layer: usize,
        rows: u32,
        rate: Option<LayerRate>,
        routing: &Routing,
    ) -> Result<bool, ModelError> {
        // EXPERIMENT: off with ARES_SP_NOSTREAM.
        if std::env::var_os("ARES_SP_NOSTREAM").is_some() {
            return Ok(false);
        }
        let mut feed = self.lock_feed();
        let at = feed.layout().store_layer(index, layer);
        if !feed.has_transit(at) {
            return Ok(false);
        }
        let n = feed.layout().shapes[at].n_experts;
        let experts: Vec<u32> = (0..n).filter(|e| routing.owns(layer, *e)).collect();
        let missing = feed.store.streamable(at, &experts);
        let upload = feed.store.upload_time(feed.store.place(at).0);
        if !streams(rate, upload, missing, rows, self.top_k) {
            return Ok(false);
        }
        feed.store.transit_stream(at, &experts).map_err(|e| invalid(e.to_string()))?;
        Ok(true)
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

    /// Both devices on every layer, at the end of the pass numbered `generation`: the mixer has
    /// enqueued its read of the worker's share of micro-batch `m`, behind which `read` happens.
    fn mark_pass_read(&self, generation: u64, m: usize, read: B::Event) {
        let mut reads = self.pass_reads.lock().unwrap_or_else(|e| e.into_inner());
        if reads.0 != generation {
            *reads = (generation, Vec::new());
        }
        debug_assert_eq!(reads.1.len(), m, "the reads are marked in order");
        reads.1.push(Arc::new(read));
    }

    /// Waits, serving the store, until the mixer has enqueued its read of the worker's share of
    /// micro-batch `m` at the end of the pass numbered `generation`: what happens behind it.
    fn await_pass_read(&self, generation: u64, m: usize) -> Result<Arc<B::Event>, ModelError> {
        let started = Instant::now();
        loop {
            {
                let reads = self.pass_reads.lock().unwrap_or_else(|e| e.into_inner());
                if reads.0 == generation
                    && let Some(read) = reads.1.get(m)
                {
                    return Ok(read.clone());
                }
            }
            self.check(started, "the mixer read the last layer's share of a micro-batch")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// Both devices on every layer: waits, serving the store, until the mixer has decided
    /// whether piece `piece` of the pass runs (`true`) or the pass pauses before it.
    fn await_go(&self, piece: u64) -> Result<bool, ModelError> {
        let started = Instant::now();
        loop {
            if self.pass_go.load(Ordering::Acquire) > piece {
                return Ok(true);
            }
            if self.pass_paused.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.check(started, "the mixer decided a piece of a pass")?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }

    /// By layers: waits, serving the store, until the device before has handed over the
    /// residual of micro-batch `m` (`true`) or paused the pass (`false`).
    fn await_parcel(&self, m: usize) -> Result<bool, ModelError> {
        let started = Instant::now();
        loop {
            if self.pass_sent.load(Ordering::Acquire) > m {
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

    /// By layers: waits, serving the store, until a parcel slot is free for micro-batch `m`:
    /// the next device has released all but one of the parcels before it.
    fn await_room(&self, m: usize) -> Result<(), ModelError> {
        let started = Instant::now();
        while m >= self.pass_released.load(Ordering::Acquire) + PARCELS {
            self.check(started, "the next device took a pass's rows")?;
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
    /// Where the pass goes on: the layer of the part and the micro-batch of it.
    layer: usize,
    next: usize,
    /// By layers: the micro-batches whose residual this part has received from the device
    /// before, and those it has handed over to the next.
    received: usize,
    sent: usize,
    /// This part's share of the pass is done (a part before the last waits for the others).
    done: bool,
    /// Per layer of the part: its experts are streamed from RAM ahead of its record (#304).
    streamed: Vec<bool>,
}

impl<B: MixtureGpu> PassRun<B> {
    /// The pass reads the rows of `key`.
    pub(super) fn is(&self, key: &PassKey) -> bool {
        self.key.same(key)
    }
}

impl<B: MixtureGpu> Qwen4ExpDevice<B> {
    /// The pass the step is, if it is one: a step of one prompt wider than the parts' own
    /// scratch, on a model that reads such prompts layer by layer; and a step of one prompt of
    /// the own rows that reads K and V in host memory ([`Qwen4ExpDevice::stages_far`]).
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
    /// ([`Qwen4ExpDevice::pass_of`]).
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

    /// Pauses the pass `run` (between two micro-batches, or before this part's first when the
    /// device before paused it): it goes on where it stopped in a later step.
    /// The rows of the n-gram table of every row of the pass, once: they must be here before
    /// a step between the pieces asks for its own.
    fn fetch_rows(&mut self, run: &mut PassRun<B>, key: &PassKey) -> Result<(), ModelError> {
        if run.fetched.is_some() || self.part.ngram_layer().is_none() {
            return Ok(());
        }
        let started = Instant::now();
        run.fetched = Some(self.flow.await_rows()?);
        // EXPERIMENT: timings of a pass's start.
        let (table_rows, reads) = self.flow.lock_ngram().gather_size();
        eprintln!(
            "SPROMPT pass of {} rows on part {}: waited {:.1} ms for the n-gram rows at layer \
             {} ({table_rows} rows, {reads} reads)",
            key.rows,
            self.index,
            started.elapsed().as_secs_f64() * 1e3,
            run.layer
        );
        Ok(())
    }

    fn pause_pass(&mut self, mut run: PassRun<B>) -> Result<Option<Logits>, ModelError> {
        let key = run.key.clone();
        self.fetch_rows(&mut run, &key)?;
        if let Some(clock) = &mut self.pass_clock {
            clock.drop_layer();
        }
        self.part.pass_pause();
        self.pass_run = Some(run);
        self.paused = true;
        self.flow.pass_paused.store(true, Ordering::Release);
        Ok(None)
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
                self.pass_run = Some(run);
                return Ok(None);
            }
            Some(run) => {
                self.part.pass_resume(stream)?;
                run
            }
            None => {
                let at = self.flow.pass_at(self.index, &key)?;
                self.open_pass(step, key.clone(), at)?
            }
        };
        // By layers: the residual of every micro-batch comes from the device before, once it
        // has run its layers (unless it paused the pass).
        if self.by_layers && self.index > 0 {
            while run.received < run.micro.len() {
                let m = run.received;
                if !self.flow.await_parcel(m)? {
                    return self.pause_pass(run);
                }
                let from = step.links.receive(self.index - 1, stream)?;
                let bytes = run.micro[m].rows as usize * self.wide as usize * 4;
                // SAFETY: the parcel holds the residual of the micro-batch's rows, and its
                // kept rows have room for them.
                unsafe { stream.copy(self.part.pass_residual(m)?, from, bytes)? };
                step.links.release(self.index - 1, stream)?;
                self.flow.pass_released.fetch_add(1, Ordering::AcqRel);
                run.received += 1;
            }
        }
        let n_layers = self.part.n_layers();
        let ngram_at = self.part.ngram_layer();
        let mut ran = 0usize;
        // Both devices on every layer: the exchanges of a piece with the peer are numbered by
        // the pieces in the order they run, a block of eight each (the output of a layer's
        // experts crosses in the next layer's piece of the same micro-batch, first), and the
        // mixer decides for both whether a piece runs.
        let shared = self.routing.shared();
        let follows = self.routing.mixer.is_some();
        let micro_n = run.micro.len() as u64;
        let base = token.wrapping_mul(self.per_step).wrapping_add(1);
        let block =
            |i: usize, m: usize| base.wrapping_add(((i as u64 * micro_n + m as u64) * 8) as u32);
        // The pass says how far it has got from its start (from where it stopped,
        // when it goes on), before its first micro-batch, which may wait long for
        // the drive.
        let model_pieces = self.model_layers as u64 * micro_n;
        let at = (self.part.layer_range().start + run.layer) as u64 * micro_n + run.next as u64;
        step.share.fetch_max(ares_runtime::share_of(at, model_pieces), Ordering::Relaxed);
        while run.layer < n_layers {
            let i = run.layer;
            // The rows of the n-gram table arrive while the layers before theirs compute.
            if ngram_at == Some(i) && run.next == 0 {
                self.fetch_rows(&mut run, &key)?;
            }
            // The experts of the next layer (and of this one, if nothing asked for them yet)
            // cross the link while this layer computes, where the link keeps up with it.
            if run.next == 0 {
                if self.pass_clock.is_none() {
                    self.pass_clock = Some(PassClock::new(self.part.device())?);
                }
                let clock = self.pass_clock.as_mut().expect("the clock was just made");
                clock.begin(stream, key.rows)?;
                let rate = clock.rate();
                for j in i..(i + 2).min(n_layers) {
                    if !run.streamed[j] {
                        let layer = self.part.layer_range().start + j;
                        run.streamed[j] = self.flow.stream_layer(
                            self.index,
                            layer,
                            key.rows,
                            rate,
                            &self.routing,
                        )?;
                    }
                }
            }
            // A layer whose experts stream gives the CPU none of them.
            self.part.pass_streams(run.streamed[i]);
            while run.next < run.micro.len() {
                let m = run.next;
                let piece = i as u64 * micro_n + m as u64;
                if follows {
                    if !self.flow.await_go(piece)? {
                        return self.pause_pass(run);
                    }
                } else {
                    let pause = (budget > 0 && begun.elapsed().as_millis() >= u128::from(budget))
                        || step.asks.load(Ordering::Acquire) as u32 != asked;
                    if ran > 0 && pause {
                        return self.pause_pass(run);
                    }
                    self.flow.pass_go.store(piece + 1, Ordering::Release);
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
                self.wait_for_the_inbox()?;
                self.part.pass_layer(&env, i, m, &mut micro.plan)?;
                // A checkpoint where this micro-batch ends: the layer's state there.
                let end = micro.first + micro.rows;
                if let Some(&(_, place)) = run.saves.iter().find(|(row, _)| *row == end) {
                    self.resume.save_layer(stream, &self.part, i, key.slot, place)?;
                }
                self.flow.pump()?;
                run.next += 1;
                ran += 1;
                // How far the pass has got, for the progress of its prompt: the
                // micro-batches of the layers of the model done, on every part.
                let done = layer_no as u64 * micro_n + m as u64 + 1;
                step.share.fetch_max(ares_runtime::share_of(done, model_pieces), Ordering::Relaxed);
            }
            // Every micro-batch has routed: the picks of all rows go to the host, and the
            // layer's experts run for all of them.
            if let Some(clock) = &mut self.pass_clock {
                clock.routed(stream)?;
            }
            self.part.pass_routed(stream, i)?;
            if !follows {
                let (host, copied) = run.picks.target();
                // SAFETY: the buffer holds the picks of the pass's rows. The copies run behind
                // this layer's routers, which the device runs once the worker has sent its
                // output of the layer before: until then the buffer holds that layer's picks,
                // and no thread reads them any more (`SpanPicks`).
                unsafe { self.part.pass_record_to_host(i, host, copied)? };
                run.picks.mark(i);
            }
            self.flow.mark_enqueued(self.index, i + 1);
            let env = StepEnv {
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
            };
            pass_experts(
                &mut self.part,
                &self.flow,
                self.index,
                &env,
                i,
                &self.routing,
                &run.picks,
                self.pass_clock.as_mut(),
            )?;
            // The rows of a pass pick nearly every expert of a layer (a row picks ten of 512),
            // and the next layer's picks reach the host only when all its micro-batches have
            // run: what no tier holds of it is read ahead meanwhile, and what RAM holds goes up
            // into transit slots that are free.
            if i + 1 < n_layers {
                let layer = self.part.layer_range().start + i + 1;
                self.flow.guess_layer(self.index, layer, key.rows, &self.routing)?;
            }
            self.flow.pump()?;
            run.layer += 1;
            run.next = 0;
        }
        // The last layer's output into every micro-batch's streams, and the logits of the
        // rows that are wanted.
        let mut n_out = 0;
        let micro_count = run.micro.len();
        for (m, micro) in run.micro.iter_mut().enumerate() {
            if shared {
                self.part.pass_renumber(m, block(n_layers, m));
            }
            let env = StepEnv {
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
            // Both devices on every layer: the mixer has one buffer for the worker's shares
            // that arrive, and the shares of the last layer's output follow each other with
            // nothing in between, so each waits until the mixer has read the one before
            // (GitHub issue #72: only the MTP block reads those rows, and it followed a mix of
            // two micro-batches' outputs).
            if shared && follows && m > 0 {
                let read = self.flow.await_pass_read(run.generation, m - 1)?;
                stream.wait_event(&read)?;
            }
            n_out += self.part.pass_end(&env, m, &mut micro.plan)?;
            if shared && !follows && m + 1 < micro_count {
                let read = B::Event::new(self.part.device())?;
                read.record(stream)?;
                self.flow.mark_pass_read(run.generation, m, read);
            }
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
        // By layers: the residual of every micro-batch goes to the next device, two parcels
        // at a time; this part's share is then done until the pass is.
        if self.by_layers && self.index + 1 < self.devices {
            while run.sent < run.micro.len() {
                let m = run.sent;
                self.flow.await_room(m)?;
                let values = run.micro[m].rows * self.wide;
                step.links.send(self.index, stream, self.part.pass_residual(m)?, values)?;
                self.flow.pass_sent.fetch_add(1, Ordering::AcqRel);
                run.sent += 1;
            }
            self.part.pass_pause();
            run.done = true;
            self.pass_run = Some(run);
            return Ok(None);
        }
        self.part.pass_close();
        self.flow.pass_completed.store(run.generation, Ordering::Release);
        Ok((n_out > 0 && self.part.has_head()).then(|| Logits {
            ptr: self.part.head_logits(),
            stride: self.n_vocab,
            first_token: 0,
        }))
    }

    /// Opens the pass `key` on the part, its rows kept at `at`: the micro-batches as steps of
    /// their own, with their attention plans.
    fn open_pass(
        &mut self,
        step: &StepContext<'_, B>,
        key: PassKey,
        at: PassAt,
    ) -> Result<PassRun<B>, ModelError> {
        let stream = step.stream;
        let micro = micro_batches_at(key.rows, self.flow.own_rows, &key.cuts);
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
                picks.reset(key.rows, top_k);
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
                self.resume.save_host(place, &bytes)?;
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
            layer: 0,
            next: 0,
            received: 0,
            sent: 0,
            done: false,
            streamed: vec![false; self.part.n_layers()],
        })
    }
}

/// The routed experts of layer `layer` of `part` (the `index`-th) for all rows of a pass,
/// whose picks reach the host in `picks`: [`Misses`] over the rows, serving the store until
/// they are computed.
#[allow(clippy::too_many_arguments)]
fn pass_experts<B: MixtureGpu>(
    part: &mut Part<B>,
    flow: &Flow<B>,
    index: usize,
    env: &StepEnv<'_, B>,
    layer: usize,
    routing: &Routing,
    picks: &Arc<SpanPicks<B>>,
    mut clock: Option<&mut PassClock<B>>,
) -> Result<(), ModelError> {
    // A worker computes its experts of the picks the mixer's router made.
    let relay = routing.mixer.is_some();
    if let Some(lag) = flow.worker_lag.filter(|_| relay) {
        flow.hold_worker(lag, layer, part.n_layers(), picks)?;
    }
    let mut misses = {
        let mut feed = flow.lock_feed();
        let owned = |expert: u32| routing.owns(layer, expert);
        Misses::begin_pass(part, env, &mut feed, index, layer, picks.clone(), relay, &owned)?
    };
    // The pass times its first round (the experts with a VRAM slot, which wait for nothing).
    if let Some(mark) = clock.as_deref_mut().and_then(PassClock::first_round) {
        misses.mark_first_round(env.stream, mark).map_err(|e| invalid(e.to_string()))?;
    }
    let mut turns = [Turn { part, index, env, routing, pass: true }];
    let mut misses = [misses];
    let what = "the experts of a layer of a pass were brought";
    flow.complete(layer, &mut turns, &mut misses, what)?;
    if let Some(clock) = clock {
        clock.first_pairs(misses[0].first_pairs());
    }
    Ok(())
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
            at: Vec::new(),
            done: false,
        };
        // The second part gives up after the first has begun the step and lent.
        let mut loan = paused();
        loan.end(1);
        assert!(loan.done && !loan.live(&old, 1));
        loan.lend_to(&new, Vec::new(), 2);
        loan.end(1);
        assert!(loan.live(&new, 2));
        // Both give up before the step begins.
        let mut loan = paused();
        loan.end(1);
        loan.end(1);
        loan.lend_to(&new, Vec::new(), 2);
        assert!(loan.live(&new, 2));
        // The new pass, once it has read its rows, lets its loan go.
        loan.end(2);
        assert!(!loan.live(&new, 2));
    }

    #[test]
    fn a_pass_spans_the_most_rows_that_fit() {
        assert_eq!(pass_span(512, 32768, |rows| rows <= 40000), 32768);
        assert_eq!(pass_span(512, 32768, |rows| rows <= 20000), 20000);
        assert_eq!(pass_span(512, 32768, |_| false), 512);
        assert_eq!(pass_span(512, 256, |_| true), 512);
    }
}
