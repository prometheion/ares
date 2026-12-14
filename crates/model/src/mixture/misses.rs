//! The experts a wide step misses in a layer, and how they are brought.
//!
//! The many-row kernels read an expert from the address the host gives them and skip an
//! expert without one, so a layer of a wide step is a short conversation between the host
//! and the device (`Part::experts_round`):
//!
//! 1. The layer is enqueued. The host gives the first round the experts that are in a slot
//!    now; the device computes them while the host waits for the layer's route record.
//! 2. The record says which experts the rows picked. Those without a slot are the layer's
//!    misses. The store brings them into transit slots at once (`ExpertStore::transit_want`:
//!    from their RAM slot, or from the file through staging), next to the first round: no
//!    slot is touched, so nothing has to wait for the kernels that read slots. Whenever a
//!    round has ended and half of the transit slots hold experts that have arrived (or all
//!    that are left), those are the next round's table; its output is added to the first
//!    one's, and its slots are free again when it has ended.
//! 3. When the record of a layer arrives, the reads of the layers ahead are started on a
//!    guess (`Feed::guess_ahead`): what the wide step before missed there.
//!
//! A store without transit brings the misses into the layer's slots instead, as many as
//! the layer has at a time, once the first round has ended (nothing reads a slot any more).
//!
//! In a step of up to `Options::cpu_rows` rows the CPU takes part (`hybrid/wide.rs` of the
//! store): of the misses in the RAM tier, those that the cost model gives it (the fewest
//! rows first) are computed from the rows' mixed input, which the part copies to the host
//! when it enqueues the layer ([`Part::cpu_act`]), and their sums are added to the layer's
//! output behind the rounds ([`Part::add_cpu_sums`]). The layer is done when the rounds and
//! the CPU are.
//!
//! [`Misses::advance`] never waits. The caller serves the store and calls it again.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ares_runtime::SequenceFault;
use ares_runtime::expert_store::{WideCpu, WidePick};

use super::Error;
use super::board::Board;
use super::feed::Feed;
use super::part::{Part, StepEnv};
use crate::mixture::backend::prelude::*;
use ares_gpu::Cuda;

/// What wide steps found and waited for, added up over layers.
#[derive(Clone, Copy, Debug, Default)]
pub struct WideStats {
    /// Layers of wide steps.
    pub layers: u64,
    /// Experts the rows of a layer picked (of those the part computes), over the layers.
    pub picked: u64,
    /// Of them, the experts that had no slot when the layer was enqueued.
    pub missing: u64,
    /// Rounds after the first one.
    pub extra_rounds: u64,
    /// Time from enqueuing a layer to its route record arriving, after the host had
    /// nothing else to do.
    pub record_wait: Duration,
    /// Time, with misses, from the record to the end of the first round on the device.
    pub compute_wait: Duration,
    /// Time from asking the store for a batch of misses to its arrival.
    pub bring_wait: Duration,
    /// Time from enqueuing a later round to its end.
    pub round_wait: Duration,
    /// Time of the layers from their enqueuing to the end of their last round.
    pub layer_time: Duration,
    /// Of the missing experts, those the CPU computed, and their (expert, row) pairs.
    pub cpu_experts: u64,
    pub cpu_pairs: u64,
    /// Time from the end of the last round to the CPU's sums being added, where the CPU
    /// ended later.
    pub cpu_wait: Duration,
}

impl WideStats {
    /// Adds `other`.
    pub(super) fn add(&mut self, other: &WideStats) {
        self.layers += other.layers;
        self.picked += other.picked;
        self.missing += other.missing;
        self.extra_rounds += other.extra_rounds;
        self.record_wait += other.record_wait;
        self.compute_wait += other.compute_wait;
        self.bring_wait += other.bring_wait;
        self.round_wait += other.round_wait;
        self.layer_time += other.layer_time;
        self.cpu_experts += other.cpu_experts;
        self.cpu_pairs += other.cpu_pairs;
        self.cpu_wait += other.cpu_wait;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// The record of the layer is on its way.
    Record,
    /// The first round runs; the misses wait for it to end.
    Compute,
    /// A batch of misses is being brought.
    Arrive,
    /// A later round runs.
    Round,
    /// The misses come through transit: a round runs, or the next one waits for experts.
    Transit,
    /// The record has arrived: the CPU's share of the misses waits for the rows' mixed input,
    /// the rest goes to transit.
    Split,
    /// The rounds have ended; the CPU's sums are still to come.
    Cpu,
    /// Every expert the layer's rows picked has been computed.
    Done,
}

/// The picks of a layer of a prompt read layer by layer, as the host reads them for the
/// rounds of its experts: a header of 16 bytes, then the ids of every row's picks in the order
/// of the rows, then their weights (the form the router's board has them in), which a worker
/// that does not route takes for its own rounds.
///
/// One buffer serves every layer, and with both devices on every layer both threads read it: a
/// layer's picks stay in it until both parts are done with the layer. The mixer's thread goes on
/// without the worker's and may have enqueued the next layer's copies before the worker's has
/// looked ([`Enqueued`]), but the mixer's device runs those copies behind the routers of the next
/// layer, and every micro-batch there takes the worker's output of the layer first, which the
/// worker sends when it is done with the layer's picks.
pub(super) struct SpanPicks<B: MixtureGpu = Cuda> {
    host: B::PinnedBuffer,
    /// The bytes the picks of the running pass take, at most those of the buffer.
    len: AtomicUsize,
    copied: B::Event,
    enqueued: Enqueued,
}

/// How far the copies of a pass's picks to the host are: the last layer whose copies the mixer's
/// thread has enqueued (and recorded the one event behind), plus one (0: none of the pass's yet).
///
/// The mixer's thread counts it up and both threads ask it. The worker's asks whenever it gets
/// there: once it was later than the mixer's next layer, and waited for ever for a count it had
/// missed (#135).
#[derive(Debug, Default)]
struct Enqueued(AtomicUsize);

impl Enqueued {
    /// A pass begins: none of its layers' copies are enqueued.
    fn reset(&self) {
        self.0.store(0, Ordering::Release);
    }

    /// The copies of layer `layer`'s picks are enqueued and the event is recorded behind them.
    fn mark(&self, layer: usize) {
        self.0.store(layer + 1, Ordering::Release);
    }

    /// Whether the picks of layer `layer` have reached the host; `copied` says whether the event
    /// has passed. A count beyond the layer says so without it: the mixer's thread enqueues the
    /// copies of the next layer only once it has seen this one's arrive, and the event is the
    /// next layer's from then on. (Where the event is recorded anew between the count and the
    /// look at it, it has not passed, and the next look finds the count beyond the layer.)
    fn arrived<E>(
        &self,
        layer: usize,
        copied: impl FnOnce() -> Result<bool, E>,
    ) -> Result<bool, E> {
        match self.0.load(Ordering::Acquire).cmp(&(layer + 1)) {
            std::cmp::Ordering::Less => Ok(false),
            std::cmp::Ordering::Equal => copied(),
            std::cmp::Ordering::Greater => Ok(true),
        }
    }
}

impl<B: MixtureGpu> SpanPicks<B> {
    /// The bytes of the picks of `rows` rows of `top_k` picks each.
    fn bytes(rows: u32, top_k: u32) -> usize {
        16 + 8 * rows as usize * top_k as usize
    }

    /// Room for the picks of up to `rows` rows of `top_k` picks each. Taken when the part
    /// is opened: a pass runs inside a step, where page-locked memory does not change.
    pub(super) fn new(device: &B::Device, rows: u32, top_k: u32) -> Result<Self, Error> {
        let len = Self::bytes(rows, top_k);
        let host = B::PinnedBuffer::new(device, len)?;
        let copied = B::Event::new(device)?;
        Ok(Self { host, len: AtomicUsize::new(len), copied, enqueued: Enqueued::default() })
    }

    /// Whether `rows` rows of `top_k` picks fit.
    pub(super) fn holds(&self, rows: u32, top_k: u32) -> bool {
        Self::bytes(rows, top_k) <= self.host.len()
    }

    /// Where the copies write, and the event recorded behind them.
    pub(super) fn target(&self) -> (*mut u8, &B::Event) {
        (self.host.as_ptr().cast_mut(), &self.copied)
    }

    /// The copies of layer `layer`'s picks are enqueued behind the event (after
    /// [`SpanPicks::target`]'s copies were).
    pub(super) fn mark(&self, layer: usize) {
        self.enqueued.mark(layer);
    }

    /// A new pass of `rows` rows of `top_k` picks begins (they fit: [`SpanPicks::holds`]):
    /// no layer's copies are enqueued yet.
    pub(super) fn reset(&self, rows: u32, top_k: u32) {
        let len = Self::bytes(rows, top_k).min(self.host.len());
        self.len.store(len, Ordering::Release);
        self.enqueued.reset();
    }

    /// Whether the copies of a layer after `layer` are enqueued.
    pub(super) fn overtook(&self, layer: usize) -> bool {
        self.enqueued.0.load(Ordering::Acquire) > layer + 1
    }

    fn arrived(&self, layer: usize) -> Result<bool, Error> {
        self.enqueued.arrived(layer, || Ok(self.copied.is_done()?))
    }

    fn record(&self) -> &[u8] {
        // SAFETY: the layer's copies have run (`arrived`), and the next layer's write the
        // buffer once both parts are done with this layer (see [`SpanPicks`]).
        unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.len.load(Ordering::Acquire)) }
    }
}

/// Whether a layer is finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Progress {
    Waiting,
    Done,
}

/// One layer of a wide step on one part, between its first round and the end of its last.
pub(super) struct Misses<B: MixtureGpu = Cuda> {
    /// The part and the layer within the part.
    part: usize,
    layer: usize,
    /// The store's layer.
    at: usize,
    rows: u32,
    /// The board that has the layer's picks: the part's own, or the mixer's for a worker,
    /// which does not route. `relay` says the first round waits for them. In a pass, the
    /// picks of all its rows instead (`span`).
    source: Arc<Board<B>>,
    relay: bool,
    span: Option<Arc<SpanPicks<B>>>,
    stage: Stage,
    since: Instant,
    /// The first round's table: the address of every expert that had a slot.
    resident: Vec<u64>,
    /// The experts that did not, most picked first, and the batch being brought.
    missing: Vec<u32>,
    batch: std::ops::Range<usize>,
    /// Through transit: the experts that have arrived and wait for a round (with their
    /// transit slot), the ones the running round reads, whether a round runs, and how many
    /// of the misses have been given to a round.
    arrived: Vec<(u32, u32)>,
    in_round: Vec<u32>,
    running: bool,
    computed: usize,
    begun: Instant,
    stats: WideStats,
    /// The CPU's part: its jobs; their sums with the first row they are for, until the part
    /// takes them; and when the rounds ended.
    cpu: Option<WideCpu>,
    cpu_sums: Option<(u32, Vec<f32>)>,
    rounds_ended: Option<Instant>,
    /// The (expert, row) pairs of the first round, once the record has come, and an event to
    /// record behind the first round when it is enqueued (a pass times it, `runtime/stream.rs`).
    first_pairs: u64,
    first_mark: Option<Arc<B::Event>>,
    /// Streamed experts the first round computes in their transit slots, given back once
    /// it has run.
    claimed: Vec<u32>,
}

/// What a wide step leaves of the experts of store layer `at` (model layer `layer`) that have a
/// weight the many-row kernels cannot hold: they hold a float expert's weights as f16, and a
/// weight beyond 65504 would be an infinity there (#76). The store finds such an expert when it
/// reads it ([`ares_runtime::expert_store::ExpertStore::check_values`]); steps of up to eight
/// rows (the decode kernels) and the CPU compute it as stored, and a wide step gives it to the
/// CPU's share where the store has a CPU half and the expert lies in the RAM tier (#166). What
/// is left is computed by no round, and the sequences whose rows picked it end with an error
/// that names it (a [`SequenceFault`] each, `Feed::fault`): the step goes on for the others
/// (`docs/dev/architecture/flash-next.md`, "Experts in a float type").
fn beyond_message(expert: u32, layer: usize, largest: f32) -> String {
    format!(
        "expert {expert} of layer {layer} has a weight of magnitude {largest:e}, beyond the range \
         of f16 (65504) in which the many-row kernels of a step of more than {} rows hold a \
         float expert's weights; steps of up to {} rows compute it as stored, and so does the \
         CPU where the expert is in the RAM tier",
        ares_gpu::MAX_BATCH,
        ares_gpu::MAX_BATCH,
    )
}

impl<B: MixtureGpu> Misses<B> {
    /// Starts layer `layer` of `part` (`index` among the parts) with the experts that are in
    /// a slot of the part's device now and that `owned` says the part computes: enqueues the
    /// first round, or, for a part that does not route (`source`: the board of the part that
    /// does), leaves it to [`Misses::advance`] once the picks have reached the host.
    pub(super) fn begin(
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &Feed<B>,
        index: usize,
        layer: usize,
        source: Option<Arc<Board<B>>>,
        owned: &dyn Fn(u32) -> bool,
    ) -> Result<Self, Error> {
        Self::begin_with(part, env, feed, index, layer, source, None, owned, Vec::new())
    }

    /// [`Misses::begin`] for a layer of a pass: the picks of all its rows reach the host in
    /// `span` (`env` is the step of all the rows), from this part's router or, with `relay`,
    /// from the part that routes, whose picks the first round waits for.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin_pass(
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &mut Feed<B>,
        index: usize,
        layer: usize,
        span: Arc<SpanPicks<B>>,
        relay: bool,
        owned: &dyn Fn(u32) -> bool,
    ) -> Result<Self, Error> {
        let board = relay.then(|| part.board());
        // What the pass streamed of the layer and has arrived is computed in the first round,
        // with the members of the VRAM tier, before the layer's record reaches the host.
        let at = feed.layout().store_layer(index, part.layer_range().start + layer);
        let streamed: Vec<u32> = (0..feed.layout().shapes[at].n_experts)
            .filter(|e| owned(*e) && feed.store.vram_slot(at, *e).is_none())
            .filter(|e| feed.store.beyond_range(at, *e).is_none())
            .collect();
        let claimed =
            if streamed.is_empty() { Vec::new() } else { feed.store.transit_claim(at, &streamed) };
        Self::begin_with(part, env, feed, index, layer, board, Some(span), owned, claimed)
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_with(
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &Feed<B>,
        index: usize,
        layer: usize,
        source: Option<Arc<Board<B>>>,
        span: Option<Arc<SpanPicks<B>>>,
        owned: &dyn Fn(u32) -> bool,
        claimed: Vec<(u32, u32)>,
    ) -> Result<Self, Error> {
        let at = feed.layout().store_layer(index, part.layer_range().start + layer);
        let n_experts = feed.layout().shapes[at].n_experts;
        // An expert the many-row kernels cannot hold is in no round (#76): the record refuses
        // it if the rows picked it.
        let mut resident: Vec<u64> = (0..n_experts)
            .map(|expert| match feed.store.vram_slot(at, expert).filter(|_| owned(expert)) {
                Some(_) if feed.store.beyond_range(at, expert).is_some() => 0,
                Some(slot) => part.slot_address(layer, slot),
                None => 0,
            })
            .collect();
        for &(expert, slot) in &claimed {
            resident[expert as usize] = feed.transit_address(at, slot);
        }
        let relay = source.is_some();
        if !relay {
            part.experts_round(env, layer, &resident, None)?;
        }
        Ok(Self {
            source: source.unwrap_or_else(|| part.board()),
            relay,
            span,
            part: index,
            layer,
            at,
            rows: env.record.dims().n_rows,
            stage: Stage::Record,
            since: Instant::now(),
            resident,
            missing: Vec::new(),
            batch: 0..0,
            arrived: Vec::new(),
            in_round: Vec::new(),
            running: false,
            computed: 0,
            begun: Instant::now(),
            stats: WideStats::default(),
            cpu: None,
            cpu_sums: None,
            rounds_ended: None,
            first_pairs: 0,
            first_mark: None,
            claimed: claimed.into_iter().map(|(expert, _)| expert).collect(),
        })
    }

    /// Takes the next step of the layer that does not wait: reads the record when it has
    /// arrived, asks for a batch of misses, enqueues a round once its batch is in slots.
    /// `routed` says the part that routes has enqueued this layer (a record can only be
    /// read after that).
    pub(super) fn advance(
        &mut self,
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &mut Feed<B>,
        routed: bool,
        owned: &dyn Fn(u32) -> bool,
    ) -> Result<Progress, Error> {
        loop {
            if !matches!(self.stage, Stage::Record | Stage::Split | Stage::Done) {
                self.serve_cpu(part, env, feed)?;
            }
            match self.stage {
                Stage::Done => return Ok(Progress::Done),
                Stage::Cpu => return self.finish(part, env, feed),
                Stage::Record => {
                    let arrived = match &self.span {
                        Some(span) => span.arrived(self.layer)?,
                        None => routed && self.source.arrived(self.layer)?,
                    };
                    if !arrived {
                        return Ok(Progress::Waiting);
                    }
                    self.stats.record_wait += self.since.elapsed();
                    let source = Arc::clone(&self.source);
                    let span = self.span.clone();
                    let record = match &span {
                        Some(span) => span.record(),
                        None => source.record(self.layer),
                    };
                    if std::mem::take(&mut self.relay) {
                        part.experts_round(env, self.layer, &self.resident, Some(record))?;
                        if let Some(mark) = self.first_mark.take() {
                            mark.record(env.stream)?;
                        }
                    }
                    let counts = part.picked_counts(self.layer, self.rows, record);
                    // The heat counts an expert once a step of the part's own
                    // rows, as a decode step does whatever rows pick it: counted
                    // by its rows, a prompt outweighed every token generated
                    // after it, and the tiers filled from such heat held what
                    // long prompts used. A wider step (a prompt read alone on
                    // lent VRAM, or layer by layer in a pass) counts as the steps
                    // of own rows it stands for, at most once a row that picked
                    // the expert: counted once, a pass of a whole prompt weighed
                    // as a token, the tiers kept what came before it, and the next
                    // turn, which replays the prompt's last rows, missed them.
                    let steps = self.rows.div_ceil(part.own_rows().max(1)).max(1);
                    let heat: Vec<u32> = counts.iter().map(|c| (*c).min(steps)).collect();
                    feed.store.record_counts(self.at, &heat, 1.0);
                    let picked = |e: &u32| counts[*e as usize] > 0 && owned(*e);
                    let all = 0..counts.len() as u32;
                    // An expert beyond f16 is in no round of the device: the CPU's share takes
                    // it where it can (`ExpertStore::wide_split`); the rounds that would bring it
                    // leave it out and end the sequences that picked it (`Misses::beyond`).
                    self.stats.layers = 1;
                    self.stats.picked = all.clone().filter(picked).count() as u64;
                    self.missing =
                        all.filter(picked).filter(|e| self.resident[*e as usize] == 0).collect();
                    self.missing.sort_by_key(|e| std::cmp::Reverse(counts[*e as usize]));
                    self.stats.missing = self.missing.len() as u64;
                    self.first_pairs = (0..counts.len())
                        .filter(|e| self.resident[*e] != 0)
                        .map(|e| u64::from(counts[e]))
                        .sum();
                    self.stage = Stage::Split;
                }
                Stage::Split => {
                    // The CPU's share of the misses: decided and held in their RAM slots at
                    // once, when the rows' mixed input is on the host (with the record, but
                    // for a part that does not route).
                    if part.cpu_takes_part() && !self.missing.is_empty() {
                        let Some(act) = part.cpu_act(self.rows)? else {
                            return Ok(Progress::Waiting);
                        };
                        let source = Arc::clone(&self.source);
                        let span = self.span.clone();
                        let record = match &span {
                            Some(span) => span.record(),
                            None => source.record(self.layer),
                        };
                        let counts = part.picked_counts(self.layer, self.rows, record);
                        let picks = self.split_for_cpu(feed, record, &counts);
                        if !picks.is_empty() {
                            let cpu =
                                feed.store.wide_cpu(self.at, self.rows as usize, act, &picks)?;
                            self.cpu = Some(cpu);
                        }
                    }
                    let transit = feed.has_transit(self.at);
                    if transit {
                        feed.named(self.at, &self.missing)?;
                    }
                    if self.missing.is_empty() {
                        self.stage = Stage::Cpu;
                        continue;
                    }
                    self.stage = if transit { Stage::Transit } else { Stage::Compute };
                    self.running = true;
                    self.since = Instant::now();
                }
                Stage::Transit => {
                    if !part.rounds_done()? {
                        return Ok(Progress::Waiting);
                    }
                    if std::mem::take(&mut self.running) {
                        // The round that ran has ended: the first one, or one from transit,
                        // whose slots are free for the next experts.
                        let waited = self.since.elapsed();
                        if self.computed == 0 {
                            self.stats.compute_wait += waited;
                        } else {
                            self.stats.round_wait += waited;
                        }
                        self.since = Instant::now();
                        feed.store.transit_release(self.at, &self.in_round)?;
                        self.in_round.clear();
                    }
                    if !self.claimed.is_empty() {
                        feed.store.transit_release(self.at, &std::mem::take(&mut self.claimed))?;
                    }
                    if self.computed == self.missing.len() {
                        self.stage = Stage::Cpu;
                        continue;
                    }
                    feed.store.transit_take(self.at, &mut self.arrived);
                    let left = self.missing.len() - self.computed;
                    let batch = feed.transit_batch(self.at).min(left);
                    // A round waits for a batch, as long as experts of the layer are on
                    // their way. When none is (the others wait for the slots this round
                    // gives back, or for staging that another layer holds), it takes what
                    // has arrived.
                    if self.arrived.is_empty()
                        || (self.arrived.len() < batch && feed.store.transit_moving(self.at) > 0)
                    {
                        return Ok(Progress::Waiting);
                    }
                    self.stats.bring_wait += self.since.elapsed();
                    let model_layer = part.layer_range().start + self.layer;
                    let left =
                        self.beyond(feed, env, model_layer, self.arrived.iter().map(|a| a.0));
                    let mut table = vec![0u64; self.resident.len()];
                    for (expert, slot) in self.arrived.drain(..) {
                        if !left.contains(&expert) {
                            table[expert as usize] = feed.transit_address(self.at, slot);
                        }
                        self.in_round.push(expert);
                    }
                    self.computed += self.in_round.len();
                    part.experts_round(env, self.layer, &table, None)?;
                    self.stats.extra_rounds += 1;
                    self.running = true;
                    self.since = Instant::now();
                }
                Stage::Compute => {
                    if !part.rounds_done()? {
                        return Ok(Progress::Waiting);
                    }
                    self.stats.compute_wait += self.since.elapsed();
                    self.bring(feed)?;
                }
                Stage::Arrive => {
                    let batch = &self.missing[self.batch.clone()];
                    if !batch.iter().all(|e| feed.store.in_vram(self.at, *e)) {
                        return Ok(Progress::Waiting);
                    }
                    self.stats.bring_wait += self.since.elapsed();
                    let model_layer = part.layer_range().start + self.layer;
                    let left = self.beyond(feed, env, model_layer, batch.iter().copied());
                    let mut table = vec![0u64; self.resident.len()];
                    for expert in batch.iter().filter(|e| !left.contains(e)) {
                        if let Some(slot) = feed.store.vram_slot(self.at, *expert) {
                            table[*expert as usize] = part.slot_address(self.layer, slot);
                        }
                    }
                    part.experts_round(env, self.layer, &table, None)?;
                    self.stats.extra_rounds += 1;
                    self.stage = Stage::Round;
                    self.since = Instant::now();
                }
                Stage::Round => {
                    if !part.rounds_done()? {
                        return Ok(Progress::Waiting);
                    }
                    self.stats.round_wait += self.since.elapsed();
                    if self.batch.end == self.missing.len() {
                        self.stage = Stage::Cpu;
                        continue;
                    }
                    self.bring(feed)?;
                }
            }
        }
    }

    /// The (expert, row) pairs the first round computed, those of the experts that had a slot
    /// (0 before the record has come).
    pub(super) fn first_pairs(&self) -> u64 {
        self.first_pairs
    }

    /// Records `mark` on `stream` behind the first round: now when it is enqueued, else when
    /// it is (a part that does not route enqueues it once the picks have come).
    pub(super) fn mark_first_round(
        &mut self,
        stream: &B::Stream,
        mark: Arc<B::Event>,
    ) -> Result<(), Error> {
        if self.relay {
            self.first_mark = Some(mark);
        } else {
            mark.record(stream)?;
        }
        Ok(())
    }

    /// Asks the store for the next batch of misses: as many as the layer has slots, which no
    /// kernel reads any more.
    fn bring(&mut self, feed: &mut Feed<B>) -> Result<(), Error> {
        let room = feed.store.slots(self.at).0.max(1);
        let first = self.batch.end;
        // What the rounds so far computed has ended on the device: it may give way.
        let done: Vec<u32> = (0..self.resident.len() as u32)
            .filter(|e| self.resident[*e as usize] != 0)
            .chain(self.missing[..first].iter().copied())
            .collect();
        feed.store.finished(self.at, &done);
        self.batch = first..(first + room).min(self.missing.len());
        feed.store.routed(self.at, &self.missing[self.batch.clone()])?;
        self.stage = Stage::Arrive;
        self.since = Instant::now();
        Ok(())
    }

    /// Ends the layer once the CPU's sums have been added too.
    fn finish(
        &mut self,
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &mut Feed<B>,
    ) -> Result<Progress, Error> {
        let ended = *self.rounds_ended.get_or_insert_with(Instant::now);
        if !self.serve_cpu(part, env, feed)? {
            return Ok(Progress::Waiting);
        }
        // The first round read the streamed experts it computed in their transit slots.
        if !self.claimed.is_empty() {
            if !part.rounds_done()? {
                return Ok(Progress::Waiting);
            }
            feed.store.transit_release(self.at, &std::mem::take(&mut self.claimed))?;
        }
        if self.stats.cpu_experts > 0 {
            self.stats.cpu_wait = ended.elapsed();
        }
        self.stats.layer_time = self.begun.elapsed();
        feed.layer_done(self.part, self.layer + 1, &self.stats)?;
        self.stage = Stage::Done;
        Ok(Progress::Done)
    }

    /// Of `experts`, those beyond the range of f16 ([`beyond_message`]): no round computes them,
    /// and the sequences whose rows picked one end with its error (`Feed::fault`); a row that
    /// lies in no segment of the step ends every sequence of the step.
    fn beyond(
        &self,
        feed: &Feed<B>,
        env: &StepEnv<'_, B>,
        layer: usize,
        experts: impl Iterator<Item = u32>,
    ) -> Vec<u32> {
        let beyond: Vec<(u32, f32)> =
            experts.filter_map(|e| feed.store.beyond_range(self.at, e).map(|l| (e, l))).collect();
        if beyond.is_empty() {
            return Vec::new();
        }
        let record = match &self.span {
            Some(span) => span.record(),
            None => self.source.record(self.layer),
        };
        let top_k = feed.layout().shapes[self.at].top_k as usize;
        let ids = &record[16..16 + 4 * top_k * self.rows as usize];
        for (p, id) in ids.as_chunks::<4>().0.iter().enumerate() {
            let expert = u32::from_le_bytes(*id);
            let Some((_, largest)) = beyond.iter().find(|(b, _)| *b == expert) else { continue };
            let row = (p / top_k) as u32;
            let message = beyond_message(expert, layer, *largest);
            match env.segments.iter().find(|s| (s.row0..s.row0 + s.n_rows).contains(&row)) {
                Some(segment) => feed.fault(SequenceFault::new(segment.slot, message)),
                None => {
                    for segment in env.segments {
                        feed.fault(SequenceFault::new(segment.slot, message.clone()));
                    }
                }
            }
        }
        beyond.iter().map(|(e, _)| *e).collect()
    }

    /// Takes the misses the cost model gives the CPU out of `self.missing` and returns their
    /// picks, from the layer's `record` (the ids of the rows' picks after a header of 16 bytes,
    /// then their weights); `counts` are the rows that picked each expert.
    fn split_for_cpu(&mut self, feed: &Feed<B>, record: &[u8], counts: &[u32]) -> Vec<WidePick> {
        let misses: Vec<(u32, u32)> =
            self.missing.iter().map(|e| (*e, counts[*e as usize])).collect();
        let on_cpu = feed.store.wide_split(self.at, &misses);
        let mut picks: Vec<WidePick> = Vec::new();
        if !on_cpu.iter().any(|cpu| *cpu) {
            return picks;
        }
        let mut slot = vec![usize::MAX; counts.len()];
        for (i, (expert, _)) in misses.iter().enumerate() {
            if on_cpu[i] {
                slot[*expert as usize] = picks.len();
                picks.push(WidePick { expert: *expert, rows: Vec::new() });
            }
        }
        let top_k = feed.layout().shapes[self.at].top_k as usize;
        let total = top_k * self.rows as usize;
        let ids = &record[16..16 + 4 * total];
        let weights = &record[16 + 4 * total..16 + 8 * total];
        for (p, (id, weight)) in
            ids.as_chunks::<4>().0.iter().zip(weights.as_chunks::<4>().0).enumerate()
        {
            let expert = u32::from_le_bytes(*id) as usize;
            if let Some(at) = slot.get(expert).filter(|at| **at != usize::MAX) {
                let row = (p / top_k) as u32;
                picks[*at].rows.push((row, f32::from_le_bytes(*weight)));
            }
        }
        let mut kept = misses.iter().zip(&on_cpu).filter(|(_, cpu)| !**cpu);
        self.missing = kept.by_ref().map(|((expert, _), _)| *expert).collect();
        self.stats.cpu_experts = picks.len() as u64;
        self.stats.cpu_pairs = picks.iter().map(|p| p.rows.len() as u64).sum();
        picks
    }

    /// Moves the CPU's part on without waiting: takes the sums of its jobs when they have
    /// run and hands them to the part. Returns whether the CPU's part is done (or there was
    /// none).
    fn serve_cpu(
        &mut self,
        part: &mut Part<B>,
        env: &StepEnv<'_, B>,
        feed: &mut Feed<B>,
    ) -> Result<bool, Error> {
        if self.cpu.as_ref().is_some_and(WideCpu::is_done) {
            let cpu = self.cpu.take().expect("the CPU's part");
            let rows = cpu.rows();
            let n = feed.layout().shapes[self.at].n_embd as usize;
            let mut sums = vec![0.0f32; rows.len() * n];
            feed.store.wide_cpu_end(cpu, &mut sums)?;
            self.cpu_sums = Some((rows.start, sums));
        }
        if let Some((first, sums)) = &self.cpu_sums {
            if !part.add_cpu_sums(env, *first, sums)? {
                return Ok(false);
            }
            self.cpu_sums = None;
        }
        Ok(self.cpu.is_none() && self.cpu_sums.is_none())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// The worker's thread comes to a layer when the mixer's has gone on to the next one: the
    /// layer's picks are there, and the next one's only once their copies have run. Before #135
    /// was fixed the first look at layer 0 here said no, and so did every later one.
    #[test]
    fn a_worker_that_comes_late_finds_the_picks_of_its_layer() {
        let enqueued = Enqueued::default();
        let ran = || Ok::<bool, Error>(true);
        let runs = || Ok::<bool, Error>(false);
        // Nothing is enqueued: whatever the event says is of a pass before.
        assert!(!enqueued.arrived(0, ran).unwrap());
        enqueued.mark(0);
        assert!(!enqueued.arrived(0, runs).unwrap());
        assert!(enqueued.arrived(0, ran).unwrap());
        assert!(!enqueued.arrived(1, ran).unwrap());
        // The mixer's thread has seen layer 0's arrive and has enqueued layer 1's, whose copies
        // wait on its device for the worker's output of layer 0.
        enqueued.mark(1);
        assert!(enqueued.arrived(0, runs).unwrap());
        assert!(!enqueued.arrived(1, runs).unwrap());
        assert!(enqueued.arrived(1, ran).unwrap());
        // The next pass.
        enqueued.reset();
        assert!(!enqueued.arrived(0, ran).unwrap());
        assert!(!enqueued.arrived(1, ran).unwrap());
    }

    /// Where a thread is in the layers of a pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    enum At {
        /// Its next step enqueues the copies of the layer's picks and the event behind them, or,
        /// on the worker, sends its output of the layer before.
        Enqueue,
        /// The mixer's: the copies are enqueued and not counted yet.
        Mark,
        /// Its next step asks whether the layer's picks have arrived.
        Ask,
        /// It reads the layer's picks.
        Read,
    }

    /// A pass of two parts between two of their steps.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Pass {
        mixer: (usize, At),
        worker: (usize, At),
        /// The count ([`Enqueued`]), the layer the event was last recorded for, and how many
        /// layers' copies the mixer's device has run: the buffer holds the last one's picks.
        count: usize,
        recorded: Option<usize>,
        ran: usize,
        /// The layers whose output the worker has sent.
        sent: usize,
    }

    const LAYERS: usize = 4;

    impl Pass {
        fn arrived(&self, layer: usize) -> bool {
            let enqueued = Enqueued(AtomicUsize::new(self.count));
            let copied = || Ok::<bool, Error>(self.recorded.is_some_and(|l| self.ran > l));
            enqueued.arrived(layer, copied).unwrap()
        }

        fn is_over(&self) -> bool {
            self.mixer.0 == LAYERS && self.worker.0 == LAYERS
        }

        /// What can happen next: a step of the mixer's thread, of the worker's, or of the
        /// mixer's device. Neither thread has to wait for the other: the ring of inboxes holds
        /// a layer of a short prompt.
        fn next(&self) -> Vec<Pass> {
            let mut all = Vec::new();
            let mut step = |to: Pass| all.push(to);
            let (layer, at) = self.mixer;
            if layer < LAYERS {
                match at {
                    At::Enqueue => {
                        step(Pass { mixer: (layer, At::Mark), recorded: Some(layer), ..*self })
                    }
                    At::Mark => step(Pass { mixer: (layer, At::Ask), count: layer + 1, ..*self }),
                    At::Ask if self.arrived(layer) => {
                        step(Pass { mixer: (layer, At::Read), ..*self });
                    }
                    At::Ask => {}
                    At::Read => step(Pass { mixer: (layer + 1, At::Enqueue), ..*self }),
                }
            }
            let (layer, at) = self.worker;
            if layer < LAYERS {
                match at {
                    At::Enqueue | At::Mark => step(Pass { worker: (layer, At::Ask), ..*self }),
                    At::Ask if self.arrived(layer) => {
                        step(Pass { worker: (layer, At::Read), ..*self });
                    }
                    At::Ask => {}
                    // Its output of the layer follows what it computes of the picks.
                    At::Read => {
                        step(Pass { worker: (layer + 1, At::Enqueue), sent: layer + 1, ..*self });
                    }
                }
            }
            // The copies of a layer run behind its routers, which take the worker's output of
            // the layer before.
            let next = self.ran;
            if next < LAYERS && self.recorded.is_some_and(|l| l >= next) && self.sent >= next {
                step(Pass { ran: next + 1, ..*self });
            }
            all
        }
    }

    /// Every order in which the mixer's thread, the worker's and the mixer's device can do their
    /// steps of a pass: none stands still, and each thread reads its layer's picks, which no copy
    /// overwrites meanwhile. (With `arrived` as it was before #135, which asked for the count of
    /// the layer alone, the passes whose worker looks after the mixer's next `mark` stood still.)
    #[test]
    fn no_order_of_the_two_threads_steps_makes_a_pass_stand_still() {
        let begin = Pass {
            mixer: (0, At::Enqueue),
            worker: (0, At::Enqueue),
            count: 0,
            recorded: None,
            ran: 0,
            sent: 0,
        };
        let (mut seen, mut left, mut late, mut ended) = (HashSet::from([begin]), vec![begin], 0, 0);
        while let Some(pass) = left.pop() {
            for (layer, at) in [pass.mixer, pass.worker] {
                if at == At::Read {
                    assert_eq!(pass.ran, layer + 1, "other picks than its layer's: {pass:?}");
                }
            }
            late += usize::from(pass.worker.1 == At::Ask && pass.count > pass.worker.0 + 1);
            ended += usize::from(pass.is_over());
            let next = pass.next();
            assert!(pass.is_over() || !next.is_empty(), "a pass that stands still: {pass:?}");
            left.extend(next.into_iter().filter(|to| seen.insert(*to)));
        }
        assert!(late > 0, "no worker came late");
        assert_eq!(ended, 1);
    }
}
