//! What the threads that drive a step share: the expert store behind a lock,
//! the reader of the n-gram table's rows, and counters that say how far each
//! part's step has got. The runtime's device threads (`runtime.rs`) and the
//! hand-driven [`Session`](super::Session) step the parts through it alike.
//!
//! The store has one owner at a time. It sits behind a lock that a thread
//! serving it never waits for: whoever finds it free serves it for all parts
//! (hands over the route records that have arrived, polls reads and copies),
//! and whoever does not goes on. A thread serves it whenever it would otherwise
//! wait: for the lead ([`LEAD_LAYERS`]), for the rows of the n-gram table, for
//! the experts a wide step misses, and for the end of its step. A thread whose
//! work needs the store (the rounds of a wide step's missed experts) takes it
//! and waits, and the threads that only serve it leave it alone meanwhile
//! (`yielding.rs`): on two devices split by layers, the second's wait for a
//! pass's rows otherwise kept the first from its experts until the pass stood
//! still (#122).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use ares_api::{DriveReads, ExpertStats};
use ares_core::units::Bytes;
use ares_gpu::{DevicePtr, MAX_BATCH};
use ares_runtime::expert_store::PoolSeat;
use ares_runtime::vram::{VramHeld, VramUser};
use ares_runtime::{
    DropLatch, ExpertsWorth, Kept, ModelError, PinnedRam, RecordView, SequenceFault,
};

use super::feed::{Feed, drive_reads};
use super::invalid;
use super::misses::{Misses, Progress, SpanPicks, WideStats};
use super::ngram::NgramFeed;
use super::options::{HandOver, WorkerLag};
use super::part::{HostFlags, Part, PassSizes, Pieces, StepEnv};
use super::placement::Placement;
use super::runtime::{Choice, PassKey, PassLoan, StageCost};
use super::yielding::Yielding;
use crate::blocks::far::{FarPools, FarTotals, Yield};
use crate::mixture::backend::prelude::*;
use crate::pipeline::Shape;
use ares_gpu::Cuda;

/// How many layers a device thread enqueues ahead of the last layer of its
/// part whose route record the store has handled.
///
/// A step is not enqueued blind to its end: a layer that misses an expert
/// makes the device wait for the host, and the driver's queue of commands for
/// a device is finite. A host that goes on enqueuing the rest of the step (a
/// layer is about 30 launches, a step of 48 layers 1 300) fills that queue,
/// blocks inside a launch, and can then no longer bring the expert the device
/// waits for. Seen as a step that never ends, on one device from the first
/// prompt step on, on two devices with a few hundred timed events more per
/// step. The host enqueues much faster than a device computes, so staying
/// this far ahead never leaves a device without work.
pub(super) const LEAD_LAYERS: usize = 6;

/// How long a failed step serves the store, so that the kernels that wait for
/// an expert can end, and lets the kernels go that wait for the other device,
/// before the device threads leave it.
const DRAIN: Duration = Duration::from_secs(5);

/// Steps between two times the tier of experts says what its slots in RAM spare
/// ([`PinnedRam::set_experts_worth`]).
const TELL_WORTH_EVERY: usize = 64;

/// How often a failed step lets the kernels go that wait for the other device
/// ([`Flow::release_waiters`]).
const RELEASE_EVERY: Duration = Duration::from_micros(200);

/// How often a wait of a second or more looks at what the steps moved ([`Flow::check`]).
const LOOK_EVERY: Duration = Duration::from_millis(10);

/// How long the tier of experts locks pieces at a time when it may hold
/// more and no step runs: the thread that watches the machine's memory does
/// it, it must look again soon, and a step that begins waits for it.
const GROW_SLICE: Duration = Duration::from_millis(40);

/// How long each try to make room in the RAM limit for the K and V beyond
/// VRAM waits for what is on its way into the tier of experts before the tier
/// gives pieces up (`blocks/far/pools.rs`).
const FAR_SHRINK_WAIT: Duration = Duration::from_millis(200);

/// How long the tier of experts may take, over its tries, to give past its allowance the room
/// the checkpoint places of a step lack ([`Flow::make_room_for_places`]), as long as the
/// K and V's wait (`FAR_WAIT` in `blocks/far/pools.rs`).
const PLACES_WAIT: Duration = Duration::from_secs(10);

/// Where the host's time of the steps went, in nanoseconds summed over the threads that drive
/// them: enqueuing layers, the store's work, waiting at the lead ([`LEAD_LAYERS`]) or at a layer
/// the step is split at, and waiting for rows of the n-gram table. The wait at a layer is for the
/// device until its route record is here, and then for the experts it misses: for the CPU's jobs,
/// uploads and reads of the drive. A thread that waits looks at the store again and again: a look
/// that found something to do (a route record handed over, a read or a copy that had ended) is the
/// store's work, one that found nothing is part of the wait. Counted as the store's, it would make
/// a slow device look like a slow store (#514).
#[derive(Debug, Default)]
pub(super) struct HostClock {
    launch: AtomicU64,
    store: AtomicU64,
    lead: AtomicU64,
    finish: AtomicU64,
    rows: AtomicU64,
}

impl HostClock {
    fn add(counter: &AtomicU64, since: Instant) -> Duration {
        let spent = since.elapsed();
        counter.fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
        spent
    }

    /// What was counted since the last call, as (launches, store, lead, the store's end of
    /// the step, rows of the n-gram table), and zero again.
    pub(super) fn take(&self) -> [Duration; 5] {
        let take = |c: &AtomicU64| Duration::from_nanos(c.swap(0, Ordering::Relaxed));
        [&self.launch, &self.store, &self.lead, &self.finish, &self.rows].map(take)
    }
}

/// How the picks of the steps of few rows were served, counted since the engine started: for a
/// line of the step profile, which says what it grew by. (`cpu` holds the experts the CPU computed
/// for wide steps too, so a line with a prompt in it can say more of them than picks.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Served {
    /// Whether the steps are split at the experts, so that a layer can need the host.
    pub(super) split: bool,
    /// Picks that had no slot in VRAM when their route record arrived; of them those the
    /// devices read where they lie in RAM, and those the CPU computed. The rest was uploaded.
    pub(super) misses: u64,
    pub(super) in_place: u64,
    pub(super) cpu: u64,
    /// Layers of steps split at the experts that were enqueued without the split
    /// ([`Flow::look_ahead`]).
    pub(super) ahead: u64,
    /// Layers that ran in a recorded graph ([`Flow::enqueue_piece`]).
    pub(super) recorded: u64,
}

/// The mixture's part of a line of the step profile over `steps` steps: where the host's time
/// of a step went, how many steps only drafted and what one took (`drafting`), how the misses of
/// a step were served, and how many of the model's `layers` layers a step that ran them enqueued
/// ahead of the host and as graphs, from `then` to `now`. The layers come first, where the steps
/// are split or recorded: they say what kind of step the other numbers are of.
pub(super) fn profile_line(
    steps: u32,
    layers: usize,
    host: [Duration; 5],
    drafting: (u32, Duration),
    then: Served,
    now: Served,
) -> String {
    let n = f64::from(steps.max(1));
    let [launch, store, lead, finish, rows] = host.map(|time| time.as_secs_f64() * 1e3 / n);
    let per = |now: u64, then: u64| now.saturating_sub(then) as f64 / n;
    let misses = per(now.misses, then.misses);
    let (in_place, cpu) = (per(now.in_place, then.in_place), per(now.cpu, then.cpu));
    let ran = f64::from(steps.saturating_sub(drafting.0).max(1));
    let a_step = |now: u64, then: u64| now.saturating_sub(then) as f64 / ran;
    let mut line = "the mixture: ".to_owned();
    if now.split {
        let ahead = a_step(now.ahead, then.ahead);
        line.push_str(&format!("{ahead:.1} of {layers} layers a step ahead of the host, "));
    }
    if now.recorded > then.recorded {
        let recorded = a_step(now.recorded, then.recorded);
        line.push_str(&format!("{recorded:.1} of {layers} layers a step as recorded graphs, "));
    }
    line.push_str(&format!(
        "{launch:.2} ms a step launching, {lead:.2} ms waiting for the device and for missing \
         experts, {store:.2} ms the expert store's work, {rows:.2} ms for rows of the n-gram table, \
         {finish:.2} ms ending the step; {misses:.1} picks a step without a slot: {in_place:.1} \
         read in RAM, {:.1} uploaded, {cpu:.1} computed by the CPU",
        (misses - in_place - cpu).max(0.0)
    ));
    if drafting.0 > 0 {
        line.push_str(&format!(
            "; {} of the steps only drafted, {:.2} ms each",
            drafting.0,
            drafting.1.as_secs_f64() * 1e3 / f64::from(drafting.0)
        ));
    }
    line
}

/// The drives' part of a line of the step profile over `steps` steps: what each gave a step of
/// each kind of reads from `then` to `now`, how long it was asked for something, and how long a
/// chunk a step waited for took there. Empty where nothing was read.
pub(super) fn drives_line(steps: u32, then: &[DriveReads], now: &[DriveReads]) -> String {
    let n = f64::from(steps.max(1));
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut line = String::new();
    for now in now {
        let then = then.iter().find(|then| (&then.drive, &then.reads) == (&now.drive, &now.reads));
        let read = then.map_or_else(|| now.clone(), |then| now.since(then));
        if read.chunks == 0 {
            continue;
        }
        line.push_str(&format!(
            "; {} from {}: {:.2} MiB a step in {:.2} ms",
            if read.reads == "ngram" { "rows of the n-gram table" } else { "experts" },
            read.drive,
            read.bytes as f64 / f64::from(1 << 20) / n,
            ms(read.busy_ns) / n,
        ));
        if read.demand_chunks > 0 {
            line.push_str(&format!(
                ", {:.1} reads waited for {:.2} ms each",
                read.demand_chunks as f64 / n,
                ms(read.demand_ns) / read.demand_chunks as f64
            ));
        }
    }
    line
}

/// The expert store, the rows of the n-gram table, and the counters that tell
/// the threads how far each part's step has got.
pub(super) struct Flow<B: MixtureGpu = Cuda> {
    pub(super) feed: Yielding<Feed<B>>,
    pub(super) ngram: Yielding<NgramFeed>,
    /// Per part: the layers of the running step that it has enqueued, and the
    /// layers whose route records the store has handled.
    pub(super) enqueued: Vec<AtomicUsize>,
    pub(super) followed: Vec<AtomicUsize>,
    /// The step the store has begun, and how many parts have ended it.
    pub(super) begun: AtomicU64,
    pub(super) finished: AtomicUsize,
    /// Steps since the tier of experts last weighed its RAM against the prompt cache's (#211).
    pub(super) worth_steps: AtomicUsize,
    /// Set by a part whose step failed, so that the others give up.
    pub(super) failed: AtomicBool,
    /// Uploads and reads the store had finished the last time anyone looked.
    pub(super) uploads_seen: AtomicU64,
    pub(super) stall: Duration,
    /// For a wait that has stood still a while ([`Flow::check`]): what the steps
    /// had moved when it was last seen to change, when, and when it was last looked at.
    pub(super) moved_at: Mutex<(u64, Instant, Instant)>,
    /// Reads of the n-gram table's rows done the last time anyone looked.
    pub(super) ngram_seen: AtomicU64,
    /// The tokens of the conversations kept above the tier when the log last said that they give
    /// way: it says it once, not at every step that takes some of them.
    pub(super) kept_told: AtomicU64,
    /// What the store counted, summed over the times it was read.
    pub(super) totals: Mutex<ExpertStats>,
    /// What the wide steps found and waited for, since the engine started.
    pub(super) wide: Mutex<WideStats>,
    /// The most rows of a step on the parts' own scratch; a wider step runs on
    /// VRAM the expert slots lend: per part its bytes and where they lie.
    pub(super) own_rows: u32,
    pub(super) lent: Vec<Vec<u64>>,
    pub(super) lent_at: Vec<Option<Pieces>>,
    /// Whether the running step, or the last one while none runs, runs on the loan.
    pub(super) on_loan: AtomicBool,
    /// Whether a loan holds slots of the MTP block's experts
    /// ([`ExpertStore::drafter_on_loan`](ares_runtime::expert_store::ExpertStore::drafter_on_loan)):
    /// the block drafts nothing until they are back.
    pub(super) drafter_lent: AtomicBool,
    /// Prompts read layer by layer (`runtime/pass.rs`): the most rows of one (0: none), what
    /// each part keeps of a row, the picks of a row, and the loan of the pass that runs or
    /// ran last.
    pub(super) pass_rows: u32,
    /// The most rows of a micro-batch of a pass: the parts' own rows, or more where the
    /// expert slots lend the scratch of wider micro-batches for the pass (#409).
    pub(super) pass_micro: u32,
    pub(super) pass_sizes: Vec<PassSizes>,
    pub(super) top_k: u32,
    pub(super) pass: Mutex<Option<PassLoan>>,
    /// The number of the pass that read its last rows in the running step (0: none).
    pub(super) pass_completed: AtomicU64,
    /// In a step of a pass: a part paused it; and by layers, per hop (the sending device's
    /// index), the residuals of micro-batches the device before has handed over and the
    /// next has released, and whether the sender has stopped handing them over in a pause.
    pub(super) pass_paused: AtomicBool,
    pub(super) pass_sent: Vec<AtomicUsize>,
    pub(super) pass_released: Vec<AtomicUsize>,
    pub(super) pass_stopped: Vec<AtomicBool>,
    /// Both devices on every layer: the pieces of the pass the mixer has let run, and the
    /// picks its router made, which the worker takes.
    pub(super) pass_go: AtomicU64,
    pub(super) pass_picks: Mutex<Option<(u64, Arc<SpanPicks<B>>)>>,
    /// The passes that took a loan so far: each is numbered by it.
    pub(super) pass_count: AtomicU64,
    /// Both devices on every layer, what happens once a part has read what the other sent it of a
    /// micro-batch, where the next one's goes to the same place and nothing else holds it back:
    /// a worker the experts' input of the pass's first layer, the mixer the workers' shares of the
    /// last layer's output.
    pub(super) pass_inputs: Mutex<PassReads<B::Event>>,
    pub(super) pass_reads: Mutex<PassReads<B::Event>>,
    /// Per part: what its layers took in the passes read so far (`runtime/hand_over.rs`).
    pub(super) pass_stage: Mutex<Vec<StageCost>>,
    /// Whether the parts hold a range of layers each, and how a pass goes from one to the next
    /// (the option, and what the last pass of several groups chose).
    pub(super) by_layers: bool,
    pub(super) hand_over: HandOver,
    pub(super) pass_choice: Mutex<Option<Choice>>,
    /// How a test holds the worker's thread back in a pass.
    pub(super) worker_lag: Option<WorkerLag>,
    /// For tests with [`WorkerLag::AwaitAsk`]: whether the hold is on
    /// ([`Mixture::set_await_ask`](super::Mixture::set_await_ask)).
    pub(super) await_ask_armed: AtomicBool,
    /// For tests with [`WorkerLag::LayersAwaitAsk`]: the last part has reached its hold.
    pub(super) layers_lag_at: AtomicBool,
    /// For tests with [`WorkerLag::BetweenLooks`]: the worker has reached its hold.
    pub(super) between_looks: AtomicBool,
    /// The far pools of the parts and of the MTP block (`blocks/far.rs`), what
    /// of them is in use and locked, and whether a step was prepared
    /// (`blocks/far/pools.rs`).
    pub(super) far: FarPools,
    /// The counters of the parts' copies in VRAM of far blocks (#318), where they keep some.
    pub(super) far_totals: Vec<FarTotals<B>>,
    pub(super) ram: PinnedRam,
    /// Where the load's log lines go, when it has a log (#246: what the model says of the RAM
    /// it gives and takes is never silent).
    pub(super) log: Option<super::usage::Log>,
    /// Per part: its device's ordinal, and the bytes the tier of experts may
    /// hold of its memory, as the watch over the devices' memory allows
    /// (`ares_runtime::vram`); `u64::MAX` until it says. What the tier held
    /// there when someone last looked, for a look that finds the store busy.
    pub(super) ordinals: Vec<u32>,
    /// The model's seat in the pool of the process's expert tiers, which the watch over the
    /// devices' memory divides each device's memory by.
    pub(super) seat: Option<Arc<PoolSeat>>,
    pub(super) vram_allowed: Vec<AtomicU64>,
    pub(super) vram_seen: Mutex<Vec<VramHeld>>,
    /// What the tier of experts held of each part's device when the parts reserved it in their
    /// ledgers ([`Flow::books_settled`]).
    pub(super) vram_booked: Vec<u64>,
    /// Both devices on every layer: per part, the way out of its kernels that
    /// wait for the other part's ([`Flow::release_waiters`]), while the part is
    /// open.
    pub(super) exits: Vec<Mutex<Option<Exit<B>>>>,
    /// Where the host's time went, and the layers of split steps that were enqueued without a
    /// wait for the host ([`Flow::look_ahead`]), and those that ran in a recorded graph.
    pub(super) host: HostClock,
    pub(super) layers_ahead: AtomicU64,
    /// Whether a part splits its steps at the experts ([`Part::splits_steps`]).
    pub(super) split: AtomicBool,
    pub(super) layers_recorded: AtomicU64,
    /// Says when everything above has been dropped: the slots in VRAM, the RAM tier and the
    /// far pools. It stays the last field.
    pub(super) gone: DropLatch,
}

/// Per part, the number of a pass, and per micro-batch the event behind which that part has read what
/// another sent it. Each part has a list of its own: several workers read the same rows, each in its
/// own time.
pub(super) struct PassReads<E>(Vec<(u64, Vec<Arc<E>>)>);

impl<E> PassReads<E> {
    pub(super) fn new(parts: usize) -> Self {
        Self((0..parts).map(|_| (0, Vec::new())).collect())
    }

    /// Part `part` has enqueued its read of micro-batch `m` in the pass numbered `generation`, behind
    /// which `read` happens.
    pub(super) fn mark(&mut self, part: usize, generation: u64, m: usize, read: E) {
        let reads = &mut self.0[part];
        if reads.0 != generation {
            *reads = (generation, Vec::new());
        }
        debug_assert_eq!(reads.1.len(), m, "a part marks its reads in order");
        reads.1.push(Arc::new(read));
    }

    /// What happens behind that read, once `part` has enqueued it.
    pub(super) fn of(&self, part: usize, generation: u64, m: usize) -> Option<Arc<E>> {
        let (of, reads) = &self.0[part];
        reads.get(m).filter(|_| *of == generation).cloned()
    }
}

/// What lets the kernels of a part go that wait on its device for the flags the other part's
/// kernels write: the flags, and how many exchanges a step numbers.
pub(super) struct Exit<B: MixtureGpu = Cuda> {
    escape: B::Escape,
    /// Per region of the exchange buffer its flags and, on the host route, the flags of the
    /// part's mailbox, which its relays wait for.
    flags: Vec<(DevicePtr, Option<HostFlags>)>,
    per_step: u32,
}

impl<B: MixtureGpu> Exit<B> {
    /// The exit of a part on `device` whose flags are the `n` at each of `flags` (with the
    /// mailbox's of each on the host route), in steps that number `per_step` exchanges.
    ///
    /// # Safety
    ///
    /// The flags must be the part's, on `device`, and live until the exit is taken out of
    /// the flow ([`Flow::close_exit`]).
    pub(super) unsafe fn new(
        device: &B::Device,
        flags: Vec<(DevicePtr, Option<HostFlags>)>,
        n: u32,
        per_step: u32,
    ) -> Result<Self, ModelError> {
        Ok(Self { escape: B::escape(device, n as usize)?, flags, per_step })
    }

    /// Writes the flags ahead of every exchange of step `step` and of any step near it: the
    /// mailbox's first, so a relay that goes on sets the part's flags as far ahead.
    fn release(&mut self, step: u64) -> Result<(), ModelError> {
        let ahead = (step as u32).wrapping_mul(self.per_step).wrapping_add(1 << 30);
        // SAFETY: the flags are the escape's and the mailbox's, and live as long as the exit
        // (`Exit::new`).
        unsafe {
            for (flags, mailbox) in &self.flags {
                if let Some(mailbox) = mailbox {
                    mailbox.write(ahead);
                }
                B::escape_write(&mut self.escape, *flags, ahead)?;
            }
        }
        Ok(())
    }
}

thread_local! {
    /// The flows whose feed locks this thread holds through [`Flow::lock_feed`], by the
    /// address of each flow: a thread may hold two flows' locks at once (a test or tool with
    /// two sessions), but taking the same flow's lock again would wait for itself (#374).
    static FEED_LOCKS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The feed lock held, which remembers on the thread which flow it is: a thread that took the
/// same flow's lock again would wait for itself forever (`std::sync::Mutex` is not reentrant;
/// #374). Derefs to the [`Feed`] the guard keeps.
pub(super) struct FeedGuard<'a, B: MixtureGpu = Cuda> {
    feed: MutexGuard<'a, Feed<B>>,
    flow: usize,
}

impl<B: MixtureGpu> std::ops::Deref for FeedGuard<'_, B> {
    type Target = Feed<B>;

    fn deref(&self) -> &Feed<B> {
        &self.feed
    }
}

impl<B: MixtureGpu> std::ops::DerefMut for FeedGuard<'_, B> {
    fn deref_mut(&mut self) -> &mut Feed<B> {
        &mut self.feed
    }
}

impl<B: MixtureGpu> Drop for FeedGuard<'_, B> {
    fn drop(&mut self) {
        FEED_LOCKS.with(|locks| {
            let mut locks = locks.borrow_mut();
            if let Some(at) = locks.iter().rposition(|&flow| flow == self.flow) {
                locks.swap_remove(at);
            }
        });
    }
}

impl<B: MixtureGpu> Flow<B> {
    /// The flow of `parts` parts over `feed` and `ngram`: no step runs on VRAM the
    /// expert slots lend and none is read layer by layer (the runtime says where its
    /// loans lie), and no K or V lies beyond VRAM. A step that stands still for `stall`
    /// is given up.
    pub(super) fn new(
        feed: Feed<B>,
        ngram: NgramFeed,
        parts: usize,
        stall: Duration,
        own_rows: u32,
        top_k: u32,
        ram: PinnedRam,
    ) -> Self {
        let ram_bytes = feed.store.ram_bytes().0;
        Self {
            feed: Yielding::new(feed),
            ngram: Yielding::new(ngram),
            enqueued: (0..parts).map(|_| AtomicUsize::new(0)).collect(),
            followed: (0..parts).map(|_| AtomicUsize::new(0)).collect(),
            begun: AtomicU64::new(0),
            finished: AtomicUsize::new(0),
            // The first step that knows something tells it, too.
            worth_steps: AtomicUsize::new(TELL_WORTH_EVERY - 1),
            failed: AtomicBool::new(false),
            uploads_seen: AtomicU64::new(0),
            stall,
            moved_at: Mutex::new((0, Instant::now(), Instant::now())),
            ngram_seen: AtomicU64::new(0),
            kept_told: AtomicU64::new(0),
            totals: Mutex::new(ExpertStats { ram_tier_bytes: ram_bytes, ..Default::default() }),
            wide: Mutex::new(WideStats::default()),
            log: None,
            own_rows,
            lent: vec![Vec::new(); parts],
            lent_at: vec![None; parts],
            on_loan: AtomicBool::new(false),
            drafter_lent: AtomicBool::new(false),
            pass_rows: 0,
            pass_micro: own_rows,
            pass_sizes: Vec::new(),
            top_k,
            pass: Mutex::new(None),
            pass_completed: AtomicU64::new(0),
            pass_paused: AtomicBool::new(false),
            pass_sent: (0..parts.saturating_sub(1)).map(|_| AtomicUsize::new(0)).collect(),
            pass_released: (0..parts.saturating_sub(1)).map(|_| AtomicUsize::new(0)).collect(),
            pass_stopped: (0..parts.saturating_sub(1)).map(|_| AtomicBool::new(false)).collect(),
            pass_go: AtomicU64::new(0),
            pass_picks: Mutex::new(None),
            pass_count: AtomicU64::new(0),
            pass_inputs: Mutex::new(PassReads::new(parts)),
            pass_reads: Mutex::new(PassReads::new(parts)),
            pass_stage: Mutex::new(vec![StageCost::default(); parts]),
            by_layers: false,
            hand_over: HandOver::Measured,
            pass_choice: Mutex::new(None),
            worker_lag: None,
            await_ask_armed: AtomicBool::new(true),
            layers_lag_at: AtomicBool::new(false),
            between_looks: AtomicBool::new(false),
            far: FarPools::default(),
            far_totals: Vec::new(),
            ram,
            ordinals: Vec::new(),
            seat: None,
            vram_allowed: (0..parts).map(|_| AtomicU64::new(u64::MAX)).collect(),
            vram_seen: Mutex::new(Vec::new()),
            vram_booked: Vec::new(),
            exits: (0..parts).map(|_| Mutex::new(None)).collect(),
            host: HostClock::default(),
            layers_ahead: AtomicU64::new(0),
            split: AtomicBool::new(false),
            layers_recorded: AtomicU64::new(0),
            gone: DropLatch::new(),
        }
    }

    pub(super) fn parts(&self) -> usize {
        self.enqueued.len()
    }

    /// Adds what the wide steps found since the last call to the totals. The experts of a
    /// layer that a wide step found in a slot are hits and the others are picks the store
    /// counts when it brings them (as misses, never as hits).
    /// The totals are added to under the feed lock, so that what the feed has counted and the
    /// totals always sum to every count once (`Mixture::expert_counts` reads both).
    pub(super) fn fold_wide(&self) {
        let mut feed = self.lock_feed();
        let wide = feed.take_wide();
        let found = wide.picked - wide.missing;
        let mut totals = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        totals.picks += found;
        totals.hits += found;
        totals.wait_us += wide_wait_us(&wide);
        drop(totals);
        drop(feed);
        self.wide.lock().unwrap_or_else(|e| e.into_inner()).add(&wide);
    }

    pub(super) fn fail(&self) {
        self.failed.store(true, Ordering::SeqCst);
    }

    /// The store, once no other thread holds it: for work that needs it. The threads
    /// that only serve it ([`Flow::pump`]) leave it to this one meanwhile.
    ///
    /// A thread that already holds this flow's feed lock fails with a clear message instead
    /// of waiting for itself (#374): `std::sync::Mutex` is not reentrant, and a try-lock on
    /// the held mutex returns an error rather than hanging. The panic unwinds in test builds
    /// (the device worker catches it and fails the step); the release profile sets
    /// `panic = "abort"`, so there it prints the message and ends the process.
    pub(super) fn lock_feed(&self) -> FeedGuard<'_, B> {
        let flow = std::ptr::from_ref(self) as usize;
        let held = FEED_LOCKS.with(|locks| locks.borrow().contains(&flow));
        if held {
            match self.feed.try_lock_for_reentry() {
                Err(error) => panic!(
                    "the feed lock of this flow is taken again on the thread that holds it: \
                     {error}"
                ),
                Ok(_) => unreachable!("this thread holds the feed lock of this flow"),
            }
        }
        let feed = self.feed.lock();
        FEED_LOCKS.with(|locks| locks.borrow_mut().push(flow));
        FeedGuard { feed, flow }
    }

    /// The tier of experts in RAM follows `allowance`, the bytes it may hold.
    /// Called by the thread that watches the machine's memory. A running
    /// step gives pieces up when it ends ([`Flow::finish`]), and the conductor
    /// takes one before each step ([`Flow::before_step`]); when no step runs,
    /// this gives them up and locks pieces for a while, and no step begins
    /// meanwhile: the driver's unlock waits for the device, and a step's
    /// kernels can wait for the store, which this thread holds. What it gives
    /// up while a step runs is unlocked when the step ends
    /// ([`ares_gpu::gate::retire`]).
    pub(super) fn follow_ram(&self, ram: &PinnedRam, allowance: u64) {
        let mut feed = self.lock_feed();
        feed.store.set_ram_target(allowance);
        feed.store.set_visible_target(ram.experts_visible_most());
        if feed.store.waiting() > 0 {
            return;
        }
        if feed.store.shrink_ram(Duration::ZERO).is_err() {
            self.fail();
        }
        drop(feed.store.take_released());
        if let Some(floor) = feed.store.ram_floor() {
            ram.experts_floor(floor);
        }
        let begun = Instant::now();
        while begun.elapsed() < GROW_SLICE && !feed.store.in_step() {
            // Only while no step runs, without waiting for one: a step that
            // begins would wait for the store, which this thread holds.
            if !matches!(ares_gpu::gate::try_change(|| feed.store.grow_ram(1)), Some(Ok(1))) {
                break;
            }
        }
    }

    /// What the tier of experts holds of every device's memory, by the
    /// devices' ordinals, read from `feed`.
    fn vram_of(&self, feed: &Feed<B>) -> Vec<VramHeld> {
        let held: Vec<VramHeld> = (0..self.ordinals.len())
            .map(|d| {
                let (held, most) = feed.store.vram_elastic(d);
                let at_floor = feed.store.vram_at_floor(d);
                VramHeld { ordinal: self.ordinals[d], held, most, at_floor }
            })
            .collect();
        *self.vram_seen.lock().unwrap_or_else(|e| e.into_inner()) = held.clone();
        held
    }

    /// The tier of experts holds what the parts' ledgers have booked for it: before anything may
    /// make it give or take.
    pub(super) fn books_settled(&mut self) {
        self.vram_booked = self.vram().iter().map(|v| v.held).collect();
    }

    /// What the tier of experts has taken of every device since the parts' ledgers booked it,
    /// by the devices' ordinals; less than 0 for what it has given back.
    pub(super) fn vram_since_booked(&self) -> Vec<(u32, i64)> {
        let now = self.vram();
        debug_assert_eq!(now.len(), self.vram_booked.len(), "the books were settled at the start");
        now.iter()
            .zip(&self.vram_booked)
            .map(|(v, booked)| (v.ordinal, v.held as i64 - *booked as i64))
            .collect()
    }

    /// The tier of experts in VRAM follows what the watch over the devices'
    /// memory allows: the targets go to the store, and when no step runs the
    /// tier gives what is above them now and takes pieces for a while, as
    /// [`Flow::follow_ram`] does; while a step runs, its end gives
    /// ([`Flow::finish`]) and the conductor takes before the next one
    /// ([`Flow::before_step`]).
    fn follow_vram(&self, feed: &mut Feed<B>) {
        for (d, allowed) in self.vram_allowed.iter().enumerate() {
            feed.store.set_vram_target(d, allowed.load(Ordering::Acquire));
        }
        if feed.store.in_step() || feed.store.waiting() > 0 {
            return;
        }
        for d in 0..self.vram_allowed.len() {
            if feed.store.shrink_vram(d, Duration::ZERO).is_err() {
                self.fail();
                return;
            }
        }
        let begun = Instant::now();
        for d in 0..self.vram_allowed.len() {
            while begun.elapsed() < GROW_SLICE && !feed.store.in_step() {
                // Only while no step runs, without waiting for one: a step
                // that begins would wait for the store, which this thread
                // holds.
                if !matches!(ares_gpu::gate::try_change(|| feed.store.grow_vram(d, 1)), Some(Ok(1)))
                {
                    break;
                }
            }
        }
    }

    /// The step of `record` is about to be handed to the devices (on the
    /// conductor's thread, while no step runs): the far pools lock the
    /// pieces of the far pages the step's tables name and give back the
    /// others, and the tier of experts takes a piece more when it may hold
    /// more (a lock takes tens of milliseconds, so a piece a step, and none
    /// before a step that only drafts). Page-locked memory changes here and
    /// not inside the step (see "Host memory" in `docs/dev/architecture/host-memory.md`).
    pub(super) fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        let mut feed = self.lock_feed();
        // The number `begin` knows the step by (see `MixtureDevice::enqueue_step`) is the
        // record's plus one.
        let mut tier = TierYield::new(&mut feed, false);
        let prepared = self.far.before_step(record, &mut tier);
        if prepared.is_err() {
            tier.log_unsettled(self.log.as_deref());
        }
        prepared?;
        if !record.drafts_only() {
            feed.store.grow_ram(1).map_err(|e| invalid(e.to_string()))?;
            // A piece of VRAM more when the watch allows it, for each device.
            for (d, allowed) in self.vram_allowed.iter().enumerate() {
                feed.store.set_vram_target(d, allowed.load(Ordering::Acquire));
                feed.store.grow_vram(d, 1).map_err(|e| invalid(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// The K and V beyond VRAM of the pool pages `live` (a flag per pool page) are
    /// about to be in use: the pieces of the far pools they lie in are locked and the
    /// others given back, the tier of experts giving what its allowance no longer
    /// holds (`blocks/far/pools.rs`). Returns the bytes the RAM limit still lacks (0:
    /// room enough) for the conductor, which makes the prompt cache give way and
    /// asks again, or ends a request ([`ares_runtime::Model::make_room`]). The pages
    /// in use from now on are those of `live`, as a record's tables would name them.
    /// `past`: the prompt cache had nothing more to give, and the tier gives past its
    /// allowance what the K and V lack, down to its floor
    /// ([`ares_runtime::Model::make_room_past_allowances`], #258).
    pub(super) fn make_room(&self, live: &[bool], past: bool) -> Result<u64, ModelError> {
        if self.far.is_empty() {
            return Ok(0);
        }
        let mut feed = self.lock_feed();
        let mut tier = TierYield::new(&mut feed, past);
        let short = self.far.make_room(live, &mut tier)?;
        if short > 0 {
            tier.log_unsettled(self.log.as_deref());
        }
        if short > 0
            && let Some(log) = &self.log
            && let kept = self.ram.kept()
            && kept.far > 0
            && self.kept_told.swap(kept.cells, Ordering::AcqRel) != kept.cells
        {
            log(&kept_given_line(short, kept));
        }
        Ok(short)
    }

    /// The first of the free pages `free` that comes into use without a lock
    /// ([`ares_runtime::Model::far_page_beside`]).
    pub(super) fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        self.far.page_beside(free)
    }

    /// The checkpoint places of the next step lack `short` bytes of the RAM limit, and what is
    /// left of the prompt cache's saves is read by a restore of the step: the tier of experts
    /// gives past its allowance what they lack, down to its floor, trying again what it found
    /// busy for at most [`PLACES_WAIT`] ([`ares_runtime::Model::make_room_for_places`]).
    pub(super) fn make_room_for_places(&self, short: u64) -> Result<(), ModelError> {
        let ram = &self.ram;
        let wanted = ram.unbooked().saturating_add(short);
        let mut feed = self.lock_feed();
        let mut tier = TierYield::new(&mut feed, true);
        let started = Instant::now();
        loop {
            let lacks = wanted.saturating_sub(ram.unbooked());
            if lacks == 0 || tier.give(ram, lacks, false)? || started.elapsed() > PLACES_WAIT {
                return Ok(());
            }
        }
    }

    /// Pool page `page` came in by a transfer: it is in use from now on,
    /// before a step's tables name it, and the piece of the far pool it lies
    /// in is not given back.
    pub(super) fn page_came_in(&self, page: u32) {
        self.far.page_came_in(page);
    }

    /// The next round verifies these drafted tree nodes (previous token, token,
    /// path chance): handed to the store as guesses when its step begins.
    pub(super) fn draft_ahead(&self, nodes: &[(u32, u32, f32)]) {
        self.lock_feed().draft_ahead(nodes);
    }

    pub(super) fn lock_ngram(&self) -> MutexGuard<'_, NgramFeed> {
        self.ngram.lock()
    }

    /// A step begins on part `index` (device `index`, whose stream is
    /// `stream`): the first part to arrive begins it for the store, every
    /// part makes its stream wait for what the store removed from the tables
    /// since the step before.
    /// `windows` are the step's windows that verify drafts, as (first row,
    /// rows), with what each row of the step is worth (the record's row
    /// worth): their rows past the first wait for the file only while they
    /// are worth it. A step that
    /// only drafts (`windows` is `None`) is no step of the store: its routing
    /// is the MTP block's, whose experts are resident, and the work between
    /// two steps of the store (the heat's decay, the slots that move, the RAM
    /// tier that grows) is counted in the model's steps. Returns, to the part
    /// that began the step, the fault of a sequence whose paused pass the step
    /// gave up ([`Flow::lend_pass`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin(
        &self,
        step: u64,
        rows: u32,
        tokens: &[u32],
        windows: Option<StepWindows<'_>>,
        index: usize,
        stream: &B::Stream,
        pass: Option<&PassKey>,
    ) -> Result<Option<SequenceFault>, ModelError> {
        let mut feed = self.lock_feed();
        let mut fault = None;
        if self.begun.load(Ordering::Acquire) != step {
            // The K and V beyond VRAM that the step names were locked before
            // the step was handed over ([`Flow::before_step`]); without that
            // the devices would reach pages that nobody locked.
            if !self.far.prepared(step) {
                return Err(invalid(format!(
                    "step {step} begins with K and V beyond VRAM that were not locked for it: \
                     `Model::before_step` was not called (a wrapper of the model that does not \
                     pass it on?)"
                )));
            }
            for counter in self.enqueued.iter().chain(&self.followed) {
                counter.store(0, Ordering::Release);
            }
            self.finished.store(0, Ordering::Release);
            // A prompt read layer by layer keeps its rows on a loan of its own; the loan of
            // one before goes back first, or serves it.
            if windows.is_some() {
                fault = self.lend_pass(&mut feed, pass, self.far_reach())?;
            }
            self.pass_completed.store(0, Ordering::Release);
            self.pass_paused.store(false, Ordering::Release);
            for stopped in &self.pass_stopped {
                stopped.store(false, Ordering::Release);
            }
            let wide = rows > self.own_rows && windows.is_some() && pass.is_none();
            if wide {
                self.lend(&mut feed)?;
            }
            self.on_loan.store(wide, Ordering::Release);
            self.drafter_lent.store(feed.store.drafter_on_loan(), Ordering::Release);
            match windows {
                Some((windows, worth)) => {
                    feed.begin_step(rows, tokens)?;
                    feed.store.set_windows(windows, worth);
                }
                // The links read the drafter's slots that its table names when each begins:
                // none of them is evicted until the step has ended.
                None => feed.store.drafting(true),
            }
            self.begun.store(step, Ordering::Release);
        }
        feed.store.device_mut(index).fence(stream).map_err(|e| invalid(e.to_string()))?;
        Ok(fault)
    }

    /// The far slots the pages in use reach (as the last step was prepared,
    /// `blocks/far/pools.rs`): one past the last that is in use, 0 when none is.
    pub(super) fn far_reach(&self) -> u32 {
        self.far.reach()
    }

    /// Lends every device the VRAM of a step wider than the parts' own
    /// scratch, if it has not yet, and waits until the memory is free: the
    /// slots' experts moved out and copied down. Between steps.
    pub(super) fn lend(&self, feed: &mut Feed<B>) -> Result<(), ModelError> {
        let started = Instant::now();
        for (device, pieces) in self.lent.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            while feed
                .store
                .lend_pieces(device, pieces)
                .map_err(|e| invalid(e.to_string()))?
                .is_none()
            {
                self.check(started, "the expert slots lent VRAM")?;
                feed.store.poll().map_err(|e| invalid(e.to_string()))?;
                std::hint::spin_loop();
            }
            while !feed.store.scratch_ready(device).map_err(|e| invalid(e.to_string()))? {
                self.check(started, "the expert slots lent VRAM")?;
                feed.store.poll().map_err(|e| invalid(e.to_string()))?;
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Where the VRAM lent to part `index` lies while the expert slots lend it.
    pub(super) fn lent(&self, index: usize) -> Option<Pieces> {
        let lent = self.lent_at.get(index).cloned().flatten()?;
        self.lock_feed().store.has_scratch(index).then_some(lent)
    }

    /// What each drive gave the experts and the rows of the n-gram table so far.
    pub(super) fn drive_reads(&self) -> Vec<DriveReads> {
        let mut drives = drive_reads(self.lock_feed().store.reader(), "experts");
        if let Some(reader) = self.lock_ngram().reader() {
            drives.extend(drive_reads(reader, "ngram"));
        }
        drives
    }

    /// How the picks were served so far ([`Served`]).
    pub(super) fn served(&self) -> Served {
        // As `Mixture::expert_counts`: what the totals took is counted with what the store
        // still has, under the lock under which they take it.
        let feed = self.lock_feed();
        let store = feed.store.stats();
        let totals = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        let misses = |picks: u64, hits: u64| picks.saturating_sub(hits);
        Served {
            split: self.split.load(Ordering::Relaxed),
            misses: misses(totals.picks, totals.hits) + misses(store.picks, store.hits),
            in_place: totals.read_in_place + store.far_reads,
            cpu: totals.cpu_experts + store.cpu_experts,
            ahead: self.layers_ahead.load(Ordering::Relaxed),
            recorded: self.layers_recorded.load(Ordering::Relaxed),
        }
    }

    pub(super) fn enqueued_layers(&self) -> Vec<usize> {
        self.enqueued.iter().map(|n| n.load(Ordering::Acquire)).collect()
    }

    /// Hands the route records that have arrived to the store and lets it and
    /// the reads of table rows work, if no other thread holds them or waits for
    /// them now. Never waits.
    pub(super) fn pump(&self) -> Result<(), ModelError> {
        self.pump_timed().map(|_| ())
    }

    /// [`Flow::pump`], and how long this thread served the store in it: nothing where it found
    /// nothing to do ([`HostClock`]).
    fn pump_timed(&self) -> Result<Duration, ModelError> {
        let mut served = Duration::ZERO;
        match self.feed.try_help() {
            Ok(Some(mut feed)) => {
                let (began, before) = (Instant::now(), feed.moved());
                let enqueued = self.enqueued_layers();
                feed.pump(&enqueued)?;
                for (counter, followed) in self.followed.iter().zip(feed.followed()) {
                    counter.store(*followed, Ordering::Release);
                }
                if feed.moved() != before {
                    served = HostClock::add(&self.host.store, began);
                }
            }
            Ok(None) => {}
            Err(_) => return Err(invalid("the expert store was left broken by a failed step")),
        }
        if let Ok(Some(mut ngram)) = self.ngram.try_help() {
            ngram.poll();
        }
        Ok(served)
    }

    /// A number that changes whenever a layer is enqueued or followed or the store finishes
    /// an upload or a read. A wide step that waits for the other part's layers makes no
    /// progress of its own, and has stood still only when this does not change either.
    pub(super) fn progress(&self) -> u64 {
        if let Ok(Some(feed)) = self.feed.try_help() {
            let stats = feed.store.stats();
            let moved = stats.uploads
                + stats.demand_reads
                + stats.transit_uploads
                + stats.transit_reads
                + stats.transit_ahead_reads;
            self.uploads_seen.store(moved, Ordering::Relaxed);
        }
        let layers: usize =
            self.enqueued.iter().chain(&self.followed).map(|n| n.load(Ordering::Acquire)).sum();
        layers as u64 + self.uploads_seen.load(Ordering::Relaxed)
    }

    /// An error when another part failed, or when the step has stood still for
    /// longer than a step may: since the wait began at `started`, and since
    /// anything of the steps last moved ([`Flow::moved`]). What moved is looked at
    /// only in a wait of a second or more; a wait that holds the store (the
    /// lend waits) sees no read or upload end and counts from its start.
    pub(super) fn check(&self, started: Instant, what: &str) -> Result<(), ModelError> {
        if self.failed.load(Ordering::Acquire) {
            return Err(ModelError::Aborted);
        }
        let waited = started.elapsed();
        if waited < self.stall.min(Duration::from_secs(1)) {
            return Ok(());
        }
        // What moved is looked at every few milliseconds at most, by one waiting thread at a
        // time: a look takes the store's lock, which the pumps of the waits need.
        let mut at = match self.moved_at.try_lock() {
            Ok(at) => at,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(()),
        };
        let now = Instant::now();
        let still = if now.saturating_duration_since(at.2) >= LOOK_EVERY {
            at.2 = now;
            let mut mark = (at.0, at.1);
            let still = stood_still(waited, self.moved(), &mut mark, now);
            (at.0, at.1) = mark;
            still
        } else {
            waited.min(now.saturating_duration_since(at.1))
        };
        drop(at);
        if still < self.stall {
            return Ok(());
        }
        self.fail();
        let enqueued = self.enqueued_layers();
        let state = match self.feed.try_help() {
            Ok(Some(feed)) => feed.standing_still(&enqueued),
            _ => "the expert store is busy".to_owned(),
        };
        Err(invalid(format!("a step stood still for {still:.0?} while {what}: {state}")))
    }

    /// A number that changes whenever anything of the steps moves: what
    /// [`Flow::progress`] counts, a pass's rows handed on, taken or let run, and
    /// reads of the n-gram table's rows that ended.
    fn moved(&self) -> u64 {
        let ngram = match self.ngram.try_help() {
            Ok(Some(ngram)) => {
                self.ngram_seen.store(ngram.completed(), Ordering::Relaxed);
                ngram.completed()
            }
            _ => self.ngram_seen.load(Ordering::Relaxed),
        };
        let pass: usize = self
            .pass_sent
            .iter()
            .zip(&self.pass_released)
            .map(|(sent, released)| sent.load(Ordering::Acquire) + released.load(Ordering::Acquire))
            .sum();
        let stopped = self.pass_stopped.iter().filter(|b| b.load(Ordering::Acquire)).count();
        self.progress()
            .wrapping_add(pass as u64)
            .wrapping_add(stopped as u64)
            .wrapping_add(self.pass_go.load(Ordering::Acquire))
            .wrapping_add(ngram)
    }

    /// Serves the store until `part` has no layer enqueued more than the lead
    /// ahead of the records it has handled.
    pub(super) fn throttle(&self, part: usize) -> Result<(), ModelError> {
        let started = Instant::now();
        let mut served = Duration::ZERO;
        while self.enqueued[part].load(Ordering::Acquire)
            >= self.followed[part].load(Ordering::Acquire) + LEAD_LAYERS
        {
            self.check(started, "the host held back the next layer")?;
            served += self.pump_timed()?;
            std::hint::spin_loop();
        }
        let waited = started.elapsed().saturating_sub(served);
        self.host.lead.fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Waits for the rows of the n-gram table of the step, serving the store
    /// meanwhile, and returns them.
    pub(super) fn await_rows(&self) -> Result<Vec<u8>, ModelError> {
        let started = Instant::now();
        let mut served = Duration::ZERO;
        loop {
            {
                let mut ngram = self.lock_ngram();
                ngram.poll();
                if ngram.is_done() {
                    debug_assert_eq!(ngram.n_layers(), 1, "rows(0) takes a lookup of one layer");
                    let waited = started.elapsed().saturating_sub(served);
                    self.host.rows.fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
                    return Ok(ngram.rows(0)?);
                }
            }
            self.check(started, "rows of the n-gram table were read")?;
            served += self.pump_timed()?;
            std::hint::spin_loop();
        }
    }

    /// After a step failed, before its buffers are freed: serves the store, so
    /// that kernels that wait for an expert can end, and lets the kernels of
    /// both devices go that wait for each other, until this thread's device is
    /// `idle` or [`DRAIN`] has passed. What the released kernels compute is
    /// meaningless, in a step nobody reads.
    ///
    /// The other device's kernels too: its thread may be where it releases
    /// nothing. And again and again: what a device had queued before the
    /// failure still runs, and each exchange among it writes the other device's
    /// flags with the number it had, behind the later kernels that wait there.
    /// Once this device is idle it writes none any more, and the last release
    /// holds.
    pub(super) fn drain(&self, idle: impl Fn() -> bool) {
        let started = Instant::now();
        let (mut serves, mut released) = (true, None);
        while !idle() && started.elapsed() < DRAIN {
            if released.is_none_or(|at: Instant| at.elapsed() >= RELEASE_EVERY) {
                self.release_waiters();
                released = Some(Instant::now());
            }
            serves = serves && self.pump().is_ok();
            std::hint::spin_loop();
        }
        self.release_waiters();
    }

    /// Lets the kernels go that wait on either device for the other's, where both are on
    /// every layer: a thread that failed, or that found the step standing still, leaves them
    /// waiting for exchanges nobody enqueues, and with them the end of its step, the stop of
    /// its thread and the memory of its device (#135).
    fn release_waiters(&self) {
        let step = self.begun.load(Ordering::Acquire);
        for exit in &self.exits {
            if let Some(exit) = exit.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                // What cannot be written leaves the kernels waiting, as without it.
                let _ = exit.release(step);
            }
        }
    }

    /// Part `index`, on `device`, is open: an exit lets its kernels go that wait for the other
    /// part's flags, in steps that number `per_step` exchanges.
    ///
    /// # Safety
    ///
    /// `part` must be the flow's part `index`, on `device`, and live until [`Flow::close_exit`] has
    /// been called for `index` or the flow has been dropped.
    pub(super) unsafe fn open_exit(
        &self,
        index: usize,
        part: &Part<B>,
        device: &B::Device,
        per_step: u32,
    ) -> Result<(), ModelError> {
        if let Some((flags, n)) = part.exchange_flags()? {
            // SAFETY: the flags (and the mailbox's) are the part's, on its device, and the
            // caller keeps the part until the exit is closed.
            let exit = unsafe { Exit::new(device, flags, n, per_step)? };
            *self.exits[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(exit);
        }
        Ok(())
    }

    /// Part `index` closes: its flags go.
    pub(super) fn close_exit(&self, index: usize) {
        *self.exits[index].lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Nothing runs and nobody waits ([`Model::idle`](ares_runtime::Model::idle)):
    /// VRAM lent for wide steps and for a pass that has read its rows goes back
    /// now, so that the tiers have their slots while the engine idles, not at
    /// the next step. What the last step left there has been read: where the MTP block still
    /// has to follow its rows, the conductor runs a record without rows first
    /// ([`Model::follow_is_due`](ares_runtime::Model::follow_is_due)).
    /// A pass that has not read all its rows keeps its loan.
    pub(super) fn idle(&self) {
        let mut feed = self.lock_feed();
        if feed.store.in_step() {
            return;
        }
        if !self.forget_done_pass() {
            return;
        }
        self.on_loan.store(false, Ordering::Release);
        for device in 0..self.lent.len() {
            // What fails here (the fill from RAM into the slots given back)
            // fails the next step, which gives back again.
            if feed.store.return_scratch(device).is_err() {
                return;
            }
        }
        self.drafter_lent.store(feed.store.drafter_on_loan(), Ordering::Release);
    }

    /// The links of the MTP block of the step that only drafted picked
    /// `counts[e]` times expert `e` of the block's layer (store layer 0): heat of
    /// that layer, which brings into VRAM what the chains use.
    pub(super) fn drafter_picked(&self, counts: &[u32]) {
        if counts.iter().any(|n| *n > 0) {
            self.lock_feed().store.drafter_picked(0, counts);
        }
    }

    /// A part has ended its step on the device: the last of them ends it for
    /// the store, unless it only drafted (`store` false).
    pub(super) fn finish(&self, store: bool) -> Result<(), ModelError> {
        if self.finished.fetch_add(1, Ordering::AcqRel) + 1 == self.parts() {
            let began = Instant::now();
            let _clock = Finally(|| {
                HostClock::add(&self.host.finish, began);
            });
            let mut feed = self.lock_feed();
            // A step that only drafted has ended on every device: its links read the
            // drafter's slots no more.
            feed.store.drafting(false);
            if store {
                // What the watch over the devices' memory allows now: the end
                // of the step gives what is above it.
                for (d, allowed) in self.vram_allowed.iter().enumerate() {
                    feed.store.set_vram_target(d, allowed.load(Ordering::Acquire));
                }
                feed.end_step()?;
                // The prompt cache weighs its conversations against it (`cache/weigh.rs`).
                tell_worth(&self.worth_steps, &self.ram, || feed.store.ram_worth());
                // What the tier gave up at the end of this step is unlocked
                // here, where every device has ended the step and none has
                // begun the next.
                drop(feed.store.take_released());
            }
            // A pass that ended in this step has read its rows; its loan stays until the
            // next step begins.
            match self.pass_completed.load(Ordering::Acquire) {
                0 => {}
                generation => self.pass_done(generation),
            }
            // VRAM lent for wide steps goes back after the first step that did
            // not run on it: that step's start still read what the last one
            // left there (the MTP block follows its rows).
            if !self.on_loan.load(Ordering::Acquire) && !self.has_pass_loan() {
                for device in 0..self.lent.len() {
                    feed.store.return_scratch(device).map_err(|e| invalid(e.to_string()))?;
                }
                self.drafter_lent.store(feed.store.drafter_on_loan(), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Part `index` has enqueued `layers` layers with experts of the running step: the other part
    /// of a shared layer may read its route record from now on.
    pub(super) fn mark_enqueued(&self, index: usize, layers: usize) {
        self.enqueued[index].store(layers, Ordering::Release);
    }

    /// The step just begun on `part` (the `index`-th) enqueues the layers that need nothing of
    /// the host without splitting at their experts, where the steps are split there and were
    /// asked to run ahead (`ares_gpu::run_split_steps_ahead`).
    pub(super) fn look_ahead(
        &self,
        part: &mut Part<B>,
        index: usize,
        rows: u32,
        stream: &B::Stream,
    ) -> Result<(), ModelError> {
        let asked = B::READS_IN_RAM && ares_gpu::split_steps_run_ahead();
        let ahead = if asked && rows <= MAX_BATCH && part.may_run_ahead() {
            self.lock_feed().layers_ahead(index, part.n_moes(), stream)?
        } else {
            Vec::new()
        };
        self.split.fetch_or(part.splits_steps(), Ordering::Relaxed);
        let count = ahead.iter().filter(|ahead| **ahead).count();
        self.layers_ahead.fetch_add(count as u64, Ordering::Relaxed);
        part.run_ahead(ahead);
        Ok(())
    }

    /// Enqueues layer `i` of `part` (the `index`-th) once the part is no more than
    /// [`LEAD_LAYERS`] ahead of the route records the store has handled.
    pub(super) fn enqueue_layer(
        &self,
        part: &mut Part<B>,
        index: usize,
        env: &StepEnv<'_, B>,
        i: usize,
    ) -> Result<(), ModelError> {
        self.throttle(index)?;
        let began = Instant::now();
        let held = if part.splits_at_experts(i) {
            part.enqueue_layer_held(env, i)?
        } else {
            part.enqueue_layer(env, i)?;
            false
        };
        HostClock::add(&self.host.launch, began);
        let routed = part.moes_before(i + 1);
        self.mark_enqueued(index, routed);
        if held {
            self.hand_over(part, index, env, routed - 1)?;
        }
        Ok(())
    }

    /// Enqueues layers `layers` of `part` (the `index`-th) as one piece recorded as a CUDA
    /// graph (`part/graphs.rs`), once the part is no more than [`LEAD_LAYERS`] ahead of the
    /// route records the store has handled. A piece that needs an instance of its own first
    /// lets the device run empty, serving the store: no kernel may wait for the host while an
    /// instance is made. A piece with a layer the step is split at is enqueued layer by layer.
    pub(super) fn enqueue_piece(
        &self,
        part: &mut Part<B>,
        index: usize,
        env: &StepEnv<'_, B>,
        layers: std::ops::Range<usize>,
    ) -> Result<(), ModelError> {
        if layers.clone().any(|i| part.splits_at_experts(i)) {
            for i in layers {
                self.enqueue_layer(part, index, env, i)?;
                self.pump()?;
            }
            return Ok(());
        }
        self.throttle(index)?;
        let began = Instant::now();
        let mut idle = Duration::ZERO;
        part.enqueue_piece(env, layers.clone(), || {
            let waiting = Instant::now();
            env.stream.flush()?;
            let result = self.wait_until_idle(env.stream, "the device ran empty for an instance");
            idle = waiting.elapsed();
            result
        })?;
        HostClock::add(&self.host.launch, began + idle);
        self.host.lead.fetch_add(idle.as_nanos() as u64, Ordering::Relaxed);
        self.layers_recorded.fetch_add(layers.len() as u64, Ordering::Relaxed);
        self.mark_enqueued(index, part.moes_before(layers.end));
        Ok(())
    }

    /// The experts of the `i`-th layer with experts of `part` (the `index`-th), which it holds back
    /// on a device whose kernels cannot wait for a missing expert
    /// (`ares_gpu::ExpertHandoff::Split`,
    /// #214): what was enqueued goes to the device, the host serves the store until the
    /// layer's record is with it and every expert the record misses is handed over (uploaded
    /// with its table entry, or computed on the CPU and its sums sent,
    /// [`ExpertStore::misses_handed`](ares_runtime::expert_store::ExpertStore::misses_handed)),
    /// and the experts are enqueued behind those copies. The router's record and the shared
    /// expert run while the host waits.
    fn hand_over(
        &self,
        part: &mut Part<B>,
        index: usize,
        env: &StepEnv<'_, B>,
        i: usize,
    ) -> Result<(), ModelError> {
        env.stream.flush()?;
        let began = Instant::now();
        let mut served = Duration::ZERO;
        let (mut started, mut seen) = (began, self.progress());
        loop {
            served += self.pump_timed()?;
            if self.followed[index].load(Ordering::Acquire) > i
                && self.lock_feed().hand_over(index, i, env.stream)?
            {
                break;
            }
            let progress = self.progress();
            if progress != seen {
                (started, seen) = (Instant::now(), progress);
            }
            self.check(started, "the experts a layer misses were handed to its device")?;
            std::hint::spin_loop();
        }
        let waited = began.elapsed().saturating_sub(served);
        self.host.lead.fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
        let began = Instant::now();
        part.enqueue_held_experts(env)?;
        // The experts run while the host enqueues the next layer.
        env.stream.flush()?;
        HostClock::add(&self.host.launch, began);
        Ok(())
    }

    /// Serves the store until `end` has happened on its device. A wide step's last layers
    /// may take long: it stands still only when no layer's route record reaches the store.
    pub(super) fn wait_for(&self, end: &B::Event, what: &str) -> Result<(), ModelError> {
        let followed = || self.followed.iter().map(|n| n.load(Ordering::Acquire)).sum::<usize>();
        let (mut started, mut seen) = (Instant::now(), followed());
        while !end.is_done()? {
            let now = followed();
            if now != seen {
                (started, seen) = (Instant::now(), now);
            }
            self.check(started, what)?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Serves the store until everything enqueued on `stream` has run: where a step must not
    /// go on before, and what is enqueued may wait for the other device (which a wait in the
    /// driver would do for ever once the other part failed).
    pub(super) fn wait_until_idle(&self, stream: &B::Stream, what: &str) -> Result<(), ModelError> {
        let started = Instant::now();
        while !stream.is_idle()? {
            self.check(started, what)?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Serves the store until every route record part `index` has enqueued is with it.
    pub(super) fn follow(&self, index: usize) -> Result<(), ModelError> {
        let started = Instant::now();
        while self.followed[index].load(Ordering::Acquire)
            < self.enqueued[index].load(Ordering::Acquire)
        {
            self.check(started, "route records were on their way")?;
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Takes the steps of `misses`, the experts of `layer` on the part of `turn`, that do not wait. Returns
    /// whether they are computed.
    pub(super) fn advance(
        &self,
        layer: usize,
        turn: &mut Turn<'_, '_, B>,
        misses: &mut Misses<B>,
    ) -> Result<bool, ModelError> {
        // A part that does not route waits for the picks of the part that does, which have
        // reached the host once that part has enqueued the layer; the picks of a pass come with
        // the pass.
        let routing = turn.routing;
        let mixer = routing.mixer.filter(|_| !turn.pass);
        let routed = mixer.is_none_or(|mixer| self.enqueued[mixer].load(Ordering::Acquire) > layer);
        let owned = |expert: u32| routing.owns(layer, expert);
        let progress =
            misses.advance(turn.part, turn.env, &mut self.lock_feed(), routed, &owned)?;
        Ok(progress == Progress::Done)
    }

    /// Serves the store until each of `misses`, one for each of `turns`, has brought and
    /// computed what its part misses of `layer`.
    pub(super) fn complete(
        &self,
        layer: usize,
        turns: &mut [Turn<'_, '_, B>],
        misses: &mut [Misses<B>],
        what: &str,
    ) -> Result<(), ModelError> {
        let (mut started, mut seen) = (Instant::now(), self.progress());
        loop {
            let mut done = true;
            for (misses, turn) in misses.iter_mut().zip(turns.iter_mut()) {
                done &= self.advance(layer, turn, misses)?;
            }
            if done {
                return Ok(());
            }
            let progress = self.progress();
            if progress != seen {
                (started, seen) = (Instant::now(), progress);
            }
            self.check(started, what)?;
            self.pump()?;
            std::hint::spin_loop();
        }
    }
}

/// Runs its closure when dropped.
struct Finally<F: FnMut()>(F);

impl<F: FnMut()> Drop for Finally<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// How long a wait that began `waited` ago has stood still: since it began or since
/// the steps last moved, whichever is later. `at` is what they had `moved` when that
/// was last seen to change, and when; it takes `moved` at `now` when that differs.
fn stood_still(waited: Duration, moved: u64, at: &mut (u64, Instant), now: Instant) -> Duration {
    if at.0 != moved {
        *at = (moved, now);
    }
    waited.min(now.saturating_duration_since(at.1))
}

/// The tier of experts as what gives page-locked memory back to the K and V
/// beyond VRAM of running sequences (`blocks/far/pools.rs`): it gives what its
/// allowance no longer holds, as the store is not in a step.
///
/// With `past` (the prompt cache had nothing more to give) it gives past its allowance what
/// the K and V lack, down to its floor (#258). It keeps what it gave and whether it settled,
/// for the line of a tier that did not ([`TierYield::log_unsettled`]).
struct TierYield<'a, B: MixtureGpu> {
    feed: &'a mut Feed<B>,
    past: bool,
    /// Pieces given over the tries, and when the first try began.
    gave: usize,
    started: Option<Instant>,
    /// The last try: what the pieces lacked, what the tier held and was allowed, and whether
    /// nothing more came from it.
    last: Option<(u64, u64, u64, bool)>,
}

impl<'a, B: MixtureGpu> TierYield<'a, B> {
    fn new(feed: &'a mut Feed<B>, past: bool) -> Self {
        Self { feed, past, gave: 0, started: None, last: None }
    }

    /// A tier that had not settled when the wait for room ended says what it gave over the
    /// wait and what held it (#258).
    fn log_unsettled(&self, log: Option<&(dyn Fn(&str) + Send + Sync)>) {
        let (Some(log), Some((short, held, allowance, false)), Some(started)) =
            (log, self.last, self.started)
        else {
            return;
        };
        let by = self.feed.store.ram_held_by();
        log(&ungiven_line(short, (held, allowance), self.gave, by, started));
    }
}

impl<B: MixtureGpu> Yield for TierYield<'_, B> {
    fn give(&mut self, ram: &PinnedRam, short: u64, _waits: bool) -> Result<bool, ModelError> {
        self.started.get_or_insert_with(Instant::now);
        // The tier gives up what its allowance no longer has room for. It tries again what it
        // found busy before: what is free now goes.
        let store = &mut self.feed.store;
        // Where only the devices' memory is short, no ordinary piece goes for it.
        let short_of_all = ram.short_of_limit(short);
        let held = store.ram_bytes().0;
        let allowance = tier_target(ram.experts_allowance(), held, short_of_all, self.past);
        store.set_ram_target(allowance);
        // Of the memory the devices reach likewise: K and V need that, and no other helps them.
        let visible = ram
            .experts_visible_most()
            .map(|most| tier_target(most, store.visible_bytes(), short, self.past));
        store.set_visible_target(visible);
        store.retry_floor();
        let given = store.shrink_ram(FAR_SHRINK_WAIT).map_err(|e| invalid(e.to_string()))?;
        self.gave += given;
        drop(store.take_released());
        if let Some(floor) = store.ram_floor() {
            ram.experts_floor(floor);
        }
        // Nothing more comes from the tier: it holds no more than its allowance, or has
        // nothing left it can give.
        let held = store.ram_bytes().0;
        let settled = given == 0 && (!store.ram_is_over() || store.ram_at_floor());
        self.last = Some((short, held, allowance, settled));
        Ok(settled)
    }

    fn grown(&mut self, ram: &PinnedRam) -> Result<(), ModelError> {
        // K and V that found the room they took free leave the tier above its allowance when
        // that room was the prompt cache's floor, such as the place of a checkpoint the step
        // locks as it is handed over: the tier gives the difference now, before that lock (it
        // waits for none).
        let store = &mut self.feed.store;
        let (allowance, visible) = (ram.experts_allowance(), ram.experts_visible_most());
        if store.ram_bytes().0 > allowance || visible.is_some_and(|v| store.visible_bytes() > v) {
            store.set_ram_target(allowance);
            store.set_visible_target(visible);
            store.retry_floor();
            store.shrink_ram(FAR_SHRINK_WAIT).map_err(|e| invalid(e.to_string()))?;
            drop(store.take_released());
            if let Some(floor) = store.ram_floor() {
                ram.experts_floor(floor);
            }
        }
        Ok(())
    }
}

/// The windows of a step that verify drafts, as (first row, rows), and what
/// every row of the step is worth in milliseconds (the record's row worth).
type StepWindows<'a> = (&'a [(u32, u32)], Option<&'a [f32]>);

/// One part's share of a layer whose experts it computes in rounds: the part (the
/// `index`-th), the step as it sees it, who routes for it, and whether the layer is one of a
/// pass (whose picks come with the pass).
pub(super) struct Turn<'a, 'e, B: MixtureGpu = Cuda> {
    pub(super) part: &'a mut Part<B>,
    pub(super) index: usize,
    pub(super) env: &'a StepEnv<'e, B>,
    pub(super) routing: &'a Routing,
    pub(super) pass: bool,
}

/// The experts of layer `layer` of every part of `turns` in a step of more than eight rows:
/// the first round of each is enqueued with the experts that have a slot, then the store is
/// served until the misses are brought and computed (`Misses`). The parts of a layer that
/// two devices share are given together by a thread that drives both.
pub(super) fn wide_layer<B: MixtureGpu>(
    flow: &Flow<B>,
    layer: usize,
    turns: &mut [Turn<'_, '_, B>],
) -> Result<(), ModelError> {
    // Layers that devices share all have experts, so the number is the same on each.
    let Some(layer) = turns.first().and_then(|turn| turn.part.moe_of(layer)) else {
        return Ok(());
    };
    let mut misses = Vec::with_capacity(turns.len());
    for turn in turns.iter_mut() {
        let source = turn.routing.mixer.map(|mixer| flow.lock_feed().board(mixer));
        let routing = turn.routing;
        let feed = flow.lock_feed();
        misses.push(Misses::begin(
            turn.part,
            turn.env,
            &feed,
            turn.index,
            layer,
            source,
            &|expert| routing.owns(layer, expert),
        )?);
    }
    flow.complete(layer, turns, &mut misses, "the experts of a wide step were brought")
}

/// Who routes for a part and which experts it computes, when both devices work on every
/// layer.
#[derive(Debug, Default)]
pub(super) struct Routing {
    /// The device that routes, for a part that does not.
    pub(super) mixer: Option<usize>,
    /// Per layer and expert, whether this part computes the expert; `None` for all.
    owned: Option<Vec<Vec<bool>>>,
}

impl Routing {
    /// What part `index` of `placement` routes and computes.
    pub(super) fn of(placement: &Placement, c: &Shape, index: usize) -> Self {
        let Some(tensor) = &placement.tensor else { return Self::default() };
        Self {
            mixer: Some(tensor.mixer).filter(|m| *m != index),
            owned: Some(
                (0..c.n_layer())
                    .map(|layer| {
                        (0..c.experts().count as u32)
                            .map(|expert| placement.owner(layer, expert) == index)
                            .collect()
                    })
                    .collect(),
            ),
        }
    }

    /// Whether the part computes `expert` of `layer`.
    pub(super) fn owns(&self, layer: usize, expert: u32) -> bool {
        self.owned.as_ref().is_none_or(|o| o[layer][expert as usize])
    }

    /// Whether both devices work on every layer.
    pub(super) fn shared(&self) -> bool {
        self.owned.is_some()
    }
}

/// The tier of experts gives VRAM back when other programs need the devices'
/// memory, and takes it again (`ares_runtime::vram`).
impl<B: MixtureGpu> VramUser for Flow<B> {
    fn vram(&self) -> Vec<VramHeld> {
        match self.feed.try_help() {
            Ok(Some(feed)) => self.vram_of(&feed),
            // A step holds the store: what it held when last seen.
            _ => self.vram_seen.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }

    fn seat(&self) -> Option<Arc<PoolSeat>> {
        self.seat.clone()
    }

    fn allow_vram(&self, ordinal: u32, bytes: u64) {
        let Some(d) = self.ordinals.iter().position(|o| *o == ordinal) else { return };
        self.vram_allowed[d].store(bytes, Ordering::Release);
        // At every look: what was given up goes back to the device once the
        // device has moved what stays out of it, also while nothing runs.
        if let Ok(Some(mut feed)) = self.feed.try_help() {
            self.follow_vram(&mut feed);
            self.vram_of(&feed);
        }
    }
}

/// What the tier of experts may hold while the far pools lock their pieces: its `allowance`, and
/// with `past` no more than it holds (`held`) less what the pieces lack (`short`), so that it
/// gives that past its allowance (#258). The tier keeps its floor either way.
fn tier_target(allowance: u64, held: u64, short: u64, past: bool) -> u64 {
    match past {
        true => allowance.min(held.saturating_sub(short)),
        false => allowance,
    }
}

/// Why the K and V beyond VRAM still lack room when the wait for it ends and the tier of experts
/// has not settled: it gave nothing although it holds more than its allowance, or it gave `gave`
/// pieces over the wait but not enough. Names what held the tier at the end.
fn ungiven_line(
    short: u64,
    (held, allowance): (u64, u64),
    gave: usize,
    by: Option<String>,
    started: Instant,
) -> String {
    let given = match gave {
        0 => "gave nothing".to_owned(),
        n => format!("gave {n} pieces, not enough,"),
    };
    format!(
        "K and V beyond VRAM lack {} of the RAM limit, and the tier of experts {given} in {:.1} s; \
         it holds {} and may hold {}: {}",
        Bytes(short),
        started.elapsed().as_secs_f64(),
        Bytes(held),
        Bytes(allowance),
        by.unwrap_or_else(|| "nothing held it at the end".to_owned()),
    )
}

/// The log line of the K and V of the conversations kept above the tier of experts (#246) that
/// the prompt cache starts to give up: running requests lack `short` bytes of the RAM limit for
/// theirs, and the tier has nothing more to give. The cache gives up as much as they need, the
/// conversation worth least first and of it the end of the text, and what it wrote ahead to the
/// drive comes back from there (#331).
fn kept_given_line(short: u64, kept: Kept) -> String {
    format!(
        "running requests need {} more of the RAM limit for K and V beyond VRAM and the tier of \
         experts has no more to give: the prompt cache gives up as much as they need of the K \
         and V of the {} conversation(s) of {} tokens kept above the tier ({} in RAM), those worth \
         least first; what the drive has of them comes back from there, and their next turns read \
         the rest again",
        Bytes(short),
        kept.conversations,
        kept.cells,
        Bytes(kept.far)
    )
}

/// Microseconds the layers of wide steps waited for what they missed, as the totals count them.
pub(super) fn wide_wait_us(wide: &WideStats) -> u64 {
    (wide.compute_wait + wide.bring_wait + wide.round_wait).as_micros() as u64
}

/// The tier of experts says what its slots in RAM spare: every [`TELL_WORTH_EVERY`] steps, and
/// until it has something to say at each. The first step of a load knows nothing of the experts
/// yet, and with the next look 64 steps later the first prompts, of a few wide steps each, were
/// read before anything could be weighed (#483). `steps`: those since it said something last.
fn tell_worth(steps: &AtomicUsize, ram: &PinnedRam, worth: impl FnOnce() -> Option<ExpertsWorth>) {
    if steps.fetch_add(1, Ordering::AcqRel) + 1 < TELL_WORTH_EVERY {
        return;
    }
    if let Some(worth) = worth() {
        steps.store(0, Ordering::Release);
        ram.set_experts_worth(Some(worth));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The store and the n-gram rows stay behind [`Yielding`], which has no plain `try_lock`:
    /// a thread that serves them in a wait (`pump`, `progress`, `moved`, the stall message,
    /// the VRAM looks) can only take them with `try_help`, which gives way to a thread in
    /// `lock` (#122; `yielding.rs` tests the lock itself). This fails to build when either
    /// goes back to a plain mutex.
    #[test]
    fn the_store_and_the_ngram_rows_are_served_through_the_yielding_lock() {
        fn yielding<T>(_: fn(&Flow) -> &Yielding<T>) {}
        yielding(|flow| &flow.feed);
        yielding(|flow| &flow.ngram);
    }

    /// Three parts on every layer: two workers read each micro-batch, each in its own time, and the
    /// mixer waits for the read of each. With one list for all, the third mark was out of order, and
    /// the mixer took one worker's read for the other's.
    #[test]
    fn each_worker_of_a_pass_marks_its_own_reads() {
        let mut reads = PassReads::new(3);
        reads.mark(1, 7, 0, "worker 1, micro-batch 0");
        reads.mark(1, 7, 1, "worker 1, micro-batch 1");
        assert_eq!(reads.of(2, 7, 0), None, "worker 2 has read nothing yet");
        reads.mark(2, 7, 0, "worker 2, micro-batch 0");
        assert_eq!(reads.of(1, 7, 1).as_deref(), Some(&"worker 1, micro-batch 1"));
        assert_eq!(reads.of(2, 7, 0).as_deref(), Some(&"worker 2, micro-batch 0"));
        assert_eq!(reads.of(2, 7, 1), None, "worker 2 has not read micro-batch 1 yet");
        // The next pass: what a part marked in the one before does not count.
        assert_eq!(reads.of(1, 8, 0), None);
        reads.mark(1, 8, 0, "the next pass");
        assert_eq!(reads.of(1, 8, 0).as_deref(), Some(&"the next pass"));
        assert_eq!(reads.of(1, 7, 0), None);
    }

    #[test]
    fn a_line_of_the_step_profile_says_where_the_host_was_and_how_misses_were_served() {
        let ms = Duration::from_millis;
        let then =
            Served { split: true, misses: 100, in_place: 10, cpu: 50, ahead: 0, recorded: 0 };
        let now =
            Served { split: true, misses: 260, in_place: 130, cpu: 70, ahead: 78, recorded: 60 };
        let host = [ms(8), ms(4), ms(40), ms(2), ms(6)];
        assert_eq!(
            profile_line(4, 40, host, (2, ms(9)), then, now),
            "the mixture: 39.0 of 40 layers a step ahead of the host, 30.0 of 40 layers a step as \
             recorded graphs, 2.00 ms a step launching, 10.00 ms waiting for the device \
             and for missing experts, 1.00 ms the expert store's work, 1.50 ms for rows of the \
             n-gram table, 0.50 ms ending the step; 40.0 picks a step without a slot: 30.0 \
             read in RAM, 5.0 uploaded, 5.0 computed by the CPU; 2 of the steps only \
             drafted, 4.50 ms each"
        );
        let quiet = profile_line(4, 40, host, (0, ms(0)), now, now);
        assert!(quiet.ends_with("0.0 uploaded, 0.0 computed by the CPU"), "{quiet}");
        // A step that is split says it also where no layer ran ahead; one that is not has no such
        // number.
        assert!(quiet.starts_with("the mixture: 0.0 of 40 layers a step ahead of the host, "));
        let whole = Served { split: false, ..now };
        let line = profile_line(4, 40, host, (0, ms(0)), whole, whole);
        assert!(line.starts_with("the mixture: 2.00 ms a step launching, "), "{line}");
    }

    /// A tier that knows nothing yet is asked again at the next step, not 64 steps later (#483).
    #[test]
    fn the_tier_is_asked_at_each_step_until_it_says_what_its_slots_spare() {
        let (steps, ram) = (AtomicUsize::new(TELL_WORTH_EVERY - 1), PinnedRam::new(1 << 20));
        let mut asked = Vec::new();
        for step in 0..2 * TELL_WORTH_EVERY {
            tell_worth(&steps, &ram, || {
                asked.push(step);
                (step >= 3).then(|| ExpertsWorth { slots: [(1 << 20, 1.0)].into(), drive: 1.0 })
            });
        }
        assert_eq!(asked, [0, 1, 2, 3, 3 + TELL_WORTH_EVERY]);
    }

    #[test]
    fn the_step_profile_says_what_each_drive_gave_a_step() {
        let reads = |drive: &str, reads: &str, n: u64| DriveReads {
            drive: drive.into(),
            reads: reads.into(),
            bytes: n << 20,
            chunks: n,
            busy_ns: n * 500_000,
            demand_chunks: n / 2,
            demand_ns: n * 1_000_000,
            files_dropped: 0,
        };
        let then = [reads("nvme0n1", "experts", 10), reads("nvme1n1", "experts", 10)];
        let now = [
            reads("nvme0n1", "experts", 50),
            reads("nvme1n1", "experts", 10),
            reads("nvme1n1", "ngram", 1),
        ];
        assert_eq!(
            drives_line(10, &then, &now),
            "; experts from nvme0n1: 4.00 MiB a step in 2.00 ms, 2.0 reads waited for 2.00 ms \
             each; rows of the n-gram table from nvme1n1: 0.10 MiB a step in 0.05 ms"
        );
        assert_eq!(drives_line(10, &now, &now), "");
    }

    #[test]
    fn a_wait_stands_still_from_its_start_or_the_last_move_whichever_is_later() {
        let s = Duration::from_secs;
        let t0 = Instant::now();
        // Nothing moved since long before the wait: it counts from its start.
        let mut at = (7, t0);
        assert_eq!(stood_still(s(31), 7, &mut at, t0 + s(100)), s(31));
        // Something moved: it counts from when that was seen.
        assert_eq!(stood_still(s(32), 8, &mut at, t0 + s(101)), s(0));
        assert_eq!(at, (8, t0 + s(101)));
        assert_eq!(stood_still(s(50), 8, &mut at, t0 + s(119)), s(18));
        assert_eq!(stood_still(s(70), 8, &mut at, t0 + s(139)), s(38));
    }

    /// The K and V that rank above the tier of experts are never given up silently (#246).
    #[test]
    fn the_line_of_the_kept_conversations_giving_way_says_how_much_and_what_it_costs() {
        let kept = Kept { conversations: 2, cells: 512_000, far: 5 << 30, ..Kept::default() };
        let line = kept_given_line(3 << 30, kept);
        assert!(line.contains("3.00 GiB") && line.contains("5.00 GiB"), "{line}");
        assert!(line.contains("512000 tokens") && line.contains("read the rest again"), "{line}");
    }

    /// Past its allowance the tier aims below what it holds by what the far pieces lack, never
    /// above its allowance; within it, its allowance (#258).
    #[test]
    fn past_its_allowance_the_tier_gives_what_the_far_pieces_lack() {
        let mib = 1 << 20;
        assert_eq!(tier_target(14_796 * mib, 14_786 * mib, 2 * mib, false), 14_796 * mib);
        assert_eq!(tier_target(14_796 * mib, 14_786 * mib, 2 * mib, true), 14_784 * mib);
        assert_eq!(tier_target(100 * mib, 300 * mib, 2 * mib, true), 100 * mib);
        assert_eq!(tier_target(100 * mib, mib, 2 * mib, true), 0);
    }

    /// A tier above its allowance that gave nothing says what held it; one that gave pieces but
    /// not enough says how many, not that it gave nothing.
    #[test]
    fn the_line_of_a_tier_that_did_not_settle_names_what_it_gave_and_what_held_it() {
        let started = Instant::now();
        let line =
            ungiven_line(3 << 20, (15 << 30, 14 << 30), 0, Some("a step runs".into()), started);
        assert!(line.contains("3.0 MiB") && line.contains("15.00 GiB"), "{line}");
        assert!(line.contains("14.00 GiB") && line.ends_with("a step runs"), "{line}");
        assert!(line.contains("gave nothing"), "{line}");
        let line = ungiven_line(3 << 20, (14 << 30, 14 << 30), 12, None, started);
        assert!(
            line.contains("gave 12 pieces, not enough") && !line.contains("nothing in"),
            "{line}"
        );
        assert!(line.ends_with("nothing held it at the end"), "{line}");
    }
}
