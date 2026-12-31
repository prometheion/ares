//! The interface between the conductor and whatever runs a step.
//!
//! The conductor decides what a step contains and writes it into the step
//! record; an [`Executor`] runs it and brings back the picks. The real
//! executor ([`GpuExecutor`](crate::GpuExecutor)) has a thread per device. The
//! test executor ([`crate::testing`]) computes the picks on the host, so
//! everything the conductor does can be tested without a GPU.

use std::time::{Duration, Instant};

use crate::model::DraftTreeNode;
use crate::sync::Woke;
use crate::timing::DeviceTimes;

/// The monotonic clock the threads of the engine stamp events with, so a
/// stamp taken on one thread can be compared with one from another.
#[derive(Clone, Copy, Debug)]
pub struct Clock(Instant);

impl Clock {
    pub fn new() -> Self {
        Self(Instant::now())
    }

    /// Nanoseconds since the clock was made.
    pub fn now_ns(&self) -> u64 {
        self.0.elapsed().as_nanos() as u64
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

/// What the conductor tells the executor about a step whose record it has
/// written.
#[derive(Clone, Copy, Debug)]
pub struct StepMeta {
    pub step: u64,
    /// The bytes of the record in use.
    pub record_bytes: usize,
    /// Whether the engine was idle before this step, so the devices waited
    /// for a request and not for the host.
    pub after_idle: bool,
    /// The conductor's time from the end of the step before to this dispatch: the record of
    /// this step and its bookkeeping (0 after an idle engine), for the step profile.
    pub conductor_ns: u64,
}

/// The pick of one row: the token, and its logit when it is the most probable
/// one or its score (logit over temperature plus noise) when it was sampled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pick {
    pub token: u32,
    pub logit: f32,
    /// For a mirostat row, the surprise of the token in bits.
    pub aux: f32,
}

/// What the devices brought back from a step.
#[derive(Clone, Debug, Default)]
pub struct StepOutput {
    /// One pick per row whose logits were wanted, in the order of the
    /// record's runs.
    pub picks: Vec<Pick>,
    /// The probabilities those rows report, one record per pick, when any row
    /// asked for them; empty otherwise.
    pub logprobs: Vec<ares_sampler::LogprobOut>,
    /// The logits the record's scores name ([`RecordView::scores`](crate::RecordView)),
    /// in their order, as the model computed them: before the sampler's
    /// corrections, masks and temperature. Empty when the record names none.
    pub scores: Vec<f32>,
    /// The tokens the model drafted itself for the windows that asked for
    /// them, in the order of the record's segments, window after window.
    pub drafts: Vec<u32>,
    /// The probability the drafter gave each of `drafts`, in the same order,
    /// from a drafter that reports it; empty otherwise. A link that the
    /// drafter did not make (it ended its chain there, see
    /// [`RecordView::draft_need`](crate::record::RecordView::draft_need)) has
    /// `u32::MAX` for its draft and no probability (NaN).
    pub draft_probs: Vec<f32>,
    /// The best-first tree nodes of the model's drafters, per place of `drafts`.
    pub draft_tree: Vec<DraftTreeNode>,
    /// Device milliseconds the model's own drafter took.
    pub draft_ms: f64,
    /// The rows of the step, in order, whose results are not what the rows
    /// would give alone ([`DeviceModel::rows_not_exact`](crate::DeviceModel::rows_not_exact)):
    /// no draft is accepted from such a row of a window on.
    pub inexact: Vec<u32>,
    /// What each device measured.
    pub devices: Vec<DeviceTimes>,
    /// Whether the model paused the step between two of its pieces
    /// ([`DeviceModel::paused`](crate::DeviceModel::paused)): nothing of it is
    /// done yet, and the same rows run again in a later step, which goes on where
    /// this one stopped. No pick comes back.
    pub paused: bool,
    /// The milliseconds the step took, the drafter's included, from an executor
    /// that knows them without a clock: the conductor takes them for the time
    /// of the step in place of what it measured. Devices leave it `None`; the
    /// test executor says what a test told it a step costs, so that what the
    /// conductor decides from the prices does not depend on how busy the
    /// machine is.
    pub step_ms: Option<f64>,
    /// The sequences a check found in a state the record does not expect, one
    /// fault per slot ([`DeviceModel::sequence_faults`](crate::DeviceModel::sequence_faults)):
    /// the step went on for every sequence, and only the rows of these are
    /// not to be used. The conductor ends their requests alone.
    pub faults: Vec<SequenceFault>,
}

/// A check of one sequence's state that failed inside a step: the sequence in
/// `slot` is not where the step record says it is (the n-gram feed's position
/// of its rows, the loan of its pass that has not read its rows). Only that
/// sequence's results are wrong: the model goes on with the step for every
/// sequence, and the conductor ends the request in the slot alone, keeping
/// nothing of it in the prompt cache (see "When a sequence fails" in
/// `docs/dev/architecture/overview.md`). An error that fails a step is the
/// engine's: the devices have stopped in the middle of it, and nothing of it
/// can be taken back.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("slot {slot}: {message}")]
pub struct SequenceFault {
    pub slot: u32,
    pub message: String,
    /// The fault is a lack of memory (the RAM limit had no room for what the sequence
    /// needs, such as a checkpoint), not a state found wrong: its request ends with
    /// [`EngineError::NoMemory`](ares_api::EngineError::NoMemory).
    pub no_memory: bool,
}

impl SequenceFault {
    pub fn new(slot: u32, message: impl Into<String>) -> Self {
        Self { slot, message: message.into(), no_memory: false }
    }

    /// A fault of `slot` for lack of memory.
    pub fn no_memory(slot: u32, message: impl Into<String>) -> Self {
        Self { slot, message: message.into(), no_memory: true }
    }

    /// Adds `fault` to `faults` unless they hold one of its slot already: a
    /// sequence ends once, for the first fault found in it.
    pub fn add_to(faults: &mut Vec<SequenceFault>, fault: SequenceFault) {
        if !faults.iter().any(|f| f.slot == fault.slot) {
            faults.push(fault);
        }
    }
}

/// What a transfer moves, and which way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferKind {
    /// The state per position of a pool page, from the devices to the host.
    PageOut,
    /// The same, into a pool page that no sequence reads yet.
    PageIn,
    /// A checkpoint of recurrent state, from its place to the host.
    StateOut,
    /// The same, into a place.
    StateIn,
    /// The state per position of a pool page into page `to`, on the devices: no host memory takes
    /// part, and the transfer has no parts. Transfers of a batch run in their order, so a page
    /// that one empties the next may fill.
    PageMove { to: u32 },
}

/// Host memory that one device's share of a transfer lies in, aligned for
/// direct I/O: a buffer on its way to the drive or back, or a page of the
/// prompt cache in RAM.
#[derive(Debug)]
pub enum HostBytes {
    /// Ordinary memory, outside the engine's books of page-locked RAM.
    Transit(ares_store::Aligned),
    /// A share of a page that the prompt cache keeps in RAM: in the books,
    /// and page-locked on an engine with devices.
    Cache(crate::ram::CacheBuffer),
}

impl std::ops::Deref for HostBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            HostBytes::Transit(buffer) => buffer,
            HostBytes::Cache(buffer) => buffer,
        }
    }
}

impl std::ops::DerefMut for HostBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            HostBytes::Transit(buffer) => buffer,
            HostBytes::Cache(buffer) => buffer,
        }
    }
}

/// The share of one device in a transfer: where its bytes are on the host.
#[derive(Debug)]
pub struct TransitPart {
    /// Memory aligned for direct I/O, with room for the device's share in
    /// any form.
    pub mem: HostBytes,
    /// The bytes of it that are in use, and the tag that says what form they
    /// have, which the device sets on the way out and reads on the way in.
    pub len: usize,
    pub tag: u32,
}

/// One movement of state between the devices and host memory, for the levels
/// of the prefix cache in RAM and on SSD ([`Executor::transfer`]).
#[derive(Debug)]
pub struct Transfer {
    pub kind: TransferKind,
    /// The pool page, or the checkpoint place.
    pub object: u32,
    /// For a page on the way in: it keeps the form it was stored in. A device
    /// that stores a page in more than one form (exact while it is new,
    /// converted later) may otherwise bring it in in the later one.
    pub keep_form: bool,
    /// For a page on the way in: it is a tail of the prefix cache, which holds
    /// fewer cells than a page and keeps its form. A device must not take it
    /// for a full page: a tail stays as it is until it is freed, since a
    /// prompt that continues it copies its leading cells.
    pub tail: bool,
    /// A part per device; none for a [`TransferKind::PageMove`].
    pub parts: Vec<TransitPart>,
    /// Set by the executor: every device carried it out.
    pub ok: bool,
}

/// Why a step could not be run. Always the engine's: a check of one
/// sequence's state does not fail the step ([`SequenceFault`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExecError {
    #[error("device {device}: {message}")]
    Device { device: usize, message: String },
    #[error("the executor has been shut down")]
    Closed,
}

/// Runs steps. Used by one thread, the conductor.
pub trait Executor: Send {
    /// The number of devices a step runs on.
    fn devices(&self) -> usize;

    /// The clock the executor's threads stamp their measurements with.
    fn clock(&self) -> Clock;

    /// The buffer the conductor writes the step record into. Only valid
    /// between [`Executor::collect`] and the next [`Executor::dispatch`].
    fn record(&mut self) -> &mut [u8];

    /// Starts the step whose record has been written. Returns without waiting
    /// for the devices.
    fn dispatch(&mut self, meta: &StepMeta) -> Result<(), ExecError>;

    /// Waits for every device to finish the step started by the last
    /// [`Executor::dispatch`], and fills `out`. The caller spins for `spin`
    /// before it parks, and is told how the wait ended.
    fn collect(&mut self, spin: Duration, out: &mut StepOutput) -> Result<Woke, ExecError>;

    /// Waits at most `limit` (spinning for `spin` first, as [`Executor::collect`]
    /// does) for the step started by the last [`Executor::dispatch`] to end, so that
    /// the conductor can tell a long step's requests how far it has got
    /// ([`Executor::step_share`]) while it runs. Returns `false` when the step still
    /// runs; `true` when it has ended, or when the executor cannot tell, in which case
    /// [`Executor::collect`] waits for it. The default cannot tell.
    fn wait_for_step(&mut self, _spin: Duration, _limit: Duration) -> bool {
        true
    }

    /// How much of the step in flight the model has done, from 0 to 1, from a model
    /// that runs a long step in pieces and says so as it goes
    /// ([`StepContext::share`](crate::StepContext)); `None` from one that does not.
    fn step_share(&self) -> Option<f64> {
        None
    }

    /// How the devices' waits for work have ended so far, summed.
    fn device_wakes(&self) -> crate::sync::WakeCounts;

    /// Bytes of page-locked RAM the devices hold for checkpoints of recurrent
    /// state now. An executor that keeps no checkpoints holds none.
    fn checkpoint_ram(&self) -> u64 {
        0
    }

    /// The bytes of VRAM each device's part reserved in its ledger when it was opened, with what
    /// the paths between the devices hold there, by the device's ordinal. The default is an
    /// executor that keeps no such books.
    fn vram_booked(&self) -> Vec<(u32, u64)> {
        Vec::new()
    }

    /// Carries out `batch` on every device, in order, and returns when the
    /// bytes are where they go. Called between steps: after
    /// [`Executor::collect`] and before the next [`Executor::dispatch`]. A
    /// transfer a device could not carry out comes back with `ok` unset, which
    /// costs the cache that state and nothing else. The default is an
    /// executor whose devices move nothing: every transfer fails.
    fn transfer(&mut self, batch: &mut [Transfer]) -> Result<(), ExecError> {
        for transfer in batch {
            transfer.ok = false;
        }
        Ok(())
    }

    /// The image stage: where the conductor writes the rows of the image cells
    /// of the next step, `f32` rows of the model's width, which the record's
    /// image runs name. Only valid between [`Executor::collect`] and the next
    /// [`Executor::dispatch`]. Empty for a model without images.
    fn image_stage(&mut self) -> &mut [f32] {
        &mut []
    }

    /// Runs a job of the image tower on the device that holds it, between
    /// steps, and returns when it has run (with the image's rows when the job
    /// ends its pass). The default is an executor without a tower.
    fn tower(&mut self, _job: &mut crate::model::TowerJob) -> Result<(), ExecError> {
        Err(ExecError::Device { device: 0, message: "the executor runs no image tower".into() })
    }

    /// The count the engine raises whenever it is asked something (a request,
    /// a cancellation), which a model that runs a step in pieces watches to
    /// pause it for the conductor ([`StepContext::asks`](crate::StepContext));
    /// `None` for an executor whose models never pause.
    fn asks(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicU64>> {
        None
    }

    /// The books of the page-locked RAM the checkpoints lie in, which say
    /// how much of it they may hold. An executor without such memory has
    /// none.
    fn ram(&self) -> Option<crate::ram::PinnedRam> {
        None
    }

    /// Stops the devices and joins their threads. Idempotent.
    fn shutdown(&mut self);
}
