//! The executor with a thread per device.
//!
//! Each device has a thread that owns its stream and its part of the model.
//! The conductor writes the step record once, in page-locked memory, and hands
//! every device thread a small message; each thread then
//!
//! 1. enqueues the upload of the record (one copy) and the changes to the
//!    sequences' page tables,
//! 2. calls the model, which enqueues all of its kernels for the whole step,
//! 3. enqueues the read-back of the logits that are wanted (one copy: the
//!    model leaves them as consecutive rows),
//! 4. waits once, for the end of the step on its stream, and
//! 5. takes the arg-max of each row it brought back.
//!
//! Between 1 and 4 the thread never waits for the device. Between devices the
//! order is kept on the devices (events, peer kernels); the only host-side
//! meeting is [`Links`], which exists because `ares-cuda`'s sum and
//! hand-over are single calls over several streams.

use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ares_core::Ledger;
use ares_core::units::MIB;
use ares_gpu::{Cuda, DevicePtr, Gpu, GpuDevice, HostPinned, SampleBatch};
use ares_gpu::{
    Device as _, DeviceBuffer as _, Event as _, Kernels as _, PinnedBuffer as _, SamplePlan as _,
    SamplerKernels as _, Stream as _,
};
use ares_sampler::{LogprobOut, SamplePick, SampleRow};

use crate::cache::Cache;
use crate::config::RuntimeConfig;
use crate::error::RuntimeError;
use crate::exec::{Clock, ExecError, Executor, Pick, SequenceFault, StepMeta, StepOutput};
use crate::exec::{Transfer, TransferKind};
use crate::links::Links;
use crate::model::{
    Backend, DeviceContext, DeviceModel, DeviceTransfer, Model, ModelError, Split, StepContext,
    TowerJob, TransferContext,
};
use crate::profile::{ProfileLog, StepProfile, StepTimes};
use crate::ram::{Machine, PinnedRam};
use crate::record::{self, RecordView};
use crate::sync::{Bell, WakeCounts, Woke};
use crate::timing::DeviceTimes;

/// How the device threads are set up.
#[derive(Clone, Debug)]
pub struct GpuConfig {
    /// The most sequences at once (page tables are kept per slot).
    pub max_slots: u32,
    /// Page-table entries per slot: the longest sequence in pages.
    pub table_stride: u32,
    /// How long a device thread spins for the next step before it parks.
    pub spin: Duration,
    /// VRAM left unreserved on each device.
    pub vram_headroom: u64,
    /// The engine's RAM limit: the most page-locked RAM the executor and the
    /// models' device parts lock together. What the executor needs to run
    /// ([`required_ram`]) is booked first; the rest is for the tier of
    /// experts of a model that has one and for the checkpoints of recurrent
    /// state, which are locked as they come into use. The buffers of the
    /// prefix cache's level on SSD are ordinary memory and not in this
    /// limit ([`crate::SsdConfig::transit_ram`]): who names a limit for all
    /// the engine's host memory takes them off it first.
    pub ram_limit: u64,
    /// The engine shares its machine's cap with the other engines that share it
    /// ([`crate::Machine::set_cap`], [`PinnedRam::share_the_cap`]): a server's model that names
    /// no `ram` of its own.
    pub ram_shared: bool,
    /// The most of `ram_limit` that may be memory the devices reach, where that has a cap below
    /// it (the host heap on Vulkan, [`PinnedRam::cap_visible`]).
    pub ram_visible: Option<u64>,
    /// The pool's pages, and the bytes of state they take on each device
    /// (the pages times the model's bytes per page there): reserved in the
    /// device's ledger and allocated before the model is built.
    pub pages: u32,
    pub page_bytes: Vec<u64>,
    /// The cells of a page, which the model lays its pages out for.
    pub cells_per_page: u32,
    /// Where the device threads log a profile of their steps, and how often; `None` logs
    /// none. The device's own side of it (the time of every command, from timestamps) needs
    /// a device whose streams take a profile (`ares_vulkan::Device::profile_streams`).
    pub profile: Option<ProfileLog>,
    /// The places for checkpoints of recurrent state on each device: as many
    /// as the conductor uses, which follow from its checkpoint budget.
    pub checkpoints: u32,
}

/// The entries of a sequence's page table: the model's whole context.
fn table_stride(model: &dyn Model, cells_per_page: u32) -> u32 {
    model.card().context_length.div_ceil(cells_per_page)
}

/// The most bytes a step record of `model` takes with page tables of `table` entries.
fn record_bytes(model: &dyn Model, max_slots: u32, table: u32) -> usize {
    let (wanted, vocab) = (model.logit_rows(), model.vocab());
    record::max_bytes((model.max_rows(), max_slots), table, wanted, vocab, model.lora_count())
}

/// The page-locked RAM an executor over `model` needs to run at all: the step
/// record, the image stage and the read-back buffers of every device. A page holds
/// `cells_per_page` cells.
pub fn required_ram(model: &dyn Model, max_slots: u32, cells_per_page: u32) -> u64 {
    required_with(model, max_slots, table_stride(model, cells_per_page))
}

/// [`required_ram`] with page tables of `table` entries.
fn required_with(model: &dyn Model, max_slots: u32, table: u32) -> u64 {
    let max_rows = model.max_rows();
    record_bytes(model, max_slots, table) as u64
        + image_stage_values(model) as u64 * 4
        + model.devices() as u64 * read_back_bytes(model.logit_rows(), max_rows) as u64
        + model.pinned_ram()
}

/// The most image rows one step takes: the stage holds that many. A step
/// with more image rows is cut there by the conductor; the rows a prompt's
/// kernels reach their rate at are far fewer.
pub const IMAGE_STAGE_ROWS: u32 = 1024;

/// The `f32` values of the image stage of an executor over `model`: none for
/// a model without images.
fn image_stage_values(model: &dyn Model) -> usize {
    model
        .vision()
        .map_or(0, |vision| model.max_rows().min(IMAGE_STAGE_ROWS) as usize * vision.width as usize)
}

impl GpuConfig {
    /// The defaults for a runtime of `config` over `model`: page tables for
    /// every slot, long enough for the model's whole context, and a RAM limit
    /// that holds what the executor needs and the prefix cache's RAM of
    /// `config` (for a model with a prefix cache).
    pub fn new(config: &RuntimeConfig, model: &dyn Model) -> Self {
        let cache = model.prefix_cache();
        let checkpoints = cache.as_ref().map_or(0, |spec| Cache::places(spec, config));
        let cache_ram = if cache.is_some() { config.cache_ram } else { 0 };
        Self {
            max_slots: config.max_slots,
            table_stride: table_stride(model, config.cells_per_page),
            spin: Duration::from_millis(2),
            vram_headroom: 256 * MIB,
            ram_limit: required_ram(model, config.max_slots, config.cells_per_page) + cache_ram,
            ram_shared: false,
            ram_visible: None,
            checkpoints,
            pages: config.pages,
            page_bytes: {
                let layout = model.page_layout(config.cells_per_page);
                (0..model.devices())
                    .map(|d| layout.bytes_per_page(d) * u64::from(config.pages))
                    .collect()
            },
            cells_per_page: config.cells_per_page,
            profile: None,
        }
    }
}

/// The step record in page-locked memory, written by the conductor and read
/// by the device threads.
struct PinnedRecord {
    _owner: HostPinned,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is owned by this value and lives as long as it. Access
// follows the executor's protocol: the conductor writes only while no step
// is in flight, the device threads read only while one is.
unsafe impl Send for PinnedRecord {}
// SAFETY: as above.
unsafe impl Sync for PinnedRecord {}

impl PinnedRecord {
    fn new<B: Gpu>(device: &B::Device, len: usize) -> Result<Self, ares_gpu::Error> {
        let mut owner = device.host().shared_pinned(len.max(16))?;
        let ptr = owner.as_mut_ptr();
        Ok(Self { _owner: owner, ptr, len })
    }
}

enum Job {
    Step {
        meta: StepMeta,
        dispatched_ns: u64,
    },
    /// This device's shares of the transfers of a batch
    /// ([`Executor::transfer`]).
    Transfer(Vec<DeviceTransfer>),
    /// A job of the image tower, for the device that holds it.
    Tower(Box<TowerJob>),
    Quit,
}

/// What a device thread leaves for the conductor.
#[derive(Default)]
struct DeviceResult {
    error: Option<String>,
    /// The error is only that another device failed: the cause is theirs.
    secondary: bool,
    times: DeviceTimes,
    /// One pick per wanted row, when this device has an output head.
    picks: Vec<Pick>,
    /// The probabilities of the wanted rows, when any row asked for them.
    logprobs: Vec<LogprobOut>,
    /// The logits the record's scores name, NaN for those this device does
    /// not hold; empty for a device without an output head.
    scores: Vec<f32>,
    has_picks: bool,
    /// The model paused the step ([`DeviceModel::paused`]).
    paused: bool,
    drafts: Vec<u32>,
    draft_probs: Vec<f32>,
    draft_tree: Vec<crate::DraftTreeNode>,
    draft_ms: f64,
    inexact: Vec<u32>,
    /// The sequences a check of the model found wrong in the step.
    faults: Vec<SequenceFault>,
    /// What this device made of the transfers of a batch, in their order: the
    /// bytes and the tag of its share, or `None` for one it could not carry
    /// out.
    transfers: Vec<Option<(usize, u32)>>,
    /// A job of the image tower that has run, or why it could not.
    tower: Option<Result<Box<TowerJob>, String>>,
}

/// The hand-over between the conductor and one device thread.
struct Mailbox {
    bell: Bell,
    job: Mutex<Option<Job>>,
    result: Mutex<DeviceResult>,
    spun: AtomicU64,
    parked: AtomicU64,
}

struct Shared {
    /// Rung by the last device thread to finish a step.
    done: Bell,
    remaining: AtomicUsize,
    clock: Clock,
    /// What the engine was asked so far ([`StepContext::asks`]).
    asks: Arc<AtomicU64>,
    /// How far the step in flight has got, by the model ([`StepContext::share`]).
    share: AtomicU32,
}

struct Handle {
    mailbox: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}

/// An executor with a thread per device, on the devices of backend `B`.
pub struct GpuExecutor<B: Backend = Cuda> {
    handles: Vec<Handle>,
    shared: Arc<Shared>,
    record: Arc<PinnedRecord>,
    /// The image stage, as many `f32` values as it holds.
    stage: Arc<PinnedRecord>,
    stage_values: usize,
    /// The device part that runs the image tower, for a model with one.
    tower_device: Option<usize>,
    links: Arc<Links<B>>,
    /// What each device's part reserved in its ledger, with what the links hold there, by the
    /// device's ordinal.
    booked: Vec<(u32, u64)>,
    seen: u64,
    in_flight: bool,
    /// The books of the page-locked memory, which the device parts lock their
    /// checkpoint places in.
    ram: PinnedRam,
    /// The model, which changes its page-locked memory before each step
    /// ([`Model::before_step`]).
    model: Arc<dyn Model>,
    /// Held while the devices run a job: page-locked memory does not change
    /// meanwhile ([`ares_cuda::gate`]).
    steps: Option<ares_gpu::gate::Steps>,
}

impl<B: Backend> std::fmt::Debug for GpuExecutor<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuExecutor")
            .field("backend", &B::NAME)
            .field("devices", &self.handles.len())
            .finish_non_exhaustive()
    }
}

/// What a device thread is built from.
struct Init<B: Backend> {
    index: usize,
    model: Arc<dyn Model>,
    device: B::Device,
    stream: Arc<B::Stream>,
    kernels: B::Kernels,
    links: Arc<Links<B>>,
    record: Arc<PinnedRecord>,
    stage: Arc<PinnedRecord>,
    mailbox: Arc<Mailbox>,
    shared: Arc<Shared>,
    ram: PinnedRam,
    config: GpuConfig,
    max_rows: u32,
}

impl<B: Backend> GpuExecutor<B> {
    /// Opens the model on `devices` (one part per device) and starts a thread
    /// for each. Returns when every part is built, or with the first error.
    /// The engine holds whatever its RAM limit allows. The backend is the
    /// devices' ([`GpuDevice`]).
    pub fn start<D: GpuDevice<Gpu = B>>(
        model: Arc<dyn Model>,
        devices: Vec<D>,
        config: GpuConfig,
    ) -> Result<Self, RuntimeError> {
        Self::start_following(model, devices, config, None)
    }

    /// [`GpuExecutor::start`] for an engine that follows the memory of
    /// `machine` below its RAM limit: the tier of experts and the
    /// checkpoints hold what the machine has and give it back when it gets
    /// short.
    pub fn start_following<D: GpuDevice<Gpu = B>>(
        model: Arc<dyn Model>,
        devices: Vec<D>,
        config: GpuConfig,
        machine: Option<Arc<Machine>>,
    ) -> Result<Self, RuntimeError> {
        start_on::<D>(model, devices, config, machine)
    }
}

/// [`GpuExecutor::start_following`] on the backend of the devices: generic over the device
/// alone, so that the devices' type is the backend's (`Vec<D>` is `Vec<<D::Gpu as Gpu>::Device>`).
fn start_on<D: GpuDevice>(
    model: Arc<dyn Model>,
    devices: Vec<D>,
    config: GpuConfig,
    machine: Option<Arc<Machine>>,
) -> Result<GpuExecutor<D::Gpu>, RuntimeError>
where
    D::Gpu: Backend,
{
    GpuExecutor::<D::Gpu>::open(model, devices, config, machine)
}

impl<B: Backend> GpuExecutor<B> {
    fn open(
        model: Arc<dyn Model>,
        devices: Vec<B::Device>,
        config: GpuConfig,
        machine: Option<Arc<Machine>>,
    ) -> Result<Self, RuntimeError> {
        if devices.len() != model.devices() {
            return Err(RuntimeError::Config(format!(
                "the model spans {} devices and {} were given",
                model.devices(),
                devices.len()
            )));
        }
        if model.logit_rows() < config.max_slots {
            return Err(RuntimeError::Config(format!(
                "the model gives the logits of {} rows per step, fewer than the {} sequences \
                 that can each want one",
                model.logit_rows(),
                config.max_slots
            )));
        }
        let max_rows = model.max_rows();
        let record_bytes = record_bytes(&*model, config.max_slots, config.table_stride);

        // Page-locked memory is the host's scarcest kind; it is reserved
        // before it is taken.
        let ram = match &machine {
            Some(machine) => PinnedRam::following(config.ram_limit, machine),
            None => PinnedRam::new(config.ram_limit),
        };
        if let Some(visible) = config.ram_visible {
            ram.cap_visible(visible);
        }
        if config.ram_shared {
            ram.share_the_cap();
        }
        ram.require(required_with(&*model, config.max_slots, config.table_stride))?;
        // The pages of the prompt cache in RAM are locked for the device that
        // copies each share of them.
        ram.lock_for(devices.iter().map(|device| device.host()).collect());

        let streams = devices
            .iter()
            .map(|d| B::Stream::new(d).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        // The devices of a tensor split also add up the sampler's partial
        // results (each holds the logits of a slice of the vocabulary).
        let mut link_spec = model.links();
        if model.split() == Split::Tensor {
            link_spec.sum_values = link_spec
                .sum_values
                .max(B::SamplerKernels::exchange_values(model.logit_rows(), devices.len() as u32));
        }
        let links = Arc::new(Links::new(model.split(), &devices, &streams, link_spec)?);
        let record = Arc::new(PinnedRecord::new::<B>(&devices[0], record_bytes)?);
        let stage_values = image_stage_values(&*model);
        let stage = Arc::new(PinnedRecord::new::<B>(&devices[0], stage_values * 4)?);
        let tower_device = model.vision().map(|vision| vision.device);
        let shared = Arc::new(Shared {
            done: Bell::new(),
            remaining: AtomicUsize::new(0),
            clock: Clock::new(),
            asks: Arc::new(AtomicU64::new(0)),
            share: AtomicU32::new(0),
        });

        let (ready_tx, ready_rx) = mpsc::channel();
        let mut handles = Vec::new();
        let mut start_failure = None;
        for (index, (device, stream)) in devices.into_iter().zip(streams).enumerate() {
            let mailbox = Arc::new(Mailbox {
                bell: Bell::new(),
                job: Mutex::new(None),
                result: Mutex::new(DeviceResult {
                    picks: Vec::with_capacity(max_rows as usize),
                    ..DeviceResult::default()
                }),
                spun: AtomicU64::new(0),
                parked: AtomicU64::new(0),
            });
            let kernels = match B::Kernels::load(&device) {
                Ok(kernels) => kernels,
                Err(error) => {
                    let name = device_text::<B>(&device);
                    start_failure = Some((index, not_set_up(index, &name, error.into())));
                    break;
                }
            };
            let init = Init {
                index,
                model: model.clone(),
                device,
                stream,
                kernels,
                links: links.clone(),
                record: record.clone(),
                stage: stage.clone(),
                mailbox: mailbox.clone(),
                shared: shared.clone(),
                ram: ram.clone(),
                config: config.clone(),
                max_rows,
            };
            let ready = ready_tx.clone();
            let thread = match thread::Builder::new()
                .name(format!("ares-device-{index}"))
                .spawn(move || worker_main::<B>(init, ready))
            {
                Ok(thread) => thread,
                Err(error) => {
                    start_failure = Some((
                        index,
                        RuntimeError::Thread(format!("cannot start a device thread: {error}")),
                    ));
                    break;
                }
            };
            handles.push(Handle { mailbox, thread: Some(thread) });
        }
        drop(ready_tx);
        if let Some((failed, error)) = start_failure {
            // The failed device and every device whose thread was never
            // started will not arrive at the model's opening rendezvous.
            for part in failed..model.devices() {
                model.abandon(part);
            }
            shutdown_handles(&links, &mut handles);
            return Err(error);
        }

        let mut executor = Self {
            handles,
            shared,
            record,
            stage,
            stage_values,
            tower_device,
            links,
            booked: Vec::new(),
            seen: 0,
            in_flight: false,
            ram,
            model,
            steps: None,
        };
        let mut failure = None;
        for _ in 0..executor.handles.len() {
            match ready_rx.recv() {
                Ok(Ok(booked)) => executor.booked.push(booked),
                Ok(Err(error)) => failure = failure.or(Some(error)),
                // Every thread reports before it ends, a panic included
                // (`worker_main`), so a closed channel is not expected.
                Err(_) => {
                    failure = failure.or(Some(RuntimeError::Thread(
                        "a device thread ended without saying why while starting".into(),
                    )));
                }
            }
        }
        if let Some(error) = failure {
            executor.shutdown();
            return Err(error);
        }
        Ok(executor)
    }
}

impl<B: Backend> Executor for GpuExecutor<B> {
    fn devices(&self) -> usize {
        self.handles.len()
    }

    fn clock(&self) -> Clock {
        self.shared.clock
    }

    fn vram_booked(&self) -> Vec<(u32, u64)> {
        self.booked.clone()
    }

    fn record(&mut self) -> &mut [u8] {
        assert!(!self.in_flight, "the record is written between collect and dispatch");
        // SAFETY: no step is in flight, so no device thread reads the record,
        // and `&mut self` makes this the only access from the conductor.
        unsafe { std::slice::from_raw_parts_mut(self.record.ptr, self.record.len) }
    }

    fn image_stage(&mut self) -> &mut [f32] {
        assert!(!self.in_flight, "the image stage is written between collect and dispatch");
        // SAFETY: as for the record: no step is in flight, so no device thread
        // reads the stage, and the buffer holds `stage_values` f32, aligned
        // (page-locked memory starts on a page).
        unsafe { std::slice::from_raw_parts_mut(self.stage.ptr.cast::<f32>(), self.stage_values) }
    }

    fn tower(&mut self, job: &mut TowerJob) -> Result<(), ExecError> {
        assert!(!self.in_flight, "the tower runs between steps");
        let Some(device) = self.tower_device else {
            return Err(ExecError::Device {
                device: 0,
                message: "the model has no image tower".into(),
            });
        };
        let handle = &self.handles[device];
        let _steps = ares_gpu::gate::Steps::begin();
        let taken = TowerJob {
            image: job.image.clone(),
            units: job.units.clone(),
            rows: std::mem::take(&mut job.rows),
            ms: 0.0,
        };
        self.shared.remaining.store(1, Ordering::SeqCst);
        *handle.mailbox.job.lock().expect("job slot") = Some(Job::Tower(Box::new(taken)));
        handle.mailbox.bell.ring();
        self.shared.done.bind();
        let (count, _) = self.shared.done.wait_past(self.seen, Duration::from_millis(1));
        self.seen = count;
        let outcome = handle.mailbox.result.lock().expect("result slot").tower.take();
        match outcome {
            Some(Ok(done)) => {
                job.rows = done.rows;
                job.ms = done.ms;
                Ok(())
            }
            Some(Err(message)) => Err(ExecError::Device { device, message }),
            None => Err(ExecError::Device {
                device,
                message: "the device thread left no outcome of the tower's job".into(),
            }),
        }
    }

    fn dispatch(&mut self, meta: &StepMeta) -> Result<(), ExecError> {
        assert!(!self.in_flight, "a step is already running");
        // What the step's copies and the model need of page-locked memory is
        // locked here, where no step runs: inside one it does not change
        // (see "Host memory" in docs/dev/architecture/host-memory.md).
        let failed = |message: String| ExecError::Device { device: 0, message };
        {
            // SAFETY: the conductor has written `record_bytes` bytes of the
            // record and no device thread reads it before the hand-over.
            let bytes = unsafe { std::slice::from_raw_parts(self.record.ptr, meta.record_bytes) };
            let view = RecordView::new(bytes)
                .map_err(|e| failed(format!("the step record is damaged: {e}")))?;
            let places: Vec<u32> = (0..view.state_copies())
                .map(|i| view.state_copy(i).place)
                .chain((0..view.inner_saves()).map(|i| view.inner_save(i).place))
                .collect();
            self.ram
                .hold_places(&places)
                .map_err(|e| failed(format!("the checkpoint places of the step: {e}")))?;
            self.model.before_step(&view).map_err(|e| failed(e.to_string()))?;
        }
        self.steps = Some(ares_gpu::gate::Steps::begin());
        self.shared.remaining.store(self.handles.len(), Ordering::SeqCst);
        self.shared.share.store(0, Ordering::Relaxed);
        let dispatched_ns = self.shared.clock.now_ns();
        for handle in &self.handles {
            *handle.mailbox.job.lock().expect("job slot") =
                Some(Job::Step { meta: *meta, dispatched_ns });
            handle.mailbox.bell.ring();
        }
        self.in_flight = true;
        Ok(())
    }

    fn wait_for_step(&mut self, spin: Duration, limit: Duration) -> bool {
        assert!(self.in_flight, "no step is running");
        self.shared.done.bind();
        self.shared.done.wait_past_within(self.seen, spin, limit).is_some()
    }

    fn step_share(&self) -> Option<f64> {
        match self.shared.share.load(Ordering::Relaxed) {
            0 => None,
            share => Some(f64::from(share - 1) / 1e6),
        }
    }

    fn collect(&mut self, spin: Duration, out: &mut StepOutput) -> Result<Woke, ExecError> {
        assert!(self.in_flight, "no step is running");
        // The waiter is the thread that collects, not the one that built the
        // executor; the first call from it is what binds the bell, later
        // calls find it bound.
        self.shared.done.bind();
        let (count, woke) = self.shared.done.wait_past(self.seen, spin);
        self.seen = count;
        self.in_flight = false;
        // Every device has ended the step: what was given back during it is
        // freed now, before the next one.
        drop(self.steps.take());
        out.picks.clear();
        out.logprobs.clear();
        out.scores.clear();
        out.drafts.clear();
        out.draft_probs.clear();
        out.draft_tree.clear();
        out.draft_ms = 0.0;
        out.inexact.clear();
        out.faults.clear();
        out.devices.clear();
        out.paused = false;
        let mut have_picks = false;
        // The device that failed is the one to name: the others only report
        // that they were left waiting for it.
        let mut failed: Option<(usize, String, bool)> = None;
        for (device, handle) in self.handles.iter().enumerate() {
            let result = handle.mailbox.result.lock().expect("result slot");
            if let Some(message) = &result.error {
                let better = failed.as_ref().is_none_or(|(_, _, secondary)| *secondary);
                if better && (!result.secondary || failed.is_none()) {
                    failed = Some((device, message.clone(), result.secondary));
                }
            }
        }
        if let Some((device, message, _)) = failed {
            return Err(ExecError::Device { device, message });
        }
        for handle in &self.handles {
            let result = handle.mailbox.result.lock().expect("result slot");
            out.devices.push(result.times);
            // The devices of a tensor split all end with the same picks (the
            // sampler joins their slices of the vocabulary on the devices).
            if result.has_picks && !have_picks {
                out.picks.extend_from_slice(&result.picks);
                out.logprobs.extend_from_slice(&result.logprobs);
                have_picks = true;
            }
            // Each device of a split holds the logits of its slice of the
            // vocabulary: a score is the one device's that has it.
            if !result.scores.is_empty() {
                if out.scores.is_empty() {
                    out.scores.extend_from_slice(&result.scores);
                } else {
                    for (score, theirs) in out.scores.iter_mut().zip(&result.scores) {
                        if score.is_nan() {
                            *score = *theirs;
                        }
                    }
                }
            }
            if !result.drafts.is_empty() {
                out.draft_probs.extend_from_slice(&result.draft_probs);
                out.draft_tree.extend_from_slice(&result.draft_tree);
                out.drafts.extend_from_slice(&result.drafts);
            }
            out.draft_ms += result.draft_ms;
            out.inexact.extend_from_slice(&result.inexact);
            // Each device names the faults its part found; a slot ends once.
            for fault in &result.faults {
                SequenceFault::add_to(&mut out.faults, fault.clone());
            }
            out.paused |= result.paused;
        }
        out.inexact.sort_unstable();
        out.inexact.dedup();
        Ok(woke)
    }

    fn checkpoint_ram(&self) -> u64 {
        self.ram.checkpoints()
    }

    fn asks(&self) -> Option<Arc<AtomicU64>> {
        Some(self.shared.asks.clone())
    }

    fn transfer(&mut self, batch: &mut [Transfer]) -> Result<(), ExecError> {
        assert!(!self.in_flight, "transfers run between steps");
        if batch.is_empty() {
            return Ok(());
        }
        // The places checkpoints come into are locked first, as a step's are.
        // A place the limit has no room for fails its own transfer on the
        // devices (inside the job nothing is locked) and not the others.
        let places: Vec<u32> = batch
            .iter()
            .filter(|transfer| transfer.kind == TransferKind::StateIn)
            .map(|transfer| transfer.object)
            .collect();
        let _ = self.ram.hold_places(&places);
        let steps = ares_gpu::gate::Steps::begin();
        self.shared.remaining.store(self.handles.len(), Ordering::SeqCst);
        for (device, handle) in self.handles.iter().enumerate() {
            let shares = batch.iter_mut().map(|transfer| {
                let part = transfer.parts.get_mut(device);
                let (ptr, room, len, tag) = match part {
                    Some(part) => (part.mem.as_mut_ptr(), part.mem.len(), part.len, part.tag),
                    None => (std::ptr::null_mut(), 0, 0, 0),
                };
                DeviceTransfer {
                    kind: transfer.kind,
                    object: transfer.object,
                    keep_form: transfer.keep_form,
                    tail: transfer.tail,
                    ptr,
                    room,
                    len,
                    tag,
                }
            });
            *handle.mailbox.job.lock().expect("job slot") = Some(Job::Transfer(shares.collect()));
            handle.mailbox.bell.ring();
        }
        // The parts are the devices' until every one of them has rung.
        self.shared.done.bind();
        let (count, _) = self.shared.done.wait_past(self.seen, Duration::from_millis(1));
        self.seen = count;
        drop(steps);
        for transfer in batch.iter_mut() {
            transfer.ok = true;
        }
        for (device, handle) in self.handles.iter().enumerate() {
            let result = handle.mailbox.result.lock().expect("result slot");
            for (i, transfer) in batch.iter_mut().enumerate() {
                match result.transfers.get(i).copied().flatten() {
                    Some((len, tag)) => {
                        if let Some(part) = transfer.parts.get_mut(device) {
                            (part.len, part.tag) = (len, tag);
                        }
                    }
                    None => transfer.ok = false,
                }
            }
        }
        Ok(())
    }

    fn ram(&self) -> Option<PinnedRam> {
        Some(self.ram.clone())
    }

    fn device_wakes(&self) -> WakeCounts {
        self.handles.iter().fold(WakeCounts::default(), |sum, h| WakeCounts {
            spun: sum.spun + h.mailbox.spun.load(Ordering::Relaxed),
            parked: sum.parked + h.mailbox.parked.load(Ordering::Relaxed),
        })
    }

    fn shutdown(&mut self) {
        shutdown_handles(&self.links, &mut self.handles);
    }
}

impl<B: Backend> Drop for GpuExecutor<B> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Tells every spawned device thread to quit and joins those that stop within
/// [`STOP_PATIENCE`]. Used both by `shutdown` and when starting a later device
/// fails before the executor exists.
fn shutdown_handles<B: Backend>(links: &Links<B>, handles: &mut [Handle]) {
    // Let any thread that waits on another give up first, so that a step
    // that failed on one device does not keep the others from quitting.
    // (If the kernels cannot be released, the bounded wait below ends
    // the shutdown all the same.)
    let _ = links.abort();
    stop_handles(handles);
}

/// Tells every started device thread to quit and joins those that stop within
/// [`STOP_PATIENCE`].
fn stop_handles(handles: &mut [Handle]) {
    for handle in handles.iter() {
        *handle.mailbox.job.lock().expect("job slot") = Some(Job::Quit);
        handle.mailbox.bell.ring();
    }
    let until = Instant::now() + STOP_PATIENCE;
    for handle in handles.iter_mut() {
        if let Some(thread) = handle.thread.take() {
            while !thread.is_finished() && Instant::now() < until {
                thread::sleep(Duration::from_millis(1));
            }
            // A thread that is still stuck in the driver is left behind:
            // waiting for it would hang the caller for good, and the
            // failure that led here has been reported already.
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }
}

/// How long a device thread may take to stop once it is told to. A thread
/// that has nothing left to run stops at once, one that failed in a step is
/// released from the kernels that waited for a peer ([`Links::abort`]), so
/// the time is only for a device that has stopped answering.
const STOP_PATIENCE: Duration = Duration::from_secs(10);

/// The bytes a device brings back from a step at most: the pick of every
/// wanted row, the tokens the model drafted itself, the probabilities the
/// wanted rows report, and the logits the record's scores name.
fn read_back_bytes(logit_rows: u32, max_rows: u32) -> usize {
    logit_rows as usize * SamplePick::BYTES
        + max_rows as usize * 4
        + logit_rows as usize * LogprobOut::BYTES
        + score_values(logit_rows) * 4
}

/// The most scores of one step: [`record::SCORES_PER_ROW`] for every wanted
/// row.
fn score_values(logit_rows: u32) -> usize {
    logit_rows as usize * record::SCORES_PER_ROW
}

// --- the device thread ---------------------------------------------------

struct Worker<B: Backend> {
    index: usize,
    devices: usize,
    shared: Arc<Shared>,
    device: B::Device,
    stream: Arc<B::Stream>,
    kernels: B::Kernels,
    links: Arc<Links<B>>,
    model: Box<dyn DeviceModel<B>>,
    record: Arc<PinnedRecord>,
    stage: Arc<PinnedRecord>,
    record_device: B::DeviceBuffer,
    tables: B::DeviceBuffer,
    table_stride: u32,
    max_slots: u32,
    /// The state pages, if the model keeps any.
    pages: Option<B::DeviceBuffer>,
    bytes_per_page: u64,
    /// The sampler: the picks are made on the device, from the logits the
    /// model's part left there.
    sampler: B::SamplerKernels,
    /// Its scratch, the partial results the devices of a tensor split add
    /// up, and the picks.
    sample_scratch: B::DeviceBuffer,
    sample_exchange: B::DeviceBuffer,
    sample_out: B::DeviceBuffer,
    /// The probabilities the rows report.
    logprob_out: B::DeviceBuffer,
    /// The logits the record's scores name.
    score_out: B::DeviceBuffer,
    /// For a part whose logit columns are not in the order of the tokens:
    /// the column of every token.
    inverse: Option<B::DeviceBuffer>,
    vocab: u32,
    /// The devices that each hold a slice of the vocabulary, and which of
    /// them this is.
    sample_devices: u32,
    sample_rank: u32,
    sample_rows: Vec<SampleRow>,
    /// What comes back: the picks, then the model's own drafts.
    back: B::PinnedBuffer,
    /// The most rows of a step whose logits are wanted.
    logit_rows: u32,
    max_rows: u32,
    start: B::Event,
    /// In front of the sampler's kernels.
    sample_start: B::Event,
    ends: [B::Event; 2],
    /// Which of `ends` the next step records.
    next_end: usize,
    have_previous: bool,
    clock: Clock,
    picks: Vec<Pick>,
    logprobs: Vec<LogprobOut>,
    scores: Vec<f32>,
    drafts: Vec<u32>,
    draft_probs: Vec<f32>,
    draft_tree: Vec<crate::DraftTreeNode>,
    draft_ms: f64,
    inexact: Vec<u32>,
    faults: Vec<SequenceFault>,
    /// The step profile, when the configuration asks for one.
    profile: Option<StepProfile>,
}

/// A device in an error message: its name and the driver's number for it.
fn device_text<B: Gpu>(device: &B::Device) -> String {
    format!("{} ({} {})", device.name(), device.backend_name(), device.ordinal())
}

/// What a panic carried, as text.
fn panic_text(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "without a message".to_owned())
}

/// The failure `error` of a start on device `index`, whose name is `name`.
fn not_set_up(index: usize, name: &str, error: RuntimeError) -> RuntimeError {
    let message = format!("{name}: could not be set up: {error}");
    match error.is_no_room() {
        true => RuntimeError::NoRoom { device: index, message },
        false => RuntimeError::Device { device: index, message },
    }
}

/// Builds the part of one device and runs its jobs. `ready` gets the device's ordinal and the
/// bytes its ledger and the links hold there once the part is open, or why it could not be.
fn worker_main<B: Backend>(init: Init<B>, ready: mpsc::Sender<Result<(u32, u64), RuntimeError>>) {
    init.mailbox.bell.bind();
    let mailbox = init.mailbox.clone();
    let spin = init.config.spin;
    let (index, name, model) = (init.index, device_text::<B>(&init.device), init.model.clone());
    // Whatever goes wrong in this thread reaches the caller as an error that
    // names the device: a failure in the usual way, and a panic where panics
    // unwind (the release profile aborts instead, and the process says where).
    let mut worker = match panic::catch_unwind(AssertUnwindSafe(|| Worker::new(init))) {
        Ok(Ok((worker, booked))) => {
            let booked = booked + worker.links.device_bytes(index);
            let _ = ready.send(Ok((worker.device.ordinal(), booked)));
            worker
        }
        Ok(Err(error)) => {
            model.abandon(index);
            let _ = ready.send(Err(not_set_up(index, &name, error)));
            return;
        }
        Err(payload) => {
            model.abandon(index);
            let panicked = RuntimeError::Thread(format!("panicked: {}", panic_text(&*payload)));
            let _ = ready.send(Err(not_set_up(index, &name, panicked)));
            return;
        }
    };
    drop(ready);

    let mut seen = 0;
    loop {
        let (count, woke) = mailbox.bell.wait_past(seen, spin);
        seen = count;
        match woke {
            Woke::Spinning => mailbox.spun.fetch_add(1, Ordering::Relaxed),
            Woke::Parked => mailbox.parked.fetch_add(1, Ordering::Relaxed),
        };
        let job = mailbox.job.lock().expect("job slot").take();
        // Inside a job of the devices: what this thread gives back of page-locked
        // memory waits for its end, and it locks none.
        let _inside = ares_gpu::gate::InStep::mark();
        match job {
            Some(Job::Step { meta, dispatched_ns }) => {
                let outcome =
                    panic::catch_unwind(AssertUnwindSafe(|| worker.run_step(&meta, dispatched_ns)));
                // What a failure is: its cause, and whether it is only that
                // another device failed first.
                let outcome = match outcome {
                    Ok(Ok(done)) => Ok(done),
                    Ok(Err(error)) => {
                        Err((error.to_string(), matches!(error, ModelError::Aborted)))
                    }
                    Err(payload) => {
                        Err((format!("panicked in a step: {}", panic_text(&*payload)), false))
                    }
                };
                // A step that failed leaves the other devices with threads
                // and kernels that wait for this one: they are told to give
                // up (the model's own waits first), and the error says if
                // that did not work.
                if outcome.is_err() {
                    let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                        worker.model.step_failed(&worker.stream);
                    }));
                }
                let released = outcome
                    .is_err()
                    .then(|| worker.links.abort_until_idle(&worker.stream, STOP_PATIENCE));
                {
                    let mut result = mailbox.result.lock().expect("result slot");
                    match outcome {
                        Ok((times, produced)) => {
                            result.error = None;
                            result.times = times;
                            result.has_picks = produced;
                            result.paused = worker.model.paused();
                            std::mem::swap(&mut result.picks, &mut worker.picks);
                            std::mem::swap(&mut result.logprobs, &mut worker.logprobs);
                            std::mem::swap(&mut result.scores, &mut worker.scores);
                            std::mem::swap(&mut result.drafts, &mut worker.drafts);
                            std::mem::swap(&mut result.draft_probs, &mut worker.draft_probs);
                            std::mem::swap(&mut result.draft_tree, &mut worker.draft_tree);
                            std::mem::swap(&mut result.inexact, &mut worker.inexact);
                            std::mem::swap(&mut result.faults, &mut worker.faults);
                            result.draft_ms = worker.draft_ms;
                        }
                        Err((cause, secondary)) => {
                            let note = match released {
                                Some(Err(e)) => format!(
                                    " (the kernels that wait for it could not be released: {e})"
                                ),
                                _ => String::new(),
                            };
                            result.error = Some(format!("{name}: {cause}{note}"));
                            result.secondary = secondary;
                        }
                    }
                }
                worker.finish();
            }
            Some(Job::Transfer(mut shares)) => {
                // A share that fails costs the cache that state; the stream
                // has passed every copy before the conductor reads a byte.
                let done = panic::catch_unwind(AssertUnwindSafe(|| {
                    let cx = TransferContext {
                        stream: &*worker.stream,
                        pages: worker.pages.as_ref().map_or(DevicePtr::NULL, |pages| pages.ptr()),
                    };
                    let mut done = Vec::with_capacity(shares.len());
                    for share in &mut shares {
                        let ok = worker.model.transfer(&cx, share).is_ok();
                        done.push(ok.then_some((share.len, share.tag)));
                    }
                    if worker.stream.synchronize().is_err() {
                        done.iter_mut().for_each(|share| *share = None);
                    }
                    done
                }));
                mailbox.result.lock().expect("result slot").transfers =
                    done.unwrap_or_else(|_| vec![None; shares.len()]);
                worker.finish();
            }
            Some(Job::Tower(mut job)) => {
                let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                    let begun = Instant::now();
                    worker.model.tower(&worker.stream, &mut job)?;
                    worker.stream.synchronize()?;
                    job.ms = begun.elapsed().as_secs_f64() * 1e3;
                    Ok::<_, ModelError>(())
                }));
                let outcome = match outcome {
                    Ok(Ok(())) => Ok(job),
                    Ok(Err(error)) => Err(format!("{name}: the image tower: {error}")),
                    Err(payload) => {
                        Err(format!("{name}: the image tower panicked: {}", panic_text(&*payload)))
                    }
                };
                mailbox.result.lock().expect("result slot").tower = Some(outcome);
                worker.finish();
            }
            Some(Job::Quit) => break,
            // A ring whose job was already taken (a quit racing a step).
            None => {}
        }
    }
    // Everything this thread enqueued must have run before its buffers go.
    let _ = worker.stream.synchronize();
}

impl<B: Backend> Worker<B> {
    /// The worker, and the bytes its device's ledger holds with everything open.
    fn new(init: Init<B>) -> Result<(Self, u64), RuntimeError> {
        let Init {
            index,
            model,
            device,
            stream,
            kernels,
            links,
            record,
            stage,
            shared,
            ram,
            config,
            max_rows,
            ..
        } = init;
        let devices = model.devices();
        // What the engine may take of the device: its free memory, less a
        // reserve or under a cap (`ares_cuda::vram`).
        let free = device.room()?;
        let mut ledger = Ledger::new(
            format!("{}{}", device.backend_name(), device.ordinal()),
            free.saturating_sub(config.vram_headroom),
        );
        let vocab = model.vocab();
        let record_len = record_bytes(&*model, config.max_slots, config.table_stride) as u64;
        let tables_len = u64::from(config.max_slots) * u64::from(config.table_stride) * 4;
        ledger.reserve("step record (device copy)", record_len)?;
        ledger.reserve("page tables", tables_len)?;
        let page_bytes = config.page_bytes.get(index).copied().unwrap_or(0);
        if page_bytes > 0 {
            ledger.reserve("state pages", page_bytes)?;
        }
        let part = B::open_part(
            &*model,
            DeviceContext {
                index,
                devices,
                device: &device,
                kernels: &kernels,
                stream: &stream,
                ledger: &mut ledger,
                max_rows,
                max_slots: config.max_slots,
                pages: config.pages,
                cells_per_page: config.cells_per_page,
                table_stride: config.table_stride,
                checkpoints: config.checkpoints,
                ram: &ram,
            },
        )
        .map_err(|e| match e {
            ModelError::Memory(e) => RuntimeError::Memory(e),
            other => RuntimeError::Model(other),
        })?;
        let logit_rows = model.logit_rows();
        let tensor = model.split() == Split::Tensor;
        if tensor && part.logits_per_row() == 0 {
            return Err(RuntimeError::Config(format!(
                "device {index} of a tensor split holds no slice of the vocabulary"
            )));
        }
        let sample_devices = if tensor { devices as u32 } else { 1 };
        let scratch_bytes = B::SamplerKernels::scratch_bytes(logit_rows);
        let exchange_bytes =
            u64::from(B::SamplerKernels::exchange_values(logit_rows, sample_devices)) * 4;
        let out_bytes = u64::from(logit_rows) * SamplePick::BYTES as u64;
        let logprob_bytes = u64::from(logit_rows) * LogprobOut::BYTES as u64;
        let score_bytes = score_values(logit_rows) as u64 * 4;
        // A part whose columns are a list of tokens needs the column of each.
        let columns = part.logit_tokens();
        let inverse_bytes = if columns == DevicePtr::NULL { 0 } else { u64::from(vocab) * 4 };
        ledger.reserve(
            "sampler",
            scratch_bytes
                + exchange_bytes
                + out_bytes
                + logprob_bytes
                + score_bytes
                + inverse_bytes,
        )?;
        let sampler = B::SamplerKernels::load(&device)?;
        let sample_scratch = B::DeviceBuffer::new(&device, scratch_bytes)?;
        // SAFETY: the buffer has the size the sampler asks for.
        unsafe { sampler.clear(&stream, sample_scratch.ptr(), logit_rows)? };
        let inverse = if columns == DevicePtr::NULL {
            None
        } else {
            let inverse = B::DeviceBuffer::new(&device, inverse_bytes)?;
            // SAFETY: the part's list holds a token per column and the table
            // a column per token.
            unsafe {
                sampler.invert(&stream, columns, part.logits_per_row(), inverse.ptr(), vocab)?
            };
            Some(inverse)
        };
        let worker = Self {
            index,
            devices,
            clock: shared.clock,
            shared,
            record_device: B::DeviceBuffer::new(&device, record_len)?,
            tables: B::DeviceBuffer::new(&device, tables_len.max(16))?,
            table_stride: config.table_stride,
            max_slots: config.max_slots,
            pages: (page_bytes > 0)
                .then(|| B::DeviceBuffer::new(&device, page_bytes))
                .transpose()?,
            bytes_per_page: page_bytes / u64::from(config.pages.max(1)),
            sampler,
            sample_scratch,
            sample_exchange: B::DeviceBuffer::new(&device, exchange_bytes)?,
            sample_out: B::DeviceBuffer::new(&device, out_bytes)?,
            logprob_out: B::DeviceBuffer::new(&device, logprob_bytes)?,
            score_out: B::DeviceBuffer::new(&device, score_bytes)?,
            inverse,
            vocab,
            sample_devices,
            sample_rank: if tensor { index as u32 } else { 0 },
            sample_rows: Vec::with_capacity(logit_rows as usize),
            back: B::PinnedBuffer::new(&device, read_back_bytes(logit_rows, max_rows))?,
            logit_rows,
            max_rows,
            start: B::Event::timed(&device)?,
            sample_start: B::Event::timed(&device)?,
            ends: [B::Event::timed(&device)?, B::Event::timed(&device)?],
            next_end: 0,
            have_previous: false,
            picks: Vec::with_capacity(max_rows as usize),
            logprobs: Vec::with_capacity(logit_rows as usize),
            scores: Vec::new(),
            drafts: Vec::with_capacity(max_rows as usize),
            draft_probs: Vec::with_capacity(max_rows as usize),
            draft_tree: Vec::with_capacity(max_rows as usize),
            draft_ms: 0.0,
            inexact: Vec::with_capacity(max_rows as usize),
            faults: Vec::new(),
            profile: config
                .profile
                .clone()
                .map(|log| StepProfile::new(log, device_text::<B>(&device))),
            device,
            stream,
            kernels,
            links,
            model: part,
            record,
            stage,
        };
        // Page tables are never cleared in normal operation (a table decides
        // what is valid), but a defined start makes a bug show as a wrong
        // page and not as garbage.
        // SAFETY: the buffer is `tables_len` bytes on the stream's device.
        unsafe { worker.stream.fill(worker.tables.ptr(), 0, tables_len as usize)? };
        worker.stream.synchronize()?;
        Ok((worker, ledger.reserved()))
    }

    /// Where the probabilities start in the read-back buffer: after the picks
    /// and the model's own drafts.
    fn logprobs_at(&self) -> usize {
        self.logit_rows as usize * SamplePick::BYTES + self.max_rows as usize * 4
    }

    /// Where the scores start in the read-back buffer: after the
    /// probabilities.
    fn scores_at(&self) -> usize {
        self.logprobs_at() + self.logit_rows as usize * LogprobOut::BYTES
    }

    /// Tells the conductor this device has finished the step; the last one to
    /// finish wakes it.
    fn finish(&self) {
        if self.shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.done.ring();
        }
    }

    /// Runs one step on this device. Returns what was measured and whether
    /// this device brought picks back.
    fn run_step(
        &mut self,
        meta: &StepMeta,
        dispatched_ns: u64,
    ) -> Result<(DeviceTimes, bool), ModelError> {
        let mut times = DeviceTimes::default();
        let begun = Instant::now();
        if self.profile.is_some() {
            // From the first step on, so that a line does not hold what the load asked for.
            B::count_driver_calls();
        }
        times.wake_ns = self.clock.now_ns().saturating_sub(dispatched_ns);

        // SAFETY: the conductor wrote `meta.record_bytes` bytes of the record
        // before it handed over this step and does not touch the buffer until
        // every device thread has finished it.
        let bytes = unsafe { std::slice::from_raw_parts(self.record.ptr, meta.record_bytes) };
        let view = RecordView::new(bytes)
            .map_err(|e| ModelError::Invalid(format!("the step record is damaged: {e}")))?;

        // The upload: the record, then the changes to the page tables.
        let stream = &*self.stream;
        self.start.record(stream)?;
        // SAFETY: `bytes` is page-locked memory that stays unchanged until the
        // step has finished; the destination holds `record_bytes` bytes.
        unsafe { stream.copy_from_host(self.record_device.ptr(), bytes.as_ptr(), bytes.len())? };
        let entries_at = view.entries_offset_words() as u64;
        for (update, entries) in view.table_updates() {
            if update.slot >= self.max_slots || update.first + update.count > self.table_stride {
                return Err(ModelError::Invalid(format!(
                    "page-table update {update:?} is outside {} slots of {} entries",
                    self.max_slots, self.table_stride
                )));
            }
            let to = self.tables.ptr().offset(
                (u64::from(update.slot) * u64::from(self.table_stride) + u64::from(update.first))
                    * 4,
            );
            let from = self.record_device.ptr().offset((entries_at + u64::from(entries.start)) * 4);
            // SAFETY: both ranges are inside their buffers (checked above and
            // by the record's layout) and do not overlap.
            unsafe { stream.copy(to, from, update.count as usize * 4)? };
        }
        times.upload_ns = begun.elapsed().as_nanos() as u64;

        // The model's kernels for the whole step.
        let enqueue_begun = Instant::now();
        let logits = self.model.enqueue(&StepContext {
            index: self.index,
            devices: self.devices,
            device: &self.device,
            kernels: &self.kernels,
            stream,
            record: view,
            record_on_device: self.record_device.ptr(),
            tables: self.tables.ptr(),
            table_stride: self.table_stride,
            pages: self.pages.as_ref().map_or(DevicePtr::NULL, |pages| pages.ptr()),
            bytes_per_page: self.bytes_per_page,
            links: &self.links,
            image_stage: if self.stage.len > 0 {
                self.stage.ptr.cast::<f32>().cast_const()
            } else {
                std::ptr::null()
            },
            asks: &self.shared.asks,
            share: &self.shared.share,
        })?;

        // The picks of the rows whose logits are wanted, made on the device,
        // and their read-back with the tokens the model drafted itself.
        let picked = view.picked_rows();
        if picked > self.logit_rows {
            return Err(ModelError::Invalid(format!(
                "the step wants the logits of {picked} rows; the model gives at most {}",
                self.logit_rows
            )));
        }
        let produced = logits.is_some() && picked > 0;
        let mut wants_logprobs = false;
        let scores = view.scores();
        if scores as usize > score_values(picked) {
            return Err(ModelError::Invalid(format!(
                "the step names {scores} scores for {picked} wanted rows; a row has at most {}",
                record::SCORES_PER_ROW
            )));
        }
        let scored = produced && scores > 0;
        if let (Some(logits), true) = (logits, picked > 0) {
            self.sample_rows.clear();
            self.sample_rows.extend((0..picked).map(|i| view.sampler(i)));
            let plan = B::SamplePlan::of(&self.sample_rows);
            wants_logprobs = plan.logprobs();
            let tokens = self.model.logit_tokens();
            let record = self.record_device.ptr();
            let (masks, mask_words) = view.masks();
            let batch = SampleBatch {
                logits: logits.ptr,
                stride: logits.stride,
                n_rows: picked,
                capacity: self.logit_rows,
                n_local: logits.stride,
                tokens,
                first: if tokens == DevicePtr::NULL { logits.first_token } else { 0 },
                inverse: self.inverse.as_ref().map_or(DevicePtr::NULL, |inverse| inverse.ptr()),
                vocab: self.vocab,
                params: record.offset(view.samplers_offset()),
                entries: if view.corrections() > 0 {
                    record.offset(view.corrections_offset())
                } else {
                    DevicePtr::NULL
                },
                masks: if masks > 0 { record.offset(view.masks_offset()) } else { DevicePtr::NULL },
                mask_words,
                out: self.sample_out.ptr(),
                logprobs: self.logprob_out.ptr(),
                scratch: self.sample_scratch.ptr(),
                exchange: self.sample_exchange.ptr(),
                devices: self.sample_devices,
                rank: self.sample_rank,
            };
            let (links, rank) = (&self.links, self.index);
            self.sample_start.record(stream)?;
            if scored {
                // SAFETY: the record on the device holds `scores` pairs at the
                // offset (its layout), every row below `picked` (the
                // conductor's); `score_out` holds a value per score (checked
                // above); the logits are the model's rows, unchanged until the
                // sampler below.
                unsafe {
                    self.sampler.scores(
                        stream,
                        &batch,
                        record.offset(view.scores_offset() as u64),
                        scores,
                        self.score_out.ptr(),
                    )?;
                    stream.copy_to_host(
                        self.back.as_mut_ptr().add(self.scores_at()),
                        self.score_out.ptr(),
                        scores as usize * 4,
                    )?;
                }
            }
            // SAFETY: the model left a row of `stride` logits per wanted row
            // (and a token per column when it has a list); the record on the
            // device holds a sampler row per wanted row, and the corrections
            // and masks they name; the sampler's buffers were sized for
            // `logit_rows` rows.
            unsafe {
                self.sampler.sample(stream, &batch, plan, |ptr, n| links.sum(rank, ptr, n))?;
                stream.copy_to_host(
                    self.back.as_mut_ptr(),
                    self.sample_out.ptr(),
                    picked as usize * SamplePick::BYTES,
                )?;
                if wants_logprobs {
                    stream.copy_to_host(
                        self.back.as_mut_ptr().add(self.logprobs_at()),
                        self.logprob_out.ptr(),
                        picked as usize * LogprobOut::BYTES,
                    )?;
                }
            }
        }
        let own = self.model.model_drafts().filter(|own| own.tokens > 0);
        if let Some(own) = own {
            if own.tokens > self.max_rows {
                return Err(ModelError::Invalid(format!(
                    "the model drafted {} tokens in a step of at most {} rows",
                    own.tokens, self.max_rows
                )));
            }
            // SAFETY: the model left `tokens` u32 there; the read-back buffer
            // holds a draft per row of a step after the picks.
            unsafe {
                stream.copy_to_host(
                    self.back.as_mut_ptr().add(self.logit_rows as usize * SamplePick::BYTES),
                    own.ptr,
                    own.tokens as usize * 4,
                )?;
            }
        }
        let end = &self.ends[self.next_end];
        end.record(stream)?;
        times.enqueue_ns = enqueue_begun.elapsed().as_nanos() as u64;

        // The one wait of the step.
        let wait_begun = Instant::now();
        self.model.wait_sharing(end, &self.shared.share)?;
        times.readback_ns = wait_begun.elapsed().as_nanos() as u64;

        if let Some(profile) = &mut self.profile {
            let work = stream.take_profile()?;
            let step = StepTimes {
                start: begun,
                after_idle: meta.after_idle,
                rows: view.rows(),
                upload_ns: times.upload_ns,
                enqueue_ns: times.enqueue_ns,
                wait_ns: times.readback_ns,
                conductor_ns: meta.conductor_ns,
            };
            profile.add(&step, work, |steps| {
                // The calls are the process's, so the first device says them.
                let calls = (self.index == 0).then(|| B::driver_calls(steps)).flatten();
                let notes = [self.model.profile_note(steps), calls];
                let notes: Vec<String> = notes.into_iter().flatten().collect();
                (!notes.is_empty()).then(|| notes.join("; "))
            });
        }
        times.device_ns = (f64::from(end.elapsed_ms_since(&self.start)?) * 1e6) as u64;
        if self.have_previous && !meta.after_idle {
            let previous = &self.ends[1 - self.next_end];
            times.gap_ns =
                self.start.elapsed_ms_since(previous).ok().map(|ms| (f64::from(ms) * 1e6) as u64);
        }
        self.have_previous = true;
        self.next_end = 1 - self.next_end;

        // What came back. The time of the picks is the sampler's on the
        // device (to the end of the step: its read-back follows it) and the
        // host's to read them.
        let sampler_ns = if produced {
            (f64::from(end.elapsed_ms_since(&self.sample_start)?) * 1e6) as u64
        } else {
            0
        };
        let pick_begun = Instant::now();
        self.picks.clear();
        self.logprobs.clear();
        self.scores.clear();
        self.drafts.clear();
        self.draft_tree.clear();
        if scored {
            let at = self.scores_at();
            let bytes = &self.back[at..at + scores as usize * 4];
            self.scores.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        }
        if produced {
            for row in 0..picked as usize {
                let pick = SamplePick::from_bytes(&self.back[row * SamplePick::BYTES..]);
                // A logit that is not finite means a sum or a kernel went
                // wrong, and is an error rather than a pick.
                if pick.status != 0 || pick.token == u32::MAX {
                    return Err(ModelError::Invalid(format!(
                        "row {row}: the sampler reported status {:#x} (1: a logit that is not \
                         finite, 2: no token to pick)",
                        pick.status
                    )));
                }
                self.picks.push(Pick { token: pick.token, logit: pick.value, aux: pick.aux });
                if wants_logprobs {
                    let at = self.logprobs_at() + row * LogprobOut::BYTES;
                    self.logprobs.push(LogprobOut::from_bytes(&self.back[at..]));
                }
            }
        }
        if let Some(own) = own {
            let at = self.logit_rows as usize * SamplePick::BYTES;
            let bytes = &self.back[at..at + own.tokens as usize * 4];
            self.drafts.extend(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)));
        }
        // What the drafter says of its drafts: a link it did not make is no
        // draft, whatever the device holds in its place.
        self.draft_probs.clear();
        self.model.model_draft_probs(&mut self.draft_probs);
        self.draft_tree.clear();
        self.model.model_draft_tree(&mut self.draft_tree);
        if self.draft_probs.len() == self.drafts.len() {
            for (draft, p) in self.drafts.iter_mut().zip(&self.draft_probs) {
                if p.is_nan() {
                    *draft = u32::MAX;
                }
            }
        } else {
            self.draft_probs.clear();
        }
        if produced {
            self.model.picked(&self.picks);
        }
        self.draft_ms = self.model.model_draft_ms();
        self.inexact.clear();
        self.model.rows_not_exact(&mut self.inexact);
        self.faults.clear();
        self.model.sequence_faults(&mut self.faults);
        times.pick_ns = sampler_ns + pick_begun.elapsed().as_nanos() as u64;
        times.graphs = self.model.graph_counts();
        times.finished_at_ns = self.clock.now_ns();
        Ok((times, produced))
    }
}

#[cfg(test)]
mod tests {
    use crate::{SyntheticConfig, SyntheticModel};

    use super::*;

    fn model(prefix_cache: Option<u64>) -> SyntheticModel {
        let mut config = SyntheticConfig::small(Split::Single, 1);
        config.prefix_cache = prefix_cache;
        SyntheticModel::new(config).unwrap()
    }

    #[test]
    fn the_devices_get_as_many_places_as_the_conductor_counts_and_room_in_the_ram_limit() {
        let config = RuntimeConfig { cache_ram: 10_250, ..RuntimeConfig::default() };
        let cached = model(Some(1000));
        let gpu = GpuConfig::new(&config, &cached);
        // Ten whole checkpoints fit the budget; the conductor counts the same.
        assert_eq!(gpu.checkpoints, 10);
        assert_eq!(gpu.checkpoints, Cache::places(&cached.prefix_cache().unwrap(), &config));
        let needed = required_ram(&cached, config.max_slots, config.cells_per_page);
        assert!(needed > 0);
        assert_eq!(gpu.ram_limit, needed + 10_250, "what the executor needs and the cache's");

        // A model without a cache, or a budget of none, has no places.
        assert_eq!(GpuConfig::new(&config, &model(None)).checkpoints, 0);
        let none = RuntimeConfig { cache_ram: 0, ..config };
        let gpu = GpuConfig::new(&none, &cached);
        assert_eq!((gpu.checkpoints, gpu.ram_limit), (0, needed));
    }

    #[test]
    fn a_start_failure_names_the_device_and_keeps_a_lack_of_room() {
        let room =
            not_set_up(1, "dev", RuntimeError::Model(ModelError::NoRoom("the full card".into())));
        assert!(matches!(room, RuntimeError::NoRoom { device: 1, .. }), "{room:?}");
        assert!(
            room.to_string().contains("device 1: dev: could not be set up: model: the full card"),
            "{room}"
        );
        let failed = not_set_up(0, "dev", RuntimeError::Thread("stopped".into()));
        assert!(matches!(failed, RuntimeError::Device { device: 0, .. }), "{failed:?}");
        assert!(
            failed.to_string().contains("device 0: dev: could not be set up: stopped"),
            "{failed}"
        );
    }

    #[test]
    fn stopping_handles_joins_already_started_device_threads() {
        let mailbox = Arc::new(Mailbox {
            bell: Bell::new(),
            job: Mutex::new(None),
            result: Mutex::new(DeviceResult::default()),
            spun: AtomicU64::new(0),
            parked: AtomicU64::new(0),
        });
        let worker_mailbox = mailbox.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let thread = thread::spawn(move || {
            worker_mailbox.bell.bind();
            let mut seen = 0;
            loop {
                let (count, _) = worker_mailbox.bell.wait_past(seen, Duration::from_millis(1));
                seen = count;
                let job = worker_mailbox.job.lock().expect("job slot").take();
                if matches!(job, Some(Job::Quit)) {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(10));
            done_tx.send(()).unwrap();
        });
        let mut handles = vec![Handle { mailbox, thread: Some(thread) }];
        stop_handles(&mut handles);
        assert!(handles[0].thread.is_none());
        assert!(done_rx.try_recv().is_ok(), "the stopped thread finished and was joined");
    }
}
