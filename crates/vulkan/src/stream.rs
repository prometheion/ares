//! Streams and events: how work is ordered on a device.
//!
//! A stream is a queue of work that the device runs in order, as in the CUDA
//! layer: enqueuing returns at once, and `synchronize` waits for everything
//! enqueued so far.
//!
//! # How commands are recorded and submitted
//!
//! Vulkan makes the host build command buffers and hand them to a queue; a
//! submission costs tens of microseconds, a recorded dispatch about one. A
//! step of the engine is thousands of small kernels, so submitting each would
//! cost more than running it. A stream therefore **records** every operation
//! into an open command buffer and **submits** the buffer in batches:
//!
//! - after [`DEFAULT_BATCH`] commands (or the count given to
//!   [`Stream::with_batch`]), so the device starts working on the first part of
//!   a long step while the host is still recording the rest; and sooner at the
//!   start of a run of work: a batch opened after a submission the host asked
//!   for (a flush, an event, a wait: the end of a step), while the device has
//!   finished everything the stream submitted, is submitted after
//!   [`FIRST_BATCH`] commands, and each batch after it after twice as many as
//!   the one before, up to the stream's size, whether or not the device keeps
//!   up. At the start of a step the device then waits for the host to record
//!   16 commands, not 256 (#134), for four submissions more a step (16, 32, 64
//!   and 128 commands where one batch of 256 was) on a device without timestamps, and
//!   a few more where the clock below holds a run's first batches small;
//! - sooner where the device is slow: each batch takes the device's time of its commands with
//!   two timestamps (its start, once all earlier work has finished, and its end), and the next
//!   batch holds no more commands than run in [`SUBMISSION_BUDGET`] at the cost per command
//!   measured last (which rises at once and falls slowly), and while no batch of the run of
//!   work under way has been measured (its cost may be anything: a prompt step after decode
//!   steps), a batch holds at most [`FIRST_BATCH`] commands. A driver ends a submission that runs
//!   too long and loses its work (i915 after 20 s, Windows' TDR after 2 s, amdgpu's job
//!   timeout): on the Arrow Lake iGPU every prompt step of 16 rows or more of the 27B ran
//!   past i915's 20 s in batches of 256 commands and gave garbage (#255). A fast device's
//!   batches grow as above once the first of a run is measured; a single command that alone
//!   outlasts the timeout is not split, and a run that never leaves the device idle and turns
//!   heavy halfway is held to the new cost only from the batches opened after its first heavy
//!   batch was measured;
//! - when [`flush`](Stream::flush), [`synchronize`](Stream::synchronize),
//!   [`is_idle`](Stream::is_idle), [`Event::record`] or
//!   [`wait_event`](Stream::wait_event) is called, or the stream is dropped.
//!
//! So a launch has no effect on the device until the batch it is in is
//! submitted. Code that enqueues work and then waits on something other than
//! the stream (a flag in mapped memory, another thread) must call `flush`
//! first.
//!
//! Each batch signals the stream's own timeline semaphore with the number of
//! batches submitted so far. That one counter answers everything: whether the
//! stream is idle, whether an event has happened, which command buffers are
//! finished and can be recorded into again (a stream keeps recycling its
//! command buffers and holds at most [`MAX_IN_FLIGHT`] unfinished ones, waiting
//! for the oldest beyond that, so a host that runs far ahead of the device is
//! slowed down instead of allocating without bound).
//!
//! **Order inside a stream.** Vulkan runs commands in no particular order
//! unless told otherwise, and addresses given to kernels are plain numbers, so
//! the stream cannot know which commands depend on which. It puts a global
//! memory barrier before every command: each one sees all the effects of every
//! earlier command of the stream and of everything submitted before it. That
//! is exactly what a CUDA stream guarantees for kernels. The barrier is one
//! recorded command and costs the dispatch no extra submission.
//!
//! The barrier names as its source only the stages and the writes of the
//! commands since the last barrier (kernels', copies' or both), and every stage
//! and access as its destination; the first command of a batch, which follows
//! other batches and other streams, names both kinds of source. That is enough:
//! the barrier after a command makes its writes visible to every later command,
//! and the chain of barriers orders every command after all earlier ones. It
//! asks a driver for no more than the work needs, which matters where the
//! driver acts on the source: AMD's RADV on a queue that can draw turns a source
//! of copies into a flush of the colour and depth caches through an end-of-pipe
//! event (Mesa, `radv_src_access_flush`). The engine opens a family that
//! computes and does not draw where the device has one, and on RADV's compute
//! queue those flushes are dropped from every barrier anyway
//! (`ac_get_reduced_barrier_flags`): there the narrower source emits the same
//! packets as a full one, a wait for the compute work and a write-back and
//! invalidation of L2. It changes what RADV does only on a device whose only
//! family that computes also draws. Other drivers are not checked (#134).
//!
//! A caller that knows a command does not depend on the ones before it since the
//! last barrier (the products of one input into separate outputs) says so with
//! [`Stream::next_independent`]: the command then gets no barrier and runs
//! beside them. Every barrier on RADV waits for the device to drain and writes
//! back and invalidates its L2 cache, and a product of a few output rows leaves
//! most of the device idle, so such products are cheaper side by side.
//!
//! # Queues, and the order between streams
//!
//! A device has a compute queue, which runs every kernel, and where the loader reports one, a
//! copy queue beside it (see [`Device`] and [`DeviceInfo::transfer_queue`](crate::DeviceInfo)). A
//! stream is on one of them: [`Stream::new`] on the compute queue, [`Stream::on_transfer_queue`]
//! on the copy queue, whose streams copy and fill and run no kernel (a launch on one is refused).
//!
//! **On one queue** streams are separate recording and waiting contexts, not concurrent
//! execution: batches run in the order they are submitted, and the barriers also order a stream's
//! commands after earlier batches of other streams of the queue. Nothing about the compute
//! queue's streams changed when the copy queue came (#439).
//!
//! **Between the queues** a stream follows what a CUDA stream does with another stream's work:
//! nothing is ordered unless the caller orders it, with an [`Event`] (a timeline semaphore) or a
//! wait of the host. The barrier before every command orders only against the stream's own queue.
//! The three orders:
//!
//! 1. **Read after write.** What a kernel reads, a copy stream wrote before an event, and the
//!    kernel's stream waits for the event ([`Stream::wait_event`]) before it reads.
//! 2. **Write after read.** A copy into memory a kernel still reads waits for an event that was
//!    recorded after that kernel (a "consumed" event). Without the wait the copy runs beside the
//!    kernel on its own queue and overtakes it: llama.cpp's transfer queue has this race
//!    (#34002), and `a_copy_stream_overwrites_what_kernels_read_only_after_they_have_read_it`
//!    shows it on both cards, 40 rounds of 40 without the wait.
//! 3. **Write after write.** Two streams that write one range are ordered by an event of the
//!    first, also two on the copy queue (they share it, but a caller does not rely on that).
//!
//! The events work in both directions and between streams of either queue. The queues' streams
//! flush what they have recorded when an event is recorded, so what waits for it is on its way.
//! A wait of the host is as good as an event: a caller that returns from [`Stream::synchronize`]
//! or [`Event::synchronize`] has seen the work finished, and what it enqueues next, on either
//! queue, comes after it.
//!
//! So only callers that already order their copies by events both ways open a copy stream
//! (the expert store's, the image tower's): they are correct on CUDA's concurrent streams. Buffers
//! are shared by both queues' families (`SHARING_MODE_CONCURRENT`), so no ownership is handed over
//! between them. A copy stream's barriers and the barrier that makes its writes visible to the host
//! name the copy stage and copy accesses alone: a compute stage in a barrier on a queue that
//! cannot compute is an error. Its timestamps, where its family writes them, are its own: a time
//! is not read between events of two queues ([`Event::elapsed_ms_since`]).
//!
//! # Events
//!
//! An [`Event`] marks a point in a stream; another stream **of the same
//! device** can wait for it. Vulkan has no event that spans two logical devices,
//! so unlike the CUDA layer's, a Vulkan event cannot order work between GPUs.
//! What does is a timeline semaphore shared between the devices
//! ([`SharedTimeline`](crate::SharedTimeline)), or a flag in memory that both
//! devices see, which a kernel polls (the [`mesh`](crate::Mesh) uses both).
//! Recording an event submits the stream's batch, so that whatever waits for
//! the event can be sure the work it names is on its way.
//!
//! # Streams that wait for each other across devices
//!
//! A batch that waits on another device has to be able to start: the other
//! device's work it waits for must have been submitted. Streams of one device
//! are flushed together when it is synchronised, but a stream on the other
//! device is not, so a mesh **links** the streams it orders. Waiting for one
//! of them ([`Stream::synchronize`], [`Stream::is_idle`]) first submits what the
//! linked streams have recorded, and a mesh flushes the other streams when one
//! of them submitted on its own, so a device never waits for a batch the host
//! has not sent yet.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;

use crate::device::{Counts, Device, QueueFacts, Role, lock};
use crate::error::{Check, CheckLost, Error, Result};
use crate::memory::{DevicePtr, StagingBuffer};
use crate::module::{Args, Function};
use crate::profile::{self, Label, Stamp, WorkProfile};
use crate::transfer::{WORK_STAGES, full_barrier};

/// Commands a stream records before it submits the batch on its own.
pub const DEFAULT_BATCH: u32 = 256;

/// Commands of the first batch of a run of work: after a submission the host asked for, on a
/// device that has finished the stream's work (the module's documentation).
pub const FIRST_BATCH: u32 = 16;

/// Submitted batches of a stream that may be unfinished at once.
pub const MAX_IN_FLIGHT: usize = 32;

/// The device time a batch of a stream is held to, by its commands' measured cost (the module's
/// documentation): a quarter of the shortest timeout of a submission among the drivers Ares
/// runs under (Windows' TDR, 2 s), so that a slow device never loses a step's work to it.
pub const SUBMISSION_BUDGET: std::time::Duration = std::time::Duration::from_millis(500);

/// The most commands of a batch whose commands cost `command_ns` each, so that it runs within
/// `budget_ns`: at least one, at most `batch`; `batch` while nothing is measured.
fn time_limit(command_ns: f64, budget_ns: u64, batch: u32) -> u32 {
    if command_ns <= 0.0 || !command_ns.is_finite() {
        return batch;
    }
    ((budget_ns as f64 / command_ns).floor().min(f64::from(batch)) as u32).max(1)
}

/// The cost per command after a batch measured `sample`: at once when it is more than the cost
/// so far, else a quarter of the way down, so that a light batch after heavy ones does not open
/// the way for a heavy batch of the stream's full size.
fn next_cost(previous: f64, sample: f64) -> f64 {
    if sample >= previous { sample } else { previous + (sample - previous) / 4.0 }
}

/// The device's clock of a stream's batches ([`SUBMISSION_BUDGET`]).
struct Clock {
    /// Two timestamps per command buffer: the start of its batch and its end.
    pools: HashMap<vk::CommandBuffer, vk::QueryPool>,
    /// Submitted batches whose times are not read yet: the timeline value that marks each
    /// done, its buffer and its commands.
    pending: VecDeque<(u64, vk::CommandBuffer, u32)>,
    /// Nanoseconds a command of the stream took, as measured last ([`next_cost`]).
    command_ns: f64,
    /// The rule for the run of work under way ([`Run`]).
    run: Run,
}

/// What a stream knows of the cost of the run of work under way. The cost per command it
/// measured is that of earlier work, and the host records a run far ahead of the device, so
/// every batch of a run would be sized before the first of them has been measured: a prompt
/// step after a reply's light decode steps went out in batches of 256 at the decode's cost and
/// ran past i915's timeout (review 1 of #255). So until a batch of the run has been measured,
/// its batches hold at most [`FIRST_BATCH`] commands; then the measured cost holds them to the
/// budget ([`time_limit`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    /// The timeline value of the last batch before the run: a batch after it is of the run.
    after: u64,
    /// Whether a batch of the run has been measured.
    measured: bool,
}

impl Run {
    /// A run that starts after the batch of timeline value `after`: nothing of it measured.
    fn after(after: u64) -> Self {
        Self { after, measured: false }
    }

    /// The batch of timeline value `value` has been measured.
    fn measured(&mut self, value: u64) {
        self.measured |= value > self.after;
    }

    /// The most commands of the next batch, whose limit by its growth is `limit`, at the cost
    /// per command `command_ns`: at most [`FIRST_BATCH`] while nothing of the run is measured,
    /// and at most what runs within `budget_ns` ([`time_limit`]).
    fn limit(self, limit: u32, command_ns: f64, budget_ns: u64, batch: u32) -> u32 {
        let limit = if self.measured { limit } else { limit.min(FIRST_BATCH) };
        limit.min(time_limit(command_ns, budget_ns, batch))
    }
}

/// The levers of a step that [`turn_off_step_levers`] has turned off, for the streams made
/// after it: bits of [`NARROW_BARRIERS`], [`GROWING_BATCHES`] and [`INDEPENDENT`].
static LEVERS_OFF: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Barriers whose source is the work since the last one; off: every barrier names every source.
const NARROW_BARRIERS: u8 = 1;
/// Batches of [`FIRST_BATCH`] and growing at the start of a run; off: every batch is the
/// stream's size, once the device's time of a batch of the run is measured ([`Run`], which
/// holds either way).
const GROWING_BATCHES: u8 = 2;
/// [`Stream::next_independent`]; off: it does nothing.
const INDEPENDENT: u8 = 4;

/// The levers named in `text`, a list separated by commas: `barriers`, `batches`,
/// `independent`, or `all` for the three.
fn parse_levers(text: &str) -> Result<u8> {
    let mut off = 0;
    for name in text.split(',').map(str::trim).filter(|name| !name.is_empty()) {
        off |= match name {
            "barriers" => NARROW_BARRIERS,
            "batches" => GROWING_BATCHES,
            "independent" => INDEPENDENT,
            "all" => NARROW_BARRIERS | GROWING_BATCHES | INDEPENDENT,
            other => {
                return Err(Error::invalid(
                    "turn_off_step_levers",
                    format!(
                        "{other} is no lever of a step (barriers, batches, independent or all)"
                    ),
                ));
            }
        };
    }
    if off == 0 {
        return Err(Error::invalid("turn_off_step_levers", "no lever named"));
    }
    Ok(off)
}

/// A switch for tests (#134): the streams made after this call record a step as main did
/// before #134 in the levers named in `levers` (separated by commas): `barriers`, every
/// barrier names every source; `batches`, every batch is the stream's size;
/// `independent`, [`Stream::next_independent`] does nothing; `all`, the three. So a tester
/// can time each lever against main's behaviour with one build. The streams' results are the
/// same either way.
pub fn turn_off_step_levers(levers: &str) -> Result<()> {
    let off = parse_levers(levers)?;
    LEVERS_OFF.store(off, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The commands after which the next batch is submitted, after a batch whose limit was
/// `previous`: [`FIRST_BATCH`] where the last submission was not one of a full batch (the host
/// asked for it: the end of a step) and the device has finished all of the stream's work
/// (`idle`), else twice `previous`; at most `batch`. With `growing` off, `batch`.
fn next_limit(previous: u32, batch: u32, filled: bool, idle: bool, growing: bool) -> u32 {
    if !growing {
        batch
    } else if !filled && idle {
        FIRST_BATCH.min(batch)
    } else {
        previous.saturating_mul(2).min(batch)
    }
}

struct State {
    /// The command buffer being recorded, if any.
    open: Option<vk::CommandBuffer>,
    /// Commands in the open buffer.
    commands: u32,
    /// The commands after which the open buffer is submitted ([`next_limit`]).
    limit: u32,
    /// Whether the last submission was of a batch that reached its limit.
    filled: bool,
    /// The pipeline bound in the open buffer, to skip rebinding it.
    bound: vk::Pipeline,
    /// Command buffers whose batches have finished.
    free: Vec<vk::CommandBuffer>,
    /// Submitted command buffers and the timeline value that marks each done.
    in_flight: VecDeque<(vk::CommandBuffer, u64)>,
    /// The value of the last submission; the timeline reaches it when
    /// everything submitted has finished.
    submitted: u64,
    /// What the next submission waits for. The streams of events are held so
    /// that their semaphores stay alive until the wait has been submitted.
    waits: Vec<Pending>,
    /// Shared timeline values the next submission sets, after the work before it.
    signals: Vec<(vk::Semaphore, u64)>,
    /// Streams on other devices that this one waits for or is waited for by.
    linked: Vec<Weak<StreamInner>>,
    /// The timestamps of every command, on a device whose streams are profiled.
    profile: Option<Profiling>,
    /// The device time of every batch, where the queue writes timestamps.
    clock: Option<Clock>,
    /// What the commands of the open buffer since its last barrier were, for the barrier
    /// before the next.
    since: Since,
    /// The next command does not depend on the commands since the last barrier
    /// ([`Stream::next_independent`]).
    independent: bool,
}

/// What a command does, for the barrier that orders the next one behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// A kernel: it reads and writes in the compute stage.
    Kernel,
    /// A copy or a fill.
    Transfer,
    /// A timestamp: it touches no buffer, and the barrier after it covers what came before it.
    Mark,
}

/// The kinds of the commands of the open buffer since its last barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Since {
    /// False at the start of a buffer, after other batches of any kind.
    known: bool,
    kernels: bool,
    transfers: bool,
}

impl Since {
    /// Adds a command of `work` to the commands since the last barrier.
    fn add(&mut self, work: Work) {
        match work {
            Work::Kernel => self.kernels = true,
            Work::Transfer => self.transfers = true,
            Work::Mark => {}
        }
    }

    /// The source of the barrier after these commands: the stages and writes of their kinds,
    /// or every kind at the start of a buffer or without `narrow`. On the copy queue, which
    /// runs one kind of command, always the queue's own ([`QueueFacts::barrier`]).
    fn barrier(
        self,
        narrow: bool,
        queue: &QueueFacts,
    ) -> (vk::PipelineStageFlags, vk::MemoryBarrier<'static>) {
        if queue.role == Role::Transfer {
            return queue.barrier();
        }
        if !self.known || !narrow {
            return (WORK_STAGES, full_barrier());
        }
        let mut stages = vk::PipelineStageFlags::empty();
        let mut access = vk::AccessFlags::empty();
        // Only timestamps since the last barrier: it covers what came before them; a
        // barrier needs a stage all the same.
        if self.kernels || !self.transfers {
            stages |= vk::PipelineStageFlags::COMPUTE_SHADER;
            access |= vk::AccessFlags::SHADER_WRITE;
        }
        if self.transfers {
            stages |= vk::PipelineStageFlags::TRANSFER;
            access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        (stages, full_barrier().src_access_mask(access))
    }
}

/// The most timestamps of one batch after its barriers; the commands after them in a batch of
/// more count under the last one.
const MOST_TIMED: u32 = 1024;

/// What a profiled stream keeps ([`crate::profile`]).
struct Profiling {
    /// A pool of a timestamp per barrier and one for the end, for each command buffer.
    pools: HashMap<vk::CommandBuffer, vk::QueryPool>,
    /// The timestamps written in the open buffer, after its barriers.
    stamps: Vec<Stamp>,
    /// Submitted buffers whose timestamps are not read yet, with the timeline value that marks
    /// each done.
    pending: VecDeque<(u64, vk::CommandBuffer, Vec<Stamp>)>,
    /// What the batches read since the last take measured.
    read: WorkProfile,
    /// The tick at which the last measured batch ended.
    end: Option<u64>,
    /// Whether the next batch read is the first since a take.
    first_of_take: bool,
    /// The device's counts of submissions and waits at the last take.
    seen: Counts,
}

/// One thing a submission waits for.
enum Pending {
    /// A point in a stream of this device.
    Stream(Arc<StreamInner>, u64),
    /// A value of a timeline semaphore shared with another device (kept alive
    /// by the [`SharedTimeline`](crate::SharedTimeline) that owns it).
    Shared(vk::Semaphore, u64),
}

pub(crate) struct StreamInner {
    device: Device,
    /// The queue the stream's batches go to, and what the queue's work is
    /// ([`Stream::on_transfer_queue`]).
    queue: QueueFacts,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    batch: u32,
    /// The barriers of a batch that get timestamps, on a profiled stream.
    timed: u32,
    /// The levers of a step turned off for this stream ([`turn_off_step_levers`]).
    off: u8,
    /// The device time a batch is held to ([`SUBMISSION_BUDGET`]), in nanoseconds.
    budget_ns: u64,
    state: Mutex<State>,
}

impl std::fmt::Debug for StreamInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stream(on {:?})", self.device)
    }
}

impl StreamInner {
    /// For a stream on the copy queue that has submitted work: the timeline that work signals and
    /// the value of its last submission. What the synchronous copies of
    /// [`DeviceBuffer::write`](crate::DeviceBuffer::write) and `read` wait for, so that they come
    /// after the copies this stream was given (see [`Device::copy_queue_work`]).
    pub(crate) fn copy_queue_work(&self) -> Option<(vk::Semaphore, u64)> {
        if self.queue.role != Role::Transfer {
            return None;
        }
        let submitted = lock(&self.state).submitted;
        (submitted > 0).then_some((self.timeline, submitted))
    }

    fn create(
        device: &Device,
        role: Role,
        batch: u32,
        budget: std::time::Duration,
    ) -> Result<Self> {
        let raw = device.raw();
        let queue = device.queue(role)?.facts;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue.family);
        // SAFETY: the device is alive and the family was opened with it.
        let pool =
            unsafe { raw.create_command_pool(&pool_info, None) }.check("vkCreateCommandPool")?;
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the timelineSemaphore feature is enabled on the device.
        let timeline = match unsafe { raw.create_semaphore(&info, None) } {
            Ok(timeline) => timeline,
            Err(code) => {
                // SAFETY: the pool was created above and is unused.
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(Error::vk("vkCreateSemaphore", code));
            }
        };
        let batch = batch.max(1);
        // Timestamps need a queue that writes them, and one that cannot reset a query pool in a
        // command buffer (the copy queue of a family of its own) has the host do it.
        let timed = queue.timestamp_valid_bits > 0
            && (queue.resets_queries || device.physical().host_query_reset);
        let profile = (timed && device.profiled()).then(|| Profiling {
            pools: HashMap::new(),
            stamps: Vec::new(),
            pending: VecDeque::new(),
            read: WorkProfile::default(),
            end: None,
            first_of_take: true,
            seen: device.counts(),
        });
        Ok(Self {
            device: device.clone(),
            queue,
            pool,
            timeline,
            batch,
            timed: batch.min(MOST_TIMED),
            off: LEVERS_OFF.load(std::sync::atomic::Ordering::Relaxed),
            budget_ns: u64::try_from(budget.as_nanos()).unwrap_or(u64::MAX),
            state: Mutex::new(State {
                open: None,
                commands: 0,
                limit: FIRST_BATCH.min(batch),
                filled: false,
                bound: vk::Pipeline::null(),
                free: Vec::new(),
                in_flight: VecDeque::new(),
                submitted: 0,
                waits: Vec::new(),
                signals: Vec::new(),
                linked: Vec::new(),
                profile,
                clock: timed.then(|| Clock {
                    pools: HashMap::new(),
                    pending: VecDeque::new(),
                    command_ns: 0.0,
                    run: Run::after(0),
                }),
                since: Since::default(),
                independent: false,
            }),
        })
    }

    /// Resets the first `count` queries of `pool` before the batch in `cb` writes them: in the
    /// command buffer, or from the host where the queue cannot (a copy queue of a family of
    /// its own; the pool's earlier batch has finished, as the caller's reading of it shows).
    ///
    /// # Safety
    ///
    /// `cb` is recording on this stream, `pool` is of this stream's device with at least
    /// `count` queries, and no submitted batch uses them.
    unsafe fn reset_queries(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, count: u32) {
        let raw = self.device.raw();
        // SAFETY: the caller's guarantee; the host reset is enabled where it is used (a stream
        // times work only on a queue that resets in commands or on a device with the feature).
        unsafe {
            if self.queue.resets_queries {
                raw.cmd_reset_query_pool(cb, pool, 0, count);
            } else {
                raw.reset_query_pool(pool, 0, count);
            }
        }
    }

    /// The bits of the queue's timestamps that mean something, as a mask.
    fn timestamp_mask(&self) -> u64 {
        match self.queue.timestamp_valid_bits {
            bits if bits >= 64 => u64::MAX,
            bits => (1u64 << bits) - 1,
        }
    }

    /// Opens a command buffer to record into: a finished one when there is
    /// one, else a new one.
    fn begin(&self, state: &mut State) -> Result<vk::CommandBuffer> {
        let raw = self.device.raw();
        // Hold back a host that is far ahead of the device.
        if state.free.is_empty()
            && state.in_flight.len() >= MAX_IN_FLIGHT
            && let Some((_, value)) = state.in_flight.front()
        {
            self.device.wait_timeline(self.timeline, *value)?;
        }
        let done = self.device.timeline_value(self.timeline)?;
        // A buffer's timestamps are read before it is recorded again.
        self.read_timestamps(state, done);
        self.read_clock(state, done);
        let growing = self.off & GROWING_BATCHES == 0;
        let idle = done >= state.submitted;
        state.limit = next_limit(state.limit, self.batch, state.filled, idle, growing);
        if let Some(clock) = &mut state.clock {
            // A run of work starts where a batch starts small ([`next_limit`]); its cost is
            // not known until one of its batches has been measured ([`Run`]).
            if !state.filled && idle {
                clock.run = Run::after(state.submitted);
            }
            state.limit =
                clock.run.limit(state.limit, clock.command_ns, self.budget_ns, self.batch);
        }
        while let Some((cb, value)) = state.in_flight.front().copied() {
            if value > done {
                break;
            }
            state.in_flight.pop_front();
            state.free.push(cb);
        }
        let cb = match state.free.pop() {
            Some(cb) => cb,
            None => {
                let allocate = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool is alive and used under the state lock.
                unsafe { raw.allocate_command_buffers(&allocate) }
                    .check("vkAllocateCommandBuffers")?[0]
            }
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the buffer is not recording or pending: it is new, or its
        // batch has finished (the timeline passed its value). The pool is used
        // under the state lock only.
        let begun = unsafe {
            raw.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .and_then(|()| raw.begin_command_buffer(cb, &begin))
        };
        if let Err(code) = begun {
            state.free.push(cb);
            return Err(Error::vk("vkBeginCommandBuffer", code));
        }
        if let Some(profile) = &mut state.profile {
            let pool = match profile.pools.get(&cb) {
                Some(pool) => *pool,
                None => {
                    let info = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(self.timed + 1);
                    // SAFETY: the device is alive and its queue writes timestamps (checked
                    // when its streams were set to be profiled).
                    let pool = match unsafe { raw.create_query_pool(&info, None) } {
                        Ok(pool) => pool,
                        Err(code) => {
                            // SAFETY: the buffer is recording and owned by this stream.
                            let _ = unsafe { raw.end_command_buffer(cb) };
                            state.free.push(cb);
                            return Err(Error::vk("vkCreateQueryPool", code));
                        }
                    };
                    profile.pools.insert(cb, pool);
                    pool
                }
            };
            // SAFETY: the buffer is recording; the pool's earlier timestamps were read (its
            // batch finished and `read_timestamps` ran above).
            unsafe { self.reset_queries(cb, pool, self.timed + 1) };
            profile.stamps.clear();
        }
        if let Some(clock) = &mut state.clock {
            let pool = match clock.pools.get(&cb) {
                Some(pool) => *pool,
                None => {
                    let info = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2);
                    // SAFETY: the device is alive and its queue writes timestamps.
                    let pool = match unsafe { raw.create_query_pool(&info, None) } {
                        Ok(pool) => pool,
                        Err(code) => {
                            // SAFETY: the buffer is recording and owned by this stream.
                            let _ = unsafe { raw.end_command_buffer(cb) };
                            state.free.push(cb);
                            return Err(Error::vk("vkCreateQueryPool", code));
                        }
                    };
                    clock.pools.insert(cb, pool);
                    pool
                }
            };
            // SAFETY: the buffer is recording; the pool's earlier times were read (its batch
            // finished and `read_clock` ran above). At the bottom of the pipe the start is
            // written once all earlier work has finished: the batch's own time follows.
            unsafe {
                self.reset_queries(cb, pool, 2);
                raw.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 0);
            }
        }
        state.open = Some(cb);
        state.commands = 0;
        state.bound = vk::Pipeline::null();
        state.since = Since::default();
        Ok(cb)
    }

    /// Records one command, preceded by the barrier that orders it after
    /// everything before it. `record` may refuse (a bad address); nothing is
    /// recorded for it then. The batch is submitted when it reaches its size.
    fn record(
        &self,
        work: Work,
        label: impl FnOnce() -> Label,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, &mut vk::Pipeline) -> Result<()>,
    ) -> Result<()> {
        let mut state = lock(&self.state);
        self.record_in(&mut state, work, label, record)
    }

    /// As [`StreamInner::record`]; `work` says what the command does (for the barrier after
    /// it), `label` names it for a profile.
    fn record_in(
        &self,
        state: &mut State,
        work: Work,
        label: impl FnOnce() -> Label,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer, &mut vk::Pipeline) -> Result<()>,
    ) -> Result<()> {
        let raw = self.device.raw();
        let cb = match state.open {
            Some(cb) => cb,
            None => self.begin(state)?,
        };
        // A command that does not depend on the ones since the last barrier, in the same
        // buffer, runs beside them; any other waits for everything before it.
        let independent = std::mem::take(&mut state.independent)
            && state.commands > 0
            && self.off & INDEPENDENT == 0;
        if !independent {
            let (after, barrier) =
                state.since.barrier(self.off & NARROW_BARRIERS == 0, &self.queue);
            // SAFETY: the command buffer is recording and only this thread, under
            // the state lock, records into it.
            unsafe {
                raw.cmd_pipeline_barrier(
                    cb,
                    after,
                    self.queue.stages,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            state.since = Since { known: true, ..Since::default() };
        }
        // A timestamp after the barrier on a profiled stream, at the top of the pipe (one at the
        // bottom would make RADV's next barrier wait for an end-of-pipe event: `crate::profile`).
        // A command without a barrier counts under the timestamp before it.
        let timed = state.profile.as_ref().and_then(|profile| {
            let at = profile.stamps.len() as u32;
            (!independent && at < self.timed).then(|| (profile.pools[&cb], at))
        });
        if let Some((pool, at)) = timed {
            // SAFETY: the buffer is recording; the query was reset when the buffer was begun.
            unsafe { raw.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, at) };
        }
        let recorded = record(raw, cb, &mut state.bound);
        if let Some(profile) = &mut state.profile {
            if timed.is_some() {
                profile.stamps.push(Stamp::new(if recorded.is_ok() {
                    label()
                } else {
                    Label::Mark
                }));
            }
            if let (Ok(()), Some(stamp)) = (&recorded, profile.stamps.last_mut()) {
                match work {
                    Work::Kernel => stamp.kernels += 1,
                    Work::Transfer => stamp.transfers += 1,
                    Work::Mark => {}
                }
            }
        }
        recorded?;
        state.since.add(work);
        state.commands += 1;
        if state.commands >= state.limit {
            self.flush_in(state, false)?;
            state.filled = true;
        }
        Ok(())
    }

    /// Ends the open command buffer and submits it, with the waits that were
    /// asked for since the last submission. With `force` a submission is made
    /// for pending waits even when no command was recorded after them.
    fn flush_in(&self, state: &mut State, force: bool) -> Result<()> {
        let cb = state.open.take();
        let pending = !state.waits.is_empty() || !state.signals.is_empty();
        if cb.is_none() && !(force && pending) {
            return Ok(());
        }
        let commands = std::mem::take(&mut state.commands);
        state.bound = vk::Pipeline::null();
        let raw = self.device.raw();
        if let Some(cb) = cb {
            // The device's writes reach the host once the batch is done, for
            // staging buffers the host reads right after `synchronize`.
            let to_host = vk::MemoryBarrier::default()
                .src_access_mask(self.queue.writes)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // The end of a profiled batch, at the bottom of the pipe: nothing in the buffer
            // comes after it to wait for it.
            let end = state.profile.as_ref().and_then(|profile| {
                let at = profile.stamps.len() as u32;
                (at > 0).then(|| (profile.pools[&cb], at))
            });
            // SAFETY: the buffer is recording and owned by this stream; the query was reset
            // when the buffer was begun.
            let ended = unsafe {
                raw.cmd_pipeline_barrier(
                    cb,
                    self.queue.stages,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[to_host],
                    &[],
                    &[],
                );
                if let Some((pool, at)) = end {
                    raw.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, at);
                }
                if let Some(pool) = state.clock.as_ref().map(|clock| clock.pools[&cb]) {
                    raw.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
                }
                raw.end_command_buffer(cb)
            };
            if let Err(code) = ended {
                state.free.push(cb);
                return Err(Error::vk("vkEndCommandBuffer", code));
            }
        }
        let value = state.submitted + 1;
        let waits: Vec<(vk::Semaphore, u64)> = state
            .waits
            .iter()
            .map(|wait| match wait {
                Pending::Stream(stream, value) => (stream.timeline, *value),
                Pending::Shared(semaphore, value) => (*semaphore, *value),
            })
            .collect();
        let mut signals = vec![(self.timeline, value)];
        signals.extend_from_slice(&state.signals);
        let buffers = cb.as_slice();
        if let Err(error) =
            self.device.submit(self.queue.role, buffers, &waits, &signals, vk::Fence::null())
        {
            state.free.extend(cb);
            return Err(error);
        }
        state.submitted = value;
        state.waits.clear();
        state.signals.clear();
        if let Some(cb) = cb {
            // Whether the batch reached its limit is said by the caller that submitted it for
            // that ([`StreamInner::record_in`]); the next batch's size follows when it is opened.
            state.filled = false;
            state.in_flight.push_back((cb, value));
            if let Some(profile) = &mut state.profile {
                let stamps = std::mem::take(&mut profile.stamps);
                profile.pending.push_back((value, cb, stamps));
            }
            if let Some(clock) = &mut state.clock {
                clock.pending.push_back((value, cb, commands));
            }
        }
        Ok(())
    }

    /// Reads the device time of the batches that have finished (the timeline is at `done`)
    /// into the stream's cost per command ([`Clock`]).
    fn read_clock(&self, state: &mut State, done: u64) {
        let Some(clock) = &mut state.clock else { return };
        let physical = self.device.physical();
        let mask = self.timestamp_mask();
        while let Some(&(value, cb, commands)) = clock.pending.front() {
            if value > done {
                break;
            }
            clock.pending.pop_front();
            if commands == 0 {
                continue;
            }
            let mut ticks = [0u64; 2];
            // SAFETY: the pool is alive and the batch that wrote these queries has finished;
            // without the wait flag the call does not block.
            let read = unsafe {
                self.device.raw().get_query_pool_results(
                    clock.pools[&cb],
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if read.is_ok() {
                let ns = (ticks[1].wrapping_sub(ticks[0]) & mask) as f64
                    * f64::from(physical.timestamp_period);
                clock.command_ns = next_cost(clock.command_ns, ns / f64::from(commands));
                clock.run.measured(value);
            }
        }
    }

    /// Reads the timestamps of the profiled batches that have finished (the timeline is at
    /// `done`) into the stream's profile. Nothing on a stream that is not profiled.
    fn read_timestamps(&self, state: &mut State, done: u64) {
        let Some(profile) = &mut state.profile else { return };
        let physical = self.device.physical();
        let mask = self.timestamp_mask();
        let period = f64::from(physical.timestamp_period);
        while let Some((value, cb, _)) = profile.pending.front() {
            if *value > done {
                break;
            }
            let pool = profile.pools[cb];
            let (_, _, stamps) = profile.pending.pop_front().expect("a pending batch");
            if stamps.is_empty() {
                continue;
            }
            let mut ticks = vec![0u64; stamps.len() + 1];
            // SAFETY: the pool is alive and the batch that wrote these queries has finished;
            // without the wait flag the call does not block.
            let read = unsafe {
                self.device.raw().get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if read.is_err() {
                profile.read.unread += 1;
                profile.end = None;
                continue;
            }
            let first = std::mem::replace(&mut profile.first_of_take, false);
            profile::add_batch(
                &mut profile.read,
                &stamps,
                &ticks,
                period,
                mask,
                &mut profile.end,
                first,
            );
        }
    }

    /// What the finished batches measured since the last take, on a profiled stream.
    fn take_profile(&self) -> Result<Option<WorkProfile>> {
        let mut state = lock(&self.state);
        if state.profile.is_none() {
            return Ok(None);
        }
        let done = self.device.timeline_value(self.timeline)?;
        self.read_timestamps(&mut state, done);
        let counts = self.device.counts();
        let profile = state.profile.as_mut().expect("a profiled stream");
        let mut taken = std::mem::take(&mut profile.read);
        let seen = profile.seen;
        taken.submits = counts.submits.saturating_sub(seen.submits);
        taken.submit_ns = counts.submit_ns.saturating_sub(seen.submit_ns);
        taken.copy_submits = counts.copy_submits.saturating_sub(seen.copy_submits);
        taken.copy_submit_ns = counts.copy_submit_ns.saturating_sub(seen.copy_submit_ns);
        taken.host_waits = counts.host_waits.saturating_sub(seen.host_waits);
        taken.host_wait_ns = counts.host_wait_ns.saturating_sub(seen.host_wait_ns);
        profile.seen = counts;
        profile.first_of_take = true;
        Ok(Some(taken))
    }

    pub(crate) fn flush(&self, force: bool) -> Result<()> {
        let mut state = lock(&self.state);
        self.flush_in(&mut state, force)
    }

    /// Submits everything recorded and waits for it, without holding the
    /// state lock while waiting, so other threads can keep recording.
    pub(crate) fn drain(&self) -> Result<()> {
        let value = self.flush_with_linked()?;
        self.device.wait_timeline(self.timeline, value)
    }

    fn is_idle(&self) -> Result<bool> {
        let value = self.flush_with_linked()?;
        Ok(self.device.timeline_value(self.timeline)? >= value)
    }

    /// Submits everything recorded here and on the linked streams, and returns
    /// the value of this stream's last submission. The linked streams are
    /// flushed because this stream's work may wait for theirs.
    fn flush_with_linked(&self) -> Result<u64> {
        let (value, linked) = {
            let mut state = lock(&self.state);
            self.flush_in(&mut state, true)?;
            // The host asked for this submission, also where the last batch was full.
            state.filled = false;
            state.linked.retain(|stream| stream.strong_count() > 0);
            (state.submitted, state.linked.iter().filter_map(Weak::upgrade).collect::<Vec<_>>())
        };
        let mut first_error = None;
        for stream in linked {
            if let Err(error) = stream.flush(true) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(value), Err)
    }
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let _ = self.drain();
        let raw = self.device.raw();
        let state = self.state.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pools: Vec<vk::QueryPool> =
            state.profile.as_ref().map_or_else(Vec::new, |p| p.pools.values().copied().collect());
        pools.extend(state.clock.iter().flat_map(|c| c.pools.values().copied()));
        // SAFETY: everything submitted has finished (or the device is lost);
        // the objects are destroyed once, and destroying the pool frees the
        // command buffers allocated from it.
        unsafe {
            for pool in pools {
                raw.destroy_query_pool(pool, None);
            }
            raw.destroy_semaphore(self.timeline, None);
            raw.destroy_command_pool(self.pool, None);
        }
    }
}

/// A queue of work on one device, destroyed when dropped. Work still recorded
/// when the stream is dropped is submitted first, as CUDA's enqueued work runs
/// after its stream handle is gone.
#[derive(Debug)]
pub struct Stream {
    inner: Arc<StreamInner>,
}

impl Stream {
    /// A new stream that submits every [`DEFAULT_BATCH`] commands.
    pub fn new(device: &Device) -> Result<Self> {
        Self::with_batch(device, DEFAULT_BATCH)
    }

    /// A new stream that submits after every `commands` commands (at least 1).
    /// A small number starts the device sooner and costs a submission per
    /// batch; with 1 every command is submitted at once.
    pub fn with_batch(device: &Device, commands: u32) -> Result<Self> {
        Self::with_batch_and_budget(device, commands, SUBMISSION_BUDGET)
    }

    /// A new stream that submits after every `commands` commands and after as many as run in
    /// `budget` of device time ([`SUBMISSION_BUDGET`] for every other stream; a test sets a
    /// short one).
    pub fn with_batch_and_budget(
        device: &Device,
        commands: u32,
        budget: std::time::Duration,
    ) -> Result<Self> {
        Self::on_queue(device, Role::Compute, commands, budget)
    }

    /// A new stream on the device's copy queue, which only copies and fills: a kernel on it is
    /// refused. It is ordered against streams on the compute queue by events and host waits
    /// alone, in both directions (see the module's "Ordering between queues"). An error where
    /// the device has no copy queue ([`DeviceInfo::transfer_queue`](crate::DeviceInfo)).
    pub fn on_transfer_queue(device: &Device) -> Result<Self> {
        Self::on_queue(device, Role::Transfer, DEFAULT_BATCH, SUBMISSION_BUDGET)
    }

    fn on_queue(
        device: &Device,
        role: Role,
        commands: u32,
        budget: std::time::Duration,
    ) -> Result<Self> {
        let inner = Arc::new(StreamInner::create(device, role, commands, budget)?);
        device.register_stream(&inner);
        Ok(Self { inner })
    }

    /// Whether the stream is on the copy queue ([`Stream::on_transfer_queue`]).
    pub fn is_on_transfer_queue(&self) -> bool {
        self.inner.queue.role == Role::Transfer
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// Submits everything recorded so far to the device, without waiting for
    /// it. Cheap when there is nothing to submit.
    pub fn flush(&self) -> Result<()> {
        self.inner.flush(false)
    }

    /// Waits until all work enqueued so far has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.inner.drain()
    }

    /// Whether all work enqueued so far has finished, without waiting. This
    /// submits what is still recorded first (a stream nobody flushes would
    /// never become idle for a caller that polls).
    pub fn is_idle(&self) -> Result<bool> {
        self.inner.is_idle()
    }

    /// The next command recorded does not depend on the commands recorded since the last
    /// command without this mark, nor do they on it: it reads nothing they write and writes
    /// nothing they read or write. It gets no barrier and may run beside them, as the
    /// products of one input into separate outputs do; the command after it waits for all of
    /// them again. The first command of a batch gets its barrier all the same.
    pub fn next_independent(&self) {
        lock(&self.inner.state).independent = true;
    }

    /// Commands recorded since the last submission.
    pub fn pending_commands(&self) -> u32 {
        lock(&self.inner.state).commands
    }

    /// Batches submitted so far.
    pub fn submissions(&self) -> u64 {
        lock(&self.inner.state).submitted
    }

    /// What the stream's batches that have finished since the last call measured, on a device
    /// whose streams are profiled ([`Device::profile_streams`]); `None` on another. Batches
    /// still running are left for the next call: a caller that takes it after waiting for the
    /// stream gets everything enqueued before the wait.
    pub fn take_profile(&self) -> Result<Option<WorkProfile>> {
        self.inner.take_profile()
    }

    /// Makes work enqueued after this call wait until `event` has happened.
    /// The event must be of this stream's device; one that was never recorded
    /// is already done. Work enqueued before this call does not wait.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        if !event.device.same_device(&self.inner.device) {
            return Err(Error::invalid(
                "event",
                "an event can only be waited for on the device it belongs to; \
                 Vulkan has no event between two logical devices",
            ));
        }
        let Some((source, value)) = event.recorded() else { return Ok(()) };
        // Already ordered, or already happened.
        if Arc::ptr_eq(&source, &self.inner)
            || self.inner.device.timeline_value(source.timeline)? >= value
        {
            return Ok(());
        }
        let mut state = lock(&self.inner.state);
        // A wait holds back the whole batch it is submitted with, so the
        // commands recorded before it go out first.
        self.inner.flush_in(&mut state, false)?;
        state.waits.push(Pending::Stream(source, value));
        Ok(())
    }

    /// Makes work enqueued after this call wait until the shared timeline
    /// `semaphore` (a handle of this stream's device) has reached `value`. The
    /// batch recorded so far is submitted first.
    pub(crate) fn wait_shared(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        let mut state = lock(&self.inner.state);
        self.inner.flush_in(&mut state, false)?;
        state.waits.push(Pending::Shared(semaphore, value));
        Ok(())
    }

    /// Sets the shared timeline `semaphore` (a handle of this stream's device)
    /// to `value` when everything enqueued so far has finished. The batch is
    /// submitted at once, so that whoever waits for the value can rely on it
    /// being on its way.
    pub(crate) fn signal_shared(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        let mut state = lock(&self.inner.state);
        state.signals.push((semaphore, value));
        self.inner.flush_in(&mut state, true)
    }

    /// Records that this stream's work may wait for work of `other` (a stream
    /// of another device), and the other way round: synchronising either then
    /// submits what both have recorded. Linking twice does nothing.
    pub fn link(&self, other: &Stream) {
        self.link_inner(&other.inner);
    }

    /// [`Stream::link`] with the other stream's internals, for the code that
    /// keeps only a weak handle of a stream.
    pub(crate) fn link_inner(&self, other: &Arc<StreamInner>) {
        if Arc::ptr_eq(&self.inner, other) {
            return;
        }
        for (a, b) in [(&self.inner, other), (other, &self.inner)] {
            let mut state = lock(&a.state);
            if !state.linked.iter().any(|l| l.as_ptr() == Arc::as_ptr(b)) {
                state.linked.push(Arc::downgrade(b));
            }
        }
    }

    /// A weak handle of the stream's internals, to link it later.
    pub(crate) fn weak(&self) -> Weak<StreamInner> {
        Arc::downgrade(&self.inner)
    }

    /// Enqueues a copy from a staging buffer to the device: the counterpart of
    /// the CUDA layer's `copy_from_host`, which takes a raw host pointer.
    /// Vulkan's copy commands need the buffer, not an address, on the host
    /// side.
    ///
    /// # Safety
    ///
    /// The `len` bytes at `src_offset` must not change until the copy has run
    /// (the stream has passed this point). `dst` must address `len` bytes
    /// inside one live buffer of this stream's device, which is checked when
    /// the copy is recorded.
    pub unsafe fn copy_from_staging(
        &self,
        dst: DevicePtr,
        src: &StagingBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<()> {
        self.check_staging(src, src_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        let device = &self.inner.device;
        self.inner.record(
            Work::Transfer,
            || Label::Copy,
            |raw, cb, _| {
                let (buffer, offset) = device.resolve(dst, len as u64)?;
                let region = vk::BufferCopy::default()
                    .src_offset(src_offset as u64)
                    .dst_offset(offset)
                    .size(len as u64);
                // SAFETY: both buffers are alive (the destination was just looked
                // up in the table of live buffers, and dropping a buffer drains
                // the stream first) and the ranges were checked.
                unsafe { raw.cmd_copy_buffer(cb, src.buffer(), buffer, &[region]) };
                Ok(())
            },
        )
    }

    /// Enqueues a copy from the device to a staging buffer: the counterpart of
    /// the CUDA layer's `copy_to_host`.
    ///
    /// # Safety
    ///
    /// The `len` bytes at `dst_offset` must not be read or written by the host
    /// until the copy has run. `src` must address `len` bytes inside one live
    /// buffer of this stream's device, which is checked when the copy is
    /// recorded.
    pub unsafe fn copy_to_staging(
        &self,
        dst: &StagingBuffer,
        dst_offset: usize,
        src: DevicePtr,
        len: usize,
    ) -> Result<()> {
        self.check_staging(dst, dst_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        let device = &self.inner.device;
        self.inner.record(
            Work::Transfer,
            || Label::Copy,
            |raw, cb, _| {
                let (buffer, offset) = device.resolve(src, len as u64)?;
                let region = vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(dst_offset as u64)
                    .size(len as u64);
                // SAFETY: as in `copy_from_staging`.
                unsafe { raw.cmd_copy_buffer(cb, buffer, dst.buffer(), &[region]) };
                Ok(())
            },
        )
    }

    /// Enqueues a copy from page-locked host memory ([`crate::PinnedBuffer`],
    /// [`crate::HostRegistration`]) to the device, as the CUDA layer's `copy_from_host`: `src`
    /// may point anywhere into such memory. Memory that is not locked for this stream's device
    /// is refused.
    ///
    /// # Safety
    ///
    /// The `len` bytes at `src` must not change until the copy has run, and `dst` must address
    /// `len` bytes inside one live buffer of this stream's device (checked when the copy is
    /// recorded).
    pub unsafe fn copy_from_host(&self, dst: DevicePtr, src: *const u8, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let at = crate::host::address(&self.inner.device, src as usize, len)?;
        // SAFETY: the caller's guarantee; `at` is the device's view of the locked memory.
        unsafe { self.copy(dst, at, len) }
    }

    /// Enqueues a copy from the device to page-locked host memory, as the CUDA layer's
    /// `copy_to_host` (see [`Stream::copy_from_host`]).
    ///
    /// # Safety
    ///
    /// The host must not read or write the `len` bytes at `dst` until the copy has run, and
    /// `src` must address `len` bytes inside one live buffer of this stream's device.
    pub unsafe fn copy_to_host(&self, dst: *mut u8, src: DevicePtr, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let at = crate::host::address(&self.inner.device, dst as usize, len)?;
        // SAFETY: the caller's guarantee; `at` is the device's view of the locked memory.
        unsafe { self.copy(at, src, len) }
    }

    /// Enqueues a copy within this stream's device.
    ///
    /// # Safety
    ///
    /// Both ranges must be inside one live buffer each (checked when the copy
    /// is recorded) and must not overlap.
    pub unsafe fn copy(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let device = &self.inner.device;
        self.inner.record(
            Work::Transfer,
            || Label::Copy,
            |raw, cb, _| {
                let (dst_buffer, dst_offset) = device.resolve(dst, len as u64)?;
                let (src_buffer, src_offset) = device.resolve(src, len as u64)?;
                let overlap = dst_buffer == src_buffer
                    && dst_offset < src_offset + len as u64
                    && src_offset < dst_offset + len as u64;
                if overlap {
                    return Err(Error::invalid("device copy", "the ranges overlap"));
                }
                let region = vk::BufferCopy::default()
                    .src_offset(src_offset)
                    .dst_offset(dst_offset)
                    .size(len as u64);
                // SAFETY: as in `copy_from_staging`.
                unsafe { raw.cmd_copy_buffer(cb, src_buffer, dst_buffer, &[region]) };
                Ok(())
            },
        )
    }

    /// Enqueues filling `len` bytes at `dst` with `value`.
    ///
    /// Vulkan fills whole 32-bit words, so unlike CUDA's `cuMemsetD8Async` this
    /// needs `dst` to be 4-byte aligned within its buffer and `len` a multiple
    /// of 4, and refuses anything else.
    ///
    /// # Safety
    ///
    /// `dst` must address `len` bytes inside one live buffer of this stream's
    /// device, which is checked when the fill is recorded.
    pub unsafe fn fill(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let device = &self.inner.device;
        self.inner.record(
            Work::Transfer,
            || Label::Fill,
            |raw, cb, _| {
                let (buffer, offset) = device.resolve(dst, len as u64)?;
                if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
                    return Err(Error::invalid(
                        "device fill",
                        format!("{len} bytes at offset {offset} are not 4-byte aligned"),
                    ));
                }
                let word = u32::from_ne_bytes([value; 4]);
                // SAFETY: as in `copy_from_staging`; the alignment was checked.
                unsafe { raw.cmd_fill_buffer(cb, buffer, offset, len as u64, word) };
                Ok(())
            },
        )
    }

    /// Records one dispatch of `function` (see [`Function::launch`]).
    pub(crate) fn dispatch(&self, function: &Function, grid: [u32; 3], args: &Args) -> Result<()> {
        let device = &self.inner.device;
        if self.inner.queue.role == Role::Transfer {
            return Err(Error::invalid(
                "launch",
                "a stream on the copy queue runs copies and fills only; kernels run on the \
                 compute queue",
            ));
        }
        if !function.device().same_device(device) {
            return Err(Error::invalid(
                "launch",
                "the kernel and the stream are on different devices",
            ));
        }
        let limits = device.physical().max_work_group_count;
        if grid.iter().zip(limits).any(|(groups, limit)| *groups > limit) {
            return Err(Error::invalid(
                "launch",
                format!("a grid of {grid:?} workgroups exceeds the device's limit of {limits:?}"),
            ));
        }
        if grid.contains(&0) {
            return Ok(());
        }
        let pipeline = function.raw();
        let layout = device.0.layout;
        self.inner.record(
            Work::Kernel,
            || Label::Kernel(function.name()),
            |raw, cb, bound| {
                // SAFETY: the buffer is recording; the pipeline is alive (the
                // caller holds the function) and uses the device's layout, whose
                // push constant range covers `args`.
                unsafe {
                    if *bound != pipeline {
                        raw.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                        *bound = pipeline;
                    }
                    raw.cmd_push_constants(
                        cb,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        args.as_bytes(),
                    );
                    raw.cmd_dispatch(cb, grid[0], grid[1], grid[2]);
                }
                Ok(())
            },
        )
    }

    fn check_staging(&self, staging: &StagingBuffer, offset: usize, len: usize) -> Result<()> {
        if !staging.device().same_device(&self.inner.device) {
            return Err(Error::invalid("staging buffer", "it belongs to another device"));
        }
        match offset.checked_add(len) {
            Some(end) if end <= staging.len() => Ok(()),
            _ => Err(Error::invalid(
                "staging buffer range",
                format!("{len} bytes at {offset} do not fit in {} bytes", staging.len()),
            )),
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // An event may keep the stream's internals alive; the work must go out
        // regardless.
        let _ = self.inner.flush(true);
    }
}

struct Recorded {
    stream: Arc<StreamInner>,
    value: u64,
}

/// A marker that records when a stream reaches a point, destroyed when
/// dropped. It works within one device (see the module docs).
#[derive(Debug)]
pub struct Event {
    device: Device,
    recorded: Mutex<Option<Recorded>>,
    /// One timestamp query, for events made with [`Event::timed`].
    query: Option<vk::QueryPool>,
}

impl std::fmt::Debug for Recorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Recorded(at {})", self.value)
    }
}

impl Event {
    /// An event for ordering. It keeps no timestamp, which makes recording it
    /// cheaper; use [`Event::timed`] to measure.
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self { device: device.clone(), recorded: Mutex::new(None), query: None })
    }

    /// An event that also records a device timestamp.
    pub fn timed(device: &Device) -> Result<Self> {
        if device.physical().timestamp_valid_bits == 0 {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: "its queue does not support timestamps".into(),
            });
        }
        let info =
            vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(1);
        // SAFETY: the device is alive and its queue supports timestamps.
        let pool =
            unsafe { device.raw().create_query_pool(&info, None) }.check("vkCreateQueryPool")?;
        Ok(Self { device: device.clone(), recorded: Mutex::new(None), query: Some(pool) })
    }

    fn recorded(&self) -> Option<(Arc<StreamInner>, u64)> {
        lock(&self.recorded).as_ref().map(|r| (r.stream.clone(), r.value))
    }

    /// Marks the current end of `stream`: the event has happened once the
    /// work enqueued before this call has finished. The stream must be on this
    /// event's device. The stream's batch is submitted.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        let inner = &stream.inner;
        if !self.device.same_device(&inner.device) {
            return Err(Error::invalid("event", "the stream is on another device"));
        }
        if let Some(pool) = self.query {
            let queue = &inner.queue;
            if queue.timestamp_valid_bits == 0
                || (!queue.resets_queries && !self.device.physical().host_query_reset)
            {
                return Err(Error::Unsupported {
                    device: self.device.info().name.clone(),
                    reason: "the queue of this stream cannot time an event (it writes no \
                             timestamps, or cannot reset a query pool)"
                        .into(),
                });
            }
            // An earlier recording on the other queue is not ordered before this one's reset by
            // a barrier, and the host resets the query of a queue that cannot: wait for it.
            let other_queue =
                self.recorded().is_some_and(|(before, _)| before.queue.role != queue.role);
            if other_queue || !queue.resets_queries {
                self.synchronize()?;
            }
            if !queue.resets_queries {
                // SAFETY: the pool is alive, has one query, and no batch uses it (waited for
                // above); the feature was enabled when the device was opened.
                unsafe { self.device.raw().reset_query_pool(pool, 0, 1) };
            }
        }
        let mut state = lock(&inner.state);
        if let Some(pool) = self.query {
            let resets = inner.queue.resets_queries;
            inner.record_in(
                &mut state,
                Work::Mark,
                || Label::Mark,
                |raw, cb, _| {
                    // SAFETY: the buffer is recording; the pool has one query,
                    // which is reset before it is written. A recording from before
                    // is ordered ahead of the reset by the barrier every command
                    // starts with.
                    unsafe {
                        if resets {
                            raw.cmd_reset_query_pool(cb, pool, 0, 1);
                        }
                        raw.cmd_write_timestamp(
                            cb,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            pool,
                            0,
                        );
                    }
                    Ok(())
                },
            )?;
        }
        inner.flush_in(&mut state, true)?;
        // The host asked for this submission, also where the mark filled the batch.
        state.filled = false;
        let value = state.submitted;
        drop(state);
        *lock(&self.recorded) = Some(Recorded { stream: inner.clone(), value });
        Ok(())
    }

    /// Whether the event has happened, without waiting. An event that was
    /// never recorded counts as having happened.
    pub fn is_done(&self) -> Result<bool> {
        match self.recorded() {
            None => Ok(true),
            Some((stream, value)) => Ok(self.device.timeline_value(stream.timeline)? >= value),
        }
    }

    /// Waits until the event has happened.
    pub fn synchronize(&self) -> Result<()> {
        match self.recorded() {
            None => Ok(()),
            Some((stream, value)) => self.device.wait_timeline(stream.timeline, value),
        }
    }

    /// Milliseconds of device time between two timed events that have both
    /// happened on this event's device. Waits for both.
    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32> {
        let (Some(end_pool), Some(start_pool)) = (self.query, start.query) else {
            return Err(Error::invalid("event", "both events must be made with Event::timed"));
        };
        if !self.device.same_device(&start.device) {
            return Err(Error::invalid("event", "the events are on different devices"));
        }
        let (Some((end_stream, _)), Some((start_stream, _))) = (self.recorded(), start.recorded())
        else {
            return Err(Error::invalid("event", "both events must have been recorded"));
        };
        if end_stream.queue.role != start_stream.queue.role {
            return Err(Error::invalid(
                "event",
                "the events were recorded on different queues, whose timestamps are not read \
                 against each other",
            ));
        }
        self.synchronize()?;
        start.synchronize()?;
        let read = |pool: vk::QueryPool| -> Result<u64> {
            let mut ticks = [0u64];
            // SAFETY: the pool is alive and its query was written by a command
            // that has finished.
            unsafe {
                self.device.raw().get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .check_lost(&self.device, "vkGetQueryPoolResults")?;
            Ok(ticks[0])
        };
        let (end, begin) = (read(end_pool)?, read(start_pool)?);
        let physical = self.device.physical();
        // Only the low `timestamp_valid_bits` of a timestamp mean anything.
        let mask = end_stream.timestamp_mask();
        let ticks = end.wrapping_sub(begin) & mask;
        Ok((ticks as f64 * f64::from(physical.timestamp_period) / 1e6) as f32)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(pool) = self.query {
            // The query may still be written by a batch in flight.
            let _ = self.synchronize();
            // SAFETY: the pool was created by `timed` and is destroyed once;
            // the batch that wrote it has finished.
            unsafe { self.device.raw().destroy_query_pool(pool, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the two queues' streams know of their queue (`Device::open`).
    fn queue(role: Role) -> QueueFacts {
        match role {
            Role::Compute => QueueFacts {
                role,
                family: 2,
                stages: WORK_STAGES,
                writes: full_barrier().src_access_mask,
                accesses: full_barrier().dst_access_mask,
                timestamp_valid_bits: 64,
                resets_queries: true,
            },
            Role::Transfer => QueueFacts {
                role,
                family: 1,
                stages: vk::PipelineStageFlags::TRANSFER,
                writes: vk::AccessFlags::TRANSFER_WRITE,
                accesses: vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                timestamp_valid_bits: 64,
                resets_queries: false,
            },
        }
    }

    /// A barrier on the copy queue never names a compute stage or a shader access: the
    /// validation layer refuses `COMPUTE_SHADER` in a barrier on a queue that cannot compute
    /// (VUID-vkCmdPipelineBarrier-srcStageMask-06461), however the narrowing is set.
    #[test]
    fn a_barrier_on_the_copy_queue_names_copies_only() {
        let copies = queue(Role::Transfer);
        for narrow in [true, false] {
            for since in [
                Since::default(),
                Since { known: true, ..Since::default() },
                Since { known: true, transfers: true, ..Since::default() },
            ] {
                let (stages, barrier) = since.barrier(narrow, &copies);
                assert_eq!(stages, vk::PipelineStageFlags::TRANSFER, "{since:?}");
                assert_eq!(barrier.src_access_mask, vk::AccessFlags::TRANSFER_WRITE);
                assert_eq!(
                    barrier.dst_access_mask,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE
                );
            }
        }
    }

    #[test]
    fn a_barrier_names_the_kinds_of_commands_since_the_last_one() {
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let queue = queue(Role::Compute);
        // The first command of a buffer follows batches of any kind.
        let (stages, barrier) = Since::default().barrier(true, &queue);
        assert_eq!(stages, WORK_STAGES);
        assert_eq!(barrier.src_access_mask, full_barrier().src_access_mask);
        let after = |works: &[Work]| {
            let mut since = Since { known: true, ..Since::default() };
            works.iter().for_each(|w| since.add(*w));
            since.barrier(true, &queue)
        };
        // After kernels, no copy is waited for.
        let (stages, barrier) = after(&[Work::Kernel, Work::Kernel]);
        assert_eq!((stages, barrier.src_access_mask), (compute, vk::AccessFlags::SHADER_WRITE));
        let (stages, barrier) = after(&[Work::Transfer]);
        assert_eq!((stages, barrier.src_access_mask), (transfer, vk::AccessFlags::TRANSFER_WRITE));
        // Independent commands of both kinds: both.
        let (stages, barrier) = after(&[Work::Kernel, Work::Transfer]);
        assert_eq!(stages, compute | transfer);
        assert_eq!(
            barrier.src_access_mask,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE
        );
        // Only a timestamp since the last barrier: a stage is needed all the same.
        let (stages, _) = after(&[Work::Mark]);
        assert_eq!(stages, compute);
        // The destination is always every later command.
        assert_eq!(after(&[Work::Kernel]).1.dst_access_mask, full_barrier().dst_access_mask);
        // With the lever off, every barrier names every source.
        let since = Since { known: true, kernels: true, transfers: false };
        let (stages, barrier) = since.barrier(false, &queue);
        assert_eq!(
            (stages, barrier.src_access_mask),
            (WORK_STAGES, full_barrier().src_access_mask)
        );
    }

    #[test]
    fn batches_start_small_after_the_host_submitted_to_an_idle_device_and_then_double() {
        let next = |previous, filled, idle| next_limit(previous, DEFAULT_BATCH, filled, idle, true);
        // The first batch of a run, after the end of a step on an idle device.
        assert_eq!(next(256, false, true), FIRST_BATCH);
        // Each full batch is followed by one twice its size, up to the stream's, also where
        // the device has caught up (a device faster than the host): a run of work costs at
        // most four submissions more than batches of 256.
        let mut sizes = vec![next(256, false, true)];
        for idle in [true, false, true, true, true, true] {
            sizes.push(next(*sizes.last().unwrap(), true, idle));
        }
        assert_eq!(sizes, [16, 32, 64, 128, 256, 256, 256]);
        // The host submitted while the device was still busy: no restart at the start.
        assert_eq!(next(64, false, false), 128);
        // A stream smaller than the first batch, and batches that do not grow.
        assert_eq!(next_limit(256, 7, false, true, true), 7);
        assert_eq!(next_limit(7, 7, true, false, true), 7);
        assert_eq!(next_limit(16, DEFAULT_BATCH, false, true, false), DEFAULT_BATCH);
    }

    /// A batch is held to the budget by the cost per command its stream measured last (#255): a
    /// step of the 27B whose 256 commands took i915's 20 s takes batches of 6 commands under
    /// half a second; a fast device's batches keep their size.
    #[test]
    fn a_batch_holds_as_many_commands_as_run_in_the_budget() {
        let budget = SUBMISSION_BUDGET.as_nanos() as u64;
        let slow = 20e9 / 256.0;
        assert_eq!(time_limit(slow, budget, DEFAULT_BATCH), 6);
        assert_eq!(time_limit(10e3, budget, DEFAULT_BATCH), DEFAULT_BATCH);
        // Nothing measured yet, and a command that alone outlasts the budget.
        assert_eq!(time_limit(0.0, budget, DEFAULT_BATCH), DEFAULT_BATCH);
        assert_eq!(time_limit(3e9, budget, DEFAULT_BATCH), 1);
        // The cost rises at once and falls a quarter of the way.
        assert_eq!(next_cost(10.0, 100.0), 100.0);
        assert_eq!(next_cost(100.0, 20.0), 80.0);
        assert_eq!(next_cost(0.0, 5.0), 5.0);
    }

    /// Review 1 of #255: a reply's decode steps measured about 1 ms a command on the Arc
    /// iGPU; the next prompt step costs about 78 ms a command. Its batches are recorded before
    /// any of them has finished, so the decode's cost alone sized them at 256 commands (20 s
    /// each, past i915's timeout). Until a batch of the new run is measured they hold 16
    /// commands; after that, the budget's 6.
    #[test]
    fn a_run_of_work_keeps_its_batches_small_until_one_of_them_is_measured() {
        let budget = SUBMISSION_BUDGET.as_nanos() as u64;
        let decode = 1e6;
        let prompt = 78e6;
        // The decode's batches, measured: the budget allows the stream's size.
        let mut run = Run::after(0);
        run.measured(3);
        assert_eq!(run.limit(DEFAULT_BATCH, decode, budget, DEFAULT_BATCH), DEFAULT_BATCH);
        // The prompt step starts on an idle device after batch 40: its batches grow 16, 32, 64,
        // 128 and 256 by [`next_limit`], and none of them is measured yet.
        let mut run = Run::after(40);
        let mut command_ns = decode;
        let limits: Vec<u32> = [16, 32, 64, 128, 256]
            .into_iter()
            .map(|grown| run.limit(grown, command_ns, budget, DEFAULT_BATCH))
            .collect();
        assert_eq!(limits, [FIRST_BATCH; 5]);
        // A batch of before the run does not count as one of it.
        run.measured(40);
        assert_eq!(run.limit(256, command_ns, budget, DEFAULT_BATCH), FIRST_BATCH);
        // Batch 41 is measured: the cost of the prompt holds the batches to the budget.
        command_ns = next_cost(command_ns, prompt);
        run.measured(41);
        assert_eq!(run.limit(32, command_ns, budget, DEFAULT_BATCH), 6);
        // A fast device's batches grow as before once one of the run is measured.
        assert_eq!(run.limit(32, 10e3, budget, DEFAULT_BATCH), 32);
        // A stream smaller than the first batch.
        assert_eq!(Run::after(0).limit(7, 0.0, budget, 7), 7);
    }

    #[test]
    fn the_levers_of_a_step_are_named_in_a_list() {
        assert_eq!(parse_levers("barriers").unwrap(), NARROW_BARRIERS);
        assert_eq!(parse_levers(" batches, independent ").unwrap(), GROWING_BATCHES | INDEPENDENT);
        assert_eq!(parse_levers("all").unwrap(), NARROW_BARRIERS | GROWING_BATCHES | INDEPENDENT);
        assert!(parse_levers("barrier").is_err());
        assert!(parse_levers(" , ").is_err());
    }
}
