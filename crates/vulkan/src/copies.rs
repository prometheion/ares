//! Which queue a device's copies run on, chosen at load by whether overlap pays (#439).
//!
//! A device may have a copy queue beside its compute queue ([`Device::info`]'s
//! `transfer_queue`). Whether copies there are worth it depends on the card and the driver: on
//! some, the copy engine runs beside the kernels and an upload hides behind them; on others the
//! two queues share the same hardware and the second queue only adds a hand-over. So the load
//! times it and applies a rule. Nothing is keyed to a vendor or a card.
//!
//! What is timed, as wall time of the host (the same clock for each figure, because the one that
//! matters, [`CopyFigures::together`], crosses queues), each the fastest of three runs after one
//! to warm up (`ares_core::timing::fastest`, as every measurement at load is):
//!
//! - **upload:** 64 MiB from page-locked host memory to the device, on a stream of each queue;
//! - **kernels:** a loop of `add_f32` over 64 MiB buffers, a kernel that reads and writes memory
//!   as a decode step does, long enough to take about as long as the upload;
//! - **together:** the kernels on the compute queue and the upload on the copy queue at once;
//! - **piece:** one upload of a piece the size of an expert, an event, and a small kernel that
//!   waits for it (the handoff of a split step, where the compute queue waits for a miss),
//!   against the same on one compute stream.
//!
//! The rule ([`rule`]) takes the copy queue where the device has one that writes timestamps (the
//! mixture's pricing of an upload reads them), at least half of the shorter of the kernels and
//! the upload is hidden when they run together, and the handoff is no slower than on the compute
//! queue beyond the noise of the figure ([`HANDOFF_MARGIN`]).
//!
//! The load measures where a pipeline copies (the expert store), not at every load: a dense model
//! never opens a stream for copies, and pays nothing for the copy queue but the queue.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::device::{Device, TransferQueueInfo};
use crate::error::{Error, Result};
use crate::host::PinnedBuffer;
use crate::kernels::{ADD_F32, grid_1d};
use crate::memory::{DeviceBuffer, DevicePtr};
use crate::module::{Args, Function, Module};
use crate::stream::{Event, Stream};

/// A queue of a device that copies run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyQueue {
    /// The queue the kernels run on.
    Compute,
    /// The copy queue beside it ([`Stream::on_transfer_queue`]).
    Transfer,
}

/// The test switch `ARES_TEST_VULKAN_COPIES=compute|transfer|none`: `compute` and `transfer` put
/// every device's copies on that queue, where the device has it, and time nothing; `none` opens
/// the devices without a copy queue at all, as main does, so that a device whose copy queue does
/// not work can still be tested. Read once.
pub const COPIES_SWITCH: &str = "ARES_TEST_VULKAN_COPIES";

/// What [`COPIES_SWITCH`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopySwitch {
    /// The queue exists; the copies run on the compute queue.
    Compute,
    /// The copies run on the copy queue, where the device has one.
    Transfer,
    /// The device is opened without a copy queue.
    Off,
}

impl CopySwitch {
    /// The queue the copies run on under the switch.
    pub fn queue(self) -> CopyQueue {
        match self {
            CopySwitch::Transfer => CopyQueue::Transfer,
            CopySwitch::Compute | CopySwitch::Off => CopyQueue::Compute,
        }
    }
}

/// What [`COPIES_SWITCH`] asks for: `None` where it is not set.
pub fn copy_queue_switch() -> Result<Option<CopySwitch>> {
    static SWITCH: OnceLock<std::result::Result<Option<CopySwitch>, String>> = OnceLock::new();
    SWITCH
        .get_or_init(|| match std::env::var(COPIES_SWITCH) {
            Err(_) => Ok(None),
            Ok(text) => parse_switch(&text).map(Some),
        })
        .clone()
        .map_err(|why| Error::invalid(COPIES_SWITCH, why))
}

fn parse_switch(text: &str) -> std::result::Result<CopySwitch, String> {
    match text.trim() {
        "compute" => Ok(CopySwitch::Compute),
        "transfer" => Ok(CopySwitch::Transfer),
        "none" => Ok(CopySwitch::Off),
        other => Err(format!("{other:?} is neither compute, transfer nor none")),
    }
}

/// Bytes of the upload the load times: large enough that a start-up is small beside it.
const UPLOAD_BYTES: usize = 64 << 20;
/// The values of each buffer of the kernel loop (f32), a whole upload's worth of bytes.
const KERNEL_VALUES: u32 = (UPLOAD_BYTES / 4) as u32;
/// The most launches the loop takes, for a device whose kernels are far faster than its bus.
const MOST_LAUNCHES: usize = 256;
/// The values the small kernel of the handoff covers.
const SMALL_VALUES: u32 = 1 << 16;
/// Handoffs one timed run of the piece's figure makes, each waited for in turn, so that the host's
/// round trip is in it and one run is long enough to read.
const HANDOFFS: usize = 16;
const WARM: usize = 1;
const ROUNDS: usize = 3;
/// The share of the shorter of the kernels and the upload that must be hidden by overlap.
pub const HIDDEN_SHARE: f32 = 0.5;
/// The share of the handoff on the compute queue by which a handoff on the copy queue may be
/// slower and still be taken for the same: the two figures are separate measurements, each with
/// noise of its own that a few repeats do not bound (a quiet 4070 gives 0.108 and 0.117 ms and,
/// run after run, either order), and a margin made of the repeats alone would flip the choice
/// between loads of one machine.
pub const HANDOFF_MARGIN: f32 = 0.1;

/// The times the load took on one device, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyFigures {
    /// Bytes of the upload timed.
    pub upload_bytes: u64,
    /// The upload on a stream of the compute queue.
    pub upload_compute: f32,
    /// The upload on a stream of the copy queue.
    pub upload_transfer: f32,
    /// The kernel loop alone, on the compute queue.
    pub kernels: f32,
    /// The kernel loop on the compute queue and the upload on the copy queue, at once.
    pub together: f32,
    /// Bytes of the piece of the handoff.
    pub piece_bytes: u64,
    /// One handoff with the upload on a compute stream.
    pub piece_compute: f32,
    /// One handoff with the upload on a copy stream and an event between.
    pub piece_transfer: f32,
    /// The slowest less the fastest of the counted runs of `piece_transfer`.
    pub piece_spread: f32,
    /// The same of the counted runs of `piece_compute`.
    pub piece_spread_compute: f32,
    /// How long the whole measurement took the host, and its pinned and device memory held.
    pub took: Duration,
}

impl CopyFigures {
    /// How much of the shorter of the kernels and the upload overlap hid.
    pub fn hidden(&self) -> f32 {
        self.kernels + self.upload_transfer - self.together
    }

    /// The kernels and the upload one after the other.
    pub fn one_after_the_other(&self) -> f32 {
        self.kernels + self.upload_transfer
    }
}

/// Why copies stay on the compute queue.
#[derive(Clone, Debug, PartialEq)]
pub enum Stays {
    /// The device has no copy queue.
    NoQueue,
    /// The device opened without its copy queue because the queue failed its first submission
    /// (an error, or no answer in time): why.
    QueueFailed(String),
    /// The copy queue's family writes no timestamps, or cannot reset them, which the pricing of
    /// an upload by the mixture reads on the stream it uploads on.
    NoTimestamps,
    /// Overlap hid less than [`HIDDEN_SHARE`] of the shorter of the kernels and the upload.
    Hides { hidden: f32, needed: f32 },
    /// A handoff is slower on the copy queue by more than the noise of the figure
    /// ([`HANDOFF_MARGIN`] and the spread of the repeats of both figures).
    Slower { transfer: f32, compute: f32, margin: f32 },
    /// A figure is not a time (the clock gave zero), or the measurement failed.
    NotMeasured(String),
    /// The test switch asked for it ([`COPIES_SWITCH`]).
    Switch,
}

/// The queue copies run on for a device, and why ([`Device::choose_copy_queue`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CopyChoice {
    pub queue: CopyQueue,
    /// What was timed; `None` where nothing was (no queue, or the test switch).
    pub figures: Option<CopyFigures>,
    /// Why the copies stay on the compute queue, where they do.
    pub stays: Option<Stays>,
    /// The test switch that decided it.
    pub switch: Option<CopySwitch>,
}

/// The rule: `None` where the copy queue pays, else why the copies stay on the compute queue.
/// A pure function of the figures.
pub fn rule(figures: &CopyFigures) -> Option<Stays> {
    let times = [
        figures.upload_compute,
        figures.upload_transfer,
        figures.kernels,
        figures.together,
        figures.piece_compute,
        figures.piece_transfer,
    ];
    if let Some(bad) = times.iter().find(|t| !(t.is_finite() && **t > 0.0)) {
        return Some(Stays::NotMeasured(format!("a time of {bad} ms")));
    }
    let needed = HIDDEN_SHARE * figures.kernels.min(figures.upload_transfer);
    let hidden = figures.hidden();
    if hidden < needed {
        return Some(Stays::Hides { hidden, needed });
    }
    let margin = figures
        .piece_spread
        .max(figures.piece_spread_compute)
        .max(HANDOFF_MARGIN * figures.piece_compute);
    if figures.piece_transfer > figures.piece_compute + margin {
        return Some(Stays::Slower {
            transfer: figures.piece_transfer,
            compute: figures.piece_compute,
            margin,
        });
    }
    None
}

/// The choice for a device: why it cannot use a copy queue (`unusable`), what the switch asks,
/// and the figures where they were taken. A pure function.
pub fn decide(
    unusable: Option<Stays>,
    switch: Option<CopySwitch>,
    figures: Option<CopyFigures>,
) -> CopyChoice {
    let on = |queue, stays| CopyChoice { queue, figures, stays, switch };
    if let Some(why) = unusable {
        return on(CopyQueue::Compute, Some(why));
    }
    match switch {
        Some(CopySwitch::Transfer) => on(CopyQueue::Transfer, None),
        Some(CopySwitch::Compute | CopySwitch::Off) => on(CopyQueue::Compute, Some(Stays::Switch)),
        None => match figures.as_ref().and_then(rule) {
            None if figures.is_some() => on(CopyQueue::Transfer, None),
            None => on(CopyQueue::Compute, Some(Stays::NotMeasured("no figures".into()))),
            stays => on(CopyQueue::Compute, stays),
        },
    }
}

impl CopyChoice {
    /// The choice in words, for the log line of a device: `copies on the transfer queue (...)`,
    /// then the figures that decided it. `queue` is where the copy queue is, `locks` the device's
    /// lock note ([`Device::locks_note`]).
    pub fn describe(&self, queue: Option<TransferQueueInfo>, locks: &str) -> String {
        let place = match queue {
            Some(q) if q.dedicated => format!("family {}, transfer only", q.family),
            Some(q) => format!("the second queue of family {}", q.family),
            None => String::new(),
        };
        let figures = self.figures.as_ref().map(figures_text).unwrap_or_default();
        let switch = match (self.switch, &self.figures) {
            (Some(_), _) => format!(" ({COPIES_SWITCH}, not measured)"),
            _ => String::new(),
        };
        match (&self.stays, self.queue) {
            (None, _) => {
                format!("copies on the transfer queue ({place}; {locks}){switch}: {figures}")
            }
            (Some(Stays::NoQueue), _) => {
                "copies stay on the compute queue: no copy queue (no family that only copies, \
                 and one queue in the compute family)"
                    .to_string()
            }
            (Some(Stays::QueueFailed(why)), _) => {
                format!(
                    "copies stay on the compute queue: the device opened without its copy queue: {why}"
                )
            }
            (Some(Stays::NoTimestamps), _) => "copies stay on the compute queue: the copy queue's \
                 family writes no timestamps (or cannot reset them), which pricing an upload reads"
                .to_string(),
            (Some(Stays::Switch), _) => {
                format!("copies stay on the compute queue{switch}")
            }
            (Some(Stays::NotMeasured(why)), _) => {
                format!("copies stay on the compute queue: not measured: {why}")
            }
            (Some(Stays::Hides { hidden, needed }), _) => format!(
                "copies stay on the compute queue: overlap hid {hidden:.2} ms, less than the \
                 {needed:.2} ms ({:.0}% of the shorter of the kernels and the upload) it must: \
                 {figures}",
                HIDDEN_SHARE * 100.0
            ),
            (Some(Stays::Slower { transfer, compute, margin }), _) => format!(
                "copies stay on the compute queue: a handoff takes {transfer:.3} ms on the copy \
                 queue against {compute:.3} ms on the compute queue (noise margin {margin:.3} \
                 ms): {figures}"
            ),
        }
    }
}

fn figures_text(f: &CopyFigures) -> String {
    format!(
        "{} MiB uploaded in {:.2} ms there, {:.2} ms on the compute queue; beside {:.2} ms of \
         kernels {:.2} ms, {:.2} ms one after the other ({:.2} ms hidden); a {} upload a kernel \
         waits for: {:.3} ms, {:.3} ms on the compute queue; measured in {:.0} ms",
        f.upload_bytes >> 20,
        f.upload_transfer,
        f.upload_compute,
        f.kernels,
        f.together,
        f.one_after_the_other(),
        f.hidden(),
        piece_text(f.piece_bytes),
        f.piece_transfer,
        f.piece_compute,
        f.took.as_secs_f64() * 1e3,
    )
}

fn piece_text(bytes: u64) -> String {
    if bytes >= 1 << 20 && bytes.is_multiple_of(1 << 20) {
        format!("{} MiB", bytes >> 20)
    } else {
        format!("{} KiB", bytes.div_ceil(1 << 10))
    }
}

impl Device {
    /// Chooses the queue this device's copies run on, once for the device (a second call returns
    /// the first choice): the test switch where it is set, else the measurement of the module's
    /// documentation and [`rule`]. Call it where a pipeline copies, not at every load: the
    /// expert store of a mixture does, a dense model never needs it. `piece` is the size of the
    /// upload whose handoff is timed, one expert of the model (bytes). The measurement holds 64
    /// MiB of page-locked host memory and 192 MiB of device memory for about 100 ms (about 500
    /// ms where the bus is slow), and frees them before it returns. A measurement that fails
    /// leaves the copies on the compute queue, and says why in the choice.
    pub fn choose_copy_queue(&self, piece: u64) -> Result<CopyChoice> {
        if let Some(choice) = self.0.copies.get() {
            return Ok(choice.clone());
        }
        let switch = copy_queue_switch()?;
        let unusable = self.copy_queue_unusable()?;
        let figures = if unusable.is_none() && switch.is_none() {
            match measure(self, piece) {
                Ok(figures) => Ok(figures),
                Err(error) => Err(error.to_string()),
            }
        } else {
            Err(String::new())
        };
        let choice = match figures {
            Ok(figures) => decide(unusable, switch, Some(figures)),
            Err(why) if why.is_empty() => decide(unusable, switch, None),
            Err(why) => CopyChoice {
                queue: CopyQueue::Compute,
                figures: None,
                stays: Some(Stays::NotMeasured(why)),
                switch,
            },
        };
        Ok(self.0.copies.get_or_init(|| choice).clone())
    }

    /// Why this device's copies cannot run on a copy queue, where they cannot: the test switch
    /// turned it off, the device has none, it failed its first submission, or its family writes
    /// no timestamps.
    fn copy_queue_unusable(&self) -> Result<Option<Stays>> {
        Ok(if copy_queue_switch()? == Some(CopySwitch::Off) {
            Some(Stays::Switch)
        } else if let Some(why) = self.copy_queue_failure() {
            Some(Stays::QueueFailed(why.to_owned()))
        } else if self.transfer_queue().is_none() {
            Some(Stays::NoQueue)
        } else if !self.copy_queue_times() {
            Some(Stays::NoTimestamps)
        } else {
            None
        })
    }

    /// The queue [`Stream::copies`] opens streams on: the choice of [`Device::choose_copy_queue`]
    /// where it was made; else the test switch; else the compute queue.
    pub fn copies_on(&self) -> Result<CopyQueue> {
        if let Some(choice) = self.0.copies.get() {
            return Ok(choice.queue);
        }
        Ok(match copy_queue_switch()? {
            Some(CopySwitch::Transfer) if self.copy_queue_unusable()?.is_none() => {
                CopyQueue::Transfer
            }
            _ => CopyQueue::Compute,
        })
    }

    /// The choice of [`Device::choose_copy_queue`] in words, for the log (`copies on the
    /// transfer queue (...)`), or that none was made.
    pub fn copies_note(&self) -> String {
        let locks = self.locks_note();
        match self.0.copies.get() {
            Some(choice) => choice.describe(self.transfer_queue(), &locks),
            None => match (self.copy_queue_failure(), self.transfer_queue()) {
                (Some(why), _) => format!(
                    "copies on the compute queue: the device opened without its copy queue: \
                     {why}"
                ),
                (None, Some(_)) => format!(
                    "copies not measured: a load measures them where an expert store uploads \
                     ({locks})"
                ),
                (None, None) => format!("no copy queue ({locks})"),
            },
        }
    }
}

impl Stream {
    /// A stream for the copies of the engine's pipelines (the expert store's uploads, the image
    /// tower's): on the copy queue where [`Device::choose_copy_queue`] found that it pays, else
    /// on the compute queue as every stream was before. Its owner orders it against the streams
    /// of kernels by events in both directions, as it must on CUDA's streams.
    pub fn copies(device: &Device) -> Result<Self> {
        match device.copies_on()? {
            CopyQueue::Transfer => Self::on_transfer_queue(device),
            CopyQueue::Compute => Self::new(device),
        }
    }
}

/// The `add_f32` kernel, loaded alone: the measurement needs no other pipeline.
struct Add {
    function: Function,
    max_groups: u32,
}

impl Add {
    fn load(device: &Device) -> Result<Self> {
        Ok(Self {
            function: Module::load(device, ADD_F32)?.function("main")?,
            max_groups: device.physical().max_work_group_count[0],
        })
    }

    /// `y[i] += x[i]` for `n` values.
    ///
    /// # Safety
    ///
    /// Both addresses hold `n` f32 values until the launch has run.
    unsafe fn launch(&self, stream: &Stream, y: DevicePtr, x: DevicePtr, n: u32) -> Result<()> {
        let args = Args::new().ptr(y).ptr(x).u32(n);
        // SAFETY: the argument list matches add_f32.comp; the ranges are the caller's guarantee.
        unsafe { self.function.launch(stream, grid_1d(n.div_ceil(256), self.max_groups), args) }
    }
}

fn ms(since: Instant) -> f32 {
    since.elapsed().as_secs_f32() * 1e3
}

/// The slowest less the fastest of the counted runs (those after the warm-up).
fn spread_of(runs: &[f32]) -> f32 {
    let counted = runs.get(WARM..).unwrap_or(&[]);
    let spread = counted.iter().copied().fold(f32::MIN, f32::max)
        - counted.iter().copied().fold(f32::MAX, f32::min);
    if spread.is_finite() && spread > 0.0 { spread } else { 0.0 }
}

/// Times the queues of `device` as the module's documentation says.
fn measure(device: &Device, piece: u64) -> Result<CopyFigures> {
    let began = Instant::now();
    let add = Add::load(device)?;
    let pinned = PinnedBuffer::for_device(device, UPLOAD_BYTES)?;
    let target = DeviceBuffer::new(device, UPLOAD_BYTES as u64)?;
    let (x, y) = (
        DeviceBuffer::new(device, UPLOAD_BYTES as u64)?,
        DeviceBuffer::new(device, UPLOAD_BYTES as u64)?,
    );
    let piece = piece.clamp(4096, UPLOAD_BYTES as u64) as usize;
    let (small_x, small_y) = (
        DeviceBuffer::new(device, u64::from(SMALL_VALUES) * 4)?,
        DeviceBuffer::new(device, u64::from(SMALL_VALUES) * 4)?,
    );
    let slot = DeviceBuffer::new(device, piece as u64)?;
    let compute = Stream::new(device)?;
    let copy = Stream::on_transfer_queue(device)?;
    let event = Event::new(device)?;
    for buffer in [&x, &y, &small_x, &small_y] {
        // SAFETY: each is a whole buffer, a multiple of four bytes long.
        unsafe { compute.fill(buffer.ptr(), 0, buffer.len() as usize)? };
    }
    compute.synchronize()?;

    let upload = |stream: &Stream| -> Result<f32> {
        let begun = Instant::now();
        // SAFETY: the pinned memory and the target hold `UPLOAD_BYTES`; nothing else uses them.
        unsafe { stream.copy_from_host(target.ptr(), pinned.as_ptr(), UPLOAD_BYTES)? };
        stream.synchronize()?;
        Ok(ms(begun))
    };
    let launch_kernels = |launches: usize| -> Result<()> {
        for _ in 0..launches {
            // SAFETY: both buffers hold `KERNEL_VALUES` f32 values.
            unsafe { add.launch(&compute, y.ptr(), x.ptr(), KERNEL_VALUES)? };
        }
        Ok(())
    };
    let kernels = |launches: usize| -> Result<f32> {
        let begun = Instant::now();
        launch_kernels(launches)?;
        compute.synchronize()?;
        Ok(ms(begun))
    };
    let handoffs = |through_copy: bool| -> Result<f32> {
        let begun = Instant::now();
        for _ in 0..HANDOFFS {
            if through_copy {
                // SAFETY: the pinned memory and the slot hold `piece` bytes; the kernel's two
                // buffers hold `SMALL_VALUES` f32 values.
                unsafe { copy.copy_from_host(slot.ptr(), pinned.as_ptr(), piece)? };
                event.record(&copy)?;
                compute.wait_event(&event)?;
            } else {
                // SAFETY: as above.
                unsafe { compute.copy_from_host(slot.ptr(), pinned.as_ptr(), piece)? };
            }
            // SAFETY: as above.
            unsafe { add.launch(&compute, small_y.ptr(), small_x.ptr(), SMALL_VALUES)? };
            compute.synchronize()?;
        }
        Ok(ms(begun) / HANDOFFS as f32)
    };
    let together = |launches: usize| -> Result<f32> {
        let begun = Instant::now();
        launch_kernels(launches)?;
        // SAFETY: as in `upload`.
        unsafe { copy.copy_from_host(target.ptr(), pinned.as_ptr(), UPLOAD_BYTES)? };
        compute.flush()?;
        copy.flush()?;
        compute.synchronize()?;
        copy.synchronize()?;
        Ok(ms(begun))
    };

    // The uploads first: the kernel loop takes about as long as the upload, and its length comes
    // from the time of one launch (eight launches, so that the submission is not most of it).
    let uploads = ares_core::timing::fastest(2, WARM, ROUNDS, |queue| match queue {
        0 => upload(&compute),
        _ => upload(&copy),
    })?;
    let per_launch = ares_core::timing::fastest(1, WARM, ROUNDS, |_| kernels(8))?[0] / 8.0;
    let launches = if per_launch > 0.0 && uploads[0].is_finite() {
        ((uploads[0] / per_launch).ceil() as usize).clamp(1, MOST_LAUNCHES)
    } else {
        1
    };
    // The rest is timed in turn, round after round.
    let (mut piece_compute_runs, mut piece_transfer_runs) = (Vec::new(), Vec::new());
    let best = ares_core::timing::fastest(4, WARM, ROUNDS, |figure| match figure {
        0 => kernels(launches),
        1 => together(launches),
        2 => {
            let t = handoffs(false)?;
            piece_compute_runs.push(t);
            Ok(t)
        }
        _ => {
            let t = handoffs(true)?;
            piece_transfer_runs.push(t);
            Ok(t)
        }
    })?;
    Ok(CopyFigures {
        upload_bytes: UPLOAD_BYTES as u64,
        upload_compute: uploads[0],
        upload_transfer: uploads[1],
        kernels: best[0],
        together: best[1],
        piece_bytes: piece as u64,
        piece_compute: best[2],
        piece_transfer: best[3],
        piece_spread: spread_of(&piece_transfer_runs),
        piece_spread_compute: spread_of(&piece_compute_runs),
        took: began.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 MiB in 2.6 ms either way, 3.0 ms of kernels that overlap the upload in 3.3 ms, and a
    /// handoff that takes 0.21 ms on either queue.
    fn figures() -> CopyFigures {
        CopyFigures {
            upload_bytes: 64 << 20,
            upload_compute: 2.64,
            upload_transfer: 2.61,
            kernels: 3.02,
            together: 3.31,
            piece_bytes: 2 << 20,
            piece_compute: 0.19,
            piece_transfer: 0.21,
            piece_spread: 0.04,
            piece_spread_compute: 0.001,
            took: Duration::from_millis(60),
        }
    }

    fn usable(figures: CopyFigures) -> CopyChoice {
        decide(None, None, Some(figures))
    }

    #[test]
    fn overlap_that_hides_most_of_the_shorter_pays() {
        let f = figures();
        // 3.02 + 2.61 - 3.31 = 2.32 ms hidden, 1.305 ms needed.
        assert!((f.hidden() - 2.32).abs() < 1e-4);
        assert_eq!(rule(&f), None);
        let choice = usable(f);
        assert_eq!(choice.queue, CopyQueue::Transfer);
        assert_eq!(choice.stays, None);
    }

    #[test]
    fn overlap_that_hides_less_than_half_of_the_shorter_does_not() {
        // The two queues share the hardware: together takes as long as one after the other.
        let f = CopyFigures { together: 5.4, ..figures() };
        let Some(Stays::Hides { hidden, needed }) = rule(&f) else { panic!("{:?}", rule(&f)) };
        assert!((hidden - 0.23).abs() < 1e-4 && (needed - 1.305).abs() < 1e-4);
        assert_eq!(usable(f).queue, CopyQueue::Compute);
        // Just under and just over the line: half of 2.61 ms (the shorter) hidden.
        let at = |hidden: f32| CopyFigures { together: 3.02 + 2.61 - hidden, ..figures() };
        assert!(matches!(rule(&at(1.30)), Some(Stays::Hides { .. })));
        assert_eq!(rule(&at(1.31)), None);
    }

    #[test]
    fn a_handoff_slower_beyond_the_noise_of_its_figures_stays_on_the_compute_queue() {
        // 0.21 against 0.19 is 10.5 % over: more than the margin of 0.019 ms, and than quiet
        // repeats, but inside the spread of 0.04 that a busy machine shows.
        let quiet = CopyFigures { piece_spread: 0.001, ..figures() };
        let Some(Stays::Slower { margin, .. }) = rule(&quiet) else { panic!("{:?}", rule(&quiet)) };
        assert!((margin - 0.019).abs() < 1e-6, "{margin}");
        assert_eq!(rule(&figures()), None);
        let choice = usable(quiet);
        assert_eq!(choice.queue, CopyQueue::Compute);
        assert!(choice.describe(None, "").contains("a handoff takes 0.210 ms on the copy queue"));
        // The spread of the compute queue's own repeats counts too.
        let noisy = CopyFigures { piece_spread: 0.001, piece_spread_compute: 0.03, ..figures() };
        assert_eq!(rule(&noisy), None);
    }

    /// The choice must not flip between two loads of one machine (#439, review): the quiet 4070
    /// gave 0.117 ms against 0.108 ms with repeats 0.001 ms apart, and another run 0.124 against
    /// 0.118. Both are noise of the figure, which the relative margin says.
    #[test]
    fn a_handoff_a_few_percent_slower_does_not_flip_the_choice() {
        let at = |transfer: f32, compute: f32, spread: f32| CopyFigures {
            piece_compute: compute,
            piece_transfer: transfer,
            piece_spread: spread,
            piece_spread_compute: spread,
            ..figures()
        };
        for (transfer, compute, spread) in
            [(0.117, 0.108, 0.001), (0.124, 0.118, 0.01), (0.108, 0.117, 0.001)]
        {
            assert_eq!(rule(&at(transfer, compute, spread)), None, "{transfer} {compute}");
        }
        // A copy queue whose handoff takes a quarter more, whatever the spread says, does not.
        assert!(matches!(rule(&at(0.135, 0.108, 0.001)), Some(Stays::Slower { .. })));
    }

    #[test]
    fn a_device_without_a_usable_copy_queue_stays_on_the_compute_queue_whatever_the_switch_says() {
        let failed = Stays::QueueFailed("no answer in 5 s".into());
        for why in [Stays::NoQueue, Stays::NoTimestamps, failed, Stays::Switch] {
            for switch in
                [None, Some(CopySwitch::Transfer), Some(CopySwitch::Compute), Some(CopySwitch::Off)]
            {
                let choice = decide(Some(why.clone()), switch, None);
                assert_eq!(choice.queue, CopyQueue::Compute);
                assert_eq!(choice.stays, Some(why.clone()));
            }
        }
        let line = decide(Some(Stays::QueueFailed("no answer in 5 s".into())), None, None)
            .describe(None, "");
        assert!(line.contains("opened without its copy queue: no answer in 5 s"), "{line}");
        let line = decide(Some(Stays::NoTimestamps), None, None).describe(None, "");
        assert!(line.contains("writes no timestamps"), "{line}");
    }

    #[test]
    fn the_switch_decides_without_figures() {
        let on = decide(None, Some(CopySwitch::Transfer), None);
        assert_eq!((on.queue, on.stays.clone()), (CopyQueue::Transfer, None));
        assert!(on.describe(None, "").contains("not measured"));
        for off in [CopySwitch::Compute, CopySwitch::Off] {
            let off = decide(None, Some(off), None);
            assert_eq!((off.queue, off.stays.clone()), (CopyQueue::Compute, Some(Stays::Switch)));
        }
        assert_eq!(parse_switch("transfer"), Ok(CopySwitch::Transfer));
        assert_eq!(parse_switch(" compute\n"), Ok(CopySwitch::Compute));
        assert_eq!(parse_switch("none"), Ok(CopySwitch::Off));
        assert_eq!(CopySwitch::Off.queue(), CopyQueue::Compute);
        assert!(parse_switch("both").is_err());
    }

    #[test]
    fn a_figure_that_is_no_time_is_not_taken_for_one() {
        for broken in [
            CopyFigures { together: 0.0, ..figures() },
            CopyFigures { kernels: f32::INFINITY, ..figures() },
            CopyFigures { piece_transfer: f32::NAN, ..figures() },
        ] {
            assert!(matches!(rule(&broken), Some(Stays::NotMeasured(_))));
            assert_eq!(usable(broken).queue, CopyQueue::Compute);
        }
    }

    #[test]
    fn the_spread_of_runs_leaves_out_the_warm_up() {
        assert_eq!(spread_of(&[9.0, 1.0, 1.5, 1.25]), 0.5);
        assert_eq!(spread_of(&[1.0]), 0.0);
        assert_eq!(spread_of(&[]), 0.0);
    }

    #[test]
    fn the_line_names_what_decided_it() {
        let queue = Some(TransferQueueInfo { family: 1, index: 0, dedicated: true });
        let line =
            usable(figures()).describe(queue, "submits under one lock for the device (NVIDIA)");
        assert!(
            line.starts_with(
                "copies on the transfer queue (family 1, transfer only; submits under one lock \
                 for the device (NVIDIA)): 64 MiB uploaded in 2.61 ms there, 2.64 ms on the \
                 compute queue; beside 3.02 ms of kernels 3.31 ms, 5.63 ms one after the other \
                 (2.32 ms hidden); a 2 MiB upload a kernel waits for: 0.210 ms, 0.190 ms on the \
                 compute queue"
            ),
            "{line}"
        );
        let second = Some(TransferQueueInfo { family: 0, index: 1, dedicated: false });
        assert!(usable(figures()).describe(second, "").contains("the second queue of family 0"));
        let hidden = usable(CopyFigures { together: 5.4, ..figures() });
        assert!(hidden.describe(queue, "").contains("overlap hid 0.23 ms"));
        assert!(
            decide(Some(Stays::NoQueue), None, None).describe(None, "").contains("no copy queue")
        );
    }
}
