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
//! The rule ([`rule`]) takes the copy queue where the device has one, at least half of the
//! shorter of the kernels and the upload is hidden when they run together, and the handoff is no
//! slower than on the compute queue beyond the spread of its own repeats.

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

/// The test switch `ARES_TEST_VULKAN_COPIES=compute|transfer`: every device's copies run on that
/// queue, where the device has it, and nothing is measured. Read once.
pub const COPIES_SWITCH: &str = "ARES_TEST_VULKAN_COPIES";

/// What [`COPIES_SWITCH`] asks for: `None` where it is not set.
pub fn copy_queue_switch() -> Result<Option<CopyQueue>> {
    static SWITCH: OnceLock<std::result::Result<Option<CopyQueue>, String>> = OnceLock::new();
    SWITCH
        .get_or_init(|| match std::env::var(COPIES_SWITCH) {
            Err(_) => Ok(None),
            Ok(text) => parse_switch(&text).map(Some),
        })
        .clone()
        .map_err(|why| Error::invalid(COPIES_SWITCH, why))
}

fn parse_switch(text: &str) -> std::result::Result<CopyQueue, String> {
    match text.trim() {
        "compute" => Ok(CopyQueue::Compute),
        "transfer" => Ok(CopyQueue::Transfer),
        other => Err(format!("{other:?} is neither compute nor transfer")),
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
    /// Overlap hid less than [`HIDDEN_SHARE`] of the shorter of the kernels and the upload.
    Hides { hidden: f32, needed: f32 },
    /// A handoff is slower on the copy queue by more than the spread of its repeats.
    Slower { transfer: f32, compute: f32, spread: f32 },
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
    pub switch: Option<CopyQueue>,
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
    if figures.piece_transfer > figures.piece_compute + figures.piece_spread {
        return Some(Stays::Slower {
            transfer: figures.piece_transfer,
            compute: figures.piece_compute,
            spread: figures.piece_spread,
        });
    }
    None
}

/// The choice for a device: whether it has a copy queue, what the switch asks, and the figures
/// where they were taken. A pure function.
pub fn decide(
    has_queue: bool,
    switch: Option<CopyQueue>,
    figures: Option<CopyFigures>,
) -> CopyChoice {
    let on = |queue, stays| CopyChoice { queue, figures, stays, switch };
    if !has_queue {
        return on(CopyQueue::Compute, Some(Stays::NoQueue));
    }
    match switch {
        Some(CopyQueue::Transfer) => on(CopyQueue::Transfer, None),
        Some(CopyQueue::Compute) => on(CopyQueue::Compute, Some(Stays::Switch)),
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
            (Some(Stays::Slower { transfer, compute, spread }), _) => format!(
                "copies stay on the compute queue: a handoff takes {transfer:.3} ms on the copy \
                 queue against {compute:.3} ms on the compute queue (repeats spread {spread:.3} \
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
    /// Chooses the queue this device's copies run on, once for the device and the process (a
    /// second call returns the first choice): the test switch where it is set, else the
    /// measurement of the module's documentation and [`rule`]. `piece` is the size of the upload
    /// whose handoff is timed, the expert slot of a mixture (bytes). The measurement holds 64
    /// MiB of page-locked host memory and 192 MiB of device memory for about 100 ms, and frees
    /// them before it returns. A measurement that fails leaves the copies on the compute queue,
    /// and says why in the choice.
    pub fn choose_copy_queue(&self, piece: u64) -> Result<CopyChoice> {
        if let Some(choice) = self.0.copies.get() {
            return Ok(choice.clone());
        }
        let has_queue = self.info().transfer_queue.is_some();
        let switch = copy_queue_switch()?;
        let figures = if has_queue && switch.is_none() {
            match measure(self, piece) {
                Ok(figures) => Ok(figures),
                Err(error) => Err(error.to_string()),
            }
        } else {
            Err(String::new())
        };
        let choice = match figures {
            Ok(figures) => decide(has_queue, switch, Some(figures)),
            Err(why) if why.is_empty() => decide(has_queue, switch, None),
            Err(why) => CopyChoice {
                queue: CopyQueue::Compute,
                figures: None,
                stays: Some(Stays::NotMeasured(why)),
                switch,
            },
        };
        Ok(self.0.copies.get_or_init(|| choice).clone())
    }

    /// The queue [`Stream::copies`] opens streams on: the choice of [`Device::choose_copy_queue`]
    /// where it was made; else the test switch; else the compute queue.
    pub fn copies_on(&self) -> Result<CopyQueue> {
        if let Some(choice) = self.0.copies.get() {
            return Ok(choice.queue);
        }
        Ok(match copy_queue_switch()? {
            Some(CopyQueue::Transfer) if self.info().transfer_queue.is_some() => {
                CopyQueue::Transfer
            }
            _ => CopyQueue::Compute,
        })
    }

    /// The choice of [`Device::choose_copy_queue`] in words, for the log (`copies on the
    /// transfer queue (...)`), or that none was made.
    pub fn copies_note(&self) -> String {
        match self.0.copies.get() {
            Some(choice) => choice.describe(self.info().transfer_queue, &self.locks_note()),
            None => "copies on the compute queue (the queue was not measured)".to_string(),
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
    let mut piece_transfer_runs = Vec::new();
    let best = ares_core::timing::fastest(4, WARM, ROUNDS, |figure| match figure {
        0 => kernels(launches),
        1 => together(launches),
        2 => handoffs(false),
        _ => {
            let t = handoffs(true)?;
            piece_transfer_runs.push(t);
            Ok(t)
        }
    })?;
    let counted = piece_transfer_runs.get(WARM..).unwrap_or(&[]);
    let spread = counted.iter().copied().fold(f32::MIN, f32::max)
        - counted.iter().copied().fold(f32::MAX, f32::min);
    Ok(CopyFigures {
        upload_bytes: UPLOAD_BYTES as u64,
        upload_compute: uploads[0],
        upload_transfer: uploads[1],
        kernels: best[0],
        together: best[1],
        piece_bytes: piece as u64,
        piece_compute: best[2],
        piece_transfer: best[3],
        piece_spread: if spread.is_finite() && spread > 0.0 { spread } else { 0.0 },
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
            took: Duration::from_millis(60),
        }
    }

    #[test]
    fn overlap_that_hides_most_of_the_shorter_pays() {
        let f = figures();
        // 3.02 + 2.61 - 3.31 = 2.32 ms hidden, 1.305 ms needed.
        assert!((f.hidden() - 2.32).abs() < 1e-4);
        assert_eq!(rule(&f), None);
        let choice = decide(true, None, Some(f));
        assert_eq!(choice.queue, CopyQueue::Transfer);
        assert_eq!(choice.stays, None);
    }

    #[test]
    fn overlap_that_hides_less_than_half_of_the_shorter_does_not() {
        // The two queues share the hardware: together takes as long as one after the other.
        let f = CopyFigures { together: 5.4, ..figures() };
        let Some(Stays::Hides { hidden, needed }) = rule(&f) else { panic!("{:?}", rule(&f)) };
        assert!((hidden - 0.23).abs() < 1e-4 && (needed - 1.305).abs() < 1e-4);
        assert_eq!(decide(true, None, Some(f)).queue, CopyQueue::Compute);
        // Just under and just over the line: half of 2.61 ms (the shorter) hidden.
        let at = |hidden: f32| CopyFigures { together: 3.02 + 2.61 - hidden, ..figures() };
        assert!(matches!(rule(&at(1.30)), Some(Stays::Hides { .. })));
        assert_eq!(rule(&at(1.31)), None);
    }

    #[test]
    fn a_handoff_slower_beyond_the_spread_of_its_repeats_stays_on_the_compute_queue() {
        // 0.21 against 0.19: within a spread of 0.04, and beyond one of 0.01.
        assert_eq!(rule(&CopyFigures { piece_spread: 0.04, ..figures() }), None);
        let slower = CopyFigures { piece_spread: 0.01, ..figures() };
        assert!(matches!(rule(&slower), Some(Stays::Slower { .. })));
        let choice = decide(true, None, Some(slower));
        assert_eq!(choice.queue, CopyQueue::Compute);
        assert!(choice.describe(None, "").contains("a handoff takes 0.210 ms on the copy queue"));
    }

    #[test]
    fn a_device_without_a_copy_queue_stays_on_the_compute_queue_whatever_the_switch_says() {
        for switch in [None, Some(CopyQueue::Transfer), Some(CopyQueue::Compute)] {
            let choice = decide(false, switch, None);
            assert_eq!(choice.queue, CopyQueue::Compute);
            assert_eq!(choice.stays, Some(Stays::NoQueue));
        }
    }

    #[test]
    fn the_switch_decides_without_figures() {
        let on = decide(true, Some(CopyQueue::Transfer), None);
        assert_eq!((on.queue, on.stays.clone()), (CopyQueue::Transfer, None));
        assert!(on.describe(None, "").contains("not measured"));
        let off = decide(true, Some(CopyQueue::Compute), None);
        assert_eq!((off.queue, off.stays.clone()), (CopyQueue::Compute, Some(Stays::Switch)));
        assert_eq!(parse_switch("transfer"), Ok(CopyQueue::Transfer));
        assert_eq!(parse_switch(" compute\n"), Ok(CopyQueue::Compute));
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
            assert_eq!(decide(true, None, Some(broken)).queue, CopyQueue::Compute);
        }
    }

    #[test]
    fn the_line_names_what_decided_it() {
        let queue = Some(TransferQueueInfo { family: 1, index: 0, dedicated: true });
        let line = decide(true, None, Some(figures()))
            .describe(queue, "submits under one lock for the device (NVIDIA)");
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
        assert!(
            decide(true, None, Some(figures()))
                .describe(second, "")
                .contains("the second queue of family 0")
        );
        let hidden = decide(true, None, Some(CopyFigures { together: 5.4, ..figures() }));
        assert!(hidden.describe(queue, "").contains("overlap hid 0.23 ms"));
        assert!(decide(false, None, None).describe(None, "").contains("no copy queue"));
    }
}
