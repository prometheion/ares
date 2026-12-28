//! The tiers of experts before the first request: filled from the usage
//! profile of the model file when there is one, otherwise by a warm-up text,
//! whose use then writes the profile; and what serving a miss costs on this
//! machine.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use ares_api::{
    Engine, Event, EventSink, ExpertStats, GenerateRequest, Prompt, RequestId, Sampling,
};
use ares_core::units::{Bytes, MIB};
use ares_model::mixture::{Mixture, MixtureGpu, ProfileFound, ProfileReport};
use ares_runtime::{Model, Runtime};

use crate::load::LoadError;
use crate::plan::LoadOptions;

/// A text of German, English and code, about 700 tokens, that the model reads
/// once at the start (see [`warm_up`]).
const WARM_UP: &str = include_str!("warm_up.txt");

/// The tokens the warm-up writes after its text.
const WARM_UP_TOKENS: u32 = 32;

/// How long the warm-up reads before it is cut. It is there to learn which experts a text
/// uses: the fill after it brings them into the tiers in one sweep through the file, at the
/// drive's pace for long reads, and the profile it writes keeps learning while the model serves.
/// Its own steps meanwhile wait for the drive at nearly every layer (the slots start empty), and
/// on a device that reads a prompt a few rows a step (Vulkan, #42) or from a slow drive the
/// whole text took minutes (#345). Cut, it has still seen the text's first tokens, and the fill
/// serves those experts.
const WARM_UP_BOUND: Duration = Duration::from_secs(120);

/// How long a warm-up that was cut (by [`WARM_UP_BOUND`] or a stop) may take to end its step
/// before the load fails: a step that never ends is the watchdog's.
const CUT_LIMIT: Duration = Duration::from_secs(300);

/// How often the warm-up and the measurement of the price of a step say how far they are.
pub(super) const PROGRESS_EVERY: Duration = Duration::from_secs(10);

/// Where the usage profiles of the experts are kept: in the directory of the
/// prompt cache when `--cache` names one (a file of its own next to the
/// stores, which take only directories), otherwise in the user's cache
/// directory (`$XDG_CACHE_HOME/ares`, `~/.cache/ares`). `None` when the user
/// has neither.
pub(in crate::load) fn profile_dir(options: &LoadOptions) -> Option<PathBuf> {
    if let Some(dir) = &options.cache {
        return Some(dir.clone());
    }
    let xdg = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).filter(|p| p.is_absolute());
    let base = xdg.or_else(|| {
        std::env::var_os("HOME")
            .filter(|home| !home.is_empty())
            .map(|home| PathBuf::from(home).join(".cache"))
    })?;
    Some(base.join("ares"))
}

/// Fills the tiers of experts before the first request: from the usage profile
/// when there is one for this model file ([`Mixture::serving`]); otherwise
/// the model reads [`WARM_UP`], and the profile is written at once from what
/// that used. One line in the log says which. Once `stop` is set (the server
/// stops; the model was given it, [`Mixture::with_stop`]) the fill ends at
/// its next turn and the warm-up is cancelled: the model is loaded with what
/// its tiers hold, for the stop to unload it.
pub(super) fn fill_tiers<B: MixtureGpu>(
    runtime: &Runtime,
    model: &Mixture<B>,
    name: &str,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    let stopped = || stop.load(Ordering::Acquire);
    let Some(ProfileReport { path, found, filled }) = model.serving() else {
        tracing::info!(
            "warm-up: no directory for a usage profile of the experts (--cache, \
             $XDG_CACHE_HOME or $HOME), so the model {READS}, at every start; {}",
            after()
        );
        let warm = warm_up(runtime, model, name, stop)?;
        tracing::info!("warm-up: {}", warm.ended(stopped()));
        return Ok(());
    };
    let path = path.display();
    if let (ProfileFound::Found { known }, Some((stats, time))) = (&found, filled)
        && (stats.vram + stats.ram > 0 || stopped())
    {
        tracing::info!(
            "expert profile {path}: found ({known} experts with heat); the tiers were filled \
             from it in {:.1} s, {} experts into VRAM and {} into the RAM tier, {} read; {}",
            time.as_secs_f64(),
            stats.vram,
            stats.ram,
            Bytes(stats.read_bytes),
            if stopped() { "cut short: the server stops" } else { "no warm-up" },
        );
        return Ok(());
    }
    if stopped() {
        tracing::info!("the tiers of experts are not filled: the server stops");
        return Ok(());
    }
    let why = match &found {
        ProfileFound::None => "none for this model file".to_owned(),
        ProfileFound::Ignored(why) => format!("ignored: {why}"),
        ProfileFound::Found { .. } => "found, and it brought nothing into the tiers".to_owned(),
    };
    tracing::info!(
        "warm-up: expert profile {path}: {why}, so the model {READS}; the profile is written from \
         it, and the next start fills the tiers from that without a warm-up; {}",
        after()
    );
    let warm = warm_up(runtime, model, name, stop)?;
    if stopped() {
        tracing::info!("expert profile {path}: {why}; the warm-up {}", warm.ended(true));
        return Ok(());
    }
    let written = match model.save_profile() {
        Some(Ok(_)) => "written now".to_owned(),
        Some(Err(error)) => format!("not written: {error}"),
        None => "not written: the warm-up ran no step".to_owned(),
    };
    // The warm-up's steps brought what they missed into the slots that were
    // free; the fill makes every layer's VRAM hold the hottest of what it used.
    let filled = match model.fill_from_heat() {
        Some((stats, time)) => format!(
            "; the tiers were filled from its heat in {:.1} s, {} experts into VRAM and {} into \
             the RAM tier, {} read",
            time.as_secs_f64(),
            stats.vram,
            stats.ram,
            Bytes(stats.read_bytes),
        ),
        None => String::new(),
    };
    tracing::info!(
        "expert profile {path}: {why}; the warm-up {}; the profile is {written}{filled}",
        warm.ended(false)
    );
    Ok(())
}

/// What the warm-up does, for its first line.
const READS: &str = "reads a text of German, English and code and writes 32 tokens after it to \
                     learn which experts a text uses (the slots and the RAM tier start empty, so \
                     its steps wait for the drive at nearly every layer)";

/// What follows the warm-up, for its first line.
fn after() -> String {
    format!(
        "it is cut after {} s at the most, says how far it is every {} s, and the server \
         listens once it, the fill of the tiers from what it used and the measurement of the \
         price of a step are done",
        WARM_UP_BOUND.as_secs(),
        PROGRESS_EVERY.as_secs()
    )
}

/// Measures the price of a step on the tiers the fill left ([`Runtime::measure_prices`]), with a
/// line when it starts, what it read of the experts every [`PROGRESS_EVERY`], and the table of
/// prices when it ends ([`super::log_prices`] gives the time).
pub(super) fn measure_prices<B: MixtureGpu>(
    runtime: &Runtime,
    model: &Mixture<B>,
) -> Result<(), LoadError> {
    tracing::info!(
        "measuring the price of a step: steps of one row to a piece of prompt, on the tiers as \
         the fill left them, which decide how many drafts a window takes and how a prompt is \
         cut; the server listens after it"
    );
    let begun = Instant::now();
    let first = model.expert_stats().unwrap_or_default();
    let report = || {
        let now = model.expert_stats().unwrap_or_default();
        let seconds = begun.elapsed().as_secs_f64();
        tracing::info!(
            "measuring the price of a step: {seconds:.0} s so far; {}",
            experts_line(&now, &first, seconds)
        );
    };
    let measured = watched(PROGRESS_EVERY, report, || runtime.measure_prices());
    measured.map_err(|e| LoadError::Start(format!("measuring the price of a step: {e}")))
}

/// Runs `work`, and `report` every `every` until it returns.
fn watched<T>(every: Duration, report: impl Fn() + Sync, work: impl FnOnce() -> T) -> T {
    let (done, wait) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let report = &report;
        scope.spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(every) {
                report();
            }
        });
        let result = work();
        drop(done);
        result
    })
}

/// What the steps did with the experts from `then` to `now`, over `seconds`, for a line of
/// progress: the picks and how many VRAM held, where the misses came from, the bytes read from
/// the drive, what the CPU computed and what was uploaded.
fn experts_line(now: &ExpertStats, then: &ExpertStats, seconds: f64) -> String {
    let picks = now.picks.saturating_sub(then.picks);
    let hits = now.hits.saturating_sub(then.hits);
    let read = now.read_bytes.saturating_sub(then.read_bytes);
    if picks == 0 && read == 0 {
        return "no expert picked yet".to_owned();
    }
    format!(
        "experts picked {picks}, {:.0} % of them in VRAM; the misses served from the RAM tier \
         {}, from the drive {}, on their way already {}; {} read from the drive ({:.1} MiB/s); \
         computed by the CPU {}, uploaded {}",
        100.0 * hits as f64 / picks.max(1) as f64,
        now.from_ram.saturating_sub(then.from_ram),
        now.from_disk.saturating_sub(then.from_disk),
        now.on_their_way.saturating_sub(then.on_their_way),
        Bytes(read),
        read as f64 / MIB as f64 / seconds.max(1e-3),
        now.cpu_experts.saturating_sub(then.cpu_experts),
        now.uploads.saturating_sub(then.uploads),
    )
}

/// Logs what serving a miss costs on this machine, as the expert store
/// measured it: a CPU job by the types of the experts, an upload by device.
pub(super) fn log_expert_costs<B: MixtureGpu>(model: &Mixture<B>) {
    let Some(costs) = model.expert_costs() else { return };
    let us = |t: Option<f64>| t.map_or("-".to_owned(), |t| format!("{:.0}", t * 1e6));
    let cpu = costs
        .cpu
        .iter()
        .map(|((gate, down), one, eight)| {
            format!("{gate:?}/{down:?} {} and {}", us(*one), us(*eight))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let upload = costs
        .upload
        .iter()
        .enumerate()
        .map(|(device, t)| format!("device {device} {}", us(*t)))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "experts outside VRAM, measured: a CPU job per expert and row in us (one row, and each \
         of eight) by the types of gate and up and of down: {cpu}; an upload in us: {upload}"
    );
}

/// How far the warm-up got.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct WarmUp {
    /// Seconds it took.
    took: f64,
    /// Tokens of the text read, of all of them (0 before the first step), and tokens written.
    read: u32,
    of: u32,
    written: u32,
    /// Whether [`WARM_UP_BOUND`] cut it.
    bounded: bool,
}

impl WarmUp {
    /// How it ended, for the last line: `stopped` when the server stops.
    fn ended(&self, stopped: bool) -> String {
        let how = match (stopped, self.bounded) {
            (true, _) => "was cut short: the server stops".to_owned(),
            (false, true) => format!(
                "was cut after {} s, what it used so far fills the tiers",
                WARM_UP_BOUND.as_secs()
            ),
            (false, false) => "read the whole text".to_owned(),
        };
        format!(
            "took {:.1} s and {how} ({} of {} tokens of the text read, {} written)",
            self.took, self.read, self.of, self.written
        )
    }
}

/// Reads [`WARM_UP`] and writes a few tokens after it, so that the tiers of
/// experts hold what a text of German, English and code needs before the first
/// request comes: the slots start empty, and the first text a model reads
/// otherwise waits for the drive at nearly every layer (a minute for a prompt
/// of a thousand tokens, against ten seconds once the slots are filled). Says
/// how far it is every [`PROGRESS_EVERY`]; cut after [`WARM_UP_BOUND`] or when
/// `stop` is set (the request is cancelled, and what its steps used stays).
fn warm_up<B: MixtureGpu>(
    runtime: &Runtime,
    model: &Mixture<B>,
    name: &str,
    stop: &AtomicBool,
) -> Result<WarmUp, LoadError> {
    let begun = Instant::now();
    let first = model.expert_stats().unwrap_or_default();
    let seen = Arc::new(Mutex::new(WarmUp::default()));
    let (done, wait) = mpsc::channel();
    let sink = {
        let seen = seen.clone();
        EventSink::new(move |event| {
            match event {
                Event::Done { .. } => {
                    let _ = done.send(Ok(()));
                }
                Event::Error(error) => {
                    let _ = done.send(Err(error.to_string()));
                }
                Event::Progress(progress) => {
                    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
                    (seen.read, seen.of) = (progress.processed, progress.total);
                }
                Event::Generated(tokens) => {
                    seen.lock().unwrap_or_else(|e| e.into_inner()).written = tokens;
                }
                Event::Text(_) | Event::Logprobs(_) => {}
            }
            true
        })
    };
    let request = GenerateRequest {
        lora: None,
        model: name.to_owned(),
        prompt: Prompt::Text(WARM_UP.to_owned()),
        sampling: Sampling { temperature: Some(0.0), ..Sampling::default() },
        max_tokens: Some(WARM_UP_TOKENS),
        stop: Vec::new(),
        draft: true,
        cache: true,
        structure: None,
        priority: 0,
        id: RequestId(0),
    };
    runtime.submit(request, sink).map_err(|e| LoadError::Start(format!("warm-up: {e}")))?;
    let (mut said, mut cut) = (Instant::now(), None::<Instant>);
    let ended = loop {
        let bounded = begun.elapsed() >= WARM_UP_BOUND;
        if cut.is_none() && (stop.load(Ordering::Acquire) || bounded) {
            runtime.cancel(RequestId(0));
            seen.lock().unwrap_or_else(|e| e.into_inner()).bounded = bounded;
            cut = Some(Instant::now());
        }
        match wait.recv_timeout(STOP_LOOK) {
            Ok(done) => break done,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break Err("the engine ended the request without an answer".to_owned());
            }
        }
        if cut.is_some_and(|at| at.elapsed() >= CUT_LIMIT) {
            return Err(LoadError::Start(format!(
                "the warm-up did not end within {} s after it was cut",
                CUT_LIMIT.as_secs()
            )));
        }
        if said.elapsed() >= PROGRESS_EVERY {
            said = Instant::now();
            let now = *seen.lock().unwrap_or_else(|e| e.into_inner());
            let seconds = begun.elapsed().as_secs_f64();
            tracing::info!(
                "warm-up: {seconds:.0} s so far, {} of {} tokens of the text read, {} of \
                 {WARM_UP_TOKENS} written; {}",
                now.read,
                now.of,
                now.written,
                experts_line(&model.expert_stats().unwrap_or_default(), &first, seconds)
            );
        }
    };
    // A request that was cancelled may end with an error that says so: what it used stays.
    if cut.is_none() {
        ended.map_err(|e| LoadError::Start(format!("warm-up: {e}")))?;
    }
    let mut warm = *seen.lock().unwrap_or_else(|e| e.into_inner());
    warm.took = begun.elapsed().as_secs_f64();
    tracing::info!(
        "warm-up: what its steps did with the experts in all: {}",
        experts_line(&model.expert_stats().unwrap_or_default(), &first, warm.took)
    );
    Ok(warm)
}

/// How often the warm-up looks whether the server stops.
const STOP_LOOK: Duration = Duration::from_millis(50);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_progress_says_where_the_misses_came_from_since_the_start() {
        let then = ExpertStats { picks: 100, hits: 50, read_bytes: 1 << 20, ..Default::default() };
        let now = ExpertStats {
            picks: 1100,
            hits: 300,
            from_ram: 200,
            from_disk: 590,
            on_their_way: 10,
            cpu_experts: 400,
            uploads: 390,
            read_bytes: (1 << 20) + (1000 << 20),
            ..Default::default()
        };
        assert_eq!(
            experts_line(&now, &then, 10.0),
            "experts picked 1000, 25 % of them in VRAM; the misses served from the RAM tier 200, \
             from the drive 590, on their way already 10; 1000.0 MiB read from the drive (100.0 \
             MiB/s); computed by the CPU 400, uploaded 390"
        );
        assert_eq!(experts_line(&then, &then, 10.0), "no expert picked yet");
    }

    #[test]
    fn the_last_line_of_the_warm_up_says_how_it_ended() {
        let warm = WarmUp { took: 120.4, read: 312, of: 702, written: 0, bounded: true };
        assert_eq!(
            warm.ended(false),
            "took 120.4 s and was cut after 120 s, what it used so far fills the tiers (312 of \
             702 tokens of the text read, 0 written)"
        );
        let whole = WarmUp { took: 9.5, read: 702, of: 702, written: 32, bounded: false };
        assert_eq!(
            whole.ended(false),
            "took 9.5 s and read the whole text (702 of 702 tokens of the text read, 32 written)"
        );
        assert!(warm.ended(true).contains("was cut short: the server stops"));
    }

    #[test]
    fn the_watched_work_is_reported_on_until_it_returns() {
        let reports = std::sync::atomic::AtomicU32::new(0);
        let report = || {
            reports.fetch_add(1, Ordering::Relaxed);
        };
        let answer = watched(Duration::from_millis(5), report, || {
            std::thread::sleep(Duration::from_millis(60));
            42
        });
        assert_eq!(answer, 42);
        let seen = reports.load(Ordering::Relaxed);
        assert!((2..=12).contains(&seen), "{seen} reports");
        // Nothing reports after the work returned.
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(reports.load(Ordering::Relaxed), seen);
    }
}
