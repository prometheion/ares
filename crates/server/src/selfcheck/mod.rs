//! `ares --self-check`: what the machine is, whether the engine computes
//! right on it, and how fast it runs fixed scenarios, in one JSON file and a
//! short summary for a hardware report (`docs/user/self-check.md`).
//!
//! The check is a mode of the server, not a tool beside it: it loads the
//! models with the server's own loader and asks them over the server's own
//! routes on a port of this machine (the `serve` module), so that its numbers are what
//! a client of `ares --model` gets. Nothing leaves the machine.
//!
//! In order:
//! 1. the machine ([`machine`]) and the drive of the models ([`drive`]);
//! 2. the models in the places the user names ([`found`]);
//! 3. the decode kernels on every device of both backends, against the CPU
//!    ([`kernels`]);
//! 4. the small model on every device and placement, against the CPU
//!    reference ([`correct`]);
//! 5. the scenarios of the mode on each model that is there ([`bench`](mod@bench)).

pub mod bench;
mod client;
pub mod correct;
pub mod drive;
pub mod found;
pub mod kernels;
pub mod machine;
mod report;
mod serve;
mod text;

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use serde::Serialize;

use self::bench::{Plan, Scenario};
use self::correct::Judged;
use self::drive::Drive;
use self::found::{Candidate, Found, Role};
use self::kernels::KernelCheck;
use self::machine::Machine;
use crate::options::ModelOptions;
use crate::plan::{Drafter, SplitKind};

/// The version of the report's layout. It changes when a field changes its
/// meaning or goes; a new field does not change it.
pub const SCHEMA: u32 = 1;

/// How long the check runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// A few minutes: decode at 1k cells, prefill of 2k and 8k tokens, an
    /// agent turn after 4k tokens, each once.
    Quick,
    /// Adds 32k cells and prompts and an agent turn after 16k tokens, and runs
    /// each scenario up to 16k tokens three times.
    Full,
}

impl Mode {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "quick" => Some(Mode::Quick),
            "full" => Some(Mode::Full),
            _ => None,
        }
    }

    fn plan(self) -> Plan {
        match self {
            Mode::Quick => Plan::quick(),
            Mode::Full => Plan::full(),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Mode::Quick => "quick",
            Mode::Full => "full",
        }
    }
}

/// What the user asked of the check.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub mode: Mode,
    /// Directories and files to find the models in.
    pub places: Vec<PathBuf>,
    /// The JSON file to write; the summary goes beside it (`.md`).
    pub out: PathBuf,
    /// `--ram`.
    pub ram: Option<u64>,
    /// `--vram`, as given.
    pub vram: Option<String>,
    /// `--devices`.
    pub devices: Option<Vec<u32>>,
}

/// The JSON file: see `docs/user/self-check.md` for every field.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: u32,
    /// `ares-self-check`.
    pub kind: &'static str,
    pub mode: Mode,
    /// When the check began, UTC, `2026-11-30T09:15:00Z`.
    pub started: String,
    pub seconds: f64,
    /// `passed`, `failed` or `incomplete` (nothing failed, but the
    /// correctness run could not run).
    pub result: &'static str,
    /// What failed, in a line each.
    pub problems: Vec<String>,
    pub ares: Build,
    pub settings: Settings,
    pub machine: Machine,
    pub drive: Option<Drive>,
    pub models: Vec<ModelFound>,
    pub passed_over: Vec<String>,
    /// The decode kernels of every device of both backends against the CPU.
    pub kernels: Vec<KernelCheck>,
    pub correctness: Vec<Check>,
    pub benchmarks: Vec<ModelRun>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Build {
    /// `ares <version> (<commit>, <date>)`, as `ares --version` prints it.
    pub info: &'static str,
    pub version: &'static str,
    pub commit: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Settings {
    pub ram_bytes: Option<u64>,
    pub vram: Option<String>,
    pub devices: Option<Vec<u32>>,
    pub places: Vec<String>,
    /// The context each model is loaded with, tokens a decode writes, and
    /// runs of a scenario.
    pub context: u32,
    pub generate: u32,
    pub runs: u32,
}

/// A model of the check: the file found, or where to get it.
#[derive(Debug, Clone, Serialize)]
pub struct ModelFound {
    pub role: Role,
    pub name: &'static str,
    /// The files found, in the order they are tried.
    pub files: Vec<Candidate>,
    /// Where to download it, and the file to take.
    pub source: &'static str,
    pub download: &'static str,
}

/// One placement of the correctness run.
#[derive(Debug, Clone, Serialize)]
pub struct Check {
    /// `cuda` or `vulkan`.
    pub backend: &'static str,
    pub devices: Vec<u32>,
    /// `single`, `tensor` or `layer`.
    pub placement: &'static str,
    /// `passed`, `failed` (a wrong answer), `error` (it did not run to an
    /// answer) or `skipped`.
    pub status: &'static str,
    pub reason: Option<String>,
    pub load_seconds: Option<f64>,
    pub judged: Option<Judged>,
}

/// One model's scenarios.
#[derive(Debug, Clone, Serialize)]
pub struct ModelRun {
    pub role: Role,
    pub name: &'static str,
    /// The file that was loaded.
    pub file: Option<String>,
    /// Flash-Next's MTP block from a file of its own.
    pub drafter_file: Option<String>,
    /// Files that were tried before it and did not load, with why.
    pub attempts: Vec<String>,
    /// Why the model did not run: missing, or no file loaded.
    pub skipped: Option<String>,
    pub load_seconds: Option<f64>,
    pub unload_seconds: Option<f64>,
    /// VRAM the process held on each device once the model was loaded.
    pub vram: Vec<DeviceBytes>,
    pub scenarios: Vec<Scenario>,
    /// For each decode size that ran both ways: whether the reply with
    /// drafts was the same tokens as the one without.
    pub drafts_exact: Vec<DraftsExact>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DraftsExact {
    /// The decode size.
    pub size: u32,
    pub same_tokens: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceBytes {
    pub ordinal: u32,
    pub bytes: u64,
}

fn say(line: &str) {
    eprintln!("self-check: {line}");
}

/// Runs the check and writes its files. Returns the report.
pub async fn run(options: &Options) -> Result<Report, String> {
    let begun = Instant::now();
    let started = utc(SystemTime::now());
    let plan = options.mode.plan();
    say(&format!("{} mode; the log goes to the log file", options.mode.name()));

    say("the machine");
    let ram = options.ram;
    let machine = tokio::task::spawn_blocking(move || machine::survey(ram))
        .await
        .map_err(|e| format!("the survey of the machine failed: {e}"))?;

    say("the models");
    let places = options.places.clone();
    let found = tokio::task::spawn_blocking(move || found::search(&places))
        .await
        .map_err(|e| format!("the search for models failed: {e}"))?;
    let models: Vec<ModelFound> = Role::ALL
        .iter()
        .map(|&role| ModelFound {
            role,
            name: role.name(),
            files: found.of(role).into_iter().cloned().collect(),
            source: role.source(),
            download: role.known()[0],
        })
        .collect();
    for model in &models {
        match model.files.first() {
            Some(file) => say(&format!("{}: {}", model.name, file.path.display())),
            None => say(&format!(
                "{}: not found; it is skipped (download {} from {})",
                model.name, model.download, model.source
            )),
        }
    }

    let drive = drive_test(options, &found).await;

    let kernels = kernel_checks(options, &machine).await;

    let correctness = correctness(options, &machine, &found).await;

    let mut benchmarks = Vec::new();
    for role in [Role::Small, Role::Dense, Role::FlashNext] {
        benchmarks.push(benchmark(options, &plan, &found, role).await);
    }

    let mut report = Report {
        schema: SCHEMA,
        kind: "ares-self-check",
        mode: options.mode,
        started,
        seconds: 0.0,
        result: "passed",
        problems: Vec::new(),
        ares: Build {
            info: crate::BUILD_INFO,
            version: env!("CARGO_PKG_VERSION"),
            commit: commit_of(crate::BUILD_INFO),
        },
        settings: Settings {
            ram_bytes: options.ram,
            vram: options.vram.clone(),
            devices: options.devices.clone(),
            places: options.places.iter().map(|p| p.display().to_string()).collect(),
            context: plan.context,
            generate: plan.generate,
            runs: plan.runs,
        },
        machine,
        drive,
        models,
        passed_over: found.passed_over.clone(),
        kernels,
        correctness,
        benchmarks,
    };
    (report.result, report.problems) = verdict(&report);
    report.seconds = begun.elapsed().as_secs_f64();
    write(options, &report)?;
    Ok(report)
}

/// Writes the JSON file and the summary beside it, and prints the summary.
fn write(options: &Options, report: &Report) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report).map_err(|e| format!("the report: {e}"))?;
    std::fs::write(&options.out, json + "\n")
        .map_err(|e| format!("cannot write {}: {e}", options.out.display()))?;
    let summary = report::summary(report);
    let md = summary_path(&options.out);
    std::fs::write(&md, &summary).map_err(|e| format!("cannot write {}: {e}", md.display()))?;
    print!("{summary}");
    say(&format!("wrote {} and {}", options.out.display(), md.display()));
    Ok(())
}

/// The summary's file beside the JSON file.
pub fn summary_path(out: &Path) -> PathBuf {
    out.with_extension("md")
}

/// The default name of the JSON file: `ares-self-check-<date>-<time>.json`
/// in the directory the server runs in.
pub fn default_out(now: SystemTime) -> PathBuf {
    let stamp: String = utc(now).chars().filter(char::is_ascii_digit).collect();
    PathBuf::from(format!("ares-self-check-{}-{}.json", &stamp[..8], &stamp[8..14]))
}

/// The commit in `ares <version> (<commit>, <date>)`.
fn commit_of(info: &str) -> Option<String> {
    let inside = info.split_once('(')?.1;
    let commit = inside.split_once(',')?.0.trim();
    (!commit.is_empty() && commit != "unknown").then(|| commit.to_owned())
}

/// The result and the problems of a report.
fn verdict(report: &Report) -> (&'static str, Vec<String>) {
    let mut problems = Vec::new();
    for check in &report.kernels {
        if matches!(check.status, "failed" | "error") {
            problems.push(format!(
                "kernels on {} device {} ({}): {}: {}",
                check.backend,
                check.device,
                check.name,
                check.status,
                check.reason.as_deref().unwrap_or("")
            ));
        }
    }
    for check in &report.correctness {
        if matches!(check.status, "failed" | "error") {
            problems.push(format!(
                "correctness on {} devices {:?} ({}): {}: {}",
                check.backend,
                check.devices,
                check.placement,
                check.status,
                check.reason.as_deref().unwrap_or("")
            ));
        }
    }
    // A model that does not load is no problem of the machine by itself: it
    // may not fit. Its reasons are in the report (`attempts`).
    for run in &report.benchmarks {
        for scenario in &run.scenarios {
            if let Some(error) = &scenario.error {
                problems.push(format!("{} {} {}: {error}", run.name, scenario.kind, scenario.size));
            }
        }
    }
    let ran = report.correctness.iter().any(|c| c.status == "passed")
        || report.kernels.iter().any(|c| c.status == "passed");
    let result = if !problems.is_empty() {
        "failed"
    } else if ran {
        "passed"
    } else {
        "incomplete"
    };
    (result, problems)
}

/// The drive of the first place, read through the largest model file on it.
async fn drive_test(options: &Options, found: &Found) -> Option<Drive> {
    let place = options.places.first()?.clone();
    let dir = if place.is_dir() { place.clone() } else { place.parent()?.to_owned() };
    let file = found
        .candidates
        .iter()
        .filter(|c| c.path.parent() == Some(dir.as_path()))
        .max_by_key(|c| c.bytes)
        .map(|c| c.path.clone());
    let amount = match options.mode {
        Mode::Quick => drive::Amount { sequential: 1 << 30, random: 256 << 20 },
        Mode::Full => drive::Amount { sequential: 4 << 30, random: 1 << 30 },
    };
    say(&format!("the drive of {}", dir.display()));
    tokio::task::spawn_blocking(move || drive::test(&dir, file.as_deref(), amount)).await.ok()
}

/// The kernel check on every CUDA device this build runs and every Vulkan device, of
/// those `--devices` leaves (it names CUDA devices; a Vulkan device that is one of them by
/// UUID follows it).
async fn kernel_checks(options: &Options, machine: &Machine) -> Vec<KernelCheck> {
    let wanted = |ordinal: u32| options.devices.as_ref().is_none_or(|list| list.contains(&ordinal));
    let cuda: Vec<(u32, String, Option<String>)> = machine
        .cuda
        .devices
        .iter()
        .filter(|d| wanted(d.ordinal))
        .map(|d| (d.ordinal, d.name.clone(), d.refused.clone()))
        .collect();
    let vulkan: Vec<(u32, String, Option<String>)> = machine
        .vulkan
        .devices
        .iter()
        .filter(|d| d.cuda_ordinal.is_none_or(wanted))
        .map(|d| {
            let why = d.unusable.clone().or_else(|| d.quantized_unsupported.clone());
            (d.ordinal, d.name.clone(), why)
        })
        .collect();
    let run = move || {
        let mut checks = Vec::new();
        let blank = |backend, device, name: &str| KernelCheck {
            backend,
            device,
            name: name.to_owned(),
            status: "skipped",
            reason: None,
            activations_exact: None,
            types: Vec::new(),
        };
        for (ordinal, name, refused) in cuda {
            let mut check = blank("cuda", ordinal, &name);
            if let Some(why) = refused {
                check.reason = Some(why);
            } else {
                say(&format!("kernels: CUDA device {ordinal} ({name})"));
                match ares_cuda::Device::open(ordinal, ares_cuda::Wait::Block) {
                    Ok(device) => kernels::check::<ares_gpu::Cuda>(&device, &mut check),
                    Err(error) => {
                        check.status = "error";
                        check.reason = Some(format!("the device does not open: {error}"));
                    }
                }
            }
            checks.push(check);
        }
        for (ordinal, name, unusable) in vulkan {
            let mut check = blank("vulkan", ordinal, &name);
            if let Some(why) = unusable {
                check.reason = Some(format!("the engine's kernels do not run here: {why}"));
            } else {
                say(&format!("kernels: Vulkan device {ordinal} ({name})"));
                match ares_vulkan::Device::open(ordinal) {
                    Ok(device) => {
                        kernels::check::<ares_gpu::Vulkan>(&device, &mut check);
                        // A Vulkan device is never destroyed: the NVIDIA driver crashes
                        // when one is while its compiler threads still work, and the
                        // process ends with `_exit` (see `main.rs`).
                        std::mem::forget(device);
                    }
                    Err(error) => {
                        check.status = "error";
                        check.reason = Some(format!("the device does not open: {error}"));
                    }
                }
            }
            checks.push(check);
        }
        checks
    };
    tokio::task::spawn_blocking(run).await.unwrap_or_default()
}

/// The options of a model as the check loads it.
fn model_options(file: &Path, options: &Options, context: u32) -> ModelOptions {
    let mut model = ModelOptions::default();
    model.load.model = file.to_owned();
    model.load.devices = options.devices.clone();
    model.load.ram = options.ram;
    model.load.context = Some(context);
    model.load.parallel = Some(1);
    model
}

/// A placement of the correctness run: the backend, its devices, the split.
type Placement = (&'static str, Vec<u32>, SplitKind);

/// The placements of the correctness run on the CUDA devices this build runs
/// (each alone, then all of them in a tensor split and in a layer split) and
/// on the Vulkan devices (each alone).
fn placements(cuda: &[u32], vulkan: &[u32]) -> Vec<Placement> {
    let mut placements: Vec<Placement> =
        cuda.iter().map(|&d| ("cuda", vec![d], SplitKind::Single)).collect();
    if cuda.len() >= 2 {
        placements.push(("cuda", cuda.to_vec(), SplitKind::Tensor));
        placements.push(("cuda", cuda.to_vec(), SplitKind::Layer));
    }
    placements.extend(vulkan.iter().map(|&d| ("vulkan", vec![d], SplitKind::Single)));
    placements
}

/// Sets `model` to load on `backend`, or says why the loader of this build
/// cannot: it serves models on CUDA alone until the Vulkan wiring (#42) gives
/// it a choice of backend, which then decides here, at the load, what it
/// serves on Vulkan.
fn on_backend(model: &mut ModelOptions, backend: &str) -> Result<(), String> {
    let _ = model;
    match backend {
        "cuda" => Ok(()),
        _ => Err(format!(
            "the loader of this build serves models on CUDA only, not on {backend}; the kernel \
             check covers the device"
        )),
    }
}

fn split_name(split: SplitKind) -> &'static str {
    match split {
        SplitKind::Single => "single",
        SplitKind::Tensor => "tensor",
        SplitKind::Layer => "layer",
    }
}

async fn correctness(options: &Options, machine: &Machine, found: &Found) -> Vec<Check> {
    let mut checks = Vec::new();
    let skipped = |backend, devices, reason: String| Check {
        backend,
        devices,
        placement: "single",
        status: "skipped",
        reason: Some(reason),
        load_seconds: None,
        judged: None,
    };
    let wanted = |ordinal: u32| options.devices.as_ref().is_none_or(|list| list.contains(&ordinal));
    let mut runnable = Vec::new();
    for device in machine.cuda.devices.iter().filter(|d| wanted(d.ordinal)) {
        match &device.refused {
            Some(why) => checks.push(skipped("cuda", vec![device.ordinal], why.clone())),
            None => runnable.push(device.ordinal),
        }
    }
    let vulkan: Vec<u32> = machine
        .vulkan
        .devices
        .iter()
        .filter(|d| d.cuda_ordinal.is_none_or(wanted))
        .map(|d| d.ordinal)
        .collect();
    let Some(small) = found.of(Role::Small).first().map(|c| c.path.clone()) else {
        checks.push(skipped(
            "cuda",
            runnable,
            format!(
                "the 0.8B is missing: download {} from {}",
                Role::Small.known()[0],
                Role::Small.source()
            ),
        ));
        return checks;
    };

    // Every placement answers first; the reference reads the answers after,
    // when no model holds the devices.
    let mut answered = Vec::new();
    for (backend, devices, split) in placements(&runnable, &vulkan) {
        let mut model = model_options(&small, options, 4096);
        model.load.devices = Some(devices.clone());
        model.load.split = Some(split);
        model.load.drafters = Some(Vec::new());
        let mut check = Check {
            backend,
            devices: devices.clone(),
            placement: split_name(split),
            status: "error",
            reason: None,
            load_seconds: None,
            judged: None,
        };
        if let Err(why) = on_backend(&mut model, backend) {
            check.status = "skipped";
            check.reason = Some(why);
            checks.push(check);
            continue;
        }
        say(&format!(
            "correctness: the 0.8B on {backend} devices {devices:?}, {} placement",
            split_name(split)
        ));
        match serve::serve(model).await {
            Ok(served) => {
                check.load_seconds = Some(served.load_seconds);
                let reply = correct::ask(&served.client, &served.id).await;
                served.close().await;
                match reply {
                    Ok(reply) => answered.push((checks.len(), reply)),
                    Err(error) => check.reason = Some(error),
                }
            }
            Err(error) => check.reason = Some(format!("the load failed: {error}")),
        }
        checks.push(check);
    }

    // The reference's rows for each distinct answer: the placements mostly answer alike.
    type Rows = Result<Vec<Vec<f32>>, String>;
    let mut references: Vec<(Vec<u32>, Rows)> = Vec::new();
    for (index, reply) in answered {
        let rows = match references.iter().find(|(tokens, _)| *tokens == reply.tokens) {
            Some((_, rows)) => rows.clone(),
            None => {
                say("correctness: the CPU reference reads the answer");
                let (path, given) = (small.clone(), reply.clone());
                let rows = tokio::task::spawn_blocking(move || correct::reference(&path, &given))
                    .await
                    .unwrap_or_else(|e| Err(format!("the reference failed: {e}")));
                references.push((reply.tokens.clone(), rows.clone()));
                rows
            }
        };
        let check = &mut checks[index];
        match rows {
            Ok(rows) => {
                let judged = correct::judge(&rows, &reply);
                check.status = if judged.failure.is_none() { "passed" } else { "failed" };
                check.reason = judged.failure.clone();
                check.judged = Some(judged);
            }
            Err(error) => check.reason = Some(format!("the CPU reference failed: {error}")),
        }
    }
    checks
}

/// Whether a model file carries an MTP block.
fn has_mtp(file: &Path) -> bool {
    ares_gguf::Gguf::open(file).ok().is_some_and(|gguf| {
        gguf.architecture()
            .and_then(|arch| gguf.u64(&format!("{arch}.nextn_predict_layers")))
            .is_some_and(|layers| layers > 0)
    })
}

async fn benchmark(options: &Options, plan: &Plan, found: &Found, role: Role) -> ModelRun {
    let mut run = ModelRun {
        role,
        name: role.name(),
        file: None,
        drafter_file: None,
        attempts: Vec::new(),
        skipped: None,
        load_seconds: None,
        unload_seconds: None,
        vram: Vec::new(),
        scenarios: Vec::new(),
        drafts_exact: Vec::new(),
    };
    let candidates = found.of(role);
    if candidates.is_empty() {
        run.skipped =
            Some(format!("not found: download {} from {}", role.known()[0], role.source()));
        return run;
    }
    let drafter = match role {
        Role::FlashNext => found.of(Role::FlashNextDrafter).first().map(|c| c.path.clone()),
        _ => None,
    };
    run.drafter_file = drafter.as_ref().map(|p| p.display().to_string());
    let mut served = None;
    for candidate in candidates {
        say(&format!("{}: loading {}", role.name(), candidate.path.display()));
        let mut model = model_options(&candidate.path, options, plan.context);
        if let Some(file) = &drafter {
            model.load.drafters = Some(vec![Drafter::File(file.clone())]);
        }
        match serve::serve(model).await {
            Ok(model) => {
                run.file = Some(candidate.path.display().to_string());
                served = Some((model, candidate.path.clone()));
                break;
            }
            Err(error) => {
                say(&format!(
                    "{}: {} did not load: {error}",
                    role.name(),
                    candidate.path.display()
                ));
                run.attempts.push(format!("{}: {error}", candidate.path.display()));
            }
        }
    }
    let Some((served, file)) = served else {
        run.skipped = Some("no file of the model loaded".into());
        return run;
    };
    run.load_seconds = Some(served.load_seconds);
    run.vram = served.vram.iter().map(|&(ordinal, bytes)| DeviceBytes { ordinal, bytes }).collect();
    let has_drafter = drafter.is_some() || (role == Role::Dense && has_mtp(&file));
    let name = role.name();
    run.scenarios = bench::run(&served.client, &served.id, plan, has_drafter, &|what: &str| {
        say(&format!("{name}: {what}"))
    })
    .await;
    run.unload_seconds = Some(served.close().await);
    for scenario in run.scenarios.iter().filter(|s| s.kind == "decode" && s.drafts == Some(true)) {
        let other = run
            .scenarios
            .iter()
            .find(|s| s.kind == "decode" && s.size == scenario.size && s.drafts == Some(false));
        let hash = |s: &Scenario| s.runs.first().and_then(|m| m.token_hash.clone());
        if let (Some(with), Some(without)) = (hash(scenario), other.and_then(hash)) {
            run.drafts_exact
                .push(DraftsExact { size: scenario.size, same_tokens: with == without });
        }
    }
    run
}

/// A time as UTC, `2026-11-30T09:15:00Z`.
fn utc(time: SystemTime) -> String {
    let seconds = time.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (year, month, day) = civil_date(seconds / 86_400);
    let rest = seconds % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The date of the day `days` after 1970-01-01 (Howard Hinnant's
/// `civil_from_days`, as `build.rs` dates the build).
fn civil_date(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn times_and_names_of_files() {
        // 2026-11-30 09:15:07 UTC.
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_796_030_107);
        assert_eq!(utc(time), "2026-11-30T09:15:07Z");
        assert_eq!(default_out(time), PathBuf::from("ares-self-check-20261130-091507.json"));
        assert_eq!(summary_path(Path::new("a/b.json")), PathBuf::from("a/b.md"));
        assert_eq!(commit_of("ares 0.1.0 (607c3a8f, 2026-11-30)").as_deref(), Some("607c3a8f"));
        assert_eq!(commit_of("ares 0.1.0 (unknown, 2026-11-30)"), None);
    }

    #[test]
    fn placements_cover_each_device_and_both_splits() {
        assert!(placements(&[], &[]).is_empty());
        assert_eq!(placements(&[1], &[]), vec![("cuda", vec![1], SplitKind::Single)]);
        let two = placements(&[0, 1], &[0]);
        assert_eq!(two.len(), 5);
        assert_eq!(two[2], ("cuda", vec![0, 1], SplitKind::Tensor));
        assert_eq!(two[3], ("cuda", vec![0, 1], SplitKind::Layer));
        assert_eq!(two[4], ("vulkan", vec![0], SplitKind::Single));
        let mut model = ModelOptions::default();
        assert!(on_backend(&mut model, "cuda").is_ok());
        assert!(on_backend(&mut model, "vulkan").unwrap_err().contains("CUDA only"));
    }
}
