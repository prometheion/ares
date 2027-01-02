//! `ares --self-check`: what the machine is, whether the engine computes
//! right on it, and how fast it runs fixed scenarios, in one JSON file and a
//! short summary for a hardware report (`docs/user/self-check.md`).
//!
//! The check is a mode of the server, not a tool beside it: it loads the
//! models with the server's own loader and asks them over the server's own
//! routes on a port of this machine (the `serve` module), so that its numbers are what
//! a client of `ares --model` gets. It sends nothing and fetches nothing.
//!
//! In order:
//! 1. the machine ([`machine`]) and the drive of the models ([`drive`]), and
//!    for each model by name what its quants would mean here and which one Ares
//!    recommends ([`crate::recommend`]);
//! 2. the models in the places the user names and in the models directory
//!    ([`found`]);
//! 3. the decode kernels on every device of both backends, against the CPU
//!    ([`kernels`]); both are Vulkan and CUDA, or HIP on a machine with AMD's cards
//!    ([`machine::native_of`]);
//! 4. the synthetic `qwen35` model on every device and placement, against the
//!    CPU reference ([`correct`]);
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
use self::drive::{Drive, Rate};
use self::found::{Candidate, Found, Role};
use self::kernels::KernelCheck;
use self::machine::{Machine, VulkanDevice, passed_over};
use crate::options::ModelOptions;
use crate::plan::{Backend, Drafter, LoadOptions, SplitKind};
use crate::recommend::{DriveFacts, Machine as Surveyed, Recommendation, recommend};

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
    /// `--models-dir`: where models by name are kept, searched too; the default one where it is
    /// not named.
    pub models_dir: Option<PathBuf>,
    /// `--model-copy`: places on other drives that hold copies of models, whose drives are
    /// tested too, and all of them at once.
    pub copies: Vec<PathBuf>,
    /// The JSON file to write; the summary goes beside it (`.md`).
    pub out: PathBuf,
    /// `--ram`.
    pub ram: Option<u64>,
    /// `--vram`, as given.
    pub vram: Option<String>,
    /// `--devices`.
    pub devices: Option<Vec<u32>>,
    /// `--backend`, or the backend `--devices` names its devices on.
    pub backend: Option<Backend>,
}

impl Options {
    /// The load whose devices `--vram` is held against: the backend asked for, or the one a server
    /// takes by itself, but HIP where the check drives it ([`machine::native_of`]): a check takes
    /// an AMD card this build has kernels for, tested or not, where a server takes Vulkan for the untested.
    pub fn capped(&self) -> LoadOptions {
        let hip = || Some(machine::native_of(None)).filter(|native| *native == Backend::Hip);
        LoadOptions {
            devices: self.devices.clone(),
            backend: self.backend.or_else(hip),
            ..LoadOptions::new("")
        }
    }

    /// The facts of the machine as a load takes them.
    pub fn load_options(&self) -> LoadOptions {
        LoadOptions {
            ram: self.ram,
            devices: self.devices.clone(),
            backend: self.backend,
            ..LoadOptions::new("")
        }
    }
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
    /// `passed`, `failed`, `incomplete` (nothing failed, but no placement of the
    /// correctness run passed: no model ran against the reference) or `running`
    /// (the check has not finished, or stopped before it did).
    pub result: &'static str,
    /// What the check was doing when the file was written: the step it stopped in,
    /// when it did not finish. `null` once it has.
    pub step: Option<String>,
    /// What failed, in a line each.
    pub problems: Vec<String>,
    pub ares: Build,
    pub settings: Settings,
    pub machine: Machine,
    pub drive: Option<Drive>,
    /// The drives of the places `--model-copy` names, and what they and `drive` give together,
    /// read at once.
    pub copies: Vec<Drive>,
    pub together: Option<Rate>,
    pub models: Vec<ModelFound>,
    pub passed_over: Vec<String>,
    /// For each model by name the quant Ares recommends for the machine, with
    /// what every quant would mean.
    pub recommendations: Vec<Recommendation>,
    /// The decode kernels of every device of both backends against the CPU.
    pub kernels: Vec<KernelCheck>,
    pub correctness: Vec<Check>,
    pub benchmarks: Vec<ModelRun>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Build {
    /// The line `ares --version` prints ([`crate::BUILD_INFO`]).
    pub info: &'static str,
    /// The version of a release, as its tag names it; `None` for any other build, which
    /// claims no version (Cargo.toml keeps the last release's until the next).
    pub version: Option<String>,
    pub commit: Option<String>,
}

impl Build {
    /// What `info`, a line as `ares --version` prints it, says about the build.
    fn of(info: &'static str) -> Build {
        Build { info, version: version_of(info), commit: commit_of(info) }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Settings {
    pub ram_bytes: Option<u64>,
    pub vram: Option<String>,
    pub devices: Option<Vec<u32>>,
    pub places: Vec<String>,
    /// The models directory, searched besides the places.
    pub models_dir: Option<String>,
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
    /// Where to download it, and the file to take: of a model by name the first file of the quant
    /// recommended for the machine, `null` where none is.
    pub source: &'static str,
    pub download: Option<&'static str>,
}

/// One placement of the correctness run.
#[derive(Debug, Clone, Serialize)]
pub struct Check {
    /// `cuda`, `hip` or `vulkan`.
    pub backend: &'static str,
    pub devices: Vec<u32>,
    /// The devices by name, in the same order: what the row of the summary says it runs on.
    pub names: Vec<String>,
    /// `single`, `tensor` or `layer`.
    pub placement: &'static str,
    /// `passed`, `failed` (a wrong answer), `error` (it did not run to an
    /// answer) or `skipped`; `running` while its answer waits for the reference.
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

/// The report as the check goes: written after the machine's first facts and again
/// before each step, so that a check that ends early (a panic, a driver that crashes, the
/// OOM killer) leaves the facts and the steps it finished, and the step it was in.
struct Progress<'a> {
    out: &'a Path,
    begun: Instant,
    report: Report,
}

impl Progress<'_> {
    /// Writes the report and its summary as they are now.
    fn save(&mut self) -> Result<(), String> {
        self.report.seconds = self.begun.elapsed().as_secs_f64();
        self.report.problems = verdict(&self.report).1;
        write(self.out, &self.report)
    }

    /// Says `step`, and writes the report with it as the step the check is in. A file
    /// that cannot be written now is said and left: the end writes it once more.
    fn at(&mut self, step: String) {
        say(&step);
        self.report.step = Some(step);
        if let Err(error) = self.save() {
            say(&error);
            tracing::warn!("self-check: {error}");
        }
    }
}

/// Runs the check and writes its files. Returns the report.
pub async fn run(options: &Options) -> Result<Report, String> {
    let begun = Instant::now();
    let started = utc(SystemTime::now());
    let plan = options.mode.plan();
    say(&format!("{} mode; the log goes to the log file", options.mode.name()));
    let mut load = LoadOptions::new("");
    load.models_dir = options.models_dir.clone();
    let models_dir = crate::names::dir(&load).ok();

    say("the machine");
    let ram = options.ram;
    let host = tokio::task::spawn_blocking(move || machine::host(ram))
        .await
        .map_err(|e| format!("the survey of the machine failed: {e}"))?;
    let report = Report {
        schema: SCHEMA,
        kind: "ares-self-check",
        mode: options.mode,
        started,
        seconds: 0.0,
        result: "running",
        step: Some("the machine: the CUDA driver".into()),
        problems: Vec::new(),
        ares: Build::of(crate::BUILD_INFO),
        settings: Settings {
            ram_bytes: options.ram,
            vram: options.vram.clone(),
            devices: options.devices.clone(),
            places: options.places.iter().map(|p| p.display().to_string()).collect(),
            models_dir: models_dir.as_ref().map(|dir| dir.root().display().to_string()),
            context: plan.context,
            generate: plan.generate,
            runs: plan.runs,
        },
        machine: host,
        drive: None,
        copies: Vec::new(),
        together: None,
        models: Vec::new(),
        passed_over: Vec::new(),
        recommendations: Vec::new(),
        kernels: Vec::new(),
        correctness: Vec::new(),
        benchmarks: Vec::new(),
    };
    let mut progress = Progress { out: &options.out, begun, report };
    // The first write, before any driver: a place that cannot be written fails now,
    // not after an hour.
    progress.save()?;
    let asked = options.backend;
    let survey = move || {
        let native = machine::native_of(asked);
        if let Some(vendor) = native.vendor() {
            ares_cuda::choose_vendor(vendor);
        }
        (native, machine::cuda())
    };
    (progress.report.machine.native, progress.report.machine.cuda) =
        tokio::task::spawn_blocking(survey)
            .await
            .map_err(|e| format!("the survey of the CUDA devices failed: {e}"))?;
    if !ares_cuda::amd_gpus().is_empty() {
        progress.at("the machine: HIP".into());
        progress.report.machine.hip = tokio::task::spawn_blocking(machine::hip)
            .await
            .map_err(|e| format!("the survey of the HIP devices failed: {e}"))?;
    }
    progress.at("the machine: the Vulkan drivers".into());
    let hip = progress.report.machine.hip.clone();
    progress.report.machine.vulkan =
        tokio::task::spawn_blocking(move || machine::vulkan(hip.as_ref()))
            .await
            .map_err(|e| format!("the survey of the Vulkan devices failed: {e}"))?;

    progress.at("the models".into());
    let mut places = options.places.clone();
    places.extend(models_dir.as_ref().map(|dir| dir.root().to_owned()).filter(|dir| dir.is_dir()));
    let looked: Vec<String> = places.iter().map(|place| place.display().to_string()).collect();
    say(&format!("looking in {} and below", looked.join(", ")));
    let found = tokio::task::spawn_blocking(move || found::search(&places))
        .await
        .map_err(|e| format!("the search for models failed: {e}"))?;
    progress.report.models = models_found(&found, &[]);
    progress.report.passed_over = found.passed_over.clone();

    drive_test(options, &found, &mut progress).await;
    progress.report.recommendations = recommendations(options, &mut progress).await;

    // After the recommendations: a model that is missing is pointed to the quant recommended here.
    progress.report.models = models_found(&found, &progress.report.recommendations);
    for model in &progress.report.models {
        say(&found_line(model, &progress.report.recommendations));
    }

    kernel_checks(options, &mut progress).await;

    correctness(options, &mut progress).await;

    for role in [Role::Dense, Role::FlashNext, Role::Qwen4] {
        let run = benchmark(options, &plan, &found, role, &mut progress).await;
        progress.report.benchmarks.push(run);
    }

    progress.report.step = None;
    progress.report.result = verdict(&progress.report).0;
    progress.save()?;
    print!("{}", report::summary(&progress.report));
    say(&format!("wrote {} and {}", options.out.display(), summary_path(&options.out).display()));
    Ok(progress.report)
}

/// What the terminal says of a model after the search: its first file, or that it is missing.
/// `recommendations` say which quant of a model by name is the one to get.
fn found_line(model: &ModelFound, recommendations: &[Recommendation]) -> String {
    match model.files.first() {
        Some(file) => format!("{}: {}", model.name, file.path.display()),
        None => format!(
            "{}: not found; it is skipped ({})",
            model.name,
            found::how_to_get(model.role, recommendations)
        ),
    }
}

/// What was found of each model, with where to get it: for a model by name the first file of the
/// quant that `recommendations` give for the machine.
fn models_found(found: &Found, recommendations: &[Recommendation]) -> Vec<ModelFound> {
    Role::ALL
        .iter()
        .map(|&role| ModelFound {
            role,
            name: role.name(),
            files: found.of(role).into_iter().cloned().collect(),
            source: role.source(),
            download: found::download(role, recommendations),
        })
        .collect()
}

/// Writes the JSON file and the summary beside it.
fn write(out: &Path, report: &Report) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report).map_err(|e| format!("the report: {e}"))?;
    std::fs::write(out, json + "\n").map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    let md = summary_path(out);
    std::fs::write(&md, report::summary(report))
        .map_err(|e| format!("cannot write {}: {e}", md.display()))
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

/// The version in `ares v<version> (<commit>, <date>)`, the line of a release; `None` for the
/// line of any other build, `ares <commit> (<date>)`.
fn version_of(info: &str) -> Option<String> {
    let (name, inside) = info.strip_prefix("ares v")?.split_once(" (")?;
    inside.contains(", ").then(|| name.to_owned())
}

/// The commit in `ares <tag> (<commit>, <date>)` (a release) or `ares <commit> (<date>)`.
fn commit_of(info: &str) -> Option<String> {
    let (name, inside) = info.split_once(" (")?;
    let commit = match inside.split_once(',') {
        Some((commit, _)) => commit,
        None => name.strip_prefix("ares ")?,
    }
    .trim();
    (!commit.is_empty() && commit != "unknown").then(|| commit.to_owned())
}

/// The result and the problems of a report.
fn verdict(report: &Report) -> (&'static str, Vec<String>) {
    let mut problems = Vec::new();
    // A device the server would not serve on is no part of the verdict.
    for check in report.kernels.iter().filter(|check| check.not_used.is_none()) {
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
    // The kernels alone do not make a pass: no model ran on the machine then.
    let ran = report.correctness.iter().any(|c| c.status == "passed");
    let result = if !problems.is_empty() {
        "failed"
    } else if ran {
        "passed"
    } else {
        "incomplete"
    };
    (result, problems)
}

/// The drive of the first place and those of `--model-copy`, each read through the largest model
/// file there, and then all at once.
async fn drive_test(options: &Options, found: &Found, progress: &mut Progress<'_>) {
    let Some(place) = options.places.first() else { return };
    let amount = match options.mode {
        Mode::Quick => drive::Amount { sequential: 1 << 30, random: 256 << 20 },
        Mode::Full => drive::Amount { sequential: 4 << 30, random: 1 << 30 },
    };
    let mut places = vec![drive_place(place, &found.candidates)];
    places.extend(options.copies.iter().map(|copy| drive::place_of_copy(copy)));
    let mut drives = Vec::new();
    for (dir, file) in places.clone() {
        progress.at(format!("the drive of {}", dir.display()));
        let test = move || drive::test(&dir, file.as_deref(), amount);
        drives.extend(tokio::task::spawn_blocking(test).await.ok());
    }
    let files: Vec<PathBuf> = places.into_iter().filter_map(|(_, file)| file).collect();
    if files.len() > 1 {
        progress.at("the drives together".into());
        let test = move || drive::together(&files, amount.random);
        progress.report.together =
            tokio::task::spawn_blocking(test).await.ok().and_then(Result::ok);
    }
    let mut drives = drives.into_iter();
    progress.report.drive = drives.next();
    progress.report.copies = drives.collect();
}

/// What Ares recommends on the machine for each model by name, by its facts and
/// the drive test. No device is opened and nothing is fetched.
async fn recommendations(options: &Options, progress: &mut Progress<'_>) -> Vec<Recommendation> {
    progress.at("the quants of the models by name".into());
    let load = options.load_options();
    let drive = progress.report.drive.as_ref().map_or_else(DriveFacts::default, |drive| {
        let random = drive.random.as_ref().map(|rate| rate.bytes_per_second);
        DriveFacts { rotational: drive.rotational, random }
    });
    let all = tokio::task::spawn_blocking(move || {
        let machine = Surveyed { drive, ..Surveyed::survey(&load, None) };
        let models = ares_hub::table::models().iter();
        models.map(|named| recommend(named, &machine, &load)).collect::<Vec<_>>()
    });
    let all = all.await.unwrap_or_default();
    for found in &all {
        say(&format!(
            "{}: {}",
            found.title,
            match found.quant {
                Some(quant) => format!("{quant} is recommended here ({})", found.why),
                None => format!("no quant is recommended here: {}", found.why),
            }
        ));
    }
    all
}

/// The directory of `place` as an absolute path, and the largest model file in it.
fn drive_place(place: &Path, candidates: &[Candidate]) -> (PathBuf, Option<PathBuf>) {
    // A file's directory; a bare file name's parent is "", which is the current one.
    let parent = if place.is_dir() { place } else { place.parent().unwrap_or(Path::new("")) };
    let file = candidates
        .iter()
        .filter(|c| c.path.parent() == Some(parent))
        .max_by_key(|c| c.bytes)
        .map(|c| c.path.clone());
    let dir = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
    (std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_owned()), file)
}

/// A device of the kernel check: its backend, ordinal and name, why it is skipped, and why the server
/// would not use it.
type Probe = (&'static str, u32, String, Option<String>, Option<String>);

/// Of the devices of CUDA and of HIP, each with its backend and why the check does not run it:
/// this build does not, or the check runs the other vendor's ([`machine::native_of`]).
fn native_devices<'a>(
    machine: &'a Machine,
    options: &Options,
) -> Vec<(&'static str, &'a machine::CudaDevice, Option<String>)> {
    let wanted = |ordinal: u32| options.devices.as_ref().is_none_or(|list| list.contains(&ordinal));
    let native = machine.native;
    let other = if native == Backend::Cuda { Backend::Hip } else { Backend::Cuda };
    let mut found: Vec<_> = machine
        .devices_of(native)
        .iter()
        .filter(|d| wanted(d.ordinal))
        .map(|d| (native.option(), d, d.refused.clone()))
        .collect();
    // `--devices` names the native ones: it leaves none of the others.
    if options.devices.is_none() {
        found.extend(machine.devices_of(other).iter().map(|d| {
            let why = format!(
                "one process runs CUDA's devices or HIP's, and this check runs {}'s: --devices {} \
                 checks this one",
                native.name(),
                other.device_name(d.ordinal)
            );
            (other.option(), d, Some(d.refused.clone().unwrap_or(why)))
        }));
    }
    found
}

/// Why the server does not serve on the device `d` of HIP: it is the processor's GPU beside a card.
fn beside_a_card(machine: &Machine, d: &machine::CudaDevice) -> Option<String> {
    let card = machine.devices_of(Backend::Hip).iter().any(|other| !other.integrated);
    (d.integrated && card).then(|| machine::BESIDE_DISCRETE.to_owned())
}

/// The kernel check on every CUDA (or HIP) device this build runs and every Vulkan device, of
/// those `--devices` leaves (it names CUDA devices; a Vulkan device that is one of them by
/// UUID follows it), one device at a time, each named as the step before it runs.
async fn kernel_checks(options: &Options, progress: &mut Progress<'_>) {
    let machine = &progress.report.machine;
    let mut devices: Vec<Probe> = native_devices(machine, options)
        .into_iter()
        .map(|(backend, d, skipped)| {
            (backend, d.ordinal, d.name.clone(), skipped, beside_a_card(machine, d))
        })
        .collect();
    // A device the server would not serve on is still checked, and its result kept apart.
    let listed = machine.vulkan.listed(options.devices.as_deref());
    devices.extend(listed.iter().map(|d| {
        let why = d.unusable.clone().or_else(|| d.quantized_unsupported.clone());
        let why = why.map(|why| format!("the engine's kernels do not run here: {why}"));
        let not_used = passed_over(d, &listed).map(str::to_owned);
        ("vulkan", d.ordinal, d.name.clone(), why, not_used)
    }));
    for (backend, ordinal, name, skipped, not_used) in devices {
        let mut check = KernelCheck {
            backend,
            device: ordinal,
            name: name.clone(),
            status: "skipped",
            reason: skipped,
            not_used: not_used.clone(),
            activations_exact: None,
            types: Vec::new(),
        };
        if check.reason.is_none() {
            progress.at(format!("kernels: {backend} device {ordinal} ({name})"));
            let run = move || {
                kernel_check(&mut check);
                check
            };
            check = match tokio::task::spawn_blocking(run).await {
                Ok(check) => check,
                Err(error) => KernelCheck {
                    backend,
                    device: ordinal,
                    name,
                    status: "error",
                    reason: Some(format!("the check stopped: {error}")),
                    not_used,
                    activations_exact: None,
                    types: Vec::new(),
                },
            };
        }
        progress.report.kernels.push(check);
    }
}

/// Opens the device of `check` on its backend and runs the kernel check there.
fn kernel_check(check: &mut KernelCheck) {
    let ordinal = check.device;
    let opened = match check.backend {
        "cuda" | "hip" => ares_cuda::Device::open(ordinal, ares_cuda::Wait::Block)
            .map(|device| kernels::check::<ares_gpu::Cuda>(&device, check))
            .map_err(|e| e.to_string()),
        _ => ares_vulkan::Device::open(ordinal)
            .map(|device| {
                kernels::check::<ares_gpu::Vulkan>(&device, check);
                // A Vulkan device is never destroyed: the NVIDIA driver crashes when one
                // is while its compiler threads still work, and the process ends with
                // `_exit` (see `main.rs`).
                std::mem::forget(device);
            })
            .map_err(|e| e.to_string()),
    };
    if let Err(error) = opened {
        check.status = "error";
        check.reason = Some(format!("the device does not open: {error}"));
    }
}

/// The options of a model as the check loads it.
fn model_options(file: &Path, options: &Options, context: u32) -> ModelOptions {
    let mut model = ModelOptions::default();
    model.load.model = file.to_owned();
    model.load.devices = options.devices.clone();
    // As a server would choose without it, but where the check was asked for HIP.
    model.load.backend = options.backend.filter(|b| *b == Backend::Hip);
    model.load.ram = options.ram;
    model.load.context = Some(context);
    model.load.parallel = Some(1);
    model
}

/// A placement of the correctness run: the backend, its devices, the split.
type Placement = (&'static str, Vec<u32>, SplitKind);

/// The placements of the correctness run on the devices of `native` (`cuda` or `hip`) this build
/// runs (each alone, then all of them in a tensor split and in a layer split) and
/// on the Vulkan devices (each alone, then `cards`, those of them that are a
/// GPU of their own, in a layer split).
fn placements(
    (native, devices): (&'static str, &[u32]),
    vulkan: &[u32],
    cards: &[u32],
) -> Vec<Placement> {
    let mut placements: Vec<Placement> =
        devices.iter().map(|&d| (native, vec![d], SplitKind::Single)).collect();
    if devices.len() >= 2 {
        placements.push((native, devices.to_vec(), SplitKind::Tensor));
        placements.push((native, devices.to_vec(), SplitKind::Layer));
    }
    placements.extend(vulkan.iter().map(|&d| ("vulkan", vec![d], SplitKind::Single)));
    if cards.len() >= 2 {
        placements.push(("vulkan", cards.to_vec(), SplitKind::Layer));
    }
    placements
}

/// Of the Vulkan devices `ordinals`, one for each GPU: a GPU that two drivers list is two devices
/// (told by its PCI address), which a split would load twice.
fn cards_of(devices: &[&VulkanDevice], ordinals: &[u32]) -> Vec<u32> {
    let mut seen: Vec<&str> = Vec::new();
    let mut cards = Vec::new();
    for device in devices.iter().filter(|d| ordinals.contains(&d.ordinal)) {
        if let Some(pci) = device.pci.as_deref() {
            if seen.contains(&pci) {
                continue;
            }
            seen.push(pci);
        }
        cards.push(device.ordinal);
    }
    cards
}

/// Sets `model` to load on `backend` (`cuda`, `hip` or `vulkan`), as `--backend` names it: the
/// devices of a placement are that backend's ordinals.
fn on_backend(model: &mut ModelOptions, backend: &str) {
    model.load.backend = Backend::of_option(backend);
}

/// The Vulkan devices of the correctness run, of `devices` (those `--devices` leaves), each with
/// why it is skipped where it is: a device the engine cannot open or whose weight kernels,
/// attention or sampler cannot run there (every load builds the sampler), with that reason, and
/// an integrated GPU beside a discrete one, which the server passes over ([`passed_over`]).
fn vulkan_placements(devices: &[&VulkanDevice]) -> Vec<(u32, Option<String>)> {
    devices
        .iter()
        .map(|d| {
            let why = d
                .unusable
                .as_ref()
                .map(|why| format!("the engine cannot use the device: {why}"))
                .or_else(|| {
                    let lacks =
                        d.quantized_unsupported.as_ref().or(d.attention_unsupported.as_ref());
                    lacks.map(|why| format!("the engine's kernels do not run here: {why}"))
                })
                .or_else(|| {
                    d.sampler_unsupported
                        .as_ref()
                        .map(|why| format!("the engine's sampler does not run here: {why}"))
                })
                .or_else(|| passed_over(d, devices).map(str::to_owned));
            (d.ordinal, why)
        })
        .collect()
}

/// The names of the devices `ordinals` of `backend`, for the rows of the correctness run.
fn device_names(machine: &Machine, backend: &str, ordinals: &[u32]) -> Vec<String> {
    let name = |ordinal: u32| match backend {
        "cuda" | "hip" => Backend::of_option(backend)
            .and_then(|b| machine.devices_of(b).iter().find(|d| d.ordinal == ordinal))
            .map(|d| &d.name),
        _ => machine.vulkan.devices.iter().find(|d| d.ordinal == ordinal).map(|d| &d.name),
    };
    ordinals.iter().filter_map(|&ordinal| name(ordinal).cloned()).collect()
}

fn split_name(split: SplitKind) -> &'static str {
    match split {
        SplitKind::Single => "single",
        SplitKind::Tensor => "tensor",
        SplitKind::Layer => "layer",
    }
}

/// The synthetic `qwen35` file of the correctness run and the directory that
/// holds it; the directory is removed when the guard is dropped, also when a
/// panic leaves the run.
struct CorrectnessModel {
    dir: PathBuf,
    path: PathBuf,
}

impl Drop for CorrectnessModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A synthetic `qwen35` file for the correctness run, written into a fresh
/// directory of its own in the temporary directory. The directory is made by
/// `create_dir` under a nonce, never by `create_dir_all`, so an existing entry
/// (such as a symbolic link) is not taken over.
fn synthetic_correctness_model() -> Result<CorrectnessModel, String> {
    let mut unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut dir = None;
    for _ in 0..16 {
        let candidate =
            std::env::temp_dir().join(format!("ares-self-check-{}-{unique}", std::process::id()));
        unique = unique.wrapping_add(1);
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => {
                dir = Some(candidate);
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!("cannot make {}: {error}", candidate.display()));
            }
        }
    }
    let dir = dir.ok_or_else(|| "cannot make a temporary directory for the model".to_owned())?;
    let path = dir.join("synthetic-qwen35.gguf");
    let shape = ares_model::qwen35::synthetic::Shape::served();
    let bytes = ares_model::qwen35::synthetic::Synthetic::new(shape).bytes();
    if let Err(error) = std::fs::write(&path, bytes) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!("cannot write {}: {error}", path.display()));
    }
    Ok(CorrectnessModel { dir, path })
}

/// The correctness run, each placement written into the report as it ends.
async fn correctness(options: &Options, progress: &mut Progress<'_>) {
    let machine = &progress.report.machine;
    let mut checks = Vec::new();
    let skipped = |backend, devices: Vec<u32>, reason: String| Check {
        names: device_names(machine, backend, &devices),
        backend,
        devices,
        placement: "single",
        status: "skipped",
        reason: Some(reason),
        load_seconds: None,
        judged: None,
    };
    let native = machine.native.option();
    let mut runnable = Vec::new();
    for (backend, device, why) in native_devices(machine, options) {
        match why.or_else(|| beside_a_card(machine, device)) {
            Some(why) => checks.push(skipped(backend, vec![device.ordinal], why)),
            None => runnable.push(device.ordinal),
        }
    }
    let listed = machine.vulkan.listed(options.devices.as_deref());
    let mut vulkan = Vec::new();
    for (ordinal, why) in vulkan_placements(&listed) {
        match why {
            Some(why) => checks.push(skipped("vulkan", vec![ordinal], why)),
            None => vulkan.push(ordinal),
        }
    }
    let planned = placements((native, &runnable), &vulkan, &cards_of(&listed, &vulkan));
    if planned.is_empty() {
        progress.report.correctness = checks;
        return;
    }
    let small = match synthetic_correctness_model() {
        Ok(model) => model,
        Err(why) => {
            if !runnable.is_empty() || vulkan.is_empty() {
                checks.push(skipped(native, runnable, why.clone()));
            }
            if !vulkan.is_empty() {
                checks.push(skipped("vulkan", vulkan, why));
            }
            progress.report.correctness = checks;
            return;
        }
    };
    progress.report.correctness = checks;
    say(&format!("the synthetic qwen35 correctness model is {}", small.path.display()));

    // Every placement answers first; the reference reads the answers after,
    // when no model holds the devices.
    let mut answered = Vec::new();
    for (backend, devices, split) in planned {
        let mut model = model_options(&small.path, options, 4096);
        model.load.devices = Some(devices.clone());
        model.load.split = Some(split);
        model.load.drafters = Some(Vec::new());
        let mut check = Check {
            backend,
            names: device_names(&progress.report.machine, backend, &devices),
            devices: devices.clone(),
            placement: split_name(split),
            status: "error",
            reason: None,
            load_seconds: None,
            judged: None,
        };
        on_backend(&mut model, backend);
        progress.at(format!(
            "correctness: the small model on {backend} devices {devices:?}, {} placement",
            split_name(split)
        ));
        match serve::serve(model).await {
            Ok(served) => {
                check.load_seconds = Some(served.load_seconds);
                let reply = correct::ask(&served.client, &served.id).await;
                served.close().await;
                match reply {
                    // Answered: judged below, against the reference.
                    Ok(reply) => {
                        check.status = "running";
                        answered.push((progress.report.correctness.len(), reply));
                    }
                    Err(error) => check.reason = Some(error),
                }
            }
            Err(error) => check.reason = Some(format!("the load failed: {error}")),
        }
        progress.report.correctness.push(check);
    }

    // The reference's rows for each distinct answer: the placements mostly answer alike.
    type Rows = Result<Vec<Vec<f32>>, String>;
    let mut references: Vec<(Vec<u32>, Rows)> = Vec::new();
    for (index, reply) in answered {
        let rows = match references.iter().find(|(tokens, _)| *tokens == reply.tokens) {
            Some((_, rows)) => rows.clone(),
            None => {
                progress.at("correctness: the CPU reference reads the answer".into());
                let (path, given) = (small.path.clone(), reply.clone());
                let rows = tokio::task::spawn_blocking(move || correct::reference(&path, &given))
                    .await
                    .unwrap_or_else(|e| Err(format!("the reference failed: {e}")));
                references.push((reply.tokens.clone(), rows.clone()));
                rows
            }
        };
        let check = &mut progress.report.correctness[index];
        match rows {
            Ok(rows) => {
                let judged = correct::judge(&rows, &reply);
                check.status = if judged.failure.is_none() { "passed" } else { "failed" };
                check.reason = judged.failure.clone();
                check.judged = Some(judged);
            }
            Err(error) => {
                check.status = "error";
                check.reason = Some(format!("the CPU reference failed: {error}"));
            }
        }
    }
}

/// Whether a model file carries an MTP block.
fn has_mtp(file: &Path) -> bool {
    ares_gguf::Gguf::open(file).ok().is_some_and(|gguf| {
        gguf.architecture()
            .and_then(|arch| gguf.u64(&format!("{arch}.nextn_predict_layers")))
            .is_some_and(|layers| layers > 0)
    })
}

async fn benchmark(
    options: &Options,
    plan: &Plan,
    found: &Found,
    role: Role,
    progress: &mut Progress<'_>,
) -> ModelRun {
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
        let how = found::how_to_get(role, &progress.report.recommendations);
        run.skipped = Some(format!("not found: {how}"));
        return run;
    }
    let drafter = match role {
        Role::FlashNext => found.of(Role::FlashNextDrafter).first().map(|c| c.path.clone()),
        _ => None,
    };
    run.drafter_file = drafter.as_ref().map(|p| p.display().to_string());
    let mut served = None;
    for candidate in candidates {
        progress.at(format!("{}: loading {}", role.name(), candidate.path.display()));
        let mut model = model_options(&candidate.path, options, plan.context);
        if let Some(file) = &drafter {
            model.load.drafters = Some(vec![Drafter::File(file.clone())]);
        }
        // Qwen4 35B-A3B drafts with the block its file carries, which a mixture of experts
        // takes only when asked.
        if role == Role::Qwen4 && has_mtp(&candidate.path) {
            model.load.drafters = Some(vec![Drafter::Mtp]);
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
    let carries = matches!(role, Role::Dense | Role::Qwen4) && has_mtp(&file);
    let has_drafter = drafter.is_some() || carries;
    let name = role.name();
    progress.report.step = Some(format!("{name}: the scenarios"));
    if let Err(error) = progress.save() {
        say(&error);
    }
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
pub(crate) fn utc(time: SystemTime) -> String {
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
        assert_eq!(commit_of("ares v0.1.0 (607c3a8f, 2026-11-30)").as_deref(), Some("607c3a8f"));
        assert_eq!(commit_of("ares 607c3a8f (2026-11-30)").as_deref(), Some("607c3a8f"));
        assert_eq!(commit_of("ares unknown (2026-11-30)"), None);
        assert_eq!(commit_of(crate::BUILD_INFO).is_some(), !crate::BUILD_INFO.contains("unknown"));
    }

    /// The report names a version only for a release: a build of a later commit, while
    /// Cargo.toml still has the release's version, is not filed against that release.
    #[test]
    fn only_a_release_names_a_version_in_the_report() {
        let release = Build::of("ares v0.1.0 (607c3a8f, 2026-11-30)");
        assert_eq!(release.version.as_deref(), Some("0.1.0"));
        assert_eq!(release.commit.as_deref(), Some("607c3a8f"));
        let later = Build::of("ares 1a2b3c4 (2026-12-02)");
        assert_eq!((later.version, later.commit.as_deref()), (None, Some("1a2b3c4")));
        // A commit ARES_BUILD_COMMIT names may begin with a v; it is still no release.
        assert_eq!(Build::of("ares vendor-1 (2026-12-02)").version, None);
        let this = Build::of(crate::BUILD_INFO);
        let tagged = format!("ares v{} (", env!("CARGO_PKG_VERSION"));
        assert_eq!(this.version.is_some(), crate::BUILD_INFO.starts_with(&tagged), "{this:?}");
    }

    #[test]
    fn placements_cover_each_device_and_both_splits() {
        assert!(placements(("cuda", &[]), &[], &[]).is_empty());
        assert_eq!(
            placements(("cuda", &[1]), &[], &[]),
            vec![("cuda", vec![1], SplitKind::Single)]
        );
        assert_eq!(placements(("hip", &[1]), &[], &[]), vec![("hip", vec![1], SplitKind::Single)]);
        let vulkan = placements(("cuda", &[]), &[0, 1, 2], &[0, 2]);
        assert_eq!(vulkan.len(), 4);
        assert_eq!(vulkan[3], ("vulkan", vec![0, 2], SplitKind::Layer));
        // Devices 0 and 1 are one GPU under two drivers.
        let at = |ordinal, pci: &str| VulkanDevice {
            pci: Some(pci.into()),
            ..vulkan_device(ordinal, "discrete")
        };
        let (a, b, c) = (at(0, "0000:01:00.0"), at(1, "0000:01:00.0"), at(2, "0000:06:00.0"));
        assert_eq!(cards_of(&[&a, &b, &c], &[0, 1, 2]), [0, 2]);
        assert_eq!(cards_of(&[&a, &b, &c], &[1, 2]), [1, 2]);
        let two = placements(("cuda", &[0, 1]), &[0], &[0]);
        assert_eq!(two.len(), 5);
        assert_eq!(two[2], ("cuda", vec![0, 1], SplitKind::Tensor));
        assert_eq!(two[3], ("cuda", vec![0, 1], SplitKind::Layer));
        assert_eq!(two[4], ("vulkan", vec![0], SplitKind::Single));
        let mut model = ModelOptions::default();
        on_backend(&mut model, "vulkan");
        assert_eq!(model.load.backend, Some(Backend::Vulkan));
        on_backend(&mut model, "cuda");
        assert_eq!(model.load.backend, Some(Backend::Cuda));
    }

    fn hip_card(ordinal: u32) -> machine::CudaDevice {
        machine::CudaDevice {
            ordinal,
            name: format!("Radeon {ordinal}"),
            compute_capability: "gfx1201".into(),
            class: "RDNA 4".into(),
            runs: true,
            refused: None,
            vram_bytes: 16 << 30,
            multiprocessors: 32,
            memory_bus_bits: 256,
            memory_clock_mhz: 1258,
            l2_cache_bytes: 8 << 20,
            pci: "0000:03:00.0".into(),
            pcie: None,
            display: Some(true),
            others_bytes: Some(1 << 30),
            integrated: false,
            visible_vram_bytes: Some(256 << 20),
        }
    }

    /// AMD's cards are checked through HIP where the check runs HIP's devices; where it runs
    /// CUDA's they are named with the way to check them, and a report of a machine without one
    /// has no word of HIP.
    #[test]
    fn amds_cards_are_checked_through_hip() {
        let mut options = blank_options();
        let mut report = blank_report();
        assert!(!serde_json::to_string(&report).unwrap().contains("hip"));
        assert!(!report::summary(&report).contains("HIP"));
        let mut hip = report.machine.cuda.clone();
        (hip.error, hip.devices) = (None, vec![hip_card(0), hip_card(1)]);
        report.machine.hip = Some(hip);
        let found = |report: &Report, options: &Options| -> Vec<(&'static str, u32, bool)> {
            native_devices(&report.machine, options)
                .iter()
                .map(|(backend, d, why)| (*backend, d.ordinal, why.is_none()))
                .collect()
        };
        assert_eq!(found(&report, &options), [("hip", 0, false), ("hip", 1, false)]);
        let named = &native_devices(&report.machine, &options)[1].2;
        assert!(named.as_deref().unwrap().contains("--devices ROCm1"), "{named:?}");
        report.machine.native = Backend::Hip;
        assert_eq!(found(&report, &options), [("hip", 0, true), ("hip", 1, true)]);
        // The processor's GPU beside a card is checked, and its result kept apart.
        let mut igpu = hip_card(2);
        igpu.integrated = true;
        assert_eq!(beside_a_card(&report.machine, &hip_card(0)), None);
        assert!(beside_a_card(&report.machine, &igpu).is_some());
        options.devices = Some(vec![1]);
        assert_eq!(found(&report, &options), [("hip", 1, true)]);
        assert_eq!(device_names(&report.machine, "hip", &[1]), ["Radeon 1"]);
        let summary = report::summary(&report);
        assert!(summary.contains("| 0: Radeon 0 | HIP | RDNA 4 (gfx1201) |"), "{summary}");
        assert!(summary.contains("256 MiB of its memory"), "{summary}");
    }

    #[test]
    fn a_checks_vram_cap_counts_the_cards_the_check_drives() {
        let capped = |backend| Options { backend, ..blank_options() }.capped().backend;
        for asked in [Backend::Hip, Backend::Cuda, Backend::Vulkan] {
            assert_eq!(capped(Some(asked)), Some(asked));
        }
        // By itself HIP where the check drives it, else what a server takes.
        let drives_hip = machine::native_of(None) == Backend::Hip;
        assert_eq!(capped(None), drives_hip.then_some(Backend::Hip));
    }

    fn blank_options() -> Options {
        Options {
            mode: Mode::Quick,
            places: Vec::new(),
            models_dir: None,
            copies: Vec::new(),
            out: PathBuf::new(),
            ram: None,
            vram: None,
            devices: None,
            backend: None,
        }
    }

    pub(super) fn vulkan_device(ordinal: u32, kind: &'static str) -> VulkanDevice {
        VulkanDevice {
            ordinal,
            name: format!("GPU {ordinal}"),
            vendor: "AMD".into(),
            device_id: "0x7550".into(),
            kind,
            api_version: "1.4.354".into(),
            driver_version: "26.0.0".into(),
            vram_bytes: 16 << 30,
            pci: None,
            cuda_ordinal: None,
            hip_ordinal: None,
            driver_name: None,
            driver_info: None,
            subgroup_size: 64,
            subgroup_range: Some([32, 64]),
            required_subgroup: None,
            shader_float16: Some(true),
            shader_float64: Some(true),
            cooperative_matrix: Vec::new(),
            integer_dot_product: true,
            unusable: None,
            quantized_unsupported: None,
            attention_unsupported: None,
            sampler_unsupported: None,
        }
    }

    /// #138: every Vulkan device the server would choose gets a correctness row; the others are
    /// skipped with the true reason.
    #[test]
    fn the_correctness_run_takes_the_vulkan_devices_the_server_would() {
        let amd = vulkan_device(0, "discrete");
        let mut igpu = vulkan_device(1, "integrated");
        let mut old = vulkan_device(2, "discrete");
        old.quantized_unsupported = Some("it lacks the integer dot product".into());
        let mut closed = vulkan_device(3, "discrete");
        closed.unusable = Some("it implements Vulkan 1.1".into());
        let mut small = vulkan_device(4, "discrete");
        small.sampler_unsupported = Some("its workgroups have 16384 bytes".into());
        let all = [&amd, &igpu, &old, &closed, &small];
        let placed = vulkan_placements(&all);
        assert_eq!(placed[0], (0, None));
        assert!(placed[1].1.as_deref().unwrap().contains("discrete GPU beside it"));
        assert!(placed[2].1.as_deref().unwrap().contains("integer dot product"));
        assert!(placed[3].1.as_deref().unwrap().contains("Vulkan 1.1"));
        assert!(placed[4].1.as_deref().unwrap().contains("sampler does not run here"));
        // An integrated GPU alone is taken, unless its sampler cannot run (too little shared memory).
        igpu.ordinal = 0;
        assert_eq!(vulkan_placements(&[&igpu]), vec![(0, None)]);
        igpu.sampler_unsupported = Some("its workgroups have 16384 bytes".into());
        assert!(vulkan_placements(&[&igpu])[0].1.as_deref().unwrap().contains("16384 bytes"));
    }

    fn recommended(model: &'static str, quant: Option<&'static str>) -> Recommendation {
        let why = "it fits the cards".to_owned();
        Recommendation { model, title: "A model", quant, why, quants: Vec::new() }
    }

    /// #160: a model that is missing is pointed to the quant recommended for this machine, by name,
    /// and not to a fixed file.
    #[test]
    fn a_missing_model_is_pointed_to_the_quant_recommended_here() {
        let recommendations =
            [recommended("qwen3.8-27b", Some("UD-IQ3_XXS")), recommended("qwen4-35b-a3b", None)];
        let how = found::how_to_get(Role::Dense, &recommendations);
        assert!(how.contains("`ares setup`"), "{how}");
        assert!(
            how.contains(
                "--model qwen3.8-27b --quant UD-IQ3_XXS`, the quant recommended here; the files"
            ),
            "{how}"
        );
        assert!(how.contains("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF"), "{how}");
        assert!(!how.contains("Q4_K_S"), "{how}");
        // No quant runs here: it says so, with the reason.
        let none = found::how_to_get(Role::Qwen4, &recommendations);
        assert!(none.contains("no quant of qwen4-35b-a3b is recommended here: it fits"), "{none}");
        // Not asked (the recommendations are not there yet): still by name.
        let asked = found::how_to_get(Role::FlashNext, &recommendations);
        assert!(asked.contains("--model qwen3.8-flash-next"), "{asked}");
        // The MTP block is no model by name: its file, as before.
        let drafter = found::how_to_get(Role::FlashNextDrafter, &recommendations);
        assert!(
            drafter.starts_with("download mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf from "),
            "{drafter}"
        );

        // The report's file to take is the recommended quant's first file.
        let file = found::download(Role::Dense, &recommendations).unwrap();
        let named = ares_hub::table::named("qwen3.8-27b").unwrap();
        assert_eq!(file, named.quant("UD-IQ3_XXS").unwrap().files[0].path);
        assert_eq!(found::download(Role::Qwen4, &recommendations), None);
        assert_eq!(
            found::download(Role::FlashNextDrafter, &[]),
            Some("mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf")
        );

        // The line of the terminal and the reason of the benchmark say it.
        let models = models_found(&Found::default(), &recommendations);
        let dense = models.iter().find(|m| m.role == Role::Dense).unwrap();
        assert!(found_line(dense, &recommendations).contains("--quant UD-IQ3_XXS"));
        assert_eq!(dense.download, Some(file));
    }

    /// #138: on a machine with a Vulkan device and no CUDA, the correctness
    /// row names the Vulkan device, not `cuda []`.
    #[tokio::test]
    async fn a_vulkan_only_machine_names_the_vulkan_device() {
        let dir = crate::load::hub_server::scratch("selfcheck-vulkan-only");
        let out = dir.join("report.json");
        let options = Options { out: out.clone(), ..blank_options() };
        let mut report = blank_report();
        let mut device = vulkan_device(0, "discrete");
        device.unusable = Some("it implements Vulkan 1.1".into());
        report.machine.vulkan.devices = vec![device];
        let mut progress = Progress { out: &out, begun: Instant::now(), report };
        correctness(&options, &mut progress).await;
        let [check] = progress.report.correctness.as_slice() else {
            panic!("{:?}", progress.report.correctness)
        };
        assert_eq!((check.backend, check.devices.as_slice()), ("vulkan", &[0][..]));
        assert_eq!(check.names, ["GPU 0"]);
        let summary = report::summary(&progress.report);
        assert!(summary.contains("| vulkan [0] (GPU 0) single | skipped: "), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #129: a device the server would not serve on (an integrated GPU beside a discrete one) is
    /// checked, and its result is kept apart and out of the verdict.
    #[tokio::test]
    async fn a_device_the_server_passes_over_is_kept_apart_and_out_of_the_verdict() {
        let dir = crate::load::hub_server::scratch("kernels-apart");
        let out = dir.join("report.json");
        let options = Options { out: out.clone(), ..blank_options() };
        let mut report = blank_report();
        // The engine cannot open either device: nothing is asked of a driver.
        let mut discrete = vulkan_device(0, "discrete");
        discrete.unusable = Some("it implements Vulkan 1.1".into());
        let mut integrated = vulkan_device(1, "integrated");
        integrated.unusable = Some("it implements Vulkan 1.1".into());
        report.machine.vulkan.devices = vec![discrete, integrated];
        let mut progress = Progress { out: &out, begun: Instant::now(), report };
        kernel_checks(&options, &mut progress).await;
        let [first, second] = progress.report.kernels.as_slice() else { panic!("two devices") };
        assert_eq!(first.not_used, None);
        assert_eq!(second.not_used.as_deref(), Some(machine::BESIDE_DISCRETE));

        // The integrated GPU's failure is no problem of the machine; the discrete one's is.
        let mut report = progress.report;
        report.kernels[0].status = "passed";
        report.kernels[1].status = "failed";
        report.correctness.push(placement("passed"));
        assert_eq!(verdict(&report), ("passed", Vec::new()));
        report.kernels[0].status = "failed";
        let (result, problems) = verdict(&report);
        assert_eq!((result, problems.len()), ("failed", 1));
        assert!(problems[0].contains("device 0"), "{problems:?}");

        // The summary keeps it in a table of its own, and says in the GPU table that it is not used.
        report.kernels[0].status = "passed";
        let summary = report::summary(&report);
        let (used, apart) = summary.split_once("| Not used by the server").unwrap();
        assert!(used.contains("| vulkan 0: GPU 0 | passed"), "{summary}");
        assert!(apart.contains("| vulkan 1: GPU 1 | failed"), "{summary}");
        assert!(summary.contains("not used: a discrete GPU is beside it"), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #129: the summary says where the models were looked for, and why a model's files did not load.
    #[test]
    fn the_summary_names_the_places_and_the_reason_a_load_failed() {
        let mut report = blank_report();
        report.settings.places = vec!["/home/me/models".into()];
        report.settings.models_dir = Some("/home/me/.local/share/ares".into());
        report.benchmarks.push(ModelRun {
            role: Role::Dense,
            name: "Qwen3.8 27B",
            file: None,
            drafter_file: None,
            attempts: vec!["/home/me/models/a.gguf: a plan may take 9.89 GiB of a device".into()],
            skipped: Some("no file of the model loaded".into()),
            load_seconds: None,
            unload_seconds: None,
            vram: Vec::new(),
            scenarios: Vec::new(),
            drafts_exact: Vec::new(),
        });
        let summary = report::summary(&report);
        assert!(
            summary.contains(
                "Models were looked for in /home/me/models, /home/me/.local/share/ares and below."
            ),
            "{summary}"
        );
        assert!(summary.contains("**Qwen3.8 27B**: no file of the model loaded\n"), "{summary}");
        assert!(
            summary.contains("- /home/me/models/a.gguf: a plan may take 9.89 GiB of a device"),
            "{summary}"
        );
    }

    fn blank_report() -> Report {
        Report {
            schema: SCHEMA,
            kind: "ares-self-check",
            mode: Mode::Quick,
            started: utc(SystemTime::UNIX_EPOCH),
            seconds: 0.0,
            result: "running",
            step: None,
            problems: Vec::new(),
            ares: Build { info: "ares unknown (2026-11-30)", version: None, commit: None },
            settings: Settings {
                ram_bytes: None,
                vram: None,
                devices: None,
                places: Vec::new(),
                models_dir: None,
                context: 16384,
                generate: 128,
                runs: 1,
            },
            machine: machine::host(None),
            drive: None,
            copies: Vec::new(),
            together: None,
            models: Vec::new(),
            passed_over: Vec::new(),
            recommendations: Vec::new(),
            kernels: Vec::new(),
            correctness: Vec::new(),
            benchmarks: Vec::new(),
        }
    }

    fn kernel(status: &'static str) -> KernelCheck {
        KernelCheck {
            backend: "vulkan",
            device: 0,
            name: "a card".into(),
            status,
            reason: None,
            not_used: None,
            activations_exact: Some(true),
            types: Vec::new(),
        }
    }

    fn placement(status: &'static str) -> Check {
        Check {
            backend: "cuda",
            devices: vec![0],
            names: Vec::new(),
            placement: "single",
            status,
            reason: None,
            load_seconds: None,
            judged: None,
        }
    }

    #[test]
    fn a_report_passes_only_when_a_model_ran_against_the_reference() {
        // Nothing ran: incomplete.
        let mut report = blank_report();
        assert_eq!(verdict(&report).0, "incomplete");
        // The kernels alone, as on a machine with Vulkan devices only: still incomplete,
        // and the summary says what was checked.
        report.kernels.push(kernel("passed"));
        report.correctness.push(placement("skipped"));
        assert_eq!(verdict(&report).0, "incomplete");
        report.result = "incomplete";
        let summary = report::summary(&report);
        assert!(summary.contains("**Incomplete:** no model ran against the CPU reference"));
        // A placement that passed: passed.
        report.correctness.push(placement("passed"));
        assert_eq!(verdict(&report), ("passed", Vec::new()));
        // Anything failed: failed, whatever passed.
        report.kernels.push(kernel("failed"));
        let (result, problems) = verdict(&report);
        assert_eq!(result, "failed");
        assert!(problems[0].starts_with("kernels on vulkan device 0 (a card): failed"));
    }

    #[test]
    fn a_report_written_on_the_way_names_its_step() {
        let mut report = blank_report();
        report.step = Some("kernels: vulkan device 0 (a card)".into());
        let summary = report::summary(&report);
        assert!(summary.starts_with("### Ares self-check (quick): running"), "{summary}");
        assert!(summary.contains("It was at: kernels: vulkan device 0 (a card)."), "{summary}");
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["result"], "running");
        assert_eq!(json["machine"]["cuda"]["error"], machine::NOT_ASKED);
    }

    #[test]
    fn the_drive_of_a_place_is_its_directory_made_absolute() {
        let candidate = |path: &str, bytes| Candidate {
            role: Role::Dense,
            path: PathBuf::from(path),
            bytes,
            file_type: None,
            known: false,
        };
        let here = std::fs::canonicalize(".").unwrap();
        // A file named alone lies in the current directory.
        let found = [candidate("m.gguf", 5), candidate("/elsewhere/n.gguf", 9)];
        let (dir, file) = drive_place(Path::new("m.gguf"), &found);
        assert_eq!((dir, file), (here.clone(), Some(PathBuf::from("m.gguf"))));
        // A directory: the largest model file in it.
        let found = [candidate("./a.gguf", 1), candidate("./b.gguf", 3)];
        let (dir, file) = drive_place(Path::new("."), &found);
        assert_eq!((dir, file), (here, Some(PathBuf::from("./b.gguf"))));
        // A place that is not there keeps its name, and has no file to read.
        let (dir, file) = drive_place(Path::new("/no/such/dir/m.gguf"), &[]);
        assert_eq!((dir, file), (PathBuf::from("/no/such/dir"), None));
    }
}
