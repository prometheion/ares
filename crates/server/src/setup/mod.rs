//! `ares setup`: asks which model and which quant, fetches them, has the drafter written smaller and
//! chosen by one load, and writes a preset file that serves the result (`docs/user/quickstart.md`).
//!
//! It is a mode of the server, as the self-check is: the survey of the machine, the recommendation,
//! the download and the load are the server's own ([`crate::recommend`], [`DeviceLoader`]). The
//! dialogue is lines in and out, numbers and Enter, over a [`Terminal`]; what it does to the machine
//! is behind [`Steps`], so that a test scripts the one and fakes the other ([`run`]).

mod dialogue;
mod preset;
#[cfg(test)]
mod progress_tests;
#[cfg(test)]
mod tests;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use ares_core::units::Bytes;
use ares_hub::{Dir, Named, Quant, TableChoice};

pub use self::dialogue::{Ended, run};
use crate::load::DeviceLoader;
use crate::models::{AcquireError, LoadFailure, Loader, Models, SystemClock};
use crate::options::ModelOptions;
use crate::plan::{Backend, LoadOptions};
use crate::preset::Presets;
use crate::recommend::{Machine, Recommendation, recommend};

/// What `ares setup` says without a terminal, before it looks at anything.
pub const NO_TERMINAL: &str = "ares setup asks questions and needs a terminal: run it in one \
     (ssh -t, docker run -it). For a script, write the preset yourself: model = qwen3.8-27b and \
     quant = UD-Q4_K_XL in a section (docs/user/options.md)";

/// What `ares setup` takes besides its answers: facts of the machine, and where the models go.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Options {
    /// The options of a model as they were given (`--models-dir`, `--devices`, `--ram`), by their
    /// names and in their order: they hold for the load, and go into the preset.
    pub given: Vec<(&'static str, String)>,
    /// `--vram` as given: an option of the server, which the command setup prints carries.
    pub vram: Option<String>,
    /// The log of the engine, which a failure names.
    pub log: Option<PathBuf>,
}

/// Lines in and out.
pub trait Terminal {
    /// The next line typed, without its end; `None` at the end of the input.
    fn line(&mut self) -> Option<String>;
    /// Writes `text` as it is: a question ends without a newline.
    fn write(&mut self, text: &str);
}

/// What setup does to the machine.
pub trait Steps {
    /// The machine and what each model by name would be on it, for a load with `options`. Opens
    /// no device and reads no model file.
    fn survey(&mut self, options: &LoadOptions) -> Survey;
    /// Fetches what a load of `model` needs and is not there; `say` gets its progress as text.
    fn fetch(&mut self, model: &ModelOptions, say: &mut dyn FnMut(&str)) -> Result<(), String>;
    /// Loads `model` once as the server would, which chooses its drafter, and unloads it again.
    /// Returns what was chosen, a line each.
    fn load(&mut self, model: &ModelOptions) -> Result<Vec<String>, String>;
    /// The directory a preset named without one goes to.
    fn here(&self) -> PathBuf;
    /// Today, `2026-12-02`, for the first line of the preset.
    fn today(&self) -> String;
}

/// The machine as setup tells it.
#[derive(Debug, Clone)]
pub struct Survey {
    /// What the machine has, a line each.
    pub machine: Vec<String>,
    /// Why Ares runs no model here.
    pub refused: Option<String>,
    /// The models directory.
    pub dir: PathBuf,
    /// The bytes free on its drive.
    pub free: Option<u64>,
    /// The models by name, in the table's order.
    pub models: Vec<Offer>,
}

/// One model by name on the machine.
#[derive(Debug, Clone)]
pub struct Offer {
    pub named: &'static Named,
    /// What each of its quants would be here, and the one Ares recommends.
    pub recommendation: Recommendation,
    /// The quants whose files are all there and checked.
    pub here: Vec<&'static str>,
    /// The quants whose download was begun and is not done, with the bytes there.
    pub begun: Vec<(&'static str, u64)>,
}

/// The terminal of the process.
#[derive(Debug)]
pub struct Stdio;

impl Terminal for Stdio {
    fn line(&mut self) -> Option<String> {
        let mut line = String::new();
        match std::io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line.trim_end_matches(['\n', '\r']).to_owned()),
        }
    }

    fn write(&mut self, text: &str) {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(text.as_bytes());
        let _ = out.flush();
    }
}

/// The steps of the server: its survey, its loader with the one client there is, its load.
#[derive(Debug)]
pub struct DeviceSteps {
    loader: Arc<DeviceLoader>,
    runtime: tokio::runtime::Handle,
    busy: Arc<AtomicBool>,
    /// How often the line of a download is written again.
    every: Duration,
}

impl DeviceSteps {
    /// Steps that fetch and load with `loader`, whose async parts run on `runtime`.
    pub fn new(loader: Arc<DeviceLoader>, runtime: tokio::runtime::Handle) -> Self {
        Self { loader, runtime, busy: Arc::default(), every: EVERY }
    }

    /// The line of a download written again this often, for a test that cannot wait a second.
    #[cfg(test)]
    fn every(mut self, every: Duration) -> Self {
        self.every = every;
        self
    }

    /// Set while a download or the load runs: a signal then stops it ([`Loader::stop`]), and at
    /// any other time ends the process.
    pub fn busy(&self) -> Arc<AtomicBool> {
        self.busy.clone()
    }
}

/// How often the line of a download is written again.
const EVERY: Duration = Duration::from_secs(1);

impl Steps for DeviceSteps {
    fn survey(&mut self, options: &LoadOptions) -> Survey {
        let dir = match crate::names::dir(options) {
            Ok(dir) => dir,
            Err(why) => {
                return Survey {
                    machine: Vec::new(),
                    refused: Some(why.to_string()),
                    dir: PathBuf::new(),
                    free: None,
                    models: Vec::new(),
                };
            }
        };
        let machine = Machine::survey(options, Some(dir.root()));
        let models = ares_hub::table::models()
            .iter()
            .map(|named| offer(named, &machine, options, &dir))
            .collect();
        Survey {
            machine: machine_lines(&machine, &dir),
            refused: machine.refused.clone(),
            dir: absolute(dir.root()),
            free: dir.free().ok(),
            models,
        }
    }

    fn fetch(&mut self, model: &ModelOptions, say: &mut dyn FnMut(&str)) -> Result<(), String> {
        let preset = Presets::single(model.clone()).models.remove(0);
        let watched = watched(&model.load);
        let loader = self.loader.clone();
        let ram = model.load.ram;
        self.busy.store(true, Ordering::Release);
        let fetching = std::thread::spawn(move || loader.fetch(&preset, ram));
        let begun = Instant::now();
        let first = watched
            .as_ref()
            .map_or(0, |(dir, named, quant, table)| there(dir, named, quant, *table));
        let (mut said, mut last) = (false, begun);
        // The drafters that follow the model: looked for once its files are there, and again while
        // there are none, since a file with its full size may still be being checked.
        let mut drafters: Vec<DrafterDownload> = Vec::new();
        // The one the line is of.
        let mut shown = 0;
        while !fetching.is_finished() {
            std::thread::sleep(Duration::from_millis(100));
            if last.elapsed() < self.every {
                continue;
            }
            last = Instant::now();
            let Some((dir, named, quant, table)) = &watched else { continue };
            let have = there(dir, named, quant, *table);
            if have < quant.bytes_with(*table) {
                let line =
                    progress(dir, named, quant, *table, have - first.min(have), begun.elapsed());
                say(&format!("\r  {line:<72}"));
                said = true;
                continue;
            }
            // The model is whole: what is fetched now is its drafter, a file of its own.
            if drafters.is_empty() {
                drafters = crate::load::drafters_downloading(&model.load)
                    .into_iter()
                    .map(|(single, downloads)| DrafterDownload::new(single, downloads))
                    .collect();
            }
            // A download's time runs from its first bytes, not from those of the one before it.
            for drafter in drafters.iter_mut().filter(|drafter| !drafter.coming()) {
                drafter.begun = Instant::now();
            }
            // They are fetched one after another: once bytes of a later one come, those before
            // it are over, had or not.
            if let Some(coming) = drafters.iter().rposition(DrafterDownload::coming) {
                shown = shown.max(coming);
            }
            if let Some(drafter) = drafters.get_mut(shown) {
                let line = drafter.line();
                if !line.is_empty() {
                    say(&format!("\r  {line:<72}"));
                    said = true;
                }
                if drafter.done {
                    say(&format!("\n  {}\n", drafter.written()));
                    said = false;
                    shown += 1;
                }
            }
        }
        if said {
            say("\n");
        }
        let ended = fetching.join().map_err(|_| "the download failed: see the log".to_owned())?;
        self.busy.store(false, Ordering::Release);
        // Each drafter gets its word once the fetch is over, from what is there: a drafter that could
        // not be had is no failure of the fetch, and the model loads without it.
        if ended.is_ok() && !drafters.is_empty() {
            let still = crate::load::drafters_downloading(&model.load);
            for drafter in &drafters {
                if let Some(word) = drafter.ended(&still) {
                    say(&format!("  {word}\n"));
                }
            }
        }
        ended.map_err(|failure| match failure {
            LoadFailure::NoRoom(why) | LoadFailure::Failed(why) | LoadFailure::DevicesLost(why) => {
                why
            }
        })
    }

    fn load(&mut self, model: &ModelOptions) -> Result<Vec<String>, String> {
        let _inside = self.runtime.enter();
        let presets = Presets::single(model.clone());
        let id = presets.models[0].id.clone();
        let models =
            Arc::new(Models::start(presets, self.loader.clone(), Arc::new(SystemClock::default())));
        let begun = SystemTime::now();
        self.busy.store(true, Ordering::Release);
        let loaded = self.runtime.block_on(models.wait_loaded(&id));
        self.runtime.block_on(models.shutdown());
        self.busy.store(false, Ordering::Release);
        match loaded {
            Ok(()) => {}
            Err(AcquireError::Failed { reason, .. } | AcquireError::Restarting { reason }) => {
                return Err(reason);
            }
            Err(other) => return Err(format!("{other:?}")),
        }
        let dir = crate::names::dir(&model.load).map_err(|e| e.to_string())?;
        Ok(crate::load::drafters_chosen(&dir, begun))
    }

    fn here(&self) -> PathBuf {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    fn today(&self) -> String {
        crate::selfcheck::utc(SystemTime::now())[..10].to_owned()
    }
}

/// What a model by name would be on `machine`, and what of it is there.
fn offer(named: &'static Named, machine: &Machine, options: &LoadOptions, dir: &Dir) -> Offer {
    let mut options = options.clone();
    options.named = Some(named);
    Offer {
        named,
        recommendation: recommend(named, machine, &options),
        here: named.quants.iter().filter(|quant| dir.has(named, quant)).map(|q| q.name).collect(),
        begun: named
            .quants
            .iter()
            .filter_map(|quant| Some((quant.name, dir.begun(named, quant)?)))
            .collect(),
    }
}

/// The machine in lines: each device a load would use, the RAM, the models directory.
fn machine_lines(machine: &Machine, dir: &Dir) -> Vec<String> {
    let names = match machine.backend {
        Backend::Cuda => ares_cuda::devices().unwrap_or_default(),
        Backend::Vulkan => Vec::new(),
    };
    let mut lines = Vec::new();
    for (at, device) in machine.devices.iter().enumerate() {
        let name = names.iter().find(|info| info.ordinal == device.ordinal);
        let name = name.map_or_else(|| "a Vulkan device".to_owned(), |info| info.name.clone());
        let peers = if machine.peers && at == 1 { ", each reaches the other's memory" } else { "" };
        lines.push(format!(
            "  {}  {name}, {} ({} for a model){peers}",
            device.ordinal,
            Bytes(device.total),
            Bytes(device.room)
        ));
    }
    let mut last = String::from("  ");
    if let Some(ram) = machine.ram {
        last += &format!("RAM {}; ", Bytes(ram));
    }
    last += &format!("models in {}", absolute(dir.root()).display());
    match (dir.free(), machine.drive.rotational) {
        (Ok(free), Some(true)) => last += &format!(" ({} free, a drive that turns)", Bytes(free)),
        (Ok(free), _) => last += &format!(" ({} free)", Bytes(free)),
        (Err(_), _) => {}
    }
    lines.push(last);
    lines
}

/// `path` from the root, where it can be made so.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_owned())
}

/// The files a fetch of `options` brings, to be watched: none for a model by path. The quant's
/// files, with the n-gram table `--ngram-table` names in place of its own.
fn watched(options: &LoadOptions) -> Option<(Dir, &'static Named, &'static Quant, TableChoice)> {
    let named = options.named?;
    let dir = crate::names::dir(options).ok()?;
    let quant = crate::names::quant(options, named, &dir).ok()??;
    Some((dir, named, quant, crate::names::table_choice(options, named)))
}

/// The bytes of `file` there now: all of it, or the part of it as far as it is written.
fn file_there(dir: &Dir, named: &Named, file: &ares_hub::File) -> u64 {
    match std::fs::metadata(dir.path(&named.source, file)) {
        Ok(found) if found.len() == file.bytes => file.bytes,
        _ => std::fs::metadata(dir.part(&named.source, file)).map_or(0, |part| part.len()),
    }
}

/// The bytes of `quant` with `table` there now, the part of a download as far as it is written.
fn there(dir: &Dir, named: &Named, quant: &Quant, table: TableChoice) -> u64 {
    let files = quant.files_with(table);
    files.iter().map(|file| file_there(dir, named, file)).sum::<u64>().min(quant.bytes_with(table))
}

/// The line of the model's download: `Qwen3.8 27B UD-Q4_K_XL, 1 file   42 %   6.90 GiB of
/// 16.45 GiB   88.1 MiB/s   1 min 52 s left`, and of a quant in parts `Qwen3.8 Flash-Next
/// UD-IQ3_XXS, file 3 of 4   ...`, the part that is being fetched now. `fetched` is what came since
/// the line began, in `time`.
fn progress(
    dir: &Dir,
    named: &Named,
    quant: &Quant,
    table: TableChoice,
    fetched: u64,
    time: Duration,
) -> String {
    let have = there(dir, named, quant, table);
    let files = quant.files_with(table);
    let whole = files.iter().take_while(|f| file_there(dir, named, f) == f.bytes).count();
    let label = quant_label(named, quant, files.len(), whole + 1);
    rate_line(&label, have, quant.bytes_with(table), fetched, time)
}

/// `Qwen3.8 Flash-Next UD-IQ3_XXS, file 3 of 4`: the quant and the part being fetched, counted
/// from 1; `Qwen3.8 27B UD-Q4_K_XL, 1 file` where it is one file.
fn quant_label(named: &Named, quant: &Quant, count: usize, part: usize) -> String {
    match count {
        1 => format!("{} {}, 1 file", named.title, quant.name),
        _ => format!("{} {}, file {} of {count}", named.title, quant.name, part.min(count)),
    }
}

/// `label   42 %   6.90 GiB of 16.45 GiB   88.1 MiB/s   1 min 52 s left`.
fn rate_line(label: &str, have: u64, bytes: u64, fetched: u64, time: Duration) -> String {
    let rate = fetched as f64 / time.as_secs_f64().max(1e-3);
    let left = match rate {
        rate if rate >= 1.0 => {
            format!("{} left", minutes((bytes.saturating_sub(have) as f64 / rate) as u64))
        }
        _ => "waiting".to_owned(),
    };
    format!(
        "{label}   {:.0} %   {} of {}   {}/s   {left}",
        100.0 * have as f64 / bytes.max(1) as f64,
        Bytes(have),
        Bytes(bytes),
        Bytes(rate as u64),
    )
}

/// The download of a drafter's file, which comes after the model's files and has a line of its own.
struct DrafterDownload {
    file: &'static ares_hub::File,
    source: &'static ares_hub::Source,
    downloads: Dir,
    /// The last look before its bytes came.
    begun: Instant,
    /// The bytes there when the line began.
    first: u64,
    /// Whether its file is whole, and the line says that it is written next.
    done: bool,
}

impl DrafterDownload {
    fn new(single: &'static ares_hub::Single, downloads: Dir) -> Self {
        let first = downloads.there(&single.source, &single.file);
        Self {
            file: &single.file,
            source: &single.source,
            downloads,
            begun: Instant::now(),
            first,
            done: false,
        }
    }

    fn name(&self) -> &str {
        self.file.path.rsplit('/').next().unwrap_or(self.file.path)
    }

    /// Whether bytes of it came since the line began.
    fn coming(&self) -> bool {
        self.downloads.there(self.source, self.file) > self.first
    }

    /// The line of its download now; it is done when its file is whole.
    fn line(&mut self) -> String {
        let have = self.downloads.there(self.source, self.file);
        if have >= self.file.bytes {
            self.done = true;
            return String::new();
        }
        let label = format!("the drafter {}", self.name());
        let fetched = have - self.first.min(have);
        rate_line(&label, have, self.file.bytes, fetched, self.begun.elapsed())
    }

    /// What is said when the fetch is over, with `still` the drafters that are not there (written):
    /// that this one is not, or that it was fetched and written between two lines; nothing where its
    /// line already said it was downloaded and it is written.
    fn ended(&self, still: &[(&'static ares_hub::Single, Dir)]) -> Option<String> {
        let name = self.name();
        if still.iter().any(|(single, _)| single.file.path == self.file.path) {
            return Some(format!(
                "the drafter {name}: not fetched, see the log; the model loads without it"
            ));
        }
        (!self.done)
            .then(|| format!("the drafter {name}: fetched and written in four and two bits"))
    }

    /// What is said when its file is whole.
    fn written(&self) -> String {
        format!("the drafter {}: downloaded, now written in four and two bits", self.name())
    }
}

/// `95` as `1 min 35 s`.
fn minutes(seconds: u64) -> String {
    match (seconds / 3600, seconds / 60 % 60, seconds % 60) {
        (0, 0, s) => format!("{s} s"),
        (0, m, s) => format!("{m} min {s} s"),
        (h, m, _) => format!("{h} h {m} min"),
    }
}
