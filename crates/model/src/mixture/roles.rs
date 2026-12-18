//! What the devices that share every layer do, measured when the model is placed (the owner's
//! rule of 2026-11-22: no option).
//!
//! The device that holds the streams (the mixer) runs every stream mixer, the routers, the
//! attention layers and the head. The others, its workers, either compute shares of the
//! recurrent heads (by their read speeds, `placement::worker_shares`) and the first of them
//! the shared expert besides the experts each owns ([`TensorChoice::core_share`] below 1), or
//! hold experts only and the mixer computes every dense part. A share takes work off the mixer
//! in a decode step; it costs an exchange per recurrent layer, and in a wide step the workers'
//! time for their heads, which a slower worker spends while the mixer waits. Which way is
//! faster depends on the devices, so both are timed and the faster kept. Asked for
//! (`Spread::Trial`), the split by layers is timed beside them: whether every device on every
//! layer pays is the devices' and their links' to say. It is not the default: the trial's step
//! on every layer runs faster than a session's, more than the step by layers does (on two cards
//! 40 % below a session's against 12 %), so it favours every layer.
//!
//! A trial opens the parts of each choice in turn on the empty devices, as the choice places
//! them, with every expert in a slot of zeros: a decode step and a wide step then run as they
//! run when no expert is missed, the dense parts with their real weights and the experts'
//! kernels reading as many bytes as real ones (the slots are several times the L2 cache, so
//! the reads come from memory), the exchanges and the hand-overs of a split by layers
//! included. What a trial cannot see is the experts a step misses, which the choices hold
//! about equally: experts only gives the workers the bytes of their dense shares for slots,
//! and the mixer as many fewer.
//!
//! The choice whose decode step and wide step take the least time together, each counted by
//! how much faster it is (the product of the two times), is kept: a decode step is some fifty
//! times a prompt row, so milliseconds alone would let the decode step decide what the prompts
//! pay for.
//!
//! The trial takes 3 to 4 s of a load on two devices. What it kept is remembered in a file per
//! model, cards, driver, routes and binary (the owner, 2026-11-25), in the directory of the
//! usage profiles ([`ModelOptions::roles_dir`](super::ModelOptions::roles_dir)), and measured
//! again when one of them changes, or when what it kept does not fit the devices now; without
//! a directory it is measured at every load.
//!
//! A split by layers whose bounds are not given is timed the same way
//! ([`remembered_layer_bounds`]): on two or more devices, a few splits from an even one to
//! ones that give the devices first in the order ever more of the layers, the fastest wide
//! step kept and remembered beside the roles.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::Ledger;
use ares_gguf::Gguf;
use ares_gpu::{MAX_BATCH, Route, Segment, StepRecord};

use super::Error;
use super::feed::Layout;
use super::open;
use super::part::{ExpertAt, Options, Part, StepEnv, ngram_shape};
use super::placement::{DeviceMemory, PARCELS, Placement, SHARE_ONE_CARD, TensorChoice};
use crate::blocks::rows::{HostTable, TOKEN_EMBD};
use crate::mixture::backend::prelude::*;
use crate::qwen4exp::Config;
use crate::qwen4exp::weights::Weights;
use ares_gpu::Cuda;

/// Decode steps of a trial that are not timed (the first ones after the parts
/// open), and those that are: their median counts.
const DECODE_WARM: u32 = 3;
const DECODE_TIMED: u32 = 9;

/// Wide steps of a trial: one of a few rows that is not timed (the first launches of
/// the many-row kernels), then the timed ones, of which the fastest counts.
const WIDE_WARM_ROWS: u32 = 16;
const WIDE_TIMED: u32 = 1;

/// The most rows of the trial's wide step: a step of the parts' own scratch
/// up to this.
const WIDE_ROWS: u32 = 512;

/// The slots of zeros every expert of a layer is read from are at least this
/// many times the device's L2 cache, so that the experts' kernels read from
/// memory as they do in a step.
const SLOTS_OVER_L2: u64 = 4;

/// What one choice measured.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleTime {
    /// Every device on every layer as this says; `None`: the split by layers.
    pub choice: Option<TensorChoice>,
    /// The median of the timed decode steps of one row.
    pub decode: Duration,
    /// The fastest timed wide step; `None` when the model runs no wide step.
    pub wide: Option<Duration>,
    /// A split by layers: the wide step's time on each device alone (its stage), in the
    /// order of the devices; `None` when the devices share every layer or there is one.
    pub stages: Option<Vec<Duration>>,
    /// How long opening the choice's parts took, and the whole of its trial.
    pub opened: Duration,
    pub took: Duration,
}

impl RoleTime {
    /// What the choices are compared by: the product of the decode step and
    /// the wide step, in milliseconds squared, or the decode step alone.
    pub fn cost(&self) -> f64 {
        let decode = self.decode.as_secs_f64() * 1e3;
        decode * self.wide.map_or(1.0, |w| w.as_secs_f64() * 1e3)
    }
}

/// What a trial of the workers' roles measured and kept.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleTrial {
    /// The choices that were timed.
    pub times: Vec<RoleTime>,
    /// The choices that do not fit the devices, and why.
    pub refused: Vec<(Option<TensorChoice>, String)>,
    /// The rows of the wide step (0 for none).
    pub wide_rows: u32,
    /// The choice kept; `None`: the split by layers.
    pub kept: Option<TensorChoice>,
    /// How long the trial took, parts opened and closed.
    pub took: Duration,
    /// Whether it was measured now or remembered, and where it is kept.
    pub memory: RoleMemory,
}

/// Where a trial of the workers' roles is kept between loads.
#[derive(Clone, Debug, PartialEq)]
pub enum RoleMemory {
    /// Measured now; no directory to keep it in.
    None,
    /// Read from this file: measured at an earlier load of the same model on the
    /// same cards, driver and binary.
    Remembered(PathBuf),
    /// Measured now and kept in this file.
    Written(PathBuf),
    /// Measured now; it could not be kept (why).
    NotWritten(String),
}

/// What the format of a file of a remembered trial starts with.
const MEMORY_FORMAT: &str = "ares roles 2";

/// What a trial of the bounds of a split by layers measured and kept.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerTrial {
    /// The bounds kept: the first layer of every device and the number of layers.
    pub bounds: Vec<usize>,
    /// The splits that were timed, with what each measured.
    pub times: Vec<(Vec<usize>, RoleTime)>,
    /// The splits that do not fit the devices, and why.
    pub refused: Vec<(Vec<usize>, String)>,
    /// How long the trial took, parts opened and closed.
    pub took: Duration,
    /// Whether it was measured now or remembered, and where it is kept.
    pub memory: RoleMemory,
}

/// The format of a file that keeps the bounds of a split by layers.
const LAYERS_FORMAT: &str = "ares layers 1";

/// What the first of two devices takes of the layers in the splits a trial times: an even
/// split and three uneven ones.
const LEAD_SHARES: [f64; 4] = [0.5, 0.65, 0.8, 0.9];

/// The splits by layers a trial times on `devices` devices, one for each of [`LEAD_SHARES`]:
/// each device's share of the layers is a fixed part of the share of the device before it (1,
/// 0.54, 0.25 and 0.11 times), so that two devices take those shares and more devices take
/// less the later they come in the order (the fastest first by the copy rate measured at load,
/// or the order `--devices` names). Every device keeps a layer; splits that round to the same
/// bounds are timed once. None for one device.
fn layer_candidates(layers: usize, devices: usize) -> Vec<Vec<usize>> {
    if devices < 2 {
        return Vec::new();
    }
    let mut out: Vec<Vec<usize>> = Vec::new();
    for lead in LEAD_SHARES {
        let next = (1.0 - lead) / lead;
        let shares: Vec<f64> = (0..devices).map(|d| next.powi(d as i32)).collect();
        if let Some(bounds) = super::placement::layer_bounds(layers, devices, &shares)
            && !out.contains(&bounds)
        {
            out.push(bounds);
        }
    }
    out
}

/// What the trial of a split by layers weighs a candidate by: the longest stage of its wide
/// step when the devices were timed apart, else the wide step, else the decode step.
fn layer_step(time: &RoleTime) -> Duration {
    time.stages
        .as_ref()
        .and_then(|stages| stages.iter().max().copied())
        .or(time.wide)
        .unwrap_or(time.decode)
}

/// Times the `candidates` splits by layers as [`trial`] times the roles: the parts of each,
/// every expert in a slot of zeros, a wide step of the model's rows and decode steps. Keeps
/// the split whose wide step is fastest (its decode step where the model runs no wide step).
pub(super) fn layer_trial<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Config,
    w: &Weights<'_>,
    devices: &[B::Device],
    part: &Options,
    memory: &[DeviceMemory<B::PlanConfig>],
    candidates: &[Vec<usize>],
) -> Result<LayerTrial, Error> {
    let started = Instant::now();
    let wide_rows = wide_rows(part);
    let cells = (WIDE_WARM_ROWS + wide_rows * WIDE_TIMED + DECODE_WARM + DECODE_TIMED + 1).max(256);
    let opts = Options {
        max_rows: wide_rows.max(1),
        own_rows: 0,
        logit_rows: 1,
        window_rows: 0,
        max_slots: 1,
        cells,
        pool_pages: 0,
        near_pages: None,
        host_logits: false,
        profile: None,
        prune: None,
        ..part.clone()
    };
    let mapped = gguf.reopen().map_err(|e| Error::Invalid(e.to_string()))?;
    let table = Arc::new(HostTable::mapped(Arc::new(mapped), TOKEN_EMBD)?);
    let mut times = Vec::with_capacity(candidates.len());
    let mut refused = Vec::new();
    for bounds in candidates {
        let placement = match Placement::at(c, w, part, memory, bounds) {
            Ok(placement) => placement,
            Err(e) => {
                refused.push((bounds.clone(), e.to_string()));
                continue;
            }
        };
        match time_choice::<B>(gguf, c, w, devices, &opts, memory, &placement, &table, wide_rows) {
            Ok(time) => times.push((bounds.clone(), time)),
            Err(e) if is_out_of_memory(&e) => refused.push((bounds.clone(), e.to_string())),
            Err(e) => return Err(e),
        }
    }
    let bounds = times
        .iter()
        .min_by(|a, b| layer_step(&a.1).cmp(&layer_step(&b.1)).then(a.1.decode.cmp(&b.1.decode)))
        .map(|(bounds, _)| bounds.clone())
        .unwrap_or_default();
    Ok(LayerTrial { bounds, times, refused, took: started.elapsed(), memory: RoleMemory::None })
}

/// [`layer_trial`] of the candidates of `devices`, or the bounds a trial of the same model,
/// cards, driver and binary kept in `dir` when they still fit the devices; a trial measured
/// now is written there. `None` when no split was timed.
pub(super) fn remembered_layer_bounds<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Config,
    w: &Weights<'_>,
    devices: &[B::Device],
    part: &Options,
    memory: &[DeviceMemory<B::PlanConfig>],
    dir: Option<&Path>,
) -> Result<Option<LayerTrial>, Error> {
    let candidates = layer_candidates(c.n_layer, devices.len());
    if candidates.is_empty() {
        return Ok(None);
    }
    let fits = |bounds: &[usize]| Placement::at(c, w, part, memory, bounds).is_ok();
    // A split by layers hands its rows over in host memory: its trial is the same whatever
    // the cards' routes. The name is the roles' with another extension.
    let path = dir.map(|dir| {
        dir.join(memory_name::<B>(gguf, devices, (Route::Host, &[]), wide_rows(part)))
            .with_extension("layers")
    });
    if let Some(path) = &path
        && let Some(bounds) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| remembered_bounds(&text, &candidates, fits))
    {
        return Ok(Some(LayerTrial {
            bounds,
            times: Vec::new(),
            refused: Vec::new(),
            took: Duration::ZERO,
            memory: RoleMemory::Remembered(path.clone()),
        }));
    }
    let mut trial = layer_trial::<B>(gguf, c, w, devices, part, memory, &candidates)?;
    if trial.times.is_empty() {
        return Ok(None);
    }
    if let Some(path) = &path {
        // Written beside and renamed, as the roles are: a load that reads it meanwhile finds
        // the old file or the new one, never a part.
        let written = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| {
            let tmp = path.with_extension("layers.tmp");
            std::fs::write(&tmp, unparse_layers(&trial.bounds))?;
            std::fs::rename(&tmp, path)
        });
        trial.memory = match written {
            Ok(()) => RoleMemory::Written(path.clone()),
            Err(e) => RoleMemory::NotWritten(format!("{}: {e}", path.display())),
        };
    }
    Ok(Some(trial))
}

/// The bounds a file of a remembered trial of the split by layers keeps, when it is whole, they
/// are one of the `candidates` a trial now times and they still `fit` the devices.
fn remembered_bounds(
    text: &str,
    candidates: &[Vec<usize>],
    fits: impl Fn(&[usize]) -> bool,
) -> Option<Vec<usize>> {
    parse_layers(text).filter(|bounds| candidates.contains(bounds) && fits(bounds))
}

/// The bounds of a file that keeps a trial's, when it is one: the format's line, then the
/// bounds, and nothing after them.
fn parse_layers(text: &str) -> Option<Vec<usize>> {
    let mut lines = text.lines();
    if lines.next()? != LAYERS_FORMAT {
        return None;
    }
    let bounds = lines.next()?.split(' ').map(|word| word.parse().ok()).collect::<Option<_>>()?;
    lines.next().is_none().then_some(bounds)
}

/// The text of a file that keeps the `bounds` a trial kept.
fn unparse_layers(bounds: &[usize]) -> String {
    let words: Vec<String> = bounds.iter().map(|layer| layer.to_string()).collect();
    format!("{LAYERS_FORMAT}\n{}\n", words.join(" "))
}

/// The routes of devices that share every layer: between all of them, and per device the
/// route of its exchange with the mixer (`TensorPlan::routes`).
pub(super) type Routes<'a> = (Route, &'a [Route]);

/// Times the workers' roles as [`trial`] does, or reads what a trial of the
/// same model, cards, driver, routes between the cards and binary kept in `dir`
/// when the choice it kept is of the kind asked now ([`of_the_choices`]) and fits the
/// devices now; a trial measured now is written there.
#[allow(clippy::too_many_arguments)]
pub(super) fn remembered_or_trial<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Config,
    w: &Weights<'_>,
    devices: &[B::Device],
    part: &Options,
    memory: &[DeviceMemory<B::PlanConfig>],
    choices: &[Option<TensorChoice>],
    routes: Routes<'_>,
    dir: Option<&Path>,
) -> Result<RoleTrial, Error> {
    let Some(dir) = dir else {
        return trial::<B>(gguf, c, w, devices, part, memory, choices, routes);
    };
    let path = dir.join(memory_name::<B>(gguf, devices, routes, wide_rows(part)));
    if let Some(mut kept) = std::fs::read_to_string(&path).ok().and_then(|text| parse(&text))
        && of_the_choices(&kept, choices)
        && place(c, w, part, memory, kept.kept.as_ref(), routes).is_ok()
    {
        kept.memory = RoleMemory::Remembered(path);
        return Ok(kept);
    }
    let mut trial = trial::<B>(gguf, c, w, devices, part, memory, choices, routes)?;
    if !trial.times.is_empty() {
        let written = std::fs::create_dir_all(dir).and_then(|()| {
            let tmp = path.with_extension("roles.tmp");
            std::fs::write(&tmp, unparse(&trial))?;
            std::fs::rename(&tmp, &path)
        });
        trial.memory = match written {
            Ok(()) => RoleMemory::Written(path),
            Err(e) => RoleMemory::NotWritten(format!("{}: {e}", path.display())),
        };
    }
    Ok(trial)
}

/// Whether a remembered trial answers a trial of `choices`: what it kept is one of them (the
/// split by layers where that is one, devices on every layer with a mixer one of them has),
/// and where the split by layers is one of them, it timed or refused that too. A trial of the
/// same devices asked for another mixer, asked to share every layer, or asked to time the split
/// by layers where the remembered one was asked for a tensor split, times its own (the key of
/// the file is the devices, not what was asked of them).
fn of_the_choices(remembered: &RoleTrial, choices: &[Option<TensorChoice>]) -> bool {
    let kept = remembered.kept.as_ref();
    let of_kind = choices.iter().any(|c| match (c, kept) {
        (None, None) => true,
        (Some(c), Some(kept)) => c.mixer == kept.mixer,
        _ => false,
    });
    let by_layers = || {
        let timed = remembered.times.iter().any(|t| t.choice.is_none());
        timed || remembered.refused.iter().any(|(choice, _)| choice.is_none())
    };
    of_kind && (!choices.contains(&None) || by_layers())
}

/// The rows of the trial's wide step for a model with `part`'s options (0 for none).
fn wide_rows(part: &Options) -> u32 {
    if part.own_rows() > MAX_BATCH { part.own_rows().min(WIDE_ROWS) } else { 0 }
}

/// The name of the file that keeps the trial of `devices` for the model in `gguf`:
/// a fingerprint of the model's files, of the cards (name and UUID, in order), of the
/// driver (its version and the CUDA version it implements), of this binary (its size and
/// when it was written) and of the step: the routes between the cards and the rows of the
/// wide step. The patched driver with peer access and the system's without it can report
/// the same version, so the routes are a part of their own: a trial measured with peer writes
/// is not kept for a load through host memory, nor the other way.
fn memory_name<B: MixtureGpu>(
    gguf: &Gguf,
    devices: &[B::Device],
    routes: Routes<'_>,
    wide_rows: u32,
) -> String {
    let mut key = MEMORY_FORMAT.as_bytes().to_vec();
    for part in 0..gguf.n_parts() {
        crate::files::identity(gguf.path(part as u16), &mut key);
    }
    for device in devices {
        let (name, uuid) = B::identity(device);
        key.extend_from_slice(name.as_bytes());
        key.extend_from_slice(&uuid);
    }
    let driver = std::fs::read_to_string("/proc/driver/nvidia/version").unwrap_or_default();
    key.extend_from_slice(driver.lines().next().unwrap_or_default().as_bytes());
    key.extend_from_slice(B::driver_version().as_bytes());
    if let Ok(meta) = std::env::current_exe().and_then(std::fs::metadata) {
        key.extend_from_slice(&meta.len().to_le_bytes());
        let written =
            meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        key.extend_from_slice(&written.unwrap_or_default().as_nanos().to_le_bytes());
    }
    key.extend_from_slice(&step_key(routes, wide_rows));
    memory_file_name(&key)
}

/// The step's part of a remembered trial's key: the routes between the cards (between all,
/// then each device's with the mixer) and the rows of the wide step.
fn step_key((route, routes): Routes<'_>, wide_rows: u32) -> Vec<u8> {
    let letter = |route: &Route| match route {
        Route::Peer => b'p',
        Route::Host => b'h',
    };
    let mut key: Vec<u8> = std::iter::once(&route).chain(routes).map(letter).collect();
    key.extend_from_slice(&wide_rows.to_le_bytes());
    key
}

/// The file name for `key`: two hashes of it in hex. The binary is part of every key,
/// so the hash need not stay the same from one build to the next.
fn memory_file_name(key: &[u8]) -> String {
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    let hash = |salt: u8| {
        let mut bytes = vec![salt];
        bytes.extend_from_slice(key);
        BuildHasherDefault::<DefaultHasher>::default().hash_one(&bytes)
    };
    format!("{:016x}{:016x}.roles", hash(0), hash(1))
}

/// The words of a choice in a line: four (the mixer, the core share's bits, the shared expert
/// on the mixer, the workers' shares' bits or `-` for even ones), or `layers` and three `-`.
const CHOICE_WORDS: usize = 4;

/// A choice as one line's words ([`CHOICE_WORDS`]).
fn choice_words(c: Option<&TensorChoice>) -> String {
    let Some(c) = c else { return "layers - - -".to_owned() };
    let workers = match c.worker_shares.is_empty() {
        true => "-".to_owned(),
        false => {
            let bits: Vec<String> =
                c.worker_shares.iter().map(|s| format!("{:016x}", s.to_bits())).collect();
            bits.join(",")
        }
    };
    format!("{} {:016x} {} {workers}", c.mixer, c.core_share.to_bits(), u8::from(c.shared_on_mixer))
}

/// The choice of a line's words; `Some(None)` for the split by layers.
fn parse_choice(words: &[&str]) -> Option<Option<TensorChoice>> {
    let [mixer, core, shared, workers] = words else { return None };
    if *mixer == "layers" {
        return (*core == "-" && *shared == "-" && *workers == "-").then_some(None);
    }
    let bits = |word: &str| u64::from_str_radix(word, 16).ok().map(f64::from_bits);
    Some(Some(TensorChoice {
        mixer: mixer.parse().ok()?,
        core_share: bits(core)?,
        shared_on_mixer: match *shared {
            "1" => true,
            "0" => false,
            _ => return None,
        },
        worker_shares: match *workers {
            "-" => Vec::new(),
            list => list.split(',').map(bits).collect::<Option<_>>()?,
        },
    }))
}

/// The file of a remembered trial: a line per choice timed or refused, then what
/// was kept; times in nanoseconds.
fn unparse(t: &RoleTrial) -> String {
    let ns = |d: Duration| d.as_nanos().to_string();
    let mut out = format!("{MEMORY_FORMAT}\nwide_rows {}\ntook {}\n", t.wide_rows, ns(t.took));
    for time in &t.times {
        out += &format!(
            "time {} {} {} {} {}\n",
            choice_words(time.choice.as_ref()),
            ns(time.decode),
            time.wide.map_or("-".to_owned(), ns),
            ns(time.opened),
            ns(time.took)
        );
    }
    for (choice, why) in &t.refused {
        out += &format!("refused {} {}\n", choice_words(choice.as_ref()), why.replace('\n', " "));
    }
    out + &format!("kept {}\n", choice_words(t.kept.as_ref()))
}

/// A remembered trial; `None` for a file that is not one, whole.
fn parse(text: &str) -> Option<RoleTrial> {
    let mut lines = text.lines();
    if lines.next()? != MEMORY_FORMAT {
        return None;
    }
    let ns = |s: &str| s.parse::<u64>().ok().map(Duration::from_nanos);
    let (mut wide_rows, mut took, mut kept) = (None, None, None);
    let (mut times, mut refused) = (Vec::new(), Vec::new());
    for line in lines {
        let words: Vec<&str> = line.split(' ').collect();
        match words.as_slice() {
            ["wide_rows", n] => wide_rows = Some(n.parse().ok()?),
            ["took", n] => took = Some(ns(n)?),
            ["time", rest @ ..] if rest.len() == CHOICE_WORDS + 4 => {
                let at = |i: usize| rest[CHOICE_WORDS + i];
                times.push(RoleTime {
                    choice: parse_choice(&rest[..CHOICE_WORDS])?,
                    decode: ns(at(0))?,
                    wide: if at(1) == "-" { None } else { Some(ns(at(1))?) },
                    stages: None,
                    opened: ns(at(2))?,
                    took: ns(at(3))?,
                })
            }
            ["refused", rest @ ..] if rest.len() >= CHOICE_WORDS => {
                let why = rest[CHOICE_WORDS..].join(" ");
                refused.push((parse_choice(&rest[..CHOICE_WORDS])?, why));
            }
            ["kept", rest @ ..] => kept = Some(parse_choice(rest)?),
            _ => return None,
        }
    }
    Some(RoleTrial {
        times,
        refused,
        wide_rows: wide_rows?,
        kept: kept?,
        took: took?,
        memory: RoleMemory::None,
    })
}

/// Where `choice` places the model with the options `part` on devices of `memory`: every
/// device on every layer as it says, or (`None`) a range of layers each.
fn place<C: ares_gpu::PlanConfig>(
    c: &Config,
    w: &Weights<'_>,
    part: &Options,
    memory: &[DeviceMemory<C>],
    choice: Option<&TensorChoice>,
    (route, routes): Routes<'_>,
) -> Result<Placement, ares_runtime::ModelError> {
    match choice {
        Some(choice) => Placement::tensor(c, w, part, memory, choice, route, routes),
        None => Placement::plan(c, w, part, memory),
    }
}

/// Times every choice of `choices` on `devices` (every device on every layer as a choice
/// says, the mixer the same in all, or by layers for `None`) and keeps the fastest. A choice
/// that does not fit with the model's options `part` is refused, and so is every device on
/// every layer when `devices` name one card twice ([`SHARE_ONE_CARD`]); when none is left, the
/// first is kept, and placing it says why it does not fit.
#[allow(clippy::too_many_arguments)]
pub(super) fn trial<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Config,
    w: &Weights<'_>,
    devices: &[B::Device],
    part: &Options,
    memory: &[DeviceMemory<B::PlanConfig>],
    choices: &[Option<TensorChoice>],
    routes: Routes<'_>,
) -> Result<RoleTrial, Error> {
    let started = Instant::now();
    let wide_rows = wide_rows(part);
    // A sequence of a short wide step and the decode steps, then the timed
    // wide steps after them.
    let cells = (WIDE_WARM_ROWS + wide_rows * WIDE_TIMED + DECODE_WARM + DECODE_TIMED + 1).max(256);
    let opts = Options {
        max_rows: wide_rows.max(1),
        own_rows: 0,
        logit_rows: 1,
        window_rows: 0,
        max_slots: 1,
        cells,
        pool_pages: 0,
        // The trial's few cells are all in VRAM: its parts open no far pool.
        near_pages: None,
        host_logits: false,
        profile: None,
        prune: None,
        ..part.clone()
    };
    let mapped = gguf.reopen().map_err(|e| Error::Invalid(e.to_string()))?;
    let table = Arc::new(HostTable::mapped(Arc::new(mapped), TOKEN_EMBD)?);
    let mut times = Vec::with_capacity(choices.len());
    let mut refused = Vec::new();
    let twice = super::placement::card_named_twice::<B>(devices);
    for choice in choices {
        if let (Some(_), Some(card)) = (choice, twice) {
            let why = format!("{} {}", super::placement::named_twice(card), SHARE_ONE_CARD);
            refused.push((choice.clone(), why));
            continue;
        }
        // The placement as the load will make it, with the model's options:
        // a choice that does not fit is no choice.
        let placement = match place(c, w, part, memory, choice.as_ref(), routes) {
            Ok(placement) => placement,
            Err(e) => {
                refused.push((choice.clone(), e.to_string()));
                continue;
            }
        };
        match time_choice::<B>(gguf, c, w, devices, &opts, memory, &placement, &table, wide_rows) {
            Ok(time) => times.push(RoleTime { choice: choice.clone(), ..time }),
            Err(e) if is_out_of_memory(&e) => refused.push((choice.clone(), e.to_string())),
            Err(e) => return Err(e),
        }
    }
    let kept = faster(&times).unwrap_or_else(|| choices[0].clone());
    Ok(RoleTrial {
        times,
        refused,
        wide_rows,
        kept,
        took: started.elapsed(),
        memory: RoleMemory::None,
    })
}

/// The choice of `times` that costs the least ([`RoleTime::cost`]); the first
/// of equal ones.
fn faster(times: &[RoleTime]) -> Option<Option<TensorChoice>> {
    times.iter().min_by(|a, b| a.cost().total_cmp(&b.cost())).map(|t| t.choice.clone())
}

fn is_out_of_memory(e: &Error) -> bool {
    e.is_no_room()
}

/// The median decode step and the fastest wide step of `placement`'s parts,
/// opened with `opts` and every expert in a slot of zeros.
#[allow(clippy::too_many_arguments)]
fn time_choice<B: MixtureGpu>(
    gguf: &Gguf,
    c: &Config,
    w: &Weights<'_>,
    devices: &[B::Device],
    opts: &Options,
    memory: &[DeviceMemory<B::PlanConfig>],
    placement: &Placement,
    table: &Arc<HostTable>,
    wide_rows: u32,
) -> Result<RoleTime, Error> {
    let started = Instant::now();
    let n = devices.len();
    if placement.n_devices() != n {
        return Err(Error::invalid("a trial of a placement on other devices"));
    }
    let mut ledgers: Vec<Ledger> = devices
        .iter()
        .zip(memory)
        .map(|(d, m)| Ledger::new(format!("{}{} trial", B::NAME, d.ordinal()), m.budget))
        .collect();
    let mut parts: Vec<Part<B>> = Vec::with_capacity(n);
    for (index, device) in devices.iter().enumerate() {
        let ledger = &mut ledgers[index];
        parts.push(open::open_part::<B>(c, w, opts, placement, index, device, ledger, table)?);
    }
    open::connect_all(&mut parts, placement, c)?;

    // The pools of K/V, and every expert of a layer in one of a few slots of
    // zeros: expert `e` in slot `e` modulo their number.
    let (layout, _) = Layout::new(gguf, c, w, placement, None)?;
    let n_experts = c.experts().count;
    let mut pools = Vec::with_capacity(n);
    let mut slots = Vec::with_capacity(n);
    let mut tables = Vec::with_capacity(n);
    let mut addresses: Vec<Vec<Vec<u64>>> = vec![Vec::new(); n];
    for (index, device) in devices.iter().enumerate() {
        let part = &mut parts[index];
        pools.push(B::DeviceBuffer::new(device, part.pool_bytes().max(64))?);
        part.own_pages()?;
        let layers = part.layer_range();
        let stride = layers
            .clone()
            .map(|layer| layout.specs[layout.store_layer(index, layer)].slot_bytes)
            .max()
            .unwrap_or(1)
            .max(1);
        let l2 = u64::from(device.l2_cache_bytes());
        let count = (SLOTS_OVER_L2 * l2)
            .div_ceil(stride)
            .max(2 * c.experts().used as u64)
            .min(n_experts as u64)
            .max(1);
        let pool = B::DeviceBuffer::new(device, count * stride)?;
        let stream = B::Stream::new(device)?;
        // SAFETY: the whole buffer, of this device.
        unsafe { stream.fill(pool.ptr(), 0, (count * stride) as usize)? };
        stream.synchronize()?;
        let entries: Vec<u8> = layers
            .clone()
            .flat_map(|_| (0..n_experts).flat_map(|e| ((e as u64 % count) as i32).to_le_bytes()))
            .collect();
        let table = B::DeviceBuffer::new(device, entries.len().max(64) as u64)?;
        table.write(0, &entries)?;
        let row = 4 * n_experts as u64;
        part.set_experts(
            (0..layers.len())
                .map(|i| ExpertAt {
                    table: table.ptr().offset(i as u64 * row),
                    pool: pool.ptr(),
                    far: None,
                    host: None,
                })
                .collect(),
        )?;
        addresses[index] = layers
            .enumerate()
            .map(|(i, layer)| {
                (0..n_experts as u32)
                    .map(|e| match placement.owner(layer, e) == index {
                        true => part.slot_address(i, e % count as u32),
                        false => 0,
                    })
                    .collect()
            })
            .collect();
        slots.push(pool);
        tables.push(table);
    }
    let streams: Vec<B::Stream> =
        devices.iter().map(|d| B::Stream::new(d)).collect::<Result<_, _>>()?;
    // Devices that share every layer run the mixer first, then its workers; a split by layers
    // runs the devices in turn and hands the residual over in lanes, as a session does.
    let (order, handover) = match &placement.tensor {
        Some(tensor) => {
            (std::iter::once(tensor.mixer).chain(placement.workers()).collect::<Vec<_>>(), None)
        }
        None if n > 1 => {
            let values = opts.max_rows * c.wide() as u32;
            let mesh = B::Mesh::new(devices, values)?;
            let lanes = (1..n)
                .map(|to| B::Lane::new(&mesh, to - 1, to, PARCELS as u32, values))
                .collect::<Result<Vec<_>, _>>()?;
            ((0..n).collect(), Some((mesh, lanes)))
        }
        None => ((0..n).collect(), None),
    };
    let mut run = Runner {
        c,
        parts: &mut parts,
        streams: &streams,
        pools: &pools,
        addresses: &addresses,
        shared: placement.tensor.is_some(),
        order,
        lanes: handover.as_ref().map_or(&[], |(_, lanes)| lanes.as_slice()),
        position: 0,
        step: 0,
        ngram: ngram_shape(c).map_or(0, |g| g.fetched_row_bytes()),
    };
    let opened = started.elapsed();
    let mut decode = Vec::with_capacity(DECODE_TIMED as usize);
    let mut wide = None;
    let mut stages = None;
    if wide_rows > 0 {
        run.step(WIDE_WARM_ROWS.min(wide_rows))?;
    }
    for _ in 0..DECODE_WARM {
        run.step(1)?;
    }
    for _ in 0..DECODE_TIMED {
        decode.push(run.step(1)?.0);
    }
    if wide_rows > 0 {
        for _ in 0..WIDE_TIMED {
            let (took, step_stages) = run.step(wide_rows)?;
            if wide.is_none_or(|w: Duration| took < w) {
                wide = Some(took);
                stages = step_stages;
            }
        }
    }
    decode.sort();
    Ok(RoleTime {
        choice: placement.tensor.as_ref().map(|t| t.choice.clone()),
        decode: decode[decode.len() / 2],
        wide,
        stages,
        opened,
        took: started.elapsed(),
    })
}

/// The steps of a trial on the parts of one choice.
struct Runner<'a, B: MixtureGpu = Cuda> {
    c: &'a Config,
    parts: &'a mut [Part<B>],
    streams: &'a [B::Stream],
    pools: &'a [B::DeviceBuffer],
    /// Per device and layer of its part, where each expert the device owns is (0 for the
    /// others): the tables of a wide step's round.
    addresses: &'a [Vec<Vec<u64>>],
    /// Whether the devices share every layer; otherwise each holds a range of layers.
    shared: bool,
    /// The devices in the order a step enqueues them: the mixer, then its workers; by layers,
    /// in the order of the layers.
    order: Vec<usize>,
    /// The hand-over from each device of a split by layers to the next.
    lanes: &'a [B::Lane],
    /// The next cell of the one sequence, and the steps so far.
    position: u32,
    step: u32,
    /// Bytes of n-gram table rows a row needs (0 without the block).
    ngram: u64,
}

impl<B: MixtureGpu> Runner<'_, B> {
    /// One step of `rows` rows of the sequence, timed from its first launch to
    /// the end of every device; and for a split by layers, the time of each device's stage
    /// of the wide step alone (from the arrival of its inbound residual to its last layer).
    fn step(&mut self, rows: u32) -> Result<(Duration, Option<Vec<Duration>>), Error> {
        let c = self.c;
        self.step += 1;
        // Tokens spread over the vocabulary; what they are changes no time.
        let tokens: Vec<u32> =
            (0..rows).map(|r| ((self.position + r) * 7919 + 13) % c.n_vocab as u32).collect();
        let segments =
            [Segment { row0: 0, n_rows: rows, slot: 0, pos0: self.position as i32, direct: true }];
        let record = StepRecord::new(&segments, &tokens, None, &[rows - 1])?;
        self.position += rows;
        // The rows of the n-gram table: zeros, whose decoded values are zero.
        let rows_of_table = vec![0u8; (u64::from(rows) * self.ngram) as usize];
        let per_step = 8 * (c.n_layer as u32 + 1);
        let xbase = self.step.wrapping_mul(per_step).wrapping_add(1);
        let ngram_layers: Vec<Option<usize>> = self.parts.iter().map(|p| p.ngram_layer()).collect();
        let env = |device: usize, layer: usize, inbound: Option<ares_gpu::DevicePtr>| StepEnv {
            stream: &self.streams[device],
            record: &record,
            segments: &segments,
            token: self.step,
            tokens: &tokens,
            ngram: ngram_layers[device].filter(|at| layer >= *at).map(|_| rows_of_table.as_slice()),
            inbound,
            xbase,
            pools: self.pools[device].ptr(),
            replay: &[],
        };
        let started = Instant::now();
        if self.shared {
            let (mixer, workers) = (self.order[0], &self.order[1..]);
            for &device in &self.order {
                self.parts[device].begin(&env(device, 0, None))?;
            }
            for i in 0..c.n_layer {
                for &device in &self.order {
                    self.parts[device].enqueue_layer(&env(device, i, None), i)?;
                }
                if rows > MAX_BATCH {
                    // The mixer computes its experts at once; the workers once the
                    // picks have reached the host, as in a step of the session.
                    let addresses = &self.addresses[mixer][i];
                    self.parts[mixer].experts_round(&env(mixer, i, None), i, addresses, None)?;
                    let picks = self.picks(mixer, i)?;
                    for &worker in workers {
                        let addresses = &self.addresses[worker][i];
                        let env = env(worker, i, None);
                        self.parts[worker].experts_round(&env, i, addresses, Some(&picks))?;
                    }
                }
            }
            let last = c.n_layer - 1;
            for &device in workers.iter().chain([&mixer]) {
                self.parts[device].end(&env(device, last, None))?;
            }
        } else {
            let staged = !self.shared && self.order.len() > 1 && rows > MAX_BATCH;
            let mut parcel: Option<B::Parcel> = None;
            let mut stage_events: Vec<(B::Event, B::Event)> = Vec::new();
            for (at, &device) in self.order.iter().enumerate() {
                let stream = &self.streams[device];
                let inbound = match &parcel {
                    // SAFETY: the parcel is read on this stream between here and its release
                    // below, by the copy `Part::begin` enqueues.
                    Some(parcel) => Some(unsafe { self.lanes[at - 1].receive(stream, parcel)? }),
                    None => None,
                };
                let stage_start = if staged {
                    let event = B::Event::timed(self.parts[device].device())?;
                    event.record(stream)?;
                    Some(event)
                } else {
                    None
                };
                self.parts[device].begin(&env(device, 0, inbound))?;
                if let Some(parcel) = parcel.take() {
                    self.lanes[at - 1].release(stream, parcel)?;
                }
                // A part's layers by their place in it (its n-gram layer's as well).
                for i in 0..self.parts[device].n_layers() {
                    let env = env(device, i, None);
                    self.parts[device].enqueue_layer(&env, i)?;
                    if rows > MAX_BATCH {
                        let addresses = &self.addresses[device][i];
                        self.parts[device].experts_round(&env, i, addresses, None)?;
                    }
                }
                let last = c.n_layer - 1;
                self.parts[device].end(&env(device, last, None))?;
                if let Some(start) = stage_start {
                    let end = B::Event::timed(self.parts[device].device())?;
                    end.record(stream)?;
                    stage_events.push((start, end));
                }
                if at + 1 < self.order.len() {
                    let values = rows * c.wide() as u32;
                    // SAFETY: the residual of the part holds the step's rows and is not
                    // written again before the next step.
                    parcel = Some(unsafe {
                        self.lanes[at].send_f32(stream, self.parts[device].residual(), values)?
                    });
                }
            }
            for stream in self.streams {
                stream.synchronize()?;
            }
            let stages = if staged {
                let mut stages = Vec::with_capacity(stage_events.len());
                for (start, end) in &stage_events {
                    let ms = end.elapsed_ms_since(start)?;
                    stages.push(Duration::from_secs_f64(f64::from(ms) / 1e3));
                }
                Some(stages)
            } else {
                None
            };
            return Ok((started.elapsed(), stages));
        }
        for stream in self.streams {
            stream.synchronize()?;
        }
        Ok((started.elapsed(), None))
    }

    /// The picks of layer `i` the mixer's router made, once they have reached the host.
    fn picks(&self, mixer: usize, i: usize) -> Result<Vec<u8>, Error> {
        let board = self.parts[mixer].board();
        let waiting = Instant::now();
        while !board.arrived(i)? {
            if waiting.elapsed() > Duration::from_secs(30) {
                return Err(Error::invalid(format!("the picks of layer {i} did not arrive")));
            }
            std::hint::spin_loop();
        }
        Ok(board.record(i).to_vec())
    }
}

#[cfg(test)]
mod layer_tests {
    use super::*;

    /// Two devices time an even split and the first with 65, 80 and 90 % of the layers; more
    /// devices time an even split and splits that give each device less than the one before
    /// it; every split is a split of the layers with a layer on every device.
    #[test]
    fn any_count_of_devices_times_an_even_and_three_uneven_splits() {
        assert_eq!(
            layer_candidates(40, 2),
            vec![vec![0, 20, 40], vec![0, 26, 40], vec![0, 32, 40], vec![0, 36, 40]]
        );
        // Few layers: the splits that are the same are timed once.
        assert_eq!(layer_candidates(4, 2), vec![vec![0, 2, 4], vec![0, 3, 4]]);
        assert_eq!(
            layer_candidates(40, 3),
            vec![
                vec![0, 13, 27, 40],
                vec![0, 22, 34, 40],
                vec![0, 30, 38, 40],
                vec![0, 36, 39, 40]
            ]
        );
        assert_eq!(layer_candidates(40, 4)[0], vec![0, 10, 20, 30, 40]);
        assert_eq!(layer_candidates(40, 4)[3], vec![0, 36, 38, 39, 40]);
        assert!(layer_candidates(40, 1).is_empty());
        assert!(layer_candidates(40, 0).is_empty());
        // Fewer layers than devices: no split gives every device a layer.
        assert!(layer_candidates(2, 3).is_empty());
        for devices in 2..=8 {
            for layers in devices..64 {
                let candidates = layer_candidates(layers, devices);
                assert!(!candidates.is_empty() && candidates.len() <= LEAD_SHARES.len());
                for (i, bounds) in candidates.iter().enumerate() {
                    assert_eq!(bounds.len(), devices + 1, "{bounds:?}");
                    assert_eq!((bounds[0], bounds[devices]), (0, layers), "{bounds:?}");
                    assert!(bounds.windows(2).all(|p| p[0] < p[1]), "{bounds:?}");
                    assert!(!candidates[..i].contains(bounds), "{candidates:?}");
                }
            }
        }
    }

    /// The bounds a trial kept read back as they were written; a file of another format, cut
    /// short, with words that are not layers or with more after the bounds is no trial; bounds
    /// that are not a split a trial times now, or that no longer fit the devices, are measured
    /// again.
    #[test]
    fn remembered_bounds_read_back_as_they_were_kept() {
        let candidates = layer_candidates(40, 3);
        let kept = candidates[2].clone();
        let text = unparse_layers(&kept);
        assert_eq!(text, "ares layers 1\n0 30 38 40\n");
        assert_eq!(parse_layers(&text), Some(kept.clone()));
        assert_eq!(remembered_bounds(&text, &candidates, |_| true), Some(kept.clone()));
        for broken in [
            "",
            "ares layers 1\n",
            "ares layers 0\n0 30 38 40\n",
            "ares roles 2\n0 30 38 40\n",
            "ares layers 1\n0 30 38\n",
            "ares layers 1\n0 30 x 40\n",
            "ares layers 1\n0 30 38 40 \n",
            "ares layers 1\n0 -30 38 40\n",
            "ares layers 1\n0 30 38 40\nkept\n",
        ] {
            let parsed = parse_layers(broken);
            assert!(
                parsed.as_ref().is_none_or(|b| !candidates.contains(b)),
                "{broken:?}: {parsed:?}"
            );
            assert_eq!(remembered_bounds(broken, &candidates, |_| true), None, "{broken:?}");
        }
        // Another count of devices or of layers times other splits.
        assert_eq!(remembered_bounds(&text, &layer_candidates(40, 2), |_| true), None);
        assert_eq!(remembered_bounds(&text, &layer_candidates(48, 3), |_| true), None);
        // Bounds that no longer fit are measured again.
        assert_eq!(remembered_bounds(&text, &candidates, |b| b != kept.as_slice()), None);
    }

    /// What decides whether remembered bounds still fit is the placement at them: on devices
    /// whose memory holds the even split but not the first device's larger share, a trial that
    /// kept the larger share is measured again.
    #[test]
    fn remembered_bounds_that_no_longer_fit_are_measured_again() {
        let path = std::env::temp_dir().join(format!("layers-fit-{}.gguf", std::process::id()));
        let mut synthetic = crate::qwen4exp::synthetic::Synthetic::small(1);
        (synthetic.shape.expert_ff, synthetic.shape.shared_ff) = (64, 64);
        std::fs::write(&path, synthetic.bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        let opts = Options { max_slots: 2, cells: 4096, ..Options::default() };
        let candidates = layer_candidates(c.n_layer, 2);
        let (even, most) = (candidates[0].clone(), candidates.last().unwrap().clone());
        assert_ne!(even, most, "{candidates:?}");
        let fits = |first: u64, bounds: &[usize]| {
            let memory = [first, 1 << 30].map(|budget| DeviceMemory::cuda(budget, 46));
            Placement::at(&c, &w, &opts, &memory, bounds).is_ok()
        };
        // The least memory of the first device that holds its layers of `bounds`.
        let least = |bounds: &[usize]| {
            let (mut low, mut high) = (0u64, 1 << 30);
            assert!(fits(high, bounds), "{bounds:?} fits in a GiB");
            while high - low > 1 {
                let mid = (low + high) / 2;
                if fits(mid, bounds) { high = mid } else { low = mid }
            }
            high
        };
        assert!(least(&even) < least(&most), "{even:?} against {most:?}");
        let first = least(&most) - 1;
        assert!(fits(first, &even), "the even split fits where the larger share does not");
        let text = unparse_layers(&most);
        assert_eq!(remembered_bounds(&text, &candidates, |b| fits(1 << 30, b)), Some(most));
        assert_eq!(remembered_bounds(&text, &candidates, |b| fits(first, b)), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn time(core_share: f64, decode_ms: f64, wide_ms: Option<f64>) -> RoleTime {
        RoleTime {
            choice: Some(TensorChoice {
                mixer: 0,
                core_share,
                shared_on_mixer: core_share >= 1.0,
                worker_shares: Vec::new(),
            }),
            decode: Duration::from_secs_f64(decode_ms / 1e3),
            wide: wide_ms.map(|ms| Duration::from_secs_f64(ms / 1e3)),
            stages: None,
            opened: Duration::ZERO,
            took: Duration::ZERO,
        }
    }

    /// The trial of the bounds of a split by layers keeps the split whose longest stage of a
    /// wide step is shortest, not the one whose sequential sum is.
    #[test]
    fn the_bounds_of_a_layer_split_are_weighed_by_the_longest_stage() {
        let stages = |ms: [f64; 2]| RoleTime {
            stages: Some(ms.iter().map(|ms| Duration::from_secs_f64(ms / 1e3)).collect()),
            ..time(0.0, 20.0, Some(ms[0] + ms[1]))
        };
        let even = stages([6200.0, 14300.0]);
        let uneven = stages([11100.0, 2900.0]);
        assert_eq!(layer_step(&even), Duration::from_millis(14300));
        assert_eq!(layer_step(&uneven), Duration::from_millis(11100));
        assert_eq!(
            [even, uneven].iter().min_by_key(|t| layer_step(t)).map(layer_step),
            Some(Duration::from_millis(11100))
        );
        // Without stages (one device, or devices on every layer), the wide step, else decode.
        assert_eq!(layer_step(&time(0.0, 20.0, Some(7.5))), Duration::from_micros(7500));
        assert_eq!(layer_step(&time(0.0, 20.0, None)), Duration::from_micros(20000));
    }

    /// Each kind of step counts by how much faster it is: a decode step 3 %
    /// slower is worth a wide step 27 % faster, and not one 2 % faster; a
    /// model without wide steps is decided by the decode step. The split by layers is
    /// weighed as every other choice.
    #[test]
    fn the_choice_faster_in_both_steps_together_is_kept() {
        let share = |decode, wide| time(0.75, decode, wide);
        let alone = |decode, wide| time(1.0, decode, wide);
        let layers = |decode, wide| RoleTime { choice: None, ..time(0.0, decode, wide) };
        let kept = |times: &[RoleTime]| faster(times).unwrap().map(|c| c.core_share);
        assert_eq!(kept(&[share(17.4, Some(1020.0)), alone(18.0, Some(800.0))]), Some(1.0));
        assert_eq!(kept(&[share(17.4, Some(1020.0)), alone(18.0, Some(1000.0))]), Some(0.75));
        assert_eq!(kept(&[share(17.4, None), alone(18.0, None)]), Some(0.75));
        assert_eq!(kept(&[share(18.4, None), alone(18.0, None)]), Some(1.0));
        let three = |l| [share(17.4, Some(1020.0)), alone(18.0, Some(1000.0)), l];
        assert_eq!(kept(&three(layers(19.0, Some(900.0)))), None, "17.1 against 17.7");
        assert_eq!(kept(&three(layers(19.0, Some(950.0)))), Some(0.75), "18.05 against 17.7");
        assert_eq!(faster(&[]), None);
    }

    /// A remembered trial is keyed by the devices, not by what a load asks of them: one that
    /// kept mixer 0 was taken for a load that asked for mixer 1 (before 2026-12-15), one that
    /// kept the split by layers would be for a load asked to share every layer, and one asked
    /// for a tensor split, which never timed the split by layers, answered a later trial that
    /// asks to time it (before the review of 2026-12-16).
    #[test]
    fn a_remembered_choice_answers_only_a_trial_of_its_kind() {
        let on = |mixer| Some(TensorChoice { mixer, ..time(0.5, 1.0, None).choice.unwrap() });
        let shared = [on(0), on(0).map(|c| TensorChoice { core_share: 1.0, ..c })];
        let with_layers = [shared[0].clone(), shared[1].clone(), None];
        let remembered = |kept: Option<TensorChoice>, choices: &[Option<TensorChoice>]| RoleTrial {
            times: choices
                .iter()
                .map(|c| RoleTime { choice: c.clone(), ..time(0.5, 1.0, None) })
                .collect(),
            refused: Vec::new(),
            wide_rows: 0,
            kept,
            took: Duration::ZERO,
            memory: RoleMemory::None,
        };
        // Another core share or role of the same mixer: the remembered trial chose among them.
        assert!(of_the_choices(&remembered(on(0), &shared), &shared));
        assert!(of_the_choices(&remembered(on(0), &with_layers), &with_layers));
        assert!(of_the_choices(&remembered(on(0), &with_layers), &shared));
        assert!(of_the_choices(&remembered(None, &with_layers), &with_layers));
        // A split by layers kept for a load that may take it, not for one asked to share
        // every layer; a mixer that was not asked.
        assert!(!of_the_choices(&remembered(None, &with_layers), &shared));
        assert!(!of_the_choices(&remembered(on(1), &shared), &shared));
        // A tensor split remembered from a load that asked for one never timed the split by
        // layers: a trial that times it measures its own, unless the split by layers was
        // refused then (it would be again).
        let tensor_only = remembered(on(0), &shared);
        assert!(!of_the_choices(&tensor_only, &with_layers));
        let refused = RoleTrial { refused: vec![(None, "twice".to_owned())], ..tensor_only };
        assert!(of_the_choices(&refused, &with_layers));
    }

    /// A trial written to its file reads back as it was, bit for bit, the workers' shares and
    /// the split by layers among its choices; a file that is not whole is no trial; the name
    /// changes with every part of the key, the routes between the cards among them.
    #[test]
    fn a_remembered_trial_reads_back_as_it_was_kept() {
        let mut share = time(0.6180339887, 17.4, Some(1020.5));
        share.opened = Duration::from_millis(1600);
        share.took = Duration::from_millis(2100);
        if let Some(choice) = &mut share.choice {
            choice.worker_shares = vec![0.59375, 0.40625];
        }
        let alone = time(1.0, 18.0, None);
        let layers = RoleTime { choice: None, ..time(0.0, 19.5, Some(990.25)) };
        let trial = RoleTrial {
            kept: share.choice.clone(),
            times: vec![share, alone.clone(), layers],
            refused: vec![(alone.choice, "does not fit:\nCUDA1 short".to_owned())],
            wide_rows: 512,
            took: Duration::from_millis(4150),
            memory: RoleMemory::None,
        };
        let text = unparse(&trial);
        let mut back = parse(&text).expect("a whole file");
        assert_eq!(back.refused[0].1, "does not fit: CUDA1 short");
        back.refused[0].1 = trial.refused[0].1.clone();
        assert_eq!(back, trial);
        let by_layers = RoleTrial { kept: None, ..trial.clone() };
        assert_eq!(parse(&unparse(&by_layers)).map(|t| t.kept), Some(None));
        let cut = &text[..text.rfind("kept").unwrap()];
        assert_eq!(parse(cut), None, "without what it kept");
        assert_eq!(parse(&text.replace(MEMORY_FORMAT, "ares roles 1")), None);
        let name = memory_file_name(b"model cards driver binary 512");
        assert_eq!(name, memory_file_name(b"model cards driver binary 512"));
        assert_ne!(name, memory_file_name(b"model cards driver binary 256"));
        assert!(name.ends_with(".roles") && name.len() == 32 + 6, "{name}");
        let step = |routes: Routes<'_>, rows| {
            let mut key = b"model cards driver binary".to_vec();
            key.extend_from_slice(&step_key(routes, rows));
            memory_file_name(&key)
        };
        let (peer, host) = (Route::Peer, Route::Host);
        let two = |r| [r, r];
        assert_ne!(step((peer, &two(peer)), 512), step((host, &two(host)), 512), "routes apart");
        assert_ne!(step((host, &two(host)), 512), step((host, &two(host)), 0));
        assert_eq!(step((host, &two(host)), 512), step((host, &two(host)), 512));
        let mixed = [host, host, peer];
        assert_ne!(step((host, &mixed), 512), step((host, &[host; 3]), 512), "per pair");
    }
}
