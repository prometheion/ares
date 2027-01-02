//! The models a server offers, of which those are loaded that requests ask
//! for: the presets of a preset file (router mode), or the one preset of
//! `ares --model`, which is loaded before the server listens. Every request
//! takes its model here; there is no other way to serve one.
//!
//! A [`Models`] holds the presets ([`crate::preset`]) and, for each, whether
//! its model is loaded. A request names a model by its id or an alias and
//! takes a [`Lease`] on it ([`Models::acquire`]): if the model is not loaded
//! the request waits until it is, and while the lease lives the model is not
//! unloaded. A server that serves one model alone answers to every name a
//! request gives it, for there is no other model the request could mean. One
//! task, the manager, does every load and every unload, one at a time, so
//! that what the devices report as free is what the next load finds.
//!
//! # Making room
//!
//! Nothing counts models. A load is planned by the loader against what the
//! devices have free and what the RAM limit has left ([`Site`]), and when the
//! plan says that it does not fit ([`LoadFailure::NoRoom`]) the manager
//! unloads the model that has been idle the longest and plans again, until it
//! fits or nothing is left to unload. A model that is serving requests is
//! never unloaded under them: when only such models are in the way, the one
//! used least recently gives way, which means that it gets no new requests
//! (they wait in line behind the load, and load it again afterwards) and is
//! unloaded when its running requests have ended. The wait of the new request
//! is therefore bounded by the requests that run when it arrives, and it
//! waits; no request is answered 503 for a model that is busy.
//!
//! # Fetching
//!
//! A model by name may have to be downloaded first ([`Loader::fetches`]). That
//! takes minutes to hours, so it is no part of the load: the manager starts it
//! beside itself, one at a time, and goes on loading and unloading the other
//! models. The model is `loading` meanwhile, and whoever waits for it waits;
//! when its files are there it takes its place in the line of loads. A request
//! that goes away does not end a download.
//!
//! # Idle unload
//!
//! A model whose preset has an `idle-unload` is unloaded when no request has
//! used it for that long. The time is the [`Clock`]'s, which tests set.
//!
//! # Failures
//!
//! A load that fails leaves its model unloaded with the reason, which the
//! requests that waited for it get and `/v1/models` shows; the next request
//! tries again, and the other models are not touched. An engine that says it
//! has failed ([`Engine::failure`]: one of its devices) gets no more requests,
//! is unloaded when the requests it failed have ended, and is listed as
//! failed with the engine's reason until a request loads it again.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_api::{Engine, ModelCard, Sampling};
use ares_runtime::LateWriters;
use tokio::sync::{Notify, broadcast, watch};

use crate::ReasoningFormat;
use crate::bridge::Flight;
use crate::defaults::Defaults;
use crate::options::ModelOptions;
use crate::preset::{Preset, Presets};
use crate::say;

/// Reads the sampling keys of the main files of `loads` in one blocking-pool
/// task. On a multi-threaded runtime the worker waits in `block_in_place`, so
/// other tasks keep running while the files are read.
fn read_file_samplings(
    loads: Vec<crate::plan::LoadOptions>,
) -> Vec<Result<crate::defaults::FileSampling, String>> {
    let (sent, heard) = std::sync::mpsc::sync_channel(1);
    tokio::task::spawn_blocking(move || {
        let read = loads.iter().map(crate::load::file_sampling).collect();
        let _ = sent.send(read);
    });
    let wait = || heard.recv().expect("the file reads ended without a result");
    if tokio::runtime::Handle::current().runtime_flavor()
        == tokio::runtime::RuntimeFlavor::MultiThread
    {
        tokio::task::block_in_place(wait)
    } else {
        wait()
    }
}

/// What a load finds next to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    /// Whether other models of this server are loaded, which could be
    /// unloaded for this one. A loader that finds too little room then says
    /// [`LoadFailure::NoRoom`], and makes do with what there is otherwise.
    pub beside: bool,
    /// The most RAM the model's engine may use. `None`: the loader's own
    /// default (the model is alone and the server's limit is not named).
    pub ram: Option<u64>,
    /// The RAM the operator named, for the model or else for the server, whatever other models hold
    /// of it: what is measured of a model once is kept for this.
    pub named_ram: Option<u64>,
    /// Whether `ram` is what the server's limit has left next to the loaded
    /// models, and not a number the preset names.
    pub ram_is_rest: bool,
    /// What the models that name no part of the server's limit share of it, when this one
    /// names none: the limit less the parts of the loaded models that name one
    /// ([`Loader::share_room`]). Their engines hold no more than it together
    /// (`ares_runtime::Machine::set_cap`), and each takes of it for sure only what it locks to
    /// run ([`Unit::ram`]): the tiers of experts and the prompt caches divide the rest as they
    /// divide what the machine has. The parts stay their models' whole.
    pub shared: Option<u64>,
}

/// Why a model was not loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadFailure {
    /// The devices or the RAM cannot hold it next to what is loaded.
    NoRoom(String),
    /// Anything that unloading other models does not change.
    Failed(String),
    /// The load failed, and the failure took the devices from the process
    /// (`ares_cuda::devices_lost`, #236): no load can succeed in it again,
    /// so the server restarts in place, as for an engine whose failure did
    /// ([`Engine::devices_lost`]).
    DevicesLost(String),
}

/// Loads models. The server's loader puts them on the devices
/// ([`crate::load::DeviceLoader`]); tests script one.
pub trait Loader: Send + Sync + 'static {
    /// Plans and loads the model of `preset`. Takes as long as the weights
    /// take; called from a thread that may block, one call at a time.
    fn load(&self, preset: &Preset, site: &Site) -> Result<Box<dyn Unit>, LoadFailure>;

    /// What [`Loader::fetch`] would fetch for the model of `preset` now, in
    /// words, with the same `ram`; `None` when everything a load needs is there. Asks nothing of
    /// the network; called from a thread that may block.
    fn fetches(&self, preset: &Preset, ram: Option<u64>) -> Option<String> {
        let _ = (preset, ram);
        None
    }

    /// Fetches what a load of `preset` needs and the disk does not have. Takes
    /// as long as the network takes; called from a thread that may block, one
    /// call at a time, beside loads of other models. `ram` is the most the
    /// model's engine could use with no other model loaded, if a limit is named.
    fn fetch(&self, preset: &Preset, ram: Option<u64>) -> Result<(), LoadFailure> {
        let _ = (preset, ram);
        Ok(())
    }

    /// The server stops: a load that runs now or later ends as soon as it
    /// can, with what it has (the weights reach the devices; what fills a
    /// model's caches afterwards is cut short), and so does a fetch. Called
    /// from any thread.
    fn stop(&self) {}

    /// The models that name no `ram` of their own share `room` bytes of the server's limit
    /// from now on: the limit less the parts of the loaded models that name one, and of the
    /// model that loads next if it names one (`None`: the server names no limit). Their
    /// engines lock no more than it together ([`Site::shared`]). Called before every load and
    /// after every load and unload, from a thread that may block.
    fn share_room(&self, room: Option<u64>) {
        let _ = room;
    }
}

/// What a loaded model drafts with, and what its load left out with why (#302): `/props` and
/// `/metrics` say it, so that a client sees when a drafter it asked for is not there.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Drafting {
    /// The drafters the model drafts with (`mtp`, `dflash`, or a file's name).
    pub active: Vec<String>,
    /// The drafters the load wanted and left out.
    pub left_out: Vec<LeftOut>,
}

/// A drafter a load left out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftOut {
    pub name: String,
    pub why: String,
    /// `--drafters` named it, rather than the model drafting with it by default.
    pub named: bool,
}

/// A loaded model.
pub trait Unit: Send + 'static {
    /// The engine that serves it.
    fn engine(&self) -> Arc<dyn Engine>;
    /// What it takes of the server's limit: the most RAM its engine may use, or for a model
    /// that shares the limit ([`Site::shared`]) what its engine locks to run.
    fn ram(&self) -> u64;
    /// Of [`Unit::ram`], the ordinary memory its engine holds outside its page-locked books
    /// (the prompt cache's buffers on their way to SSD), for a model that shares the limit:
    /// the models that share it lock that much less together.
    fn ordinary(&self) -> u64 {
        0
    }
    /// What it drafts with, and what its load left out.
    fn drafting(&self) -> Drafting {
        Drafting::default()
    }
    /// Ends what still runs and gives back everything the model holds.
    /// Returns when that is done; called from a thread that may block.
    fn unload(self: Box<Self>);
}

/// The loader of an engine that is already there, for a program that builds
/// its engine itself and serves it (a test, an example): every preset it
/// loads is that engine, and an unload leaves the engine to its owner.
#[derive(Clone)]
pub struct Given(pub Arc<dyn Engine>);

impl std::fmt::Debug for Given {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Given").finish_non_exhaustive()
    }
}

impl Loader for Given {
    fn load(&self, _: &Preset, _: &Site) -> Result<Box<dyn Unit>, LoadFailure> {
        Ok(Box::new(self.clone()))
    }
}

impl Unit for Given {
    fn engine(&self) -> Arc<dyn Engine> {
        self.0.clone()
    }

    fn ram(&self) -> u64 {
        0
    }

    fn unload(self: Box<Self>) {}
}

/// The time the idle unload goes by.
pub trait Clock: Send + Sync + 'static {
    /// Time since some fixed moment.
    fn now(&self) -> Duration;
    /// Completes when [`Clock::now`] has reached `at`.
    fn sleep_until(&self, at: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>>;
}

/// The machine's clock.
#[derive(Debug)]
pub struct SystemClock(Instant);

impl Default for SystemClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }

    fn sleep_until(&self, at: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(tokio::time::sleep_until((self.0 + at).into()))
    }
}

/// A change of a model's state, as `GET /models/sse` sends it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEvent {
    pub model: String,
    /// `loading`, `loaded`, `unloading`, `unloaded` or `failed`.
    pub status: &'static str,
    /// Why: of a failure the reason, of an unload what asked for it.
    pub reason: Option<String>,
}

/// A model as `GET /v1/models` lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct Listed {
    pub id: String,
    pub aliases: Vec<String>,
    /// The card of its engine: of the loaded model, or as it was last loaded.
    pub card: Option<ModelCard>,
    pub status: ModelEvent,
    /// What a request to the model gets for the fields it leaves out.
    pub defaults: Arc<Defaults>,
    /// Whether the main model file was read for its sampling keys the last
    /// time they were read.
    pub file_read: bool,
    /// How far its load has got, while it loads (#312).
    pub load: Option<crate::progress::Load>,
    /// How long its last load took, in seconds.
    pub last_load_seconds: Option<f64>,
}

/// Why a request does not get its model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcquireError {
    /// No preset answers to the name; `available` are the ids there are.
    NotFound { model: String, available: Vec<String> },
    /// The model could not be loaded.
    Failed { model: String, reason: String },
    /// The model is not loaded, and the caller did not ask for a load.
    NotLoaded { model: String },
    /// The server is stopping.
    Stopping,
    /// The server restarts in place: an engine is stuck in a step, and only a
    /// new image of the process frees what it holds.
    Restarting { reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Unloaded,
    /// What its load needs is being fetched, or waits for its turn to be.
    Fetching,
    Loading,
    Loaded,
    Unloading,
}

/// A model that is loaded: its unit, the engine it serves, the record of
/// its requests in flight, and the RAM it holds.
struct Running {
    unit: Box<dyn Unit>,
    engine: Arc<dyn Engine>,
    flight: Arc<Flight>,
    ram: u64,
    ordinary: u64,
    drafting: Arc<Drafting>,
    /// How long the load took and what it took of each device.
    loaded_in: Arc<crate::progress::Finished>,
}

struct Entry {
    preset: Arc<Preset>,
    /// The preset's under the model file's sampling fields, for the requests to
    /// take with their hold.
    defaults: Arc<Defaults>,
    /// What the main model file says under `general.sampling.*`, from the
    /// last read; `None` when the file could not be read.
    file_sampling: Option<Sampling>,
    /// Whether the main model file was read the last time its keys were read.
    file_read: bool,
    /// The warnings about the file's sampling keys already written to the log.
    notices: Vec<String>,
    phase: Phase,
    loaded: Option<Running>,
    card: Option<ModelCard>,
    /// Requests that hold the model.
    leases: usize,
    /// Requests that wait for it.
    waiters: usize,
    /// Of those, the ones that waited for the load that brought it: each
    /// takes its hold, or goes away, before the model may be unloaded again.
    owed: usize,
    /// `attempts` after the load that brought it.
    loaded_at: u64,
    /// When a request last took or gave back the model.
    last_used: Duration,
    /// Its place in the line of loads, while someone wants it loaded.
    wanted: Option<u64>,
    /// A load nobody waits for: at start, or asked through the endpoint, also
    /// while the model is being unloaded or is to make room for another one.
    asked: bool,
    /// What is being fetched for it.
    fetching: Option<String>,
    /// Its fetch went well, and its load follows without another look.
    fetched: bool,
    /// Its load found no room and waits for a busy model to end its requests.
    blocked: Option<String>,
    /// The model whose load this one is unloaded for, once it is idle.
    gives_way_to: Option<usize>,
    /// An unload asked through the endpoint, for when it is idle.
    unload_asked: bool,
    /// What its engine said when it failed.
    broken: Option<String>,
    /// Loads that have ended, well or not.
    attempts: u64,
    /// Why the last load failed, or why the model was taken down.
    failure: Option<String>,
    /// The status last sent as an event.
    said: &'static str,
    /// How long the last load that went well took, in seconds.
    last_load_seconds: Option<f64>,
}

impl Entry {
    /// Whether requests hold the model or are about to.
    fn busy(&self) -> bool {
        self.leases > 0 || self.owed > 0
    }

    /// Whether its place in the line of loads is somebody's.
    fn load_wanted(&self) -> bool {
        self.wanted.is_some() && (self.waiters > 0 || self.asked)
    }

    /// Takes it out of the line of loads. An unload asked for during the load that ends here
    /// goes with it: it is not the next load's. A load that only waits for room keeps it.
    fn leave_line(&mut self) {
        (self.wanted, self.asked, self.blocked) = (None, false, None);
        self.unload_asked = false;
    }

    fn status(&self) -> (&'static str, Option<String>) {
        match self.phase {
            Phase::Loading => ("loading", None),
            Phase::Fetching => {
                ("loading", self.fetching.as_ref().map(|what| format!("fetching {what}")))
            }
            Phase::Loaded => ("loaded", None),
            Phase::Unloading => ("unloading", None),
            Phase::Unloaded if self.wanted.is_some() => {
                ("loading", self.blocked.as_ref().map(|why| format!("waiting for room: {why}")))
            }
            Phase::Unloaded => match &self.failure {
                Some(why) => ("failed", Some(why.clone())),
                None => ("unloaded", None),
            },
        }
    }
}

struct State {
    entries: Vec<Entry>,
    tickets: u64,
    stopping: bool,
    /// The server takes no more requests and lets those that run finish
    /// ([`Models::drain`]): nothing more is loaded, and a request that waits
    /// for a model that is not loaded is told that the server stops.
    draining: bool,
    /// Why the server restarts in place, once an engine is stuck.
    restarting: Option<String>,
}

struct Shared {
    state: Mutex<State>,
    loader: Arc<dyn Loader>,
    clock: Arc<dyn Clock>,
    /// Wakes the manager.
    wake: Notify,
    /// The turn of the fetches: one at a time.
    fetch_turn: tokio::sync::Mutex<()>,
    /// Counts the changes of state, for the requests that wait for one.
    version: watch::Sender<u64>,
    events: broadcast::Sender<ModelEvent>,
    /// The most RAM of all loaded models together, when the operator named
    /// it.
    ram: Option<u64>,
    /// Why the server restarts in place, for whoever restarts it.
    restart: watch::Sender<Option<String>>,
}

/// How often the manager looks whether a loaded model's engine is stuck in a
/// step, while nothing else wakes it.
const STUCK_LOOK: Duration = Duration::from_secs(1);

/// When a loaded model is to be unloaded.
enum Unload {
    /// Now, and why.
    Now(String),
    /// Once it has been idle until then.
    At(Duration),
    /// Not for anything that is known yet.
    Not,
}

impl State {
    /// When entry `index`, which is loaded, is to be unloaded.
    fn unload(&self, index: usize, now: Duration) -> Unload {
        let entry = &self.entries[index];
        // At the end nothing waits for a request: the engine ends them.
        if self.stopping {
            Unload::Now("the server is stopping".to_owned())
        } else if entry.leases > 0 {
            Unload::Not
        } else if let Some(why) = &entry.broken {
            Unload::Now(format!("its engine failed: {why}"))
        } else if entry.owed > 0 {
            // The requests it was loaded for come first.
            Unload::Not
        } else if entry.unload_asked {
            Unload::Now("asked to".to_owned())
        } else if let Some(taker) = entry.gives_way_to {
            Unload::Now(format!("to make room for {}", self.entries[taker].preset.id))
        } else if let Some(idle) = entry.preset.idle_unload {
            let due = entry.last_used + idle;
            if now >= due {
                Unload::Now(format!("idle for {} s", (now - entry.last_used).as_secs()))
            } else {
                Unload::At(due)
            }
        } else {
            Unload::Not
        }
    }
}

enum Job {
    Load(usize),
    Unload(usize),
    Restart(usize),
    Wait(Option<Duration>),
    Exit,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Tells the requests that wait, and the manager, that the state changed.
    fn changed(&self) {
        self.version.send_modify(|version| *version += 1);
        self.wake.notify_one();
    }

    /// Sends the status of `entry` as an event if it is not the one sent last.
    fn say(&self, entry: &mut Entry, reason: Option<String>) {
        let (status, own) = entry.status();
        if status == entry.said {
            return;
        }
        entry.said = status;
        let reason = reason.or(own);
        match (&reason, status) {
            // The server ends with it, and its last line says why (`say::for_people`).
            (Some(why), "failed")
                if entry.last_load_seconds.is_none() && crate::progress::alone() =>
            {
                tracing::error!(model = %entry.preset.id, ends = true, "{status}: {why}")
            }
            (Some(why), "failed") => tracing::error!(model = %entry.preset.id, "{status}: {why}"),
            // An engine that failed is unloaded for it: the failure is an error.
            (Some(why), "unloading") if entry.broken.is_some() => {
                tracing::error!(model = %entry.preset.id, "{status} ({why})")
            }
            (Some(why), _) => tracing::info!(model = %entry.preset.id, "{status} ({why})"),
            (None, _) => tracing::info!(model = %entry.preset.id, "{status}"),
        }
        // A load that ends well says so itself, and that of a server's one model is its start.
        let loads = status == "loading" && say::names_models();
        if loads || matches!(status, "unloading" | "unloaded") {
            let why = reason.as_ref().map_or(String::new(), |why| format!(" ({why})"));
            say!("{:<10}{}{why}", capital(status), say::name(&entry.preset.id));
        }
        let _ = self.events.send(ModelEvent { model: entry.preset.id.clone(), status, reason });
    }

    fn next_job(&self) -> Job {
        let now = self.clock.now();
        let mut state = self.lock();
        let stopping = state.stopping;
        let ending = stopping || state.draining;
        let mut changed = false;
        for entry in &mut state.entries {
            // A load that nobody waits for any more is not done.
            if entry.wanted.is_some() && (ending || !entry.load_wanted()) {
                entry.leave_line();
                self.say(entry, None);
                changed = true;
            }
            if entry.phase == Phase::Loaded
                && entry.broken.is_none()
                && let Some(why) = entry.loaded.as_ref().and_then(|loaded| loaded.engine.failure())
            {
                entry.broken = Some(why);
            }
        }
        // Nobody gives way to a load that is not wanted any more, and the
        // loads that waited behind that one plan again: another model may
        // have to give way for them.
        for index in 0..state.entries.len() {
            if let Some(taker) = state.entries[index].gives_way_to
                && state.entries[taker].wanted.is_none()
            {
                // It stays loaded: a load asked for meanwhile has nothing left to do.
                (state.entries[index].gives_way_to, state.entries[index].asked) = (None, false);
                for entry in &mut state.entries {
                    entry.blocked = None;
                }
                changed = true;
            }
        }
        if changed {
            self.version.send_modify(|version| *version += 1);
        }

        let mut deadline: Option<Duration> = None;
        for (index, entry) in state.entries.iter().enumerate() {
            if entry.phase != Phase::Loaded {
                continue;
            }
            // A step that does not come back, or a failure that took the
            // devices from the process: whatever holds the model, the server
            // restarts. A stuck engine answers nobody any more, and no model
            // can be loaded in a process without devices.
            if state.restarting.is_none()
                && entry
                    .loaded
                    .as_ref()
                    .is_some_and(|loaded| loaded.engine.stuck() || loaded.engine.devices_lost())
            {
                return Job::Restart(index);
            }
            let look = now + STUCK_LOOK;
            deadline = Some(deadline.map_or(look, |known| known.min(look)));
            match state.unload(index, now) {
                Unload::Now(_) => return Job::Unload(index),
                Unload::At(due) => deadline = Some(deadline.map_or(due, |known| known.min(due))),
                Unload::Not => {}
            }
        }
        if stopping {
            // A download that ends writes what it has to the drive, and says so.
            let fetching = state.entries.iter().any(|entry| entry.phase == Phase::Fetching);
            return if fetching { Job::Wait(None) } else { Job::Exit };
        }
        let next = state
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.phase == Phase::Unloaded && e.blocked.is_none())
            .filter_map(|(index, e)| e.wanted.map(|ticket| (ticket, index)))
            .min();
        match next {
            Some((_, index)) => Job::Load(index),
            None => Job::Wait(deadline),
        }
    }

    /// The engine of entry `index` is stuck in a step ([`Engine::stuck`]): its
    /// threads and the memory of the devices stay where they are, as no unload
    /// gives them back and the driver may not answer for any more. Or its
    /// failure took the devices from the process ([`Engine::devices_lost`]):
    /// no model can be loaded in it again. From now on every request is told
    /// that the server restarts in place, which the server's binary does
    /// (`Models::restart_asked`); the model's unit is left as it is, for the
    /// new image to free.
    fn restart(&self, index: usize) {
        let mut state = self.lock();
        let entry = &mut state.entries[index];
        let engine = entry.loaded.as_ref().map(|loaded| &loaded.engine);
        let why = engine.and_then(|engine| engine.failure());
        let why = why.unwrap_or_else(|| "a step did not come back".to_owned());
        let reason = if engine.is_some_and(|engine| !engine.stuck() && engine.devices_lost()) {
            format!(
                "the engine of the model '{}' failed, and the driver refuses every device to the \
                 process since: {why}",
                entry.preset.id
            )
        } else {
            format!("the engine of the model '{}' is stuck: {why}", entry.preset.id)
        };
        // Nothing of it is dropped: a drop would ask the driver to free it.
        if let Some(loaded) = entry.loaded.take() {
            std::mem::forget(loaded);
        }
        self.restart_for(state, index, reason);
    }

    /// Entry `index` is unloaded with `reason` as its failure, and the server
    /// restarts in place for it: from now on every request is told so.
    fn restart_for(&self, mut state: MutexGuard<'_, State>, index: usize, reason: String) {
        let entry = &mut state.entries[index];
        tracing::error!(
            model = entry.preset.id.as_str(),
            "{reason}; the server restarts in place, and the requests in flight and in line are \
             answered with 503"
        );
        entry.phase = Phase::Unloaded;
        entry.failure = Some(reason.clone());
        self.say(entry, Some(reason.clone()));
        state.restarting.get_or_insert_with(|| reason.clone());
        drop(state);
        // Kept for whoever asks later, too; the first reason stays.
        self.restart.send_if_modified(|known| {
            let first = known.is_none();
            if first {
                *known = Some(reason);
            }
            first
        });
        self.changed();
    }

    /// Unloads entry `index`, if there is still a reason to: since the manager saw one, a
    /// request may have taken the model, or a load may have been asked for.
    async fn unload(&self, index: usize) {
        let unit = {
            let mut state = self.lock();
            let Unload::Now(why) = state.unload(index, self.clock.now()) else { return };
            let entry = &mut state.entries[index];
            entry.phase = Phase::Unloading;
            self.say(entry, Some(why));
            entry.loaded.take().map(|loaded| loaded.unit)
        };
        self.changed();
        if let Some(unit) = unit {
            // The engine's handles above are gone; the unit's is the last.
            let _ = tokio::task::spawn_blocking(move || unit.unload()).await;
        }
        // Its part of the server's limit, if it named one, is the others' again.
        self.tell_room().await;
        let mut state = self.lock();
        for entry in &mut state.entries {
            // There is room that was not there: whoever waited for it plans again.
            entry.blocked = None;
        }
        let entry = &mut state.entries[index];
        entry.phase = Phase::Unloaded;
        (entry.unload_asked, entry.gives_way_to, entry.owed) = (false, None, 0);
        if let Some(why) = entry.broken.take() {
            entry.failure =
                Some(format!("the model was taken down because its engine failed: {why}"));
            entry.attempts += 1;
        }
        self.say(entry, None);
        // A load asked for while the unload ran, or before it, when the model was to make room.
        if entry.asked {
            self.want(&mut state, index);
        }
        drop(state);
        self.changed();
    }

    /// What the load of entry `index` finds, or why the RAM limit has no room
    /// for it.
    fn site(&self, state: &State, index: usize) -> Result<Site, String> {
        let others = || state.entries.iter().filter_map(|e| e.loaded.as_ref());
        let booked: u64 = others().map(|loaded| loaded.ram).sum();
        let beside = others().next().is_some();
        let own = state.entries[index].preset.options.load.ram;
        let named_ram = own.or(self.ram);
        // Without a limit of the server there is nothing to fit into: every
        // engine follows the memory the machine has, and they share it
        // through the one watch over it.
        let Some(limit) = self.ram else {
            return Ok(Site { beside, ram: own, named_ram, ram_is_rest: false, shared: None });
        };
        let left = limit.saturating_sub(booked);
        match own {
            Some(own) if own > left => Err(format!(
                "its {own} bytes of RAM do not fit in the {left} bytes that the server's limit \
                 of {limit} bytes has left"
            )),
            Some(own) => {
                Ok(Site { beside, ram: Some(own), named_ram, ram_is_rest: false, shared: None })
            }
            // Alone, the whole of a limit the operator named is as asked; beside others, the
            // model shares it with those that name no part of their own.
            None => Ok(Site {
                beside,
                ram: Some(left),
                named_ram,
                ram_is_rest: beside,
                shared: self.shared_room(state, Some(index)),
            }),
        }
    }

    /// What the models that name no `ram` of their own share of the server's limit: the limit
    /// less the parts of the loaded models that name one, and of entry `adding` if it names
    /// one, and less the ordinary memory of those that share it ([`Unit::ordinary`]), which
    /// their engines' books do not see. `None` without a limit.
    fn shared_room(&self, state: &State, adding: Option<usize>) -> Option<u64> {
        let parts: u64 = state
            .entries
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != adding)
            .filter_map(|(_, e)| {
                let loaded = e.loaded.as_ref()?;
                Some(match e.preset.options.load.ram {
                    Some(_) => loaded.ram,
                    None => loaded.ordinary,
                })
            })
            .sum();
        let adding = adding.and_then(|i| state.entries[i].preset.options.load.ram).unwrap_or(0);
        self.ram.map(|limit| limit.saturating_sub(parts + adding))
    }

    /// Tells the loader what the models that name no `ram` of their own share of the server's
    /// limit now ([`Loader::share_room`]).
    async fn tell_room(&self) {
        let room = self.shared_room(&self.lock(), None);
        let loader = self.loader.clone();
        let _ = tokio::task::spawn_blocking(move || loader.share_room(room)).await;
    }

    /// Starts the fetch of what entry `index` needs, if it needs any: its load
    /// comes when that has ended. `false`: it can be loaded now.
    async fn begin_fetch(self: &Arc<Self>, index: usize) -> bool {
        let preset = {
            let mut state = self.lock();
            let entry = &mut state.entries[index];
            if std::mem::take(&mut entry.fetched) {
                return false;
            }
            entry.preset.clone()
        };
        let loader = self.loader.clone();
        let asked = preset.clone();
        // As the load has it, whose choices are kept for it.
        let ram = asked.options.load.ram.or(self.ram);
        let look = tokio::task::spawn_blocking(move || loader.fetches(&asked, ram));
        let Ok(Some(what)) = look.await else { return false };
        {
            let mut state = self.lock();
            let entry = &mut state.entries[index];
            // Taken back while the loader looked: the manager takes it out of the line.
            if !entry.load_wanted() {
                return true;
            }
            tracing::info!(model = %entry.preset.id, "{what} is not there yet: fetching it first");
            say!("Download  {what} is not there yet");
            entry.phase = Phase::Fetching;
            entry.fetching = Some(what);
            self.say(entry, None);
        }
        self.changed();
        let shared = self.clone();
        tokio::spawn(async move {
            let turn = shared.fetch_turn.lock().await;
            let loader = shared.loader.clone();
            let ram = preset.options.load.ram.or(shared.ram);
            let fetch = tokio::task::spawn_blocking(move || {
                crate::progress::begin(&preset.id);
                let result = loader.fetch(&preset, ram);
                // The load has an account of its own: it may come later, or not at all.
                crate::progress::finish();
                result
            });
            let result = fetch.await.unwrap_or_else(|lost| {
                Err(LoadFailure::Failed(format!("the fetch ended without a result: {lost}")))
            });
            drop(turn);
            let mut state = shared.lock();
            let entry = &mut state.entries[index];
            entry.phase = Phase::Unloaded;
            entry.fetching = None;
            match result {
                Ok(()) => {
                    entry.fetched = true;
                    entry.failure = None;
                }
                Err(
                    LoadFailure::Failed(why)
                    | LoadFailure::NoRoom(why)
                    | LoadFailure::DevicesLost(why),
                ) => {
                    entry.leave_line();
                    entry.failure = Some(why);
                    entry.attempts += 1;
                }
            }
            shared.say(entry, None);
            drop(state);
            shared.changed();
        });
        true
    }

    /// Loads entry `index`, and tells the loader afterwards what the models without a part of
    /// their own share, whatever came of the load.
    async fn load(&self, index: usize) {
        self.load_entry(index).await;
        self.tell_room().await;
    }

    async fn load_entry(&self, index: usize) {
        let (preset, site, room) = {
            let mut state = self.lock();
            // Taken back since the manager chose it, which takes it out of the line.
            if !state.entries[index].load_wanted() {
                return;
            }
            let site = self.site(&state, index);
            let room = self.shared_room(&state, Some(index));
            let entry = &mut state.entries[index];
            entry.phase = Phase::Loading;
            self.say(entry, None);
            (entry.preset.clone(), site, room)
        };
        self.changed();
        // The keys are read off the lock, at every load, on the blocking pool.
        let options = preset.options.load.clone();
        let read = tokio::task::spawn_blocking(move || crate::load::file_sampling(&options))
            .await
            .unwrap_or_else(|lost| {
                Err(format!("reading the model file ended without a result: {lost}"))
            });
        // The result goes in under a short lock before the model counts as loaded.
        let fresh = {
            let mut state = self.lock();
            let entry = &mut state.entries[index];
            match &read {
                Ok(file) => {
                    let mut defaults = entry.preset.options.defaults.clone();
                    defaults.under_file(&file.sampling);
                    entry.defaults = Arc::new(defaults);
                    entry.file_sampling = Some(file.sampling.clone());
                    entry.file_read = true;
                    let fresh: Vec<String> = file
                        .notices
                        .iter()
                        .filter(|notice| !entry.notices.contains(notice))
                        .cloned()
                        .collect();
                    entry.notices.extend(fresh.iter().cloned());
                    fresh
                }
                Err(why) => {
                    if entry.file_read {
                        entry.file_read = false;
                        tracing::info!(
                            model = entry.preset.id.as_str(),
                            "the model file can no longer be read ({why})"
                        );
                    }
                    entry.file_sampling = None;
                    entry.defaults = Arc::new(entry.preset.options.defaults.clone());
                    Vec::new()
                }
            }
        };
        for notice in &fresh {
            tracing::warn!("{notice}");
        }
        let result = match site {
            Err(why) => Err(LoadFailure::NoRoom(why)),
            Ok(site) => {
                if let Ok(file) = &read {
                    tracing::info!(
                        model = preset.id.as_str(),
                        "{}",
                        crate::defaults::file_line(&file.sampling)
                    );
                }
                let loader = self.loader.clone();
                let load = move || {
                    // A part of the limit that this model names is its whole from the start.
                    loader.share_room(room);
                    crate::progress::begin(&preset.id);
                    let unit = loader.load(&preset, &site);
                    let loaded_in = Arc::new(crate::progress::finish());
                    let unit = unit.inspect_err(|_| loaded_in.say_warnings())?;
                    let engine = unit.engine();
                    // The engine's totals are read where waiting is allowed.
                    let flight = Arc::new(Flight::new(&*engine));
                    let drafting = Arc::new(unit.drafting());
                    Ok(Running {
                        ram: unit.ram(),
                        ordinary: unit.ordinary(),
                        drafting,
                        loaded_in,
                        unit,
                        engine,
                        flight,
                    })
                };
                tokio::task::spawn_blocking(load).await.unwrap_or_else(|lost| {
                    Err(LoadFailure::Failed(format!("the load ended without a result: {lost}")))
                })
            }
        };
        let mut state = self.lock();
        if let Err(LoadFailure::DevicesLost(why)) = result {
            // No other model and no next attempt can load in this process.
            let entry = &mut state.entries[index];
            entry.leave_line();
            entry.attempts += 1;
            let reason = format!(
                "the load of the model '{}' failed, and the driver refuses every device to the \
                 process since: {why}",
                entry.preset.id
            );
            self.restart_for(state, index, reason);
            return;
        }
        let now = self.clock.now();
        let failed = match result {
            Ok(loaded) => {
                let entry = &mut state.entries[index];
                // The card of the model the preset names, which the engine
                // knows by the preset's id.
                let cards = loaded.engine.models();
                let own = cards.iter().position(|card| card.id == entry.preset.id);
                crate::progress::ready(&entry.preset.id, &loaded.loaded_in);
                entry.card = cards.into_iter().nth(own.unwrap_or(0)).or(entry.card.take());
                entry.last_load_seconds = Some(loaded.loaded_in.seconds);
                entry.loaded = Some(loaded);
                entry.phase = Phase::Loaded;
                (entry.wanted, entry.asked, entry.failure) = (None, false, None);
                entry.attempts += 1;
                // Whoever waits now waited for this load.
                (entry.owed, entry.loaded_at) = (entry.waiters, entry.attempts);
                entry.last_used = now;
                self.say(entry, None);
                None
            }
            Err(LoadFailure::Failed(why) | LoadFailure::DevicesLost(why)) => Some(why),
            Err(LoadFailure::NoRoom(why)) => {
                state.entries[index].phase = Phase::Unloaded;
                let others = |busy: bool| {
                    let entries = state.entries.iter().enumerate();
                    entries
                        .filter(move |(other, e)| {
                            *other != index && e.phase == Phase::Loaded && e.busy() == busy
                        })
                        .min_by_key(|(_, e)| e.last_used)
                        .map(|(other, _)| other)
                };
                if let Some(idle) = others(false) {
                    // Unloaded at the manager's next turn; then this load again.
                    state.entries[idle].gives_way_to = Some(index);
                    None
                } else if let Some(busy) = others(true) {
                    // One busy model gives way at a time; when it is gone,
                    // whoever still finds no room plans again.
                    if !state.entries.iter().any(|e| e.gives_way_to.is_some()) {
                        state.entries[busy].gives_way_to = Some(index);
                    }
                    let entry = &mut state.entries[index];
                    entry.blocked = Some(why);
                    self.say(entry, None);
                    None
                } else {
                    Some(why)
                }
            }
        };
        if let Some(why) = failed {
            let entry = &mut state.entries[index];
            entry.phase = Phase::Unloaded;
            entry.leave_line();
            entry.failure = Some(why);
            entry.attempts += 1;
            self.say(entry, None);
        }
        drop(state);
        self.changed();
    }

    async fn manage(self: Arc<Self>) {
        loop {
            match self.next_job() {
                Job::Exit => break,
                Job::Load(index) => {
                    if !self.begin_fetch(index).await {
                        self.load(index).await;
                    }
                }
                Job::Unload(index) => self.unload(index).await,
                Job::Restart(index) => self.restart(index),
                Job::Wait(None) => self.wake.notified().await,
                Job::Wait(Some(until)) => {
                    tokio::select! {
                        () = self.wake.notified() => {}
                        () = self.clock.sleep_until(until) => {}
                    }
                }
            }
        }
    }

    /// The entry that answers to `name`: its id or one of its aliases.
    fn resolve(&self, state: &State, name: &str) -> Result<usize, AcquireError> {
        let answers = |e: &Entry| e.preset.id == name || e.preset.aliases.iter().any(|a| a == name);
        state.entries.iter().position(answers).ok_or_else(|| AcquireError::NotFound {
            model: name.to_owned(),
            available: state.entries.iter().map(|e| e.preset.id.clone()).collect(),
        })
    }

    /// The entry that serves a request for `name`. A server that serves one
    /// model alone serves it under every name: harnesses name models as they
    /// like (a preset of their own, a display name), and no other model could
    /// be meant. The answer says the model's id, so that a client learns what
    /// it is talking to. With several models a name none of them has is
    /// refused, as it is for the loads and unloads, which are by name.
    fn resolve_request(&self, state: &State, name: &str) -> Result<usize, AcquireError> {
        match self.resolve(state, name) {
            Ok(index) => Ok(index),
            Err(refused) => match state.entries.as_slice() {
                [only] => {
                    tracing::debug!(
                        asked = name,
                        model = only.preset.id.as_str(),
                        "no model has this name; the only model of the server serves the request"
                    );
                    Ok(0)
                }
                _ => Err(refused),
            },
        }
    }

    /// Puts entry `index` in the line of loads, if it is not there.
    fn want(&self, state: &mut State, index: usize) {
        if state.entries[index].wanted.is_none() {
            state.tickets += 1;
            state.entries[index].wanted = Some(state.tickets);
            let entry = &mut state.entries[index];
            self.say(entry, None);
        }
    }
}

/// `word` with a capital.
fn capital(word: &str) -> String {
    word.get(..1).map_or(String::new(), |first| first.to_uppercase() + &word[1..])
}

/// One request's wait for a model; gives its place up when dropped, with
/// its hold on the model or without.
struct Waiter<'a> {
    shared: &'a Shared,
    index: usize,
    /// The loads of the model that had ended when the wait began, or when it
    /// began again.
    since: u64,
}

impl Waiter<'_> {
    /// Whether the model was loaded since this wait began: for this request,
    /// among others.
    fn owed(&self, entry: &Entry) -> bool {
        entry.phase == Phase::Loaded && self.since < entry.loaded_at
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        let entry = &mut state.entries[self.index];
        entry.waiters -= 1;
        if self.owed(entry) {
            entry.owed = entry.owed.saturating_sub(1);
        }
        drop(state);
        // A load nobody waits for is taken out of the line, and a model
        // that owes nobody may make room.
        self.shared.wake.notify_one();
    }
}

/// What the clones of one [`Lease`] share, which gives the model back when
/// the last is dropped.
struct Hold {
    engine: Option<Arc<dyn Engine>>,
    flight: Arc<Flight>,
    /// The id of the model in its engine, which a request may have named by
    /// an alias.
    id: String,
    reasoning_format: ReasoningFormat,
    defaults: Arc<Defaults>,
    drafting: Arc<Drafting>,
    loaded_in: Arc<crate::progress::Finished>,
    ram: u64,
    /// The models and the model's place among them.
    home: (Arc<Shared>, usize),
    /// Whether the hold was taken for a request that runs the model. A hold
    /// that only reads (statistics, properties, slots) leaves `last_used` as
    /// it was, so a monitor does not keep a model from `idle-unload`.
    uses: bool,
}

impl Drop for Hold {
    fn drop(&mut self) {
        let engine = self.engine.take();
        let (shared, index) = &self.home;
        let broken = engine.as_ref().and_then(|engine| engine.failure());
        // The engine's handle goes before the model counts as free.
        drop(engine);
        let mut state = shared.lock();
        let entry = &mut state.entries[*index];
        entry.leases -= 1;
        if self.uses {
            entry.last_used = shared.clock.now();
        }
        if entry.broken.is_none() {
            entry.broken = broken;
        }
        drop(state);
        shared.wake.notify_one();
    }
}

/// A request's hold on a loaded model: while a lease or a clone of it lives,
/// the model is not unloaded.
#[derive(Clone)]
pub struct Lease(Arc<Hold>);

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lease").field("model", &self.0.id).finish_non_exhaustive()
    }
}

impl Lease {
    /// The engine that serves the model.
    pub fn engine(&self) -> &Arc<dyn Engine> {
        self.0.engine.as_ref().expect("the engine is there until the lease is dropped")
    }

    pub(crate) fn flight(&self) -> &Arc<Flight> {
        &self.0.flight
    }

    /// The id the engine knows the model by: a request that named an alias
    /// is handed to the engine under this one.
    pub fn id(&self) -> &str {
        &self.0.id
    }

    /// How the reasoning of a reply is returned when a request does not say.
    pub fn reasoning_format(&self) -> ReasoningFormat {
        self.0.reasoning_format
    }

    /// What a request gets for the fields it leaves out, and the most tokens
    /// of its reply.
    pub fn defaults(&self) -> &Defaults {
        &self.0.defaults
    }

    /// What the model drafts with, and what its load left out.
    pub fn drafting(&self) -> &Drafting {
        &self.0.drafting
    }

    /// How long the model's load took (#312).
    pub fn loaded_in(&self) -> &crate::progress::Finished {
        &self.0.loaded_in
    }

    /// The most RAM the model's engine may use: its share of the server's `--ram`.
    pub fn ram_limit(&self) -> u64 {
        self.0.ram
    }
}

/// The models of a server. See the [module documentation](self).
pub struct Models {
    shared: Arc<Shared>,
    manager: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl std::fmt::Debug for Models {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Models").finish_non_exhaustive()
    }
}

impl Models {
    /// The models of `presets`, none loaded yet; those that are to be loaded
    /// at start are put in line. Without a RAM limit of the presets the
    /// engines share what the machine has available instead of parts of a
    /// limit. Must be called inside a Tokio runtime: the manager's task
    /// starts here.
    pub fn start(presets: Presets, loader: Arc<dyn Loader>, clock: Arc<dyn Clock>) -> Self {
        // The files of all presets are read together on the blocking pool.
        let loads: Vec<_> =
            presets.models.iter().map(|preset| preset.options.load.clone()).collect();
        let reads = read_file_samplings(loads);
        let entries: Vec<Entry> = presets
            .models
            .into_iter()
            .zip(1u64..)
            .zip(reads)
            .map(|((preset, ticket), read)| {
                let (file_sampling, file_read, notices) = match read {
                    Ok(file) => {
                        for notice in &file.notices {
                            tracing::warn!("{notice}");
                        }
                        (Some(file.sampling), true, file.notices)
                    }
                    Err(why) => {
                        tracing::info!(
                            model = preset.id.as_str(),
                            "the model file cannot be read yet ({why})"
                        );
                        (None, false, Vec::new())
                    }
                };
                let mut defaults = preset.options.defaults.clone();
                if let Some(file) = &file_sampling {
                    defaults.under_file(file);
                }
                Entry {
                    wanted: preset.load_on_startup.then_some(ticket),
                    asked: preset.load_on_startup,
                    fetching: None,
                    fetched: false,
                    defaults: Arc::new(defaults),
                    file_sampling,
                    file_read,
                    notices,
                    preset: Arc::new(preset),
                    phase: Phase::Unloaded,
                    loaded: None,
                    last_load_seconds: None,
                    card: None,
                    leases: 0,
                    waiters: 0,
                    owed: 0,
                    loaded_at: 0,
                    last_used: Duration::ZERO,
                    blocked: None,
                    gives_way_to: None,
                    unload_asked: false,
                    broken: None,
                    attempts: 0,
                    failure: None,
                    said: "unloaded",
                }
            })
            .collect();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                tickets: entries.len() as u64,
                entries,
                stopping: false,
                draining: false,
                restarting: None,
            }),
            loader,
            clock,
            wake: Notify::new(),
            fetch_turn: tokio::sync::Mutex::new(()),
            version: watch::channel(0).0,
            events: broadcast::channel(256).0,
            ram: presets.ram,
            restart: watch::channel(None).0,
        });
        let manager = tokio::spawn(shared.clone().manage());
        Self { shared, manager: Mutex::new(Some(manager)) }
    }

    /// The models of a server over `engine`, which is already there ([`Given`]),
    /// as `ares --model` serves one: a preset with `options` for each model the
    /// engine serves, loaded before this returns. Must be called inside a
    /// Tokio runtime.
    pub async fn of_engine(engine: Arc<dyn Engine>, options: ModelOptions) -> Self {
        let presets = engine.models().into_iter().map(|card| Preset {
            id: card.id,
            aliases: Vec::new(),
            options: options.clone(),
            load_on_startup: true,
            idle_unload: None,
        });
        let presets = Presets { ram: None, models: presets.collect() };
        let clock = Arc::new(SystemClock::default());
        let models = Self::start(presets, Arc::new(Given(engine)), clock);
        for id in models.offered() {
            // A load of a given engine does not fail.
            let _ = models.wait_loaded(&id).await;
        }
        models
    }

    /// The model `name` for one request: loaded if it is not, which the
    /// request waits for. A server that serves one model alone gives that
    /// model for every name, whatever the request called it. Dropping the
    /// future (the client went away) gives the wait up; a load that has begun
    /// is finished all the same.
    pub async fn acquire(&self, name: &str) -> Result<Lease, AcquireError> {
        let lease = self.take(name, true, true, &[]).await?;
        Ok(lease.expect("a wait that holds nothing waits for nothing it holds"))
    }

    /// [`Models::acquire`] for a caller that holds `held` and keeps them while
    /// it waits: `None` when the load of `name` finds no room and one of `held`
    /// is to give way, to this load or to another's. A model gives way only
    /// once the caller lets it go, and while it has not, no other busy model
    /// gives way: the wait would not end. The caller then lets its leases go
    /// and takes the models one at a time (#387).
    pub async fn acquire_beside(
        &self,
        name: &str,
        held: &[&Lease],
    ) -> Result<Option<Lease>, AcquireError> {
        let held: Vec<usize> = held.iter().map(|lease| lease.0.home.1).collect();
        self.take(name, true, true, &held).await
    }

    /// The id of the model a request that names `name` gets, as
    /// [`Models::acquire`] resolves it, without a load or a hold.
    pub fn known(&self, name: &str) -> Result<String, AcquireError> {
        let state = self.shared.lock();
        let index = self.shared.resolve_request(&state, name)?;
        Ok(state.entries[index].preset.id.clone())
    }

    /// Whether the model `name` is loaded and is to be unloaded once its
    /// requests end: asked to, or to make room for a load that someone still
    /// waits for. A load that nobody waits for any more is taken back at the
    /// manager's next turn, and the model it gave way to stays.
    pub fn gives_way(&self, name: &str) -> bool {
        let state = self.shared.lock();
        let Ok(index) = self.shared.resolve_request(&state, name) else { return false };
        let entry = &state.entries[index];
        let wanted = |taker: usize| {
            let taker = &state.entries[taker];
            taker.waiters > 0 || taker.asked
        };
        entry.phase == Phase::Loaded
            && (entry.unload_asked || entry.gives_way_to.is_some_and(wanted))
    }

    /// The model `name` if it is loaded now, as [`Models::acquire`] names
    /// it; nothing is loaded for this, and the hold is not a use of the
    /// model: reading its statistics or properties does not postpone its
    /// `idle-unload`.
    pub async fn loaded(&self, name: &str) -> Result<Lease, AcquireError> {
        let lease = self.take(name, false, false, &[]).await?;
        Ok(lease.expect("a wait that holds nothing waits for nothing it holds"))
    }

    /// The model `name`, loaded with `load`, for a caller that holds the
    /// models at the places `held`: `None` when its load waits for one of them.
    async fn take(
        &self,
        name: &str,
        load: bool,
        uses: bool,
        held: &[usize],
    ) -> Result<Option<Lease>, AcquireError> {
        let shared = &self.shared;
        let mut version = shared.version.subscribe();
        let mut waiting: Option<Waiter<'_>> = None;
        loop {
            {
                let mut state = shared.lock();
                if let Some(reason) = &state.restarting {
                    return Err(AcquireError::Restarting { reason: reason.clone() });
                }
                if state.stopping {
                    return Err(AcquireError::Stopping);
                }
                let draining = state.draining;
                let index = shared.resolve_request(&state, name)?;
                // A model the caller holds is to give way, to this load or to another.
                let held_gives_way = held
                    .iter()
                    .any(|&place| place != index && state.entries[place].gives_way_to.is_some());
                let now = shared.clock.now();
                let entry = &mut state.entries[index];
                if entry.phase == Phase::Loaded
                    && entry.broken.is_none()
                    && let Some(why) = entry.loaded.as_ref().and_then(|l| l.engine.failure())
                {
                    entry.broken = Some(why);
                    shared.wake.notify_one();
                }
                // A model that is to be unloaded takes no request but those
                // that waited for its load.
                let owed = waiting.as_ref().is_some_and(|waiter| waiter.owed(entry));
                let free = entry.broken.is_none()
                    && (owed || (entry.gives_way_to.is_none() && !entry.unload_asked));
                if let (Phase::Loaded, true, Some(loaded)) = (entry.phase, free, &entry.loaded) {
                    entry.leases += 1;
                    if uses {
                        entry.last_used = now;
                    }
                    return Ok(Some(Lease(Arc::new(Hold {
                        engine: Some(loaded.engine.clone()),
                        flight: loaded.flight.clone(),
                        id: entry.preset.id.clone(),
                        reasoning_format: entry.preset.options.reasoning_format,
                        defaults: entry.defaults.clone(),
                        drafting: loaded.drafting.clone(),
                        loaded_in: loaded.loaded_in.clone(),
                        ram: loaded.ram,
                        home: (shared.clone(), index),
                        uses,
                    }))));
                }
                if !load {
                    return Err(AcquireError::NotLoaded { model: entry.preset.id.clone() });
                }
                // The server stops: what is not loaded is loaded for nobody.
                if draining {
                    return Err(AcquireError::Stopping);
                }
                let attempts = entry.attempts;
                match &mut waiting {
                    None => {
                        entry.waiters += 1;
                        waiting = Some(Waiter { shared, index, since: attempts });
                    }
                    Some(waiter) if attempts > waiter.since => {
                        if let (Phase::Unloaded, Some(reason)) = (entry.phase, &entry.failure) {
                            let (model, reason) = (entry.preset.id.clone(), reason.clone());
                            return Err(AcquireError::Failed { model, reason });
                        }
                        // Loaded and unloaded again before this request had
                        // its turn: it waits for the next load. A model that
                        // is loaded now (its engine failed) owes it nothing.
                        if entry.phase != Phase::Loaded {
                            waiter.since = attempts;
                        }
                    }
                    Some(_) => {}
                }
                // The load finds no room and waits for a busy model to give way: when the
                // caller holds that model, the wait has no end.
                if held_gives_way && entry.blocked.is_some() {
                    return Ok(None);
                }
                if matches!(entry.phase, Phase::Unloaded | Phase::Fetching) {
                    shared.want(&mut state, index);
                    shared.wake.notify_one();
                }
            }
            if version.changed().await.is_err() {
                return Err(AcquireError::Stopping);
            }
        }
    }

    /// The server's RAM limit (`--ram`), which all loaded models and their ordinary memory
    /// hold within together; `None` without one. Not the room the models without a part of
    /// their own share ([`Loader::share_room`]), which is less.
    pub fn ram(&self) -> Option<u64> {
        self.shared.ram
    }

    /// Asks for the model `name` to be loaded, as `POST /models/load` does.
    /// Returns at once; the load is seen in the list and in the events.
    pub fn ask_load(&self, name: &str) -> Result<(), AcquireError> {
        let shared = &self.shared;
        let mut state = shared.lock();
        if state.stopping {
            return Err(AcquireError::Stopping);
        }
        let index = shared.resolve(&state, name)?;
        let entry = &mut state.entries[index];
        entry.unload_asked = false;
        match entry.phase {
            Phase::Unloaded | Phase::Fetching => {
                entry.asked = true;
                shared.want(&mut state, index);
            }
            // It joins the line of loads when the unload that runs has ended.
            Phase::Unloading => entry.asked = true,
            // The load that runs is its own from now on, also when that finds no room and
            // the request that wanted it goes away.
            Phase::Loading => entry.asked = true,
            // One that is to make room for another load is loaded again after that one.
            Phase::Loaded => entry.asked = entry.gives_way_to.is_some(),
        }
        drop(state);
        shared.changed();
        Ok(())
    }

    /// Asks for the model `name` to be unloaded, as `POST /models/unload`
    /// does: it gets no new requests and is unloaded when those that run have
    /// ended. Requests that come for it meanwhile load it again afterwards.
    /// Returns at once.
    pub fn ask_unload(&self, name: &str) -> Result<(), AcquireError> {
        let shared = &self.shared;
        let mut state = shared.lock();
        let index = shared.resolve(&state, name)?;
        let entry = &mut state.entries[index];
        // A load that nobody waits for is taken back as well.
        entry.asked = false;
        if matches!(entry.phase, Phase::Loaded | Phase::Loading) {
            entry.unload_asked = true;
        }
        drop(state);
        shared.changed();
        Ok(())
    }

    /// The ids of the presets.
    pub fn offered(&self) -> Vec<String> {
        self.shared.lock().entries.iter().map(|e| e.preset.id.clone()).collect()
    }

    /// The preset that answers to `name` (an id or an alias), loaded or not;
    /// `None` for a name no preset has.
    pub fn preset(&self, name: &str) -> Option<crate::preset::Preset> {
        let state = self.shared.lock();
        let index = self.shared.resolve(&state, name).ok()?;
        Some((*state.entries[index].preset).clone())
    }

    /// What a request to `name` gets for the fields it leaves out, loaded or
    /// not; `None` for a name no preset has.
    pub fn defaults(&self, name: &str) -> Option<Arc<Defaults>> {
        let state = self.shared.lock();
        let index = self.shared.resolve(&state, name).ok()?;
        Some(state.entries[index].defaults.clone())
    }

    /// Every model with its state, in the order of the preset file.
    pub fn list(&self) -> Vec<Listed> {
        let state = self.shared.lock();
        let listed = state.entries.iter().map(|entry| {
            let (status, reason) = entry.status();
            let model = entry.preset.id.clone();
            Listed {
                id: model.clone(),
                aliases: entry.preset.aliases.clone(),
                card: entry.card.clone(),
                status: ModelEvent { model, status, reason },
                defaults: entry.defaults.clone(),
                file_read: entry.file_read,
                load: (status == "loading")
                    .then(|| crate::progress::of(&entry.preset.id))
                    .flatten(),
                last_load_seconds: entry.last_load_seconds,
            }
        });
        listed.collect()
    }

    /// How far the first load of the server's one model has got, until it has ended; `None` after
    /// that, whatever becomes of the model.
    pub fn first_load(&self) -> Option<crate::progress::Load> {
        let state = self.shared.lock();
        let entry = state.entries.first().filter(|entry| entry.attempts == 0)?;
        // Between two accounts, as before the first, there is nothing to tell but that it loads.
        Some(crate::progress::of(&entry.preset.id).unwrap_or_default())
    }

    /// The changes of state from now on, with the list as it is now.
    pub fn watch(&self) -> (Vec<Listed>, broadcast::Receiver<ModelEvent>) {
        // Subscribed first: a change between the two is sent twice, not lost.
        let events = self.shared.events.subscribe();
        (self.list(), events)
    }

    /// Completes when the load of `name` that is in line or runs has ended:
    /// with the reason, if the model is not loaded then.
    pub async fn wait_loaded(&self, name: &str) -> Result<(), AcquireError> {
        self.acquire(name).await.map(drop)
    }

    /// The server is going to stop: a load that runs ends as soon as it can
    /// ([`Loader::stop`]), so that the stop does not wait for what fills its
    /// caches. Called at the first signal, before the running requests are
    /// waited for.
    pub fn stop_loads(&self) {
        self.shared.loader.stop();
    }

    /// The server takes no more requests and lets those that run finish (the
    /// first signal): a load that runs ends as soon as it can
    /// ([`Models::stop_loads`]), nothing more is loaded, and a request that
    /// waits for a model that is not loaded is told now that the server
    /// stops, instead of waiting for the load and running into the end of
    /// the drain. A loaded model serves on until [`Models::shutdown`].
    pub fn drain(&self) {
        self.stop_loads();
        self.shared.lock().draining = true;
        self.shared.changed();
    }

    /// Why the server restarts in place, once a model's engine was found
    /// stuck in a step, or a failure of an engine or a load took the devices
    /// from the process; `None` before.
    pub fn restarting(&self) -> Option<String> {
        self.shared.lock().restarting.clone()
    }

    /// Completes, with the reason, when the server is to restart in place: a
    /// model's engine is stuck in a step ([`Engine::stuck`]), or a failure of
    /// an engine ([`Engine::devices_lost`]) or a load
    /// ([`LoadFailure::DevicesLost`]) took the devices from the process.
    pub async fn restart_asked(&self) -> String {
        let mut asked = self.shared.restart.subscribe();
        let reason = asked.wait_for(Option::is_some).await.ok().and_then(|reason| reason.clone());
        match reason {
            Some(reason) => reason,
            None => std::future::pending().await,
        }
    }

    /// Unloads every model and ends the manager. Requests that wait for a
    /// model are told that the server is stopping; a load that runs is
    /// finished first, since the weights' way to the devices is not
    /// interrupted, but what fills its caches afterwards is cut short
    /// ([`Models::stop_loads`]). Returns when everything is released and the prompt caches are
    /// written, the devices first.
    pub async fn shutdown(&self) {
        self.stop_loads();
        self.shared.lock().stopping = true;
        self.shared.changed();
        let manager = self.manager.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(manager) = manager {
            let _ = manager.await;
        }
        if LateWriters::busy() {
            crate::tell!(
                "the devices are free; the prompt cache is still being written, for two minutes \
                 at most for each model"
            );
            if let Ok(false) = tokio::task::spawn_blocking(|| LateWriters::finish(|| false)).await {
                tracing::warn!("the prompt cache's drive hangs: going on without it");
            }
        }
    }
}

#[cfg(test)]
mod tests;
