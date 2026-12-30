//! Router mode without a GPU: the state machine of `ares_server::models` on a
//! scripted machine, and its routes.
//!
//! The machine is a loader with made-up devices: a model takes as many units
//! of a device as its preset names tokens of context, or all a device has
//! free when it names none, and what it takes comes back when it is unloaded.
//! That is the rule of the real loader in small, and the router decides by
//! it alone. Time is a clock the tests set; nothing here sleeps for a
//! duration (a test waits for a condition, however long the machine takes).

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::common::{
    DecisionPlan, Gate, MockEngine, Plan, Step, deliver_with, done, eventually, get, json, post,
    text,
};
use ares_api::{Engine, EngineError, FinishReason, ModelCard, Sampling};
use ares_server::models::{
    AcquireError, Clock, Drafting, Lease, LeftOut, LoadFailure, Loader, Models, Site, Unit,
};
use ares_server::preset::{Preset, Presets};
use ares_server::{Config, router_over};
use futures_util::StreamExt;
use tokio::sync::watch;

// --- the clock --------------------------------------------------------------

struct ManualClock(watch::Sender<Duration>);

impl ManualClock {
    fn new() -> Arc<Self> {
        Arc::new(Self(watch::channel(Duration::ZERO).0))
    }

    fn advance(&self, seconds: u64) {
        self.0.send_modify(|now| *now += Duration::from_secs(seconds));
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        *self.0.borrow()
    }

    fn sleep_until(&self, at: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        let mut now = self.0.subscribe();
        Box::pin(async move {
            let _ = now.wait_for(|now| *now >= at).await;
        })
    }
}

// --- the machine ------------------------------------------------------------

/// The least a model without a named context is loaded with next to others.
const LEAST: u64 = 2;

/// What a fetch waits for, and how it ends.
type Absent = (Gate, Result<(), String>);

#[derive(Default)]
struct Machine {
    /// Free units of every device.
    free: Mutex<Vec<u64>>,
    /// What the loader was asked to do, in order.
    log: Mutex<Vec<String>>,
    /// Loads that wait for the test.
    latches: Mutex<HashMap<String, Gate>>,
    /// Unloads that wait for the test.
    unload_latches: Mutex<HashMap<String, Gate>>,
    /// Loads that wait for the test before they look for room.
    plans: Mutex<HashMap<String, Gate>>,
    /// Looks for what is to be fetched that wait for the test.
    looks: Mutex<HashMap<String, Gate>>,
    /// Models whose file is broken.
    broken_files: Mutex<HashSet<String>>,
    /// Models whose load fails with an error that takes the devices from the
    /// process (an illegal address in a kernel of the load).
    losing_loads: Mutex<HashSet<String>>,
    /// What every load found.
    sites: Mutex<Vec<(String, Site)>>,
    /// The engine of every model, as last loaded.
    engines: Mutex<HashMap<String, Arc<MockEngine>>>,
    /// What a model's engine does with a request, where it is not the usual.
    scripts: Mutex<HashMap<String, Vec<Step>>>,
    /// Models by name that are not there: what their fetch waits for, and how
    /// it ends.
    absent: Mutex<HashMap<String, Absent>>,
    /// What the models without a part of their own were told they share, in order.
    rooms: Mutex<Vec<Option<u64>>>,
    /// What a model drafts with and what its load left out, where it is not nothing.
    drafting: Mutex<HashMap<String, Drafting>>,
    /// Whether the engines answer decisions (System One); they refuse them otherwise.
    deciding: Mutex<bool>,
}

impl Machine {
    fn new(devices: &[u64]) -> Arc<Self> {
        Arc::new(Self { free: Mutex::new(devices.to_vec()), ..Self::default() })
    }

    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }

    fn free(&self) -> Vec<u64> {
        self.free.lock().unwrap().clone()
    }

    fn latch(&self, model: &str) -> Gate {
        let latch = Gate::default();
        self.latches.lock().unwrap().insert(model.to_owned(), latch.clone());
        latch
    }

    /// The model's next load looks for room once the test opens the gate; it logs that it
    /// has begun.
    fn plan_latch(&self, model: &str) -> Gate {
        let latch = Gate::default();
        self.plans.lock().unwrap().insert(model.to_owned(), latch.clone());
        latch
    }

    /// The look for what the model's next load has to fetch lasts until the test opens the
    /// gate; it logs that it has begun.
    fn look_latch(&self, model: &str) -> Gate {
        let latch = Gate::default();
        self.looks.lock().unwrap().insert(model.to_owned(), latch.clone());
        latch
    }

    /// The model's next unload lasts until the test opens the gate.
    fn unload_latch(&self, model: &str) -> Gate {
        let latch = Gate::default();
        self.unload_latches.lock().unwrap().insert(model.to_owned(), latch.clone());
        latch
    }

    /// The model's files are to be fetched first, which ends as `result` says
    /// once the test opens the gate.
    fn absent(&self, model: &str, result: Result<(), &str>) -> Gate {
        let gate = Gate::default();
        let result = result.map_err(str::to_owned);
        self.absent.lock().unwrap().insert(model.to_owned(), (gate.clone(), result));
        gate
    }

    fn engine(&self, model: &str) -> Arc<MockEngine> {
        self.engines.lock().unwrap()[model].clone()
    }

    fn site(&self, model: &str) -> Site {
        let sites = self.sites.lock().unwrap();
        sites.iter().rev().find(|(id, _)| id == model).expect("the model was loaded").1
    }
}

struct Loads(Arc<Machine>);

struct Running {
    machine: Arc<Machine>,
    id: String,
    engine: Arc<MockEngine>,
    taken: Vec<(usize, u64)>,
    ram: u64,
    drafting: Drafting,
}

impl Unit for Running {
    fn engine(&self) -> Arc<dyn Engine> {
        self.engine.clone()
    }

    fn ram(&self) -> u64 {
        self.ram
    }

    fn drafting(&self) -> Drafting {
        self.drafting.clone()
    }

    fn unload(self: Box<Self>) {
        let latch = self.machine.unload_latches.lock().unwrap().remove(&self.id);
        if let Some(latch) = latch {
            latch.wait();
        }
        let mut free = self.machine.free.lock().unwrap();
        for (device, units) in &self.taken {
            free[*device] += units;
        }
        self.machine.log.lock().unwrap().push(format!("unload {}", self.id));
    }
}

impl Loader for Loads {
    fn load(&self, preset: &Preset, site: &Site) -> Result<Box<dyn Unit>, LoadFailure> {
        let machine = &self.0;
        let id = preset.id.clone();
        machine.sites.lock().unwrap().push((id.clone(), *site));
        let plan = machine.plans.lock().unwrap().remove(&id);
        if let Some(latch) = plan {
            machine.log.lock().unwrap().push(format!("plan {id}"));
            latch.wait();
        }
        if machine.broken_files.lock().unwrap().contains(&id) {
            return Err(LoadFailure::Failed(format!("the file of {id} is not a model")));
        }
        if machine.losing_loads.lock().unwrap().contains(&id) {
            machine.log.lock().unwrap().push(format!("lose the devices loading {id}"));
            return Err(LoadFailure::DevicesLost(format!(
                "device 0: cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (700) while {id} \
                 was loaded"
            )));
        }
        // The plan: what the model takes of which device.
        let devices = preset.options.load.devices.clone().unwrap_or_else(|| vec![0]);
        let mut free = machine.free.lock().unwrap();
        let mut taken = Vec::new();
        for device in devices {
            let device = device as usize;
            let units = match preset.options.load.context {
                Some(context) => u64::from(context),
                None => free[device],
            };
            let least = if preset.options.load.context.is_some() { units } else { LEAST };
            if free[device] < least || (units == 0 && site.beside) {
                return Err(LoadFailure::NoRoom(format!(
                    "device {device} has {} free and {id} takes {least}",
                    free[device]
                )));
            }
            if units == 0 {
                return Err(LoadFailure::Failed(format!("device {device} has no room for {id}")));
            }
            taken.push((device, units));
        }
        for (device, units) in &taken {
            free[*device] -= units;
        }
        drop(free);
        machine.log.lock().unwrap().push(format!("load {id}"));
        // The weights take their time.
        let latch = machine.latches.lock().unwrap().remove(&id);
        if let Some(latch) = latch {
            latch.wait();
        }
        let script = machine.scripts.lock().unwrap().get(&id).cloned().unwrap_or_else(|| {
            vec![text(&format!("hello from {id}")), done(FinishReason::Stop, 3, 2)]
        });
        let card = ModelCard { id: id.clone(), context_length: 4096, created: 1_700_000_000 };
        let decisions = if *machine.deciding.lock().unwrap() {
            DecisionPlan::Script(vec![deliver_with(first_option)])
        } else {
            DecisionPlan::Reject(EngineError::Unsupported("no decisions here".into()))
        };
        let engine = MockEngine::with_models(vec![card], Plan::Script(script), decisions);
        machine.engines.lock().unwrap().insert(id.clone(), engine.clone());
        // A model that shares the server's limit takes of it for sure what it locks to run:
        // a byte here.
        let ram = match site.shared {
            Some(_) => site.ram.unwrap_or(0).min(1),
            None => site.ram.unwrap_or(0),
        };
        let drafting = machine.drafting.lock().unwrap().get(&id).cloned().unwrap_or_default();
        Ok(Box::new(Running { machine: machine.clone(), id, engine, taken, ram, drafting }))
    }

    fn fetches(&self, preset: &Preset, _: Option<u64>) -> Option<String> {
        let look = self.0.looks.lock().unwrap().remove(&preset.id);
        if let Some(latch) = look {
            self.0.log.lock().unwrap().push(format!("look for {}", preset.id));
            latch.wait();
        }
        let absent = self.0.absent.lock().unwrap().contains_key(&preset.id);
        absent.then(|| format!("the files of {}", preset.id))
    }

    fn fetch(&self, preset: &Preset, ram: Option<u64>) -> Result<(), LoadFailure> {
        let id = preset.id.clone();
        self.0.log.lock().unwrap().push(format!("fetch {id} with {ram:?}"));
        let (gate, result) = self.0.absent.lock().unwrap()[&id].clone();
        gate.wait();
        if result.is_ok() {
            self.0.absent.lock().unwrap().remove(&id);
        }
        self.0.log.lock().unwrap().push(format!("fetched {id}"));
        result.map_err(LoadFailure::Failed)
    }

    fn stop(&self) {
        self.0.log.lock().unwrap().push("stop".into());
    }

    fn share_room(&self, room: Option<u64>) {
        self.0.rooms.lock().unwrap().push(room);
    }
}

/// A server over the presets of `ini` on a machine with `devices`.
struct World {
    machine: Arc<Machine>,
    clock: Arc<ManualClock>,
    models: Arc<Models>,
}

fn presets(ini: &str) -> Presets {
    Presets::parse(ini, Path::new("models.ini"), &[], &|_| true).expect("the presets are valid")
}

fn world(ini: &str, devices: &[u64]) -> World {
    let machine = Machine::new(devices);
    let clock = ManualClock::new();
    let loader = Arc::new(Loads(machine.clone()));
    let models = Arc::new(Models::start(presets(ini), loader, clock.clone()));
    World { machine, clock, models }
}

impl World {
    fn status(&self, model: &str) -> (String, Option<String>) {
        let listed = self.models.list();
        let status = listed.iter().find(|m| m.id == model).expect("listed").status.clone();
        (status.status.to_owned(), status.reason)
    }

    fn is(&self, model: &str, status: &str) -> bool {
        self.status(model).0 == status
    }

    /// A request for `model` that runs next to the test.
    fn request(&self, model: &str) -> tokio::task::JoinHandle<Result<Lease, AcquireError>> {
        let (models, model) = (self.models.clone(), model.to_owned());
        tokio::spawn(async move { models.acquire(&model).await })
    }

    async fn until(&self, model: &str, status: &str) {
        eventually(&format!("{model} to be {status}"), || self.is(model, status)).await;
    }

    async fn until_logged(&self, line: &str) {
        eventually(line, || self.machine.log().iter().any(|l| l == line)).await;
    }
}

const THREE: &str = "\
[a]
model = /a.gguf
aliases = first, gpt-4o
context = 4
[b]
model = /b.gguf
context = 4
[c]
model = /c.gguf
context = 6
[d]
model = /d.gguf
devices = 1
";

// --- load on request ----------------------------------------------------------

#[tokio::test]
async fn a_request_loads_the_model_it_names_by_id_or_alias() {
    let w = world(THREE, &[10, 10]);
    assert!(w.is("a", "unloaded") && w.is("b", "unloaded"));
    assert!(w.machine.log().is_empty(), "nothing is loaded before a request");

    let lease = w.models.acquire("gpt-4o").await.unwrap();
    assert_eq!(lease.id(), "a", "the engine is asked under the model's id");
    assert_eq!(lease.engine().models()[0].id, "a");
    assert!(w.is("a", "loaded") && w.is("b", "unloaded"));
    // A second request finds it loaded.
    let again = w.models.acquire("a").await.unwrap();
    assert_eq!(w.machine.log(), ["load a"]);
    drop((lease, again));

    let unknown = w.models.acquire("nope").await.unwrap_err();
    assert_eq!(
        unknown,
        AcquireError::NotFound {
            model: "nope".into(),
            available: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        }
    );
    // Asking whether a model is loaded loads nothing.
    let not_loaded = w.models.loaded("b").await.unwrap_err();
    assert_eq!(not_loaded, AcquireError::NotLoaded { model: "b".into() });
    assert_eq!(w.machine.log(), ["load a"]);
}

#[tokio::test]
async fn a_server_of_one_model_serves_every_name_and_loads_by_name_alone() {
    let w = world("[only]\nmodel = /only.gguf\ncontext = 4\n", &[10]);
    // A name no preset has is the one model, which the request loads and
    // which is handed over under its id.
    let lease = w.models.acquire("Qwen3.8-27B Ares").await.unwrap();
    assert_eq!(lease.id(), "only");
    assert_eq!(lease.engine().models()[0].id, "only");
    assert_eq!(w.machine.log(), ["load only"]);
    // The model's own name is still its name, and asking loads nothing.
    drop(w.models.acquire("only").await.unwrap());
    assert_eq!(w.models.loaded("whatever").await.unwrap().id(), "only");
    assert_eq!(w.machine.log(), ["load only"]);
    // What is loaded and unloaded is named: a name no preset has does nothing.
    let not_found =
        || Err(AcquireError::NotFound { model: "whatever".into(), available: vec!["only".into()] });
    assert_eq!(w.models.ask_unload("whatever"), not_found());
    assert_eq!(w.models.ask_load("whatever"), not_found());
    assert!(w.models.preset("whatever").is_none());
    assert!(w.is("only", "loaded"));

    // What a route says of the model it took is read from that model's preset, not from the
    // name the request gave.
    let w = world("[only]\nmodel = /only.gguf\ncontext = 4\nparallel = 8\n", &[10]);
    let app = router_over(w.models.clone(), Config::default());
    drop(w.models.acquire("only").await.unwrap());
    let (status, props) = json(get(&app, "/props?model=whatever").await).await;
    assert_eq!(status, 200, "{props}");
    assert_eq!(props["model"], "only");
    assert_eq!(props["total_slots"], 8, "{props}");

    // A model that is not loaded is not loaded for a name that is not its own.
    let w = world("[only]\nmodel = /only.gguf\ncontext = 4\nload-on-startup = false\n", &[10]);
    assert_eq!(
        w.models.loaded("whatever").await.unwrap_err(),
        AcquireError::NotLoaded { model: "only".into() }
    );
    assert!(w.machine.log().is_empty());
}

#[tokio::test]
async fn requests_for_a_model_that_is_loading_wait_for_the_one_load() {
    let w = world(THREE, &[10, 10]);
    let weights = w.machine.latch("a");
    let requests: Vec<_> = ["a", "first", "a"].iter().map(|name| w.request(name)).collect();
    w.until_logged("load a").await;
    assert_eq!(w.status("a"), ("loading".to_owned(), None));
    assert!(requests.iter().all(|request| !request.is_finished()));

    weights.open();
    for request in requests {
        assert_eq!(request.await.unwrap().unwrap().id(), "a");
    }
    assert_eq!(w.machine.log(), ["load a"], "one load serves all three");
}

/// A server of one model answers while it loads it: 503 with llama-server's words and how far it is,
/// so that whoever waits for the 200 of `/health` waits on, and a request that runs the model waits
/// for the load. Once it was loaded the routes answer as ever, also when it is unloaded.
#[tokio::test]
async fn a_server_that_loads_its_one_model_says_so() {
    let w = world("[a]\nmodel = /a.gguf\ncontext = 4\nload-on-startup = true\n", &[10]);
    let weights = w.machine.latch("a");
    let config = Config { tells_the_load: true, ..Config::default() };
    let app = router_over(w.models.clone(), config);
    for path in ["/health", "/v1/models", "/props", "/metrics", "/slots"] {
        let response = get(&app, path).await;
        assert_eq!(response.headers()["retry-after"], "5", "{path}");
        let (status, answer) = json(response).await;
        assert_eq!(status, 503, "{path}: {answer}");
        let error = &answer["error"];
        assert!(error["message"].as_str().unwrap().starts_with("Loading model: "), "{answer}");
        assert_eq!((&error["type"], &error["code"]), (&"unavailable_error".into(), &503.into()));
        assert_eq!(answer["load"]["phase"], "planning", "{answer}");
        assert!(answer["load"]["doing"].is_string() && answer["load"]["elapsed_seconds"].is_u64());
        assert!(answer["load"].get("first_start").is_none(), "{answer}");
    }
    // Its own answer comes after the load.
    let chat = r#"{"model": "a", "messages": [{"role": "user", "content": "hi"}]}"#;
    let asked = tokio::spawn({
        let app = app.clone();
        async move { json(post(&app, "/v1/chat/completions", chat).await).await }
    });
    w.until_logged("load a").await;
    assert!(!asked.is_finished());
    weights.open();
    let (status, answer) = asked.await.unwrap();
    assert_eq!(status, 200, "{answer}");
    assert_eq!(get(&app, "/health").await.status(), 200);
    assert_eq!(get(&app, "/v1/models").await.status(), 200);
    w.models.ask_unload("a").unwrap();
    w.until("a", "unloaded").await;
    assert_eq!(get(&app, "/health").await.status(), 200, "the server is there");

    // A server of several models, which loads them as they are named, is ready from the start.
    let several = world(THREE, &[10, 10]);
    let app = router_over(several.models.clone(), Config::default());
    assert_eq!(get(&app, "/health").await.status(), 200);
}

#[tokio::test]
async fn a_request_that_goes_away_while_it_waits_leaves_no_load_behind_it() {
    let w = world(THREE, &[10, 10]);
    // A load that has begun is finished, and the model is then idle.
    let weights = w.machine.latch("a");
    let gone = w.request("a");
    w.until_logged("load a").await;
    // b waits in line behind the load of a, and its only request goes away.
    let queued = w.request("b");
    eventually("b to be in line", || w.is("b", "loading")).await;
    queued.abort();
    gone.abort();
    let _ = (queued.await, gone.await);
    weights.open();
    w.until("a", "loaded").await;

    // The line is served in order: had b still been in it, it came before d.
    drop(w.models.acquire("d").await.unwrap());
    assert_eq!(w.machine.log(), ["load a", "load d"]);
    assert!(w.is("b", "unloaded"));
    // Nothing holds a: it gives way like any idle model.
    w.models.ask_unload("a").unwrap();
    w.until("a", "unloaded").await;
}

// --- making room ----------------------------------------------------------------

#[tokio::test]
async fn the_model_idle_the_longest_makes_room_and_no_other() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.unwrap());
    w.clock.advance(1);
    drop(w.models.acquire("b").await.unwrap());
    w.clock.advance(1);
    // a is used again: b is now the one idle the longest.
    drop(w.models.acquire("a").await.unwrap());
    w.clock.advance(1);
    assert_eq!(w.machine.free(), [2, 10]);

    // c takes 6 of the device and 2 are free: one model has to go, and one is enough.
    drop(w.models.acquire("c").await.unwrap());
    assert_eq!(w.machine.log(), ["load a", "load b", "unload b", "load c"]);
    assert!(w.is("a", "loaded") && w.is("b", "unloaded") && w.is("c", "loaded"));
    assert_eq!(w.machine.free(), [0, 10]);

    // A model for the other device needs nobody's room: three are loaded,
    // because the devices hold three.
    drop(w.models.acquire("d").await.unwrap());
    assert_eq!(w.machine.log().len(), 5);
    assert!(w.is("a", "loaded") && w.is("c", "loaded") && w.is("d", "loaded"));
    assert_eq!(w.machine.free(), [0, 0], "without a context it took all the device had");
    // It was planned as a model that others are loaded next to.
    assert!(w.machine.site("d").beside && !w.machine.site("a").beside);
}

#[tokio::test]
async fn a_model_that_serves_requests_is_not_unloaded_under_them() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";
    let w = world(ini, &[10]);
    let running = w.models.acquire("a").await.unwrap();

    // b needs the room of a, which is busy: b's request waits.
    let for_b = w.request("b");
    eventually("b to wait for room", || w.status("b").1.is_some()).await;
    let (status, reason) = w.status("b");
    assert_eq!(status, "loading");
    assert!(reason.unwrap().starts_with("waiting for room: device 0 has 2 free and b takes 8"));
    assert!(w.is("a", "loaded") && !for_b.is_finished());
    assert_eq!(w.machine.log(), ["load a"], "a is not unloaded under its request");
    // a gives way: a request that comes for it now waits in line behind b.
    let for_a = w.request("a");
    eventually("a's new request to be in line", || {
        w.models.list().iter().any(|m| m.id == "a") && !for_a.is_finished()
    })
    .await;
    assert_eq!(
        w.models.loaded("a").await.unwrap_err(),
        AcquireError::NotLoaded { model: "a".into() },
        "a model that gives way takes no new request"
    );

    // The running request ends: a is unloaded, b loaded, and b's request served.
    drop(running);
    let on_b = for_b.await.unwrap().unwrap();
    assert_eq!(on_b.id(), "b");
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b"]);
    assert!(!for_a.is_finished(), "b is busy now, and a waits for it in turn");
    drop(on_b);
    assert_eq!(for_a.await.unwrap().unwrap().id(), "a");
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b", "unload b", "load a"]);
}

#[tokio::test]
async fn a_busy_model_keeps_serving_when_the_request_that_wanted_its_room_goes_away() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";
    let w = world(ini, &[10]);
    let running = w.models.acquire("a").await.unwrap();
    let for_b = w.request("b");
    eventually("b to wait for room", || w.status("b").1.is_some()).await;
    for_b.abort();
    let _ = for_b.await;
    // Nobody wants b any more: a takes requests again and is not unloaded.
    let again = w.models.acquire("a").await.unwrap();
    drop((running, again));
    assert!(w.is("a", "loaded") && w.is("b", "unloaded"));
    assert_eq!(w.machine.log(), ["load a"]);
}

#[tokio::test]
async fn two_loads_that_wait_for_one_busy_model_are_both_served_when_one_of_them_goes_away() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n\
               [c]\nmodel = /c.gguf\ncontext = 8\n";
    let w = world(ini, &[10]);
    let running = w.models.acquire("a").await.unwrap();
    let for_b = w.request("b");
    eventually("b to wait for room", || w.status("b").1.is_some()).await;
    let for_c = w.request("c");
    eventually("c to wait for room", || w.status("c").1.is_some()).await;
    // The request a gave way to goes away: the other still gets its room.
    for_b.abort();
    let _ = for_b.await;
    drop(running);
    assert_eq!(for_c.await.unwrap().unwrap().id(), "c");
    assert_eq!(w.machine.log(), ["load a", "unload a", "load c"]);
}

#[tokio::test]
async fn the_ram_limit_makes_room_like_a_device_does() {
    let ini = "\
[*]
ram = 10
[a]
model = /a.gguf
context = 1
ram = 6
[b]
model = /b.gguf
context = 1
ram = 6
[c]
model = /c.gguf
context = 1
";
    let w = world(ini, &[10]);
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(
        w.machine.site("a"),
        Site { beside: false, ram: Some(6), named_ram: Some(6), ram_is_rest: false, shared: None }
    );
    // The device has room for both; the server's RAM has not.
    drop(w.models.acquire("b").await.unwrap());
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b"]);
    // A model without a part of its own takes what the limit has left.
    drop(w.models.acquire("c").await.unwrap());
    assert_eq!(
        w.machine.site("c"),
        Site {
            beside: true,
            ram: Some(4),
            named_ram: Some(10),
            ram_is_rest: true,
            shared: Some(4)
        }
    );
    assert!(w.is("b", "loaded") && w.is("c", "loaded"));
}

/// A part of the server's limit that a model names is its whole, whatever was loaded first:
/// the models without a part of their own share what the parts leave, from before the part's
/// load until its model is unloaded.
#[tokio::test]
async fn a_part_of_its_own_is_kept_from_the_models_that_share_the_limit() {
    let ini = "\
[*]
ram = 24
[a]
model = /a.gguf
context = 1
[b]
model = /b.gguf
context = 1
ram = 12
";
    let w = world(ini, &[10]);
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(
        w.machine.site("a"),
        Site {
            beside: false,
            ram: Some(24),
            named_ram: Some(24),
            ram_is_rest: false,
            shared: Some(24)
        }
    );
    drop(w.models.acquire("b").await.unwrap());
    assert!(w.is("a", "loaded") && w.is("b", "loaded"));
    // Before b's load its part is out of what a shares.
    assert_eq!(w.machine.rooms.lock().unwrap()[..3], [Some(24), Some(24), Some(12)]);
    // The process holds both, so its resident memory is held to the whole limit, not to the
    // room a shares (#343).
    assert_eq!(w.models.ram(), Some(24));
    w.models.ask_unload("b").unwrap();
    w.until("b", "unloaded").await;
    // Before a's load and after it, before b's load and after it, after b's unload.
    assert_eq!(
        *w.machine.rooms.lock().unwrap(),
        [Some(24), Some(24), Some(12), Some(12), Some(24)]
    );
}

/// Models that name no part of the server's limit share it: each takes of it for sure only
/// what it locks to run, and none is unloaded for another while that fits.
#[tokio::test]
async fn models_without_a_part_of_their_own_share_the_ram_limit() {
    let ini = "\
[*]
ram = 10
[a]
model = /a.gguf
context = 1
[b]
model = /b.gguf
context = 1
[c]
model = /c.gguf
context = 1
ram = 9
";
    let w = world(ini, &[10]);
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(
        w.machine.site("a"),
        Site {
            beside: false,
            ram: Some(10),
            named_ram: Some(10),
            ram_is_rest: false,
            shared: Some(10)
        }
    );
    drop(w.models.acquire("b").await.unwrap());
    assert_eq!(
        w.machine.site("b"),
        Site {
            beside: true,
            ram: Some(9),
            named_ram: Some(10),
            ram_is_rest: true,
            shared: Some(10)
        }
    );
    assert_eq!(w.machine.log(), ["load a", "load b"]);
    assert!(w.is("a", "loaded") && w.is("b", "loaded"));
    // A part of its own is booked whole: 9 do not fit beside what the two lock.
    drop(w.models.acquire("c").await.unwrap());
    assert!(w.is("c", "loaded"));
    assert_eq!(w.machine.log()[2], "unload a");
}

/// Without a limit of the server there are no parts of a limit to fit into:
/// every model is loaded with its own limit or none, whatever is loaded
/// beside it, and none is unloaded for another's RAM. What they hold they
/// share by following the machine's memory (`ares_runtime::Machine`).
#[tokio::test]
async fn without_a_limit_of_the_server_no_model_makes_room_for_anothers_ram() {
    let ini = "\
[a]
model = /a.gguf
context = 1
[b]
model = /b.gguf
context = 1
ram = 6
[c]
model = /c.gguf
context = 1
";
    let w = world(ini, &[10]);
    for model in ["a", "b", "c"] {
        drop(w.models.acquire(model).await.unwrap());
    }
    assert_eq!(
        w.machine.site("a"),
        Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    );
    assert_eq!(
        w.machine.site("b"),
        Site { beside: true, ram: Some(6), named_ram: Some(6), ram_is_rest: false, shared: None }
    );
    assert_eq!(
        w.machine.site("c"),
        Site { beside: true, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    );
    assert_eq!(w.machine.log(), ["load a", "load b", "load c"]);
}

// --- idle unload ----------------------------------------------------------------

#[tokio::test]
async fn a_model_is_unloaded_when_it_was_idle_for_its_time_and_loaded_again_on_request() {
    let ini = "\
[a]
model = /a.gguf
context = 4
idle-unload = 60
[b]
model = /b.gguf
context = 4
";
    let w = world(ini, &[10]);
    let lease = w.models.acquire("a").await.unwrap();
    drop(w.models.acquire("b").await.unwrap());
    // A request that runs longer than the idle time keeps its model.
    w.clock.advance(1000);
    assert!(w.is("a", "loaded"));
    drop(lease);
    // The time counts from the end of the last request.
    w.clock.advance(59);
    drop(w.models.acquire("b").await.unwrap());
    assert!(w.is("a", "loaded"), "one second before its time");
    assert_eq!(w.machine.free(), [2]);
    w.clock.advance(1);
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load a", "load b", "unload a"]);
    assert_eq!(w.machine.free(), [6], "what it held is back");
    // b has no idle time and stays, however long.
    w.clock.advance(100_000);
    drop(w.models.acquire("a").await.unwrap());
    assert!(w.is("a", "loaded") && w.is("b", "loaded"));
    assert_eq!(w.machine.log(), ["load a", "load b", "unload a", "load a"]);
}

#[tokio::test]
async fn reading_a_loaded_model_does_not_postpone_its_idle_unload() {
    let w = world("[a]\nmodel = /a.gguf\ncontext = 4\nidle-unload = 60\n", &[10]);
    drop(w.models.acquire("a").await.unwrap());
    // A monitor that reads statistics every ten seconds.
    for _ in 0..5 {
        w.clock.advance(10);
        drop(w.models.loaded("a").await.unwrap());
        assert!(w.is("a", "loaded"));
    }
    // A read that is open when the time runs out does not hold the clock either.
    let reading = w.models.loaded("a").await.unwrap();
    w.clock.advance(10);
    drop(reading);
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load a", "unload a"]);
}

#[tokio::test]
async fn reading_or_setting_lora_adapters_does_not_load_a_model_or_postpone_its_idle_unload() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 4\nidle-unload = 60\n";
    let w = world(ini, &[10]);
    let app = router_over(w.models.clone(), Config::default());
    let (status, body) = json(get(&app, "/lora-adapters?model=a").await).await;
    assert_eq!(status.as_u16(), 503, "{body}");
    let (status, body) = json(post(&app, "/lora-adapters?model=a", "[]").await).await;
    assert_eq!(status.as_u16(), 503, "{body}");
    assert!(w.machine.log().is_empty(), "the adapter routes loaded nothing");

    drop(w.models.acquire("a").await.unwrap());
    w.clock.advance(59);
    let (status, body) = json(get(&app, "/lora-adapters?model=a").await).await;
    assert_eq!(status.as_u16(), 200, "{body}");
    assert_eq!(body, serde_json::json!([]));
    w.clock.advance(1);
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load a", "unload a"]);
}

/// A request that still tokenizes its prompt in the engine holds its model:
/// the client that left does not take the lease away with it (#402).
#[tokio::test]
async fn a_model_stays_while_the_prompt_of_a_client_that_left_is_tokenized() {
    let gate = Gate::default();
    let w = world("[a]\nmodel = /a.gguf\ncontext = 4\nidle-unload = 60\n", &[10]);
    let app = router_over(w.models.clone(), Config::default());
    drop(w.models.acquire("a").await.unwrap());
    let engine = w.machine.engine("a");
    engine.hold_submissions(&gate);
    let call = tokio::spawn({
        let app = app.clone();
        async move {
            let body = r#"{"model": "a", "messages": [{"role": "user", "content": "hi"}]}"#;
            post(&app, "/v1/chat/completions", body).await
        }
    });
    eventually("the request to reach the engine", || engine.submitted().len() == 1).await;
    call.abort();
    let _ = call.await;

    w.clock.advance(1000);
    w.models.ask_unload("a").unwrap();
    for _ in 0..25 {
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(w.machine.log(), ["load a"], "the prompt still holds the model");
    }

    gate.open();
    eventually("the cancel", || engine.cancelled().len() == 1).await;
    w.until("a", "unloaded").await;
    assert_eq!(engine.cancelled(), [engine.submitted()[0].id]);
    assert_eq!(w.machine.log(), ["load a", "unload a"]);
}

// --- failures -------------------------------------------------------------------

#[tokio::test]
async fn a_load_that_fails_is_told_to_everyone_who_waited_and_leaves_the_others_serving() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.unwrap());
    w.machine.broken_files.lock().unwrap().insert("b".into());
    let first = w.request("b");
    let second = w.request("b");
    for request in [first, second] {
        assert_eq!(
            request.await.unwrap().unwrap_err(),
            AcquireError::Failed {
                model: "b".into(),
                reason: "the file of b is not a model".into()
            }
        );
    }
    assert_eq!(w.status("b"), ("failed".into(), Some("the file of b is not a model".into())));
    // The others are not touched, and still serve.
    assert!(w.is("a", "loaded"));
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(w.machine.log(), ["load a"]);

    // The next request tries again.
    w.machine.broken_files.lock().unwrap().clear();
    drop(w.models.acquire("b").await.unwrap());
    assert_eq!(w.status("b"), ("loaded".into(), None));
}

#[tokio::test]
async fn a_model_that_fits_nowhere_fails_with_the_plan_when_nothing_is_left_to_unload() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 4\n[huge]\nmodel = /h.gguf\ncontext = 99\n";
    let w = world(ini, &[10]);
    drop(w.models.acquire("a").await.unwrap());
    let error = w.models.acquire("huge").await.unwrap_err();
    let AcquireError::Failed { reason, .. } = error else { panic!("{error:?}") };
    assert_eq!(reason, "device 0 has 10 free and huge takes 99");
    assert_eq!(w.machine.log(), ["load a", "unload a"], "the idle model made way first");
}

#[tokio::test]
async fn an_engine_that_fails_takes_its_model_down_and_no_other() {
    let w = world(THREE, &[10, 10]);
    let on_a = w.models.acquire("a").await.unwrap();
    drop(w.models.acquire("d").await.unwrap());
    w.machine.engine("a").set_failure("device 0 failed: Xid 79");

    // It gets no new request, and is unloaded when the ones it failed have ended. Poll the
    // request once so it has registered as waiting before the lease is dropped: on the
    // current_thread runtime a spawned request may not have been polled at all by then, and
    // the unload would take the model down before it waited (#259).
    let mut next = Box::pin(w.models.acquire("a"));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(
        std::future::Future::poll(next.as_mut(), &mut cx).is_pending(),
        "a's next request waits on the broken model"
    );
    assert!(w.is("a", "loaded"));
    drop(on_a);
    let error = next.await.unwrap_err();
    let AcquireError::Failed { model, reason } = error else { panic!("{error:?}") };
    assert_eq!(model, "a");
    assert_eq!(
        reason,
        "the model was taken down because its engine failed: device 0 failed: Xid 79"
    );
    assert_eq!(w.status("a"), ("failed".into(), Some(reason)));
    assert_eq!(w.machine.log(), ["load a", "load d", "unload a"]);
    // The model on the other device serves on.
    drop(w.models.acquire("d").await.unwrap());
    assert!(w.is("d", "loaded"));
    // A request loads the failed one again.
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(w.status("a"), ("loaded".into(), None));
}

#[tokio::test]
async fn an_engine_stuck_in_a_step_asks_for_a_restart_and_every_request_is_told_so() {
    let w = world(THREE, &[10, 10]);
    let on_a = w.models.acquire("a").await.unwrap();
    drop(w.models.acquire("d").await.unwrap());
    w.machine.engine("a").set_stuck("the engine has been in one step for 600 s");

    // A request to the model finds it stuck: the server is to restart in
    // place, whoever still holds the model, and every request is told so.
    let next = w.request("a").await.unwrap().unwrap_err();
    let reason = "the engine of the model 'a' is stuck: the engine has been in one step for 600 s";
    assert_eq!(next, AcquireError::Restarting { reason: reason.into() });
    assert_eq!(w.models.restart_asked().await, reason);
    assert_eq!(w.models.restarting().as_deref(), Some(reason));
    let other = w.models.acquire("d").await.unwrap_err();
    assert_eq!(other, AcquireError::Restarting { reason: reason.into() });
    // The stuck model's unit is left as it is, for the new image to free:
    // an unload would ask its driver to free what it holds.
    drop(on_a);
    w.models.shutdown().await;
    assert_eq!(w.machine.log(), ["load a", "load d", "stop", "unload d"]);
}

/// A failure that took the devices from the process (the CUDA driver refuses every device to it
/// after an illegal address, #236): no model can be loaded in it again, so the server restarts in
/// place as for a stuck engine, and the other models are not offered a load that must fail.
#[tokio::test]
async fn an_engine_whose_failure_lost_the_devices_asks_for_a_restart() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.unwrap());
    drop(w.models.acquire("d").await.unwrap());
    let why = "device 0: cuEventQuery failed: CUDA_ERROR_ILLEGAL_ADDRESS (700)";
    w.machine.engine("a").set_devices_lost(why);

    let next = w.request("a").await.unwrap().unwrap_err();
    let reason = format!(
        "the engine of the model 'a' failed, and the driver refuses every device to the process \
         since: {why}"
    );
    assert_eq!(next, AcquireError::Restarting { reason: reason.clone() });
    assert_eq!(w.models.restart_asked().await, reason);
    let other = w.models.acquire("d").await.unwrap_err();
    assert_eq!(other, AcquireError::Restarting { reason: reason.clone() });
    w.models.shutdown().await;
    assert_eq!(w.machine.log(), ["load a", "load d", "stop", "unload d"]);
}

/// A load that fails with an error that took the devices from the process (a kernel of the load,
/// the near-page measurement or the experts' upload, ends in an illegal address, #236): every
/// later load would fail the same way, so the server restarts in place, as for an engine whose
/// failure did, and everyone who waits for a model is told so.
#[tokio::test]
async fn a_load_whose_failure_lost_the_devices_asks_for_a_restart() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.unwrap());
    w.machine.losing_loads.lock().unwrap().insert("b".into());
    let first = w.request("b");
    let second = w.request("b");
    let why = "device 0: cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (700) while b was \
               loaded";
    let reason = format!(
        "the load of the model 'b' failed, and the driver refuses every device to the process \
         since: {why}"
    );
    for request in [first, second] {
        let error = request.await.unwrap().unwrap_err();
        assert_eq!(error, AcquireError::Restarting { reason: reason.clone() });
    }
    assert_eq!(w.models.restart_asked().await, reason);
    assert_eq!(w.models.restarting().as_deref(), Some(reason.as_str()));
    // The model that was loaded before is not offered to anyone, and no
    // other load is tried.
    let other = w.models.acquire("a").await.unwrap_err();
    assert_eq!(other, AcquireError::Restarting { reason: reason.clone() });
    let more = w.models.acquire("d").await.unwrap_err();
    assert_eq!(more, AcquireError::Restarting { reason: reason.clone() });
    w.models.shutdown().await;
    assert_eq!(w.machine.log(), ["load a", "lose the devices loading b", "stop", "unload a"]);
}

// --- start and shutdown -----------------------------------------------------------

#[tokio::test]
async fn a_load_asked_for_while_the_model_is_unloaded_follows_the_unload() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.expect("a loads"));
    let (_, mut events) = w.models.watch();
    let latch = w.machine.unload_latch("a");
    w.models.ask_unload("a").expect("a preset");
    w.until("a", "unloading").await;
    w.models.ask_load("a").expect("a preset");
    assert!(w.is("a", "unloading"), "the unload that runs is ended first");
    latch.open();
    w.until("a", "loaded").await;
    assert_eq!(w.machine.log(), ["load a", "unload a", "load a"]);
    let mut said = Vec::new();
    while let Ok(event) = events.try_recv() {
        said.push(event.status);
    }
    assert_eq!(said, ["unloading", "unloaded", "loading", "loaded"]);
    // It was for that unload alone: the next one leaves the model unloaded.
    w.models.ask_unload("a").expect("a preset");
    w.until("a", "unloaded").await;
    drop(w.models.acquire("b").await.expect("b loads"));
    assert!(w.is("a", "unloaded"));
}

#[tokio::test]
async fn an_unload_takes_back_the_load_asked_for_while_the_model_is_unloaded() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.expect("a loads"));
    let latch = w.machine.unload_latch("a");
    w.models.ask_unload("a").expect("a preset");
    w.until("a", "unloading").await;
    w.models.ask_load("a").expect("a preset");
    w.models.ask_unload("a").expect("a preset");
    latch.open();
    w.until("a", "unloaded").await;
    // The manager does one thing at a time: a load of a would come before b's.
    drop(w.models.acquire("b").await.expect("b loads"));
    assert!(w.is("a", "unloaded"));
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b"]);
}

/// Two models that do not fit the device together.
const EITHER: &str = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";

#[tokio::test]
async fn a_load_asked_for_while_the_model_loads_outlives_the_request_that_began_it() {
    let w = world(EITHER, &[10]);
    let on_b = w.models.acquire("b").await.expect("b loads");
    let plan = w.machine.plan_latch("a");
    let gone = w.request("a");
    w.until_logged("plan a").await;
    w.models.ask_load("a").expect("a preset");
    gone.abort();
    let _ = gone.await;
    // It finds no room beside b, which is busy, and waits for it.
    plan.open();
    eventually("a to wait for room", || w.status("a").1.is_some()).await;
    drop(on_b);
    w.until("a", "loaded").await;
    assert_eq!(w.machine.log(), ["load b", "plan a", "unload b", "load a"]);
}

/// Loads `d` and unloads it again: the manager has then done whatever stood before it.
async fn round(w: &World) {
    drop(w.models.acquire("d").await.expect("d loads"));
    w.models.ask_unload("d").expect("a preset");
    while !w.is("d", "unloaded") {
        tokio::task::yield_now().await;
    }
}

/// Lets a little time pass, another amount every time: the manager is at another place then.
fn pause(turn: u32) {
    for _ in 0..turn % 64 * 8 {
        std::hint::spin_loop();
    }
}

// The next two look for a moment of the manager that no test can hold: they meet it in some
// of their turns.

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_load_asked_for_right_after_an_unload_is_never_lost() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.expect("a loads"));
    for turn in 0..4000 {
        w.models.ask_unload("a").expect("a preset");
        pause(turn);
        w.models.ask_load("a").expect("a preset");
        round(&w).await;
        // d may have come before it in the line, so its load may still run.
        assert!(!w.is("a", "unloaded"), "turn {turn}: the load was lost");
        drop(w.models.acquire("a").await.expect("a loads"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_is_never_unloaded_under_a_request_that_comes_when_its_idle_time_ends() {
    let w = world(&THREE.replace("[b]", "idle-unload = 5\n[b]"), &[10, 10]);
    for turn in 0..4000 {
        drop(w.models.acquire("a").await.expect("a loads"));
        w.clock.advance(5);
        pause(turn);
        let lease = w.models.acquire("a").await.expect("a loads");
        round(&w).await;
        assert!(w.is("a", "loaded"), "turn {turn}: a is {:?}", w.status("a"));
        drop(lease);
    }
}

#[tokio::test]
async fn an_unload_takes_back_a_load_that_is_about_to_begin() {
    // With its files there, and with files that are to be fetched first.
    for absent in [false, true] {
        let w = world(THREE, &[10, 10]);
        if absent {
            w.machine.absent("a", Ok(())).open();
        }
        let look = w.machine.look_latch("a");
        w.models.ask_load("a").expect("a preset");
        w.until_logged("look for a").await;
        w.models.ask_unload("a").expect("a preset");
        look.open();
        w.until("a", "unloaded").await;
        drop(w.models.acquire("d").await.expect("d loads"));
        assert_eq!(w.machine.log(), ["look for a", "load d"], "files absent: {absent}");
        // A request loads it all the same.
        assert_eq!(w.models.acquire("a").await.expect("a loads").id(), "a");
    }
}

#[tokio::test]
async fn an_unload_asked_for_during_a_load_that_fails_is_not_the_next_loads() {
    let w = world(THREE, &[10, 10]);
    w.machine.broken_files.lock().unwrap().insert("a".into());
    let plan = w.machine.plan_latch("a");
    w.models.ask_load("a").expect("a preset");
    w.until_logged("plan a").await;
    w.models.ask_unload("a").expect("a preset");
    plan.open();
    w.until("a", "failed").await;
    // The file is good again, and the model stays after the request that loads it.
    w.machine.broken_files.lock().unwrap().clear();
    drop(w.models.acquire("a").await.expect("a loads"));
    drop(w.models.acquire("d").await.expect("d loads"));
    assert!(w.is("a", "loaded"));
    assert_eq!(w.machine.log(), ["plan a", "load a", "load d"]);
}

#[tokio::test]
async fn an_unload_asked_for_during_a_load_that_finds_no_room_yet_comes_after_the_request() {
    let w = world(EITHER, &[10]);
    drop(w.models.acquire("b").await.expect("b loads"));
    let plan = w.machine.plan_latch("a");
    let request = w.request("a");
    w.until_logged("plan a").await;
    w.models.ask_unload("a").expect("a preset");
    // b makes room, and the load runs again for the request that still waits.
    plan.open();
    drop(request.await.expect("no panic").expect("a loads"));
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load b", "plan a", "unload b", "load a", "unload a"]);
}

#[tokio::test]
async fn an_unload_asked_for_during_a_load_that_nobody_wants_any_more_is_not_the_next_loads() {
    let w = world(EITHER, &[10]);
    let on_b = w.models.acquire("b").await.expect("b loads");
    let plan = w.machine.plan_latch("a");
    let gone = w.request("a");
    w.until_logged("plan a").await;
    w.models.ask_unload("a").expect("a preset");
    plan.open();
    // It waits for b, which is busy, and its only request goes away.
    eventually("a to wait for room", || w.status("a").1.is_some()).await;
    gone.abort();
    let _ = gone.await;
    w.until("a", "unloaded").await;
    drop(on_b);
    // The next request's model stays.
    drop(w.models.acquire("a").await.expect("a loads"));
    w.models.ask_unload("b").expect("a preset");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(w.is("a", "loaded"));
    assert_eq!(w.machine.log(), ["load b", "plan a", "unload b", "load a"]);
}

#[tokio::test]
async fn a_load_asked_for_while_the_model_is_to_make_room_comes_after_the_other_load() {
    let w = world(EITHER, &[10]);
    let on_a = w.models.acquire("a").await.expect("a loads");
    let for_b = w.request("b");
    eventually("b to wait for room", || w.status("b").1.is_some()).await;
    w.models.ask_load("a").expect("a preset");
    drop(on_a);
    drop(for_b.await.expect("no panic").expect("b loads"));
    w.until("a", "loaded").await;
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b", "unload b", "load a"]);
}

#[tokio::test]
async fn a_load_asked_for_while_the_model_is_to_make_room_is_done_when_it_need_not() {
    let w = world(&EITHER.replace("[b]", "idle-unload = 5\n[b]"), &[10]);
    let on_a = w.models.acquire("a").await.expect("a loads");
    let gone = w.request("b");
    eventually("b to wait for room", || w.status("b").1.is_some()).await;
    w.models.ask_load("a").expect("a preset");
    gone.abort();
    let _ = gone.await;
    w.until("b", "unloaded").await;
    // a stays loaded, so its idle time ends as ever, and no load follows.
    drop(on_a);
    w.clock.advance(5);
    w.until_logged("unload a").await;
    w.until("a", "unloaded").await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(w.is("a", "unloaded"));
    assert_eq!(w.machine.log(), ["load a", "unload a"]);
}

#[tokio::test]
async fn models_marked_for_it_are_loaded_at_start_and_one_model_alone_is_never_unloaded() {
    let ini = "\
[a]
model = /a.gguf
context = 4
[b]
model = /b.gguf
context = 4
load-on-startup = true
";
    let w = world(ini, &[10]);
    w.until("b", "loaded").await;
    assert_eq!(w.machine.log(), ["load b"]);

    // `ares --model`: one preset, loaded at start, its RAM the loader's default.
    let machine = Machine::new(&[10]);
    let clock = ManualClock::new();
    let mut options = ares_server::options::ModelOptions::default();
    ares_server::options::set(&mut options, "--model", "/models/only.gguf").unwrap();
    let models =
        Models::start(Presets::single(options), Arc::new(Loads(machine.clone())), clock.clone());
    models.wait_loaded("only").await.unwrap();
    assert_eq!(
        machine.site("only"),
        Site { beside: false, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    );
    clock.advance(1_000_000);
    drop(models.acquire("only").await.unwrap());
    assert_eq!(machine.log(), ["load only"]);
    // A load at start that fails is told to whoever waits for it.
    let machine = Machine::new(&[10]);
    machine.broken_files.lock().unwrap().insert("only".into());
    let mut options = ares_server::options::ModelOptions::default();
    ares_server::options::set(&mut options, "--model", "/models/only.gguf").unwrap();
    let models = Models::start(Presets::single(options), Arc::new(Loads(machine)), clock);
    assert!(matches!(models.wait_loaded("only").await, Err(AcquireError::Failed { .. })));
}

#[tokio::test]
async fn a_shutdown_unloads_everything_and_tells_the_requests_that_wait() {
    let w = world(THREE, &[10, 10]);
    drop(w.models.acquire("a").await.unwrap());
    drop(w.models.acquire("d").await.unwrap());
    // A load is under way, and a request waits for it.
    let weights = w.machine.latch("b");
    let waiting = w.request("b");
    w.until_logged("load b").await;

    let (models, stopped) = (w.models.clone(), Arc::new(Mutex::new(false)));
    let flag = stopped.clone();
    let shutdown = tokio::spawn(async move {
        models.shutdown().await;
        *flag.lock().unwrap() = true;
    });
    assert_eq!(waiting.await.unwrap().unwrap_err(), AcquireError::Stopping);
    // The loader is told, so that it ends what it can end early.
    w.until_logged("stop").await;
    assert!(!*stopped.lock().unwrap(), "the load that runs is finished first");
    weights.open();
    shutdown.await.unwrap();

    let mut log = w.machine.log();
    assert_eq!(log[..4], ["load a", "load d", "load b", "stop"]);
    log[4..].sort();
    assert_eq!(log[4..], ["unload a", "unload b", "unload d"]);
    assert_eq!(w.machine.free(), [10, 10], "everything is given back");
    assert_eq!(w.models.acquire("a").await.unwrap_err(), AcquireError::Stopping);
}

/// The first signal drains: the loader is told to end what it loads early, a
/// request that waits for a load is told that the server stops instead of
/// waiting for it, and a loaded model serves the requests that run (and those
/// that come on connections that are open) until the shutdown.
#[tokio::test]
async fn a_drain_tells_the_requests_that_wait_for_a_load_and_serves_the_others() {
    let w = world(THREE, &[10, 10]);
    let running = w.models.acquire("a").await.unwrap();
    let weights = w.machine.latch("b");
    let waiting = w.request("b");
    w.until_logged("load b").await;

    w.models.drain();
    assert_eq!(waiting.await.unwrap().unwrap_err(), AcquireError::Stopping);
    assert!(w.machine.log().iter().any(|line| line == "stop"), "the loader was told");
    assert_eq!(w.models.acquire("c").await.unwrap_err(), AcquireError::Stopping, "no new load");
    drop(w.models.acquire("a").await.expect("a loaded model serves on"));
    assert!(w.is("a", "loaded"), "not unloaded under its request");
    weights.open();
    w.until("b", "loaded").await;
    drop(running);

    w.models.shutdown().await;
    let mut log = w.machine.log();
    assert_eq!(log[..3], ["load a", "load b", "stop"]);
    log[3..].sort();
    assert_eq!(log[3..], ["stop", "unload a", "unload b"]);
    assert_eq!(w.machine.free(), [10, 10], "everything is given back");
}

// --- fetching -----------------------------------------------------------------------

#[tokio::test]
async fn while_a_model_is_fetched_the_others_are_loaded_used_and_unloaded() {
    let w = world(THREE, &[10, 10]);
    let network = w.machine.absent("a", Ok(()));
    let waiting = w.request("a");
    w.until_logged("fetch a with None").await;
    let fetching = ("loading".to_owned(), Some("fetching the files of a".to_owned()));
    assert_eq!(w.status("a"), fetching);

    drop(w.models.acquire("c").await.unwrap());
    w.models.ask_unload("c").unwrap();
    w.until("c", "unloaded").await;
    drop(w.models.acquire("b").await.unwrap());
    assert!(!waiting.is_finished() && w.status("a") == fetching);

    network.open();
    assert_eq!(waiting.await.unwrap().unwrap().id(), "a");
    assert_eq!(
        w.machine.log(),
        ["fetch a with None", "load c", "unload c", "load b", "fetched a", "load a"]
    );
    // It is there now: the next load fetches nothing.
    w.models.ask_unload("a").unwrap();
    w.until("a", "unloaded").await;
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(w.machine.log()[6..], ["unload a", "load a"]);
}

/// The account of a fetch ends with it: the load it was for may never come, and one that does has a
/// time of its own.
#[tokio::test]
async fn a_fetch_nobody_waits_for_any_more_leaves_no_load_open() {
    // The accounts are the process's, so the model has a name of this test alone.
    let account = || ares_server::progress::of("only-fetched");
    let w = world("[only-fetched]\nmodel = /a.gguf\ncontext = 4\n", &[10]);
    let there = w.machine.absent("only-fetched", Ok(()));
    let gone = w.request("only-fetched");
    w.until_logged("fetch only-fetched with None").await;
    assert!(account().is_some());
    gone.abort();
    let _ = gone.await;
    there.open();
    eventually("the account to be closed", || account().is_none()).await;
    assert!(!w.machine.log().iter().any(|line| line == "load only-fetched"));
}

#[tokio::test]
async fn a_fetch_that_fails_is_the_reason_and_the_next_request_tries_again() {
    let w = world(THREE, &[10, 10]);
    w.machine.absent("a", Err("no network: place the file by hand")).open();
    let (first, second) = (w.request("a"), w.request("first"));
    for request in [first, second] {
        let reason = "no network: place the file by hand".to_owned();
        let failed = AcquireError::Failed { model: "a".into(), reason };
        assert_eq!(request.await.unwrap().unwrap_err(), failed);
    }
    let (status, reason) = w.status("a");
    assert_eq!((status.as_str(), reason.as_deref().unwrap().contains("by hand")), ("failed", true));
    assert!(!w.machine.log().iter().any(|line| line == "load a"));

    w.machine.absent("a", Ok(())).open();
    drop(w.models.acquire("a").await.unwrap());
    assert!(w.is("a", "loaded"));
}

#[tokio::test]
async fn one_model_is_fetched_at_a_time_with_the_ram_it_could_have() {
    let ini = format!("[*]\nram = 1000\n{THREE}ram = 600\n");
    let w = world(&ini, &[10, 10]);
    let (a, d) = (w.machine.absent("a", Ok(())), w.machine.absent("d", Ok(())));
    let first = w.request("a");
    w.until_logged("fetch a with Some(1000)").await;
    let second = w.request("d");
    eventually("d to wait for its turn", || w.status("d").1.is_some()).await;
    d.open();
    assert!(!w.machine.log().iter().any(|line| line.starts_with("fetch d")));
    a.open();
    drop(first.await.unwrap().unwrap());
    drop(second.await.unwrap().unwrap());
    w.until_logged("fetch d with Some(600)").await;
}

#[tokio::test]
async fn a_request_that_goes_away_does_not_end_the_download() {
    let w = world(THREE, &[10, 10]);
    let network = w.machine.absent("a", Ok(()));
    let gone = w.request("a");
    w.until_logged("fetch a with None").await;
    gone.abort();
    let _ = gone.await;
    network.open();
    w.until_logged("fetched a").await;
    w.until("a", "unloaded").await;
    assert!(!w.machine.log().iter().any(|line| line == "load a"), "nobody waits for it");
    drop(w.models.acquire("a").await.unwrap());
    assert_eq!(w.machine.log(), ["fetch a with None", "fetched a", "load a"]);

    // A request that comes while it is fetched for another waits for the same fetch.
    let network = w.machine.absent("b", Ok(()));
    let gone = w.request("b");
    w.until_logged("fetch b with None").await;
    gone.abort();
    let _ = gone.await;
    w.models.ask_load("b").unwrap();
    network.open();
    w.until("b", "loaded").await;
}

#[tokio::test]
async fn a_stop_tells_the_loader_and_the_requests_that_wait() {
    let w = world(THREE, &[10, 10]);
    let network = w.machine.absent("a", Err("stopped"));
    let waiting = w.request("a");
    w.until_logged("fetch a with None").await;
    w.models.drain();
    assert_eq!(waiting.await.unwrap().unwrap_err(), AcquireError::Stopping);
    assert!(w.machine.log().iter().any(|line| line == "stop"), "the loader ends its download");
    // The stop is over when the download is: it writes what it has to the drive first.
    let models = w.models.clone();
    let stopping = tokio::spawn(async move { models.shutdown().await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!stopping.is_finished());
    network.open();
    stopping.await.unwrap();
    assert!(w.machine.log().iter().any(|line| line == "fetched a"));
}

// --- the routes ---------------------------------------------------------------------

#[tokio::test]
async fn props_of_a_model_by_name_that_is_not_there_say_so() {
    let dir = crate::common::scratch("props-by-name");
    let ini = format!(
        "[x]\nmodel = qwen3.8-27b\nquant = UD-IQ1_S\nmodels-dir = {}\ntemperature = 0.5\n",
        dir.display()
    );
    let w = world(&ini, &[10]);
    let app = router_over(w.models.clone(), Config::default());
    let (status, props) = json(get(&app, "/props?model=x").await).await;
    assert_eq!(status, 200, "{props}");
    assert_eq!((&props["model"], &props["loaded"]), (&"x".into(), &false.into()));
    let said = props["not_downloaded"].as_str().unwrap();
    assert!(said.starts_with("Qwen3.8 27B UD-IQ1_S (5.77 GiB"), "{said}");
    assert!(w.machine.log().is_empty(), "nothing is fetched for it");
}

#[tokio::test]
async fn the_routes_list_load_and_unload_models_and_a_request_loads_its_own() {
    let w = world(THREE, &[10, 10]);
    let app = router_over(w.models.clone(), Config::default());

    let (status, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(status, 200);
    let ids: Vec<_> = list["data"].as_array().unwrap().iter().map(|m| m["id"].clone()).collect();
    assert_eq!(ids, ["a", "b", "c", "d"]);
    assert_eq!(list["data"][0]["status"], serde_json::json!({ "value": "unloaded" }));
    assert_eq!(list["data"][0]["aliases"], serde_json::json!(["first", "gpt-4o"]));
    assert!(list["data"][0].get("context_length").is_none(), "not known before a load");

    // A chat request under an alias loads the model and is answered by it.
    let body = r#"{"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}"#;
    let (status, answer) = json(post(&app, "/v1/chat/completions", body).await).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["model"], "a");
    assert_eq!(answer["choices"][0]["message"]["content"], "hello from a");
    assert_eq!(w.machine.engine("a").submitted()[0].model, "a");
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(list["data"][0]["status"]["value"], "loaded");
    assert_eq!(list["data"][0]["context_length"], 4096);
    assert_eq!(list["data"][1]["status"]["value"], "unloaded");

    // The endpoints answer at once; the state follows.
    let (status, answer) = json(post(&app, "/models/load", r#"{"model": "b"}"#).await).await;
    assert_eq!((status.as_u16(), &answer), (200, &serde_json::json!({ "success": true })));
    w.until("b", "loaded").await;
    let (status, _) = json(post(&app, "/models/unload", r#"{"model": "first"}"#).await).await;
    assert_eq!(status, 200);
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load a", "load b", "unload a"]);

    // What cannot be done says why.
    let (status, error) = json(post(&app, "/models/load", r#"{"model": "x"}"#).await).await;
    assert_eq!(status, 404);
    assert_eq!(error["error"]["code"], "model_not_found");
    assert!(error["error"]["message"].as_str().unwrap().contains("available models: a, b, c, d"));
    let (status, error) = json(post(&app, "/models/unload", r#"{"name": "a"}"#).await).await;
    assert_eq!((status.as_u16(), error["error"]["param"].as_str()), (400, Some("name")));
    let body = r#"{"model": "x", "prompt": "hi"}"#;
    let (status, error) = json(post(&app, "/v1/completions", body).await).await;
    assert_eq!((status.as_u16(), error["error"]["code"].as_str()), (404, Some("model_not_found")));

    // A model whose load fails is a 503 for its requests and a state in the list.
    w.machine.broken_files.lock().unwrap().insert("c".into());
    let body = r#"{"model": "c", "prompt": "hi"}"#;
    let response = post(&app, "/v1/completions", body).await;
    assert!(response.headers().get("retry-after").is_none());
    let (status, error) = json(response).await;
    assert_eq!(status, 503);
    assert_eq!(error["error"]["code"], "model_load_failed");
    assert_eq!(
        error["error"]["message"],
        "the model 'c' could not be loaded: the file of c is not a model"
    );
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(
        list["data"][2]["status"],
        serde_json::json!({ "value": "failed", "reason": "the file of c is not a model" })
    );

    // The statistics are a loaded model's; one that is not loaded says so.
    let (status, error) = json(get(&app, "/metrics").await).await;
    assert_eq!((status.as_u16(), error["error"]["param"].as_str()), (400, Some("model")));
    let response = get(&app, "/metrics?model=a").await;
    assert_eq!(response.status(), 200);
    let text = crate::common::body_text(response).await;
    assert!(text.ends_with("ares_model_loaded 0\n"), "{text}");
    assert_eq!(text.lines().filter(|line| !line.starts_with('#')).count(), 1, "{text}");
}

/// A model loaded without a drafter `--drafters` names says so in `/props` and `/metrics` (#302),
/// so that a client sees that speculation it asked for is off; one that drafts says what with.
#[tokio::test]
async fn a_drafter_left_out_is_said_in_props_and_metrics() {
    let w = world(THREE, &[10, 10]);
    let why = "the load with it failed: out of memory";
    let left_out = vec![LeftOut { name: "mtp".into(), why: why.into(), named: true }];
    let drafting = Drafting { active: Vec::new(), left_out };
    w.machine.drafting.lock().unwrap().insert("a".into(), drafting);
    let drafts = Drafting { active: vec!["dflash".into()], left_out: Vec::new() };
    w.machine.drafting.lock().unwrap().insert("b".into(), drafts);
    let app = router_over(w.models.clone(), Config::default());
    for model in ["a", "b"] {
        let body = format!(r#"{{"model": "{model}", "prompt": "hi"}}"#);
        assert_eq!(post(&app, "/v1/completions", &body).await.status(), 200);
        w.machine.engine(model).set_stats(ares_api::EngineStats::default());
    }
    let (status, props) = json(get(&app, "/props?model=a").await).await;
    assert_eq!(status, 200);
    assert_eq!(
        props["drafters"],
        serde_json::json!({ "active": [], "left_out": [{ "name": "mtp", "why": why, "named": true }] })
    );
    let text = crate::common::body_text(get(&app, "/metrics?model=a").await).await;
    assert!(text.contains("\nares_drafters_active 0\n"), "{text}");
    assert!(text.contains("\nares_drafters_left_out 1\n"), "{text}");
    let (_, props) = json(get(&app, "/props?model=b").await).await;
    assert_eq!(props["drafters"], serde_json::json!({ "active": ["dflash"], "left_out": [] }));
    let text = crate::common::body_text(get(&app, "/metrics?model=b").await).await;
    assert!(text.contains("\nares_drafters_active 1\n"), "{text}");
    assert!(text.contains("\nares_drafters_left_out 0\n"), "{text}");
}

#[tokio::test]
async fn a_request_waits_for_its_load_and_a_client_that_leaves_gives_the_wait_up() {
    let w = world(THREE, &[10, 10]);
    let app = router_over(w.models.clone(), Config::default());
    let weights = w.machine.latch("a");
    let body = r#"{"model": "a", "prompt": "hi", "stream": true}"#;
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { post(&app, "/v1/completions", body).await }
    });
    w.until_logged("load a").await;
    assert!(!waiting.is_finished(), "no answer before the model is loaded");
    // A second client leaves while it waits.
    let leaving = tokio::spawn({
        let app = app.clone();
        async move { post(&app, "/v1/completions", body).await }
    });
    eventually("the second request to wait", || !leaving.is_finished()).await;
    leaving.abort();
    let _ = leaving.await;

    weights.open();
    let response = waiting.await.unwrap();
    assert_eq!(response.status(), 200);
    let stream = crate::common::parse_sse(&crate::common::body_text(response).await);
    assert!(stream.done);
    assert_eq!(stream.chunks[0]["choices"][0]["text"], "hello from a");
    assert_eq!(w.machine.engine("a").submitted().len(), 1, "the one who left asked nothing");
}

#[tokio::test]
async fn the_event_stream_says_every_state_and_every_change() {
    let w =
        world("[a]\nmodel = /a.gguf\ncontext = 4\nidle-unload = 5\n[b]\nmodel = /b.gguf\n", &[10]);
    let app = router_over(w.models.clone(), Config::default());
    w.machine.broken_files.lock().unwrap().insert("b".into());
    let response = get(&app, "/models/sse").await;
    assert_eq!(response.status(), 200);
    assert!(response.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let mut body = response.into_body().into_data_stream();

    drop(w.models.acquire("a").await.unwrap());
    assert!(w.models.acquire("b").await.is_err());
    w.clock.advance(5);
    w.until("a", "unloaded").await;

    let expected = [
        ("a", "unloaded", None),
        ("b", "unloaded", None),
        ("a", "loading", None),
        ("a", "loaded", None),
        ("b", "loading", None),
        ("b", "failed", Some("the file of b is not a model")),
        ("a", "unloading", Some("idle for 5 s")),
        ("a", "unloaded", None),
    ];
    let mut seen = String::new();
    let limit = tokio::time::Instant::now() + Duration::from_secs(20);
    while crate::common::sse_payloads(&seen).len() < expected.len() {
        let chunk = tokio::time::timeout_at(limit, body.next()).await;
        let chunk = chunk.expect("the events came").expect("the stream is open").unwrap();
        seen.push_str(std::str::from_utf8(&chunk).unwrap());
    }
    let events: Vec<serde_json::Value> = crate::common::sse_payloads(&seen)
        .iter()
        .map(|p| serde_json::from_str(p).unwrap())
        .collect();
    for (event, (model, status, reason)) in events.iter().zip(expected) {
        let mut data = serde_json::json!({ "status": status });
        if let Some(reason) = reason {
            data["reason"] = reason.into();
        }
        let wanted = serde_json::json!({ "model": model, "event": "model_status", "data": data });
        assert_eq!(*event, wanted, "{events:?}");
    }
}

/// A small model file with a tokenizer and a chat template, and no tensor:
/// enough for what `/props` reads of a model that is not loaded.
fn tiny_model_file(dir: &Path) -> std::path::PathBuf {
    let char_of = |byte: u8| {
        if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            return char::from(byte);
        }
        let moved =
            (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
        char::from_u32(0x100 + moved as u32).expect("a character")
    };
    let mut tokens: Vec<String> = (0..=255u8).map(|b| char_of(b).to_string()).collect();
    tokens.extend(["<|im_start|>".to_owned(), "<|im_end|>".to_owned()]);
    let mut types = vec![1i32; 256];
    types.extend([3, 3]);
    let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
                    {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    let file = ares_gguf::GgufBuilder::new()
        .str("general.architecture", "tiny")
        .f32("general.sampling.temp", 1.0)
        .u32("general.sampling.top_k", 20)
        .f32("general.sampling.top_p", 0.95)
        .u32("tiny.context_length", 8192)
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .str_array("tokenizer.ggml.tokens", &tokens)
        .i32_array("tokenizer.ggml.token_type", &types)
        .str_array::<&str>("tokenizer.ggml.merges", &[])
        .u32("tokenizer.ggml.eos_token_id", 257)
        .str("tokenizer.chat_template", template)
        .build();
    let path = dir.join("tiny.gguf");
    std::fs::write(&path, file).unwrap();
    path
}

#[tokio::test]
async fn props_of_a_model_that_is_not_loaded_are_read_from_its_preset_and_file() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("props-unloaded");
    std::fs::create_dir_all(&dir).unwrap();
    let path = tiny_model_file(&dir);
    // A projector's file is not opened before a load.
    let ini = format!(
        "[t]\nmodel = {}\ntemperature = 0.5\n[u]\nmodel = {}\ncontext = 2048\nmmproj = {}\n",
        path.display(),
        path.display(),
        dir.join("mmproj.gguf").display()
    );
    let w = world(&ini, &[10, 10]);
    let app = router_over(w.models.clone(), Config::default());
    let (status, props) = json(get(&app, "/props?model=t").await).await;
    assert_eq!(status, 200, "{props}");
    assert_eq!(props["model"], "t");
    assert_eq!(props["build_info"], ares_server::BUILD_INFO);
    assert_eq!(props["loaded"], false);
    assert_eq!(props["context_length"], 8192, "the file's own");
    // The option's temperature holds over the file's; the file's other keys
    // are the defaults.
    assert_eq!(
        props["default_generation_settings"]["params"],
        serde_json::json!({"temperature": 0.5, "top_k": 20, "top_p": 0.95})
    );
    assert!(props["chat_template"].as_str().unwrap().contains("<|im_start|>"), "{props}");
    assert_eq!(props["chat_template_caps"]["supports_tools"], false);
    assert_eq!(props["modalities"]["vision"], false);
    // A context the preset names is what it says, and so is a projector.
    let (_, props) = json(get(&app, "/props?model=u").await).await;
    assert_eq!(props["context_length"], 2048);
    assert_eq!(
        props["default_generation_settings"]["params"],
        serde_json::json!({"temperature": 1.0, "top_k": 20, "top_p": 0.95})
    );
    assert_eq!(props["modalities"]["vision"], true, "{props}");
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(
        list["data"][0]["defaults"],
        serde_json::json!({"temperature": 0.5, "top_k": 20, "top_p": 0.95})
    );
    assert_eq!(
        list["data"][1]["defaults"],
        serde_json::json!({"temperature": 1.0, "top_k": 20, "top_p": 0.95})
    );
    // Nothing was loaded for it.
    assert!(w.is("t", "unloaded") && w.is("u", "unloaded"));
    // A name no preset has is not found.
    let (status, _) = json(get(&app, "/props?model=nope").await).await;
    assert_eq!(status, 404);
    // Several models are a router: its own properties have no model in them
    // (llama.cpp's web UI asks for them first), and each model's say so.
    let (status, own) = json(get(&app, "/props?autoload=false").await).await;
    assert_eq!(status, 200, "{own}");
    assert_eq!(own["role"], "router");
    assert_eq!(own["build_info"], ares_server::BUILD_INFO);
    assert!(
        own.get("model").is_none() && own.get("default_generation_settings").is_none(),
        "{own}"
    );
    let (_, props) = json(get(&app, "/props?model=t&autoload=false").await).await;
    assert_eq!(
        (props["role"].as_str(), props["model_alias"].as_str()),
        (Some("router"), Some("t"))
    );
    assert_eq!(props["total_slots"], 4);
}

/// One model served and not loaded: `/tokenize` without a name loads nothing (503
/// `model_not_loaded`), in every way a name can be missing (key absent, null, empty) and on both
/// forms of the body (issue 132).
#[tokio::test]
async fn tokenize_without_a_name_loads_nothing_on_every_form() {
    let w = world("[a]\nmodel = /a.gguf\ncontext = 4\n", &[10]);
    let app = router_over(w.models.clone(), Config::default());
    let chat = serde_json::json!([{"role": "user", "content": "hi"}]);
    for body in [
        serde_json::json!({"messages": chat}),
        serde_json::json!({"messages": chat, "model": ""}),
        serde_json::json!({"messages": chat, "model": null}),
        serde_json::json!({"content": "hi"}),
        serde_json::json!({"content": "hi", "model": ""}),
    ] {
        let (status, answer) = json(post(&app, "/tokenize", &body.to_string()).await).await;
        assert_eq!(status, 503, "{body}: {answer}");
        assert_eq!(answer["error"]["code"], "model_not_loaded", "{body}: {answer}");
    }
    assert_eq!(w.machine.log(), Vec::<String>::new(), "nothing was loaded");
}

// --- holding a model while another loads ---------------------------------------

/// `future`'s output, or a failure that names `what` when it takes longer than
/// any wait here should: a wait that does not end fails the test instead of
/// hanging the run.
async fn within<T>(what: &str, future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .unwrap_or_else(|_| panic!("{what} took longer than 20 s"))
}

/// Every question answered with its first option, as a deciding engine would.
fn first_option(request: &ares_api::DecisionRequest) -> ares_api::DecisionOutcome {
    let answers = request
        .questions
        .iter()
        .map(|question| {
            let logits: Vec<f32> = (0..question.n_options()).map(|i| -(i as f32)).collect();
            question.answer(&logits).unwrap()
        })
        .collect();
    let usage = ares_api::Usage { prompt_tokens: 7, ..ares_api::Usage::default() };
    let result = ares_api::DecisionResult { answers, usage, prefix_tokens: 5 };
    ares_api::DecisionOutcome::Decided(result)
}

/// A caller that holds a model is told when the load it waits for needs that
/// model's room, which the model gives only once it is let go, and gets the
/// lease when both fit (#387).
#[tokio::test]
async fn a_wait_for_a_load_that_needs_the_room_of_a_held_model_ends() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";
    let w = world(ini, &[10]);
    let a = within("a", w.models.acquire("a")).await.unwrap();
    let waited = within("the wait for b", w.models.acquire_beside("b", &[&a])).await;
    assert!(waited.unwrap().is_none());
    // The wait is given up: a serves again, and b loads once a is let go.
    assert_eq!(within("a again", w.models.acquire("a")).await.unwrap().id(), "a");
    drop(a);
    assert_eq!(within("b", w.models.acquire("b")).await.unwrap().id(), "b");
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b"]);

    // Room for both: the lease of the second, beside the first.
    let w = world(ini, &[20]);
    let a = within("a", w.models.acquire("a")).await.unwrap();
    let b = within("b", w.models.acquire_beside("b", &[&a])).await.unwrap().expect("both fit");
    assert_eq!((a.id(), b.id()), ("a", "b"));
    // A name resolves without a load.
    let w = world(THREE, &[10, 10]);
    assert_eq!(w.models.known("first").unwrap(), "a");
    assert!(matches!(w.models.known("nope"), Err(AcquireError::NotFound { .. })));
    assert!(w.machine.log().is_empty());
}

/// A System One batch over two models that cannot be loaded together runs them
/// one at a time; it used to hold the first while it waited for the second,
/// which waited for the first to give way, and answered never (#387). Two
/// models that fit are held together and run side by side, as before.
#[tokio::test]
async fn a_decision_batch_over_models_that_do_not_fit_together_runs_them_one_at_a_time() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";
    let question = serde_json::json!({"q": {"type": "noul"}});
    let body = serde_json::json!({"requests": [
        {"model": "a", "questions": question},
        {"model": "b", "questions": question},
        {"model": "a", "questions": question},
    ]})
    .to_string();
    for (devices, loads) in
        [(10, vec!["load a", "unload a", "load b"]), (20, vec!["load a", "load b"])]
    {
        let w = world(ini, &[devices]);
        *w.machine.deciding.lock().unwrap() = true;
        let app = router_over(w.models.clone(), Config::default());
        let answer = async { json(post(&app, "/v1/systemone", &body).await).await };
        let (status, value) = within("the batch", answer).await;
        assert_eq!(status, 200, "{value}");
        let results = value["results"].as_array().unwrap();
        assert_eq!(results.len(), 3, "{value}");
        assert_eq!(w.machine.log(), loads, "{devices} units");
    }
}

/// A batch with a model that is not served loads nothing, whichever request
/// names it: every name is checked before the first load.
#[tokio::test]
async fn a_decision_batch_with_a_model_that_is_not_served_loads_nothing() {
    let w = world(THREE, &[10, 10]);
    *w.machine.deciding.lock().unwrap() = true;
    let app = router_over(w.models.clone(), Config::default());
    let question = serde_json::json!({"q": {"type": "noul"}});
    let body = serde_json::json!({"requests": [
        {"model": "a", "questions": question},
        {"model": "b", "questions": question},
        {"model": "nope", "questions": question},
    ]})
    .to_string();
    let (status, value) = json(post(&app, "/v1/systemone", &body).await).await;
    assert_eq!(status, 404, "{value}");
    assert!(value.to_string().contains("nope"), "{value}");
    assert_eq!(w.machine.log(), Vec::<String>::new(), "nothing was loaded");
}

/// Two names of one model in a batch hold the model once. With a hold for
/// each, the second waited for the model to unload, as it was asked to while
/// it loaded, and the model waited for the batch's first hold: the batch
/// answered never.
#[tokio::test]
async fn a_decision_batch_that_names_one_model_twice_holds_it_once() {
    let w = world(THREE, &[10, 10]);
    *w.machine.deciding.lock().unwrap() = true;
    let app = router_over(w.models.clone(), Config::default());
    let question = serde_json::json!({"q": {"type": "noul"}});
    let body = serde_json::json!({"requests": [
        {"model": "first", "questions": question},
        {"model": "a", "questions": question},
    ]})
    .to_string();
    let weights = w.machine.latch("a");
    let batch = tokio::spawn(async move { json(post(&app, "/v1/systemone", &body).await).await });
    w.until_logged("load a").await;
    w.models.ask_unload("a").unwrap();
    weights.open();
    let (status, value) = within("the batch", batch).await.unwrap();
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["results"].as_array().unwrap().len(), 2, "{value}");
    // The unload asked for comes once the batch is done.
    w.until("a", "unloaded").await;
    assert_eq!(w.machine.log(), ["load a", "unload a"]);
}

/// A held model that is to give way to another client's load ends the wait
/// too: while it has not gone, no other busy model gives way, and the load the
/// caller waits for finds no room behind it. Once the caller lets it go, the
/// other client's load comes first.
#[tokio::test]
async fn a_wait_ends_when_a_held_model_is_to_give_way_to_another_load() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n\
               [c]\nmodel = /c.gguf\ncontext = 8\n[x]\nmodel = /x.gguf\ncontext = 8\n";
    let w = world(ini, &[16]);
    // a was used before c: of the two busy models, a gives way.
    let a = within("a", w.models.acquire("a")).await.unwrap();
    w.clock.advance(1);
    let c = within("c", w.models.acquire("c")).await.unwrap();
    let other = w.request("x");
    eventually("x to wait for room", || {
        w.status("x").1.is_some_and(|why| why.starts_with("waiting for room"))
    })
    .await;
    let waited = within("the wait for b", w.models.acquire_beside("b", &[&a])).await;
    assert!(waited.unwrap().is_none());
    drop(a);
    assert_eq!(within("x", other).await.unwrap().unwrap().id(), "x");
    drop(c);
    assert_eq!(w.machine.log(), ["load a", "load c", "unload a", "load x"]);
}

/// A batch that runs one model at a time takes last a model that is to give
/// way to a load another client waits for: taken first, it would be unloaded
/// for that load and loaded again for the batch, and the batch's next model
/// would unload it once more.
#[tokio::test]
async fn a_decision_batch_one_model_at_a_time_takes_a_model_that_gives_way_last() {
    let ini = "[a]\nmodel = /a.gguf\ncontext = 8\n[b]\nmodel = /b.gguf\ncontext = 8\n";
    let w = world(ini, &[10]);
    *w.machine.deciding.lock().unwrap() = true;
    let app = router_over(w.models.clone(), Config::default());
    let question = serde_json::json!({"q": {"type": "noul"}});
    let body = serde_json::json!({"requests": [
        {"model": "a", "questions": question},
        {"model": "b", "questions": question},
    ]})
    .to_string();
    let weights = w.machine.latch("a");
    let batch = tokio::spawn(async move { json(post(&app, "/v1/systemone", &body).await).await });
    w.until_logged("load a").await;
    // Another client asks for b while a loads: a is to give way to it.
    let models = w.models.clone();
    let other = tokio::spawn(async move { models.acquire("b").await.map(|b| b.id().to_owned()) });
    eventually("b to be in line", || w.is("b", "loading")).await;
    weights.open();
    let (status, value) = within("the batch", batch).await.unwrap();
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["results"].as_array().unwrap().len(), 2, "{value}");
    assert_eq!(within("the other client", other).await.unwrap().unwrap(), "b");
    assert_eq!(w.machine.log(), ["load a", "unload a", "load b", "unload b", "load a"]);
}

/// A GGUF of the toy architecture with the four sampling keys.
fn sampling_gguf(path: &Path, temp: f32, top_k: u32, top_p: f32, min_p: f32) {
    ares_gguf::GgufBuilder::new()
        .str("general.architecture", "toy")
        .f32("general.sampling.temp", temp)
        .u32("general.sampling.top_k", top_k)
        .f32("general.sampling.top_p", top_p)
        .f32("general.sampling.min_p", min_p)
        .tensor_f32("w", &[1], &[0.0])
        .write(path)
        .unwrap();
}

async fn ask_a_model(app: &axum::Router, model: &str) {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let (status, answer) = json(post(app, "/v1/chat/completions", &body.to_string()).await).await;
    assert_eq!(status, 200, "{answer}");
}

/// A model's file is read again at each load: one that appears after the start
/// gives its defaults from the next load on, and one replaced between an
/// unload and a load gives the new values, in the next request and in
/// `/v1/models`.
#[tokio::test]
async fn a_model_file_that_appears_or_changes_is_read_again_at_each_load() {
    let dir = crate::common::scratch("models-file-read-again");
    let path = dir.join("a.gguf");
    let ini = format!("[a]\nmodel = {}\ncontext = 4\n", path.display());
    let w = world(&ini, &[10]);
    let app = router_over(w.models.clone(), Config::default());

    // No file at the start: the model loads with the engine's own values.
    ask_a_model(&app, "a").await;
    let sampling = w.machine.engine("a").submitted().last().unwrap().sampling.clone();
    assert_eq!(sampling, Sampling::default());
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(list["data"][0]["defaults"], serde_json::json!({}));

    // The file appears, and the next load reads it.
    sampling_gguf(&path, 1.0, 20, 0.95, 0.005);
    w.models.ask_unload("a").unwrap();
    w.until("a", "unloaded").await;
    ask_a_model(&app, "a").await;
    let expected = Sampling {
        temperature: Some(1.0),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.005),
        ..Sampling::default()
    };
    let sampling = w.machine.engine("a").submitted().last().unwrap().sampling.clone();
    assert_eq!(sampling, expected);
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(
        list["data"][0]["defaults"],
        serde_json::json!({
            "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.005
        })
    );

    // The file is replaced between an unload and a load.
    let _ = std::fs::remove_file(&path);
    sampling_gguf(&path, 0.3, 5, 0.8, 0.01);
    w.models.ask_unload("a").unwrap();
    w.until("a", "unloaded").await;
    ask_a_model(&app, "a").await;
    let expected = Sampling {
        temperature: Some(0.3),
        top_k: Some(5),
        top_p: Some(0.8),
        min_p: Some(0.01),
        ..Sampling::default()
    };
    let sampling = w.machine.engine("a").submitted().last().unwrap().sampling.clone();
    assert_eq!(sampling, expected);
    let (_, list) = json(get(&app, "/v1/models").await).await;
    assert_eq!(
        list["data"][0]["defaults"],
        serde_json::json!({
            "temperature": 0.3, "top_k": 5, "top_p": 0.8, "min_p": 0.01
        })
    );
}
