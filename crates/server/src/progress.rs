//! What a load has done so far, and what it took (#312), for clients and for the log.
//!
//! The loaders (`load/`) say where they are with [`phase`], `doing`, [`total`] and [`took`], from
//! the thread that runs the load; [`Models`](crate::models::Models) opens the account with [`begin`]
//! and closes it with [`finish`], and anyone may read an open one with [`of`] (`GET /v1/models`,
//! `GET /models/sse`). The bytes done are the weights the process has uploaded to devices since
//! the load began (`ares_model::uploaded_bytes`), so two loads at once would share them: the
//! models are loaded one at a time.
//!
//! The account is also what the log says to people ([`say`](mod@crate::say)):
//!
//! - `fact` is one line of what the load came to: the devices, the context, where the experts
//!   are. A load that only tries something (`begin_tries`) keeps its facts and its warnings
//!   (`keeps`), and those of the load that serves are written at the end.
//! - A first start that measures says so before it does (`first_start`), then each of its steps
//!   (`step`) and what came of it, and ends with a block of its own (`ready`).
//! - One thread, which runs while something is open, says where a load is whenever `SILENCE` has
//!   passed without a line of it, and what the requests do (`crate::running`). So nothing that
//!   takes long needs a timer of its own.
//!
//! The fetch of what a model lacks has an account of its own, which is closed when it ends: the
//! load may come much later, or never, and its time is its own.

use std::cell::RefCell;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use tracing::Level;

use crate::say;
use crate::say::time;

/// The longest a load goes without a line in the log, but for the second the thread that watches
/// it sleeps.
const SILENCE: Duration = Duration::from_secs(12);

/// What a load does this long without a change is said with its time.
const LONG: Duration = Duration::from_secs(60);

/// What a load does first.
const LOOKS: &str = "looking at the model and the devices";

/// Where a load is, as a client sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Load {
    /// `planning` (fetching what is missing, opening the file, choosing the placement),
    /// `uploading` (the weights go to the devices and the engine takes its first steps),
    /// `warming up` (a mixture's tiers of experts fill before the first request) or `measuring`
    /// (the price of a step, measured as the model will serve). A dense model has no warm-up, and
    /// measures its price while it uploads.
    pub phase: &'static str,
    /// Bytes of weights uploaded to devices so far.
    pub bytes_done: u64,
    /// The size of the model's files, which the weights are a part of: a model whose experts
    /// stay on the SSD uploads less than that.
    pub bytes_total: u64,
    /// What it does now, in words.
    pub doing: String,
    /// How long it has run, in whole seconds.
    pub seconds: u64,
    /// The first start with a setup, which measures what is fastest.
    pub first: Option<First>,
}

impl Default for Load {
    /// A load that has done nothing yet.
    fn default() -> Self {
        let (phase, doing) = (PHASES[0], LOOKS.to_owned());
        Self { phase, bytes_done: 0, bytes_total: 0, doing, seconds: 0, first: None }
    }
}

/// How far a first start has got.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct First {
    /// The most minutes it takes, about.
    pub minutes: u64,
    /// How long it has measured, in whole seconds.
    pub seconds: u64,
    /// Its step, and the most there may be; 0 before the first.
    pub step: u32,
    pub steps: u32,
}

impl First {
    /// Its time, and the most there is of it.
    fn so_far(&self) -> String {
        let so_far = time(Duration::from_secs(self.seconds));
        match self.seconds <= 60 * self.minutes {
            true => format!("{so_far} of at most about {} min", self.minutes),
            false => format!("{so_far}, longer than the {} min expected", self.minutes),
        }
    }
}

impl Load {
    /// Where the load is, in a sentence for people.
    pub fn said(&self) -> String {
        match self.first {
            None => format!("{}, {} so far", self.doing, time(Duration::from_secs(self.seconds))),
            Some(first @ First { step: 0, .. }) => format!("{}; {}", self.doing, first.so_far()),
            Some(first @ First { step, steps, .. }) => {
                format!("step {step} of up to {steps}, {}; {}", self.doing, first.so_far())
            }
        }
    }
}

/// A line of what a load came to; a warning of it has that level.
type Fact = (Level, String);

/// What a load that ended left to know of it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Finished {
    /// How long the load took, in seconds.
    pub seconds: f64,
    /// What the model took of each device when its load ended: ordinal and bytes.
    pub vram: Vec<(u32, u64)>,
    /// It was a first start that measured.
    first: bool,
    /// The facts nobody was told yet.
    facts: Vec<Fact>,
    /// What a first start chose, in words, and what it left open: the next one measures that again.
    chosen: Vec<String>,
    open: Vec<&'static str>,
    /// A stop of the server ended it.
    stopped: bool,
}

struct Open {
    model: String,
    began: Instant,
    uploaded_before: u64,
    phase: &'static str,
    total: u64,
    vram: Vec<(u32, u64)>,
    /// What it does now, and the bytes uploaded when that began, and when.
    doing: (String, u64, Instant),
    first: Option<First>,
    /// The parts of the first start that have said they measure, by how to do without each.
    parts: Vec<String>,
    /// When the measurements of a first start began.
    measures: Instant,
    /// Its loads try something: their facts wait.
    tries: bool,
    facts: Vec<Fact>,
    chosen: Vec<String>,
    open: Vec<&'static str>,
    stopped: bool,
    /// When the log last had a line of it.
    spoke: Instant,
}

impl Open {
    fn seen(&self) -> Load {
        let uploaded = ares_model::uploaded_bytes();
        let (doing, before, since) = &self.doing;
        let mut doing = match uploaded.saturating_sub(*before) {
            0 => doing.clone(),
            bytes => format!("{doing} ({} on the GPU)", Bytes(bytes)),
        };
        if since.elapsed() >= LONG {
            doing += &format!(" for {}", time(Duration::from_secs(since.elapsed().as_secs())));
        }
        let seconds = self.measures.elapsed().as_secs();
        Load {
            phase: self.phase,
            bytes_done: uploaded.saturating_sub(self.uploaded_before),
            bytes_total: self.total,
            doing,
            seconds: self.began.elapsed().as_secs(),
            first: self.first.map(|first| First { seconds, ..first }),
        }
    }

    fn does(&mut self, what: String) {
        self.doing = (what, ares_model::uploaded_bytes(), Instant::now());
    }
}

static OPEN: Mutex<Vec<Open>> = Mutex::new(Vec::new());

thread_local! {
    /// The model the load of this thread is for.
    static HERE: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn open() -> std::sync::MutexGuard<'static, Vec<Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the account of the load of `model`, or of its fetch, which this thread runs.
pub fn begin(model: &str) {
    HERE.with(|here| *here.borrow_mut() = Some(model.to_owned()));
    {
        let mut all = open();
        if !all.iter().any(|load| load.model == model) {
            let (uploaded, now) = (ares_model::uploaded_bytes(), Instant::now());
            all.push(Open {
                model: model.to_owned(),
                began: now,
                uploaded_before: uploaded,
                phase: "planning",
                total: 0,
                vram: Vec::new(),
                doing: (LOOKS.to_owned(), uploaded, now),
                first: None,
                parts: Vec::new(),
                measures: now,
                tries: false,
                facts: Vec::new(),
                chosen: Vec::new(),
                open: Vec::new(),
                stopped: false,
                spoke: now,
            });
        }
    }
    watch();
}

fn with_here<T>(change: impl FnOnce(&mut Open) -> T) -> Option<T> {
    let model = HERE.with(|here| here.borrow().clone())?;
    open().iter_mut().find(|load| load.model == model).map(change)
}

/// The phases a client sees, in the order a load goes through them.
const PHASES: [&str; 4] = ["planning", "uploading", "warming up", "measuring"];

/// The load of this thread has reached `phase`, one of `PHASES`. The phase a client sees only
/// moves forward: a load that tries drafters loads the model once for each, all in one account,
/// and a client would see it start over at `planning` every time.
pub fn phase(phase: &'static str) {
    let rank = |phase: &str| PHASES.iter().position(|p| *p == phase);
    debug_assert!(rank(phase).is_some(), "{phase} is not a phase of a load");
    with_here(|load| {
        if rank(phase) > rank(load.phase) {
            load.phase = phase;
        }
    });
}

/// What the load of this thread does now, in the words of whoever waits for it.
pub(crate) fn doing(what: impl Into<String>) {
    with_here(|load| load.does(what.into()));
}

/// The files of the model of this thread's load are `bytes` in all.
pub fn total(bytes: u64) {
    with_here(|load| load.total = bytes);
}

/// The model of this thread's load took `bytes` of the device `ordinal`.
pub fn took(ordinal: u32, bytes: u64) {
    with_here(|load| {
        load.vram.retain(|(device, _)| *device != ordinal);
        load.vram.push((ordinal, bytes));
    });
}

/// A line of what a load came to: `Context   65536 tokens`. Nothing where no load of the server
/// runs on this thread (a test, the self-check).
pub(crate) fn fact(label: &str, what: impl std::fmt::Display) {
    let line = format!("{label:<10}{what}");
    let kept = with_here(|load| {
        if load.tries {
            load.facts.push((Level::INFO, line.clone()));
        }
        load.tries
    });
    if kept == Some(false) {
        say!("{line}");
    }
}

/// Whether the load of this thread keeps its `warning` for the end: it only tries something, and
/// the one that serves is not known yet.
pub(crate) fn keeps(warning: &str) -> bool {
    with_here(|load| {
        if load.tries {
            load.facts.push((Level::WARN, warning.to_owned()));
        }
        load.tries
    }) == Some(true)
}

/// The log has a line of the load of this thread, if it runs one.
pub(crate) fn spoke() {
    with_here(|load| load.spoke = Instant::now());
}

/// The load of this thread is a first start (`again`: a later one, which measures what an earlier
/// one left open): it measures for `measures` at most beside the load of the model. Says so in the
/// log, once: what it is, how long it takes, that it happens once, and how to do without
/// (`skip`).
pub(crate) fn first_start(measures: Duration, again: bool, skip: &str) {
    let begun = with_here(|load| {
        // A minute for what a load does at a first start alone, and one for each 60 GiB.
        let own = Duration::from_secs(60 + (load.total >> 30));
        let minutes = (measures + own).as_secs().div_ceil(60);
        // A part that begins once more (the drafters', where a device of their own failed) has
        // said so already.
        if load.parts.iter().any(|part| part == skip) {
            return None;
        }
        load.parts.push(skip.to_owned());
        if let Some(first) = &mut load.first {
            // Another part of the same first start measures too: only its time is new.
            let more = measures.as_secs().div_ceil(60);
            first.minutes += more;
            return Some((load.model.clone(), more, true));
        }
        load.first = Some(First { minutes, ..First::default() });
        load.measures = Instant::now();
        Some((load.model.clone(), minutes, false))
    });
    let Some((model, minutes, more)) = begun.flatten() else { return };
    if more {
        let what = if again { "measures what the last start left in doubt" } else { "measures" };
        say!("Next it {what}, for up to about {minutes} minutes more. {skip}");
        return;
    }
    let name = say::name(&model);
    let (what, once) = match again {
        false => (
            format!("FIRST START of {name} with these settings"),
            "It is done once: later starts take the usual time. Only where it ends\nin doubt does \
             the next start measure again.",
        ),
        true => (
            format!("MEASURING ONCE MORE for {name}: the last start ended in doubt"),
            "Where it ends in doubt again, the next start may measure again too.",
        ),
    };
    tracing::info!(
        event = "first_start",
        model,
        minutes,
        again,
        "{what}: up to about {minutes} min"
    );
    say!(
        "{what}\n\nAres now measures what is fastest on this machine.\nThat takes up to about \
         {minutes} minutes.\n{once}\nThe server answers when this log says READY.\n\n{skip}"
    );
}

/// The loads of this thread's account try something from here on: their facts wait for the one
/// that serves. `steps`: how many there may be. `open`: what they are to decide, each of which is
/// [`settled`] or left to the next start.
pub(crate) fn begin_tries(steps: u32, open: Vec<&'static str>) {
    with_here(|load| {
        load.tries = true;
        // A part that begins once more has its steps and decisions there already.
        let new = open.iter().any(|what| !load.open.contains(what)) || open.is_empty();
        let first = load.first.get_or_insert_default();
        first.steps = if new { first.steps + steps } else { first.steps.max(steps) };
        load.open
            .extend(open.into_iter().filter(|what| !load.open.contains(what)).collect::<Vec<_>>());
    });
}

/// A first start begins its next step, which is `what`.
pub(crate) fn step(what: &str) {
    let Some(load) = with_here(|load| {
        load.does(what.to_owned());
        let first = load.first.get_or_insert_default();
        first.step += 1;
        first.steps = first.steps.max(first.step);
        load.seen()
    }) else {
        return;
    };
    let First { minutes, seconds, step, steps } = load.first.unwrap_or_default();
    say!(
        event = "load_step",
        step,
        steps,
        elapsed_seconds = load.seconds,
        minutes,
        "Step {step} of up to {steps}, after {}: {what}",
        time(Duration::from_secs(seconds)),
    );
}

/// A first start has decided and loads the model as it will serve.
pub(crate) fn last_step() {
    if let Some(load) = with_here(|load| load.seen()) {
        let so_far = time(Duration::from_secs(load.first.unwrap_or_default().seconds));
        say!("Last step, after {so_far}: loads the model with what was fastest");
    }
}

/// What came of the step: a line under it.
pub(crate) fn came_out(what: &str) {
    if with_here(|_| ()).is_some() {
        say!("          {what}");
    }
}

/// Another load of the account begins: the facts and warnings of the one before it are not the
/// model's.
pub(crate) fn another_load() {
    with_here(|load| load.facts.clear());
}

/// A first start chose `what`, beside what it chose before.
pub(crate) fn chose(what: String) {
    with_here(|load| load.chosen.push(what));
}

/// A first start chose `what` in the end.
pub(crate) fn decided(what: String) {
    with_here(|load| load.chosen = vec![what]);
}

/// The decision `what` of a first start is kept, and the next start does not measure for it.
pub(crate) fn settled(what: &str) {
    with_here(|load| load.open.retain(|open| *open != what));
}

/// A stop of the server ended what the load of this thread did: it serves nobody.
pub(crate) fn stopped() {
    with_here(|load| load.stopped = true);
}

/// The load or the fetch of this thread has ended, well or not: its account is closed.
pub fn finish() -> Finished {
    let Some(model) = HERE.with(|here| here.borrow_mut().take()) else {
        return Finished::default();
    };
    let mut all = open();
    let Some(at) = all.iter().position(|load| load.model == model) else {
        return Finished::default();
    };
    let mut load = all.swap_remove(at);
    load.vram.sort_unstable();
    Finished {
        seconds: load.began.elapsed().as_secs_f64(),
        vram: load.vram,
        first: load.first.is_some(),
        facts: load.facts,
        chosen: load.chosen,
        open: load.open,
        stopped: load.stopped,
    }
}

/// Where the server listens, and whether it serves one model alone, whose load it waits for.
static ADDRESS: Mutex<Option<(String, bool)>> = Mutex::new(None);

/// The server listens at `address`, for one model `alone` or for several.
pub fn listens_at(address: &std::net::SocketAddr, alone: bool) {
    *ADDRESS.lock().unwrap_or_else(|e| e.into_inner()) = Some((format!("http://{address}"), alone));
    if !alone {
        say::name_models();
        say!("Listening on http://{address}: a model is loaded when a request names it");
    }
}

/// Whether the server serves one model alone, without which it does not start.
pub(crate) fn alone() -> bool {
    ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(_, alone)| *alone)
}

impl Finished {
    /// Says the warnings the log holds back of a load that serves nobody: they may say why.
    pub(crate) fn say_warnings(&self) {
        for (_, warning) in self.facts.iter().filter(|(level, _)| *level == Level::WARN) {
            tracing::warn!(target: say::PEOPLE, "{warning}");
        }
    }
}

/// The load of `model` ended well as `load` says, and it takes requests now: what the log holds
/// back of it, and the line that says it is ready; of a first start a block like the one it began
/// with. After a stop it is not ready for anybody.
pub(crate) fn ready(model: &str, load: &Finished) {
    let listens = ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((address, alone)) = listens {
        ready_at(model, load, &address, alone);
    }
}

/// [`ready`] of a server at `address`, for this model `alone` or for several.
pub(crate) fn ready_at(model: &str, load: &Finished, address: &str, alone: bool) {
    if load.stopped {
        return load.say_warnings();
    }
    let took = time(Duration::from_secs_f64(load.seconds));
    for (level, fact) in &load.facts {
        match *level {
            Level::WARN => tracing::warn!(target: say::PEOPLE, "{fact}"),
            _ => say!("{fact}"),
        }
    }
    if !load.first {
        return match alone {
            true => say!("Ready     after {took}, listening on {address}"),
            false => say!("Ready     {} after {took}", say::name(model)),
        };
    }
    let mut chosen = String::new();
    for what in &load.chosen {
        chosen.push_str(&format!("Chosen: {what}\n"));
    }
    let again = !load.open.is_empty();
    let next = match again {
        false => "The next start with these settings takes the usual time.",
        true => "Not all of it is decided, so the next start measures once more.",
    };
    let name = say::name(model);
    tracing::info!(
        event = "first_start_done",
        model,
        seconds = load.seconds,
        address,
        chosen = load.chosen.join("; "),
        measures_again = again,
        "the first start of {name} is done after {took}"
    );
    say!("READY after {took}: {name}\n\n{chosen}{next}\nThe server answers on {address}");
}

/// How far the load of `model` has got, while it runs.
pub fn of(model: &str) -> Option<Load> {
    open().iter().find(|load| load.model == model).map(Open::seen)
}

/// Whether the thread of [`watch`] runs.
static WATCHES: Mutex<bool> = Mutex::new(false);

/// Starts the thread that says where the loads and the requests are, unless it runs: called after
/// one was opened. It ends when nothing is open.
pub(crate) fn watch() {
    let watches = || WATCHES.lock().unwrap_or_else(|e| e.into_inner());
    let mut runs = watches();
    if *runs {
        return;
    }
    let looks = move || {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            crate::running::look();
            for (model, load) in silent() {
                sign_of_life(&model, &load);
            }
            // Under the lock: what is opened later finds that no thread runs.
            let mut runs = watches();
            if open().is_empty() && crate::running::none() {
                *runs = false;
                return;
            }
        }
    };
    *runs = std::thread::Builder::new().name("ares-progress".to_owned()).spawn(looks).is_ok();
}

/// The loads the log had no line of for [`SILENCE`], which have one now.
fn silent() -> Vec<(String, Load)> {
    let mut all = open();
    let silent = all.iter_mut().filter(|load| load.spoke.elapsed() >= SILENCE);
    silent
        .map(|load| {
            load.spoke = Instant::now();
            (load.model.clone(), load.seen())
        })
        .collect()
}

/// Says where the load of `model` is.
fn sign_of_life(model: &str, load: &Load) {
    let First { step, steps, .. } = load.first.unwrap_or_default();
    // Under the line of the step, where there is one.
    let said = match load.first {
        None => format!("Loading   {}", load.said()),
        Some(first) => format!("{:10}{}, {}", "", load.doing, first.so_far()),
    };
    say!(
        event = "load_progress",
        model,
        phase = load.phase,
        step,
        steps,
        elapsed_seconds = load.seconds,
        bytes_done = load.bytes_done,
        "{said}{}",
        say::of_model(model)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::say::tests::{logged, told};

    /// The account of `model` as if all of it had begun `seconds` earlier.
    fn earlier(model: &str, seconds: u64) {
        let mut all = open();
        let load = all.iter_mut().find(|load| load.model == model).unwrap();
        let before = |at: Instant| at.checked_sub(Duration::from_secs(seconds)).unwrap();
        (load.began, load.measures) = (before(load.began), before(load.measures));
        (load.doing.2, load.spoke) = (before(load.doing.2), before(load.spoke));
    }

    /// The facts of a load are said as they come; of loads that only try something they wait, and
    /// those of the last are said at the end.
    #[test]
    fn only_the_load_that_serves_says_what_it_came_to() {
        let model = "a-model-with-facts";
        let said = told(|| {
            fact("Nowhere", "no load runs here");
            begin(model);
            fact("Context", "65536 tokens");
            assert!(finish().facts.is_empty());
        });
        assert_eq!(said, "Context   65536 tokens\n");
        let warn = |what: &str| tracing::warn!(target: "ares_server::load::ram", "{what}");
        let tries = || {
            begin(model);
            first_start(Duration::from_secs(480), false, "");
            begin_tries(3, vec!["a form"]);
            another_load();
            fact("Speed", "10 tok/s");
            warn("the tier of the first shrinks");
            another_load();
            fact("Speed", "12 tok/s");
            warn("the tier of the last shrinks");
            // Of another model, which serves already: not this load's to keep.
            let other = std::thread::spawn(|| {
                logged(|| tracing::warn!(target: "ares_server::load", "VRAM is short")).0
            });
            assert!(other.join().unwrap().contains("WARNING: VRAM is short"));
            chose("the faster".to_owned());
        };
        let (said, _) = logged(|| {
            tries();
            settled("a form");
            ready_at(model, &finish(), "http://here", true);
        });
        assert_eq!(said.matches("Speed").count(), 1, "{said}");
        assert!(said.find("Speed").unwrap() < said.find("READY after").unwrap(), "{said}");
        assert_eq!(said.matches("WARNING").count(), 1, "{said}");
        assert!(said.contains("WARNING: the tier of the last shrinks"), "{said}");
        assert!(said.contains("The next start with these settings takes the usual time"), "{said}");

        // What is left open is measured again, and a stop leaves nothing that is ready.
        let (said, _) = logged(|| {
            tries();
            ready_at(model, &finish(), "http://here", true);
        });
        assert!(said.contains("the next start measures once more"), "{said}");
        let (said, _) = logged(|| {
            tries();
            stopped();
            ready_at(model, &finish(), "http://here", true);
        });
        assert!(!said.contains("READY after") && !said.contains("http://here"), "{said}");
        assert!(said.contains("WARNING: the tier of the last shrinks"), "{said}");
    }

    /// What a client reads of a first start: which step it is and how long it may take.
    #[test]
    fn a_first_start_says_how_far_it_is() {
        let model = "a-model-that-measures";
        let (_, full) = logged(|| {
            begin(model);
            assert_eq!(of(model).unwrap().first, None);
            earlier(model, 20 * 60);
            first_start(Duration::from_secs(480), false, "");
            begin_tries(8, Vec::new());
            step("times answers without a drafter");
        });
        let load = of(model).unwrap();
        assert!(load.seconds >= 20 * 60);
        assert_eq!(load.first, Some(First { minutes: 9, seconds: 0, step: 1, steps: 8 }));
        assert!(
            load.said().starts_with("step 1 of up to 8, times answers without a drafter"),
            "{}",
            load.said()
        );
        // Of the measurements alone, whatever came before them.
        assert!(load.said().ends_with("; 0 s of at most about 9 min"), "{}", load.said());
        earlier(model, 10 * 60);
        let load = of(model).unwrap();
        assert!(
            load.said().ends_with("; 10 min 0 s, longer than the 9 min expected"),
            "{}",
            load.said()
        );
        assert!(full.contains("\"minutes\":9") && full.contains("\"step\":1"), "{full}");
        finish();
        assert_eq!(of(model), None);
    }

    /// Something that takes long and says nothing has a sign of life all the same, whatever else
    /// the log says, and one that does the same for long says that too.
    #[test]
    fn what_is_silent_has_a_sign_of_life() {
        let model = "a-model-that-is-silent";
        // The thread that watches may look first: it said the line then.
        let silent = || silent().into_iter().any(|(of, _)| of == model);
        begin(model);
        doing("reading the weights");
        assert!(!silent());
        earlier(model, 13);
        // A line of something else is none of this load.
        std::thread::spawn(|| say!("the requests of another model")).join().unwrap();
        assert!(open().iter().any(|load| load.model != model || load.spoke.elapsed() >= SILENCE));
        fact("Context", "65536 tokens");
        assert!(!silent());
        let said = told(|| sign_of_life(model, &of(model).unwrap()));
        assert_eq!(said, "Loading   reading the weights, 13 s so far\n");
        earlier(model, 90);
        assert!(of(model).unwrap().doing.contains(" for 1 min 43 s"));
        finish();
    }

    /// A second `begin_tries` adds its steps and decisions to those there are, and a second
    /// `first_start` says only what is new.
    #[test]
    fn a_second_trial_adds_its_steps_and_decisions() {
        let model = "a-model-with-two-trials";
        let (said, _) = logged(|| {
            begin(model);
            first_start(Duration::from_secs(6 * 60), false, "the split, first");
            begin_tries(3, vec!["the split over the cards"]);
            first_start(Duration::from_secs(8 * 60), false, "the drafters, second");
            begin_tries(5, vec!["what drafts"]);
            // The second part begins once more: nothing is said or counted twice.
            first_start(Duration::from_secs(8 * 60), false, "the drafters, second");
            begin_tries(5, vec!["what drafts"]);
            let first = of(model).unwrap().first.unwrap();
            assert_eq!((first.steps, first.minutes), (8, 7 + 8));
            let done = finish();
            assert_eq!(done.open, ["the split over the cards", "what drafts"]);
            assert!(done.chosen.is_empty());
        });
        assert_eq!(said.matches("FIRST START").count(), 1, "{said}");
        assert!(said.contains("the split, first"), "{said}");
        // The second part says its own time and how to do without it.
        assert_eq!(said.matches("up to about 8 minutes more. the drafters, second").count(), 1);
    }
}
