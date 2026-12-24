//! What a load has done so far, and what it took (#312), for clients and for the log.
//!
//! The loaders (`load/`) say where they are with [`phase`], [`doing`], [`total`] and [`took`], from
//! the thread that runs the load; [`Models`](crate::models::Models) opens the account with [`begin`]
//! and closes it with [`finish`], and anyone may read an open one with [`of`] (`GET /v1/models`,
//! `GET /models/sse`). The bytes done are the weights the process has uploaded to devices since
//! the load began (`ares_model::uploaded_bytes`), so two loads at once would share them: the
//! models are loaded one at a time.
//!
//! The account is also what the log says to people ([`crate::say`]):
//!
//! - [`fact`] is one line of what the load came to: the devices, the context, where the experts
//!   are. A load that only tries something ([`tries`]) keeps its facts, and those of the load that
//!   serves are written at the end.
//! - A first start that measures says so before it does ([`first_start`]), then each of its steps
//!   ([`step`]) and what came of it, and ends with a block of its own ([`ready`]).
//! - One thread, which runs while something is open, says a line whenever [`SILENCE`] has passed
//!   without one: where the loads are, and what the requests do ([`crate::running`]). So nothing
//!   that takes long needs a timer of its own.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_core::units::Bytes;

use crate::say;
use crate::say::time;

/// The longest a load goes without a line in the log, but for the second the thread that watches
/// it sleeps.
const SILENCE: Duration = Duration::from_secs(12);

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
    /// Its step, and the most there may be; 0 before the first.
    pub step: u32,
    pub steps: u32,
}

impl Load {
    /// Where the load is, in a sentence for people.
    pub fn said(&self) -> String {
        let so_far = time(Duration::from_secs(self.seconds));
        match self.first {
            None => format!("{}, {so_far} so far", self.doing),
            Some(First { minutes, step, steps }) => format!(
                "{}{}; {so_far} so far of at most about {minutes} minutes",
                if step > 0 { format!("step {step} of up to {steps}, ") } else { String::new() },
                self.doing
            ),
        }
    }
}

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
    facts: Vec<String>,
    /// What a first start chose, in words, and whether the next start measures again.
    chosen: Vec<String>,
    doubt: bool,
}

struct Open {
    model: String,
    began: Instant,
    uploaded_before: u64,
    phase: &'static str,
    total: u64,
    vram: Vec<(u32, u64)>,
    /// What it does now, and the bytes uploaded when that began.
    doing: (String, u64),
    first: Option<First>,
    /// Its loads try something: their facts wait.
    tries: bool,
    facts: Vec<String>,
    chosen: Vec<String>,
    doubt: bool,
}

impl Open {
    fn seen(&self) -> Load {
        let uploaded = ares_model::uploaded_bytes();
        let (doing, before) = &self.doing;
        let doing = match uploaded.saturating_sub(*before) {
            0 => doing.clone(),
            bytes => format!("{doing} ({} on the GPU)", Bytes(bytes)),
        };
        Load {
            phase: self.phase,
            bytes_done: uploaded.saturating_sub(self.uploaded_before),
            bytes_total: self.total,
            doing,
            seconds: self.began.elapsed().as_secs(),
            first: self.first,
        }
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

/// Starts the account of the load of `model`, which this thread runs; one that its fetch began goes
/// on.
pub fn begin(model: &str) {
    HERE.with(|here| *here.borrow_mut() = Some(model.to_owned()));
    {
        let mut all = open();
        if !all.iter().any(|load| load.model == model) {
            let uploaded = ares_model::uploaded_bytes();
            all.push(Open {
                model: model.to_owned(),
                began: Instant::now(),
                uploaded_before: uploaded,
                phase: "planning",
                total: 0,
                vram: Vec::new(),
                doing: (LOOKS.to_owned(), uploaded),
                first: None,
                tries: false,
                facts: Vec::new(),
                chosen: Vec::new(),
                doubt: false,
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
    with_here(|load| load.doing = (what.into(), ares_model::uploaded_bytes()));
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
            load.facts.push(line.clone());
        }
        load.tries
    });
    if kept == Some(false) {
        say!("{line}");
    }
}

/// Whether the load that runs only tries something.
static TRIES: AtomicBool = AtomicBool::new(false);

/// Whether the load that runs only tries something: a first start loads the model several times.
pub(crate) fn tries() -> bool {
    TRIES.load(Ordering::Relaxed)
}

/// The load of this thread is a first start (`again`: a later one, which measures what an earlier
/// one left open): it measures for `measures` at most beside the load of the model. Says so in the
/// log, once: what it is, how long it takes, that it happens once, and how to do without
/// (`skip`). `fetches`: what is downloaded before that.
pub(crate) fn first_start(measures: Duration, again: bool, skip: &str, fetches: Option<&str>) {
    let begun = with_here(|load| {
        // A minute for what a load does at a first start alone, and one for each 60 GiB.
        let own = Duration::from_secs(60 + (load.total >> 30));
        let minutes = (measures + own).as_secs().div_ceil(60);
        let known = load.first.replace(First { minutes, ..load.first.unwrap_or_default() });
        known.is_none().then(|| (load.model.clone(), minutes))
    });
    let Some((model, minutes)) = begun.flatten() else { return };
    let name = say::name(&model);
    let what = match again {
        false => format!("FIRST START of {name} with these settings"),
        true => format!("MEASURING ONCE MORE for {name}: the last start ended in doubt"),
    };
    let first = match fetches {
        Some(what) => format!("\nBefore that it downloads {what}, which comes on top."),
        None => String::new(),
    };
    say!(
        event = "first_start",
        model,
        minutes,
        again,
        "{what}\n\nAres now measures what is fastest on this machine.\nThat takes up to about \
         {minutes} minutes.{first}\nIt is done once, and once more where it ends in doubt: later \
         starts\ntake the usual time.\nThe server answers when this log says READY.\n\n{skip}"
    );
}

/// The loads of this thread's account try something from here on: their facts wait for the one
/// that serves. `steps`: how many there may be.
pub(crate) fn begin_tries(steps: u32) {
    let begun = with_here(|load| {
        load.tries = true;
        load.first.get_or_insert_default().steps = steps;
    });
    TRIES.store(begun.is_some(), Ordering::Relaxed);
}

/// A first start begins its next step, which is `what`.
pub(crate) fn step(what: &str) {
    let Some(load) = with_here(|load| {
        load.doing = (what.to_owned(), ares_model::uploaded_bytes());
        let first = load.first.get_or_insert_default();
        first.step += 1;
        first.steps = first.steps.max(first.step);
        load.seen()
    }) else {
        return;
    };
    let First { minutes, step, steps } = load.first.unwrap_or_default();
    say!(
        event = "load_step",
        step,
        steps,
        elapsed_seconds = load.seconds,
        minutes,
        "Step {step} of up to {steps}, after {}: {what}",
        time(Duration::from_secs(load.seconds)),
    );
}

/// A first start has decided and loads the model as it will serve.
pub(crate) fn last_step() {
    if let Some(load) = with_here(|load| load.seen()) {
        let so_far = time(Duration::from_secs(load.seconds));
        say!("Last step, after {so_far}: loads the model with what was fastest");
    }
}

/// What came of the step: a line under it.
pub(crate) fn came_out(what: &str) {
    if with_here(|_| ()).is_some() {
        say!("          {what}");
    }
}

/// Another load of the account begins: the facts of the one before it are not the model's.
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

/// The next start measures again: this one ended in doubt.
pub(crate) fn left_in_doubt() {
    with_here(|load| load.doubt = true);
}

/// The fetch of this thread has ended. One that went well leaves the account open for the load,
/// which goes on in it.
pub(crate) fn fetched(well: bool) {
    let here = HERE.with(|here| here.borrow_mut().take());
    if !well {
        open().retain(|load| Some(&load.model) != here.as_ref());
    }
}

/// The load of this thread has ended, well or not: its account is closed.
pub fn finish() -> Finished {
    let Some(model) = HERE.with(|here| here.borrow_mut().take()) else {
        return Finished::default();
    };
    TRIES.store(false, Ordering::Relaxed);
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
        doubt: load.doubt,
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

/// The load of `model` ended well as `load` says, and it takes requests now: what the log holds
/// back of it, and the line that says it is ready; of a first start a block like the one it began
/// with.
pub(crate) fn ready(model: &str, load: &Finished) {
    let listens = ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((address, alone)) = listens {
        ready_at(model, load, &address, alone);
    }
}

/// [`ready`] of a server at `address`, for this model `alone` or for several.
pub(crate) fn ready_at(model: &str, load: &Finished, address: &str, alone: bool) {
    let took = time(Duration::from_secs_f64(load.seconds));
    for fact in &load.facts {
        say!("{fact}");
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
    let next = match load.doubt {
        false => "The next start with these settings takes the usual time.",
        true => "It ended in doubt, so the next start measures once more.",
    };
    say!(
        event = "first_start_done",
        model,
        seconds = load.seconds,
        address,
        chosen = load.chosen.join("; "),
        measures_again = load.doubt,
        "READY after {took}: {}\n\n{chosen}{next}\nThe server answers on {address}",
        say::name(model)
    );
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
            if say::silent() >= SILENCE {
                sign_of_life();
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

/// Says where the load is that has run the longest.
fn sign_of_life() {
    let Some((model, load)) = open().first().map(|load| (load.model.clone(), load.seen())) else {
        return;
    };
    let First { minutes, step, steps } = load.first.unwrap_or_default();
    let so_far = time(Duration::from_secs(load.seconds));
    // Under the line of the step, where there is one.
    let said = match minutes {
        0 => format!("Loading   {}, {so_far} so far", load.doing),
        minutes => format!("{:10}{}, {so_far} of at most {minutes} min", "", load.doing),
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
        say::of_model(&model)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::say::tests::{logged, told};

    /// The facts of a load are said as they come; of loads that only try something they wait, and
    /// those of the last are said at the end.
    #[test]
    fn only_the_load_that_serves_says_what_it_came_to() {
        let model = "a-model-with-facts";
        let said = told(|| {
            fact("Nowhere", "no load runs here");
            begin(model);
            fact("Context", "65536 tokens");
            assert_eq!(finish().facts, Vec::<String>::new());
        });
        assert_eq!(said, "Context   65536 tokens\n");
        // `tries` is the process's: the warnings of a load on another thread are not looked at.
        let (said, _) = logged(|| {
            begin(model);
            first_start(Duration::from_secs(480), false, "", None);
            begin_tries(3);
            another_load();
            fact("Speed", "10 tok/s");
            another_load();
            fact("Speed", "12 tok/s");
            chose("the faster".to_owned());
            let load = finish();
            assert!(!load.doubt);
            assert_eq!(
                (load.first, &load.facts[..]),
                (true, &["Speed     12 tok/s".to_owned()][..])
            );
            ready_at(model, &load, "http://here", true);
        });
        assert_eq!(said.matches("Speed").count(), 1, "{said}");
        assert!(said.find("Speed").unwrap() < said.find("READY after").unwrap(), "{said}");
    }

    /// What a client reads of a first start: which step it is and how long it may take.
    #[test]
    fn a_first_start_says_how_far_it_is() {
        let model = "a-model-that-measures";
        let (_, full) = logged(|| {
            begin(model);
            assert_eq!(of(model).unwrap().first, None);
            first_start(Duration::from_secs(480), false, "", None);
            begin_tries(8);
            step("times answers without a drafter");
        });
        let load = of(model).unwrap();
        assert_eq!(load.first, Some(First { minutes: 9, step: 1, steps: 8 }));
        assert!(
            load.said().starts_with("step 1 of up to 8, times answers without a drafter"),
            "{}",
            load.said()
        );
        assert!(load.said().ends_with(" so far of at most about 9 minutes"), "{}", load.said());
        assert!(full.contains("\"minutes\":9") && full.contains("\"step\":1"), "{full}");
        finish();
        assert_eq!(of(model), None);
    }

    /// The fetch of what is missing and the load after it are one account, and a fetch that failed
    /// leaves none.
    #[test]
    fn the_load_goes_on_in_the_account_of_its_fetch() {
        let model = "a-model-that-is-fetched";
        begin(model);
        doing("downloading a file");
        fetched(true);
        assert_eq!(of(model).unwrap().doing, "downloading a file");
        begin(model);
        assert_eq!(of(model).unwrap().doing, "downloading a file");
        finish();
        begin(model);
        fetched(false);
        assert_eq!(of(model), None);
    }

    /// Something that takes long and says nothing has a sign of life all the same, from the one
    /// thread that watches.
    #[test]
    fn what_is_silent_has_a_sign_of_life() {
        let model = "a-model-that-is-silent";
        let said = told(|| {
            begin(model);
            doing("reading the weights");
            // Of whichever load has run the longest, as other tests load beside this one.
            sign_of_life();
        });
        assert!(said.contains(" so far") || said.contains(" of at most "), "{said}");
        assert_eq!(said.lines().count(), 1, "{said}");
        finish();
    }
}
