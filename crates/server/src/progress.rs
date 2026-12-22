//! What a load has done so far, and what it took (#312).
//!
//! The loaders (`load/`) say where they are with [`phase`], [`total`] and [`took`], from the
//! thread that runs the load; [`Models`](crate::models::Models) opens the account with [`begin`]
//! and closes it with [`finish`], and anyone may read an open one with [`of`] (`GET /v1/models`,
//! `GET /models/sse`). The bytes done are the weights the process has uploaded to devices since
//! the load began (`ares_model::uploaded_bytes`), so two loads at once would share them: the
//! models are loaded one at a time.

use std::cell::RefCell;
use std::sync::Mutex;
use std::time::Instant;

/// Where a load is, as a client sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Load {
    /// `planning` (opening the file, choosing the placement), `uploading` (the weights go to
    /// the devices and the engine takes its first steps), `warming up` (a mixture's tiers of
    /// experts fill before the first request) or `measuring` (the price of a step, measured as
    /// the model will serve). A dense model has no warm-up, and measures its price while it
    /// uploads.
    pub phase: &'static str,
    /// Bytes of weights uploaded to devices so far.
    pub bytes_done: u64,
    /// The size of the model's files, which the weights are a part of: a model whose experts
    /// stay on the SSD uploads less than that.
    pub bytes_total: u64,
}

/// What a load that ended left to know of it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Finished {
    /// How long the load took, in seconds.
    pub seconds: f64,
    /// What the model took of each device when its load ended: ordinal and bytes.
    pub vram: Vec<(u32, u64)>,
}

struct Open {
    model: String,
    began: Instant,
    uploaded_before: u64,
    phase: &'static str,
    total: u64,
    vram: Vec<(u32, u64)>,
}

static OPEN: Mutex<Vec<Open>> = Mutex::new(Vec::new());

thread_local! {
    /// The model the load of this thread is for.
    static HERE: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn open() -> std::sync::MutexGuard<'static, Vec<Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the account of the load of `model`, which this thread runs.
pub fn begin(model: &str) {
    HERE.with(|here| *here.borrow_mut() = Some(model.to_owned()));
    let mut all = open();
    all.retain(|load| load.model != model);
    all.push(Open {
        model: model.to_owned(),
        began: Instant::now(),
        uploaded_before: ares_model::uploaded_bytes(),
        phase: "planning",
        total: 0,
        vram: Vec::new(),
    });
}

fn with_here(change: impl FnOnce(&mut Open)) {
    let Some(model) = HERE.with(|here| here.borrow().clone()) else { return };
    if let Some(load) = open().iter_mut().find(|load| load.model == model) {
        change(load);
    }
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

/// The load of this thread has ended, well or not: its account is closed.
pub fn finish() -> Finished {
    let Some(model) = HERE.with(|here| here.borrow_mut().take()) else {
        return Finished::default();
    };
    let mut all = open();
    match all.iter().position(|load| load.model == model) {
        Some(at) => {
            let mut load = all.swap_remove(at);
            load.vram.sort_unstable();
            Finished { seconds: load.began.elapsed().as_secs_f64(), vram: load.vram }
        }
        None => Finished::default(),
    }
}

/// How far the load of `model` has got, while it runs.
pub fn of(model: &str) -> Option<Load> {
    let all = open();
    let load = all.iter().find(|load| load.model == model)?;
    let done = ares_model::uploaded_bytes().saturating_sub(load.uploaded_before);
    Some(Load { phase: load.phase, bytes_done: done, bytes_total: load.total })
}
