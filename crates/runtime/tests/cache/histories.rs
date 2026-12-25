//! Made-up histories of conversations, each from a seed, played on both ways of reading a
//! prompt: in wide steps that save inside their rows, and in steps cut at the checkpoints.
//!
//! A [`Case`] says what the engine has (1 to 4 slots, the floor of checkpoint places, a
//! roomier limit or one that shrinks and grows, no level below the devices, RAM, a fast or a
//! slow drive) and its script what the clients do (a [`Kind`] of history). The script is made
//! before it is played, from the replies of an engine without a cache, so it is the same
//! whatever the cache does; and its events come at a step of the engine and not at a time, so a
//! seed plays alike every time (but for when a drive has written and read).
//!
//! For every request: it ends; its tokens are those of the engine without a cache; it takes from
//! the cache no more than its prompt and replays no more than it took. The oracle of the
//! executor finds nothing wrong. The rows a history replayed and computed are counted, to compare
//! two builds of the cache:
//!
//! ```text
//! ARES_TEST_HISTORIES=0..4000 cargo test -p ares-runtime --test cache histories -- --nocapture
//! ```
//!
//! prints a line for each history (`H`): its case, whether it was read in wide steps, its
//! requests, the rows it replayed and computed, the runs that came back from the drive, the
//! checkpoints written to it, the milliseconds it took, and the pages that came into VRAM. One
//! seed alone also prints its script and what each request came to.
//!
//! Beside them are agents that work side by side on a machine whose tier of experts wants all the
//! RAM there is ([`Case::agents`], `ARES_TEST_AGENTS=0..400`): the model keeps their K and V in host
//! memory, and the test keeps account of what the experts they displace would cost
//! ([`Tier`]). Their lines (`A`) end with the byte-steps of experts displaced, in MiB, and the
//! milliseconds that reading the prompts and the experts took by the prices of the test.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use ares_api::{Engine, Event, FinishReason, Role};
use ares_runtime::{ExpertsWorth, FarPages, FarPrice, PinnedRam, SsdGate};

use super::prefix::{chat, rendered};
use super::*;

/// The seeds that stay in the suite: every kind of history several times.
const SEEDS: Range<u64> = 0..64;
/// And those that found something: a request ended in the middle of its reply for a run from the
/// drive that held the pool (780), prompts that waited for ever for a checkpoint of the drive as
/// the writer held every buffer (52, 396, 796) and as it went each time before the prompt started
/// (2095).
const FOUND: [u64; 5] = [52, 396, 780, 796, 2095];

const CONTEXT: u32 = 4096;
/// The prompt's spacing between checkpoints, and the widest step (Flash-Next: 8192 cells in
/// passes of up to 32 768 rows).
const SPACING: u32 = 8 * PAGE;
/// The books' limit.
const LIMIT_OF_RAM: u64 = 4 << 20;

/// What the clients of a history do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// One conversation whose replies come back whole.
    GoesOn,
    /// One conversation whose replies come back trimmed or changed.
    Reworded,
    /// Prompts asked again with another last message, or as they were.
    LastMessage,
    /// Conversations that take turns.
    TakeTurns,
    /// Conversations asked side by side.
    SideBySide,
    /// New conversations with the same system prompt.
    System,
    /// Requests that are cancelled, and asked again.
    Cancelled,
    /// All of it.
    Everything,
}

const KINDS: [Kind; 8] = [
    Kind::GoesOn,
    Kind::Reworded,
    Kind::LastMessage,
    Kind::TakeTurns,
    Kind::SideBySide,
    Kind::System,
    Kind::Cancelled,
    Kind::Everything,
];

/// What the cache may hold beside its floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Room {
    Floor,
    Roomy,
    /// It shrinks and grows while the history is played.
    Moves,
}

/// What lies below the devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Nothing,
    Ram,
    Fast,
    Slow,
}

/// What the engine of a history has.
#[derive(Clone, Copy, Debug)]
struct Case {
    kind: Kind,
    slots: u32,
    room: Room,
    /// The bytes the tier of experts leaves the cache at the start.
    allowance: u64,
    level: Level,
    /// The pages of the pool: what every slot can need, or little more than one does.
    pages: u32,
    /// The model keeps the pages from this one on in host memory.
    far: Option<u32>,
    /// A wide step that saves inside its rows pauses between pieces.
    pauses: bool,
    /// So many agents work beside a tier of experts that wants all the RAM.
    agents: Option<u32>,
}

/// A request, and the reply of an engine without a cache.
#[derive(Clone, Debug)]
struct Ask {
    messages: Vec<(Role, String)>,
    /// The prompt names its messages; otherwise it is the same text without.
    named: bool,
    reply: u32,
    expected: String,
}

#[derive(Clone, Debug)]
enum What {
    Ask(Ask),
    /// The client of the request with this number goes away.
    Cancel(usize),
    /// The tier of experts leaves the cache these bytes.
    Allow(u64),
    /// The engine ends, and another one starts over the same drive.
    Restart,
}

/// When something happens.
#[derive(Clone, Copy, Debug)]
enum When {
    /// Every request has ended.
    Idle,
    /// The engine has begun this many more steps, or every request has ended.
    Steps(u64),
}

type Script = Vec<(When, What)>;

fn chance(rng: &mut Rng, percent: u64) -> bool {
    rng.below(100) < percent
}

/// From `range`, short ones as likely as long ones.
fn length(rng: &mut Rng, range: Range<u64>) -> usize {
    let most = range.start + 1 + rng.below(range.end - range.start);
    (range.start + rng.below(most - range.start)) as usize
}

impl Case {
    fn of(seed: u64) -> (Self, Rng) {
        // Neighbouring seeds of a xorshift start alike.
        let mut rng = Rng((seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for _ in 0..4 {
            rng.next();
        }
        let level = [Level::Nothing, Level::Nothing, Level::Ram, Level::Fast, Level::Slow];
        let room = [Room::Floor, Room::Floor, Room::Roomy, Room::Moves][rng.below(4) as usize];
        let case = Self {
            kind: KINDS[(seed % KINDS.len() as u64) as usize],
            slots: 1 + rng.below(4) as u32,
            room,
            allowance: match room {
                Room::Floor => 0,
                _ => some_allowance(&mut rng),
            },
            level: level[rng.below(5) as usize],
            pages: if chance(&mut rng, 70) { 1200 } else { 300 + rng.below(200) as u32 },
            far: chance(&mut rng, 20).then(|| 4 + rng.below(60) as u32),
            pauses: chance(&mut rng, 50),
            agents: None,
        };
        (case, rng)
    }

    /// Two to six agents that work at once, in as many slots or fewer.
    fn agents(seed: u64) -> (Self, Rng) {
        let (case, mut rng) = Self::of(seed ^ 0xa9e2_7500);
        let agents = 2 + rng.below(5) as u32;
        let case = Self {
            // Most go on; some begin anew, ask again or go away, or send a prompt of their own.
            kind: [Kind::SideBySide, Kind::SideBySide, Kind::System, Kind::Everything]
                [rng.below(4) as usize],
            slots: (agents - rng.below(3) as u32).clamp(1, 4),
            room: Room::Floor,
            allowance: 0,
            level: [Level::Ram, Level::Ram, Level::Fast, Level::Slow][rng.below(4) as usize],
            pages: 1200,
            far: Some(4 + rng.below(30) as u32),
            agents: Some(agents),
            ..case
        };
        (case, rng)
    }

    fn ssd(&self) -> bool {
        matches!(self.level, Level::Fast | Level::Slow)
    }
}

/// Bytes for three to twelve checkpoints and some pages.
fn some_allowance(rng: &mut Rng) -> u64 {
    let pages = if chance(rng, 50) { rng.below(120) } else { 0 };
    (3 + rng.below(10)) * CHECKPOINT + pages * PAGE_BYTES
}

/// The bytes of RAM the tier of experts wants, to leave the cache `allowance`.
fn wanted(allowance: u64) -> u64 {
    if allowance == 0 { 1 << 40 } else { LIMIT_OF_RAM - allowance }
}

/// Writes the script of a case.
struct Author<'a> {
    rng: Rng,
    /// The engine without a cache.
    reference: &'a Runtime,
    script: Script,
    asks: usize,
}

/// A conversation as its client has it: the messages asked last, and the reply.
#[derive(Clone)]
struct Conversation {
    messages: Vec<(Role, String)>,
    named: bool,
    reply: String,
}

impl Author<'_> {
    fn text(&mut self, range: Range<u64>) -> String {
        let len = length(&mut self.rng, range);
        self.rng.prompt(len.max(1))
    }

    fn message(&mut self) -> String {
        match self.rng.below(10) {
            0..5 => self.text(1..60),
            5..8 => self.text(40..500),
            _ => self.text(300..1500),
        }
    }

    fn begins(&mut self, system: Option<&str>) -> Conversation {
        let mut messages = Vec::new();
        match system {
            Some(system) => messages.push((Role::System, system.to_owned())),
            None if chance(&mut self.rng, 30) => messages.push((Role::System, self.text(20..600))),
            None => {}
        }
        let first = if chance(&mut self.rng, 60) { self.text(300..1900) } else { self.message() };
        messages.push((Role::User, first));
        Conversation { messages, named: chance(&mut self.rng, 60), reply: String::new() }
    }

    /// The conversation goes on with its reply, sent back whole or not, and a new message.
    fn goes_on(&mut self, c: &mut Conversation, whole: u64) {
        let mut reply: Vec<char> = c.reply.chars().collect();
        if !reply.is_empty() && !chance(&mut self.rng, whole) {
            let at = self.rng.below(reply.len() as u64) as usize;
            match self.rng.below(3) {
                0 => reply.truncate(at),
                // Its thinking is dropped.
                1 => drop(reply.drain(..at)),
                // The arguments of a call are completed.
                _ => drop(reply.splice(at..at, " and so on".chars())),
            }
        }
        if !reply.is_empty() {
            c.messages.push((Role::Assistant, reply.into_iter().collect()));
        }
        let message = self.message();
        c.messages.push((Role::User, message));
    }

    /// The last message is another one, or ends otherwise, or stays.
    fn asks_again(&mut self, c: &mut Conversation) {
        let mut last = c.messages.pop().expect("a conversation has a message").1;
        match self.rng.below(4) {
            0 => {}
            1 => {
                let at = self.rng.below(last.chars().count() as u64) as usize;
                last = last.chars().take(at).collect::<String>() + &self.text(1..40);
            }
            _ => last = self.message(),
        }
        c.messages.push((Role::User, last));
    }

    /// The request for the conversation as it is. One that has grown too long begins anew.
    fn asks(&mut self, when: When, c: &mut Conversation) -> usize {
        let reply = match self.rng.below(10) {
            0..6 => 1 + self.rng.below(30) as u32,
            6..9 => 20 + self.rng.below(100) as u32,
            _ => 100 + self.rng.below(300) as u32,
        };
        while rendered(&c.messages).chars().count() as u32 + reply >= CONTEXT - 300 {
            *c = self.begins(None);
        }
        let text = rendered(&c.messages);
        let expected = alone(self.reference, &text, Some(reply)).text;
        c.reply.clone_from(&expected);
        let ask = Ask { messages: c.messages.clone(), named: c.named, reply, expected };
        self.script.push((when, What::Ask(ask)));
        self.asks += 1;
        self.asks - 1
    }

    /// When the next request of a round comes: with the one before it, or a little later.
    fn soon(&mut self) -> When {
        When::Steps(match self.rng.below(3) {
            0 => 0,
            1 => self.rng.below(4),
            _ => self.rng.below(40),
        })
    }

    fn write(mut self, case: &Case) -> Script {
        use Kind::*;
        let kind = case.kind;
        let (one, all) = (matches!(kind, GoesOn | Reworded | LastMessage), kind == Everything);
        let system = (kind == System || all).then(|| self.text(100..900));
        let several = 2 + self.rng.below(3) as usize;
        let several = case.agents.map_or(several, |agents| agents as usize);
        let mut conversations: Vec<Conversation> = Vec::new();
        for _ in 0..if one { 1 } else { several } {
            let c = self.begins(system.as_deref().filter(|_| kind == System));
            conversations.push(c);
        }
        let whole = match kind {
            Reworded => 0,
            GoesOn => 100,
            _ => 80,
        };
        let mut next = 0;
        let mut asked = vec![false; conversations.len()];
        for _ in 0..6 + self.rng.below(5) {
            // Who asks in this round.
            let together = match kind {
                SideBySide => true,
                System | Cancelled => chance(&mut self.rng, 30),
                Everything => chance(&mut self.rng, 40),
                _ => false,
            };
            let who: Vec<usize> = match together {
                true => (0..conversations.len()).filter(|_| chance(&mut self.rng, 85)).collect(),
                false if all => vec![self.rng.below(conversations.len() as u64) as usize],
                false => {
                    next = (next + 1) % conversations.len();
                    vec![next]
                }
            };
            for (n, &i) in who.iter().enumerate() {
                let mut c = conversations[i].clone();
                if asked[i] {
                    let anew = match kind {
                        System => 50,
                        Everything => 15,
                        _ => 0,
                    };
                    let again = match kind {
                        LastMessage => 60,
                        Cancelled => 40,
                        Everything => 25,
                        _ => 0,
                    };
                    if chance(&mut self.rng, anew) {
                        c = self.begins(system.as_deref());
                    } else if chance(&mut self.rng, again) {
                        self.asks_again(&mut c);
                    } else {
                        self.goes_on(&mut c, whole);
                    }
                }
                asked[i] = true;
                let when = if n == 0 { When::Idle } else { self.soon() };
                let ask = self.asks(when, &mut c);
                let gone = match kind {
                    Cancelled => 50,
                    Everything => 15,
                    _ => 0,
                };
                if chance(&mut self.rng, gone) {
                    let when = self.soon();
                    self.script.push((when, What::Cancel(ask)));
                    // The client has some of the reply, or none.
                    let some = self.rng.below(c.reply.chars().count() as u64 + 1) as usize;
                    c.reply = c.reply.chars().take(some).collect();
                }
                conversations[i] = c;
                if case.room == Room::Moves && chance(&mut self.rng, 50) {
                    let bytes =
                        if chance(&mut self.rng, 40) { 0 } else { some_allowance(&mut self.rng) };
                    let when = self.soon();
                    self.script.push((when, What::Allow(bytes)));
                }
            }
            if case.ssd() && chance(&mut self.rng, 8) {
                self.script.push((When::Idle, What::Restart));
            }
        }
        self.script
    }
}

/// Holds the engine at the start of a step while the test does something, so that what a
/// client does comes at a step.
#[derive(Default)]
struct Stage {
    state: Mutex<Held>,
    changed: Condvar,
}

#[derive(Default)]
struct Held {
    steps: u64,
    /// The step the engine is to stop at.
    stop: Option<u64>,
    held: bool,
    /// Requests that were sent and that have ended.
    sent: u64,
    ended: u64,
}

impl Stage {
    fn step_begins(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.steps += 1;
        while state.stop.is_some_and(|stop| state.steps >= stop) {
            state.held = true;
            self.changed.notify_all();
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.held = false;
    }

    /// Waits until the engine is at the start of the `steps`-th step from now, or every request
    /// has ended.
    fn reach(&self, steps: u64) {
        let mut state = self.state.lock().unwrap();
        // The step it is held at, or one that runs, is not the first of them.
        state.stop = Some(state.steps + steps);
        self.changed.notify_all();
        self.wait_until_held(state);
    }

    fn wait_until_held(&self, mut state: MutexGuard<'_, Held>) {
        let there =
            |s: &Held| (s.held && s.stop.is_some_and(|at| s.steps >= at)) || s.ended == s.sent;
        let deadline = Instant::now() + LIMIT;
        while !there(&state) {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "the engine makes no step, and its requests do not end");
            state = self.changed.wait_timeout(state, left).unwrap().0;
        }
    }

    fn goes_on(&self) {
        self.state.lock().unwrap().stop = None;
        self.changed.notify_all();
    }

    /// Sends a request. One that comes to an idle engine is held at its first step, for what
    /// comes beside it.
    fn send(&self, send: impl FnOnce() -> Handle) -> Handle {
        let mut state = self.state.lock().unwrap();
        let idle = state.ended == state.sent;
        state.sent += 1;
        if idle {
            state.stop = Some(state.steps + 1);
        }
        drop(state);
        let handle = send();
        if idle {
            self.wait_until_held(self.state.lock().unwrap());
        }
        handle
    }

    fn ended(&self) {
        // Also after the test has failed: this is the engine's thread.
        self.state.lock().unwrap_or_else(|e| e.into_inner()).ended += 1;
        self.changed.notify_all();
    }
}

/// Lets the engine go on when the test ends, also by a failure: it would never end otherwise.
struct Opens(Arc<Stage>);

impl Drop for Opens {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stop = None;
        drop(state);
        self.0.changed.notify_all();
    }
}

/// What the tier of experts of [`Case::agents`] spares, by the prices of the test: a row of a
/// prompt takes [`ROW`], a byte of K and V of it 180 times as long to compute as an expert's to read
/// from the drive (Flash-Next: 1.4 ms and 12 KiB a row, 1.5 GB/s), and the experts in RAM are picked
/// from three steps in ten down to one in a thousand.
struct Tier {
    slots: Vec<(u64, f64)>,
    drive: f64,
}

/// Seconds a row of a prompt takes, and the bytes a page of K and V takes in host memory.
const ROW: f64 = 1e-3;
const FAR_PAGE: u64 = 4096;

impl Tier {
    fn new() -> Self {
        let drive = ROW * f64::from(PAGE) / FAR_PAGE as f64 / 180.0;
        let picks = |slot: u32| 0.3 * (1.0f64 / 300.0).powf(f64::from(slot) / 63.0);
        let slots = (0..64).map(|slot| (LIMIT_OF_RAM / 64, picks(slot) * drive)).collect();
        Self { slots, drive }
    }

    /// The milliseconds a step of `rows` rows takes longer with `gone` bytes of the tier displaced,
    /// those worth least: a wide step picks all of them.
    fn costs(&self, gone: u64, rows: u32) -> f64 {
        let mut left = gone;
        let slots = self.slots.iter().rev().map(|(bytes, worth)| {
            let bytes = left.min(*bytes);
            left -= bytes;
            let worth = if rows >= SPACING { self.drive } else { *worth };
            bytes as f64 * worth * 1e3
        });
        slots.sum()
    }
}

/// What a history cost.
#[derive(Clone, Copy, Debug, Default)]
struct Cost {
    requests: u64,
    replayed: u64,
    computed: u64,
    /// Runs that came back from the drive, and checkpoints written to it while an engine ran.
    imports: u64,
    written: u64,
    /// Pages of decoding sequences that came into VRAM.
    near: u64,
    /// Beside a tier of experts: the byte-steps of it that were displaced, and the milliseconds
    /// its misses took.
    displaced: f64,
    missed: f64,
}

impl Cost {
    /// What reading the prompts and the experts took, by the prices of the test.
    fn seconds(&self) -> f64 {
        self.missed / 1e3 + (self.replayed + self.computed) as f64 * ROW
    }

    /// Counts what the level on SSD of an engine has done, once nothing is left to write.
    fn drive(&mut self, e: &Rig) {
        let s = e.written();
        self.imports += s.counters.ssd.imports;
        self.written += s.counters.ssd.states_written;
        self.near += s.counters.pages_brought_near;
    }
}

fn engine_of(
    case: &Case,
    inside: bool,
    ram: &PinnedRam,
    stage: &Arc<Stage>,
    slow: &Arc<AtomicBool>,
    lost: &Arc<Mutex<(f64, f64)>>,
    dir: &Path,
) -> Rig {
    let mut shape = SyntheticConfig::small(Split::Single, 1);
    shape.context_length = CONTEXT;
    shape.prefix_cache = Some(CHECKPOINT);
    shape.durable = (case.level != Level::Nothing).then_some(1);
    shape.max_rows = 4 * SPACING;
    shape.own_rows = 16;
    shape.inner_saves = inside;
    shape.pauses_wide_steps = inside;
    let page_bytes = if case.agents.is_some() { FAR_PAGE } else { 256 };
    shape.far_pages = case.far.map(|first| FarPages { first, page_bytes });
    // Three pages of a short sequence beyond VRAM pay a copy in a step, so that pages move in and
    // out all the time.
    let (read_cells, copy) = (8 * PAGE, 1e-4);
    let cell = copy / f64::from(3 * PAGE);
    shape.far_price = case.far.map(|_| FarPrice { cell, read_cells, copy });
    let model = Arc::new(SyntheticModel::new(shape).unwrap());
    let gate = |wait: Duration| {
        let slow = slow.clone();
        Some(SsdGate(Arc::new(move || {
            if slow.load(Ordering::SeqCst) {
                std::thread::sleep(wait);
            }
        })))
    };
    let ssd = case.ssd().then(|| SsdConfig {
        before_write: gate(Duration::from_millis(3)),
        before_read: gate(Duration::from_millis(2)),
        ..store(dir)
    });
    let config = RuntimeConfig {
        pages: case.pages,
        cells_per_page: PAGE,
        max_slots: case.slots,
        window_rows: 1,
        warm_up: false,
        cache_ram: 64 * CHECKPOINT + if case.ssd() { FLOOR } else { 0 },
        checkpoint_prompt_interval: SPACING,
        checkpoint_generation_interval: 2 * PAGE,
        checkpoint_boundary_interval: 2 * PAGE,
        ssd,
        ..RuntimeConfig::default()
    };
    engine_with(&model, config, |host| {
        let stage = stage.clone();
        let (tier, books, lost) = (Tier::new(), ram.clone(), lost.clone());
        let agents = case.agents.is_some();
        let host = host.with_ram(ram.clone()).with_observer(move |record| {
            if agents {
                // The books of a model: its K and V in host memory that only the cache holds.
                books.set_context_target(books.context_cached());
                let gone = books.limit() - books.experts_allowance();
                let mut lost = lost.lock().unwrap_or_else(|e| e.into_inner());
                lost.0 += gone as f64;
                lost.1 += tier.costs(gone, record.rows());
            }
            stage.step_begins();
        });
        let host = match agents {
            true => host
                .with_step_cost(|rows| Duration::from_secs_f64(ROW * f64::from(rows)))
                .without_sleeping(),
            false => host,
        };

        if inside && case.pauses { host.with_pauses(16, 3) } else { host }
    })
}

/// A request that runs: its number, whether it was cancelled, and its end.
type Running<'a> = (usize, bool, &'a Ask, Handle);

/// Waits for the requests that run, and checks them and what they cost.
fn end(e: &Rig, running: &mut Vec<Running<'_>>, cost: &mut Cost, says: bool) {
    for (n, cancelled, ask, handle) in running.drain(..) {
        let id = handle.id;
        let run = handle.finish();
        let s = e.snapshot();
        let report = s.request(id).copied();
        if says {
            println!("  request {n}: {:?} {report:?}", run.finish);
        }
        match cancelled && run.finish == FinishReason::Cancelled {
            true => {
                assert!(ask.expected.starts_with(&run.text), "request {n} said something else")
            }
            false => {
                assert_eq!(run.finish, FinishReason::Length, "request {n}");
                assert_eq!(run.text, ask.expected, "request {n}");
            }
        }
        // One that was cancelled in line never started.
        let Some(report) = report else {
            assert!(cancelled, "request {n} has no report");
            continue;
        };
        cost.requests += 1;
        cost.replayed += u64::from(report.replayed_rows);
        cost.computed += u64::from(report.computed_rows);
        // One that gave way counts the rows of each time it came back.
        if s.counters.requests_suspended == 0 {
            let what = format!("request {n}: {report:?}");
            assert!(report.cached_tokens < report.prompt_tokens, "{what}");
            assert!(report.replayed_rows <= report.cached_tokens, "{what}");
            let all = report.cached_tokens + report.computed_rows;
            assert!(all <= report.prompt_tokens, "{what}");
            assert!(cancelled || all == report.prompt_tokens, "{what}");
        }
    }
}

/// Plays the script and checks every request.
fn play(case: &Case, script: &Script, inside: bool, says: bool) -> Cost {
    let dir = TempDir::new("histories");
    let slow = Arc::new(AtomicBool::new(case.level == Level::Slow));
    let ram = PinnedRam::new(LIMIT_OF_RAM);
    ram.want_experts(wanted(case.allowance), 0);
    if case.agents.is_some() {
        ram.want_experts(LIMIT_OF_RAM, 0);
        let Tier { slots, drive } = Tier::new();
        ram.set_experts_worth(Some(ExpertsWorth { slots: slots.into(), drive }));
    }
    let stage = Arc::new(Stage::default());
    let lost = Arc::new(Mutex::new((0.0, 0.0)));
    let mut e = engine_of(case, inside, &ram, &stage, &slow, &lost, &dir.0);
    let _opens = Opens(stage.clone());
    let mut cost = Cost::default();
    let mut running: Vec<Running<'_>> = Vec::new();
    let mut asks = 0;
    for (when, what) in script {
        match when {
            When::Idle => {
                stage.goes_on();
                end(&e, &mut running, &mut cost, says);
            }
            When::Steps(steps) => stage.reach(*steps),
        }
        match what {
            What::Ask(ask) => {
                let mut request = match ask.named {
                    true => chat(&ask.messages, ask.reply),
                    false => request(&rendered(&ask.messages), Some(ask.reply)),
                };
                request.max_tokens = Some(ask.reply);
                let ended = stage.clone();
                let seen = move |event: &Event| {
                    if matches!(event, Event::Done { .. } | Event::Error(_)) {
                        ended.ended();
                    }
                };
                let handle = stage.send(|| start_seen(&e.rt, request, seen).expect("accepted"));
                running.push((asks, false, ask, handle));
                asks += 1;
            }
            What::Cancel(n) => {
                if let Some((_, cancelled, _, handle)) = running.iter_mut().find(|r| r.0 == *n) {
                    *cancelled = true;
                    e.rt.cancel(handle.id);
                }
            }
            What::Allow(bytes) => ram.want_experts(wanted(*bytes), 0),
            What::Restart => {
                cost.drive(&e);
                e.consistent();
                drop(e);
                e = engine_of(case, inside, &ram, &stage, &slow, &lost, &dir.0);
            }
        }
    }
    stage.goes_on();
    end(&e, &mut running, &mut cost, says);
    // What is still to be written need not take long.
    slow.store(false, Ordering::SeqCst);
    cost.drive(&e);
    e.consistent();
    (cost.displaced, cost.missed) = *lost.lock().unwrap();
    cost
}

/// The engine without a cache whose replies the scripts are made of.
fn reference() -> Runtime {
    let mut shape = SyntheticConfig::small(Split::Single, 1);
    shape.context_length = CONTEXT;
    shape.max_rows = 512;
    let model = Arc::new(SyntheticModel::new(shape).unwrap());
    let config = RuntimeConfig {
        pages: 600,
        cells_per_page: PAGE,
        max_slots: 1,
        window_rows: 1,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots);
    Runtime::start(model.clone(), Box::new(host), config).unwrap()
}

/// The seeds to play: `else_these`, or those the variable `name` names (`from..to`, or one).
fn seeds(name: &str, else_these: Vec<u64>) -> (Vec<u64>, bool) {
    let Ok(named) = std::env::var(name) else { return (else_these, false) };
    let number = |text: &str| text.trim().parse::<u64>().expect("a seed");
    match named.split_once("..") {
        Some((from, to)) => ((number(from)..number(to)).collect(), true),
        None => (vec![number(&named)], true),
    }
}

#[test]
fn every_request_of_a_made_up_history_ends_with_the_tokens_of_an_engine_without_a_cache() {
    let (seeds, by_hand) = seeds("ARES_TEST_HISTORIES", SEEDS.chain(FOUND).collect());
    let costs = played(&seeds, by_hand, Case::of);
    let near: u64 = costs.iter().map(|(_, cost)| cost.near).sum();
    assert!(by_hand || near > 100, "{near} pages changed places");
}

/// Agents that work side by side beside a tier of experts that wants all the RAM (#501). By the
/// prices of the test the prompts and the experts read without a drive for the cache take 377 s
/// here; until 2026-12-24, when one conversation ranked above the tier and the floor had two places,
/// they took 678 s.
#[test]
fn agents_beside_a_tier_of_experts_end_with_the_tokens_of_an_engine_without_a_cache() {
    let (seeds, by_hand) = seeds("ARES_TEST_AGENTS", (0..24).collect());
    let costs = played(&seeds, by_hand, Case::agents);
    let without = costs.iter().filter(|(case, _)| !case.ssd()).map(|(_, cost)| cost.seconds());
    let seconds: f64 = without.sum();
    assert!(by_hand || seconds < 450.0, "{seconds:.0} s without a drive");
}

/// Plays the seeds in both ways of reading a prompt, and returns what each case cost.
fn played(
    seeds: &[u64],
    by_hand: bool,
    case_of: impl Fn(u64) -> (Case, Rng) + Sync,
) -> Vec<(Case, Cost)> {
    let says = seeds.len() == 1;
    let costs = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let reference = reference();
                while let Some(&seed) = seeds.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (case, rng) = case_of(seed);
                    let author = Author { rng, reference: &reference, script: Vec::new(), asks: 0 };
                    let script = author.write(&case);
                    if says {
                        println!("seed {seed}: {case:?}");
                        for (when, what) in &script {
                            match what {
                                What::Ask(ask) => {
                                    let lens: Vec<(&str, usize)> = (ask.messages.iter())
                                        .map(|(role, text)| (role.as_str(), text.chars().count()))
                                        .collect();
                                    println!(
                                        "  {when:?}: {} of {lens:?}, named {}",
                                        ask.reply, ask.named
                                    );
                                }
                                other => println!("  {when:?}: {other:?}"),
                            }
                        }
                    }
                    for inside in [true, false] {
                        let played = catch_unwind(AssertUnwindSafe(|| {
                            let begun = Instant::now();
                            let cost = play(&case, &script, inside, says);
                            (cost, begun.elapsed())
                        }));
                        if let Ok((cost, _)) = &played {
                            costs.lock().unwrap().push((case, *cost));
                        }
                        match played {
                            Ok((c, _)) if by_hand && case.agents.is_some() => println!(
                                "A {seed} {} {} {:?} {inside} {:?} {} {} {} {} {} {:.1} {:.1}",
                                case.agents.unwrap_or(0),
                                case.slots,
                                case.level,
                                case.kind,
                                c.requests,
                                c.replayed,
                                c.computed,
                                c.imports,
                                c.written,
                                c.displaced / f64::from(1 << 20),
                                c.seconds() * 1e3,
                            ),
                            Ok((c, took)) if by_hand => println!(
                                "H {seed} {:?} {} {:?} {:?} {} {} {inside} {} {} {} {} {} {} {}",
                                case.kind,
                                case.slots,
                                case.room,
                                case.level,
                                case.pages,
                                case.far.is_some(),
                                c.requests,
                                c.replayed,
                                c.computed,
                                c.imports,
                                c.written,
                                took.as_millis(),
                                c.near
                            ),
                            Ok(_) => {}
                            Err(_) => {
                                println!("F {seed} {inside} {case:?}");
                                failed.lock().unwrap().push((seed, inside));
                            }
                        }
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "histories that failed (seed, saves inside steps): {failed:?}");
    costs.into_inner().unwrap()
}
