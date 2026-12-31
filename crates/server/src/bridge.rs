//! The hand-over between the engine's threads and an async request handler.
//!
//! One [`Run`] per request. The engine pushes events from its step loop into
//! a bounded channel through an [`EventSink`]; the handler pulls them with
//! [`Run::next`].
//!
//! # A full channel
//!
//! The engine must never wait for a client, and text must never be dropped
//! silently. Both hold if the channel is bounded and a full channel is treated
//! as a client that cannot keep up:
//!
//! * [`EventSink`] calls `try_send`. When the channel is full it refuses the
//!   event, which tells the engine (by the sink contract) to cancel the
//!   request, and the sink stays closed.
//! * The handler learns about it from a [`Notify`] and a flag, after it has
//!   delivered every event that was still queued. It then cancels the request
//!   itself as well (cancel is idempotent) and ends the response with a
//!   `slow_client` error. The client sees all text up to the overflow, then an
//!   explicit error. Nothing disappears without a trace.
//!
//! The alternative, an unbounded channel, would keep memory bounded only by
//! `max_tokens` (or by the context length when the client sets none) and, worse,
//! would let the engine spend GPU time on a client that stopped reading. A
//! client that has stopped reading is exactly the case where the request
//! should end early.
//!
//! The buffer is [`Config::event_buffer`](crate::Config::event_buffer) events,
//! which is generous on purpose: before the handler stalls, the kernel's socket
//! buffers on both ends have to fill, which takes thousands of tokens' worth
//! of SSE chunks. The channel therefore overflows only for a client that has
//! really stopped reading, or one so slow that it could never have caught up.
//!
//! One slot is reserved for the terminal event: text may use every slot but the
//! last. A generation that has finished must not be reported as a slow client
//! just because its `Done` found the queue full.
//!
//! # Timings
//!
//! The times of a request are taken where its events arrive, on the engine's
//! thread, so that neither the channel nor a slow client is in them: when the
//! request was handed to the engine, when its first output came (the model's
//! first token ends the prompt), and when it ended. The time of the prompt is
//! the engine's own when it says it ([`Usage::prompt_time`]: from the
//! request's start, after its wait in line, to its first token), and the drafts
//! are the request's own when the engine counts them ([`Usage::drafts`]);
//! from an engine that does not, they are the engine's totals before and after
//! ([`Flight`]), which are this request's own only when no other request ran in
//! between.
//!
//! # The log
//!
//! A request's lines are for a person, laid out as llama.cpp's server lays out
//! its timings: when it starts in the engine (its prompt, what the cache gave),
//! how far a long prompt has got (from 3 s into it, at most once in 3 s, when
//! another tenth is done or 10 s have passed), how fast a long reply comes
//! (from its 100th token, once in 3 s, as llama.cpp's `print_timings_tg`: the
//! rate since the first token and over the last 3 s), and at its end the prompt's
//! rate over the rows the engine ran for it, the rate of generation, the total
//! and the drafts (at trace level also how each source's drafts did at each position of a
//! draft, [`tell_positions`]). The same in fields, for a program, is the debug line
//! `request finished`.
//!
//! # Decisions
//!
//! A decision has no stream, so [`DecisionRun`] needs none of this: the
//! engine delivers one outcome through a [`DecisionSink`] into a one-shot
//! channel, which cannot overflow and never makes the engine wait. A client
//! that goes away cancels it the same way, by dropping the handler's future,
//! which drops the [`CancelGuard`].

use std::num::NonZero;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use ares_api::{
    DRAFT_SOURCES, DecisionOutcome, DecisionRequest, DecisionResult, DecisionSink, Drafts, Engine,
    EngineStats, Event, EventSink, FinishReason, GenerateRequest, Progress, RequestId, TokenProbs,
    Usage,
};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};

use crate::error::ApiError;
use crate::metrics::latency::{Latency, Took};
use crate::models::Lease;
use crate::running;

/// What a request produces, minus the failures.
#[derive(Debug)]
pub(crate) enum Item {
    /// How far the prompt has got.
    Progress(Progress),
    /// The reply has more tokens (the run keeps their count; [`Run::next`]
    /// passes it over).
    Generated,
    Text(String),
    /// The probabilities of the tokens whose text went out.
    Probs(Vec<TokenProbs>),
    Done {
        finish: &'static str,
        /// The place in the request's list of the stop string that ended
        /// the reply.
        stopped_by: Option<usize>,
        usage: Usage,
        timings: Timings,
    },
}

/// Where the time of a finished request went, in a form that can be set next
/// to other engines' numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Timings {
    /// Tokens of the prompt that were computed.
    pub prompt_tokens: u32,
    /// Tokens of the prompt that the prompt cache gave.
    pub cached_tokens: u32,
    /// The prompt: from the request's start in the engine to its first token,
    /// as the engine says it ([`Usage::prompt_time`]); from an engine that does
    /// not, `first_ms`.
    pub prompt_ms: f64,
    /// From the hand-over to the engine to the first output: tokenizing, any
    /// wait for room, and the prompt. The first token comes out of the step
    /// that ends the prompt.
    pub first_ms: f64,
    /// All generated tokens, the first one included.
    pub generated_tokens: u32,
    /// From the first output to the end: the time of every generated token
    /// but the first.
    pub generated_ms: f64,
    /// Draft tokens put to the test and accepted for this request, when the
    /// engine's totals can be read as this request's: it ran alone.
    pub drafts: Option<(u64, u64)>,
    /// A hash of the reply's token ids ([`Usage::output_hash`]); `None` while
    /// the reply runs ([`Run::timings_now`]).
    pub output_hash: Option<u64>,
}

impl Timings {
    /// Prompt tokens per second.
    pub fn prompt_per_second(&self) -> Option<f64> {
        (self.prompt_ms > 0.0).then(|| f64::from(self.prompt_tokens) * 1e3 / self.prompt_ms)
    }

    /// Generated tokens per second: the tokens after the first over the time
    /// after the first, because the first is paid for by the prompt.
    pub fn generated_per_second(&self) -> Option<f64> {
        (self.generated_tokens > 1 && self.generated_ms > 0.0)
            .then(|| f64::from(self.generated_tokens - 1) * 1e3 / self.generated_ms)
    }
}

/// When the events of a request arrived, in nanoseconds after its start.
/// Written on the engine's thread, read by the handler after the end.
#[derive(Debug)]
struct Marks {
    started: Instant,
    /// The first output; 0 while there was none.
    first: AtomicU64,
    /// The terminal event.
    end: AtomicU64,
}

impl Marks {
    fn note(&self, event: &Event) {
        let now = (self.started.elapsed().as_nanos() as u64).max(1);
        if !matches!(event, Event::Error(_) | Event::Progress(_)) {
            let _ = self.first.compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire);
        }
        if event.is_terminal() {
            self.end.store(now, Ordering::Release);
        }
    }
}

/// The requests in flight, to know which of them ran alone.
///
/// The engine counts drafts for all requests together. A request that ran
/// from start to end with no other one next to it can take the difference of
/// the totals as its own; any other gets no draft counts. The totals after a
/// request that ran alone serve as the totals before the next one, so the
/// engine is asked once per request, after its text has gone out.
#[derive(Debug)]
pub(crate) struct Flight {
    running: AtomicUsize,
    /// How many requests have started so far.
    started: AtomicU64,
    /// The engine's totals after request number `.0` ended, having run alone.
    last: Mutex<Option<(u64, EngineStats)>>,
    /// How long the requests of the engine took.
    pub latency: Latency,
    /// The tokens of the replies' thinking, over the requests that ended.
    thinking_tokens: AtomicU64,
    /// The tool calls the models wrote that could not be read as calls.
    unread_calls: AtomicU64,
}

impl Flight {
    /// Reads the engine's totals once, as the start of the first request.
    pub fn new(engine: &dyn Engine) -> Self {
        Self {
            running: AtomicUsize::new(0),
            started: AtomicU64::new(0),
            last: Mutex::new(engine.stats().map(|stats| (0, stats))),
            latency: Latency::default(),
            thinking_tokens: AtomicU64::new(0),
            unread_calls: AtomicU64::new(0),
        }
    }

    /// The counters of what the server saw of the replies, in the text of `/metrics`.
    pub(crate) fn counters_text(&self) -> String {
        let counter = |name: &str, help: &str, value: &AtomicU64| {
            format!(
                "# HELP ares_{name} {help}\n# TYPE ares_{name} counter\nares_{name} {}\n",
                value.load(Ordering::Relaxed)
            )
        };
        counter(
            "thinking_tokens_total",
            "Tokens of replies that were thinking, of the generated tokens",
            &self.thinking_tokens,
        ) + &counter(
            "unread_tool_calls_total",
            "Tool calls the model wrote that could not be read as calls and stayed text",
            &self.unread_calls,
        )
    }

    fn last(&self) -> std::sync::MutexGuard<'_, Option<(u64, EngineStats)>> {
        self.last.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// One request's place in a [`Flight`]; gives it up when dropped.
#[derive(Debug)]
struct Seat {
    flight: Arc<Flight>,
    number: u64,
    /// The engine's totals when the request started, if nothing else ran then
    /// and they are known.
    before: Option<EngineStats>,
    released: bool,
}

impl Seat {
    fn take(flight: &Arc<Flight>) -> Self {
        let number = flight.started.fetch_add(1, Ordering::AcqRel) + 1;
        let alone = flight.running.fetch_add(1, Ordering::AcqRel) == 0;
        let before = match *flight.last() {
            Some((previous, stats)) if alone && previous + 1 == number => Some(stats),
            _ => None,
        };
        Self { flight: flight.clone(), number, before, released: false }
    }

    /// Whether no request has started since this one did.
    fn latest(&self) -> bool {
        self.flight.started.load(Ordering::Acquire) == self.number
    }

    /// The drafts of the request that just ended in `engine`, if it ran alone.
    async fn drafts(&self, engine: &Arc<dyn Engine>) -> Option<(u64, u64)> {
        // Others ran next to it when it started, or have started since.
        if self.flight.running.load(Ordering::Acquire) != 1 || !self.latest() {
            return None;
        }
        let engine = engine.clone();
        let after = tokio::task::spawn_blocking(move || engine.stats()).await.ok().flatten()?;
        if !self.latest() {
            return None;
        }
        *self.flight.last() = Some((self.number, after));
        self.before.map(|before| after.drafts_since(&before))
    }

    /// Gives the place up: the request has left the engine. The next request
    /// may start before this one's response is written out, and it then runs
    /// alone all the same.
    fn release(&mut self) {
        if !std::mem::replace(&mut self.released, true) {
            self.flight.running.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.release();
    }
}

/// Tells running requests that the server is stopping and will not wait for
/// them any longer. The handlers then cancel them in the engine and end
/// their responses with the error the signal carries.
#[derive(Debug, Clone)]
pub(crate) struct Stop(watch::Receiver<Option<ApiError>>);

impl Stop {
    /// A signal and the sender that raises it by sending the error the
    /// requests end with. While the sender lives and has not sent, and after
    /// it is dropped without having sent, the signal stays down.
    pub fn new() -> (watch::Sender<Option<ApiError>>, Self) {
        let (tx, rx) = watch::channel(None);
        (tx, Self(rx))
    }

    /// Completes when the signal is raised, with the error to end with.
    pub async fn raised(&mut self) -> ApiError {
        let raised = self.0.wait_for(Option::is_some).await.ok().and_then(|error| error.clone());
        match raised {
            Some(error) => error,
            None => std::future::pending().await,
        }
    }
}

/// Set by the sink (on an engine thread), read by the handler.
#[derive(Debug, Default)]
struct Overflow {
    flagged: AtomicBool,
    wake: Notify,
}

/// Cancels the request in the engine when dropped before the request ended.
///
/// This is how a client disconnect reaches the engine: when the connection
/// closes, hyper drops the handler's future (non-streaming) or the response
/// body (streaming), which drops the [`Run`] and with it this guard. No
/// disconnect detection code is needed, and no path (an early return, an
/// error, a panic that unwinds) can forget to cancel.
struct CancelGuard {
    engine: Arc<dyn Engine>,
    id: RequestId,
    armed: bool,
}

impl CancelGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }

    fn cancel_now(&mut self) {
        if std::mem::take(&mut self.armed) {
            self.engine.cancel(self.id);
        }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            tracing::info!(id = %self.id, "client went away, cancelling the request");
            self.engine.cancel(self.id);
        }
    }
}

/// Hands a request to the engine on one of tokio's blocking threads: the engine renders and
/// tokenizes the whole prompt and compiles its grammar before it answers, and on a worker the
/// other requests and streams of that worker would wait with it (#402).
///
/// The guard comes back armed. When the client goes away meanwhile, the caller's future is
/// dropped, and tokio drops what the task returns: the guard then cancels the request that the
/// engine has just accepted.
async fn hand_over(
    lease: &Lease,
    id: RequestId,
    structured: bool,
    tool_names: Vec<String>,
    submit: impl FnOnce(&dyn Engine) -> Result<(), ares_api::EngineError> + Send + 'static,
) -> Result<CancelGuard, ApiError> {
    // The compile place comes before the turn, and both live in the blocking closure so that a
    // client that leaves does not free them while the compile and tokenization still run.
    let place = compile_place(structured).await;
    let turn = SUBMISSIONS.clone().acquire_owned().await.expect("nothing closes it");
    let held = lease.clone();
    let (accepted, _held) = tokio::task::spawn_blocking(move || {
        let _place = place;
        let _turn = turn;
        let engine = held.engine().clone();
        let accepted = submit(&*engine).map(|()| CancelGuard { engine, id, armed: true });
        // In this order: the guard cancels before the model is let go.
        (accepted, held)
    })
    .await
    .map_err(|e| ApiError::internal(format!("the submission of the request was lost: {e}")))?;
    accepted.map_err(|e| {
        let e = crate::tools::compact_tool_error(&tool_names, e);
        ApiError::from_engine(&**lease.engine(), e)
    })
}

/// Turns to hand a request to the engine, far below the 512 threads of the
/// pool: bodies, statistics and loads of models keep threads of the same pool,
/// and a request waits for its turn without a thread (#402).
static SUBMISSIONS: LazyLock<Arc<Semaphore>> = LazyLock::new(|| {
    let processors = std::thread::available_parallelism().map_or(4, NonZero::get);
    Arc::new(Semaphore::new((2 * processors).min(128)))
});

/// The most grammars compiled at once in one process: a compile can take up to 797 MiB.
const MOST_COMPILES: usize = 2;

/// Compiling place for requests with a structure, taken inside [`hand_over`] before its turn of
/// [`SUBMISSIONS`]; requests without a grammar never wait for it.
static COMPILES: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MOST_COMPILES)));

async fn compile_place(structured: bool) -> Option<tokio::sync::OwnedSemaphorePermit> {
    if structured {
        Some(COMPILES.clone().acquire_owned().await.expect("nothing closes it"))
    } else {
        None
    }
}

/// A request that the engine has accepted.
/// How often a request that waits for its engine looks whether the engine
/// has failed without telling it (a step its watchdog found stuck).
const FAILURE_LOOK: std::time::Duration = std::time::Duration::from_secs(1);

pub(crate) struct Run {
    rx: mpsc::Receiver<Event>,
    overflow: Arc<Overflow>,
    guard: CancelGuard,
    engine: Arc<dyn Engine>,
    marks: Arc<Marks>,
    seat: Seat,
    stop: Stop,
    model: String,
    /// The seed the request asked for, for the log.
    seed: Option<u64>,
    /// The reply's text, kept for the log when it is to have it.
    text: Option<String>,
    /// What the log said of the prompt's progress.
    told: Told,
}

/// What the log said of a prompt's progress: its last line, when and how far.
#[derive(Debug, Default)]
struct Told {
    started: bool,
    last: Option<(Duration, f64)>,
    /// Of the reply: when its first token came (after the hand-over), and the
    /// last line of its speed, when and at how many tokens.
    first: Option<Duration>,
    speed: Option<(Duration, u32)>,
    /// The last report of the prompt's progress, and the reply's tokens so far.
    prompt: Option<Progress>,
    generated: u32,
    /// Whether the log has said how the request ended (`request_finished`).
    ended: bool,
}

impl Told {
    /// Whether a line is due for a prompt that has run `t` and has `share` of
    /// it done (the module documentation says when), and notes it if it is.
    fn due(&mut self, t: Duration, share: f64) -> bool {
        if t < PROGRESS_LINES || share >= 1.0 {
            return false;
        }
        if let Some((at, said)) = self.last
            && (t < at + PROGRESS_LINES || (share < said + 0.1 && t < at + PROGRESS_SILENCE))
        {
            return false;
        }
        self.last = Some((t, share));
        true
    }

    /// Whether a line of the reply's speed is due at `now` (after the hand-over)
    /// with `tokens` generated, and notes it if it is: the rate since the first
    /// token and over the time since the last line, as llama.cpp's
    /// `print_timings_tg` computes them (`tools/server/server-context.cpp`,
    /// commit d92ea9b, MIT): from the 100th token, at most once in 3 s.
    fn speed(&mut self, now: Duration, tokens: u32) -> Option<(f64, f64)> {
        let first = *self.first.get_or_insert(now);
        let (last_at, last_n) = self.speed.unwrap_or((first, 0));
        if tokens < SPEED_FROM || now < last_at + SPEED_LINES {
            return None;
        }
        self.speed = Some((now, tokens));
        let rate = |n: u32, time: Duration| f64::from(n) / time.as_secs_f64().max(1e-9);
        Some((rate(tokens.saturating_sub(1), now - first), rate(tokens - last_n, now - last_at)))
    }
}

/// A reply has lines of its speed from this many tokens on, at most one in
/// [`SPEED_LINES`] (llama.cpp's `print_timings_tg`).
const SPEED_FROM: u32 = 100;
const SPEED_LINES: Duration = Duration::from_secs(3);

/// A prompt that is read longer than this has lines of its progress in the log,
/// at most one in this time.
const PROGRESS_LINES: Duration = Duration::from_secs(3);
/// A line of the progress is due when another tenth of the prompt is done or
/// this time has passed since the last.
const PROGRESS_SILENCE: Duration = Duration::from_secs(10);
/// A prompt that runs this many of its cached tokens again says so in the log,
/// and why (#491): fewer are a turn's reply or the rows since a message.
const MUCH_REPLAYED: u32 = 1024;

impl Drop for Run {
    /// A request that is dropped before its end (the client went away, the server stops, a queue
    /// that overflowed) is told as finished too, so that a supervisor that reads the JSON log
    /// sees a `request_started` end (#310). The engine's own end of it goes to a sink nobody
    /// reads.
    fn drop(&mut self) {
        let id = self.guard.id;
        running::ended(id);
        if std::mem::replace(&mut self.told.ended, true) {
            return;
        }
        let (prompt, cached) = self.told.prompt.map_or((0, 0), |p| (p.total, p.cached));
        let ms = self.marks.started.elapsed().as_secs_f64() * 1e3;
        tracing::info!(
            event = "request_finished",
            request = %id,
            ended = "cancelled",
            prompt_tokens = prompt,
            cached_tokens = cached,
            generated_tokens = self.told.generated,
            elapsed_ms = ms,
            "request {id} finished (cancelled) after {}: prompt of {prompt} tokens read, {} generated",
            duration(self.marks.started.elapsed()),
            self.told.generated
        );
        running::cut_off(
            id,
            &self.model,
            self.told.prompt,
            self.told.generated,
            self.marks.started.elapsed(),
        );
    }
}

impl std::fmt::Debug for Run {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Run").field("id", &self.guard.id).finish_non_exhaustive()
    }
}

impl Run {
    /// Hands `request` to the engine. `buffer` is the number of events that
    /// may wait for the handler (at least 1); with `log_text` the reply's text
    /// goes into the log at its end.
    pub async fn start(
        lease: &Lease,
        request: GenerateRequest,
        buffer: usize,
        stop: Stop,
        log_text: bool,
        tool_names: Vec<String>,
    ) -> Result<Self, ApiError> {
        let structured = request.structure.is_some();
        let id = request.id;
        let model = request.model.clone();
        let seed = request.sampling.seed;
        // One extra slot for the terminal event, see the module documentation.
        let (tx, rx) = mpsc::channel(buffer.max(1) + 1);
        let overflow = Arc::new(Overflow::default());
        let seat = Seat::take(lease.flight());
        let marks = Arc::new(Marks {
            started: Instant::now(),
            first: AtomicU64::new(0),
            end: AtomicU64::new(0),
        });

        let flag = overflow.clone();
        let clock = marks.clone();
        let room = buffer.max(1) + 1;
        let sink = EventSink::new(move |event| {
            clock.note(&event);
            // A report of progress that finds the queue half full is let go:
            // the next one says more, and it must not end the request.
            if matches!(event, Event::Progress(_) | Event::Generated(_))
                && tx.capacity() * 2 <= room
            {
                return true;
            }
            if !event.is_terminal() && tx.capacity() <= 1 {
                flag.flagged.store(true, Ordering::Release);
                flag.wake.notify_one();
                return false;
            }
            // Only this callback fills the channel, and calls do not overlap,
            // so the capacity checked above can only have grown since.
            // `try_send` therefore fails only when the receiver is gone.
            tx.try_send(event).is_ok()
        });

        let mut run = Self {
            rx,
            overflow,
            guard: CancelGuard { engine: lease.engine().clone(), id, armed: false },
            engine: lease.engine().clone(),
            marks,
            seat,
            stop,
            model,
            seed,
            text: log_text.then(String::new),
            told: Told::default(),
        };
        let submitted = tokio::select! {
            biased;
            submitted = hand_over(lease, id, structured, tool_names, move |engine| engine.submit(request, sink)) => submitted,
            // The task cancels what the engine still accepts.
            error = run.stop.raised() => return Err(error),
        };
        match submitted {
            Ok(guard) => run.guard = guard,
            Err(error) => {
                // The engine never had it: there is no end to tell.
                run.told.ended = true;
                return Err(error);
            }
        }
        running::began(id, &run.model);
        Ok(run)
    }

    /// The next piece of the response, or the reason there will be none.
    ///
    /// After an `Err` (or after `Item::Done`) the request is over and
    /// `next` must not be called again.
    pub async fn next(&mut self) -> Result<Item, ApiError> {
        let id = self.guard.id;
        loop {
            match self.pull().await.map_err(|error| error.of_request(id))? {
                Item::Generated => {}
                item => return Ok(item),
            }
        }
    }

    async fn pull(&mut self) -> Result<Item, ApiError> {
        // `biased`: events that are already queued come before the overflow
        // notice, so the client receives every piece of text the engine
        // managed to deliver.
        let event = loop {
            tokio::select! {
                biased;
                event = self.rx.recv() => break event,
                () = self.overflow.wake.notified() => return Err(self.slow()),
                error = self.stop.raised() => {
                    tracing::info!(id = %self.guard.id, "the server is stopping: ending the request");
                    self.guard.cancel_now();
                    return Err(error);
                }
                // An engine whose watchdog found it stuck sends nothing more:
                // the request ends with its reason, and with a stuck step the
                // server restarts in place (`Engine::stuck`).
                () = tokio::time::sleep(FAILURE_LOOK) => {
                    if let Some(why) = self.engine.failure() {
                        tracing::error!(id = %self.guard.id, %why, "the engine failed: ending the request");
                        self.guard.cancel_now();
                        return Err(match self.engine.stuck() {
                            true => ApiError::restarting(&format!("the engine is stuck: {why}")),
                            false => ApiError::internal(why),
                        });
                    }
                }
            }
        };
        let Some(event) = event else {
            // The sender is gone and nothing terminal came: either the sink
            // was dropped after an overflow, or the engine lost the request.
            return Err(if self.overflow.flagged.load(Ordering::Acquire) {
                self.slow()
            } else {
                tracing::error!(id = %self.guard.id, "the engine dropped the request without a terminal event");
                self.guard.cancel_now();
                ApiError::engine_vanished()
            });
        };
        match event {
            Event::Progress(progress) => {
                self.tell_progress(&progress);
                Ok(Item::Progress(progress))
            }
            Event::Generated(tokens) => {
                self.tell_speed(tokens);
                Ok(Item::Generated)
            }
            Event::Text(text) => {
                if let Some(kept) = &mut self.text {
                    kept.push_str(&text);
                }
                Ok(Item::Text(text))
            }
            Event::Logprobs(probs) => Ok(Item::Probs(probs)),
            Event::Done { finish, usage } => {
                self.guard.disarm();
                let timings = self.timings(&usage).await;
                let rate = |rate: Option<f64>| rate.map_or("-".to_owned(), |r| format!("{r:.1}"));
                let count = |n: Option<u64>| n.map_or("-".to_owned(), |n| n.to_string());
                let queued = usage.queued.map(|queued| queued.as_secs_f64() * 1e3);
                if !matches!(finish, FinishReason::Cancelled) {
                    let ms = |ms: f64| std::time::Duration::from_secs_f64(ms / 1e3);
                    self.seat.flight.latency.observe(Took {
                        queued: usage.queued,
                        first: ms(timings.first_ms),
                        whole: ms(timings.first_ms + timings.generated_ms),
                        tokens: usage.completion_tokens,
                    });
                }
                self.seat
                    .flight
                    .thinking_tokens
                    .fetch_add(u64::from(usage.reasoning_tokens.unwrap_or(0)), Ordering::Relaxed);
                self.told.ended = true;
                running::ended(self.guard.id);
                tell_end(self.guard.id, finish, &usage, &timings);
                running::done(self.guard.id, &self.model, finish, &usage, &timings);
                tracing::debug!(
                    id = %self.guard.id,
                    model = %self.model,
                    ?finish,
                    prompt_tokens = usage.prompt_tokens,
                    cached_prompt_tokens = usage.cached_prompt_tokens,
                    queued_ms = %queued.map_or("-".to_owned(), |ms| format!("{ms:.1}")),
                    prompt_ms = format_args!("{:.1}", timings.prompt_ms),
                    prompt_tokens_per_s = %rate(timings.prompt_per_second()),
                    completion_tokens = usage.completion_tokens,
                    reasoning_tokens = %count(usage.reasoning_tokens.map(u64::from)),
                    generation_ms = format_args!("{:.1}", timings.generated_ms),
                    tokens_per_s = %rate(timings.generated_per_second()),
                    drafts = %count(timings.drafts.map(|d| d.0)),
                    drafts_accepted = %count(timings.drafts.map(|d| d.1)),
                    seed = %count(self.seed),
                    "request finished"
                );
                if let Some(text) = self.text.take() {
                    tracing::info!(id = %self.guard.id, reply = %text, "the reply");
                    running::text(self.guard.id, "reply", &text);
                }
                let stopped_by = match finish {
                    FinishReason::StopString(index) => Some(index as usize),
                    _ => None,
                };
                match finish {
                    FinishReason::Stop | FinishReason::StopString(_) => {
                        Ok(Item::Done { finish: "stop", stopped_by, usage, timings })
                    }
                    FinishReason::Length => {
                        Ok(Item::Done { finish: "length", stopped_by, usage, timings })
                    }
                    FinishReason::Cancelled => Err(ApiError::cancelled()),
                }
            }
            Event::Error(error) => {
                self.guard.disarm();
                let ended = match &error {
                    ares_api::EngineError::Internal(_) => "error",
                    _ => "refused",
                };
                self.told.ended = true;
                tracing::warn!(
                    event = "request_finished",
                    request = %self.guard.id,
                    ended,
                    error = %error,
                    "request {} finished ({ended}): {error}",
                    self.guard.id
                );
                Err(ApiError::from_engine(&*self.engine, error))
            }
        }
    }

    /// The times of the request that just ended with `usage`.
    async fn timings(&mut self, usage: &Usage) -> Timings {
        let end = self.marks.end.load(Ordering::Acquire);
        let first = match self.marks.first.load(Ordering::Acquire) {
            0 => end,
            first => first,
        };
        // The engine's own counts of the request's drafts, or the difference of
        // its totals for a request that ran alone.
        let drafts = match &usage.drafts {
            Some(drafts) => Some((u64::from(drafts.proposed), u64::from(drafts.accepted))),
            None => self.seat.drafts(&self.engine).await,
        };
        self.seat.release();
        let first_ms = first as f64 / 1e6;
        Timings {
            prompt_tokens: usage.prompt_tokens.saturating_sub(usage.cached_prompt_tokens),
            cached_tokens: usage.cached_prompt_tokens,
            prompt_ms: usage.prompt_time.map_or(first_ms, |time| time.as_secs_f64() * 1e3),
            first_ms,
            generated_tokens: usage.completion_tokens,
            generated_ms: end.saturating_sub(first) as f64 / 1e6,
            drafts,
            output_hash: Some(usage.output_hash),
        }
    }

    /// Counts `n` tool calls the model wrote in this reply that could not be
    /// read as calls (`ares_unread_tool_calls_total`).
    pub fn count_unread_calls(&self, n: usize) {
        self.seat.flight.unread_calls.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// The timings of the reply so far, for llama.cpp's `timings_per_token`:
    /// the prompt as its progress said it (the time of the last report, which
    /// the step that ends the prompt sends), and the tokens generated since the
    /// first and the time since it. No drafts and no hash before the end.
    pub fn timings_now(&self) -> Timings {
        let elapsed = self.marks.started.elapsed();
        let first = self.told.first.unwrap_or(elapsed);
        let first_ms = first.as_secs_f64() * 1e3;
        let (prompt_tokens, cached_tokens, prompt_ms) = match self.told.prompt {
            Some(p) => (p.total - p.cached, p.cached, p.elapsed.as_secs_f64() * 1e3),
            None => (0, 0, first_ms),
        };
        Timings {
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            first_ms,
            generated_tokens: self.told.generated,
            generated_ms: (elapsed - first).as_secs_f64() * 1e3,
            drafts: None,
            output_hash: None,
        }
    }

    /// The lines of the log of a prompt's progress: where it starts, and how far
    /// it has got while it is read long (see the module documentation), the
    /// latter laid out as llama.cpp's `print_timings_pp` (`tools/server/server-context.cpp`,
    /// commit d92ea9b, MIT).
    fn tell_progress(&mut self, progress: &Progress) {
        self.told.prompt = Some(*progress);
        let id = self.guard.id;
        running::reads(id, progress);
        if !std::mem::replace(&mut self.told.started, true) {
            let waited = self.marks.started.elapsed().saturating_sub(progress.elapsed);
            tracing::info!(
                event = "request_started",
                request = %id,
                waited_ms = waited.as_secs_f64() * 1e3,
                prompt_tokens = progress.total,
                cached_tokens = progress.cached,
                compute_tokens = progress.total.saturating_sub(progress.cached),
                "request {id} started after {}: prompt of {} tokens, {} from the cache, {} to compute",
                duration(waited),
                progress.total,
                progress.cached,
                progress.total.saturating_sub(progress.cached),
            );
            if let Some(replay) = progress.replay.filter(|replay| replay.rows >= MUCH_REPLAYED) {
                tracing::info!(
                    event = "request_replays",
                    request = %id,
                    replayed_tokens = replay.rows,
                    resumed_at = replay.from,
                    checkpoint_places = replay.places,
                    "request {id} runs {} of the {} tokens from the cache again to rebuild the \
                     recurrent state, from token {} on: the prompt cache holds no checkpoint of \
                     it nearer to their end ({}); it has places for {} now, and more with more \
                     --ram",
                    replay.rows,
                    progress.cached,
                    replay.from,
                    replay.why,
                    replay.places,
                );
            }
            return;
        }
        let t = progress.elapsed;
        let share = f64::from(progress.processed) / f64::from(progress.total.max(1));
        if !self.told.due(t, share) {
            return;
        }
        let done = progress.processed.saturating_sub(progress.cached);
        tracing::info!(
            "request {id} prompt processing, n_tokens = {done:6}, progress = {share:.2}, t = {:6.2} s / {:.2} tokens per second",
            t.as_secs_f64(),
            f64::from(done) / t.as_secs_f64(),
        );
    }

    /// The line of a long reply's speed, as llama.cpp's `print_timings_tg`
    /// writes it ([`Told::speed`] says when).
    fn tell_speed(&mut self, tokens: u32) {
        self.told.generated = tokens;
        running::writes(self.guard.id, tokens);
        if let Some((tg, recent)) = self.told.speed(self.marks.started.elapsed(), tokens) {
            tracing::info!(
                "request {} n_gen = {tokens:6}, tg = {tg:6.2} t/s, tg_3s = {recent:6.2} t/s",
                self.guard.id,
            );
        }
    }

    fn slow(&mut self) -> ApiError {
        tracing::warn!(id = %self.guard.id, "event queue overflowed: the client is too slow, cancelling");
        self.guard.cancel_now();
        ApiError::slow_client()
    }
}

/// A short duration for a person: microseconds, milliseconds or seconds.
fn duration(time: Duration) -> String {
    let ms = time.as_secs_f64() * 1e3;
    if ms < 1.0 {
        format!("{:.0} us", ms * 1e3)
    } else if ms < 10_000.0 {
        format!("{ms:.1} ms")
    } else {
        format!("{:.1} s", ms / 1e3)
    }
}

/// The lines of the log of a request that ended: what it was, then its timings
/// as llama.cpp's server prints them (`print_timings` in
/// `tools/server/server-context.cpp` of <https://github.com/ggml-org/llama.cpp>,
/// commit d92ea9b, MIT; see THIRD-PARTY-NOTICES), with the prompt's rate over
/// the rows the engine ran for it (the computed ones and the replayed).
fn tell_end(id: RequestId, finish: FinishReason, usage: &Usage, timings: &Timings) {
    let reason = match finish {
        FinishReason::Stop => "stop".to_owned(),
        FinishReason::StopString(index) => format!("stop string {index}"),
        FinishReason::Length => "length".to_owned(),
        FinishReason::Cancelled => "cancelled".to_owned(),
    };
    let mut cache = format!("{} from the cache", usage.cached_prompt_tokens);
    if usage.replayed_prompt_tokens > 0 {
        cache.push_str(&format!(", {} of them replayed", usage.replayed_prompt_tokens));
    }
    let mut made = format!("{} generated", usage.completion_tokens);
    if let Some(thinking) = usage.reasoning_tokens.filter(|n| *n > 0) {
        made.push_str(&format!(" ({thinking} of them thinking)"));
    }
    if let Some(queued) = usage.queued.filter(|q| *q >= Duration::from_millis(1)) {
        made.push_str(&format!(", {} in line", duration(queued)));
    }
    let ended = match finish {
        FinishReason::Stop | FinishReason::StopString(_) => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
    };
    // The experts of the steps the request ran in, for a model that streams them: with other
    // requests in a step, each counts all of its experts (#310).
    let experts = usage.experts.as_deref();
    tracing::info!(
        event = "request_finished",
        request = %id,
        ended,
        expert_picks = experts.map(|e| e.picks),
        expert_hits = experts.map(|e| e.hits),
        experts_from_ram = experts.map(|e| e.from_ram),
        experts_from_disk = experts.map(|e| e.from_disk),
        experts_on_their_way = experts.map(|e| e.on_their_way),
        expert_wait_ms = experts.map(|e| e.wait_us as f64 / 1e3),
        prompt_tokens = usage.prompt_tokens,
        cached_tokens = usage.cached_prompt_tokens,
        replayed_tokens = usage.replayed_prompt_tokens,
        generated_tokens = usage.completion_tokens,
        reasoning_tokens = u64::from(usage.reasoning_tokens.unwrap_or(0)),
        queued_ms = usage.queued.map_or(0.0, |queued| queued.as_secs_f64() * 1e3),
        prompt_ms = timings.prompt_ms,
        generated_ms = timings.generated_ms,
        "request {id} finished ({reason}): prompt of {} tokens ({cache}), {made}",
        usage.prompt_tokens
    );
    let rows = timings.prompt_tokens + usage.replayed_prompt_tokens;
    let per = |ms: f64, n: u32| if n > 0 { ms / f64::from(n) } else { 0.0 };
    let rate = |ms: f64, n: u32| if ms > 0.0 { f64::from(n) * 1e3 / ms } else { 0.0 };
    let (prompt_ms, generated_ms) = (timings.prompt_ms, timings.generated_ms);
    // The first token comes with the prompt: the rate of generation is over
    // the others.
    let after_first = timings.generated_tokens.saturating_sub(1);
    tracing::info!(
        "request {id} prompt eval time = {prompt_ms:10.2} ms / {rows:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)",
        per(prompt_ms, rows),
        rate(prompt_ms, rows),
    );
    tracing::info!(
        "request {id}        eval time = {generated_ms:10.2} ms / {:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)",
        timings.generated_tokens,
        per(generated_ms, after_first),
        rate(generated_ms, after_first),
    );
    tracing::info!(
        "request {id}       total time = {:10.2} ms / {:5} tokens",
        prompt_ms + generated_ms,
        rows + timings.generated_tokens,
    );
    if let Some(drafts) = usage.drafts.as_ref().filter(|d| d.proposed > 0) {
        let windows = f64::from(drafts.windows.max(1));
        tracing::info!(
            event = "request_drafts",
            request = %id,
            accepted = u64::from(drafts.accepted),
            proposed = u64::from(drafts.proposed),
            windows = u64::from(drafts.windows),
            "request {id} draft acceptance = {:.5} ({:5} accepted / {:5} proposed), mean len = {:5.2}, mean chain = {:5.2}",
            f64::from(drafts.accepted) / f64::from(drafts.proposed),
            drafts.accepted,
            drafts.proposed,
            1.0 + f64::from(drafts.accepted) / windows,
            f64::from(drafts.proposed) / windows,
        );
        tell_positions(id, drafts);
    } else if usage.drafts.is_none()
        && let Some((proposed, accepted)) = timings.drafts.filter(|d| d.0 > 0)
    {
        tracing::info!(
            event = "request_drafts",
            request = %id,
            accepted,
            proposed,
            "request {id} draft acceptance = {:.5} ({accepted:5} accepted / {proposed:5} proposed)",
            accepted as f64 / proposed as f64,
        );
    }
}

/// How the drafts of each source did at each position of a draft, one trace line per source
/// that made some, laid out as llama.cpp's `common_speculative_print_stats`
/// (`common/speculative.cpp` of <https://github.com/ggml-org/llama.cpp>, commit f6d944f, MIT; see
/// THIRD-PARTY-NOTICES): the mean length, and the share of the windows that accepted each
/// position (`#acc rate/pos`). The counts it comes from go beside it: the drafts put to the test
/// at each position (only those after accepted ones are) and those accepted.
fn tell_positions(id: RequestId, drafts: &Drafts) {
    const NAMES: [&str; DRAFT_SOURCES] = ["ngram", "mtp", "dflash"];
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let Some(by_source) = &drafts.by_source else { return };
    for (name, counts) in NAMES.iter().zip(by_source.iter()).filter(|(_, c)| c.windows > 0) {
        // Up to the last position that was tested.
        let reach = counts.tested.iter().rposition(|n| *n > 0).map_or(0, |at| at + 1);
        let list =
            |text: &dyn Fn(usize) -> String| (0..reach).map(text).collect::<Vec<_>>().join(", ");
        let windows = f64::from(counts.windows);
        let accepted: u32 = counts.accepted.iter().sum();
        tracing::trace!(
            "request {id} spec statistics {name:>6}: #windows = {:4}, #tested = {:5}, #acc = {accepted:5}, #mean acc len = {:.2}, #tested/pos = ({}), #acc/pos = ({}), #acc rate/pos = ({})",
            counts.windows,
            counts.tested.iter().sum::<u32>(),
            1.0 + f64::from(accepted) / windows,
            list(&|at| counts.tested[at].to_string()),
            list(&|at| counts.accepted[at].to_string()),
            list(&|at| format!("{:.3}", f64::from(counts.accepted[at]) / windows)),
        );
    }
}

/// A decision that the engine has accepted.
pub(crate) struct DecisionRun {
    rx: oneshot::Receiver<DecisionOutcome>,
    guard: CancelGuard,
    engine: Arc<dyn Engine>,
    started: Instant,
    stop: Stop,
    model: String,
}

impl std::fmt::Debug for DecisionRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionRun").field("id", &self.guard.id).finish_non_exhaustive()
    }
}

impl DecisionRun {
    /// Hands `request` to the engine.
    pub async fn start(
        lease: &Lease,
        request: DecisionRequest,
        mut stop: Stop,
    ) -> Result<Self, ApiError> {
        let id = request.id;
        let model = request.model.clone();
        let started = Instant::now();
        let (tx, rx) = oneshot::channel();
        // A send fails only when the handler is gone, and then there is
        // nobody to tell.
        let sink = DecisionSink::new(move |outcome| {
            let _ = tx.send(outcome);
        });

        let guard = tokio::select! {
            biased;
            guard = hand_over(lease, id, false, Vec::new(), move |engine| engine.decide(request, sink)) => guard?,
            // The task cancels what the engine still accepts.
            error = stop.raised() => return Err(error),
        };
        Ok(Self { rx, guard, engine: lease.engine().clone(), started, stop, model })
    }

    /// Waits for the answers, or the reason there will be none.
    ///
    /// If the future is dropped while waiting (the client went away) the
    /// request is cancelled in the engine.
    pub async fn finish(mut self) -> Result<DecisionResult, ApiError> {
        let outcome = tokio::select! {
            biased;
            outcome = &mut self.rx => outcome,
            error = self.stop.raised() => {
                tracing::info!(id = %self.guard.id, "the server is stopping: ending the decision");
                self.guard.cancel_now();
                return Err(error);
            }
        };
        let Ok(outcome) = outcome else {
            // The sink was dropped and nothing was sent: the engine lost the
            // request.
            tracing::error!(id = %self.guard.id, "the engine dropped the decision without an outcome");
            self.guard.cancel_now();
            return Err(ApiError::engine_vanished());
        };
        self.guard.disarm();
        match outcome {
            DecisionOutcome::Decided(result) => {
                tracing::info!(
                    id = %self.guard.id,
                    model = %self.model,
                    questions = result.answers.len(),
                    prompt_tokens = result.usage.prompt_tokens,
                    cached_prompt_tokens = result.usage.cached_prompt_tokens,
                    elapsed_ms = self.started.elapsed().as_millis() as u64,
                    "decision finished"
                );
                running::decided(self.guard.id, &self.model, &result, self.started.elapsed());
                Ok(result)
            }
            DecisionOutcome::Cancelled => Err(ApiError::cancelled()),
            DecisionOutcome::Failed(error) => {
                tracing::info!(id = %self.guard.id, %error, "decision failed");
                Err(ApiError::from_engine(&*self.engine, error))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long prompt's progress is in the log from 3 s on, at most once in 3 s,
    /// when another tenth is done or 10 s have passed; never for its end.
    #[test]
    fn the_lines_of_a_prompts_progress_come_every_tenth_or_ten_seconds() {
        let s = Duration::from_secs_f64;
        let mut told = Told::default();
        assert!(!told.due(s(2.9), 0.5), "a prompt that ends within 3 s has none");
        assert!(told.due(s(3.0), 0.5));
        assert!(!told.due(s(4.0), 0.9), "not within 3 s of the last");
        assert!(!told.due(s(6.5), 0.55), "not before another tenth");
        assert!(told.due(s(6.5), 0.6));
        assert!(told.due(s(16.5), 0.61), "after 10 s whatever it did");
        assert!(!told.due(s(30.0), 1.0), "the end is the request's own line");
    }

    #[tokio::test]
    async fn compile_places_only_wait_requests_with_a_grammar_and_a_leaving_client_never_compiles()
    {
        let first = compile_place(true).await.expect("a free place");
        let second = compile_place(true).await.expect("a second free place");
        // A request without a grammar is answered at once while both places are taken.
        let mut no_grammar = Box::pin(compile_place(false));
        let answered = tokio::select! {
            biased;
            place = &mut no_grammar => place.is_none(),
            _ = std::future::ready(()) => false,
        };
        assert!(answered, "a request without a grammar must not wait");
        // A request with a grammar waits, and dropping its future (client leaving) leaves it
        // uncompiled after the places are free again.
        let compiled = Arc::new(AtomicBool::new(false));
        let flag = compiled.clone();
        let mut waiting = Box::pin(async move {
            let _place = compile_place(true).await;
            flag.store(true, Ordering::SeqCst);
        });
        let still_waiting = tokio::select! {
            biased;
            _ = &mut waiting => false,
            _ = std::future::ready(()) => true,
        };
        assert!(still_waiting, "the request with a grammar must wait while both places are taken");
        drop(waiting);
        drop(first);
        drop(second);
        assert!(!compiled.load(Ordering::SeqCst), "a client that left must never compile");
        let again1 = compile_place(true).await.expect("a free place");
        let again2 = compile_place(true).await.expect("another free place");
        drop((again1, again2));
    }

    /// A reply's speed is in the log from its 100th token, at most once in 3 s
    /// after its first token or the last line, with the rate since the first
    /// token (of the tokens after it) and over the time since the last line.
    #[test]
    fn the_lines_of_a_replys_speed_come_from_the_hundredth_token_once_in_three_seconds() {
        let s = Duration::from_secs_f64;
        let mut told = Told::default();
        assert_eq!(told.speed(s(1.0), 1), None, "the first token starts the clock");
        assert_eq!(told.speed(s(3.5), 99), None, "fewer than 100 tokens");
        assert_eq!(told.speed(s(3.9), 300), None, "not within 3 s of the first token");
        assert_eq!(told.speed(s(4.0), 301), Some((100.0, 100.33333333333333)));
        assert_eq!(told.speed(s(6.9), 600), None, "not within 3 s of the last line");
        assert_eq!(told.speed(s(7.0), 601), Some((100.0, 100.0)));
    }
}
