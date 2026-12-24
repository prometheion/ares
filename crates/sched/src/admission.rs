//! Admission: which requests run, which wait, and who gives way when the
//! page pool is short.
//!
//! Nothing is reserved for a request's longest possible length. The rules,
//! each taken from the engine that has the better one:
//!
//! - **Pages are claimed per step** (vLLM). A sequence takes from the pool
//!   exactly the pages the rows of this step write.
//! - **A reservation covers the output that is expected**, not the output
//!   that is possible (SGLang). Every running request counts for the pages of
//!   its prompt that are not computed yet, in full, and for `min(tokens it may
//!   still generate, clip) * ratio` tokens of output. The ratio starts
//!   cautious and corrects itself: every finished request moves it toward the
//!   share of its allowance that it really produced, and a shortage raises it
//!   to what the running requests have produced already.
//! - **A new request is charged for what it adds** (TGI): the pages of its
//!   prompt after the prefix match, and its clipped allowance once, in full
//!   (SGLang charges the newcomer in full and discounts only requests that
//!   run; a request let in on a discount would be the first to be spilled).
//!   It is admitted when that fits in the free and evictable pages that the
//!   reservation leaves.
//! - **A request that does not fit waits** (TGI). Nothing is refused for
//!   load. Waiting requests are tried with the fewest uncached rows first, so
//!   cache hits go ahead, as [`plan`](crate::plan) orders prompts.
//! - **A request is passed over a bounded number of times.** Each start of a
//!   later one of its own priority, and of any one of a worse priority, passes
//!   it over, whatever it waits for (a place, pages, a page another one
//!   computes). After [`AdmissionConfig::starvation_starts`] of them it goes
//!   first and holds back everything behind it until it is in.
//! - **A request alone is always admitted.** With nothing running there is no
//!   one to protect, so the first request in line starts whatever it may grow
//!   to.
//! - **A step's claims are planned against a copy of the counters and
//!   committed whole** (LMDeploy, TokenSpeed). [`Claims`] collects the claims
//!   of a step, decides on its copy what is evicted, who is cut and who is
//!   spilled, returns the victims that turned out not to be needed, and hands
//!   back one [`Outcome`]. Everything the outcome grants fits.
//! - **When the pool is short, the sequence with the fewest generated tokens
//!   gives way** (SGLang's order; ties: the longest prompt). It is spilled:
//!   it waits at the front of the line to come back, and the runtime says
//!   what it then needs ([`Admission::set_recompute`]: the rows it computes
//!   again from what the prefix cache kept, and the cached pages it takes
//!   again). Nothing of it is kept anywhere else: its pages are given up.
//! - **A request has a priority, a lower number first** (vLLM's numbers).
//!   Everything above holds among the requests of one priority; the line is
//!   taken by priority first, so a request never waits for one of a worse
//!   priority, and a shortage spills the worst priority first (vLLM's
//!   victim). A request that does not fit, for want of a place or of pages,
//!   makes running requests of a worse priority give way, the worst first and
//!   as many as it needs, or none when all of them would not make it fit
//!   (SGLang's preemption, which also asks that the victims free enough; it
//!   has a threshold of the gap between the two priorities, 10 by default,
//!   which has to be exceeded: [`AdmissionConfig::priority_gap`] here, with
//!   the same default and the same strict comparison). They are spilled as
//!   for a shortage, so that what they computed stays in the prefix cache, and
//!   come back when there is room for them again.
//! - **A sequence in the middle of a paused step gives way to nobody**
//!   ([`Claims::keep`]): its state is neither before nor after its rows, so
//!   neither a shortage nor a better priority spills it.
//!
//! This object decides and reports. It moves no page, and it reads the pool
//! only through the numbers it is given: the free pages at the start of a
//! pass, and, when those do not cover the pass, a [`PoolView`].

use std::cmp::Ordering;

use crate::plan::SeqId;

/// The numbers admission works with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdmissionConfig {
    /// The capacity of the page pool.
    pub pages: u32,
    /// Cells per page.
    pub cells_per_page: u32,
    /// The most output tokens a request is charged or reserved for. A request
    /// that names no limit may generate until the context is full; nobody
    /// expects it to (SGLang clips at 4096 as well).
    pub output_clip: u32,
    /// The ratio before any request has finished.
    pub initial_ratio: f64,
    /// The ratio never falls below this.
    pub min_ratio: f64,
    /// How far one finished request moves the ratio toward its own share.
    pub ratio_step: f64,
    /// After a shortage every running request is assumed to produce at least
    /// this many tokens more (SGLang: 20).
    pub shortage_margin: u32,
    /// A waiting request that this many others started ahead of (later ones of
    /// its own priority, any of a worse one) goes first and blocks the requests
    /// behind it (0: the line is taken in the order of arrival).
    pub starvation_starts: u32,
    /// The most requests that run at once: what the devices keep per running
    /// sequence (recurrent state, a page table, a row of logits) exists this
    /// many times. A request that finds none of it free waits like one that
    /// finds no pages.
    pub max_running: u32,
    /// How much better than a running request a waiting one's priority must
    /// be for the running one to give way to it: the difference of the two
    /// numbers has to be more than this (10: a request 11 or more better; 0:
    /// any better one). SGLang's `priority_scheduling_preemption_threshold`,
    /// 10 there too, strictly exceeded there as here (the comment of
    /// `Admission::make_way` names the source).
    pub priority_gap: u32,
}

impl AdmissionConfig {
    /// The defaults for a pool of `pages` pages of `cells_per_page` cells.
    ///
    /// # Panics
    ///
    /// Panics when `cells_per_page` is 0.
    pub fn new(pages: u32, cells_per_page: u32) -> Self {
        assert!(cells_per_page > 0, "a page holds at least one cell");
        Self {
            pages,
            cells_per_page,
            output_clip: 4096,
            initial_ratio: 0.7,
            min_ratio: 0.05,
            ratio_step: 0.1,
            shortage_margin: 20,
            starvation_starts: 32,
            max_running: u32::MAX,
            priority_gap: 10,
        }
    }
}

/// A request as it arrives, in the numbers admission needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arrival {
    /// The request. It keeps this id while it waits and while it runs.
    pub seq: SeqId,
    /// The length of the prompt in cells.
    pub prompt_cells: u32,
    /// How many of them the prefix index has (full pages and a tail).
    pub cached_cells: u32,
    /// How many of the cached full pages it would take no sequence holds
    /// now. Taking them makes them unavailable for eviction.
    pub idle_cached_pages: u32,
    /// Whether the cached tail page it would take is held by no sequence
    /// now. It counts as unavailable for eviction, but not as a whole
    /// cached page of the prompt.
    pub idle_cached_tail: bool,
    /// The most tokens it may generate: its own limit, or the room the
    /// context leaves after the prompt.
    pub max_new_tokens: u32,
    /// Who goes first: a lower number before a higher one. 0 is the
    /// priority of a request that names none.
    pub priority: i32,
}

impl Arrival {
    /// All cached pages the request would take without a sequence holding
    /// them now, whole pages and the tail page together.
    fn idle_cached_total(&self) -> u32 {
        self.idle_cached_pages.saturating_add(u32::from(self.idle_cached_tail))
    }
}

/// The prompt alone takes more pages than the pool has. This is the one
/// refusal, and it does not depend on load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceedsPool {
    /// The pages the prompt and one generated token take.
    pub pages_needed: u32,
    /// The capacity of the pool.
    pub pages: u32,
}

impl std::fmt::Display for ExceedsPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the prompt takes {} pages and the pool has {}", self.pages_needed, self.pages)
    }
}

impl std::error::Error for ExceedsPool {}

/// What a pass may ask about the pool. Both answers cost a walk, so they are
/// asked for only when the free pages do not cover the pass.
pub trait PoolView {
    /// Cached pages that no sequence holds: what eviction can free.
    fn evictable(&mut self) -> u32;
    /// The pages that become free or evictable when `seq` lets go of all of
    /// its pages (the ones no other sequence holds).
    fn releasable(&mut self, seq: SeqId) -> u32;
}

/// What a pass decided. The caller carries it out in this order: the spills;
/// the resumed and admitted sequences take what the prefix index has for them
/// (so that the eviction cannot take it); the eviction; the step with the
/// claims that were not cut; the pages the resumed sequences bring back.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Cached pages to give up so that the step's claims fit.
    pub evict: u32,
    /// Sequences to suspend: their pages leave the pool and they get nothing
    /// in this step. They wait at the front of the line.
    pub spill: Vec<SeqId>,
    /// Sequences whose optional pages (draft rows) are not granted; their
    /// required pages are.
    pub cut: Vec<SeqId>,
    /// A sequence that cannot grow although nothing else is left to give way:
    /// the pool is as large as this one sequence. Its claim is not granted;
    /// the caller ends it or moves it out of the pool.
    pub exhausted: Option<SeqId>,
    /// Spilled sequences to bring back, in order.
    pub resume: Vec<SeqId>,
    /// Waiting requests to start, in order.
    pub admit: Vec<SeqId>,
    /// How many of `spill` gave way to a request of a better priority (the
    /// rest gave way to a shortage of the pool).
    pub outranked: u32,
}

#[derive(Clone, Copy, Debug)]
struct Running {
    seq: SeqId,
    prompt_cells: u32,
    prompt_rows_left: u32,
    generated: u32,
    max_new_tokens: u32,
    priority: i32,
    /// Its place in the order of arrival and how often it was passed over
    /// before it started, for [`Admission::put_back`].
    order: u64,
    passed: u32,
}

#[derive(Clone, Copy, Debug)]
struct Waiting {
    arrival: Arrival,
    /// Arrival order.
    order: u64,
    /// The requests that started ahead of it while it waited: later ones of
    /// its own priority and any of a worse one.
    passed: u32,
    /// Waiting for a page another sequence computes; not a candidate.
    held: bool,
    /// For a spilled sequence: what it was when it was suspended.
    spilled: Option<Running>,
    /// The pass it was spilled in: it does not come back in the pass that
    /// made it give way.
    spilled_in: u64,
}

#[derive(Clone, Copy, Debug)]
struct Claim {
    seq: SeqId,
    required: u32,
    optional: u32,
    prompt_rows: u32,
}

/// The admission accounting. Plain data, owned by the step loop.
#[derive(Clone, Debug)]
pub struct Admission {
    config: AdmissionConfig,
    ratio: f64,
    running: Vec<Running>,
    waiting: Vec<Waiting>,
    arrivals: u64,
    claims: Vec<Claim>,
    order: Vec<usize>,
    /// The starts of the last pass, each with a waiting request it passed
    /// over, for [`Admission::put_back`].
    overtaken: Vec<(SeqId, SeqId)>,
    shortages: u64,
    /// Passes settled so far.
    passes: u64,
}

impl Admission {
    /// An accounting with nothing running and nobody waiting.
    ///
    /// # Panics
    ///
    /// Panics when `config.cells_per_page` is 0.
    pub fn new(config: AdmissionConfig) -> Self {
        assert!(config.cells_per_page > 0, "a page holds at least one cell");
        Self {
            config,
            ratio: config.initial_ratio.clamp(config.min_ratio, 1.0),
            running: Vec::new(),
            waiting: Vec::new(),
            arrivals: 0,
            claims: Vec::new(),
            order: Vec::new(),
            overtaken: Vec::new(),
            shortages: 0,
            passes: 0,
        }
    }

    /// The share of its remaining (clipped) allowance that a running request
    /// is expected to produce.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// The number of requests that wait, spilled ones included.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// The number of requests that run.
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Whether `seq` was admitted and neither ended nor was spilled.
    fn is_running(&self, seq: SeqId) -> bool {
        self.running.iter().any(|r| r.seq == seq)
    }

    /// How many passes found the pool too small for the running requests.
    #[cfg(test)]
    fn shortages(&self) -> u64 {
        self.shortages
    }

    /// The pages held back for the running requests: the rest of their
    /// prompts and the output they are expected to produce.
    pub fn reserved_pages(&self) -> u32 {
        self.running.iter().map(|r| self.reserve(r)).sum()
    }

    fn pages_for(&self, cells: u32) -> u32 {
        cells.div_ceil(self.config.cells_per_page)
    }

    /// Pages for the output a request with `tokens_left` of allowance is
    /// counted with: at least one while it may produce anything.
    fn output_pages(&self, tokens_left: u32, ratio: f64) -> u32 {
        if tokens_left == 0 {
            return 0;
        }
        let tokens = f64::from(tokens_left.min(self.config.output_clip)) * ratio;
        ((tokens / f64::from(self.config.cells_per_page)).ceil() as u32).max(1)
    }

    fn reserve(&self, r: &Running) -> u32 {
        self.pages_for(r.prompt_rows_left)
            + self.output_pages(r.max_new_tokens.saturating_sub(r.generated), self.ratio)
    }

    /// The whole pages of new request `w`'s cached prefix that running
    /// sequences hold now (none for a spilled one, whose charge counts what
    /// it computes again).
    fn held_cached(&self, w: &Waiting) -> u64 {
        if w.spilled.is_some() {
            return 0;
        }
        let a = &w.arrival;
        let whole = a.cached_cells.min(a.prompt_cells) / self.config.cells_per_page;
        u64::from(whole.saturating_sub(a.idle_cached_pages))
    }

    /// What admitting `w` adds to the demand on the pool.
    fn charge(&self, w: &Waiting) -> u32 {
        match &w.spilled {
            Some(was) => self.reserve(was),
            None => {
                let a = &w.arrival;
                let cached = a.cached_cells.min(a.prompt_cells);
                // A cached tail shares a page that the request must copy
                // before it writes, so only whole cached pages are free.
                self.pages_for(a.prompt_cells) - cached / self.config.cells_per_page
                    + self.output_pages(a.max_new_tokens, 1.0)
            }
        }
    }

    /// Puts a new request in line. The only refusal is a prompt that is
    /// larger than the whole pool.
    pub fn enqueue(&mut self, arrival: Arrival) -> Result<(), ExceedsPool> {
        // The prompt, and a cell for the first token it generates.
        let pages_needed = self.pages_for(arrival.prompt_cells.saturating_add(1));
        if pages_needed > self.config.pages {
            return Err(ExceedsPool { pages_needed, pages: self.config.pages });
        }
        self.arrivals += 1;
        self.waiting.push(Waiting {
            arrival,
            order: self.arrivals,
            passed: 0,
            held: false,
            spilled: None,
            spilled_in: 0,
        });
        Ok(())
    }

    /// Replaces what the prefix index has for a waiting request, after the
    /// index changed (a page it waited for was published, pages were
    /// evicted), and ends a hold. Unknown and running requests are ignored.
    pub fn refresh(
        &mut self,
        seq: SeqId,
        cached_cells: u32,
        idle_cached_pages: u32,
        idle_cached_tail: bool,
    ) {
        if let Some(w) = self.waiting.iter_mut().find(|w| w.arrival.seq == seq) {
            w.arrival.cached_cells = cached_cells;
            w.arrival.idle_cached_pages = idle_cached_pages;
            w.arrival.idle_cached_tail = idle_cached_tail;
            w.held = false;
        }
    }

    /// Holds a waiting request back: another sequence is computing the page
    /// its prompt misses first. It is skipped, and blocks nobody, until
    /// [`Admission::refresh`].
    pub fn hold(&mut self, seq: SeqId) {
        if let Some(w) = self.waiting.iter_mut().find(|w| w.arrival.seq == seq) {
            w.held = true;
        }
    }

    /// Puts a request that the last pass admitted and that has computed
    /// nothing back in line and holds it ([`Admission::hold`]): another
    /// sequence that was admitted with it computes the page its prompt misses
    /// first. It keeps its place in the order of arrival and what passed it
    /// over, so that it does not starve however often this happens, and it
    /// passed nobody over itself. The numbers are those of
    /// [`Admission::refresh`]. Requests that do not run are ignored.
    pub fn put_back(
        &mut self,
        seq: SeqId,
        cached_cells: u32,
        idle_cached_pages: u32,
        idle_cached_tail: bool,
    ) {
        let Some(i) = self.running.iter().position(|r| r.seq == seq) else { return };
        let was = self.running.swap_remove(i);
        for (_, other) in self.overtaken.iter().filter(|(started, _)| *started == seq) {
            // One that started later in the same pass runs, with its count.
            let waits = self.waiting.iter_mut().find(|w| w.arrival.seq == *other);
            let count = match waits {
                Some(w) => Some(&mut w.passed),
                None => self.running.iter_mut().find(|r| r.seq == *other).map(|r| &mut r.passed),
            };
            if let Some(count) = count {
                *count = count.saturating_sub(1);
            }
        }
        self.waiting.push(Waiting {
            arrival: Arrival {
                seq,
                prompt_cells: was.prompt_cells,
                cached_cells,
                idle_cached_pages,
                idle_cached_tail,
                max_new_tokens: was.max_new_tokens,
                priority: was.priority,
            },
            order: was.order,
            passed: was.passed,
            held: true,
            spilled: None,
            spilled_in: 0,
        });
    }

    /// Says what a spilled sequence needs to come back, when it was spilled
    /// and whenever the prefix cache changed since: the `rows` it computes
    /// again (what the cache does not hold of its text), which are held back
    /// for it like the rows of a prompt that are not computed yet and which
    /// its claims name as prompt rows, and the `idle_cached_pages` and
    /// `idle_cached_tail` it takes again that no sequence holds now. Unknown,
    /// running and waiting requests that were not spilled are ignored.
    pub fn set_recompute(
        &mut self,
        seq: SeqId,
        rows: u32,
        idle_cached_pages: u32,
        idle_cached_tail: bool,
    ) {
        if let Some(w) = self.waiting.iter_mut().find(|w| w.arrival.seq == seq)
            && let Some(was) = &mut w.spilled
        {
            was.prompt_rows_left = rows;
            w.arrival.idle_cached_pages = idle_cached_pages;
            w.arrival.idle_cached_tail = idle_cached_tail;
        }
    }

    /// Records tokens a running request generated (accepted, after a commit).
    pub fn generated(&mut self, seq: SeqId, tokens: u32) {
        if let Some(r) = self.running.iter_mut().find(|r| r.seq == seq) {
            r.generated = r.generated.saturating_add(tokens);
        }
    }

    /// A running request ended by itself (end token, stop string, limit).
    /// The ratio learns from what it produced.
    pub fn finished(&mut self, seq: SeqId) {
        let Some(i) = self.running.iter().position(|r| r.seq == seq) else { return };
        let r = self.running.swap_remove(i);
        let allowance = r.max_new_tokens.min(self.config.output_clip);
        if allowance > 0 {
            let share = f64::from(r.generated.min(allowance)) / f64::from(allowance);
            self.ratio += self.config.ratio_step * (share - self.ratio);
            self.ratio = self.ratio.clamp(self.config.min_ratio, 1.0);
        }
    }

    /// Removes a request wherever it is (cancelled, failed, ended by the
    /// caller after [`Outcome::exhausted`]). The ratio learns nothing from it.
    pub fn remove(&mut self, seq: SeqId) {
        self.running.retain(|r| r.seq != seq);
        self.waiting.retain(|w| w.arrival.seq != seq);
    }

    /// Starts the accounting of one step. `free_pages` is the pool's free
    /// count now.
    pub fn begin(&mut self, free_pages: u32) -> Claims<'_> {
        self.claims.clear();
        self.overtaken.clear();
        self.passes += 1;
        Claims { admission: self, free: free_pages, kept: None }
    }

    /// Takes the running request at index `i` off the pool: it waits at the
    /// front of the line of its priority until it can come back.
    fn spill(&mut self, i: usize) -> SeqId {
        let was = self.running.swap_remove(i);
        self.arrivals += 1;
        self.waiting.push(Waiting {
            arrival: Arrival {
                seq: was.seq,
                prompt_cells: was.prompt_cells,
                // A request that comes back from an earlier spill may owe more
                // rows than its prompt has (`set_recompute`).
                cached_cells: was.prompt_cells.saturating_sub(was.prompt_rows_left),
                idle_cached_pages: 0,
                idle_cached_tail: false,
                max_new_tokens: was.max_new_tokens,
                priority: was.priority,
            },
            order: self.arrivals,
            passed: 0,
            held: false,
            spilled: Some(was),
            spilled_in: self.passes,
        });
        was.seq
    }

    /// After a shortage the ratio is at least the share that the running
    /// requests have produced already, with a margin (SGLang's estimate after
    /// a retraction).
    fn correct_after_shortage(&mut self) {
        self.shortages += 1;
        let clip = self.config.output_clip;
        let (mut produced, mut allowed) = (0u64, 0u64);
        for r in &self.running {
            produced += u64::from(r.generated.min(clip)) + u64::from(self.config.shortage_margin);
            allowed += u64::from(r.max_new_tokens.min(clip));
        }
        if allowed > 0 {
            let seen = (produced as f64 / allowed as f64).min(1.0);
            self.ratio = self.ratio.max(seen).clamp(self.config.min_ratio, 1.0);
        }
    }

    /// The pages free and evictable for the waiting request `w` in this
    /// pass, past what the requests admitted before it take: the evictable
    /// pages are asked for only when `need` is more than the free ones.
    /// What the requests made to give way let go of (in this pass, and
    /// `released` more) counts, but for the pages of the cached prefixes of
    /// `w` and of the requests admitted before it that running sequences
    /// hold: those are taken again, and the charges left them out already.
    /// Which of them a request that gave way held is not known here, so all
    /// of them are taken off.
    fn room(
        &self,
        w: &Waiting,
        need: u64,
        released: u64,
        tally: &mut Tally,
        view: &mut dyn PoolView,
    ) -> u64 {
        let released = u64::from(tally.released) + released;
        let held = tally.held + self.held_cached(w);
        let mut room = u64::from(tally.free) + released.saturating_sub(held);
        if need > room {
            let n = *tally.evictable.get_or_insert_with(|| view.evictable());
            let usable =
                n.saturating_sub(tally.taken).saturating_sub(w.arrival.idle_cached_total());
            room += u64::from(usable);
        }
        room
    }

    /// Tries to admit the waiting request at index `i`: it fits when it is
    /// alone, or when its charge fits in the free and evictable pages next
    /// to this step's claims and everything held back for the others.
    fn try_admit(
        &mut self,
        i: usize,
        tally: &mut Tally,
        view: &mut dyn PoolView,
        out: &mut Outcome,
    ) -> bool {
        if self.running.len() >= self.config.max_running as usize {
            return false;
        }
        let w = self.waiting[i];
        let charge = self.charge(&w);
        let mut fits = self.running.is_empty();
        if !fits {
            let need = u64::from(tally.granted) + u64::from(tally.held_back) + u64::from(charge);
            fits = need <= self.room(&w, need, 0, tally, view);
        }
        if !fits {
            return false;
        }
        self.seat(i, charge, tally, out);
        true
    }

    /// Admits the waiting request at index `i`, whose charge is `charge`.
    fn seat(&mut self, i: usize, charge: u32, tally: &mut Tally, out: &mut Outcome) {
        let w = self.waiting[i];
        tally.taken = tally.taken.saturating_add(w.arrival.idle_cached_total());
        tally.held = tally.held.saturating_add(self.held_cached(&w));
        match w.spilled {
            Some(was) => {
                self.running.push(was);
                out.resume.push(was.seq);
                tally.held_back = tally.held_back.saturating_add(charge);
            }
            None => {
                let a = &w.arrival;
                self.running.push(Running {
                    seq: a.seq,
                    prompt_cells: a.prompt_cells,
                    prompt_rows_left: a.prompt_cells.saturating_sub(a.cached_cells),
                    generated: 0,
                    max_new_tokens: a.max_new_tokens,
                    priority: a.priority,
                    order: w.order,
                    passed: w.passed,
                });
                out.admit.push(a.seq);
                tally.held_back = tally.held_back.saturating_add(charge);
            }
        }
        // Gone from the line; removed when the pass ends, so that indices
        // stay valid until then.
        self.waiting[i].order = 0;
        // It passes over those of its priority who came before it and
        // everyone of a better one. Those of a worse one wait for it by right.
        // One that comes back after it gave way goes before its own priority
        // by right too: that counted it when it started.
        for other in self.waiting.iter_mut().filter(|other| other.order != 0) {
            let passes = match other.arrival.priority.cmp(&w.arrival.priority) {
                Ordering::Less => true,
                Ordering::Equal => w.spilled.is_none() && other.order < w.order,
                Ordering::Greater => false,
            };
            if passes {
                other.passed = other.passed.saturating_add(1);
                self.overtaken.push((w.arrival.seq, other.arrival.seq));
            }
        }
    }

    /// Admits the waiting request at index `i`, which does not fit, by
    /// spilling running requests of a worse priority (by more than
    /// [`AdmissionConfig::priority_gap`]): the worst first, and among those
    /// of one priority the one a shortage would spill first, as many as it
    /// takes. Spills none and returns false when all of them would not make
    /// it fit.
    ///
    /// The threshold is SGLang's (`python/sglang/srt/managers/schedule_policy.py`,
    /// `PrefillAdder.preempt_to_schedule`, at commit
    /// 703e763d5f3af75ea3587275d79155c28d3c5d4f; option
    /// `priority_scheduling_preemption_threshold`, default 10): a running
    /// request is a victim only when `priority_diff > threshold`, strictly,
    /// where `priority_diff` is how much better the newcomer is. SGLang takes
    /// the higher number as better unless `--schedule-low-priority-values-first`;
    /// Ares always takes the lower, as `docs/user/api.md` says, which is that
    /// option's direction. Everything else is as there.
    fn make_way(
        &mut self,
        i: usize,
        tally: &mut Tally,
        view: &mut dyn PoolView,
        out: &mut Outcome,
    ) -> bool {
        use std::cmp::Reverse;
        let w = self.waiting[i];
        let gap = i64::from(self.config.priority_gap);
        let mut victims: Vec<usize> = (0..self.running.len())
            .filter(|&r| {
                let running = self.running[r];
                i64::from(running.priority) - i64::from(w.arrival.priority) > gap
                    && Some(running.seq) != tally.kept
            })
            .collect();
        if victims.is_empty() {
            return false;
        }
        victims.sort_by_key(|&r| {
            let Running { priority, generated, prompt_cells, seq, .. } = self.running[r];
            (Reverse(priority), generated, Reverse(prompt_cells), Reverse(seq))
        });
        let charge = u64::from(self.charge(&w));
        let mut places = self.config.max_running as usize;
        places = places.saturating_sub(self.running.len());
        let mut need = u64::from(tally.granted) + u64::from(tally.held_back) + charge;
        let mut released = 0u64;
        let mut chosen: Vec<(usize, u32, u32, u32)> = Vec::new();
        for r in victims {
            let room = self.room(&w, need, released, tally, view);
            if places > 0 && need <= room {
                break;
            }
            let victim = self.running[r];
            let freed = view.releasable(victim.seq);
            // What the step granted it, and what is held back for it.
            let granted: u32 = self
                .claims
                .iter()
                .filter(|c| c.seq == victim.seq)
                .map(|c| c.required + if out.cut.contains(&c.seq) { 0 } else { c.optional })
                .sum();
            let reserve = self.reserve(&victim);
            places += 1;
            need = need.saturating_sub(u64::from(granted) + u64::from(reserve));
            released += u64::from(freed);
            chosen.push((r, freed, granted, reserve));
        }
        let room = self.room(&w, need, released, tally, view);
        if places == 0 || need > room {
            return false;
        }
        // Carry it out, from the highest index down so that the indices of
        // the others stay valid as each is taken out.
        chosen.sort_by_key(|&(r, ..)| Reverse(r));
        for (r, freed, granted, reserve) in chosen {
            let seq = self.spill(r);
            out.spill.push(seq);
            out.outranked += 1;
            tally.granted = tally.granted.saturating_sub(granted);
            tally.held_back = tally.held_back.saturating_sub(reserve);
            tally.released = tally.released.saturating_add(freed);
        }
        let charge = self.charge(&w);
        self.seat(i, charge, tally, out);
        true
    }

    /// Admits the waiting request at index `i` if it fits, or if running
    /// requests of a worse priority can make room for it.
    fn admit_or_make_way(
        &mut self,
        i: usize,
        tally: &mut Tally,
        view: &mut dyn PoolView,
        out: &mut Outcome,
    ) -> bool {
        self.try_admit(i, tally, view, out) || self.make_way(i, tally, view, out)
    }

    /// The admissions of a pass, by priority, the best first; a priority
    /// whose request blocks the line ends the pass, so that no request of a
    /// worse one goes ahead of it.
    fn admit(&mut self, tally: &mut Tally, view: &mut dyn PoolView, out: &mut Outcome) {
        let mut priorities: Vec<i32> = self
            .waiting
            .iter()
            .filter(|w| w.order != 0 && !w.held)
            .map(|w| w.arrival.priority)
            .collect();
        priorities.sort_unstable();
        priorities.dedup();
        for priority in priorities {
            if !self.admit_priority(priority, tally, view, out) {
                break;
            }
        }
        self.waiting.retain(|w| w.order != 0);
    }

    /// Whether the waiting request `w` is in line now at `priority`: not taken
    /// in this pass, not held, not made to give way in it.
    fn in_line(&self, w: &Waiting, priority: i32) -> bool {
        w.order != 0
            && !w.held
            && w.arrival.priority == priority
            && !(w.spilled.is_some() && w.spilled_in == self.passes)
    }

    /// Admits the requests of one priority that go before the order of the
    /// line: spilled ones (first out, first back), then starved ones (the
    /// longest wait first). Returns false at the first that does not fit,
    /// which holds back everything behind it, and when the last start made one
    /// of a better priority starve that did not fit in this pass.
    fn admit_firsts(
        &mut self,
        priority: i32,
        tally: &mut Tally,
        view: &mut dyn PoolView,
        out: &mut Outcome,
    ) -> bool {
        let starvation = self.config.starvation_starts;
        loop {
            let better = |w: &Waiting| {
                let own = w.arrival.priority;
                own < priority && w.passed >= starvation && self.in_line(w, own)
            };
            if self.waiting.iter().any(better) {
                return false;
            }
            let first = self
                .waiting
                .iter()
                .enumerate()
                .filter(|(_, w)| self.in_line(w, priority))
                .filter(|(_, w)| w.spilled.is_some() || w.passed >= starvation)
                .min_by_key(|(_, w)| (w.spilled.is_none(), w.order))
                .map(|(i, _)| i);
            let Some(i) = first else { return true };
            if !self.admit_or_make_way(i, tally, view, out) {
                return false;
            }
        }
    }

    /// The admissions of the requests of one priority: the ones that go first
    /// ([`Admission::admit_firsts`]), then the others, the fewest uncached
    /// rows first, each on its own merits. Each start may be the last that
    /// passes a waiting one over, so the ones that go first are looked for
    /// again after it. Returns false when one of them ends the pass.
    fn admit_priority(
        &mut self,
        priority: i32,
        tally: &mut Tally,
        view: &mut dyn PoolView,
        out: &mut Outcome,
    ) -> bool {
        if !self.admit_firsts(priority, tally, view, out) {
            return false;
        }
        let uncached = |w: &Waiting| w.arrival.prompt_cells.saturating_sub(w.arrival.cached_cells);
        let mut order = std::mem::take(&mut self.order);
        order.clear();
        order.extend((0..self.waiting.len()).filter(|&i| self.in_line(&self.waiting[i], priority)));
        order.sort_by_key(|&i| (uncached(&self.waiting[i]), self.waiting[i].order));
        let mut open = true;
        for &i in &order {
            // An earlier one of this loop may have made it starve and go.
            if self.in_line(&self.waiting[i], priority)
                && self.admit_or_make_way(i, tally, view, out)
                && !self.admit_firsts(priority, tally, view, out)
            {
                open = false;
                break;
            }
        }
        self.order = order;
        open
    }
}

/// The counters of a pass while admissions are decided.
struct Tally {
    free: u32,
    /// Pages this pass takes from the pool: the step's claims and the pages
    /// resumed sequences bring back.
    granted: u32,
    /// Pages committed to running requests beyond this step: the
    /// reservation, and in full what this pass admits.
    held_back: u32,
    /// Idle cached pages that the requests admitted in this pass take.
    taken: u32,
    /// Pages of the cached prefixes of the requests admitted in this pass
    /// that running sequences held: of what a request made to give way lets
    /// go, these are taken again.
    held: u64,
    /// The evictable pages, once they were asked for.
    evictable: Option<u32>,
    /// Pages that requests made to give way in this pass let go of.
    released: u32,
    /// A sequence that does not give way ([`Claims::keep`]).
    kept: Option<SeqId>,
}

/// The accounting of one step: the claims of the running sequences, then the
/// decisions. Nothing changes until [`Claims::settle`].
#[derive(Debug)]
pub struct Claims<'a> {
    admission: &'a mut Admission,
    free: u32,
    /// A sequence that does not give way.
    kept: Option<SeqId>,
}

impl Claims<'_> {
    /// Keeps `seq` running whatever the others need: it is not made to give way,
    /// for a shortage nor for a request of a better priority (a sequence in the
    /// middle of a step the model paused, whose state is neither before nor
    /// after its rows).
    pub fn keep(&mut self, seq: SeqId) {
        self.kept = Some(seq);
    }

    /// A running sequence's claim for this step: `required` pages for the
    /// rows it must get (its newest token, prompt rows) and
    /// `optional` pages more for rows it can do without (drafts), of which
    /// `prompt_rows` rows are rows of its prompt. Claims of sequences that do
    /// not run are ignored.
    pub fn claim(&mut self, seq: SeqId, required: u32, optional: u32, prompt_rows: u32) {
        if self.admission.is_running(seq) {
            self.admission.claims.push(Claim { seq, required, optional, prompt_rows });
        }
    }

    /// Decides the step and the admissions after it.
    pub fn settle(self, view: &mut dyn PoolView) -> Outcome {
        let a = self.admission;
        let (free, kept) = (self.free, self.kept);
        let mut out = Outcome::default();
        let mut evictable: Option<u32> = None;
        // Free pages, plus the evictable ones once they were asked for.
        let mut avail = free;
        let mut required: u32 = a.claims.iter().map(|c| c.required).sum();

        if required > avail {
            let n = view.evictable();
            evictable = Some(n);
            avail = free.saturating_add(n);
        }
        if required > avail {
            a.correct_after_shortage();
            // (victim, what its leaving frees, its own required claim)
            let mut victims: Vec<(SeqId, u32, u32)> = Vec::new();
            while required > avail {
                let victim = a
                    .running
                    .iter()
                    .filter(|r| !victims.iter().any(|v| v.0 == r.seq) && Some(r.seq) != kept)
                    .min_by_key(|r| {
                        let Running { priority, generated, prompt_cells, seq, .. } = **r;
                        use std::cmp::Reverse;
                        (Reverse(priority), generated, Reverse(prompt_cells), Reverse(seq))
                    })
                    .map(|r| r.seq);
                let Some(victim) = victim else { break };
                let claim: u32 =
                    a.claims.iter().filter(|c| c.seq == victim).map(|c| c.required).sum();
                if victims.len() + 1 == a.running.len() {
                    // Nobody else is left to give way for this one.
                    out.exhausted = Some(victim);
                    required -= claim;
                    break;
                }
                let freed = view.releasable(victim);
                avail = avail.saturating_add(freed);
                required -= claim;
                victims.push((victim, freed, claim));
            }
            // Return the victims that were not needed, the last chosen first:
            // a later victim may have freed enough for an earlier one to stay.
            let mut i = victims.len();
            while i > 0 {
                i -= 1;
                let (_, freed, claim) = victims[i];
                if avail >= freed && required + claim <= avail - freed {
                    avail -= freed;
                    required += claim;
                    victims.remove(i);
                }
            }
            for (victim, ..) in victims {
                let Some(i) = a.running.iter().position(|r| r.seq == victim) else { continue };
                out.spill.push(a.spill(i));
            }
        }

        // The claims that stand. Optional pages are granted while they fit
        // and are never a reason to spill.
        let mut granted = 0u32;
        for i in 0..a.claims.len() {
            let claim = a.claims[i];
            if out.exhausted == Some(claim.seq) {
                continue;
            }
            let Some(r) = a.running.iter_mut().find(|r| r.seq == claim.seq) else { continue };
            r.prompt_rows_left = r.prompt_rows_left.saturating_sub(claim.prompt_rows);
            granted += claim.required;
        }
        debug_assert_eq!(granted, required);
        for i in 0..a.claims.len() {
            let claim = a.claims[i];
            if claim.optional == 0 || out.exhausted == Some(claim.seq) || !a.is_running(claim.seq) {
                continue;
            }
            if granted + claim.optional > avail && evictable.is_none() {
                let n = view.evictable();
                evictable = Some(n);
                avail = free.saturating_add(n);
            }
            if granted + claim.optional <= avail {
                granted += claim.optional;
            } else {
                out.cut.push(claim.seq);
            }
        }
        out.evict = granted.saturating_sub(free);

        // Admissions, unless this step already had to make room.
        if out.spill.is_empty() && out.exhausted.is_none() && !a.waiting.is_empty() {
            let mut tally = Tally {
                free,
                granted,
                held_back: a.reserved_pages(),
                taken: 0,
                held: 0,
                evictable,
                released: 0,
                kept,
            };
            a.admit(&mut tally, view, &mut out);
            out.evict = tally.granted.saturating_sub(free);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pool that answers from fixed numbers.
    struct View {
        evictable: u32,
        releasable: Vec<(u32, u32)>,
        asked: u32,
    }

    impl View {
        fn new(evictable: u32) -> Self {
            Self { evictable, releasable: Vec::new(), asked: 0 }
        }
    }

    impl PoolView for View {
        fn evictable(&mut self) -> u32 {
            self.asked += 1;
            self.evictable
        }

        fn releasable(&mut self, seq: SeqId) -> u32 {
            self.releasable.iter().find(|(s, _)| *s == seq.0).map_or(0, |(_, pages)| *pages)
        }
    }

    const PER_PAGE: u32 = 128;

    /// The defaults, but with a threshold of 0: any better priority makes a
    /// running request give way, which is what most tests of priorities want.
    /// The default's own threshold is tested by itself.
    fn config(pages: u32) -> AdmissionConfig {
        AdmissionConfig { priority_gap: 0, ..AdmissionConfig::new(pages, PER_PAGE) }
    }

    fn arrival(seq: u32, prompt: u32, cached: u32, max_new: u32) -> Arrival {
        Arrival {
            seq: SeqId(seq),
            prompt_cells: prompt,
            cached_cells: cached,
            idle_cached_pages: 0,
            idle_cached_tail: false,
            max_new_tokens: max_new,
            priority: 0,
        }
    }

    fn ranked(priority: i32, arrival: Arrival) -> Arrival {
        Arrival { priority, ..arrival }
    }

    fn pass(a: &mut Admission, free: u32, evictable: u32) -> Outcome {
        a.begin(free).settle(&mut View::new(evictable))
    }

    #[test]
    fn a_request_alone_is_admitted_however_long_it_may_get() {
        // A pool of 10 pages. The request may generate until a context of
        // 262 144 tokens is full, which is 2 048 pages.
        let mut a = Admission::new(config(10));
        a.enqueue(arrival(1, 1000, 0, 261_144)).unwrap();
        let out = pass(&mut a, 10, 0);
        assert_eq!(out.admit, [SeqId(1)]);
        assert_eq!(a.running(), 1);

        // The same with the pool full of cached pages and nothing free.
        let mut a = Admission::new(config(10));
        a.enqueue(arrival(1, 1000, 0, u32::MAX)).unwrap();
        assert_eq!(pass(&mut a, 0, 10).admit, [SeqId(1)]);

        // A prompt that the whole pool cannot hold is the one refusal.
        assert_eq!(
            a.enqueue(arrival(2, 10 * PER_PAGE, 0, 16)),
            Err(ExceedsPool { pages_needed: 11, pages: 10 })
        );
        assert!(a.enqueue(arrival(2, 10 * PER_PAGE - 1, 0, 16)).is_ok());
    }

    #[test]
    fn a_second_request_waits_instead_of_being_refused_and_starts_when_there_is_room() {
        // 64 pages. The first request takes a prompt of 20 pages and may
        // generate without limit: 20 pages of prompt and, at the first
        // ratio of 0.7, 23 pages of expected output are held back.
        let mut a = Admission::new(config(64));
        a.enqueue(arrival(1, 20 * PER_PAGE, 0, u32::MAX)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1)]);
        assert_eq!(a.reserved_pages(), 20 + 23);

        // The second needs 10 pages of prompt and its clipped allowance in
        // full, 32 pages: 42 with 43 held back do not fit in 64. It waits.
        a.enqueue(arrival(2, 10 * PER_PAGE, 0, u32::MAX)).unwrap();
        let out = pass(&mut a, 64, 0);
        assert!(out.admit.is_empty());
        assert_eq!((a.running(), a.waiting()), (1, 1));

        // With a limit of 200 tokens it would take 10 + 2 pages and fit.
        a.enqueue(arrival(3, 10 * PER_PAGE, 0, 200)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(3)]);

        // The first one finishes after 300 tokens. The line moves.
        a.generated(SeqId(1), 300);
        a.finished(SeqId(1));
        a.finished(SeqId(3));
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2)]);
    }

    #[test]
    fn a_request_is_charged_only_for_the_rows_after_its_prefix_match() {
        let mut a = Admission::new(config(64));
        a.enqueue(arrival(1, 20 * PER_PAGE, 0, 256)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1)]);
        // 22 pages are held back. A prompt of 41 pages with a limit of 256
        // tokens needs 43 more: too much. The same prompt with 30 pages in
        // the cache needs 13.
        a.enqueue(arrival(2, 41 * PER_PAGE, 0, 256)).unwrap();
        a.enqueue(arrival(3, 41 * PER_PAGE, 30 * PER_PAGE, 256)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(3)]);

        // A cached tail does not save a page: the request copies that page
        // before it writes into it. 43 pages of prompt with 2 pages and a
        // tail cached are 41 + 2 with 22 held back: 65 of 64.
        let mut b = Admission::new(config(64));
        b.enqueue(arrival(1, 20 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut b, 64, 0);
        b.enqueue(arrival(2, 43 * PER_PAGE, 2 * PER_PAGE + 100, 256)).unwrap();
        assert!(pass(&mut b, 64, 0).admit.is_empty());
        // With the third page whole in the cache it is 64 of 64.
        b.refresh(SeqId(2), 3 * PER_PAGE, 0, false);
        assert_eq!(pass(&mut b, 64, 0).admit, [SeqId(2)]);
    }

    #[test]
    fn cached_pages_count_as_room_except_the_ones_the_request_takes_itself() {
        let mut a = Admission::new(config(64));
        a.enqueue(arrival(1, 20 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut a, 64, 0);
        // 4 pages free, 40 cached and idle. A prompt of 30 pages with 20 of
        // them cached: 10 + 2 pages against 22 held back needs 34.
        let mut hit = arrival(2, 30 * PER_PAGE, 20 * PER_PAGE, 256);
        hit.idle_cached_pages = 20;
        a.enqueue(hit).unwrap();
        // Of the 40 evictable pages 20 are its own prefix: 4 + 20 < 34.
        let mut view = View::new(40);
        assert!(a.begin(4).settle(&mut view).admit.is_empty());
        assert_eq!(view.asked, 1, "the cache is walked once per pass");
        // With 14 pages free it fits: 14 + 20 = 34.
        assert_eq!(pass(&mut a, 14, 40).admit, [SeqId(2)]);
        // Enough free pages: the cache is not asked at all.
        a.enqueue(arrival(3, PER_PAGE, 0, 16)).unwrap();
        let mut view = View::new(40);
        assert_eq!(a.begin(60).settle(&mut view).admit, [SeqId(3)]);
        assert_eq!(view.asked, 0);
    }

    #[test]
    fn an_idle_cached_tail_is_not_a_whole_cached_page_but_is_unavailable_to_eviction() {
        let mut a = Admission::new(config(64));
        // Three whole cached pages of the prompt, of which one is idle, and
        // an idle tail: the prompt holds two whole pages it will resume from,
        // while eviction cannot take the idle tail page either.
        let mut hit = arrival(1, 3 * PER_PAGE, 2 * PER_PAGE + 10, 256);
        hit.idle_cached_pages = 1;
        hit.idle_cached_tail = true;
        a.enqueue(hit).unwrap();
        assert_eq!(a.held_cached(&a.waiting[0]), 1, "only the idle whole page is free");
        let mut tally = Tally {
            free: 0,
            granted: 0,
            held_back: 0,
            taken: 0,
            held: 0,
            evictable: None,
            released: 0,
            kept: None,
        };
        let mut view = View::new(34);
        let room = a.room(&a.waiting[0], 1, 0, &mut tally, &mut view);
        assert_eq!(room, 32, "evictable less the idle whole page and tail");
    }

    #[test]
    fn cache_hits_go_ahead_until_a_request_has_starved() {
        let mut cfg = config(64);
        cfg.starvation_starts = 3;
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, 30 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut a, 64, 0);
        // Held back: 30 + 2. A long miss arrives first, then short hits.
        a.enqueue(arrival(2, 40 * PER_PAGE, 0, 256)).unwrap();
        a.enqueue(arrival(3, 40 * PER_PAGE, 39 * PER_PAGE, 256)).unwrap();
        // The hit (1 + 2 pages) goes ahead of the miss (40 + 2).
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(3)]);
        a.finished(SeqId(3));
        for seq in 4..6 {
            a.enqueue(arrival(seq, 40 * PER_PAGE, 39 * PER_PAGE, 256)).unwrap();
            assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(seq)]);
            a.finished(SeqId(seq));
        }
        // The miss was passed over three times. It now blocks: a hit that
        // would fit is not admitted before it.
        a.enqueue(arrival(6, 40 * PER_PAGE, 39 * PER_PAGE, 256)).unwrap();
        assert!(pass(&mut a, 64, 0).admit.is_empty());
        // When the first request is done the starved one goes first, and the
        // hit after it in the same pass if it still fits.
        a.finished(SeqId(1));
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2), SeqId(6)]);
    }

    #[test]
    fn the_line_is_taken_by_priority_first() {
        let mut cfg = config(64);
        cfg.starvation_starts = 2;
        let mut a = Admission::new(cfg);
        a.enqueue(ranked(-1, arrival(1, 30 * PER_PAGE, 0, 256))).unwrap();
        pass(&mut a, 64, 0);
        // Held back: 30 + 2. A hit of the default priority and a miss of a
        // better one, as good as the running one's: the miss does not fit
        // (40 + 2), the hit does, and goes.
        a.enqueue(arrival(2, 40 * PER_PAGE, 39 * PER_PAGE, 256)).unwrap();
        a.enqueue(ranked(-1, arrival(3, 40 * PER_PAGE, 0, 256))).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2)]);
        a.finished(SeqId(2));
        // Of two that fit, the better priority goes first, a miss before a hit.
        a.finished(SeqId(1));
        a.enqueue(arrival(4, 2 * PER_PAGE, PER_PAGE, 256)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(3), SeqId(4)]);

        // A starved request blocks the requests of its priority and of worse
        // ones, never those of a better one.
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, 30 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut a, 64, 0);
        a.enqueue(arrival(2, 40 * PER_PAGE, 0, 256)).unwrap();
        // Passes in which nobody goes ahead of it do not count.
        for _ in 0..100 {
            assert!(pass(&mut a, 64, 0).admit.is_empty());
        }
        for seq in 6..8 {
            a.enqueue(arrival(seq, PER_PAGE, 0, 16)).unwrap();
            assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(seq)]);
            a.finished(SeqId(seq));
        }
        a.enqueue(arrival(3, PER_PAGE, 0, 16)).unwrap();
        a.enqueue(ranked(1, arrival(4, PER_PAGE, 0, 16))).unwrap();
        a.enqueue(ranked(-1, arrival(5, PER_PAGE, 0, 16))).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(5)]);
    }

    #[test]
    fn a_better_priority_takes_the_place_of_a_worse_one() {
        let mut a = Admission::new(AdmissionConfig { max_running: 2, ..config(1000) });
        a.enqueue(ranked(3, arrival(1, PER_PAGE, 0, 256))).unwrap();
        a.enqueue(ranked(5, arrival(2, PER_PAGE, 0, 256))).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1), SeqId(2)]);
        a.generated(SeqId(1), 100);
        a.generated(SeqId(2), 100);

        // Both places are taken. A request of the same priority as the worst
        // waits; one of a better priority than both takes the worst one's
        // place, which waits at the front of its own line.
        a.enqueue(ranked(5, arrival(3, PER_PAGE, 0, 256))).unwrap();
        assert_eq!(pass(&mut a, 1000, 0), Outcome::default());
        a.enqueue(ranked(0, arrival(4, PER_PAGE, 0, 256))).unwrap();
        let out = pass(&mut a, 1000, 0);
        assert_eq!(
            (out.spill.as_slice(), out.admit.as_slice()),
            ([SeqId(2)].as_slice(), [SeqId(4)].as_slice())
        );
        assert_eq!(out.outranked, 1);
        assert!(out.resume.is_empty(), "it does not come back in the pass that spilled it");
        assert!(!a.is_running(SeqId(2)));

        // When a place is free again the one that gave way comes back before
        // the request of its priority that waited before it.
        a.finished(SeqId(4));
        let out = pass(&mut a, 1000, 0);
        assert_eq!(
            (out.resume.as_slice(), out.admit.as_slice()),
            ([SeqId(2)].as_slice(), [].as_slice())
        );
    }

    #[test]
    fn a_running_request_gives_way_only_when_the_gap_of_priority_is_wide_enough() {
        // One place, taken by a request of priority 5, which has run a while.
        let gives_way = |gap: u32, waiting: i32, running: i32| {
            let cfg = AdmissionConfig { max_running: 1, priority_gap: gap, ..config(1000) };
            let mut a = Admission::new(cfg);
            a.enqueue(ranked(running, arrival(1, PER_PAGE, 0, 256))).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);
            a.generated(SeqId(1), 100);
            a.enqueue(ranked(waiting, arrival(2, PER_PAGE, 0, 256))).unwrap();
            let out = pass(&mut a, 1000, 0);
            if out.spill.is_empty() {
                assert!(out.admit.is_empty() && out.outranked == 0, "{out:?}");
                assert!(a.is_running(SeqId(1)) && a.waiting() == 1);
                false
            } else {
                assert_eq!(
                    (out.spill.as_slice(), out.admit.as_slice()),
                    ([SeqId(1)].as_slice(), [SeqId(2)].as_slice())
                );
                assert_eq!(out.outranked, 1);
                true
            }
        };
        // A gap of 0 is any gap (what the gap of 1 was before it was
        // exceeded, not reached), and no gap at all gives way to nobody.
        assert!(gives_way(0, 4, 5));
        assert!(!gives_way(0, 5, 5));
        assert!(!gives_way(0, 6, 5));
        // Of 1: a request 1 better waits, one 2 better gives way.
        assert!(!gives_way(1, 4, 5));
        assert!(gives_way(1, 3, 5));
        // Of 10, SGLang's, which has to be exceeded: a difference of 10 waits,
        // one of 11 gives way.
        assert!(!gives_way(10, 0, 5));
        assert!(!gives_way(10, -4, 5));
        assert!(!gives_way(10, -5, 5));
        assert!(gives_way(10, -6, 5));
        assert!(gives_way(10, -50, 5));
        // The difference is not the number's own size: -3 against 7 is 10 as well.
        assert!(!gives_way(10, -3, 7));
        assert!(gives_way(10, -4, 7));
        // The numbers may be as far apart as an i32 goes (a difference of
        // u32::MAX), and nothing is more than that.
        assert!(gives_way(u32::MAX - 1, i32::MIN, i32::MAX));
        assert!(!gives_way(u32::MAX, i32::MIN, i32::MAX));
        assert!(!gives_way(u32::MAX - 1, i32::MIN + 1, i32::MAX));
    }

    #[test]
    fn the_default_gap_is_sglangs_ten_and_is_exceeded_not_reached() {
        assert_eq!(AdmissionConfig::new(1000, PER_PAGE).priority_gap, 10);
        let gives_way = |waiting: i32| {
            let cfg = AdmissionConfig { max_running: 1, ..AdmissionConfig::new(1000, PER_PAGE) };
            let mut a = Admission::new(cfg);
            a.enqueue(ranked(5, arrival(1, PER_PAGE, 0, 256))).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);
            a.generated(SeqId(1), 100);
            a.enqueue(ranked(waiting, arrival(2, PER_PAGE, 0, 256))).unwrap();
            pass(&mut a, 1000, 0).spill == [SeqId(1)]
        };
        assert!(!gives_way(0), "5 better");
        assert!(!gives_way(-5), "10 better");
        assert!(gives_way(-6), "11 better");
    }

    #[test]
    fn a_shortage_spills_whoever_it_must_whatever_the_gap_of_priority() {
        // The gap says when a better request may take a running one's place; a
        // pool that is short spills by its own order, close priorities or not.
        let cfg = AdmissionConfig { priority_gap: 10, ..config(8) };
        let mut a = Admission::new(cfg);
        a.enqueue(ranked(0, arrival(1, PER_PAGE, 0, 16))).unwrap();
        a.enqueue(ranked(1, arrival(2, PER_PAGE, 0, 16))).unwrap();
        pass(&mut a, 8, 0);
        let mut claims = a.begin(1);
        for seq in 1..=2 {
            claims.claim(SeqId(seq), 1, 0, 0);
        }
        let mut view = View::new(0);
        view.releasable = vec![(1, 2), (2, 2)];
        let out = claims.settle(&mut view);
        assert_eq!(out.spill, [SeqId(2)]);
        assert_eq!(out.outranked, 0);
    }

    #[test]
    fn a_kept_sequence_gives_way_to_no_better_priority() {
        // Both places are taken, the worse one by a sequence in the middle of a
        // paused step: a request of a better priority makes the other give way,
        // or waits when the kept one is the only one of a worse priority.
        let mut a = Admission::new(AdmissionConfig { max_running: 2, ..config(1000) });
        a.enqueue(ranked(3, arrival(1, PER_PAGE, 0, 256))).unwrap();
        a.enqueue(ranked(5, arrival(2, PER_PAGE, 0, 256))).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1), SeqId(2)]);
        a.generated(SeqId(1), 100);
        a.enqueue(ranked(0, arrival(3, PER_PAGE, 0, 256))).unwrap();
        let mut claims = a.begin(1000);
        claims.keep(SeqId(2));
        let out = claims.settle(&mut View::new(0));
        assert_eq!(
            (out.spill.as_slice(), out.admit.as_slice()),
            ([SeqId(1)].as_slice(), [SeqId(3)].as_slice())
        );
        assert!(a.is_running(SeqId(2)));

        a.enqueue(ranked(0, arrival(4, PER_PAGE, 0, 256))).unwrap();
        let mut claims = a.begin(1000);
        claims.keep(SeqId(2));
        let out = claims.settle(&mut View::new(0));
        assert!(out.spill.is_empty() && out.admit.is_empty(), "{out:?}");
        assert!(a.is_running(SeqId(2)));
    }

    #[test]
    fn a_better_priority_makes_room_in_the_pool_or_spills_nobody() {
        // 64 pages. Two requests of priority 2 hold 2 + 3 and 20 + 3 pages.
        let mut a = Admission::new(config(64));
        a.enqueue(ranked(2, arrival(1, 2 * PER_PAGE, 0, 256))).unwrap();
        a.enqueue(ranked(2, arrival(2, 20 * PER_PAGE, 0, 256))).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1), SeqId(2)]);
        // A prompt of 40 pages of priority 1 needs 40 + 2 next to the 2 + 2
        // and 20 + 2 held back (a ratio of 0.7): it does not fit. The one
        // with the fewest generated tokens gives way, and nobody else.
        a.generated(SeqId(1), 10);
        a.generated(SeqId(2), 5);
        a.enqueue(ranked(1, arrival(3, 40 * PER_PAGE, 0, 256))).unwrap();
        let mut view = View::new(0);
        view.releasable = vec![(1, 2), (2, 20)];
        let out = a.begin(64).settle(&mut view);
        assert_eq!(out.spill, [SeqId(2)]);
        assert_eq!(out.admit, [SeqId(3)]);

        // One that would not fit even if everybody gave way spills nobody.
        let mut a = Admission::new(config(64));
        a.enqueue(ranked(2, arrival(1, 20 * PER_PAGE, 0, 256))).unwrap();
        pass(&mut a, 64, 0);
        a.enqueue(ranked(1, arrival(2, 63 * PER_PAGE, 0, 256))).unwrap();
        let mut view = View::new(0);
        view.releasable = vec![(1, 20)];
        assert_eq!(a.begin(44).settle(&mut view), Outcome::default());
    }

    #[test]
    fn a_shortage_spills_the_worst_priority_first() {
        let mut a = Admission::new(config(8));
        a.enqueue(ranked(0, arrival(1, PER_PAGE, 0, 16))).unwrap();
        a.enqueue(ranked(1, arrival(2, PER_PAGE, 0, 16))).unwrap();
        a.enqueue(ranked(0, arrival(3, PER_PAGE, 0, 16))).unwrap();
        pass(&mut a, 8, 0);
        // The worse priority has generated the most: it goes all the same.
        a.generated(SeqId(2), 1000);
        let mut claims = a.begin(1);
        for seq in 1..=3 {
            claims.claim(SeqId(seq), 1, 0, 0);
        }
        let mut view = View::new(0);
        view.releasable = vec![(1, 2), (2, 2), (3, 2)];
        let out = claims.settle(&mut view);
        assert_eq!(out.spill, [SeqId(2)]);
        assert_eq!(out.outranked, 0);
    }

    #[test]
    fn a_held_request_is_skipped_and_blocks_nobody() {
        let mut cfg = config(64);
        cfg.starvation_starts = 0;
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, PER_PAGE, 0, 16)).unwrap();
        a.enqueue(arrival(2, PER_PAGE, 0, 16)).unwrap();
        a.hold(SeqId(1));
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2)]);
        // The page it waited for is published: it comes back as a hit.
        a.refresh(SeqId(1), PER_PAGE - 1, 0, false);
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1)]);
    }

    #[test]
    fn a_steps_claims_evict_cached_pages_and_drafts_are_cut_before_anyone_is_spilled() {
        let mut a = Admission::new(config(64));
        for seq in 1..=2 {
            a.enqueue(arrival(seq, PER_PAGE, 0, 64)).unwrap();
        }
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1), SeqId(2)]);

        // Each needs a page for its newest token; the first would like one
        // more for drafts. One page is free and two are cached.
        let mut p = a.begin(1);
        p.claim(SeqId(1), 1, 1, 0);
        p.claim(SeqId(2), 1, 0, 0);
        let out = p.settle(&mut View::new(2));
        assert_eq!((out.evict, out.cut.len(), out.spill.len()), (2, 0, 0));

        // Only one cached page: the required pages fit, the drafts do not.
        let mut p = a.begin(1);
        p.claim(SeqId(1), 1, 1, 0);
        p.claim(SeqId(2), 1, 0, 0);
        let out = p.settle(&mut View::new(1));
        assert_eq!(out.evict, 1);
        assert_eq!(out.cut, [SeqId(1)]);
        assert!(out.spill.is_empty());
        assert_eq!(a.shortages(), 0);
    }

    #[test]
    fn the_sequence_with_the_fewest_generated_tokens_is_spilled() {
        let mut a = Admission::new(config(64));
        for (seq, prompt) in [(1, 10), (2, 12), (3, 12)] {
            a.enqueue(arrival(seq, prompt * PER_PAGE, 0, 64)).unwrap();
        }
        pass(&mut a, 64, 0);
        assert_eq!(a.running(), 3);
        a.generated(SeqId(1), 5);
        a.generated(SeqId(2), 9);
        a.generated(SeqId(3), 40);

        // The pool is empty and the third sequence needs a page.
        let mut view = View::new(0);
        view.releasable = vec![(1, 10), (2, 12), (3, 12)];
        let mut p = a.begin(0);
        p.claim(SeqId(3), 1, 0, 0);
        let out = p.settle(&mut view);
        assert_eq!(out.spill, [SeqId(1)], "5 tokens are the fewest");
        assert!(out.admit.is_empty() && out.resume.is_empty());
        assert_eq!((a.running(), a.waiting(), a.shortages()), (2, 1, 1));

        // Equal tokens: the longer prompt goes (SGLang's tie).
        let mut b = Admission::new(config(64));
        for (seq, prompt) in [(1, 10), (2, 12)] {
            b.enqueue(arrival(seq, prompt * PER_PAGE, 0, 64)).unwrap();
        }
        pass(&mut b, 64, 0);
        let mut p = b.begin(0);
        p.claim(SeqId(1), 1, 0, 0);
        assert_eq!(p.settle(&mut view).spill, [SeqId(2)]);
    }

    #[test]
    fn a_spilled_sequence_comes_back_first_and_takes_its_pages_again() {
        let mut a = Admission::new(config(40));
        a.enqueue(arrival(1, 10 * PER_PAGE, 0, 64)).unwrap();
        a.enqueue(arrival(2, 10 * PER_PAGE, 0, 64)).unwrap();
        pass(&mut a, 40, 0);
        a.generated(SeqId(2), 50);
        let mut view = View::new(0);
        view.releasable = vec![(1, 10), (2, 11)];
        // Both prompts are computed (20 pages); the pool has nothing left.
        let mut p = a.begin(20);
        p.claim(SeqId(1), 10, 0, 10 * PER_PAGE);
        p.claim(SeqId(2), 10, 0, 10 * PER_PAGE);
        assert_eq!(p.settle(&mut view), Outcome::default());
        let mut p = a.begin(0);
        p.claim(SeqId(2), 1, 0, 0);
        assert_eq!(p.settle(&mut view).spill, [SeqId(1)]);

        // A new request arrives while the spilled one waits. The spilled one
        // needs its 10 pages back and a page of output; 29 pages are free and
        // the running one holds one back: it returns, and takes 10 pages.
        a.enqueue(arrival(3, PER_PAGE, 0, 64)).unwrap();
        let out = pass(&mut a, 29, 0);
        assert_eq!(out.resume, [SeqId(1)]);
        assert_eq!(out.admit, [SeqId(3)], "and the new one fits behind it");
        assert_eq!(out.evict, 0);
        assert!(a.is_running(SeqId(1)));
    }

    #[test]
    fn a_victim_that_was_not_needed_is_returned() {
        let mut a = Admission::new(config(64));
        for seq in 1..=3 {
            a.enqueue(arrival(seq, 4 * PER_PAGE, 0, 64)).unwrap();
        }
        pass(&mut a, 64, 0);
        a.generated(SeqId(2), 3);
        a.generated(SeqId(3), 9);
        // The third needs 6 pages. The first (no tokens yet) would free only
        // 1 page (the rest of its pages are shared); the second frees 8.
        let mut view = View::new(0);
        view.releasable = vec![(1, 1), (2, 8), (3, 8)];
        let mut p = a.begin(0);
        p.claim(SeqId(3), 6, 0, 0);
        let out = p.settle(&mut view);
        assert_eq!(out.spill, [SeqId(2)], "the first one stays: its page was not needed");
        assert!(a.is_running(SeqId(1)));
    }

    #[test]
    fn the_last_sequence_is_not_spilled_for_itself() {
        let mut a = Admission::new(config(8));
        a.enqueue(arrival(1, PER_PAGE, 0, u32::MAX)).unwrap();
        pass(&mut a, 8, 0);
        let mut p = a.begin(0);
        p.claim(SeqId(1), 1, 0, 0);
        let out = p.settle(&mut View::new(0));
        assert_eq!(out.exhausted, Some(SeqId(1)));
        assert!(out.spill.is_empty());
        assert_eq!(out.evict, 0);
        assert!(a.is_running(SeqId(1)), "the caller decides what becomes of it");
        a.remove(SeqId(1));
        assert_eq!(a.running(), 0);
    }

    #[test]
    fn the_ratio_follows_what_requests_produce_and_a_shortage_raises_it() {
        let mut a = Admission::new(config(1000));
        assert_eq!(a.ratio(), 0.7);
        // Requests without a limit that stop after about 400 tokens: a tenth
        // of the clip.
        for seq in 0..60 {
            a.enqueue(arrival(seq, PER_PAGE, 0, u32::MAX)).unwrap();
            pass(&mut a, 1000, 0);
            a.generated(SeqId(seq), 410);
            a.finished(SeqId(seq));
        }
        assert!((a.ratio() - 0.1).abs() < 0.01, "{}", a.ratio());
        // A running request is now held 4 pages of output, not 23.
        a.enqueue(arrival(100, PER_PAGE, 0, u32::MAX)).unwrap();
        pass(&mut a, 1000, 0);
        assert_eq!(a.reserved_pages(), 1 + 4);

        // Requests that use their whole limit pull it up again.
        for seq in 200..230 {
            a.enqueue(arrival(seq, PER_PAGE, 0, 300)).unwrap();
            pass(&mut a, 1000, 0);
            a.generated(SeqId(seq), 300);
            a.finished(SeqId(seq));
        }
        assert!(a.ratio() > 0.9, "{}", a.ratio());

        // A shortage: two requests have produced 3000 of 4096 each and the
        // ratio says a tenth. It is raised to what they have produced.
        let mut c = Admission::new(AdmissionConfig { initial_ratio: 0.1, ..config(200) });
        for seq in 1..=2 {
            c.enqueue(arrival(seq, PER_PAGE, 0, u32::MAX)).unwrap();
        }
        assert_eq!(pass(&mut c, 200, 0).admit.len(), 2);
        c.generated(SeqId(1), 3000);
        c.generated(SeqId(2), 3000);
        let mut p = c.begin(0);
        p.claim(SeqId(1), 1, 0, 0);
        let mut view = View::new(0);
        view.releasable = vec![(1, 24), (2, 24)];
        let out = p.settle(&mut view);
        assert_eq!(out.spill.len(), 1);
        let expected = (3000.0 + 3000.0 + 40.0) / 8192.0;
        assert!((c.ratio() - expected).abs() < 1e-9, "{}", c.ratio());
    }

    #[test]
    fn a_spilled_sequence_whose_rows_are_computed_again_is_charged_for_them() {
        let mut a = Admission::new(config(20));
        for seq in 1..=2 {
            a.enqueue(arrival(seq, PER_PAGE, 0, 64)).unwrap();
        }
        assert_eq!(pass(&mut a, 20, 0).admit.len(), 2);
        // The pool is short; the one with fewer tokens gives way.
        a.generated(SeqId(1), 50);
        let mut p = a.begin(0);
        p.claim(SeqId(1), 1, 0, 0);
        let mut view = View::new(0);
        view.releasable = vec![(1, 9), (2, 9)];
        assert_eq!(p.settle(&mut view).spill, [SeqId(2)]);
        // Its runtime kept nothing of it: no page is brought back, and five
        // pages of rows are computed again.
        a.set_recompute(SeqId(2), 5 * PER_PAGE, 0, false);
        // The other is held back two pages (its prompt was never claimed and
        // a page of output); the one that comes back needs five and one.
        assert!(pass(&mut a, 7, 0).resume.is_empty());
        assert_eq!(pass(&mut a, 8, 0).resume, [SeqId(2)]);
        assert_eq!(a.reserved_pages(), 2 + 6);
        // Its claims name the rows as prompt rows, and what is held back for
        // it shrinks with them.
        let mut p = a.begin(8);
        p.claim(SeqId(2), 3, 0, 3 * PER_PAGE);
        assert_eq!(p.settle(&mut View::new(0)), Outcome::default());
        assert_eq!(a.reserved_pages(), 2 + 3);
    }

    #[test]
    fn no_more_requests_run_than_the_devices_have_places_for() {
        // Pages for everybody, places for two.
        let mut a = Admission::new(AdmissionConfig { max_running: 2, ..config(1000) });
        for seq in 1..=4 {
            a.enqueue(arrival(seq, PER_PAGE, 0, 16)).unwrap();
        }
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1), SeqId(2)]);
        assert_eq!((a.running(), a.waiting()), (2, 2));
        // Only a start of another request passes the two that wait over: after
        // any number of passes they are still in arrival order behind a
        // shorter request that came later.
        for _ in 0..100 {
            assert!(pass(&mut a, 1000, 0).admit.is_empty());
        }
        a.enqueue(arrival(5, 8, 0, 16)).unwrap();
        a.finished(SeqId(1));
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(5)], "the fewest uncached rows go first");
        a.finished(SeqId(2));
        a.finished(SeqId(5));
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(3), SeqId(4)]);
    }

    /// Keeps `short` prompts of 30 tokens in line, each of which ends in the
    /// pass after it started, until every request of `long` has started: how
    /// many short ones started before each of them.
    fn stream(a: &mut Admission, slots: u32, long: &[u32]) -> Vec<usize> {
        let (mut next, mut in_line) = (1000, 0);
        let mut shorts = 0;
        let mut before = Vec::new();
        for _ in 0..10_000 {
            while in_line < 2 * slots {
                a.enqueue(arrival(next, 30, 0, 16)).unwrap();
                next += 1;
                in_line += 1;
            }
            for seq in pass(a, 1000, 0).admit {
                if long.contains(&seq.0) {
                    before.push(shorts);
                } else {
                    shorts += 1;
                    in_line -= 1;
                }
                a.finished(seq);
            }
            if before.len() == long.len() {
                return before;
            }
        }
        panic!("of {long:?} {} started beside {shorts} short ones", before.len());
    }

    #[test]
    fn a_longer_prompt_starts_behind_a_stream_of_shorter_ones() {
        // The case of #530: 41 uncached tokens against prompts of 30 that keep
        // coming, for one place and for four.
        for slots in [1, 4] {
            let cfg = AdmissionConfig { max_running: slots, ..config(1000) };
            let bound = cfg.starvation_starts as usize;
            let mut a = Admission::new(cfg);
            a.enqueue(arrival(1, 41, 0, 16)).unwrap();
            assert_eq!(stream(&mut a, slots, &[1]), [bound], "{slots} places");

            // Several long ones of one time go one after the other then, in
            // the order they came, and the short ones go on after them.
            for seq in 1..=3 {
                a.enqueue(arrival(seq, 50 - seq, 0, 16)).unwrap();
            }
            // The short ones left in line came before them and do not count.
            let left = a.waiting() - 3;
            let before = stream(&mut a, slots, &[1, 2, 3]);
            assert_eq!(before, [bound + left; 3], "{slots} places");
            a.enqueue(arrival(4, 41, 0, 16)).unwrap();
            assert_ne!(pass(&mut a, 1000, 0).admit[0], SeqId(4), "short ones go first again");
        }
    }

    #[test]
    fn a_better_priority_passes_a_worse_one_over_without_a_bound() {
        let cfg = AdmissionConfig { max_running: 1, starvation_starts: 2, ..config(1000) };
        let mut a = Admission::new(cfg);
        a.enqueue(ranked(5, arrival(1, 41, 0, 16))).unwrap();
        for seq in 10..50 {
            a.enqueue(arrival(seq, 30, 0, 16)).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(seq)]);
            a.finished(SeqId(seq));
        }
        // They did not count: among its own the shorter one still goes first,
        // twice.
        for seq in 50..52 {
            a.enqueue(ranked(5, arrival(seq, 30, 0, 16))).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(seq)]);
            a.finished(SeqId(seq));
        }
        a.enqueue(ranked(5, arrival(52, 30, 0, 16))).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);
    }

    #[test]
    fn worse_priorities_pass_one_over_that_does_not_fit_and_no_more_than_the_bound() {
        let mut a = Admission::new(AdmissionConfig { starvation_starts: 2, ..config(64) });
        a.enqueue(arrival(1, 30 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut a, 64, 0);
        // 40 + 2 pages do not fit beside 30 + 2. Of three small ones of a worse
        // priority, which would all fit, two start in one pass.
        a.enqueue(arrival(2, 40 * PER_PAGE, 0, 256)).unwrap();
        for seq in 3..6 {
            a.enqueue(ranked(1, arrival(seq, PER_PAGE, 0, 16))).unwrap();
        }
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(3), SeqId(4)]);
        for seq in [3, 4, 1] {
            assert!(pass(&mut a, 64, 0).admit.is_empty());
            a.finished(SeqId(seq));
        }
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2), SeqId(5)]);
    }

    #[test]
    fn a_worse_priority_that_came_earlier_passes_a_better_one_over_too() {
        let mut a = Admission::new(AdmissionConfig { starvation_starts: 2, ..config(64) });
        a.enqueue(arrival(1, 30 * PER_PAGE, 0, 256)).unwrap();
        pass(&mut a, 64, 0);
        // Three small ones of a worse priority are in line before one that
        // does not fit: a long line of them would all go ahead of it.
        for seq in 2..5 {
            a.enqueue(ranked(1, arrival(seq, PER_PAGE, 0, 16))).unwrap();
        }
        a.enqueue(arrival(5, 40 * PER_PAGE, 0, 256)).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(2), SeqId(3)]);
        assert!(pass(&mut a, 64, 0).admit.is_empty());
        a.finished(SeqId(1));
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(5), SeqId(4)]);
    }

    #[test]
    fn a_worse_priority_that_comes_back_passes_a_better_one_over_too() {
        let mut a = Admission::new(AdmissionConfig { starvation_starts: 1, ..config(64) });
        a.enqueue(arrival(1, 30 * PER_PAGE, 0, 256)).unwrap();
        a.enqueue(ranked(1, arrival(2, PER_PAGE, 0, 16))).unwrap();
        assert_eq!(pass(&mut a, 64, 0).admit, [SeqId(1), SeqId(2)]);
        // The pool runs short and the worse one gives way.
        let mut claims = a.begin(0);
        claims.claim(SeqId(1), 1, 0, 0);
        claims.claim(SeqId(2), 1, 0, 0);
        assert_eq!(claims.settle(&mut View::new(0)).spill, [SeqId(2)]);
        // One of the better priority does not fit. The one that gave way
        // comes back ahead of it, and that was the one start it allows.
        a.enqueue(arrival(3, 40 * PER_PAGE, 0, 256)).unwrap();
        a.enqueue(ranked(1, arrival(4, PER_PAGE, 0, 16))).unwrap();
        let out = pass(&mut a, 64, 0);
        assert_eq!((out.resume, out.admit), (vec![SeqId(2)], vec![]));
    }

    #[test]
    fn a_request_put_back_in_line_has_passed_nobody_over() {
        let cfg = AdmissionConfig { max_running: 2, starvation_starts: 3, ..config(1000) };
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, 41, 0, 16)).unwrap();
        for seq in 2..4 {
            a.enqueue(arrival(seq, 30, 0, 16)).unwrap();
        }
        // Two of one text start together, and the second waits for the
        // first one's page: only one has gone ahead of the longer prompt.
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(2), SeqId(3)]);
        a.put_back(SeqId(3), 0, 0, false);
        for seq in 4..6 {
            a.enqueue(arrival(seq, 30, 0, 16)).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(seq)]);
            a.finished(SeqId(seq));
        }
        a.enqueue(arrival(6, 30, 0, 16)).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);

        // Of two put back in one pass, the one that started later was passed
        // over by the other for that moment only.
        let mut a = Admission::new(AdmissionConfig { max_running: 3, ..cfg });
        a.enqueue(arrival(1, 32, 0, 16)).unwrap();
        for seq in 2..4 {
            a.enqueue(arrival(seq, 30, 0, 16)).unwrap();
        }
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(2), SeqId(3), SeqId(1)]);
        a.put_back(SeqId(3), 0, 0, false);
        a.put_back(SeqId(1), 0, 0, false);
        assert_eq!(a.waiting.iter().find(|w| w.arrival.seq == SeqId(1)).unwrap().passed, 1);
    }

    #[test]
    fn a_held_request_is_passed_over_too_and_goes_first_when_it_is_let_go() {
        let cfg = AdmissionConfig { max_running: 1, starvation_starts: 3, ..config(1000) };
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, 41, 0, 16)).unwrap();
        a.hold(SeqId(1));
        for seq in 10..20 {
            a.enqueue(arrival(seq, 30, 0, 16)).unwrap();
            assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(seq)], "it blocks nobody");
            a.finished(SeqId(seq));
        }
        a.refresh(SeqId(1), 0, 0, false);
        a.enqueue(arrival(20, 30, 0, 16)).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);

        // It turns out to miss a page that another one computes. It is back
        // in line, held, and has lost neither its place nor its count.
        a.put_back(SeqId(1), 0, 0, false);
        assert_eq!((a.running(), a.waiting()), (0, 2));
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(20)]);
        a.finished(SeqId(20));
        a.refresh(SeqId(1), 0, 0, false);
        a.enqueue(arrival(21, 30, 0, 16)).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);
    }

    #[test]
    fn a_request_that_gave_way_comes_back_before_a_starved_one() {
        let cfg = AdmissionConfig { max_running: 1, starvation_starts: 0, ..config(1000) };
        let mut a = Admission::new(cfg);
        a.enqueue(arrival(1, 30, 0, 256)).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(1)]);
        a.enqueue(arrival(2, 41, 0, 16)).unwrap();
        a.enqueue(ranked(-1, arrival(3, 30, 0, 16))).unwrap();
        let out = pass(&mut a, 1000, 0);
        assert_eq!((out.spill, out.admit), (vec![SeqId(1)], vec![SeqId(3)]));
        a.finished(SeqId(3));
        a.enqueue(arrival(4, 30, 0, 16)).unwrap();
        assert_eq!(pass(&mut a, 1000, 0).resume, [SeqId(1)]);
        a.finished(SeqId(1));
        assert_eq!(pass(&mut a, 1000, 0).admit, [SeqId(2)]);
    }

    #[test]
    fn a_request_that_gives_way_again_while_it_recomputes_more_rows_than_its_prompt_has() {
        let mut a = Admission::new(config(10));
        a.enqueue(arrival(1, 4, 0, 64)).unwrap();
        a.enqueue(arrival(2, 4 * PER_PAGE, 0, 64)).unwrap();
        assert_eq!(pass(&mut a, 10, 0).admit.len(), 2);
        // The second has produced more, so the first gives way.
        a.generated(SeqId(2), 5);
        let mut claims = a.begin(0);
        claims.claim(SeqId(1), 1, 0, 0);
        claims.claim(SeqId(2), 1, 0, 0);
        assert_eq!(claims.settle(&mut View::new(0)).spill, [SeqId(1)]);

        // It comes back owing 40 rows of a prompt of 4 cells: what it wrote
        // while it ran, which the runtime computes again.
        a.set_recompute(SeqId(1), 40, 0, false);
        assert_eq!(pass(&mut a, 10, 0).resume, [SeqId(1)]);

        // And gives way again before it has computed them.
        a.generated(SeqId(2), 50);
        let mut claims = a.begin(0);
        claims.claim(SeqId(1), 1, 0, 0);
        claims.claim(SeqId(2), 1, 0, 0);
        assert_eq!(claims.settle(&mut View::new(0)).spill, [SeqId(1)]);
        assert_eq!(a.waiting(), 1);
    }
}
