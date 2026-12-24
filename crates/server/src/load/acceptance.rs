//! How many of a drafter's drafts are right, on texts that are always the same.
//!
//! A drafter that was written in fewer bits is kept when it drafts as well as before, and a model that
//! serves says nothing about that: it asks a drafter only as far as that pays, and a worse one less
//! often, where it is sure. So here every window carries three drafts, whatever they cost, and nothing
//! else drafts ([`ares_runtime::Runtime::measure_drafts`]). The text is the model's most probable one,
//! which no drafter changes, so two drafters are compared on the same tokens.
//!
//! A row of a window that the model left (an expert on the drive, with Flash-Next) tests no draft, so
//! fewer chains test the second and the third; what those that do say of the drafter holds.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ares_api::{
    ChatFormat, Engine, Event, EventSink, GenerateRequest, Message, Prompt, RequestId, Role,
    Sampling,
};
use ares_model::drafters::Kind;
use ares_runtime::DrafterKind;

use super::{LoadError, Loaded};
use crate::plan::{DEFAULT_PARALLEL, LoadOptions};

/// The drafts of a window while they are counted.
const DRAFTS: usize = 3;

/// The questions the model answers, English prose, code and tool calls, each behind a line `---`. The
/// answers to the second half are thought about first. The first of each half are what a short
/// measurement asks ([`Extent::answered`]): prose and code, code and tool calls.
const TEXTS: &str = include_str!("acceptance/texts.txt");

/// The tokens of an answer.
const TOKENS: u32 = 192;

/// The answers that are written at once: both models have rows for the windows of two.
const AT_ONCE: usize = 2;

/// The chains that are enough, and the most time a count takes.
const CHAINS: u64 = 500;
pub(super) const COUNT_LIMIT: Duration = Duration::from_secs(45);

/// The chains below which nothing can be said.
const LEAST: u64 = 100;

/// A drafter is as good as another that gets so much more right: less is worth less than the memory
/// and the time the smaller one saves.
const AS_GOOD: f64 = 0.97;

/// How sure the measurement must be that a drafter is as good as another before the other is
/// traded for it: the standard errors of the difference by which it must clear [`AS_GOOD`], one-sided
/// 95 % (#164: the 27B kept its Q4 block at 1.24 against 1.22 of three for the exact one, a
/// difference well inside the spread of 500 chains).
const SURE: f64 = 1.645;

/// What a drafter got right.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Measured {
    /// By the place in the chain: the drafts before which all were right, and how many of those were.
    pub tested: [u64; DRAFTS],
    pub accepted: [u64; DRAFTS],
    /// The texts of [`TEXTS`] that were written.
    pub texts: usize,
}

impl Measured {
    /// The drafts that are right of a chain of three, in the mean.
    pub fn right(&self) -> f64 {
        let mut reach = 1.0;
        let mut right = 0.0;
        for (tested, accepted) in self.tested.iter().zip(self.accepted) {
            reach *= if *tested > 0 { accepted as f64 / *tested as f64 } else { 0.0 };
            right += reach;
        }
        right
    }

    /// Whether enough was counted to say anything.
    pub fn counts(&self) -> bool {
        self.tested[0] >= LEAST
    }

    /// The standard error of [`Measured::right`]: each place's share accepted is a count of
    /// chains with its binomial spread, carried through the products (the delta method).
    pub fn spread(&self) -> f64 {
        let share: Vec<(f64, f64)> = self
            .tested
            .iter()
            .zip(self.accepted)
            .map(|(tested, accepted)| match *tested {
                0 => (0.0, 0.0),
                n => {
                    let p = accepted as f64 / n as f64;
                    (p, p * (1.0 - p) / n as f64)
                }
            })
            .collect();
        // right = p1 + p1 p2 + p1 p2 p3: its slope by each share.
        let (p1, p2, p3) = (share[0].0, share[1].0, share[2].0);
        let slopes = [1.0 + p2 + p2 * p3, p1 + p1 * p3, p1 * p2];
        slopes.iter().zip(&share).map(|(slope, (_, var))| slope * slope * var).sum::<f64>().sqrt()
    }

    /// Whether it drafts as well as `other`, measured on the same texts: at least [`AS_GOOD`] of
    /// what `other` gets right, by more than the measurements' spread says it could be off
    /// ([`SURE`]). Where the chains cannot tell, the other is kept.
    pub fn is_as_good_as(&self, other: &Self) -> bool {
        let spread = self.spread().hypot(AS_GOOD * other.spread());
        self.counts() && self.right() - AS_GOOD * other.right() >= SURE * spread
    }
}

impl std::fmt::Display for Measured {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.counts() {
            return write!(f, "only {} chains, too few to say anything", self.tested[0]);
        }
        let [first, second, third] = self.tested;
        write!(
            f,
            "{:.2} drafts of three are right (± {:.2}), of {first} chains ({second} and {third} of \
             them tested the second and the third draft)",
            self.right(),
            self.spread()
        )
    }
}

/// Measures the drafter of `kind` that `loaded` drafts with: on the first `texts` texts, or on as many
/// as make enough chains in `time` (at most [`COUNT_LIMIT`]), whose last answers it cuts short.
/// `None` when `stop` was set before it was done.
pub(super) fn measure(
    loaded: &Loaded,
    kind: Kind,
    options: &LoadOptions,
    texts: Option<usize>,
    time: Duration,
    stop: &AtomicBool,
) -> Result<Option<Measured>, LoadError> {
    let runtime = &loaded.runtime;
    let drafter = match kind {
        Kind::Mtp => DrafterKind::Mtp,
        Kind::Dflash => DrafterKind::Dflash,
    };
    let window = options.window.unwrap_or(u32::MAX).saturating_sub(1);
    runtime.measure_drafts(Some((drafter, window.min(DRAFTS as u32))));
    let at_once = AT_ONCE.min(options.parallel.unwrap_or(DEFAULT_PARALLEL) as usize).max(1);
    let found = written(loaded, drafter, texts, at_once, time.min(COUNT_LIMIT), stop);
    runtime.measure_drafts(None);
    // What steps cost was seen with windows no policy chose.
    runtime.age_prices();
    found
}

fn written(
    loaded: &Loaded,
    drafter: DrafterKind,
    texts: Option<usize>,
    at_once: usize,
    time: Duration,
    stop: &AtomicBool,
) -> Result<Option<Measured>, LoadError> {
    let gone = || LoadError::Start("the engine ended while its drafter was measured".to_owned());
    let counted = || {
        let counters = loaded.runtime.snapshot().ok_or_else(gone)?.counters;
        let at = drafter.source();
        Ok::<_, LoadError>((counters.drafts_tested_at[at], counters.drafts_accepted_at[at]))
    };
    // A placement without a place for it: the model is loaded, and nothing drafts.
    if loaded.runtime.snapshot().ok_or_else(gone)?.chain_ms.is_empty() {
        return Ok(Some(Measured::default()));
    }
    let questions: Vec<&str> = TEXTS.split("\n---\n").map(str::trim).collect();
    let before = counted()?;
    let begun = Instant::now();
    let mut measured = Measured::default();
    while measured.texts < texts.unwrap_or(questions.len()) {
        let next = measured.texts..(measured.texts + at_once).min(questions.len());
        if next.is_empty() || !answers(loaded, &questions, next.clone(), begun + time, stop)? {
            break;
        }
        measured.texts = next.end;
        let now = counted()?;
        for at in 0..DRAFTS {
            measured.tested[at] = now.0[at] - before.0[at];
            measured.accepted[at] = now.1[at] - before.1[at];
        }
        let enough = texts.is_none() && measured.tested[0] >= CHAINS;
        if enough || begun.elapsed() >= time {
            break;
        }
    }
    Ok((!stop.load(Ordering::Acquire)).then_some(measured))
}

/// The prompt of `question` to a model whose chat format is `format`, thinking or not as
/// `thinking` says, with the variables a client's request of that would get
/// ([`crate::reasoning::thinking_variables`]): one that does not think takes a level of
/// `--reasoning-effort` out, which Qwen4's template refuses beside it. A model without a chat
/// template gets the question as it is.
fn prompt(format: Option<&ChatFormat>, question: &str, thinking: bool) -> Prompt {
    match format {
        Some(format) => Prompt::Chat {
            messages: vec![Message::new(Role::User, question)],
            tools: Vec::new(),
            variables: crate::reasoning::thinking_variables(thinking, format.thinking.as_ref()),
            continue_final: false,
        },
        None => Prompt::Text(question.to_owned()),
    }
}

/// Has the model answer `questions[which]`, all at once, as far as it comes until `until`; `false`
/// when `stop` ended them.
fn answers(
    loaded: &Loaded,
    questions: &[&str],
    which: std::ops::Range<usize>,
    until: Instant,
    stop: &AtomicBool,
) -> Result<bool, LoadError> {
    let runtime = &loaded.runtime;
    let (done, wait) = mpsc::channel();
    let ids: Vec<RequestId> = which.clone().map(|at| RequestId(at as u64 + 1)).collect();
    let format = runtime.chat_format(loaded.name());
    for (at, id) in which.zip(&ids) {
        let prompt = prompt(format.as_ref(), questions[at], at >= questions.len() / 2);
        let request = GenerateRequest {
            lora: None,
            model: loaded.name().to_owned(),
            prompt,
            sampling: Sampling { temperature: Some(0.0), ..Sampling::default() },
            max_tokens: Some(TOKENS),
            stop: Vec::new(),
            draft: true,
            cache: false,
            structure: None,
            priority: 0,
            id: *id,
        };
        let done = done.clone();
        let sink = EventSink::new(move |event| {
            match event {
                Event::Done { .. } => drop(done.send(Ok(()))),
                Event::Error(error) => drop(done.send(Err(error.to_string()))),
                _ => {}
            }
            true
        });
        let failed = |why: String| LoadError::Start(format!("measuring a drafter: {why}"));
        runtime.submit(request, sink).map_err(|e| failed(e.to_string()))?;
    }
    let mut left = ids.len();
    while left > 0 {
        match wait.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(())) => left -= 1,
            Ok(Err(why)) => {
                return Err(LoadError::Start(format!("measuring a drafter: {why}")));
            }
            Err(_) if stop.load(Ordering::Acquire) => {
                ids.iter().for_each(|id| runtime.cancel(*id));
                return Ok(false);
            }
            Err(_) if Instant::now() >= until => {
                ids.iter().for_each(|id| runtime.cancel(*id));
                break;
            }
            Err(_) if runtime.failure().is_some() => {
                return Err(LoadError::Start(runtime.failure().unwrap_or_default()));
            }
            Err(_) => {}
        }
    }
    Ok(!stop.load(Ordering::Acquire))
}

/// How fast a loaded model writes and reads with the policy of a server (its drafters drafting only
/// where that pays), for the question whether a drafter pays on these devices at all
/// and which of them does ([`super::drafters`]): the decode rate of each of the texts, written one at
/// a time, the rate of a prompt of the texts read three times, and short answers whole (prompt and
/// all).
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Speed {
    /// Tokens per second of the answers after their prompts, by the text's place in [`TEXTS`].
    pub decode: Vec<(usize, f64)>,
    /// Tokens per second of the prompt, each time it was read.
    pub prompt: Vec<f64>,
    /// Short answers ([`SHORT_TOKENS`]) to the first texts, each whole from its submission: one
    /// over its seconds, by the text's place.
    pub short: Vec<(usize, f64)>,
}

/// What a drafter may cost prompts and short answers ([`Speed::against`]): where either is
/// surely slower with it, the drafter pays only where that cost (the mean) is at most `COST` and
/// its answers, surely faster, gain `GAIN_PER_COST` times the cost (the mean too: how far the
/// texts are apart in what they gain is no doubt about the gain). On two 12 GiB cards
/// Qwen4 35B-A3B's MTP block makes answers 45 % faster and prompts 2 to 3 % slower
/// (docs/dev/experiments/qwen4-35b.md, 2026-12-09): such a block drafts.
const COST: f64 = 0.05;
const GAIN_PER_COST: f64 = 4.0;

/// The prompt's reads.
const PROMPTS: usize = 3;

/// The tokens of a short answer.
const SHORT_TOKENS: u32 = 16;

/// What a model is asked while its speed is measured: the same of all that are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Extent {
    /// The prompt that is read alone: how many of [`TEXTS`], and how many times over.
    prompt: (usize, usize),
    /// The texts answered in [`SHORT_TOKENS`].
    shorts: usize,
    /// The texts answered at length, and the tokens of each answer.
    texts: usize,
    tokens: u32,
}

impl Extent {
    /// All of it: a prompt of some thousand tokens, and an answer to every text.
    const WHOLE: Self = Self { prompt: (8, 3), shorts: 4, texts: 8, tokens: 128 };
    /// The extents a measurement in a given time goes through ([`speed_within`]), the smallest
    /// first. That one asks as little as still tells a gain of the size a drafter's device makes
    /// (25 % and more, docs/dev/experiments/two-cards.md): four answers.
    const ALL: [Self; 3] = [
        Self { prompt: (2, 1), shorts: 2, texts: 4, tokens: 32 },
        Self { prompt: (8, 1), shorts: 3, texts: 6, tokens: 64 },
        Self::WHOLE,
    ];

    /// The prompt that is read alone.
    fn prompt(&self, questions: &[&str]) -> String {
        let (texts, copies) = self.prompt;
        let once = questions[..texts].join("\n\n");
        std::iter::repeat_n(once, copies).collect::<Vec<_>>().join("\n\n")
    }

    /// The places of the texts answered at length: as many of the first half, which are answered
    /// at once, as of the second, which are thought about.
    fn answered(&self, questions: usize) -> Vec<usize> {
        let (half, each) = (questions / 2, self.texts / 2);
        (0..each).chain(half..half + each).collect()
    }

    /// The bytes of prompts it has read and the tokens it has written, with the pass that is not
    /// counted.
    fn work(&self, questions: &[&str]) -> (usize, u32) {
        let answered = self.answered(questions.len());
        let asked = answered.iter().copied().chain(0..self.shorts).chain(0..questions.len() / 2);
        let bytes = (PROMPTS + 1) * self.prompt(questions).len()
            + asked.map(|at| questions[at].len()).sum::<usize>();
        let tokens = answered.len() as u32 * self.tokens
            + self.shorts as u32 * SHORT_TOKENS
            + questions.len() as u32 / 2 * (self.tokens / 2);
        (bytes, tokens)
    }

    /// How long it takes at the most where `smaller` took `took`: as many times that as it reads
    /// or writes more, whichever is more.
    fn after(&self, smaller: &Self, took: Duration, questions: &[&str]) -> Duration {
        let ((bytes, tokens), (fewer, less)) = (self.work(questions), smaller.work(questions));
        took.mul_f64((bytes as f64 / fewer as f64).max(f64::from(tokens) / f64::from(less)))
    }
}

/// What the first of the models that are compared was asked in its time ([`speed_within`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Asked {
    /// The largest extent that counts.
    extent: Extent,
    /// What it took, with the smaller ones before it.
    pub took: Duration,
}

#[cfg(test)]
impl Asked {
    /// All of it, in `took`.
    pub fn whole(took: Duration) -> Self {
        Self { extent: Extent::WHOLE, took }
    }
}

/// Why a request of a measurement has no answer.
#[derive(Debug)]
enum End {
    /// A stop ended it.
    Stopped,
    /// The time of the measurement was over: what was measured by then.
    Late(Speed),
    Failed(LoadError),
}

/// What a measurement in a given time found ([`speed_within`]).
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Within {
    Speed(Speed),
    /// It does not end in its time: why, in words.
    TooSlow(String),
    Stopped,
}

/// The questions of [`TEXTS`].
fn questions() -> Vec<&'static str> {
    TEXTS.split("\n---\n").map(str::trim).collect()
}

/// The time of a measurement ([`speed_within`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Time {
    /// What it goes on in to a larger extent.
    pub share: Duration,
    /// The most the smallest extent takes, for a slow model.
    pub most: Duration,
}

/// Measures the speed of `loaded` in its `time`, by the smallest extent first and each larger
/// one while what the one before took says that it ends in time too: the last that ended counts.
/// `set` is where that was for the model this one is compared with, which goes through the same
/// extents then, so that both are measured in the same state; the first of them has none, and
/// sets it. A model that does not end the smallest in its time is too slow; one that is compared
/// with another counts by the answers it gave in its time, where they are enough ([`ENOUGH`]).
/// Without `drafts` its
/// requests ask for none: the model as it is without its drafters, but for what those hold.
pub(super) fn speed_within(
    loaded: &Loaded,
    drafts: bool,
    set: &mut Option<Asked>,
    time: Time,
    stop: &AtomicBool,
) -> Result<Within, LoadError> {
    let context = loaded.runtime.models().first().map_or(0, |card| card.context_length);
    let mut measure = |asked: &Extent, until| measured(loaded, *asked, drafts, until, stop);
    within(set, time, context as usize, &mut measure)
}

/// The answers that say how fast a model is that did not end in its time: the others are compared
/// with it on these texts.
const ENOUGH: usize = 3;

/// The tokens a chat template puts around a question, at the most.
const TEMPLATE: usize = 256;

/// [`speed_within`], with an extent measured by `measure` until the time it is given, of a model
/// whose request holds `context` tokens: an extent whose requests may not fit is not asked.
fn within(
    set: &mut Option<Asked>,
    Time { share, most }: Time,
    context: usize,
    measure: &mut dyn FnMut(&Extent, Instant) -> Result<Speed, End>,
) -> Result<Within, LoadError> {
    let questions = questions();
    let started = Instant::now();
    let until = started + share;
    // The last that ended, its time, and that of all up to it.
    let mut done: Option<(Extent, Speed, Duration, Duration)> = None;
    // A text has no more tokens than bytes.
    let fits = |asked: &&Extent| {
        asked.prompt(&questions).len() + asked.tokens as usize + TEMPLATE <= context
    };
    for asked in Extent::ALL.iter().filter(fits) {
        let begun = Instant::now();
        let goes_on = match (&done, &*set) {
            (None, _) => true,
            (Some((last, ..)), Some(set)) => *last != set.extent,
            (Some((last, _, took, _)), None) => {
                begun + asked.after(last, *took, &questions) <= until
            }
        };
        if !goes_on {
            break;
        }
        // The least has the time it may take at the most, and so has all that another set.
        let end = if done.is_none() || set.is_some() { started + most } else { until };
        match measure(asked, end) {
            Ok(speed) => done = Some((*asked, speed, begun.elapsed(), started.elapsed())),
            // A larger one that did not end: the smaller counts, unless the other model was
            // measured by the larger.
            Err(End::Late(_)) if done.is_some() && set.is_none() => break,
            Err(End::Late(speed)) => {
                // The answers it gave, else those to the extent before it, on the same texts.
                let before = done.take().map(|(_, speed, ..)| speed);
                let gave = std::iter::once(speed).chain(before).filter(|_| set.is_some());
                if let Some(speed) = gave.into_iter().find(|s| s.decode.len() >= ENOUGH) {
                    return Ok(Within::Speed(speed));
                }
                let why = format!("it did not end in its {:.0} s", most.as_secs_f64());
                return Ok(Within::TooSlow(why));
            }
            Err(End::Stopped) => return Ok(Within::Stopped),
            Err(End::Failed(error)) => return Err(error),
        }
    }
    let Some((extent, speed, _, took)) = done else {
        return Ok(Within::TooSlow(format!("its context of {context} tokens is too short for it")));
    };
    set.get_or_insert(Asked { extent, took });
    Ok(Within::Speed(speed))
}

/// The seconds of an answer after its first token, of the `took` it took in all.
fn answer_seconds(usage: &ares_api::Usage, took: Duration) -> f64 {
    let before = usage.queued.unwrap_or_default() + usage.prompt_time.unwrap_or_default();
    took.saturating_sub(before).as_secs_f64()
}

/// Measures the speed of `loaded` over `extent`, by `until`; its requests draft or do not.
fn measured(
    loaded: &Loaded,
    extent: Extent,
    drafts: bool,
    until: Instant,
    stop: &AtomicBool,
) -> Result<Speed, End> {
    loaded.runtime.measure_drafts(None);
    let questions = questions();
    let prompt = extent.prompt(&questions);
    let ask = |question: &str, tokens, thinking| {
        one(loaded, question, tokens, thinking, drafts, until, stop)
    };
    let mut found = Speed::default();
    // A pass that is not counted first: the start leaves the tiers and the drive's cache as the
    // load before left them, and two loads measured one after the other would be measured in
    // different states (the second found what the first read).
    ask(&prompt, 1, false)?;
    for (at, question) in questions.iter().enumerate().take(questions.len() / 2) {
        ask(question, extent.tokens / 2, at % 2 == 1)?;
    }
    for _ in 0..PROMPTS {
        let (usage, _) = ask(&prompt, 1, false)?;
        if let Some(time) = usage.prompt_time.filter(|t| !t.is_zero()) {
            found.prompt.push(f64::from(usage.prompt_tokens) / time.as_secs_f64());
        }
    }
    for (at, question) in questions.iter().enumerate().take(extent.shorts) {
        let (usage, took) = ask(question, SHORT_TOKENS, false)?;
        let took = took.saturating_sub(usage.queued.unwrap_or_default()).as_secs_f64();
        if took > 0.0 {
            found.short.push((at, 1.0 / took));
        }
    }
    for at in extent.answered(questions.len()) {
        let answer = ask(questions[at], extent.tokens, at >= questions.len() / 2);
        let (usage, took) = match answer {
            Err(End::Late(_)) => return Err(End::Late(found)),
            answer => answer?,
        };
        let decode = answer_seconds(&usage, took);
        if usage.completion_tokens > 1 && decode > 0.0 {
            found.decode.push((at, f64::from(usage.completion_tokens - 1) / decode));
        }
    }
    Ok(found)
}

/// Has the model answer `question` alone, greedily, in at most `tokens` tokens, with nothing of the
/// prompt cache: what it took and how long, from its submission to its end. A stop ends it, and
/// the time `until`.
fn one(
    loaded: &Loaded,
    question: &str,
    tokens: u32,
    thinking: bool,
    drafts: bool,
    until: Instant,
    stop: &AtomicBool,
) -> Result<(ares_api::Usage, Duration), End> {
    let runtime = &loaded.runtime;
    let prompt = prompt(runtime.chat_format(loaded.name()).as_ref(), question, thinking);
    let id = RequestId(100);
    let request = GenerateRequest {
        lora: None,
        model: loaded.name().to_owned(),
        prompt,
        sampling: Sampling { temperature: Some(0.0), ..Sampling::default() },
        max_tokens: Some(tokens),
        stop: Vec::new(),
        draft: drafts,
        cache: false,
        structure: None,
        priority: 0,
        id,
    };
    let (done, wait) = mpsc::channel();
    let sink = EventSink::new(move |event| {
        match event {
            Event::Done { usage, .. } => drop(done.send(Ok(usage))),
            Event::Error(error) => drop(done.send(Err(error.to_string()))),
            _ => {}
        }
        true
    });
    let failed = |why: String| {
        End::Failed(LoadError::Start(format!("measuring the speed of a drafter: {why}")))
    };
    let begun = Instant::now();
    runtime.submit(request, sink).map_err(|e| failed(e.to_string()))?;
    loop {
        match wait.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(usage)) => return Ok((usage, begun.elapsed())),
            Ok(Err(why)) => return Err(failed(why)),
            Err(_) if stop.load(Ordering::Acquire) => {
                runtime.cancel(id);
                return Err(End::Stopped);
            }
            Err(_) if runtime.failure().is_some() => {
                return Err(End::Failed(LoadError::Start(runtime.failure().unwrap_or_default())));
            }
            Err(_) if Instant::now() >= until => {
                runtime.cancel(id);
                return Err(End::Late(Speed::default()));
            }
            Err(_) => {}
        }
    }
}

/// Student's t at one-sided 95 % for `n - 1` degrees of freedom (`n` samples), and 1.645 beyond the
/// table.
fn t95(n: usize) -> f64 {
    const T: [f64; 10] = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812];
    n.checked_sub(2).and_then(|at| T.get(at)).copied().unwrap_or(1.645)
}

/// The mean of `x` and the half width of its one-sided 95 % bound; `None` for fewer than two.
fn bound(x: &[f64]) -> Option<(f64, f64)> {
    if x.len() < 2 {
        return None;
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Some((mean, t95(x.len()) * (var / n).sqrt()))
}

/// How a model compares with another by its speed ([`Speed::against`]).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Against {
    /// Its answers are surely faster, for no more than a drafter may cost.
    pub pays: bool,
    /// What its prompts and short answers surely lose is within what a drafter may cost.
    pub affordable: bool,
    /// The gain of its answers as a share of the other's rate: the mean, and the least and the
    /// most it is by the one-sided 95 % bound.
    pub gain: f64,
    pub least: f64,
    pub most: f64,
    /// The numbers, in words.
    pub said: String,
}

impl Speed {
    /// The tokens a second of the answers: the geometric mean over the texts.
    pub fn rate(&self) -> f64 {
        let logs = self.decode.iter().map(|(_, rate)| rate.ln()).sum::<f64>();
        (logs / self.decode.len().max(1) as f64).exp()
    }

    /// Several measurements of one model as one: every text's mean rate (geometric), and every read
    /// of the prompt.
    pub fn together(all: &[Self]) -> Self {
        let mean = |of: &dyn Fn(&Self) -> &Vec<(usize, f64)>| {
            let mut texts: Vec<usize> =
                all.iter().flat_map(|s| of(s).iter().map(|t| t.0)).collect();
            texts.sort_unstable();
            texts.dedup();
            let rate = |text: usize| {
                let of_text = all.iter().flat_map(|s| of(s).iter().filter(|t| t.0 == text));
                let logs: Vec<f64> = of_text.map(|(_, rate)| rate.ln()).collect();
                (text, (logs.iter().sum::<f64>() / logs.len() as f64).exp())
            };
            texts.into_iter().map(rate).collect::<Vec<_>>()
        };
        Self {
            decode: mean(&|speed| &speed.decode),
            prompt: all.iter().flat_map(|speed| speed.prompt.iter().copied()).collect(),
            short: mean(&|speed| &speed.short),
        }
    }

    /// How a model that drafts, measured as `self`, does against one that drafts with less or
    /// nothing, measured as `plain` on the same texts. It pays where its answers are surely faster
    /// (the mean of the logarithms of the rates' ratios, text by text, above 0 by its one-sided
    /// 95 % bound), and neither its prompt (the difference of the mean logarithms of the reads
    /// within the bound of their spread) nor its short answers (text by text) are surely slower, or
    /// by little against what the answers gain ([`COST`], [`GAIN_PER_COST`]). `None` where too few
    /// answers were measured to compare.
    pub fn against(&self, plain: &Self) -> Option<Against> {
        let paired = |mine: &[(usize, f64)], theirs: &[(usize, f64)]| -> Vec<f64> {
            mine.iter()
                .filter_map(|(at, rate)| {
                    theirs.iter().find(|(other, _)| other == at).map(|(_, base)| (rate / base).ln())
                })
                .collect()
        };
        let ratios = paired(&self.decode, &plain.decode);
        let short = bound(&paired(&self.short, &plain.short));
        let share = |log: f64| log.exp() - 1.0;
        let pct = |log: f64| share(log) * 100.0;
        let (decode, decode_half) = bound(&ratios)?;
        let logs = |x: &[f64]| x.iter().map(|v| v.ln()).collect::<Vec<_>>();
        let (with, without) = (logs(&self.prompt), logs(&plain.prompt));
        let prompt = match (bound(&with), bound(&without)) {
            (Some((a, ha)), Some((b, hb))) => Some((a - b, ha.hypot(hb))),
            _ => None,
        };
        let faster = decode - decode_half > 0.0;
        // What prompts and short answers surely lose, as a share of their speed: the mean.
        let surely = |found: Option<(f64, f64)>| {
            found.filter(|(d, half)| d + half < 0.0).map(|(d, _)| 1.0 - d.exp())
        };
        let cost = surely(prompt).into_iter().chain(surely(short)).fold(0.0, f64::max);
        let least = share(decode - decode_half);
        let affordable = cost <= COST && share(decode) >= GAIN_PER_COST * cost;
        let range = |found: Option<(f64, f64)>| {
            found.map_or("unmeasured".to_owned(), |(d, half)| {
                format!("{:+.1} % ({:+.1} % at the most)", pct(d), pct(d + half))
            })
        };
        let mut said = format!(
            "answers {:+.1} % ({:+.1} % at the least, {} texts), prompts {}, short answers {}",
            pct(decode),
            100.0 * least,
            ratios.len(),
            range(prompt),
            range(short),
        );
        if cost > 0.0 {
            said += &format!(
                "; a sure cost of {:.1} %, {} what a drafter may cost (at most {:.0} %, and the \
                 answers {:.0} times as much faster)",
                cost * 100.0,
                if affordable { "within" } else { "beyond" },
                COST * 100.0,
                GAIN_PER_COST,
            );
        }
        let most = share(decode + decode_half);
        let pays = faster && affordable;
        Some(Against { pays, affordable, gain: share(decode), least, most, said })
    }
}

impl Speed {
    /// It for people: `62.5 tok/s written, 826 tok/s read`.
    pub(super) fn words(&self) -> String {
        match self.prompt.is_empty() {
            true => format!("{:.1} tok/s written", self.rate()),
            false => {
                let mean = self.prompt.iter().sum::<f64>() / self.prompt.len() as f64;
                format!("{:.1} tok/s written, {mean:.0} tok/s read", self.rate())
            }
        }
    }
}

impl std::fmt::Display for Speed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.1} tok/s", self.rate())?;
        if !self.prompt.is_empty() {
            let mean = self.prompt.iter().sum::<f64>() / self.prompt.len() as f64;
            write!(f, ", prompts {mean:.0}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ares_api::Json;

    use super::*;

    /// Whether `with` pays against `plain`, and the numbers in words.
    fn pays_against(with: &Speed, plain: &Speed) -> (bool, String) {
        with.against(plain).map_or((false, String::new()), |found| (found.pays, found.said))
    }

    fn of(tested: [u64; 3], accepted: [u64; 3]) -> Measured {
        Measured { tested, accepted, texts: 8 }
    }

    #[test]
    fn what_is_right_is_counted_by_the_drafts_before_it() {
        // 0.8, of those 0.75, of those 0.5: 0.8 + 0.6 + 0.3.
        let measured = of([500, 400, 300], [400, 300, 150]);
        assert!((measured.right() - 1.7).abs() < 1e-9);
        assert_eq!(of([500, 0, 0], [0, 0, 0]).right(), 0.0);
        // A window of two has one draft.
        assert!((of([200, 0, 0], [100, 0, 0]).right() - 0.5).abs() < 1e-9);
        let says =
            "1.70 drafts of three are right (± 0.05), of 500 chains (400 and 300 of them tested";
        assert!(measured.to_string().starts_with(says), "{measured}");
    }

    #[test]
    fn as_good_is_up_to_three_percent_less_beyond_the_spread() {
        let base = of([500, 400, 300], [400, 300, 150]);
        // The same counts are not surely within three percent of 500 chains.
        assert!(!base.is_as_good_as(&base), "{base}");
        // Ten times the chains are.
        let many = of([5000, 4000, 3000], [4000, 3000, 1500]);
        assert!(many.is_as_good_as(&many));
        assert!(of([5000, 4000, 3000], [4000, 3000, 1480]).is_as_good_as(&many));
        assert!(!of([5000, 3800, 2700], [3800, 2700, 1300]).is_as_good_as(&many));
        // #164: 1.24 against 1.22 of three, of about 500 chains each, is within the spread.
        let exact = of([517, 320, 192], [320, 192, 110]);
        let q4 = of([512, 322, 196], [322, 196, 114]);
        assert!((exact.right() - 1.22).abs() < 0.05 && q4.right() > exact.right());
        assert!(!q4.is_as_good_as(&exact), "{q4} against {exact}");
        let few = of([99, 90, 80], [90, 80, 70]);
        assert!(!few.counts() && !few.is_as_good_as(&base), "better, and of too few chains");
        assert!(few.to_string().contains("only 99 chains"), "{few}");
    }

    #[test]
    fn the_texts_are_eight() {
        let texts: Vec<&str> = TEXTS.split("\n---\n").map(str::trim).collect();
        assert_eq!(texts.len(), 8);
        assert!(texts.iter().all(|text| text.len() > 100), "{texts:?}");
    }

    /// A measurement in a given time goes from the smallest extent to the largest that ends in
    /// time, and the models it is compared with go through the same.
    #[test]
    fn a_measurement_asks_as_much_as_fits_its_time() {
        let questions = questions();
        let [small, middle, whole] = Extent::ALL;
        assert_eq!(whole, Extent::WHOLE);
        for extent in Extent::ALL {
            let answered = extent.answered(questions.len());
            assert_eq!(answered.len(), extent.texts, "{answered:?}");
            assert_eq!(answered.iter().filter(|at| **at >= 4).count() * 2, extent.texts);
            assert!(extent.shorts >= 2 && extent.texts >= 4, "enough for a bound of the mean");
        }
        // Each asks more than the one before it, by both measures.
        for (less, more) in [(small, middle), (middle, whole)] {
            let (a, b) = (less.work(&questions), more.work(&questions));
            assert!(a.0 < b.0 && a.1 < b.1, "{a:?} {b:?}");
        }
        let one = Duration::from_secs(1);
        let second = Time { share: one, most: one };
        // A machine that needs `each` for a token of the smallest, in a time of 1 s.
        let run = |set: &mut Option<Asked>, each: f64| {
            let mut asked = Vec::new();
            let mut measure = |of: &Extent, until: Instant| {
                asked.push(*of);
                let takes = Duration::from_secs_f64(each * f64::from(of.work(&questions).1));
                let left = until.saturating_duration_since(Instant::now());
                std::thread::sleep(takes.min(left));
                if takes > left { Err(End::Late(Speed::default())) } else { Ok(Speed::default()) }
            };
            let found = within(set, second, 65_536, &mut measure).unwrap();
            (matches!(found, Within::Speed(_)), asked)
        };
        // Fast: all of it. Slower: up to the middle one, as the whole would not end in time.
        let mut set = None;
        assert_eq!(run(&mut set, 1e-6), (true, vec![small, middle, whole]));
        assert_eq!(set.map(|set| set.extent), Some(whole));
        let mut set = None;
        assert_eq!(run(&mut set, 0.5e-3), (true, vec![small, middle]));
        assert_eq!(set.map(|set| set.extent), Some(middle));
        // What it took is the time of both.
        let first = set;
        let least = 0.5e-3 * f64::from(small.work(&questions).1 + middle.work(&questions).1);
        assert!(first.unwrap().took.as_secs_f64() >= least, "{first:?}");
        // The model it is compared with is asked the same, also where it could do more.
        assert_eq!(run(&mut set, 1e-6), (true, vec![small, middle]));
        assert_eq!(set, first, "the first one's, with its time");
        // One that does not end the same in its time is too slow, and so is one that does not
        // end the smallest; it counts by its answers where it gave enough of them.
        assert_eq!(run(&mut set, 2.5e-3), (false, vec![small, middle]));
        let of = |answers: usize, rate: f64| Speed {
            decode: (0..answers).map(|text| (text, rate)).collect(),
            ..Speed::default()
        };
        for (first, partly, counts) in
            [(4, ENOUGH, Some(40.0)), (4, ENOUGH - 1, Some(39.0)), (2, ENOUGH - 1, None)]
        {
            let mut measure = |asked: &Extent, _| match *asked == small {
                true => Ok(of(first, 39.0)),
                false => Err(End::Late(of(partly, 40.0))),
            };
            let found = within(&mut set.clone(), second, 65_536, &mut measure).unwrap();
            let rate = match found {
                Within::Speed(speed) => Some(speed.rate().round()),
                _ => None,
            };
            assert_eq!(rate, counts, "{first} answers, then {partly}");
        }
        let mut set = None;
        assert_eq!(run(&mut set, 12e-3), (false, vec![small]));
        assert_eq!(set, None);
        // The least may take longer than the share, in which nothing more is asked then.
        let mut asked = Vec::new();
        let mut measure = |of: &Extent, until: Instant| {
            asked.push((*of, until > Instant::now() + Duration::from_millis(100)));
            std::thread::sleep(Duration::from_millis(30));
            Ok(Speed::default())
        };
        let time = Time { share: Duration::from_millis(20), most: one };
        assert!(matches!(within(&mut None, time, 65_536, &mut measure), Ok(Within::Speed(_))));
        assert_eq!(asked, [(small, true)]);
        // A short context: only what its requests hold, and nothing where that is not the least.
        let mut asked = Vec::new();
        let mut measure = |of: &Extent, _| {
            asked.push(*of);
            Ok(Speed::default())
        };
        let mut held = |context| within(&mut None, second, context, &mut measure);
        assert!(matches!(held(4096), Ok(Within::Speed(_))));
        assert!(matches!(held(512), Ok(Within::TooSlow(_))));
        assert_eq!(asked, [small, middle]);
    }

    #[test]
    fn a_drafter_pays_when_its_answers_are_surely_faster_and_its_prompts_not_surely_slower() {
        let of = |decode: &[f64], prompt: &[f64]| Speed {
            decode: decode.iter().copied().enumerate().collect(),
            prompt: prompt.to_vec(),
            short: vec![(0, 1.0), (1, 1.1), (2, 0.9)],
        };
        let plain = of(&[30.0, 32.0, 35.0, 31.0, 33.0, 30.0], &[1000.0, 1010.0, 990.0]);
        // A tenth faster on every text, prompts as fast.
        let fast = of(&[33.0, 35.2, 38.5, 34.1, 36.3, 33.0], &[995.0, 1005.0, 1000.0]);
        let (pays, said) = pays_against(&fast, &plain);
        assert!(pays, "{said}");
        assert!(said.starts_with("answers +10.0 %"), "{said}");
        // Faster on some, slower on others: not surely faster.
        let mixed = of(&[36.0, 28.0, 38.5, 29.0, 36.3, 28.0], &[1000.0, 1000.0, 1000.0]);
        assert!(!pays_against(&mixed, &plain).0);
        // Faster answers, surely slower prompts: by a tenth, more than a drafter may cost.
        let slow = of(&[33.0, 35.2, 38.5, 34.1, 36.3, 33.0], &[900.0, 905.0, 895.0]);
        let (pays, said) = pays_against(&slow, &plain);
        assert!(!pays && said.contains("a sure cost of 10.0 %, beyond"), "{said}");
        // Faster answers, surely slower short answers.
        let late = Speed { short: vec![(0, 0.7), (1, 0.75), (2, 0.65)], ..fast.clone() };
        let (pays, said) = pays_against(&late, &plain);
        assert!(!pays && said.contains("short answers -29"), "{said}");
        // Too few answers say nothing.
        assert!(!pays_against(&of(&[40.0], &[]), &plain).0);
        assert_eq!(t95(8), 1.895);
    }

    /// The edges of what a drafter may cost ([`COST`], [`GAIN_PER_COST`]): prompts or short
    /// answers surely slower by at most 5 %, where the answers are faster by at least four times
    /// that. The measurements are without spread, so that "surely" is the mean itself.
    #[test]
    fn a_drafter_may_cost_prompts_a_little_where_its_answers_gain_much_more() {
        let plain = Speed {
            decode: (0..6).map(|at| (at, 30.0 + at as f64)).collect(),
            prompt: vec![1000.0; 3],
            short: vec![(0, 1.0), (1, 1.1), (2, 0.9)],
        };
        let with = |gain: f64, prompt: f64, short: f64| Speed {
            decode: plain.decode.iter().map(|(at, rate)| (*at, rate * gain)).collect(),
            prompt: vec![1000.0 * prompt; 3],
            short: plain.short.iter().map(|(at, rate)| (*at, rate * short)).collect(),
        };
        let pays = |gain, prompt, short| pays_against(&with(gain, prompt, short), &plain);
        // Answers 30 % faster: prompts up to 5 % slower.
        let (yes, said) = pays(1.30, 0.951, 1.0);
        assert!(yes && said.contains("a sure cost of 4.9 %, within"), "{said}");
        let (no, said) = pays(1.30, 0.949, 1.0);
        assert!(!no && said.contains("a sure cost of 5.1 %, beyond"), "{said}");
        // Answers 10 % faster: up to 2.5 %, a fourth of it.
        assert!(pays(1.10, 0.976, 1.0).0);
        assert!(!pays(1.10, 0.974, 1.0).0);
        // Short answers the same.
        assert!(pays(1.30, 1.0, 0.97).0);
        assert!(!pays(1.10, 1.0, 0.97).0);
        assert!(!pays(1.30, 1.0, 0.94).0);
        // The larger of the two costs counts.
        assert!(!pays(1.10, 0.99, 0.97).0);
        // No cost: any sure gain.
        let (yes, said) = pays(1.01, 1.0, 1.0);
        assert!(yes && !said.contains("sure cost"), "{said}");
        // Answers no faster: no cost is paid for nothing.
        assert!(!pays(1.0, 0.99, 1.0).0);
        assert_eq!(t95(100), 1.645);
    }

    /// The variables of the measurement's prompt that thinks or not.
    fn variables_of(format: &ChatFormat, thinking: bool) -> Vec<(String, Json)> {
        match prompt(Some(format), "What is 2 + 2?", thinking) {
            Prompt::Chat { variables, .. } => variables,
            other => panic!("{other:?}"),
        }
    }

    /// A tester's preset with `reasoning-effort = high` (2026-12-09): the drafter's measurement
    /// failed on every load, "Jinja: enable_thinking=false with reasoning_effort=high". Its
    /// prompts that do not think take the level of the start out as a client's request does;
    /// those that think, and a template that reads no level, leave it alone.
    #[test]
    fn a_measured_prompt_without_thinking_takes_the_level_of_the_start_out() {
        let thinking = ares_api::ThinkingFormat {
            start: "<think>".into(),
            end: "</think>".into(),
            prompt_on: "<think>".into(),
            prompt_off: "<think></think>".into(),
            on_by_default: true,
            effort: true,
            refused_efforts: Vec::new(),
            channels: None,
        };
        let format =
            ChatFormat { thinking: Some(thinking.clone()), tools: None, system_first: true };
        let off = variables_of(&format, false);
        assert!(off.contains(&("enable_thinking".to_owned(), Json::Bool(false))), "{off:?}");
        assert!(off.contains(&("reasoning_effort".to_owned(), Json::Null)), "{off:?}");
        let on = variables_of(&format, true);
        assert_eq!(on, [("enable_thinking".to_owned(), Json::Bool(true))]);
        let deaf = ares_api::ThinkingFormat { effort: false, ..thinking };
        let format = ChatFormat { thinking: Some(deaf), ..format };
        assert_eq!(
            variables_of(&format, false),
            [("enable_thinking".to_owned(), Json::Bool(false))]
        );
        let plain = ChatFormat { thinking: None, ..format };
        assert_eq!(
            variables_of(&plain, false),
            [("enable_thinking".to_owned(), Json::Bool(false))]
        );
        assert!(matches!(prompt(None, "Hi", false), Prompt::Text(text) if text == "Hi"));
    }

    /// Qwen4's template (`ARES_TEST_QWEN4_35B`, the first part of Qwen4-35B-A3B; passes
    /// without it) renders both prompts of the measurement over a start with a level of
    /// effort, as `--reasoning-effort high` leaves it in the chat variables.
    #[test]
    fn qwen4_renders_the_measured_prompts_over_a_start_with_a_level() {
        let Some(path) = std::env::var_os("ARES_TEST_QWEN4_35B") else {
            eprintln!("skipped: set ARES_TEST_QWEN4_35B to the model file of Qwen4-35B-A3B");
            return;
        };
        let tokenizer =
            ares_tokenizer::Tokenizer::from_gguf(&ares_gguf::Gguf::open(path).unwrap()).unwrap();
        let mut start = ares_tokenizer::ChatOptions::default();
        start.variables.push(("reasoning_effort".into(), Json::String("high".into())));
        let format = ares_model::chat::chat_format(&tokenizer, &start);
        assert!(format.thinking.as_ref().is_some_and(|thinking| thinking.effort));
        let question = [ares_tokenizer::Message::new("user", "What is 2 + 2?")];
        for thinking in [false, true] {
            let options =
                ares_model::chat::with_variables(&start, &variables_of(&format, thinking));
            let text = tokenizer.render_chat(&question, &[], &options);
            let text = text.unwrap_or_else(|e| panic!("thinking {thinking}: {e}"));
            assert_eq!(text.ends_with("<think></think>"), !thinking, "{text}");
        }
    }
}
