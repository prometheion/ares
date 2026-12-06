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
    Engine, Event, EventSink, GenerateRequest, Json, Message, Prompt, RequestId, Role, Sampling,
};
use ares_model::drafters::Kind;
use ares_runtime::DrafterKind;

use super::{LoadError, Loaded};
use crate::plan::{DEFAULT_PARALLEL, LoadOptions};

/// The drafts of a window while they are counted.
const DRAFTS: usize = 3;

/// The questions the model answers, German and English, prose and code, each behind a line `---`. The
/// answers to the second half are thought about first.
const TEXTS: &str = include_str!("acceptance/texts.txt");

/// The tokens of an answer.
const TOKENS: u32 = 192;

/// The answers that are written at once: both models have rows for the windows of two.
const AT_ONCE: usize = 2;

/// The chains that are enough, and the time that is.
const CHAINS: u64 = 500;
const LIMIT: Duration = Duration::from_secs(45);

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
/// as make enough chains in the time there is. `None` when `stop` was set before it was done.
pub(super) fn measure(
    loaded: &Loaded,
    kind: Kind,
    options: &LoadOptions,
    texts: Option<usize>,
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
    let found = written(loaded, drafter, texts, at_once, stop);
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
        if next.is_empty() || !answers(loaded, &questions, next.clone(), stop)? {
            break;
        }
        measured.texts = next.end;
        let now = counted()?;
        for at in 0..DRAFTS {
            measured.tested[at] = now.0[at] - before.0[at];
            measured.accepted[at] = now.1[at] - before.1[at];
        }
        let enough = measured.tested[0] >= CHAINS || begun.elapsed() >= LIMIT;
        if texts.is_none() && enough {
            break;
        }
    }
    Ok((!stop.load(Ordering::Acquire)).then_some(measured))
}

/// Has the model answer `questions[which]`, all at once; `false` when `stop` ended them.
fn answers(
    loaded: &Loaded,
    questions: &[&str],
    which: std::ops::Range<usize>,
    stop: &AtomicBool,
) -> Result<bool, LoadError> {
    let runtime = &loaded.runtime;
    let (done, wait) = mpsc::channel();
    let ids: Vec<RequestId> = which.clone().map(|at| RequestId(at as u64 + 1)).collect();
    for (at, id) in which.zip(&ids) {
        let question = questions[at];
        let prompt = match runtime.chat_format(loaded.name()) {
            Some(_) => Prompt::Chat {
                messages: vec![Message::new(Role::User, question)],
                tools: Vec::new(),
                variables: vec![(
                    "enable_thinking".to_owned(),
                    Json::Bool(at >= questions.len() / 2),
                )],
                continue_final: false,
            },
            None => Prompt::Text(question.to_owned()),
        };
        let request = GenerateRequest {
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
            Err(_) if runtime.failure().is_some() => {
                return Err(LoadError::Start(runtime.failure().unwrap_or_default()));
            }
            Err(_) => {}
        }
    }
    Ok(!stop.load(Ordering::Acquire))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
