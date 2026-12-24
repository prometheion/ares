//! What the engine reports while a request runs.

use serde::{Deserialize, Serialize};

use crate::EngineError;

/// One step of a request's life, as seen by the front end.
///
/// A request produces any number of [`Event::Progress`], [`Event::Generated`],
/// [`Event::Text`] and [`Event::Logprobs`] events followed by exactly one terminal event,
/// [`Event::Done`] or [`Event::Error`]. Nothing follows the terminal event.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// How far the prompt has got: when the request starts, and after every
    /// step that ran rows of its prompt, up to the step that ends it, whose
    /// progress comes before its text. Never after the first text.
    Progress(Progress),
    /// How many tokens the reply has so far: after every step that took some,
    /// before the step's text.
    Generated(u32),
    /// A piece of output text.
    ///
    /// It is valid UTF-8 by construction (a `String`) and must never split a
    /// character: the engine holds back the bytes of a character that a token
    /// boundary cut in half until the rest arrives. The front end forwards
    /// pieces as they are, so a split character would reach the client as
    /// two broken halves.
    Text(String),
    /// The probabilities of the tokens whose text has been sent with the
    /// [`Event::Text`] events so far (and not reported before), for a request
    /// that asked for them. A token's probability is reported once the text
    /// of the token has gone out whole.
    Logprobs(Vec<TokenProbs>),
    /// Generation ended.
    Done { finish: FinishReason, usage: Usage },
    /// The request failed. Text sent before this stays valid but incomplete.
    Error(EngineError),
}

impl Event {
    /// Whether this event ends the request.
    pub fn is_terminal(&self) -> bool {
        !matches!(
            self,
            Event::Text(_) | Event::Logprobs(_) | Event::Progress(_) | Event::Generated(_)
        )
    }
}

/// How far the prompt of a request has got ([`Event::Progress`]), in the
/// terms of llama.cpp's `prompt_progress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// All tokens of the prompt.
    pub total: u32,
    /// The tokens the prompt cache gave when the request started
    /// ([`Usage::cached_prompt_tokens`]).
    pub cached: u32,
    /// The tokens done, the cached ones included: from `cached` when the
    /// request starts to `total` when its prompt is read, rising with every
    /// report. What is left is counted in the rows the engine still runs for
    /// the prompt, the rows that rebuild the state from a checkpoint
    /// included, spread over the tokens the cache did not give; a step that
    /// runs its rows layer by layer (a pass) counts them by the share of its
    /// work done.
    pub processed: u32,
    /// Since the request started in the engine: its wait in line is not in it.
    pub elapsed: std::time::Duration,
    /// The rows of the cached tokens that run again to rebuild the recurrent
    /// state, as the request started; `None` when none do.
    pub replay: Option<Replay>,
}

/// The cached tokens of a prompt whose rows run again when it starts: no
/// checkpoint of the recurrent state lies nearer to their end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replay {
    pub rows: u32,
    /// The tokens before the first of them: where the checkpoint the prompt
    /// resumes from lies, 0 without one.
    pub from: u32,
    /// Why there is none nearer.
    pub why: LostState,
    /// The checkpoints the prompt cache has places for now.
    pub places: u32,
}

/// What became of a checkpoint that a prompt would have resumed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LostState {
    /// None was taken there, or it is long gone.
    NeverTaken,
    /// It was due, and every place held one worth more, or the memory of a
    /// place was not to be had.
    NoPlace,
    /// A newer one took its place.
    NewerTaken,
    /// The memory went to the tier of experts, to running requests or back to
    /// the machine.
    MemoryTaken,
}

impl std::fmt::Display for LostState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NeverTaken => "none was taken nearer",
            Self::NoPlace => "there was no place for a nearer one",
            Self::NewerTaken => "a newer one took the place of the nearer",
            Self::MemoryTaken => {
                "the memory of the nearer went to the tier of experts, running requests or the \
                 machine"
            }
        })
    }
}

/// The positions of a draft that [`Drafts::by_source`] tells apart; later ones count as the last.
pub const DRAFT_POSITIONS: usize = 16;

/// Where drafts come from: the n-gram drafter (0), an MTP block (1), a DFlash drafter (2).
pub const DRAFT_SOURCES: usize = 3;

/// The drafts of one request ([`Usage::drafts`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drafts {
    /// Draft tokens the request's windows carried to be verified.
    pub proposed: u32,
    /// Those the model's picks confirmed.
    pub accepted: u32,
    /// The windows that carried drafts: the steps that verified some.
    pub windows: u32,
    /// The same by where the drafts came from and their position in the draft; `None` until a
    /// window carried drafts.
    #[serde(default)]
    pub by_source: Option<Box<[SourceDrafts; DRAFT_SOURCES]>>,
}

/// The drafts of one request that one source made, by their position in the draft
/// ([`Drafts::by_source`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDrafts {
    /// The windows that carried drafts of this source.
    pub windows: u32,
    /// Drafts put to the test at each position: a draft is tested when every draft before it in
    /// its window was accepted, so a draft after the first rejected one does not count.
    pub tested: [u32; DRAFT_POSITIONS],
    /// Those of them the model's picks confirmed.
    pub accepted: [u32; DRAFT_POSITIONS],
}

impl Drafts {
    /// Counts one window of `source` ([`DRAFT_SOURCES`]) that carried drafts: `tested` of them
    /// were put to the test, the first `accepted` of those were confirmed.
    pub fn count_window(&mut self, source: usize, tested: usize, accepted: usize) {
        let by_source = self.by_source.get_or_insert_with(Default::default);
        let counts = &mut by_source[source.min(DRAFT_SOURCES - 1)];
        counts.windows += 1;
        for place in 0..tested {
            let at = place.min(DRAFT_POSITIONS - 1);
            counts.tested[at] += 1;
            counts.accepted[at] += u32::from(place < accepted);
        }
    }
}

/// The probability of a generated token and of the alternatives it had.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenProbs {
    pub token: u32,
    /// The bytes the token prints: part of a character where a character
    /// spans tokens.
    pub bytes: Vec<u8>,
    /// The natural logarithm of its probability.
    pub logprob: f32,
    /// The most probable tokens, most probable first, with the same measure.
    pub alternatives: Vec<Alternative>,
}

/// A token that could have been generated instead.
#[derive(Debug, Clone, PartialEq)]
pub struct Alternative {
    pub token: u32,
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FinishReason {
    /// The model emitted an end-of-generation token.
    Stop,
    /// A stop string of the request matched: its place in
    /// [`GenerateRequest::stop`](crate::GenerateRequest::stop).
    StopString(u32),
    /// `max_tokens` or the end of the context was reached.
    Length,
    /// [`Engine::cancel`](crate::Engine::cancel) took effect, or the engine
    /// is shutting down. A front end whose client is still connected treats
    /// this as a failure: the text is incomplete for a reason the client did
    /// not choose.
    Cancelled,
}

/// What a finished request took: its tokens, and how long it waited.
///
/// Two usages are equal when their counts of tokens are: the wait in line and
/// the time of the prompt are measurements of the moment, which two runs of
/// the same request never share, and the replayed rows and the drafts depend
/// on what else ran and on the drafts that were allowed; they are left out of
/// the comparison.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    /// All tokens of the prompt, including the cached ones.
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// The part of the prompt that was served from the engine's cache instead
    /// of being computed.
    pub cached_prompt_tokens: u32,
    /// A hash of the token ids of the reply (FNV-1a over their four bytes
    /// each, little end first), so that two replies can be compared without
    /// keeping their tokens: the text with drafts is the text without, or it
    /// is not.
    pub output_hash: u64,
    /// The tokens of the reply the model generated while it thought: from
    /// the start of its thinking to the tag that closes it, the tag included
    /// (a call of a tool that ends the thinking is not part of it). `None`
    /// from an engine that does not count them, or for a model that does not
    /// think.
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
    /// How long the request waited in the engine's line before it first
    /// started; `None` from an engine that does not say, or for a request
    /// that ended before it started.
    #[serde(default)]
    pub queued: Option<std::time::Duration>,
    /// The rows of the cached part of the prompt that were run again to
    /// rebuild the recurrent state from a checkpoint before it (part of
    /// `cached_prompt_tokens`: their cells came from the cache).
    #[serde(default)]
    pub replayed_prompt_tokens: u32,
    /// From the request's start in the engine (after its wait in line) to
    /// the step that ended its prompt and gave its first token; `None` from
    /// an engine that does not say, or for a request that ended before.
    #[serde(default)]
    pub prompt_time: Option<std::time::Duration>,
    /// The request's own drafts; `None` from an engine that does not count
    /// them per request.
    #[serde(default)]
    pub drafts: Option<Drafts>,
    /// How the experts of the steps the request ran in were found
    /// ([`ExpertCounts`](crate::ExpertCounts)); `None` from an engine whose model does not
    /// stream its experts. Boxed: the usage travels in every reply's last event, which most
    /// models leave without it.
    #[serde(default)]
    pub experts: Option<Box<crate::ExpertCounts>>,
    /// The most context this request could hold, prompt and reply together: the model's own,
    /// the pool's and `--max-request-context`, whichever is smallest. 0 from an engine that
    /// does not say.
    #[serde(default)]
    pub context_limit: u32,
    /// `context_limit` less the tokens the request held when it ended; 0 for a reply that
    /// ended at the limit.
    #[serde(default)]
    pub context_remaining: u32,
}

impl PartialEq for Usage {
    fn eq(&self, other: &Self) -> bool {
        let counts = |u: &Usage| {
            (u.prompt_tokens, u.completion_tokens, u.cached_prompt_tokens, u.output_hash)
        };
        counts(self) == counts(other) && self.reasoning_tokens == other.reasoning_tokens
    }
}

impl Eq for Usage {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_counts_its_tested_drafts_by_source_and_position() {
        let mut drafts = Drafts::default();
        assert!(drafts.by_source.is_none());
        // Four drafts made, the first two accepted, the third rejected: three were tested.
        drafts.count_window(1, 3, 2);
        // Nothing accepted: only the first was tested.
        drafts.count_window(1, 1, 0);
        drafts.count_window(0, 2, 2);
        let by_source = drafts.by_source.as_ref().unwrap();
        assert_eq!(by_source[1].windows, 2);
        assert_eq!(by_source[1].tested[..4], [2, 1, 1, 0]);
        assert_eq!(by_source[1].accepted[..4], [1, 1, 0, 0]);
        assert_eq!(by_source[0].windows, 1);
        assert_eq!(by_source[0].tested[..3], [1, 1, 0]);
        assert_eq!(by_source[0].accepted[..3], [1, 1, 0]);
        assert_eq!(by_source[2], SourceDrafts::default());
        // Positions past the last place count at the last.
        drafts.count_window(2, DRAFT_POSITIONS + 3, DRAFT_POSITIONS + 3);
        let last = drafts.by_source.as_ref().unwrap()[2];
        assert_eq!(last.tested[DRAFT_POSITIONS - 1], 4);
        assert_eq!(last.accepted[DRAFT_POSITIONS - 1], 4);
    }

    #[test]
    fn only_text_and_probabilities_are_non_terminal() {
        assert!(!Event::Text("a".into()).is_terminal());
        assert!(!Event::Logprobs(Vec::new()).is_terminal());
        let progress = Progress {
            total: 8,
            cached: 2,
            processed: 2,
            elapsed: std::time::Duration::ZERO,
            replay: None,
        };
        assert!(!Event::Progress(progress).is_terminal());
        assert!(!Event::Generated(3).is_terminal());
        assert!(Event::Done { finish: FinishReason::Stop, usage: Usage::default() }.is_terminal());
        assert!(Event::Error(EngineError::Overloaded).is_terminal());
    }
}
