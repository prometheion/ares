//! What keeps a reply's thinking within bounds, and a reply out of a loop.
//!
//! [`Guard`] is a [`TokenFilter`] around the request's own rule (a grammar, or
//! none). It follows the reply token by token, as text: where the thinking
//! opens and closes (the tags the model's template declares, followed by the
//! [`Tracker`] that also counts the thinking's tokens for the reply's usage),
//! how many tokens it has taken, and whether the last tokens go round in a
//! cycle.
//!
//! - **The budget** (llama.cpp's `reasoning_budget_tokens`): once the thinking
//!   has taken that many tokens, the next rows may each pick one token only,
//!   the tokens of the budget's message and of the end of the thinking, which
//!   the model would otherwise not write there; then the answer follows. As in
//!   llama.cpp the end waits for a character the budget cut in two, and the
//!   tokens of the closing tag are not counted.
//! - **A loop in the thinking**: the last [`LOOP_TOKENS`] tokens of the
//!   thinking are a cycle of at most [`LOOP_PERIOD`] tokens repeated (at least
//!   eight times): the thinking is ended the same way.
//! - **A loop in the answer**: one token [`RUN_TOKENS`] times in a row
//!   (Strata's guard against a model that writes one token for ever); the
//!   reply ends there as a limit ends it ([`TokenFilter::cut`]). A cycle of
//!   several tokens is not cut in the answer: a matrix of zeros is one.
//! - **Passages that come again** (opt-in, off by default): a cycle longer
//!   than [`LOOP_PERIOD`], or one that changes a little each time round, is not
//!   one the first check sees. Every [`PASSAGE_EVERY`] tokens of thinking, once
//!   it is [`PASSAGE_WINDOW`] tokens long, the guard counts how much of its last
//!   [`PASSAGE_WINDOW`] tokens lies inside passages of [`PASSAGE_TOKENS`] tokens
//!   that stand [`PASSAGE_SEEN`] times or more in the thinking (the last
//!   [`PASSAGE_HISTORY`] tokens of it); when that share reaches the
//!   request's threshold the thinking is ended the same way. The idea is
//!   Strata's opt-in check of #728 there, which counts passages of 12 words;
//!   here a passage is a run of tokens, so that the check does not depend on
//!   how text is cut into words. It can take repeated useful text (code, a
//!   table) for a loop, which is why it is not on unless asked for.
//!
//! The thresholds are the request's (`Sampling::loop_limits`): the three
//! constants are the values for a request that names none.
//!
//! A forced row has a mask of one token, so its pick is that token whatever
//! the sampler draws; a draft that is not that token is cut from the window,
//! and the rows before the forcing are free (a model's drafts go on there).

use std::collections::HashMap;
use std::sync::Arc;

use ares_api::LoopLimits;
#[cfg(doc)]
use ares_api::{LOOP_PERIOD, LOOP_TOKENS, RUN_TOKENS};
use ares_sampler::TokenMask;

use crate::sampling::TokenFilter;
use crate::watch::{Place, Thinking, Tracker};

/// The tokens of a passage that the guard against passages that come again
/// counts.
pub const PASSAGE_TOKENS: usize = 16;
/// The times a passage stands in the thinking for the guard to count it.
pub const PASSAGE_SEEN: u32 = 3;
/// The last tokens of the thinking whose share inside such passages is judged,
/// and the length of thinking from which it is.
pub const PASSAGE_WINDOW: usize = 1024;
/// The tokens of thinking between two looks.
pub const PASSAGE_EVERY: usize = 256;
/// How far back the thinking's passages are counted: it bounds what a look
/// costs (a hash for each of this many tokens).
pub const PASSAGE_HISTORY: usize = 16384;

/// What the guard does about the thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The thinking opens and ends where the text says ([`Tracker`]).
    Following,
    /// The thinking is to end, after the character that is cut in two.
    Waiting,
    /// Token `at` of the forced end is next.
    Forcing { at: usize },
    /// The thinking is over, or the reply has none.
    After,
}

/// What the guard knows after a number of tokens of the reply.
#[derive(Debug, Clone)]
struct State {
    phase: Phase,
    /// Where the thinking is, for a model that thinks.
    thinking: Option<Tracker>,
    /// The bytes of a character that is not whole yet.
    pending: Vec<u8>,
    /// The last tokens, the newest last, and for each period `p` how many
    /// tokens in a row equal the one `p` before them (index `p - 1`).
    recent: Vec<u32>,
    runs: Vec<u32>,
    /// The tokens taken into this state, which are the first of the guard's log
    /// when it keeps one.
    index: usize,
    /// The reply is to end here.
    cut: bool,
}

/// The bytes a token writes (`Model::piece`).
pub(crate) type Pieces = Arc<dyn Fn(u32, &mut Vec<u8>) + Send + Sync>;

/// See the module documentation.
pub(crate) struct Guard {
    pieces: Pieces,
    inner: Option<Box<dyn TokenFilter>>,
    /// The model's thinking, if it thinks.
    tags: Option<Thinking>,
    budget: Option<u32>,
    limits: LoopLimits,
    /// The tokens that end the thinking: the budget's message, then the end
    /// of the thinking as the template writes it.
    forced: Vec<u32>,
    /// The state after the first `read` tokens of the reply.
    state: State,
    read: usize,
    piece: Vec<u8>,
    /// The reply's tokens, as far as a state has taken them (the committed
    /// ones, and after them the drafts a state is run over), for the look at
    /// passages that come again; empty when none is asked for.
    log: Vec<u32>,
}

impl Guard {
    /// A guard for a reply whose tokens write `pieces` and whose thinking
    /// `tags` describe (none for a model that does not think), with a budget
    /// of `budget` tokens of thinking; `forced` are the tokens that end the
    /// thinking, and `limits` what counts as a loop. `inner` is the request's
    /// own rule.
    pub fn new(
        pieces: Pieces,
        inner: Option<Box<dyn TokenFilter>>,
        tags: Option<Thinking>,
        budget: Option<u32>,
        limits: LoopLimits,
        forced: Vec<u32>,
    ) -> Self {
        let state = start(tags.as_ref(), budget, &limits);
        Self {
            pieces,
            inner,
            tags,
            budget,
            limits,
            forced,
            state,
            read: 0,
            piece: Vec::new(),
            log: Vec::new(),
        }
    }

    /// Whether the thinking, `used` tokens long and ending with the token the
    /// state `index` has just taken, is ended by its passages that come again.
    fn repeats(&self, used: u32, index: usize) -> bool {
        let used = used as usize;
        if self.limits.passage_share <= 0.0
            || used < PASSAGE_WINDOW
            || !used.is_multiple_of(PASSAGE_EVERY)
        {
            return false;
        }
        let thinking = &self.log[index.saturating_sub(used.min(PASSAGE_HISTORY))..index];
        repeated_share(thinking) >= self.limits.passage_share
    }

    /// The state after all of `reply`, kept for the next call.
    fn at(&mut self, reply: &[u32]) -> State {
        if reply.len() < self.read {
            // The reply does not shrink; start again if it did.
            self.state = start(self.tags.as_ref(), self.budget, &self.limits);
            self.read = 0;
        }
        let mut state = std::mem::replace(&mut self.state, start(None, None, &self.limits));
        for &token in &reply[self.read..] {
            self.advance(&mut state, token);
        }
        self.read = reply.len();
        self.state = state.clone();
        state
    }

    /// The state after `state` and `tokens`, without keeping it.
    fn after(&mut self, mut state: State, tokens: &[u32]) -> State {
        for &token in tokens {
            self.advance(&mut state, token);
        }
        state
    }

    /// Takes one token of the reply into `state`.
    fn advance(&mut self, state: &mut State, token: u32) {
        if state.cut {
            return;
        }
        self.piece.clear();
        (self.pieces)(token, &mut self.piece);
        if self.limits.passage_share > 0.0 {
            // Whatever a draft left after the last token that was taken goes.
            self.log.truncate(state.index);
            self.log.push(token);
        }
        state.index += 1;
        // The loop: for every period, the tokens in a row that repeat.
        let width = state.runs.len();
        for p in 1..=width {
            let same = state.recent.len() >= p && state.recent[state.recent.len() - p] == token;
            state.runs[p - 1] = if same { state.runs[p - 1] + 1 } else { 0 };
        }
        if state.recent.len() == width {
            state.recent.remove(0);
        }
        state.recent.push(token);
        // Whether the text ends with a whole character.
        state.pending.extend_from_slice(&self.piece);
        let whole = match std::str::from_utf8(&state.pending) {
            Ok(_) => true,
            Err(error) => error.error_len().is_some(),
        };
        if whole {
            state.pending.clear();
        }
        let (Some(tags), Some(thinking)) = (&self.tags, &mut state.thinking) else {
            state.cut = self.run_ends(state);
            return;
        };
        let was = thinking.place();
        thinking.token(tags, &self.piece);
        let (place, used) = (thinking.place(), thinking.used());
        let ended = matches!(place, Place::Done(_));
        match state.phase {
            Phase::Following if ended => state.phase = Phase::After,
            Phase::Following if was == Place::Before => {
                if matches!(place, Place::Inside { .. }) {
                    // The model opened its thinking with this token.
                    state.runs.fill(0);
                    if self.budget == Some(0) {
                        state.phase = Phase::Forcing { at: 0 };
                    }
                }
            }
            Phase::Following => {
                let used = used.unwrap_or(0);
                let spent = self.budget.is_some_and(|budget| used >= budget);
                let tokens = self.limits.thinking_tokens as usize;
                let looped = tokens != 0
                    && used as usize >= tokens
                    && (1..=state.runs.len()).any(|p| state.runs[p - 1] as usize + p >= tokens);
                if spent || looped || self.repeats(used, state.index) {
                    state.phase = if whole { Phase::Forcing { at: 0 } } else { Phase::Waiting };
                }
            }
            Phase::Waiting => {
                state.phase = match (ended, whole) {
                    (true, _) => Phase::After,
                    (false, true) => Phase::Forcing { at: 0 },
                    (false, false) => Phase::Waiting,
                };
            }
            Phase::Forcing { at } => {
                state.phase = if at + 1 >= self.forced.len() {
                    state.runs.fill(0);
                    Phase::After
                } else {
                    Phase::Forcing { at: at + 1 }
                };
            }
            Phase::After => state.cut = self.run_ends(state),
        }
        if self.forced.is_empty() && matches!(state.phase, Phase::Forcing { .. } | Phase::Waiting) {
            state.phase = Phase::After;
        }
    }

    /// Whether the token `state` has just taken is the last of a run that ends
    /// the reply.
    fn run_ends(&self, state: &State) -> bool {
        let run = self.limits.run_tokens as usize;
        run != 0 && state.runs[0] as usize + 1 >= run
    }

    /// The token a row after `state` must pick, if one is forced.
    fn forced(&self, state: &State) -> Option<u32> {
        match state.phase {
            Phase::Forcing { at } => self.forced.get(at).copied(),
            _ => None,
        }
    }
}

/// How many cycles of the last tokens are followed: one for each period up to
/// the longest of the thinking's loop, or one alone (the run of a token in an
/// answer) when the thinking's loop is not looked for.
fn run_width(limits: &LoopLimits) -> usize {
    if limits.thinking_tokens == 0 { 1 } else { limits.thinking_period as usize }
}

/// The state before the first token of a reply whose thinking `tags`
/// describe, with a budget of `budget` tokens of thinking.
fn start(tags: Option<&Thinking>, budget: Option<u32>, limits: &LoopLimits) -> State {
    let thinking = tags.map(Tracker::new);
    let phase = match &thinking {
        Some(t) if budget == Some(0) && matches!(t.place(), Place::Inside { .. }) => {
            Phase::Forcing { at: 0 }
        }
        Some(_) => Phase::Following,
        None => Phase::After,
    };
    State {
        phase,
        thinking,
        pending: Vec::new(),
        recent: Vec::new(),
        runs: vec![0; run_width(limits)],
        index: 0,
        cut: false,
    }
}

/// How much of `tokens`' last [`PASSAGE_WINDOW`] lies inside passages of
/// [`PASSAGE_TOKENS`] tokens that stand [`PASSAGE_SEEN`] times or more in
/// `tokens` (overlapping ones too: a run of one token is such a passage),
/// from 0 to 1; 0 for tokens shorter than the window.
pub(crate) fn repeated_share(tokens: &[u32]) -> f32 {
    if tokens.len() < PASSAGE_WINDOW {
        return 0.0;
    }
    // A hash of every passage, rolling: the tokens are mixed first, so that
    // small token numbers do not give hashes that collide in their sums.
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |token: u32| (u64::from(token) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let top = (0..PASSAGE_TOKENS - 1).fold(1u64, |power, _| power.wrapping_mul(BASE));
    let mut hashes = Vec::with_capacity(tokens.len() - PASSAGE_TOKENS + 1);
    let mut hash = 0u64;
    for (at, &token) in tokens.iter().enumerate() {
        if at >= PASSAGE_TOKENS {
            hash = hash.wrapping_sub(mix(tokens[at - PASSAGE_TOKENS]).wrapping_mul(top));
        }
        hash = hash.wrapping_mul(BASE).wrapping_add(mix(token));
        if at + 1 >= PASSAGE_TOKENS {
            hashes.push(hash);
        }
    }
    let mut seen: HashMap<u64, u32> = HashMap::with_capacity(hashes.len());
    for &hash in &hashes {
        *seen.entry(hash).or_default() += 1;
    }
    // The passages that start in the window, and the tokens they cover.
    let from = tokens.len() - PASSAGE_WINDOW;
    let mut covered = 0;
    let mut until = from;
    for (at, hash) in hashes.iter().enumerate().skip(from) {
        if seen[hash] >= PASSAGE_SEEN {
            // Tokens of this passage not covered by the one before.
            let end = at + PASSAGE_TOKENS;
            covered += end - until.max(at);
            until = end;
        }
    }
    covered as f32 / PASSAGE_WINDOW as f32
}

impl TokenFilter for Guard {
    fn end_thinking(&mut self) -> bool {
        let inside =
            matches!(self.state.thinking.as_ref().map(Tracker::place), Some(Place::Inside { .. }));
        if !inside || self.state.phase != Phase::Following || self.forced.is_empty() {
            return false;
        }
        // As a budget that is spent: after the character a token cut in two.
        self.state.phase =
            if self.state.pending.is_empty() { Phase::Forcing { at: 0 } } else { Phase::Waiting };
        true
    }

    fn mask(&mut self, reply: &[u32], drafts: &[u32], mask: &mut TokenMask) -> bool {
        let state = self.at(reply);
        let state = self.after(state, drafts);
        if let Some(token) = self.forced(&state) {
            mask.fill(false);
            mask.set(token, true);
            return true;
        }
        match &mut self.inner {
            Some(inner) => inner.mask(reply, drafts, mask),
            None => false,
        }
    }

    fn admitted(&mut self, reply: &[u32], drafts: &[u32]) -> usize {
        let mut state = self.at(reply);
        let mut allowed = drafts.len();
        for (k, &draft) in drafts.iter().enumerate() {
            if state.cut || self.forced(&state).is_some_and(|token| token != draft) {
                allowed = k;
                break;
            }
            self.advance(&mut state, draft);
        }
        match &mut self.inner {
            Some(inner) => allowed.min(inner.admitted(reply, drafts)),
            None => allowed,
        }
    }

    fn free_rows(&mut self, reply: &[u32], tokens: &[u32]) -> usize {
        let mut state = self.at(reply);
        let mut free = 0;
        for k in 0..=tokens.len() {
            if self.forced(&state).is_some() {
                break;
            }
            free += 1;
            if let Some(&token) = tokens.get(k) {
                self.advance(&mut state, token);
            }
        }
        match &mut self.inner {
            Some(inner) => free.min(inner.free_rows(reply, tokens)),
            None => free,
        }
    }

    fn cut(&mut self, reply: &[u32]) -> bool {
        self.at(reply).cut
    }

    fn failure(&mut self) -> Option<String> {
        self.inner.as_mut().and_then(|inner| inner.failure())
    }
}

#[cfg(test)]
mod tests {
    use ares_api::{LOOP_TOKENS, RUN_TOKENS, Sampling};

    use super::*;

    /// Tokens below 256 write their byte; 1000 and 1001 the two bytes of `é`.
    fn pieces() -> Pieces {
        Arc::new(|token, text: &mut Vec<u8>| match token {
            1000 => text.push(0xc3),
            1001 => text.push(0xa9),
            byte => text.push(byte as u8),
        })
    }

    fn tokens(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn tags(inside: bool) -> Thinking {
        Thinking {
            inside,
            open: "<think>".into(),
            close: "</think>".into(),
            interrupt: Some("<tool_call>".into()),
        }
    }

    fn guard(inside: bool, budget: Option<u32>) -> Guard {
        Guard::new(
            pieces(),
            None,
            Some(tags(inside)),
            budget,
            LoopLimits::default(),
            tokens("\n</think>\n\n"),
        )
    }

    /// The token a row after `reply` is held to, if one.
    fn held(guard: &mut Guard, reply: &[u32]) -> Option<u32> {
        let mut mask = TokenMask::all(1100);
        guard.mask(reply, &[], &mut mask).then(|| {
            assert_eq!(mask.count(), 1);
            (0..1100).find(|&t| mask.allowed(t)).unwrap()
        })
    }

    #[test]
    fn a_spent_budget_ends_the_thinking_with_the_tokens_of_its_end() {
        let mut g = guard(true, Some(5));
        assert_eq!(held(&mut g, &tokens("abcd")), None);
        let end = tokens("\n</think>\n\n");
        let mut reply = tokens("abcde");
        for &token in &end {
            assert_eq!(held(&mut g, &reply), Some(token));
            reply.push(token);
        }
        // The answer is free, and a long one is not cut.
        assert_eq!(held(&mut g, &reply), None);
        reply.extend(tokens(&"the answer ".repeat(100)));
        assert_eq!(held(&mut g, &reply), None);
        assert!(!g.cut(&reply));

        // Drafts: the free rows end where the forcing starts, and a draft
        // that is not the forced token is cut.
        let mut g = guard(true, Some(5));
        assert_eq!(g.free_rows(&tokens("abc"), &tokens("de\n")), 2);
        assert_eq!(g.admitted(&tokens("abcde"), &tokens("\n<x")), 2);
        assert_eq!(g.admitted(&tokens("ab"), &tokens("cdefg")), 3);
    }

    /// llama.cpp's control `reasoning_end`: the thinking ends from the next row
    /// on, as a spent budget ends it, also without a budget; not before the
    /// thinking, nor after it, nor twice.
    #[test]
    fn a_thinking_ended_from_outside_ends_with_the_tokens_of_its_end() {
        let mut g = guard(true, None);
        let mut reply = tokens("abc");
        assert_eq!(held(&mut g, &reply), None);
        assert!(g.end_thinking());
        for &token in &tokens("\n</think>\n\n") {
            assert_eq!(held(&mut g, &reply), Some(token));
            reply.push(token);
        }
        assert_eq!(held(&mut g, &reply), None);
        assert!(!g.end_thinking(), "the thinking is over");
        // A model that has not opened its thinking yet.
        let mut g = guard(false, None);
        assert_eq!(held(&mut g, &tokens("  ")), None);
        assert!(!g.end_thinking());
        // A character cut in two is finished first.
        let mut g = guard(true, None);
        assert_eq!(held(&mut g, &[b'a'.into(), 1000]), None);
        assert!(g.end_thinking());
        assert_eq!(held(&mut g, &[b'a'.into(), 1000]), None, "the rest of the character");
        assert_eq!(held(&mut g, &[b'a'.into(), 1000, 1001]), Some(u32::from(b'\n')));
    }

    #[test]
    fn a_thinking_that_ends_itself_is_left_alone_and_the_tags_count_not() {
        let mut g = guard(true, Some(8));
        let reply = tokens("abc</think>\n\nanswer that is long");
        assert_eq!(held(&mut g, &reply), None);
        // The thinking opened by the model: the tokens after its tag count.
        let mut g = guard(false, Some(3));
        assert_eq!(held(&mut g, &tokens("  <think>ab")), None);
        assert_eq!(held(&mut g, &tokens("  <think>abc")), Some(u32::from(b'\n')));
        // An answer without thinking is never bound.
        let mut g = guard(false, Some(1));
        assert_eq!(held(&mut g, &tokens("Hello <think>")), None);
        // The marker of a call ends the thinking too.
        let mut g = guard(true, Some(12));
        assert_eq!(held(&mut g, &tokens("ab<tool_call>xyz and more")), None);
    }

    #[test]
    fn the_end_waits_for_a_character_the_budget_cut_in_two() {
        let mut g = guard(true, Some(1));
        assert_eq!(held(&mut g, &[1000]), None);
        assert_eq!(held(&mut g, &[1000, 1001]), Some(u32::from(b'\n')));
        // A budget of 0 ends the thinking at once.
        let mut g = guard(true, Some(0));
        assert_eq!(held(&mut g, &[]), Some(u32::from(b'\n')));
    }

    #[test]
    fn a_loop_ends_the_thinking_and_a_run_ends_the_answer() {
        let mut g = guard(true, None);
        let looping = tokens(&"ab".repeat(400));
        let first = (1..=looping.len()).find(|&n| held(&mut g, &looping[..n]).is_some());
        assert_eq!(first, Some(LOOP_TOKENS as usize), "the thinking is ended after its loop");
        // Text that changes does not end it.
        let mut g = guard(true, None);
        let mut seed = 7u64;
        let text: String = (0..2000)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                char::from(b'a' + (seed >> 59) as u8 % 26)
            })
            .collect();
        let changing = tokens(&text);
        assert!((1..=changing.len()).all(|n| held(&mut g, &changing[..n]).is_none()));

        // In the answer a cycle of several tokens is no loop, a run of one is.
        let answer = |limits| Guard::new(pieces(), None, None, None, limits, Vec::new());
        let mut g = answer(LoopLimits::default());
        assert!(!g.cut(&tokens(&"0, ".repeat(400))));
        let run = tokens(&"!".repeat(RUN_TOKENS as usize));
        assert!(!g.cut(&run[..RUN_TOKENS as usize - 1]));
        let mut g = answer(LoopLimits::default());
        assert!(g.cut(&run));
    }

    fn limits(f: impl FnOnce(&mut Sampling)) -> LoopLimits {
        let mut sampling = Sampling::default();
        f(&mut sampling);
        sampling.loop_limits().unwrap()
    }

    fn thinker(limits: LoopLimits) -> Guard {
        Guard::new(pieces(), None, Some(tags(true)), None, limits, tokens("\n</think>\n\n"))
    }

    /// The first length of `reply` after which the guard holds the next row.
    fn ended_at(guard: &mut Guard, reply: &[u32]) -> Option<usize> {
        (1..=reply.len()).find(|&n| held(guard, &reply[..n]).is_some())
    }

    /// `length` letters that do not repeat for any length a test looks at.
    fn letters(length: usize, mut seed: u64) -> Vec<u32> {
        (0..length)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                u32::from(b'a') + (seed >> 59) as u32 % 26
            })
            .collect()
    }

    #[test]
    fn the_thresholds_of_the_loop_in_the_thinking_are_the_requests() {
        let looping = tokens(&"ab".repeat(400));
        // A shorter stretch ends it sooner.
        let short =
            limits(|s| (s.reasoning_loop_tokens, s.reasoning_loop_period) = (Some(128), Some(8)));
        assert_eq!(ended_at(&mut thinker(short), &looping), Some(128));
        // A cycle of 100 tokens is longer than the built-in 64, and is a loop
        // for a period of 128 over 1024 tokens (and not before).
        let cycle = letters(100, 3);
        let long: Vec<u32> = cycle.iter().copied().cycle().take(3000).collect();
        assert_eq!(ended_at(&mut thinker(LoopLimits::default()), &long), None);
        let wide = limits(|s| {
            (s.reasoning_loop_tokens, s.reasoning_loop_period) = (Some(1024), Some(128))
        });
        assert_eq!(ended_at(&mut thinker(wide), &long), Some(1024));
        // A period that is not the cycle's but a multiple of it is a loop too.
        let multiple = limits(|s| {
            (s.reasoning_loop_tokens, s.reasoning_loop_period) = (Some(1024), Some(300))
        });
        assert_eq!(ended_at(&mut thinker(multiple), &long), Some(1024));
        // The check can be switched off: the loop goes on.
        let off = limits(|s| s.reasoning_loop_tokens = Some(0));
        assert_eq!(ended_at(&mut thinker(off), &looping), None);
        // And a thinking that is not a loop is not ended by a short threshold.
        let changing = letters(2000, 11);
        assert_eq!(ended_at(&mut thinker(short), &changing), None);
    }

    #[test]
    fn the_run_that_ends_an_answer_is_the_requests() {
        let answer = |limits| Guard::new(pieces(), None, None, None, limits, Vec::new());
        let run = tokens(&"!".repeat(40));
        let eight = limits(|s| s.repeat_run_tokens = Some(8));
        assert!(!answer(eight).cut(&run[..7]));
        assert!(answer(eight).cut(&run[..8]));
        let off = limits(|s| s.repeat_run_tokens = Some(0));
        assert!(!answer(off).cut(&tokens(&"!".repeat(5000))));
        // The answer of a model that thinks: after the thinking only.
        let thinker =
            || Guard::new(pieces(), None, Some(tags(true)), None, eight, tokens("\n</think>\n\n"));
        assert!(!thinker().cut(&tokens(&"!".repeat(30))), "inside the thinking it is the loop's");
        assert!(thinker().cut(&tokens(&format!("x</think>\n\n{}", "!".repeat(20)))));
    }

    #[test]
    fn passages_that_come_again_are_looked_for_when_asked_and_not_otherwise() {
        let cycle = letters(200, 5);
        let long: Vec<u32> = cycle.iter().copied().cycle().take(4000).collect();
        // The loop of the built-in kind does not see a cycle of 200 tokens.
        assert_eq!(ended_at(&mut thinker(LoopLimits::default()), &long), None);
        let asked = limits(|s| s.reasoning_loop_passages = Some(0.25));
        // The first look is at the first window's end.
        assert_eq!(ended_at(&mut thinker(asked), &long), Some(PASSAGE_WINDOW));
        // Text that does not come again is left alone, however long.
        assert_eq!(ended_at(&mut thinker(asked), &letters(6000, 9)), None);
        // So is a thinking that comes back to a passage once or twice only.
        let mut twice = letters(3000, 21);
        let passage: Vec<u32> = twice[100..400].to_vec();
        twice.splice(1500..1800, passage.iter().copied()).for_each(drop);
        assert_eq!(ended_at(&mut thinker(asked), &twice), None);
        // Whole passages repeated with a word changed each time round are
        // found by the passage check and not by the cycle's.
        let mut changing = Vec::new();
        for round in 0..20u32 {
            changing.extend(&cycle[..120]);
            changing.extend(letters(8, u64::from(round) + 100));
        }
        assert_eq!(ended_at(&mut thinker(LoopLimits::default()), &changing), None);
        assert!(ended_at(&mut thinker(asked), &changing).is_some());
        // The share that ends it is the request's: nothing repeated over 1.
        let strict = limits(|s| s.reasoning_loop_passages = Some(1.0));
        assert_eq!(ended_at(&mut thinker(strict), &changing), None);
        // 0 is off.
        let off = limits(|s| s.reasoning_loop_passages = Some(0.0));
        assert_eq!(ended_at(&mut thinker(off), &long), None);
    }

    #[test]
    fn the_share_of_passages_that_come_again() {
        assert_eq!(repeated_share(&letters(PASSAGE_WINDOW - 1, 1)), 0.0, "too short to judge");
        assert_eq!(repeated_share(&letters(5000, 2)), 0.0);
        let cycle = letters(150, 4);
        let repeated: Vec<u32> = cycle.iter().copied().cycle().take(3000).collect();
        assert!(repeated_share(&repeated) > 0.95);
        // Counted only in the last window, but over the whole history.
        let mut text = repeated.clone();
        text.extend(letters(PASSAGE_WINDOW, 8));
        assert_eq!(repeated_share(&text), 0.0, "the window is new text");
        // One token for ever is such a passage too.
        assert!(repeated_share(&vec![7; 2000]) > 0.95);
    }

    /// What the guard says does not depend on how many tokens a step took in
    /// one go: a row after drafts is held where the same row after those tokens
    /// as a reply is.
    #[test]
    fn the_look_at_passages_is_the_same_for_drafts_and_for_a_reply() {
        let cycle = letters(200, 5);
        let long: Vec<u32> = cycle.iter().copied().cycle().take(2000).collect();
        let asked = limits(|s| s.reasoning_loop_passages = Some(0.25));
        let end = ended_at(&mut thinker(asked), &long).unwrap();
        for ahead in 0..6 {
            let mut g = thinker(asked);
            let mut mask = TokenMask::all(1100);
            let held = g.mask(&long[..end - ahead], &long[end - ahead..end], &mut mask);
            assert!(held, "{ahead} tokens as drafts");
            assert_eq!(mask.count(), 1);
            // Drafts across the end that are not the forced token are cut.
            assert_eq!(g.admitted(&long[..end - ahead], &long[end - ahead..end + 1]), ahead);
        }
    }
}
