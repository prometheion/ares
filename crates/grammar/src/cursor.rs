//! A position in a grammar, moved along the tokens of a reply and its drafts.

use std::sync::Arc;

use llguidance::Matcher;

use crate::strings::Counted;
use crate::{Error, Vocabulary};

/// A position in a compiled grammar.
///
/// The cursor knows the tokens it has taken. [`Cursor::goto`] puts it after a
/// given sequence of tokens by taking back the ones it took that the sequence
/// does not start with and taking the new ones, so a caller that asks about
/// the reply and a few drafts after it, and then about the same reply with
/// other drafts, pays for what changed.
///
/// A grammar with counted strings has a second matcher, for the grammar
/// without the upper bounds of its long strings, that takes the same tokens.
/// A counted repeat is a new state of the engine at every character, and the
/// engine works the mask of every state out afresh (about 2 ms on a model's
/// vocabulary), where the grammar without the bound is in one state for all
/// the characters of a long string, which it keeps the mask of. The two
/// grammars have the same mask wherever no token can reach a bound; the
/// cursor follows the text of the reply for where it stands in such a string
/// (see [`Twin`]), and makes the mask from the grammar without the bounds
/// while the string is at least as many characters from its bound as the
/// longest token has.
pub struct Cursor {
    matcher: Matcher,
    twin: Option<Twin>,
    /// The bytes the exact matcher took since it last worked out a mask (see
    /// [`REFUEL`]).
    spent: usize,
    /// How many masks the twin made.
    from_twin: usize,
    vocab: Vocabulary,
    path: Vec<u32>,
}

/// The grammar without the bounds, and where the reply stands in the strings
/// that had them.
struct Twin {
    matcher: Matcher,
    counted: Arc<[Counted]>,
    /// Where the reply stands now, and before each of its tokens.
    scan: Scan,
    before: Vec<Scan>,
}

/// Where the text of a reply stands among the long strings of its grammar.
#[derive(Clone, Default)]
struct Scan {
    /// In the value of this string (index into `counted`), this many bytes
    /// after its opening text; or in none.
    inside: Option<(usize, usize)>,
    /// The last bytes of the text, as many as the longest opening or closing
    /// text.
    tail: Vec<u8>,
}

impl Twin {
    fn new(matcher: Matcher, counted: Arc<[Counted]>) -> Self {
        Self { matcher, counted, scan: Scan::default(), before: Vec::new() }
    }

    /// Takes `tokens`, which the exact grammar took. False when the twin does
    /// not take them (it takes more than the exact grammar, so it cannot be).
    fn consume(&mut self, tokens: &[u32], vocab: &Vocabulary) -> bool {
        for &token in tokens {
            self.before.push(self.scan.clone());
            for &byte in vocab.piece(token) {
                self.step(byte);
            }
        }
        self.matcher.try_consume_tokens(tokens).ok() == Some(tokens.len())
    }

    /// Takes back the last `back` tokens.
    fn rollback(&mut self, back: usize) -> bool {
        let Some(at) = self.before.len().checked_sub(back) else { return false };
        if let Some(scan) = self.before.get(at) {
            self.scan = scan.clone();
        }
        self.before.truncate(at);
        self.matcher.rollback(back).is_ok()
    }

    /// One byte of the text: the reader of a call ends a value at its first
    /// closing text, so does this.
    fn step(&mut self, byte: u8) {
        let keep = self.counted.iter().map(|c| c.open.len().max(c.close.len())).max().unwrap_or(0);
        self.scan.tail.push(byte);
        if self.scan.tail.len() > keep {
            let extra = self.scan.tail.len() - keep;
            self.scan.tail.drain(..extra);
        }
        match self.scan.inside {
            Some((string, bytes)) => {
                self.scan.inside = if self.scan.tail.ends_with(&self.counted[string].close) {
                    None
                } else {
                    Some((string, bytes + 1))
                };
            }
            None => {
                // Of strings with the same opening the shortest bound counts.
                let opened = (0..self.counted.len())
                    .filter(|&i| self.scan.tail.ends_with(&self.counted[i].open))
                    .min_by_key(|&i| self.counted[i].max);
                self.scan.inside = opened.map(|string| (string, 0));
            }
        }
    }

    /// Whether the reply is further from the bound of the string it is in
    /// than any token is long (and any token that opens a string cannot reach
    /// its bound either: the bounds taken away are twice the longest token).
    fn roomy(&self, longest: usize) -> bool {
        match self.scan.inside {
            Some((string, bytes)) => self.counted[string].max.saturating_sub(bytes) >= longest,
            None => true,
        }
    }
}

/// The bytes the exact matcher may take, without a mask of its own, before the
/// cursor gives it fresh fuel. A byte of a counted string costs it a few
/// points of the 200,000 a mask has.
const REFUEL: usize = 4096;

impl std::fmt::Debug for Cursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cursor").field("tokens", &self.path.len()).finish_non_exhaustive()
    }
}

impl Cursor {
    pub(crate) fn new(
        matcher: Matcher,
        twin: Option<(Matcher, Arc<[Counted]>)>,
        vocab: Vocabulary,
    ) -> Self {
        let twin = twin.map(|(matcher, counted)| Twin::new(matcher, counted));
        let mut cursor = Self { matcher, twin, spent: 0, from_twin: 0, vocab, path: Vec::new() };
        cursor.refuel();
        cursor
    }

    /// Puts the cursor after `tokens`, counted from the start of the grammar.
    /// Returns how many of them the grammar takes: fewer than `tokens.len()`
    /// means the token at that index is not allowed there, and the cursor
    /// stands after the ones before it.
    pub fn goto(&mut self, tokens: &[u32]) -> usize {
        let same = self.path.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        if same < self.path.len() {
            // The engine keeps every position it has been in; going back
            // cannot fail for a count it has taken.
            let back = self.path.len() - same;
            if self.matcher.rollback(back).is_err()
                || self.twin.as_mut().is_some_and(|twin| !twin.rollback(back))
            {
                self.path.clear();
                return self.restart(tokens);
            }
            self.path.truncate(same);
        }
        match self.matcher.try_consume_tokens(&tokens[same..]) {
            Ok(taken) => {
                self.follow(&tokens[same..same + taken]);
                self.path.extend_from_slice(&tokens[same..same + taken]);
                same + taken
            }
            Err(_) => same,
        }
    }

    /// Takes `tokens`, which the exact grammar took, into the twin. A twin
    /// that does not take them (the grammar without a bound takes more than
    /// the one with it, so it cannot happen) is dropped, which leaves the
    /// exact grammar alone.
    fn follow(&mut self, tokens: &[u32]) {
        if self.twin.is_some() {
            self.spent += tokens.iter().map(|&t| self.vocab.piece(t).len()).sum::<usize>();
            if self.spent >= REFUEL {
                self.refuel();
            }
        }
        if let Some(twin) = &mut self.twin
            && !twin.consume(tokens, &self.vocab)
        {
            self.twin = None;
        }
    }

    /// Gives the exact matcher the fuel the engine gives a mask. The engine
    /// sets the fuel of a lexer when it works a mask out, and a matcher that
    /// only takes tokens (the twin makes the masks where the exact one would
    /// walk a counted repeat) lives on what the grammar's compilation left,
    /// which a few thousand characters of a counted string use up.
    fn refuel(&mut self) {
        if self.twin.is_some() {
            // Its error, if any, shows when it is needed again.
            let _ = self.matcher.compute_mask_or_eos();
        }
        self.spent = 0;
    }

    /// The cursor cannot go back (the engine refused): start again from the
    /// beginning of the grammar.
    fn restart(&mut self, tokens: &[u32]) -> usize {
        // The twin may not be at the start any more: it is given up.
        self.twin = None;
        if self.matcher.reset().is_err() {
            return 0;
        }
        match self.matcher.try_consume_tokens(tokens) {
            Ok(taken) => {
                self.path.extend_from_slice(&tokens[..taken]);
                taken
            }
            Err(_) => 0,
        }
    }

    /// The tokens the grammar allows next, as the words of a mask over the
    /// vocabulary (bit `t % 32` of word `t / 32` is token `t`). The end tokens
    /// are in it where the grammar can end and nowhere else.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when the engine fails in the middle of the grammar
    /// (it ran out of the fuel it gives a grammar, for one).
    pub fn mask(&mut self) -> Result<Vec<u32>, Error> {
        let longest = self.vocab.longest();
        let roomy = self.twin.as_ref().is_some_and(|twin| twin.roomy(longest));
        self.from_twin += usize::from(roomy);
        let matcher = match &mut self.twin {
            Some(twin) if roomy => &mut twin.matcher,
            _ => {
                self.spent = 0;
                &mut self.matcher
            }
        };
        let set = matcher
            .compute_mask_or_eos()
            .map_err(|e| Error::Compile(format!("the grammar cannot be followed further: {e}")))?;
        let mut words = set.as_slice().to_vec();
        words.resize(self.vocab.mask_words(), 0);
        Ok(words)
    }

    /// Whether the reply so far is a whole sentence of the grammar: an end
    /// token may come now.
    pub fn accepting(&mut self) -> bool {
        self.matcher.is_accepting().unwrap_or(false)
    }

    /// How many of the masks the cursor made came from the grammar without the
    /// upper bounds of its counted strings (see the type): the ones that cost
    /// a cached state and not a walk through the whole vocabulary.
    pub fn masks_without_bounds(&self) -> usize {
        self.from_twin
    }

    /// How many tokens the cursor has taken.
    pub fn len(&self) -> usize {
        self.path.len()
    }

    /// Whether the cursor is at the start.
    pub fn is_empty(&self) -> bool {
        self.path.is_empty()
    }
}
