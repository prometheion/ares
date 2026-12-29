//! Turning a grammar of any kind into something that can be stepped through.

use llguidance::api::{GrammarInit, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use toktrie::InferenceCapabilities;

use std::sync::Arc;

use crate::cursor::Cursor;
use crate::strings::Counted;
use crate::{Error, Vocabulary, gbnf, schema};

/// The most schemas the engine compiles for one JSON schema before it refuses it as too large
/// (`max_size` in llguidance 1.9.1). It calls itself for a schema inside another and for the one
/// that a reference names, so this is also the most of them inside each other.
const MOST_SCHEMAS: usize = 50_000;

/// The stack a grammar is compiled on: the engine's own limit refuses a schema before it is full.
/// For each schema it counts, the engine took up to 5.0 KiB in a build for development and 4.1 in
/// one for release, over 24 shapes of schemas (2026-12-27).
const STACK: usize = MOST_SCHEMAS * (12 << 10);

/// The symbols of a grammar that are too many for the engine: it numbers them with 16 bits, and
/// panics at this many (`CGrammar::from_grammar` in llguidance 1.9.1), which ends a server built
/// for release.
const TOO_MANY_SYMBOLS: usize = u16::MAX as usize - 10;

/// What a request asks the reply to look like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source<'a> {
    /// A grammar in GBNF, as llama.cpp defines it; `root` is where it starts.
    Gbnf(&'a str),
    /// A JSON schema, as JSON text.
    JsonSchema(&'a str),
    /// A grammar in Lark syntax, as llguidance defines it (see its
    /// documentation); `start` is where it starts.
    Lark(&'a str),
}

/// Compiles grammars for one vocabulary. Make one for a model and keep it:
/// building it reads the whole vocabulary.
pub struct Compiler {
    factory: ParserFactory,
    vocab: Vocabulary,
}

impl std::fmt::Debug for Compiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Compiler").field("vocab", &self.vocab).finish_non_exhaustive()
    }
}

impl Compiler {
    /// The compiler for `vocab`.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when the engine cannot be set up for the vocabulary.
    pub fn new(vocab: Vocabulary) -> Result<Self, Error> {
        let mut factory = ParserFactory::new(
            vocab.env(),
            InferenceCapabilities::default(),
            &llguidance::earley::SlicedBiasComputer::general_slices(),
        )
        .map_err(|e| {
            Error::Compile(format!("the grammar engine cannot read the vocabulary: {e}"))
        })?;
        // Messages go to the caller, not to the standard error stream.
        factory.quiet();
        Ok(Self { factory, vocab })
    }

    /// The vocabulary grammars are compiled against.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Compiles `source`.
    ///
    /// # Errors
    ///
    /// [`Error::Gbnf`] for a grammar that does not parse, [`Error::Schema`]
    /// for a schema that is not JSON, and [`Error::Compile`] when the engine
    /// refuses what is left (a schema it cannot turn into a grammar, a
    /// grammar that is too big). [`Error::Machine`] when the thread it is
    /// compiled on cannot be started.
    pub fn compile(&self, source: Source<'_>) -> Result<Grammar, Error> {
        on_a_stack(STACK, || self.compile_here(source))
    }

    fn compile_here(&self, source: Source<'_>) -> Result<Grammar, Error> {
        let top = match source {
            Source::Gbnf(text) => TopLevelGrammar::from_lark(gbnf::to_lark(text, &self.vocab)?),
            Source::JsonSchema(text) => TopLevelGrammar::from_json_schema(schema::prepare(text)?),
            Source::Lark(text) => TopLevelGrammar::from_lark(text.to_owned()),
        };
        let refused = |e: String| {
            Error::Compile(match source {
                Source::JsonSchema(_) => format!("the JSON schema cannot be used: {e}"),
                _ => format!("the grammar cannot be used: {e}"),
            })
        };
        let matcher = self.matcher(top).map_err(refused)?;
        let mut grammar = Grammar { matcher, relaxed: None, vocab: self.vocab.clone() };
        // The engine builds parts of a grammar on first use; a grammar it
        // cannot build is found here and not in the middle of a reply.
        grammar.start().mask().map_err(|e| refused(e.to_string()))?;
        // The same grammar without the upper bounds of its long strings, for
        // the cursor to take its masks from where no bound can matter (see
        // `Cursor`). A string with a bound of a few tokens keeps it. One the
        // engine cannot build is left out: the exact grammar alone is right,
        // only slower.
        if let Source::Lark(text) = source
            && let Some((text, counted)) = crate::strings::unbounded(text, 2 * self.vocab.longest())
            && let Ok(matcher) = self.matcher(TopLevelGrammar::from_lark(text))
        {
            let mut twin = Grammar { matcher, relaxed: None, vocab: self.vocab.clone() };
            if twin.start().mask().is_ok() {
                grammar.relaxed = Some((twin.matcher, counted.into()));
            }
        }
        Ok(grammar)
    }

    /// The engine's parser for `top`, or why there is none.
    fn matcher(&self, top: TopLevelGrammar) -> Result<Matcher, String> {
        let (grammar, lexemes) = GrammarInit::Serialized(top)
            .to_internal(Some(self.factory.tok_env().clone()), self.factory.limits().clone())
            .map_err(|e| e.to_string())?;
        // The engine counts after it has made the grammar smaller. That takes time, and never adds
        // more than a few symbols, so only a large grammar is made smaller here to be counted.
        if grammar.num_symbols() >= TOO_MANY_SYMBOLS / 2 {
            let symbols = grammar.optimize().num_symbols();
            if symbols >= TOO_MANY_SYMBOLS {
                return Err(format!(
                    "it is too large: it takes {symbols} symbols, and the grammar engine serves \
                     fewer than {TOO_MANY_SYMBOLS}"
                ));
            }
        }
        let init = GrammarInit::Internal(grammar, lexemes);
        Ok(Matcher::new(self.factory.create_parser_from_init_default(init)))
    }
}

/// Does `work` on a thread of its own with a stack of `bytes`. The stack is only taken as far as
/// it is used, and goes with the thread.
fn on_a_stack<T: Send>(
    bytes: usize,
    work: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<T, Error> {
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new().name("grammar".into()).stack_size(bytes);
        let thread = thread.spawn_scoped(scope, work).map_err(|e| {
            Error::Machine(format!("the thread to compile the grammar on cannot be started: {e}"))
        })?;
        thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// A compiled grammar. It holds no position: [`Grammar::start`] makes the
/// [`Cursor`] one reply walks through it with.
#[derive(Clone)]
pub struct Grammar {
    matcher: Matcher,
    /// The grammar without the upper bounds of its counted strings, if it has
    /// any.
    relaxed: Option<(Matcher, Arc<[Counted]>)>,
    vocab: Vocabulary,
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grammar").finish_non_exhaustive()
    }
}

impl Grammar {
    /// A cursor at the start of the grammar.
    pub fn start(&mut self) -> Cursor {
        Cursor::new(self.matcher.clone(), self.relaxed.clone(), self.vocab.clone())
    }

    /// A cursor that makes every mask from the grammar itself, never from the
    /// one without the upper bounds of its counted strings (see [`Cursor`]):
    /// what a cursor's masks are measured and tested against.
    pub fn start_exact(&mut self) -> Cursor {
        Cursor::new(self.matcher.clone(), None, self.vocab.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_that_cannot_be_started_is_no_fault_of_the_grammar() {
        assert_eq!(on_a_stack(1 << 20, || Ok(7)), Ok(7));
        let error = on_a_stack(1 << 60, || Ok(7)).unwrap_err();
        assert!(matches!(error, Error::Machine(_)), "{error:?}");
    }
}
