//! Pre-tokenizers: text into the words that BPE merges inside.
//!
//! A pre-tokenizer is a record of rules ([`Rules`]), and a model file names it
//! (`tokenizer.ggml.pre`, the table [`PRE_TOKENIZERS`]). One scanner runs every record. The
//! words come from these alternatives, the first that fits at a place wins:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)                     where contractions come first
//! | a word of letters, one other character in front of it (Letters)
//! | \p{N}, \p{N}{1,3} or groups of three from the right (Digits)
//! |  ?[^\s\p{L}\p{N}]+[\r\n]*                      punctuation; with `slashes` [\r\n/]*
//! | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! llama.cpp writes them as regular expressions (`llama_vocab_get_bpe_pre` in
//! `src/llama-vocab.cpp`) and runs hand-written scanners for some. This is one scanner over
//! UTF-8 bytes that follows them alternative by alternative. Where a scanner and the expression
//! could differ, llama.cpp's scanner is what the engine reproduces, and the tests compare with
//! llama.cpp itself.
//!
//! Ported from llama.cpp (`https://github.com/ggml-org/llama.cpp`), `src/llama-vocab.cpp` and
//! `src/unicode.cpp`: the words of `qwen35` (`unicode_regex_split_custom_qwen35`) and the
//! GPT-4o words with Unicode case (`o200k_words`, `inkling2`) at commit
//! `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, and `tekken-num3` at commit
//! `50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb`.

use crate::unicode::{Class, Classes, cpt_at};
use crate::unicode_table::{LETTER, LOWER, MARK, NUMBER, SPACE, TITLE, UPPER};

/// How a run of letters becomes words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Letters {
    /// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`: letters and marks are one word, and a mark is no
    /// punctuation.
    Together,
    /// A capital after a lowercase letter starts a word, in any script:
    ///
    /// ```text
    ///   [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    /// | [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    /// ```
    ///
    /// The case of a letter comes from llama.cpp's own table (`unicode_table.rs`), where the
    /// letters without one (`Lm`, `Lo`) and the marks are in both sets.
    ByCase,
}

/// How a run of number characters becomes words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Digits {
    /// Each alone: `\p{N}`.
    Single,
    /// Three at a time from the left: `\p{N}{1,3}`. `1234567` is `123`, `456`, `7`.
    Threes,
    /// Three at a time, counted from the right as one writes thousands:
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`. `1234567` is `1`, `234`, `567`.
    ThreesFromRight,
}

/// Where the English contractions (`'s 't 're 've 'm 'll 'd`, in either case) go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Contractions {
    /// Each is a word of its own, before everything else.
    Apart,
    /// Each belongs to the word of letters in front of it.
    WithWord,
    /// They are nothing special.
    None,
}

/// The rules of one pre-tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rules {
    pub(crate) letters: Letters,
    pub(crate) digits: Digits,
    pub(crate) contractions: Contractions,
    /// Whether punctuation takes the `/` behind it, as it takes line breaks.
    pub(crate) slashes: bool,
    /// Whether a word that is a token of the vocabulary is that token, whatever the merges
    /// would build (llama.cpp's `ignore_merges`, as tiktoken encodes).
    pub(crate) whole_words: bool,
    /// The texts of the tokens that end a turn. They end a generation also where the file does
    /// not name them, and the first the vocabulary has is the end of a turn when the file names
    /// none (`tokenizer.ggml.eot_token_id`).
    pub(crate) ends_of_turn: &'static [&'static str],
}

/// The pre-tokenizers by the name a model file gives (`tokenizer.ggml.pre`). A model whose
/// words follow these rules needs one more row.
pub(crate) const PRE_TOKENIZERS: &[(&str, Rules)] = &[
    // The Qwen3.5 family and everything that builds on it.
    ("qwen35", QWEN35),
    // Qwen4: the words of Qwen3.5.
    ("qwen4", Rules { whole_words: true, ..QWEN35 }),
    // Muse Glimmer: the words of GPT-4o.
    (
        "inkling2",
        Rules {
            letters: Letters::ByCase,
            digits: Digits::Threes,
            contractions: Contractions::WithWord,
            slashes: true,
            whole_words: true,
            ends_of_turn: &["<|eot|>", "<|end_of_text|>"],
        },
    ),
    // Mistral 5 Nano (NemoChonk).
    (
        "tekken-num3",
        Rules {
            letters: Letters::ByCase,
            digits: Digits::ThreesFromRight,
            contractions: Contractions::None,
            slashes: true,
            whole_words: true,
            ends_of_turn: &["</s>"],
        },
    ),
];

const QWEN35: Rules = Rules {
    letters: Letters::Together,
    digits: Digits::Single,
    contractions: Contractions::Apart,
    slashes: false,
    whole_words: false,
    ends_of_turn: &["<|im_end|>", "<|endoftext|>"],
};

/// The rules of the pre-tokenizer `name`.
pub(crate) fn rules(name: &str) -> Option<Rules> {
    PRE_TOKENIZERS.iter().find(|(known, _)| *known == name).map(|(_, rules)| *rules)
}

/// Cuts `text` into words and calls `emit` with each, in order. The words
/// cover the text without gaps. `text` must be valid UTF-8 by llama.cpp's
/// rules, that is, the result of [`crate::unicode::sanitize`].
pub(crate) fn split<'a>(
    text: &'a [u8],
    rules: Rules,
    classes: &Classes,
    mut emit: impl FnMut(&'a [u8]),
) {
    let mut start = 0;
    while start < text.len() {
        let (c, len) = cpt_at(text, start);
        let class = classes.class(c);
        if class == NUMBER {
            start = numbers(text, start, rules.digits, classes, &mut emit);
            continue;
        }
        let end = word_end(text, start, Char { c, class, end: start + len }, rules, classes);
        emit(&text[start..end]);
        start = end;
    }
}

/// A character of the text.
#[derive(Clone, Copy)]
struct Char {
    c: u32,
    class: Class,
    /// Where the next one starts.
    end: usize,
}

/// The character at `at`, or `None` at the end of the text.
#[inline(always)]
fn char_at(text: &[u8], at: usize, classes: &Classes) -> Option<Char> {
    (at < text.len()).then(|| {
        let (c, len) = cpt_at(text, at);
        Char { c, class: classes.class(c), end: at + len }
    })
}

/// The end of the run of characters from `at` on that `takes` accepts.
#[inline(always)]
fn run_end(
    text: &[u8],
    mut at: usize,
    classes: &Classes,
    mut takes: impl FnMut(Char) -> bool,
) -> usize {
    while let Some(next) = char_at(text, at, classes) {
        if !takes(next) {
            break;
        }
        at = next.end;
    }
    at
}

/// Emits the words of the run of number characters that starts at `start`, and returns its end.
/// The run is cut at once: groups from the right then cost two looks at each character, however
/// long the run is.
#[inline(always)]
fn numbers<'a>(
    text: &'a [u8],
    start: usize,
    digits: Digits,
    classes: &Classes,
    emit: &mut impl FnMut(&'a [u8]),
) -> usize {
    // How many characters the word at hand still takes, and how many a later one does.
    let (mut room, group) = match digits {
        Digits::Single => (1, 1),
        Digits::Threes => (3, 3),
        Digits::ThreesFromRight => {
            let mut count = 0usize;
            run_end(text, start, classes, |next| {
                let number = next.class == NUMBER;
                count += usize::from(number);
                number
            });
            ((count - 1) % 3 + 1, 3)
        }
    };
    let mut word = start;
    let end = {
        let (word, room) = (&mut word, &mut room);
        let mut at = start;
        while let Some(next) = char_at(text, at, classes).filter(|next| next.class == NUMBER) {
            if *room == 0 {
                emit(&text[*word..at]);
                (*word, *room) = (at, group);
            }
            *room -= 1;
            at = next.end;
        }
        at
    };
    emit(&text[word..end]);
    end
}

/// Where the word that starts with `first`, at `start`, ends. `first` is no number character.
#[inline(always)]
fn word_end(text: &[u8], start: usize, first: Char, rules: Rules, classes: &Classes) -> usize {
    if rules.contractions == Contractions::Apart
        && first.c == u32::from(b'\'')
        && let Some(end) = contraction_end(text, first.end, ascii_letter)
    {
        return end;
    }

    // A word of letters. One character that is not a line break or a number may stand in front
    // of it, or the first letter itself starts it.
    let breaks_line = |c: u32| c == u32::from(b'\r') || c == u32::from(b'\n');
    let body = if is_letter(first.class) {
        Some(start)
    } else if !breaks_line(first.c)
        && char_at(text, first.end, classes).is_some_and(|next| is_letter(next.class))
    {
        Some(first.end)
    } else {
        None
    };
    if let Some(body) = body {
        let end = match rules.letters {
            Letters::Together => run_end(text, body, classes, |next| is_letter(next.class)),
            Letters::ByCase => case_word_end(text, body, classes),
        };
        if rules.contractions == Contractions::WithWord && text.get(end) == Some(&b'\'') {
            return contraction_end(text, end + 1, folded_letter).unwrap_or(end);
        }
        return end;
    }

    // An optional space, then punctuation: characters that are none of white space, letter and
    // number, then any line breaks. Marks are punctuation there unless the letters take them.
    let marks = rules.letters != Letters::Together;
    let punctuation =
        |class: Class| !matches!(class, SPACE | LETTER | NUMBER) && (marks || class != MARK);
    let run = if first.c == u32::from(b' ') { first.end } else { start };
    if char_at(text, run, classes).is_some_and(|next| punctuation(next.class)) {
        let mut end = run_end(text, run, classes, |next| punctuation(next.class));
        while text
            .get(end)
            .is_some_and(|b| matches!(b, b'\r' | b'\n') || (rules.slashes && *b == b'/'))
        {
            end += 1;
        }
        return end;
    }

    // What is left starts with white space. Line breaks end a word: the word reaches the last
    // one of the run.
    let (mut last, mut count, mut after_last_break) = (start, 0usize, 0);
    let end = {
        let mut at = start;
        while let Some(next) = char_at(text, at, classes).filter(|next| next.class == SPACE) {
            last = at;
            at = next.end;
            count += 1;
            if breaks_line(next.c) {
                after_last_break = at;
            }
        }
        at
    };
    if after_last_break > 0 {
        return after_last_break;
    }
    // A run of white space that is followed by something else leaves its last character to start
    // the next word ("  x" is " " and " x"); at the end of the text it is taken whole.
    if count > 1 && end < text.len() {
        return last;
    }
    end.max(first.end)
}

#[inline(always)]
fn is_letter(class: Class) -> bool {
    class == LETTER || class == MARK
}

/// An ASCII letter in lower case. This is how the scanner for contractions that stand apart
/// reads one.
fn ascii_letter(c: u32) -> Option<u8> {
    u8::try_from(c).ok().filter(u8::is_ascii_alphabetic).map(|c| c.to_ascii_lowercase())
}

/// A letter as the simple case folding of an expression sees it: `'ſ` folds to `'s` too.
fn folded_letter(c: u32) -> Option<u8> {
    if c == u32::from('ſ') { Some(b's') } else { ascii_letter(c) }
}

/// The end of a contraction whose letters start at `at`, behind the apostrophe. `letter` reads
/// a character as one of the letters contractions are made of.
#[inline(always)]
fn contraction_end(text: &[u8], at: usize, letter: fn(u32) -> Option<u8>) -> Option<usize> {
    let letter_at = |at: usize| {
        if at >= text.len() {
            return None;
        }
        let (c, len) = cpt_at(text, at);
        letter(c).map(|c| (c, at + len))
    };
    let (first, end) = letter_at(at)?;
    let second = match first {
        b's' | b't' | b'm' | b'd' => return Some(end),
        b'r' | b'v' => b'e',
        b'l' => b'l',
        _ => return None,
    };
    letter_at(end).filter(|(c, _)| *c == second).map(|(_, end)| end)
}

/// Whether a letter or mark is in `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: anything but a lowercase letter.
#[inline(always)]
fn is_upper(next: Char, classes: &Classes) -> bool {
    is_letter(next.class) && classes.case(next.c) != LOWER
}

/// Whether a letter or mark is in `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: anything but an uppercase or
/// titlecase letter.
#[inline(always)]
fn is_lower(next: Char, classes: &Classes) -> bool {
    is_letter(next.class) && !matches!(classes.case(next.c), UPPER | TITLE)
}

/// The end of a word split on case ([`Letters::ByCase`]) whose letters start at `start`,
/// following the two ordered alternatives and their greedy quantifiers in one forward scan.
fn case_word_end(text: &[u8], start: usize, classes: &Classes) -> usize {
    // Alternative one: upper* lower+. The greedy run of upper stops at a lowercase letter
    // (lower+ takes from there), at the end or at something that is no letter. A letter without
    // a case and a mark are in both sets, so if the run stops at no letter or at the end, the
    // last of them in it is where backtracking leaves upper* and lower+ begins.
    let mut last_both_end = None;
    let end = run_end(text, start, classes, |next| {
        let upper = is_upper(next, classes);
        if upper && is_lower(next, classes) {
            last_both_end = Some(next.end);
        }
        upper
    });
    let lower_end = run_end(text, end, classes, |next| is_lower(next, classes));
    if lower_end > end {
        return lower_end;
    }
    // Alternative two: upper+ lower*. With no lowercase letter left to take, this is the run of
    // upper alone.
    last_both_end.unwrap_or(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode::classes;

    fn words_of<'a>(name: &str, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let rules = rules(name).expect("a pre-tokenizer of the table");
        split(text.as_bytes(), rules, classes(), |w| out.push(std::str::from_utf8(w).unwrap()));
        out
    }

    fn words(text: &str) -> Vec<&str> {
        words_of("qwen35", text)
    }

    #[test]
    fn splits_english_like_the_regular_expression() {
        assert_eq!(words("Hello world"), ["Hello", " world"]);
        assert_eq!(words("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(
            words("don't I'LL we're THEY'VE it's"),
            ["don", "'t", " I", "'LL", " we", "'re", " THEY", "'VE", " it", "'s"]
        );
        assert_eq!(words("'x 'ab '"), ["'x", " '", "ab", " '"]);
        // A contraction ends the word, in any case; without it the letters after
        // the apostrophe would belong to it.
        assert_eq!(
            words("it'Sx we'REx I'LLx"),
            ["it", "'S", "x", " we", "'RE", "x", " I", "'LL", "x"]
        );
    }

    #[test]
    fn reads_numbers_one_digit_at_a_time() {
        assert_eq!(
            words("in 2024 or 3.14"),
            ["in", " ", "2", "0", "2", "4", " or", " ", "3", ".", "1", "4"]
        );
        assert_eq!(words("x٣½"), ["x", "٣", "½"]);
    }

    #[test]
    fn keeps_combining_marks_with_their_letters() {
        assert_eq!(words("cafe\u{0301} ok"), ["cafe\u{0301}", " ok"]);
        // A mark after a space starts a word, as a letter would.
        assert_eq!(words(" \u{0301}a"), [" \u{0301}a"]);
        assert_eq!(words("\u{0301}\u{0301}"), ["\u{0301}\u{0301}"]);
    }

    #[test]
    fn groups_white_space_so_that_the_last_space_joins_the_next_word() {
        assert_eq!(words("a  b"), ["a", " ", " b"]);
        assert_eq!(words("a     b"), ["a", "    ", " b"]);
        assert_eq!(words("a   "), ["a", "   "]);
        assert_eq!(words("a\tb"), ["a", "\tb"]);
        assert_eq!(words("a\t\tb"), ["a", "\t", "\tb"]);
        assert_eq!(words("  "), ["  "]);
        assert_eq!(words(" "), [" "]);
    }

    #[test]
    fn ends_a_word_at_the_last_line_break_of_a_white_space_run() {
        assert_eq!(words("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(words("a \n \nb"), ["a", " \n \n", "b"]);
        assert_eq!(words("a\n  b"), ["a", "\n", " ", " b"]);
        assert_eq!(words("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(words("\n"), ["\n"]);
        assert_eq!(words("a\n\t b"), ["a", "\n", "\t", " b"]);
    }

    #[test]
    fn takes_punctuation_with_one_leading_space_and_trailing_line_breaks() {
        assert_eq!(words("a !! b"), ["a", " !!", " b"]);
        assert_eq!(words("a!\n\nb"), ["a", "!\n\n", "b"]);
        assert_eq!(words("x = (y);\n"), ["x", " =", " (", "y", ");\n"]);
        assert_eq!(words("a  !"), ["a", " ", " !"]);
        assert_eq!(words("é€£"), ["é", "€£"]);
        // Only one space joins the run; the other characters of the run are
        // not white space.
        assert_eq!(words("a $€$"), ["a", " $€$"]);
    }

    #[test]
    fn lets_a_single_character_before_letters_join_them() {
        assert_eq!(words("$foo-bar"), ["$foo", "-bar"]);
        // The punctuation alternative comes before the letter one, so it takes
        // the whole run, and a space or a second mark never reaches the letters.
        assert_eq!(words("a #bar @@x"), ["a", " #", "bar", " @@", "x"]);
        assert_eq!(words("\"quoted\""), ["\"quoted", "\""]);
        // A line break is never a prefix.
        assert_eq!(words("\nx"), ["\n", "x"]);
        assert_eq!(words("\rx"), ["\r", "x"]);
    }

    #[test]
    fn handles_non_ascii_text() {
        assert_eq!(words("größer ß"), ["größer", " ß"]);
        assert_eq!(words("日本語のテキスト"), ["日本語のテキスト"]);
        assert_eq!(words("a😀b"), ["a", "😀b"]);
        assert_eq!(words("😀😀 😀"), ["😀😀", " 😀"]);
        assert_eq!(words("a\u{00A0}b"), ["a", "\u{00A0}b"]);
        assert_eq!(words("a\u{3000}\u{3000}b"), ["a", "\u{3000}", "\u{3000}b"]);
    }

    fn inkling_words(text: &str) -> Vec<&str> {
        words_of("inkling2", text)
    }

    #[test]
    fn splits_inkling2_words_like_gpt4o() {
        assert_eq!(inkling_words("Hello world"), ["Hello", " world"]);
        assert_eq!(inkling_words("don't I'LL"), ["don't", " I'LL"]);
        assert_eq!(inkling_words("it'ſ"), ["it'ſ"], "long s folds like an s");
        // A long mixed run is one linear scan: a scan that looked back over the run at every
        // word would not finish this one (a count of steps is no better than that, and a
        // clock fails on a loaded machine).
        let mixed = "aB".repeat(200_000);
        assert_eq!(inkling_words(&mixed).concat(), mixed);
        assert_eq!(inkling_words("camelCaseWord"), ["camel", "Case", "Word"]);
        assert_eq!(inkling_words("2024 12345"), ["202", "4", " ", "123", "45"]);
        assert_eq!(inkling_words("x = (y);\n"), ["x", " =", " (", "y", ");\n"]);
        assert_eq!(inkling_words("a  b"), ["a", " ", " b"]);
        assert_eq!(inkling_words("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(inkling_words("a   "), ["a", "   "]);
        let joined: String = inkling_words(
            "it's 12:30!  
fooBar",
        )
        .concat();
        assert_eq!(joined, "it's 12:30!  \nfooBar");
    }

    /// The case of a letter is Unicode's, not ASCII's (llama.cpp#35163): a lowercase letter
    /// followed by a capital of any script starts a word, as the model's `tokenizer.json` regex
    /// does.
    #[test]
    fn splits_inkling2_words_on_the_case_of_any_script() {
        assert_eq!(inkling_words("getЗначение"), ["get", "Значение"]);
        assert_eq!(inkling_words("aÉ"), ["a", "É"]);
        assert_eq!(inkling_words("PhoneÄrger"), ["Phone", "Ärger"]);
        assert_eq!(inkling_words("ÖlÄrger"), ["Öl", "Ärger"]);
        assert_eq!(inkling_words("straßeÜber"), ["straße", "Über"]);
        assert_eq!(inkling_words("ÉcoleÀla"), ["École", "Àla"]);
        assert_eq!(inkling_words(" éÉ"), [" é", "É"]);
        assert_eq!(inkling_words("ΣίσυφοςΟδυσσέας"), ["Σίσυφος", "Οδυσσέας"]);
        // A titlecase letter is upper: it starts a word and a lowercase letter follows it.
        assert_eq!(inkling_words("a\u{01C5}b"), ["a", "\u{01C5}b"]);
        // A letter without case and a mark are both: they join what is on either side.
        assert_eq!(inkling_words("aこ"), ["aこ"]);
        assert_eq!(inkling_words("日本語Abc"), ["日本語Abc"]);
        assert_eq!(inkling_words("こA"), ["こ", "A"]);
        assert_eq!(inkling_words("e\u{0301}E"), ["e\u{0301}", "E"]);
        // The ASCII text is as it was.
        assert_eq!(inkling_words("getValueXML"), ["get", "Value", "XML"]);
    }

    /// `tekken-num3` (Mistral 5 Nano) cuts letters on their case as `inkling2` does, knows no
    /// contractions, and groups digits from the right.
    #[test]
    fn splits_tekken_words_with_digits_grouped_from_the_right() {
        let words = |text| words_of("tekken-num3", text);
        assert_eq!(words("1234567"), ["1", "234", "567"]);
        assert_eq!(
            words("12 123 1234 12345"),
            ["12", " ", "123", " ", "1", "234", " ", "12", "345"]
        );
        assert_eq!(words("x1234,5678.90"), ["x", "1", "234", ",", "5", "678", ".", "90"]);
        assert_eq!(words("٣٣٣٣"), ["٣", "٣٣٣"]);
        assert_eq!(words("don't I'LL"), ["don", "'t", " I", "'LL"]);
        assert_eq!(words("it's'"), ["it", "'s", "'"]);
        assert_eq!(words("camelCaseWord"), ["camel", "Case", "Word"]);
        assert_eq!(words("a://b//\nc"), ["a", "://", "b", "//\n", "c"]);
        // A run of digits is one linear scan, as a run of letters is.
        let digits = "7".repeat(1_000_001);
        let groups = words(&digits);
        assert_eq!((groups.len(), groups[0], groups[1]), (333_334, "77", "777"));
    }

    #[test]
    fn names_each_pre_tokenizer_once() {
        for (i, (name, rules)) in PRE_TOKENIZERS.iter().enumerate() {
            assert!(PRE_TOKENIZERS[..i].iter().all(|(other, _)| other != name), "{name}");
            assert!(!rules.ends_of_turn.is_empty(), "{name}");
        }
        assert_eq!(rules("llama3"), None);
    }

    #[test]
    fn cuts_the_whole_text_without_gaps() {
        for text in
            ["", "x", "  \n\t x'  'y\r\n\r\n  ", "a😀 b\u{0301}\u{0301}'sx 12 \n", "1", "'", " '"]
        {
            for (name, _) in PRE_TOKENIZERS {
                assert_eq!(words_of(name, text).concat(), text, "{name}");
            }
        }
    }
}
