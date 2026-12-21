//! The pre-tokenizer `qwen35`: text into the words that BPE merges inside.
//!
//! It is this regular expression, from the model's `tokenizer.json`:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! | \p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! | \s*[\r\n]+
//! | \s+(?!\S)
//! | \s+
//! ```
//!
//! llama.cpp does not run the expression; it runs a hand-written scanner
//! (`unicode_regex_split_custom_qwen35`) that follows it alternative by
//! alternative, and this is that scanner on UTF-8 bytes. Where the scanner and
//! the expression could differ, the scanner is what the engine reproduces, and
//! the tests compare with llama.cpp itself.

use crate::unicode::{Classes, cpt_at};
use crate::unicode_table::{LETTER, LOWER, MARK, NUMBER, OTHER, SPACE, TITLE, UPPER};

/// Cuts `text` into words and calls `emit` with each, in order. The words
/// cover the text without gaps. `text` must be valid UTF-8 by llama.cpp's
/// rules, that is, the result of [`crate::unicode::sanitize`].
pub(crate) fn split<'a>(text: &'a [u8], classes: &Classes, mut emit: impl FnMut(&'a [u8])) {
    let mut start = 0;
    while start < text.len() {
        let end = word_end(text, start, classes);
        emit(&text[start..end]);
        start = end;
    }
}

/// Whether `c` is the letter `lower` or its capital, for the ASCII letters the
/// contractions are made of. llama.cpp lower-cases with its own table, which
/// maps no other code point to one of these letters.
#[inline(always)]
fn is_ci(c: u32, lower: u8) -> bool {
    c == u32::from(lower) || c == u32::from(lower - 32)
}

/// Where the word that starts at `p` ends. `p` is the start of a character.
fn word_end(text: &[u8], p: usize, classes: &Classes) -> usize {
    let n = text.len();
    let (c0, l0) = cpt_at(text, p);
    let k0 = classes.class(c0);
    let p1 = p + l0;

    // 's 't 're 've 'm 'll 'd, in either case
    if c0 == u32::from(b'\'') && p1 < n {
        let (c1, l1) = cpt_at(text, p1);
        if is_ci(c1, b's') || is_ci(c1, b't') || is_ci(c1, b'm') || is_ci(c1, b'd') {
            return p1 + l1;
        }
        let p2 = p1 + l1;
        if p2 < n {
            let (c2, l2) = cpt_at(text, p2);
            if (is_ci(c1, b'r') && is_ci(c2, b'e'))
                || (is_ci(c1, b'v') && is_ci(c2, b'e'))
                || (is_ci(c1, b'l') && is_ci(c2, b'l'))
            {
                return p2 + l2;
            }
        }
    }

    // One character that is not a line break or a number, then letters and
    // marks. The first character may itself be the first letter.
    if c0 != u32::from(b'\r') && c0 != u32::from(b'\n') && k0 != NUMBER {
        let starts_run = |k: u8| k == LETTER || k == MARK;
        let next_starts_run = p1 < n && starts_run(classes.class(cpt_at(text, p1).0));
        if starts_run(k0) || next_starts_run {
            let mut q = p1;
            while q < n {
                let (c, l) = cpt_at(text, q);
                if !starts_run(classes.class(c)) {
                    break;
                }
                q += l;
            }
            return q;
        }
    }

    // A single number character; the model reads digits one at a time.
    if k0 == NUMBER {
        return p1;
    }

    // An optional space, then characters that are none of white space, letter,
    // mark and number, then any line breaks. After a space the run starts at
    // the next character, and when that one is a letter, mark, number or white
    // space the space stands alone (below).
    let after_space = if c0 == u32::from(b' ') { Some(p1) } else { None };
    let first_k = match after_space {
        Some(q) if q < n => classes.class(cpt_at(text, q).0),
        Some(_) => OTHER,
        None => k0,
    };
    if first_k == OTHER {
        let mut q = after_space.unwrap_or(p);
        while q < n {
            let (c, l) = cpt_at(text, q);
            if classes.class(c) != OTHER {
                break;
            }
            q += l;
        }
        while q < n && (text[q] == b'\r' || text[q] == b'\n') {
            q += 1;
        }
        return q;
    }

    // What is left starts with white space. Line breaks end a word: the word
    // reaches the last one of the white space run.
    let mut q = p;
    let mut last_start = p;
    let mut count = 0usize;
    let mut after_last_break = 0;
    while q < n {
        let (c, l) = cpt_at(text, q);
        if classes.class(c) != SPACE {
            break;
        }
        last_start = q;
        q += l;
        count += 1;
        if c == u32::from(b'\r') || c == u32::from(b'\n') {
            after_last_break = q;
        }
    }
    if after_last_break > 0 {
        return after_last_break;
    }
    // A run of white space that is followed by something else leaves its last
    // character to start the next word ("  x" is " " and " x"); at the end of
    // the text it is taken whole.
    if count > 1 && q < n {
        return last_start;
    }
    q.max(p1)
}

/// Cuts `text` into words as the `inkling2` pre-tokenizer of llama.cpp's GPT-4o family does.
///
/// Ported from llama.cpp (`https://github.com/ggml-org/llama.cpp`), `src/llama-vocab.cpp`
/// (`o200k_words` and the `inkling2` pre-tokenizer) at commit
/// `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (#35163, which gave the words the Unicode case
/// of the model's own `tokenizer.json` regex; `inkling2` was ASCII-case only before it, as
/// at `5c008e00085f4d3e394f9a1be649284999de1326` and `075e6c7`, the build that produced
/// `inkling2_ids.txt`'s first goldens):
///
/// ```text
/// ([^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (contraction)?)
/// | ([^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (contraction)?)
/// | \p{N}{1,3}
/// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
/// | \s*[\r\n]+ | \s+(?!\S) | \s+
/// ```
///
/// with the contractions `'s 't 're 've 'm 'll 'd` case-insensitive at the end of a word. The
/// case of a letter comes from llama.cpp's own table (`unicode_table.rs`, with `Lm` and `Lo`
/// letters, which have none, and marks in both sets).
pub(crate) fn split_inkling2<'a>(
    text: &'a [u8],
    classes: &Classes,
    mut emit: impl FnMut(&'a [u8]),
) {
    let mut start = 0;
    while start < text.len() {
        let end = word_end_inkling2(text, start, classes);
        emit(&text[start..end]);
        start = end;
    }
}

fn is_alpha_class(k: u8) -> bool {
    k == LETTER || k == MARK
}

/// Whether a letter or mark is in `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: anything but a lowercase letter.
fn is_upper(c: u32, k: u8, classes: &Classes) -> bool {
    is_alpha_class(k) && classes.case(c) != LOWER
}

/// Whether a letter or mark is in `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: anything but an uppercase or
/// titlecase letter.
fn is_lower(c: u32, k: u8, classes: &Classes) -> bool {
    is_alpha_class(k) && !matches!(classes.case(c), UPPER | TITLE)
}

/// A letter as llama.cpp's simple case folding sees it for the ASCII contractions
/// (`'ſ` folds to `'s` too).
fn folded_letter(c: u32) -> Option<u8> {
    match char::from_u32(c)? {
        'ſ' => Some(b's'),
        'a'..='z' => Some(c as u8),
        'A'..='Z' => Some((c as u8) | 0x20),
        _ => None,
    }
}

/// The length of a case-insensitive contraction at `p` (which starts with `'`), or 0.
fn contraction_len(text: &[u8], p: usize) -> usize {
    if text.get(p) != Some(&b'\'') {
        return 0;
    }
    let letter = |at: usize| -> Option<(u8, usize)> {
        if at >= text.len() {
            return None;
        }
        let (c, l) = cpt_at(text, at);
        folded_letter(c).map(|letter| (letter, l))
    };
    let Some((c1, l1)) = letter(p + 1) else { return 0 };
    match c1 {
        b's' | b't' | b'm' | b'd' => 1 + l1,
        b'r' | b'v' => match letter(p + 1 + l1) {
            Some((b'e', l2)) => 1 + l1 + l2,
            _ => 0,
        },
        b'l' => match letter(p + 1 + l1) {
            Some((b'l', l2)) => 1 + l1 + l2,
            _ => 0,
        },
        _ => 0,
    }
}

/// The end of a GPT-4o word body at `s` (after an optional prefix), following the two
/// ordered alternatives and their greedy quantifiers in one forward scan.
fn body_end_inkling2(text: &[u8], s: usize, classes: &Classes) -> Option<usize> {
    let n = text.len();
    if s >= n {
        return None;
    }
    let (c0, _) = cpt_at(text, s);
    let k0 = classes.class(c0);
    if !is_alpha_class(k0) {
        return None;
    }
    // Alternative A: upper* lower+. The greedy upper run stops at a lowercase letter
    // (lower+ takes from there), at the end or at a non-letter. A letter without a case
    // and a mark are in both sets, so if the run stops at a non-letter or the end, the last
    // one in it is where backtracking leaves upper* and lower+ begins.
    let mut q = s;
    let mut last_both_end = None;
    while q < n {
        let (c, l) = cpt_at(text, q);
        let k = classes.class(c);
        if !is_upper(c, k, classes) {
            break;
        }
        if is_lower(c, k, classes) {
            last_both_end = Some(q + l);
        }
        q += l;
    }
    if q < n {
        let (c, l) = cpt_at(text, q);
        let k = classes.class(c);
        if is_lower(c, k, classes) {
            let mut end = q + l;
            while end < n {
                let (c, l) = cpt_at(text, end);
                let k = classes.class(c);
                if !is_lower(c, k, classes) {
                    break;
                }
                end += l;
            }
            return Some(end);
        }
    }
    if let Some(end) = last_both_end {
        return Some(end);
    }
    // Alternative B: upper+ lower* (with no lowercase left to take, this is the
    // upper run alone).
    (q > s).then_some(q)
}

fn word_end_inkling2(text: &[u8], p: usize, classes: &Classes) -> usize {
    let n = text.len();
    let (c0, l0) = cpt_at(text, p);
    let k0 = classes.class(c0);

    // Word: an optional prefix (one character that is not a line break, letter or number),
    // then an alpha body, then an optional contraction.
    let body = if is_alpha_class(k0) {
        body_end_inkling2(text, p, classes)
    } else if c0 != u32::from(b'\r')
        && c0 != u32::from(b'\n')
        && k0 != LETTER
        && k0 != NUMBER
        && p + l0 < n
    {
        body_end_inkling2(text, p + l0, classes)
    } else {
        None
    };
    if let Some(mut end) = body {
        let c = contraction_len(text, end);
        if c > 0 {
            end += c;
        }
        return end;
    }

    // A run of one to three number characters.
    if k0 == NUMBER {
        let mut q = p;
        let mut count = 0;
        while q < n && count < 3 {
            let (c, l) = cpt_at(text, q);
            if classes.class(c) != NUMBER {
                break;
            }
            q += l;
            count += 1;
        }
        return q;
    }

    // An optional space, then punctuation, then trailing line breaks or slashes.
    let punct = |k: u8| k != SPACE && k != LETTER && k != NUMBER;
    let after_space = if c0 == u32::from(b' ') && p + l0 < n {
        let (c, _) = cpt_at(text, p + l0);
        Some((p + l0, c, classes.class(c)))
    } else {
        None
    };
    let starts_punct = match after_space {
        Some((_, _, k)) => punct(k),
        None => punct(k0),
    };
    if starts_punct {
        let mut q = match after_space {
            Some((at, _, _)) => at,
            None => p,
        };
        while q < n {
            let (c, l) = cpt_at(text, q);
            if !punct(classes.class(c)) {
                break;
            }
            q += l;
        }
        while q < n && matches!(text[q], b'\r' | b'\n' | b'/') {
            q += 1;
        }
        return q;
    }

    // White space.
    let mut q = p;
    let mut last_start = p;
    let mut count = 0usize;
    let mut after_last_break = 0;
    while q < n {
        let (c, l) = cpt_at(text, q);
        if classes.class(c) != SPACE {
            break;
        }
        last_start = q;
        q += l;
        count += 1;
        if c == u32::from(b'\r') || c == u32::from(b'\n') {
            after_last_break = q;
        }
    }
    if after_last_break > 0 {
        return after_last_break;
    }
    if count > 1 && q < n {
        return last_start;
    }
    q.max(p + l0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode::classes;

    fn words(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        split(text.as_bytes(), classes(), |w| out.push(std::str::from_utf8(w).unwrap()));
        out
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
        let mut out = Vec::new();
        split_inkling2(text.as_bytes(), classes(), |w| out.push(std::str::from_utf8(w).unwrap()));
        out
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

    #[test]
    fn cuts_the_whole_text_without_gaps() {
        for text in ["", "x", "  \n\t x'  'y\r\n\r\n  ", "a😀 b\u{0301}\u{0301}'sx 12 \n"] {
            let joined: String = words(text).concat();
            assert_eq!(joined, text);
        }
    }
}
