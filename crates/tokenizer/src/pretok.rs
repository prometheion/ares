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

/// Cuts `text` into words as the `joyai-llm` pre-tokenizer of llama.cpp does
/// (`tokenizer.ggml.pre = joyai-llm`).
///
/// The model's tokenizer.json cuts with three regexes in turn:
///
/// ```text
/// \p{N}{1,3}
/// [一-龥぀-ゟ゠-ヿ]+
/// [!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
/// | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
/// |  ?[\p{P}\p{S}]+[\r\n]*
/// | \s*[\r\n]+
/// | \s+(?!\S)
/// | \s+
/// ```
///
/// The first keeps digits in groups of at most three from the left, the second
/// keeps CJK runs together, and the third cuts each remaining piece into words.
/// llama.cpp runs the same three passes (`unicode_regex_split_custom_digits`,
/// `unicode_regex_split_custom_cjk` and the general regex engine) at commit
/// `a10292098171621ff1daae85e880f6db0c0aeea4`. The `other` class of this
/// crate's table covers punctuation, symbols, control and unassigned code
/// points; [`is_joyai_ps`] tells punctuation and symbols apart from the rest,
/// as `\p{P}\p{S}` does.
pub(crate) fn split_joyai<'a>(text: &'a [u8], classes: &Classes, mut emit: impl FnMut(&'a [u8])) {
    let mut digits: Vec<(usize, usize)> = Vec::new();
    split_digit_groups(text, 0, text.len(), classes, &mut digits);
    let mut cjk: Vec<(usize, usize)> = Vec::new();
    for (start, end) in digits {
        split_cjk_runs(text, start, end, &mut cjk);
    }
    for (start, end) in cjk {
        let mut prev = start;
        let mut pos = start;
        while pos < end {
            if let Some(stop) = joyai_word_end(text, pos, end, classes) {
                if pos > prev {
                    emit(&text[prev..pos]);
                }
                emit(&text[pos..stop]);
                prev = stop;
                pos = stop;
            } else {
                pos += cpt_at(text, pos).1;
            }
        }
        if prev < end {
            emit(&text[prev..end]);
        }
    }
}

fn split_digit_groups(
    text: &[u8],
    start: usize,
    end: usize,
    classes: &Classes,
    out: &mut Vec<(usize, usize)>,
) {
    let mut plain = start;
    let mut pos = start;
    while pos < end {
        let (c, l) = cpt_at(text, pos);
        if classes.class(c) != NUMBER {
            pos += l;
            continue;
        }
        if plain < pos {
            out.push((plain, pos));
        }
        let mut digit_end = pos;
        while digit_end < end {
            let (c, _) = cpt_at(text, digit_end);
            if classes.class(c) != NUMBER {
                break;
            }
            let group = digit_end;
            let mut taken = 0;
            while digit_end < end && taken < 3 {
                let (c, l) = cpt_at(text, digit_end);
                if classes.class(c) != NUMBER {
                    break;
                }
                digit_end += l;
                taken += 1;
            }
            out.push((group, digit_end));
        }
        plain = digit_end;
        pos = digit_end;
    }
    if plain < end {
        out.push((plain, end));
    }
}

fn is_cjk(c: u32) -> bool {
    (0x4E00..=0x9FA5).contains(&c)
        || (0x3040..=0x309F).contains(&c)
        || (0x30A0..=0x30FF).contains(&c)
}

fn split_cjk_runs(text: &[u8], start: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let mut plain = start;
    let mut pos = start;
    while pos < end {
        let (c, l) = cpt_at(text, pos);
        if !is_cjk(c) {
            pos += l;
            continue;
        }
        if plain < pos {
            out.push((plain, pos));
        }
        let run = pos;
        while pos < end {
            let (c, l) = cpt_at(text, pos);
            if !is_cjk(c) {
                break;
            }
            pos += l;
        }
        out.push((run, pos));
        plain = pos;
    }
    if plain < end {
        out.push((plain, end));
    }
}

/// Whether `c` is a punctuation or symbol character (`\p{P}` or `\p{S}`) in
/// llama.cpp's Unicode table. The `OTHER` class of `unicode_table` also holds
/// control, unassigned and private-use code points, which the `joyai-llm`
/// expression does not treat as punctuation or symbols.
fn is_joyai_punctuation_or_symbol(c: u32) -> bool {
    if c < 128 {
        return (c as u8).is_ascii_punctuation();
    }
    let i = JOYAI_PUNCTUATION_OR_SYMBOL.partition_point(|&(start, _)| start <= c);
    i > 0 && c < JOYAI_PUNCTUATION_OR_SYMBOL[i - 1].1
}

/// The non-ASCII code points that are `\p{P}` or `\p{S}` in llama.cpp's Unicode
/// table, as sorted half-open ranges `[start, end)`. Generated from llama.cpp's
/// `src/unicode-data.cpp` at commit `a10292098171621ff1daae85e880f6db0c0aeea4`
/// (its letter, number, mark and white-space classes equal those of
/// `unicode_table.rs`). ASCII punctuation is checked with `is_ascii_punctuation`.
#[rustfmt::skip]
static JOYAI_PUNCTUATION_OR_SYMBOL: &[(u32, u32)] = &[
    (0x00a1, 0x00aa), (0x00ab, 0x00ad), (0x00ae, 0x00b2), (0x00b4, 0x00b5),
    (0x00b6, 0x00b9), (0x00bb, 0x00bc), (0x00bf, 0x00c0), (0x00d7, 0x00d8),
    (0x00f7, 0x00f8), (0x02c2, 0x02c6), (0x02d2, 0x02e0), (0x02e5, 0x02ec),
    (0x02ed, 0x02ee), (0x02ef, 0x0300), (0x0375, 0x0376), (0x037e, 0x037f),
    (0x0384, 0x0386), (0x0387, 0x0388), (0x03f6, 0x03f7), (0x0482, 0x0483),
    (0x055a, 0x0560), (0x0589, 0x058b), (0x058d, 0x0590), (0x05be, 0x05bf),
    (0x05c0, 0x05c1), (0x05c3, 0x05c4), (0x05c6, 0x05c7), (0x05f3, 0x05f5),
    (0x0606, 0x0610), (0x061b, 0x061c), (0x061d, 0x0620), (0x066a, 0x066e),
    (0x06d4, 0x06d5), (0x06de, 0x06df), (0x06e9, 0x06ea), (0x06fd, 0x06ff),
    (0x0700, 0x070e), (0x07f6, 0x07fa), (0x07fe, 0x0800), (0x0830, 0x083f),
    (0x085e, 0x085f), (0x0888, 0x0889), (0x0964, 0x0966), (0x0970, 0x0971),
    (0x09f2, 0x09f4), (0x09fa, 0x09fc), (0x09fd, 0x09fe), (0x0a76, 0x0a77),
    (0x0af0, 0x0af2), (0x0b70, 0x0b71), (0x0bf3, 0x0bfb), (0x0c77, 0x0c78),
    (0x0c7f, 0x0c80), (0x0c84, 0x0c85), (0x0d4f, 0x0d50), (0x0d79, 0x0d7a),
    (0x0df4, 0x0df5), (0x0e3f, 0x0e40), (0x0e4f, 0x0e50), (0x0e5a, 0x0e5c),
    (0x0f01, 0x0f18), (0x0f1a, 0x0f20), (0x0f34, 0x0f35), (0x0f36, 0x0f37),
    (0x0f38, 0x0f39), (0x0f3a, 0x0f3e), (0x0f85, 0x0f86), (0x0fbe, 0x0fc6),
    (0x0fc7, 0x0fcd), (0x0fce, 0x0fdb), (0x104a, 0x1050), (0x109e, 0x10a0),
    (0x10fb, 0x10fc), (0x1360, 0x1369), (0x1390, 0x139a), (0x1400, 0x1401),
    (0x166d, 0x166f), (0x169b, 0x169d), (0x16eb, 0x16ee), (0x1735, 0x1737),
    (0x17d4, 0x17d7), (0x17d8, 0x17dc), (0x1800, 0x180b), (0x1940, 0x1941),
    (0x1944, 0x1946), (0x19de, 0x1a00), (0x1a1e, 0x1a20), (0x1aa0, 0x1aa7),
    (0x1aa8, 0x1aae), (0x1b5a, 0x1b6b), (0x1b74, 0x1b7f), (0x1bfc, 0x1c00),
    (0x1c3b, 0x1c40), (0x1c7e, 0x1c80), (0x1cc0, 0x1cc8), (0x1cd3, 0x1cd4),
    (0x1fbd, 0x1fbe), (0x1fbf, 0x1fc2), (0x1fcd, 0x1fd0), (0x1fdd, 0x1fe0),
    (0x1fed, 0x1ff0), (0x1ffd, 0x1fff), (0x2010, 0x2028), (0x2030, 0x205f),
    (0x207a, 0x207f), (0x208a, 0x208f), (0x20a0, 0x20c1), (0x2100, 0x2102),
    (0x2103, 0x2107), (0x2108, 0x210a), (0x2114, 0x2115), (0x2116, 0x2119),
    (0x211e, 0x2124), (0x2125, 0x2126), (0x2127, 0x2128), (0x2129, 0x212a),
    (0x212e, 0x212f), (0x213a, 0x213c), (0x2140, 0x2145), (0x214a, 0x214e),
    (0x214f, 0x2150), (0x218a, 0x218c), (0x2190, 0x2427), (0x2440, 0x244b),
    (0x249c, 0x24ea), (0x2500, 0x2776), (0x2794, 0x2b74), (0x2b76, 0x2b96),
    (0x2b97, 0x2c00), (0x2ce5, 0x2ceb), (0x2cf9, 0x2cfd), (0x2cfe, 0x2d00),
    (0x2d70, 0x2d71), (0x2e00, 0x2e2f), (0x2e30, 0x2e5e), (0x2e80, 0x2e9a),
    (0x2e9b, 0x2ef4), (0x2f00, 0x2fd6), (0x2ff0, 0x3000), (0x3001, 0x3005),
    (0x3008, 0x3021), (0x3030, 0x3031), (0x3036, 0x3038), (0x303d, 0x3040),
    (0x309b, 0x309d), (0x30a0, 0x30a1), (0x30fb, 0x30fc), (0x3190, 0x3192),
    (0x3196, 0x31a0), (0x31c0, 0x31e4), (0x31ef, 0x31f0), (0x3200, 0x321f),
    (0x322a, 0x3248), (0x3250, 0x3251), (0x3260, 0x3280), (0x328a, 0x32b1),
    (0x32c0, 0x3400), (0x4dc0, 0x4e00), (0xa490, 0xa4c7), (0xa4fe, 0xa500),
    (0xa60d, 0xa610), (0xa673, 0xa674), (0xa67e, 0xa67f), (0xa6f2, 0xa6f8),
    (0xa700, 0xa717), (0xa720, 0xa722), (0xa789, 0xa78b), (0xa828, 0xa82c),
    (0xa836, 0xa83a), (0xa874, 0xa878), (0xa8ce, 0xa8d0), (0xa8f8, 0xa8fb),
    (0xa8fc, 0xa8fd), (0xa92e, 0xa930), (0xa95f, 0xa960), (0xa9c1, 0xa9ce),
    (0xa9de, 0xa9e0), (0xaa5c, 0xaa60), (0xaa77, 0xaa7a), (0xaade, 0xaae0),
    (0xaaf0, 0xaaf2), (0xab5b, 0xab5c), (0xab6a, 0xab6c), (0xabeb, 0xabec),
    (0xfb29, 0xfb2a), (0xfbb2, 0xfbc3), (0xfd3e, 0xfd50), (0xfdcf, 0xfdd0),
    (0xfdfc, 0xfe00), (0xfe10, 0xfe1a), (0xfe30, 0xfe53), (0xfe54, 0xfe67),
    (0xfe68, 0xfe6c), (0xff01, 0xff10), (0xff1a, 0xff21), (0xff3b, 0xff41),
    (0xff5b, 0xff66), (0xffe0, 0xffe7), (0xffe8, 0xffef), (0xfffc, 0xfffe),
    (0x10100, 0x10103), (0x10137, 0x10140), (0x10179, 0x1018a), (0x1018c, 0x1018f),
    (0x10190, 0x1019d), (0x101a0, 0x101a1), (0x101d0, 0x101fd), (0x1039f, 0x103a0),
    (0x103d0, 0x103d1), (0x1056f, 0x10570), (0x10857, 0x10858), (0x10877, 0x10879),
    (0x1091f, 0x10920), (0x1093f, 0x10940), (0x10a50, 0x10a59), (0x10a7f, 0x10a80),
    (0x10ac8, 0x10ac9), (0x10af0, 0x10af7), (0x10b39, 0x10b40), (0x10b99, 0x10b9d),
    (0x10ead, 0x10eae), (0x10f55, 0x10f5a), (0x10f86, 0x10f8a), (0x11047, 0x1104e),
    (0x110bb, 0x110bd), (0x110be, 0x110c2), (0x11140, 0x11144), (0x11174, 0x11176),
    (0x111c5, 0x111c9), (0x111cd, 0x111ce), (0x111db, 0x111dc), (0x111dd, 0x111e0),
    (0x11238, 0x1123e), (0x112a9, 0x112aa), (0x1144b, 0x11450), (0x1145a, 0x1145c),
    (0x1145d, 0x1145e), (0x114c6, 0x114c7), (0x115c1, 0x115d8), (0x11641, 0x11644),
    (0x11660, 0x1166d), (0x116b9, 0x116ba), (0x1173c, 0x11740), (0x1183b, 0x1183c),
    (0x11944, 0x11947), (0x119e2, 0x119e3), (0x11a3f, 0x11a47), (0x11a9a, 0x11a9d),
    (0x11a9e, 0x11aa3), (0x11b00, 0x11b0a), (0x11c41, 0x11c46), (0x11c70, 0x11c72),
    (0x11ef7, 0x11ef9), (0x11f43, 0x11f50), (0x11fd5, 0x11ff2), (0x11fff, 0x12000),
    (0x12470, 0x12475), (0x12ff1, 0x12ff3), (0x16a6e, 0x16a70), (0x16af5, 0x16af6),
    (0x16b37, 0x16b40), (0x16b44, 0x16b46), (0x16e97, 0x16e9b), (0x16fe2, 0x16fe3),
    (0x1bc9c, 0x1bc9d), (0x1bc9f, 0x1bca0), (0x1cf50, 0x1cfc4), (0x1d000, 0x1d0f6),
    (0x1d100, 0x1d127), (0x1d129, 0x1d165), (0x1d16a, 0x1d16d), (0x1d183, 0x1d185),
    (0x1d18c, 0x1d1aa), (0x1d1ae, 0x1d1eb), (0x1d200, 0x1d242), (0x1d245, 0x1d246),
    (0x1d300, 0x1d357), (0x1d6c1, 0x1d6c2), (0x1d6db, 0x1d6dc), (0x1d6fb, 0x1d6fc),
    (0x1d715, 0x1d716), (0x1d735, 0x1d736), (0x1d74f, 0x1d750), (0x1d76f, 0x1d770),
    (0x1d789, 0x1d78a), (0x1d7a9, 0x1d7aa), (0x1d7c3, 0x1d7c4), (0x1d800, 0x1da00),
    (0x1da37, 0x1da3b), (0x1da6d, 0x1da75), (0x1da76, 0x1da84), (0x1da85, 0x1da8c),
    (0x1e14f, 0x1e150), (0x1e2ff, 0x1e300), (0x1e95e, 0x1e960), (0x1ecac, 0x1ecad),
    (0x1ecb0, 0x1ecb1), (0x1ed2e, 0x1ed2f), (0x1eef0, 0x1eef2), (0x1f000, 0x1f02c),
    (0x1f030, 0x1f094), (0x1f0a0, 0x1f0af), (0x1f0b1, 0x1f0c0), (0x1f0c1, 0x1f0d0),
    (0x1f0d1, 0x1f0f6), (0x1f10d, 0x1f1ae), (0x1f1e6, 0x1f203), (0x1f210, 0x1f23c),
    (0x1f240, 0x1f249), (0x1f250, 0x1f252), (0x1f260, 0x1f266), (0x1f300, 0x1f6d8),
    (0x1f6dc, 0x1f6ed), (0x1f6f0, 0x1f6fd), (0x1f700, 0x1f777), (0x1f77b, 0x1f7da),
    (0x1f7e0, 0x1f7ec), (0x1f7f0, 0x1f7f1), (0x1f800, 0x1f80c), (0x1f810, 0x1f848),
    (0x1f850, 0x1f85a), (0x1f860, 0x1f888), (0x1f890, 0x1f8ae), (0x1f8b0, 0x1f8b2),
    (0x1f900, 0x1fa54), (0x1fa60, 0x1fa6e), (0x1fa70, 0x1fa7d), (0x1fa80, 0x1fa89),
    (0x1fa90, 0x1fabe), (0x1fabf, 0x1fac6), (0x1face, 0x1fadc), (0x1fae0, 0x1fae9),
    (0x1faf0, 0x1faf9), (0x1fb00, 0x1fb93), (0x1fb94, 0x1fbcb),
];

fn is_joyai_ps(c: u32, class: u8) -> bool {
    c != u32::from(b'\r')
        && c != u32::from(b'\n')
        && class == OTHER
        && is_joyai_punctuation_or_symbol(c)
}

fn joyai_letter_run_end(text: &[u8], mut pos: usize, end: usize, classes: &Classes) -> usize {
    while pos < end {
        let (c, l) = cpt_at(text, pos);
        let class = classes.class(c);
        if class != LETTER && class != MARK {
            break;
        }
        pos += l;
    }
    pos
}

fn joyai_word_end(text: &[u8], pos: usize, end: usize, classes: &Classes) -> Option<usize> {
    let (c0, l0) = cpt_at(text, pos);

    // [!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if c0 < 128 && (c0 as u8).is_ascii_punctuation() && pos + l0 < end {
        let (c1, _) = cpt_at(text, pos + l0);
        if c1 < 128 && (c1 as u8).is_ascii_alphabetic() {
            let mut p = pos + l0;
            while p < end {
                let (c, l) = cpt_at(text, p);
                if c >= 128 || !(c as u8).is_ascii_alphabetic() {
                    break;
                }
                p += l;
            }
            return Some(p);
        }
    }

    let k0 = classes.class(c0);
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if c0 != u32::from(b'\r') && c0 != u32::from(b'\n') && k0 != LETTER && !is_joyai_ps(c0, k0) {
        let p1 = pos + l0;
        if p1 < end {
            let (c1, _) = cpt_at(text, p1);
            let k1 = classes.class(c1);
            if k1 == LETTER || k1 == MARK {
                return Some(joyai_letter_run_end(text, p1, end, classes));
            }
        }
    }
    if k0 == LETTER || k0 == MARK {
        return Some(joyai_letter_run_end(text, pos, end, classes));
    }

    //  ?[\p{P}\p{S}]+[\r\n]*
    let mut p = pos;
    if c0 == u32::from(b' ') && pos + l0 < end {
        let (c1, _) = cpt_at(text, pos + l0);
        if is_joyai_ps(c1, classes.class(c1)) {
            p = pos + l0;
        }
    }
    let (cp, _) = cpt_at(text, p);
    if is_joyai_ps(cp, classes.class(cp)) {
        while p < end {
            let (c, l) = cpt_at(text, p);
            if !is_joyai_ps(c, classes.class(c)) {
                break;
            }
            p += l;
        }
        while p < end && (text[p] == b'\r' || text[p] == b'\n') {
            p += 1;
        }
        return Some(p);
    }

    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if k0 == SPACE {
        let mut q = pos;
        let mut last_start = pos;
        let mut count = 0usize;
        let mut after_last_break = 0usize;
        while q < end {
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
            return Some(after_last_break);
        }
        if count > 1 && q < end {
            return Some(last_start);
        }
        return Some(q);
    }

    None
}

#[cfg(test)]
mod joyai_tests {
    use super::*;
    use crate::unicode::classes;

    fn joyai_words(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        split_joyai(text.as_bytes(), classes(), |w| out.push(std::str::from_utf8(w).unwrap()));
        out
    }

    #[test]
    fn splits_joyai_words_like_its_regexes() {
        assert_eq!(joyai_words("Hello world"), ["Hello", " world"]);
        assert_eq!(joyai_words("don't I'LL"), ["don", "'t", " I", "'LL"]);
        assert_eq!(joyai_words("it'ſ"), ["it", "'", "ſ"]);
        assert_eq!(joyai_words("1234 abc 12345"), ["123", "4", " abc", " ", "123", "45"]);
        assert_eq!(joyai_words("x = (y);\n"), ["x", " =", " (", "y", ");\n"]);
        assert_eq!(joyai_words("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(joyai_words("a  b"), ["a", " ", " b"]);
        assert_eq!(joyai_words("a   "), ["a", "   "]);
        assert_eq!(joyai_words("漢字abc"), ["漢字", "abc"]);
        assert_eq!(joyai_words("getValueXML"), ["getValueXML"]);
        assert_eq!(joyai_words("éÉ"), ["éÉ"]);
    }

    #[test]
    fn tells_punctuation_and_symbols_from_control_characters() {
        assert_eq!(joyai_words("a\u{0001}b"), ["a", "\u{0001}b"]);
        assert_eq!(joyai_words("\u{0001}abc"), ["\u{0001}abc"]);
        assert_eq!(joyai_words("\u{0001}!"), ["\u{0001}", "!"]);
        assert_eq!(joyai_words("a\u{0001}"), ["a", "\u{0001}"]);
        assert_eq!(joyai_words("\u{200b}q"), ["\u{200b}q"]);
        assert_eq!(joyai_words("\u{0378}s"), ["\u{0378}s"]);
        assert_eq!(joyai_words("\u{e000}t"), ["\u{e000}t"]);
        assert_eq!(joyai_words("€abc"), ["€", "abc"]);
        assert_eq!(joyai_words("—abc"), ["—", "abc"]);
        assert_eq!(joyai_words("😀abc"), ["😀", "abc"]);
        assert_eq!(joyai_words("😀\u{200d}😀"), ["😀", "\u{200d}", "😀"]);
        assert_eq!(joyai_words("!abc"), ["!abc"]);
    }
}
