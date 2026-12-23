//! The rules of a string that the grammar of calls writes raw.
//!
//! A string argument of a call stands as it is between its tags, without
//! quotes, so the engine's JSON compiler, which holds a string of a schema to
//! its `pattern`, `format`, `minLength` and `maxLength` inside quotes, does
//! not see it. [`rules`] writes the same rules for the raw text as a lexeme of
//! the Lark syntax: the pattern read as JSON Schema reads it (a search, unless
//! it is anchored; `\d` and `\w` of ASCII), the format by the expressions the
//! JSON compiler uses ([`crate::formats`]), the lengths in characters.

use ares_api::Json;
use regex_syntax::hir::{Dot, Hir, HirKind, Look, Repetition};

use crate::Error;
use crate::formats::lookup_format;

/// The rules the raw text of a string of `schema` follows, as an expression
/// of Lark lexemes joined by `&`, or `None` when the schema has none. A
/// format the engine does not know is left out, as the JSON compiler leaves
/// it out in the lenient reading of schemas that requests get.
///
/// # Errors
///
/// [`Error::Schema`] for a pattern that is not a regular expression or that
/// has an anchor away from its edges or a word boundary, a length
/// that is not a whole number of 0 or more, and a `minLength` above the
/// `maxLength`.
pub(crate) fn rules(schema: &Json) -> Result<Option<String>, Error> {
    let mut parts = Vec::new();
    match schema.get("pattern") {
        None => {}
        Some(Json::String(pattern)) => parts.push(format!("/{}/", searched(pattern)?)),
        Some(other) => {
            return Err(Error::Schema(format!("pattern must be a string, got {}", other.kind())));
        }
    }
    if let Some(expression) = schema.get("format").and_then(Json::as_str).and_then(lookup_format) {
        parts.push(format!("/{}/", slashes(expression)));
    }
    let (min, max) = (length(schema, "minLength")?, length(schema, "maxLength")?);
    if let (Some(min), Some(max)) = (min, max)
        && min > max
    {
        return Err(Error::Schema(format!("minLength ({min}) is greater than maxLength ({max})")));
    }
    if min.is_some() || max.is_some() {
        let max = max.map_or(String::new(), |max| max.to_string());
        parts.push(format!("/{COUNT_OPEN}{},{max}{COUNT_CLOSE}/", min.unwrap_or(0)));
    }
    Ok((!parts.is_empty()).then(|| parts.join(" & ")))
}

/// What the counted lexeme of a string's length is written in: `(?s:.{` and
/// `})` around the two bounds. [`unbounded`] finds it by this.
const COUNT_OPEN: &str = "(?s:.{";
const COUNT_CLOSE: &str = "})";

/// A string of a grammar of calls whose length has an upper bound that the
/// grammar [`unbounded`] leaves out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Counted {
    /// The text that opens its value (`<parameter=KEY>\n`).
    pub open: Vec<u8>,
    /// The text that ends it.
    pub close: Vec<u8>,
    /// The most characters it may have.
    pub max: usize,
}

/// The text of a grammar of calls ([`crate::calls::CallRule::lark`]) with the
/// upper bound of the length of every string that may be longer than `least`
/// characters taken away (`maxLength`), and those strings; `None` when no
/// string has one. A counted repeat is a new lexer state at every character,
/// which the engine cannot cache the mask of; the grammar without the bound
/// is cached (a state for the minimum, then one state for every further
/// character). It takes every text the grammar takes, and more only where a
/// string has reached its bound.
pub(crate) fn unbounded(lark: &str, least: usize) -> Option<(String, Vec<Counted>)> {
    let mut counted = Vec::new();
    let mut out = String::with_capacity(lark.len());
    for line in lark.split_inclusive('\n') {
        if let Some((relaxed, string)) = unbound_line(lark, line, least) {
            out.push_str(&relaxed);
            counted.push(string);
        } else {
            out.push_str(line);
        }
    }
    (!counted.is_empty()).then_some((out, counted))
}

/// `line` without the bound of its string, and the string, when it is the rule
/// of a string with a bound of `least` characters or more.
fn unbound_line(lark: &str, line: &str, least: usize) -> Option<(String, Counted)> {
    let name = string_rule(line)?;
    let at = line.find(COUNT_OPEN)?;
    let rest = &line[at + COUNT_OPEN.len()..];
    let (min, tail) = rest.split_once(',')?;
    let (max, after) = tail.split_once(COUNT_CLOSE)?;
    if !min.bytes().all(|b| b.is_ascii_digit()) || max.is_empty() {
        return None;
    }
    let max: usize = max.parse().ok().filter(|max| *max >= least)?;
    // The value's closing text, and the text that opens it, which the rule of
    // the argument (`p<tool>_<argument>: "OPEN" s<tool>_<argument>`) holds.
    let close = line.split_once("[suffix=")?.1;
    let close: String = serde_json::Deserializer::from_str(close).into_iter().next()?.ok()?;
    let argument = name.replacen('s', "p", 1);
    let rule = lark.lines().find_map(|l| l.strip_prefix(&format!("{argument}: ")))?;
    let open: String = serde_json::Deserializer::from_str(rule).into_iter().next()?.ok()?;
    let relaxed = format!("{}{min},{COUNT_CLOSE}{after}", &line[..at + COUNT_OPEN.len()]);
    let counted = Counted { open: open.into_bytes(), close: close.into_bytes(), max };
    (!counted.open.is_empty() && !counted.close.is_empty()).then_some((relaxed, counted))
}

/// The name of the rule `line` defines when it is that of a string with rules
/// (`s<tool>_<argument>[suffix=...]: ...`).
fn string_rule(line: &str) -> Option<&str> {
    let rest = line.strip_prefix('s')?;
    let (name, _) = rest.split_once('[')?;
    let (tool, at) = name.split_once('_')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    (digits(tool) && digits(at)).then(|| &line[..name.len() + 1])
}

/// The lexeme of a raw string that ends at the first `close`: its text holds
/// no `close`, and does not end with the start of one that would overlap the
/// `close` after it, so the first `close` of the reply is the one that ends
/// it, as the reader of the reply reads it.
pub(crate) fn before(close: &str) -> String {
    let mut parts = vec![format!("~/(?s:.*{}.*)/", escaped(close))];
    for cut in 1..close.len() {
        let other = close.len() - cut;
        if close.is_char_boundary(cut)
            && close.is_char_boundary(other)
            && close[cut..] == close[..other]
        {
            parts.push(format!("~/(?s:.*{})/", escaped(&close[..cut])));
        }
    }
    parts.join(" & ")
}

/// A length of a string: a whole number of 0 or more.
fn length(schema: &Json, key: &str) -> Result<Option<u64>, Error> {
    let refuse = || Error::Schema(format!("{key} must be a whole number of 0 or more"));
    match schema.get(key) {
        None => Ok(None),
        Some(Json::Int(n)) => u64::try_from(*n).map(Some).map_err(|_| refuse()),
        Some(Json::Uint(n)) => Ok(Some(*n)),
        Some(Json::Float(f)) if f.fract() == 0.0 && *f >= 0.0 && *f < 2f64.powi(64) => {
            Ok(Some(*f as u64))
        }
        Some(_) => Err(refuse()),
    }
}

/// `text` as a regular expression that matches it.
fn escaped(text: &str) -> String {
    slashes(&regex_syntax::escape(text))
}

/// A regular expression written for a Lark literal between slashes.
fn slashes(expression: &str) -> String {
    expression.replace('/', "\\/")
}

/// The JSON Schema `pattern` as a lexeme that matches whole texts: the
/// pattern is found anywhere in the text, except where `^` or `$` anchor it.
fn searched(pattern: &str) -> Result<String, Error> {
    let lark = llguidance::regex_to_lark(pattern, "dw");
    let hir = regex_syntax::ParserBuilder::new().build().parse(&lark).map_err(|e| {
        Error::Schema(format!("the pattern {pattern:?} is not a regular expression: {e}"))
    })?;
    let edges = Edges { at_start: true, at_end: true, start: false, end: false };
    let (hir, start, end) = anchored(&hir, edges).ok_or_else(|| {
        Error::Schema(format!(
            "the pattern {pattern:?} has an anchor that is not at its start or its end, or a \
             word boundary: neither is supported"
        ))
    })?;
    let mut sequence = Vec::new();
    if !start {
        sequence.push(any_text());
    }
    sequence.push(hir);
    if !end {
        sequence.push(any_text());
    }
    // The printed expression writes every character it matches as itself or
    // as an escape, never a slash as an escape: only the slashes need one.
    Ok(slashes(&Hir::concat(sequence).to_string()))
}

/// Where a part of a pattern stands: whether it may meet the start and the
/// end of the text (nothing but anchors before or after it, through groups
/// and alternations), and whether an anchor before or after it already holds
/// it to the start or the end.
#[derive(Clone, Copy)]
struct Edges {
    at_start: bool,
    at_end: bool,
    start: bool,
    end: bool,
}

/// `hir` without its anchors, and whether it is held to the start and to the
/// end of the text, read as the engine reads a pattern to search for
/// (derivre's `mk_from_ast` for a search, which the JSON compiler uses for a
/// quoted string): a `^` or a `$` counts where nothing but anchors stands
/// between it and that edge of the pattern, through groups and alternations;
/// an alternation is anchored where one of its branches is, and the branches
/// that are not get any text there. `None` for an anchor anywhere else, or a
/// word boundary, which the engine refuses too.
fn anchored(hir: &Hir, edges: Edges) -> Option<(Hir, bool, bool)> {
    match hir.kind() {
        HirKind::Look(Look::Start) if edges.at_start => Some((Hir::empty(), true, edges.end)),
        HirKind::Look(Look::End) if edges.at_end => Some((Hir::empty(), edges.start, true)),
        HirKind::Look(_) => None,
        HirKind::Capture(capture) => anchored(&capture.sub, edges),
        HirKind::Concat(subs) => {
            let first = subs.iter().position(|s| !is_look(s, Look::Start));
            let last = subs.iter().rposition(|s| !is_look(s, Look::End));
            let mut parts = Vec::with_capacity(subs.len());
            let (mut start, mut end) = (edges.start, edges.end);
            for (i, sub) in subs.iter().enumerate() {
                let at_start = edges.at_start && first.is_none_or(|first| i <= first);
                let at_end = edges.at_end && last.is_none_or(|last| i >= last);
                let inner = Edges {
                    at_start,
                    at_end,
                    start: at_start && (edges.start || i > 0),
                    end: at_end && (edges.end || i + 1 < subs.len()),
                };
                let (part, part_start, part_end) = anchored(sub, inner)?;
                if i == 0 {
                    start = part_start;
                }
                if i + 1 == subs.len() {
                    end = part_end;
                }
                parts.push(part);
            }
            Some((Hir::concat(parts), start, end))
        }
        HirKind::Alternation(branches) => {
            let branches =
                branches.iter().map(|b| anchored(b, edges)).collect::<Option<Vec<_>>>()?;
            let some_start = branches.iter().any(|(_, start, _)| *start);
            let some_end = branches.iter().any(|(_, _, end)| *end);
            let edge = edges.at_start || edges.at_end;
            let (start, end) = if edge && (some_start || some_end) {
                (some_start, some_end)
            } else {
                (edges.start, edges.end)
            };
            let branches = branches
                .into_iter()
                .map(|(hir, at_start, at_end)| {
                    let mut sequence = Vec::new();
                    if edge && start && !at_start {
                        sequence.push(any_text());
                    }
                    sequence.push(hir);
                    if edge && end && !at_end {
                        sequence.push(any_text());
                    }
                    Hir::concat(sequence)
                })
                .collect();
            Some((Hir::alternation(branches), start, end))
        }
        HirKind::Repetition(repetition) => {
            let inside = Edges { at_start: false, at_end: false, start: false, end: false };
            let (sub, _, _) = anchored(&repetition.sub, inside)?;
            let hir = Hir::repetition(Repetition { sub: Box::new(sub), ..repetition.clone() });
            Some((hir, edges.start, edges.end))
        }
        HirKind::Empty | HirKind::Literal(_) | HirKind::Class(_) => {
            Some((hir.clone(), edges.start, edges.end))
        }
    }
}

/// Any text, line breaks included.
fn any_text() -> Hir {
    Hir::repetition(Repetition {
        min: 0,
        max: None,
        greedy: true,
        sub: Box::new(Hir::dot(Dot::AnyChar)),
    })
}

fn is_look(hir: &Hir, look: Look) -> bool {
    matches!(hir.kind(), HirKind::Look(l) if *l == look)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(text: &str) -> Json {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn a_schema_without_rules_has_none() {
        assert_eq!(rules(&schema(r#"{"type": "string"}"#)).unwrap(), None);
        assert_eq!(rules(&schema(r#"{"format": "not a format"}"#)).unwrap(), None);
    }

    #[test]
    fn the_rules_are_joined_and_refused_when_they_make_no_sense() {
        let both = rules(&schema(r#"{"minLength": 2, "maxLength": 4.0, "format": "uuid"}"#));
        let both = both.unwrap().unwrap();
        assert!(both.contains(" & ") && both.ends_with("/(?s:.{2,4})/"), "{both}");
        let open = rules(&schema(r#"{"minLength": 3}"#)).unwrap().unwrap();
        assert_eq!(open, "/(?s:.{3,})/");
        for bad in [
            r#"{"minLength": 5, "maxLength": 4}"#,
            r#"{"minLength": -1}"#,
            r#"{"maxLength": 1.5}"#,
            r#"{"pattern": 7}"#,
            r#"{"pattern": "(unclosed"}"#,
        ] {
            assert!(matches!(rules(&schema(bad)), Err(Error::Schema(_))), "{bad}");
        }
    }

    #[test]
    fn a_pattern_is_searched_for_unless_it_is_anchored() {
        let anchoring = |pattern: &str| {
            let parsed = regex_syntax::parse(&searched(pattern).unwrap().replace("\\/", "/"));
            let hir = parsed.unwrap();
            let open_start = matches!(hir.kind(), HirKind::Concat(subs)
                if matches!(subs[0].kind(), HirKind::Repetition(_)));
            let open_end = matches!(hir.kind(), HirKind::Concat(subs)
                if matches!(subs[subs.len() - 1].kind(), HirKind::Repetition(_)));
            (open_start, open_end)
        };
        assert_eq!(anchoring("^[a-z]+$"), (false, false));
        assert_eq!(anchoring("[a-z]+"), (true, true));
        assert_eq!(anchoring("^ab"), (false, true));
        assert_eq!(anchoring("ab$"), (true, false));
        // A slash and the classes of ASCII of JSON Schema.
        let text = searched(r"^\d+/\w$").unwrap();
        assert!(text.contains("\\/") && !text.contains("\\d"), "{text}");
    }

    #[test]
    fn the_upper_bound_of_a_long_string_is_taken_away_and_nothing_else() {
        let counted = |bounds: &str| {
            let held = rules(&schema(&format!(r#"{{"type": "string", {bounds}}}"#))).unwrap();
            format!(
                "a: b\np0_1: \"<parameter=s>\\n\" s0_1\ns0_1[suffix=\"\\n</parameter>\\n\"]: {} & {}\nt: c\n",
                held.unwrap_or_default(),
                before("\n</parameter>\n")
            )
        };
        let lark = counted(r#""minLength": 2, "maxLength": 4000"#);
        let (relaxed, strings) = unbounded(&lark, 100).unwrap();
        assert_eq!(relaxed, lark.replace("{2,4000}", "{2,}"));
        let open = b"<parameter=s>\n".to_vec();
        assert_eq!(strings, [Counted { open, close: b"\n</parameter>\n".to_vec(), max: 4000 }]);
        // A bound under `least`, no maximum, a pattern's own repeat, and other
        // rules are left as they are.
        assert_eq!(unbounded(&counted(r#""maxLength": 7"#), 100), None);
        assert_eq!(unbounded(&lark, 4001), None);
        assert_eq!(unbounded(&counted(r#""minLength": 2"#), 1), None);
        assert_eq!(unbounded(&counted(r#""pattern": "^.{1,500}$""#), 1), None);
        assert_eq!(unbounded("a: /(?s:.{1,500})/\n", 1), None);
    }

    #[test]
    fn a_closing_tag_that_overlaps_itself_is_kept_out_where_it_would() {
        let lexeme = before("\n</parameter>\n");
        assert_eq!(lexeme.matches('~').count(), 2, "{lexeme}");
        assert!(lexeme.contains("~/(?s:.*\n<\\/parameter>)/"), "{lexeme}");
        assert_eq!(before("</x>").matches('~').count(), 1);
    }

    #[test]
    fn a_closing_tag_with_multibyte_characters_is_never_cut_inside_one() {
        let close = "</\u{ff5c}DSML\u{ff5c} parameter>";
        let lexeme = before(close);
        assert!(lexeme.contains(&escaped(close)), "{lexeme}");
        assert_eq!(lexeme.matches('~').count(), 1, "{lexeme}");
        let calls = "</\u{ff5c}DSML\u{ff5c} calls>";
        assert_eq!(before(calls).matches('~').count(), 1);
    }
}
