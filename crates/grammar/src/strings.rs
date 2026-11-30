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
/// [`Error::Schema`] for a pattern that is not a regular expression, a length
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
        parts.push(format!("/(?s:.{{{},{max}}})/", min.unwrap_or(0)));
    }
    Ok((!parts.is_empty()).then(|| parts.join(" & ")))
}

/// The lexeme of a raw string that ends at the first `close`: its text holds
/// no `close`, and does not end with the start of one that would overlap the
/// `close` after it, so the first `close` of the reply is the one that ends
/// it, as the reader of the reply reads it.
pub(crate) fn before(close: &str) -> String {
    let mut parts = vec![format!("~/(?s:.*{}.*)/", escaped(close))];
    for cut in 1..close.len() {
        if close.is_char_boundary(cut) && close[cut..] == close[..close.len() - cut] {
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
    let (hir, start, end) = anchored(&hir);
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

/// `hir` without the anchors at its start and its end, and whether it had
/// them: an alternation is anchored where one of its branches is, and the
/// branches that are not get any text there, as the engine reads a pattern
/// to search for.
fn anchored(hir: &Hir) -> (Hir, bool, bool) {
    match hir.kind() {
        HirKind::Look(Look::Start) => (Hir::empty(), true, false),
        HirKind::Look(Look::End) => (Hir::empty(), false, true),
        HirKind::Capture(capture) => anchored(&capture.sub),
        HirKind::Concat(subs) => {
            let first = subs.iter().take_while(|s| is_look(s, Look::Start)).count();
            let rest = &subs[first..];
            let last = rest.iter().rev().take_while(|s| is_look(s, Look::End)).count();
            let kept = rest[..rest.len() - last].to_vec();
            (Hir::concat(kept), first > 0, last > 0)
        }
        HirKind::Alternation(branches) => {
            let branches: Vec<(Hir, bool, bool)> = branches.iter().map(anchored).collect();
            let start = branches.iter().any(|(_, start, _)| *start);
            let end = branches.iter().any(|(_, _, end)| *end);
            let branches = branches
                .into_iter()
                .map(|(hir, at_start, at_end)| {
                    let mut sequence = Vec::new();
                    if start && !at_start {
                        sequence.push(any_text());
                    }
                    sequence.push(hir);
                    if end && !at_end {
                        sequence.push(any_text());
                    }
                    Hir::concat(sequence)
                })
                .collect();
            (Hir::alternation(branches), start, end)
        }
        _ => (hir.clone(), false, false),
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
    fn a_closing_tag_that_overlaps_itself_is_kept_out_where_it_would() {
        let lexeme = before("\n</parameter>\n");
        assert_eq!(lexeme.matches('~').count(), 2, "{lexeme}");
        assert!(lexeme.contains("~/(?s:.*\n<\\/parameter>)/"), "{lexeme}");
        assert_eq!(before("</x>").matches('~').count(), 1);
    }
}
